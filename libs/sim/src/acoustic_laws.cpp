#include "sonar/sim/acoustic_laws.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sonar/core/parallel.hpp"
#include "sonar/core/reflection.hpp"
#include "sonar/sim/paths.hpp"

namespace sonar::sim {

namespace {

using cd = std::complex<double>;

constexpr double kPi = std::numbers::pi;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegPerRad = 180.0 / kPi;
constexpr double kRadPerDeg = kPi / 180.0;
constexpr double kKnotsPerMs = 1.943844;
constexpr double kGravity = 9.81;
constexpr double kAtmosphere = 101325.0;
constexpr double kWaterDensity = 1025.0;
constexpr double kAirGamma = 1.4;
constexpr double kWaterViscosity = 1.0e-3;
constexpr double kSurfaceTension = 72.8e-3;
constexpr double kAirDiffusivity = 18.46e-6;
constexpr double kBubbleRMin = 10.0e-6;
constexpr double kBubbleRMax = 1.0e-3;
constexpr double kMinGrazing = 2.0 * kRadPerDeg;
constexpr double kKrausMaxGrazing = 60.0 * kRadPerDeg;
constexpr double kBubbleReradiationDamping = 0.0136;
constexpr double kKirchhoffSmallB = 1.0e-7;

// Exact 8-point Gauss-Legendre nodes and weights on [-1, 1] (`np.polynomial.legendre.leggauss(8)`).
constexpr std::array<double, 8> kLegGauss8X = {
    -9.60289856497536176e-01, -7.96666477413626728e-01, -5.25532409916328991e-01, -1.83434642495649780e-01,
     1.83434642495649780e-01,  5.25532409916328991e-01,  7.96666477413626728e-01,  9.60289856497536176e-01,
};
constexpr std::array<double, 8> kLegGauss8W = {
    1.01228536290377064e-01, 2.22381034453374427e-01, 3.13706645877886880e-01, 3.62683783378361657e-01,
    3.62683783378361657e-01, 3.13706645877886880e-01, 2.22381034453374427e-01, 1.01228536290377064e-01,
};

// Exact 12-point probabilist's Gauss-Hermite nodes and normalized weights (`hermegauss(12)` with `w / w.sum()`).
constexpr std::array<double, 12> kHermeGauss12X = {
    -5.50090170446774795e+00, -4.27182584793228148e+00, -3.22370982877009737e+00, -2.25946445100079885e+00,
    -1.34037519715161668e+00, -4.44403001944138953e-01,  4.44403001944138953e-01,  1.34037519715161668e+00,
     2.25946445100079885e+00,  3.22370982877009737e+00,  4.27182584793228148e+00,  5.50090170446774795e+00,
};
constexpr std::array<double, 12> kHermeGauss12W = {
    1.49992716763716233e-07, 4.83718492259064422e-05, 2.20338068753320009e-03, 2.91166879123641725e-02,
    1.46967048045329951e-01, 3.21664361512829955e-01, 3.21664361512829955e-01, 1.46967048045329951e-01,
    2.91166879123641725e-02, 2.20338068753320009e-03, 4.83718492259064422e-05, 1.49992716763716233e-07,
};

inline double db_per_wavelength_factor() { return 40.0 * kPi * std::log10(std::exp(1.0)); }
inline double db_per_neper() { return 20.0 / std::log(10.0); }

inline cd vertical_wavenumber(cd k2, double horizontal) {
  cd b = std::sqrt(k2 - cd{horizontal * horizontal, 0.0});
  return b.imag() < 0.0 ? -b : b;
}

inline double power_law(double q, double w, double gamma) {
  if (!(q > 0.0)) return 0.0;
  return w / std::pow(std::max(q, 1.0e-300), gamma);
}

// General probabilist's Gauss-Hermite nodes and normalized weights (`sum w == 1`) via symmetric tridiagonal QR
// for arbitrary `nodes != 12` (uses exact constexpr table for `nodes == 12`).
void hermegauss_nodes(int nodes, std::vector<double>& x_out, std::vector<double>& w_out) {
  if (nodes < 1) throw std::invalid_argument("slope_nodes must be >= 1");
  if (nodes == 12) {
    x_out.assign(kHermeGauss12X.begin(), kHermeGauss12X.end());
    w_out.assign(kHermeGauss12W.begin(), kHermeGauss12W.end());
    return;
  }
  const int n = nodes;
  std::vector<double> d(static_cast<std::size_t>(n), 0.0);
  std::vector<double> e(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i + 1 < n; ++i) e[static_cast<std::size_t>(i)] = std::sqrt(static_cast<double>(i + 1));
  std::vector<double> z(static_cast<std::size_t>(n), 0.0);
  z[0] = 1.0;  // first row of eigenvector matrix Q (Golub-Welsch weight = z[i]^2)

  for (int l = 0; l < n; ++l) {
    int iter = 0;
    while (true) {
      int m = l;
      for (; m + 1 < n; ++m) {
        const double dd = std::abs(d[static_cast<std::size_t>(m)]) + std::abs(d[static_cast<std::size_t>(m + 1)]);
        if (std::abs(e[static_cast<std::size_t>(m)]) + dd == dd) break;
      }
      if (m == l) break;
      if (++iter > 120) throw std::runtime_error("hermegauss: QR failed to converge");
      double g = (d[static_cast<std::size_t>(l + 1)] - d[static_cast<std::size_t>(l)]) /
                 (2.0 * e[static_cast<std::size_t>(l)]);
      double r = std::hypot(g, 1.0);
      g = d[static_cast<std::size_t>(m)] - d[static_cast<std::size_t>(l)] +
          e[static_cast<std::size_t>(l)] / (g + (g >= 0.0 ? r : -r));
      double s = 1.0, c = 1.0, p = 0.0;
      for (int i = m - 1; i >= l; --i) {
        const double f = s * e[static_cast<std::size_t>(i)];
        const double b = c * e[static_cast<std::size_t>(i)];
        r = std::hypot(f, g);
        e[static_cast<std::size_t>(i + 1)] = r;
        if (r == 0.0) {
          d[static_cast<std::size_t>(i + 1)] -= p;
          e[static_cast<std::size_t>(m)] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[static_cast<std::size_t>(i + 1)] - p;
        r = (d[static_cast<std::size_t>(i)] - g) * s + 2.0 * c * b;
        p = s * r;
        d[static_cast<std::size_t>(i + 1)] = g + p;
        g = c * r - b;
        const double zi = z[static_cast<std::size_t>(i)];
        const double zi1 = z[static_cast<std::size_t>(i + 1)];
        z[static_cast<std::size_t>(i + 1)] = s * zi + c * zi1;
        z[static_cast<std::size_t>(i)] = c * zi - s * zi1;
      }
      if (r == 0.0 && iter > 0) continue;
      d[static_cast<std::size_t>(l)] -= p;
      e[static_cast<std::size_t>(l)] = g;
      e[static_cast<std::size_t>(m)] = 0.0;
    }
  }
  std::vector<int> order(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) order[static_cast<std::size_t>(i)] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return d[static_cast<std::size_t>(a)] < d[static_cast<std::size_t>(b)];
  });
  x_out.resize(static_cast<std::size_t>(n));
  w_out.resize(static_cast<std::size_t>(n));
  double w_sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const int idx = order[static_cast<std::size_t>(i)];
    x_out[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(idx)];
    w_out[static_cast<std::size_t>(i)] = z[static_cast<std::size_t>(idx)] * z[static_cast<std::size_t>(idx)];
    w_sum += w_out[static_cast<std::size_t>(i)];
  }
  for (double& wv : w_out) wv /= w_sum;
}

// Complex Hankel function `H0^(1)(z) = J0(z) + i Y0(z)` in the first quadrant (`Re(z) >= 0, Im(z) >= 0, z != 0`),
// accurate to < 1e-15 relative error with zero Stokes cancellation:
// - `|z| < 3.0`: 28-term convergent power series for J0(z) and Y0(z).
// - `|z| >= 3.0`: Hankel's non-oscillatory Macdonald contour integral `H0^(1)(z) = (4 / (i pi)) exp(i z)
//   int_0^inf exp(-u^2) / sqrt(-2 i z + u^2) du` discretized by symmetric trapezoidal rule (super-exponential).
cd hankel1_0_q1(cd z) {
  const double r = std::abs(z);
  if (r < 3.0) {
    constexpr double kEulerGamma = 0.57721566490153286061;
    const cd neg_z2_over_4 = -0.25 * (z * z);
    cd j0{1.0, 0.0};
    cd y_series{0.0, 0.0};
    cd term{1.0, 0.0};
    double harmonic = 0.0;
    for (int k = 1; k <= 28; ++k) {
      const double inv_k = 1.0 / static_cast<double>(k);
      term *= neg_z2_over_4 * (inv_k * inv_k);
      harmonic += inv_k;
      j0 += term;
      y_series += harmonic * term;
      if (std::abs(term) < 1.0e-17 * std::abs(j0)) break;
    }
    const cd y0 = (2.0 / kPi) * ((std::log(0.5 * z) + kEulerGamma) * j0 - y_series);
    return j0 + cd{-y0.imag(), y0.real()};
  }

  // w = -i * z (Re(w) = Im(z) >= 0, Im(w) = -Re(z) <= 0), so Re(2w + u^2) >= 0 everywhere on u >= 0.
  constexpr int kSteps = 44;
  constexpr double kH = 0.16;
  static const std::array<double, kSteps + 1> kExpWeights = [] {
    std::array<double, kSteps + 1> arr{};
    arr[0] = 0.5;
    for (int m = 1; m <= kSteps; ++m) {
      const double u = m * kH;
      arr[static_cast<std::size_t>(m)] = std::exp(-(u * u));
    }
    return arr;
  }();

  const cd two_w{2.0 * z.imag(), -2.0 * z.real()};
  cd acc = kExpWeights[0] / std::sqrt(two_w);
  for (int m = 1; m <= kSteps; ++m) {
    const double u = m * kH;
    acc += kExpWeights[static_cast<std::size_t>(m)] / std::sqrt(two_w + cd{u * u, 0.0});
  }
  const cd exp_iz = std::exp(cd{-z.imag(), z.real()});
  return cd{0.0, -4.0 / kPi} * exp_iz * (kH * acc);
}

// Uniform-grid C^2 cubic spline with not-a-knot boundary conditions (matching `scipy.interpolate.CubicSpline`).
struct UniformCubicSpline {
  double x0 = 0.0;
  double inv_h = 1.0;
  int n = 0;
  std::vector<double> y;
  std::vector<double> c1;
  std::vector<double> c2;
  std::vector<double> c3;

  void build(double lo, double hi, const std::vector<double>& vals) {
    n = static_cast<int>(vals.size());
    if (n < 4) throw std::invalid_argument("UniformCubicSpline requires at least 4 knots");
    x0 = lo;
    const double h = (hi - lo) / static_cast<double>(n - 1);
    inv_h = 1.0 / h;
    y = vals;

    // Solve tridiagonal system for first derivatives s_i at knots (not-a-knot end conditions).
    std::vector<double> diag(static_cast<std::size_t>(n), 4.0);
    std::vector<double> upper(static_cast<std::size_t>(n - 1), 1.0);
    std::vector<double> lower(static_cast<std::size_t>(n - 1), 1.0);
    std::vector<double> rhs(static_cast<std::size_t>(n), 0.0);

    diag[0] = 1.0;
    upper[0] = 2.0;
    rhs[0] = (-2.5 * y[0] + 2.0 * y[1] + 0.5 * y[2]) * inv_h;

    for (int i = 1; i < n - 1; ++i) {
      rhs[static_cast<std::size_t>(i)] =
          3.0 * (y[static_cast<std::size_t>(i + 1)] - y[static_cast<std::size_t>(i - 1)]) * inv_h;
    }

    lower[static_cast<std::size_t>(n - 2)] = 2.0;
    diag[static_cast<std::size_t>(n - 1)] = 1.0;
    rhs[static_cast<std::size_t>(n - 1)] =
        (-0.5 * y[static_cast<std::size_t>(n - 3)] - 2.0 * y[static_cast<std::size_t>(n - 2)] +
         2.5 * y[static_cast<std::size_t>(n - 1)]) *
        inv_h;

    // Thomas forward elimination & back-substitution.
    for (int i = 1; i < n; ++i) {
      const double w = lower[static_cast<std::size_t>(i - 1)] / diag[static_cast<std::size_t>(i - 1)];
      diag[static_cast<std::size_t>(i)] -= w * upper[static_cast<std::size_t>(i - 1)];
      rhs[static_cast<std::size_t>(i)] -= w * rhs[static_cast<std::size_t>(i - 1)];
    }
    c1.resize(static_cast<std::size_t>(n));
    c1[static_cast<std::size_t>(n - 1)] =
        rhs[static_cast<std::size_t>(n - 1)] / diag[static_cast<std::size_t>(n - 1)];
    for (int i = n - 2; i >= 0; --i) {
      c1[static_cast<std::size_t>(i)] =
          (rhs[static_cast<std::size_t>(i)] -
           upper[static_cast<std::size_t>(i)] * c1[static_cast<std::size_t>(i + 1)]) /
          diag[static_cast<std::size_t>(i)];
    }

    c2.resize(static_cast<std::size_t>(n - 1));
    c3.resize(static_cast<std::size_t>(n - 1));
    for (int i = 0; i < n - 1; ++i) {
      const auto iu = static_cast<std::size_t>(i);
      const double slope = (y[iu + 1] - y[iu]) * inv_h;
      c2[iu] = (3.0 * slope - 2.0 * c1[iu] - c1[iu + 1]) * inv_h;
      c3[iu] = (c1[iu] + c1[iu + 1] - 2.0 * slope) * (inv_h * inv_h);
    }
  }

  double eval(double x) const {
    const double u = (x - x0) * inv_h;
    int idx = static_cast<int>(std::floor(u));
    if (idx < 0) idx = 0;
    if (idx > n - 2) idx = n - 2;
    const auto iu = static_cast<std::size_t>(idx);
    const double dx = x - (x0 + static_cast<double>(idx) / inv_h);
    return y[iu] + dx * (c1[iu] + dx * (c2[iu] + dx * c3[iu]));
  }
};

struct KirchhoffEntry {
  double a = 0.0;
  double hi_b = 1.0;
  double small_factor = 0.0;
  double g1 = 0.0;
  double g2 = 0.0;
  double g3 = 0.0;
  UniformCubicSpline spline;
};

const KirchhoffEntry& get_kirchhoff_entry(double a) {
  if (!(a > 0.0 && a < 1.0) || !std::isfinite(a)) {
    throw std::invalid_argument("kirchhoff_integral requires 0 < a < 1");
  }
  static std::mutex mtx;
  static std::list<KirchhoffEntry> cache;

  {
    std::lock_guard<std::mutex> lock(mtx);
    for (auto it = cache.begin(); it != cache.end(); ++it) {
      if (it->a == a) {
        if (it != cache.begin()) cache.splice(cache.begin(), cache, it);
        return cache.front();
      }
    }
  }

  // Build outside lock, then insert under lock so concurrent callers for distinct `a` do not block each other.
  KirchhoffEntry built;
  built.a = a;
  built.hi_b = std::pow(1.0e4, a);
  built.small_factor = std::pow(2.0, 2.0 * a + 1.0) * a * std::tgamma(1.0 + a) / std::tgamma(1.0 - a);
  built.g1 = std::tgamma(1.0 / a);
  built.g2 = std::tgamma(2.0 / a);
  built.g3 = std::tgamma(3.0 / a);

  const double psi = std::min(0.5 * kPi, 0.8 * kPi / (4.0 * a));
  std::vector<double> edges;
  edges.reserve(360);
  edges.push_back(0.0);
  const double log10_lo = -10.0;
  const double log10_hi = std::log10(0.5);
  for (int i = 0; i < 219; ++i) {
    edges.push_back(std::pow(10.0, log10_lo + (log10_hi - log10_lo) * (static_cast<double>(i) / 219.0)));
  }
  edges.push_back(0.5);
  const double arange_stop = 40.0 / std::sin(psi) + 0.5;
  const int n_ar = static_cast<int>(std::ceil((arange_stop - 1.0) / 0.5));
  for (int i = 0; i < n_ar; ++i) {
    edges.push_back(1.0 + 0.5 * static_cast<double>(i));
  }

  const std::size_t n_intervals = edges.size() - 1;
  const std::size_t n_pts = n_intervals * 8;
  std::vector<cd> kernel(n_pts);
  std::vector<cd> tp(n_pts);
  const cd rot{std::cos(psi), std::sin(psi)};
  const cd rot2 = rot * rot;
  const cd rot_2a{std::cos(2.0 * a * psi), std::sin(2.0 * a * psi)};

  for (std::size_t iv = 0; iv < n_intervals; ++iv) {
    const double mid = 0.5 * (edges[iv + 1] + edges[iv]);
    const double half = 0.5 * (edges[iv + 1] - edges[iv]);
    for (std::size_t g = 0; g < 8; ++g) {
      const std::size_t idx = iv * 8 + g;
      const double t = mid + half * kLegGauss8X[g];
      const double wt = half * kLegGauss8W[g];
      kernel[idx] = wt * hankel1_0_q1(t * rot) * t * rot2;
      tp[idx] = std::pow(t, 2.0 * a) * rot_2a;
    }
  }

  constexpr int kGridN = 500;
  const double log_lo = std::log(kKirchhoffSmallB);
  const double log_hi = std::log(built.hi_b);
  std::vector<double> log_f(kGridN);
  for (int m = 0; m < kGridN; ++m) {
    const double lb = log_lo + (log_hi - log_lo) * (static_cast<double>(m) / static_cast<double>(kGridN - 1));
    const double b_val = std::exp(lb);
    double sum_re = 0.0;
    for (std::size_t idx = 0; idx < n_pts; ++idx) {
      const cd bt = b_val * tp[idx];
      const double e_re = std::exp(-bt.real());
      const cd exp_neg_bt{e_re * std::cos(bt.imag()), -e_re * std::sin(bt.imag())};
      sum_re += (kernel[idx] * exp_neg_bt).real();
    }
    log_f[static_cast<std::size_t>(m)] = std::log(std::max(sum_re, 1.0e-300));
  }
  built.spline.build(log_lo, log_hi, log_f);

  std::lock_guard<std::mutex> lock(mtx);
  for (auto it = cache.begin(); it != cache.end(); ++it) {
    if (it->a == a) {
      if (it != cache.begin()) cache.splice(cache.begin(), cache, it);
      return cache.front();
    }
  }
  cache.push_front(std::move(built));
  if (cache.size() > 32) cache.pop_back();
  return cache.front();
}

inline double eval_kirchhoff_integral(const KirchhoffEntry& entry, double b) {
  if (b < kKirchhoffSmallB) return b * entry.small_factor;
  if (b > entry.hi_b) {
    const double u = std::pow(b, -1.0 / entry.a);
    return (entry.g1 * u - 0.25 * entry.g2 * (u * u) + entry.g3 * (u * u * u) / 64.0) / (2.0 * entry.a);
  }
  return std::exp(entry.spline.eval(std::log(b)));
}

// `1.0 - sqrt(pi) * v * erfcx(v)` for `v > 0`, free of subtraction cancellation for large `v`.
inline double one_minus_sqrt_pi_v_erfcx(double v) {
  if (v <= 4.0) {
    const double erfcx_v = std::exp(v * v) * std::erfc(v);
    return std::max(1.0 - std::sqrt(kPi) * v * erfcx_v, 0.0);
  }
  // Laplace continued fraction: sqrt(pi) * v * erfcx(v) = 1 / (1 + delta), so 1 - (...) = delta / (1 + delta).
  const double v2 = v * v;
  double cf = 0.0;
  for (int m = 40; m >= 1; --m) {
    const double am = 0.5 * static_cast<double>(m);
    if ((m & 1) == 0) {
      cf = am / (1.0 + cf);
    } else {
      cf = am / (v2 + cf);
    }
  }
  return cf / (1.0 + cf);
}

inline double wagner_b_scalar(double v) {
  if (!(v > 0.0)) return std::numeric_limits<double>::infinity();
  if (v > 27.0) return 0.0;  // exp(-v^2) underflows to 0 in IEEE754 float64
  return std::exp(-(v * v)) * one_minus_sqrt_pi_v_erfcx(v) / (4.0 * std::sqrt(kPi) * v);
}

inline double wagner_r_of_b_scalar(double b) {
  if (b < 1.0e-8) return 1.0 - b;
  if (!std::isfinite(b)) return 0.0;
  return -std::expm1(-2.0 * b) / (2.0 * b);
}

// Reflection coefficient V(theta) in Jackson & Richardson's `exp(-i omega t)` convention (matching `bottom.reflection`),
// delegating directly to `sonar::sim::rayleigh_reflection(..., legacy_phase=true)` or
// `sonar::layered_reflection(..., legacy_exp_minus_iwt=true)`.
inline cd bottom_reflection_jr(double grazing, double freq, double c, const bottom::SedimentLawParams& params) {
  const double db_fac = db_per_wavelength_factor();
  if (!params.layers.empty()) {
    return sonar::layered_reflection(grazing, freq, c, params.layers, params.nu * c, params.rho,
                                     params.delta * db_fac, 0.0, 0.0, /*legacy_exp_minus_iwt=*/true);
  }
  FluidBottom fb;
  fb.speed = params.nu * c;
  fb.density = params.rho;
  fb.attenuation = params.delta * db_fac;
  fb.water_density = 1.0;
  fb.legacy_phase = true;
  return sonar::sim::rayleigh_reflection(grazing, c, fb);
}

inline std::pair<double, double> perturbation_factor_scalar(double ti, double ts, double phi, double k, double freq,
                                                            double c, const bottom::SedimentLawParams& params) {
  const double cti = std::cos(ti), cts = std::cos(ts);
  const double sti = std::sin(ti), sts = std::sin(ts);
  const double ki = k * cti;
  const double ks = k * cts;
  const double q = std::sqrt(std::max(ki * ki + ks * ks - 2.0 * ki * ks * std::cos(phi), 0.0));

  if (!params.layers.empty()) {
    const double db_fac = db_per_wavelength_factor();
    double top_rho = params.rho;
    double top_nu = params.nu;
    double top_delta = params.delta;
    for (const FluidLayer& lyr : params.layers) {
      if (lyr.thickness_m > 0.0) {
        top_rho = lyr.density_ratio;
        top_nu = lyr.speed / c;
        top_delta = lyr.attenuation / db_fac;
        break;
      }
    }
    const cd a_p = smith_divide(cd{top_nu, 0.0}, cd{1.0, top_delta});
    const cd v_i = bottom_reflection_jr(ti, freq, c, params);
    const cd v_s = bottom_reflection_jr(ts, freq, c, params);
    const cd t_prod = (cd{1.0, 0.0} + v_i) * (cd{1.0, 0.0} + v_s);
    const cd b_times_t = (top_rho * sti * sts) * (cd{1.0, 0.0} - v_i) * (cd{1.0, 0.0} - v_s);
    const double cos_prod = cti * cts * std::cos(phi);
    const cd term2_coef = cd{-1.0, 0.0} + smith_divide(cd{1.0, 0.0}, (a_p * a_p) * top_rho);
    const cd a_ww = 0.5 * ((1.0 - 1.0 / top_rho) * (t_prod * cos_prod - b_times_t) + term2_coef * t_prod);
    const double k2 = k * k;
    return {(k2 * k2) * std::norm(a_ww), q};
  }

  const cd kap = cd{1.0, params.delta} / params.nu;
  const cd k2sq = (k * kap) * (k * kap);
  const double b1i = k * sti;
  const double b1s = k * sts;
  const cd b2i = vertical_wavenumber(k2sq, ki);
  const cd b2s = vertical_wavenumber(k2sq, ks);
  const cd v = bottom_reflection_jr(ti, freq, c, params);
  const cd t = cd{1.0, 0.0} + v;
  const cd g = b1i * (cd{1.0, 0.0} - v);
  const double q_dot_ki = ki * ks * std::cos(phi) - ki * ki;
  const cd rhs1 = cd{0.0, 1.0} * g * (1.0 - params.rho);
  const cd rhs2 = t * (cd{b1i * b1i, 0.0} - (b2i * b2i) / params.rho - (1.0 - 1.0 / params.rho) * q_dot_ki);
  const cd num = rhs2 + (cd{0.0, 1.0} * b2s / params.rho) * rhs1;
  const cd den = cd{0.0, b1s} + cd{0.0, 1.0} * b2s / params.rho;
  const cd a = smith_divide(num, den);
  return {(b1s * b1s) * std::norm(a), q};
}

inline double integral_over_q2_prepared(double q_h, double q_z, double ch2, const KirchhoffEntry& entry) {
  const double a = entry.a;
  const double half = 0.5 * (q_z * q_z) * ch2;
  const double qh_safe = std::max(q_h, 1.0e-300);
  const double b = half / std::pow(qh_safe, 2.0 * a);
  if (!(b <= 1.0e12)) {
    return entry.g1 / (2.0 * a) * std::pow(std::max(half, 1.0e-300), -1.0 / a);
  }
  return eval_kirchhoff_integral(entry, b) / (qh_safe * qh_safe);
}

inline cd exp_slab_integral(cd mu, cd nu_exp, double d) {
  if (d == 0.0) return cd{0.0, 0.0};
  const bool swap = mu.real() < nu_exp.real();
  const cd hi = swap ? nu_exp : mu;
  const cd lo = swap ? mu : nu_exp;
  const cd diff = hi - lo;
  const cd z = diff * d;
  cd frac;
  if (std::abs(z) < 1.0e-6) {
    frac = d * (cd{1.0, 0.0} - 0.5 * z + (z * z) / 6.0);
  } else {
    frac = smith_divide(cd{1.0, 0.0} - std::exp(-z), diff);
  }
  return std::exp(-lo * d) * frac;
}

struct LayerMode {
  cd A;
  cd Btilde;
  cd beta;
  double d = 0.0;
};

void layered_field_modes_scalar(double theta, double k_w, double c_w, const bottom::SedimentLawParams& params,
                                std::vector<LayerMode>& modes_out, cd& v_b_out, cd& beta_b_out) {
  const double db_fac = db_per_wavelength_factor();
  const double cg = std::cos(theta);
  const double sg = std::sin(theta);
  const cd kap_b = cd{1.0, params.delta} / params.nu;
  const cd p_b = vertical_wavenumber(kap_b * kap_b, cg);
  const std::size_t n_layers = params.layers.size();

  std::vector<std::pair<cd, cd>> pairs(n_layers + 1);
  std::vector<cd> p_list(n_layers);
  cd U{params.rho, 0.0};
  cd W = p_b;
  pairs[n_layers] = {U, W};

  for (std::size_t idx = n_layers; idx > 0; --idx) {
    const std::size_t j = idx - 1;
    const FluidLayer& lyr = params.layers[j];
    const double d = lyr.thickness_m;
    const double nu_j = lyr.speed / c_w;
    const double del_j = lyr.attenuation / db_fac;
    const cd kap_j = cd{1.0, del_j} / nu_j;
    const cd p_j = vertical_wavenumber(kap_j * kap_j, cg);
    p_list[j] = p_j;
    if (d == 0.0) {
      pairs[j] = {U, W};
      continue;
    }
    const double m_j = lyr.density_ratio;
    const cd phi = (k_w * d) * p_j;
    const cd E = std::exp(cd{-2.0 * phi.imag(), 2.0 * phi.real()});
    const cd one_plus_E = cd{1.0, 0.0} + E;
    const cd one_minus_E = cd{1.0, 0.0} - E;
    cd q_over_p;
    if (std::abs(phi) < 1.0e-6) {
      const cd i_phi{-phi.imag(), phi.real()};
      q_over_p = (k_w * d) * (cd{0.0, -2.0} * (cd{1.0, 0.0} + i_phi - (2.0 / 3.0) * (phi * phi)));
    } else {
      q_over_p = smith_divide(one_minus_E, p_j);
    }
    const cd U_next = U * one_plus_E + (m_j * W) * q_over_p;
    const cd W_next = W * one_plus_E + (p_j / m_j) * (U * one_minus_E);
    const double scale = std::max(std::abs(U_next), std::abs(W_next));
    if (scale > 0.0) {
      U = U_next / scale;
      W = W_next / scale;
    } else {
      U = U_next;
      W = W_next;
    }
    pairs[j] = {U, W};
  }

  const auto [U0, W0] = pairs[0];
  cd v_top = smith_divide(2.0 * U0 * sg, U0 * sg + W0);
  modes_out.resize(n_layers);
  for (std::size_t j = 0; j < n_layers; ++j) {
    const FluidLayer& lyr = params.layers[j];
    const double d = lyr.thickness_m;
    const cd p_j = p_list[j];
    const cd beta_j = k_w * p_j;
    if (d == 0.0) {
      modes_out[j] = {v_top, cd{0.0, 0.0}, beta_j, 0.0};
      continue;
    }
    const double m_j = lyr.density_ratio;
    const auto [Uj, Wj] = pairs[j + 1];
    const cd r_bot = smith_divide(p_j * Uj - m_j * Wj, p_j * Uj + m_j * Wj);
    const cd ibd{-beta_j.imag() * d, beta_j.real() * d};
    const cd exp_half = std::exp(ibd);
    const cd E = exp_half * exp_half;
    const cd A_j = smith_divide(v_top, cd{1.0, 0.0} + r_bot * E);
    const cd Bt_j = A_j * r_bot * exp_half;
    v_top = A_j * exp_half + Bt_j;
    modes_out[j] = {A_j, Bt_j, beta_j, d};
  }
  v_b_out = v_top;
  beta_b_out = k_w * p_b;
}

double layered_volume_stockhausen_scalar(double ti, double ts, double freq, double c_w,
                                         const bottom::SedimentLawParams& params) {
  const double db_fac = db_per_wavelength_factor();
  const double k_w = kTwoPi * freq / c_w;
  std::vector<LayerMode> modes_i, modes_s;
  cd v_bi, beta_bi, v_bs, beta_bs;
  layered_field_modes_scalar(ti, k_w, c_w, params, modes_i, v_bi, beta_bi);
  layered_field_modes_scalar(ts, k_w, c_w, params, modes_s, v_bs, beta_bs);

  struct QuadTerm {
    cd coef;
    cd mu;
    cd nu;
  };
  const auto make_quad = [](const LayerMode& m) -> std::array<QuadTerm, 4> {
    const double b_im = m.beta.imag();
    const double b_re = m.beta.real();
    return {{
        {cd{std::norm(m.A), 0.0}, cd{2.0 * b_im, 0.0}, cd{0.0, 0.0}},
        {cd{std::norm(m.Btilde), 0.0}, cd{0.0, 0.0}, cd{2.0 * b_im, 0.0}},
        {m.A * std::conj(m.Btilde), cd{b_im, -b_re}, cd{b_im, b_re}},
        {std::conj(m.A) * m.Btilde, cd{b_im, b_re}, cd{b_im, -b_re}},
    }};
  };

  double total = 0.0;
  for (std::size_t j = 0; j < params.layers.size(); ++j) {
    if (modes_i[j].d == 0.0) continue;
    const FluidLayer& lyr = params.layers[j];
    const double nu_j = lyr.speed / c_w;
    const double del_j = lyr.attenuation / db_fac;
    double s2_j = params.sigma2;
    if (j < params.layer_sigma2.size() && std::isfinite(params.layer_sigma2[j])) s2_j = params.layer_sigma2[j];
    const double sig_vol_j = s2_j * db_per_neper() * k_w * del_j / nu_j;
    if (sig_vol_j == 0.0) continue;

    const auto qi = make_quad(modes_i[j]);
    const auto qs = make_quad(modes_s[j]);
    cd layer_int{0.0, 0.0};
    for (const auto& ti_q : qi) {
      for (const auto& ts_q : qs) {
        layer_int += (ti_q.coef * ts_q.coef) * exp_slab_integral(ti_q.mu + ts_q.mu, ti_q.nu + ts_q.nu, modes_i[j].d);
      }
    }
    total += (sig_vol_j / (lyr.density_ratio * lyr.density_ratio)) * layer_int.real();
  }

  const double sig_vol_b = params.sigma2 * db_per_neper() * k_w * params.delta / params.nu;
  const double decay_b = 2.0 * (beta_bi.imag() + beta_bs.imag());
  if (decay_b > 0.0) {
    total += sig_vol_b * std::norm(v_bi) * std::norm(v_bs) / (params.rho * params.rho * std::max(decay_b, 1.0e-300));
  }
  return total;
}

inline double through_interface_scalar(double ti, double ts, double k, double freq, double c,
                                       const bottom::SedimentLawParams& params, double sigma_vol) {
  const cd kap = cd{1.0, params.delta} / params.nu;
  const cd k2sq = (k * kap) * (k * kap);
  const cd b2i = vertical_wavenumber(k2sq, k * std::cos(ti));
  const cd b2s = vertical_wavenumber(k2sq, k * std::cos(ts));
  FluidBottom fb;
  fb.speed = params.nu * c;
  fb.density = params.rho;
  fb.attenuation = params.delta * db_per_wavelength_factor();
  fb.water_density = 1.0;
  fb.legacy_phase = true;
  (void)freq;
  const cd t_in = cd{1.0, 0.0} + sonar::sim::rayleigh_reflection(ti, c, fb);
  const cd t_out = cd{1.0, 0.0} + sonar::sim::rayleigh_reflection(ts, c, fb);
  const double decay = 2.0 * (b2i.imag() + b2s.imag());
  if (!(decay > 0.0)) return 0.0;
  return sigma_vol * std::norm(t_in) * std::norm(t_out) / (params.rho * params.rho * std::max(decay, 1.0e-300));
}

inline void check_spectral_3d_params(const bottom::SedimentLawParams& p) {
  if (!std::isfinite(p.rho_rk) || p.rho_rk < -1.0 || p.rho_rk > 1.0) {
    throw std::invalid_argument("spectral_3d: rho_rk must lie in [-1, 1]");
  }
  if (!std::isfinite(p.anisotropy_z) || !(p.anisotropy_z > 0.0)) {
    throw std::invalid_argument("spectral_3d: anisotropy_z must be > 0");
  }
  if (!std::isfinite(p.cutoff_k0) || !(p.cutoff_k0 >= 0.0)) {
    throw std::invalid_argument("spectral_3d: cutoff_k0 must be >= 0");
  }
}

inline double spectral_3d_cross_section_scalar(double ti, double ts, double phi, double k,
                                               const bottom::SedimentLawParams& p) {
  const cd kap = cd{1.0, p.delta} / p.nu;
  const cd kappa2 = kap * kap;
  const double cti = std::cos(ti), cts = std::cos(ts);
  const cd p_i = vertical_wavenumber(kappa2, cti);
  const cd p_s = vertical_wavenumber(kappa2, cts);
  const double dk_h2 = (k * k) * std::max(cti * cti + cts * cts - 2.0 * cti * cts * std::cos(phi), 0.0);
  const double dk_z = k * (p_i + p_s).real();
  const double az_dkz = p.anisotropy_z * dk_z;
  const double dk_eff2 = dk_h2 + az_dkz * az_dkz + p.cutoff_k0 * p.cutoff_k0;
  const double w_rr =
      dk_eff2 > 0.0 ? p.anisotropy_z * p.w3 / std::pow(std::sqrt(std::max(dk_eff2, 1.0e-300)), p.gamma3) : 0.0;
  const cd d_dipole = cd{cti * cts * std::cos(phi), 0.0} - p_i * p_s;
  const double mu_abs = std::abs(p.mu);
  const double abs_kap2 = std::abs(kappa2);
  const double quad = (mu_abs * mu_abs) * (abs_kap2 * abs_kap2) +
                      2.0 * p.rho_rk * mu_abs * (kappa2 * std::conj(d_dipole)).real() + std::norm(d_dipole);
  const double k2 = k * k;
  return 0.5 * kPi * (k2 * k2) * std::max(quad, 0.0) * w_rr;
}

inline double wj98_volume_cross_section_scalar(double ti, double ts, double phi, double k,
                                               const bottom::SedimentLawParams& p) {
  const cd kap = cd{1.0, p.delta} / p.nu;
  const cd kappa2 = kap * kap;
  const double cti = std::cos(ti), cts = std::cos(ts);
  const cd p_i = vertical_wavenumber(kappa2, cti);
  const cd p_s = vertical_wavenumber(kappa2, cts);
  const double dt2 = 0.25 * std::max(cti * cti + cts * cts - 2.0 * cti * cts * std::cos(phi), 0.0);
  const double re_sum = (p_i + p_s).real();
  const double dk = k * std::sqrt(std::abs(4.0 * dt2 + re_sum * re_sum));
  const cd bracket = p.mu * kappa2 + cd{cti * cts * std::cos(phi), 0.0} - p_i * p_s;
  const double k2 = k * k;
  return 0.5 * kPi * (k2 * k2) * std::norm(bracket) * power_law(dk, p.w3, p.gamma3);
}

enum class SlopeAvgKind { None, Isotropic2D, Book1D };
enum class ShadowKind { None, Wagner };

SlopeAvgKind parse_slope_average(const std::string& s, bool allow_none = false) {
  if (allow_none && (s.empty() || s == "none")) return SlopeAvgKind::None;
  if (s == "isotropic_2d") return SlopeAvgKind::Isotropic2D;
  if (s == "book_1d") return SlopeAvgKind::Book1D;
  throw std::invalid_argument("unknown slope_average '" + s + "' (expected 'isotropic_2d' or 'book_1d')");
}

ShadowKind parse_shadowing(const std::string& s) {
  if (s == "wagner") return ShadowKind::Wagner;
  if (s == "none") return ShadowKind::None;
  throw std::invalid_argument("unknown shadowing '" + s + "' (expected 'wagner' or 'none')");
}

template <typename Fn>
double slope_average_eval(const Fn& fn, double ti, double ts, double phi, double slope, const std::vector<double>& x,
                          const std::vector<double>& w, SlopeAvgKind mode, bool bisector) {
  const std::size_t n = x.size();
  double total = 0.0;
  if (mode == SlopeAvgKind::Book1D) {
    const double cp = std::cos(phi);
    for (std::size_t u = 0; u < n; ++u) {
      const double delta = std::atan(slope * x[u]);
      const double li = ti + delta;
      const double ls = ts - delta * cp;
      if (li > 0.0 && ls > 0.0) {
        total += w[u] * fn(std::clamp(li, 1.0e-6, 0.5 * kPi), std::clamp(ls, 1.0e-6, 0.5 * kPi), phi);
      }
    }
    return total;
  }
  if (bisector) {
    const double ch = std::cos(0.5 * phi);
    const double sh = std::sin(0.5 * phi);
    for (std::size_t u = 0; u < n; ++u) {
      for (std::size_t v = 0; v < n; ++v) {
        const double li = ti + std::atan(slope * (x[u] * ch - x[v] * sh));
        const double ls = ts - std::atan(slope * (x[u] * ch + x[v] * sh));
        if (li > 0.0 && ls > 0.0) {
          total += w[u] * w[v] * fn(std::clamp(li, 1.0e-6, 0.5 * kPi), std::clamp(ls, 1.0e-6, 0.5 * kPi), phi);
        }
      }
    }
    return total;
  }
  const double cp = std::cos(phi);
  const double sp = std::sin(phi);
  for (std::size_t u = 0; u < n; ++u) {
    const double atan_u = std::atan(slope * x[u]);
    for (std::size_t v = 0; v < n; ++v) {
      const double li = ti + atan_u;
      const double ls = ts - std::atan(slope * (x[u] * cp + x[v] * sp));
      if (li > 0.0 && ls > 0.0) {
        total += w[u] * w[v] * fn(std::clamp(li, 1.0e-6, 0.5 * kPi), std::clamp(ls, 1.0e-6, 0.5 * kPi), phi);
      }
    }
  }
  return total;
}

// Prepared seafloor evaluator pre-fetching Kirchhoff spline & quadrature tables once before loops / OpenMP threads.
struct PreparedBottomLaw {
  enum class RoughKind { None, Lambert, Perturbation, Kirchhoff, SmallSlope, Composite, Combined, WJ98 };
  enum class VolKind { None, Stockhausen, WJ98, Spectral3D };

  bottom::SedimentLawParams params;
  double freq = 0.0;
  double c = 0.0;
  double k = 0.0;
  RoughKind rough = RoughKind::SmallSlope;
  VolKind vol = VolKind::Stockhausen;
  ShadowKind rough_shadow = ShadowKind::Wagner;
  SlopeAvgKind rough_slope_avg = SlopeAvgKind::Isotropic2D;
  ShadowKind vol_shadow = ShadowKind::Wagner;
  SlopeAvgKind vol_slope_avg = SlopeAvgKind::None;
  double slope = 0.0;
  double kc = 0.0;
  double ch2 = 0.0;
  const KirchhoffEntry* kirchhoff = nullptr;
  std::vector<double> gx;
  std::vector<double> gw;

  PreparedBottomLaw(double freq_in, double c_in, const bottom::SedimentLawParams& p_in,
                    const std::string& roughness_model, const std::string& volume_model, const std::string& shadowing,
                    const std::string& slope_average, double small_scale_kh)
      : params(p_in), freq(freq_in), c(c_in), k(kTwoPi * freq_in / c_in) {
    if (!(freq > 0.0 && std::isfinite(freq) && c > 0.0 && std::isfinite(c))) {
      throw std::invalid_argument("bottom_strength: frequency and sound_speed must be finite and > 0");
    }
    if (!slope_average.empty()) parse_slope_average(slope_average, /*allow_none=*/true);

    if (roughness_model == "none") {
      rough = RoughKind::None;
    } else if (roughness_model == "lambert") {
      rough = RoughKind::Lambert;
    } else if (roughness_model == "perturbation") {
      rough = RoughKind::Perturbation;
    } else if (roughness_model == "kirchhoff") {
      rough = RoughKind::Kirchhoff;
    } else if (roughness_model == "small_slope") {
      rough = RoughKind::SmallSlope;
    } else if (roughness_model == "composite") {
      rough = RoughKind::Composite;
    } else if (roughness_model == "combined") {
      rough = RoughKind::Combined;
    } else if (roughness_model == "williams_jackson_1998") {
      rough = RoughKind::WJ98;
    } else {
      throw std::invalid_argument("unknown roughness_model '" + roughness_model + "'");
    }

    if (!shadowing.empty()) {
      const ShadowKind sk = parse_shadowing(shadowing);
      if (sk != ShadowKind::None &&
          (rough == RoughKind::Perturbation || rough == RoughKind::Kirchhoff || rough == RoughKind::SmallSlope ||
           rough == RoughKind::WJ98)) {
        throw std::invalid_argument("roughness_model '" + roughness_model + "' does not carry shadowing");
      }
      rough_shadow = sk;
      vol_shadow = sk;
    }

    if (rough == RoughKind::Composite || rough == RoughKind::Combined) {
      rough_slope_avg = slope_average.empty() ? SlopeAvgKind::Isotropic2D : parse_slope_average(slope_average, false);
    }

    const std::string eff_vol =
        volume_model.empty() ? (rough == RoughKind::Lambert ? "none" : "stockhausen") : volume_model;
    if (eff_vol == "none") {
      vol = VolKind::None;
    } else if (eff_vol == "stockhausen") {
      vol = VolKind::Stockhausen;
    } else if (eff_vol == "williams_jackson_1998") {
      vol = VolKind::WJ98;
    } else if (eff_vol == "spectral_3d") {
      vol = VolKind::Spectral3D;
      check_spectral_3d_params(params);
      vol_slope_avg = parse_slope_average(slope_average, /*allow_none=*/true);
    } else {
      throw std::invalid_argument("unknown volume_model '" + eff_vol + "'");
    }

    if (rough == RoughKind::Kirchhoff || rough == RoughKind::SmallSlope || rough == RoughKind::Combined ||
        rough == RoughKind::WJ98) {
      const auto [c_val, a_val] = bottom::structure_constant(params.w2, params.gamma2);
      ch2 = c_val;
      kirchhoff = &get_kirchhoff_entry(a_val);
    }
    if (rough == RoughKind::Composite || rough == RoughKind::Combined ||
        (vol == VolKind::Spectral3D && vol_slope_avg != SlopeAvgKind::None)) {
      const auto [sl, kc_val] = bottom::large_scale_slope(freq, c, params.w2, params.gamma2, small_scale_kh);
      slope = sl;
      kc = kc_val;
      hermegauss_nodes(12, gx, gw);
    }
  }

  double kirchhoff_raw(double ti, double ts, double phi) const {
    const double cti = std::cos(ti), cts = std::cos(ts);
    const double q_h = k * std::sqrt(std::max(cti * cti + cts * cts - 2.0 * cti * cts * std::cos(phi), 0.0));
    const double q_z = k * (std::sin(ti) + std::sin(ts));
    if (!(q_z > 0.0)) return 0.0;
    const double q2 = q_h * q_h + q_z * q_z;
    const double facet_g = std::asin(std::clamp(std::sqrt(q2) / (2.0 * k), 0.0, 1.0));
    const cd v = bottom_reflection_jr(facet_g, freq, c, params);
    const double ratio = q2 / q_z;
    return std::norm(v) / (8.0 * kPi) * (ratio * ratio) * integral_over_q2_prepared(q_h, q_z, ch2, *kirchhoff);
  }

  double small_slope_raw(double ti, double ts, double phi) const {
    const double q_z = k * (std::sin(ti) + std::sin(ts));
    if (!(q_z > 0.0)) return 0.0;
    const auto [factor, q_h] = perturbation_factor_scalar(ti, ts, phi, k, freq, c, params);
    return factor * integral_over_q2_prepared(q_h, q_z, ch2, *kirchhoff) / (2.0 * kPi * (q_z * q_z));
  }

  double eval_roughness(double ti, double ts, double phi) const {
    switch (rough) {
      case RoughKind::None:
        return 0.0;
      case RoughKind::Lambert:
        return bottom::lambert_strength(ti, ts, params.mu_db);
      case RoughKind::Perturbation: {
        const auto [factor, q] = perturbation_factor_scalar(ti, ts, phi, k, freq, c, params);
        return factor * power_law(q, params.w2, params.gamma2);
      }
      case RoughKind::Kirchhoff:
        return kirchhoff_raw(ti, ts, phi);
      case RoughKind::SmallSlope:
        return small_slope_raw(ti, ts, phi);
      case RoughKind::Composite: {
        const auto fn = [&](double li, double ls, double ph) {
          const auto [factor, q] = perturbation_factor_scalar(li, ls, ph, k, freq, c, params);
          return q >= kc ? factor * power_law(q, params.w2, params.gamma2) : 0.0;
        };
        const double avg = slope_average_eval(fn, ti, ts, phi, slope, gx, gw, rough_slope_avg, /*bisector=*/false);
        return rough_shadow == ShadowKind::None
                   ? avg
                   : avg * bottom::wagner_bistatic_shadowing(ti, ts, phi, std::sqrt(2.0) * slope);
      }
      case RoughKind::Combined: {
        const auto fn = [&](double li, double ls, double ph) { return small_slope_raw(li, ls, ph); };
        const double avg = slope_average_eval(fn, ti, ts, phi, slope, gx, gw, rough_slope_avg, /*bisector=*/false);
        return rough_shadow == ShadowKind::None
                   ? avg
                   : avg * bottom::wagner_bistatic_shadowing(ti, ts, phi, std::sqrt(2.0) * slope);
      }
      case RoughKind::WJ98: {
        const double sk = kirchhoff_raw(ti, ts, phi);
        const auto [factor, q_h] = perturbation_factor_scalar(ti, ts, phi, k, freq, c, params);
        const double sp = factor * power_law(q_h, params.w2, params.gamma2);
        if (!(sk > 0.0 && (sp > 0.0 || q_h == 0.0))) return 0.0;
        if (!(q_h > 0.0)) return sk;
        return 1.0 / std::sqrt(1.0 / (sk * sk) + 1.0 / (sp * sp));
      }
    }
    return 0.0;
  }

  double eval_volume(double ti, double ts, double phi) const {
    switch (vol) {
      case VolKind::None:
        return 0.0;
      case VolKind::Stockhausen: {
        if (!params.layers.empty()) return layered_volume_stockhausen_scalar(ti, ts, freq, c, params);
        const double sigma_vol = params.sigma2 * db_per_neper() * k * params.delta / params.nu;
        return through_interface_scalar(ti, ts, k, freq, c, params, sigma_vol);
      }
      case VolKind::WJ98: {
        const double sv = wj98_volume_cross_section_scalar(ti, ts, phi, k, params);
        return through_interface_scalar(ti, ts, k, freq, c, params, sv);
      }
      case VolKind::Spectral3D: {
        const auto flat = [&](double li, double ls, double ph) {
          const double sv = spectral_3d_cross_section_scalar(li, ls, ph, k, params);
          return through_interface_scalar(li, ls, k, freq, c, params, sv);
        };
        if (vol_slope_avg == SlopeAvgKind::None) return flat(ti, ts, phi);
        const bool bisector = (vol_slope_avg == SlopeAvgKind::Isotropic2D);
        const double avg = slope_average_eval(flat, ti, ts, phi, slope, gx, gw, vol_slope_avg, bisector);
        return vol_shadow == ShadowKind::None
                   ? avg
                   : avg * bottom::wagner_bistatic_shadowing(ti, ts, phi, std::sqrt(2.0) * slope);
      }
    }
    return 0.0;
  }

  double eval(double ti, double ts, double phi) const { return eval_roughness(ti, ts, phi) + eval_volume(ti, ts, phi); }
};

// --- Sea-surface helpers (`surface.py`) ---------------------------------------------------------

inline double bubble_damping_constant(double freq) { return 2.55e-2 * std::pow(freq / 1.0e3, 1.0 / 3.0); }

inline double resonant_radius(double freq, double depth = 0.0) {
  const double pressure = kAtmosphere + kWaterDensity * kGravity * depth;
  return std::sqrt(3.0 * kAirGamma * pressure / kWaterDensity) / (kTwoPi * freq);
}

inline double hall_novarini_density(double r, double z, double wind) {
  if (!(r >= kBubbleRMin && r <= kBubbleRMax && z >= 0.0)) return 0.0;
  const double u = std::max(wind, 0.0);
  const double scale = u <= 7.5 ? 0.4 : (0.4 + 0.115 * (u - 7.5));
  const double r_ref = 54.4e-6 + 1.984e-6 * z;
  const double kappa = 4.37 + (z / 2.55) * (z / 2.55);
  const double ratio = r_ref / r;
  const double g = r <= r_ref ? (ratio * ratio * ratio * ratio) : std::pow(ratio, kappa);
  const double u13 = u / 13.0;
  return 1.6e10 * g * (u13 * u13 * u13) * std::exp(-z / scale);
}

double hall_novarini_depth_integral(double freq, double wind, double c) {
  const double u = std::max(wind, 0.0);
  if (u <= 0.0) return 0.0;
  const double scale = u <= 7.5 ? 0.4 : (0.4 + 0.115 * (u - 7.5));
  constexpr int kNz = 6001;
  const double z_max = 30.0 * scale;
  const double dz = z_max / static_cast<double>(kNz - 1);
  const double k = kTwoPi * freq / c;
  const double pref = 2.0 * (kPi * kPi) / k;
  double sum = 0.0;
  for (int i = 0; i < kNz; ++i) {
    const double z = static_cast<double>(i) * dz;
    const double a = resonant_radius(freq, z);
    const double beta = pref * (a * a) * hall_novarini_density(a, z, u);
    sum += (i == 0 || i == kNz - 1) ? 0.5 * beta : beta;
  }
  return sum * dz;
}

double dahl_1997_optical_depth_scalar(double wind, double freq) {
  const double u = std::max(wind, 0.0);
  if (u <= 0.0) return 0.0;
  constexpr std::array<double, 3> kFreqs = {26.5e3, 50.0e3, 70.0e3};
  constexpr std::array<double, 3> kA = {-6.16, -6.70, -5.75};
  constexpr std::array<double, 3> kB = {5.50, 6.40, 5.35};
  const double log_u = std::log10(u);
  const double log_f = std::log10(freq);
  std::array<double, 3> logs{};
  std::array<double, 3> log_freqs{};
  for (std::size_t i = 0; i < 3; ++i) {
    logs[i] = kA[i] + kB[i] * log_u;
    log_freqs[i] = std::log10(kFreqs[i]);
  }
  double level = 0.0;
  if (freq <= kFreqs[0]) {
    level = logs[0] + 0.8 * (log_f - log_freqs[0]);
  } else if (freq >= kFreqs[2]) {
    level = logs[2] + 0.8 * (log_f - log_freqs[2]);
  } else if (freq <= kFreqs[1]) {
    const double w = (log_f - log_freqs[0]) / (log_freqs[1] - log_freqs[0]);
    level = logs[0] + w * (logs[1] - logs[0]);
  } else {
    const double w = (log_f - log_freqs[1]) / (log_freqs[2] - log_freqs[1]);
    level = logs[1] + w * (logs[2] - logs[1]);
  }
  return std::pow(10.0, level);
}

double apl_1994_base_loss(double wind, double freq) {
  const double u = std::max(wind, 0.0);
  const double f = freq / 1.0e3;
  double base = 1.26e-3 * std::pow(std::max(u, 6.0), 1.57) * std::pow(f, 0.85);
  if (u < 6.0) {
    base = 1.26e-3 * std::pow(6.0, 1.57) * std::pow(f, 0.85) * std::exp(1.2 * (u - 6.0));
  }
  return base;
}

struct BubbleEffectiveMediumProfile {
  std::vector<double> z;
  std::vector<double> extinction;
  std::vector<double> phase_speed;
  double albedo = 0.0;

  void build(double freq, double wind, double c, int n_depth = 240, int n_radius = 1600) {
    const double u = std::max(wind, 0.0);
    const double scale = u <= 7.5 ? 0.4 : (0.4 + 0.115 * (u - 7.5));
    z.resize(static_cast<std::size_t>(n_depth));
    extinction.resize(static_cast<std::size_t>(n_depth));
    phase_speed.resize(static_cast<std::size_t>(n_depth));
    std::vector<double> scattering(static_cast<std::size_t>(n_depth), 0.0);

    const double z_max = 14.0 * scale;
    for (int iz = 0; iz < n_depth; ++iz) {
      z[static_cast<std::size_t>(iz)] = z_max * (static_cast<double>(iz) / static_cast<double>(n_depth - 1));
    }

    std::vector<double> radii(static_cast<std::size_t>(n_radius));
    const double log_rmin = std::log10(kBubbleRMin);
    const double log_rmax = std::log10(kBubbleRMax);
    for (int ir = 0; ir < n_radius; ++ir) {
      radii[static_cast<std::size_t>(ir)] =
          std::pow(10.0, log_rmin + (log_rmax - log_rmin) * (static_cast<double>(ir) / static_cast<double>(n_radius - 1)));
    }

    const double w = kTwoPi * freq;
    const double k = w / c;
    for (int iz = 0; iz < n_depth; ++iz) {
      const double depth = z[static_cast<std::size_t>(iz)];
      cd int_fn{0.0, 0.0};
      double int_scat = 0.0;
      cd prev_fn{0.0, 0.0};
      double prev_scat = 0.0;
      for (int ir = 0; ir < n_radius; ++ir) {
        const double a = radii[static_cast<std::size_t>(ir)];
        const double p0 = kAtmosphere + kWaterDensity * kGravity * depth + 2.0 * kSurfaceTension / a;
        const double x = kAirDiffusivity / (w * a * a);
        const cd root = std::sqrt(cd{0.0, 1.0 / x});
        const cd coth_m1 = smith_divide(root, std::tanh(root)) - cd{1.0, 0.0};
        const cd phi = smith_divide(cd{3.0 * kAirGamma, 0.0},
                                    cd{1.0, 0.0} - cd{0.0, 3.0 * (kAirGamma - 1.0) * x} * coth_m1);
        const double w0_sq = p0 / (kWaterDensity * a * a) * (phi.real() - 2.0 * kSurfaceTension / (a * p0));
        const double b = 2.0 * kWaterViscosity / (kWaterDensity * a * a) +
                         p0 / (2.0 * kWaterDensity * a * a * w) * phi.imag() + (w * w * a) / (2.0 * c);
        const double n_val = hall_novarini_density(a, depth, u);
        const cd f_amp = smith_divide(cd{a * w * w, 0.0}, cd{w0_sq - w * w, 2.0 * b * w});
        const cd cur_fn = f_amp * n_val;
        const double cur_scat = std::norm(f_amp) * n_val;
        if (ir > 0) {
          const double da = a - radii[static_cast<std::size_t>(ir - 1)];
          int_fn += 0.5 * (prev_fn + cur_fn) * da;
          int_scat += 0.5 * (prev_scat + cur_scat) * da;
        }
        prev_fn = cur_fn;
        prev_scat = cur_scat;
      }
      const cd km = k * std::sqrt(cd{1.0, 0.0} + (4.0 * kPi / (k * k)) * int_fn);
      extinction[static_cast<std::size_t>(iz)] = 2.0 * std::abs(km.imag());
      scattering[static_cast<std::size_t>(iz)] = 4.0 * kPi * int_scat;
      phase_speed[static_cast<std::size_t>(iz)] = w / km.real();
    }

    double tot_ext = 0.0;
    double tot_scat = 0.0;
    for (int iz = 1; iz < n_depth; ++iz) {
      const auto i = static_cast<std::size_t>(iz);
      const double dz = z[i] - z[i - 1];
      tot_ext += 0.5 * (extinction[i - 1] + extinction[i]) * dz;
      tot_scat += 0.5 * (scattering[i - 1] + scattering[i]) * dz;
    }
    albedo = tot_ext > 0.0 ? (tot_scat / tot_ext) : 0.0;
  }

  double loss_db(double grazing, double c, bool screened) const {
    const double cos0 = std::cos(grazing);
    const std::size_t nz = z.size();
    std::vector<std::uint8_t> alive(nz, 0);
    std::vector<double> root(nz, 0.0);
    bool ok = true;
    for (std::size_t k = nz; k > 0; --k) {
      const std::size_t iz = k - 1;
      const double ratio = cos0 * phase_speed[iz] / c;
      const double arg = 1.0 - ratio * ratio;
      ok = ok && (arg > 0.0);
      alive[iz] = ok ? 1 : 0;
      root[iz] = ok ? std::sqrt(std::max(arg, 0.0)) : 0.0;
    }
    double tau = 0.0;
    for (std::size_t iz = 0; iz + 1 < nz; ++iz) {
      if (alive[iz + 1] != 0) {
        const double denom = std::max(root[iz + 1] + root[iz], 1.0e-12);
        const double step = 0.5 * (extinction[iz + 1] + extinction[iz]) * (z[iz + 1] - z[iz]) * 2.0 / denom;
        tau += step;
      }
    }
    tau *= 2.0;
    double kept = std::exp(-tau);
    if (screened) {
      const double m = std::max(std::sin(grazing), 1.0e-9);
      kept = kept + 0.5 * albedo * (1.0 - m * std::log1p(1.0 / m)) * (1.0 - kept);
    }
    return -10.0 * std::log10(std::max(kept, 1.0e-300));
  }
};

double ultrasonic_bubble_optical_depth(double wind, double freq, double c, const std::string& extinction) {
  if (extinction.empty() || extinction == "none") return 0.0;
  const double u = std::max(wind, 0.0);
  if (u <= 0.0) return 0.0;
  if (extinction == "hall_novarini") {
    const double a0 = resonant_radius(freq, 0.0);
    if (a0 >= kBubbleRMin) return hall_novarini_depth_integral(freq, u, c);
    const double scale = u <= 7.5 ? 0.4 : (0.4 + 0.115 * (u - 7.5));
    constexpr int kNz = 2001;
    const double z_max = 30.0 * scale;
    const double dz = z_max / static_cast<double>(kNz - 1);
    const double k = kTwoPi * freq / c;
    const double u13 = u / 13.0;
    const double u_fac = 1.6e10 * (u13 * u13 * u13);
    const double pref = 2.0 * (kPi * kPi) / k;
    double sum = 0.0;
    for (int i = 0; i < kNz; ++i) {
      const double z = static_cast<double>(i) * dz;
      const double a = resonant_radius(freq, z);
      const double r_ref = 54.4e-6 + 1.984e-6 * z;
      const double taper = std::exp(-std::max(kBubbleRMin / std::max(a, 1.0e-7) - 1.0, 0.0));
      const double ratio = r_ref / a;
      const double n_ext = u_fac * (ratio * ratio * ratio * ratio) * taper * std::exp(-z / scale);
      const double beta = pref * (a * a) * n_ext;
      sum += (i == 0 || i == kNz - 1) ? 0.5 * beta : beta;
    }
    return sum * dz;
  }
  return surface::bubble_layer_optical_depth(u, freq, c, extinction);
}

double mcdaniel_1993_omni_spectrum(double wavenumber, double wind) {
  const double k_m = std::max(wavenumber, 1.0e-4);
  const double u = std::max(wind, 0.0);
  if (u <= 1.0e-6) return 0.0;
  const double cd10 = (0.8 + 0.065 * std::min(u, 30.0)) * 1.0e-3;
  const double u_star_cms = std::max(std::sqrt(cd10) * u * 100.0, 0.2);
  const double g_cgs = kGravity * 100.0;
  const double tau_cgs = (kSurfaceTension * 1.0e3) / (g_cgs * (kWaterDensity * 1.0e-3));
  const double p_exp = std::min(std::max(5.0 - std::log10(u_star_cms), 1.5), 5.5);

  const auto capillary_m3 = [&](double k_rad_m) {
    const double k_cm = k_rad_m * 1.0e-2;
    const double num = 0.875 * std::pow(kTwoPi, p_exp - 1.0) * (1.0 + 3.0 * (k_cm * k_cm) * tau_cgs);
    const double den = std::pow(g_cgs, 0.5 * (p_exp - 1.0)) *
                       std::pow(std::max(k_cm + (k_cm * k_cm * k_cm) * tau_cgs, 1.0e-30), 0.5 * (p_exp + 1.0));
    const double w_pierson_cm3 = num / den;
    const double w_visc_cm3 = 7.04e-3 * (u_star_cms * u_star_cms * u_star_cms) / std::pow(std::max(k_cm, 1.0e-6), 9.0);
    return std::min(w_pierson_cm3, w_visc_cm3) * 1.0e-6;
  };

  constexpr double uc = 0.8;
  const double kp = kGravity / (1.2 * u * u);
  const double alpha_d = 0.006 * std::pow(uc, 0.55);
  constexpr double gamma_d = 1.7;
  const double s_d = 0.08 * (1.0 + 4.0 / (uc * uc * uc));

  const auto donelan_m3 = [&](double k_rad_m) {
    const double kr = std::max(k_rad_m, 1.0e-6);
    const double diff = std::sqrt(kr / kp) - 1.0;
    const double gamma_exp = std::exp(-(diff * diff) / (2.0 * s_d * s_d));
    const double kp_kr = kp / kr;
    return alpha_d * std::exp(-(kp_kr * kp_kr)) * std::pow(gamma_d, gamma_exp) / (std::pow(kr, 2.5) * std::sqrt(kp));
  };

  constexpr double k_join = 94.2;
  const double k_10kp = 10.0 * kp;
  const double w_cap = capillary_m3(k_m);
  if (k_10kp >= k_join) {
    const double kp_km = kp / k_m;
    return w_cap * std::exp(-(kp_km * kp_km));
  }
  if (k_m <= k_10kp) return donelan_m3(k_m);
  if (k_m >= k_join) return w_cap;
  const double w_at_10kp = donelan_m3(k_10kp);
  const double w_at_join = capillary_m3(k_join);
  const double q_slope = std::log(std::max(w_at_10kp, 1.0e-300) / std::max(w_at_join, 1.0e-300)) /
                         std::log(k_10kp / k_join);
  return w_at_join * std::pow(k_m / k_join, q_slope);
}

inline double bistatic_cox_munk_facets(double ti, double ts, double az, double s2) {
  const double c_lo = std::min(std::cos(ti), std::cos(ts));
  const double c_hi = std::max(std::cos(ti), std::cos(ts));
  const double s_lo = std::min(std::sin(ti), std::sin(ts));
  const double s_hi = std::max(std::sin(ti), std::sin(ts));
  const double qh2 = (c_hi - c_lo) * (c_hi - c_lo) + 2.0 * c_lo * c_hi * (1.0 - std::cos(az));
  const double qz = std::max(s_lo + s_hi, 1.0e-12);
  const double tan_tilt_sq = qh2 / (qz * qz);
  const double one_p = 1.0 + tan_tilt_sq;
  return (one_p * one_p) / (4.0 * kPi * s2) * std::exp(-tan_tilt_sq / s2);
}

inline double wagner_lambda_surface(double grazing, double s2) {
  const double v = std::max(std::tan(std::clamp(grazing, 1.0e-6, 0.5 * kPi - 1.0e-6)) /
                                std::sqrt(std::max(s2, 1.0e-12)),
                            1.0e-9);
  const double lam = 0.5 * (std::exp(-(v * v)) / (std::sqrt(kPi) * v) - std::erfc(v));
  return std::max(lam, 0.0);
}

inline double dahl_1999_bubble_from_beta(double ti, double ts, double beta_i, double damping) {
  if (!(beta_i > 0.0)) return 0.0;
  const double ti_b = std::max(ti, kMinGrazing);
  const double ts_b = std::max(ts, kMinGrazing);
  const double sin_lo = std::min(std::sin(ti_b), std::sin(ts_b));
  const double sin_hi = std::max(std::sin(ti_b), std::sin(ts_b));
  const double b_lo = beta_i / sin_hi;
  const double b_hi = beta_i / sin_lo;
  const double b_sum = b_lo + b_hi;
  const double delta = b_hi - b_lo;
  const double term1 = b_sum > 0.0 ? (-std::expm1(-2.0 * b_sum) / b_sum) : 2.0;
  const double term2 = std::exp(-2.0 * b_lo) * (delta > 0.0 ? (-std::expm1(-2.0 * delta) / delta) : 2.0);
  const double pref = (beta_i / (4.0 * kPi)) * (kBubbleReradiationDamping / damping);
  return pref * (term1 + term2);
}

enum class BistaticRuleKind { GeometricMean, MeanAngle };

BistaticRuleKind parse_bistatic_rule(const std::string& rule) {
  if (rule == "geometric_mean") return BistaticRuleKind::GeometricMean;
  if (rule == "mean_angle") return BistaticRuleKind::MeanAngle;
  throw std::invalid_argument("unknown bistatic_rule '" + rule + "' (expected 'geometric_mean' or 'mean_angle')");
}

template <typename MonoDbFn>
inline double eval_bistatic_rule(const MonoDbFn& mono_db, double ti, double ts, BistaticRuleKind rule) {
  if (rule == BistaticRuleKind::GeometricMean) {
    return std::pow(10.0, (mono_db(ti) + mono_db(ts)) / 20.0);
  }
  return std::pow(10.0, mono_db(0.5 * (ti + ts)) / 10.0);
}

// Prepared surface scattering evaluator (precomputes wind/frequency optical depths & constants once per call).
struct PreparedSurfaceLaw {
  enum class ModelKind { ChapmanHarris, KrausSurface, SearayBottom, BubbleLayerSurface, Dahl1999Bistatic, BraggCapillary };

  ModelKind model = ModelKind::ChapmanHarris;
  BistaticRuleKind rule = BistaticRuleKind::GeometricMean;
  bool capped = false;
  bool facet_attenuation = true;
  bool subtract_coherent = false;
  double wind = 0.0;
  double u = 0.0;
  double freq = 0.0;
  double c = 1500.0;
  double k = 0.0;
  double damping = 0.0;
  double beta_i = 0.0;
  double s2_total = 0.0;
  double s2_large = 0.0;
  double h_rms = 0.0;
  double energy_guard = 1.0;
  double bottom_type = 2.0;

  PreparedSurfaceLaw(double wind_in, double freq_in, double c_in, const std::string& model_str,
                     const std::string& extinction, const std::string& bistatic_rule, const std::string& cap,
                     bool facet_atten, bool sub_coh, double whitecap_onset, double bt_in)
      : facet_attenuation(facet_atten),
        subtract_coherent(sub_coh),
        wind(wind_in),
        u(std::max(wind_in, 0.0)),
        freq(freq_in),
        c(c_in),
        k(kTwoPi * freq_in / c_in),
        damping(bubble_damping_constant(freq_in)),
        s2_total(timespread::cox_munk_slope_variance(u)),
        h_rms(timespread::rms_wave_height(u)),
        bottom_type(bt_in) {
    if (model_str == "chapman_harris") {
      model = ModelKind::ChapmanHarris;
    } else if (model_str == "kraus_surface") {
      model = ModelKind::KrausSurface;
    } else if (model_str == "searay_bottom") {
      model = ModelKind::SearayBottom;
      if (!(bottom_type >= 1.0 && bottom_type <= 4.0)) {
        throw std::invalid_argument("searay_bottom: bottom_type must lie in [1, 4]");
      }
    } else if (model_str == "bubble_layer_surface") {
      model = ModelKind::BubbleLayerSurface;
    } else if (model_str == "dahl_1999_bistatic") {
      model = ModelKind::Dahl1999Bistatic;
    } else if (model_str == "bragg_capillary") {
      model = ModelKind::BraggCapillary;
    } else {
      throw std::invalid_argument("unknown surface reverberation model '" + model_str + "'");
    }

    if (model == ModelKind::ChapmanHarris || model == ModelKind::KrausSurface || model == ModelKind::SearayBottom ||
        model == ModelKind::BubbleLayerSurface) {
      rule = parse_bistatic_rule(bistatic_rule);
    }
    if (model == ModelKind::ChapmanHarris || model == ModelKind::KrausSurface) {
      if (cap.empty() || cap == "none") {
        capped = false;
      } else if (cap == "bubble_saturation") {
        capped = true;
      } else {
        throw std::invalid_argument("unknown surface cap '" + cap + "' (expected '' or 'bubble_saturation')");
      }
    }
    if (model == ModelKind::BubbleLayerSurface) {
      const std::string ext = extinction.empty() ? "dahl_1997" : extinction;
      beta_i = surface::bubble_layer_optical_depth(wind, freq, c, ext);
    } else if (model == ModelKind::Dahl1999Bistatic) {
      const std::string ext = extinction.empty() ? "dahl_1997" : extinction;
      beta_i = (ext == "none") ? 0.0 : surface::bubble_layer_optical_depth(u, freq, c, ext);
      const double a_ratio = kBubbleReradiationDamping / std::max(damping, 1.0e-12);
      energy_guard = a_ratio > 0.5 ? (a_ratio + 0.25 / a_ratio) : 1.0;
    } else if (model == ModelKind::BraggCapillary) {
      const std::string ext = extinction.empty() ? "hall_novarini" : extinction;
      s2_large = u > 0.0 ? timespread::dahl_1996_slope_variance(u) : 0.0;
      double w_whitecap = 0.0;
      if (u > 0.0) {
        if (whitecap_onset <= 0.0) {
          w_whitecap = 1.0;
        } else {
          const double rat = whitecap_onset / std::max(u, 1.0e-6);
          const double rat2 = rat * rat;
          w_whitecap = 1.0 / (1.0 + rat2 * rat2);
        }
      }
      beta_i = w_whitecap * ultrasonic_bubble_optical_depth(u, freq, c, ext);
    }
  }

  double bubble_layer_mono_db(double g) const {
    const double t_f = std::clamp(g, 1.0e-6, 0.5 * kPi);
    const double tan_i = 1.0 / std::tan(t_f);
    const double ti2 = tan_i * tan_i;
    double facets = ((1.0 + ti2) * (1.0 + ti2)) / (4.0 * kPi * s2_total) * std::exp(-ti2 / s2_total);
    const double t_b = std::max(g, kMinGrazing);
    const double sin_tb = std::sin(t_b);
    if (facet_attenuation) {
      facets *= std::exp(-2.0 * beta_i / sin_tb);
    }
    const double b = beta_i / sin_tb;
    const double level = kBubbleReradiationDamping * sin_tb / (8.0 * kPi * damping);
    const double bub = level * (8.0 * b * std::exp(-2.0 * b) - std::expm1(-4.0 * b));
    return 10.0 * std::log10(std::max(bub + facets, 1.0e-300));
  }

  double eval(double ti, double ts, double phi) const {
    switch (model) {
      case ModelKind::ChapmanHarris: {
        const auto mono = [&](double g) {
          const double val = surface::chapman_harris_db(g, wind, freq);
          return capped ? std::min(val, surface::bubble_saturation_db(g, freq)) : val;
        };
        return eval_bistatic_rule(mono, ti, ts, rule);
      }
      case ModelKind::KrausSurface: {
        const auto mono = [&](double g) {
          const double val = surface::kraus_surface_db(g, wind, freq);
          return capped ? std::min(val, surface::bubble_saturation_db(g, freq)) : val;
        };
        return eval_bistatic_rule(mono, ti, ts, rule);
      }
      case ModelKind::SearayBottom: {
        const auto mono = [&](double g) { return surface::searay_bottom_db(g, freq, bottom_type); };
        return eval_bistatic_rule(mono, ti, ts, rule);
      }
      case ModelKind::BubbleLayerSurface: {
        const auto mono = [&](double g) { return bubble_layer_mono_db(g); };
        return eval_bistatic_rule(mono, ti, ts, rule);
      }
      case ModelKind::Dahl1999Bistatic: {
        const double ti_f = std::clamp(ti, 1.0e-6, 0.5 * kPi);
        const double ts_f = std::clamp(ts, 1.0e-6, 0.5 * kPi);
        double sigma_r = bistatic_cox_munk_facets(ti_f, ts_f, phi, s2_total);
        if (subtract_coherent) {
          const double t_lo = std::min(ti_f, ts_f);
          const double t_hi = std::max(ti_f, ts_f);
          sigma_r /= (1.0 + wagner_lambda_surface(t_lo, s2_total) + wagner_lambda_surface(t_hi, s2_total));
        }
        double alpha_b = 1.0;
        double sigma_b = 0.0;
        if (beta_i > 0.0) {
          const double ti_b = std::max(ti, kMinGrazing);
          const double ts_b = std::max(ts, kMinGrazing);
          const double sin_lo = std::min(std::sin(ti_b), std::sin(ts_b));
          const double sin_hi = std::max(std::sin(ti_b), std::sin(ts_b));
          alpha_b = std::exp(-beta_i * (1.0 / sin_lo + 1.0 / sin_hi));
          sigma_b = dahl_1999_bubble_from_beta(ti_b, ts_b, beta_i, damping);
        }
        double total = alpha_b * sigma_r + sigma_b;
        if (subtract_coherent) {
          const double s_hi = std::max(std::sin(ti_f), std::sin(ts_f));
          const double s_lo = std::min(std::sin(ti_f), std::sin(ts_f));
          const double g_lo = 2.0 * k * h_rms * s_lo;
          const double g_hi = 2.0 * k * h_rms * s_hi;
          const double r2_max = std::max(std::exp(-(g_lo * g_lo)), std::exp(-(g_hi * g_hi)));
          total = (1.0 - r2_max) * total / energy_guard;
        }
        return total;
      }
      case ModelKind::BraggCapillary: {
        const double ti_f = std::clamp(ti, 1.0e-6, 0.5 * kPi);
        const double ts_f = std::clamp(ts, 1.0e-6, 0.5 * kPi);
        const double c_lo = std::min(std::cos(ti_f), std::cos(ts_f));
        const double c_hi = std::max(std::cos(ti_f), std::cos(ts_f));
        const double s_lo = std::min(std::sin(ti_f), std::sin(ts_f));
        const double s_hi = std::max(std::sin(ti_f), std::sin(ts_f));
        const double qh = k * std::sqrt((c_hi - c_lo) * (c_hi - c_lo) + 2.0 * c_lo * c_hi * (1.0 - std::cos(phi)));
        const double k_bragg = std::max(qh, 1.0e-3);
        const double w_omni = mcdaniel_1993_omni_spectrum(k_bragg, u);
        const double psi_2d = w_omni / (kTwoPi * k_bragg);

        const double sin2_lo = s_lo * s_lo, sin2_hi = s_hi * s_hi;
        const double cos2_lo = c_lo * c_lo, cos2_hi = c_hi * c_hi;
        const double sc_i = std::sin(ti_f) * std::cos(ti_f);
        const double sc_s = std::sin(ts_f) * std::cos(ts_f);
        const double sc_lo = std::min(sc_i, sc_s);
        const double sc_hi = std::max(sc_i, sc_s);
        const double t1 =
            s2_large * (0.5 * (sin2_lo * cos2_hi + sin2_hi * cos2_lo) - 2.0 * sc_lo * sc_hi * std::cos(phi) -
                        sin2_lo * sin2_hi);
        const double tilt_factor =
            std::max(sin2_lo * sin2_hi + t1 + 0.375 * (s2_large * s2_large) * cos2_lo * cos2_hi, 0.0);
        const double k2 = k * k;
        const double sigma_bragg = 4.0 * (k2 * k2) * tilt_factor * psi_2d;
        const double sigma_facet = bistatic_cox_munk_facets(ti_f, ts_f, phi, s2_total);

        double alpha_b = 1.0;
        double sigma_b = 0.0;
        if (beta_i > 0.0) {
          const double ti_b = std::max(ti, kMinGrazing);
          const double ts_b = std::max(ts, kMinGrazing);
          const double sin_lo = std::min(std::sin(ti_b), std::sin(ts_b));
          const double sin_hi = std::max(std::sin(ti_b), std::sin(ts_b));
          alpha_b = std::exp(-beta_i * (1.0 / sin_lo + 1.0 / sin_hi));
          sigma_b = dahl_1999_bubble_from_beta(ti_b, ts_b, beta_i, damping);
        }
        return alpha_b * (sigma_facet + sigma_bragg) + sigma_b;
      }
    }
    return 0.0;
  }
};

}  // namespace

// =================================================================================================
// 1. Seafloor scattering (`sonar::sim::bottom`)
// =================================================================================================

namespace bottom {

double lambert_strength(double ti, double ts, double mu_db) {
  return std::pow(10.0, mu_db / 10.0) * std::sin(ti) * std::sin(ts);
}

double perturbation_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params) {
  const double k = kTwoPi * freq / c;
  const auto [factor, q] = perturbation_factor_scalar(ti, ts, phi, k, freq, c, params);
  return factor * power_law(q, params.w2, params.gamma2);
}

std::pair<double, double> structure_constant(double w2, double gamma2) {
  if (!(gamma2 > 2.0 && gamma2 < 4.0)) {
    throw std::invalid_argument("the structure function of a power-law spectrum needs 2 < gamma2 < 4");
  }
  const double a = 0.5 * gamma2 - 1.0;
  const double ch2 = kTwoPi * w2 * std::tgamma(1.0 - a) / (std::pow(4.0, a) * a * std::tgamma(1.0 + a));
  return {ch2, a};
}

std::pair<double, double> large_scale_slope(double freq, double c, double w2, double gamma2, double small_scale_kh) {
  if (!(gamma2 > 2.0 && gamma2 < 4.0)) {
    throw std::invalid_argument("composite roughness needs 2 < gamma2 < 4");
  }
  const double k = kTwoPi * freq / c;
  const double kc =
      std::pow(kTwoPi * w2 * (k * k) / ((gamma2 - 2.0) * (small_scale_kh * small_scale_kh)), 1.0 / (gamma2 - 2.0));
  const double slope = std::sqrt(kPi * w2 * std::pow(kc, 4.0 - gamma2) / (4.0 - gamma2));
  return {slope, kc};
}

double kirchhoff_integral(double b, double a) {
  const KirchhoffEntry& entry = get_kirchhoff_entry(a);
  return eval_kirchhoff_integral(entry, b);
}

double kirchhoff_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params) {
  const PreparedBottomLaw prep(freq, c, params, "kirchhoff", "none", "", "", 0.5);
  return prep.kirchhoff_raw(ti, ts, phi);
}

double small_slope_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params) {
  const PreparedBottomLaw prep(freq, c, params, "small_slope", "none", "", "", 0.5);
  return prep.small_slope_raw(ti, ts, phi);
}

double wagner_backscatter_shadowing(double ti, double sigma_s, double cutoff) {
  const double v = ti > 0.0 ? (std::tan(std::min(ti, 0.5 * kPi)) / sigma_s) : 0.0;
  if (cutoff >= 0.0 && v > cutoff) return 1.0;
  return wagner_r_of_b_scalar(wagner_b_scalar(v));
}

double wagner_bistatic_shadowing(double ti, double ts, double phi, double sigma_s) {
  if (std::cos(phi) < 0.0) {
    return wagner_backscatter_shadowing(std::min(ti, ts), sigma_s);
  }
  const double vi = ti > 0.0 ? (std::tan(std::min(ti, 0.5 * kPi)) / sigma_s) : 0.0;
  const double vs = ts > 0.0 ? (std::tan(std::min(ts, 0.5 * kPi)) / sigma_s) : 0.0;
  return wagner_r_of_b_scalar(wagner_b_scalar(vi) + wagner_b_scalar(vs));
}

double composite_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                          double small_scale_kh, int slope_nodes, const std::string& shadowing,
                          const std::string& slope_average) {
  const SlopeAvgKind avg_kind = parse_slope_average(slope_average, false);
  const ShadowKind sh_kind = parse_shadowing(shadowing);
  const double k = kTwoPi * freq / c;
  const auto [slope, kc] = large_scale_slope(freq, c, params.w2, params.gamma2, small_scale_kh);
  std::vector<double> gx, gw;
  hermegauss_nodes(slope_nodes, gx, gw);
  const auto fn = [&](double li, double ls, double ph) {
    const auto [factor, q] = perturbation_factor_scalar(li, ls, ph, k, freq, c, params);
    return q >= kc ? factor * power_law(q, params.w2, params.gamma2) : 0.0;
  };
  const double avg = slope_average_eval(fn, ti, ts, phi, slope, gx, gw, avg_kind, /*bisector=*/false);
  return sh_kind == ShadowKind::None ? avg : avg * wagner_bistatic_shadowing(ti, ts, phi, std::sqrt(2.0) * slope);
}

double combined_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                         double small_scale_kh, int slope_nodes, const std::string& shadowing,
                         const std::string& slope_average) {
  const SlopeAvgKind avg_kind = parse_slope_average(slope_average, false);
  const ShadowKind sh_kind = parse_shadowing(shadowing);
  const PreparedBottomLaw prep(freq, c, params, "small_slope", "none", "", "", small_scale_kh);
  const auto [slope, _] = large_scale_slope(freq, c, params.w2, params.gamma2, small_scale_kh);
  std::vector<double> gx, gw;
  hermegauss_nodes(slope_nodes, gx, gw);
  const auto fn = [&](double li, double ls, double ph) { return prep.small_slope_raw(li, ls, ph); };
  const double avg = slope_average_eval(fn, ti, ts, phi, slope, gx, gw, avg_kind, /*bisector=*/false);
  return sh_kind == ShadowKind::None ? avg : avg * wagner_bistatic_shadowing(ti, ts, phi, std::sqrt(2.0) * slope);
}

double williams_jackson_1998_roughness(double ti, double ts, double phi, double freq, double c,
                                       const SedimentLawParams& params) {
  const PreparedBottomLaw prep(freq, c, params, "williams_jackson_1998", "none", "", "", 0.5);
  return prep.eval_roughness(ti, ts, phi);
}

double stockhausen_volume_strength(double ti, double ts, double freq, double c, const SedimentLawParams& params) {
  if (!params.layers.empty()) return layered_volume_stockhausen_scalar(ti, ts, freq, c, params);
  const double k = kTwoPi * freq / c;
  const double sigma_vol = params.sigma2 * db_per_neper() * k * params.delta / params.nu;
  return through_interface_scalar(ti, ts, k, freq, c, params, sigma_vol);
}

double williams_jackson_1998_volume(double ti, double ts, double phi, double freq, double c,
                                    const SedimentLawParams& params) {
  const double k = kTwoPi * freq / c;
  const double sv = wj98_volume_cross_section_scalar(ti, ts, phi, k, params);
  return through_interface_scalar(ti, ts, k, freq, c, params, sv);
}

double spectral_3d_volume(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                          const std::string& slope_avg_mode, double sigma_sL, const std::string& shadowing,
                          double small_scale_kh, int slope_nodes) {
  check_spectral_3d_params(params);
  const SlopeAvgKind avg_kind = parse_slope_average(slope_avg_mode, /*allow_none=*/true);
  const double k = kTwoPi * freq / c;
  const auto flat = [&](double li, double ls, double ph) {
    const double sv = spectral_3d_cross_section_scalar(li, ls, ph, k, params);
    return through_interface_scalar(li, ls, k, freq, c, params, sv);
  };
  if (avg_kind == SlopeAvgKind::None) return flat(ti, ts, phi);
  const ShadowKind sh_kind = parse_shadowing(shadowing);
  const double slope = (std::isfinite(sigma_sL) && sigma_sL >= 0.0)
                           ? sigma_sL
                           : large_scale_slope(freq, c, params.w2, params.gamma2, small_scale_kh).first;
  std::vector<double> gx, gw;
  hermegauss_nodes(slope_nodes, gx, gw);
  const bool bisector = (avg_kind == SlopeAvgKind::Isotropic2D);
  const double avg = slope_average_eval(flat, ti, ts, phi, slope, gx, gw, avg_kind, bisector);
  return sh_kind == ShadowKind::None ? avg : avg * wagner_bistatic_shadowing(ti, ts, phi, std::sqrt(2.0) * slope);
}

double bottom_strength(double ti, double ts, double phi, double freq, double c, const SedimentLawParams& params,
                       const std::string& roughness_model, const std::string& volume_model,
                       const std::string& shadowing, const std::string& slope_average, double small_scale_kh) {
  const PreparedBottomLaw prep(freq, c, params, roughness_model, volume_model, shadowing, slope_average,
                               small_scale_kh);
  return prep.eval(ti, ts, phi);
}

void bottom_strength_batch(const double* ti, std::int64_t n_ti, const double* ts, std::int64_t n_ts,
                           const double* phi, std::int64_t n_phi, std::int64_t n_out, double freq, double c,
                           const SedimentLawParams& params, const std::string& roughness_model,
                           const std::string& volume_model, const std::string& shadowing,
                           const std::string& slope_average, double small_scale_kh, double* out) {
  const PreparedBottomLaw prep(freq, c, params, roughness_model, volume_model, shadowing, slope_average,
                               small_scale_kh);
  if (n_out <= 0) return;
  const auto run_one = [&](std::int64_t i) {
    out[i] = prep.eval(ti[n_ti == 1 ? 0 : i], ts[n_ts == 1 ? 0 : i], phi[n_phi == 1 ? 0 : i]);
  };
  if (n_out < 512) {
    for (std::int64_t i = 0; i < n_out; ++i) run_one(i);
  } else {
    parallel_for_host(n_out, run_one);
  }
}

void spectral_3d_volume_batch(const double* ti, std::int64_t n_ti, const double* ts, std::int64_t n_ts,
                              const double* phi, std::int64_t n_phi, std::int64_t n_out, double freq, double c,
                              const SedimentLawParams& params, const std::string& slope_avg_mode, double sigma_sL,
                              const std::string& shadowing, double small_scale_kh, int slope_nodes, double* out) {
  check_spectral_3d_params(params);
  const SlopeAvgKind avg_kind = parse_slope_average(slope_avg_mode, /*allow_none=*/true);
  const ShadowKind sh_kind = avg_kind == SlopeAvgKind::None ? ShadowKind::None : parse_shadowing(shadowing);
  const double slope =
      avg_kind == SlopeAvgKind::None
          ? 0.0
          : ((std::isfinite(sigma_sL) && sigma_sL >= 0.0)
                 ? sigma_sL
                 : large_scale_slope(freq, c, params.w2, params.gamma2, small_scale_kh).first);
  std::vector<double> gx, gw;
  if (avg_kind != SlopeAvgKind::None) hermegauss_nodes(slope_nodes, gx, gw);
  const double k = kTwoPi * freq / c;
  if (n_out <= 0) return;

  const auto run_one = [&](std::int64_t i) {
    const double gi = ti[n_ti == 1 ? 0 : i];
    const double gs = ts[n_ts == 1 ? 0 : i];
    const double ph = phi[n_phi == 1 ? 0 : i];
    const auto flat = [&](double li, double ls, double p_az) {
      const double sv = spectral_3d_cross_section_scalar(li, ls, p_az, k, params);
      return through_interface_scalar(li, ls, k, freq, c, params, sv);
    };
    if (avg_kind == SlopeAvgKind::None) {
      out[i] = flat(gi, gs, ph);
      return;
    }
    const bool bisector = (avg_kind == SlopeAvgKind::Isotropic2D);
    const double avg = slope_average_eval(flat, gi, gs, ph, slope, gx, gw, avg_kind, bisector);
    out[i] =
        sh_kind == ShadowKind::None ? avg : avg * wagner_bistatic_shadowing(gi, gs, ph, std::sqrt(2.0) * slope);
  };
  if (n_out < 256) {
    for (std::int64_t i = 0; i < n_out; ++i) run_one(i);
  } else {
    parallel_for_host(n_out, run_one);
  }
}

}  // namespace bottom

// =================================================================================================
// 2. Sea-surface loss & scattering (`sonar::sim::surface`)
// =================================================================================================

namespace surface {

double chapman_harris_db(double grazing, double wind, double freq) {
  const double theta = std::max(grazing, 1.0e-3) * kDegPerRad;
  const double v = std::max(wind, 0.1) * kKnotsPerMs;
  const double beta = 158.0 * std::pow(v * std::pow(freq, 1.0 / 3.0), -0.58);
  return 3.3 * beta * std::log10(theta / 30.0) - 42.4 * std::log10(beta) + 2.6;
}

double kraus_surface_db(double grazing, double wind, double freq) {
  const double t = std::clamp(grazing, 1.0e-3, kKrausMaxGrazing);
  const double v = std::max(wind, 0.0) * kKnotsPerMs;
  const double f = freq / 1.0e3;
  const double b =
      4.0 * (v + 2.0) / (v + 1.0) + (2.5 * std::pow(f + 0.1, -1.0 / 3.0) - 4.0) * std::pow(std::cos(t), 0.125);
  return 10.0 * (-5.05 + 2.0 * std::log10(1.0 + v) + (v / 150.0) * std::log10(f + 0.1) + b * std::log10(std::tan(t)));
}

double searay_bottom_db(double grazing, double freq, double bottom_type) {
  if (!(bottom_type >= 1.0 && bottom_type <= 4.0)) {
    throw std::invalid_argument("bottom type must be mud, sand, gravel, rock or a number from 1 to 4");
  }
  const double t = std::clamp(grazing, 1.0e-3, 0.5 * kPi - 1.0e-6);
  const double f = freq / 1.0e3;
  const double tan_t = std::tan(t);
  const double diff = bottom_type - 1.75;
  const double g = 1.0 + 125.0 * std::exp(-2.64 * (diff * diff) - (50.0 / bottom_type) / (tan_t * tan_t));
  const double b = g * std::pow(std::sin(t) + 0.19, bottom_type * std::pow(std::cos(t), 16.0));
  return 10.0 * std::log10(3.03 * b * std::pow(f, 3.2 - 0.8 * bottom_type) *
                               std::pow(10.0, 2.8 * bottom_type - 12.0) +
                           std::pow(10.0, -4.42));
}

double searay_bottom_db(double grazing, double freq, const std::string& bottom_type) {
  if (bottom_type == "mud") return searay_bottom_db(grazing, freq, 1.0);
  if (bottom_type == "sand") return searay_bottom_db(grazing, freq, 2.0);
  if (bottom_type == "gravel") return searay_bottom_db(grazing, freq, 3.0);
  if (bottom_type == "rock") return searay_bottom_db(grazing, freq, 4.0);
  throw std::invalid_argument("unknown bottom_type '" + bottom_type + "'");
}

double bubble_saturation_db(double grazing, double freq) {
  const double t = std::max(grazing, kMinGrazing);
  return 10.0 * std::log10(kBubbleReradiationDamping * std::sin(t) / (8.0 * kPi * bubble_damping_constant(freq)));
}

double empirical_surface_strength(double ti, double ts, const std::string& model, double wind, double freq,
                                  const std::string& bistatic_rule, const std::string& cap) {
  if (model != "chapman_harris" && model != "kraus_surface") {
    throw std::invalid_argument("unknown empirical surface law '" + model + "'");
  }
  const PreparedSurfaceLaw prep(wind, freq, 1500.0, model, "", bistatic_rule, cap, true, false, 3.5, 2.0);
  return prep.eval(ti, ts, kPi);
}

double searay_bottom_strength(double ti, double ts, double freq, double bottom_type, const std::string& bistatic_rule) {
  const PreparedSurfaceLaw prep(0.0, freq, 1500.0, "searay_bottom", "", bistatic_rule, "", true, false, 3.5,
                                bottom_type);
  return prep.eval(ti, ts, kPi);
}

double bubble_layer_optical_depth(double wind, double freq, double c, const std::string& extinction_model) {
  if (extinction_model == "dahl_1997") return dahl_1997_optical_depth_scalar(wind, freq);
  if (extinction_model == "apl_1994") {
    return apl_1994_base_loss(wind, freq) * std::log(10.0) / 20.0;
  }
  if (extinction_model == "hall_novarini") return hall_novarini_depth_integral(freq, wind, c);
  throw std::invalid_argument("unknown extinction_model '" + extinction_model + "'");
}

double bubble_loss_db(double grazing, double wind, double freq, double c, const std::string& model) {
  double out = 0.0;
  bubble_loss_db_batch(&grazing, 1, wind, freq, c, model, &out);
  return out;
}

void bubble_loss_db_batch(const double* grazing, std::int64_t n, double wind, double freq, double c,
                          const std::string& model, double* out) {
  if (model == "hall_novarini") {
    const double factor = (10.0 / std::log(10.0)) * 2.0 * hall_novarini_depth_integral(freq, wind, c);
    for (std::int64_t i = 0; i < n; ++i) out[i] = factor / std::sin(std::max(grazing[i], kMinGrazing));
    return;
  }
  if (model == "apl_1994") {
    const double base = apl_1994_base_loss(wind, freq);
    for (std::int64_t i = 0; i < n; ++i) out[i] = base / std::sin(std::max(grazing[i], kMinGrazing));
    return;
  }
  if (model == "dahl_1997") {
    const double factor = (10.0 / std::log(10.0)) * 2.0 * dahl_1997_optical_depth_scalar(wind, freq);
    for (std::int64_t i = 0; i < n; ++i) out[i] = factor / std::sin(std::max(grazing[i], kMinGrazing));
    return;
  }
  if (model == "hall_novarini_layer" || model == "hall_novarini_screened") {
    const bool screened = (model == "hall_novarini_screened");
    BubbleEffectiveMediumProfile prof;
    prof.build(freq, wind, c);
    for (std::int64_t i = 0; i < n; ++i) out[i] = prof.loss_db(grazing[i], c, screened);
    return;
  }
  throw std::invalid_argument("unknown bubble loss model '" + model + "'");
}

double bubble_layer_surface_strength(double ti, double ts, double wind, double freq, double c,
                                     const std::string& extinction, bool facet_attenuation,
                                     const std::string& bistatic_rule) {
  const PreparedSurfaceLaw prep(wind, freq, c, "bubble_layer_surface", extinction, bistatic_rule, "",
                                facet_attenuation, false, 3.5, 2.0);
  return prep.eval(ti, ts, kPi);
}

double dahl_1999_bistatic_strength(double ti, double ts, double phi, double wind, double freq, double c,
                                   const std::string& extinction, bool subtract_coherent) {
  const PreparedSurfaceLaw prep(wind, freq, c, "dahl_1999_bistatic", extinction.empty() ? "none" : extinction,
                                "geometric_mean", "", true, subtract_coherent, 3.5, 2.0);
  return prep.eval(ti, ts, phi);
}

double bragg_capillary_surface_strength(double ti, double ts, double phi, double wind, double freq, double c,
                                        const std::string& extinction, double whitecap_onset_m_s) {
  const PreparedSurfaceLaw prep(wind, freq, c, "bragg_capillary", extinction.empty() ? "none" : extinction,
                                "geometric_mean", "", true, false, whitecap_onset_m_s, 2.0);
  return prep.eval(ti, ts, phi);
}

double surface_strength(double ti, double ts, double phi, double wind, double freq, double c, const std::string& model,
                        const std::string& extinction, const std::string& bistatic_rule, const std::string& cap,
                        bool facet_attenuation, bool subtract_coherent, double whitecap_onset_m_s, double bottom_type) {
  const PreparedSurfaceLaw prep(wind, freq, c, model, extinction, bistatic_rule, cap, facet_attenuation,
                                subtract_coherent, whitecap_onset_m_s, bottom_type);
  return prep.eval(ti, ts, phi);
}

void surface_strength_batch(const double* ti, std::int64_t n_ti, const double* ts, std::int64_t n_ts,
                            const double* phi, std::int64_t n_phi, std::int64_t n_out, double wind, double freq,
                            double c, const std::string& model, const std::string& extinction,
                            const std::string& bistatic_rule, const std::string& cap, bool facet_attenuation,
                            bool subtract_coherent, double whitecap_onset_m_s, double bottom_type, double* out) {
  const PreparedSurfaceLaw prep(wind, freq, c, model, extinction, bistatic_rule, cap, facet_attenuation,
                                subtract_coherent, whitecap_onset_m_s, bottom_type);
  if (n_out <= 0) return;
  const auto run_one = [&](std::int64_t i) {
    out[i] = prep.eval(ti[n_ti == 1 ? 0 : i], ts[n_ts == 1 ? 0 : i], phi[n_phi == 1 ? 0 : i]);
  };
  if (n_out < 512) {
    for (std::int64_t i = 0; i < n_out; ++i) run_one(i);
  } else {
    parallel_for_host(n_out, run_one);
  }
}

}  // namespace surface

// =================================================================================================
// 3. Rough-surface forward time-spread (`sonar::sim::timespread`)
// =================================================================================================

namespace timespread {

double rms_wave_height(double wind) { return 0.25 * 0.21 * (wind * wind) / kGravity; }

double rms_surface_vertical_speed(double wind) {
  constexpr double kA = 0.0081;
  constexpr double kB = 0.74;
  const double coeff = std::sqrt(kA * std::sqrt(kPi) / (4.0 * std::sqrt(kB)));
  return coeff * std::max(wind, 0.0);
}

double cox_munk_slope_variance(double wind) { return 0.003 + 0.00512 * std::max(wind, 0.0); }

double dahl_1996_slope_variance(double wind) {
  const double u = std::max(wind, 1.5);
  return 0.0046 * std::log(2.1 * u * u);
}

double surface_two_scale_weight(double grazing) {
  constexpr double kMaxWeight = 0.42;
  const double ref_sin = std::sin(16.0 * kRadPerDeg);
  const double ref_sin2 = ref_sin * ref_sin;
  const double ref_sin6 = ref_sin2 * ref_sin2 * ref_sin2;
  const double sg = std::sin(std::clamp(grazing, 0.0, 0.5 * kPi));
  const double sg2 = sg * sg;
  const double sg6 = sg2 * sg2 * sg2;
  return kMaxWeight * sg6 / (ref_sin6 + sg6);
}

double two_scale_slope_variance(double wind, double grazing, const std::string& slope_law) {
  double mss = 0.0;
  if (slope_law == "large_scale") {
    mss = dahl_1996_slope_variance(wind);
  } else if (slope_law == "cox_munk_total") {
    mss = cox_munk_slope_variance(wind);
  } else {
    throw std::invalid_argument("unknown slope_law '" + slope_law + "'");
  }
  const double w_wing = surface_two_scale_weight(grazing);
  return mss * ((1.0 - w_wing) + 3.2 * w_wing);
}

double coherent_reflection_factor(double freq, double c, double sigma_h, double grazing) {
  const double k = kTwoPi * freq / c;
  const double gamma = 2.0 * k * sigma_h * std::sin(grazing);
  return std::exp(-0.5 * (gamma * gamma));
}

double spread_decay_time(double t1, double t2, double mss, double grazing, const std::string& decay_model) {
  const double t_harm = (t1 * t2) / std::max(t1 + t2, 1.0e-12);
  if (decay_model == "facet" || decay_model == "kirchhoff_go") {
    const double along = mss * t_harm;
    const double sg = std::max(std::sin(grazing), 1.0e-3);
    const double across = along * (sg * sg);
    return along + across;
  }
  if (decay_model == "rule_of_thumb") {
    return 2.0 * mss * t_harm;
  }
  throw std::invalid_argument("unknown decay_model '" + decay_model + "'");
}

std::pair<double, double> dahl_coherence_length(double freq, double c, double grazing, double mss,
                                                double source_depth, double point_depth) {
  if (!(freq > 0.0 && c > 0.0 && mss > 0.0)) return {10.0, 10.0};
  const double kw = kTwoPi * freq / c;
  const double sl = std::sqrt(mss);
  const double half_wave = 0.5 * c / freq;
  const double sd = std::max(std::abs(source_depth), half_wave);
  const double rd = std::abs(point_depth);
  const double factor = 2.0 * (1.0 + rd / sd) / (kw * sl);
  const double sin_g = std::max(std::abs(std::sin(grazing)), 1.0e-3);
  const double cos_g = std::max(std::abs(std::cos(grazing)), 1.0e-3);
  return {factor / sin_g, factor / cos_g};
}

double facet_delay_density(double tau, double a, double b) {
  const double aa = std::max(a, 1.0e-300);
  const double bb = std::max(b, 1.0e-300);
  const double hi = std::max(aa, bb);
  const double lo = std::min(aa, bb);
  const double x = tau * (hi - lo) / (4.0 * hi * lo);
  double i0e = 0.0;
  if (x < 500.0) {
    const double xm = std::max(x, 0.0);
    i0e = std::cyl_bessel_i(0.0, xm) * std::exp(-xm);
  } else {
    i0e = (1.0 + 1.0 / (8.0 * x) + 9.0 / (128.0 * x * x)) / std::sqrt(kTwoPi * x);
  }
  return std::exp(-tau / (2.0 * hi)) * i0e / (2.0 * std::sqrt(hi * lo));
}

}  // namespace timespread

// =================================================================================================
// 4. Standalone C++20 `ReverbPower` table builder (`sonar::sim::build_reverb_power`)
// =================================================================================================

ReverbPowerTable build_reverb_power(std::int64_t n_sectors, std::int64_t nr, const double* r, const double* dA,
                                    bool dA_per_sector, const ReverbEigenrayLegView& outbound,
                                    const ReverbEigenrayLegView& inbound, const double* phi, std::int64_t n_phi,
                                    const ScatteringLawConfig& law, double alpha_np_per_m, double t_start, double dt,
                                    std::int64_t n_bins, bool linear_binning) {
  if (n_sectors < 1) throw std::invalid_argument("build_reverb_power: n_sectors must be >= 1");
  if (nr < 0) throw std::invalid_argument("build_reverb_power: nr must be >= 0");
  if (n_bins < 1) throw std::invalid_argument("build_reverb_power: n_bins must be >= 1");
  if (!(dt > 0.0) || !std::isfinite(dt)) throw std::invalid_argument("build_reverb_power: dt must be finite and > 0");
  if (nr > 0 && dA == nullptr) throw std::invalid_argument("build_reverb_power: dA is required when nr > 0");
  if (nr > 0 && phi == nullptr) throw std::invalid_argument("build_reverb_power: phi is required when nr > 0");
  if (nr > 0 && n_phi != 1 && n_phi != nr && n_phi != n_sectors * nr) {
    throw std::invalid_argument("build_reverb_power: phi size must be 1, nr, or n_sectors * nr");
  }
  (void)r;

  const auto check_leg = [&](const ReverbEigenrayLegView& leg, const char* name) {
    if (leg.n_rays < 0) throw std::invalid_argument(std::string("build_reverb_power: negative n_rays on ") + name);
    if (nr > 0 && leg.n_rays > 0 &&
        (leg.delay == nullptr || leg.amplitude == nullptr || leg.grazing == nullptr || leg.valid == nullptr)) {
      throw std::invalid_argument(std::string("build_reverb_power: null eigenray pointer on ") + name);
    }
  };
  check_leg(outbound, "outbound");
  check_leg(inbound, "inbound");

  ReverbPowerTable table;
  table.n_sectors = n_sectors;
  table.n_bins = n_bins;
  table.t_start = t_start;
  table.dt = dt;
  table.coarse.resize(static_cast<std::size_t>(n_bins));
  for (std::int64_t b = 0; b < n_bins; ++b) {
    table.coarse[static_cast<std::size_t>(b)] = t_start + static_cast<double>(b) * dt;
  }
  const std::size_t total_cells = static_cast<std::size_t>(n_sectors * n_bins);
  table.power.assign(total_cells, 0.0);
  table.density.assign(total_cells, 0.0);
  table.power_f32.assign(total_cells, 0.0F);

  if (nr == 0 || outbound.n_rays == 0 || inbound.n_rays == 0) return table;

  // Pre-build thread-safe immutable law evaluator & sound speed before entering `parallel_for_host`.
  double c_water = 1500.0;
  std::variant<PreparedBottomLaw, PreparedSurfaceLaw> prepared = [&]()
      -> std::variant<PreparedBottomLaw, PreparedSurfaceLaw> {
    if (std::holds_alternative<BottomLawConfig>(law)) {
      const auto& bcfg = std::get<BottomLawConfig>(law);
      c_water = bcfg.sound_speed;
      return PreparedBottomLaw(bcfg.frequency_hz, bcfg.sound_speed, bcfg.sediment, bcfg.roughness_model,
                               bcfg.volume_model, bcfg.shadowing, bcfg.slope_average, bcfg.small_scale_kh);
    }
    const auto& scfg = std::get<SurfaceLawConfig>(law);
    c_water = scfg.sound_speed;
    return PreparedSurfaceLaw(scfg.wind_speed_m_s, scfg.frequency_hz, scfg.sound_speed, scfg.model, scfg.extinction,
                              scfg.bistatic_rule, scfg.cap, scfg.facet_attenuation, scfg.subtract_coherent,
                              scfg.whitecap_onset_m_s, scfg.bottom_type);
  }();

  const auto eval_law = [&](double gi, double gs, double az) -> double {
    if (std::holds_alternative<PreparedBottomLaw>(prepared)) {
      return std::get<PreparedBottomLaw>(prepared).eval(gi, gs, az);
    }
    return std::get<PreparedSurfaceLaw>(prepared).eval(gi, gs, az);
  };

  const std::int64_t k_out = outbound.n_rays;
  const std::int64_t k_in = inbound.n_rays;
  const bool has_abs = (alpha_np_per_m != 0.0);

  // Fast path: when all geometric & ray inputs are sector-invariant (e.g. isotropic monostatic), compute row 0 once
  // and copy across sectors if gains are also sector-invariant.
  const bool sector_invariant = !dA_per_sector && !outbound.per_sector && !inbound.per_sector &&
                                (n_phi == 1 || n_phi == nr) &&
                                (outbound.gain == nullptr || !outbound.gain_per_sector) &&
                                (inbound.gain == nullptr || !inbound.gain_per_sector);

  const auto compute_sector = [&](std::int64_t s) {
    double* row_p = table.power.data() + s * n_bins;
    const std::int64_t out_sec_off = outbound.per_sector ? (s * nr * k_out) : 0;
    const std::int64_t in_sec_off = inbound.per_sector ? (s * nr * k_in) : 0;
    const std::int64_t out_gain_off = (outbound.gain != nullptr && outbound.gain_per_sector) ? (s * nr * k_out) : 0;
    const std::int64_t in_gain_off = (inbound.gain != nullptr && inbound.gain_per_sector) ? (s * nr * k_in) : 0;
    const double* dA_sec = dA_per_sector ? (dA + s * nr) : dA;

    for (std::int64_t i = 0; i < k_out; ++i) {
      for (std::int64_t j = 0; j < k_in; ++j) {
        for (std::int64_t ir = 0; ir < nr; ++ir) {
          const std::int64_t io = out_sec_off + ir * k_out + i;
          const std::int64_t ii = in_sec_off + ir * k_in + j;
          if (outbound.valid[io] == 0 || inbound.valid[ii] == 0) continue;
          const double a2_o = std::norm(outbound.amplitude[io]);
          const double a2_i = std::norm(inbound.amplitude[ii]);
          if (!(a2_o > 0.0 && a2_i > 0.0)) continue;
          const double area = dA_sec[ir];
          if (!(area > 0.0)) continue;

          const double t = outbound.delay[io] + inbound.delay[ii];
          const double pos = (t - t_start) / dt;
          const double az = (n_phi == 1) ? phi[0] : ((n_phi == nr) ? phi[ir] : phi[s * nr + ir]);
          const double sigma = eval_law(outbound.grazing[io], inbound.grazing[ii], az);
          double p = a2_o * a2_i * sigma * area;
          if (outbound.gain != nullptr) p *= outbound.gain[out_gain_off + ir * k_out + i];
          if (inbound.gain != nullptr) p *= inbound.gain[in_gain_off + ir * k_in + j];
          if (has_abs) p *= std::exp(-2.0 * alpha_np_per_m * c_water * t);
          if (!(p > 0.0 && std::isfinite(p))) continue;

          if (!linear_binning) {
            const auto idx = static_cast<std::int64_t>(std::nearbyint(pos));
            if (idx >= 0 && idx < n_bins) row_p[idx] += p;
          } else {
            const auto i0 = static_cast<std::int64_t>(std::floor(pos));
            const double frac = pos - static_cast<double>(i0);
            if (i0 >= 0 && i0 < n_bins) row_p[i0] += p * (1.0 - frac);
            if (i0 + 1 >= 0 && i0 + 1 < n_bins) row_p[i0 + 1] += p * frac;
          }
        }
      }
    }
  };

  if (sector_invariant) {
    compute_sector(0);
    for (std::int64_t s = 1; s < n_sectors; ++s) {
      std::copy(table.power.begin(), table.power.begin() + n_bins, table.power.begin() + s * n_bins);
    }
  } else {
    parallel_for_host(n_sectors, compute_sector);
  }

  for (std::size_t idx = 0; idx < total_cells; ++idx) {
    table.density[idx] = table.power[idx] / dt;
    table.power_f32[idx] = static_cast<float>(table.power[idx]);
  }
  return table;
}

}  // namespace sonar::sim
