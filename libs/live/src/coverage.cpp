// The coverage picture (coverage.hpp).
#include "sonar/live/coverage.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "sonar/core/parallel.hpp"
#include "sonar/live/option_value.hpp"
#include "sonar/live/raytrace.hpp"

namespace sonar::live {
namespace {

using cd = std::complex<double>;
constexpr double kPi = 3.14159265358979323846;
constexpr double kInf = std::numeric_limits<double>::infinity();

double sinc(double x) {
  const double a = kPi * x;
  return std::abs(a) < 1e-12 ? 1.0 : std::sin(a) / a;
}

struct Leg {
  double t;
  cd coh;          // the coherent pressure re 1 m
  cd phase;        // exp(-i * 2 * pi * fc * t)
  double power;    // everything that arrives, as power
  bool pair;       // direct or once surface-reflected: adds as a pressure
  bool direct;
};

struct LegPrecomp {
  MultipathOptions surface;
  bool const_surf_loss = false;
  double const_flat_surf = 0.0;
  double const_flat_surf_sq = 0.0;
  double k_rough = 0.0;
  double omega = 0.0;
  bool fast_fluid_bottom = false;
  cd fluid_n_sq{0.0, 0.0};

  LegPrecomp(const CoverageOptions& o, double fc, double c_top, double c_bot) {
    surface.surface_loss_db = o.surface_loss_db;
    surface.surface_loss_grazing = o.surface_loss_grazing;
    surface.surface_loss_table_db = o.surface_loss_table_db;
    const_surf_loss = o.surface_loss_grazing.empty();
    if (const_surf_loss) {
      const_flat_surf = o.surface_coefficient * std::pow(10.0, -o.surface_loss_db / 20.0);
      const_flat_surf_sq = const_flat_surf * const_flat_surf;
    }
    k_rough = 2.0 * (2.0 * kPi * fc / c_top) * o.surface_rms_height;
    omega = -2.0 * kPi * fc;
    fast_fluid_bottom = o.bottom && (o.bottom_shear_speed == 0.0) && (o.bottom_speed > 0.0);
    if (fast_fluid_bottom) {
      const double delta = o.bottom_attenuation / (40.0 * kPi * std::log10(std::exp(1.0)));
      const cd c_b = o.bottom_speed / cd(1.0, delta);
      const cd n_c = c_bot / c_b;
      fluid_n_sq = n_c * n_c;
    }
  }
};

// The arrivals of one leg at a point, strongest first, at most `most`.
template <typename FanType>
void leg(const FanType& fan, std::size_t i_range, double z, const CoverageOptions& o, const LegPrecomp& pre,
         double c_top, double c_bot, std::vector<RayArrival>& raw, std::vector<Leg>& out) {
  raw.clear();
  out.clear();
  fan.arrivals(i_range, z, raw);
  for (const RayArrival& q : raw) {
    if (q.n_bottom > 0 && !o.bottom) continue;
    cd coh = q.amplitude;
    double power = q.amplitude * q.amplitude;
    if (q.n_surface > 0) {
      const double cos_gs = std::min(q.p * c_top, 1.0);
      const double sin_gs = std::sqrt(std::max(0.0, 1.0 - cos_gs * cos_gs));
      const double gamma = pre.k_rough * sin_gs;
      const double flat = pre.const_surf_loss
                              ? pre.const_flat_surf
                              : (o.surface_coefficient * std::pow(10.0, -multipath_surface_loss_db(pre.surface, q.grazing_surface) / 20.0));
      const double flat_sq = pre.const_surf_loss ? pre.const_flat_surf_sq : (flat * flat);
      coh *= std::pow(flat * std::exp(-0.5 * gamma * gamma), q.n_surface);
      if (flat_sq != 1.0) power *= std::pow(flat_sq, q.n_surface);
    }
    if (q.n_bottom > 0) {
      if (q.has_bottom_refl) {
        coh *= q.bottom_refl;
        power *= std::norm(q.bottom_refl);
      } else if (pre.fast_fluid_bottom) {
        const double cos_gb = std::min(q.p * c_bot, 1.0);
        const double cos_sq = cos_gb * cos_gb;
        const double sin_gb = std::sqrt(std::max(0.0, 1.0 - cos_sq));
        const double zr = pre.fluid_n_sq.real() - cos_sq;
        const double zi = pre.fluid_n_sq.imag();
        const double mag = std::hypot(zr, zi);
        const double u0 = std::sqrt(std::max(0.0, 0.5 * (mag + zr)));
        const double u_re = zi >= 0.0 ? u0 : -u0;
        const double v_im = std::sqrt(std::max(0.0, 0.5 * (mag - zr)));
        const double ms = o.bottom_density * sin_gb;
        const double den = (ms + u_re) * (ms + u_re) + v_im * v_im;
        // conj((ms - (u + i v)) / (ms + (u + i v))) = ((ms^2 - u^2 - v^2) + i (2 ms v)) / ((ms + u)^2 + v^2)
        const cd r((ms * ms - u_re * u_re - v_im * v_im) / den, (2.0 * ms * v_im) / den);
        const double norm_r = ((ms - u_re) * (ms - u_re) + v_im * v_im) / den;
        coh *= std::pow(r, q.n_bottom);
        power *= std::pow(norm_r, q.n_bottom);
      } else {
        const cd r = rayleigh_reflection(q.grazing_bottom, c_bot, o.bottom_speed, o.bottom_density, o.bottom_attenuation, o.bottom_shear_speed,
                                         o.bottom_shear_attenuation);
        coh *= std::pow(r, q.n_bottom);
        power *= std::pow(std::norm(r), q.n_bottom);
      }
    }
    const bool pair = q.n_surface <= 1 && q.n_bottom <= (o.echo_coherent ? 1 : 0);
    out.push_back({q.time, coh, cd(0.0, 0.0), power, pair, q.n_bottom == 0 && q.n_surface == 0});
  }
  std::stable_sort(out.begin(), out.end(), [](const Leg& a, const Leg& b) { return a.power > b.power; });
  if (static_cast<std::int64_t>(out.size()) > o.max_arrivals) out.resize(static_cast<std::size_t>(std::max<std::int64_t>(o.max_arrivals, 1)));
  for (Leg& l : out) l.phase = std::polar(1.0, pre.omega * l.t);
}

// A fan that is dense where the far ranges need it and reaches the steep rays the near ones need.
std::vector<double> launches(double rise, double r_first, double r_last, std::int64_t n) {
  const double deg = kPi / 180.0;
  const double steep = std::min(1.1 * std::atan2(rise, r_first) + 3.0 * deg, 75.0 * deg);
  const double flat = std::min(steep, 1.3 * std::atan2(rise, r_last / 3.0) + 3.0 * deg);
  const std::int64_t inner = std::max<std::int64_t>(n / 4, 8), outer = steep > flat ? std::max<std::int64_t>(n / 4, 8) : 0;
  std::vector<double> out;
  for (std::int64_t i = 0; i < outer; ++i) out.push_back(-steep + (steep - flat) * static_cast<double>(i) / static_cast<double>(outer));
  for (std::int64_t i = 0; i < 2 * inner; ++i) out.push_back(-flat + flat * (static_cast<double>(i) + 0.5) / static_cast<double>(inner));
  for (std::int64_t i = 0; i < outer; ++i) out.push_back(flat + (steep - flat) * static_cast<double>(i + 1) / static_cast<double>(outer));
  return out;
}

// Int_0^y sinc^2(v) dv, sinc(v) = sin(pi v) / (pi v): (Si(2 pi y) - sin^2(pi y) / (pi y)) / pi; odd in y.
double sinc2_integral(double y) {
  if (y < 0.0) return -sinc2_integral(-y);
  if (y < 1e-6) return y;
  const double a = kPi * y, s = std::sin(a);
  return (sine_integral(2.0 * a) - s * s / a) / kPi;
}

struct ClassResult {
  bool present = false;
  double max_range = 0.0, direct_to = 0.0;
  double max_range_noise = 0.0;                  // the same without reverberation (reverb == 1 only)
  std::vector<double> worst;                     // [range]
  std::vector<std::vector<double>> blind;        // [r_lo, r_hi, z_lo, z_hi]
  std::vector<double> nulls;
};

std::vector<double> class_depths(const CoverageClass& c, double water_depth, std::int64_t n) {
  double lo = c.depth_lo, hi = c.depth_hi;
  if (water_depth > 0.0) hi = std::min(hi, water_depth - 1.0);
  std::vector<double> out;
  if (!(lo <= hi)) return out;
  if (hi - lo < 1e-9 || n < 2) return {0.5 * (lo + hi)};
  for (std::int64_t i = 0; i < n; ++i) out.push_back(lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1));
  return out;
}

// Every class at one own depth: fields, probabilities, what follows from them.
std::vector<ClassResult> evaluate(const CoverageOptions& o, const CoverageSonar& sonar, const std::vector<double>& ranges, const MultipathProfile& water,
                                  double water_depth, double array_depth, double projector_depth, bool details) {
  std::vector<double> depths;
  std::vector<std::size_t> first;
  for (const CoverageClass& c : o.classes) {
    first.push_back(depths.size());
    for (double z : class_depths(c, water_depth, o.n_depths)) depths.push_back(z);
  }
  first.push_back(depths.size());
  std::vector<ClassResult> out(o.classes.size());
  if (depths.empty()) return out;
  const CoverageField f = coverage_field(water, water_depth, array_depth, projector_depth, ranges, depths, o, sonar);
  const std::size_t n_r = ranges.size();
  for (std::size_t k = 0; k < o.classes.size(); ++k) {
    const std::size_t d0 = first[k], d1 = first[k + 1];
    ClassResult& r = out[k];
    if (d1 == d0) continue;
    r.present = true;
    std::vector<double> pd((d1 - d0) * n_r);
    r.worst.assign(n_r, 1.0);
    std::vector<double> worst_noise(o.reverb == 1 ? n_r : 0, 1.0);
    std::vector<char> direct(n_r, 1);
    for (std::size_t d = d0; d < d1; ++d) {
      for (std::size_t i = 0; i < n_r; ++i) {
        const std::size_t at = d * n_r + i;
        const double p = coverage_pd(o, coverage_snr_db(o, sonar, f.slant[at], o.classes[k].ts_db, f.factor_db[at], f.reverb_db[at]));
        pd[(d - d0) * n_r + i] = p;
        r.worst[i] = std::min(r.worst[i], p);
        if (!worst_noise.empty()) worst_noise[i] = std::min(worst_noise[i], coverage_pd(o, coverage_snr_db(o, sonar, f.slant[at], o.classes[k].ts_db, f.factor_db[at])));
        direct[i] = direct[i] && f.direct[at];
      }
    }
    // The greatest range at which the worst depth holds the stated probability (interpolated to the next range).
    auto reach = [&](const std::vector<double>& worst, std::ptrdiff_t& last) {
      last = -1;
      for (std::size_t i = 0; i < n_r; ++i) {
        if (worst[i] >= o.pd) last = static_cast<std::ptrdiff_t>(i);
      }
      if (last < 0) return 0.0;
      const auto u = static_cast<std::size_t>(last);
      double far = ranges[u];
      if (u + 1 < n_r && worst[u] > worst[u + 1]) far += (ranges[u + 1] - ranges[u]) * (worst[u] - o.pd) / (worst[u] - worst[u + 1]);
      return far;
    };
    std::ptrdiff_t last = -1, last_noise = -1;
    r.max_range = reach(r.worst, last);
    if (!worst_noise.empty()) r.max_range_noise = reach(worst_noise, last_noise);
    (void)last_noise;
    std::size_t run = 0;
    while (run < n_r && direct[run]) ++run;
    r.direct_to = run == 0 ? 0.0 : ranges[run - 1];
    if (!details) continue;
    for (std::ptrdiff_t i = 0; i < last && r.blind.size() < 4; ++i) {
      if (r.worst[static_cast<std::size_t>(i)] >= o.pd) continue;
      std::ptrdiff_t j = i;
      double z_lo = kInf, z_hi = -kInf;
      for (; j < last && r.worst[static_cast<std::size_t>(j)] < o.pd; ++j) {
        for (std::size_t d = d0; d < d1; ++d) {
          if (pd[(d - d0) * n_r + static_cast<std::size_t>(j)] < o.pd) {
            z_lo = std::min(z_lo, depths[d]);
            z_hi = std::max(z_hi, depths[d]);
          }
        }
      }
      r.blind.push_back({ranges[static_cast<std::size_t>(i)], ranges[static_cast<std::size_t>(j - 1)], z_lo, z_hi});
      i = j;
    }
    const std::size_t mid = d0 + (d1 - d0) / 2;
    for (std::size_t i = 1; i + 1 < n_r && r.nulls.size() < 4; ++i) {
      const double v = f.factor_db[mid * n_r + i];
      if (f.direct[mid * n_r + i] && v < o.null_db && v <= f.factor_db[mid * n_r + i - 1] && v < f.factor_db[mid * n_r + i + 1]) r.nulls.push_back(ranges[i]);
    }
  }
  return out;
}

}  // namespace

struct CoverageCandidates {
  double water_depth = 0.0, offset = 0.0, f_centre = 0.0, bandwidth = 0.0, pulse = 0.0, beam_integral = 0.0;
  std::string rung;
  std::vector<double> depth, speed, ranges, own;
  std::vector<std::vector<ClassResult>> results;   ///< [own depth][class]
};

double sine_integral(double x) {
  if (x < 0.0) return -sine_integral(-x);
  if (x < 4.0) {                       // the series: sum (-1)^n x^(2n+1) / ((2n+1) (2n+1)!)
    double term = x, sum = x;
    const double x2 = x * x;
    for (int n = 1; n < 40; ++n) {
      term *= -x2 / static_cast<double>((2 * n) * (2 * n + 1));
      const double add = term / static_cast<double>(2 * n + 1);
      sum += add;
      if (std::abs(add) < 1e-17 * std::abs(sum)) break;
    }
    return sum;
  }
  // Abramowitz and Stegun 5.2.38-39 (x >= 1): Si = pi/2 - f cos x - g sin x, rational f and g.
  const double x2 = x * x, x4 = x2 * x2, x6 = x4 * x2, x8 = x4 * x4;
  const double f = (x8 + 38.027264 * x6 + 265.187033 * x4 + 335.677320 * x2 + 38.102495) /
                   (x8 + 40.021433 * x6 + 322.624911 * x4 + 570.236280 * x2 + 157.105423) / x;
  const double g = (x8 + 42.242855 * x6 + 302.757865 * x4 + 352.018498 * x2 + 21.821899) /
                   (x8 + 48.196927 * x6 + 482.485984 * x4 + 1114.978885 * x2 + 449.690326) / x2;
  return 0.5 * kPi - f * std::cos(x) - g * std::sin(x);
}

double compressed_power_average(double x, double width, double bandwidth, double cw_length) {
  if (cw_length > 0.0) {
    // Int_0^y (1 - |u| / T)^2 du = T / 3 (1 - (1 - y / T)^3) for 0 <= y <= T, T / 3 beyond; odd in y.
    const double T = cw_length;
    auto F = [T](double y) {
      const double a = std::min(std::abs(y), T) / T;
      return std::copysign(T / 3.0 * (1.0 - (1.0 - a) * (1.0 - a) * (1.0 - a)), y);
    };
    if (!(width > 1e-3 * T)) {
      const double v = std::max(0.0, 1.0 - std::abs(x) / T);
      return v * v;
    }
    return (F(x + 0.5 * width) - F(x - 0.5 * width)) / width;
  }
  if (!(width * bandwidth > 1e-3)) {
    const double v = sinc(bandwidth * x);
    return v * v;
  }
  return (sinc2_integral(bandwidth * (x + 0.5 * width)) - sinc2_integral(bandwidth * (x - 0.5 * width))) / (bandwidth * width);
}

double coverage_beam_integral(const std::vector<double>& x, const std::vector<double>& y, double frequency, double sound_speed, double steer, std::int64_t n) {
  const std::size_t m = std::min(x.size(), y.size());
  if (m == 0 || !(frequency > 0.0) || !(sound_speed > 0.0)) return 2.0 * kPi;
  const double k = 2.0 * kPi * frequency / sound_speed;
  double extent = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = i + 1; j < m; ++j) extent = std::max(extent, std::hypot(x[i] - x[j], y[i] - y[j]));
  }
  const auto count = static_cast<std::size_t>(std::clamp<double>(std::max<double>(static_cast<double>(n), std::ceil(32.0 * k * extent)), 64.0, 1048576.0));
  const double u0 = std::cos(steer), v0 = std::sin(steer);
  double total = 0.0;
  for (std::size_t a = 0; a < count; ++a) {
    const double phi = 2.0 * kPi * (static_cast<double>(a) + 0.5) / static_cast<double>(count);
    const double du = std::cos(phi) - u0, dv = std::sin(phi) - v0;
    cd sum = 0.0;
    for (std::size_t i = 0; i < m; ++i) sum += std::polar(1.0, k * (x[i] * du + y[i] * dv));
    total += std::norm(sum);
  }
  return total * (2.0 * kPi / static_cast<double>(count)) / (static_cast<double>(m) * static_cast<double>(m));
}

double coverage_beam_integral(const PingRecord& record, double steer_from_boresight) {
  std::vector<double> x, y;
  for (const Element& e : record.geometry.rx) {
    x.push_back(e.lever_arm.x);
    y.push_back(e.lever_arm.y);
  }
  const Waveform& w = record.transmit.waveform;
  double steer = 0.5 * kPi;                        // body y: broadside of a line along x
  if (!record.geometry.rx.empty()) {
    const Vec3d& b = record.geometry.rx.front().boresight;
    if (std::isfinite(b.x) && std::isfinite(b.y) && std::hypot(b.x, b.y) > 1e-9) steer = std::atan2(b.y, b.x);
  }
  return coverage_beam_integral(x, y, 0.5 * (w.f_start + w.f_stop), record.environment.sound_speed, steer - steer_from_boresight);
}

std::vector<double> coverage_reverberation_db(const MultipathProfile& water, double water_depth, double array_depth, double projector_depth,
                                              const std::vector<double>& delays, const CoverageOptions& o, const CoverageSonar& sonar, double psi) {
  std::vector<double> out(delays.size(), -kInf);
  const std::size_t ng = o.reverb_grazing.size();
  const double wd_eff = (water.has_section && water.section.has_bottom && !(water_depth > 0.0)) ? water.section.max_bottom : water_depth;
  const bool bottom = ng >= 2 && o.reverb_bottom_strength.size() == ng * ng && wd_eff > 0.0;
  const bool surface = ng >= 2 && o.reverb_surface_strength.size() == ng * ng;
  const bool vol_layers = !o.reverb_volume_z.empty() && o.reverb_volume_z.size() == o.reverb_volume_strength.size();
  const bool vol_col = std::isfinite(o.reverb_volume_db);
  double t_max = 0.0;
  for (double t : delays) {
    if (std::isfinite(t)) t_max = std::max(t_max, t);
  }
  if (!(bottom || surface || vol_layers || vol_col) || !(psi > 0.0) || !(sonar.bandwidth > 0.0) || !(t_max > 0.0)) return out;
  const RayProfile prof = water.has_section ? water.section.to_ray_profile(0) : RayProfile(water.depth, water.speed, water_depth);
  const double c_bot = prof.speed.back();
  const auto& spd_bounds = water.has_section ? water.section.speed : prof.speed;
  const double c_min = *std::min_element(spd_bounds.begin(), spd_bounds.end());
  const double c_max = *std::max_element(spd_bounds.begin(), spd_bounds.end());
  const double tail = 8.0 / sonar.bandwidth;       // the compressed pulse's power beyond this is 2.5 % of it (0.1 dB)
  const std::int64_t n_rings = std::max<std::int64_t>(o.reverb_rings, 16);
  const double rho_max = 0.5 * c_max * (t_max + tail), d_rho = rho_max / static_cast<double>(n_rings);
  std::vector<double> rings(static_cast<std::size_t>(n_rings));
  for (std::size_t k = 0; k < rings.size(); ++k) rings[k] = (static_cast<double>(k) + 0.5) * d_rho;
  const double bin = 2.0 * d_rho / c_min;
  const std::size_t n_bins = static_cast<std::size_t>(std::ceil((t_max + 2.0 * tail) / bin)) + 2;
  const double own = std::max(array_depth, projector_depth);
  const bool one = std::abs(projector_depth - array_depth) < 1e-6;
  const double alpha = std::isfinite(o.absorption_db_per_km) ? o.absorption_db_per_km / 1000.0 : 0.0;   // dB per metre of path
  const double c_path = 0.5 * (c_min + c_max);
  MultipathOptions loss;                         // the bubble law's table, as leg() reads it
  loss.surface_loss_db = o.surface_loss_db;
  loss.surface_loss_grazing = o.surface_loss_grazing;
  loss.surface_loss_table_db = o.surface_loss_table_db;
  struct VolSheet {
    double z, areal;
    bool one_sided;
  };
  std::vector<VolSheet> vol_sheets;
  if (vol_layers) {
    for (std::size_t m = 0; m < o.reverb_volume_z.size(); ++m) {
      const double zm = o.reverb_volume_z[m], sm = o.reverb_volume_strength[m];
      if (sm > 0.0 && zm >= 0.0 && (!(water_depth > 0.0) || zm <= water_depth)) vol_sheets.push_back({zm, sm, true});
    }
  }
  if (vol_col && water_depth > 0.0) {
    constexpr int kVolSlices = 16;
    const double dz = water_depth / static_cast<double>(kVolSlices);
    const double sv = std::pow(10.0, o.reverb_volume_db / 10.0);
    for (int m = 0; m < kVolSlices; ++m) vol_sheets.push_back({(static_cast<double>(m) + 0.5) * dz, sv * dz, false});
  }
  // A path to a ring: its delay, its power with the absorption over its own delay already applied (the pair's
  // 10^(-alpha c (t_a + t_b) / 10) is the product of the two legs': the same number, made once a path instead of once a
  // pair), where its grazing angle falls on the tables' grid (index and fraction), found once a path, and its boundary
  // reflections before the ring.
  struct Path {
    double t, power, grazing;
    std::size_t cell = 0;
    double frac = 0.0;
    int n = 0;
  };
  const std::size_t n_grid = o.reverb_grazing.size();
  const double grid_lo = n_grid > 0 ? o.reverb_grazing.front() : 0.0;
  const double grid_hi = n_grid > 0 ? o.reverb_grazing.back() : 0.0;
  const double grid_inv_step = (n_grid > 1 && grid_hi > grid_lo)
                                   ? (static_cast<double>(n_grid - 1) / (grid_hi - grid_lo))
                                   : 0.0;
  auto locate = [&](double g, std::size_t& i, double& u) {
    const std::vector<double>& grid = o.reverb_grazing;
    if (!(g > grid_lo)) {
      i = 0;
      u = 0.0;
    } else if (g >= grid_hi) {
      i = n_grid - 2;
      u = 1.0;
    } else {
      std::size_t idx = grid_inv_step > 0.0
                            ? std::min<std::size_t>(static_cast<std::size_t>((g - grid_lo) * grid_inv_step), n_grid - 2)
                            : 0;
      if (g < grid[idx] || g >= grid[idx + 1]) {
        if (idx > 0 && g >= grid[idx - 1] && g < grid[idx]) {
          --idx;
        } else if (idx + 2 < n_grid && g >= grid[idx + 1] && g < grid[idx + 2]) {
          ++idx;
        } else {
          idx = static_cast<std::size_t>(std::upper_bound(grid.begin(), grid.end(), g) - grid.begin()) - 1;
        }
      }
      i = idx;
      u = (g - grid[i]) / (grid[i + 1] - grid[i]);
    }
  };
  std::vector<RayArrival> raw;
  std::vector<Path> a, b;
  const bool const_surf_loss = o.surface_loss_grazing.empty();
  const double const_flat_surf = const_surf_loss ? (o.surface_coefficient * std::pow(10.0, -o.surface_loss_db / 20.0)) : 0.0;
  const double const_flat_surf_sq = const_flat_surf * const_flat_surf;
  const bool fast_fluid_bottom = o.bottom && (o.bottom_shear_speed == 0.0) && (o.bottom_speed > 0.0);
  cd fluid_n_sq(0.0, 0.0);
  if (fast_fluid_bottom) {
    const double delta = o.bottom_attenuation / (40.0 * kPi * std::log10(std::exp(1.0)));
    const cd c_b = o.bottom_speed / cd(1.0, delta);
    const cd n_c = c_bot / c_b;
    fluid_n_sq = n_c * n_c;
  }
  auto bottom_power_factor = [&](const RayArrival& q) -> double {
    if (q.has_bottom_refl) return std::norm(q.bottom_refl);
    if (fast_fluid_bottom) {
      const double cos_g = std::min(q.p * c_bot, 1.0);
      const double cos_sq = cos_g * cos_g;
      const double sin_g = std::sqrt(std::max(0.0, 1.0 - cos_sq));
      const double zr = fluid_n_sq.real() - cos_sq;
      const double zi = fluid_n_sq.imag();
      const double mag = std::hypot(zr, zi);
      const double u0 = std::sqrt(std::max(0.0, 0.5 * (mag + zr)));
      const double u_re = zi >= 0.0 ? u0 : -u0;
      const double v_sq = std::max(0.0, 0.5 * (mag - zr));
      const double ms = o.bottom_density * sin_g;
      const double norm_r = ((ms - u_re) * (ms - u_re) + v_sq) / ((ms + u_re) * (ms + u_re) + v_sq);
      return std::pow(norm_r, q.n_bottom);
    }
    const cd r = rayleigh_reflection(q.grazing_bottom, c_bot, o.bottom_speed, o.bottom_density, o.bottom_attenuation,
                                     o.bottom_shear_speed, o.bottom_shear_attenuation);
    return std::pow(std::norm(r), q.n_bottom);
  };
  auto make_reverb_queries = [&](double src_z) {
    std::vector<double> qz;
    if (bottom) qz.push_back(water_depth - 1e-3 * std::max(water_depth, 1.0));
    if (surface) qz.push_back(1e-3);
    for (const VolSheet& vs : vol_sheets) {
      double z = vs.z;
      if (std::abs(z - src_z) < 1e-4) z = src_z + 1e-3;
      if (water_depth > 0.0) z = std::clamp(z, 1e-3, water_depth - 1e-3 * std::max(water_depth, 1.0));
      else z = std::max(z, 1e-3);
      qz.push_back(z);
    }
    return qz;
  };
  const std::vector<double> rx_queries = make_reverb_queries(array_depth);
  const std::vector<double> tx_queries = one ? std::vector<double>{} : make_reverb_queries(projector_depth);

  const double t_cut = (static_cast<double>(n_bins) + 1.0) * bin;

  const double z_q_bot = water_depth > 0.0 ? (water_depth - 1e-3 * std::max(water_depth, 1.0)) : 1e-3;
  const double z_q_surf = 1e-3;

  // The paths of one fan that reach the boundary at ring k going towards it, as powers (the coefficients of the
  // boundaries met before it, as in leg(): a rough surface's scattered part stays in the power).
  auto paths_from_raw = [&](const std::vector<RayArrival>& raw_buf, bool on_bottom, std::vector<Path>& got) {
    got.clear();
    for (const RayArrival& q : raw_buf) {
      if (on_bottom ? !(q.s_end > 0.0) : !(q.s_end < 0.0)) continue;
      if (q.n_bottom > 0 && !o.bottom) continue;
      if (!(q.time < t_cut)) continue;
      double power = q.amplitude * q.amplitude;
      if (q.n_surface > 0) {
        if (const_surf_loss) {
          if (const_flat_surf_sq != 1.0) power *= std::pow(const_flat_surf_sq, q.n_surface);
        } else {
          const double flat = o.surface_coefficient * std::pow(10.0, -multipath_surface_loss_db(loss, q.grazing_surface) / 20.0);
          power *= std::pow(flat * flat, q.n_surface);
        }
      }
      if (q.n_bottom > 0) power *= bottom_power_factor(q);
      const double atten_pw = power * std::pow(10.0, -alpha * c_path * q.time / 10.0);
      if (!(atten_pw > 0.0)) continue;
      Path path{q.time, atten_pw, on_bottom ? q.grazing_bottom : q.grazing_surface};
      locate(path.grazing, path.cell, path.frac);
      path.n = q.n_surface + q.n_bottom;
      got.push_back(path);
    }
    if (got.size() > 1) {
      std::sort(got.begin(), got.end(), [](const Path& x, const Path& y) { return x.t < y.t; });
    }
  };
  auto paths = [&](const auto& fan, std::size_t k, bool on_bottom,
                   std::vector<RayArrival>& raw_buf, std::vector<Path>& got) {
    raw_buf.clear();
    double z = on_bottom ? z_q_bot : z_q_surf;
    if (on_bottom && water.has_section && water.section.has_bottom) {
      const double dk = water.section.bottom_at(rings[k]);
      z = dk - 1e-3 * std::max(dk, 1.0);
    }
    fan.arrivals(k, z, raw_buf);
    paths_from_raw(raw_buf, on_bottom, got);
  };
  auto vol_paths = [&](const auto& fan, std::size_t k, double z_in, bool one_sided, std::vector<Path>& got) {
    got.clear();
    raw.clear();
    const double src_z = fan.source_depth();
    const double side = z_in >= src_z ? 1.0 : -1.0;
    double z = z_in;
    const double wd_k = (water.has_section && water.section.has_bottom) ? water.section.bottom_at(rings[k]) : water_depth;
    if (std::abs(z - src_z) < 1e-4) z = src_z + 1e-3;
    if (wd_k > 0.0) z = std::clamp(z, 1e-3, wd_k - 1e-3 * std::max(wd_k, 1.0));
    else z = std::max(z, 1e-3);
    fan.arrivals(k, z, raw);
    for (const RayArrival& q : raw) {
      if (one_sided && !(q.s_end * side > 0.0)) continue;
      if (q.n_bottom > 0 && !o.bottom) continue;
      double power = q.amplitude * q.amplitude;
      if (q.n_surface > 0) {
        if (const_surf_loss) {
          if (const_flat_surf_sq != 1.0) power *= std::pow(const_flat_surf_sq, q.n_surface);
        } else {
          const double flat = o.surface_coefficient * std::pow(10.0, -multipath_surface_loss_db(loss, q.grazing_surface) / 20.0);
          power *= std::pow(flat * flat, q.n_surface);
        }
      }
      if (q.n_bottom > 0) power *= bottom_power_factor(q);
      Path path{q.time, power * std::pow(10.0, -alpha * c_path * q.time / 10.0), 0.0};
      path.n = q.n_surface + q.n_bottom;
      got.push_back(path);
    }
  };

  // The scattered energy against delay of every pair of paths with at most `cap` boundary reflections each way: into
  // `low` the pairs with at most `split` each way, into `high` the rest.
  auto accumulate = [&](int cap, int split, std::vector<double>& low, std::vector<double>& high) {
    low.assign(n_bins, 0.0);
    high.assign(n_bins, 0.0);
    if (bottom || surface || !vol_sheets.empty()) {
      const double rise = own + (water_depth > 0.0 ? 2.0 * water_depth * cap + water_depth : 2.0 * own);
      const std::vector<double> fan_angles = launches(rise, rings.front(), rings.back(), o.ray_fan);
      auto eval_fans = [&](const auto& rx, const auto& tx) {
        if (bottom || surface) {
          static constexpr std::int64_t kChunks = 8;
          const std::size_t n_ring_total = rings.size();
          std::vector<std::vector<double>> chunk_low(static_cast<std::size_t>(kChunks), std::vector<double>(n_bins, 0.0));
          std::vector<std::vector<double>> chunk_high(static_cast<std::size_t>(kChunks), std::vector<double>(n_bins, 0.0));
          parallel_for_host(kChunks, [&](std::int64_t c_idx) {
            const auto uc = static_cast<std::size_t>(c_idx);
            const std::size_t k0 = (uc * n_ring_total) / static_cast<std::size_t>(kChunks);
            const std::size_t k1 = ((uc + 1) * n_ring_total) / static_cast<std::size_t>(kChunks);
            std::vector<double>& c_low = chunk_low[uc];
            std::vector<double>& c_high = chunk_high[uc];
            std::vector<RayArrival> loc_raw;
            std::vector<Path> loc_a, loc_b;
            std::vector<double> row_p(n_grid);
            for (int side = 0; side < 2; ++side) {
              const bool on_bottom = side == 0;
              if (on_bottom ? !bottom : !surface) continue;
              const std::vector<double>& table = on_bottom ? o.reverb_bottom_strength : o.reverb_surface_strength;
              for (std::size_t k = k0; k < k1; ++k) {
                paths(rx, k, on_bottom, loc_raw, loc_b);
                if (loc_b.empty()) continue;
                const std::vector<Path>* a_ptr = &loc_b;
                if (!one) {
                  paths(tx, k, on_bottom, loc_raw, loc_a);
                  if (loc_a.empty()) continue;
                  a_ptr = &loc_a;
                }
                const double area = rings[k] * d_rho;  // per radian of azimuth
                for (const Path& p : *a_ptr) {
                  const double t_rem = t_cut - p.t;
                  if (loc_b.front().t >= t_rem) break;  // both *a_ptr and loc_b are sorted by ascending .t
                  const double* r0 = table.data() + p.cell * n_grid;
                  const double* r1 = r0 + n_grid;
                  const double pf1 = 1.0 - p.frac, pf = p.frac;
                  for (std::size_t g_i = 0; g_i < n_grid; ++g_i) {
                    row_p[g_i] = pf1 * r0[g_i] + pf * r1[g_i];
                  }
                  const double pw = p.power * area;
                  for (const Path& q : loc_b) {
                    if (q.t >= t_rem) break;
                    const double t = p.t + q.t;
                    const auto at = static_cast<std::size_t>(t / bin);
                    if (at >= n_bins) continue;
                    const std::size_t j = q.cell;
                    const double strength = row_p[j] + q.frac * (row_p[j + 1] - row_p[j]);
                    (std::max(p.n, q.n) > split ? c_high : c_low)[at] += pw * q.power * strength;
                  }
                }
              }
            }
          });
          for (std::size_t uc = 0; uc < static_cast<std::size_t>(kChunks); ++uc) {
            for (std::size_t bi = 0; bi < n_bins; ++bi) {
              low[bi] += chunk_low[uc][bi];
              high[bi] += chunk_high[uc][bi];
            }
          }
        }
        for (const VolSheet& vs : vol_sheets) {
          for (std::size_t k = 0; k < rings.size(); ++k) {
            vol_paths(rx, k, vs.z, vs.one_sided, b);
            if (b.empty()) continue;
            if (one) a = b; else vol_paths(tx, k, vs.z, vs.one_sided, a);
            const double area = rings[k] * d_rho * vs.areal;
            for (const Path& p : a) {
              const double pw = p.power * area;
              for (const Path& q : b) {
                const double t = p.t + q.t;
                const auto at = static_cast<std::size_t>(t / bin);
                if (at >= n_bins) continue;
                (std::max(p.n, q.n) > split ? high : low)[at] += pw * q.power;
              }
            }
          }
        }
      };
      if (water.has_section) {
        const RayBottom fb{o.bottom, o.bottom_speed, o.bottom_density, o.bottom_attenuation, o.bottom_shear_speed,
                           o.bottom_shear_attenuation};
        const SectionRayFan rx(water.section, array_depth, rings, fan_angles, cap, 10.0, fb);
        const SectionRayFan tx_own = one ? SectionRayFan(water.section, array_depth, {rings.front()}, std::vector<double>{-0.1, 0.1}, 0, 10.0, fb)
                                         : SectionRayFan(water.section, projector_depth, rings, fan_angles, cap, 10.0, fb);
        eval_fans(rx, one ? rx : tx_own);
      } else {
        const RayFan rx(prof, array_depth, rings, fan_angles, cap, rx_queries);
        const RayFan tx_own = one ? RayFan(prof, array_depth, {rings.front()}, std::vector<double>{-0.1, 0.1}, 0)
                                  : RayFan(prof, projector_depth, rings, fan_angles, cap, tx_queries);
        eval_fans(rx, one ? rx : tx_own);
      }
    }
    if (vol_col && !(water_depth > 0.0)) {
      const double sv = std::pow(10.0, o.reverb_volume_db / 10.0);
      const double dR = 0.5 * c_path * bin;
      const double flat_surf = o.surface_coefficient * std::pow(10.0, -multipath_surface_loss_db(loss, 0.5) / 20.0);
      for (std::size_t at = 0; at < n_bins; ++at) {
        const double t_b = (static_cast<double>(at) + 0.5) * bin, R = 0.5 * c_path * t_b;
        if (!(R > 0.5 * dR)) continue;
        const double dz_direct = R + std::min(R, own);
        const double dz_refl = (cap >= 1 && R > own) ? (R - own) * (flat_surf * flat_surf) : 0.0;
        const double atten = std::pow(10.0, -2.0 * alpha * R / 10.0);
        low[at] += sv * dz_direct * dR / (R * R * R) * atten;
        if (dz_refl > 0.0) (1 > split ? high : low)[at] += sv * dz_refl * dR / (R * R * R) * atten;
      }
    }
  };
  // The energy through the compressed pulse at each delay, times the beam's integral.
  auto levels = [&](const std::vector<double>& energy) {
    std::vector<double> got(delays.size(), -kInf);
    for (std::size_t i = 0; i < delays.size(); ++i) {
      const double t = delays[i];
      if (!std::isfinite(t)) continue;
      const auto lo = static_cast<std::size_t>(std::max(0.0, std::floor((t - tail) / bin - 1.0)));
      const auto hi = std::min(energy.size(), static_cast<std::size_t>(std::ceil((t + tail) / bin + 1.0)));
      double sum = 0.0;
      for (std::size_t k = lo; k < hi; ++k) {
        if (energy[k] > 0.0) sum += energy[k] * compressed_power_average(t - (static_cast<double>(k) + 0.5) * bin, bin, sonar.bandwidth, sonar.cw ? sonar.pulse : 0.0);
      }
      got[i] = sum > 0.0 ? 10.0 * std::log10(psi * sum) : -kInf;
    }
    return got;
  };
  std::vector<double> low, high;
  if (o.reverb_max_bounces > 0) {                  // as many as configured
    const int cap = static_cast<int>(o.reverb_max_bounces);
    accumulate(cap, cap, low, high);
    return levels(low);
  }
  // Converged (CoverageOptions::reverb_max_bounces): from the rule's count B, trace to B + max(2, B / 4) and keep the
  // count once the reflections above B change no level by more than reverb_converge_db; else start again from twice as many.
  const int ceiling = static_cast<int>(std::max<std::int64_t>(o.reverb_bounce_cap, 3));
  int start = static_cast<int>(water_depth > 0.0 ? std::clamp(std::ceil(0.4 * rho_max / water_depth), 3.0, 40.0) : 3.0);
  start = std::min(start, ceiling);
  for (;;) {
    const int cap = std::min(start + std::max(2, (start + 3) / 4), ceiling);
    accumulate(cap, start, low, high);
    const std::vector<double> without = levels(low);
    for (std::size_t k = 0; k < low.size(); ++k) low[k] += high[k];
    std::vector<double> with = levels(low);
    double change = 0.0;
    for (std::size_t i = 0; i < with.size(); ++i) {
      if (std::isfinite(with[i])) change = std::max(change, std::isfinite(without[i]) ? with[i] - without[i] : kInf);
    }
    if (change <= o.reverb_converge_db || cap >= ceiling) {
      out = with;
      break;
    }
    start = std::min(2 * cap, ceiling);
  }
  return out;
}

MultipathProfile water_profile(const ProfileOptions& po, const LadderProfile* ladder, const std::vector<double>& ssp_depth,
                               const std::vector<double>& ssp_speed, bool use_gradient, double gradient, double gradient_sigma, double own,
                               double sound, double water) {
  MultipathProfile w;
  w.gradient_sigma = gradient_sigma;
  LadderProfile base;
  if (ladder != nullptr) {
    base = *ladder;
  } else if (!ssp_depth.empty()) {
    base.rung = "supplied";
    base.depth = ssp_depth;
    base.speed = ssp_speed;
    if (!po.supplied_sigma_profile.empty() && po.supplied_sigma_profile.size() == ssp_depth.size()) {
      base.sigma = po.supplied_sigma_profile;
    } else if (po.supplied_sigma > 0.0) {
      base.sigma.assign(ssp_depth.size(), po.supplied_sigma);
    }
  } else {
    base.rung = use_gradient ? "gradient" : "none";
  }
  const double g = use_gradient ? gradient : 0.0;
  w.rung = base.rung;
  w.depth = base.depth;
  w.speed = base.speed;
  w.sigma = base.sigma;
  if (std::isfinite(base.gradient_sigma)) w.gradient_sigma = base.gradient_sigma;   // a provenance's cap (environment.cpp)
  w.sigma_far = base.sigma_far;
  w.cast_distance = base.cast_distance;
  w.decorrelation = base.decorrelation;
  if (base.source == "climatology" && !base.anchored) w.withhold = "profile_unanchored";
  if (w.depth.empty()) {
    const double bottom = std::max({std::isfinite(water) ? water : 0.0, own, 0.0}) + 10000.0;
    w.depth = {0.0, bottom};
    w.speed = {sound - g * own, sound + g * (bottom - own)};
  }
  if (po.ensemble) {
    std::vector<double> knots;
    std::vector<std::vector<double>> speeds;
    profile_ensemble(po, base, own, sound, g, gradient_sigma, water, knots, speeds);
    if (w.sigma.size() == w.depth.size()) {
      std::vector<double> sigma(knots.size());
      for (std::size_t i = 0; i < knots.size(); ++i) {
        const double z = knots[i];
        if (z <= w.depth.front()) sigma[i] = w.sigma.front();
        else if (z >= w.depth.back()) sigma[i] = w.sigma.back();
        else {
          const auto k = static_cast<std::size_t>(std::upper_bound(w.depth.begin(), w.depth.end(), z) - w.depth.begin());
          sigma[i] = w.sigma[k - 1] + (z - w.depth[k - 1]) / (w.depth[k] - w.depth[k - 1]) * (w.sigma[k] - w.sigma[k - 1]);
        }
      }
      w.sigma = sigma;
      if (w.sigma_far.size() == w.depth.size()) {
        std::vector<double> far(knots.size());
        for (std::size_t i = 0; i < knots.size(); ++i) {
          const double z = knots[i];
          if (z <= w.depth.front()) far[i] = w.sigma_far.front();
          else if (z >= w.depth.back()) far[i] = w.sigma_far.back();
          else {
            const auto k = static_cast<std::size_t>(std::upper_bound(w.depth.begin(), w.depth.end(), z) - w.depth.begin());
            far[i] = w.sigma_far[k - 1] + (z - w.depth[k - 1]) / (w.depth[k] - w.depth[k - 1]) * (w.sigma_far[k] - w.sigma_far[k - 1]);
          }
        }
        w.sigma_far = far;
      } else {
        w.sigma_far.clear();
      }
    }
    w.depth = knots;
    w.speed = speeds.front();
    w.ensemble.assign(speeds.begin() + 1, speeds.end());
  }
  return w;
}

std::string coverage_site_missing(const CoverageOptions& o) {
  const bool depth = std::isfinite(o.water_depth) && o.water_depth > 0.0;
  if (depth && o.bottom) return "";
  return std::string("coverage needs the site's water depth and bottom, and ") + (depth ? "" : "coverage_water_depth (metres)") + (!depth && !o.bottom ? " and " : "") +
         (o.bottom ? "" : "coverage_bottom=1 with coverage_bottom_speed, coverage_bottom_density, coverage_bottom_attenuation") + (!depth && !o.bottom ? " are" : " is") +
         " not given. Neither has a default: without them the picture would be the deep-water one, in which nothing returns from the bottom, and it would say "
         "that targets the chain detects cannot be seen";
}

bool set_coverage_option(CoverageOptions& o, const std::string& key, const std::string& value) {
  const std::string prefix = "coverage";
  if (key.compare(0, prefix.size(), prefix) != 0) return false;
  const auto v = [&] { return option_number(key, value); };
  const auto i = [&] { return option_integer(key, value); };
  const auto on = [&] { return option_flag(key, value); };
  if (key == prefix) {
    o.enabled = on();
    return true;
  }
  if (key.size() < prefix.size() + 2 || key[prefix.size()] != '_') return false;
  const std::string k = key.substr(prefix.size() + 1);
  if (k == "classes") {
    o.classes.clear();
    std::istringstream all(value);
    for (std::string item; std::getline(all, item, ';');) {
      std::istringstream one(item);
      std::string name, ts, lo, hi;
      if (!(std::getline(one, name, ':') && std::getline(one, ts, ':') && std::getline(one, lo, ':') && std::getline(one, hi, ':'))) return false;
      o.classes.push_back({name, option_number(key, ts), option_number(key, lo), option_number(key, hi)});
    }
  }
  else if (k == "source_level_db") o.source_level_db = v();
  else if (k == "noise_spectrum_db") o.noise_spectrum_db = v();
  else if (k == "array_gain_db") o.array_gain_db = v();
  else if (k == "absorption_db_per_km") o.absorption_db_per_km = v();
  else if (k == "pd") o.pd = v();
  else if (k == "pd_snr_db") o.pd_snr_db = option_numbers(key, value);
  else if (k == "pd_value") o.pd_value = option_numbers(key, value);
  else if (k == "range_first") o.range_first = v();
  else if (k == "range_last") o.range_last = v();
  else if (k == "n_ranges") o.n_ranges = i();
  else if (k == "n_depths") o.n_depths = i();
  else if (k == "n_report") o.n_report = i();
  else if (k == "recommend") o.recommend = on();
  else if (k == "own_depth_min") o.own_depth_min = v();
  else if (k == "own_depth_max") o.own_depth_max = v();
  else if (k == "bottom_clearance") o.bottom_clearance = v();
  else if (k == "n_own") o.n_own = i();
  else if (k == "refresh_depth") o.refresh_depth = v();
  else if (k == "refresh_water_depth") o.refresh_water_depth = v();
  else if (k == "refresh_speed") o.refresh_speed = v();
  else if (k == "surface_coefficient") o.surface_coefficient = v();
  else if (k == "surface_rms_height") o.surface_rms_height = v();
  else if (k == "surface_loss_db") o.surface_loss_db = v();
  else if (k == "surface_loss_grazing") o.surface_loss_grazing = option_numbers(key, value);
  else if (k == "surface_loss_table_db") o.surface_loss_table_db = option_numbers(key, value);
  else if (k == "bottom") o.bottom = on();
  else if (k == "bottom_speed") o.bottom_speed = v();
  else if (k == "bottom_density") o.bottom_density = v();
  else if (k == "bottom_attenuation") o.bottom_attenuation = v();
  else if (k == "bottom_shear_speed") o.bottom_shear_speed = option_nonnegative(key, value);
  else if (k == "bottom_shear_attenuation") o.bottom_shear_attenuation = option_nonnegative(key, value);
  else if (k == "water_depth") o.water_depth = v();
  else if (k == "ray_fan") o.ray_fan = i();
  else if (k == "max_bounces") o.max_bounces = i();
  else if (k == "max_arrivals") o.max_arrivals = i();
  else if (k == "null_db") o.null_db = v();
  else if (k == "surface_z") o.surface_z = v();
  else if (k == "reverb") {
    o.reverb = i();
    if (o.reverb < 0 || o.reverb > 2) throw std::invalid_argument(key + ": 0 (off), 1 (included) or 2 (not included: no scattering given)");
  }
  else if (k == "reverb_grazing") o.reverb_grazing = option_numbers(key, value);
  else if (k == "reverb_bottom_strength") o.reverb_bottom_strength = option_numbers(key, value);
  else if (k == "reverb_surface_strength") o.reverb_surface_strength = option_numbers(key, value);
  else if (k == "reverb_beam_integral") o.reverb_beam_integral = option_nonnegative(key, value);
  else if (k == "reverb_rings") o.reverb_rings = i();
  else if (k == "reverb_max_bounces") o.reverb_max_bounces = i();
  else if (k == "reverb_note") o.reverb_note = value;
  else if (k == "reverb_steer") o.reverb_steer = v();
  else if (k == "reverb_converge_db") o.reverb_converge_db = option_nonnegative(key, value);
  else if (k == "reverb_bounce_cap") o.reverb_bounce_cap = i();
  else if (k == "reverb_rows_gain_db") o.reverb_rows_gain_db = option_nonnegative(key, value);
  else if (k == "reverb_rows_gain_against_reverb_db") o.reverb_rows_gain_against_reverb_db = option_nonnegative(key, value);
  else if (k == "echo_coherent") o.echo_coherent = on();
  else if (k == "reverb_volume_db" || k == "volume_scattering_db_m3" || k == "volume_scattering_strength_db") {
    if (value == "none" || value == "None" || value.empty()) {
      o.reverb_volume_db = -kInf;
    } else {
      const double sv = v();
      if (std::isnan(sv)) throw std::invalid_argument(key + ": must be a number or -inf");
      o.reverb_volume_db = sv;
    }
  }
  else if (k == "reverb_volume_layers") {
    o.reverb_volume_z.clear();
    o.reverb_volume_strength.clear();
    std::istringstream all(value);
    for (std::string item; std::getline(all, item, ';');) {
      if (item.empty()) continue;
      std::istringstream one(item);
      std::string zs, ss;
      if (!(std::getline(one, zs, ':') && std::getline(one, ss, ':'))) return false;
      const double z = option_nonnegative(key, zs), s = option_nonnegative(key, ss);
      o.reverb_volume_z.push_back(z);
      o.reverb_volume_strength.push_back(s);
    }
  }
  else if (k == "reverb_k_shape" || k == "k_shape") {
    if (value == "none" || value == "None" || value == "inf" || value == "+inf" || value.empty()) {
      o.reverb_k_shape = kInf;
    } else {
      const double nu = v();
      if (std::isnan(nu) || !(nu > 0.0)) throw std::invalid_argument(key + ": must be positive (or inf for Rayleigh)");
      o.reverb_k_shape = nu;
    }
  }
  else if (k == "reverb_k_pfa" || k == "k_pfa") {
    const double pf = v();
    if (std::isnan(pf) || !(pf > 0.0 && pf < 1.0)) throw std::invalid_argument(key + ": must lie strictly between 0 and 1");
    o.reverb_k_pfa = pf;
  }
  else if (k == "workers") {
    const std::int64_t w = i();
    if (w < 0) throw std::invalid_argument(key + ": must be at least 0 (0: auto, >= 1: explicit workers)");
    o.workers = w;
  }
  else return false;
  return true;
}

CoverageField coverage_field(const MultipathProfile& water, double water_depth, double array_depth, double projector_depth,
                             const std::vector<double>& ranges, const std::vector<double>& depths, const CoverageOptions& o, const CoverageSonar& sonar) {
  const std::size_t n_r = ranges.size(), n_d = depths.size();
  CoverageField f;
  f.factor_db.assign(n_d * n_r, -kInf);
  f.coherent_db.assign(n_d * n_r, -kInf);
  f.incoherent_db.assign(n_d * n_r, -kInf);
  f.direct.assign(n_d * n_r, 0);
  f.slant.assign(n_d * n_r, 0.0);
  f.delay.assign(n_d * n_r, kNaN);
  f.reverb_db.assign(n_d * n_r, -kInf);
  if (n_r == 0 || n_d == 0) return f;
  const RayProfile prof = water.has_section ? water.section.to_ray_profile(0) : RayProfile(water.depth, water.speed, water_depth);
  const double c_top = prof.speed.front(), c_bot = prof.speed.back();
  const double deepest = *std::max_element(depths.begin(), depths.end());
  const double own = std::max(array_depth, projector_depth);
  const auto bounces = static_cast<int>(std::max<std::int64_t>(o.max_bounces, 1));
  const double wd_rise = (water.has_section && water.section.has_bottom) ? water.section.max_bottom : water_depth;
  const double rise = own + deepest + (o.bottom && wd_rise > 0.0 ? 2.0 * wd_rise * bounces : 2.0 * std::max(own, deepest));
  const std::vector<double> fan_angles = launches(rise, ranges.front(), ranges.back(), o.ray_fan);
  const bool one = std::abs(projector_depth - array_depth) < 1e-6;
  const LegPrecomp leg_pre(o, sonar.f_centre, c_top, c_bot);
  auto eval_grid = [&](const auto& rx, const auto& tx) {
    parallel_for_host(static_cast<std::int64_t>(n_d), [&](std::int64_t d_idx) {
    const auto d = static_cast<std::size_t>(d_idx);
    std::vector<RayArrival> raw;
    std::vector<Leg> a, b;
    std::vector<double> tau, when, power;
    std::vector<cd> coherent;
    for (std::size_t i = 0; i < n_r; ++i) {
      const std::size_t at = d * n_r + i;
      const double r_rx = std::hypot(ranges[i], depths[d] - array_depth), r_tx = std::hypot(ranges[i], depths[d] - projector_depth);
      f.slant[at] = std::sqrt(r_rx * r_tx);
      leg(rx, i, depths[d], o, leg_pre, c_top, c_bot, raw, b);
      if (one) a = b; else leg(tx, i, depths[d], o, leg_pre, c_top, c_bot, raw, a);
      if (a.empty() || b.empty()) continue;
      bool da = false, db = false;
      cd sum = 0.0;
      double all = 0.0;
      for (const Leg& q : a) da = da || q.direct;
      for (const Leg& q : b) {
        db = db || q.direct;
        sum += q.coh * q.phase;
        all += q.power;
      }
      f.direct[at] = da && db;
      f.coherent_db[at] = 20.0 * std::log10(std::max(std::abs(sum) * r_rx, 1e-300));
      f.incoherent_db[at] = 10.0 * std::log10(std::max(all * r_rx * r_rx, 1e-300));
      // The two-way arrivals through the compressed pulse.
      tau.clear();
      coherent.clear();
      power.clear();
      if (one) {
        const std::size_t m_legs = b.size();
        for (std::size_t pi = 0; pi < m_legs; ++pi) {
          const Leg& p = b[pi];
          {
            const cd c = (p.coh * p.coh) * (p.phase * p.phase);
            const double pw = p.pair ? std::max(p.power * p.power - std::norm(c), 0.0) : p.power * p.power;
            tau.push_back(p.t + p.t);
            coherent.push_back(p.pair ? c : cd(0.0, 0.0));
            power.push_back(pw);
          }
          for (std::size_t qi = pi + 1; qi < m_legs; ++qi) {
            const Leg& q = b[qi];
            const cd c = (p.coh * q.coh) * (p.phase * q.phase);
            const bool pair = p.pair && q.pair;
            const double pw = pair ? std::max(p.power * q.power - std::norm(c), 0.0) : p.power * q.power;
            tau.push_back(p.t + q.t);
            coherent.push_back(pair ? (2.0 * c) : cd(0.0, 0.0));
            power.push_back(2.0 * pw);
          }
        }
      } else {
        for (const Leg& p : a) {
          for (const Leg& q : b) {
            const double t = p.t + q.t;
            const cd c = (p.coh * q.coh) * (p.phase * q.phase);
            const bool pair = p.pair && q.pair;
            tau.push_back(t);
            coherent.push_back(pair ? c : cd(0.0, 0.0));
            power.push_back(pair ? std::max(p.power * q.power - std::norm(c), 0.0) : p.power * q.power);
          }
        }
      }
      when = tau;
      std::sort(when.begin(), when.end());
      when.erase(std::unique(when.begin(), when.end()), when.end());
      const std::size_t n_t = when.size();
      const double two_over_bw = 2.0 / sonar.bandwidth;
      for (std::size_t k = 0; k + 1 < n_t; ++k) {
        const double gap = when[k + 1] - when[k];
        if (gap < two_over_bw) {
          when.push_back(when[k] + 0.25 * gap);
          when.push_back(when[k] + 0.50 * gap);
          when.push_back(when[k] + 0.75 * gap);
        }
      }
      double best = 0.0, t_best = kNaN;
      const std::size_t n_tau = tau.size();
      const double bw = sonar.bandwidth;
      for (double t : when) {
        cd amp = 0.0;
        double p = 0.0;
        for (std::size_t k = 0; k < n_tau; ++k) {
          const double x = bw * (t - tau[k]);
          const double s = (x == 0.0) ? 1.0 : sinc(x);
          amp += coherent[k] * s;
          p += power[k] * (s * s);
        }
        const double v = std::norm(amp) + p;
        if (v > best || std::isnan(t_best)) t_best = t;
        best = std::max(best, v);
      }
      f.delay[at] = t_best;
      f.factor_db[at] = 10.0 * std::log10(std::max(best * (r_rx * r_tx) * (r_rx * r_tx), 1e-300));
    }
    });
  };
  if (water.has_section) {
    const RayBottom fb{o.bottom, o.bottom_speed, o.bottom_density, o.bottom_attenuation, o.bottom_shear_speed,
                       o.bottom_shear_attenuation};
    const SectionRayFan rx_s(water.section, array_depth, ranges, fan_angles, bounces, 10.0, fb);
    const SectionRayFan tx_s_own = one ? SectionRayFan(water.section, array_depth, {ranges.front()}, std::vector<double>{-0.1, 0.1}, 0, 10.0, fb)
                                       : SectionRayFan(water.section, projector_depth, ranges, fan_angles, bounces, 10.0, fb);
    eval_grid(rx_s, one ? rx_s : tx_s_own);
  } else {
    const RayFan rx(prof, array_depth, ranges, fan_angles, bounces, depths);
    const RayFan tx_own = one ? RayFan(prof, array_depth, {ranges.front()}, std::vector<double>{-0.1, 0.1}, 0)
                              : RayFan(prof, projector_depth, ranges, fan_angles, bounces, depths);
    eval_grid(rx, one ? rx : tx_own);
  }
  if (o.reverb == 1) {
    const double psi = o.reverb_beam_integral > 0.0 ? o.reverb_beam_integral : sonar.beam_integral;
    f.reverb_db = coverage_reverberation_db(water, water_depth, array_depth, projector_depth, f.delay, o, sonar, psi);
  }
  return f;
}

double coverage_k_threshold_inflation_db(double k_shape, double pfa) {
  if (std::isnan(pfa) || !(pfa > 0.0 && pfa < 1.0)) throw std::invalid_argument("coverage_k_threshold_inflation_db: pfa must lie in (0, 1)");
  if (std::isnan(k_shape) || !(k_shape > 0.0)) throw std::invalid_argument("coverage_k_threshold_inflation_db: k_shape must be positive");
  if (!std::isfinite(k_shape) || k_shape >= 1.0e10) return 0.0;
  const double t_ray = -std::log(pfa);
  if (k_shape >= 1.0e5) return std::max(0.0, 10.0 / std::log(10.0) * (t_ray - 2.0) / (2.0 * k_shape));
  auto log_exc = [k_shape](double t) {
    constexpr int kN = 128;
    const double x = 2.0 * std::sqrt(k_shape * t);
    const double u0 = std::asinh(k_shape / x);
    const double curv = std::hypot(x, k_shape);
    const double span = 16.0 / std::sqrt(curv) + 3.0 / std::sqrt(std::max(x, 0.25));
    const double du = 2.0 * span / static_cast<double>(kN);
    const double f0 = k_shape * u0 - curv;
    double s = 0.0;
    for (int k = 0; k <= kN; ++k) {
      const double u = (u0 - span) + static_cast<double>(k) * du;
      const double w = (k == 0 || k == kN) ? 0.5 : 1.0;
      s += w * std::exp((k_shape * u - x * std::cosh(u)) - f0);
    }
    double lead = 0.0;
    if (k_shape >= 50.0) {
      const double x2 = x * x;
      lead = k_shape * std::log1p(x2 / (2.0 * k_shape * (k_shape + curv))) - x2 / (k_shape + curv) +
             0.5 * std::log(k_shape / (2.0 * kPi)) - 1.0 / (12.0 * k_shape) + 1.0 / (360.0 * k_shape * k_shape * k_shape);
    } else {
      lead = k_shape * std::log(0.5 * (k_shape + curv)) - curv - std::lgamma(k_shape);
    }
    return lead + std::log(s * du);
  };
  const double target = std::log(pfa);
  double lo = std::log(t_ray), hi = lo + std::max(0.5, 8.0 / std::sqrt(std::max(k_shape, 0.05)));
  while (log_exc(std::exp(hi)) > target) hi += 6.0;
  for (int it = 0; it < 60; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (log_exc(std::exp(mid)) > target) lo = mid; else hi = mid;
  }
  return std::max(0.0, 10.0 * std::log10(std::exp(0.5 * (lo + hi)) / t_ray));
}

double coverage_snr_db(const CoverageOptions& o, const CoverageSonar& sonar, double slant, double ts_db, double factor_db) {
  const double tl = 20.0 * std::log10(std::max(slant, 1.0)) + o.absorption_db_per_km * slant / 1000.0;
  return o.source_level_db - 2.0 * tl + ts_db - (o.noise_spectrum_db + 10.0 * std::log10(sonar.bandwidth)) + 10.0 * std::log10(sonar.bandwidth * sonar.pulse) +
         o.array_gain_db + factor_db;
}

double coverage_snr_db(const CoverageOptions& o, const CoverageSonar& sonar, double slant, double ts_db, double factor_db, double reverb_db) {
  const double noise_only = coverage_snr_db(o, sonar, slant, ts_db, factor_db);
  if (o.reverb != 1 || !(reverb_db > -kInf)) return noise_only;          // -inf and NaN: no reverberation
  const double tl = 20.0 * std::log10(std::max(slant, 1.0)) + o.absorption_db_per_km * slant / 1000.0;
  const double echo = o.source_level_db - 2.0 * tl + ts_db + factor_db;
  const double noise = echo - noise_only;          // the noise after processing, in the echo's units
  // combine(SNR + G, SRR + g - dK) - G with G the rows' gain against noise (CoverageOptions::reverb_rows_gain_db; 0: as one row),
  // g their gain against reverberation (reverb_rows_gain_against_reverb_db; 0: none), and dK the opt-in K-tail inflation (0 for inf = Rayleigh)
  double excess = o.source_level_db + reverb_db - noise + o.reverb_rows_gain_db;
  if (o.reverb_rows_gain_against_reverb_db != 0.0) excess -= o.reverb_rows_gain_against_reverb_db;
  if (std::isfinite(o.reverb_k_shape) && o.reverb_k_shape > 0.0) excess += coverage_k_threshold_inflation_db(o.reverb_k_shape, o.reverb_k_pfa);
  return noise_only - 10.0 * std::log10(1.0 + std::pow(10.0, excess / 10.0));
}

double coverage_pd(const CoverageOptions& o, double snr_db) {
  const std::vector<double>&x = o.pd_snr_db, &y = o.pd_value;
  if (x.empty() || x.size() != y.size()) return kNaN;
  if (!(snr_db > x.front())) return y.front();
  if (snr_db >= x.back()) return y.back();
  const auto hi = static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), snr_db) - x.begin());
  return y[hi - 1] + (snr_db - x[hi - 1]) / (x[hi] - x[hi - 1]) * (y[hi] - y[hi - 1]);
}

const std::string& Coverage::update(const PingRecord& record, const Vec3d& origin, double water_depth, const MultipathProfile& water) {
  const Waveform& w = record.transmit.waveform;
  const Samples& s = record.samples;
  const double f_lo = std::min(w.f_start, w.f_stop), f_hi = std::max(w.f_start, w.f_stop);
  CoverageSonar sonar;
  sonar.f_centre = 0.5 * (f_lo + f_hi);
  sonar.bandwidth = f_hi > f_lo ? f_hi - f_lo : 1.0 / w.duration;
  sonar.pulse = w.duration;
  sonar.cw = !(f_hi > f_lo);
  const double c = record.environment.sound_speed;
  const double r0 = 0.5 * c * s.start_time, r1 = 0.5 * c * (s.start_time + static_cast<double>(s.n_samples - 1) / s.sample_rate - w.duration);
  const double projector = world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm).z - opt_.surface_z;
  if (opt_.reverb == 1 && !(opt_.reverb_beam_integral > 0.0)) {     // the array's beam, once (the geometry does not change)
    if (!(psi_ > 0.0)) psi_ = coverage_beam_integral(record, opt_.reverb_steer);
    sonar.beam_integral = psi_;
  }
  MultipathProfile through = water;
  if (through.depth.empty()) {                      // nothing known: isovelocity at the vehicle's sound speed
    through.depth = {0.0, 1.0};
    through.speed = {c, c};
  }
  return update(sonar, r0, r1, origin.z - opt_.surface_z, projector, water_depth, through);
}

const std::string& Coverage::update(const CoverageSonar& sonar, double range_first, double range_last, double array_depth, double projector_depth,
                                    double water_depth, const MultipathProfile& water) {
  // The water depth of this ping (elevation.water_depth, navigation), else section bathymetry at r=0, else site (`water_depth`), else unknown.
  const double sec_wd = (water.has_section && water.section.has_bottom) ? water.section.bottom_at(0.0) : 0.0;
  const double wd_in = (std::isfinite(water_depth) && water_depth > 0.0) ? water_depth : sec_wd;
  const bool from_site = !(std::isfinite(wd_in) && wd_in > 0.0) && std::isfinite(opt_.water_depth) && opt_.water_depth > 0.0;
  const double water_now = from_site ? opt_.water_depth : (std::isfinite(wd_in) && wd_in > 0.0 ? wd_in : 0.0);
  const double r0 = opt_.range_first > 0.0 ? opt_.range_first : std::max(range_first, 50.0), r1 = opt_.range_last > 0.0 ? opt_.range_last : range_last;
  // The alternatives use the same bearing slice as the current depth. The
  // local profile alone cannot identify a front farther along that slice.
  const bool same_section = have_section_ == water.has_section && (!water.has_section || section_hash_ == water.section_hash);
  if (!same_section) candidates_.reset();
  bool same = have_ && same_section &&
              water.rung == rung_ && std::abs(array_depth - own_) < opt_.refresh_depth && std::abs(water_now - water_) < opt_.refresh_water_depth &&
              (water_now > 0.0) == (water_ > 0.0) && sonar.cw == cw_ && std::abs(sonar.f_centre - f_centre_) <= 1e-6 &&
              std::abs(sonar.bandwidth - bandwidth_) <= 1e-6 && std::abs(sonar.pulse - pulse_) <= 1e-6 &&
              std::abs(r0 - r0_) <= 1e-3 && std::abs(r1 - r1_) <= 1e-3;
  // The profile then and now, each at the other's knots (a built profile gains knots as the vehicle samples).
  auto at = [](const std::vector<double>& d, const std::vector<double>& c, double z) {
    if (z <= d.front()) return c.front();
    if (z >= d.back()) return c.back();
    const auto k = static_cast<std::size_t>(std::upper_bound(d.begin(), d.end(), z) - d.begin());
    return c[k - 1] + (z - d[k - 1]) / (d[k] - d[k - 1]) * (c[k] - c[k - 1]);
  };
  for (std::size_t i = 0; same && i < depth_.size(); ++i) same = std::abs(at(water.depth, water.speed, depth_[i]) - speed_[i]) < opt_.refresh_speed;
  for (std::size_t i = 0; same && i < water.depth.size(); ++i) same = std::abs(at(depth_, speed_, water.depth[i]) - water.speed[i]) < opt_.refresh_speed;
  if (same) {
    refreshed_ = false;
    const std::size_t pos = json_.find("\"age_pings\": ");
    if (pos != std::string::npos) {
      const std::size_t end = json_.find_first_of(",}", pos);
      const long age = std::atol(json_.substr(pos + 13, end - pos - 13).c_str()) + 1;
      json_.replace(pos + 13, end - pos - 13, std::to_string(age));
    }
    return json_;
  }
  const auto t_start = std::chrono::steady_clock::now();
  refreshed_ = true;
  have_ = true;
  have_section_ = water.has_section;
  section_hash_ = water.section_hash;
  own_ = array_depth;
  water_ = water_now;
  cw_ = sonar.cw;
  f_centre_ = sonar.f_centre;
  bandwidth_ = sonar.bandwidth;
  pulse_ = sonar.pulse;
  r0_ = r0;
  r1_ = r1;
  rung_ = water.rung;
  depth_ = water.depth;
  speed_ = water.speed;
  pd_.clear();
  ranges_.clear();
  std::ostringstream s;
  s << std::setprecision(6);
  auto fail = [&](const std::string& why) -> const std::string& {
    json_ = "\"coverage\": {\"error\": \"" + why + "\", \"age_pings\": 0}";
    return json_;
  };
  if (opt_.classes.empty()) return fail("no target classes configured");
  if (!(std::isfinite(opt_.source_level_db) && std::isfinite(opt_.noise_spectrum_db) && std::isfinite(opt_.array_gain_db) && std::isfinite(opt_.absorption_db_per_km))) {
    return fail("the link budget is not configured (source level, noise spectrum, array gain, absorption)");
  }
  if (opt_.pd_snr_db.size() < 2 || opt_.pd_snr_db.size() != opt_.pd_value.size()) return fail("no detection-probability table");
  if (!(array_depth > 0.0) || !(projector_depth > 0.0)) return fail("the sonar is not below the surface");
  if (opt_.reverb == 1) {
    const std::size_t ng = opt_.reverb_grazing.size();
    const bool has_boundary = ng >= 2 && (opt_.reverb_bottom_strength.size() == ng * ng || opt_.reverb_surface_strength.size() == ng * ng);
    const bool has_volume = std::isfinite(opt_.reverb_volume_db) || (!opt_.reverb_volume_z.empty() && opt_.reverb_volume_z.size() == opt_.reverb_volume_strength.size());
    if (!has_boundary && !has_volume) {
      return fail("reverberation is included but no scattering-strength table matches the grazing grid");
    }
    if (!(opt_.reverb_beam_integral > 0.0 || sonar.beam_integral > 0.0)) return fail("reverberation is included but the beam's integral over azimuth is not known");
  }
  if (!(r1 > r0)) return fail("no range window");
  const std::int64_t n_r = std::max<std::int64_t>(opt_.n_ranges, 4);
  for (std::int64_t i = 0; i < n_r; ++i) ranges_.push_back(r0 + (r1 - r0) * static_cast<double>(i) / static_cast<double>(n_r - 1));
  const std::vector<ClassResult> now = evaluate(opt_, sonar, ranges_, water, water_now, array_depth, projector_depth, true);
  for (const ClassResult& r : now) pd_.push_back(r.worst);
  auto reach = [](const std::vector<ClassResult>& rs) {
    double least = kInf, total = 0.0;
    for (const ClassResult& r : rs) {
      if (!r.present) continue;
      least = std::min(least, r.max_range);
      total += r.max_range;
    }
    return std::make_pair(std::isfinite(least) ? least : 0.0, total);
  };
  // Other own depths the platform may take.
  double best_depth = array_depth;
  std::vector<ClassResult> best = now;
  const double offset = projector_depth - array_depth;
  double deepest = opt_.own_depth_max;
  if (water_now > 0.0) deepest = std::min(deepest, water_now - opt_.bottom_clearance - std::max(offset, 0.0));
  if (opt_.recommend && opt_.n_own > 1 && deepest > opt_.own_depth_min) {
    const CoverageCandidates* c = candidates_.get();
    const bool reuse = c != nullptr && c->water_depth == water_now && c->offset == offset && c->f_centre == sonar.f_centre && c->bandwidth == sonar.bandwidth &&
                       c->pulse == sonar.pulse && c->beam_integral == sonar.beam_integral && c->rung == water.rung && c->depth == water.depth &&
                       c->speed == water.speed && c->ranges == ranges_;
    if (!reuse) {
      auto made = std::make_shared<CoverageCandidates>();
      made->water_depth = water_now;
      made->offset = offset;
      made->f_centre = sonar.f_centre;
      made->bandwidth = sonar.bandwidth;
      made->pulse = sonar.pulse;
      made->beam_integral = sonar.beam_integral;
      made->rung = water.rung;
      made->depth = water.depth;
      made->speed = water.speed;
      made->ranges = ranges_;
      candidates_ = made;
    }
    std::vector<std::size_t> order_slots;
    std::vector<std::size_t> missing_slots;
    for (std::int64_t i = 0; i < opt_.n_own; ++i) {
      const double z = opt_.own_depth_min + (deepest - opt_.own_depth_min) * static_cast<double>(i) / static_cast<double>(opt_.n_own - 1);
      if (!(z + offset > 0.0)) continue;
      std::size_t slot = 0;
      while (slot < candidates_->own.size() && candidates_->own[slot] != z) ++slot;
      if (slot == candidates_->own.size()) {
        candidates_->own.push_back(z);
        if (z == array_depth) {
          std::vector<ClassResult> copy_now = now;
          for (ClassResult& cr : copy_now) {
            cr.blind.clear();
            cr.nulls.clear();
          }
          candidates_->results.push_back(std::move(copy_now));
        } else {
          candidates_->results.emplace_back();
          missing_slots.push_back(slot);
        }
      }
      order_slots.push_back(slot);
    }
    // An outer OpenMP team serializes the ray fan inside each depth. When
    // there are at least two host threads per depth, let the heavier section
    // fans use the full team instead. Explicit worker settings stay unchanged.
    const bool parallel_rays = water.has_section && opt_.workers == 0 &&
        static_cast<std::size_t>(sonar::detail::host_thread_limit()) >= 2 * missing_slots.size();
    if (opt_.workers == 0 && missing_slots.size() > 1 && !parallel_rays) {
      parallel_for_host(static_cast<std::int64_t>(missing_slots.size()), [&](std::int64_t idx) {
        const std::size_t slot = missing_slots[static_cast<std::size_t>(idx)];
        const double z = candidates_->own[slot];
        candidates_->results[slot] = evaluate(opt_, sonar, ranges_, water, water_now, z, z + offset, false);
      });
    } else if (opt_.workers > 1 && missing_slots.size() > 1) {
      const std::size_t n_threads = std::min(static_cast<std::size_t>(opt_.workers), missing_slots.size());
      std::atomic<std::size_t> next{0};
      std::vector<std::thread> pool;
      pool.reserve(n_threads);
      for (std::size_t t = 0; t < n_threads; ++t) {
        pool.emplace_back([&]() {
          for (;;) {
            const std::size_t idx = next.fetch_add(1);
            if (idx >= missing_slots.size()) break;
            const std::size_t slot = missing_slots[idx];
            const double z = candidates_->own[slot];
            candidates_->results[slot] = evaluate(opt_, sonar, ranges_, water, water_now, z, z + offset, false);
          }
        });
      }
      for (std::thread& th : pool) th.join();
    } else {
      for (std::size_t slot : missing_slots) {
        const double z = candidates_->own[slot];
        candidates_->results[slot] = evaluate(opt_, sonar, ranges_, water, water_now, z, z + offset, false);
      }
    }
    for (std::size_t slot : order_slots) {
      const double z = candidates_->own[slot];
      const std::vector<ClassResult>& there = candidates_->results[slot];
      const auto a = reach(there), b = reach(best);
      const double step = (r1 - r0) / static_cast<double>(n_r - 1);
      if (a.first > b.first + 0.5 * step || (std::abs(a.first - b.first) <= 0.5 * step && a.second > b.second + 0.5 * step)) {
        best = there;
        best_depth = z;
      }
    }
  }
  // The profiles the water may also be (elevation.profile.ensemble): the span of each class's greatest range.
  std::vector<double> span_lo(now.size(), kInf), span_hi(now.size(), -kInf);
  if (opt_.workers == 0 && water.ensemble.size() > 1) {
    std::vector<std::vector<ClassResult>> members(water.ensemble.size());
    parallel_for_host(static_cast<std::int64_t>(water.ensemble.size()), [&](std::int64_t idx) {
      const auto u = static_cast<std::size_t>(idx);
      MultipathProfile member;
      member.depth = water.depth;
      member.speed = water.ensemble[u];
      members[u] = evaluate(opt_, sonar, ranges_, member, water_now, array_depth, projector_depth, false);
    });
    for (const std::vector<ClassResult>& m : members) {
      for (std::size_t k = 0; k < m.size(); ++k) {
        span_lo[k] = std::min(span_lo[k], m[k].max_range);
        span_hi[k] = std::max(span_hi[k], m[k].max_range);
      }
    }
  } else if (opt_.workers > 1 && water.ensemble.size() > 1) {
    std::vector<std::vector<ClassResult>> members(water.ensemble.size());
    const std::size_t n_threads = std::min(static_cast<std::size_t>(opt_.workers), water.ensemble.size());
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (std::size_t t = 0; t < n_threads; ++t) {
      pool.emplace_back([&]() {
        for (;;) {
          const std::size_t idx = next.fetch_add(1);
          if (idx >= water.ensemble.size()) break;
          MultipathProfile member;
          member.depth = water.depth;
          member.speed = water.ensemble[idx];
          members[idx] = evaluate(opt_, sonar, ranges_, member, water_now, array_depth, projector_depth, false);
        }
      });
    }
    for (std::thread& th : pool) th.join();
    for (const std::vector<ClassResult>& m : members) {
      for (std::size_t k = 0; k < m.size(); ++k) {
        span_lo[k] = std::min(span_lo[k], m[k].max_range);
        span_hi[k] = std::max(span_hi[k], m[k].max_range);
      }
    }
  } else {
    for (const std::vector<double>& speeds : water.ensemble) {
      MultipathProfile member;
      member.depth = water.depth;
      member.speed = speeds;
      const std::vector<ClassResult> m = evaluate(opt_, sonar, ranges_, member, water_now, array_depth, projector_depth, false);
      for (std::size_t k = 0; k < m.size(); ++k) {
        span_lo[k] = std::min(span_lo[k], m[k].max_range);
        span_hi[k] = std::max(span_hi[k], m[k].max_range);
      }
    }
  }
  const std::int64_t n_rep = std::clamp<std::int64_t>(opt_.n_report, 2, n_r);
  std::vector<std::size_t> shown;
  for (std::int64_t i = 0; i < n_rep; ++i) shown.push_back(static_cast<std::size_t>(std::llround(static_cast<double>(i) * static_cast<double>(n_r - 1) / static_cast<double>(n_rep - 1))));
  auto metres = [](double v) { return std::llround(v); };
  s << "\"coverage\": {\"own_depth_m\": " << std::round(array_depth * 10.0) / 10.0 << ", \"water_depth_m\": ";
  if (water_now > 0.0) s << std::round(water_now * 10.0) / 10.0; else s << "null";
  if (from_site) s << ", \"water_depth_from\": \"site\"";      // the configured depth of the site: this ping carried none
  s << ", \"profile\": \"" << (water.rung.empty() ? "none" : water.rung) << "\", \"pd\": " << opt_.pd << ", \"age_pings\": 0, \"ranges_m\": [";
  for (std::size_t i = 0; i < shown.size(); ++i) s << (i ? ", " : "") << metres(ranges_[shown[i]]);
  s << "], \"classes\": [";
  for (std::size_t k = 0; k < now.size(); ++k) {
    const ClassResult& r = now[k];
    s << (k ? ", " : "") << "{\"name\": \"" << opt_.classes[k].name << "\"";
    if (!r.present) {
      s << ", \"max_range_m\": null, \"note\": \"its depths are not in this water\"}";
      continue;
    }
    s << ", \"max_range_m\": " << metres(r.max_range) << ", \"pd\": [";
    for (std::size_t i = 0; i < shown.size(); ++i) s << (i ? ", " : "") << std::round(r.worst[shown[i]] * 100.0) / 100.0;
    s << "], \"direct_to_m\": " << metres(r.direct_to);
    if (!r.blind.empty()) {
      s << ", \"blind_m\": [";
      for (std::size_t i = 0; i < r.blind.size(); ++i) {
        s << (i ? ", " : "") << "[" << metres(r.blind[i][0]) << ", " << metres(r.blind[i][1]) << ", " << metres(r.blind[i][2]) << ", " << metres(r.blind[i][3]) << "]";
      }
      s << "]";
    }
    if (!r.nulls.empty()) {
      s << ", \"nulls_m\": [";
      for (std::size_t i = 0; i < r.nulls.size(); ++i) s << (i ? ", " : "") << metres(r.nulls[i]);
      s << "]";
    }
    if (!water.ensemble.empty()) s << ", \"max_range_ensemble_m\": [" << metres(std::min(span_lo[k], r.max_range)) << ", " << metres(std::max(span_hi[k], r.max_range)) << "]";
    if (opt_.recommend) s << ", \"recommended_max_range_m\": " << metres(best[k].max_range);
    if (opt_.reverb == 1) {
      // What noise alone would allow, and which of the two sets the reach (reverberation when it shortens it by more
      // than half a step of the grid).
      const double step = (r1 - r0) / static_cast<double>(n_r - 1);
      s << ", \"max_range_noise_only_m\": " << metres(r.max_range_noise) << ", \"limited_by\": \""
        << (r.max_range_noise > r.max_range + 0.5 * step ? "reverberation" : "noise") << "\"";
    }
    s << "}";
  }
  s << "]";
  if (opt_.recommend) {
    s << ", \"recommend\": {\"own_depth_m\": " << std::round(best_depth * 10.0) / 10.0 << ", \"gain_m\": " << metres(reach(best).first - reach(now).first) << "}";
  }
  // A note is written as JSON text (quotes and backslashes escaped; the configuration's writer keeps them out anyway).
  auto quoted = [](const std::string& t) {
    std::string q;
    for (char ch : t) {
      if (ch == '"' || ch == '\\') q += '\\';
      q += (static_cast<unsigned char>(ch) < 0x20) ? ' ' : ch;
    }
    return q;
  };
  if (opt_.reverb == 1) {
    const double psi = opt_.reverb_beam_integral > 0.0 ? opt_.reverb_beam_integral : sonar.beam_integral;
    s << ", \"reverberation\": \"included\", \"beam_integral_deg\": " << std::round(psi * 180.0 / kPi * 100.0) / 100.0;
    if (opt_.reverb_steer != 0.0 && !(opt_.reverb_beam_integral > 0.0)) s << ", \"beam_steer_deg\": " << std::round(opt_.reverb_steer * 180.0 / kPi * 10.0) / 10.0;
    if (std::isfinite(opt_.reverb_k_shape) && opt_.reverb_k_shape > 0.0) {
      s << ", \"k_shape\": " << opt_.reverb_k_shape << ", \"k_threshold_inflation_db\": "
        << std::round(coverage_k_threshold_inflation_db(opt_.reverb_k_shape, opt_.reverb_k_pfa) * 1000.0) / 1000.0;
    }
    if (!opt_.reverb_note.empty()) s << ", \"reverberation_note\": \"" << quoted(opt_.reverb_note) << "\"";
  } else if (opt_.reverb == 2) {
    if (!opt_.reverb_note.empty()) {
      s << ", \"reverberation\": \"" << quoted(opt_.reverb_note) << "\"";
    } else {
      s << ", \"reverberation\": \"not included: the configuration gives no boundary scattering (coverage.reverberation), so ranges are noise-limited "
           "and optimistic where reverberation limits\"";
    }
  }
  s << "}";
  json_ = s.str();
  seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  return json_;
}

double Coverage::seen(std::size_t i, double range) const {
  if (i >= pd_.size() || ranges_.empty() || pd_[i].empty()) return kNaN;
  if (range <= ranges_.front()) return pd_[i].front();
  if (range >= ranges_.back()) return pd_[i].back();
  const auto hi = static_cast<std::size_t>(std::upper_bound(ranges_.begin(), ranges_.end(), range) - ranges_.begin());
  return pd_[i][hi - 1] + (range - ranges_[hi - 1]) / (ranges_[hi] - ranges_[hi - 1]) * (pd_[i][hi] - pd_[i][hi - 1]);
}

}  // namespace sonar::live
