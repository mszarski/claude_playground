// The own 2-D ray tracer (sonar-1b94); see own_rays.hpp. Every expression follows python/gpusonar/sim/own_rays.py in
// the same order of operations (compiled without fused multiply-adds, as refraction.cpp) so that the two engines agree
// to rounding; tests/python/test_own_rays_engines.py holds them equal.
#include "sonar/sim/own_rays.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace sonar::sim::own_rays {
namespace {

struct State {
  double r, z, xi, zeta, tau, q, p;
  double q1 = 1.0, p1 = 0.0;  // the plane-wave solution of the p-q equations (sonar-pygu; carried always, output on request)
};

struct Grad {
  double c, cr, cz, crz;
};

Grad eval(const Medium& m, double r, double z, std::int64_t k, std::int64_t j) {
  if (m.curved) {  // one profile, a cubic in each knot interval (sonar-nye6): no range terms
    const double dz = z - m.zg[j];
    const double g = m.gm[j], a = m.am[j], b = m.bm[j];
    Grad o;
    o.c = m.cm[j] + dz * (g + dz * (0.5 * a + dz * (b / 6.0)));
    o.cz = g + dz * (a + dz * (0.5 * b));
    o.cr = 0.0;
    o.crz = 0.0;
    return o;
  }
  const std::int64_t a = m.sec_m[k], b = m.sec_m1[k];
  const bool inside = m.sec_inside[k] != 0;
  const double w = inside ? (r - m.sec_r0[k]) / m.sec_dr[k] : 0.0;
  const double dz = z - m.zg[j];
  const int nl = m.n_z - 1;
  const double ga = m.gm[a * nl + j], gb = m.gm[b * nl + j];
  const double ca = m.cm[a * m.n_z + j] + ga * dz;
  const double cb = m.cm[b * m.n_z + j] + gb * dz;
  Grad g;
  g.c = (1.0 - w) * ca + w * cb;
  g.cz = (1.0 - w) * ga + w * gb;
  g.cr = inside ? (cb - ca) / m.sec_dr[k] : 0.0;
  g.crz = inside ? (gb - ga) / m.sec_dr[k] : 0.0;
  return g;
}

State derivs(const Medium& m, const State& s, std::int64_t k, std::int64_t j) {
  const Grad g = eval(m, s.r, s.z, k, j);
  const double c2 = g.c * g.c;
  const double cnn = m.curved ? (m.am[j] + (s.z - m.zg[j]) * m.bm[j]) * c2 * s.xi * s.xi  // c_zz (c xi)^2 (sonar-nye6)
                              : -2.0 * g.crz * c2 * s.xi * s.zeta;
  return {g.c * s.xi, g.c * s.zeta, -g.cr / c2, -g.cz / c2, 1.0 / g.c, g.c * s.p, -cnn / c2 * s.q, g.c * s.p1, -cnn / c2 * s.q1};
}

State axpy(const State& s, double h, const State& d) {
  return {s.r + h * d.r, s.z + h * d.z, s.xi + h * d.xi, s.zeta + h * d.zeta, s.tau + h * d.tau, s.q + h * d.q,
          s.p + h * d.p, s.q1 + h * d.q1, s.p1 + h * d.p1};
}

State rk4(const Medium& m, const State& s, std::int64_t k, std::int64_t j, double h) {
  const State k1 = derivs(m, s, k, j);
  const State k2 = derivs(m, axpy(s, 0.5 * h, k1), k, j);
  const State k3 = derivs(m, axpy(s, 0.5 * h, k2), k, j);
  const State k4 = derivs(m, axpy(s, h, k3), k, j);
  const double f = h / 6.0;
  State o{s.r + f * (k1.r + 2.0 * k2.r + 2.0 * k3.r + k4.r), s.z + f * (k1.z + 2.0 * k2.z + 2.0 * k3.z + k4.z),
          s.xi + f * (k1.xi + 2.0 * k2.xi + 2.0 * k3.xi + k4.xi),
          s.zeta + f * (k1.zeta + 2.0 * k2.zeta + 2.0 * k3.zeta + k4.zeta),
          s.tau + f * (k1.tau + 2.0 * k2.tau + 2.0 * k3.tau + k4.tau), s.q + f * (k1.q + 2.0 * k2.q + 2.0 * k3.q + k4.q),
          s.p + f * (k1.p + 2.0 * k2.p + 2.0 * k3.p + k4.p), s.q1 + f * (k1.q1 + 2.0 * k2.q1 + 2.0 * k3.q1 + k4.q1),
          s.p1 + f * (k1.p1 + 2.0 * k2.p1 + 2.0 * k3.p1 + k4.p1)};
  const double c = eval(m, o.r, o.z, k, j).c;
  const double norm = c * std::hypot(o.xi, o.zeta);
  o.xi = o.xi / norm;
  o.zeta = o.zeta / norm;
  return o;
}

std::array<double, 6> distances(const Medium& m, const State& s, std::int64_t k, std::int64_t j) {
  const double surf = m.top_za[k] + m.top_sl[k] * (s.r - m.top_ra[k]);
  const double bed = m.bed_za[k] + m.bed_sl[k] * (s.r - m.bed_ra[k]);
  return {s.z - m.zg[j], m.zg[j + 1] - s.z, s.r - m.rb[k], m.rb[k + 1] - s.r,
          (s.z - surf) / std::sqrt(1.0 + m.top_sl[k] * m.top_sl[k]),
          (bed - s.z) / std::sqrt(1.0 + m.bed_sl[k] * m.bed_sl[k])};
}

double min_distance(const Medium& m, const State& s, std::int64_t k, std::int64_t j) {
  const auto d = distances(m, s, k, j);
  return *std::min_element(d.begin(), d.end());
}

double step_limit(const Medium& m, const State& s, std::int64_t k, std::int64_t j, double h_max) {
  const double c = eval(m, s.r, s.z, k, j).c;
  const double tr = c * s.xi, tz = c * s.zeta;
  const auto d = distances(m, s, k, j);
  const double st = m.top_sl[k], sb = m.bed_sl[k];
  const std::array<double, 6> rate = {tz, -tz, tr, -tr, (tz - st * tr) / std::sqrt(1.0 + st * st),
                                      (sb * tr - tz) / std::sqrt(1.0 + sb * sb)};
  double reach = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 6; ++i)
    if (rate[i] < 0.0) reach = std::min(reach, d[i] / -rate[i]);
  return std::max(std::min(h_max, reach), 1e-9);
}

// One step of length h, shortened (Illinois on h, the ray alone) where it leaves the cell.
State land(const Medium& m, const State& s0, std::int64_t k, std::int64_t j, double& h, double tol) {
  State s1 = rk4(m, s0, k, j, h);
  const double d = min_distance(m, s1, k, j);
  if (!(d < -tol)) return s1;
  double lo = 0.0, hi = h, f_lo = min_distance(m, s0, k, j), f_hi = d;
  int side = 0;
  double x = hi, fx = f_hi;
  for (int it = 0; it < 60; ++it) {
    const double den = f_hi - f_lo;
    double xn = den != 0.0 ? (lo * f_hi - hi * f_lo) / den : 0.5 * (lo + hi);
    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
    const double fn = min_distance(m, rk4(m, s0, k, j, xn), k, j);
    x = xn;
    fx = fn;
    if (std::abs(fx) <= tol || hi - lo < 1e-12) break;
    const bool left = fx > 0.0;
    if (left) {
      lo = x;
      f_lo = fx;
    } else {
      hi = x;
      f_hi = fx;
    }
    if (left && side == 1) f_hi = 0.5 * f_hi;
    if (!left && side == -1) f_lo = 0.5 * f_lo;
    side = left ? 1 : -1;
  }
  if (fx < -tol) x = lo;
  h = x;
  return rk4(m, s0, k, j, x);
}

double interp(const std::vector<double>& xp, const std::vector<double>& fp, double x) {
  // numpy.interp for increasing xp, clamped at the ends
  const std::size_t n = xp.size();
  if (!(x > xp[0])) return fp[0];
  if (!(x < xp[n - 1])) return fp[n - 1];
  const std::size_t i = static_cast<std::size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;
  const double slope = (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i]);
  return slope * (x - xp[i]) + fp[i];
}

std::complex<double> bottom(const Medium& m, double grazing) {
  const double g = std::min(std::max(grazing, 0.0), 0.5 * M_PI);
  const double mag = interp(m.bt_g, m.bt_mag, g);
  const double ph = interp(m.bt_g, m.bt_phase, g);
  return std::complex<double>(mag, 0.0) * std::complex<double>(std::cos(ph), std::sin(ph));
}

int sgn(double v) { return (v > 0.0) - (v < 0.0); }

// the bottom at grazing angle and range: one table, or with range-dependent geoacoustics the left point's table (rule 0)
// or the two points' coefficients linear in range (rule 1), on bt_g by index (own_rays.py BottomTable.__call__)
std::complex<double> bottom_at(const Medium& m, double grazing, double r) {
  if (m.n_bt <= 1) return bottom(m, grazing);
  const double g = std::min(std::max(grazing, 0.0), 0.5 * M_PI);
  const std::int64_t N = static_cast<std::int64_t>(m.bt_g.size()), n = m.n_bt;
  std::int64_t j = static_cast<std::int64_t>(std::upper_bound(m.bt_pt_r.begin(), m.bt_pt_r.end(), r) - m.bt_pt_r.begin()) - 1;
  j = std::min(std::max<std::int64_t>(j, 0), n - 1);
  const std::int64_t j1 = std::min(j + 1, n - 1);
  double w = 0.0;
  if (j1 > j && r > m.bt_pt_r[0]) w = (r - m.bt_pt_r[j]) / (m.bt_pt_r[j1] - m.bt_pt_r[j]);
  w = m.bt_rule == 1 ? std::min(std::max(w, 0.0), 1.0) : 0.0;
  const double x = g / (0.5 * M_PI) * static_cast<double>(N - 1);
  const std::int64_t i0 = std::min(std::max<std::int64_t>(static_cast<std::int64_t>(std::floor(x)), 0), N - 2);
  const double f = x - static_cast<double>(i0);
  const auto at = [&](std::int64_t jj) {
    const double mg = m.bt_mag[jj * N + i0] * (1.0 - f) + m.bt_mag[jj * N + i0 + 1] * f;
    const double ph = m.bt_phase[jj * N + i0] * (1.0 - f) + m.bt_phase[jj * N + i0 + 1] * f;
    return mg * std::exp(std::complex<double>(0.0, ph));
  };
  return (1.0 - w) * at(j) + w * at(j1);
}

// the surface's table coefficient (tt_kind 1)
std::complex<double> top_at(const Medium& m, double grazing) {
  const double g = std::min(std::max(grazing, 0.0), 0.5 * M_PI);
  const double mag = interp(m.bt_g, m.tt_mag, g);
  const double ph = interp(m.bt_g, m.tt_phase, g);
  return std::complex<double>(mag, 0.0) * std::complex<double>(std::cos(ph), std::sin(ph));
}

double q1_at_zero(const State& s0, const State& s1) {
  const double dq = s0.q - s1.q;
  const double u = std::min(std::max(s0.q / (dq != 0.0 ? dq : 1.0), 0.0), 1.0);
  return (1.0 - u) * s0.q1 + u * s1.q1;
}

}  // namespace

std::vector<double> launch_angles(const Medium& med, double zs, double angle_lo_rad, double angle_hi_rad, int n_base,
                                  double bottom_speed) {
  if (med.n_z < 2 || med.n_sec < 1 || med.rb.size() < 2) throw std::invalid_argument("own_rays: medium tables are empty");
  const int nb = std::max(n_base, 2);
  std::vector<double> u(static_cast<std::size_t>(nb));
  const double d_uni = (angle_hi_rad - angle_lo_rad) / static_cast<double>(nb - 1);
  for (int i = 0; i < nb - 1; ++i) u[static_cast<std::size_t>(i)] = angle_lo_rad + static_cast<double>(i) * d_uni;
  u[static_cast<std::size_t>(nb - 1)] = angle_hi_rad;
  if (!(angle_hi_rad > angle_lo_rad)) return u;

  const std::int64_t n_int = static_cast<std::int64_t>(med.rb.size()) - 1;
  const auto range_cell = [&](double r) {
    const std::int64_t k = static_cast<std::int64_t>(std::upper_bound(med.rb.begin(), med.rb.end(), r) - med.rb.begin()) - 1;
    return std::min(std::max<std::int64_t>(k, 0), n_int - 1);
  };
  const auto depth_cell = [&](double z) {
    const std::int64_t j = static_cast<std::int64_t>(std::upper_bound(med.zg.begin(), med.zg.end(), z) - med.zg.begin()) - 1;
    return std::min(std::max<std::int64_t>(j, 0), static_cast<std::int64_t>(med.n_z) - 2);
  };
  const std::int64_t k0 = range_cell(0.0);
  const double c_s = eval(med, 0.0, zs, k0, depth_cell(zs)).c;
  const double top_z0 = med.top_za[k0] + med.top_sl[k0] * (0.0 - med.top_ra[k0]);
  const double bed_z0 = med.bed_za[k0] + med.bed_sl[k0] * (0.0 - med.bed_ra[k0]);
  const double c_top = eval(med, 0.0, top_z0, k0, depth_cell(top_z0)).c;
  const double c_bed = eval(med, 0.0, bed_z0, k0, depth_cell(bed_z0)).c;

  std::vector<double> speeds = med.cm;
  speeds.push_back(c_top);
  speeds.push_back(c_bed);
  speeds.push_back(bottom_speed);
  std::vector<double> raw;
  for (double ck : speeds) {
    if (ck > c_s * (1.0 + 1e-12)) {
      raw.push_back(std::acos(std::min(std::max(c_s / ck, -1.0), 1.0)));
    }
  }
  std::sort(raw.begin(), raw.end());
  std::vector<double> a_pos;
  for (double ak : raw) {
    if (a_pos.empty() || ak - a_pos.back() > 1e-9) a_pos.push_back(ak);
  }
  std::vector<double> crit = {0.0};
  for (double ak : a_pos) {
    if (ak - crit.back() > 1e-9) crit.push_back(ak);
  }

  std::vector<int> sub(static_cast<std::size_t>(nb - 1), 1);
  const double five_deg = 5.0 * M_PI / 180.0;
  for (std::size_t c = 0; c + 1 < crit.size(); ++c) {
    const double a_lo = crit[c], a_hi = crit[c + 1], span = a_hi - a_lo;
    if (span > 1e-9 && span <= five_deg) {
      const int need = std::min(std::max(static_cast<int>(std::ceil(d_uni / (span / 96.0))), 1), 8);
      if (need > 1) {
        for (int m = 0; m < nb - 1; ++m) {
          const double u0 = u[static_cast<std::size_t>(m)], u1 = u[static_cast<std::size_t>(m + 1)];
          if ((u1 > a_lo && u0 < a_hi) || (u1 > -a_hi && u0 < -a_lo)) {
            sub[static_cast<std::size_t>(m)] = std::max(sub[static_cast<std::size_t>(m)], need);
          }
        }
      }
    }
  }
  const double pad = std::max(8.0 * d_uni, 0.35 * M_PI / 180.0);
  for (double ak : a_pos) {
    for (int m = 0; m < nb - 1; ++m) {
      const double u0 = u[static_cast<std::size_t>(m)], u1 = u[static_cast<std::size_t>(m + 1)];
      if ((u1 > ak - pad && u0 < ak + pad) || (u1 > -ak - pad && u0 < -ak + pad)) {
        sub[static_cast<std::size_t>(m)] = std::max(sub[static_cast<std::size_t>(m)], 8);
      }
    }
  }
  for (int pass = 0; pass < 3; ++pass) {
    const std::vector<int> prev = sub;
    for (int m = 0; m < nb - 1; ++m) {
      if (m > 0) sub[static_cast<std::size_t>(m)] = std::max(sub[static_cast<std::size_t>(m)], (prev[static_cast<std::size_t>(m - 1)] + 1) / 2);
      if (m + 1 < nb - 1) sub[static_cast<std::size_t>(m)] = std::max(sub[static_cast<std::size_t>(m)], (prev[static_cast<std::size_t>(m + 1)] + 1) / 2);
    }
  }

  std::size_t total = 1;
  for (int s : sub) total += static_cast<std::size_t>(s);
  std::vector<double> out;
  out.reserve(total);
  out.push_back(u[0]);
  for (int m = 0; m < nb - 1; ++m) {
    const int s = sub[static_cast<std::size_t>(m)];
    const double u0 = u[static_cast<std::size_t>(m)], u1 = u[static_cast<std::size_t>(m + 1)];
    const double du = (u1 - u0) / static_cast<double>(s);
    for (int r = 1; r < s; ++r) out.push_back(u0 + static_cast<double>(r) * du);
    out.push_back(u1);
  }
  std::vector<double> signed_targets;
  signed_targets.reserve(2 * a_pos.size());
  for (auto it = a_pos.rbegin(); it != a_pos.rend(); ++it) signed_targets.push_back(-(*it));
  for (double ak : a_pos) signed_targets.push_back(ak);
  std::vector<double> pts = out;
  for (double t : signed_targets) {
    if (!(out.front() < t && t < out.back())) continue;
    const std::size_t j = static_cast<std::size_t>(std::upper_bound(out.begin(), out.end(), t) - out.begin()) - 1;
    const double a = out[j], b = out[j + 1];
    if (t - a > 1e-12) {
      double w = 0.5;
      for (int m = 1; m <= 10; ++m, w *= 0.5) pts.push_back(t - (t - a) * w);
    }
    if (b - t > 1e-12) {
      double w = 0.5;
      for (int m = 1; m <= 10; ++m, w *= 0.5) pts.push_back(t + (b - t) * w);
    }
  }
  std::sort(pts.begin(), pts.end());
  std::vector<double> final_out;
  final_out.reserve(pts.size());
  for (double v : pts) {
    if (final_out.empty() || v - final_out.back() > 1e-12) final_out.push_back(v);
  }
  return final_out;
}

Crossings trace(const Medium& med, const std::vector<double>& alpha, double zs, const std::vector<double>& ranges,
                double h_max, double min_coefficient, double tol, bool plane_wave) {
  const int n = static_cast<int>(alpha.size());
  const int nr = static_cast<int>(ranges.size());
  if (med.n_z < 2 || med.n_sec < 1 || med.rb.size() < 2) throw std::invalid_argument("own_rays: medium tables are empty");
  Crossings out;
  out.n_rays = n;
  out.n_ranges = nr;
  const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(nr);
  out.have.assign(total, 0);
  for (auto* v : {&out.z, &out.tau, &out.xi, &out.zeta, &out.c, &out.q, &out.p}) v->assign(total, 0.0);
  out.n_surface.assign(total, 0);
  out.n_bottom.assign(total, 0);
  out.n_caustic.assign(total, 0);
  out.refl.assign(total, std::complex<double>(0.0, 0.0));
  out.last_kind.assign(total, 0);
  out.last_coef.assign(total, std::complex<double>(1.0, 0.0));
  if (plane_wave) {
    out.q1.assign(total, 0.0);
    out.p1.assign(total, 0.0);
    out.n_branch.assign(total, 0);
  }
  const std::int64_t n_int = static_cast<std::int64_t>(med.rb.size()) - 1;
  // the interval and layer of range 0 and depth zs (searchsorted right, minus one, clipped)
  const auto range_cell = [&](double r) {
    const std::int64_t k = static_cast<std::int64_t>(std::upper_bound(med.rb.begin(), med.rb.end(), r) - med.rb.begin()) - 1;
    return std::min(std::max<std::int64_t>(k, 0), n_int - 1);
  };
  const auto depth_cell = [&](double z) {
    const std::int64_t j = static_cast<std::int64_t>(std::upper_bound(med.zg.begin(), med.zg.end(), z) - med.zg.begin()) - 1;
    return std::min(std::max<std::int64_t>(j, 0), static_cast<std::int64_t>(med.n_z) - 2);
  };
  std::int64_t extra = 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : extra) if (!omp_in_parallel())
#endif
  for (int i = 0; i < n; ++i) {
    std::int64_t k = range_cell(0.0), j = depth_cell(zs);
    const double c0 = eval(med, 0.0, zs, k, j).c;
    State st{0.0, zs, std::cos(alpha[i]) / c0, std::sin(alpha[i]) / c0, 0.0, 0.0, 1.0 / c0, 1.0, 0.0};
    std::int64_t ns = 0, nb = 0, nc = 0, nbr = 0;
    std::complex<double> refl(1.0, 0.0);
    std::int64_t last_kind = 0;
    std::complex<double> last_coef(1.0, 0.0);
    for (int it = 0; it < 400000; ++it) {
      const State s0 = st;
      double h = step_limit(med, s0, k, j, h_max);
      State s1 = land(med, s0, k, j, h, tol);
      if (h == 0.0) {  // a zero step: put the ray back on its layer's edge (own_rays.py `_unstall`, sonar-pygu)
        const double zc = std::min(std::max(s1.z, med.zg[j]), med.zg[j + 1]);
        if (std::abs(zc - s1.z) <= 1e-6) s1.z = zc;
      }
      // receiver crossings inside the step
      if (s1.r > s0.r) {
        const auto a = std::upper_bound(ranges.begin(), ranges.end(), s0.r) - ranges.begin();
        const auto b = std::upper_bound(ranges.begin(), ranges.end(), s1.r) - ranges.begin();
        if (b > a) {
          const double cA = eval(med, s0.r, s0.z, k, j).c, cB = eval(med, s1.r, s1.z, k, j).c;
          for (auto jr = a; jr < b; ++jr) {
            const std::size_t at = static_cast<std::size_t>(i) * nr + static_cast<std::size_t>(jr);
            if (out.have[at]) {
              ++extra;
              continue;
            }
            const double dr = s1.r - s0.r;
            const double u = (ranges[jr] - s0.r) / dr;
            const double u2 = u * u, u3 = u2 * u;
            const double h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u, h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
            const double dz0 = s0.zeta / s0.xi, dz1 = s1.zeta / s1.xi;
            const double dt0 = 1.0 / (cA * cA * s0.xi), dt1 = 1.0 / (cB * cB * s1.xi);
            const double z = h00 * s0.z + h10 * dr * dz0 + h01 * s1.z + h11 * dr * dz1;
            const double tau = h00 * s0.tau + h10 * dr * dt0 + h01 * s1.tau + h11 * dr * dt1;
            const double xi = (1.0 - u) * s0.xi + u * s1.xi, zeta = (1.0 - u) * s0.zeta + u * s1.zeta;
            const double q = (1.0 - u) * s0.q + u * s1.q, p = (1.0 - u) * s0.p + u * s1.p;
            const double cc = eval(med, ranges[jr], z, k, j).c;
            const double nrm = cc * std::hypot(xi, zeta);
            out.have[at] = 1;
            out.z[at] = z;
            out.tau[at] = tau;
            out.xi[at] = xi / nrm;
            out.zeta[at] = zeta / nrm;
            out.c[at] = cc;
            out.q[at] = q;
            out.p[at] = p;
            out.n_surface[at] = ns;
            out.n_bottom[at] = nb;
            const double dq = s0.q - s1.q;
            const bool crossed = (sgn(s0.q) * sgn(s1.q) < 0) && (u >= s0.q / (dq != 0 ? dq : 1.0));
            out.n_caustic[at] = nc + (crossed ? 1 : 0);
            out.refl[at] = refl;
            out.last_kind[at] = last_kind;
            out.last_coef[at] = last_coef;
            if (plane_wave) {
              out.q1[at] = (1.0 - u) * s0.q1 + u * s1.q1;
              out.p1[at] = (1.0 - u) * s0.p1 + u * s1.p1;
              out.n_branch[at] = nbr + ((crossed && q1_at_zero(s0, s1) < 0.0) ? 1 : 0);
            }
          }
        }
      }
      if (sgn(s1.q) * sgn(s0.q) < 0) {
        ++nc;
        if (q1_at_zero(s0, s1) < 0.0) ++nbr;
      }
      st = s1;
      // events at the end of the step
      const auto d = distances(med, st, k, j);
      std::array<bool, 6> edge{};
      for (int e = 0; e < 6; ++e) edge[e] = d[e] <= 10.0 * tol;
      const Grad g = eval(med, st.r, st.z, k, j);
      double tr = g.c * st.xi, tz = g.c * st.zeta;
      for (int which = 0; which < 2; ++which) {  // 0 the surface, 1 the bed
        const int row = which == 0 ? 4 : 5;
        const double sl = which == 0 ? med.top_sl[k] : med.bed_sl[k];
        const double nu_r = which == 0 ? sl / std::sqrt(1 + sl * sl) : -sl / std::sqrt(1 + sl * sl);
        const double nu_z = which == 0 ? -1.0 / std::sqrt(1 + sl * sl) : 1.0 / std::sqrt(1 + sl * sl);
        const double tn = tr * nu_r + tz * nu_z;
        if (!(edge[row] && tn > 0.0)) continue;
        const double g_nu = g.cr * nu_r + g.cz * nu_z;
        const double sin_g = tn;
        const double cos2 = std::max(1.0 - sin_g * sin_g, 0.0);
        const double kick = 2.0 * g_nu * cos2 / (g.c * g.c * std::max(sin_g, 1e-12));
        st.p = st.p + 2.0 * st.q * g_nu * cos2 / (g.c * g.c * std::max(sin_g, 1e-12));
        st.p1 = st.p1 + st.q1 * kick;
        const double new_r = tr - 2.0 * tn * nu_r;
        const double new_z = tz - 2.0 * tn * nu_z;
        st.xi = new_r / g.c;
        st.zeta = new_z / g.c;
        tr = new_r;
        tz = new_z;
        if (which == 0) {
          ++ns;
          if (med.tt_kind == 0) {
            refl *= -1.0;
            last_coef = std::complex<double>(-1.0, 0.0);
          } else {
            const std::complex<double> rt = top_at(med, std::asin(std::min(std::max(sin_g, 0.0), 1.0)));
            refl *= rt;
            last_coef = rt;
          }
          last_kind = 1;
        } else {
          ++nb;
          const std::complex<double> rb = med.n_bt <= 1 ? bottom(med, std::asin(std::min(std::max(sin_g, 0.0), 1.0)))
                                                        : bottom_at(med, std::asin(std::min(std::max(sin_g, 0.0), 1.0)), st.r);
          refl *= rb;
          last_kind = 2;
          last_coef = rb;
        }
      }
      for (int e = 0; e < 2; ++e) {  // depth layer edges
        const int row = e, step = e == 0 ? -1 : 1;
        const bool moving = step < 0 ? tz < 0.0 : tz > 0.0;
        if (!(edge[row] && moving && j + step >= 0 && j + step <= med.n_z - 2)) continue;
        const double g_old = eval(med, st.r, st.z, k, j).cz;
        const double g_new = eval(med, st.r, st.z, k, j + step).cz;
        // a curved profile's c_z is continuous at the knots (sonar-nye6): no kick
        const double jump = med.curved ? 0.0 : (step > 0 ? g_new - g_old : g_old - g_new);
        st.p = st.p - st.q / (g.c * g.c) * jump * (tr * tr) / std::max(std::abs(tz), 1e-12);
        st.p1 = st.p1 - st.q1 / (g.c * g.c) * jump * (tr * tr) / std::max(std::abs(tz), 1e-12);
        j += step;
      }
      for (int e = 0; e < 2; ++e) {  // range interval edges
        const int row = 2 + e, step = e == 0 ? -1 : 1;
        const bool moving = step < 0 ? tr < 0.0 : tr > 0.0;
        if (!(edge[row] && moving)) continue;
        const double g_old = eval(med, st.r, st.z, k, j).cr;
        const double g_new = eval(med, st.r, st.z, k + step, j).cr;
        const double jump = step > 0 ? g_new - g_old : g_old - g_new;
        st.p = st.p - st.q / (g.c * g.c) * jump * (tz * tz) / std::max(std::abs(tr), 1e-12);
        st.p1 = st.p1 - st.q1 / (g.c * g.c) * jump * (tz * tz) / std::max(std::abs(tr), 1e-12);
        k += step;
      }
      const bool gone = st.r > med.r_box || st.r < med.rb[1] - 1.0 || std::abs(refl) < min_coefficient || st.z < -1.0 ||
                        st.z > med.depth + 1.0;
      if (gone) break;
    }
  }
  out.extra = extra;
  return out;
}

namespace {

// One beam (a ray's crossing of a receiver range, or its image across the surface or the bed) in the assembly.
struct Row {
  double z, tau, xi, zeta, c, q, p, q1, p1;
  std::complex<double> refl, lc;
  std::int64_t ns, nb, nc, nbr, i, jr, lk;
};

bool in_parallel() {
#if defined(_OPENMP)
  return omp_in_parallel() != 0;
#else
  return false;
#endif
}

std::int64_t range_cell_of(const Medium& m, double r) {
  const std::int64_t n_int = static_cast<std::int64_t>(m.rb.size()) - 1;
  const std::int64_t k = static_cast<std::int64_t>(std::upper_bound(m.rb.begin(), m.rb.end(), r) - m.rb.begin()) - 1;
  return std::min(std::max<std::int64_t>(k, 0), n_int - 1);
}

std::int64_t depth_cell_of(const Medium& m, double z) {
  const std::int64_t j = static_cast<std::int64_t>(std::upper_bound(m.zg.begin(), m.zg.end(), z) - m.zg.begin()) - 1;
  return std::min(std::max<std::int64_t>(j, 0), static_cast<std::int64_t>(m.n_z) - 2);
}

// own_rays.py `pattern_gain`: 10^(dB / 20) of the pattern linear in angle (deg) at a launch angle (rad); 1 without one
double pattern_gain(const AssemblyOptions& o, double launch_rad) {
  if (o.pattern_deg.empty()) return 1.0;
  return std::pow(10.0, interp(o.pattern_deg, o.pattern_db, launch_rad * (180.0 / M_PI)) / 20.0);
}

constexpr int kHat = 1, kGauss = 2, kCerveny = 3;

// What the per-range sums need besides the rows: per row, how far the beam reaches above (ext_lo) and below (ext_hi)
// its axis, and the mode's own per-row values.
struct SumInput {
  int mode = kHat;
  std::vector<double> ext_lo, ext_hi;      // hat: the half widths; gaussian, cerveny: the reach
  std::vector<double> half_lo, half_hi;    // hat
  std::vector<double> sigma;               // gaussian
  std::vector<std::complex<double>> factor, ratio;  // cerveny: the beam's amplitude factor and p / q
  const std::vector<double>* alpha = nullptr;
  const std::vector<double>* d_cell = nullptr;
  std::vector<double> gain;                // per ray
  const std::vector<double>* rd = nullptr;
  const std::vector<double>* rr = nullptr;
  double c_s = 0.0, frequency = 0.0, line_source = 0.0, caustic_clip = 10.0, source_depth = 0.0, omega = 0.0;
  const Medium* full_delay = nullptr;      // hat with own_delay: full
};

// The beams of every range at their receivers, joined per node into arrivals (own_rays.py `_hat_arrivals`,
// `_gauss_block`, `_cerveny_arrivals`), with OpenMP over ranges when not already inside a parallel region.
BeamArrivals beam_sums(const std::vector<Row>& rows, const SumInput& in) {
  const std::vector<double>& rd = *in.rd;
  const std::vector<double>& rr = *in.rr;
  const std::vector<double>& alpha = *in.alpha;
  const std::int64_t n_r = static_cast<std::int64_t>(rr.size());
  std::vector<std::vector<std::size_t>> by_range(static_cast<std::size_t>(n_r));
  for (std::size_t k = 0; k < rows.size(); ++k) by_range[static_cast<std::size_t>(rows[k].jr)].push_back(k);
  std::vector<BeamArrivals> parts(static_cast<std::size_t>(n_r));
  const std::complex<double> unit_pow[4] = {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}};
  const double sqrt_2pi = std::sqrt(2.0 * M_PI);
  const bool serial = in_parallel();
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 4) if (!serial)
#endif
  for (std::int64_t j = 0; j < n_r; ++j) {
    struct Pair {
      std::int64_t iz, ns, nb, i;
      std::complex<double> a;
      double t, ang;
    };
    std::vector<Pair> pairs;
    for (const std::size_t k : by_range[static_cast<std::size_t>(j)]) {
      const Row& b = rows[k];
      const std::int64_t first = std::upper_bound(rd.begin(), rd.end(), b.z - in.ext_lo[k]) - rd.begin();
      const std::int64_t last = std::lower_bound(rd.begin(), rd.end(), b.z + in.ext_hi[k]) - rd.begin();
      const std::int64_t i = b.i;
      const double ang = std::atan2(b.zeta, b.xi);
      if (in.mode == kHat) {
        const std::complex<double> phh = b.refl * unit_pow[((b.nc % 4) + 4) % 4];
        const double rng = rr[j];
        const double amp2 = in.line_source > 0.0 ? in.line_source * b.c / (in.c_s * std::max(std::abs(b.q), 1e-300))
                                                 : b.c * std::cos(alpha[i]) / (in.c_s * rng * std::max(std::abs(b.q), 1e-300));
        Grad gf{};
        if (in.full_delay != nullptr) {
          const Medium& m = *in.full_delay;
          gf = eval(m, rng, b.z, range_cell_of(m, rng), depth_cell_of(m, b.z));
        }
        for (std::int64_t iz = first; iz < last; ++iz) {
          const double zr = rd[iz];
          const double dz = zr - b.z;
          const double half_side = dz >= 0.0 ? in.half_hi[k] : in.half_lo[k];
          const double weight = 1.0 - std::abs(dz) / half_side;
          const double sl = std::hypot(rng, zr - in.source_depth);
          const double cap = in.line_source > 0.0 ? in.line_source * in.caustic_clip * in.caustic_clip / sl
                                                  : (in.caustic_clip / sl) * (in.caustic_clip / sl);
          std::complex<double> a = std::sqrt(std::min(amp2, cap)) * weight * phh;
          a *= in.gain[i];
          const double nn = dz * b.c * b.xi;
          const bool okq = std::abs(b.q) > 1e-6;
          double t = b.tau + dz * b.zeta + (okq ? 0.5 * b.p / b.q * nn * nn : 0.0);
          if (in.full_delay != nullptr) {  // own_rays.py `_tangential_second_order`
            const double tr_ = b.c * b.xi, tz_ = b.c * b.zeta;
            const double c_t = gf.cr * tr_ + gf.cz * tz_;
            const double c_n = -gf.cr * tz_ + gf.cz * tr_;
            const double t_ = dz * tz_, n_ = dz * tr_;
            const double cc2 = gf.c * gf.c;
            t = t + (-(c_n / cc2) * n_ * t_ - 0.5 * (c_t / cc2) * t_ * t_);
          }
          pairs.push_back({iz, b.ns, b.nb, i, a, t, ang});
        }
        continue;
      }
      if (in.mode == kGauss) {
        const double sg = in.sigma[k];
        const double spread = in.line_source > 0.0 ? in.line_source : std::cos(alpha[i]) / rr[j];
        const double base = std::sqrt(b.c * spread * std::abs(b.q) / in.c_s) * (*in.d_cell)[i] / std::max(std::abs(b.c * b.xi), 1e-12);
        const std::complex<double> ph = b.refl * unit_pow[((b.nc % 4) + 4) % 4];
        for (std::int64_t iz = first; iz < last; ++iz) {
          const double dz = rd[iz] - b.z;
          std::complex<double> a = base / (sqrt_2pi * sg) * std::exp(-0.5 * (dz / sg) * (dz / sg)) * ph;
          a *= in.gain[i];
          const double nn = dz * b.c * b.xi;
          const bool okq = std::abs(b.q) > 1e-6;
          const double t = b.tau + dz * b.zeta + (okq ? 0.5 * b.p / b.q * nn * nn : 0.0);
          pairs.push_back({iz, b.ns, b.nb, i, a, t, ang});
        }
        continue;
      }
      // cerveny (own_rays.py `_cerveny_arrivals`)
      for (std::int64_t iz = first; iz < last; ++iz) {
        const double dz = rd[iz] - b.z;
        const double nn = dz * b.c * b.xi;
        std::complex<double> a = in.factor[k] * std::exp(std::complex<double>(0.0, -1.0) * in.omega * 0.5 * in.ratio[k] * nn * nn) * b.refl;
        a *= in.gain[i];
        const double t = b.tau + dz * b.zeta;
        pairs.push_back({iz, b.ns, b.nb, i, a, t, ang});
      }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) {
      if (x.iz != y.iz) return x.iz < y.iz;
      if (x.ns != y.ns) return x.ns < y.ns;
      if (x.nb != y.nb) return x.nb < y.nb;
      return x.i < y.i;
    });
    BeamArrivals& out = parts[static_cast<std::size_t>(j)];
    std::size_t s0 = 0;
    while (s0 < pairs.size()) {
      std::size_t e = s0 + 1;
      while (e < pairs.size() && pairs[e].iz == pairs[e - 1].iz && pairs[e].ns == pairs[e - 1].ns && pairs[e].nb == pairs[e - 1].nb &&
             pairs[e].i - pairs[e - 1].i <= 1 && std::abs(pairs[e].t - pairs[e - 1].t) < 0.1 / in.frequency)
        ++e;
      double wsum = 0.0, wt = 0.0, wl = 0.0, wa = 0.0;
      for (std::size_t m = s0; m < e; ++m) wsum += std::abs(pairs[m].a);
      for (std::size_t m = s0; m < e; ++m) wt += std::abs(pairs[m].a) * pairs[m].t;
      const double wdiv = wsum > 0.0 ? wsum : 1.0;
      const double tm = wsum > 0.0 ? wt / wdiv : pairs[s0].t;
      std::complex<double> ag(0.0, 0.0);
      for (std::size_t m = s0; m < e; ++m)
        ag += pairs[m].a * std::exp(std::complex<double>(0.0, -2.0 * M_PI * in.frequency * (pairs[m].t - tm)));
      for (std::size_t m = s0; m < e; ++m) wl += std::abs(pairs[m].a) * alpha[pairs[m].i];
      for (std::size_t m = s0; m < e; ++m) wa += std::abs(pairs[m].a) * pairs[m].ang;
      out.iz.push_back(pairs[s0].iz);
      out.jr.push_back(j);
      out.ns.push_back(pairs[s0].ns);
      out.nb.push_back(pairs[s0].nb);
      out.a.push_back(ag);
      out.t.push_back(tm);
      out.launch.push_back(wl / wdiv);
      out.arrive.push_back(wa / wdiv);
      s0 = e;
    }
  }
  BeamArrivals all;
  for (auto& part : parts) {
    all.iz.insert(all.iz.end(), part.iz.begin(), part.iz.end());
    all.jr.insert(all.jr.end(), part.jr.begin(), part.jr.end());
    all.ns.insert(all.ns.end(), part.ns.begin(), part.ns.end());
    all.nb.insert(all.nb.end(), part.nb.begin(), part.nb.end());
    all.a.insert(all.a.end(), part.a.begin(), part.a.end());
    all.t.insert(all.t.end(), part.t.begin(), part.t.end());
    all.launch.insert(all.launch.end(), part.launch.begin(), part.launch.end());
    all.arrive.insert(all.arrive.end(), part.arrive.begin(), part.arrive.end());
  }
  return all;
}

// own_rays.py `_pack`'s ordering: a stable counting sort of the arrivals by node iz * n_ranges + jr
PackedArrivals pack(std::size_t nd, std::size_t nr, const std::vector<std::int64_t>& iz, const std::vector<std::int64_t>& jr,
                    const std::vector<std::complex<double>>& a, const std::vector<double>& t, const std::vector<double>& launch,
                    const std::vector<double>& arrive, const std::vector<std::int64_t>& ns, const std::vector<std::int64_t>& nb) {
  PackedArrivals o;
  const std::size_t n = a.size();
  o.counts.assign(nd * nr, 0);
  std::vector<std::size_t> node(n);
  for (std::size_t k = 0; k < n; ++k) {
    node[k] = static_cast<std::size_t>(iz[k]) * nr + static_cast<std::size_t>(jr[k]);
    ++o.counts[node[k]];
  }
  std::vector<std::size_t> at(nd * nr + 1, 0);
  for (std::size_t m = 0; m < nd * nr; ++m) at[m + 1] = at[m] + static_cast<std::size_t>(o.counts[m]);
  o.a.resize(n);
  o.t.resize(n);
  o.launch.resize(n);
  o.arrive.resize(n);
  o.ns.resize(n);
  o.nb.resize(n);
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t d = at[node[k]]++;
    o.a[d] = a[k];
    o.t[d] = t[k];
    o.launch[d] = launch[k];
    o.arrive[d] = arrive[k];
    o.ns[d] = ns[k];
    o.nb[d] = nb[k];
  }
  return o;
}

PackedArrivals pack_beams(std::size_t nd, std::size_t nr, BeamArrivals&& b) {
  return pack(nd, nr, b.iz, b.jr, b.a, b.t, b.launch, b.arrive, b.ns, b.nb);
}

// The image beams (own_rays.py `_hat_arrivals` and the others): a beam within its reach of the surface or the bed lends
// its mirrored part to the next bounce history (heading for the boundary: times the boundary's coefficient) or to the
// history before (just off it: divided by that reflection's coefficient). Appended after the rows in the order top
// forward, top back, bed forward, bed back, each in row order.
void add_images(std::vector<Row>& rows, const Medium& med, const std::vector<double>& rr, const std::vector<double>& reach_lo,
                const std::vector<double>& reach_hi) {
  const std::size_t n0 = rows.size();
  std::vector<double> z_top(n0), z_bed(n0);
  for (std::size_t k = 0; k < n0; ++k) {
    const double r = rr[static_cast<std::size_t>(rows[k].jr)];
    const std::int64_t kk = range_cell_of(med, r);
    z_top[k] = med.top_za[kk] + med.top_sl[kk] * (r - med.top_ra[kk]);
    z_bed[k] = med.bed_za[kk] + med.bed_sl[kk] * (r - med.bed_ra[kk]);
  }
  std::vector<Row> extra;
  for (int kind = 1; kind <= 2; ++kind) {
    for (int sign = 1; sign >= -1; sign -= 2) {
      for (std::size_t k = 0; k < n0; ++k) {
        const Row& g = rows[k];
        const double zb = kind == 1 ? z_top[k] : z_bed[k];
        const bool toward = kind == 1 ? g.zeta < 0.0 : g.zeta > 0.0;
        const bool near = std::abs(g.z - zb) < (kind == 1 ? reach_lo[k] : reach_hi[k]);
        if (!near) continue;
        if (sign > 0 ? !toward : (toward || g.lk != kind)) continue;
        Row e = g;
        e.z = 2.0 * zb - e.z;
        e.zeta = -e.zeta;
        if (kind == 1)
          e.ns = e.ns + sign;
        else
          e.nb = e.nb + sign;
        if (sign > 0) {
          const double sin_g = std::min(std::max(std::abs(e.c * e.zeta), 0.0), 1.0);
          std::complex<double> coef;
          if (kind == 1)
            coef = med.tt_kind == 0 ? std::complex<double>(-1.0, 0.0) : top_at(med, std::asin(sin_g));
          else
            coef = bottom_at(med, std::asin(sin_g), rr[static_cast<std::size_t>(e.jr)]);
          e.refl = e.refl * coef;
        } else {
          e.refl = e.refl / (e.lc != std::complex<double>(0.0, 0.0) ? e.lc : std::complex<double>(1.0, 0.0));
        }
        extra.push_back(e);
      }
    }
  }
  rows.insert(rows.end(), extra.begin(), extra.end());
}

// own_rays.py `_beam_half_widths`
void half_widths(const std::vector<Row>& rows, const std::vector<double>& dm, const std::vector<double>& dp,
                 std::vector<double>& lo, std::vector<double>& hi) {
  lo.resize(rows.size());
  hi.resize(rows.size());
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const Row& g = rows[k];
    const double scale = std::abs(g.q) / std::max(std::abs(g.c * g.xi), 1e-12);
    const double flip = (((g.ns + g.nb) % 2) + 2) % 2 == 0 ? 1.0 : -1.0;
    const bool pos = (g.q * g.xi * flip) >= 0.0;
    const std::size_t i = static_cast<std::size_t>(g.i);
    lo[k] = scale * (pos ? dm[i] : dp[i]);
    hi[k] = scale * (pos ? dp[i] : dm[i]);
  }
}

constexpr double kGaussReach = 3.5;    // own_rays.py GAUSS_REACH
constexpr double kCervenyReach = 5.0;  // own_rays.py CERVENY_REACH

// The pair construction (own_rays.py `arrivals`, construction "pair"): every pair of neighbouring rays of one bounce
// history bracketing a receiver depth at a receiver range gives one arrival, interpolated between them.
PackedArrivals pair_arrivals(const Crossings& cr, const std::vector<double>& alpha, double c_s, const std::vector<double>& rd,
                             const std::vector<double>& rr, const AssemblyOptions& opt) {
  const std::size_t n = static_cast<std::size_t>(cr.n_rays), nr = static_cast<std::size_t>(cr.n_ranges);
  std::vector<std::int64_t> iz_o, jr_o, ns_o, nb_o, nc_o;
  std::vector<std::complex<double>> a_o;
  std::vector<double> t_o, l_o, ar_o;
  const std::complex<double> unit_pow[4] = {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}};
  const auto paraxial = [&](std::size_t at, double zr) {
    const double dz = zr - cr.z[at];
    const double q = cr.q[at];
    const double nn = dz * cr.c[at] * cr.xi[at];
    const bool ok = std::abs(q) > 1e-6;
    const double second = ok ? 0.5 * cr.p[at] / q * nn * nn : 0.0;
    return cr.tau[at] + dz * cr.zeta[at] + second;
  };
  for (std::size_t i = 0; i + 1 < n; ++i) {
    for (std::size_t j = 0; j < nr; ++j) {
      const std::size_t a0 = i * nr + j, a1 = (i + 1) * nr + j;
      if (!(cr.have[a0] && cr.have[a1] && cr.n_surface[a0] == cr.n_surface[a1] && cr.n_bottom[a0] == cr.n_bottom[a1])) continue;
      const double za = cr.z[a0], zb = cr.z[a1];
      const double lo_z = std::min(za, zb), hi_z = std::max(za, zb);
      const std::size_t first = static_cast<std::size_t>(std::lower_bound(rd.begin(), rd.end(), lo_z) - rd.begin());
      const std::size_t last = static_cast<std::size_t>(std::lower_bound(rd.begin(), rd.end(), hi_z) - rd.begin());
      for (std::size_t iz = first; iz < last; ++iz) {
        const double zr = rd[iz];
        const double dz = cr.z[a1] - cr.z[a0];
        const double w = dz != 0.0 ? (zr - cr.z[a0]) / dz : 0.5;
        const double t0 = paraxial(a0, zr), t1 = paraxial(a1, zr);
        const double delay = (1.0 - w) * t0 + w * t1;
        const double q = (1.0 - w) * cr.q[a0] + w * cr.q[a1];
        const double da_pair = std::abs(alpha[i + 1] - alpha[i]);
        const double q_fd = std::abs(dz) * std::abs(cr.xi[a0] * cr.c[a0]) / std::max(da_pair, 1e-300);
        const double launch = (1.0 - w) * alpha[i] + w * alpha[i + 1];
        const double c_r = (1.0 - w) * cr.c[a0] + w * cr.c[a1];
        const double rng = rr[j];
        const double q_use = opt.tube == 1 ? std::abs(q) : q_fd;
        const double amp2 = opt.line_source > 0.0 ? opt.line_source * c_r / (c_s * std::max(q_use, 1e-300))
                                                  : c_r * std::cos(launch) / (c_s * rng * std::max(q_use, 1e-300));
        const double slant = std::hypot(rng, zr - opt.source_depth);
        const double cap = (opt.caustic_clip / slant) * (opt.caustic_clip / slant);
        const double amp = std::sqrt(std::min(amp2, cap));
        const std::size_t near = w < 0.5 ? a0 : a1;
        const std::int64_t n_caustic = cr.n_caustic[near];
        const std::complex<double> refl = (1.0 - w) * cr.refl[a0] + w * cr.refl[a1];
        std::complex<double> ac = amp * refl * unit_pow[((n_caustic % 4) + 4) % 4];
        if (!opt.pattern_deg.empty()) ac = ac * pattern_gain(opt, launch);
        if (opt.conjugate) ac = std::conj(ac);
        const double xi = (1.0 - w) * cr.xi[a0] + w * cr.xi[a1];
        const double ze = (1.0 - w) * cr.zeta[a0] + w * cr.zeta[a1];
        iz_o.push_back(static_cast<std::int64_t>(iz));
        jr_o.push_back(static_cast<std::int64_t>(j));
        a_o.push_back(ac);
        t_o.push_back(delay);
        l_o.push_back(launch);
        ar_o.push_back(std::atan2(ze, xi));
        ns_o.push_back(cr.n_surface[a0]);
        nb_o.push_back(cr.n_bottom[a0]);
        nc_o.push_back(n_caustic);
      }
    }
  }
  PackedArrivals o = pack(rd.size(), nr, iz_o, jr_o, a_o, t_o, l_o, ar_o, ns_o, nb_o);
  o.n_caustic = std::move(nc_o);
  return o;
}

}  // namespace

BeamArrivals gauss_beams(const std::vector<double>& z, const std::vector<double>& tau, const std::vector<double>& xi,
                         const std::vector<double>& zeta, const std::vector<double>& c, const std::vector<double>& q,
                         const std::vector<double>& p, const std::vector<std::complex<double>>& refl,
                         const std::vector<std::int64_t>& ns, const std::vector<std::int64_t>& nb,
                         const std::vector<std::int64_t>& n_caustic, const std::vector<std::int64_t>& ray,
                         const std::vector<std::int64_t>& jr, const std::vector<double>& sigma,
                         const std::vector<double>& alpha, const std::vector<double>& d_cell,
                         const std::vector<double>& gain, const std::vector<double>& rd, const std::vector<double>& rr,
                         double c_s, double frequency, double reach, double line_source,
                         const std::vector<double>& half_lo, const std::vector<double>& half_hi, double caustic_clip,
                         double source_depth) {
  const bool hat = !half_lo.empty();
  const std::size_t n_rows = z.size();
  std::vector<Row> rows(n_rows);
  for (std::size_t k = 0; k < n_rows; ++k)
    rows[k] = Row{z[k], tau[k], xi[k], zeta[k], c[k], q[k], p[k], 0.0, 0.0, refl[k], {1.0, 0.0}, ns[k], nb[k], n_caustic[k], 0,
                  ray[k], jr[k], 0};
  SumInput in;
  in.mode = hat ? kHat : kGauss;
  in.alpha = &alpha;
  in.d_cell = &d_cell;
  in.gain = gain;
  in.rd = &rd;
  in.rr = &rr;
  in.c_s = c_s;
  in.frequency = frequency;
  in.line_source = line_source;
  in.caustic_clip = caustic_clip;
  in.source_depth = source_depth;
  if (hat) {
    in.ext_lo = half_lo;
    in.ext_hi = half_hi;
    in.half_lo = half_lo;
    in.half_hi = half_hi;
  } else {
    in.sigma = sigma;
    in.ext_lo.resize(n_rows);
    for (std::size_t k = 0; k < n_rows; ++k) in.ext_lo[k] = reach * sigma[k];
    in.ext_hi = in.ext_lo;
  }
  return beam_sums(rows, in);
}

PackedArrivals assemble(const Medium& med, const Crossings& cr, const std::vector<double>& alpha, double c_s,
                        const std::vector<double>& rd, const std::vector<double>& rr, const AssemblyOptions& opt) {
  if (opt.construction < 0 || opt.construction > 3) throw std::invalid_argument("own_rays: construction 0 pair, 1 hat, 2 gaussian, 3 cerveny");
  if (opt.pattern_deg.size() != opt.pattern_db.size()) throw std::invalid_argument("own_rays: source pattern of unequal columns");
  const std::size_t n = static_cast<std::size_t>(cr.n_rays), nr = static_cast<std::size_t>(cr.n_ranges);
  if (alpha.size() != n || rr.size() != nr) throw std::invalid_argument("own_rays: crossings, fan and ranges of inconsistent sizes");
  if (opt.construction == 0) {
    PackedArrivals o = pair_arrivals(cr, alpha, c_s, rd, rr, opt);
    o.c_source = c_s;
    return o;
  }
  const bool plane = opt.construction == kCerveny;
  if (plane && cr.q1.size() != n * nr) throw std::invalid_argument("own_rays: the cerveny construction needs a plane-wave trace");
  // the beams: every ray's crossing of every range (numpy.nonzero order: ray by ray, range by range)
  std::vector<Row> rows;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < nr; ++j) {
      const std::size_t at = i * nr + j;
      if (!cr.have[at]) continue;
      rows.push_back(Row{cr.z[at], cr.tau[at], cr.xi[at], cr.zeta[at], cr.c[at], cr.q[at], cr.p[at], plane ? cr.q1[at] : 0.0,
                         plane ? cr.p1[at] : 0.0, cr.refl[at], cr.last_coef[at], cr.n_surface[at], cr.n_bottom[at],
                         cr.n_caustic[at], plane ? cr.n_branch[at] : 0, static_cast<std::int64_t>(i),
                         static_cast<std::int64_t>(j), cr.last_kind[at]});
    }
  std::vector<double> dm(n), dp(n), d_cell(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double left = i > 0 ? std::abs(alpha[i] - alpha[i - 1]) : (n > 1 ? std::abs(alpha[1] - alpha[0]) : 0.0);
    const double right = i + 1 < n ? std::abs(alpha[i + 1] - alpha[i]) : (n > 1 ? std::abs(alpha[n - 1] - alpha[n - 2]) : 0.0);
    dm[i] = left;
    dp[i] = right;
    d_cell[i] = 0.5 * (dm[i] + dp[i]);
  }
  SumInput in;
  in.mode = opt.construction;
  in.alpha = &alpha;
  in.d_cell = &d_cell;
  in.rd = &rd;
  in.rr = &rr;
  in.c_s = c_s;
  in.frequency = opt.frequency;
  in.line_source = opt.line_source;
  in.caustic_clip = opt.caustic_clip;
  in.source_depth = opt.source_depth;
  in.omega = 2.0 * M_PI * opt.frequency;
  in.gain.resize(n);
  for (std::size_t i = 0; i < n; ++i) in.gain[i] = pattern_gain(opt, alpha[i]);
  std::vector<double> eps;
  if (plane) {
    eps.resize(n);
    for (std::size_t i = 0; i < n; ++i) eps[i] = 2.0 * c_s * c_s / (in.omega * d_cell[i] * d_cell[i]);
  }
  // per-row widths, as the NumPy functions `widths` / `beam` / `_beam_half_widths` compute them
  const auto gauss_sigma = [&](const Row& g) {
    const double w = std::abs(g.q) * d_cell[static_cast<std::size_t>(g.i)] / std::max(std::abs(g.c * g.xi), 1e-12);
    return std::max(w, std::sqrt(g.c / opt.frequency * rr[static_cast<std::size_t>(g.jr)] / M_PI));
  };
  const auto cerveny_beam = [&](const Row& g, std::complex<double>& qc, std::complex<double>& ratio) {
    const double e = eps[static_cast<std::size_t>(g.i)];
    qc = c_s * g.q + std::complex<double>(0.0, 1.0) * e * g.q1;
    const std::complex<double> pc = c_s * g.p + std::complex<double>(0.0, 1.0) * e * g.p1;
    ratio = pc / qc;
    const double im = std::min(ratio.imag(), -1e-300);
    const double radius = std::sqrt(-2.0 / (in.omega * im));
    return radius / std::max(std::abs(g.c * g.xi), 1e-12);
  };
  if (opt.construction == kHat) {
    if (opt.images) {
      std::vector<double> lo0, hi0;
      half_widths(rows, dm, dp, lo0, hi0);
      add_images(rows, med, rr, lo0, hi0);
    }
    half_widths(rows, dm, dp, in.half_lo, in.half_hi);
    in.ext_lo = in.half_lo;
    in.ext_hi = in.half_hi;
    if (opt.full_delay) in.full_delay = &med;
  } else if (opt.construction == kGauss) {
    std::vector<double> r0(rows.size());
    for (std::size_t k = 0; k < rows.size(); ++k) r0[k] = kGaussReach * gauss_sigma(rows[k]);
    add_images(rows, med, rr, r0, r0);
    in.sigma.resize(rows.size());
    in.ext_lo.resize(rows.size());
    for (std::size_t k = 0; k < rows.size(); ++k) {
      in.sigma[k] = gauss_sigma(rows[k]);
      in.ext_lo[k] = kGaussReach * in.sigma[k];
    }
    in.ext_hi = in.ext_lo;
  } else {
    std::vector<double> r0(rows.size());
    std::complex<double> qc, ratio;
    for (std::size_t k = 0; k < rows.size(); ++k) r0[k] = kCervenyReach * cerveny_beam(rows[k], qc, ratio);
    add_images(rows, med, rr, r0, r0);
    in.ext_lo.resize(rows.size());
    in.factor.resize(rows.size());
    in.ratio.resize(rows.size());
    const std::complex<double> e_quarter = std::exp(std::complex<double>(0.0, 1.0) * M_PI / 4.0);
    for (std::size_t k = 0; k < rows.size(); ++k) {
      const Row& g = rows[k];
      const std::size_t i = static_cast<std::size_t>(g.i);
      in.ext_lo[k] = kCervenyReach * cerveny_beam(g, qc, ratio);
      in.ratio[k] = ratio;
      const std::complex<double> q0(0.0, eps[i]);
      const std::complex<double> root =
          std::sqrt(g.c / (rr[static_cast<std::size_t>(g.jr)] * qc)) * ((((g.nbr % 2) + 2) % 2) == 1 ? -1.0 : 1.0);
      in.factor[k] = d_cell[i] / c_s * e_quarter * std::sqrt(q0 * in.omega * std::cos(alpha[i]) / (2.0 * M_PI)) * root;
    }
    in.ext_hi = in.ext_lo;
  }
  PackedArrivals o = pack_beams(rd.size(), nr, beam_sums(rows, in));
  if (opt.conjugate)
    for (auto& v : o.a) v = std::conj(v);
  o.c_source = c_s;
  return o;
}

PackedArrivals sector_arrivals(const SectorJob& job) {
  const Medium& m = job.med;
  const Crossings cr = trace(m, job.alpha, job.zs, job.ranges, job.h_max, job.min_coefficient, job.tol,
                             job.opt.construction == kCerveny);
  const double c_s = eval(m, 0.0, job.zs, range_cell_of(m, 0.0), depth_cell_of(m, job.zs)).c;
  PackedArrivals o = assemble(m, cr, job.alpha, c_s, job.rd, job.ranges, job.opt);
  o.extra = cr.extra;
  return o;
}

std::vector<PackedArrivals> sector_arrivals_batch(const std::vector<SectorJob>& jobs) {
  std::vector<PackedArrivals> out(jobs.size());
  const std::int64_t n = static_cast<std::int64_t>(jobs.size());
  bool failed = false;
  std::string what;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (std::int64_t s = 0; s < n; ++s) {
    try {
      out[static_cast<std::size_t>(s)] = sector_arrivals(jobs[static_cast<std::size_t>(s)]);
    } catch (const std::exception& e) {
#if defined(_OPENMP)
#pragma omp critical(own_rays_batch_error)
#endif
      {
        failed = true;
        what = e.what();
      }
    }
  }
  if (failed) throw std::invalid_argument(what);
  return out;
}


}  // namespace sonar::sim::own_rays
