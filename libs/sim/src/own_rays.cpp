// The own 2-D ray tracer (sonar-1b94); see own_rays.hpp. Every expression follows python/gpusonar/sim/own_rays.py in
// the same order of operations (compiled without fused multiply-adds, as refraction.cpp) so that the two engines agree
// to rounding; tests/python/test_own_rays_engines.py holds them equal.
#include "sonar/sim/own_rays.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sonar::sim::own_rays {
namespace {

struct State {
  double r, z, xi, zeta, tau, q, p;
};

struct Grad {
  double c, cr, cz, crz;
};

Grad eval(const Medium& m, double r, double z, std::int64_t k, std::int64_t j) {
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
  const double cnn = -2.0 * g.crz * c2 * s.xi * s.zeta;
  return {g.c * s.xi, g.c * s.zeta, -g.cr / c2, -g.cz / c2, 1.0 / g.c, g.c * s.p, -cnn / c2 * s.q};
}

State axpy(const State& s, double h, const State& d) {
  return {s.r + h * d.r, s.z + h * d.z, s.xi + h * d.xi, s.zeta + h * d.zeta, s.tau + h * d.tau, s.q + h * d.q,
          s.p + h * d.p};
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
          s.p + f * (k1.p + 2.0 * k2.p + 2.0 * k3.p + k4.p)};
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
                double h_max, double min_coefficient, double tol) {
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
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : extra)
#endif
  for (int i = 0; i < n; ++i) {
    std::int64_t k = range_cell(0.0), j = depth_cell(zs);
    const double c0 = eval(med, 0.0, zs, k, j).c;
    State st{0.0, zs, std::cos(alpha[i]) / c0, std::sin(alpha[i]) / c0, 0.0, 0.0, 1.0 / c0};
    std::int64_t ns = 0, nb = 0, nc = 0;
    std::complex<double> refl(1.0, 0.0);
    std::int64_t last_kind = 0;
    std::complex<double> last_coef(1.0, 0.0);
    for (int it = 0; it < 400000; ++it) {
      const State s0 = st;
      double h = step_limit(med, s0, k, j, h_max);
      const State s1 = land(med, s0, k, j, h, tol);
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
          }
        }
      }
      if (sgn(s1.q) * sgn(s0.q) < 0) ++nc;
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
        st.p = st.p + 2.0 * st.q * g_nu * cos2 / (g.c * g.c * std::max(sin_g, 1e-12));
        const double new_r = tr - 2.0 * tn * nu_r;
        const double new_z = tz - 2.0 * tn * nu_z;
        st.xi = new_r / g.c;
        st.zeta = new_z / g.c;
        tr = new_r;
        tz = new_z;
        if (which == 0) {
          ++ns;
          refl *= -1.0;
          last_kind = 1;
          last_coef = std::complex<double>(-1.0, 0.0);
        } else {
          ++nb;
          const std::complex<double> rb = bottom(med, std::asin(std::min(std::max(sin_g, 0.0), 1.0)));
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
        const double jump = step > 0 ? g_new - g_old : g_old - g_new;
        st.p = st.p - st.q / (g.c * g.c) * jump * (tr * tr) / std::max(std::abs(tz), 1e-12);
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

}  // namespace sonar::sim::own_rays
