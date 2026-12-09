// A bed that is not level under the `refracted` tier's curved paths (sonar-mrjd): python/gpusonar/sim/refraction_bed.py
// `trace`, ported one to one for one ray (the NumPy code is the same arithmetic vectorised over rays, in the same
// order; compiled with -ffp-contract=off as refraction.cpp is). docs/PHYSICS_NOTES.md Sec. 47.11 has the formulas.
#include <algorithm>
#include <cmath>
#include <limits>

#include "sonar/core/parallel.hpp"
#include "sonar/sim/refraction.hpp"

namespace sonar::sim::refraction {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kRootTol = 1e-12;  // refraction_bed.py ROOT_TOL

double clip(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

double sign_of(double v) {
  if (v > 0.0) return 1.0;
  if (v < 0.0) return -1.0;
  if (v == 0.0) return 0.0;
  return kNaN;
}

/// refraction_bed.py `segment`: the last vertex of section g with r <= x, kept to the section's last segment.
std::int64_t segment(const BedSections& s, std::int64_t g, double x) {
  std::int64_t lo = s.off[g];
  std::int64_t hi = s.off[g + 1] - 2;
  while (lo < hi) {
    const std::int64_t mid = (lo + hi + 1) / 2;
    if (s.r[mid] <= x) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

struct Seg {
  double sa, ca, za, p, gi, xa, rk, hk, mk;
  double g(double dd) const {
    const double s = sa - p * gi * dd;
    const double c = std::sqrt(std::max(1.0 - s * s, 0.0));
    return hk + mk * ((xa + dd) - rk) - (za + dd * (sa + s) / (ca + c));
  }
};

/// refraction_bed.py `_close` for one element.
double close_root(double lo, double hi, double f_lo, double f_hi, const Seg& sg) {
  double x = f_hi == 0.0 ? hi : 0.5 * (lo + hi);
  bool done = f_hi == 0.0;
  int side = 0;
  for (int it = 0; it < 100 && !done; ++it) {
    const double den = f_hi - f_lo;
    double xn = den != 0.0 ? (lo * f_hi - hi * f_lo) / den : 0.5 * (lo + hi);
    const bool bad = !((xn > std::min(lo, hi)) && (xn < std::max(lo, hi)));
    if (bad) xn = 0.5 * (lo + hi);
    const double fx = sg.g(xn);
    x = xn;
    if (std::abs(fx) < kRootTol) {
      done = true;
      break;
    }
    const bool left = sign_of(fx) == sign_of(f_lo);
    double lo_n = left ? xn : lo, flo_n = left ? fx : f_lo;
    double hi_n = left ? hi : xn, fhi_n = left ? f_hi : fx;
    if (left && side == 1) fhi_n = 0.5 * fhi_n;
    if (!left && side == -1) flo_n = 0.5 * flo_n;
    lo = lo_n;
    f_lo = flo_n;
    hi = hi_n;
    f_hi = fhi_n;
    side = left ? 1 : -1;
  }
  return x;
}

/// refraction_bed.py `_piece_hits` for one ray: the first crossing of the bed by a layer piece.
bool piece_hit(const BedSections& secs, std::int64_t sec, double xa, double span, double za, double zmax, double sa,
               double ca, double p, double gi, bool excl0, double& d_hit, double& m_hit) {
  const std::int64_t k0 = segment(secs, sec, xa);
  const std::int64_t k1 = segment(secs, sec, xa + span);
  for (std::int64_t k = k0, o = 0; k <= k1; ++k, ++o) {
    const double rk = secs.r[k], rk1 = secs.r[k + 1], hk = secs.h[k], hk1 = secs.h[k + 1];
    if (!(std::min(hk, hk1) <= zmax)) continue;
    const double mk = (hk1 - hk) / (rk1 - rk);
    const double dlo = std::max(0.0, rk - xa);
    const double dhi = std::min(span, rk1 - xa);
    const Seg sg{sa, ca, za, p, gi, xa, rk, hk, mk};
    const bool excl = excl0 && (dlo == 0.0) && (o == 0);
    const double g_lo = sg.g(dlo);
    const double g_hi = sg.g(dhi);
    const double s_star = mk / std::sqrt(1.0 + mk * mk);
    const double d_star = gi != 0.0 ? (sa - s_star) / (p * gi) : -1.0;
    const bool inner = (gi != 0.0) && (d_star > dlo) && (d_star < dhi);
    const double g_m = inner ? sg.g(d_star) : 1.0;
    const bool at_left = (g_lo <= 0.0) && !excl && (dhi >= dlo);
    const bool b1 = !at_left && inner && (g_m <= 0.0);
    const bool b2 = !at_left && !b1 && inner && (g_hi <= 0.0);
    const bool b3 = !at_left && !inner && (g_hi <= 0.0) && (dhi > dlo);
    if (at_left) {
      d_hit = dlo;
      m_hit = mk;
      return true;
    }
    if (b1 || b2 || b3) {
      const double lo = b2 ? d_star : dlo;
      const double hi = b1 ? d_star : dhi;
      const double f_lo = b2 ? g_m : g_lo;
      const double f_hi = b1 ? g_m : g_hi;
      d_hit = close_root(lo, hi, f_lo, f_hi, sg);
      m_hit = mk;
      return true;
    }
  }
  return false;
}

}  // namespace

BedTrace bed_trace(const Profile& prof, double zs, double a, int d0, int m, double zt, std::int64_t sec,
                   const BedSections& secs, const double* absorption, int n_bed, double* bed_grazing) {
  const auto& d = prof.depth;
  const auto& cc = prof.speed;
  const auto& gg = prof.gradient;
  const int nl = prof.n_layers;
  for (int k = 0; k < n_bed; ++k) bed_grazing[k] = kNaN;
  const double c_s = prof.c(zs);
  Ray ray = make_ray(a, c_s);
  Channel ch = channel(prof, ray, zs, a);
  double sigma = d0 < 0 ? -1.0 : 1.0;
  double x0 = 0.0, z0 = zs;
  bool start_turn = false, start_bed = false, alive = true;
  double tt = 0.0, ll = 0.0, aa = 0.0;
  int ns = 0, nb = 0, nt = 0;
  double p_surf = kNaN;
  BedTrace out;
  double out_x = kNaN;
  bool out_valid = false;
  const double hmin = secs.hmin[sec];
  for (int leg = 0; leg <= m; ++leg) {
    if (!alive) break;
    const bool last = leg == m;
    const bool up = sigma < 0.0;
    const double z_end = up ? ch.top : ch.bot;
    const bool end_turn = up ? ch.top_turn : ch.bot_turn;
    const double lo_s = std::min(z0, z_end), hi_s = std::max(z0, z_end);
    const bool reach = last && (zt >= lo_s - 1e-9) && (zt <= hi_s + 1e-9);
    const double z_stop = reach ? clip(zt, lo_s, hi_s) : z_end;
    const bool stop_turn = end_turn && (z_stop == z_end);
    const double lo_l = std::min(z0, z_stop), hi_l = std::max(z0, z_stop);
    bool hit = false;
    double xh = 0.0, zh = 0.0, sh = 0.0, chh = 0.0, mh = 0.0;
    double xa = x0;
    bool first_piece = true;
    for (int q = 0; q < nl && !hit; ++q) {
      const int i = up ? nl - 1 - q : q;
      const auto iu = static_cast<std::size_t>(i);
      const double pa = std::max(lo_l, d[iu]);
      const double pb = std::min(hi_l, d[iu + 1]);
      if (!(pb > pa)) continue;
      const double ci = cc[iu], gi = gg[iu], di = d[iu];
      const double c_lo = ci + gi * (pa - di);
      const double c_hi = ci + gi * (pb - di);
      const bool zero_lo = (start_turn && (pa == z0)) || (stop_turn && (pa == z_stop));
      const bool zero_hi = (start_turn && (pb == z0)) || (stop_turn && (pb == z_stop));
      const double span = layer_x(ray, pa, pb, c_lo, c_hi, zero_lo, zero_hi);
      const double za = up ? pb : pa;
      const double c_a = up ? c_hi : c_lo;
      const bool zero_a = up ? zero_hi : zero_lo;
      const double s_a = sigma * (zero_a ? 0.0 : sin_at(ray, c_a));
      const double c_ang = std::sqrt(std::max(1.0 - s_a * s_a, 0.0));
      if (pb >= hmin) {
        double dd = 0.0, mk = 0.0;
        if (piece_hit(secs, sec, xa, span, za, pb, s_a, c_ang, ray.p, gi, start_bed && first_piece, dd, mk)) {
          const double s_h = s_a - ray.p * gi * dd;
          const double c_h = std::sqrt(std::max(1.0 - s_h * s_h, 0.0));
          hit = true;
          xh = xa + dd;
          zh = clip(za + dd * (s_a + s_h) / (c_ang + c_h), pa, pb);
          sh = s_h;
          chh = c_h;
          mh = mk;
        }
      }
      if (!hit) xa = xa + span;
      first_piece = false;
    }
    if (!hit && !up && !end_turn && (z_stop == z_end)) {
      // the floor (the deepest bed of every section) is the bed there to rounding: a contact at the leg's end
      const double s_h = sigma * sin_at(ray, prof.c(z_end));
      const std::int64_t k = segment(secs, sec, xa);
      hit = true;
      xh = xa;
      zh = z_end;
      sh = s_h;
      chh = std::sqrt(std::max(1.0 - s_h * s_h, 0.0));
      mh = (secs.h[k + 1] - secs.h[k]) / (secs.r[k + 1] - secs.r[k]);
    }
    const double z_leg = hit ? zh : z_stop;
    const double lo2 = std::min(z0, z_leg), hi2 = std::max(z0, z_leg);
    const bool t1 = (start_turn && (lo2 == z0)) || (stop_turn && !hit && (lo2 == z_stop));
    const bool t2 = (start_turn && (hi2 == z0)) || (stop_turn && !hit && (hi2 == z_stop));
    const Terms terms = leg_terms(prof, ray, lo2, hi2, absorption, t1, t2);
    const double x_next = hit ? xh : x0 + terms.x;
    tt = tt + terms.t;
    ll = ll + terms.l;
    if (absorption != nullptr) aa = aa + terms.att;
    if (last) {
      out_x = x_next;
      out_valid = reach && !hit;
      out.sin_arrival = sigma * sin_at(ray, prof.c(z_leg));
      out.t = tt;
      out.l = ll;
      out.att = aa;
      out.p = ray.p;
      break;
    }
    // contacts
    const bool bedc = hit;
    const bool turnc = !hit && end_turn;
    const bool surfc = !hit && !end_turn && up;
    const bool floorc = !hit && !end_turn && !up;
    if (floorc) alive = false;
    if (turnc) ++nt;
    if (surfc && std::isnan(p_surf)) p_surf = ray.p;
    if (surfc) ++ns;
    if (turnc) {
      sigma = -sigma;
    } else if (surfc) {
      sigma = 1.0;
    }
    start_turn = turnc;
    start_bed = bedc;
    z0 = z_leg;
    x0 = x_next;
    if (bedc) {
      const double th = std::atan2(sh, chh);
      const double beta = std::atan(mh);
      const double th_new = 2.0 * beta - th;
      if (nb < n_bed) bed_grazing[nb] = th - beta;
      ++nb;
      const double cos_new = std::cos(th_new);
      if (!(cos_new > 0.0)) alive = false;
      const double c_h = prof.c(zh);
      const double sin_new = std::sin(th_new);
      ray.p = cos_new / c_h;
      ray.s2 = sin_new * sin_new;
      ray.cs = c_h;
      const double ang = std::abs(th_new);
      sigma = th_new > 0.0 ? 1.0 : -1.0;
      ch = channel(prof, ray, zh, ang);
    }
  }
  out.valid = out_valid && alive && (out_x >= 0.0);
  out.x = alive ? out_x : kNaN;
  out.n_surface = ns;
  out.n_bottom = nb;
  out.turns = nt;
  out.p_surface = p_surf;
  return out;
}

void bed_trace_batch(const Profile& prof, double zs, std::size_t n, const double* a, const std::int64_t* d0,
                     const std::int64_t* m, const double* zt, const std::int64_t* sec, const BedSections& secs,
                     const double* absorption, int n_bed, BedTrace* out, double* bed_grazing) {
  parallel_for_host(static_cast<std::int64_t>(n), [&](std::int64_t ii) {
    const auto i = static_cast<std::size_t>(ii);
    out[i] = bed_trace(prof, zs, a[i], static_cast<int>(d0[i]), static_cast<int>(m[i]), zt[i], sec[i], secs, absorption,
                       n_bed, bed_grazing + i * static_cast<std::size_t>(n_bed));
  });
}

}  // namespace sonar::sim::refraction
