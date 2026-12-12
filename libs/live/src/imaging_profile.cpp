// The live chain's imaging through a depth-only sound-speed profile (D-353): the C++ port of recon/profile.py
// `profile_table` and the chain's sizing of it. See imaging_profile.hpp.
#include "sonar/live/imaging_profile.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "sonar/core/parallel.hpp"
#include "sonar/live/chain.hpp"
#include "sonar/live/doppler.hpp"
#include "sonar/live/environment.hpp"
#include "sonar/recon/backproject_kernel.hpp"

namespace sonar::live {

namespace {

std::atomic<std::uint64_t> g_next_imaging_table_id{1};

/// np.geomspace(start, stop, num) for positive start and stop, as NumPy 2 computes it: log10 of both ends, np.linspace
/// between them (i * step + start, the last point the stop itself), 10 ** each, the ends put back exactly.
std::vector<double> geomspace(double start, double stop, int num) {
  const double log_start = std::log10(start), log_stop = std::log10(stop);
  const double step = (log_stop - log_start) / static_cast<double>(num - 1);
  std::vector<double> out(static_cast<std::size_t>(num));
  for (int i = 0; i < num; ++i) {
    double y = static_cast<double>(i) * step;
    y += log_start;
    if (i == num - 1) y = log_stop;
    out[static_cast<std::size_t>(i)] = std::pow(10.0, y);
  }
  out.front() = start;
  out.back() = stop;
  return out;
}

/// np.arange(start, stop, step) for doubles: ceil((stop - start) / step) values start + i * delta, delta being
/// (start + step) - start as NumPy's fill takes it.
std::vector<double> arange(double start, double stop, double step) {
  const auto n = static_cast<std::int64_t>(std::ceil((stop - start) / step));
  std::vector<double> out;
  if (n <= 0) return out;
  out.reserve(static_cast<std::size_t>(n));
  const double delta = (start + step) - start;
  out.push_back(start);
  if (n > 1) out.push_back(start + step);
  for (std::int64_t i = 2; i < n; ++i) out.push_back(start + static_cast<double>(i) * delta);
  return out;
}

/// np.interp(x, xp, fp) for one x (xp increasing).
double interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
  const std::size_t n = xp.size();
  if (n == 1) return fp[0];
  if (x < xp[0]) return fp[0];
  if (x > xp[n - 1]) return fp[n - 1];
  if (x == xp[n - 1]) return fp[n - 1];
  std::size_t j = static_cast<std::size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;
  if (xp[j] == x) return fp[j];
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  double r = slope * (x - xp[j]) + fp[j];
  if (std::isnan(r)) {
    r = slope * (x - xp[j + 1]) + fp[j + 1];
    if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
  }
  return r;
}

/// recon/profile.py `_drop_jumps` mask on one [nz, nr] table slice (double excess in): marks 1 in `bad` for non-finite
/// cells and the 3 nodes around any second difference above `jump_tol` along either axis.
void mark_jumps_slice(const double* e, std::uint8_t* bad, std::size_t n_slice,
                      std::int64_t nz, std::int64_t nr, double jump_tol) {
  const auto at = [nr](std::int64_t i, std::int64_t k) { return static_cast<std::size_t>(i * nr + k); };
  for (std::size_t q = 0; q < n_slice; ++q) bad[q] = std::isfinite(e[q]) ? 0 : 1;
  // axis 0 (depth)
  for (std::int64_t i = 0; i + 2 < nz; ++i) {
    for (std::int64_t k = 0; k < nr; ++k) {
      const double a0 = e[at(i + 1, k)] - e[at(i, k)];
      const double a1 = e[at(i + 2, k)] - e[at(i + 1, k)];
      if (std::abs(a1 - a0) > jump_tol) {
        for (std::int64_t d = 0; d < 3; ++d) bad[at(i + d, k)] = 1;
      }
    }
  }
  // axis 1 (range)
  parallel_for_host(nz, [&](std::int64_t i) {
    for (std::int64_t k = 0; k + 2 < nr; ++k) {
      const double a0 = e[at(i, k + 1)] - e[at(i, k)];
      const double a1 = e[at(i, k + 2)] - e[at(i, k + 1)];
      if (std::abs(a1 - a0) > jump_tol) {
        for (std::int64_t d = 0; d < 3; ++d) bad[at(i, k + d)] = 1;
      }
    }
  });
}

struct FastContacts {
  int n_top = 0;
  int n_bot = 0;
  bool last_top = false;
};

inline FastContacts fast_contacts(int d0, int m) {
  const bool up = d0 < 0;
  const int n_top = up ? (m + 1) / 2 : m / 2;
  const bool last_top = m > 0 ? (up != (m % 2 == 0)) : false;
  return {n_top, m - n_top, last_top};
}

inline double clip_d(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

inline double sign_d(double v) {
  if (v > 0.0) return 1.0;
  if (v < 0.0) return -1.0;
  if (v == 0.0) return 0.0;
  return std::numeric_limits<double>::quiet_NaN();
}

inline double fast_log1p_ratio(double y) {
  if (std::abs(y) <= 0.18) {
    const double inv = 1.0 / (2.0 + y);
    const double u = y * inv;
    const double u2 = u * u;
    return (2.0 * inv) *
           (1.0 + u2 * ((1.0 / 3.0) +
                        u2 * (0.2 + u2 * ((1.0 / 7.0) +
                                          u2 * ((1.0 / 9.0) + u2 * ((1.0 / 11.0) + u2 * (1.0 / 13.0)))))));
  }
  return std::log1p(y) / y;
}

inline double fast_sin_at(double p, double s2, double cs, double c) {
  return std::sqrt(std::max(s2 - p * p * (c - cs) * (c + cs), 0.0));
}

inline double fast_layer_x(double p, double s2, double cs, double za, double zb, double ca, double cb,
                           bool zero_a, bool zero_b) {
  const double dz = zb - za;
  if (!(dz > 0.0)) return 0.0;
  const double sa = zero_a ? 0.0 : fast_sin_at(p, s2, cs, ca);
  const double sb = zero_b ? 0.0 : fast_sin_at(p, s2, cs, cb);
  const double den = sa + sb;
  return p * (ca + cb) * dz / (den > 0.0 ? den : 1.0);
}

inline void fast_layer_xt(double p, double s2, double cs, double za, double zb, double ca, double cb,
                          bool zero_a, bool zero_b, double& out_x, double& out_t) {
  const double dz = zb - za;
  if (!(dz > 0.0)) {
    out_x = 0.0;
    out_t = 0.0;
    return;
  }
  const double sa = zero_a ? 0.0 : fast_sin_at(p, s2, cs, ca);
  const double sb = zero_b ? 0.0 : fast_sin_at(p, s2, cs, cb);
  const double den = sa + sb;
  const double den_s = den > 0.0 ? den : 1.0;
  out_x = p * (ca + cb) * dz / den_s;
  const double dc = cb - ca;
  const double w = p * p * (ca + cb) / (den_s * (1.0 + sb));
  out_t = dz * (fast_log1p_ratio(dc / ca) / ca + fast_log1p_ratio(w * dc) * w);
}

struct FastProfile {
  std::vector<double> depth;
  std::vector<double> speed;
  std::vector<double> gradient;
  double bottom = 0.0;
  bool has_bottom = false;
  int n_layers = 0;

  FastProfile(std::vector<double> d, std::vector<double> c, bool hb)
      : depth(std::move(d)), speed(std::move(c)), bottom(depth.back()), has_bottom(hb),
        n_layers(static_cast<int>(depth.size()) - 1) {
    gradient.resize(static_cast<std::size_t>(n_layers));
    for (int i = 0; i < n_layers; ++i) {
      const auto ui = static_cast<std::size_t>(i);
      gradient[ui] = (speed[ui + 1] - speed[ui]) / (depth[ui + 1] - depth[ui]);
    }
  }

  double c_at(double z) const {
    if (std::isnan(z)) return std::numeric_limits<double>::quiet_NaN();
    if (z <= depth.front()) return speed.front();
    if (z >= depth.back()) return speed.back();
    const auto it = std::upper_bound(depth.begin(), depth.end(), z);
    const auto j = static_cast<std::size_t>(it - depth.begin()) - 1;
    return gradient[j] * (z - depth[j]) + speed[j];
  }

  int layer_index(double z) const {
    const auto it = std::upper_bound(depth.begin(), depth.end(), z);
    const int idx = static_cast<int>(it - depth.begin()) - 1;
    return std::min(std::max(idx, 0), n_layers - 1);
  }

  int lower_layer_index(double z) const {
    const auto lb = std::lower_bound(depth.begin(), depth.end(), z);
    const int idx = static_cast<int>(lb - depth.begin()) - 1;
    return std::min(std::max(idx, 0), n_layers - 1);
  }
};

struct FastChannel {
  double top = 0.0;
  double bot = 0.0;
  int top_layer = 0;
  int bot_layer = 0;
  bool top_turn = false;
  bool bot_turn = false;
};

inline FastChannel find_fast_channel(const FastProfile& prof, double p, double s2, double cs, double cos_a,
                                     double zs, int js_top, int jb_bot) {
  const auto& d = prof.depth;
  const auto& c = prof.speed;
  const auto& g = prof.gradient;
  const auto turns_at = [&](double cj) { return s2 - p * p * (cj - cs) * (cj + cs) <= 0.0; };
  const double two_half_sq = s2 / (1.0 + cos_a);
  const double denom_cos = std::max(cos_a, 1e-300);
  const auto inv_minus = [&](double cj) { return (cs - cj + cj * two_half_sq) / denom_cos; };

  FastChannel ch;
  ch.top = 0.0;
  ch.top_layer = 0;
  for (int j = js_top; j >= 0; --j) {
    const auto uj = static_cast<std::size_t>(j);
    const double upper_end = std::min(d[uj + 1], zs);
    if (turns_at(c[uj])) {
      const double z_star =
          g[uj] != 0.0
              ? (j == js_top ? (zs + (cs * two_half_sq) / (g[uj] * denom_cos)) : (d[uj] + inv_minus(c[uj]) / g[uj]))
              : upper_end;
      ch.top = clip_d(z_star, d[uj], upper_end);
      ch.top_turn = true;
      ch.top_layer = j;
      break;
    }
  }
  ch.bot = prof.bottom;
  ch.bot_layer = prof.n_layers - 1;
  for (int j = jb_bot; j < prof.n_layers; ++j) {
    const auto uj = static_cast<std::size_t>(j);
    const double lower_start = std::max(d[uj], zs);
    if (turns_at(c[uj + 1])) {
      const double z_star =
          g[uj] != 0.0
              ? ((j == jb_bot && zs >= d[uj]) ? (zs + (cs * two_half_sq) / (g[uj] * denom_cos))
                                              : (d[uj] + inv_minus(c[uj]) / g[uj]))
              : lower_start;
      ch.bot = clip_d(z_star, lower_start, d[uj + 1]);
      ch.bot_turn = true;
      ch.bot_layer = j;
      break;
    }
  }
  return ch;
}

inline double leg_x_range(const FastProfile& prof, double p, double s2, double cs, double z1, double z2,
                          int i_lo, int i_hi, bool turn1, bool turn2) {
  if (!(z2 > z1)) return 0.0;
  double sum_x = 0.0;
  const auto& d = prof.depth;
  const auto& c = prof.speed;
  const auto& g = prof.gradient;
  for (int i = i_lo; i <= i_hi; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    const double za = std::max(z1, d[ui]);
    const double zb = std::min(z2, d[ui + 1]);
    if (!(zb > za)) continue;
    sum_x += fast_layer_x(p, s2, cs, za, zb, c[ui] + g[ui] * (za - d[ui]), c[ui] + g[ui] * (zb - d[ui]),
                          turn1 && (za == z1), turn2 && (zb == z2));
  }
  return sum_x;
}

inline void leg_xt_range(const FastProfile& prof, double p, double s2, double cs, double z1, double z2,
                         int i_lo, int i_hi, bool turn1, bool turn2, double& out_x, double& out_t) {
  out_x = 0.0;
  out_t = 0.0;
  if (!(z2 > z1)) return;
  const auto& d = prof.depth;
  const auto& c = prof.speed;
  const auto& g = prof.gradient;
  for (int i = i_lo; i <= i_hi; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    const double za = std::max(z1, d[ui]);
    const double zb = std::min(z2, d[ui + 1]);
    if (!(zb > za)) continue;
    double lx = 0.0, lt = 0.0;
    fast_layer_xt(p, s2, cs, za, zb, c[ui] + g[ui] * (za - d[ui]), c[ui] + g[ui] * (zb - d[ui]),
                  turn1 && (za == z1), turn2 && (zb == z2), lx, lt);
    out_x += lx;
    out_t += lt;
  }
}

inline double combine_legs(int d0, int m, const FastContacts& ct, double s_top, double s_bot, double t_top) {
  const double whole = s_top + s_bot;
  const double t_bot = whole - t_top;
  const double first = d0 < 0 ? s_top : s_bot;
  const double last = ct.last_top ? t_top : t_bot;
  return first + static_cast<double>(std::max(m - 1, 0)) * whole + last;
}

// Single-pass x-only family evaluator (zero log1p, zero atan2, zero binary searches).
inline double eval_family_x_fast(const FastProfile& prof, double zs, double cs, int js_top, int jb_bot,
                                 double a, int d0, int m, const FastContacts& ct, double zt, int li_zt) {
  const double sin_a = std::sin(a);
  const double cos_a = std::cos(a);
  const double p = cos_a / cs;
  const double s2 = sin_a * sin_a;
  const FastChannel ch = find_fast_channel(prof, p, s2, cs, cos_a, zs, js_top, jb_bot);
  const double ztc = clip_d(zt, ch.top, ch.bot);
  const int li_ztc = std::min(std::max(li_zt, ch.top_layer), ch.bot_layer);
  const int li_zsc = std::min(std::max(js_top, ch.top_layer), ch.bot_layer);
  if (m == 0) {
    const double lo_d = std::min(zs, ztc), hi_d = std::max(zs, ztc);
    return leg_x_range(prof, p, s2, cs, lo_d, hi_d, std::min(li_zsc, li_ztc), std::max(li_zsc, li_ztc),
                       ch.top_turn && (lo_d <= ch.top), ch.bot_turn && (hi_d >= ch.bot));
  }
  if (zs <= ztc) {
    const double s1 = leg_x_range(prof, p, s2, cs, ch.top, zs, ch.top_layer, li_zsc, ch.top_turn, false);
    const double s2_leg = leg_x_range(prof, p, s2, cs, zs, ztc, li_zsc, li_ztc,
                                      ch.top_turn && (zs <= ch.top), ch.bot_turn && (ztc >= ch.bot));
    const double s3 = leg_x_range(prof, p, s2, cs, ztc, ch.bot, li_ztc, ch.bot_layer, false, ch.bot_turn);
    return combine_legs(d0, m, ct, s1, s2_leg + s3, s1 + s2_leg);
  }
  const double s1 = leg_x_range(prof, p, s2, cs, ch.top, ztc, ch.top_layer, li_ztc, ch.top_turn, false);
  const double s2_leg = leg_x_range(prof, p, s2, cs, ztc, zs, li_ztc, li_zsc, ch.top_turn && (ztc <= ch.top), false);
  const double s3 = leg_x_range(prof, p, s2, cs, zs, ch.bot, li_zsc, ch.bot_layer, false, ch.bot_turn);
  return combine_legs(d0, m, ct, s1 + s2_leg, s3, s1);
}

struct WaveNode {
  double a = 0.0;
  double x = 0.0;
  double t = 0.0;
  double p = 0.0;
  double s_launch = 0.0;
  double ch_top = 0.0;
  double ch_bot = 0.0;
  int top_layer = -1;
  int bot_layer = -1;
  bool top_turn = false;
  bool bot_turn = false;
  bool inside = false;
  bool valid = false;
  bool clean = false;
};

inline bool channel_strictly_interior(const FastProfile& prof, const FastChannel& ch, double z) {
  if (!(z > ch.top + 1e-6 && z < ch.bot - 1e-6)) return false;
  if (ch.top_turn) {
    const auto ut = static_cast<std::size_t>(ch.top_layer);
    if (!(ch.top > prof.depth[ut] + 1e-7 && ch.top < prof.depth[ut + 1] - 1e-7)) return false;
  }
  if (ch.bot_turn) {
    const auto ub = static_cast<std::size_t>(ch.bot_layer);
    if (!(ch.bot > prof.depth[ub] + 1e-7 && ch.bot < prof.depth[ub + 1] - 1e-7)) return false;
  }
  return true;
}

inline WaveNode eval_wave_node(const FastProfile& prof, double zs, double cs, int js_top, int jb_bot,
                               double a, int d0, int m, int max_turns, const FastContacts& ct,
                               double zt, int li_zt) {
  WaveNode node;
  node.a = a;
  const double sin_a = std::sin(a);
  const double cos_a = std::cos(a);
  const double p = cos_a / cs;
  const double s2 = sin_a * sin_a;
  node.p = p;
  node.s_launch = d0 < 0 ? -sin_a : sin_a;

  const FastChannel ch = find_fast_channel(prof, p, s2, cs, cos_a, zs, js_top, jb_bot);
  node.ch_top = ch.top;
  node.ch_bot = ch.bot;
  node.top_layer = ch.top_layer;
  node.bot_layer = ch.bot_layer;
  node.top_turn = ch.top_turn;
  node.bot_turn = ch.bot_turn;

  const int n_surface = ch.top_turn ? 0 : ct.n_top;
  const int n_bottom = ch.bot_turn ? 0 : ct.n_bot;
  const int turns = (ch.top_turn ? ct.n_top : 0) + (ch.bot_turn ? ct.n_bot : 0);
  const bool inside = (zt >= ch.top - 1e-9) && (zt <= ch.bot + 1e-9);
  node.inside = inside;
  const bool direction_ok = d0 < 0 ? zt <= zs : zt >= zs;
  const bool lost = (ct.n_bot > 0) && !ch.bot_turn && !prof.has_bottom;
  const bool degen = (ct.n_top > 0 && ch.top_turn && (zs - ch.top < 1e-6)) ||
                     (ct.n_bot > 0 && ch.bot_turn && (ch.bot - zs < 1e-6));

  const double ztc = clip_d(zt, ch.top, ch.bot);
  const int li_ztc = std::min(std::max(li_zt, ch.top_layer), ch.bot_layer);
  const int li_zsc = std::min(std::max(js_top, ch.top_layer), ch.bot_layer);

  if (m == 0) {
    const double lo_d = std::min(zs, ztc), hi_d = std::max(zs, ztc);
    leg_xt_range(prof, p, s2, cs, lo_d, hi_d, std::min(li_zsc, li_ztc), std::max(li_zsc, li_ztc),
                 ch.top_turn && (lo_d <= ch.top), ch.bot_turn && (hi_d >= ch.bot), node.x, node.t);
  } else if (zs <= ztc) {
    double s1_x = 0.0, s1_t = 0.0, s2_x = 0.0, s2_t = 0.0, s3_x = 0.0, s3_t = 0.0;
    leg_xt_range(prof, p, s2, cs, ch.top, zs, ch.top_layer, li_zsc, ch.top_turn, false, s1_x, s1_t);
    leg_xt_range(prof, p, s2, cs, zs, ztc, li_zsc, li_ztc,
                 ch.top_turn && (zs <= ch.top), ch.bot_turn && (ztc >= ch.bot), s2_x, s2_t);
    leg_xt_range(prof, p, s2, cs, ztc, ch.bot, li_ztc, ch.bot_layer, false, ch.bot_turn, s3_x, s3_t);
    node.x = combine_legs(d0, m, ct, s1_x, s2_x + s3_x, s1_x + s2_x);
    node.t = combine_legs(d0, m, ct, s1_t, s2_t + s3_t, s1_t + s2_t);
  } else {
    double s1_x = 0.0, s1_t = 0.0, s2_x = 0.0, s2_t = 0.0, s3_x = 0.0, s3_t = 0.0;
    leg_xt_range(prof, p, s2, cs, ch.top, ztc, ch.top_layer, li_ztc, ch.top_turn, false, s1_x, s1_t);
    leg_xt_range(prof, p, s2, cs, ztc, zs, li_ztc, li_zsc, ch.top_turn && (ztc <= ch.top), false, s2_x, s2_t);
    leg_xt_range(prof, p, s2, cs, zs, ch.bot, li_zsc, ch.bot_layer, false, ch.bot_turn, s3_x, s3_t);
    node.x = combine_legs(d0, m, ct, s1_x + s2_x, s3_x, s1_x);
    node.t = combine_legs(d0, m, ct, s1_t + s2_t, s3_t, s1_t);
  }

  node.valid = inside && (m == 0 ? direction_ok : true) && !lost && (node.x >= 0.0) &&
               (n_surface == 0) && (n_bottom == 0) && (turns <= max_turns) && !degen;
  node.clean = node.valid && channel_strictly_interior(prof, ch, zt);
  return node;
}

/// Cumulative prefix tables across profile knots for both range x and travel time t on one sensor depth.
struct SensorFan {
  double zs = 0.0;
  double cs = 0.0;
  int js_top = 0;
  int jb_bot = 0;
  std::size_t n_knots = 0;
  std::size_t j_end_top_turn = 0;
  std::size_t j_end_bot_turn = 0;
  std::vector<double> sin_a;
  std::vector<double> p;
  std::vector<double> s2;
  std::vector<FastChannel> ch;
  std::vector<double> xs_top, xs_bot, whole_x;
  std::vector<double> ts_top, ts_bot, whole_t;
  std::vector<double> x_nodes;  // [n_fan, n_knots]
  std::vector<double> t_nodes;  // [n_fan, n_knots]
};

inline void from_top_xt(const FastProfile& prof, const SensorFan& fan, std::size_t j, double z, int li,
                        double& out_x, double& out_t, bool& inside) {
  const FastChannel& ch = fan.ch[j];
  if (z <= ch.top) {
    inside = (z >= ch.top - 1e-9);
    out_x = 0.0;
    out_t = 0.0;
    return;
  }
  if (z >= ch.bot) {
    inside = (z <= ch.bot + 1e-9);
    out_x = fan.whole_x[j];
    out_t = fan.whole_t[j];
    return;
  }
  inside = true;
  const auto uli = static_cast<std::size_t>(li);
  const double start = clip_d(prof.depth[uli], ch.top, ch.bot);
  const double end = std::max(z, start);
  double px = 0.0, pt = 0.0;
  if (end > start) {
    const double ca = prof.speed[uli] + prof.gradient[uli] * (start - prof.depth[uli]);
    const double cb = prof.speed[uli] + prof.gradient[uli] * (end - prof.depth[uli]);
    fast_layer_xt(fan.p[j], fan.s2[j], fan.cs, start, end, ca, cb,
                  ch.top_turn && (start == ch.top), false, px, pt);
  }
  const std::size_t idx = j * fan.n_knots + uli;
  out_x = fan.x_nodes[idx] + px;
  out_t = fan.t_nodes[idx] + pt;
}

inline double fan_family_val(double v_top, double v_bot, double v_whole, int d0, int m, const FastContacts& ct,
                             double g) {
  if (m == 0) return d0 < 0 ? v_top - g : g - v_top;
  const double first = d0 < 0 ? v_top : v_bot;
  const double last = ct.last_top ? g : v_whole - g;
  return first + static_cast<double>(std::max(m - 1, 0)) * v_whole + last;
}

inline double hermite_cubic(double u, double y0, double y1, double dy0, double dy1) {
  const double u2 = u * u;
  const double u3 = u2 * u;
  return (2.0 * u3 - 3.0 * u2 + 1.0) * y0 + (u3 - 2.0 * u2 + u) * dy0 + (-2.0 * u3 + 3.0 * u2) * y1 + (u3 - u2) * dy1;
}

struct QuadPoly {
  double x0 = 0.0;
  double x1 = 0.0;
  double c0 = 0.0;
  double c1 = 0.0;
  double c2 = 0.0;

  static QuadPoly fit(double xa, double ya, double xb, double yb, double xc, double yc) {
    QuadPoly q;
    q.x0 = xa;
    q.x1 = xb;
    q.c0 = ya;
    const double d01 = (yb - ya) / (xb - xa);
    const double d12 = (yc - yb) / (xc - xb);
    q.c1 = d01;
    q.c2 = (d12 - d01) / (xc - xa);
    return q;
  }

  double eval(double x) const { return c0 + (x - x0) * (c1 + (x - x1) * c2); }
};

template <typename T>
struct RawBuf {
  std::unique_ptr<T[]> ptr;
  std::size_t cap = 0;

  void ensure(std::size_t n) {
    if (cap < n) {
      ptr.reset(new T[n]);
      cap = n;
    }
  }
  T* data() { return ptr.get(); }
};

struct TableScratch {
  RawBuf<double> excess_d;
  RawBuf<std::uint8_t> bad;
};

std::mutex g_table_scratch_mutex;
std::unique_ptr<TableScratch> g_table_scratch;

void fast_first_arrival_tables(const FastProfile& prof, const std::vector<double>& sensor_depths, double c_ref,
                               double dr, std::int64_t nr, double z0, double dz, std::int64_t nz, int max_turns,
                               const std::vector<double>& grid, double tol, double jump_tol,
                               std::vector<float>& out_excess, std::vector<float>& out_dsin,
                               double& out_margin, bool& out_any) {
  const std::size_t n_zs = sensor_depths.size();
  const std::size_t n_fan = grid.size();
  const auto per_zs = static_cast<std::size_t>(nz * nr);
  const std::size_t n_total = n_zs * per_zs;
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const double inf_d = std::numeric_limits<double>::infinity();

  const std::size_t batch_zs =
      (per_zs == 0) ? n_zs : std::min(n_zs, std::max<std::size_t>(1, 2000000ULL / per_zs));
  const std::size_t batch_elems = std::max<std::size_t>(1, batch_zs * per_zs);

  std::unique_ptr<TableScratch> scratch;
  {
    const std::lock_guard<std::mutex> lock(g_table_scratch_mutex);
    if (g_table_scratch) scratch = std::move(g_table_scratch);
  }
  if (!scratch) scratch = std::make_unique<TableScratch>();
  scratch->excess_d.ensure(batch_elems);
  scratch->bad.ensure(batch_elems);
  double* const excess_ptr = scratch->excess_d.data();
  std::uint8_t* const bad_ptr = scratch->bad.data();

  out_excess.resize(n_total);
  out_dsin.resize(n_total);

  // 1. Precompute cumulative knot prefix tables (both range x and travel time t) per sensor depth in O(n_fan * K).
  std::vector<SensorFan> fans(n_zs);
  for (std::size_t is = 0; is < n_zs; ++is) {
    SensorFan& f = fans[is];
    f.zs = sensor_depths[is];
    f.cs = prof.c_at(f.zs);
    f.js_top = prof.layer_index(f.zs);
    f.jb_bot = prof.lower_layer_index(f.zs);
    f.n_knots = prof.depth.size();
    f.sin_a.resize(n_fan);
    f.p.resize(n_fan);
    f.s2.resize(n_fan);
    f.ch.resize(n_fan);
    f.xs_top.resize(n_fan);
    f.xs_bot.resize(n_fan);
    f.whole_x.resize(n_fan);
    f.ts_top.resize(n_fan);
    f.ts_bot.resize(n_fan);
    f.whole_t.resize(n_fan);
    f.x_nodes.resize(n_fan * f.n_knots);
    f.t_nodes.resize(n_fan * f.n_knots);
  }

  if (n_fan > 0) {
    parallel_for_host(static_cast<std::int64_t>(n_zs * n_fan), [&](std::int64_t idx) {
      const auto is = static_cast<std::size_t>(idx) / n_fan;
      const auto j = static_cast<std::size_t>(idx) % n_fan;
      SensorFan& f = fans[is];
      const double a = grid[j];
      const double sin_a = std::sin(a);
      const double cos_a = std::cos(a);
      const double p = cos_a / f.cs;
      const double s2 = sin_a * sin_a;
      const FastChannel ch = find_fast_channel(prof, p, s2, f.cs, cos_a, f.zs, f.js_top, f.jb_bot);
      f.sin_a[j] = sin_a;
      f.p[j] = p;
      f.s2[j] = s2;
      f.ch[j] = ch;

      const std::size_t row_off = j * f.n_knots;
      double acc_x = 0.0, acc_t = 0.0;
      f.x_nodes[row_off] = 0.0;
      f.t_nodes[row_off] = 0.0;
      for (int k = 0; k < prof.n_layers; ++k) {
        const auto uk = static_cast<std::size_t>(k);
        const double za = clip_d(prof.depth[uk], ch.top, ch.bot);
        const double zb = clip_d(prof.depth[uk + 1], ch.top, ch.bot);
        if (zb > za) {
          const double ca = prof.speed[uk] + prof.gradient[uk] * (za - prof.depth[uk]);
          const double cb = prof.speed[uk] + prof.gradient[uk] * (zb - prof.depth[uk]);
          double lx = 0.0, lt = 0.0;
          fast_layer_xt(p, s2, f.cs, za, zb, ca, cb,
                        ch.top_turn && (za == ch.top), ch.bot_turn && (zb >= ch.bot), lx, lt);
          acc_x += lx;
          acc_t += lt;
        }
        f.x_nodes[row_off + uk + 1] = acc_x;
        f.t_nodes[row_off + uk + 1] = acc_t;
      }
      f.whole_x[j] = acc_x;
      f.whole_t[j] = acc_t;
      bool ins_s = false;
      double xt_s = 0.0, tt_s = 0.0;
      from_top_xt(prof, f, j, f.zs, f.js_top, xt_s, tt_s, ins_s);
      f.xs_top[j] = xt_s;
      f.ts_top[j] = tt_s;
      f.xs_bot[j] = acc_x - xt_s;
      f.ts_bot[j] = acc_t - tt_s;
    });

    for (std::size_t is = 0; is < n_zs; ++is) {
      SensorFan& f = fans[is];
      std::size_t last_top = 0, last_bot = 0;
      bool any_top = false, any_bot = false;
      for (std::size_t j = 0; j < n_fan; ++j) {
        if (f.ch[j].top_turn) {
          any_top = true;
          last_top = j;
        }
        if (f.ch[j].bot_turn) {
          any_bot = true;
          last_bot = j;
        }
      }
      f.j_end_top_turn = any_top ? std::min(n_fan, last_top + 2) : 0;
      f.j_end_bot_turn = any_bot ? std::min(n_fan, last_bot + 2) : 0;
    }
  }

  // 2. Solve all (is, iz) rows in parallel chunks (reusing per-worker buffers and writing in-place into scratch).
  const std::int64_t total_rows = static_cast<std::int64_t>(n_zs) * nz;
  const double inv_dr = 1.0 / dr;
  const double inv_c_ref = 1.0 / c_ref;

  struct SmoothPairTask {
    WaveNode L;
    WaveNode R;
    std::int64_t k_lo;
    std::int64_t k_hi;
    int depth;
  };

  std::vector<double> r_sq(static_cast<std::size_t>(nr));
  for (std::int64_t k = 0; k < nr; ++k) {
    const double rk = static_cast<double>(k) * dr;
    r_sq[static_cast<std::size_t>(k)] = rk * rk;
  }
  std::vector<double> row_margin(static_cast<std::size_t>(total_rows), -1.0);
  std::vector<std::uint8_t> row_any(static_cast<std::size_t>(total_rows), 0);

  for (std::size_t is0 = 0; is0 < n_zs; is0 += batch_zs) {
  const std::size_t is1 = std::min(n_zs, is0 + batch_zs);
  const std::int64_t batch_rows = static_cast<std::int64_t>(is1 - is0) * nz;
  const std::int64_t n_chunks = std::max<std::int64_t>(1, std::min<std::int64_t>(batch_rows, 32));
  parallel_for_host(n_chunks, [&](std::int64_t chunk_idx) {
    const std::int64_t r_begin = (chunk_idx * batch_rows) / n_chunks;
    const std::int64_t r_end = ((chunk_idx + 1) * batch_rows) / n_chunks;
    if (r_begin >= r_end) return;

    std::vector<double> dir_x(n_fan), dir_t(n_fan);
    std::vector<std::uint8_t> in_dir(n_fan);
    std::vector<double> gx_row(max_turns > 0 ? n_fan : 0), gt_row(max_turns > 0 ? n_fan : 0);
    std::vector<std::uint8_t> in_row(max_turns > 0 ? n_fan : 0);
    std::vector<WaveNode> fan_nodes(n_fan);
    std::vector<double> row_s(static_cast<std::size_t>(nr));
    SmoothPairTask stack[32];

    for (std::int64_t b_row = r_begin; b_row < r_end; ++b_row) {
      const auto local_is = static_cast<std::size_t>(b_row / nz);
      const std::size_t is = is0 + local_is;
      const std::int64_t iz = b_row % nz;
      const SensorFan& fan = fans[is];
      const double zs = fan.zs;
      const double cs = fan.cs;
      const std::size_t slice_node = local_is * per_zs + static_cast<std::size_t>(iz * nr);
      const std::size_t out_node = is * per_zs + static_cast<std::size_t>(iz * nr);

      double* const best_t = excess_ptr + slice_node;
      double* const best_s = row_s.data();
      std::fill_n(best_t, static_cast<std::size_t>(nr), inf_d);

      const double z_row = clip_d(z0 + static_cast<double>(iz) * dz, 0.0, prof.bottom);
      const double z_dir = std::abs(z_row - zs) < 1e-6 ? (zs + 1e-6 <= prof.bottom ? zs + 1e-6 : zs - 1e-6) : z_row;
      const int li_row = prof.layer_index(z_row);
      const int li_dir = prof.layer_index(z_dir);

      const int i_dir_lo = std::min(fan.js_top, li_dir);
      const int i_dir_hi = std::max(fan.js_top, li_dir);
      for (std::size_t j = 0; j < n_fan; ++j) {
        const FastChannel& ch = fan.ch[j];
        in_dir[j] = ((z_dir >= ch.top - 1e-9) && (z_dir <= ch.bot + 1e-9)) ? 1 : 0;
        const double ztc = clip_d(z_dir, ch.top, ch.bot);
        const double lo_d = std::min(zs, ztc), hi_d = std::max(zs, ztc);
        leg_xt_range(prof, fan.p[j], fan.s2[j], cs, lo_d, hi_d, i_dir_lo, i_dir_hi,
                     ch.top_turn && (lo_d <= ch.top), ch.bot_turn && (hi_d >= ch.bot),
                     dir_x[j], dir_t[j]);
      }

      if (max_turns > 0) {
        for (std::size_t j = 0; j < n_fan; ++j) {
          bool ins = false;
          from_top_xt(prof, fan, j, z_row, li_row, gx_row[j], gt_row[j], ins);
          in_row[j] = ins ? 1 : 0;
        }
      }

      auto make_fan_node = [&](std::size_t j, int d0, int m, const FastContacts& ct, double z) -> WaveNode {
        WaveNode node;
        node.a = grid[j];
        if (m == 0) {
          node.x = dir_x[j];
          node.t = dir_t[j];
          node.inside = (in_dir[j] != 0);
        } else {
          node.x = fan_family_val(fan.xs_top[j], fan.xs_bot[j], fan.whole_x[j], d0, m, ct, gx_row[j]);
          node.t = fan_family_val(fan.ts_top[j], fan.ts_bot[j], fan.whole_t[j], d0, m, ct, gt_row[j]);
          node.inside = (in_row[j] != 0);
        }
        node.p = fan.p[j];
        node.s_launch = d0 < 0 ? -fan.sin_a[j] : fan.sin_a[j];
        const FastChannel& ch = fan.ch[j];
        node.ch_top = ch.top;
        node.ch_bot = ch.bot;
        node.top_layer = ch.top_layer;
        node.bot_layer = ch.bot_layer;
        node.top_turn = ch.top_turn;
        node.bot_turn = ch.bot_turn;
        const int n_surf = ch.top_turn ? 0 : ct.n_top;
        const int n_bot = ch.bot_turn ? 0 : ct.n_bot;
        const int turns = (ch.top_turn ? ct.n_top : 0) + (ch.bot_turn ? ct.n_bot : 0);
        const bool dir_ok = d0 < 0 ? z <= zs : z >= zs;
        const bool lost = (ct.n_bot > 0) && !ch.bot_turn && !prof.has_bottom;
        const bool degen = (ct.n_top > 0 && ch.top_turn && (zs - ch.top < 1e-6)) ||
                           (ct.n_bot > 0 && ch.bot_turn && (ch.bot - zs < 1e-6));
        node.valid = node.inside && (m == 0 ? dir_ok : true) && !lost && (node.x >= 0.0) &&
                     (n_surf == 0) && (n_bot == 0) && (turns <= max_turns) && !degen;
        node.clean = node.valid && channel_strictly_interior(prof, ch, z);
        return node;
      };

      auto bin_window = [&](double xa, double xb, std::int64_t k_lo_b, std::int64_t k_hi_b,
                            std::int64_t& k_first, std::int64_t& k_last) -> bool {
        if (!std::isfinite(xa) || !std::isfinite(xb) || xa == xb) return false;
        const double x_min = std::min(xa, xb), x_max = std::max(xa, xb);
        k_first = std::max<std::int64_t>(k_lo_b, static_cast<std::int64_t>(std::floor(x_min * inv_dr)) - 1);
        k_last = std::min<std::int64_t>(k_hi_b, static_cast<std::int64_t>(std::ceil(x_max * inv_dr)) + 1);
        while (k_first <= k_last && std::max(static_cast<double>(k_first) * dr, 1e-6) < x_min) ++k_first;
        while (k_last >= k_first && !(std::max(static_cast<double>(k_last) * dr, 1e-6) < x_max)) --k_last;
        return k_first <= k_last;
      };

      for (int m = 0; m <= max_turns; ++m) {
        const double z = m == 0 ? z_dir : z_row;
        const int li = m == 0 ? li_dir : li_row;

        for (const int d0 : {-1, 1}) {
          const bool dir_ok = d0 < 0 ? (z <= zs) : (z >= zs);
          if (m == 0 && !dir_ok) continue;
          const FastContacts ct = fast_contacts(d0, m);

          auto prune_bracket = [&](const WaveNode& nL, const WaveNode& nR) -> bool {
            if (!nL.inside && !nR.inside) return true;
            if ((ct.n_top > 0) && !nL.top_turn && !nR.top_turn) return true;
            if ((ct.n_bot > 0) && !nL.bot_turn && !nR.bot_turn) return true;
            if ((ct.n_top > 0 && nR.top_turn && (zs - nR.ch_top < 1e-6)) ||
                (ct.n_bot > 0 && nR.bot_turn && (nR.ch_bot - zs < 1e-6))) {
              return true;
            }
            return false;
          };

          auto solve_illinois_range = [&](const WaveNode& nL, const WaveNode& nR,
                                          std::int64_t k_first, std::int64_t k_last) {
            for (std::int64_t k = k_first; k <= k_last; ++k) {
              const double r = std::max(static_cast<double>(k) * dr, 1e-6);
              const double fa = nL.x - r, fb = nR.x - r;
              if ((fa > 0.0) == (fb > 0.0)) continue;
              double lo = nL.a, hi = nR.a, flo = fa, fhi = fb, a = 0.5 * (lo + hi);
              int side = 0;
              const double tl = tol * std::max(1.0, r);
              for (int it = 0; it < 60; ++it) {
                const double den = fhi - flo;
                a = den != 0.0 ? (lo * fhi - hi * flo) / den : 0.5 * (lo + hi);
                if (!((a > std::min(lo, hi)) && (a < std::max(lo, hi)))) a = 0.5 * (lo + hi);
                const double fv = eval_family_x_fast(prof, zs, cs, fan.js_top, fan.jb_bot, a, d0, m, ct, z, li) - r;
                if (std::abs(fv) < tl) break;
                const bool left = sign_d(fv) == sign_d(flo);
                if (left) {
                  lo = a;
                  flo = fv;
                } else {
                  hi = a;
                  fhi = fv;
                }
                if (left && side == 1) fhi *= 0.5;
                if (!left && side == -1) flo *= 0.5;
                side = left ? 1 : -1;
              }
              const WaveNode root = eval_wave_node(prof, zs, cs, fan.js_top, fan.jb_bot, a, d0, m, max_turns, ct, z, li);
              if (!root.valid) continue;
              if (!(std::abs(root.x - r) < 1e-6 * std::max(1.0, r))) continue;
              const auto uk = static_cast<std::size_t>(k);
              if (root.t < best_t[uk]) {
                best_t[uk] = root.t;
                best_s[uk] = root.s_launch;
              }
            }
          };

          auto eval_smooth_valid_pair = [&](const WaveNode& vL0, const WaveNode& vR0,
                                            std::int64_t k_lo_b, std::int64_t k_hi_b) {
            int sp = 0;
            stack[sp++] = {vL0, vR0, k_lo_b, k_hi_b, 0};

            while (sp > 0) {
              const SmoothPairTask cur = stack[--sp];
              std::int64_t k_first = 0, k_last = -1;
              if (!bin_window(cur.L.x, cur.R.x, cur.k_lo, cur.k_hi, k_first, k_last)) continue;
              const bool same_layers =
                  (m == 0) || (cur.L.top_layer == cur.R.top_layer && cur.L.bot_layer == cur.R.bot_layer);
              const double dx = cur.R.x - cur.L.x;
              const double adx = std::abs(dx);
              const double d_alpha = cur.R.a - cur.L.a;
              const double s_dt = dx >= 0.0 ? (cur.R.t - cur.L.t) : (cur.L.t - cur.R.t);
              const double t_eps = 1.0e-11 + 1.0e-11 * adx;
              const bool monotone_ok = same_layers && (adx > 1.0e-12) &&
                                       (s_dt >= adx * std::min(cur.L.p, cur.R.p) - t_eps) &&
                                       (s_dt <= adx * std::max(cur.L.p, cur.R.p) + t_eps);

              if (monotone_ok && d_alpha <= 1.5e-5 && adx <= 0.35) {
                const double inv_dx = 1.0 / dx;
                const double dt0 = dx * cur.L.p, dt1 = dx * cur.R.p;
                const double ds = cur.R.s_launch - cur.L.s_launch;
                for (std::int64_t k = k_first; k <= k_last; ++k) {
                  const double r = std::max(static_cast<double>(k) * dr, 1e-6);
                  const double u = (r - cur.L.x) * inv_dx;
                  const double t_val = hermite_cubic(u, cur.L.t, cur.R.t, dt0, dt1);
                  const auto uk = static_cast<std::size_t>(k);
                  if (t_val < best_t[uk]) {
                    best_t[uk] = t_val;
                    best_s[uk] = cur.L.s_launch + u * ds;
                  }
                }
                continue;
              }

              if ((same_layers && !monotone_ok) || cur.depth >= 12) {
                solve_illinois_range(cur.L, cur.R, k_first, k_last);
                continue;
              }

              const double aM = 0.5 * (cur.L.a + cur.R.a);
              const WaveNode vM = eval_wave_node(prof, zs, cs, fan.js_top, fan.jb_bot, aM, d0, m, max_turns, ct, z, li);
              if (!vM.valid) {
                solve_illinois_range(cur.L, cur.R, k_first, k_last);
                continue;
              }

              if (monotone_ok && d_alpha <= 5.0e-3) {
                const double dx1 = vM.x - cur.L.x, dx2 = cur.R.x - vM.x;
                const bool m_layers =
                    (m == 0) || (vM.top_layer == cur.L.top_layer && vM.bot_layer == cur.L.bot_layer);
                if (m_layers && dx1 * dx2 > 0.0) {
                  const double uM = dx1 / dx;
                  const double s_lin = cur.L.s_launch + uM * (cur.R.s_launch - cur.L.s_launch);
                  if (uM > 0.35 && uM < 0.65 &&
                      std::abs(vM.s_launch - s_lin) <= 4.0e-7 &&
                      std::abs(vM.t - hermite_cubic(uM, cur.L.t, cur.R.t, dx * cur.L.p, dx * cur.R.p)) <= 1.0e-10) {
                    const QuadPoly q_s =
                        QuadPoly::fit(cur.L.x, cur.L.s_launch, vM.x, vM.s_launch, cur.R.x, cur.R.s_launch);
                    const double inv_dx1 = 1.0 / dx1, inv_dx2 = 1.0 / dx2;
                    const double dt1_0 = dx1 * cur.L.p, dt1_1 = dx1 * vM.p;
                    const double dt2_0 = dx2 * vM.p, dt2_1 = dx2 * cur.R.p;
                    for (std::int64_t k = k_first; k <= k_last; ++k) {
                      const double r = std::max(static_cast<double>(k) * dr, 1e-6);
                      const bool in_first = dx > 0.0 ? (r < vM.x) : (r >= vM.x);
                      const double t_val = in_first
                                               ? hermite_cubic((r - cur.L.x) * inv_dx1, cur.L.t, vM.t, dt1_0, dt1_1)
                                               : hermite_cubic((r - vM.x) * inv_dx2, vM.t, cur.R.t, dt2_0, dt2_1);
                      const auto uk = static_cast<std::size_t>(k);
                      if (t_val < best_t[uk]) {
                        best_t[uk] = t_val;
                        best_s[uk] = q_s.eval(r);
                      }
                    }
                    continue;
                  }
                }
              }

              stack[sp++] = {vM, cur.R, k_first, k_last, cur.depth + 1};
              stack[sp++] = {cur.L, vM, k_first, k_last, cur.depth + 1};
            }
          };

          auto isolate_edge_nonrecursive = [&](WaveNode curL, WaveNode curR,
                                               std::int64_t k_lo_b, std::int64_t k_hi_b) {
            for (int step = 0; step < 18; ++step) {
              if (prune_bracket(curL, curR)) return;
              std::int64_t kf = 0, kl = -1;
              if (!bin_window(curL.x, curR.x, k_lo_b, k_hi_b, kf, kl)) return;
              if (kl - kf + 1 <= 4) {
                solve_illinois_range(curL, curR, kf, kl);
                return;
              }
              const double aM = 0.5 * (curL.a + curR.a);
              const WaveNode nM = eval_wave_node(prof, zs, cs, fan.js_top, fan.jb_bot, aM, d0, m, max_turns, ct, z, li);
              if (curL.valid && !curR.valid) {
                if (nM.valid) {
                  eval_smooth_valid_pair(curL, nM, kf, kl);
                  curL = nM;
                } else {
                  curR = nM;
                }
              } else {
                if (nM.valid) {
                  eval_smooth_valid_pair(nM, curR, kf, kl);
                  curR = nM;
                } else {
                  curL = nM;
                }
              }
            }
            std::int64_t kf = 0, kl = -1;
            if (!prune_bracket(curL, curR) && bin_window(curL.x, curR.x, k_lo_b, k_hi_b, kf, kl)) {
              solve_illinois_range(curL, curR, kf, kl);
            }
          };

          std::size_t j_end = n_fan;
          if (ct.n_top > 0) j_end = std::min(j_end, fan.j_end_top_turn);
          if (ct.n_bot > 0) j_end = std::min(j_end, fan.j_end_bot_turn);
          if (j_end < 2) continue;

          for (std::size_t j = 0; j < j_end; ++j) {
            fan_nodes[j] = make_fan_node(j, d0, m, ct, z);
          }
          for (std::size_t j = 1; j < j_end; ++j) {
            const WaveNode& nL = fan_nodes[j - 1];
            const WaveNode& nR = fan_nodes[j];
            if (!(nL.inside || nR.inside)) continue;
            if (prune_bracket(nL, nR)) continue;
            std::int64_t kf = 0, kl = -1;
            if (!bin_window(nL.x, nR.x, 0, nr - 1, kf, kl)) continue;
            if (nL.valid && nR.valid) {
              eval_smooth_valid_pair(nL, nR, kf, kl);
            } else if (nL.valid != nR.valid && (kl - kf + 1) > 8 &&
                       ((nL.x - nR.x) != 0.0)) {
              isolate_edge_nonrecursive(nL, nR, kf, kl);
            } else {
              solve_illinois_range(nL, nR, kf, kl);
            }
          }
        }
      }

      const double zz = z_row - zs;
      const double zz_sq = zz * zz;
      float* const out_s_row = out_dsin.data() + out_node;
      for (std::int64_t k = 0; k < nr; ++k) {
        const auto uk = static_cast<std::size_t>(k);
        if (!std::isfinite(best_t[uk])) {
          best_t[uk] = nan_d;
          out_s_row[uk] = nan_f;
          continue;
        }
        const double slant = std::sqrt(r_sq[uk] + zz_sq);
        const double s_straight = slant > 0.0 ? zz / slant : 0.0;
        best_t[uk] = best_t[uk] - slant * inv_c_ref;
        out_s_row[uk] = static_cast<float>(best_s[uk] - s_straight);
      }
    }
  });

  // 3. Mark jump cells across each [nz, nr] slice in the current batch.
  for (std::size_t local_is = 0; local_is < (is1 - is0); ++local_is) {
    mark_jumps_slice(excess_ptr + local_is * per_zs, bad_ptr + local_is * per_zs, per_zs, nz, nr, jump_tol);
  }

  // 4. Cast excess to float32, apply jump mask, and compute exact angle_margin (scanning nr-1 -> 0 with fast MVT bound).
  parallel_for_host(batch_rows, [&](std::int64_t b_row) {
    const auto local_is = static_cast<std::size_t>(b_row / nz);
    const std::size_t is = is0 + local_is;
    const std::int64_t iz = b_row % nz;
    const std::size_t slice_base = local_is * per_zs + static_cast<std::size_t>(iz * nr);
    const std::size_t out_base = is * per_zs + static_cast<std::size_t>(iz * nr);
    const double zz = (z0 + dz * static_cast<double>(iz)) - sensor_depths[is];
    const double zz_sq = zz * zz;
    const std::int64_t k_fast_min =
        (dr > 0.0) ? static_cast<std::int64_t>(std::ceil((2.0 * std::abs(zz)) / dr)) + 1 : nr;
    double local_margin = -1.0;
    float ds_thresh_f = -1.0F;
    bool local_any = false;
    for (std::int64_t k = nr - 1; k >= 0; --k) {
      const auto uk = static_cast<std::size_t>(k);
      const std::size_t sq = slice_base + uk;
      const std::size_t oq = out_base + uk;
      float ex_f;
      float ds_f = out_dsin[oq];
      if (bad_ptr[sq] != 0) {
        ex_f = nan_f;
        ds_f = nan_f;
        out_dsin[oq] = nan_f;
      } else {
        ex_f = static_cast<float>(excess_ptr[sq]);
        if (std::isnan(ex_f)) {
          ds_f = nan_f;
          out_dsin[oq] = nan_f;
        }
      }
      out_excess[oq] = ex_f;
      if (k >= k_fast_min && local_any && !(std::abs(ds_f) > ds_thresh_f)) continue;
      if (!std::isfinite(ds_f)) continue;
      const double slant = std::sqrt(r_sq[uk] + zz_sq);
      const double s0 = slant > 0.0 ? zz / slant : 0.0;
      const double ds = static_cast<double>(ds_f);
      const double s1 = std::min(std::max(s0 + ds, -1.0), 1.0);
      const double bend = std::abs(std::asin(s1) - std::asin(s0));
      if (std::isfinite(bend)) {
        local_any = true;
        if (bend > local_margin) {
          local_margin = bend;
          ds_thresh_f = static_cast<float>(std::min(0.25, std::max(0.0, local_margin) * 0.70));
        }
      }
    }
    const std::int64_t global_row = static_cast<std::int64_t>(is) * nz + iz;
    row_margin[static_cast<std::size_t>(global_row)] = local_margin;
    row_any[static_cast<std::size_t>(global_row)] = local_any ? 1 : 0;
  });
  }

  if (batch_elems <= 4000000ULL) {
    const std::lock_guard<std::mutex> lock(g_table_scratch_mutex);
    if (!g_table_scratch || g_table_scratch->excess_d.cap < scratch->excess_d.cap) {
      g_table_scratch = std::move(scratch);
    }
  }

  out_margin = -1.0;
  out_any = false;
  for (std::int64_t row_idx = 0; row_idx < total_rows; ++row_idx) {
    if (row_any[static_cast<std::size_t>(row_idx)] != 0) {
      out_any = true;
      out_margin = std::max(out_margin, row_margin[static_cast<std::size_t>(row_idx)]);
    }
  }
}

struct RawTableCacheKey {
  std::vector<double> knot_depth;
  std::vector<double> knot_speed;
  std::vector<double> nodes;
  bool has_bottom = false;
  bool exact = false;
  double step = 0.0;
  double c_ref = 0.0;
  double z_lo = 0.0;
  double dr = 0.0;
  double dz = 0.0;
  std::int64_t nz = 0;
  std::int64_t nr = 0;
  int max_turns = 0;
  double tol = 0.0;
  double jump_tol = 0.0;

  bool operator==(const RawTableCacheKey& o) const {
    return has_bottom == o.has_bottom && exact == o.exact && step == o.step && c_ref == o.c_ref &&
           z_lo == o.z_lo && dr == o.dr && dz == o.dz && nz == o.nz && nr == o.nr &&
           max_turns == o.max_turns && tol == o.tol && jump_tol == o.jump_tol &&
           knot_depth == o.knot_depth && knot_speed == o.knot_speed && nodes == o.nodes;
  }
};

struct RawTablePayload {
  std::vector<float> excess;
  std::vector<float> dsin;
  float angle_margin = 0.0F;
};

bool global_profile_table_cache_enabled() {
  const char* env = std::getenv("GPUSONAR_PROFILE_TABLE_CACHE");
  if (env != nullptr && env[0] != '\0' && (env[0] == '0' || env[0] == 'f' || env[0] == 'F')) return false;
  return true;
}

std::mutex g_raw_table_cache_mutex;
constexpr std::size_t kGlobalRawTableCacheCap = 24;
std::list<std::pair<RawTableCacheKey, std::shared_ptr<const RawTablePayload>>> g_raw_table_cache;

std::unique_ptr<ImagingTable> build_table(const std::vector<double>& depth, const std::vector<double>& speed, double water_depth,
                                          const std::vector<double>& sensor_depths, double c_ref, double max_range, double z_lo,
                                          double z_hi, double dr, double dz, double dzs, int max_turns, double tol, double jump_tol,
                                          bool allow_exact) {
  const ProfileKnots prof = layered_knots(depth, speed, water_depth);
  if (prof.depth.size() > static_cast<std::size_t>(recon::kMaxProfileKnots)) {
    throw std::invalid_argument("imaging profile: at most 64 knots (the kernel's BpProfileTable)");
  }
  if (sensor_depths.empty()) throw std::invalid_argument("profile_table: needs the sensors' depths");
  for (double z : sensor_depths) {
    if (!std::isfinite(z)) throw std::invalid_argument("profile_table: needs the sensors' depths");
  }
  if (!(c_ref > 0.0) || !(max_range >= 0.0) || !(dr > 0.0) || !(dz > 0.0) || !(dzs > 0.0)) {
    throw std::invalid_argument("profile_table: c_ref, dr, dz, dzs above 0 and max_range 0 or more");
  }
  const double lo = *std::min_element(sensor_depths.begin(), sensor_depths.end());
  const double hi = *std::max_element(sensor_depths.begin(), sensor_depths.end());
  std::vector<double> distinct;
  distinct.reserve(sensor_depths.size());
  for (double z : sensor_depths) distinct.push_back(std::nearbyint(z * 1e6) / 1e6);   // np.round(zs, 6)
  std::sort(distinct.begin(), distinct.end());
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  const bool exact = allow_exact && distinct.size() <= static_cast<std::size_t>(kProfileMaxExactDepths);
  std::vector<double> nodes;
  double step = 1.0;
  if (exact) {
    nodes = distinct;
  } else {
    const auto n = static_cast<std::int64_t>(std::ceil((hi - lo) / dzs)) + 1;
    for (std::int64_t i = 0; i < n; ++i) nodes.push_back(lo + static_cast<double>(i) * dzs);
    step = dzs;
  }
  if (exact && nodes.size() > static_cast<std::size_t>(recon::kMaxProfileKnots)) {
    throw std::invalid_argument("profile_table: too many exact sensor depths");
  }
  for (double& z : nodes) z = std::min(std::max(z, 0.0), prof.bottom);
  z_lo = std::max(0.0, z_lo);
  z_hi = std::min(prof.bottom, z_hi);
  if (!(z_hi >= z_lo)) throw std::invalid_argument("profile_table: the image's depths lie outside the water");
  const auto nz = static_cast<std::int64_t>(std::ceil((z_hi - z_lo) / dz)) + 2;
  const auto nr = static_cast<std::int64_t>(std::ceil(max_range / dr)) + 2;
  if (nr < 1 || nz < 1 || max_turns < 0) {
    throw std::invalid_argument("profile_table: needs nr, nz >= 1 and max_turns >= 0");
  }

  auto out = std::make_unique<ImagingTable>();
  out->id = g_next_imaging_table_id.fetch_add(1, std::memory_order_relaxed);
  const std::size_t n_zs = nodes.size();
  const auto per = static_cast<std::size_t>(nz * nr);
  const std::int64_t total_rows = static_cast<std::int64_t>(n_zs) * nz;
  const auto [min_c_it, max_c_it] = std::minmax_element(prof.speed.begin(), prof.speed.end());
  const bool is_flat = (*max_c_it - *min_c_it) == 0.0;

  const bool use_cache = global_profile_table_cache_enabled();
  RawTableCacheKey cache_key{prof.depth, prof.speed, nodes, prof.has_bottom, exact, step, c_ref,
                             z_lo, dr, dz, nz, nr, max_turns, tol, jump_tol};
  if (!use_cache) {
    const std::lock_guard<std::mutex> lock(g_raw_table_cache_mutex);
    g_raw_table_cache.clear();
  } else if (!is_flat) {
    std::shared_ptr<const RawTablePayload> hit;
    {
      const std::lock_guard<std::mutex> lock(g_raw_table_cache_mutex);
      for (auto it = g_raw_table_cache.begin(); it != g_raw_table_cache.end(); ++it) {
        if (it->first == cache_key) {
          g_raw_table_cache.splice(g_raw_table_cache.begin(), g_raw_table_cache, it);
          hit = g_raw_table_cache.front().second;
          break;
        }
      }
    }
    if (hit) {
      out->excess = hit->excess;
      out->dsin = hit->dsin;
      recon::BpProfileTable& v = out->view;
      v.excess = out->excess.data();
      v.dsin = out->dsin.data();
      v.n_zs = static_cast<std::int32_t>(nodes.size());
      v.nz = static_cast<std::int32_t>(nz);
      v.nr = static_cast<std::int32_t>(nr);
      v.zs0 = nodes.front();
      v.dzs = step;
      v.z0 = z_lo;
      v.dz = dz;
      v.r0 = 0.0;
      v.dr = dr;
      v.c_ref = c_ref;
      v.n_knots = static_cast<std::int32_t>(prof.depth.size());
      std::copy(prof.depth.begin(), prof.depth.end(), v.knot_z);
      std::copy(prof.speed.begin(), prof.speed.end(), v.knot_c);
      v.angle_margin = hit->angle_margin;
      v.zs_exact = exact ? 1 : 0;
      if (exact) std::copy(nodes.begin(), nodes.end(), v.zs_nodes);
      return out;
    }
  }

  double margin = -1.0;
  bool any = false;
  if (is_flat && prof.speed.front() == c_ref) {
    // Flat / isovelocity profile at c_ref: straight rays with zero excess and zero dsin everywhere (< 1 ms at 12.7 km).
    out->excess.assign(n_zs * per, 0.0F);
    out->dsin.assign(n_zs * per, 0.0F);
    margin = 0.0;
    any = true;
  } else if (is_flat) {
    // Flat / isovelocity profile at c0 != c_ref (e.g. anchor_local=false): straight rays, exact slant * (1/c0 - 1/c_ref).
    const double c0 = prof.speed.front();
    const double inv_diff = (c_ref - c0) / (c0 * c_ref);
    out->excess.resize(n_zs * per);
    out->dsin.assign(n_zs * per, 0.0F);
    parallel_for_host(total_rows, [&](std::int64_t row_idx) {
      const auto i = static_cast<std::size_t>(row_idx / nz);
      const std::int64_t iz = row_idx % nz;
      const std::size_t row_base = i * per + static_cast<std::size_t>(iz * nr);
      const double zz = (z_lo + dz * static_cast<double>(iz)) - nodes[i];
      const double zz_sq = zz * zz;
      for (std::int64_t k = 0; k < nr; ++k) {
        const double rr = dr * static_cast<double>(k);
        out->excess[row_base + static_cast<std::size_t>(k)] = static_cast<float>(std::sqrt(rr * rr + zz_sq) * inv_diff);
      }
    });
    margin = 0.0;
    any = true;
  } else {
    const std::vector<double> angle_grid = refracted_angle_grid();
    const FastProfile fp(prof.depth, prof.speed, prof.has_bottom);
    fast_first_arrival_tables(fp, nodes, c_ref, dr, nr, z_lo, dz, nz, max_turns, angle_grid, tol, jump_tol,
                              out->excess, out->dsin, margin, any);
  }

  recon::BpProfileTable& v = out->view;
  v.excess = out->excess.data();
  v.dsin = out->dsin.data();
  v.n_zs = static_cast<std::int32_t>(nodes.size());
  v.nz = static_cast<std::int32_t>(nz);
  v.nr = static_cast<std::int32_t>(nr);
  v.zs0 = nodes.front();
  v.dzs = step;
  v.z0 = z_lo;
  v.dz = dz;
  v.r0 = 0.0;
  v.dr = dr;
  v.c_ref = c_ref;
  v.n_knots = static_cast<std::int32_t>(prof.depth.size());
  std::copy(prof.depth.begin(), prof.depth.end(), v.knot_z);
  std::copy(prof.speed.begin(), prof.speed.end(), v.knot_c);
  v.angle_margin = static_cast<float>((any ? margin : 0.0) + 1e-3);
  v.zs_exact = exact ? 1 : 0;
  if (exact) std::copy(nodes.begin(), nodes.end(), v.zs_nodes);

  if (use_cache && !is_flat) {
    auto payload = std::make_shared<RawTablePayload>();
    payload->excess = out->excess;
    payload->dsin = out->dsin;
    payload->angle_margin = v.angle_margin;
    const std::lock_guard<std::mutex> lock(g_raw_table_cache_mutex);
    g_raw_table_cache.emplace_front(std::move(cache_key), std::move(payload));
    if (g_raw_table_cache.size() > kGlobalRawTableCacheCap) g_raw_table_cache.pop_back();
  }
  return out;
}

void sensor_reference_points(const PingRecord& record, Vec3d& centre, Vec3d& ref, Vec3d& tx) {
  const std::size_t n_rx = record.geometry.rx.size();
  if (n_rx == 0) throw std::invalid_argument("imaging profile: the record has no receive elements");
  centre = Vec3d{};
  for (std::size_t i = 0; i < n_rx; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    centre += lever;
  }
  centre = centre / static_cast<double>(n_rx);
  ref = world_position(record.geometry.rx_pose, centre);
  tx = world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm);
}

ImagingTableSpec finish_table_spec(const PingRecord& record, const Vec3d& centre, const Vec3d& tx, double reach,
                                   double z_min, double z_max, double surface_z) {
  const Pose& rx = record.geometry.rx_pose;
  ImagingTableSpec s;
  s.c_ref = record.environment.sound_speed;
  if (!(s.c_ref > 0.0)) throw std::invalid_argument("imaging profile: the record has no sound speed");
  // recon/profile.py table_for: the echo's longest flight, the receiver's travel during it.
  const double flight = 2.0 * std::hypot(reach, (z_max - z_min) + 100.0) / (0.9 * s.c_ref);
  reach += 0.5 + norm(rx.velocity) * flight;
  // The receive reference point's depth through the flight (its vertical velocity and attitude rates), and the
  // transmitter's: a still platform gives two depths, each a table of its own as recon/profile.py makes them.
  const bool still = rx.velocity.z == 0.0 && rx.rates.x == 0.0 && rx.rates.y == 0.0 && rx.rates.z == 0.0;
  s.allow_exact = still;
  const int n_t = still ? 1 : 9;
  for (int k = 0; k < n_t; ++k) {
    const double t = flight * static_cast<double>(k) / 8.0;
    s.sensor_depths.push_back(world_position(rx, centre, t).z - surface_z);
  }
  s.sensor_depths.push_back(tx.z - surface_z);
  // Rounded outwards to whole steps (ours): the bounds move only when the geometry moves by about half a step, so a
  // steady platform keeps one table; round depths (24.0 m) lie half a step from a bound.
  s.max_range = (std::floor(reach / kProfileDr + 0.5) + 1.0) * kProfileDr;
  s.z_lo = (std::floor((z_min - surface_z) / kProfileDz + 0.5) - 1.0) * kProfileDz;
  s.z_hi = (std::floor((z_max - surface_z) / kProfileDz + 0.5) + 1.0) * kProfileDz;
  return s;
}

bool finite_vec3(const Vec3d& v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool safe_vec3(const Vec3d& v) {
  return finite_vec3(v) && std::abs(v.x) < 1e100 && std::abs(v.y) < 1e100 && std::abs(v.z) < 1e100;
}

}  // namespace

std::vector<double> refracted_angle_grid() {
  static const std::vector<double> grid = [] {
    const double half_pi = 0.5 * 3.141592653589793;   // 0.5 * np.pi
    std::vector<double> g = geomspace(1e-14, 2e-3, 90);
    const std::vector<double> mid = arange(2e-3, 1.4, 5e-4);
    g.insert(g.end(), mid.begin(), mid.end());
    for (double v : geomspace(half_pi - 1.4, 1e-10, 80)) g.push_back(half_pi - v);
    std::sort(g.begin(), g.end());
    g.erase(std::unique(g.begin(), g.end()), g.end());
    return g;
  }();
  return grid;
}

ProfileKnots layered_knots(const std::vector<double>& depth, const std::vector<double>& speed, double water_depth) {
  std::vector<double> d = depth, c = speed;
  bool ok = d.size() == c.size() && !d.empty();
  for (std::size_t i = 0; ok && i < d.size(); ++i) {
    if (!std::isfinite(c[i]) || !(c[i] > 0.0) || (i > 0 && !(d[i] - d[i - 1] > 0.0))) ok = false;
  }
  if (!ok) throw std::invalid_argument("imaging profile: needs depths that increase and as many positive speeds");
  if (d.size() == 1) {
    d = {d[0], d[0] + 1.0};
    c = {c[0], c[0]};
  }
  if (d[0] > 0.0) {
    d.insert(d.begin(), 0.0);
    c.insert(c.begin(), c[0]);
  } else if (d[0] < 0.0) {
    std::vector<double> d2{0.0}, c2{interp(0.0, d, c)};
    for (std::size_t i = 0; i < d.size(); ++i) {
      if (d[i] > 0.0) {
        d2.push_back(d[i]);
        c2.push_back(c[i]);
      }
    }
    d = d2;
    c = c2;
  }
  ProfileKnots k;
  k.has_bottom = !std::isnan(water_depth);
  const double bottom = k.has_bottom ? water_depth : std::max(d.back(), 0.0) + 2.0e4;
  if (!(bottom > 0.0)) throw std::invalid_argument("imaging profile: the water depth must be > 0");
  if (d.back() < bottom) {
    const std::size_t n = d.size();
    const double g = (c[n - 1] - c[n - 2]) / (d[n - 1] - d[n - 2]);
    c.push_back(c[n - 1] + g * (bottom - d[n - 1]));
    d.push_back(bottom);
  } else if (d.back() > bottom) {
    std::vector<double> d2, c2;
    for (std::size_t i = 0; i < d.size(); ++i) {
      if (d[i] < bottom) {
        d2.push_back(d[i]);
        c2.push_back(c[i]);
      }
    }
    c2.push_back(interp(bottom, d, c));
    d2.push_back(bottom);
    d = d2;
    c = c2;
  }
  k.depth = d;
  k.speed = c;
  k.bottom = bottom;
  return k;
}

std::shared_ptr<const ImagingTable> profile_table(const std::vector<double>& depth, const std::vector<double>& speed,
                                                  double water_depth, const std::vector<double>& sensor_depths, double c_ref,
                                                  double max_range, double z_lo, double z_hi, double dr, double dz, double dzs,
                                                  int max_turns, double tol, double jump_tol, bool allow_exact) {
  return build_table(depth, speed, water_depth, sensor_depths, c_ref, max_range, z_lo, z_hi, dr, dz, dzs, max_turns, tol, jump_tol,
                     allow_exact);
}

ImagingTableSpec imaging_table_spec(const PingRecord& record, const std::vector<Vec3d>& points, double surface_z) {
  Vec3d centre{}, ref{}, tx{};
  sensor_reference_points(record, centre, ref, tx);
  double reach = 0.0, z_min = std::numeric_limits<double>::infinity(), z_max = -std::numeric_limits<double>::infinity();
  bool any = false;
  for (const Vec3d& p : points) {
    if (!finite_vec3(p)) continue;
    any = true;
    reach = std::max({reach, std::hypot(p.x - ref.x, p.y - ref.y), std::hypot(p.x - tx.x, p.y - tx.y)});
    z_min = std::min(z_min, p.z);
    z_max = std::max(z_max, p.z);
  }
  if (!any) throw std::invalid_argument("imaging profile: no finite image points");
  return finish_table_spec(record, centre, tx, reach, z_min, z_max, surface_z);
}

ImagingTableSpec imaging_table_spec_for_grid(const PingRecord& record, const Vec3d& origin, const std::vector<Vec3d>& dirs,
                                             const std::vector<double>& fine_ranges, double surface_z) {
  Vec3d centre{}, ref{}, tx{};
  sensor_reference_points(record, centre, ref, tx);
  double r_min = std::numeric_limits<double>::infinity(), r_max = -std::numeric_limits<double>::infinity();
  bool any_r = false;
  for (double r : fine_ranges) {
    if (std::isfinite(r)) {
      any_r = true;
      r_min = std::min(r_min, r);
      r_max = std::max(r_max, r);
    }
  }
  if (!any_r || dirs.empty()) throw std::invalid_argument("imaging profile: no finite image points");

  double reach = 0.0, z_min = std::numeric_limits<double>::infinity(), z_max = -std::numeric_limits<double>::infinity();
  bool any = false;
  const auto accumulate_point = [&](const Vec3d& p) {
    if (!finite_vec3(p)) return;
    any = true;
    reach = std::max({reach, std::hypot(p.x - ref.x, p.y - ref.y), std::hypot(p.x - tx.x, p.y - tx.y)});
    z_min = std::min(z_min, p.z);
    z_max = std::max(z_max, p.z);
  };

  for (const Vec3d& dir : dirs) {
    if (!finite_vec3(origin) || !finite_vec3(dir)) continue;
    const Vec3d p0 = origin + dir * r_min;
    const Vec3d p1 = origin + dir * r_max;
    if (safe_vec3(p0) && safe_vec3(p1)) {
      // Along each ray origin + dir * r, horizontal distance to ref or tx is convex in r (attaining its maximum on
      // [r_min, r_max] at r_min or r_max) and z is affine in r (attaining both extrema at r_min or r_max).
      accumulate_point(p0);
      if (r_max != r_min) accumulate_point(p1);
    } else {
      for (double r : fine_ranges) accumulate_point(origin + dir * r);
    }
  }
  if (!any) throw std::invalid_argument("imaging profile: no finite image points");
  return finish_table_spec(record, centre, tx, reach, z_min, z_max, surface_z);
}

ImagingTableSpec imaging_table_spec_for_grid(const PingRecord& record, const MapGeometry& g,
                                             const std::vector<double>& fine_ranges, double surface_z) {
  return imaging_table_spec_for_grid(record, g.origin, g.dirs, fine_ranges, surface_z);
}

ImagingProfile::ImagingProfile(const EnvironmentSection& section, double water_depth, double surface_z)
    : section_(section), water_depth_(water_depth), surface_z_(surface_z), anchor_local_(false), anchor_decay_m_(0) {
  if (section.empty() || !std::isfinite(surface_z)) throw std::invalid_argument("imaging: invalid section or surface");
  if (!section.bathymetry.empty()) water_depth_ = *std::max_element(section.bathymetry.begin(), section.bathymetry.end());
  if (!(water_depth_ > 0 && std::isfinite(water_depth_))) throw std::invalid_argument("imaging: section needs a bed");
  // Validate dimensions before slicing the flattened speed field.
  EnvironmentOptions options;
  options.section = section;
  (void)EnvironmentSectionState(options);
}

ImagingProfile::ImagingProfile(std::vector<double> depth, std::vector<double> speed, double water_depth, double surface_z,
                               bool anchor_local, double anchor_decay_m)
    : depth_(std::move(depth)), speed_(std::move(speed)), water_depth_(water_depth), surface_z_(surface_z),
      anchor_local_(anchor_local), anchor_decay_m_(anchor_decay_m) {
  (void)layered_knots(depth_, speed_, water_depth_);   // refuse a bad profile now, not at the first ping
  if (!std::isfinite(surface_z_)) throw std::invalid_argument("imaging profile: surface_z must be finite");
  if (!(std::isfinite(anchor_decay_m_) && anchor_decay_m_ >= 0.0)) {
    throw std::invalid_argument("imaging profile: anchor_decay_m must be finite and >= 0");
  }
}

std::int64_t ImagingProfile::fallback_count(const ImagingTable& table, const PingRecord& record, const std::vector<Vec3d>& points) {
  const recon::BpProfileTable& p = table.view;
  if (table.fallback.empty()) return 0;
  const std::size_t n_rx = record.geometry.rx.size();
  Vec3d centre{};
  for (std::size_t i = 0; i < n_rx; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    centre += lever;
  }
  if (n_rx > 0) centre = centre / static_cast<double>(n_rx);
  const Vec3d sensors[2] = {world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm),
                            world_position(record.geometry.rx_pose, centre)};
  // The kernel's lookup (backproject_kernel.hpp profile_time): out of the tables, or a corner held straight.
  const auto straight = [&](const Vec3d& s, const Vec3d& x) {
    const double range = std::hypot(x.x - s.x, x.y - s.y);
    const double ur = (range - p.r0) / p.dr, uz = (x.z - p.z0) / p.dz;
    double us = std::numeric_limits<double>::quiet_NaN();
    if (p.zs_exact != 0) {
      for (int i = 0; i < p.n_zs; ++i) {
        if (std::abs(s.z - p.zs_nodes[i]) <= 1e-4) {
          us = static_cast<double>(i);
          break;
        }
      }
    } else {
      us = p.n_zs > 1 ? (s.z - p.zs0) / p.dzs : (std::abs(s.z - p.zs0) <= 1e-4 ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    }
    if (!(ur >= 0.0 && ur <= p.nr - 1.0) || !(uz >= 0.0 && uz <= p.nz - 1.0) || !(us >= 0.0 && us <= p.n_zs - 1.0)) return true;
    auto ir = static_cast<std::int64_t>(ur), iz = static_cast<std::int64_t>(uz), is = static_cast<std::int64_t>(us);
    if (ir > p.nr - 2) ir = p.nr > 1 ? p.nr - 2 : 0;
    if (iz > p.nz - 2) iz = p.nz > 1 ? p.nz - 2 : 0;
    if (p.zs_exact == 0 && is > p.n_zs - 2) is = p.n_zs > 1 ? p.n_zs - 2 : 0;
    const int cs_n = (p.n_zs > 1 && p.zs_exact == 0) ? 2 : 1, cz_n = p.nz > 1 ? 2 : 1, cr_n = p.nr > 1 ? 2 : 1;
    for (int cs = 0; cs < cs_n; ++cs) {
      for (int cz = 0; cz < cz_n; ++cz) {
        for (int cr = 0; cr < cr_n; ++cr) {
          const std::int64_t k = ((is + cs) * p.nz + iz + cz) * static_cast<std::int64_t>(p.nr) + ir + cr;
          std::int64_t a, b;
          double w;
          const int count = recon::profile_azimuth_blocks(p, x.x - s.x, x.y - s.y, a, b, w);
          if (table.fallback[k + a] || (count == 2 && w > 0 && table.fallback[k + b])) return true;
        }
      }
    }
    return false;
  };
  std::int64_t n = 0;
  for (const Vec3d& x : points) {
    if (!finite_vec3(x)) continue;
    if (straight(sensors[0], x) || straight(sensors[1], x)) ++n;
  }
  return n;
}

std::int64_t ImagingProfile::fallback_count_for_grid(const ImagingTable& table, const PingRecord& record, const Vec3d& origin,
                                                     const std::vector<Vec3d>& dirs, const std::vector<double>& fine_ranges) {
  const recon::BpProfileTable& p = table.view;
  if (table.fallback.empty() || dirs.empty() || fine_ranges.empty()) return 0;
  if (p.n_az > 1) {
    if (!table.any_fallback) return 0;
    std::vector<Vec3d> line(fine_ranges.size());
    std::int64_t n = 0;
    for (const auto& dir : dirs) {
      for (std::size_t i = 0; i < line.size(); ++i) line[i] = origin + dir * fine_ranges[i];
      n += fallback_count(table, record, line);
    }
    return n;
  }
  const std::size_t n_rx = record.geometry.rx.size();
  Vec3d centre{};
  for (std::size_t i = 0; i < n_rx; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    centre += lever;
  }
  if (n_rx > 0) centre = centre / static_cast<double>(n_rx);
  const Vec3d sensors[2] = {world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm),
                            world_position(record.geometry.rx_pose, centre)};

  std::int64_t is_arr[2]{0, 0};
  bool sensor_out[2]{false, false};
  for (int m = 0; m < 2; ++m) {
    const Vec3d& s = sensors[m];
    double us = std::numeric_limits<double>::quiet_NaN();
    if (p.zs_exact != 0) {
      for (int i = 0; i < p.n_zs; ++i) {
        if (std::abs(s.z - p.zs_nodes[i]) <= 1e-4) {
          us = static_cast<double>(i);
          break;
        }
      }
    } else {
      us = p.n_zs > 1 ? (s.z - p.zs0) / p.dzs : (std::abs(s.z - p.zs0) <= 1e-4 ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    }
    if (!(us >= 0.0 && us <= p.n_zs - 1.0)) {
      sensor_out[m] = true;
    } else {
      auto is = static_cast<std::int64_t>(us);
      if (p.zs_exact == 0 && is > p.n_zs - 2) is = p.n_zs > 1 ? p.n_zs - 2 : 0;
      is_arr[m] = is;
    }
  }

  const int cs_n = (p.n_zs > 1 && p.zs_exact == 0) ? 2 : 1, cz_n = p.nz > 1 ? 2 : 1, cr_n = p.nr > 1 ? 2 : 1;
  const std::int64_t nr_max_cell = p.nr > 1 ? p.nr - 2 : 0;
  const std::int64_t nz_max_cell = p.nz > 1 ? p.nz - 2 : 0;

  const auto straight_sensor = [&](int m, const Vec3d& x) {
    if (sensor_out[m]) return true;
    const Vec3d& s = sensors[m];
    const double range = std::hypot(x.x - s.x, x.y - s.y);
    const double ur = (range - p.r0) / p.dr, uz = (x.z - p.z0) / p.dz;
    if (!(ur >= 0.0 && ur <= p.nr - 1.0) || !(uz >= 0.0 && uz <= p.nz - 1.0)) return true;
    if (!table.any_fallback) return false;
    auto ir = static_cast<std::int64_t>(ur), iz = static_cast<std::int64_t>(uz);
    if (ir > nr_max_cell) ir = nr_max_cell;
    if (iz > nz_max_cell) iz = nz_max_cell;
    const std::int64_t is = is_arr[m];
    for (int cs = 0; cs < cs_n; ++cs) {
      for (int cz = 0; cz < cz_n; ++cz) {
        for (int cr = 0; cr < cr_n; ++cr) {
          const std::int64_t k = ((is + cs) * p.nz + iz + cz) * static_cast<std::int64_t>(p.nr) + ir + cr;
          if (table.fallback[static_cast<std::size_t>(k)] != 0) return true;
        }
      }
    }
    return false;
  };

  const std::size_t n_r = fine_ranges.size();
  const std::size_t n_b = dirs.size();
  bool ranges_clean = true;
  for (std::size_t i = 0; i < n_r; ++i) {
    if (!std::isfinite(fine_ranges[i]) || (i > 0 && !(fine_ranges[i] >= fine_ranges[i - 1]))) {
      ranges_clean = false;
      break;
    }
  }
  const bool have_summary = !table.cell_block_summary.empty() && table.summary_is_count > 0 &&
                            table.summary_nz_cells > 0 && table.summary_n_rb > 0;

  // Certified outer-interval test over r in [r0, r1] (r0 <= r1) along `dir`:
  // returns 0 if EVERY point has straight==false, +1 if EVERY point has straight==true, -1 if mixed/boundary.
  const auto classify_span = [&](const Vec3d& dir, double r0, double r1) -> int {
    if (!safe_vec3(origin) || !safe_vec3(dir)) return -1;
    const Vec3d p0 = origin + dir * r0;
    const Vec3d p1 = origin + dir * r1;
    if (!safe_vec3(p0) || !safe_vec3(p1)) return -1;
    if (sensor_out[0] || sensor_out[1]) return 1;

    const double max_abs_r = std::max(std::abs(r0), std::abs(r1));
    const double tol_z = 1e-11 * (1.0 + std::abs(origin.z) + std::abs(dir.z) * max_abs_r);
    const double z_lo_b = std::min(p0.z, p1.z) - tol_z;
    const double z_hi_b = std::max(p0.z, p1.z) + tol_z;
    double uz_lo = (z_lo_b - p.z0) / p.dz;
    double uz_hi = (z_hi_b - p.z0) / p.dz;
    uz_lo -= 1e-11 * (1.0 + std::abs(uz_lo));
    uz_hi += 1e-11 * (1.0 + std::abs(uz_hi));
    if (uz_hi < 0.0 || uz_lo > p.nz - 1.0) return 1;

    int sensor_state[2]{-1, -1};
    for (int m = 0; m < 2; ++m) {
      const Vec3d& s = sensors[m];
      if (!safe_vec3(s)) return -1;
      const double d0 = std::hypot(p0.x - s.x, p0.y - s.y);
      const double d1 = std::hypot(p1.x - s.x, p1.y - s.y);
      const double scale = 1.0 + std::abs(origin.x) + std::abs(s.x) + std::abs(origin.y) + std::abs(s.y) +
                           (std::abs(dir.x) + std::abs(dir.y)) * max_abs_r;
      const double tol_r = 1e-11 * scale;
      const double rng_hi = std::max(d0, d1) + tol_r;
      const double ax = origin.x - s.x, ay = origin.y - s.y;
      const double B = ax * dir.x + ay * dir.y;
      const double C = dir.x * dir.x + dir.y * dir.y;
      double rng_lo = 0.0;
      if (C == 0.0 || B + C * r0 > 1e-9 * scale || B + C * r1 < -1e-9 * scale) {
        rng_lo = std::min(d0, d1) - tol_r;
      } else {
        rng_lo = std::sqrt(std::max(0.0, ax * ax + ay * ay - (B * B) / C)) - tol_r;
      }
      double ur_lo = (rng_lo - p.r0) / p.dr;
      double ur_hi = (rng_hi - p.r0) / p.dr;
      ur_lo -= 1e-11 * (1.0 + std::abs(ur_lo));
      ur_hi += 1e-11 * (1.0 + std::abs(ur_hi));
      if (ur_hi < 0.0 || ur_lo > p.nr - 1.0) return 1;

      if (ur_lo >= 0.0 && ur_hi <= p.nr - 1.0 && uz_lo >= 0.0 && uz_hi <= p.nz - 1.0) {
        if (!table.any_fallback) {
          sensor_state[m] = 0;
        } else if (have_summary) {
          const std::int64_t ir_lo = std::min<std::int64_t>(static_cast<std::int64_t>(ur_lo), nr_max_cell);
          const std::int64_t ir_hi = std::min<std::int64_t>(static_cast<std::int64_t>(ur_hi), nr_max_cell);
          const std::int64_t iz_lo = std::min<std::int64_t>(static_cast<std::int64_t>(uz_lo), nz_max_cell);
          const std::int64_t iz_hi = std::min<std::int64_t>(static_cast<std::int64_t>(uz_hi), nz_max_cell);
          const std::int64_t rb_lo = ir_lo / 64, rb_hi = ir_hi / 64;
          std::uint8_t mask = 0;
          for (std::int64_t iz = iz_lo; iz <= iz_hi && mask != 3U; ++iz) {
            const auto* row = table.cell_block_summary.data() +
                              static_cast<std::size_t>((is_arr[m] * table.summary_nz_cells + iz) * table.summary_n_rb);
            for (std::int64_t rb = rb_lo; rb <= rb_hi; ++rb) {
              mask |= row[rb];
              if (mask == 3U) break;
            }
          }
          if ((mask & 2U) == 0U) {
            sensor_state[m] = 0;
          } else if ((mask & 1U) == 0U) {
            return 1;
          }
        }
      }
    }
    return (sensor_state[0] == 0 && sensor_state[1] == 0) ? 0 : -1;
  };

  const auto count_bearing = [&](std::size_t b) -> std::int64_t {
    const Vec3d& dir = dirs[b];
    if (ranges_clean) {
      const int whole = classify_span(dir, fine_ranges.front(), fine_ranges.back());
      if (whole == 0) return 0;
      if (whole == 1) return static_cast<std::int64_t>(n_r);
      std::int64_t cnt = 0;
      for (std::size_t s0 = 0; s0 < n_r; s0 += 64) {
        const std::size_t s1 = std::min(s0 + 64, n_r) - 1;
        const int blk = classify_span(dir, fine_ranges[s0], fine_ranges[s1]);
        if (blk == 0) continue;
        if (blk == 1) {
          cnt += static_cast<std::int64_t>(s1 - s0 + 1);
          continue;
        }
        for (std::size_t s = s0; s <= s1; ++s) {
          const Vec3d x = origin + dir * fine_ranges[s];
          if (!finite_vec3(x)) continue;
          if (straight_sensor(0, x) || straight_sensor(1, x)) ++cnt;
        }
      }
      return cnt;
    }
    std::int64_t cnt = 0;
    for (std::size_t s = 0; s < n_r; ++s) {
      const Vec3d x = origin + dir * fine_ranges[s];
      if (!finite_vec3(x)) continue;
      if (straight_sensor(0, x) || straight_sensor(1, x)) ++cnt;
    }
    return cnt;
  };

  // First try single-thread whole-bearing sweep when bearings resolve without chunking; parallelize if mixed.
  std::vector<std::int64_t> per_b(n_b, -1);
  if (ranges_clean) {
    bool all_whole = true;
    std::int64_t total = 0;
    for (std::size_t b = 0; b < n_b; ++b) {
      const int whole = classify_span(dirs[b], fine_ranges.front(), fine_ranges.back());
      if (whole == 0) {
        per_b[b] = 0;
      } else if (whole == 1) {
        per_b[b] = static_cast<std::int64_t>(n_r);
        total += static_cast<std::int64_t>(n_r);
      } else {
        all_whole = false;
      }
    }
    if (all_whole) return total;
  }

  parallel_for_host(static_cast<std::int64_t>(n_b), [&](std::int64_t b_idx) {
    const auto b = static_cast<std::size_t>(b_idx);
    if (per_b[b] < 0) per_b[b] = count_bearing(b);
  });
  std::int64_t total = 0;
  for (std::int64_t v : per_b) total += v;
  return total;
}

std::int64_t ImagingProfile::fallback_count_for_grid(const ImagingTable& table, const PingRecord& record, const MapGeometry& g,
                                                     const std::vector<double>& fine_ranges) {
  return fallback_count_for_grid(table, record, g.origin, g.dirs, fine_ranges);
}

namespace {

struct FinalTableCacheKey {
  ImagingTableSpec spec;
  double water_depth = 0.0;
  double surface_z = 0.0;

  bool operator==(const FinalTableCacheKey& o) const {
    const bool wd_eq = (std::isnan(water_depth) && std::isnan(o.water_depth)) || water_depth == o.water_depth;
    return wd_eq && surface_z == o.surface_z && spec == o.spec;
  }
};

std::mutex g_final_table_cache_mutex;
constexpr std::size_t kGlobalFinalTableCacheCap = 32;
std::list<std::pair<FinalTableCacheKey, std::shared_ptr<const ImagingTable>>> g_final_table_cache;

}  // namespace

// D-420 (ours). Reuse the ordinary grid sizing and exact sensor nodes. The
// section is immutable for the lifetime of its profile; never share a table
// via the depth-only cache. Keep the two floats and mask below 144 MiB.
static std::unique_ptr<ImagingTable> section_table(const EnvironmentSection& section, double bed,
                                                  const ImagingTableSpec& spec) {
  constexpr double tau = 6.283185307179586;
  const auto sectors = section.n_bearings();
  const double rows = static_cast<double>(sectors) * (std::ceil((spec.z_hi - spec.z_lo) / kProfileDz) + 3) *
                      static_cast<double>(std::max<std::size_t>(spec.sensor_depths.size(), 2));
  const double dr = std::max({kProfileDr, spec.max_range / 4096., spec.max_range * rows / 15000000.});
  const double c = spec.c_ref;
  auto t = build_table({0., bed}, {c, c}, bed, spec.sensor_depths, c, spec.max_range, 0.,
                       0., dr, kProfileDz, kProfileDzs, 2, 1e-11, kProfileJumpTol, spec.allow_exact);
  auto& v = t->view;
  // Keep the whole projected fan, including points beyond the physical
  // boundaries. A tilted beam may still carry a real in-water echo there.
  v.z0 = spec.z_lo;
  v.nz = static_cast<std::int32_t>(std::ceil((spec.z_hi - spec.z_lo) / v.dz)) + 2;
  v.n_az = static_cast<std::int32_t>(sectors);
  v.az_periodic = sectors > 1;
  v.az0 = sectors > 1 ? section.azimuth.front() : 0.;
  v.daz = tau / static_cast<double>(sectors);
  const auto size = recon::profile_table_values(v);
  if (size > 16777216) throw std::length_error("section imaging table exceeds 16M nodes");
  t->excess.assign(size, 0);
  t->dsin.assign(size, 0);
  t->fallback.assign(size, 1);
  v.excess = t->excess.data();
  v.dsin = t->dsin.data();
  std::vector<double> ranges;
  for (int i = 1; i < v.nr; ++i) ranges.push_back(i * dr);
  double margin = 0;
  const auto block = size / sectors;
  RaySection2D previous;
  for (int a = 0; a < v.n_az; ++a) {
    const auto sec = slice_environment_section(section, v.az0 + a * v.daz, bed);
    if (a && sec.speed == previous.speed && sec.bathymetry == previous.bathymetry) {
      auto repeat = [&](auto& data) {
        std::copy_n(data.begin() + (a - 1) * block, block, data.begin() + a * block);
      };
      repeat(t->excess);
      repeat(t->dsin);
      repeat(t->fallback);
      continue;
    }
    previous = sec;
    for (int s = 0; s < v.n_zs; ++s) {
      const double zs = v.zs_exact ? v.zs_nodes[s] : v.zs0 + s * v.dzs;
      std::vector<RayArrival> arrivals;
      // Resolve near-horizontal rays finely while retaining steep paths at short range.
      std::vector<double> launches;
      for (int j = -256; j <= 256; ++j) {
        const double u = j / 256.;
        launches.push_back(1.56 * u * (0.06 + 0.94 * u * u));
      }
      if (v.z0 > bed || spec.z_hi < 0.) continue;
      SectionRayFan fan(sec, zs, ranges, launches, 0);
      for (int z = 0; z < v.nz; ++z) {
        const double depth = v.z0 + z * v.dz;
        if (depth < 0. || depth > bed) continue;
        const double dz = depth - zs;
        const std::size_t base = ((std::size_t(a) * v.n_zs + s) * v.nz + z) * v.nr;
        for (int i = 1; i < v.nr; ++i) {
          if (sec.has_bottom && depth > sec.bottom_at(i * dr)) continue;
          arrivals.clear();
          fan.arrivals(i - 1, depth, arrivals);
          const RayArrival* first = nullptr;
          for (const auto& ray : arrivals)
            if (!ray.n_surface && !ray.n_bottom && ray.time > 0 && (!first || ray.time < first->time)) first = &ray;
          if (!first) continue;
          t->fallback[base + i] = 0;
          const double length = std::hypot(i * dr, dz);
          t->excess[base + i] = static_cast<float>(first->time - length / c);
          t->dsin[base + i] = static_cast<float>(std::sin(first->launch) - dz / length);
          margin = std::max(margin, std::abs(first->launch - std::atan2(dz, i * dr)));
        }
      }
    }
  }
  t->any_fallback = std::find(t->fallback.begin(), t->fallback.end(), 1) != t->fallback.end();
  v.angle_margin = static_cast<float>(margin + 1e-3);
  return t;
}

std::shared_ptr<const ImagingTable> ImagingProfile::table_from_spec(ImagingTableSpec spec, const PingRecord& record) {
  // Anchored at the array (the supplied rung's anchor_local, environment.cpp): the speed at the receive reference
  // point's depth made the record's, the difference carried to other depths with exp(-dz^2 / 2 L^2) (L 0: uniform).
  if (anchor_local_) {
    const double own = spec.sensor_depths.front();
    const double sound = record.environment.sound_speed;
    spec.knot_depth = anchored_knots(depth_, own, anchor_decay_m_);
    const double lz = anchor_decay_m_;
    const auto [min_in, max_in] = std::minmax_element(speed_.begin(), speed_.end());
    if (lz == 0.0 && (*max_in - *min_in) == 0.0) {
      spec.knot_speed.assign(spec.knot_depth.size(), sound);
    } else {
      const double dc = sound - interp(own, depth_, speed_);
      for (double z : spec.knot_depth) {
        const double dz = z - own;
        const double rho = lz > 0.0 ? std::exp(-0.5 * (dz * dz) / (lz * lz)) : 1.0;
        spec.knot_speed.push_back((z == own && own >= depth_.front() && own <= depth_.back()) ? sound : interp(z, depth_, speed_) + rho * dc);
      }
    }
  } else {
    spec.knot_depth = depth_;
    spec.knot_speed = speed_;
  }
  for (auto it = cache_.begin(); it != cache_.end(); ++it) {
    if (it->first == spec) {
      cache_.splice(cache_.begin(), cache_, it);
      return cache_.front().second;
    }
  }

  if (!section_.empty()) {
    auto t = section_table(section_, water_depth_, spec);
    auto& v = t->view;
    v.z0 += surface_z_;
    v.zs0 += surface_z_;
    for (int i = 0; i < v.n_knots; ++i) v.knot_z[i] += surface_z_;
    if (v.zs_exact) for (int i = 0; i < v.n_zs; ++i) v.zs_nodes[i] += surface_z_;
    ++builds_;
    cache_.emplace_front(spec, std::move(t));
    if (cache_.size() > kCacheSize) cache_.pop_back();
    return cache_.front().second;
  }
  const bool use_global_cache = global_profile_table_cache_enabled();
  const FinalTableCacheKey final_key{spec, water_depth_, surface_z_};
  if (!use_global_cache) {
    const std::lock_guard<std::mutex> lock(g_final_table_cache_mutex);
    g_final_table_cache.clear();
  } else {
    std::shared_ptr<const ImagingTable> global_hit;
    {
      const std::lock_guard<std::mutex> lock(g_final_table_cache_mutex);
      for (auto it = g_final_table_cache.begin(); it != g_final_table_cache.end(); ++it) {
        if (it->first == final_key) {
          g_final_table_cache.splice(g_final_table_cache.begin(), g_final_table_cache, it);
          global_hit = g_final_table_cache.front().second;
          break;
        }
      }
    }
    if (global_hit) {
      ++builds_;
      cache_.emplace_front(spec, std::move(global_hit));
      if (cache_.size() > kCacheSize) cache_.pop_back();
      return cache_.front().second;
    }
  }

  std::unique_ptr<ImagingTable> t = build_table(spec.knot_depth, spec.knot_speed, water_depth_, spec.sensor_depths, spec.c_ref, spec.max_range, spec.z_lo,
                                                spec.z_hi, kProfileDr, kProfileDz, kProfileDzs, 2, 1e-11, kProfileJumpTol,
                                                spec.allow_exact);
  // No boundary-free path: the straight line at the record's speed (excess 0, dsin 0), marked.
  recon::BpProfileTable& v = t->view;
  const std::int64_t total_rows = static_cast<std::int64_t>(v.n_zs) * v.nz;
  const auto nr = static_cast<std::int64_t>(v.nr);
  t->fallback.assign(t->excess.size(), 0);
  const auto [min_k, max_k] = std::minmax_element(spec.knot_speed.begin(), spec.knot_speed.end());
  if ((*max_k - *min_k) != 0.0) {
    std::vector<std::uint8_t> row_has_fb(static_cast<std::size_t>(total_rows), 0);
    parallel_for_host(total_rows, [&](std::int64_t row_idx) {
      const std::size_t base = static_cast<std::size_t>(row_idx * nr);
      std::uint8_t any_fb = 0;
      for (std::int64_t k = 0; k < nr; ++k) {
        const std::size_t q = base + static_cast<std::size_t>(k);
        if (std::isnan(t->excess[q]) || std::isnan(t->dsin[q])) {
          t->fallback[q] = 1;
          t->excess[q] = 0.0F;
          t->dsin[q] = 0.0F;
          any_fb = 1;
        }
      }
      row_has_fb[static_cast<std::size_t>(row_idx)] = any_fb;
    });
    for (std::uint8_t f : row_has_fb) {
      if (f != 0) {
        t->any_fallback = true;
        break;
      }
    }
  }
  // sonar-gb8x: on a rolled array, cone pixels at long range can dip below water_depth or above z = 0 even though the
  // target is inside the water. build_table clamps [z_lo, z_hi] to [0, prof.bottom], which made backproject_kernel.hpp
  // return NaN -> 0.0F for every out-of-water cone pixel (wiping out broadside and creating +2900 dB SO-CFAR spikes at
  // the seabed-crossing bearing). Pad the table in z with one-speed fallback rows (excess = 0, dsin = 0, fallback = 1)
  // to cover [spec.z_lo, spec.z_hi] so those pixels keep the one-speed delay as documented (no extra ray tracing).
  {
    const double z_top_cur = v.z0;
    const double z_bot_cur = v.z0 + static_cast<double>(v.nz - 1) * v.dz;
    const std::int64_t pad_lo = spec.z_lo < z_top_cur ? static_cast<std::int64_t>(std::ceil((z_top_cur - spec.z_lo) / v.dz)) : 0;
    const std::int64_t pad_hi = spec.z_hi > z_bot_cur ? static_cast<std::int64_t>(std::ceil((spec.z_hi - z_bot_cur) / v.dz)) : 0;
    if (pad_lo > 0 || pad_hi > 0) {
      const std::int64_t old_nz = v.nz;
      const std::int64_t new_nz = old_nz + pad_lo + pad_hi;
      const std::int64_t n_zs = v.n_zs;
      const auto new_total = static_cast<std::size_t>(n_zs * new_nz * nr);
      std::vector<float> new_excess(new_total, 0.0F);
      std::vector<float> new_dsin(new_total, 0.0F);
      std::vector<std::uint8_t> new_fb(new_total, 1);
      for (std::int64_t is = 0; is < n_zs; ++is) {
        const std::size_t src_off = static_cast<std::size_t>(is * old_nz * nr);
        const std::size_t dst_off = static_cast<std::size_t>((is * new_nz + pad_lo) * nr);
        const std::size_t count = static_cast<std::size_t>(old_nz * nr);
        std::copy_n(t->excess.data() + src_off, count, new_excess.data() + dst_off);
        std::copy_n(t->dsin.data() + src_off, count, new_dsin.data() + dst_off);
        std::copy_n(t->fallback.data() + src_off, count, new_fb.data() + dst_off);
      }
      t->excess = std::move(new_excess);
      t->dsin = std::move(new_dsin);
      t->fallback = std::move(new_fb);
      v.z0 -= static_cast<double>(pad_lo) * v.dz;
      v.nz = static_cast<std::int32_t>(new_nz);
      v.excess = t->excess.data();
      v.dsin = t->dsin.data();
      t->any_fallback = true;
    }
  }
  if (t->any_fallback) {
    const int cs_n = (v.n_zs > 1 && v.zs_exact == 0) ? 2 : 1, cz_n = v.nz > 1 ? 2 : 1, cr_n = v.nr > 1 ? 2 : 1;
    const std::int64_t is_count = (v.zs_exact == 0 && v.n_zs > 1) ? (v.n_zs - 1) : std::max<std::int64_t>(v.n_zs, 1);
    const std::int64_t nz_cells = v.nz > 1 ? (v.nz - 1) : 1;
    const std::int64_t nr_cells = v.nr > 1 ? (v.nr - 1) : 1;
    const std::int64_t n_rb = (nr_cells + 63) / 64;
    t->summary_is_count = is_count;
    t->summary_nz_cells = nz_cells;
    t->summary_n_rb = n_rb;
    t->cell_block_summary.assign(static_cast<std::size_t>(is_count * nz_cells * n_rb), 0);
    parallel_for_host(is_count * nz_cells, [&](std::int64_t cell_row) {
      const std::int64_t is = cell_row / nz_cells;
      const std::int64_t iz = cell_row % nz_cells;
      auto* dst = t->cell_block_summary.data() + static_cast<std::size_t>(cell_row * n_rb);
      for (std::int64_t rb = 0; rb < n_rb; ++rb) {
        const std::int64_t ir0 = rb * 64;
        const std::int64_t ir1 = std::min(ir0 + 64, nr_cells);
        std::uint8_t mask = 0;
        for (std::int64_t ir = ir0; ir < ir1; ++ir) {
          bool bad = false;
          for (int cs = 0; cs < cs_n && !bad; ++cs) {
            for (int cz = 0; cz < cz_n && !bad; ++cz) {
              const auto* fb_row = t->fallback.data() + static_cast<std::size_t>(((is + cs) * v.nz + iz + cz) * nr + ir);
              for (int cr = 0; cr < cr_n; ++cr) {
                if (fb_row[cr] != 0) {
                  bad = true;
                  break;
                }
              }
            }
          }
          mask |= bad ? 2U : 1U;
        }
        dst[rb] = mask;
      }
    });
  }

  // Back into the record's frame: depth below the surface plus surface_z.
  v.z0 += surface_z_;
  v.zs0 += surface_z_;
  for (int i = 0; i < v.n_knots; ++i) v.knot_z[i] += surface_z_;
  if (v.zs_exact != 0) {
    for (int i = 0; i < v.n_zs; ++i) v.zs_nodes[i] += surface_z_;
  }
  ++builds_;
  std::shared_ptr<const ImagingTable> shared_tbl(std::move(t));
  if (use_global_cache) {
    const std::lock_guard<std::mutex> lock(g_final_table_cache_mutex);
    g_final_table_cache.emplace_front(final_key, shared_tbl);
    if (g_final_table_cache.size() > kGlobalFinalTableCacheCap) g_final_table_cache.pop_back();
  }
  cache_.emplace_front(spec, std::move(shared_tbl));
  if (cache_.size() > kCacheSize) cache_.pop_back();
  return cache_.front().second;
}

std::shared_ptr<const ImagingTable> ImagingProfile::table(const PingRecord& record, const std::vector<Vec3d>& points) {
  return table_from_spec(imaging_table_spec(record, points, surface_z_), record);
}

std::shared_ptr<const ImagingTable> ImagingProfile::table_for_grid(const PingRecord& record, const Vec3d& origin,
                                                                   const std::vector<Vec3d>& dirs,
                                                                   const std::vector<double>& fine_ranges) {
  return table_from_spec(imaging_table_spec_for_grid(record, origin, dirs, fine_ranges, surface_z_), record);
}

std::shared_ptr<const ImagingTable> ImagingProfile::table_for_grid(const PingRecord& record, const MapGeometry& g,
                                                                   const std::vector<double>& fine_ranges) {
  return table_from_spec(imaging_table_spec_for_grid(record, g.origin, g.dirs, fine_ranges, surface_z_), record);
}

double ImagingProfile::sample_range(const PingRecord& row_rec, double r_map, double bearing) const {
  if (!std::isfinite(r_map) || !std::isfinite(bearing) || cache_.empty()) return r_map;
  const double c = row_rec.environment.sound_speed;
  if (!(std::isfinite(c) && c > 0.0)) return r_map;
  Vec3d centre{}, ref{}, tx{};
  sensor_reference_points(row_rec, centre, ref, tx);
  const MapGeometry g = map_geometry(row_rec, {bearing}, false);
  if (g.dirs.empty()) return r_map;
  const Vec3d x = g.origin + g.dirs[0] * r_map;
  if (!finite_vec3(x)) return r_map;
  const auto covers_sensor = [](const recon::BpProfileTable& p, double sz) {
    if (p.zs_exact != 0) {
      for (int i = 0; i < p.n_zs; ++i) {
        if (std::abs(sz - p.zs_nodes[i]) <= 1e-4) return true;
      }
      return false;
    }
    if (p.n_zs > 1) {
      const double us = (sz - p.zs0) / p.dzs;
      return us >= 0.0 && us <= static_cast<double>(p.n_zs - 1);
    }
    return std::abs(sz - p.zs0) <= 1e-4;
  };
  const recon::BpProfileTable* best = nullptr;
  for (const auto& entry : cache_) {
    const recon::BpProfileTable& p = entry.second->view;
    if (std::abs(p.c_ref - c) <= 1e-9 && covers_sensor(p, tx.z) && covers_sensor(p, ref.z)) {
      best = &p;
      break;
    }
  }
  if (best == nullptr) best = &cache_.front().second->view;
  double dsin0 = 0.0, dsin1 = 0.0;
  const double t0 = recon::profile_time(*best, tx, x, dsin0);
  const double t1 = recon::profile_time(*best, ref, x, dsin1);
  const double e0 = std::isfinite(t0) ? (t0 - norm(x - tx) / best->c_ref) : 0.0;
  const double e1 = std::isfinite(t1) ? (t1 - norm(x - ref) / best->c_ref) : 0.0;
  const double r_sample = r_map + 0.5 * c * (e0 + e1);
  return r_sample > 0.0 ? r_sample : r_map;
}

}  // namespace sonar::live
