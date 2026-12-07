// The `refracted` tier's closed forms and eigenray solver: python/gpusonar/sim/refraction.py,
// ported one to one (sonar-xp9i phase 2). Every expression keeps the NumPy operation order
// (compiled with -ffp-contract=off, as penetration.cpp is) so that the engines agree to rounding.
#include "sonar/sim/refraction.hpp"

#include "sonar/core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace sonar::sim::refraction {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.141592653589793;            // np.pi
constexpr double kAi0 = 0.3550280538878172;          // Ai(0) = 1 / (3^(2/3) Gamma(2/3))
constexpr double kGamma54 = 0.9064024770554771;      // Gamma(5/4)
constexpr double kXiA2 = 1.0 / ((2.0 * kPi * kAi0 * kAi0) * (2.0 * kPi * kAi0 * kAi0));
constexpr double kPhiA3 = (9.0 * kPi * kPi) / (64.0 * (kGamma54 * kGamma54) * (kGamma54 * kGamma54));
constexpr double kPearceyFloor = kPi / (2.0 * (kGamma54 * kGamma54));

double clip(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

double catastrophe_scale(double u, double c) {
  if (!(u > 0.0)) return 0.0;
  if (u <= c) {
    const double r = u / c;
    const double r2 = r * r;
    return std::sqrt(std::sqrt(r)) / std::pow(1.0 + r2 * r2, 0.0625);
  }
  const double w = c / u;
  const double w2 = w * w;
  return std::pow(1.0 + w2 * w2, -0.0625);
}

double log1p_ratio(double y) {
  if (std::abs(y) < 1e-8) return 1.0 - 0.5 * y;
  return std::log1p(y) / y;
}

double sign_of(double v) {
  if (v > 0.0) return 1.0;
  if (v < 0.0) return -1.0;
  if (v == 0.0) return 0.0;
  return kNaN;
}

struct Contacts {
  int n_top, n_bot;
  bool last_top;
};

Contacts contacts(int d0, int m) {
  const bool up = d0 < 0;
  const int n_top = up ? (m + 1) / 2 : m / 2;
  const bool last_top = m > 0 ? (up != (m % 2 == 0)) : false;
  return {n_top, m - n_top, last_top};
}

// family_terms with the four legs evaluated (x alone or everything).
template <bool kAll>
Family family_eval(const Profile& prof, double zs, double a, int d0, int m, double zt, const double* absorption) {
  const double c_s = prof.c(zs);
  const Ray ray = make_ray(a, c_s);
  const Channel ch = channel(prof, ray, zs, a);
  const double top = ch.top, bot = ch.bot;
  const double ztc = clip(zt, top, bot);
  const double lo_d = std::min(zs, ztc), hi_d = std::max(zs, ztc);
  const Contacts ct = contacts(d0, m);
  Family f;
  const auto combine = [&](double s_top, double s_bot, double t_top, double direct) {
    const double whole = s_top + s_bot;
    const double t_bot = whole - t_top;
    const double first = d0 < 0 ? s_top : s_bot;
    const double last = ct.last_top ? t_top : t_bot;
    return m == 0 ? direct : first + static_cast<double>(std::max(m - 1, 0)) * whole + last;
  };
  if (m == 0) {
    // Only the direct leg enters a family without contacts (NumPy computes the others and discards them).
    const Terms between = leg_terms(prof, ray, lo_d, hi_d, kAll ? absorption : nullptr, ch.top_turn && (lo_d <= top),
                                    ch.bot_turn && (hi_d >= bot));
    f.x = between.x;
    if (kAll) {
      f.t = between.t;
      f.l = between.l;
      f.att = between.att;
    }
  } else {
    const Terms up_leg = leg_terms(prof, ray, top, zs, kAll ? absorption : nullptr, ch.top_turn, false);
    const Terms down_leg = leg_terms(prof, ray, zs, bot, kAll ? absorption : nullptr, false, ch.bot_turn);
    const Terms to_t = leg_terms(prof, ray, top, ztc, kAll ? absorption : nullptr, ch.top_turn, ch.bot_turn && (ztc >= bot));
    f.x = combine(up_leg.x, down_leg.x, to_t.x, 0.0);
    if (kAll) {
      f.t = combine(up_leg.t, down_leg.t, to_t.t, 0.0);
      f.l = combine(up_leg.l, down_leg.l, to_t.l, 0.0);
      f.att = combine(up_leg.att, down_leg.att, to_t.att, 0.0);
    }
  }
  const bool inside = (zt >= top - 1e-9) && (zt <= bot + 1e-9);
  const bool direction_ok = d0 < 0 ? zt <= zs : zt >= zs;
  const bool lost = (ct.n_bot > 0) && !ch.bot_turn && !prof.has_bottom;
  f.valid = inside && (m == 0 ? direction_ok : true) && !lost && (f.x >= 0.0);
  f.n_surface = ch.top_turn ? 0 : ct.n_top;
  f.n_bottom = ch.bot_turn ? 0 : ct.n_bot;
  f.turns = (ch.top_turn ? ct.n_top : 0) + (ch.bot_turn ? ct.n_bot : 0);
  const int d_end = m % 2 == 0 ? d0 : -d0;
  f.sin_arrival = static_cast<double>(d_end) * sin_at(ray, prof.c(ztc));
  f.p = ray.p;
  return f;
}

}  // namespace

Profile::Profile(std::vector<double> d, std::vector<double> c, bool bottom_given)
    : depth(std::move(d)), speed(std::move(c)), has_bottom(bottom_given) {
  if (depth.size() != speed.size() || depth.size() < 2) {
    throw std::invalid_argument("refraction::Profile: needs at least two knots, as many depths as speeds");
  }
  for (std::size_t i = 1; i < depth.size(); ++i) {
    if (!(depth[i] > depth[i - 1])) throw std::invalid_argument("refraction::Profile: depths must increase");
  }
  for (const double v : speed) {
    if (!(v > 0.0) || !std::isfinite(v)) throw std::invalid_argument("refraction::Profile: speeds must be positive");
  }
  gradient.resize(depth.size() - 1);
  for (std::size_t i = 0; i + 1 < depth.size(); ++i) {
    gradient[i] = (speed[i + 1] - speed[i]) / (depth[i + 1] - depth[i]);
  }
  bottom = depth.back();
  n_layers = static_cast<int>(gradient.size());
}

double Profile::c(double z) const {
  const std::size_t n = depth.size();
  if (std::isnan(z)) return kNaN;
  if (z <= depth[0]) return speed[0];
  if (z >= depth[n - 1]) return speed[n - 1];
  // np.interp: j with depth[j] <= z < depth[j + 1]; slope * (z - x_j) + y_j
  const auto it = std::upper_bound(depth.begin(), depth.end(), z);
  const std::size_t j = static_cast<std::size_t>(it - depth.begin()) - 1;
  const double slope = (speed[j + 1] - speed[j]) / (depth[j + 1] - depth[j]);
  return slope * (z - depth[j]) + speed[j];
}

int Profile::layer_index(double z) const {
  const auto it = std::upper_bound(depth.begin(), depth.end(), z);
  const int i = static_cast<int>(it - depth.begin()) - 1;
  return std::min(std::max(i, 0), n_layers - 1);
}

bool Profile::isovelocity() const {
  for (const double v : speed) {
    if (v != speed[0]) return false;
  }
  return true;
}

Ray make_ray(double a, double c_s) {
  const double s = std::sin(a);
  return {std::cos(a) / c_s, s * s, c_s};
}

double sin_at(const Ray& ray, double c) {
  return std::sqrt(std::max(ray.s2 - ray.p * ray.p * (c - ray.cs) * (c + ray.cs), 0.0));
}

Terms layer_terms(const Ray& ray, double za, double zb, double ca, double cb, bool zero_a, bool zero_b) {
  const double p = ray.p;
  const double dz = zb - za;
  double sa = sin_at(ray, ca), sb = sin_at(ray, cb);
  if (zero_a) sa = 0.0;
  if (zero_b) sb = 0.0;
  Terms out;
  if (!(dz > 0.0)) return out;
  const double den = sa + sb;
  const double den_s = den > 0.0 ? den : 1.0;
  out.x = p * (ca + cb) * dz / den_s;
  const double w = p * p * (ca + cb) / (den_s * (1.0 + sb));
  out.t = dz * (log1p_ratio((cb - ca) / ca) / ca + log1p_ratio(w * (cb - ca)) * w);
  const double k = sa + ca * p * p * (ca + cb) / den_s;
  const double y = p * (cb - ca) * k;
  const double q = sa * sb + p * p * ca * cb;
  const double ratio = std::abs(y) < 1e-12 ? 1.0 / (q > 0.0 ? q : 1.0) : std::atan2(y, q) / y;
  out.l = dz * k * ratio;
  return out;
}

double layer_x(const Ray& ray, double za, double zb, double ca, double cb, bool zero_a, bool zero_b) {
  const double dz = zb - za;
  double sa = sin_at(ray, ca), sb = sin_at(ray, cb);
  if (zero_a) sa = 0.0;
  if (zero_b) sb = 0.0;
  const double den = sa + sb;
  return dz > 0.0 ? ray.p * (ca + cb) * dz / (den > 0.0 ? den : 1.0) : 0.0;
}

Terms leg_terms(const Profile& prof, const Ray& ray, double z1, double z2, const double* absorption, bool turn1,
                bool turn2) {
  Terms sum;
  const auto& d = prof.depth;
  const auto& c = prof.speed;
  const auto& g = prof.gradient;
  for (int i = 0; i < prof.n_layers; ++i) {
    const double a = std::max(z1, d[i]);
    const double b = std::min(z2, d[i + 1]);
    if (!(b > a)) continue;  // NumPy adds exact zeros there
    const Terms li = layer_terms(ray, a, b, c[i] + g[i] * (a - d[i]), c[i] + g[i] * (b - d[i]), turn1 && (a == z1),
                                 turn2 && (b == z2));
    sum.x += li.x;
    sum.t += li.t;
    sum.l += li.l;
    if (absorption != nullptr) sum.att += absorption[i] * li.l;
  }
  return sum;
}

Channel channel(const Profile& prof, const Ray& ray, double zs, double a) {
  const auto& d = prof.depth;
  const auto& c = prof.speed;
  const auto& g = prof.gradient;
  const double p = ray.p, s2 = ray.s2, cs = ray.cs;
  const auto turns_at = [&](double cj) { return s2 - p * p * (cj - cs) * (cj + cs) <= 0.0; };
  const double half = std::sin(0.5 * a);
  const auto inv_minus = [&](double cj) { return (cs - cj + cj * 2.0 * (half * half)) / std::max(std::cos(a), 1e-300); };
  Channel ch;
  const int js = prof.layer_index(zs);
  for (int j = js; j >= 0; --j) {
    const double upper_end = std::min(d[j + 1], zs);
    if (turns_at(c[j])) {
      const double z_star = g[j] != 0.0 ? d[j] + inv_minus(c[j]) / g[j] : upper_end;
      ch.top = clip(z_star, d[j], upper_end);
      ch.top_turn = true;
      break;
    }
  }
  ch.bot = prof.bottom;
  const auto lb = std::lower_bound(d.begin(), d.end(), zs);
  const int jb = std::min(std::max(static_cast<int>(lb - d.begin()) - 1, 0), prof.n_layers - 1);
  for (int j = jb; j < prof.n_layers; ++j) {
    const double lower_start = std::max(d[j], zs);
    if (turns_at(c[j + 1])) {
      const double z_star = g[j] != 0.0 ? d[j] + inv_minus(c[j]) / g[j] : lower_start;
      ch.bot = clip(z_star, lower_start, d[j + 1]);
      ch.bot_turn = true;
      break;
    }
  }
  return ch;
}

Family family_terms(const Profile& prof, double zs, double a, int d0, int m, double zt, const double* absorption) {
  return family_eval<true>(prof, zs, a, d0, m, zt, absorption);
}

double family_x(const Profile& prof, double zs, double a, int d0, int m, double zt) {
  return family_eval<false>(prof, zs, a, d0, m, zt, nullptr).x;
}

namespace {

/// The fan's per-angle quantities that do not depend on the field point (_grid_brackets).
struct Fan {
  std::vector<Ray> ray;
  std::vector<Channel> ch;
  std::vector<double> xs_top, xs_bot, whole;
  std::vector<double> nodes;  // [fan, knots]
  std::size_t n_knots = 0;
};

Fan make_fan(const Profile& prof, double zs, const std::vector<double>& grid) {
  Fan f;
  const double c_s = prof.c(zs);
  const std::size_t n = grid.size();
  f.n_knots = prof.depth.size();
  f.ray.resize(n);
  f.ch.resize(n);
  f.xs_top.resize(n);
  f.xs_bot.resize(n);
  f.whole.resize(n);
  f.nodes.resize(n * f.n_knots);
  for (std::size_t j = 0; j < n; ++j) {
    const Ray ray = make_ray(grid[j], c_s);
    const Channel ch = channel(prof, ray, zs, grid[j]);
    f.ray[j] = ray;
    f.ch[j] = ch;
    f.xs_top[j] = leg_terms(prof, ray, ch.top, zs, nullptr, ch.top_turn, false).x;
    f.xs_bot[j] = leg_terms(prof, ray, zs, ch.bot, nullptr, false, ch.bot_turn).x;
    f.whole[j] = f.xs_top[j] + f.xs_bot[j];
    for (std::size_t k = 0; k < f.n_knots; ++k) {
      const double dk = prof.depth[k];
      f.nodes[j * f.n_knots + k] =
          leg_terms(prof, ray, ch.top, clip(dk, ch.top, ch.bot), nullptr, ch.top_turn, ch.bot_turn && (dk >= ch.bot)).x;
    }
  }
  return f;
}

/// x from the channel's top to depth z on fan angle j, and whether z lies in the channel.
double from_top(const Profile& prof, const Fan& f, std::size_t j, double z, int li, bool& inside) {
  const Channel& ch = f.ch[j];
  const double start = clip(prof.depth[static_cast<std::size_t>(li)], ch.top, ch.bot);
  const double ztc = clip(z, ch.top, ch.bot);
  const double end = std::max(ztc, start);
  const double part = layer_x(f.ray[j], start, end, prof.c(start), prof.c(end), ch.top_turn && (start == ch.top),
                              ch.bot_turn && (end >= ch.bot));
  inside = (z >= ch.top - 1e-9) && (z <= ch.bot + 1e-9);
  return f.nodes[j * f.n_knots + static_cast<std::size_t>(li)] + part;
}

/// The family's x on fan angle j given g = x from the top to the field depth.
double fan_family_x(const Fan& f, std::size_t j, int d0, int m, double g) {
  if (m == 0) return d0 < 0 ? f.xs_top[j] - g : g - f.xs_top[j];
  const Contacts ct = contacts(d0, m);
  const double first = d0 < 0 ? f.xs_top[j] : f.xs_bot[j];
  const double last = ct.last_top ? g : f.whole[j] - g;
  return first + static_cast<double>(m - 1) * f.whole[j] + last;
}

struct Bracket {
  std::int64_t point;
  int family;
  double lo, hi;
};

}  // namespace

Solution solve(const Profile& prof, double zs, const std::vector<double>& zt, const std::vector<double>& horizontal_range,
               int max_order, int max_turns, double caustic_clip, const double* absorption, double tol,
               const std::vector<double>& grid, double frequency) {
  const std::size_t n_pts = zt.size();
  if (horizontal_range.size() != n_pts) throw std::invalid_argument("refraction::solve: zt and range differ in length");
  std::vector<double> rng(n_pts), zt_direct(n_pts);
  for (std::size_t i = 0; i < n_pts; ++i) {
    rng[i] = std::max(horizontal_range[i], 1e-6);
    zt_direct[i] = std::abs(zt[i] - zs) < 1e-6 ? (zs + 1e-6 <= prof.bottom ? zs + 1e-6 : zs - 1e-6) : zt[i];
  }
  std::vector<std::pair<int, int>> families;
  for (int m = 0; m <= max_order + max_turns; ++m) {
    families.emplace_back(-1, m);
    families.emplace_back(1, m);
  }
  // --- brackets, in _grid_brackets's order: chunks of 512 points, families, then (point, cell) row-major
  const Fan fan = make_fan(prof, zs, grid);
  const std::size_t n_fan = grid.size();
  std::vector<Bracket> br;
  std::vector<double> g_all, g_dir;
  std::vector<std::uint8_t> in_all, in_dir;
  for (std::size_t lo_i = 0; lo_i < n_pts; lo_i += 512) {
    const std::size_t hi_i = std::min(n_pts, lo_i + 512);
    const std::size_t nc = hi_i - lo_i;
    g_all.assign(nc * n_fan, 0.0);
    g_dir.assign(nc * n_fan, 0.0);
    in_all.assign(nc * n_fan, 0);
    in_dir.assign(nc * n_fan, 0);
    for (std::size_t i = 0; i < nc; ++i) {
      const double z = zt[lo_i + i], zd = zt_direct[lo_i + i];
      const int li = prof.layer_index(z), lid = prof.layer_index(zd);
      for (std::size_t j = 0; j < n_fan; ++j) {
        bool ins = false;
        g_all[i * n_fan + j] = from_top(prof, fan, j, z, li, ins);
        in_all[i * n_fan + j] = ins ? 1 : 0;
        if (zd != z) {  // NumPy recomputes only when a point moved (the same values either way)
          g_dir[i * n_fan + j] = from_top(prof, fan, j, zd, lid, ins);
          in_dir[i * n_fan + j] = ins ? 1 : 0;
        } else {
          g_dir[i * n_fan + j] = g_all[i * n_fan + j];
          in_dir[i * n_fan + j] = in_all[i * n_fan + j];
        }
      }
    }
    for (std::size_t fi = 0; fi < families.size(); ++fi) {
      const int d0 = families[fi].first, m = families[fi].second;
      const auto& gz = m == 0 ? g_dir : g_all;
      const auto& inside = m == 0 ? in_dir : in_all;
      for (std::size_t i = 0; i < nc; ++i) {
        const double z = m == 0 ? zt_direct[lo_i + i] : zt[lo_i + i];
        const double r = rng[lo_i + i];
        bool prev_ok = false, prev_pos = false;
        for (std::size_t j = 0; j < n_fan; ++j) {
          const double x = fan_family_x(fan, j, d0, m, gz[i * n_fan + j]);
          bool ok = inside[i * n_fan + j] != 0;
          if (m == 0) ok = ok && (d0 < 0 ? z <= zs : z >= zs);
          const bool pos = (x - r) > 0.0;
          if (j > 0 && (prev_ok || ok) && (prev_pos != pos)) {
            br.push_back({static_cast<std::int64_t>(lo_i + i), static_cast<int>(fi), grid[j - 1], grid[j]});
          }
          prev_ok = ok;
          prev_pos = pos;
        }
      }
    }
  }
  Solution out;
  out.has_att = absorption != nullptr;
  if (br.empty()) return out;
  out.any_bracket = true;
  const std::size_t nb = br.size();
  std::vector<int> d0(nb), m(nb);
  std::vector<double> lo(nb), hi(nb), zt_root(nb), target(nb), tol_v(nb);
  for (std::size_t k = 0; k < nb; ++k) {
    d0[k] = families[static_cast<std::size_t>(br[k].family)].first;
    m[k] = families[static_cast<std::size_t>(br[k].family)].second;
    lo[k] = br[k].lo;
    hi[k] = br[k].hi;
    const auto pt = static_cast<std::size_t>(br[k].point);
    zt_root[k] = m[k] == 0 ? zt_direct[pt] : zt[pt];
    target[k] = rng[pt];
    tol_v[k] = tol * std::max(1.0, rng[pt]);
  }
  const auto fun = [&](std::size_t k, double a) { return family_x(prof, zs, a, d0[k], m[k], zt_root[k]) - target[k]; };
  // --- Illinois, all roots together (refraction.py `_illinois`: one convergence test over the batch)
  std::vector<double> f_lo(nb), f_hi(nb), x(nb), fx(nb);
  std::vector<int> side(nb, 0);
  for (std::size_t k = 0; k < nb; ++k) {
    f_lo[k] = fun(k, lo[k]);
    f_hi[k] = fun(k, hi[k]);
    x[k] = 0.5 * (lo[k] + hi[k]);
  }
  for (int it = 0; it < 60; ++it) {
    bool all_done = true;
    for (std::size_t k = 0; k < nb; ++k) {
      const double den = f_hi[k] - f_lo[k];
      double xk = den != 0.0 ? (lo[k] * f_hi[k] - hi[k] * f_lo[k]) / den : 0.5 * (lo[k] + hi[k]);
      const bool bad = !((xk > std::min(lo[k], hi[k])) && (xk < std::max(lo[k], hi[k])));
      if (bad) xk = 0.5 * (lo[k] + hi[k]);
      x[k] = xk;
      fx[k] = fun(k, xk);
      if (!(std::abs(fx[k]) < tol_v[k])) all_done = false;
    }
    if (all_done) break;
    for (std::size_t k = 0; k < nb; ++k) {
      const bool left = sign_of(fx[k]) == sign_of(f_lo[k]);
      if (left) {
        lo[k] = x[k];
        f_lo[k] = fx[k];
      } else {
        hi[k] = x[k];
        f_hi[k] = fx[k];
      }
      if (left && side[k] == 1) f_hi[k] = 0.5 * f_hi[k];
      if (!left && side[k] == -1) f_lo[k] = 0.5 * f_lo[k];
      side[k] = left ? 1 : -1;
    }
  }
  // --- everything at the roots
  const double c_s = prof.c(zs);
  const bool wave_caustics = (frequency > 0.0) && !prof.isovelocity();
  struct Row {
    std::int64_t point, n_surface, n_bottom, turns, n_caustic, d0, m;
    double a, abs_a, t, l, x, amp, q_go, sin_arrival, p, att;
    bool caustic, kmah;
  };
  std::vector<Row> rows;
  rows.reserve(nb);
  for (std::size_t k = 0; k < nb; ++k) {
    const double a = x[k];
    const auto pt = static_cast<std::size_t>(br[k].point);
    const Family ft = family_terms(prof, zs, a, d0[k], m[k], zt_root[k], absorption);
    const Ray ray_r = make_ray(a, c_s);
    const Channel ch_r = channel(prof, ray_r, zs, a);
    const Contacts ct = contacts(d0[k], m[k]);
    const bool degenerate = (ct.n_top > 0 && ch_r.top_turn && (zs - ch_r.top < 1e-6)) ||
                            (ct.n_bot > 0 && ch_r.bot_turn && (ch_r.bot - zs < 1e-6));
    const bool keep = ft.valid && !degenerate && (std::abs(ft.x - rng[pt]) < 1e-6 * std::max(1.0, rng[pt])) &&
                      (ft.n_surface + ft.n_bottom <= max_order) && (ft.turns <= max_turns);
    if (!keep) continue;
    double h = clip(1e-4 * a, 1e-11, 1e-6);
    h = std::min(h, 0.25 * std::min(a, 0.5 * kPi - a));
    const Family xp = family_eval<false>(prof, zs, a + h, d0[k], m[k], zt_root[k], nullptr);
    const Family xm = family_eval<false>(prof, zs, a - h, d0[k], m[k], zt_root[k], nullptr);
    double deriv;
    if (xp.valid && xm.valid) {
      deriv = (xp.x - xm.x) / (2.0 * h);
    } else if (xp.valid) {
      deriv = (xp.x - ft.x) / h;
    } else {
      deriv = (ft.x - xm.x) / h;
    }
    const double c_r = prof.c(zt_root[k]);
    // the mirror flip of each boundary reflection undone; a turning point is no flip (refraction.py)
    const double j_tube =
        deriv * static_cast<double>(d0[k]) * ft.sin_arrival * ((ft.n_surface + ft.n_bottom) % 2 == 0 ? 1.0 : -1.0);
    const double q_go = std::abs(deriv) * std::abs(ft.sin_arrival);
    const double denom = rng[pt] * q_go;
    const double intensity = denom > 0.0 ? (c_r / c_s) * std::cos(a) / denom : kInf;
    const double slant = std::hypot(rng[pt], zt_root[k] - zs);
    const double cr = caustic_clip / slant;
    const double cap = cr * cr;
    const bool kmah = j_tube > 0.0;
    const std::int64_t turns_i = ft.turns;
    const std::int64_t post_caustic = (turns_i % 2 == 1) ? (j_tube > 0.0 ? 1 : 0) : (j_tube < 0.0 ? 1 : 0);
    const std::int64_t n_caustic = turns_i > 0 ? (turns_i - 1) + post_caustic : 0;
    Row row;
    row.point = br[k].point;
    row.n_surface = ft.n_surface;
    row.n_bottom = ft.n_bottom;
    row.turns = turns_i;
    row.n_caustic = n_caustic;
    row.d0 = d0[k];
    row.m = m[k];
    row.a = static_cast<double>(d0[k]) * a;
    row.abs_a = a;
    row.t = ft.t;
    row.l = ft.l;
    row.x = ft.x;
    row.amp = wave_caustics ? std::sqrt(intensity) : std::sqrt(std::min(intensity, cap));
    row.q_go = q_go;
    row.sin_arrival = ft.sin_arrival;
    row.p = ft.p;
    row.att = ft.att;
    row.caustic = wave_caustics ? false : (intensity > cap);
    row.kmah = kmah;
    rows.push_back(row);
  }
  // np.lexsort((t, n_bottom, n_surface, turns, point)): stable
  std::vector<std::size_t> order(rows.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
    const Row& u = rows[i];
    const Row& v = rows[j];
    if (u.point != v.point) return u.point < v.point;
    if (u.turns != v.turns) return u.turns < v.turns;
    if (u.n_surface != v.n_surface) return u.n_surface < v.n_surface;
    if (u.n_bottom != v.n_bottom) return u.n_bottom < v.n_bottom;
    return u.t < v.t;
  });
  std::vector<double> kept_abs_a, kept_q_go;
  if (wave_caustics) {
    kept_abs_a.reserve(order.size());
    kept_q_go.reserve(order.size());
  }
  for (std::size_t q = 0; q < order.size(); ++q) {
    const Row& u = rows[order[q]];
    if (q > 0) {
      const Row& v = rows[order[q - 1]];
      const bool same = u.point == v.point && u.n_surface == v.n_surface && u.n_bottom == v.n_bottom &&
                        u.turns == v.turns && sign_of(u.sin_arrival) == sign_of(v.sin_arrival) &&
                        std::abs(u.t - v.t) < 1e-11 && std::abs(u.a - v.a) < 1e-7;
      if (same) continue;
    }
    out.point.push_back(u.point);
    out.a.push_back(u.a);
    out.t.push_back(u.t);
    out.l.push_back(u.l);
    out.x.push_back(u.x);
    out.amplitude.push_back(u.amp);
    out.sin_arrival.push_back(u.sin_arrival);
    out.n_surface.push_back(u.n_surface);
    out.n_bottom.push_back(u.n_bottom);
    out.turns.push_back(u.turns);
    out.n_caustic.push_back(u.n_caustic);
    out.caustic.push_back(u.caustic ? 1 : 0);
    out.kmah.push_back(u.kmah ? 1 : 0);
    out.p.push_back(u.p);
    out.family_d0.push_back(u.d0);
    out.family_m.push_back(u.m);
    if (out.has_att) out.att.push_back(u.att);
    if (wave_caustics) {
      kept_abs_a.push_back(u.abs_a);
      kept_q_go.push_back(u.q_go);
    }
  }
  if (wave_caustics && !out.point.empty()) {
    const double omega = 2.0 * kPi * frequency;
    const double c_surf = prof.c(0.0);
    const double c_bot = prof.c(prof.bottom);
    const double g_s = std::abs(prof.gradient[static_cast<std::size_t>(prof.layer_index(zs))]);
    const std::size_t n_out = out.point.size();
    std::vector<std::uint8_t> in_multiplet(n_out, 0);
    std::size_t p0 = 0;
    while (p0 < n_out) {
      const std::int64_t pt_id = out.point[p0];
      std::size_t p1 = p0 + 1;
      while (p1 < n_out && out.point[p1] == pt_id) ++p1;
      // Group within [p0, p1) by (n_surface, n_bottom), sorted by signed launch angle `a`.
      std::vector<std::uint8_t> visited(p1 - p0, 0);
      for (std::size_t i = p0; i < p1; ++i) {
        if (visited[i - p0] != 0) continue;
        std::vector<std::size_t> idx;
        for (std::size_t k = i; k < p1; ++k) {
          if (visited[k - p0] == 0 && out.n_surface[k] == out.n_surface[i] && out.n_bottom[k] == out.n_bottom[i]) {
            visited[k - p0] = 1;
            idx.push_back(k);
          }
        }
        if (idx.size() >= 2) {
          std::stable_sort(idx.begin(), idx.end(), [&](std::size_t u, std::size_t v) { return out.a[u] < out.a[v]; });
          std::size_t j = 0;
          while (j < idx.size()) {
            if (j + 2 < idx.size()) {
              const std::size_t i0 = idx[j], i1 = idx[j + 1], i2 = idx[j + 2];
              const std::int64_t nc0 = out.n_caustic[i0], nc1 = out.n_caustic[i1], nc2 = out.n_caustic[i2];
              if (nc0 == nc2 && std::abs(nc1 - nc0) == 1 && std::abs(out.a[i2] - out.a[i0]) < 0.35) {
                const double dphi = omega * std::abs(out.t[i1] - 0.5 * (out.t[i0] + out.t[i2]));
                if (std::isfinite(out.amplitude[i0]) && std::isfinite(out.amplitude[i1]) &&
                    std::isfinite(out.amplitude[i2]) && dphi > 0.0) {
                  const double s = catastrophe_scale(dphi, kPhiA3);
                  out.amplitude[i0] *= s;
                  out.amplitude[i1] *= s;
                  out.amplitude[i2] *= s;
                  in_multiplet[i0] = in_multiplet[i1] = in_multiplet[i2] = 1;
                  if (dphi <= kPhiA3) out.caustic[i0] = out.caustic[i1] = out.caustic[i2] = 1;
                  j += 3;
                  continue;
                }
              }
            }
            if (j + 1 < idx.size()) {
              const std::size_t i0 = idx[j], i1 = idx[j + 1];
              const std::int64_t nc0 = out.n_caustic[i0], nc1 = out.n_caustic[i1];
              const bool same_dir = (out.sin_arrival[i0] * out.sin_arrival[i1] >= 0.0) ||
                                    (std::max(std::abs(out.sin_arrival[i0]), std::abs(out.sin_arrival[i1])) < 0.2);
              if (std::abs(nc1 - nc0) == 1 && std::abs(out.a[i1] - out.a[i0]) < 0.35 && same_dir) {
                const double dphi = omega * std::abs(out.t[i1] - out.t[i0]);
                const double xi = std::pow(0.75 * dphi, 2.0 / 3.0);
                if (std::isfinite(out.amplitude[i0]) && std::isfinite(out.amplitude[i1]) && xi > 0.0) {
                  const double s = catastrophe_scale(xi, kXiA2);
                  out.amplitude[i0] *= s;
                  out.amplitude[i1] *= s;
                  in_multiplet[i0] = in_multiplet[i1] = 1;
                  if (xi <= kXiA2) out.caustic[i0] = out.caustic[i1] = 1;
                  j += 2;
                  continue;
                }
              }
            }
            ++j;
          }
        }
      }
      // Pre-cusp single-ray grazing boundary-cusp floor + final caustic_clip cap for [p0, p1):
      const auto pt_u = static_cast<std::size_t>(pt_id);
      const double rk = rng[pt_u];
      for (std::size_t k = p0; k < p1; ++k) {
        const double zt_k = out.family_m[k] == 0 ? zt_direct[pt_u] : zt[pt_u];
        if (in_multiplet[k] == 0 && (out.n_surface[k] + out.n_bottom[k] > 0)) {
          const double g_r = std::abs(prof.gradient[static_cast<std::size_t>(prof.layer_index(zt_k))]);
          const double g_loc = std::max(g_s, g_r);
          if (g_loc > 0.0) {
            const double sin_airy = std::pow(4.0 * g_loc / omega, 1.0 / 3.0);
            const double sin_a = std::sin(kept_abs_a[k]);
            const double sin_r = std::abs(out.sin_arrival[k]);
            if (sin_a < sin_airy && sin_r < sin_airy) {
              const double pk = out.p[k];
              const double gb_s = out.n_surface[k] > 0 ? std::sqrt(std::max(1.0 - (pk * c_surf) * (pk * c_surf), 0.0)) : 0.0;
              const double gb_b = out.n_bottom[k] > 0 ? std::sqrt(std::max(1.0 - (pk * c_bot) * (pk * c_bot), 0.0)) : 0.0;
              const double gamma_bnd = std::max(gb_s, gb_b);
              if (gamma_bnd > sin_airy) {
                const double q_pearcey = kPearceyFloor * c_s / std::sqrt(4.0 * omega * g_loc * gamma_bnd);
                const double q_go = kept_q_go[k];
                const double q_max = std::max(q_go, q_pearcey);
                const double rq = std::min(q_go, q_pearcey) / q_max;
                const double rq2 = rq * rq;
                const double q_eff = q_max * std::pow(1.0 + rq2 * rq2, 0.25);
                const double cr_k = prof.c(zt_k);
                out.amplitude[k] = std::sqrt((cr_k / c_s) * std::cos(kept_abs_a[k]) / (rk * q_eff));
                if (q_go <= q_pearcey) out.caustic[k] = 1;
              }
            }
          }
        }
        const double slant = std::hypot(rk, zt_k - zs);
        const double cap_amp = caustic_clip / slant;
        if (!(out.amplitude[k] <= cap_amp)) {
          out.amplitude[k] = cap_amp;
          out.caustic[k] = 1;
        }
      }
      p0 = p1;
    }
  }
  return out;
}

std::vector<double> ray_points(const Profile& prof, double zs, const std::vector<double>& a, const std::vector<double>& d0,
                               const std::vector<std::int64_t>& m, const std::vector<double>& zt,
                               const std::vector<double>& horizontal_range, int n) {
  const std::size_t nr = a.size();
  if (d0.size() != nr || m.size() != nr || zt.size() != nr || horizontal_range.size() != nr || n < 1) {
    throw std::invalid_argument("refraction::ray_points: a, d0, m, zt and range must have one entry per ray; n >= 1");
  }
  const double c_s = prof.c(zs);
  const auto n1 = static_cast<std::size_t>(n) + 1;
  std::vector<double> out(nr * n1 * 2);
  const double step = 1.0 / static_cast<double>(n);
  for (std::size_t i = 0; i < nr; ++i) {
    const Ray ray = make_ray(a[i], c_s);
    const Channel ch = channel(prof, ray, zs, a[i]);
    const double xs_top = leg_terms(prof, ray, ch.top, zs, nullptr, ch.top_turn, false).x;
    const double xs_bot = leg_terms(prof, ray, zs, ch.bot, nullptr, false, ch.bot_turn).x;
    const double whole = xs_top + xs_bot;
    const bool up = d0[i] < 0;
    const std::int64_t mi = m[i];
    const double rr = horizontal_range[i];
    const double first = mi == 0 ? rr : (up ? xs_top : xs_bot);
    const auto contact = [&](std::int64_t k) { return (up != (k % 2 == 0)) ? ch.top : ch.bot; };
    for (std::size_t s = 0; s < n1; ++s) {
      const double frac = s + 1 == n1 ? 1.0 : static_cast<double>(s) * step;
      const double r = rr * frac;
      std::int64_t j = r <= first ? 0
                                  : 1 + static_cast<std::int64_t>(std::floor((r - first) / std::max(whole, 1e-300)));
      j = std::min(j, mi);
      const double offset = j == 0 ? r : r - first - static_cast<double>(j - 1) * whole;
      const double z_a = j == 0 ? zs : contact(std::max<std::int64_t>(j, 1));
      const double z_b = j == mi ? zt[i] : contact(j + 1);
      double lo = 0.0, hi = 1.0;
      for (int it = 0; it < 32; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double z = z_a + mid * (z_b - z_a);
        const double z1 = std::min(z_a, z), z2 = std::max(z_a, z);
        const bool t1 = (ch.top_turn && z1 == ch.top) || (ch.bot_turn && z1 == ch.bot);
        const bool t2 = (ch.top_turn && z2 == ch.top) || (ch.bot_turn && z2 == ch.bot);
        const double xx = leg_terms(prof, ray, z1, z2, nullptr, t1, t2).x;
        if (xx < offset) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      double depth = z_a + 0.5 * (lo + hi) * (z_b - z_a);
      if (s == 0) depth = zs;
      if (s + 1 == n1) depth = zt[i];
      out[(i * n1 + s) * 2] = r;
      out[(i * n1 + s) * 2 + 1] = depth;
    }
  }
  return out;
}

ArrivalTable first_arrival_tables(const Profile& prof, const std::vector<double>& sensor_depths, double c_ref, double r0,
                                  double dr, std::int64_t nr, double z0, double dz, std::int64_t nz, int max_turns,
                                  const std::vector<double>& grid, double tol) {
  if (nr < 1 || nz < 1 || !(dr > 0.0) || !(dz > 0.0) || !(c_ref > 0.0) || max_turns < 0) {
    throw std::invalid_argument("refraction::first_arrival_table: needs nr, nz >= 1, dr, dz, c_ref > 0, max_turns >= 0");
  }
  ArrivalTable out;
  const std::size_t n_zs = sensor_depths.size();
  if (n_zs == 0) return out;
  const auto per_zs = static_cast<std::size_t>(nr * nz);
  const std::size_t n_nodes = n_zs * per_zs;
  out.excess.assign(n_nodes, kNaN);
  out.dsin.assign(n_nodes, kNaN);
  std::vector<double> best(n_nodes, kInf);
  const std::size_t n_fan = grid.size();
  std::vector<Fan> fans(n_zs);
  std::vector<double> cs_vec(n_zs);
  for (std::size_t is = 0; is < n_zs; ++is) {
    cs_vec[is] = prof.c(sensor_depths[is]);
    Fan& f = fans[is];
    f.n_knots = prof.depth.size();
    f.ray.resize(n_fan);
    f.ch.resize(n_fan);
    f.xs_top.resize(n_fan);
    f.xs_bot.resize(n_fan);
    f.whole.resize(n_fan);
    f.nodes.resize(n_fan * f.n_knots);
  }
  if (n_fan > 0) {
    parallel_for_host(static_cast<std::int64_t>(n_zs * n_fan), [&](std::int64_t idx) {
      const auto is = static_cast<std::size_t>(idx) / n_fan;
      const auto j = static_cast<std::size_t>(idx) % n_fan;
      const double zs = sensor_depths[is];
      Fan& f = fans[is];
      const Ray ray = make_ray(grid[j], cs_vec[is]);
      const Channel ch = channel(prof, ray, zs, grid[j]);
      f.ray[j] = ray;
      f.ch[j] = ch;
      f.xs_top[j] = leg_terms(prof, ray, ch.top, zs, nullptr, ch.top_turn, false).x;
      f.xs_bot[j] = leg_terms(prof, ray, zs, ch.bot, nullptr, false, ch.bot_turn).x;
      f.whole[j] = f.xs_top[j] + f.xs_bot[j];
      for (std::size_t k = 0; k < f.n_knots; ++k) {
        const double dk = prof.depth[k];
        f.nodes[j * f.n_knots + k] =
            leg_terms(prof, ray, ch.top, clip(dk, ch.top, ch.bot), nullptr, ch.top_turn, ch.bot_turn && (dk >= ch.bot)).x;
      }
    });
  }
  // All (izs, iz) rows are independent (each writes its own nr-node slice): schedule them together across host threads.
  parallel_for_host(static_cast<std::int64_t>(n_zs) * nz, [&](std::int64_t row_idx) {
    const auto is = static_cast<std::size_t>(row_idx / nz);
    const std::int64_t iz = row_idx % nz;
    const double zs = sensor_depths[is];
    const double c_s = cs_vec[is];
    const Fan& fan = fans[is];
    const std::size_t base_node = is * per_zs + static_cast<std::size_t>(iz * nr);
    std::vector<double> gz(n_fan);
    std::vector<std::uint8_t> inside(n_fan);
    const double z_row = clip(z0 + static_cast<double>(iz) * dz, 0.0, prof.bottom);
    const double z_dir = std::abs(z_row - zs) < 1e-6 ? (zs + 1e-6 <= prof.bottom ? zs + 1e-6 : zs - 1e-6) : z_row;
    for (int m = 0; m <= max_turns; ++m) {
      const double z = m == 0 ? z_dir : z_row;
      const int li = prof.layer_index(z);
      for (std::size_t j = 0; j < n_fan; ++j) {
        bool ins = false;
        gz[j] = from_top(prof, fan, j, z, li, ins);
        inside[j] = ins ? 1 : 0;
      }
      for (const int d0 : {-1, 1}) {
        const Contacts ct = contacts(d0, m);
        double x_prev = 0.0;
        bool ok_prev = false;
        for (std::size_t j = 0; j < n_fan; ++j) {
          const double xj = fan_family_x(fan, j, d0, m, gz[j]);
          bool ok = inside[j] != 0;
          if (m == 0) ok = ok && (d0 < 0 ? z <= zs : z >= zs);
          if (j > 0 && (ok || ok_prev) && std::isfinite(xj) && std::isfinite(x_prev)) {
            const double xl = std::min(x_prev, xj), xh = std::max(x_prev, xj);
            auto k_lo = static_cast<std::int64_t>(std::floor((xl - r0) / dr)) - 1;
            auto k_hi = static_cast<std::int64_t>(std::ceil((xh - r0) / dr)) + 1;
            k_lo = std::max<std::int64_t>(k_lo, 0);
            k_hi = std::min<std::int64_t>(k_hi, nr - 1);
            for (std::int64_t k = k_lo; k <= k_hi; ++k) {
              const double r = std::max(r0 + static_cast<double>(k) * dr, 1e-6);
              const double fa = x_prev - r, fb = xj - r;
              if ((fa > 0.0) == (fb > 0.0)) continue;
              // Illinois on this one root (per-root convergence: the table needs no batch equality)
              double lo = grid[j - 1], hi = grid[j], flo = fa, fhi = fb, a = 0.5 * (lo + hi);
              int side = 0;
              const double tl = tol * std::max(1.0, r);
              for (int it = 0; it < 60; ++it) {
                const double den = fhi - flo;
                a = den != 0.0 ? (lo * fhi - hi * flo) / den : 0.5 * (lo + hi);
                if (!((a > std::min(lo, hi)) && (a < std::max(lo, hi)))) a = 0.5 * (lo + hi);
                const double fv = family_x(prof, zs, a, d0, m, z) - r;
                if (std::abs(fv) < tl) break;
                const bool left = sign_of(fv) == sign_of(flo);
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
              const Family f = family_terms(prof, zs, a, d0, m, z, nullptr);
              if (!f.valid || f.n_surface != 0 || f.n_bottom != 0 || f.turns > max_turns) continue;
              if (!(std::abs(f.x - r) < 1e-6 * std::max(1.0, r))) continue;
              const Channel ch = channel(prof, make_ray(a, c_s), zs, a);
              const bool degenerate = (ct.n_top > 0 && ch.top_turn && (zs - ch.top < 1e-6)) ||
                                      (ct.n_bot > 0 && ch.bot_turn && (ch.bot - zs < 1e-6));
              if (degenerate) continue;
              const auto node = base_node + static_cast<std::size_t>(k);
              if (f.t < best[node]) {
                best[node] = f.t;
                const double rk = r0 + static_cast<double>(k) * dr;
                const double slant = std::hypot(rk, z_row - zs);
                out.excess[node] = f.t - slant / c_ref;
                const double s_straight = slant > 0.0 ? (z_row - zs) / slant : 0.0;
                out.dsin[node] = std::sin(static_cast<double>(d0) * a) - s_straight;
              }
            }
          }
          x_prev = xj;
          ok_prev = ok;
        }
      }
    }
  });
  return out;
}

ArrivalTable first_arrival_table(const Profile& prof, double zs, double c_ref, double r0, double dr, std::int64_t nr,
                                 double z0, double dz, std::int64_t nz, int max_turns, const std::vector<double>& grid,
                                 double tol) {
  return first_arrival_tables(prof, {zs}, c_ref, r0, dr, nr, z0, dz, nz, max_turns, grid, tol);
}

}  // namespace sonar::sim::refraction
