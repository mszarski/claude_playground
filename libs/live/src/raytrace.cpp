// Rays through a layered profile (raytrace.hpp). Mirrors python/gpusonar/raytrace.py statement by
// statement where the two do the same thing (RayProfile, RayStepper, ray_depth_arcs, eigenrays);
// tests/python/test_raytrace_cpp.py holds them together. RayFan is this file's own.
#include "sonar/live/raytrace.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "sonar/core/reflection.hpp"

namespace sonar::live {
namespace {

constexpr double kPi = 3.14159265358979323846;
using cd = std::complex<double>;

double sign(double v) { return v > 0.0 ? 1.0 : v < 0.0 ? -1.0 : 0.0; }

}  // namespace

RayProfile::RayProfile(const std::vector<double>& depths, const std::vector<double>& speeds, double water_depth) {
  std::vector<double> d = depths, c = speeds;
  if (d.empty() || d.size() != c.size()) throw std::invalid_argument("profile: depths must increase and be as many as the speeds");
  for (std::size_t i = 1; i < d.size(); ++i) {
    if (!(d[i] > d[i - 1])) throw std::invalid_argument("profile: depths must increase and be as many as the speeds");
  }
  if (d.size() == 1) {
    d = {d[0], d[0] + 1.0};
    c = {c[0], c[0]};
  }
  if (d.front() > 0.0) {                               // continued to the surface with the first speed
    d.insert(d.begin(), 0.0);
    c.insert(c.begin(), c.front());
  }
  has_bottom = std::isfinite(water_depth) && water_depth > 0.0;
  bottom = has_bottom ? water_depth : std::max(d.back(), 0.0) + 2.0e4;
  if (d.back() < bottom) {                             // continued to the bottom with the last gradient
    const std::size_t n = d.size();
    const double g = (c[n - 1] - c[n - 2]) / (d[n - 1] - d[n - 2]);
    c.push_back(c[n - 1] + g * (bottom - d[n - 1]));
    d.push_back(bottom);
  } else if (d.back() > bottom) {
    std::size_t keep = 0;
    while (keep < d.size() && d[keep] < bottom) ++keep;
    // numpy.interp(bottom, d, c)
    const std::size_t hi = std::min(keep, d.size() - 1);
    const double cb = hi == 0 ? c[0] : c[hi - 1] + (bottom - d[hi - 1]) / (d[hi] - d[hi - 1]) * (c[hi] - c[hi - 1]);
    d.resize(keep);
    c.resize(keep);
    d.push_back(bottom);
    c.push_back(cb);
  }
  depth = d;
  speed = c;
  gradient.resize(d.size() - 1);
  for (std::size_t i = 0; i + 1 < d.size(); ++i) gradient[i] = (c[i + 1] - c[i]) / (d[i + 1] - d[i]);
}

double RayProfile::c(double z) const {
  if (z <= depth.front()) return speed.front();
  if (z >= depth.back()) return speed.back();
  const auto hi = static_cast<std::size_t>(std::upper_bound(depth.begin(), depth.end(), z) - depth.begin());
  return speed[hi - 1] + (z - depth[hi - 1]) / (depth[hi] - depth[hi - 1]) * (speed[hi] - speed[hi - 1]);
}

std::size_t RayProfile::layer(double z, bool down) const {
  // numpy.searchsorted(depth, z, side = "right" if down else "left") - 1, clipped
  const auto at = down ? std::upper_bound(depth.begin(), depth.end(), z) : std::lower_bound(depth.begin(), depth.end(), z);
  const auto i = static_cast<std::ptrdiff_t>(at - depth.begin()) - 1;
  return static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(i, 0, static_cast<std::ptrdiff_t>(gradient.size()) - 1));
}

RayStepper::RayStepper(const RayProfile& profile, double z0, double launch) : prof_(&profile) {
  const double c0 = profile.c(z0);
  p_ = std::cos(launch) / c0;
  s_ = std::sin(launch);
  z_ = z0;
  if (s_ == 0.0) {                                     // horizontal: it bends towards slower water
    const double gi = profile.gradient[profile.layer(z_, true)];
    if (gi == 0.0) dead_ = true;
    else s_ = -1e-12 * sign(gi);
  }
}

RayEnd RayStepper::to(double r_end, int max_bounces, std::int64_t max_steps) {
  RayEnd out;
  const std::vector<double>&d = prof_->depth, &c = prof_->speed, &g_all = prof_->gradient;
  const double p = p_;
  auto knot_sa = [&](std::size_t k, double& sk, double& ak) {
    if (k < kCacheKnots) {
      const std::uint64_t bit = std::uint64_t{1} << k;
      if (!(knot_mask_ & bit)) {
        knot_s_[k] = std::sqrt(std::max(1.0 - (p * c[k]) * (p * c[k]), 0.0));
        knot_atanh_[k] = std::atanh(knot_s_[k]);
        knot_mask_ |= bit;
      }
      sk = knot_s_[k];
      ak = knot_atanh_[k];
    } else {
      sk = std::sqrt(std::max(1.0 - (p * c[k]) * (p * c[k]), 0.0));
      ak = std::atanh(sk);
    }
  };
  for (std::int64_t step = 0; step < max_steps && !dead_; ++step) {
    if (cyc_steps_ > 0 && knot_ == anchor_knot_ && s_ == anchor_s_ && cyc_dr_ > 0.0 && r_ + cyc_dr_ < r_end) {
      const double raw = (r_end - r_) / cyc_dr_ - 1e-6;
      if (raw >= 1.0) {
        std::int64_t k = static_cast<std::int64_t>(raw);
        while (k > 0 && r_ + static_cast<double>(k) * cyc_dr_ >= r_end) --k;
        const int db = cyc_ns_ + cyc_nb_;
        if (db > 0) k = std::min<std::int64_t>(k, std::max<std::int64_t>(0, (static_cast<std::int64_t>(max_bounces) - (ns_ + nb_)) / db));
        k = std::min<std::int64_t>(k, std::max<std::int64_t>(0, (max_steps - 1 - step) / cyc_steps_));
        if (k > 0) {
          r_ += static_cast<double>(k) * cyc_dr_;
          t_ += static_cast<double>(k) * cyc_dt_;
          ns_ += static_cast<int>(k) * cyc_ns_;
          nb_ += static_cast<int>(k) * cyc_nb_;
          turns_ += static_cast<int>(k) * cyc_turns_;
          step += k * cyc_steps_;
          total_steps_ += k * cyc_steps_;
        }
      }
    }
    const bool down = s_ > 0.0;
    const std::size_t i = knot_ >= 0 ? static_cast<std::size_t>(down ? knot_ : knot_ - 1) : prof_->layer(z_, down);
    const double g = g_all[i], z_lo = d[i], c_lo = c[i], c_hi = c[i + 1];
    double s_b, zb, dr, dt, atanh_sb = atanh_s_;
    std::size_t next_k;
    bool reach = true, next_have_atanh = have_atanh_;
    if (g == 0.0) {
      next_k = down ? (i + 1) : i;
      zb = d[next_k];
      dr = std::abs(zb - z_) * (p * c_lo) / std::abs(s_);
      if (r_ + dr >= r_end) {
        const double frac = r_end - r_;
        return {z_ + sign(s_) * frac * std::abs(s_) / (p * c_lo), t_ + frac / (p * c_lo * c_lo), s_, ns_, nb_, turns_, true};
      }
      dt = dr / (p * c_lo * c_lo);
      s_b = s_;
    } else {
      // where it leaves the layer: the boundary ahead if it gets there before turning, else the one behind
      const double atanh_s = have_atanh_ ? atanh_s_ : std::atanh(s_);
      double sk, ak;
      if (down) {
        reach = p * c_hi < 1.0;
        next_k = reach ? (i + 1) : i;
        knot_sa(next_k, sk, ak);
        s_b = reach ? sk : -sk;
        atanh_sb = reach ? ak : -ak;
        zb = d[next_k];
      } else {
        reach = p * c_lo < 1.0;
        next_k = reach ? i : (i + 1);
        knot_sa(next_k, sk, ak);
        s_b = reach ? -sk : sk;
        atanh_sb = reach ? -ak : ak;
        zb = d[next_k];
      }
      dr = (s_ - s_b) / (p * g);
      if (r_ + dr >= r_end) {
        const double s_e = s_ - p * g * (r_end - r_);
        const double z_end = z_lo + (std::sqrt(std::max(1.0 - s_e * s_e, 0.0)) / p - c_lo) / g;
        return {z_end, t_ + (atanh_s - std::atanh(s_e)) / g, s_e, ns_, nb_, turns_ + static_cast<int>(s_ * s_e < 0.0), true};
      }
      if (!reach) ++turns_;
      dt = (atanh_s - atanh_sb) / g;
      next_have_atanh = true;
    }
    r_ += dr;
    t_ += dt;
    z_ = zb;
    s_ = s_b;
    knot_ = static_cast<std::int64_t>(next_k);
    atanh_s_ = atanh_sb;
    have_atanh_ = next_have_atanh;
    if (z_ <= 0.0 && s_ < 0.0) {
      s_ = -s_;
      atanh_s_ = -atanh_s_;
      ++ns_;
    } else if (z_ >= prof_->bottom && s_ > 0.0) {
      s_ = -s_;
      atanh_s_ = -atanh_s_;
      ++nb_;
    }
    if (s_ == 0.0) {
      // Grazing a boundary exactly: nudge back into the water. Turning exactly on a knot inside the water (a ray launched
      // within ~1e-8 rad of level from a knot): on in the direction the turn sends it. Before sonar-winu an upward ray that
      // turned on a knot was nudged up again and turned there until max_steps (ok = false).
      const bool inner = z_ > 0.0 && z_ < prof_->bottom;
      s_ = inner && !down && !reach ? 1e-12 : (z_ <= 0.0 ? 1e-12 : -1e-12);
      atanh_s_ = s_;
      have_atanh_ = true;
    }
    ++total_steps_;
    if (ns_ + nb_ > max_bounces) {
      dead_ = true;
      break;
    }
    if (!down && s_ > 0.0 && cyc_steps_ == 0) {
      if (anchor_knot_ == knot_ && anchor_s_ == s_ && r_ > anchor_r_) {
        cyc_dr_ = r_ - anchor_r_;
        cyc_dt_ = t_ - anchor_t_;
        cyc_ns_ = ns_ - anchor_ns_;
        cyc_nb_ = nb_ - anchor_nb_;
        cyc_turns_ = turns_ - anchor_turns_;
        cyc_steps_ = total_steps_ - anchor_steps_;
      } else {
        anchor_knot_ = knot_;
        anchor_s_ = s_;
        anchor_r_ = r_;
        anchor_t_ = t_;
        anchor_ns_ = ns_;
        anchor_nb_ = nb_;
        anchor_turns_ = turns_;
        anchor_steps_ = total_steps_;
      }
    }
  }
  dead_ = true;
  out.z = z_;
  out.time = std::numeric_limits<double>::quiet_NaN();
  out.s = s_;
  out.n_surface = ns_;
  out.n_bottom = nb_;
  out.turns = turns_;
  out.ok = false;
  return out;
}

RayEnd ray_trace(const RayProfile& profile, double z0, double launch, double r_end) { return RayStepper(profile, z0, launch).to(r_end); }

double ray_depth_arcs(double receiver_depth, double elevation, double slant_range, const std::vector<double>& ssp_depth,
                      const std::vector<double>& ssp_speed, double water_depth) {
  const RayProfile prof(ssp_depth, ssp_speed, water_depth);
  const double t_want = slant_range / prof.c(receiver_depth);
  double lo = 0.0, hi = slant_range * 1.2 + 1.0;
  for (int it = 0; it < 60; ++it) {
    const double mid = 0.5 * (lo + hi);
    const RayEnd ray = ray_trace(prof, receiver_depth, -elevation, mid);
    if (!ray.ok || ray.time > t_want) hi = mid; else lo = mid;
  }
  return ray_trace(prof, receiver_depth, -elevation, 0.5 * (lo + hi)).z;
}

bool ray_arrives(const RayProfile& profile, double receiver_depth, double elevation, double slant_range, int max_bounces, double max_depth) {
  const RayEnd end = RayStepper(profile, receiver_depth, -elevation).to(std::max(slant_range * std::cos(elevation), 1.0), max_bounces);
  return end.ok && end.n_surface + end.n_bottom <= max_bounces && end.z <= max_depth;
}

cd rayleigh_reflection(double grazing, double c_water, double speed, double density, double attenuation, double shear_speed, double shear_attenuation) {
  if (shear_speed != 0.0) return elastic_reflection(grazing, c_water, speed, density, attenuation, shear_speed, shear_attenuation);
  const double delta = attenuation / (40.0 * kPi * std::log10(std::exp(1.0)));
  const cd c_b = speed / cd(1.0, delta);
  const cd n = c_water / c_b;
  cd root = std::sqrt(n * n - std::cos(grazing) * std::cos(grazing));
  if (root.imag() < 0.0) root = -root;
  const double ms = density * std::sin(grazing);
  return std::conj((ms - root) / (ms + root));
}

std::vector<Eigenray> eigenrays(const RayProfile& profile, double z_source, double z_receiver, double range, const EigenrayOptions& o) {
  const std::int64_t n_fan = o.n_fan | 1;
  std::vector<double> angles;
  for (std::int64_t i = 0; i < n_fan; ++i) {
    const double a = (-o.max_angle_deg + 2.0 * o.max_angle_deg * static_cast<double>(i) / static_cast<double>(n_fan - 1)) * kPi / 180.0;
    if (std::abs(a) > 1e-9) angles.push_back(a);
  }
  std::vector<RayEnd> rays(angles.size());
  for (std::size_t i = 0; i < angles.size(); ++i) rays[i] = ray_trace(profile, z_source, angles[i], range);
  const double c_s = profile.c(z_source), c_r = profile.c(z_receiver);
  std::vector<Eigenray> out;
  auto same = [](const RayEnd& a, const RayEnd& b) {
    return a.n_surface == b.n_surface && a.n_bottom == b.n_bottom && a.turns == b.turns && (a.s > 0.0) == (b.s > 0.0);
  };
  // Eigenrays with launch angles between two rays of the fan. Where the two have different histories the
  // interval is halved until its parts have one history each.
  std::function<void(double, const RayEnd&, double, const RayEnd&, int)> close = [&](double a_lo, const RayEnd& ray_lo, double a_hi,
                                                                                    const RayEnd& ray_hi, int level) {
    if (!(ray_lo.ok && ray_hi.ok)) return;
    if (!same(ray_lo, ray_hi)) {
      if (level < 30) {
        const double mid = 0.5 * (a_lo + a_hi);
        const RayEnd ray_mid = ray_trace(profile, z_source, mid, range);
        close(a_lo, ray_lo, mid, ray_mid, level + 1);
        close(mid, ray_mid, a_hi, ray_hi, level + 1);
      }
      return;
    }
    if ((ray_lo.z - z_receiver) * (ray_hi.z - z_receiver) > 0.0) return;
    if (ray_lo.n_surface + ray_lo.n_bottom > o.max_bounces || (ray_lo.n_bottom && !o.bottom.given)) return;
    double lo = a_lo, hi = a_hi;
    const double f_lo = ray_lo.z - z_receiver;
    for (int it = 0; it < 50; ++it) {
      const double mid = 0.5 * (lo + hi);
      const RayEnd q = ray_trace(profile, z_source, mid, range);
      if (!q.ok || !same(q, ray_lo)) break;
      if ((q.z - z_receiver) * f_lo > 0.0) lo = mid; else hi = mid;
    }
    const double launch = 0.5 * (lo + hi);
    const RayEnd q = ray_trace(profile, z_source, launch, range);
    if (!q.ok || !same(q, ray_lo) || std::abs(q.z - z_receiver) > 0.05) return;
    const double dz_dth = std::abs(ray_hi.z - ray_lo.z) / (a_hi - a_lo);
    const double cos_r = std::max(std::sqrt(std::max(1.0 - q.s * q.s, 0.0)), 1e-6);
    const double slant = std::hypot(range, z_receiver - z_source);
    const double intensity = std::cos(launch) / (range * std::max(dz_dth, 1e-12) * cos_r);
    const double cap = (o.caustic_clip / slant) * (o.caustic_clip / slant);
    const double amp = std::sqrt(std::min(intensity, cap) * c_r / c_s);
    cd coeff = std::pow(cd(o.surface_coefficient), q.n_surface);
    if (q.n_bottom) {
      const double c_b = profile.speed.back();
      coeff *= std::pow(rayleigh_reflection(std::acos(std::min(std::cos(launch) / c_s * c_b, 1.0)), c_b, o.bottom.speed, o.bottom.density, o.bottom.attenuation,
                                            o.bottom.shear_speed, o.bottom.shear_attenuation),
                        q.n_bottom);
    }
    out.push_back({launch, std::asin(std::clamp(q.s, -1.0, 1.0)), q.time, amp * coeff, q.n_surface, q.n_bottom, q.turns, intensity > cap});
  };
  for (std::size_t i = 0; i + 1 < angles.size(); ++i) close(angles[i], rays[i], angles[i + 1], rays[i + 1], 0);
  std::stable_sort(out.begin(), out.end(), [](const Eigenray& a, const Eigenray& b) { return a.time < b.time; });
  std::vector<Eigenray> kept;                          // the same ray found in two neighbouring brackets
  for (const Eigenray& e : out) {
    bool twice = false;
    for (const Eigenray& k : kept) twice = twice || (std::abs(e.time - k.time) < 1e-9 && e.n_surface == k.n_surface && e.n_bottom == k.n_bottom);
    if (!twice) kept.push_back(e);
  }
  return kept;
}

double transmission_loss(const std::vector<Eigenray>& rays, double frequency) {
  if (rays.empty()) return std::numeric_limits<double>::infinity();
  if (!(frequency > 0.0)) {
    double sum = 0.0;
    for (const Eigenray& e : rays) sum += std::norm(e.amplitude);
    return -10.0 * std::log10(sum);
  }
  cd sum = 0.0;
  for (const Eigenray& e : rays) sum += e.amplitude * std::polar(1.0, -2.0 * kPi * frequency * e.time);
  return -20.0 * std::log10(std::max(std::abs(sum), 1e-300));
}

RayFan::RayFan(const RayProfile& profile, double z_source, const std::vector<double>& ranges, double max_angle, std::int64_t n, int max_bounces,
               double caustic_clip)
    : prof_(profile), z_source_(z_source), c_source_(profile.c(z_source)), clip_(caustic_clip), n_(std::max<std::int64_t>(n, 2)), ranges_(ranges) {
  const double dtheta = 2.0 * max_angle / static_cast<double>(n_);
  launch_.resize(static_cast<std::size_t>(n_));
  for (std::int64_t i = 0; i < n_; ++i) launch_[static_cast<std::size_t>(i)] = -max_angle + (static_cast<double>(i) + 0.5) * dtheta;   // never exactly horizontal
  shoot(max_bounces);
}

RayFan::RayFan(const RayProfile& profile, double z_source, const std::vector<double>& ranges, const std::vector<double>& launches, int max_bounces,
               double caustic_clip)
    : prof_(profile), z_source_(z_source), c_source_(profile.c(z_source)), clip_(caustic_clip), n_(static_cast<std::int64_t>(launches.size())),
      ranges_(ranges), launch_(launches) {
  if (n_ < 2) throw std::invalid_argument("RayFan: needs two or more launch angles");
  shoot(max_bounces);
}

void RayFan::shoot(int max_bounces) {
  const auto n = static_cast<std::size_t>(n_);
  ends_.resize(ranges_.size() * n);
  for (std::size_t u = 0; u < n; ++u) {
    RayStepper ray(prof_, z_source_, launch_[u]);
    for (std::size_t k = 0; k < ranges_.size(); ++k) ends_[k * n + u] = ray.to(ranges_[k], max_bounces);
  }
  edges_.assign(ranges_.size(), {});
  for (std::size_t k = 0; k < ranges_.size(); ++k) {
    const RayEnd* e = ends_.data() + k * n;
    for (std::size_t u = 0; u + 1 < n; ++u) {
      if ((e[u].ok || e[u + 1].ok) && !(e[u].ok && e[u + 1].ok && e[u].n_surface == e[u + 1].n_surface && e[u].n_bottom == e[u + 1].n_bottom)) {
        refine(k, launch_[u], e[u], launch_[u + 1], e[u + 1], max_bounces, 0);
      }
    }
  }
}

// Between two rays of different histories: halve the launch angle until the parts have one history each.
void RayFan::refine(std::size_t i_range, double launch_a, const RayEnd& a, double launch_b, const RayEnd& b, int max_bounces, int level) {
  const bool same = a.ok && b.ok && a.n_surface == b.n_surface && a.n_bottom == b.n_bottom;
  if (same) {
    if (level > 0) edges_[i_range].push_back({launch_a, launch_b, a, b});
    return;
  }
  if (level >= 26 || !(a.ok || b.ok)) return;
  const double mid = 0.5 * (launch_a + launch_b);
  const RayEnd m = RayStepper(prof_, z_source_, mid).to(ranges_[i_range], max_bounces);
  refine(i_range, launch_a, a, mid, m, max_bounces, level + 1);
  refine(i_range, mid, m, launch_b, b, max_bounces, level + 1);
}

void RayFan::arrival(const Segment& seg, double r, double z, std::vector<RayArrival>& out) const {
  const RayEnd &a = seg.a, &b = seg.b;
  const double fa = a.z - z, fb = b.z - z;
  if (!(fa == 0.0 || fa * fb < 0.0)) return;
  const double c_r = prof_.c(z), c_top = prof_.speed.front(), c_bot = prof_.speed.back();
  const double slant = std::hypot(r, z - z_source_);
  const double cap = (clip_ / slant) * (clip_ / slant);
  const double dz = b.z - a.z;
  const double u = dz != 0.0 ? -fa / dz : 0.0;
  // cubic Hermite in depth: dt/dz = s / c on the wavefront
  const double ma = a.s / prof_.c(a.z), mb = b.s / prof_.c(b.z);
  const double u2 = u * u, u3 = u2 * u;
  RayArrival q;
  q.time = (2.0 * u3 - 3.0 * u2 + 1.0) * a.time + (u3 - 2.0 * u2 + u) * dz * ma + (-2.0 * u3 + 3.0 * u2) * b.time + (u3 - u2) * dz * mb;
  const double dtheta = seg.launch_b - seg.launch_a;
  q.launch = seg.launch_a + u * dtheta;
  q.p = std::cos(q.launch) / c_source_;
  q.s_end = a.s + u * (b.s - a.s);
  const double cos_r = std::clamp(q.p * c_r, 1e-6, 1.0);                    // Snell: cos(theta) = p c
  const double intensity = std::cos(q.launch) / (r * std::max(std::abs(dz) / dtheta, 1e-12) * cos_r);
  q.caustic = intensity > cap;
  q.amplitude = std::sqrt(std::min(intensity, cap) * c_r / c_source_);
  q.grazing_surface = std::acos(std::min(q.p * c_top, 1.0));
  q.grazing_bottom = std::acos(std::min(q.p * c_bot, 1.0));
  q.n_surface = a.n_surface;
  q.n_bottom = a.n_bottom;
  out.push_back(q);
}

void RayFan::arrivals(std::size_t i_range, double z, std::vector<RayArrival>& out) const {
  const RayEnd* e = ends_.data() + i_range * static_cast<std::size_t>(n_);
  const double r = ranges_[i_range];
  for (std::int64_t i = 0; i + 1 < n_; ++i) {
    const RayEnd &a = e[i], &b = e[i + 1];
    if (!(a.ok && b.ok) || a.n_surface != b.n_surface || a.n_bottom != b.n_bottom) continue;
    const auto ui = static_cast<std::size_t>(i);
    arrival({launch_[ui], launch_[ui + 1], a, b}, r, z, out);
  }
  for (const Segment& seg : edges_[i_range]) arrival(seg, r, z, out);
}

}  // namespace sonar::live
