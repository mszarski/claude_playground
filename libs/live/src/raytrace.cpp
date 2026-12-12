// Rays through a layered profile (raytrace.hpp). Mirrors python/gpusonar/raytrace.py statement by
// statement where the two do the same thing (RayProfile, RayStepper, ray_depth_arcs, eigenrays);
// tests/python/test_raytrace_cpp.py holds them together. RayFan is this file's own.
#include "sonar/live/raytrace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>

#include "sonar/core/parallel.hpp"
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

RayStepper::RayStepper(const RayProfile& profile, double z0, double c0, std::size_t layer_down, std::size_t layer_up, double launch)
    : prof_(&profile) {
  p_ = std::cos(launch) / c0;
  s_ = std::sin(launch);
  z_ = z0;
  if (s_ == 0.0) {
    const double gi = profile.gradient[layer_down];
    if (gi == 0.0) dead_ = true;
    else s_ = -1e-12 * sign(gi);
  }
  init_layer_ = s_ > 0.0 ? layer_down : layer_up;
  have_init_layer_ = true;
}

template <bool kWithTime>
RayEnd RayStepper::step_to(double r_end, int max_bounces, std::int64_t max_steps) {
  RayEnd out;
  const std::vector<double>& d = prof_->depth;
  const std::vector<double>& c = prof_->speed;
  const std::vector<double>& g_all = prof_->gradient;
  const double p = p_;
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  auto knot_sa = [&](std::size_t k, double& sk, double& ak) {
    if (k < kCacheKnots) {
      const std::uint64_t bit = std::uint64_t{1} << k;
      if (!(knot_mask_ & bit)) {
        knot_s_[k] = std::sqrt(std::max(1.0 - (p * c[k]) * (p * c[k]), 0.0));
        knot_mask_ |= bit;
      }
      sk = knot_s_[k];
      if constexpr (kWithTime) {
        if (!(knot_atanh_mask_ & bit)) {
          knot_atanh_[k] = std::atanh(sk);
          knot_atanh_mask_ |= bit;
        }
        ak = knot_atanh_[k];
      } else {
        ak = 0.0;
      }
    } else {
      sk = std::sqrt(std::max(1.0 - (p * c[k]) * (p * c[k]), 0.0));
      if constexpr (kWithTime) {
        ak = std::atanh(sk);
      } else {
        ak = 0.0;
      }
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
          if constexpr (kWithTime) t_ += static_cast<double>(k) * cyc_dt_;
          ns_ += static_cast<int>(k) * cyc_ns_;
          nb_ += static_cast<int>(k) * cyc_nb_;
          turns_ += static_cast<int>(k) * cyc_turns_;
          step += k * cyc_steps_;
          total_steps_ += k * cyc_steps_;
        }
      }
    }
    const bool down = s_ > 0.0;
    const std::size_t i = knot_ >= 0 ? static_cast<std::size_t>(down ? knot_ : knot_ - 1)
                                     : (have_init_layer_ ? init_layer_ : prof_->layer(z_, down));
    const double g = g_all[i], z_lo = d[i], c_lo = c[i], c_hi = c[i + 1];
    double s_b = 0.0, zb = 0.0, dr = 0.0, dt = 0.0, atanh_sb = atanh_s_;
    std::size_t next_k = 0;
    bool reach = true, next_have_atanh = have_atanh_;
    if (g == 0.0) {
      next_k = down ? (i + 1) : i;
      zb = d[next_k];
      dr = std::abs(zb - z_) * (p * c_lo) / std::abs(s_);
      if (r_ + dr >= r_end) {
        const double frac = r_end - r_;
        const double t_end = kWithTime ? (t_ + frac / (p * c_lo * c_lo)) : nan_val;
        return {z_ + sign(s_) * frac * std::abs(s_) / (p * c_lo), t_end, s_, ns_, nb_, turns_, true};
      }
      if constexpr (kWithTime) dt = dr / (p * c_lo * c_lo);
      s_b = s_;
    } else {
      // where it leaves the layer: the boundary ahead if it gets there before turning, else the one behind
      const double atanh_s = kWithTime ? (have_atanh_ ? atanh_s_ : std::atanh(s_)) : 0.0;
      double sk = 0.0, ak = 0.0;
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
        const double t_end = kWithTime ? (t_ + (atanh_s - std::atanh(s_e)) / g) : nan_val;
        return {z_end, t_end, s_e, ns_, nb_, turns_ + static_cast<int>(s_ * s_e < 0.0), true};
      }
      if (!reach) ++turns_;
      if constexpr (kWithTime) {
        dt = (atanh_s - atanh_sb) / g;
        next_have_atanh = true;
      }
    }
    r_ += dr;
    if constexpr (kWithTime) t_ += dt;
    z_ = zb;
    s_ = s_b;
    knot_ = static_cast<std::int64_t>(next_k);
    if constexpr (kWithTime) {
      atanh_s_ = atanh_sb;
      have_atanh_ = next_have_atanh;
    }
    if (z_ <= 0.0 && s_ < 0.0) {
      s_ = -s_;
      if constexpr (kWithTime) atanh_s_ = -atanh_s_;
      ++ns_;
    } else if (z_ >= prof_->bottom && s_ > 0.0) {
      s_ = -s_;
      if constexpr (kWithTime) atanh_s_ = -atanh_s_;
      ++nb_;
    }
    if (s_ == 0.0) {
      // Grazing a boundary exactly: nudge back into the water. Turning exactly on a knot inside the water (a ray launched
      // within ~1e-8 rad of level from a knot): on in the direction the turn sends it. Before sonar-winu an upward ray that
      // turned on a knot was nudged up again and turned there until max_steps (ok = false).
      const bool inner = z_ > 0.0 && z_ < prof_->bottom;
      s_ = inner && !down && !reach ? 1e-12 : (z_ <= 0.0 ? 1e-12 : -1e-12);
      if constexpr (kWithTime) {
        atanh_s_ = s_;
        have_atanh_ = true;
      }
    }
    ++total_steps_;
    if (ns_ + nb_ > max_bounces) {
      dead_ = true;
      break;
    }
    if (!down && s_ > 0.0 && cyc_steps_ == 0) {
      if (anchor_knot_ == knot_ && anchor_s_ == s_ && r_ > anchor_r_) {
        cyc_dr_ = r_ - anchor_r_;
        if constexpr (kWithTime) cyc_dt_ = t_ - anchor_t_;
        cyc_ns_ = ns_ - anchor_ns_;
        cyc_nb_ = nb_ - anchor_nb_;
        cyc_turns_ = turns_ - anchor_turns_;
        cyc_steps_ = total_steps_ - anchor_steps_;
      } else {
        anchor_knot_ = knot_;
        anchor_s_ = s_;
        anchor_r_ = r_;
        if constexpr (kWithTime) anchor_t_ = t_;
        anchor_ns_ = ns_;
        anchor_nb_ = nb_;
        anchor_turns_ = turns_;
        anchor_steps_ = total_steps_;
      }
    }
  }
  dead_ = true;
  out.z = z_;
  out.time = nan_val;
  out.s = s_;
  out.n_surface = ns_;
  out.n_bottom = nb_;
  out.turns = turns_;
  out.ok = false;
  return out;
}

RayEnd RayStepper::to(double r_end, int max_bounces, std::int64_t max_steps) {
  return step_to<true>(r_end, max_bounces, max_steps);
}

RayEnd RayStepper::to_geom(double r_end, int max_bounces, std::int64_t max_steps) {
  return step_to<false>(r_end, max_bounces, max_steps);
}

RayEnd ray_trace(const RayProfile& profile, double z0, double launch, double r_end) { return RayStepper(profile, z0, launch).to(r_end); }

RayEnd ray_depth_arcs_end(double receiver_depth, double elevation, double slant_range, const std::vector<double>& ssp_depth,
                          const std::vector<double>& ssp_speed, double water_depth, double sound_speed) {
  const RayProfile prof(ssp_depth, ssp_speed, water_depth);
  const double c_ref = (std::isfinite(sound_speed) && sound_speed > 0.0) ? sound_speed : prof.c(receiver_depth);
  const double t_want = slant_range / c_ref;
  double lo = 0.0, hi = slant_range * 1.2 + 1.0;
  for (int it = 0; it < 60; ++it) {
    const double mid = 0.5 * (lo + hi);
    const RayEnd ray = ray_trace(prof, receiver_depth, -elevation, mid);
    if (!ray.ok || ray.time > t_want) hi = mid; else lo = mid;
  }
  return ray_trace(prof, receiver_depth, -elevation, 0.5 * (lo + hi));
}

double ray_depth_arcs(double receiver_depth, double elevation, double slant_range, const std::vector<double>& ssp_depth,
                      const std::vector<double>& ssp_speed, double water_depth, double sound_speed) {
  return ray_depth_arcs_end(receiver_depth, elevation, slant_range, ssp_depth, ssp_speed, water_depth, sound_speed).z;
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
    : prof_(profile), z_source_(z_source), c_source_(profile.c(z_source)), clip_(caustic_clip),
      layer_down_(prof_.layer(z_source, true)), layer_up_(prof_.layer(z_source, false)),
      n_(std::max<std::int64_t>(n, 2)), ranges_(ranges) {
  const double dtheta = 2.0 * max_angle / static_cast<double>(n_);
  launch_.resize(static_cast<std::size_t>(n_));
  for (std::int64_t i = 0; i < n_; ++i) launch_[static_cast<std::size_t>(i)] = -max_angle + (static_cast<double>(i) + 0.5) * dtheta;   // never exactly horizontal
  shoot(max_bounces);
}

RayFan::RayFan(const RayProfile& profile, double z_source, const std::vector<double>& ranges, const std::vector<double>& launches, int max_bounces,
               double caustic_clip)
    : prof_(profile), z_source_(z_source), c_source_(profile.c(z_source)), clip_(caustic_clip),
      layer_down_(prof_.layer(z_source, true)), layer_up_(prof_.layer(z_source, false)),
      n_(static_cast<std::int64_t>(launches.size())), ranges_(ranges), launch_(launches) {
  if (n_ < 2) throw std::invalid_argument("RayFan: needs two or more launch angles");
  shoot(max_bounces);
}

RayFan::RayFan(const RayProfile& profile, double z_source, const std::vector<double>& ranges, const std::vector<double>& launches, int max_bounces,
               const std::vector<double>& query_depths, double caustic_clip)
    : prof_(profile), z_source_(z_source), c_source_(profile.c(z_source)), clip_(caustic_clip),
      layer_down_(prof_.layer(z_source, true)), layer_up_(prof_.layer(z_source, false)),
      n_(static_cast<std::int64_t>(launches.size())), ranges_(ranges), launch_(launches) {
  if (n_ < 2) throw std::invalid_argument("RayFan: needs two or more launch angles");
  for (double z : query_depths) {
    if (std::isfinite(z)) query_depths_.push_back(z);
  }
  if (!query_depths_.empty()) {
    std::sort(query_depths_.begin(), query_depths_.end());
    query_depths_.erase(std::unique(query_depths_.begin(), query_depths_.end()), query_depths_.end());
    has_query_filter_ = true;
    z_query_min_ = query_depths_.front();
    z_query_max_ = query_depths_.back();
  }
  shoot(max_bounces);
}

bool RayFan::straddles_query_depth(double za, double zb) const {
  if (!has_query_filter_) return true;
  const double z_lo = std::min(za, zb), z_hi = std::max(za, zb);
  if (z_hi < z_query_min_ || z_lo > z_query_max_) return false;
  for (double z : query_depths_) {
    const double fa = za - z, fb = zb - z;
    if (fa == 0.0 || fa * fb < 0.0) return true;
  }
  return false;
}

namespace {

inline double fast_atanh_diff(double sh, double sl) {
  const double denom = 1.0 - sh * sl;
  if (!(denom > 1.0e-15)) return std::atanh(sh) - std::atanh(sl);
  const double y = (sh - sl) / denom;
  const double ay = std::abs(y);
  if (ay <= 0.12) {
    const double y2 = y * y;
    return y * (1.0 + y2 * ((1.0 / 3.0) + y2 * (0.2 + y2 * ((1.0 / 7.0) + y2 * ((1.0 / 9.0) + y2 * (1.0 / 11.0))))));
  }
  if (ay < 0.999999999) {
    return 0.5 * std::log((1.0 + y) / (1.0 - y));
  }
  return std::atanh(sh) - std::atanh(sl);
}

struct PeriodicRay {
  static constexpr std::size_t kMaxLayers = 24;
  const RayProfile* prof = nullptr;
  double z0 = 0.0;
  double c0 = 0.0;
  std::size_t layer_down = 0;
  std::size_t layer_up = 0;
  double launch = 0.0;
  double sin_t = 0.0;
  double cos_t = 0.0;
  double p = 0.0;
  double r_up = 0.0;
  double r_dn = 0.0;
  double r_half = 0.0;
  double z_top = 0.0;
  double s_top = 0.0;
  double z_bot = 0.0;
  double s_bot = 0.0;
  std::size_t i_top = 0;
  std::size_t i_bot = 0;
  std::size_t n_active = 0;
  bool top_is_surface = false;
  bool bot_is_bottom = false;
  bool fast_ok = false;
  double t_up = 0.0;
  double t_dn = 0.0;
  double t_half = 0.0;
  double s_hi[kMaxLayers];
  double z_hi[kMaxLayers];
  double cum_r[kMaxLayers + 1];
  double cum_t[kMaxLayers + 1];

  double eval_time_from_top(double r_pos) const {
    std::size_t m = 0;
    while (m + 1 < n_active && r_pos > cum_r[m + 1]) ++m;
    const std::size_t i = i_top + m;
    const double gi = prof->gradient[i];
    const double local_dr = std::max(0.0, r_pos - cum_r[m]);
    if (gi == 0.0) {
      return cum_t[m] + local_dr / (p * prof->speed[i] * prof->speed[i]);
    }
    const double abs_s_e = std::max(0.0, s_hi[m] - p * gi * local_dr);
    return cum_t[m] + fast_atanh_diff(s_hi[m], abs_s_e) / gi;
  }

  void init(const RayProfile& pr, double zs, double cs, std::size_t l_dn, std::size_t l_up,
            double angle, double sin_val, double cos_val) {
    prof = &pr;
    z0 = zs;
    c0 = cs;
    layer_down = l_dn;
    layer_up = l_up;
    launch = angle;
    sin_t = sin_val;
    cos_t = cos_val;
    fast_ok = false;

    const std::size_t K = pr.gradient.size();
    if (K == 0 || K > kMaxLayers) return;
    if (!(zs > 0.0 && zs < pr.bottom)) return;
    if (!(pr.speed.front() > 0.0 && pr.speed.back() > 0.0 && cs > 0.0)) return;
    const double abs_s0 = std::abs(sin_val);
    if (!(abs_s0 >= 1e-11 && cos_val > 1e-6)) return;

    p = cos_val / cs;
    double knot_s[kMaxLayers + 1];
    for (std::size_t k = 0; k <= K; ++k) {
      const double pc = p * pr.speed[k];
      if (std::abs(1.0 - pc) <= 1e-10) return;
      knot_s[k] = pc < 1.0 ? std::sqrt(1.0 - pc * pc) : 0.0;
    }

    double z_cur = zs;
    double s_cur = abs_s0;
    double acc_up = 0.0;
    for (std::size_t i = l_up;; --i) {
      const double gi = pr.gradient[i];
      if (p * pr.speed[i] < 1.0) {
        const double s_next = knot_s[i];
        const double dr = (gi == 0.0) ? ((z_cur - pr.depth[i]) * (p * pr.speed[i]) / s_cur)
                                      : ((s_next - s_cur) / (p * gi));
        acc_up += dr;
        if (i == 0) {
          top_is_surface = true;
          i_top = 0;
          z_top = 0.0;
          s_top = s_next;
          break;
        }
        z_cur = pr.depth[i];
        s_cur = s_next;
      } else {
        if (gi == 0.0) return;
        acc_up += -s_cur / (p * gi);
        top_is_surface = false;
        i_top = i;
        z_top = pr.depth[i] + (1.0 / p - pr.speed[i]) / gi;
        s_top = 0.0;
        break;
      }
    }

    z_cur = zs;
    s_cur = abs_s0;
    for (std::size_t i = l_dn;; ++i) {
      const double gi = pr.gradient[i];
      if (p * pr.speed[i + 1] < 1.0) {
        const double s_next = knot_s[i + 1];
        if (i + 1 == K) {
          bot_is_bottom = true;
          i_bot = K - 1;
          z_bot = pr.bottom;
          s_bot = s_next;
          break;
        }
        z_cur = pr.depth[i + 1];
        s_cur = s_next;
      } else {
        if (gi == 0.0) return;
        bot_is_bottom = false;
        i_bot = i;
        z_bot = pr.depth[i] + (1.0 / p - pr.speed[i]) / gi;
        s_bot = 0.0;
        break;
      }
    }

    if (i_bot < i_top) return;
    n_active = i_bot - i_top + 1;
    cum_r[0] = 0.0;
    cum_t[0] = 0.0;
    for (std::size_t m = 0; m < n_active; ++m) {
      const std::size_t i = i_top + m;
      const double gi = pr.gradient[i];
      const double zh = (m == 0) ? z_top : pr.depth[i];
      const double sh = (m == 0) ? s_top : knot_s[i];
      const double zl = (i == i_bot) ? z_bot : pr.depth[i + 1];
      const double sl = (i == i_bot) ? s_bot : knot_s[i + 1];
      z_hi[m] = zh;
      s_hi[m] = sh;
      double dr = 0.0;
      double dt = 0.0;
      if (gi == 0.0) {
        dr = (zl - zh) * (p * pr.speed[i]) / sh;
        dt = dr / (p * pr.speed[i] * pr.speed[i]);
      } else {
        dr = (sh - sl) / (p * gi);
        dt = fast_atanh_diff(sh, sl) / gi;
      }
      if (!(dr >= 0.0 && std::isfinite(dr))) return;
      cum_r[m + 1] = cum_r[m] + dr;
      cum_t[m + 1] = cum_t[m] + dt;
    }
    r_half = cum_r[n_active];
    if (!(r_half > 1e-9 && std::isfinite(r_half))) return;
    r_up = std::clamp(acc_up, 0.0, r_half);
    r_dn = r_half - r_up;
    t_half = cum_t[n_active];
    t_up = eval_time_from_top(r_up);
    t_dn = std::max(0.0, t_half - t_up);
    fast_ok = true;
  }

  RayEnd eval(double r_end, int max_bounces) const {
    if (!fast_ok) {
      RayStepper st(*prof, z0, c0, layer_down, layer_up, launch);
      return st.to(r_end, max_bounces);
    }

    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const bool down0 = sin_t > 0.0;
    const double r_first = down0 ? r_dn : r_up;

    std::int64_t n_top_hits = 0;
    std::int64_t n_bot_hits = 0;
    double r_pos = 0.0;
    double s_sign = 1.0;
    std::int64_t q = 0;
    bool before_first = false;
    bool last_was_upper = false;

    if (r_end < r_first) {
      before_first = true;
      r_pos = down0 ? (r_up + r_end) : (r_up - r_end);
      s_sign = down0 ? 1.0 : -1.0;
    } else {
      const double rem = r_end - r_first;
      q = static_cast<std::int64_t>(rem / r_half);
      if (q < 0) q = 0;
      while ((static_cast<double>(q + 1)) * r_half <= rem) ++q;
      while (q > 0 && (static_cast<double>(q)) * r_half > rem) --q;
      const double r_tail = std::max(0.0, rem - static_cast<double>(q) * r_half);
      if (down0) {
        n_bot_hits = (q + 2) / 2;
        n_top_hits = (q + 1) / 2;
        last_was_upper = ((q + 1) % 2 == 0);
      } else {
        n_top_hits = (q + 2) / 2;
        n_bot_hits = (q + 1) / 2;
        last_was_upper = ((q + 1) % 2 != 0);
      }
      if (last_was_upper) {
        r_pos = r_tail;
        s_sign = 1.0;
      } else {
        r_pos = std::max(0.0, r_half - r_tail);
        s_sign = -1.0;
      }
    }

    const std::int64_t ns64 = top_is_surface ? n_top_hits : 0;
    const std::int64_t nb64 = bot_is_bottom ? n_bot_hits : 0;
    if (ns64 + nb64 > static_cast<std::int64_t>(max_bounces)) {
      const std::int64_t B = static_cast<std::int64_t>(max_bounces) + 1;
      RayEnd dead_out;
      dead_out.time = nan_val;
      dead_out.ok = false;
      if (top_is_surface && !bot_is_bottom) {
        dead_out.z = 0.0;
        dead_out.s = s_top;
        dead_out.n_surface = static_cast<int>(B);
        dead_out.n_bottom = 0;
      } else if (!top_is_surface && bot_is_bottom) {
        dead_out.z = prof->bottom;
        dead_out.s = -s_bot;
        dead_out.n_surface = 0;
        dead_out.n_bottom = static_cast<int>(B);
      } else if (down0) {
        const bool stop_bot = (B % 2 != 0);
        dead_out.z = stop_bot ? prof->bottom : 0.0;
        dead_out.s = stop_bot ? -s_bot : s_top;
        dead_out.n_bottom = static_cast<int>((B + 1) / 2);
        dead_out.n_surface = static_cast<int>(B / 2);
      } else {
        const bool stop_surf = (B % 2 != 0);
        dead_out.z = stop_surf ? 0.0 : prof->bottom;
        dead_out.s = stop_surf ? s_top : -s_bot;
        dead_out.n_surface = static_cast<int>((B + 1) / 2);
        dead_out.n_bottom = static_cast<int>(B / 2);
      }
      return dead_out;
    }

    const int ns = static_cast<int>(ns64);
    const int nb = static_cast<int>(nb64);
    const int turns = static_cast<int>((top_is_surface ? 0 : n_top_hits) + (bot_is_bottom ? 0 : n_bot_hits));

    std::size_t m = 0;
    while (m + 1 < n_active && r_pos > cum_r[m + 1]) ++m;
    const std::size_t i = i_top + m;
    const double gi = prof->gradient[i];
    const double local_dr = std::max(0.0, r_pos - cum_r[m]);

    double z_e = 0.0;
    double abs_s_e = 0.0;
    double t_pos = 0.0;
    if (gi == 0.0) {
      abs_s_e = s_hi[m];
      z_e = z_hi[m] + local_dr * abs_s_e / (p * prof->speed[i]);
      t_pos = cum_t[m] + local_dr / (p * prof->speed[i] * prof->speed[i]);
    } else {
      abs_s_e = std::max(0.0, s_hi[m] - p * gi * local_dr);
      z_e = prof->depth[i] + (std::sqrt(std::max(1.0 - abs_s_e * abs_s_e, 0.0)) / p - prof->speed[i]) / gi;
      t_pos = cum_t[m] + fast_atanh_diff(s_hi[m], abs_s_e) / gi;
    }
    const double s_e = s_sign * abs_s_e;
    double t_e = 0.0;
    if (before_first) {
      t_e = down0 ? (t_pos - t_up) : (t_up - t_pos);
    } else {
      const double t_first = down0 ? t_dn : t_up;
      const double t_tail = last_was_upper ? t_pos : (t_half - t_pos);
      t_e = t_first + static_cast<double>(q) * t_half + t_tail;
    }
    return {z_e, t_e, s_e, ns, nb, turns, true};
  }
};

}  // namespace

bool RayFan::can_prune_boundary_tail(double launch_a, const RayEnd& a, double launch_b, const RayEnd& b, int max_bounces) const {
  if (!has_query_filter_) return false;
  if (!(launch_a * launch_b > 0.0)) return false;
  if (prof_.depth.size() < 2) return false;

  // Single surface bounce tail strictly shallower than z_query_min_ inside the top layer.
  if (std::abs(a.n_surface - b.n_surface) == 1 && a.n_bottom == b.n_bottom) {
    if (a.ok && b.ok && a.turns != b.turns) return false;
    if (!a.ok && !(a.z <= 0.0 && a.n_surface + a.n_bottom == max_bounces + 1)) return false;
    if (!b.ok && !(b.z <= 0.0 && b.n_surface + b.n_bottom == max_bounces + 1)) return false;
    const double z_hi = std::max(a.ok ? a.z : 0.0, b.ok ? b.z : 0.0);
    if (!(z_hi < z_query_min_ && z_hi < prof_.depth[1])) return false;
    const RayEnd& pre = a.n_surface < b.n_surface ? a : b;
    const RayEnd& post = a.n_surface < b.n_surface ? b : a;
    if (!(pre.ok && pre.s < 0.0)) return false;
    if (post.ok && !(post.s > 0.0)) return false;
    const double p_max = std::max(std::cos(launch_a), std::cos(launch_b)) / c_source_;
    const double c_seg_max = std::max(prof_.speed[0], prof_.speed[0] + prof_.gradient[0] * z_hi);
    if (!(p_max * c_seg_max < 0.999999)) return false;
    return true;
  }

  // Single bottom bounce tail strictly deeper than z_query_max_ inside the bottom layer.
  if (prof_.has_bottom && std::abs(a.n_bottom - b.n_bottom) == 1 && a.n_surface == b.n_surface) {
    if (a.ok && b.ok && a.turns != b.turns) return false;
    if (!a.ok && !(a.z >= prof_.bottom && a.n_surface + a.n_bottom == max_bounces + 1)) return false;
    if (!b.ok && !(b.z >= prof_.bottom && b.n_surface + b.n_bottom == max_bounces + 1)) return false;
    const std::size_t k_bot = prof_.depth.size() - 1;
    const double z_lo = std::min(a.ok ? a.z : prof_.bottom, b.ok ? b.z : prof_.bottom);
    if (!(z_lo > z_query_max_ && z_lo > prof_.depth[k_bot - 1])) return false;
    const RayEnd& pre = a.n_bottom < b.n_bottom ? a : b;
    const RayEnd& post = a.n_bottom < b.n_bottom ? b : a;
    if (!(pre.ok && pre.s > 0.0)) return false;
    if (post.ok && !(post.s < 0.0)) return false;
    const double p_max = std::max(std::cos(launch_a), std::cos(launch_b)) / c_source_;
    const double c_seg_max = std::max(prof_.speed[k_bot],
                                      prof_.speed[k_bot] - prof_.gradient[k_bot - 1] * (prof_.bottom - z_lo));
    if (!(p_max * c_seg_max < 0.999999)) return false;
    return true;
  }
  return false;
}

void RayFan::shoot(int max_bounces) {
  const auto n = static_cast<std::size_t>(n_);
  const std::size_t n_r = ranges_.size();
  ends_.resize(n_r * n);
  edges_.assign(n_r, {});
  if (n_r == 0) return;

  std::vector<double> sin_fan(n), cos_fan(n);
  parallel_for_host(static_cast<std::int64_t>(n), [&](std::int64_t u_idx) {
    const auto u = static_cast<std::size_t>(u_idx);
    const double ang = launch_[u];
    sin_fan[u] = std::sin(ang);
    cos_fan[u] = std::cos(ang);
    RayStepper ray(prof_, z_source_, c_source_, layer_down_, layer_up_, ang);
    for (std::size_t k = 0; k < n_r; ++k) ends_[k * n + u] = ray.to(ranges_[k], max_bounces);
  });

  if (n < 2) return;

  struct TaggedSegment {
    std::uint32_t i_range;
    Segment seg;
  };

  std::vector<std::vector<TaggedSegment>> pair_edges(n - 1);
  const bool multi_layer = prof_.depth.size() >= 2;
  const std::size_t k_bot_idx = multi_layer ? (prof_.depth.size() - 1) : 0;
  const double top_layer_h = multi_layer ? prof_.depth[1] : 0.0;

  const double c_col_max = multi_layer ? *std::max_element(prof_.speed.begin(), prof_.speed.end()) : 0.0;

  auto can_prune_fast = [&](double la, double ca, const RayEnd& a,
                            double lb, double cb, const RayEnd& b) -> bool {
    if (!has_query_filter_ || !multi_layer || !(la * lb > 0.0)) return false;
    const double p_max = std::max(ca, cb) / c_source_;
    const bool no_col_turn = (!a.ok || a.turns == 0) && (!b.ok || b.turns == 0) && (p_max * c_col_max < 0.999999);
    if (std::abs(a.n_surface - b.n_surface) == 1 && a.n_bottom == b.n_bottom) {
      if (a.ok && b.ok && a.turns != b.turns) return false;
      if (!a.ok && !(a.z <= 0.0 && a.n_surface + a.n_bottom == max_bounces + 1)) return false;
      if (!b.ok && !(b.z <= 0.0 && b.n_surface + b.n_bottom == max_bounces + 1)) return false;
      const double z_hi = std::max(a.ok ? a.z : 0.0, b.ok ? b.z : 0.0);
      if (!(z_hi < z_query_min_)) return false;
      const RayEnd& pre = a.n_surface < b.n_surface ? a : b;
      const RayEnd& post = a.n_surface < b.n_surface ? b : a;
      if (!(pre.ok && pre.s < 0.0)) return false;
      if (post.ok && !(post.s > 0.0)) return false;
      if (no_col_turn) return true;
      if (!(z_hi < top_layer_h)) return false;
      const double c_seg_max = std::max(prof_.speed[0], prof_.speed[0] + prof_.gradient[0] * z_hi);
      return p_max * c_seg_max < 0.999999;
    }
    if (prof_.has_bottom && std::abs(a.n_bottom - b.n_bottom) == 1 && a.n_surface == b.n_surface) {
      if (a.ok && b.ok && a.turns != b.turns) return false;
      if (!a.ok && !(a.z >= prof_.bottom && a.n_surface + a.n_bottom == max_bounces + 1)) return false;
      if (!b.ok && !(b.z >= prof_.bottom && b.n_surface + b.n_bottom == max_bounces + 1)) return false;
      const double z_lo = std::min(a.ok ? a.z : prof_.bottom, b.ok ? b.z : prof_.bottom);
      if (!(z_lo > z_query_max_)) return false;
      const RayEnd& pre = a.n_bottom < b.n_bottom ? a : b;
      const RayEnd& post = a.n_bottom < b.n_bottom ? b : a;
      if (!(pre.ok && pre.s > 0.0)) return false;
      if (post.ok && !(post.s < 0.0)) return false;
      if (no_col_turn) return true;
      if (!(z_lo > prof_.depth[k_bot_idx - 1])) return false;
      const double c_seg_max = std::max(prof_.speed[k_bot_idx],
                                        prof_.speed[k_bot_idx] - prof_.gradient[k_bot_idx - 1] * (prof_.bottom - z_lo));
      return p_max * c_seg_max < 0.999999;
    }
    return false;
  };

  parallel_for_host(static_cast<std::int64_t>(n - 1), [&](std::int64_t u_idx) {
    const auto u = static_cast<std::size_t>(u_idx);
    std::vector<TaggedSegment>& local_out = pair_edges[u];
    PeriodicRay scratch_pr;
    PeriodicRay dyadic_rays[64];
    std::uint64_t dyadic_ready = 0;

    auto refine_exact = [&](auto& self, std::size_t k,
                            double la, double ca, const RayEnd& a,
                            double lb, double cb, const RayEnd& b,
                            int level) -> void {
      const bool same = a.ok && b.ok && a.n_surface == b.n_surface && a.n_bottom == b.n_bottom;
      if (same) {
        if (level > 0 && straddles_query_depth(a.z, b.z)) {
          local_out.push_back({static_cast<std::uint32_t>(k), {la, lb, a, b}});
        }
        return;
      }
      if (level >= 26 || !(a.ok || b.ok)) return;
      if (can_prune_fast(la, ca, a, lb, cb, b)) return;
      const double mid = 0.5 * (la + lb);
      const double cm = std::cos(mid);
      const RayEnd m = RayStepper(prof_, z_source_, c_source_, layer_down_, layer_up_, mid).to(ranges_[k], max_bounces);
      self(self, k, la, ca, a, mid, cm, m, level + 1);
      self(self, k, mid, cm, m, lb, cb, b, level + 1);
    };

    auto refine_pair = [&](auto& self, std::size_t k,
                           double la, double sa, double ca, const RayEnd& a,
                           double lb, double sb, double cb, const RayEnd& b,
                           int level, std::uint32_t tree_id) -> void {
      const bool same = a.ok && b.ok && a.n_surface == b.n_surface && a.n_bottom == b.n_bottom;
      if (same) {
        if (level > 0 && straddles_query_depth(a.z, b.z)) {
          const RayEnd a_ex = RayStepper(prof_, z_source_, c_source_, layer_down_, layer_up_, la).to(ranges_[k], max_bounces);
          const RayEnd b_ex = RayStepper(prof_, z_source_, c_source_, layer_down_, layer_up_, lb).to(ranges_[k], max_bounces);
          refine_exact(refine_exact, k, la, ca, a_ex, lb, cb, b_ex, level);
        }
        return;
      }
      if (level >= 26 || !(a.ok || b.ok)) return;
      if (can_prune_fast(la, ca, a, lb, cb, b)) return;
      if (level >= 22) {
        const RayEnd a_ex = RayStepper(prof_, z_source_, c_source_, layer_down_, layer_up_, la).to(ranges_[k], max_bounces);
        const RayEnd b_ex = RayStepper(prof_, z_source_, c_source_, layer_down_, layer_up_, lb).to(ranges_[k], max_bounces);
        refine_exact(refine_exact, k, la, ca, a_ex, lb, cb, b_ex, level);
        return;
      }

      const double mid = 0.5 * (la + lb);
      double sm = 0.0, cm = 0.0;
      RayEnd m;
      std::uint32_t left_id = 0, right_id = 0;
      if (tree_id > 0 && tree_id < 64) {
        const std::uint64_t bit = 1ULL << tree_id;
        PeriodicRay& dpr = dyadic_rays[tree_id];
        if ((dyadic_ready & bit) == 0) {
          const double vx = ca + cb;
          const double vy = sa + sb;
          const double inv_norm = 1.0 / std::sqrt(vx * vx + vy * vy);
          cm = vx * inv_norm;
          sm = vy * inv_norm;
          dpr.init(prof_, z_source_, c_source_, layer_down_, layer_up_, mid, sm, cm);
          dyadic_ready |= bit;
        } else {
          sm = dpr.sin_t;
          cm = dpr.cos_t;
        }
        m = dpr.eval(ranges_[k], max_bounces);
        if (2 * tree_id + 1 < 64) {
          left_id = 2 * tree_id;
          right_id = 2 * tree_id + 1;
        }
      } else {
        const double vx = ca + cb;
        const double vy = sa + sb;
        const double inv_norm = 1.0 / std::sqrt(vx * vx + vy * vy);
        cm = vx * inv_norm;
        sm = vy * inv_norm;
        scratch_pr.init(prof_, z_source_, c_source_, layer_down_, layer_up_, mid, sm, cm);
        m = scratch_pr.eval(ranges_[k], max_bounces);
      }
      self(self, k, la, sa, ca, a, mid, sm, cm, m, level + 1, left_id);
      self(self, k, mid, sm, cm, m, lb, sb, cb, b, level + 1, right_id);
    };

    const double la = launch_[u], lb = launch_[u + 1];
    const double sa = sin_fan[u], ca = cos_fan[u];
    const double sb = sin_fan[u + 1], cb = cos_fan[u + 1];
    for (std::size_t k = 0; k < n_r; ++k) {
      const RayEnd& ea = ends_[k * n + u];
      const RayEnd& eb = ends_[k * n + u + 1];
      if ((ea.ok || eb.ok) && !(ea.ok && eb.ok && ea.n_surface == eb.n_surface && ea.n_bottom == eb.n_bottom)) {
        refine_pair(refine_pair, k, la, sa, ca, ea, lb, sb, cb, eb, 0, 1U);
      }
    }
  });

  std::vector<std::size_t> counts(n_r, 0);
  for (std::size_t u = 0; u + 1 < n; ++u) {
    for (const TaggedSegment& ts : pair_edges[u]) ++counts[ts.i_range];
  }
  for (std::size_t k = 0; k < n_r; ++k) {
    if (counts[k] > 0) edges_[k].reserve(counts[k]);
  }
  for (std::size_t u = 0; u + 1 < n; ++u) {
    for (const TaggedSegment& ts : pair_edges[u]) edges_[ts.i_range].push_back(ts.seg);
  }
}

void RayFan::arrival(const Segment& seg, double r, double z, double c_r, double cap, std::vector<RayArrival>& out) const {
  const RayEnd &a = seg.a, &b = seg.b;
  const double fa = a.z - z, fb = b.z - z;
  if (!(fa == 0.0 || fa * fb < 0.0)) return;
  const double c_top = prof_.speed.front(), c_bot = prof_.speed.back();
  const double dz = b.z - a.z;
  const double u = dz != 0.0 ? -fa / dz : 0.0;
  // cubic Hermite in depth: dt/dz = s / c on the wavefront
  const double ma = a.s / prof_.c(a.z), mb = b.s / prof_.c(b.z);
  const double u2 = u * u, u3 = u2 * u;
  RayArrival q;
  q.time = (2.0 * u3 - 3.0 * u2 + 1.0) * a.time + (u3 - 2.0 * u2 + u) * dz * ma + (-2.0 * u3 + 3.0 * u2) * b.time + (u3 - u2) * dz * mb;
  const double dtheta = seg.launch_b - seg.launch_a;
  q.launch = seg.launch_a + u * dtheta;
  const double cos_launch = std::cos(q.launch);
  q.p = cos_launch / c_source_;
  q.s_end = a.s + u * (b.s - a.s);
  const double cos_r = std::clamp(q.p * c_r, 1e-6, 1.0);                    // Snell: cos(theta) = p c
  const double intensity = cos_launch / (r * std::max(std::abs(dz) / dtheta, 1e-12) * cos_r);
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
  const double c_r = prof_.c(z);
  const double slant = std::hypot(r, z - z_source_);
  const double cap = (clip_ / slant) * (clip_ / slant);
  for (std::int64_t i = 0; i + 1 < n_; ++i) {
    const RayEnd &a = e[i], &b = e[i + 1];
    if (!(a.ok && b.ok) || a.n_surface != b.n_surface || a.n_bottom != b.n_bottom) continue;
    const double fa = a.z - z, fb = b.z - z;
    if (!(fa == 0.0 || fa * fb < 0.0)) continue;
    const auto ui = static_cast<std::size_t>(i);
    arrival({launch_[ui], launch_[ui + 1], a, b}, r, z, c_r, cap, out);
  }
  for (const Segment& seg : edges_[i_range]) {
    const double fa = seg.a.z - z, fb = seg.b.z - z;
    if (!(fa == 0.0 || fa * fb < 0.0)) continue;
    arrival(seg, r, z, c_r, cap, out);
  }
}

// --- 2-D range-dependent ray tracer (section of speed(r, z), bathymetry(r), bottom(r)) --------------

namespace {

constexpr double kMaxSectionTheta = 1.4835298641951802;  // 85 deg

inline std::size_t lower_cell(const std::vector<double>& grid, double x) {
  const std::size_t n = grid.size();
  if (n <= 2 || x <= grid.front()) return 0;
  if (x >= grid.back()) return n - 2;
  const auto it = std::upper_bound(grid.begin(), grid.end(), x);
  const std::size_t idx = static_cast<std::size_t>(std::distance(grid.begin(), it));
  return std::min(idx - 1, n - 2);
}

inline void eval_section_cell(const RaySection2D& sec, double r, double z, std::size_t iz,
                              double& c_out, double& dcdr, double& dcdz, std::size_t hint = 0) {
  const std::size_t R = sec.range.size();
  const std::size_t Z = sec.depth.size();
  const double dz_cell = sec.depth[iz + 1] - sec.depth[iz];
  const double wz = (z - sec.depth[iz]) / dz_cell;
  if (R <= 1 || r <= sec.range.front() || r >= sec.range.back()) {
    const std::size_t ir = (R <= 1 || r <= sec.range.front()) ? 0 : (R - 1);
    const double c0 = sec.speed[ir * Z + iz];
    const double c1 = sec.speed[ir * Z + iz + 1];
    c_out = std::max(c0 + wz * (c1 - c0), 1.0);
    dcdr = 0.0;
    dcdz = (c1 - c0) / dz_cell;
    return;
  }
  const std::size_t ir = (r >= sec.range[hint] && r < sec.range[hint + 1]) ? hint : lower_cell(sec.range, r);
  const double dr_cell = sec.range[ir + 1] - sec.range[ir];
  const double wr = (r - sec.range[ir]) / dr_cell;
  const double c00 = sec.speed[ir * Z + iz];
  const double c01 = sec.speed[ir * Z + iz + 1];
  const double c10 = sec.speed[(ir + 1) * Z + iz];
  const double c11 = sec.speed[(ir + 1) * Z + iz + 1];
  const double c_lo = c00 + wr * (c10 - c00);
  const double c_hi = c01 + wr * (c11 - c01);
  c_out = std::max(c_lo + wz * (c_hi - c_lo), 1.0);
  dcdz = (c_hi - c_lo) / dz_cell;
  dcdr = ((c10 - c00) + wz * ((c11 - c01) - (c10 - c00))) / dr_cell;
}

inline double interp_1d_r(const std::vector<double>& grid, const std::vector<double>& vals, double r) {
  if (vals.empty()) return 0.0;
  if (vals.size() == 1 || r <= grid.front()) return vals.front();
  if (r >= grid.back()) return vals.back();
  const std::size_t ir = lower_cell(grid, r);
  const double dr = grid[ir + 1] - grid[ir];
  const double w = (dr > 0.0) ? ((r - grid[ir]) / dr) : 0.0;
  return vals[ir] + w * (vals[ir + 1] - vals[ir]);
}

}  // namespace

RaySection2D::RaySection2D(std::vector<double> range_m, std::vector<double> depth_m, std::vector<double> speed_mps,
                           std::vector<double> bathymetry_m, double default_water_depth_m,
                           std::vector<double> bottom_speed_mps, std::vector<double> bottom_density_rel,
                           std::vector<double> bottom_attenuation_db_wl, std::vector<double> bottom_shear_speed_mps,
                           std::vector<double> bottom_shear_attenuation_db_wl)
    : range(std::move(range_m)),
      depth(std::move(depth_m)),
      speed(std::move(speed_mps)),
      bottom_speed(std::move(bottom_speed_mps)),
      bottom_density(std::move(bottom_density_rel)),
      bottom_attenuation(std::move(bottom_attenuation_db_wl)),
      bottom_shear_speed(std::move(bottom_shear_speed_mps)),
      bottom_shear_attenuation(std::move(bottom_shear_attenuation_db_wl)),
      default_water_depth(default_water_depth_m) {
  if (range.empty()) throw std::invalid_argument("RaySection2D: range must not be empty");
  if (range.front() != 0.0 || !std::isfinite(range.front())) {
    throw std::invalid_argument("RaySection2D: range[0] must equal 0.0");
  }
  for (std::size_t i = 1; i < range.size(); ++i) {
    if (!std::isfinite(range[i]) || range[i] <= range[i - 1]) {
      throw std::invalid_argument("RaySection2D: range must be finite and strictly increasing");
    }
  }
  if (depth.size() < 2) throw std::invalid_argument("RaySection2D: depth needs two or more knots");
  for (std::size_t k = 0; k < depth.size(); ++k) {
    if (!std::isfinite(depth[k]) || (k > 0 && depth[k] <= depth[k - 1])) {
      throw std::invalid_argument("RaySection2D: depth must be finite and strictly increasing");
    }
  }
  if (speed.size() != range.size() * depth.size()) {
    throw std::invalid_argument("RaySection2D: speed size must equal range.size() * depth.size()");
  }
  for (double v : speed) {
    if (!(std::isfinite(v) && v > 0.0)) throw std::invalid_argument("RaySection2D: speeds must be positive and finite");
  }

  const bool have_default_wd = std::isfinite(default_water_depth) && default_water_depth > 0.0;
  if (!bathymetry_m.empty()) {
    if (bathymetry_m.size() != range.size()) {
      throw std::invalid_argument("RaySection2D: bathymetry size must equal range.size()");
    }
    bathymetry.resize(range.size());
    bool any_valid = false;
    bool all_valid = true;
    for (std::size_t ir = 0; ir < range.size(); ++ir) {
      double d = bathymetry_m[ir];
      if (!std::isfinite(d)) {
        d = have_default_wd ? default_water_depth : std::numeric_limits<double>::quiet_NaN();
      }
      if (!(std::isfinite(d) && d > 0.0)) {
        all_valid = false;
      } else {
        any_valid = true;
      }
      bathymetry[ir] = d;
    }
    if (any_valid && !all_valid) {
      throw std::invalid_argument("RaySection2D: bathymetry contains invalid/missing depth without water_depth fallback");
    }
    has_bottom = any_valid;
    if (has_bottom) {
      max_bottom = *std::max_element(bathymetry.begin(), bathymetry.end());
    } else {
      bathymetry.clear();
    }
  } else if (have_default_wd) {
    has_bottom = true;
    max_bottom = default_water_depth;
  }
  if (!has_bottom) {
    max_bottom = depth.back() + 20000.0;
  }

  if (!bottom_speed.empty() || !bottom_density.empty() || !bottom_attenuation.empty()) {
    if (bottom_speed.size() != range.size() || bottom_density.size() != range.size() ||
        (!bottom_attenuation.empty() && bottom_attenuation.size() != range.size()) ||
        (!bottom_shear_speed.empty() && bottom_shear_speed.size() != range.size()) ||
        (!bottom_shear_attenuation.empty() && bottom_shear_attenuation.size() != range.size())) {
      throw std::invalid_argument("RaySection2D: bottom_* vectors must match range.size()");
    }
    has_bottom_geo = true;
  }
}

bool RaySection2D::is_geometry_range_independent(double tol) const {
  if (empty()) return true;
  if (range.size() <= 1) return true;
  const std::size_t Z = depth.size();
  for (std::size_t ir = 1; ir < range.size(); ++ir) {
    for (std::size_t iz = 0; iz < Z; ++iz) {
      if (std::abs(speed[ir * Z + iz] - speed[iz]) > tol) return false;
    }
    if (!bathymetry.empty() && std::abs(bathymetry[ir] - bathymetry[0]) > tol) return false;
  }
  return true;
}

bool RaySection2D::is_range_independent(double tol) const {
  if (!is_geometry_range_independent(tol)) return false;
  if (!has_bottom_geo || range.size() <= 1) return true;
  for (std::size_t ir = 1; ir < range.size(); ++ir) {
    if (!bottom_speed.empty() && std::abs(bottom_speed[ir] - bottom_speed[0]) > tol) return false;
    if (!bottom_density.empty() && std::abs(bottom_density[ir] - bottom_density[0]) > tol) return false;
    if (!bottom_attenuation.empty() && std::abs(bottom_attenuation[ir] - bottom_attenuation[0]) > tol) return false;
    if (!bottom_shear_speed.empty() && std::abs(bottom_shear_speed[ir] - bottom_shear_speed[0]) > tol) return false;
    if (!bottom_shear_attenuation.empty() && std::abs(bottom_shear_attenuation[ir] - bottom_shear_attenuation[0]) > tol) {
      return false;
    }
  }
  return true;
}

RayProfile RaySection2D::to_ray_profile(std::size_t ir) const {
  const std::size_t Z = depth.size();
  const std::size_t r_idx = std::min(ir, range.size() - 1);
  std::vector<double> spd(Z);
  for (std::size_t iz = 0; iz < Z; ++iz) spd[iz] = speed[r_idx * Z + iz];
  double wd = 0.0;
  if (has_bottom) {
    wd = bathymetry.empty() ? default_water_depth : bathymetry[r_idx];
  }
  return RayProfile(depth, spd, wd);
}

void RaySection2D::eval(double r, double z, double& c_out, double& dcdr, double& dcdz) const {
  const std::size_t R = range.size();
  const std::size_t Z = depth.size();
  const std::size_t iz = lower_cell(depth, z);
  const double dz_cell = depth[iz + 1] - depth[iz];
  const double wz = (z - depth[iz]) / dz_cell;

  if (R <= 1 || r <= range.front() || r >= range.back()) {
    const std::size_t ir = (R <= 1 || r <= range.front()) ? 0 : (R - 1);
    const double c0 = speed[ir * Z + iz];
    const double c1 = speed[ir * Z + iz + 1];
    c_out = std::max(c0 + wz * (c1 - c0), 1.0);
    dcdr = 0.0;
    dcdz = (c1 - c0) / dz_cell;
    return;
  }

  const std::size_t ir = lower_cell(range, r);
  const double dr_cell = range[ir + 1] - range[ir];
  const double wr = (r - range[ir]) / dr_cell;
  const double c00 = speed[ir * Z + iz];
  const double c01 = speed[ir * Z + iz + 1];
  const double c10 = speed[(ir + 1) * Z + iz];
  const double c11 = speed[(ir + 1) * Z + iz + 1];
  const double c_lo = c00 + wr * (c10 - c00);
  const double c_hi = c01 + wr * (c11 - c01);
  c_out = std::max(c_lo + wz * (c_hi - c_lo), 1.0);
  dcdz = (c_hi - c_lo) / dz_cell;
  dcdr = ((c10 - c00) + wz * ((c11 - c01) - (c10 - c00))) / dr_cell;
}

double RaySection2D::c(double r, double z) const {
  double c_val = 0.0, dcdr = 0.0, dcdz = 0.0;
  eval(r, z, c_val, dcdr, dcdz);
  return c_val;
}

void RaySection2D::eval_bottom(double r, double& depth_b, double& slope) const {
  if (!has_bottom) {
    depth_b = max_bottom;
    slope = 0.0;
    return;
  }
  if (bathymetry.empty()) {
    depth_b = default_water_depth;
    slope = 0.0;
    return;
  }
  if (bathymetry.size() <= 1 || r <= range.front()) {
    depth_b = bathymetry.front();
    slope = 0.0;
    return;
  }
  if (r >= range.back()) {
    depth_b = bathymetry.back();
    slope = 0.0;
    return;
  }
  const std::size_t ir = lower_cell(range, r);
  const double dr = range[ir + 1] - range[ir];
  slope = (bathymetry[ir + 1] - bathymetry[ir]) / dr;
  depth_b = bathymetry[ir] + slope * (r - range[ir]);
}

double RaySection2D::bottom_at(double r) const {
  double db = 0.0, sl = 0.0;
  eval_bottom(r, db, sl);
  return db;
}

RayBottom RaySection2D::bottom_geo_at(double r, const RayBottom& fallback) const {
  if (!has_bottom_geo) return fallback;
  RayBottom out = fallback;
  const double spd = interp_1d_r(range, bottom_speed, r);
  const double den = interp_1d_r(range, bottom_density, r);
  if (std::isfinite(spd) && spd > 0.0 && std::isfinite(den) && den > 0.0) {
    out.given = true;
    out.speed = spd;
    out.density = den;
    out.attenuation = bottom_attenuation.empty() ? fallback.attenuation : interp_1d_r(range, bottom_attenuation, r);
    out.shear_speed = bottom_shear_speed.empty() ? fallback.shear_speed : interp_1d_r(range, bottom_shear_speed, r);
    out.shear_attenuation =
        bottom_shear_attenuation.empty() ? fallback.shear_attenuation : interp_1d_r(range, bottom_shear_attenuation, r);
  }
  return out;
}

SectionRayStepper::SectionRayStepper(const RaySection2D& sec, double z0, double launch, double max_step_m)
    : sec_(&sec), max_step_m_(max_step_m), z_(z0), theta_(launch) {
  if (sec.is_range_independent()) {
    use_1d_ = true;
    prof_1d_ = sec.to_ray_profile(0);
    stepper_1d_.emplace_back(prof_1d_, z0, launch);
    c_1d_bot_ = prof_1d_.speed.back();
    p_1d_ = stepper_1d_[0].p();
    return;
  }
  const double d0 = sec.has_bottom ? sec.bottom_at(0.0) : sec.max_bottom;
  if (z_ < 0.0 || (sec.has_bottom && z_ > d0) || std::abs(theta_) >= kMaxSectionTheta) {
    dead_ = true;
  }
}

SectionRayEnd SectionRayStepper::step_range(double r_end, double t_limit, bool stop_at_time, int max_bounces,
                                            std::int64_t& max_steps, bool keep_prefix) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  if (use_1d_) {
    const RayEnd end = stepper_1d_[0].to(r_end, max_bounces, max_steps);
    r_ = r_end;
    SectionRayEnd out;
    out.end = end;
    if (end.n_surface > 0) out.grazing_surface = std::acos(std::min(p_1d_ * prof_1d_.speed.front(), 1.0));
    if (end.n_bottom > 0) out.grazing_bottom = std::acos(std::min(p_1d_ * c_1d_bot_, 1.0));
    return out;
  }

  if (dead_) {
    SectionRayEnd out;
    out.end = {z_, nan_val, std::sin(theta_), ns_, nb_, turns_, false};
    out.grazing_surface = grazing_surf_;
    out.grazing_bottom = grazing_bot_;
    out.bottom_hits = bottom_hits_;
    return out;
  }

  std::int64_t steps = 0;
  const double h_cap = std::clamp(max_step_m_, 0.5, 25.0);
  while (steps < max_steps) {
    if (stop_at_time && t_ >= t_limit - 1e-12) break;
    if (!stop_at_time && r_ >= r_end - 1e-12) break;

    // Locate next range knot strictly ahead of r_.
    double r_knot = r_end;
    if (r_ < sec_->range.back()) {
      const auto it = std::upper_bound(sec_->range.begin(), sec_->range.end(), r_ + 1e-12);
      if (it != sec_->range.end()) r_knot = std::min(r_knot, *it);
    }
    const double rem = r_knot - r_;
    if (rem <= 1e-12) {
      r_ = r_knot;
      continue;
    }

    const std::size_t iz = lower_cell(sec_->depth, z_);
    const double dz_local = sec_->depth[iz + 1] - sec_->depth[iz];
    double d0 = 0.0, slope = 0.0;
    sec_->eval_bottom(r_, d0, slope);
    const double tan_abs = std::abs(std::tan(theta_));
    const double span = std::max(std::min(dz_local, sec_->has_bottom ? std::max(d0, 2.0) : dz_local), 1.0);
    const double h_z = (tan_abs > 1e-3) ? (0.5 * span / tan_abs) : h_cap;
    const double proposed = std::clamp(h_z, 0.25, h_cap);
    // Stopping at an output range can split an RK4 step and change every
    // later trial. Keep only steps a fresh, longer trace would take, including
    // those cut at a section knot. Finish the shortened tail on a copy.
    if (keep_prefix && r_knot == r_end && rem < proposed) {
      max_steps -= steps;
      auto tail = *this;
      return tail.to(r_end, max_bounces, max_steps);
    }
    const double h = std::min(rem, proposed);

    const std::size_t Z = sec_->depth.size();
    std::size_t iz_dir = iz;
    if (iz_dir > 0 && std::abs(z_ - sec_->depth[iz_dir]) <= 1e-12) {
      if (theta_ < 0.0) {
        --iz_dir;
      } else if (theta_ == 0.0) {
        double c_tmp = 0.0, dcdr_tmp = 0.0, dcdz_tmp = 0.0;
        eval_section_cell(*sec_, r_, z_, iz_dir - 1, c_tmp, dcdr_tmp, dcdz_tmp);
        if (dcdz_tmp > 0.0) --iz_dir;
      }
    } else if (theta_ > 0.0 && iz_dir + 1 < Z - 1 && std::abs(z_ - sec_->depth[iz_dir + 1]) <= 1e-12) {
      ++iz_dir;
    }

    double z1 = 0.0, th1 = 0.0, t1 = 0.0;
    // Every bisection below starts from this same state. Reuse the first RK4
    // derivative and the range cell, checking for the right-hand cell at a knot.
    const auto& sec = *sec_;
    const auto ir_step = lower_cell(sec.range, r_);
    auto rhs = [&](double rr, double zz, double angle, double& dz, double& dth, double& dt) {
      double c_val = 1500.0, dcdr = 0.0, dcdz = 0.0;
      eval_section_cell(sec, rr, zz, iz_dir, c_val, dcdr, dcdz, ir_step);
      const double ca = std::clamp(angle, -kMaxSectionTheta, kMaxSectionTheta);
      const double cos_a = std::cos(ca);
      const double tan_a = std::tan(ca);
      dz = tan_a;
      dth = (tan_a * dcdr - dcdz) / c_val;
      dt = 1.0 / (c_val * cos_a);
    };
    double dz1 = 0.0, dth1 = 0.0, dt1 = 0.0;
    rhs(r_, z_, theta_, dz1, dth1, dt1);
    auto integrate = [&](double h_trial, double& z_out, double& th_out, double& t_out) {
      const double r = r_, z = z_, th = theta_, t = t_;
      double dz2 = 0.0, dth2 = 0.0, dt2 = 0.0;
      double dz3 = 0.0, dth3 = 0.0, dt3 = 0.0;
      double dz4 = 0.0, dth4 = 0.0, dt4 = 0.0;
      rhs(r + 0.5 * h_trial, z + 0.5 * h_trial * dz1, th + 0.5 * h_trial * dth1, dz2, dth2, dt2);
      rhs(r + 0.5 * h_trial, z + 0.5 * h_trial * dz2, th + 0.5 * h_trial * dth2, dz3, dth3, dt3);
      rhs(r + h_trial, z + h_trial * dz3, th + h_trial * dth3, dz4, dth4, dt4);
      z_out = z + (h_trial / 6.0) * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4);
      th_out = th + (h_trial / 6.0) * (dth1 + 2.0 * dth2 + 2.0 * dth3 + dth4);
      t_out = t + (h_trial / 6.0) * (dt1 + 2.0 * dt2 + 2.0 * dt3 + dt4);
    };
    integrate(h, z1, th1, t1);
    if (std::abs(th1) >= kMaxSectionTheta) {
      dead_ = true;
      break;
    }

    // Slope is constant inside [r_, r_ + h] because h <= r_knot - r_.
    const double D0 = d0;
    const double D1 = sec_->has_bottom ? (d0 + slope * h) : sec_->max_bottom;

    double f_dk = 2.0;
    double z_dk = 0.0;
    bool dk_up = false;
    if (iz_dir + 1 < Z - 1 && z_ < sec_->depth[iz_dir + 1] - 1e-12 && z1 > sec_->depth[iz_dir + 1]) {
      z_dk = sec_->depth[iz_dir + 1];
      f_dk = (z_dk - z_) / (z1 - z_);
      dk_up = false;
    } else if (iz_dir > 0 && z_ > sec_->depth[iz_dir] + 1e-12 && z1 < sec_->depth[iz_dir]) {
      z_dk = sec_->depth[iz_dir];
      f_dk = (z_ - z_dk) / (z_ - z1);
      dk_up = true;
    }

    double f_surf = 2.0;
    if (z1 < 0.0) {
      f_surf = (z_ > 0.0) ? (z_ / (z_ - z1)) : 0.0;
    }
    double f_bot = 2.0;
    if (sec_->has_bottom && z1 > D1) {
      const double denom = (z1 - z_) - (D1 - D0);
      f_bot = (z_ < D0 && denom > 0.0) ? ((D0 - z_) / denom) : 0.0;
    }

    if (f_dk < 1.0 && f_dk > 1e-7 && f_dk < f_surf && f_dk < f_bot) {
      double f_lo = 0.0, f_hi = 1.0, f = 0.5;
      double zk = z_, thk = theta_, tk = t_;
      // On a transverse crossing, predict which dyadic interval the
      // original 21 halvings selected. Verify both ends with RK4. Fall
      // back to all halvings on a tangent, ambiguous root or missed bracket.
      constexpr int kDepthIterations = 22;
      constexpr double kDepthTolerance = 1e-11;
      bool bracketed = false;
      const double direction = dk_up ? -1.0 : 1.0;
      if (direction * theta_ > 0.01 && direction * th1 > 0.01) {
        integrate(f_dk * h, zk, thk, tk);
        const double slope_z = std::tan(thk);
        if (direction * slope_z > 0.01) {
          constexpr double bins = 1 << (kDepthIterations - 1);
          const double guess = f_dk - (zk - z_dk) / (h * slope_z);
          const double lo = std::floor(guess * bins) / bins;
          const double hi = lo + 1.0 / bins;
          if (lo >= 0. && hi <= 1.) {
            integrate(lo * h, zk, thk, tk);
            if (direction * (zk - z_dk) < -kDepthTolerance) {
              integrate(hi * h, zk, thk, tk);
              if (direction * (zk - z_dk) > kDepthTolerance) {
                f_lo = lo;
                f_hi = hi;
                bracketed = true;
              }
            }
          }
        }
      }
      for (int it = bracketed ? kDepthIterations - 1 : 0; it < kDepthIterations; ++it) {
        f = 0.5 * (f_lo + f_hi);
        integrate(f * h, zk, thk, tk);
        const double err = zk - z_dk;
        if (std::abs(err) < kDepthTolerance) break;
        if (dk_up) {
          if (err < 0.0) f_hi = f; else f_lo = f;
        } else {
          if (err > 0.0) f_hi = f; else f_lo = f;
        }
      }
      // The final trial already evaluated this step.
      const double hh = f * h;
      if (stop_at_time && tk >= t_limit) {
        double tl_lo = 0.0, tl_hi = f;
        for (int it = 0; it < 24; ++it) {
          const double tm = 0.5 * (tl_lo + tl_hi);
          double zm = 0.0, thm = 0.0, tim = 0.0;
          integrate(tm * h, zm, thm, tim);
          if (tim > t_limit) tl_hi = tm; else tl_lo = tm;
        }
        const double fm = 0.5 * (tl_lo + tl_hi);
        integrate(fm * h, z_, theta_, t_);
        r_ += fm * h;
        break;
      }
      if ((theta_ < 0.0 && thk > 0.0) || (theta_ > 0.0 && thk < 0.0) || (theta_ != 0.0 && thk == 0.0)) {
        ++turns_;
      }
      r_ += hh;
      z_ = z_dk;
      theta_ = thk;
      t_ = tk;
      ++steps;
      continue;
    }

    if (f_surf <= 1.0 || f_bot <= 1.0) {
      const bool hit_surf = (f_surf <= f_bot);
      double f_lo = 0.0, f_hi = 1.0;
      double f = 0.5;
      double z_hit = z_, th_hit = theta_, t_hit = t_;
      if ((hit_surf && z_ <= 0.0) || (!hit_surf && z_ >= D0)) {
        f = 0.0;
      } else {
        for (int it = 0; it < 24; ++it) {
          f = 0.5 * (f_lo + f_hi);
          const double hh = f * h;
          integrate(hh, z_hit, th_hit, t_hit);
          const double err = hit_surf ? z_hit : (z_hit - (D0 + slope * hh));
          if (std::abs(err) < 1e-11) break;
          if (hit_surf) {
            if (err < 0.0) f_hi = f; else f_lo = f;
          } else {
            if (err > 0.0) f_hi = f; else f_lo = f;
          }
        }
      }
      const double hh = f * h;

      if (stop_at_time && t_hit >= t_limit) {
        double tl_lo = 0.0, tl_hi = f;
        for (int it = 0; it < 24; ++it) {
          const double tm = 0.5 * (tl_lo + tl_hi);
          double zm = 0.0, thm = 0.0, tim = 0.0;
          integrate(tm * h, zm, thm, tim);
          if (tim > t_limit) tl_hi = tm; else tl_lo = tm;
        }
        const double fm = 0.5 * (tl_lo + tl_hi);
        integrate(fm * h, z_, theta_, t_);
        r_ += fm * h;
        break;
      }

      const double r_hit = r_ + hh;
      r_ = r_hit;
      t_ = t_hit;
      if (hit_surf) {
        z_ = 0.0;
        grazing_surf_ = std::abs(th_hit);
        theta_ = -th_hit;
        if (theta_ <= 0.0) theta_ = 1e-12;
        ++ns_;
      } else {
        const double alpha = std::atan(slope);
        const double graz = std::abs(th_hit - alpha);
        z_ = D0 + slope * hh;
        grazing_bot_ = graz;
        bottom_hits_.push_back({r_hit, graz});
        theta_ = 2.0 * alpha - th_hit;
        if (theta_ >= alpha) theta_ = alpha - 1e-12;
        ++nb_;
      }
      if (std::abs(theta_) >= kMaxSectionTheta || ns_ + nb_ > max_bounces) {
        dead_ = true;
        break;
      }
      ++steps;
      continue;
    }

    if (stop_at_time && t1 >= t_limit) {
      double f_lo = 0.0, f_hi = 1.0;
      for (int it = 0; it < 24; ++it) {
        const double fm = 0.5 * (f_lo + f_hi);
        double zm = 0.0, thm = 0.0, tim = 0.0;
        integrate(fm * h, zm, thm, tim);
        if (tim > t_limit) f_hi = fm; else f_lo = fm;
      }
      const double fm = 0.5 * (f_lo + f_hi);
      double z_e = 0.0, th_e = 0.0, t_e = 0.0;
      integrate(fm * h, z_e, th_e, t_e);
      if ((theta_ < 0.0 && th_e > 0.0) || (theta_ > 0.0 && th_e < 0.0) || (theta_ != 0.0 && th_e == 0.0)) {
        ++turns_;
      }
      r_ += fm * h;
      z_ = z_e;
      theta_ = th_e;
      t_ = t_e;
      break;
    }

    if ((theta_ < 0.0 && th1 > 0.0) || (theta_ > 0.0 && th1 < 0.0) || (theta_ != 0.0 && th1 == 0.0)) {
      ++turns_;
    }
    r_ += h;
    z_ = z1;
    theta_ = th1;
    t_ = t1;
    if (!sec_->has_bottom && z_ > sec_->max_bottom) {
      dead_ = true;
      break;
    }
    ++steps;
  }

  if (steps >= max_steps) dead_ = true;
  if (keep_prefix) max_steps -= steps;
  SectionRayEnd out;
  out.end = {z_, dead_ ? nan_val : t_, std::sin(theta_), ns_, nb_, turns_, !dead_};
  out.grazing_surface = grazing_surf_;
  out.grazing_bottom = grazing_bot_;
  out.bottom_hits = bottom_hits_;
  return out;
}

SectionRayEnd SectionRayStepper::to(double r_end, int max_bounces, std::int64_t max_steps) {
  return step_range(r_end, 0.0, false, max_bounces, max_steps);
}

SectionRayEnd SectionRayStepper::to_time(double t_end, int max_bounces, std::int64_t max_steps) {
  return step_range(1.0e9, t_end, true, max_bounces, max_steps);
}

SectionRayEnd ray_trace_section(const RaySection2D& sec, double z0, double launch, double r_end, int max_bounces,
                                double max_step_m) {
  return SectionRayStepper(sec, z0, launch, max_step_m).to(r_end, max_bounces);
}

RayEnd ray_depth_arcs_section_end(double receiver_depth, double elevation, double slant_range,
                                  const RaySection2D& sec, double sound_speed, double max_step_m) {
  if (sec.empty()) return {receiver_depth, 0.0, 0.0, 0, 0, 0, false};
  if (sec.is_geometry_range_independent()) {
    const double wd = sec.has_bottom ? (sec.bathymetry.empty() ? sec.default_water_depth : sec.bathymetry[0]) : 0.0;
    std::vector<double> spd(sec.depth.size());
    for (std::size_t k = 0; k < sec.depth.size(); ++k) spd[k] = sec.speed[k];
    return ray_depth_arcs_end(receiver_depth, elevation, slant_range, sec.depth, spd, wd, sound_speed);
  }
  const double c_ref = (std::isfinite(sound_speed) && sound_speed > 0.0) ? sound_speed : sec.c(0.0, receiver_depth);
  const double t_want = slant_range / c_ref;
  SectionRayStepper stepper(sec, receiver_depth, -elevation, max_step_m);
  return stepper.to_time(t_want).end;
}

double ray_depth_arcs_section(double receiver_depth, double elevation, double slant_range,
                              const RaySection2D& sec, double sound_speed, double max_step_m) {
  return ray_depth_arcs_section_end(receiver_depth, elevation, slant_range, sec, sound_speed, max_step_m).z;
}

bool ray_arrives_section(const RaySection2D& sec, double receiver_depth, double elevation, double slant_range,
                         int max_bounces, double max_depth, double max_step_m) {
  if (sec.empty()) return false;
  if (sec.is_geometry_range_independent()) {
    return ray_arrives(sec.to_ray_profile(0), receiver_depth, elevation, slant_range, max_bounces, max_depth);
  }
  const SectionRayEnd out =
      SectionRayStepper(sec, receiver_depth, -elevation, max_step_m)
          .to(std::max(slant_range * std::cos(elevation), 1.0), max_bounces);
  return out.end.ok && out.end.n_surface + out.end.n_bottom <= max_bounces && out.end.z <= max_depth;
}

SectionRayFan::SectionRayFan(const RaySection2D& sec, double z_source, const std::vector<double>& ranges,
                             double max_angle, std::int64_t n, int max_bounces, double caustic_clip,
                             const RayBottom& fallback_bottom, double max_step_m)
    : sec_(sec),
      fallback_bottom_(fallback_bottom),
      max_step_m_(max_step_m),
      z_source_(z_source),
      c_source_(sec.c(0.0, z_source)),
      clip_(caustic_clip),
      n_(std::max<std::int64_t>(n, 2)),
      ranges_(ranges) {
  const double dtheta = 2.0 * max_angle / static_cast<double>(n_);
  launch_.resize(static_cast<std::size_t>(n_));
  for (std::int64_t i = 0; i < n_; ++i) launch_[static_cast<std::size_t>(i)] = -max_angle + (static_cast<double>(i) + 0.5) * dtheta;
  if (sec_.is_range_independent()) {
    use_1d_ = true;
    fan_1d_.emplace_back(sec_.to_ray_profile(0), z_source_, ranges_, launch_, max_bounces, clip_);
    return;
  }
  shoot(max_bounces);
}

SectionRayFan::SectionRayFan(const RaySection2D& sec, double z_source, const std::vector<double>& ranges,
                             const std::vector<double>& launches, int max_bounces, double caustic_clip,
                             const RayBottom& fallback_bottom, double max_step_m)
    : sec_(sec),
      fallback_bottom_(fallback_bottom),
      max_step_m_(max_step_m),
      z_source_(z_source),
      c_source_(sec.c(0.0, z_source)),
      clip_(caustic_clip),
      n_(static_cast<std::int64_t>(launches.size())),
      ranges_(ranges),
      launch_(launches) {
  if (n_ < 2) throw std::invalid_argument("SectionRayFan: needs two or more launch angles");
  if (sec_.is_range_independent()) {
    use_1d_ = true;
    fan_1d_.emplace_back(sec_.to_ray_profile(0), z_source_, ranges_, launch_, max_bounces, clip_);
    return;
  }
  shoot(max_bounces);
}

SectionRayFan::SectionRayFan(const RaySection2D& sec, double z_source, const std::vector<double>& ranges,
                             const std::vector<double>& launches, int max_bounces,
                             const std::vector<double>& query_depths, double caustic_clip,
                             const RayBottom& fallback_bottom, double max_step_m)
    : sec_(sec),
      fallback_bottom_(fallback_bottom),
      max_step_m_(max_step_m),
      z_source_(z_source),
      c_source_(sec.c(0.0, z_source)),
      clip_(caustic_clip),
      n_(static_cast<std::int64_t>(launches.size())),
      ranges_(ranges),
      launch_(launches) {
  if (n_ < 2) throw std::invalid_argument("SectionRayFan: needs two or more launch angles");
  for (double z : query_depths) {
    if (std::isfinite(z)) query_depths_.push_back(z);
  }
  if (!query_depths_.empty()) {
    std::sort(query_depths_.begin(), query_depths_.end());
    query_depths_.erase(std::unique(query_depths_.begin(), query_depths_.end()), query_depths_.end());
    has_query_filter_ = true;
    z_query_min_ = query_depths_.front();
    z_query_max_ = query_depths_.back();
  }
  if (sec_.is_range_independent()) {
    use_1d_ = true;
    if (has_query_filter_) {
      fan_1d_.emplace_back(sec_.to_ray_profile(0), z_source_, ranges_, launch_, max_bounces, query_depths_, clip_);
    } else {
      fan_1d_.emplace_back(sec_.to_ray_profile(0), z_source_, ranges_, launch_, max_bounces, clip_);
    }
    return;
  }
  shoot(max_bounces);
}

bool SectionRayFan::straddles_query_depth(double za, double zb) const {
  if (!has_query_filter_) return true;
  const double z_lo = std::min(za, zb), z_hi = std::max(za, zb);
  if (z_hi < z_query_min_ || z_lo > z_query_max_) return false;
  for (double z : query_depths_) {
    const double fa = za - z, fb = zb - z;
    if (fa == 0.0 || fa * fb < 0.0) return true;
  }
  return false;
}

void SectionRayFan::shoot(int max_bounces) {
  const auto n = static_cast<std::size_t>(n_);
  const std::size_t n_r = ranges_.size();
  ends_.resize(n_r * n);
  edges_.assign(n_r, {});
  if (n_r == 0) return;

  parallel_for_host(static_cast<std::int64_t>(n), [&](std::int64_t u_idx) {
    const auto u = static_cast<std::size_t>(u_idx);
    SectionRayStepper ray(sec_, z_source_, launch_[u], max_step_m_);
    for (std::size_t k = 0; k < n_r; ++k) ends_[k * n + u] = ray.to(ranges_[k], max_bounces);
  });

  if (n < 2) return;

  struct TaggedSegment {
    std::uint32_t i_range;
    Segment seg;
  };
  std::vector<std::vector<TaggedSegment>> pair_edges(n - 1);

  parallel_for_host(static_cast<std::int64_t>(n - 1), [&](std::int64_t u_idx) {
    const auto u = static_cast<std::size_t>(u_idx);
    std::vector<TaggedSegment>& local_out = pair_edges[u];

    // Neighbouring ranges often bisect the same launch pair at the same
    // angle. One slot per level bounds storage independently of range count.
    // Slots belong to this pair alone and disappear before the next pair.
    constexpr int kLevels = 22;
    struct Prefix {
      double launch;
      double last_range;
      SectionRayStepper ray;
      std::int64_t remaining = SectionRayStepper::kDefaultMaxSteps;
    };
    std::array<std::optional<Prefix>, kLevels> prefixes;
    auto trial = [&](double mid, double r, int level) {
      if (n_r == 1) return SectionRayStepper(sec_, z_source_, mid, max_step_m_).to(r, max_bounces);
      auto& slot = prefixes[static_cast<std::size_t>(level)];
      if (!slot || slot->launch != mid || r < slot->last_range) {
        slot.emplace(Prefix{mid, r, SectionRayStepper(sec_, z_source_, mid, max_step_m_)});
      }
      slot->last_range = r;
      return slot->ray.step_range(r, 0.0, false, max_bounces, slot->remaining, true);
    };
    auto refine = [&](auto& self, std::size_t k, double la, const SectionRayEnd& a,
                      double lb, const SectionRayEnd& b, int level) -> void {
      const bool same = a.end.ok && b.end.ok && a.end.n_surface == b.end.n_surface && a.end.n_bottom == b.end.n_bottom;
      if (same) {
        if (level > 0 && straddles_query_depth(a.end.z, b.end.z)) {
          local_out.push_back({static_cast<std::uint32_t>(k), {la, lb, a, b}});
        }
        return;
      }
      if (level >= kLevels || !(a.end.ok || b.end.ok)) return;
      const double mid = 0.5 * (la + lb);
      const SectionRayEnd rm = trial(mid, ranges_[k], level);
      self(self, k, la, a, mid, rm, level + 1);
      self(self, k, mid, rm, lb, b, level + 1);
    };

    for (std::size_t k = 0; k < n_r; ++k) {
      const SectionRayEnd& a = ends_[k * n + u];
      const SectionRayEnd& b = ends_[k * n + u + 1];
      const bool same = a.end.ok && b.end.ok && a.end.n_surface == b.end.n_surface && a.end.n_bottom == b.end.n_bottom;
      if (!same && (a.end.ok || b.end.ok)) {
        refine(refine, k, launch_[u], a, launch_[u + 1], b, 0);
      }
    }
  });

  for (const auto& chunk : pair_edges) {
    for (const TaggedSegment& ts : chunk) edges_[ts.i_range].push_back(ts.seg);
  }
}

void SectionRayFan::arrival(const Segment& seg, double r, double z, double cap, std::vector<RayArrival>& out) const {
  const double dz = seg.b.end.z - seg.a.end.z;
  const double u = (std::abs(dz) > 1e-12) ? ((z - seg.a.end.z) / dz) : 0.5;
  const double c_r = sec_.c(r, z);
  const double df0 = seg.a.end.s / sec_.c(r, seg.a.end.z);
  const double df1 = seg.b.end.s / sec_.c(r, seg.b.end.z);
  const double u2 = u * u, u3 = u2 * u;
  const double time = (2.0 * u3 - 3.0 * u2 + 1.0) * seg.a.end.time + (u3 - 2.0 * u2 + u) * dz * df0 +
                      (-2.0 * u3 + 3.0 * u2) * seg.b.end.time + (u3 - u2) * dz * df1;
  const double launch = seg.launch_a + u * (seg.launch_b - seg.launch_a);
  const double s_end = std::clamp(seg.a.end.s + u * (seg.b.end.s - seg.a.end.s), -1.0, 1.0);
  const double cos_r = std::max(std::sqrt(std::max(1.0 - s_end * s_end, 0.0)), 1e-6);
  const double p = cos_r / c_r;
  const double dz_dth = std::abs(dz) / std::max(std::abs(seg.launch_b - seg.launch_a), 1e-15);
  const double intensity = std::cos(launch) / (std::max(r, 1e-6) * std::max(dz_dth, 1e-12) * cos_r);
  const bool caustic = intensity > cap;
  const double amp = std::sqrt(std::min(intensity, cap) * c_r / c_source_);
  const double gs = seg.a.end.n_surface ? (seg.a.grazing_surface + u * (seg.b.grazing_surface - seg.a.grazing_surface)) : 0.0;
  const double gb = seg.a.end.n_bottom ? (seg.a.grazing_bottom + u * (seg.b.grazing_bottom - seg.a.grazing_bottom)) : 0.0;

  RayArrival arr;
  arr.time = time;
  arr.p = p;
  arr.launch = launch;
  arr.s_end = s_end;
  arr.amplitude = amp;
  arr.grazing_surface = gs;
  arr.grazing_bottom = gb;
  arr.n_surface = seg.a.end.n_surface;
  arr.n_bottom = seg.a.end.n_bottom;
  arr.caustic = caustic;
  if (arr.n_bottom > 0 && (sec_.has_bottom_geo || fallback_bottom_.given) &&
      seg.a.bottom_hits.size() == static_cast<std::size_t>(arr.n_bottom) &&
      seg.b.bottom_hits.size() == static_cast<std::size_t>(arr.n_bottom)) {
    std::complex<double> prod(1.0, 0.0);
    bool any_given = false;
    for (int bi = 0; bi < arr.n_bottom; ++bi) {
      const double r_hit = seg.a.bottom_hits[bi].range + u * (seg.b.bottom_hits[bi].range - seg.a.bottom_hits[bi].range);
      const double g_hit = std::clamp(
          seg.a.bottom_hits[bi].grazing + u * (seg.b.bottom_hits[bi].grazing - seg.a.bottom_hits[bi].grazing),
          1e-6, kPi * 0.5);
      const RayBottom bgeo = sec_.bottom_geo_at(r_hit, fallback_bottom_);
      if (bgeo.given) {
        any_given = true;
        const double cw = sec_.c(r_hit, sec_.bottom_at(r_hit));
        prod *= rayleigh_reflection(g_hit, cw, bgeo.speed, bgeo.density, bgeo.attenuation,
                                    bgeo.shear_speed, bgeo.shear_attenuation);
      }
    }
    if (any_given) {
      arr.has_bottom_refl = true;
      arr.bottom_refl = prod;
    }
  }
  out.push_back(arr);
}

void SectionRayFan::arrivals(std::size_t i_range, double z, std::vector<RayArrival>& out) const {
  if (use_1d_) {
    fan_1d_[0].arrivals(i_range, z, out);
    return;
  }
  const double r = ranges_[i_range];
  const double slant = std::hypot(r, z - z_source_);
  const double cap = (clip_ / std::max(slant, 1e-6)) * (clip_ / std::max(slant, 1e-6));
  const auto n = static_cast<std::size_t>(n_);
  const std::size_t base = i_range * n;

  std::size_t i_edge = 0;
  const std::vector<Segment>& edges = edges_[i_range];
  for (std::size_t u = 0; u + 1 < n; ++u) {
    const SectionRayEnd& a = ends_[base + u];
    const SectionRayEnd& b = ends_[base + u + 1];
    if (a.end.ok && b.end.ok && a.end.n_surface == b.end.n_surface && a.end.n_bottom == b.end.n_bottom) {
      if ((a.end.z - z) * (b.end.z - z) <= 0.0) {
        arrival({launch_[u], launch_[u + 1], a, b}, r, z, cap, out);
      }
    } else {
      const double la = launch_[u], lb = launch_[u + 1];
      while (i_edge < edges.size() && edges[i_edge].launch_b <= lb + 1e-12) {
        const Segment& s = edges[i_edge++];
        if (s.launch_a >= la - 1e-12 && (s.a.end.z - z) * (s.b.end.z - z) <= 0.0) {
          arrival(s, r, z, cap, out);
        }
      }
    }
  }
}

}  // namespace sonar::live
