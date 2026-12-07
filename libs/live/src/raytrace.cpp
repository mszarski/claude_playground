// Rays through a layered profile (raytrace.hpp). Mirrors python/gpusonar/raytrace.py statement by
// statement where the two do the same thing (RayProfile, RayStepper, ray_depth_arcs, eigenrays);
// tests/python/test_raytrace_cpp.py holds them together. RayFan is this file's own.
#include "sonar/live/raytrace.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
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
  std::vector<PeriodicRay> base_rays(n);
  parallel_for_host(static_cast<std::int64_t>(n), [&](std::int64_t u_idx) {
    const auto u = static_cast<std::size_t>(u_idx);
    const double ang = launch_[u];
    const double sa = std::sin(ang);
    const double ca = std::cos(ang);
    sin_fan[u] = sa;
    cos_fan[u] = ca;
    PeriodicRay& pr = base_rays[u];
    pr.init(prof_, z_source_, c_source_, layer_down_, layer_up_, ang, sa, ca);
    if (pr.fast_ok) {
      for (std::size_t k = 0; k < n_r; ++k) ends_[k * n + u] = pr.eval(ranges_[k], max_bounces);
    } else {
      RayStepper ray(prof_, z_source_, c_source_, layer_down_, layer_up_, ang);
      for (std::size_t k = 0; k < n_r; ++k) ends_[k * n + u] = ray.to(ranges_[k], max_bounces);
    }
  });

  if (n < 2) return;

  struct TaggedSegment {
    std::uint32_t i_range;
    Segment seg;
  };

  std::vector<std::vector<TaggedSegment>> pair_edges(n - 1);
  const bool multi_layer = prof_.depth.size() >= 2;
  const std::size_t k_bot_idx = multi_layer ? (prof_.depth.size() - 1) : 0;
  const double c_col_max = multi_layer ? *std::max_element(prof_.speed.begin(), prof_.speed.end()) : 0.0;
  const double top_layer_h = multi_layer ? prof_.depth[1] : 0.0;
  const double bot_layer_h = (multi_layer && prof_.has_bottom) ? (prof_.bottom - prof_.depth[k_bot_idx - 1]) : 0.0;
  const double d_q_top = multi_layer ? std::min(z_query_min_, 0.5 * top_layer_h) : 0.0;
  const double d_q_bot = (multi_layer && prof_.has_bottom) ? std::min(prof_.bottom - z_query_max_, 0.5 * bot_layer_h) : 0.0;
  const double hi_t_top = multi_layer ? std::min(std::max(2.0 * d_q_top, 0.08), 0.35 * top_layer_h) : 0.0;
  const double hi_t_bot = (multi_layer && prof_.has_bottom)
                              ? std::min(std::max(2.0 * d_q_bot, 0.08), 0.35 * bot_layer_h)
                              : 0.0;

  auto two_bracket_secant_w = [](double da, double db, double dq, double hi_t) -> double {
    const double span = da + db;
    const double hi_band = 1.5 * hi_t;
    double w = 0.5;
    if (da > hi_band || db > hi_band) {
      if (da >= db) {
        w = (da - hi_t) / span;
      } else {
        w = (da + hi_t) / span;
      }
    } else if (da >= dq) {
      w = (da - 0.30 * dq) / span;
    } else {
      w = (da + 0.30 * dq) / span;
    }
    return std::clamp(w, 1.0e-7, 1.0 - 1.0e-7);
  };

  auto can_prune_fast = [&](double la, double ca, const RayEnd& a,
                            double lb, double cb, const RayEnd& b) -> bool {
    if (!has_query_filter_ || !multi_layer || !(la * lb > 0.0)) return false;
    if (std::abs(a.n_surface - b.n_surface) == 1 && a.n_bottom == b.n_bottom) {
      if (a.ok && b.ok && a.turns != b.turns) return false;
      if (!a.ok && !(a.z <= 0.0 && a.n_surface + a.n_bottom == max_bounces + 1)) return false;
      if (!b.ok && !(b.z <= 0.0 && b.n_surface + b.n_bottom == max_bounces + 1)) return false;
      const double z_hi = std::max(a.ok ? a.z : 0.0, b.ok ? b.z : 0.0);
      if (!(z_hi < z_query_min_ && z_hi < top_layer_h)) return false;
      const RayEnd& pre = a.n_surface < b.n_surface ? a : b;
      const RayEnd& post = a.n_surface < b.n_surface ? b : a;
      if (!(pre.ok && pre.s < 0.0)) return false;
      if (post.ok && !(post.s > 0.0)) return false;
      const double p_max = std::max(ca, cb) / c_source_;
      const double c_seg_max = std::max(prof_.speed[0], prof_.speed[0] + prof_.gradient[0] * z_hi);
      return p_max * c_seg_max < 0.999999;
    }
    if (prof_.has_bottom && std::abs(a.n_bottom - b.n_bottom) == 1 && a.n_surface == b.n_surface) {
      if (a.ok && b.ok && a.turns != b.turns) return false;
      if (!a.ok && !(a.z >= prof_.bottom && a.n_surface + a.n_bottom == max_bounces + 1)) return false;
      if (!b.ok && !(b.z >= prof_.bottom && b.n_surface + b.n_bottom == max_bounces + 1)) return false;
      const double z_lo = std::min(a.ok ? a.z : prof_.bottom, b.ok ? b.z : prof_.bottom);
      if (!(z_lo > z_query_max_ && z_lo > prof_.depth[k_bot_idx - 1])) return false;
      const RayEnd& pre = a.n_bottom < b.n_bottom ? a : b;
      const RayEnd& post = a.n_bottom < b.n_bottom ? b : a;
      if (!(pre.ok && pre.s > 0.0)) return false;
      if (post.ok && !(post.s < 0.0)) return false;
      const double p_max = std::max(ca, cb) / c_source_;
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
    PeriodicRay dyadic_rays[16];
    std::uint32_t dyadic_ready = 0;

    auto refine_pair = [&](auto& self, std::size_t k,
                           double la, double sa, double ca, const RayEnd& a,
                           double lb, double sb, double cb, const RayEnd& b,
                           int level, std::uint32_t tree_id) -> void {
      const bool same = a.ok && b.ok && a.n_surface == b.n_surface && a.n_bottom == b.n_bottom;
      if (same) {
        if (level > 0 && straddles_query_depth(a.z, b.z)) {
          local_out.push_back({static_cast<std::uint32_t>(k), {la, lb, a, b}});
        }
        return;
      }
      if (level >= 26 || !(a.ok || b.ok)) return;
      if (can_prune_fast(la, ca, a, lb, cb, b)) return;

      double mid = 0.5 * (la + lb);
      double sm = 0.0, cm = 0.0;
      bool use_secant = false;

      if (has_query_filter_ && multi_layer && (level % 8 != 7) && a.ok && b.ok && a.turns == b.turns && (la * lb > 0.0)) {
        const double p_max = std::max(ca, cb) / c_source_;
        const bool no_col_turn = (a.turns == 0) && (p_max * c_col_max < 0.999999);
        if (d_q_top > 0.0 && std::abs(a.n_surface - b.n_surface) == 1 && a.n_bottom == b.n_bottom &&
            (a.z + b.z) > 0.0) {
          const double z_hi = std::max(a.z, b.z);
          const bool seg_ok = no_col_turn ||
                              (z_hi < top_layer_h &&
                               (p_max * std::max(prof_.speed[0], prof_.speed[0] + prof_.gradient[0] * z_hi) < 0.999999));
          if (seg_ok) {
            const RayEnd& pre = a.n_surface < b.n_surface ? a : b;
            const RayEnd& post = a.n_surface < b.n_surface ? b : a;
            if (pre.s < 0.0 && post.s > 0.0) {
              const double w = two_bracket_secant_w(a.z, b.z, d_q_top, hi_t_top);
              mid = la + w * (lb - la);
              use_secant = true;
            }
          }
        } else if (prof_.has_bottom && d_q_bot > 0.0 && std::abs(a.n_bottom - b.n_bottom) == 1 &&
                   a.n_surface == b.n_surface) {
          const double da = prof_.bottom - a.z;
          const double db = prof_.bottom - b.z;
          const double z_lo = std::min(a.z, b.z);
          const bool seg_ok = no_col_turn ||
                              (z_lo > prof_.depth[k_bot_idx - 1] &&
                               (p_max * std::max(prof_.speed[k_bot_idx],
                                                 prof_.speed[k_bot_idx] -
                                                     prof_.gradient[k_bot_idx - 1] * (prof_.bottom - z_lo)) <
                                0.999999));
          if (seg_ok && (da + db) > 0.0) {
            const RayEnd& pre = a.n_bottom < b.n_bottom ? a : b;
            const RayEnd& post = a.n_bottom < b.n_bottom ? b : a;
            if (pre.s > 0.0 && post.s < 0.0) {
              const double w = two_bracket_secant_w(da, db, d_q_bot, hi_t_bot);
              mid = la + w * (lb - la);
              use_secant = true;
            }
          }
        }
      }

      RayEnd m;
      std::uint32_t left_id = 0, right_id = 0;
      if (!use_secant && tree_id > 0 && tree_id < 16) {
        const std::uint32_t bit = 1U << tree_id;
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
        if (2 * tree_id + 1 < 16) {
          left_id = 2 * tree_id;
          right_id = 2 * tree_id + 1;
        }
      } else {
        if (use_secant) {
          const double d = mid - la;
          if (std::abs(d) <= 0.05) {
            const double d2 = d * d;
            const double cd_rot = 1.0 - 0.5 * d2 * (1.0 - (1.0 / 12.0) * d2 * (1.0 - (1.0 / 30.0) * d2));
            const double sd_rot = d * (1.0 - (1.0 / 6.0) * d2 * (1.0 - 0.05 * d2 * (1.0 - (1.0 / 42.0) * d2)));
            cm = ca * cd_rot - sa * sd_rot;
            sm = sa * cd_rot + ca * sd_rot;
          } else {
            sm = std::sin(mid);
            cm = std::cos(mid);
          }
        } else {
          const double vx = ca + cb;
          const double vy = sa + sb;
          const double inv_norm = 1.0 / std::sqrt(vx * vx + vy * vy);
          cm = vx * inv_norm;
          sm = vy * inv_norm;
        }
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

}  // namespace sonar::live
