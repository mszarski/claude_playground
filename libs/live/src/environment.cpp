#include "sonar/live/environment.hpp"

#include "sonar/live/raytrace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "sonar/live/elevation.hpp"

namespace sonar::live {
namespace {

constexpr double kNoClaim = 1e9;   // a sigma no rung claims: the prior decides
constexpr double kTiltFraction = 0.05;   // the part of the profile's error the sensitivity is measured with

// Where the value after "key": starts and ends in `extra`; false when the key is not there.
bool value_span(const std::string& extra, const std::string& key, std::size_t& key_at, std::size_t& first, std::size_t& last) {
  const std::string k = "\"" + key + "\"";
  key_at = extra.find(k);
  if (key_at == std::string::npos) return false;
  const auto colon = extra.find(':', key_at + k.size());
  if (colon == std::string::npos) return false;
  first = extra.find_first_not_of(" \t\n", colon + 1);
  if (first == std::string::npos) return false;
  int depth = 0;
  bool quoted = false;
  for (last = first; last < extra.size(); ++last) {
    const char ch = extra[last];
    if (quoted) {
      if (ch == '\\') ++last;
      else if (ch == '"') quoted = false;
    } else if (ch == '"') quoted = true;
    else if (ch == '[' || ch == '{') ++depth;
    else if (ch == ']' || ch == '}') {
      if (depth == 0) break;
      --depth;
    } else if (ch == ',' && depth == 0) break;
  }
  return true;
}

double interp(const std::vector<double>& x, const std::vector<double>& y, double at) {   // numpy.interp
  if (at <= x.front()) return y.front();
  if (at >= x.back()) return y.back();
  const auto hi = static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), at) - x.begin());
  const double w = (at - x[hi - 1]) / (x[hi] - x[hi - 1]);
  return y[hi - 1] + w * (y[hi] - y[hi - 1]);
}

}  // namespace

double extra_number(const std::string& extra, const std::string& key, double fallback) {
  std::size_t key_at, first, last;
  if (!value_span(extra, key, key_at, first, last)) return fallback;
  char* end = nullptr;
  const double v = std::strtod(extra.c_str() + first, &end);
  return end == extra.c_str() + first ? fallback : v;
}

std::vector<std::vector<double>> extra_rows(const std::string& extra, const std::string& key, std::size_t width) {
  std::vector<std::vector<double>> rows;
  std::size_t key_at, first, last;
  if (!value_span(extra, key, key_at, first, last) || extra[first] != '[') return rows;
  std::vector<double> row;
  for (std::size_t i = first + 1; i < last; ++i) {
    const char ch = extra[i];
    if (ch == '[') row.clear();
    else if (ch == ']') {
      if (row.size() == width) rows.push_back(row);
      row.clear();
    } else if (ch == '-' || ch == '+' || ch == '.' || (ch >= '0' && ch <= '9') || ch == 'N' || ch == 'n') {
      char* end = nullptr;
      const double v = std::strtod(extra.c_str() + i, &end);
      if (end == extra.c_str() + i) continue;        // "null": not a number
      row.push_back(v);
      i = static_cast<std::size_t>(end - extra.c_str()) - 1;
    }
  }
  return rows;
}

void extra_set(std::string& extra, const std::string& key, const std::string& value) {
  std::size_t key_at, first, last;
  if (value_span(extra, key, key_at, first, last)) {
    extra.replace(first, last - first, value);
    return;
  }
  const std::string item = "\"" + key + "\": " + value;
  const auto brace = extra.find('{');
  if (extra.empty() || brace == std::string::npos) {
    extra = "{" + item + "}";
    return;
  }
  const bool empty_object = extra.find_first_not_of(" \t\n", brace + 1) == extra.find('}');
  extra.insert(brace + 1, item + (empty_object ? "" : ", "));
}

WaterDepth WaterDepthTracker::update(std::int64_t time_ns, double x, double y, double depth, double altitude, bool lock, double altitude_sigma,
                                     double depth_sigma) {
  WaterDepth out;
  if (!opt_.from_altitude) return out;
  const bool valid = lock && std::isfinite(altitude) && altitude > 0.0 && std::isfinite(depth) &&
                     (opt_.max_altitude_m <= 0.0 || altitude <= opt_.max_altitude_m);
  if (valid) {
    const double sa = std::isfinite(altitude_sigma) ? altitude_sigma : opt_.altitude_sigma_m;
    const double sd = std::isfinite(depth_sigma) ? depth_sigma : opt_.depth_sigma_m;
    have_ = true;
    time_ns_ = time_ns;
    x_ = x;
    y_ = y;
    depth_ = depth + altitude + opt_.dvl_offset_m;
    sigma_ = std::hypot(sa, sd);
    out.depth = depth_;
    out.sigma = sigma_;
    return out;
  }
  if (!have_) return out;
  // No bottom lock: the last value, less certain the longer and the further it is carried.
  const double held = static_cast<double>(time_ns - time_ns_) * 1e-9;
  if (held < 0.0 || held > opt_.hold_s) return out;
  const double moved = std::hypot(x - x_, y - y_);
  out.depth = depth_;
  out.sigma = std::sqrt(sigma_ * sigma_ + std::pow(opt_.hold_sigma_m_per_s * held, 2) + std::pow(opt_.hold_sigma_m_per_m * moved, 2));
  out.held = true;
  out.held_s = held;
  return out;
}

void family_profile(const ProfileOptions& o, double own, double c_own, double bottom, std::vector<double>& depth, std::vector<double>& speed) {
  depth.clear();
  speed.clear();
  if (o.family == "isothermal") {
    if (!std::isfinite(o.family_gradient)) throw std::invalid_argument("elevation.profile.family: isothermal needs gradient_per_s");
    depth = {0.0, bottom};
    speed = {c_own - o.family_gradient * own, c_own + o.family_gradient * (bottom - own)};
  } else if (o.family == "mixed_layer") {
    if (!(std::isfinite(o.family_gradient) && std::isfinite(o.layer_depth) && std::isfinite(o.thermocline_gradient) &&
          std::isfinite(o.thermocline_thickness)) || o.layer_depth <= 0.0 || o.thermocline_thickness <= 0.0) {
      throw std::invalid_argument("elevation.profile.family: mixed_layer needs gradient_per_s, layer_depth_m, thermocline_gradient_per_s "
                                  "and thermocline_thickness_m");
    }
    const double d = o.layer_depth, t = o.thermocline_thickness, g = o.family_gradient, gt = o.thermocline_gradient;
    auto shape = [&](double z) {
      if (z <= d) return g * z;
      if (z <= d + t) return g * d + gt * (z - d);
      return g * d + gt * t + g * (z - d - t);
    };
    depth = {0.0, d, d + t, std::max(bottom, d + t + 1.0)};
    for (double z : depth) speed.push_back(c_own + shape(z) - shape(own));
  } else {
    throw std::invalid_argument("elevation.profile.family: '" + o.family + "' (isothermal or mixed_layer)");
  }
}

void validate_profile_options(const ProfileOptions& opt, const std::vector<double>& ssp_depth) {
  if (!(std::isfinite(opt.supplied_sigma) && opt.supplied_sigma >= 0.0)) {
    throw std::invalid_argument("elevation.profile.supplied.sigma_m_s: must be finite and >= 0");
  }
  if (!opt.supplied_sigma_profile.empty()) {
    for (double v : opt.supplied_sigma_profile) {
      if (!(std::isfinite(v) && v > 0.0)) {
        throw std::invalid_argument("elevation.profile.supplied.sigma_profile_m_s: every value must be finite and > 0");
      }
    }
    if (!ssp_depth.empty() && opt.supplied_sigma_profile.size() != ssp_depth.size()) {
      throw std::invalid_argument("elevation.profile.supplied.sigma_profile_m_s: length (" +
                                  std::to_string(opt.supplied_sigma_profile.size()) + ") must match elevation.ssp (" +
                                  std::to_string(ssp_depth.size()) + ")");
    }
  }
  if (!(std::isfinite(opt.supplied_anchor_decay_m) && opt.supplied_anchor_decay_m >= 0.0)) {
    throw std::invalid_argument("elevation.profile.supplied.anchor_decay_m: must be finite and >= 0");
  }
  if (!(std::isfinite(opt.supplied_sample_sigma) && opt.supplied_sample_sigma >= 0.0)) {
    throw std::invalid_argument("elevation.profile.supplied.sample_sigma_m_s: must be finite and >= 0");
  }
  if (!(std::isfinite(opt.cast_anchor_decay_m) && opt.cast_anchor_decay_m >= 0.0)) {
    throw std::invalid_argument("elevation.profile.built.anchor_decay_m: must be finite and >= 0");
  }
  // Provenance (supplied.source) and the own-ship sound-speed check.
  const std::string& src = opt.supplied_source;
  if (!src.empty() && src != "measured" && src != "climatology") {
    throw std::invalid_argument("elevation.profile.supplied.source: '" + src + "' (measured or climatology; leave it out for no provenance)");
  }
  const double floor = opt.supplied_min_climatology_sigma;
  if (!(std::isfinite(floor) && floor > 0.0)) {
    throw std::invalid_argument("elevation.profile.supplied.min_climatology_sigma_m_s: must be finite and > 0");
  }
  for (double v : opt.supplied_climatology_sigma) {
    if (!(std::isfinite(v) && v > 0.0)) throw std::invalid_argument("elevation.profile.supplied.climatology_sigma_m_s: every value must be finite and > 0");
  }
  if (!opt.supplied_climatology_sigma.empty() && opt.supplied_climatology_sigma.size() != 1 && !ssp_depth.empty() &&
      opt.supplied_climatology_sigma.size() != ssp_depth.size()) {
    throw std::invalid_argument("elevation.profile.supplied.climatology_sigma_m_s: one value, or one per knot of elevation.ssp (" +
                                std::to_string(ssp_depth.size()) + "), not " + std::to_string(opt.supplied_climatology_sigma.size()));
  }
  auto below_floor = [&](const char* key, double v) {
    std::ostringstream m;
    m << "elevation.profile.supplied." << key << ": " << v << " m/s is below min_climatology_sigma_m_s (" << floor
      << " m/s): a climatology's sigma is its spread over the water it describes, not a measurement error. Widen it, or set "
         "source: measured if the profile is a cast by this vehicle on this mission";
    throw std::invalid_argument(m.str());
  };
  if (src == "climatology") {
    if (opt.supplied_sigma_profile.empty() && !(opt.supplied_sigma > 0.0)) {
      throw std::invalid_argument("elevation.profile.supplied.source: climatology needs its spread (sigma_profile_m_s or sigma_m_s)");
    }
    for (double v : opt.supplied_sigma_profile) {
      if (v < floor) below_floor("sigma_profile_m_s", v);
    }
    if (opt.supplied_sigma_profile.empty() && opt.supplied_sigma < floor) below_floor("sigma_m_s", opt.supplied_sigma);
  }
  if (!src.empty()) {
    for (double v : opt.supplied_climatology_sigma) {
      if (v < floor) below_floor("climatology_sigma_m_s", v);
    }
  }
  if (src == "measured" && opt.supplied_climatology_sigma.empty()) {
    throw std::invalid_argument("elevation.profile.supplied.source: measured needs climatology_sigma_m_s, the spread a cast's sigma grows "
                                "toward away from where it was taken");
  }
  if (!opt.supplied_cast_position.empty() &&
      (opt.supplied_cast_position.size() != 2 || !std::isfinite(opt.supplied_cast_position[0]) || !std::isfinite(opt.supplied_cast_position[1]))) {
    throw std::invalid_argument("elevation.profile.supplied.cast_position_m: two finite numbers [x, y]");
  }
  if (!(std::isfinite(opt.supplied_decorrelation_m) && opt.supplied_decorrelation_m > 0.0)) {
    throw std::invalid_argument("elevation.profile.supplied.decorrelation_m: must be finite and > 0");
  }
  if (!(std::isfinite(opt.supplied_svs_flag_sigmas) && opt.supplied_svs_flag_sigmas > 0.0 && std::isfinite(opt.supplied_svs_fallback_sigmas) &&
        opt.supplied_svs_fallback_sigmas > opt.supplied_svs_flag_sigmas)) {
    throw std::invalid_argument("elevation.profile.supplied.svs_flag_sigmas and svs_fallback_sigmas: finite, > 0, and the fallback above the flag");
  }
}

double cast_correlation(double cast_distance, double decorrelation, double range) {
  if (!(decorrelation > 0.0)) return 1.0;
  const double d = std::max(0.0, std::isfinite(cast_distance) ? cast_distance : 0.0);
  const double a = std::max(0.0, range) / decorrelation;
  // (2 / R^2) int_0^R (R - x) exp(-x / L) dx = 2 / a - 2 (1 - e^-a) / a^2, a = R / L (series for small a)
  const double f = a < 1e-4 ? 1.0 - a / 3.0 + a * a / 12.0 : 2.0 / a - 2.0 * (1.0 - std::exp(-a)) / (a * a);
  return std::exp(-d / decorrelation) * std::clamp(f, 0.0, 1.0);
}

std::vector<double> sigma_at_range(const std::vector<double>& sigma, const std::vector<double>& far, double cast_distance, double decorrelation,
                                   double range) {
  if (far.empty() || far.size() != sigma.size()) return sigma;
  const double rho = cast_correlation(cast_distance, decorrelation, range), r2 = rho * rho;
  std::vector<double> out(sigma.size());
  for (std::size_t i = 0; i < sigma.size(); ++i) {
    const double f = std::max(far[i], sigma[i]);
    out[i] = std::sqrt(r2 * sigma[i] * sigma[i] + (1.0 - r2) * f * f);
  }
  return out;
}

std::vector<double> anchored_knots(const std::vector<double>& ref_depth, double own, double decay_m) {
  std::vector<double> base = ref_depth;
  auto insert_unique = [&](double z, bool exact) {
    if (!(z > base.front() && z < base.back())) return;
    auto it = std::lower_bound(base.begin(), base.end(), z);
    if (it != base.end() && std::abs(*it - z) <= 1e-9) {
      if (exact) *it = z;
      return;
    }
    if (it != base.begin() && std::abs(*(it - 1) - z) <= 1e-9) {
      if (exact) *(it - 1) = z;
      return;
    }
    base.insert(it, z);
  };
  insert_unique(own, true);
  if (!(decay_m > 0.0)) return base;
  const double win_lo = own - 2.5 * decay_m;
  const double win_hi = own + 2.5 * decay_m;
  for (double mult : {2.5, 3.25, 4.0, 5.5}) {
    insert_unique(own - mult * decay_m, false);
    insert_unique(own + mult * decay_m, false);
  }
  const double max_step = std::max(2.0, 0.25 * decay_m);
  std::vector<double> out;
  out.push_back(base.front());
  for (std::size_t i = 0; i + 1 < base.size(); ++i) {
    const double a = base[i], b = base[i + 1];
    const double mid = 0.5 * (a + b);
    if (mid >= win_lo - 1e-9 && mid <= win_hi + 1e-9 && b - a > max_step + 1e-9) {
      const auto n = static_cast<std::size_t>(std::ceil((b - a) / max_step));
      for (std::size_t k = 1; k < n; ++k) {
        out.push_back(a + (b - a) * (static_cast<double>(k) / static_cast<double>(n)));
      }
    }
    out.push_back(b);
  }
  return out;
}

SoundSpeedLadder::SoundSpeedLadder(const ProfileOptions& options) : opt_(options) {
  if (!opt_.enabled) return;
  validate_profile_options(opt_);
  bool built = false;
  for (const std::string& r : opt_.ladder) {
    if (r != "supplied" && r != "built" && r != "family" && r != "local" && r != "prior") {
      throw std::invalid_argument("elevation.profile.ladder: '" + r + "' (supplied, built, family, local or prior)");
    }
    built = built || r == "built";
  }
  if (!(opt_.bin_m > 0.0)) throw std::invalid_argument("elevation.profile.built.bin_m must be positive");
  if (!built) return;
  if (!opt_.cast.empty()) load(opt_.cast, true);
  if (!opt_.file.empty() && std::ifstream(opt_.file).good()) load(opt_.file, false);
}

void SoundSpeedLadder::add(std::int64_t time_ns, double x, double y, double depth, double sound_speed) {
  if (!opt_.enabled || !std::isfinite(depth) || !std::isfinite(sound_speed) || sound_speed <= 0.0) return;
  const auto index = static_cast<std::int64_t>(std::floor(depth / opt_.bin_m));
  auto it = std::lower_bound(bins_.begin(), bins_.end(), index, [](const Bin& b, std::int64_t i) { return b.index < i; });
  if (it == bins_.end() || it->index != index) {
    bins_.insert(it, Bin{index, depth, sound_speed, 1, time_ns, x, y, false});
  } else {
    // A running mean that forgets: the water changes, and a bin visited again should follow it.
    if (it->fixed) it->count = 0;
    it->count = std::min<std::int64_t>(it->count + 1, 16);
    it->depth += (depth - it->depth) / static_cast<double>(it->count);
    it->speed += (sound_speed - it->speed) / static_cast<double>(it->count);
    it->time_ns = time_ns;
    it->x = x;
    it->y = y;
    it->fixed = false;
  }
  if (!opt_.file.empty() && ++unsaved_ >= 1) {
    save(opt_.file);
    unsaved_ = 0;
  }
}

bool SoundSpeedLadder::absorb(const PingRecord& record, double surface_z) {
  const std::string& extra = record.metadata.extra_json;
  const std::int64_t t = record.transmit.time_ns;
  for (const auto& row : extra_rows(extra, "sound_speed_samples", 5)) {
    add(t + static_cast<std::int64_t>(std::llround(row[0] * 1e9)), row[1], row[2], row[3] - surface_z, row[4]);
  }
  const bool measured = extra_number(extra, "sound_speed_measured", 0.0) != 0.0;
  const Vec3d& p = record.geometry.rx_pose.position;
  if (measured) add(t, p.x, p.y, p.z - surface_z, record.environment.sound_speed);
  return measured;
}

LadderProfile SoundSpeedLadder::evaluate(std::int64_t time_ns, double x, double y, double own, double sound, bool measured, double water,
                                         const std::vector<double>& supplied_depth, const std::vector<double>& supplied_speed,
                                         double gradient, double gradient_sigma) const {
  LadderProfile out;
  if (!opt_.enabled) return out;
  const bool have_water = std::isfinite(water) && water > 0.0;
  bool to_prior = false;       // the own-ship check dropped the supplied profile: the gradient prior, not another profile
  for (const std::string& rung : opt_.ladder) {
    if (to_prior && (rung == "built" || rung == "family")) continue;
    if (rung == "supplied") {
      if (supplied_depth.empty()) continue;
      if (supplied_speed.size() != supplied_depth.size()) {
        throw std::invalid_argument("elevation.ssp: depth and speed must be as long as each other");
      }
      validate_profile_options(opt_, supplied_depth);
      const bool has_sig_prof = !opt_.supplied_sigma_profile.empty();
      const bool honest = has_sig_prof || opt_.supplied_sigma > 0.0;
      auto s_claim = [&](double z) {
        if (has_sig_prof) return interp(supplied_depth, opt_.supplied_sigma_profile, z);
        return opt_.supplied_sigma > 0.0 ? opt_.supplied_sigma : kNoClaim;
      };
      const double sigma_s = opt_.supplied_sample_sigma > 0.0 ? opt_.supplied_sample_sigma : opt_.sample_sigma;
      const bool have_sound = measured && std::isfinite(own) && std::isfinite(sound) && sound > 0.0;
      // The own-ship sound-speed check: one point, at the vehicle. It can say the profile is wrong there by more than it
      // claims; it cannot say where else the profile is wrong, nor that it is right away from the vehicle.
      double widen_to = 0.0;
      if (opt_.supplied_svs_check) {
        if (have_sound) {
          out.misfit = sound - interp(supplied_depth, supplied_speed, own);
          out.misfit_sigma = std::hypot(s_claim(own), sigma_s);
          if (std::abs(out.misfit) > opt_.supplied_svs_fallback_sigmas * out.misfit_sigma) {
            out.check = "fallback";
            to_prior = true;
            continue;                                        // the supplied rung is not used this ping: the gradient prior
          }
          if (std::abs(out.misfit) > opt_.supplied_svs_flag_sigmas * out.misfit_sigma) {
            out.check = "widened";
            widen_to = std::abs(out.misfit);                 // no better than the misfit anywhere the anchor does not hold
          } else {
            out.check = "consistent";
          }
        } else {
          out.check = "unmeasured";
        }
      }
      auto s_ref_at = [&](double z) { return std::max(s_claim(z), widen_to); };
      const bool cast_source = opt_.supplied_source == "measured";
      auto s_clim_at = [&](double z) {
        const std::vector<double>& c = opt_.supplied_climatology_sigma;
        const double v = c.size() == 1 ? c.front() : interp(supplied_depth, c, z);
        return std::max(v, widen_to);
      };
      out.rung = rung;
      // What only the provenance-aware mode adds: the prior's cap widened by the profile's own departure from the
      // assumed gradient, the full tilt as well as its linear part, and a measured cast's growth with distance.
      auto provenance = [&]() {
        if (opt_.supplied_source.empty()) return;
        out.source = opt_.supplied_source;
        out.nonlinear = true;
        double departure = 0.0;
        for (std::size_t k = 0; k + 1 < out.depth.size(); ++k) {
          const double dz = out.depth[k + 1] - out.depth[k];
          if (dz > 0.0) departure = std::max(departure, std::abs((out.speed[k + 1] - out.speed[k]) / dz - gradient));
        }
        out.gradient_sigma = std::abs(gradient_sigma) + departure;
        if (!cast_source) return;
        double cx = x, cy = y;
        if (opt_.supplied_cast_position.size() == 2) {
          cx = opt_.supplied_cast_position[0];
          cy = opt_.supplied_cast_position[1];
        } else {
          if (!cast_known_ && (!std::isfinite(opt_.supplied_cast_time) || static_cast<double>(time_ns) * 1e-9 >= opt_.supplied_cast_time)) {
            cast_known_ = true;
            cast_x_ = x;
            cast_y_ = y;
          }
          if (cast_known_) {
            cx = cast_x_;
            cy = cast_y_;
          }
        }
        out.cast_distance = std::isfinite(x) && std::isfinite(y) ? std::hypot(x - cx, y - cy) : 0.0;
        out.decorrelation = opt_.supplied_decorrelation_m;
      };
      const bool can_anchor = opt_.supplied_anchor_local && have_sound;
      if (!can_anchor) {
        out.depth = supplied_depth;
        out.speed = supplied_speed;
        out.sigma.clear();
        for (double z : out.depth) out.sigma.push_back(s_ref_at(z));
        if (cast_source) {
          for (std::size_t i = 0; i < out.depth.size(); ++i) out.sigma_far.push_back(std::max(s_clim_at(out.depth[i]), out.sigma[i]));
        }
        provenance();
        return out;
      }
      const double lz = opt_.supplied_anchor_decay_m;
      out.anchored = true;
      out.depth = anchored_knots(supplied_depth, own, lz);
      const double dc = sound - interp(supplied_depth, supplied_speed, own);
      const double widen = opt_.extrapolation_sigma_per_s > 0.0 ? opt_.extrapolation_sigma_per_s : std::abs(gradient_sigma);
      out.speed.reserve(out.depth.size());
      out.sigma.reserve(out.depth.size());
      // The anchored sigma: the sensor's at the vehicle, the claim's beyond the anchor's reach.
      auto anchored = [&](double sr, double dz, double rho) {
        double sig = sr;
        if (honest && sigma_s > 0.0) {
          if (lz > 0.0) {
            const double r2 = rho * rho;
            const double sl = std::min(sigma_s, sr);
            sig = std::sqrt(r2 * sl * sl + (1.0 - r2) * sr * sr);
          } else if (widen > 0.0) {
            sig = std::min(sr, std::hypot(sigma_s, widen * std::abs(dz)));
          }
        }
        return sig;
      };
      for (double z : out.depth) {
        const double dz = z - own;
        const double rho = lz > 0.0 ? std::exp(-0.5 * (dz * dz) / (lz * lz)) : 1.0;
        const double c_z = (z == own && own >= supplied_depth.front() && own <= supplied_depth.back())
                               ? sound
                               : interp(supplied_depth, supplied_speed, z) + rho * dc;
        out.speed.push_back(c_z);
        const double sig = anchored(s_ref_at(z), dz, rho);
        out.sigma.push_back(sig);
        if (cast_source) out.sigma_far.push_back(std::max(anchored(s_clim_at(z), dz, rho), sig));
      }
      if (lz > 0.0 && !opt_.ensemble_gradients.empty()) {
        out.span_lo = std::max(out.depth.front(), own - lz);
        out.span_hi = std::min(out.depth.back(), own + lz);
      }
      provenance();
      return out;
    }
    if (rung == "built") {
      std::vector<double> d, c, s;
      std::int64_t n_bins = 0;
      if (opt_.cast_anchor_local && !cast_bins_.empty()) {
        std::vector<double> cast_d, cast_c, live_d, live_c, live_s;
        for (const Bin& b : cast_bins_) {
          if (!cast_d.empty() && !(b.depth > cast_d.back())) continue;
          cast_d.push_back(b.depth);
          cast_c.push_back(b.speed);
        }
        for (const Bin& b : bins_) {
          if (b.fixed) continue;
          const double age = std::abs(static_cast<double>(time_ns - b.time_ns)) * 1e-9;
          const double far = std::hypot(x - b.x, y - b.y);
          if ((opt_.max_age_s > 0.0 && age > opt_.max_age_s) || (opt_.max_distance_m > 0.0 && far > opt_.max_distance_m)) continue;
          if (!live_d.empty() && !(b.depth > live_d.back())) continue;
          live_d.push_back(b.depth);
          live_c.push_back(b.speed);
          live_s.push_back(std::sqrt(opt_.sample_sigma * opt_.sample_sigma + std::pow(opt_.age_sigma_per_hour * age / 3600.0, 2) +
                                     std::pow(opt_.distance_sigma_per_km * far / 1000.0, 2)));
        }
        const double lz = opt_.cast_anchor_decay_m;
        const bool have_dive = live_d.size() >= 2 && live_d.back() - live_d.front() >= opt_.min_span_m;
        if (!have_dive) {
          if (cast_d.size() < 2 || cast_d.back() - cast_d.front() < opt_.min_span_m) continue;
          if (!(opt_.sample_sigma > 0.0)) {
            throw std::invalid_argument("elevation.profile.built.sample_sigma_m_s is not set: the sound-speed sensor's accuracy has no default");
          }
          if (measured && std::isfinite(own) && std::isfinite(sound) && sound > 0.0) {
            d = anchored_knots(cast_d, own, lz);
            const double dc = sound - interp(cast_d, cast_c, own);
            for (double z : d) {
              const double dz = z - own;
              const double rho = lz > 0.0 ? std::exp(-0.5 * (dz * dz) / (lz * lz)) : 1.0;
              c.push_back((z == own && own >= cast_d.front() && own <= cast_d.back()) ? sound : interp(cast_d, cast_c, z) + rho * dc);
              s.push_back(opt_.sample_sigma);
            }
          } else {
            d = cast_d;
            c = cast_c;
            s.assign(d.size(), opt_.sample_sigma);
          }
          n_bins = static_cast<std::int64_t>(cast_d.size());
        } else {
          if (!(opt_.sample_sigma > 0.0)) {
            throw std::invalid_argument("elevation.profile.built.sample_sigma_m_s is not set: the sound-speed sensor's accuracy has no default");
          }
          const double dc_lo = live_c.front() - interp(cast_d, cast_c, live_d.front());
          const double dc_hi = live_c.back() - interp(cast_d, cast_c, live_d.back());
          for (std::size_t i = 0; i < cast_d.size(); ++i) {
            if (cast_d[i] < live_d.front() - 1e-6) {
              const double dz = live_d.front() - cast_d[i];
              const double rho = lz > 0.0 ? std::exp(-0.5 * (dz * dz) / (lz * lz)) : 1.0;
              d.push_back(cast_d[i]);
              c.push_back(cast_c[i] + rho * dc_lo);
              s.push_back(opt_.sample_sigma);
            }
          }
          d.insert(d.end(), live_d.begin(), live_d.end());
          c.insert(c.end(), live_c.begin(), live_c.end());
          s.insert(s.end(), live_s.begin(), live_s.end());
          for (std::size_t i = 0; i < cast_d.size(); ++i) {
            if (cast_d[i] > live_d.back() + 1e-6) {
              const double dz = cast_d[i] - live_d.back();
              const double rho = lz > 0.0 ? std::exp(-0.5 * (dz * dz) / (lz * lz)) : 1.0;
              d.push_back(cast_d[i]);
              c.push_back(cast_c[i] + rho * dc_hi);
              s.push_back(opt_.sample_sigma);
            }
          }
          n_bins = static_cast<std::int64_t>(d.size());
        }
      } else {
        for (const Bin& b : bins_) {
          double age = 0.0, far = 0.0;
          if (!b.fixed) {
            age = std::abs(static_cast<double>(time_ns - b.time_ns)) * 1e-9;
            far = std::hypot(x - b.x, y - b.y);
            if ((opt_.max_age_s > 0.0 && age > opt_.max_age_s) || (opt_.max_distance_m > 0.0 && far > opt_.max_distance_m)) continue;
          }
          if (!d.empty() && !(b.depth > d.back())) continue;      // bin means are ordered like the bins; guard the profile anyway
          d.push_back(b.depth);
          c.push_back(b.speed);
          s.push_back(std::sqrt(opt_.sample_sigma * opt_.sample_sigma + std::pow(opt_.age_sigma_per_hour * age / 3600.0, 2) +
                                std::pow(opt_.distance_sigma_per_km * far / 1000.0, 2)));
        }
        if (d.size() < 2 || d.back() - d.front() < opt_.min_span_m) continue;
        if (!(opt_.sample_sigma > 0.0)) {
          throw std::invalid_argument("elevation.profile.built.sample_sigma_m_s is not set: the sound-speed sensor's accuracy has no default");
        }
        n_bins = static_cast<std::int64_t>(d.size());
      }
      out.rung = rung;
      out.span_lo = d.front();
      out.span_hi = d.back();
      out.bins = n_bins;
      // Outside the sampled depths: the assumed gradient (or none), less certain with every metre.
      const double widen = opt_.extrapolation_sigma_per_s > 0.0 ? opt_.extrapolation_sigma_per_s : gradient_sigma;
      if (d.front() > 0.0) {
        out.depth.push_back(0.0);
        out.speed.push_back(c.front() - gradient * d.front());
        out.sigma.push_back(s.front() + widen * d.front());
      }
      out.depth.insert(out.depth.end(), d.begin(), d.end());
      out.speed.insert(out.speed.end(), c.begin(), c.end());
      out.sigma.insert(out.sigma.end(), s.begin(), s.end());
      const double bottom = std::max({have_water ? water : 0.0, d.back(), own}) + 10000.0;
      out.depth.push_back(bottom);
      out.speed.push_back(c.back() + gradient * (bottom - d.back()));
      out.sigma.push_back(s.back() + widen * (bottom - d.back()));
      return out;
    }
    if (rung == "family") {
      if (opt_.family.empty()) continue;
      out.rung = rung + ":" + opt_.family;
      family_profile(opt_, own, sound, std::max({have_water ? water : 0.0, own, 0.0}) + 10000.0, out.depth, out.speed);
      out.sigma.assign(out.depth.size(), opt_.family_sigma > 0.0 ? opt_.family_sigma : kNoClaim);
      return out;
    }
    if (rung == "local") {
      if (!measured) continue;
      out.rung = rung;
      return out;
    }
    out.rung = "prior";
    return out;
  }
  return out;
}

void SoundSpeedLadder::save(const std::string& path) const {
  std::ofstream f(path + ".tmp");
  f.precision(12);
  f << "# sound-speed profile built by the vehicle: bin depth_m speed_m_s count time_ns x_m y_m fixed\n";
  for (const Bin& b : bins_) {
    f << b.index << " " << b.depth << " " << b.speed << " " << b.count << " " << b.time_ns << " " << b.x << " " << b.y << " " << (b.fixed ? 1 : 0) << "\n";
  }
  f.close();
  std::rename((path + ".tmp").c_str(), path.c_str());
}

void SoundSpeedLadder::load(const std::string& path, bool cast) {
  std::ifstream f(path);
  if (!f) throw std::invalid_argument("elevation.profile: cannot read " + path);
  std::string line;
  while (std::getline(f, line)) {
    for (char& ch : line) {
      if (ch == ',' || ch == ';' || ch == '\t') ch = ' ';
    }
    std::istringstream in(line.substr(0, line.find('#')));
    Bin b{};
    if (cast) {
      if (!(in >> b.depth >> b.speed)) continue;        // a header or an empty line
      b.index = static_cast<std::int64_t>(std::floor(b.depth / opt_.bin_m));
      b.count = 1;
      b.fixed = true;
    } else {
      int fixed = 0;
      if (!(in >> b.index >> b.depth >> b.speed >> b.count >> b.time_ns >> b.x >> b.y >> fixed)) continue;
      b.fixed = fixed != 0;
    }
    auto it = std::lower_bound(bins_.begin(), bins_.end(), b.index, [](const Bin& a, std::int64_t i) { return a.index < i; });
    if (it != bins_.end() && it->index == b.index) *it = b;
    else bins_.insert(it, b);
  }
  if (cast) cast_bins_ = bins_;
}

void tilted_profiles(double own, const std::vector<double>& depth, const std::vector<double>& speed, const std::vector<double>& sigma,
                     double gradient_sigma, std::vector<double>& knots, std::vector<double>& fast, std::vector<double>& slow) {
  if (depth.empty() || depth.size() != speed.size() || depth.size() != sigma.size()) {
    throw std::invalid_argument("tilted_profiles: the profile needs depths and as many speeds and sigmas");
  }
  const double g = std::abs(gradient_sigma);
  auto error = [&](double z) { return std::min(interp(depth, sigma, z), g * std::abs(z - own)); };
  auto excess = [&](double z) { return interp(depth, sigma, z) - g * std::abs(z - own); };
  std::vector<double> base = depth;
  if (own > depth.front() && own < depth.back() && !std::binary_search(depth.begin(), depth.end(), own)) {
    base.insert(std::upper_bound(base.begin(), base.end(), own), own);
  }
  knots.clear();
  for (std::size_t i = 0; i < base.size(); ++i) {
    knots.push_back(base[i]);
    if (i + 1 == base.size()) break;
    // Both limits are straight between these knots: where they cross, the smaller one changes.
    const double a = excess(base[i]), b = excess(base[i + 1]);
    if ((a < 0.0) != (b < 0.0) && a != b) {
      const double z = base[i] + (base[i + 1] - base[i]) * a / (a - b);
      if (z > base[i] && z < base[i + 1]) knots.push_back(z);
    }
  }
  fast.clear();
  slow.clear();
  for (double z : knots) {
    const double c = interp(depth, speed, z), e = (z < own ? -1.0 : 1.0) * error(z);
    fast.push_back(c + e);
    slow.push_back(c - e);
  }
}

double profile_depth_sigma(double receiver_depth, double elevation, double slant_range, const std::vector<double>& depth,
                           const std::vector<double>& speed, const std::vector<double>& sigma, double gradient_sigma, double water_depth,
                           bool arcs, bool nonlinear, double sound_speed) {
  std::vector<double> knots, fast, slow;
  tilted_profiles(receiver_depth, depth, speed, sigma, gradient_sigma, knots, fast, slow);
  auto trace = [&](const std::vector<double>& d, const std::vector<double>& c) {
    return arcs ? ray_depth_arcs(receiver_depth, elevation, slant_range, d, c, water_depth, sound_speed)      // the chain's one ray calculation (raytrace.hpp)
                : ray_depth(receiver_depth, elevation, slant_range, d, c, water_depth, sound_speed);
  };
  const std::vector<double> full_fast = fast, full_slow = slow;
  // A twentieth of the tilt each way, scaled back up: the sensitivity, not the spread of two folded rays.
  for (std::size_t i = 0; i < knots.size(); ++i) {
    const double mid = 0.5 * (fast[i] + slow[i]), half = 0.5 * (fast[i] - slow[i]);
    fast[i] = mid + kTiltFraction * half;
    slow[i] = mid - kTiltFraction * half;
  }
  const double linear = 0.5 * std::abs(trace(knots, fast) - trace(knots, slow)) / kTiltFraction;
  if (!nonlinear) return linear;
  // Across the whole [-1, +1] tilt interval: where a ray turns or bounces off a boundary, checking only +-1 can fold back
  // closer to z0 at larger sigma and understate uncertainty (and break monotonicity in sigma). Taking the maximum excursion
  // over the interval is monotonic whenever sigma grows.
  const double z0 = trace(depth, speed);
  double full = 0.0;
  if (std::isfinite(z0)) {
    std::vector<double> tilted(knots.size());
    for (int k = -8; k <= 8; ++k) {
      if (k == 0) continue;
      const double frac = static_cast<double>(k) / 8.0;
      for (std::size_t i = 0; i < knots.size(); ++i) {
        const double mid = 0.5 * (full_fast[i] + full_slow[i]);
        const double half = 0.5 * (full_fast[i] - full_slow[i]);
        tilted[i] = mid + frac * half;
      }
      if (arcs) {
        const RayEnd end = ray_depth_arcs_end(receiver_depth, elevation, slant_range, knots, tilted, water_depth, sound_speed);
        if (std::isfinite(end.z)) full = std::max(full, std::abs(end.z - z0));
        if (end.n_surface > 0) full = std::max(full, std::abs(0.0 - z0));
        if (end.n_bottom > 0 && std::isfinite(water_depth) && water_depth > 0.0) full = std::max(full, std::abs(water_depth - z0));
      } else {
        const double z = ray_depth(receiver_depth, elevation, slant_range, knots, tilted, water_depth, sound_speed);
        if (std::isfinite(z)) full = std::max(full, std::abs(z - z0));
      }
    }
  }
  return std::max(linear, full);
}

void profile_ensemble(const ProfileOptions& o, const LadderProfile& ladder, double own, double sound, double gradient, double gradient_sigma,
                      double water, std::vector<double>& knots, std::vector<std::vector<double>>& speeds) {
  knots.clear();
  speeds.clear();
  const bool have_water = std::isfinite(water) && water > 0.0;
  const bool supplied_rung = ladder.rung == "supplied";
  // The rung's own profile, and the depths it has sampled (everything, for an unanchored supplied one; nothing below).
  std::vector<double> d = ladder.depth, c = ladder.speed, s = ladder.sigma;
  double lo = 0.0, hi = 1e300;
  if (d.empty()) {
    const double bottom = std::max({have_water ? water : 0.0, own, 0.0}) + 10000.0;
    d = {0.0, bottom};
    c = {sound - gradient * own, sound + gradient * (bottom - own)};
    lo = hi = own;
  } else if (std::isfinite(ladder.span_lo) && std::isfinite(ladder.span_hi)) {
    lo = ladder.span_lo;
    hi = ladder.span_hi;
  } else if (ladder.rung.compare(0, 6, "family") == 0) {
    lo = hi = own;                                   // an assumed shape is not a sample: only the vehicle's own sound speed is
  }
  if (s.size() != d.size()) s.assign(d.size(), kNoClaim);
  auto interp_on = [&](const std::vector<double>& y, double z) {
    if (z <= d.front()) return y.front();
    if (z >= d.back()) return y.back();
    const auto k = static_cast<std::size_t>(std::upper_bound(d.begin(), d.end(), z) - d.begin());
    return y[k - 1] + (z - d[k - 1]) / (d[k] - d[k - 1]) * (y[k] - y[k - 1]);
  };
  std::vector<double> all = d;
  for (double z : {own, lo, hi}) {
    if (z > d.front() && z < d.back()) all.push_back(z);
  }
  for (double extent : o.ensemble_extents) {
    for (double z : {lo - extent, hi + extent}) {
      if (extent > 0.0 && z > d.front() && z < d.back()) all.push_back(z);
    }
  }
  if (supplied_rung && (!o.supplied_sigma_profile.empty() || o.supplied_anchor_local)) {
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end(), [](double a, double b) { return std::abs(a - b) < 1e-6; }), all.end());
    const double g_lim = std::abs(gradient_sigma);
    auto excess = [&](double z) { return interp_on(s, z) - g_lim * std::abs(z - own); };
    const std::size_t n_base = all.size();
    for (std::size_t i = 0; i + 1 < n_base; ++i) {
      const double a = excess(all[i]), b = excess(all[i + 1]);
      if ((a < 0.0) != (b < 0.0) && a != b) {
        const double z = all[i] + (all[i + 1] - all[i]) * a / (a - b);
        if (z > all[i] && z < all[i + 1]) all.push_back(z);
      }
    }
  }
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end(), [](double a, double b) { return std::abs(a - b) < 1e-6; }), all.end());
  knots = all;
  auto member = [&](double tilt, bool apply_grad, double g_above, double g_below, double extent) {
    std::vector<double> out(knots.size());
    for (std::size_t i = 0; i < knots.size(); ++i) {
      const double z = knots[i];
      // what the rung claims of its own profile, as one tilt about the vehicle, never more than the prior allows
      const double zc = supplied_rung ? z : std::clamp(z, lo, hi);
      const double e = (zc < own ? -1.0 : 1.0) * std::min(interp_on(s, zc), std::abs(gradient_sigma) * std::abs(zc - own));
      double v = interp_on(c, z) + tilt * e;
      if (apply_grad) {
        if (supplied_rung) {
          if (z < lo) {
            const double za = std::max(d.front(), std::max(z, lo - extent));
            v -= g_above * (lo - za) - (interp_on(c, lo) - interp_on(c, za));
          }
          if (z > hi) {
            const double zb = std::min(d.back(), std::min(z, hi + extent));
            v += g_below * (zb - hi) - (interp_on(c, zb) - interp_on(c, hi));
          }
        } else {
          if (z < lo) v -= (g_above - gradient) * std::min(lo - z, extent);       // dc/dz = g_above there
          if (z > hi) v += (g_below - gradient) * std::min(z - hi, extent);
        }
      }
      out[i] = v;
    }
    return out;
  };
  speeds.push_back(member(0.0, false, gradient, gradient, 0.0));
  const bool outside = lo > d.front() + 1e-6 || hi < d.back() - 1e-6;
  for (double extent : o.ensemble_extents) {
    if (!outside || !(extent > 0.0)) continue;
    for (double ga : o.ensemble_gradients) {
      for (double gb : o.ensemble_gradients) {
        if (!supplied_rung && ga == gradient && gb == gradient) continue;
        if (!(lo > d.front() + 1e-6) && ga != o.ensemble_gradients.front()) continue;   // nothing above: one pass
        if (!(hi < d.back() - 1e-6) && gb != o.ensemble_gradients.front()) continue;
        speeds.push_back(member(0.0, true, ga, gb, extent));
      }
    }
  }
  if (o.ensemble_sigma_members && (supplied_rung ? d.front() < d.back() : lo < hi)) {
    speeds.push_back(member(1.0, false, gradient, gradient, 0.0));
    speeds.push_back(member(-1.0, false, gradient, gradient, 0.0));
  }
}

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double wrap_angle_near(double az, double ref) {
  constexpr double kTwoPi = 2.0 * kPi;
  double d = std::fmod(az - ref, kTwoPi);
  if (d < 0.0) d += kTwoPi;
  return ref + d;
}

inline void fnv_mix_u64(std::uint64_t& h, std::uint64_t v) {
  h ^= v;
  h *= 1099511628211ULL;
}

inline void fnv_mix_double(std::uint64_t& h, double x) {
  std::uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  fnv_mix_u64(h, u);
}

inline void fnv_mix_vec(std::uint64_t& h, const std::vector<double>& v) {
  fnv_mix_u64(h, static_cast<std::uint64_t>(v.size()));
  for (double x : v) fnv_mix_double(h, x);
}

inline void find_azimuth_bracket(const std::vector<double>& az, double bearing, std::size_t& b0, std::size_t& b1, double& w) {
  const std::size_t B = az.size();
  if (B <= 1) {
    b0 = b1 = 0;
    w = 0.0;
    return;
  }
  const double a0 = az.front();
  const double target = wrap_angle_near(bearing, a0);
  if (target <= az.back()) {
    const auto it = std::upper_bound(az.begin(), az.end(), target);
    const std::size_t hi = static_cast<std::size_t>(std::distance(az.begin(), it));
    if (hi == 0) {
      b0 = b1 = 0;
      w = 0.0;
      return;
    }
    b0 = hi - 1;
    b1 = std::min(hi, B - 1);
    const double span = az[b1] - az[b0];
    w = (span > 0.0) ? ((target - az[b0]) / span) : 0.0;
    return;
  }
  const double wrap_hi = a0 + 2.0 * kPi;
  const double gap_wrap = wrap_hi - az.back();
  const double step_typ = (az.back() - a0) / static_cast<double>(B - 1);
  if (gap_wrap <= 2.5 * step_typ + 1e-6) {
    b0 = B - 1;
    b1 = 0;
    w = (gap_wrap > 0.0) ? ((target - az.back()) / gap_wrap) : 0.0;
  } else {
    // Partial sector coverage: clamp to nearest boundary edge.
    const double d_hi = target - az.back();
    const double d_lo = wrap_hi - target;
    b0 = b1 = (d_lo < d_hi) ? 0 : (B - 1);
    w = 0.0;
  }
}

inline double eval_rz_grid(const std::vector<double>& r_grid, const std::vector<double>& z_grid,
                           const std::vector<double>& arr, double r, double z) {
  const std::size_t R = r_grid.size();
  const std::size_t Z = z_grid.size();
  auto cell = [](const std::vector<double>& g, double x, std::size_t& i, double& w) {
    const std::size_t n = g.size();
    if (n <= 1 || x <= g.front()) {
      i = 0;
      w = 0.0;
      return;
    }
    if (x >= g.back()) {
      i = n - 2;
      w = 1.0;
      return;
    }
    const auto it = std::upper_bound(g.begin(), g.end(), x);
    i = static_cast<std::size_t>(std::distance(g.begin(), it)) - 1;
    const double d = g[i + 1] - g[i];
    w = (d > 0.0) ? ((x - g[i]) / d) : 0.0;
  };
  std::size_t ir = 0, iz = 0;
  double wr = 0.0, wz = 0.0;
  if (R <= 1 || r <= r_grid.front()) {
    ir = 0;
    wr = 0.0;
  } else if (r >= r_grid.back()) {
    ir = R - 1;
    wr = 0.0;
  } else {
    cell(r_grid, r, ir, wr);
  }
  cell(z_grid, z, iz, wz);
  if (R <= 1 || wr == 0.0) {
    const double v0 = arr[ir * Z + iz];
    const double v1 = arr[ir * Z + std::min(iz + 1, Z - 1)];
    return v0 + wz * (v1 - v0);
  }
  const std::size_t iz1 = std::min(iz + 1, Z - 1);
  const double v00 = arr[ir * Z + iz];
  const double v01 = arr[ir * Z + iz1];
  const double v10 = arr[(ir + 1) * Z + iz];
  const double v11 = arr[(ir + 1) * Z + iz1];
  const double v_lo = v00 + wr * (v10 - v00);
  const double v_hi = v01 + wr * (v11 - v01);
  return v_lo + wz * (v_hi - v_lo);
}

}  // namespace

std::uint64_t environment_section_hash(const EnvironmentSection& sec, double water_depth, double min_sigma_floor) {
  std::uint64_t h = 14695981039346656037ULL;
  fnv_mix_vec(h, sec.azimuth);
  fnv_mix_vec(h, sec.range);
  fnv_mix_vec(h, sec.depth);
  fnv_mix_vec(h, sec.speed);
  fnv_mix_vec(h, sec.sigma);
  fnv_mix_vec(h, sec.bathymetry);
  fnv_mix_vec(h, sec.bottom_speed);
  fnv_mix_vec(h, sec.bottom_density);
  fnv_mix_vec(h, sec.bottom_attenuation);
  fnv_mix_vec(h, sec.bottom_shear_speed);
  fnv_mix_vec(h, sec.bottom_shear_attenuation);
  fnv_mix_double(h, std::isfinite(water_depth) ? water_depth : -1.0);
  fnv_mix_double(h, min_sigma_floor);
  fnv_mix_u64(h, static_cast<std::uint64_t>(sec.bundle_id.size()));
  for (unsigned char ch : sec.bundle_id) fnv_mix_u64(h, ch);
  return h;
}

RaySection2D slice_environment_section(const EnvironmentSection& sec, double world_bearing_rad, double default_water_depth,
                                       double min_sigma_floor, std::vector<double>* sigma_out,
                                       std::vector<double>* r0_speed_out, std::vector<double>* r0_sigma_out,
                                       double* representative_water_depth) {
  if (sec.empty()) return {};
  const std::size_t B = sec.n_bearings();
  const std::size_t R = sec.range.size();
  const std::size_t Z = sec.depth.size();
  std::size_t b0 = 0, b1 = 0;
  double w = 0.0;
  find_azimuth_bracket(sec.azimuth, world_bearing_rad, b0, b1, w);

  auto blend_rz = [&](const std::vector<double>& src, double fill_val) -> std::vector<double> {
    std::vector<double> out(R * Z);
    for (std::size_t ir = 0; ir < R; ++ir) {
      for (std::size_t iz = 0; iz < Z; ++iz) {
        const std::size_t off0 = (b0 * R + ir) * Z + iz;
        const std::size_t off1 = (b1 * R + ir) * Z + iz;
        const double v = (b0 == b1 || w == 0.0) ? src[off0] : (src[off0] + w * (src[off1] - src[off0]));
        out[ir * Z + iz] = std::isfinite(v) ? v : fill_val;
      }
    }
    return out;
  };
  auto blend_r = [&](const std::vector<double>& src, double nan_fallback) -> std::vector<double> {
    if (src.empty()) return {};
    std::vector<double> out(R);
    for (std::size_t ir = 0; ir < R; ++ir) {
      double v0 = src[b0 * R + ir];
      double v1 = src[b1 * R + ir];
      if (!std::isfinite(v0)) v0 = nan_fallback;
      if (!std::isfinite(v1)) v1 = nan_fallback;
      if (b0 == b1 || w == 0.0) {
        out[ir] = v0;
      } else if (std::isfinite(v0) && std::isfinite(v1)) {
        out[ir] = v0 + w * (v1 - v0);
      } else {
        out[ir] = std::isfinite(v0) ? v0 : v1;
      }
    }
    return out;
  };

  std::vector<double> spd = blend_rz(sec.speed, 1500.0);
  const double wd_fb = (std::isfinite(default_water_depth) && default_water_depth > 0.0) ? default_water_depth : 0.0;
  std::vector<double> bathy = blend_r(sec.bathymetry, wd_fb > 0.0 ? wd_fb : kNaN);
  std::vector<double> b_spd = blend_r(sec.bottom_speed, kNaN);
  std::vector<double> b_den = blend_r(sec.bottom_density, kNaN);
  std::vector<double> b_att = blend_r(sec.bottom_attenuation, kNaN);
  std::vector<double> b_ss = blend_r(sec.bottom_shear_speed, kNaN);
  std::vector<double> b_sa = blend_r(sec.bottom_shear_attenuation, kNaN);

  if (sigma_out != nullptr) {
    if (sec.sigma.size() == B * R * Z) {
      *sigma_out = blend_rz(sec.sigma, min_sigma_floor);
      if (min_sigma_floor > 0.0) {
        for (double& sv : *sigma_out) sv = std::max(sv, min_sigma_floor);
      }
    } else {
      sigma_out->assign(R * Z, min_sigma_floor);
    }
  }
  if (r0_speed_out != nullptr) {
    r0_speed_out->assign(spd.begin(), spd.begin() + static_cast<std::ptrdiff_t>(Z));
  }
  if (r0_sigma_out != nullptr) {
    if (sigma_out != nullptr && sigma_out->size() >= Z) {
      r0_sigma_out->assign(sigma_out->begin(), sigma_out->begin() + static_cast<std::ptrdiff_t>(Z));
    } else {
      r0_sigma_out->assign(Z, min_sigma_floor);
    }
  }
  if (representative_water_depth != nullptr) {
    if (!bathy.empty() && std::isfinite(bathy.front()) && bathy.front() > 0.0) {
      *representative_water_depth = bathy.front();
    } else {
      *representative_water_depth = wd_fb;
    }
  }

  return RaySection2D(sec.range, sec.depth, std::move(spd), std::move(bathy), wd_fb,
                      std::move(b_spd), std::move(b_den), std::move(b_att), std::move(b_ss), std::move(b_sa));
}

double profile_depth_sigma_section(double receiver_depth, double elevation, double slant_range,
                                   const RaySection2D& sec, const std::vector<double>& sigma, double gradient_sigma,
                                   bool arcs, bool nonlinear, double sound_speed) {
  (void)arcs;
  if (sec.empty()) return 0.0;
  const std::size_t R = sec.range.size();
  const std::size_t Z_orig = sec.depth.size();
  const bool have_sig = (sigma.size() == R * Z_orig);
  if (sec.is_geometry_range_independent()) {
    const double wd = sec.has_bottom ? (sec.bathymetry.empty() ? sec.default_water_depth : sec.bathymetry.front()) : 0.0;
    std::vector<double> spd0(Z_orig), sig0(Z_orig, 0.0);
    for (std::size_t k = 0; k < Z_orig; ++k) {
      spd0[k] = sec.speed[k];
      if (have_sig) sig0[k] = sigma[k];
    }
    return profile_depth_sigma(receiver_depth, elevation, slant_range, sec.depth, spd0, sig0, gradient_sigma, wd,
                               true, nonlinear, sound_speed);
  }

  // Insert receiver_depth into depth knots so e(r, receiver_depth) == 0 exactly.
  std::vector<double> d = sec.depth;
  const bool need_own =
      receiver_depth > d.front() + 1e-9 && receiver_depth < d.back() - 1e-9 &&
      std::none_of(d.begin(), d.end(), [&](double z) { return std::abs(z - receiver_depth) <= 1e-9; });
  if (need_own) {
    d.push_back(receiver_depth);
    std::sort(d.begin(), d.end());
  }
  const std::size_t Z = d.size();
  std::vector<double> mid_spd(R * Z), err_spd(R * Z);
  const double g_lim = std::abs(gradient_sigma);
  for (std::size_t ir = 0; ir < R; ++ir) {
    const double r = sec.range[ir];
    for (std::size_t iz = 0; iz < Z; ++iz) {
      const double z = d[iz];
      const double c_val = sec.c(r, z);
      const double s_val = have_sig ? eval_rz_grid(sec.range, sec.depth, sigma, r, z) : 0.0;
      const double e_mag = have_sig ? std::min(std::max(s_val, 0.0), g_lim * std::abs(z - receiver_depth))
                                    : (g_lim * std::abs(z - receiver_depth));
      const double sign_z = (std::abs(z - receiver_depth) <= 1e-12) ? 0.0 : (z < receiver_depth ? -1.0 : 1.0);
      mid_spd[ir * Z + iz] = c_val;
      err_spd[ir * Z + iz] = sign_z * e_mag;
    }
  }
  auto make_tilted = [&](double alpha) {
    std::vector<double> spd(R * Z);
    for (std::size_t k = 0; k < R * Z; ++k) spd[k] = std::max(mid_spd[k] + alpha * err_spd[k], 1.0);
    return RaySection2D(sec.range, d, std::move(spd), sec.bathymetry, sec.default_water_depth);
  };
  constexpr double kEps = 1.0 / 20.0;
  const RaySection2D sec_p = make_tilted(kEps);
  const RaySection2D sec_m = make_tilted(-kEps);
  const double zp = ray_depth_arcs_section(receiver_depth, elevation, slant_range, sec_p, sound_speed);
  const double zm = ray_depth_arcs_section(receiver_depth, elevation, slant_range, sec_m, sound_speed);
  double out = 0.5 * std::abs(zp - zm) / kEps;
  if (nonlinear) {
    const double z0 = ray_depth_arcs_section(receiver_depth, elevation, slant_range, sec, sound_speed);
    for (int k = -8; k <= 8; ++k) {
      if (k == 0) continue;
      const RaySection2D sk = make_tilted(static_cast<double>(k) / 8.0);
      const double zk = ray_depth_arcs_section(receiver_depth, elevation, slant_range, sk, sound_speed);
      if (std::isfinite(zk) && std::isfinite(z0)) out = std::max(out, std::abs(zk - z0));
    }
  }
  return out;
}

LadderProfile SoundSpeedLadder::evaluate_section(std::int64_t time_ns, double x, double y, double own_depth,
                                                 double sound_speed, bool measured, double water_depth,
                                                 const std::vector<double>& supplied_depth,
                                                 const std::vector<double>& supplied_speed, double gradient,
                                                 double gradient_sigma, const EnvironmentSection& section,
                                                 double world_bearing_rad, bool svs_check,
                                                 double svs_sigma_floor, double svs_flag_sigmas,
                                                 double svs_fallback_sigmas, double svs_sample_sigma) const {
  if (section.empty()) {
    return evaluate(time_ns, x, y, own_depth, sound_speed, measured, water_depth, supplied_depth, supplied_speed,
                    gradient, gradient_sigma);
  }
  double wd_rep = water_depth;
  std::vector<double> sig_raw, r0_spd, r0_sig;
  RaySection2D slice =
      slice_environment_section(section, world_bearing_rad, water_depth, svs_sigma_floor, &sig_raw, &r0_spd, &r0_sig, &wd_rep);
  const double c_sec_own = slice.c(0.0, own_depth);
  double sig_sec_own = svs_sigma_floor;
  if (!r0_sig.empty()) {
    sig_sec_own = eval_rz_grid({0.0}, slice.depth, r0_sig, 0.0, own_depth);
  }
  double eff_floor = svs_sigma_floor;
  std::string check_status = measured ? "consistent" : "unmeasured";
  double misfit = kNaN, misfit_sig = kNaN;
  if (svs_check && std::isfinite(sound_speed) && sound_speed > 0.0) {
    misfit = sound_speed - c_sec_own;
    misfit_sig = std::hypot(std::max(sig_sec_own, 0.0), std::max(svs_sample_sigma, 0.0));
    if (misfit_sig > 0.0 && std::abs(misfit) > svs_fallback_sigmas * misfit_sig) {
      LadderProfile fb = evaluate(time_ns, x, y, own_depth, sound_speed, measured, water_depth, supplied_depth,
                                  supplied_speed, gradient, gradient_sigma);
      fb.check = "fallback";
      fb.misfit = misfit;
      fb.misfit_sigma = misfit_sig;
      return fb;
    }
    if (misfit_sig > 0.0 && std::abs(misfit) > svs_flag_sigmas * misfit_sig) {
      check_status = "widened";
      eff_floor = std::max(svs_sigma_floor, std::abs(misfit));
      slice = slice_environment_section(section, world_bearing_rad, water_depth, eff_floor, &sig_raw, &r0_spd, &r0_sig, &wd_rep);
    }
  }

  LadderProfile out;
  out.rung = "section";
  out.depth = section.depth;
  out.speed = std::move(r0_spd);
  out.sigma = std::move(r0_sig);
  out.span_lo = section.depth.front();
  out.span_hi = section.depth.back();
  out.bins = static_cast<std::int64_t>(section.depth.size());
  out.gradient_sigma = gradient_sigma;
  out.nonlinear = !opt_.supplied_source.empty();
  out.source = section.bundle_id;
  out.check = check_status;
  out.misfit = misfit;
  out.misfit_sigma = misfit_sig;
  out.has_section = true;
  out.section = std::move(slice);
  out.section_sigma = std::move(sig_raw);
  out.section_bundle_id = section.bundle_id;
  out.section_hash = environment_section_hash(section, water_depth, eff_floor);
  return out;
}

}  // namespace sonar::live
