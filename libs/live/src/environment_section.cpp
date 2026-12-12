#include "sonar/live/environment_section.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "sonar/live/environment.hpp"
#include "sonar/live/multipath_depth.hpp"
#include "sonar/live/option_value.hpp"

namespace sonar::live {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNaNv = std::numeric_limits<double>::quiet_NaN();

double interp1(const std::vector<double>& xp, const double* fp, double x) {
  const std::size_t n = xp.size();
  if (n == 0) return kNaNv;
  if (n == 1 || x <= xp.front()) return fp[0];
  if (x >= xp.back()) return fp[n - 1];
  const auto it = std::upper_bound(xp.begin(), xp.end(), x);
  const std::size_t i = static_cast<std::size_t>(std::distance(xp.begin(), it)) - 1;
  const double w = (x - xp[i]) / (xp[i + 1] - xp[i]);
  return fp[i] + w * (fp[i + 1] - fp[i]);
}

bool increasing(const std::vector<double>& v) {
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) return false;
    if (i > 0 && !(v[i] > v[i - 1])) return false;
  }
  return true;
}

void check_section(const EnvironmentSection& s, const std::string& what) {
  if (s.empty()) {
    if (s.has_any_data()) throw std::invalid_argument(what + ": needs range, depth and speed");
    return;
  }
  const std::size_t B = s.n_bearings(), R = s.range.size(), Z = s.depth.size();
  if (!increasing(s.range) || s.range.front() != 0.0) throw std::invalid_argument(what + ".range: increasing from 0.0 m");
  if (Z < 2 || !increasing(s.depth)) throw std::invalid_argument(what + ".depth: at least 2, increasing");
  if (!s.azimuth.empty() && (!increasing(s.azimuth) || s.azimuth.back() - s.azimuth.front() > 2.0 * kPi + 1e-9)) {
    throw std::invalid_argument(what + ".azimuth: increasing, spanning at most 2 pi");
  }
  if (s.speed.size() != B * R * Z) throw std::invalid_argument(what + ".speed: [azimuth, range, depth] values");
  for (double c : s.speed) {
    if (!(c > 0.0) || !std::isfinite(c)) throw std::invalid_argument(what + ".speed: finite, above 0");
  }
  if (!s.sigma.empty()) {
    if (s.sigma.size() != B * R * Z) throw std::invalid_argument(what + ".sigma: as speed");
    for (double v : s.sigma) {
      if (!(v >= 0.0) || !std::isfinite(v)) throw std::invalid_argument(what + ".sigma: finite, 0 or more");
    }
  }
  auto per_range = [&](const std::vector<double>& v, const char* name, bool nan_ok, bool zero_ok) {
    if (v.empty()) return;
    if (v.size() != B * R) throw std::invalid_argument(what + "." + name + ": [azimuth, range] values");
    for (double x : v) {
      if (std::isnan(x) && nan_ok) continue;
      if (!std::isfinite(x) || (zero_ok ? x < 0.0 : !(x > 0.0))) throw std::invalid_argument(what + "." + name + ": out of range");
    }
  };
  per_range(s.bathymetry, "bathymetry", true, false);
  per_range(s.bottom_speed, "bottom_speed", true, false);
  per_range(s.bottom_density, "bottom_density", true, false);
  per_range(s.bottom_attenuation, "bottom_attenuation", true, true);
  per_range(s.bottom_shear_speed, "bottom_shear_speed", true, true);
  per_range(s.bottom_shear_attenuation, "bottom_shear_attenuation", true, true);
}

void check_grid(const EnvironmentGrid& g) {
  if (g.empty()) return;
  const std::size_t N = g.north.size(), E = g.east.size(), Z = g.depth.size();
  if (!increasing(g.north) || !increasing(g.east)) throw std::invalid_argument("environment grid: north_m and east_m increasing");
  if (Z < 2 || !increasing(g.depth)) throw std::invalid_argument("environment grid: depth_m at least 2, increasing");
  if (g.speed.size() != N * E * Z) throw std::invalid_argument("environment grid: speed_m_s [north, east, depth] values");
  for (double c : g.speed) {
    if (!(c > 0.0) || !std::isfinite(c)) throw std::invalid_argument("environment grid: speed_m_s finite, above 0");
  }
  if (!g.sigma.empty() && g.sigma.size() != N * E * Z) throw std::invalid_argument("environment grid: sigma_m_s as speed_m_s");
  for (const auto* v : {&g.bathymetry, &g.bottom_speed, &g.bottom_density, &g.bottom_attenuation, &g.bottom_shear_speed,
                        &g.bottom_shear_attenuation}) {
    if (!v->empty() && v->size() != N * E) throw std::invalid_argument("environment grid: bathymetry_m and bottom_* [north, east] values");
  }
}

// Bilinear weights on an increasing grid, held at its ends.
void bracket(const std::vector<double>& g, double x, std::size_t& i0, std::size_t& i1, double& w) {
  const std::size_t n = g.size();
  if (n <= 1 || x <= g.front()) {
    i0 = i1 = 0;
    w = 0.0;
    return;
  }
  if (x >= g.back()) {
    i0 = i1 = n - 1;
    w = 0.0;
    return;
  }
  const auto it = std::upper_bound(g.begin(), g.end(), x);
  i1 = static_cast<std::size_t>(std::distance(g.begin(), it));
  i0 = i1 - 1;
  w = (x - g[i0]) / (g[i1] - g[i0]);
}

std::string numbers_text(const std::vector<double>& v) {
  std::ostringstream s;
  s << std::setprecision(17);
  for (std::size_t i = 0; i < v.size(); ++i) s << (i ? "," : "") << v[i];
  return s.str();
}

}  // namespace

void check_environment_options(const EnvironmentOptions& o) {
  if (o.mode != "auto" && o.mode != "off") throw std::invalid_argument("environment: mode '" + o.mode + "' (auto or off)");
  if (!(o.azimuth_step_deg > 0.0) || o.azimuth_step_deg > 360.0) throw std::invalid_argument("environment: azimuth_step_deg in (0, 360]");
  if (!(o.range_step_m >= 0.0)) throw std::invalid_argument("environment: range_step_m 0 or more");
  if (!(o.svs_flag_sigmas > 0.0) || !(o.svs_fallback_sigmas >= o.svs_flag_sigmas)) {
    throw std::invalid_argument("environment: 0 < svs_flag_sigmas <= svs_fallback_sigmas");
  }
  if (!(o.svs_sigma > 0.0) || !(o.svs_sample_sigma >= 0.0)) throw std::invalid_argument("environment: svs_sigma_m_s > 0, svs_sample_sigma_m_s >= 0");
  check_section(o.section, "environment.section");
  check_grid(o.grid);
  if (!o.section.empty() && !o.grid.empty()) throw std::invalid_argument("environment: a polar section or a grid, not both");
}

bool set_environment_option(EnvironmentOptions& o, const std::string& key, const std::string& value) {
  const std::string pre = "environment";
  if (key.rfind(pre, 0) != 0) return false;
  const std::string k = key.substr(pre.size());
  auto nums = [&] { return option_numbers(key, value); };
  EnvironmentSection& s = o.section;
  EnvironmentGrid& g = o.grid;
  if (k.empty()) o.mode = option_choice(key, value, {"auto", "off"});
  else if (k == "_azimuth_step_deg") o.azimuth_step_deg = option_number(key, value);
  else if (k == "_range_step_m") o.range_step_m = option_nonnegative(key, value);
  else if (k == "_svs_check") o.svs_check = option_flag(key, value);
  else if (k == "_svs_flag_sigmas") o.svs_flag_sigmas = option_number(key, value);
  else if (k == "_svs_fallback_sigmas") o.svs_fallback_sigmas = option_number(key, value);
  else if (k == "_svs_sigma_m_s") o.svs_sigma = option_number(key, value);
  else if (k == "_svs_sample_sigma_m_s") o.svs_sample_sigma = option_nonnegative(key, value);
  else if (k == "_section_azimuth") s.azimuth = nums();
  else if (k == "_section_range") s.range = nums();
  else if (k == "_section_depth") s.depth = nums();
  else if (k == "_section_speed") s.speed = nums();
  else if (k == "_section_sigma") s.sigma = nums();
  else if (k == "_section_bathymetry") s.bathymetry = nums();
  else if (k == "_section_bottom_speed") s.bottom_speed = nums();
  else if (k == "_section_bottom_density") s.bottom_density = nums();
  else if (k == "_section_bottom_attenuation") s.bottom_attenuation = nums();
  else if (k == "_section_bottom_shear_speed") s.bottom_shear_speed = nums();
  else if (k == "_section_bottom_shear_attenuation") s.bottom_shear_attenuation = nums();
  else if (k == "_section_bundle_id") s.bundle_id = value;
  else if (k == "_grid_north") g.north = nums();
  else if (k == "_grid_east") g.east = nums();
  else if (k == "_grid_depth") g.depth = nums();
  else if (k == "_grid_speed") g.speed = nums();
  else if (k == "_grid_sigma") g.sigma = nums();
  else if (k == "_grid_bathymetry") g.bathymetry = nums();
  else if (k == "_grid_bottom_speed") g.bottom_speed = nums();
  else if (k == "_grid_bottom_density") g.bottom_density = nums();
  else if (k == "_grid_bottom_attenuation") g.bottom_attenuation = nums();
  else if (k == "_grid_bottom_shear_speed") g.bottom_shear_speed = nums();
  else if (k == "_grid_bottom_shear_attenuation") g.bottom_shear_attenuation = nums();
  else if (k == "_grid_bundle_id") g.bundle_id = value;
  else return false;
  return true;
}

std::vector<std::pair<std::string, std::string>> environment_option_pairs(const EnvironmentOptions& o) {
  const EnvironmentOptions d;
  std::vector<std::pair<std::string, std::string>> out;
  auto num = [](double v) {
    std::ostringstream s;
    s << std::setprecision(17) << v;
    return s.str();
  };
  if (o.mode != d.mode) out.emplace_back("environment", o.mode);
  if (o.azimuth_step_deg != d.azimuth_step_deg) out.emplace_back("environment_azimuth_step_deg", num(o.azimuth_step_deg));
  if (o.range_step_m != d.range_step_m) out.emplace_back("environment_range_step_m", num(o.range_step_m));
  if (o.svs_check != d.svs_check) out.emplace_back("environment_svs_check", o.svs_check ? "true" : "false");
  if (o.svs_flag_sigmas != d.svs_flag_sigmas) out.emplace_back("environment_svs_flag_sigmas", num(o.svs_flag_sigmas));
  if (o.svs_fallback_sigmas != d.svs_fallback_sigmas) out.emplace_back("environment_svs_fallback_sigmas", num(o.svs_fallback_sigmas));
  if (o.svs_sigma != d.svs_sigma) out.emplace_back("environment_svs_sigma_m_s", num(o.svs_sigma));
  if (o.svs_sample_sigma != d.svs_sample_sigma) out.emplace_back("environment_svs_sample_sigma_m_s", num(o.svs_sample_sigma));
  auto list = [&](const char* name, const std::vector<double>& v) {
    if (!v.empty()) out.emplace_back(name, numbers_text(v));
  };
  const EnvironmentSection& s = o.section;
  list("environment_section_azimuth", s.azimuth);
  list("environment_section_range", s.range);
  list("environment_section_depth", s.depth);
  list("environment_section_speed", s.speed);
  list("environment_section_sigma", s.sigma);
  list("environment_section_bathymetry", s.bathymetry);
  list("environment_section_bottom_speed", s.bottom_speed);
  list("environment_section_bottom_density", s.bottom_density);
  list("environment_section_bottom_attenuation", s.bottom_attenuation);
  list("environment_section_bottom_shear_speed", s.bottom_shear_speed);
  list("environment_section_bottom_shear_attenuation", s.bottom_shear_attenuation);
  if (!s.bundle_id.empty()) out.emplace_back("environment_section_bundle_id", s.bundle_id);
  const EnvironmentGrid& g = o.grid;
  list("environment_grid_north", g.north);
  list("environment_grid_east", g.east);
  list("environment_grid_depth", g.depth);
  list("environment_grid_speed", g.speed);
  list("environment_grid_sigma", g.sigma);
  list("environment_grid_bathymetry", g.bathymetry);
  list("environment_grid_bottom_speed", g.bottom_speed);
  list("environment_grid_bottom_density", g.bottom_density);
  list("environment_grid_bottom_attenuation", g.bottom_attenuation);
  list("environment_grid_bottom_shear_speed", g.bottom_shear_speed);
  list("environment_grid_bottom_shear_attenuation", g.bottom_shear_attenuation);
  if (!g.bundle_id.empty()) out.emplace_back("environment_grid_bundle_id", g.bundle_id);
  return out;
}

EnvironmentSection slice_environment_grid(const EnvironmentGrid& g, double x, double y, double max_range,
                                          double azimuth_step_deg, double range_step) {
  EnvironmentSection s;
  if (g.empty() || !(max_range > 0.0)) return s;
  const std::size_t N = g.north.size(), E = g.east.size(), Z = g.depth.size();
  const auto n_az = static_cast<std::size_t>(std::max(1.0, std::round(360.0 / azimuth_step_deg)));
  double dr = range_step;
  if (!(dr > 0.0)) {
    double fine = std::numeric_limits<double>::infinity();
    for (std::size_t i = 1; i < N; ++i) fine = std::min(fine, g.north[i] - g.north[i - 1]);
    for (std::size_t i = 1; i < E; ++i) fine = std::min(fine, g.east[i] - g.east[i - 1]);
    dr = std::isfinite(fine) ? std::max(fine, max_range / 200.0) : max_range;
  }
  const auto n_r = static_cast<std::size_t>(std::ceil(max_range / dr)) + 1;
  s.range.resize(n_r);
  for (std::size_t k = 0; k < n_r; ++k) s.range[k] = static_cast<double>(k) * dr;
  s.depth = g.depth;
  if (n_az > 1) {
    s.azimuth.resize(n_az);
    for (std::size_t b = 0; b < n_az; ++b) s.azimuth[b] = 2.0 * kPi * static_cast<double>(b) / static_cast<double>(n_az);
  }
  const bool sig = !g.sigma.empty();
  s.speed.resize(n_az * n_r * Z);
  if (sig) s.sigma.resize(n_az * n_r * Z);
  auto take2 = [&](const std::vector<double>& src, std::vector<double>& dst) {
    if (!src.empty()) dst.resize(n_az * n_r);
  };
  take2(g.bathymetry, s.bathymetry);
  take2(g.bottom_speed, s.bottom_speed);
  take2(g.bottom_density, s.bottom_density);
  take2(g.bottom_attenuation, s.bottom_attenuation);
  take2(g.bottom_shear_speed, s.bottom_shear_speed);
  take2(g.bottom_shear_attenuation, s.bottom_shear_attenuation);
  for (std::size_t b = 0; b < n_az; ++b) {
    const double az = n_az > 1 ? s.azimuth[b] : 0.0;
    const double cn = std::cos(az), ce = std::sin(az);
    for (std::size_t k = 0; k < n_r; ++k) {
      const double pn = x + s.range[k] * cn, pe = y + s.range[k] * ce;
      std::size_t n0, n1, e0, e1;
      double wn, we;
      bracket(g.north, pn, n0, n1, wn);
      bracket(g.east, pe, e0, e1, we);
      const double w00 = (1 - wn) * (1 - we), w01 = (1 - wn) * we, w10 = wn * (1 - we), w11 = wn * we;
      for (std::size_t z = 0; z < Z; ++z) {
        auto at = [&](const std::vector<double>& v) {
          return w00 * v[(n0 * E + e0) * Z + z] + w01 * v[(n0 * E + e1) * Z + z] + w10 * v[(n1 * E + e0) * Z + z] +
                 w11 * v[(n1 * E + e1) * Z + z];
        };
        s.speed[(b * n_r + k) * Z + z] = at(g.speed);
        if (sig) s.sigma[(b * n_r + k) * Z + z] = at(g.sigma);
      }
      auto at2 = [&](const std::vector<double>& v, std::vector<double>& dst) {
        if (v.empty()) return;
        // NaN-aware: the finite corners' weighted mean, NaN when none is finite.
        double sw = 0.0, sv = 0.0;
        const double vals[4] = {v[n0 * E + e0], v[n0 * E + e1], v[n1 * E + e0], v[n1 * E + e1]};
        const double ws[4] = {w00, w01, w10, w11};
        for (int q = 0; q < 4; ++q) {
          if (std::isfinite(vals[q]) && ws[q] > 0.0) {
            sw += ws[q];
            sv += ws[q] * vals[q];
          }
        }
        dst[b * n_r + k] = sw > 0.0 ? sv / sw : kNaNv;
      };
      at2(g.bathymetry, s.bathymetry);
      at2(g.bottom_speed, s.bottom_speed);
      at2(g.bottom_density, s.bottom_density);
      at2(g.bottom_attenuation, s.bottom_attenuation);
      at2(g.bottom_shear_speed, s.bottom_shear_speed);
      at2(g.bottom_shear_attenuation, s.bottom_shear_attenuation);
    }
  }
  s.bundle_id = g.bundle_id;
  s.provenance = g.provenance;
  return s;
}

EnvironmentSectionState::EnvironmentSectionState(EnvironmentOptions options) : opt_(std::move(options)) {
  check_environment_options(opt_);
}

bool EnvironmentSectionState::update(const PingRecord& record, double x, double y, double own_depth, double max_range) {
  active_ = false;
  section_ = EnvironmentSection{};
  source_.clear();
  check_.clear();
  misfit_ = misfit_sigma_ = kNaNv;
  sigma_floor_ = 0.0;
  hash_ = 0;
  slices_.clear();
  const double wd = record.environment.water_depth;
  water_ = std::isfinite(wd) && wd > 0.0 ? wd : 0.0;
  if (opt_.mode == "off") return false;
  if (!record.environment.section.empty()) {
    section_ = record.environment.section;
    source_ = "record";
  } else if (!opt_.section.empty()) {
    section_ = opt_.section;
    source_ = "config";
  } else if (!opt_.grid.empty()) {
    section_ = slice_environment_grid(opt_.grid, x, y, max_range, opt_.azimuth_step_deg, opt_.range_step_m);
    if (section_.empty()) return false;
    source_ = "config";
  } else {
    return false;
  }
  // The guard: the section at the vehicle against what the vehicle measures.
  const std::size_t B = section_.n_bearings(), R = section_.range.size(), Z = section_.depth.size();
  double c_sec = 0.0, s_sec = 0.0;
  const bool has_sig = section_.sigma.size() == B * R * Z;
  for (std::size_t b = 0; b < B; ++b) {
    c_sec += interp1(section_.depth, section_.speed.data() + b * R * Z, own_depth);
    if (has_sig) s_sec += interp1(section_.depth, section_.sigma.data() + b * R * Z, own_depth);
  }
  c_sec /= static_cast<double>(B);
  s_sec = has_sig ? s_sec / static_cast<double>(B) : opt_.svs_sigma;
  if (!has_sig) sigma_floor_ = opt_.svs_sigma;
  const double c_meas = record.environment.sound_speed;
  if (!opt_.svs_check) {
    check_ = "unchecked";
  } else {
    double m = kNaNv;
    if (std::isfinite(c_meas) && c_meas > 0.0) m = c_meas - c_sec;
    const auto& pd = record.environment.profile_depth;
    const auto& ps = record.environment.profile_speed;
    if (pd.size() >= 2 && pd.size() == ps.size()) {
      const double mp = interp1(pd, ps.data(), own_depth) - c_sec;
      if (std::isfinite(mp) && (!std::isfinite(m) || std::abs(mp) > std::abs(m))) m = mp;
    }
    if (!std::isfinite(m)) {
      check_ = "unchecked";
    } else {
      misfit_ = m;
      misfit_sigma_ = std::hypot(s_sec, opt_.svs_sample_sigma);
      if (std::abs(m) > opt_.svs_fallback_sigmas * misfit_sigma_) {
        check_ = "fallback";
        return false;
      }
      if (std::abs(m) > opt_.svs_flag_sigmas * misfit_sigma_) {
        check_ = "widened";
        sigma_floor_ = std::max(sigma_floor_, std::abs(m));
      } else {
        check_ = "consistent";
      }
    }
  }
  hash_ = environment_section_hash(section_, water_, sigma_floor_);
  active_ = true;
  return true;
}

const RaySection2D& EnvironmentSectionState::slice(double world_bearing, const std::vector<double>** sigma) const {
  long long key = 0;
  if (section_.n_bearings() > 1) {
    double b = std::fmod(world_bearing, 2.0 * kPi);
    if (b < 0.0) b += 2.0 * kPi;
    key = std::llround(b * 1e9);
  }
  auto it = slices_.find(key);
  if (it == slices_.end()) {
    std::vector<double> sig;
    RaySection2D s = slice_environment_section(section_, world_bearing, water_, sigma_floor_, &sig);
    it = slices_.emplace(key, std::make_pair(std::move(s), std::move(sig))).first;
  }
  if (sigma != nullptr) *sigma = &it->second.second;
  return it->second.first;
}

double EnvironmentSectionState::ray_depth(double own_depth, double level, double slant, double world_bearing,
                                          double sound_speed) const {
  return ray_depth_arcs_section(own_depth, level, slant, slice(world_bearing), sound_speed);
}

double EnvironmentSectionState::depth_sigma(double own_depth, double level, double slant, double world_bearing,
                                            double gradient_sigma, bool nonlinear, double sound_speed) const {
  const std::vector<double>* sig = nullptr;
  const RaySection2D& s = slice(world_bearing, &sig);
  return profile_depth_sigma_section(own_depth, level, slant, s, *sig, gradient_sigma, true, nonlinear, sound_speed);
}

void EnvironmentSectionState::fill_multipath(MultipathProfile& mp, double world_bearing) const {
  if (!active_) return;
  const std::vector<double>* sig = nullptr;
  mp.section = slice(world_bearing, &sig);
  mp.section_sigma = *sig;
  mp.has_section = true;
  std::uint64_t bits = 0;
  const double wb = section_.n_bearings() > 1 ? world_bearing : 0.0;
  std::memcpy(&bits, &wb, sizeof(bits));
  mp.section_hash = hash_ ^ (bits * 1099511628211ULL);
}

LadderProfile EnvironmentSectionState::ladder_profile(const SoundSpeedLadder& ladder, double bearing, double own_depth,
                                                        double sound, double water, double gradient_sigma) const {
  if (!active_) throw std::logic_error("no active environment section");
  // update() already checked both the local sample and cast. Do not run a
  // second, different guard on a single bearing. Only the active branch of
  // evaluate_section is used, so no 1-D fallback inputs are needed here.
  auto p = ladder.evaluate_section(0, 0., 0., own_depth, sound, true, water, {}, {}, 0., gradient_sigma,
                                   section_, bearing, false, sigma_floor_);
  p.check = check_;
  p.misfit = misfit_;
  p.misfit_sigma = misfit_sigma_;
  return p;
}

std::string EnvironmentSectionState::report_json() const {
  if (source_.empty()) return "";
  std::ostringstream s;
  s << std::setprecision(10) << "\"environment_section\": \"" << source_ << "\", \"environment_check\": \"" << check_ << "\"";
  if (std::isfinite(misfit_)) s << ", \"environment_misfit_m_s\": " << misfit_ << ", \"environment_misfit_sigma_m_s\": " << misfit_sigma_;
  return s.str();
}

}  // namespace sonar::live
