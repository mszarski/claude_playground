// The live chain's range-dependent environment (pkg/w11-liverange, docs/tasks/LIVE_RANGE_DEPENDENT.md Sec. 4-5, D-420).
//
// Once a ping the chain asks this class which 2-D/3-D sound-speed section (with bathymetry and seabed geoacoustics) it
// works through, if any:
//
//   chain.environment.mode auto (kDefaultEnvironmentMode, the one switch): the record's environment/section when it
//   carries one (schema 1.2.0), else a section given in configuration (chain.environment.section / file: a polar
//   section about the vehicle, or a world-fixed NED grid sliced about each ping's (x, y) every azimuth_step_deg out
//   to the receive window's reach), else none: the chain's 1-D code path, bit for bit as before.
//   mode off: none, whatever the record or the configuration carries.
//
// Consistency guard (ours, mirroring SoundSpeedLadder's svs_check): the section's speed at the vehicle (r = 0, the own
// depth; the mean over its azimuth sectors, which all start at the vehicle) against the record's measured sound speed
// and, where the record carries a profile, that profile at the own depth (the larger misfit counts). Sigma of the
// misfit: hypot(section sigma there, else svs_sigma_m_s; svs_sample_sigma_m_s). Above svs_flag_sigmas: "widened", every
// sigma of the section raised to at least |misfit|. Above svs_fallback_sigmas: "fallback", the section is not used this
// ping (the 1-D chain), so stale or corrupt service data cannot make results worse than without it.
//
// Both engines use this class (live.py through the binding core.LiveEnvironmentSection), so they resolve, slice and
// trace alike. The tracing itself is raytrace.hpp's SectionRayStepper / SectionRayFan.
#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "sonar/core/record.hpp"
#include "sonar/live/raytrace.hpp"

namespace sonar::live {
class SoundSpeedLadder;
struct LadderProfile;

struct MultipathProfile;

/// The one switch for the owner: "auto" uses range data where a record or the configuration carries it; with none the
/// chain is today's, bit for bit. "off" never does.
inline constexpr const char* kDefaultEnvironmentMode = "auto";

/// A world-fixed NED grid of the water (configuration): north [Nn], east [Ne] (m, the records' world frame), depth [Z]
/// (m below the surface), speed [Nn * Ne * Z] row-major [n][e][z]; optional sigma [Nn * Ne * Z]; bathymetry and bottom_*
/// [Nn * Ne] (NaN: the record's water depth there).
struct EnvironmentGrid {
  std::vector<double> north, east, depth, speed, sigma;
  std::vector<double> bathymetry, bottom_speed, bottom_density, bottom_attenuation, bottom_shear_speed,
      bottom_shear_attenuation;
  std::string bundle_id, provenance;
  bool empty() const { return north.empty() || east.empty() || depth.empty() || speed.empty(); }
};

struct EnvironmentOptions {
  std::string mode = kDefaultEnvironmentMode;  ///< auto or off
  EnvironmentSection section;                  ///< a polar section from configuration (azimuths world NED)
  EnvironmentGrid grid;                        ///< a world-fixed grid from configuration (sliced about each ping)
  double azimuth_step_deg = 15.0;              ///< the grid's slicing: one sector every this many degrees
  double range_step_m = 0.0;                   ///< the grid's slicing: range step (0: the grid's finer spacing, at most 200 steps)
  bool svs_check = true;
  double svs_flag_sigmas = 3.0, svs_fallback_sigmas = 6.0;
  double svs_sigma = 1.0;          ///< m/s: the section's sigma where it carries none
  double svs_sample_sigma = 0.05;  ///< m/s: the sound-speed sensor's own
};

/// Throws std::invalid_argument on a bad option set or a malformed configured section or grid.
void check_environment_options(const EnvironmentOptions& o);
/// Set one `environment*` key (the options file's and live.py's flat form); false when the key is not one of them.
bool set_environment_option(EnvironmentOptions& o, const std::string& key, const std::string& value);
/// The configured keys as `key=value` lines (the flat form set_environment_option reads), empty for the defaults.
std::vector<std::pair<std::string, std::string>> environment_option_pairs(const EnvironmentOptions& o);

/// A polar section about (x, y) sliced out of a world grid: `n_az` sectors from 0 every 2 pi / n_az, ranges 0 to
/// `max_range` every `range_step` (bilinear in north/east, held at the grid's edge).
EnvironmentSection slice_environment_grid(const EnvironmentGrid& g, double x, double y, double max_range,
                                          double azimuth_step_deg, double range_step = 0.0);

/// The resolver: `update` once a ping, then slices and traces along world bearings.
class EnvironmentSectionState {
 public:
  explicit EnvironmentSectionState(EnvironmentOptions options = {});
  /// Resolve this ping's section (see the file's comment). `x`, `y`: the array's world position; `own_depth` below the
  /// surface; `max_range` the receive window's reach (m, for slicing a configured grid). True when a section is in use.
  bool update(const PingRecord& record, double x, double y, double own_depth, double max_range);
  /// Project the already guarded section onto the look direction for this ping.
  LadderProfile ladder_profile(const SoundSpeedLadder& ladder, double bearing, double own_depth,
                               double sound, double water, double gradient_sigma) const;
  bool active() const { return active_; }
  const EnvironmentOptions& options() const { return opt_; }
  const EnvironmentSection& section() const { return section_; }
  const std::string& source() const { return source_; }  ///< "", "record" or "config"
  const std::string& check() const { return check_; }    ///< "", "consistent", "widened", "fallback", "unchecked"
  double misfit() const { return misfit_; }
  double misfit_sigma() const { return misfit_sigma_; }
  /// m/s: the floor every sigma of the section is raised to (|misfit| when widened; svs_sigma when it carries none).
  double sigma_floor() const { return sigma_floor_; }
  std::uint64_t hash() const { return hash_; }
  double water_depth() const { return water_; }
  /// The (r, z) slice along a world NED bearing (rad) and its sigma [R * Z] (floor applied). Cached per bearing.
  const RaySection2D& slice(double world_bearing, const std::vector<double>** sigma = nullptr) const;
  /// ray_depth_arcs through the slice: the depth below the surface at slant range `slant` from elevation `level`.
  double ray_depth(double own_depth, double level, double slant, double world_bearing, double sound_speed) const;
  /// profile_depth_sigma through the slice (environment.hpp profile_depth_sigma_section).
  double depth_sigma(double own_depth, double level, double slant, double world_bearing, double gradient_sigma,
                     bool nonlinear, double sound_speed) const;
  /// Fill `mp` (has_section, section, section_sigma, section_hash) for the coverage picture along `world_bearing`.
  void fill_multipath(MultipathProfile& mp, double world_bearing) const;
  /// The detection report's members: "environment_section": source, "environment_check": check (and the misfit), or
  /// "" when no section was carried or configured. A fallback is said too (no section used).
  std::string report_json() const;

 private:
  EnvironmentOptions opt_;
  bool active_ = false;
  EnvironmentSection section_;
  std::string source_, check_;
  double misfit_ = std::numeric_limits<double>::quiet_NaN(), misfit_sigma_ = std::numeric_limits<double>::quiet_NaN();
  double sigma_floor_ = 0.0, water_ = 0.0;
  std::uint64_t hash_ = 0;
  mutable std::map<long long, std::pair<RaySection2D, std::vector<double>>> slices_;
};

}  // namespace sonar::live
