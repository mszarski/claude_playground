// The live chain's imaging through a depth-only sound-speed profile (sonar-87rm, D-353): the chain's range x bearing
// map made by the backprojection kernel with each leg's travel time through the profile (recon::BpProfileTable)
// instead of range over the record's one speed. The offline imaging path has done this since D-332
// (python/gpusonar/recon/profile.py `profile_table`, `table_for`); this file is the C++ port of those two functions
// that both live-chain engines use (live.py calls it through the binding `core.LiveImagingProfile`), so that the two
// engines image through the same tables.
//
//   profile_table  recon/profile.py `profile_table`, operation for operation (its knots as sim/refraction.py
//                  LayeredProfile builds them, its angle grid `_angle_grid`, `_drop_jumps`, the angle margin): the
//                  tables are libs/sim refraction.cpp `first_arrival_table`'s, the one solver both use.
//                  tests/python/test_live_imaging_profile.py holds it equal to the Python function.
//   ImagingProfile the chain's sizing and cache: one table per distinct (sensor depths, record speed, reach, depth
//                  span), sized as `table_for` sizes it but with the reach and the depth span rounded outwards to whole
//                  table steps (ours: so that a vehicle at a steady depth reuses its table ping after ping), the depths
//                  measured from `surface_z` (elevation.surface_z), and nodes in sensor depth spaced `dzs` (linear
//                  between) whenever the receiver moves vertically during the echo's flight (recon/profile.py lists
//                  only the ends of that motion as exact depths, which the kernel then misses between them).
//                  Two departures from the offline correction, both for the chain (ours): the profile is anchored to the
//                  record's sound speed at the array as the ladder's supplied rung anchors elevation.ssp (anchor_local:
//                  the speed at the array's depth made the measured one, the difference carried to other depths with
//                  the Gaussian weight exp(-dz^2 / 2 L^2), L = anchor_decay_m, 0 a uniform shift; environment.cpp), so
//                  a climatology's absolute offset does not scale the map's ranges; and a node with no boundary-free
//                  path (a shadow zone, or dropped around a jump) holds the straight line at the record's speed
//                  (excess 0, dsin 0) instead of NaN, so that water keeps the one-speed map; such map points are
//                  counted (`fallback_count`, the report's imaging_fallback_pixels).
//
// What it does not do: the chain's fan lies in the array's plane, so the correction is exact for an echo at the array's
// own depth and partial for one above or below it (D-332: a line array measures no depth). The earliest path without a
// surface or bottom contact is the only one corrected; where there is none the map is the one-speed map. Host code; the
// tables go to the kernel on any backend.
#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <vector>

#include "sonar/core/record.hpp"
#include "sonar/recon/backproject.hpp"

namespace sonar::live {

struct MapGeometry;

/// recon/profile.py's defaults (DEFAULT_DR, DEFAULT_DZ, DEFAULT_DZS, MAX_EXACT_DEPTHS, DEFAULT_JUMP_TOL), max_turns 2
/// and tol 1e-11 as `profile_table` takes them; their sources are stated there.
inline constexpr double kProfileDr = 0.25;
inline constexpr double kProfileDz = 0.05;
inline constexpr double kProfileDzs = 0.02;
inline constexpr int kProfileMaxExactDepths = 16;
inline constexpr double kProfileJumpTol = 4.0e-8;

/// The launch-angle fan the first-arrival solver brackets its roots on: sim/refraction.py `_angle_grid` (np.geomspace
/// and np.arange as NumPy computes them, then np.unique).
std::vector<double> refracted_angle_grid();

/// A profile's knots as sim/refraction.py LayeredProfile builds them (the first speed continued to the surface, the
/// last gradient to the bottom; `water_depth` NaN: no bottom, the last gradient continued to 20 km).
struct ProfileKnots {
  std::vector<double> depth, speed;
  double bottom = 0.0;
  bool has_bottom = false;
};
ProfileKnots layered_knots(const std::vector<double>& depth, const std::vector<double>& speed, double water_depth);

/// The kernel's tables, owned; `view` points into them (do not copy an ImagingTable and keep the copy's view).
struct ImagingTable {
  std::uint64_t id = 0;                ///< unique monotonic ID per built table instance, for device-buffer caches
  std::vector<float> excess, dsin;     ///< [n_zs, nz, nr]
  std::vector<std::uint8_t> fallback;  ///< [n_zs, nz, nr] 1: no boundary-free path, the straight line held (ImagingProfile only)
  bool any_fallback = false;           ///< true if any node in `fallback` is non-zero
  std::int64_t summary_is_count = 0, summary_nz_cells = 0, summary_n_rb = 0;
  std::vector<std::uint8_t> cell_block_summary;  ///< [is_count, nz_cells, n_rb] 64-ir-cell bitmask: 1=has_good, 2=has_bad
  recon::BpProfileTable view;
  ImagingTable() = default;
  ImagingTable(const ImagingTable&) = delete;
  ImagingTable& operator=(const ImagingTable&) = delete;
};

/// recon/profile.py `profile_table` (same arguments; water_depth NaN: none). `allow_exact` false: nodes `dzs` apart
/// whatever the number of distinct depths (the chain's choice for a receiver that moves vertically; true is Python's).
std::shared_ptr<const ImagingTable> profile_table(const std::vector<double>& depth, const std::vector<double>& speed,
                                                  double water_depth, const std::vector<double>& sensor_depths, double c_ref,
                                                  double max_range, double z_lo, double z_hi, double dr = kProfileDr,
                                                  double dz = kProfileDz, double dzs = kProfileDzs, int max_turns = 2,
                                                  double tol = 1e-11, double jump_tol = kProfileJumpTol, bool allow_exact = true);

/// What a table for one record and one set of image points needs (the cache's key).
struct ImagingTableSpec {
  std::vector<double> sensor_depths;  ///< below the surface (m)
  std::vector<double> knot_depth, knot_speed;  ///< the profile anchored at the array (below the surface)
  double c_ref = 0.0, max_range = 0.0, z_lo = 0.0, z_hi = 0.0;
  bool allow_exact = true;
  bool operator==(const ImagingTableSpec& o) const {
    return sensor_depths == o.sensor_depths && knot_depth == o.knot_depth && knot_speed == o.knot_speed && c_ref == o.c_ref && max_range == o.max_range && z_lo == o.z_lo && z_hi == o.z_hi &&
           allow_exact == o.allow_exact;
  }
};
/// `table_for`'s sizing for one record (its transmitter and its receive reference point, the array centre) and these
/// points, depths below `surface_z`, reach and depth span rounded outwards to whole steps (see the file's comment).
ImagingTableSpec imaging_table_spec(const PingRecord& record, const std::vector<Vec3d>& points, double surface_z);
/// O(n_b + n_r) counterpart for a polar fan `origin + dirs[b] * fine_ranges[s]`: exact match to `imaging_table_spec`
/// by convexity of horizontal range and linearity of z along each ray `dirs[b]`.
ImagingTableSpec imaging_table_spec_for_grid(const PingRecord& record, const Vec3d& origin, const std::vector<Vec3d>& dirs,
                                             const std::vector<double>& fine_ranges, double surface_z);
ImagingTableSpec imaging_table_spec_for_grid(const PingRecord& record, const MapGeometry& g,
                                             const std::vector<double>& fine_ranges, double surface_z);

/// The chain's profile and its tables. `table` returns the kernel's table for a record and its map's points, built
/// once per distinct spec (the last `kCacheSize` kept), its depths moved back by `surface_z` into the record's frame.
class ImagingProfile {
 public:
  static constexpr std::size_t kCacheSize = 8;
  /// `anchor_local` (default on): the profile anchored to the record's sound speed at the array (file comment);
  /// `anchor_decay_m` its vertical scale (0: a uniform shift).
  ImagingProfile(const EnvironmentSection& section, double water_depth, double surface_z);
  ImagingProfile(std::vector<double> depth, std::vector<double> speed, double water_depth, double surface_z,
                 bool anchor_local = true, double anchor_decay_m = 0.0);
  std::shared_ptr<const ImagingTable> table(const PingRecord& record, const std::vector<Vec3d>& points);
  std::shared_ptr<const ImagingTable> table_for_grid(const PingRecord& record, const Vec3d& origin,
                                                     const std::vector<Vec3d>& dirs, const std::vector<double>& fine_ranges);
  std::shared_ptr<const ImagingTable> table_for_grid(const PingRecord& record, const MapGeometry& g,
                                                     const std::vector<double>& fine_ranges);
  /// The map points of `points` that take the straight line on either leg (a table corner without a boundary-free path,
  /// or outside the tables), looked up as the kernel does from the transmitter and the receive reference point at
  /// transmit (the receiver's travel during the flight is left out of this count).
  static std::int64_t fallback_count(const ImagingTable& table, const PingRecord& record, const std::vector<Vec3d>& points);
  /// Fast grid counterpart over `origin + dirs[b] * fine_ranges[s]` without allocating `points`: exact `==` parity
  /// with `fallback_count` across level, tilted, rolled, and bistatic geometries.
  static std::int64_t fallback_count_for_grid(const ImagingTable& table, const PingRecord& record, const Vec3d& origin,
                                              const std::vector<Vec3d>& dirs, const std::vector<double>& fine_ranges);
  static std::int64_t fallback_count_for_grid(const ImagingTable& table, const PingRecord& record, const MapGeometry& g,
                                              const std::vector<double>& fine_ranges);
  /// Apparent travel-time range 0.5 * c * tau corresponding to map range `r_map` along `bearing` on `row_rec`'s fan
  /// (D-353/D-362: `r_map + 0.5 * c * (excess_tx + excess_rx)` from the cached table, so stages that index raw
  /// pulse-compressed samples via `2 * r / c` — SBL gate, grating veto, elevation, multipath depth — centre on the echo).
  double sample_range(const PingRecord& row_rec, double r_map, double bearing) const;
  /// Tables built so far (a rebuild each ping means the cache misses: a diving vehicle, a changing record speed).
  std::int64_t builds() const { return builds_; }
  /// The chain's running count of map points held straight (fallback_count of each map), taken once a ping.
  void add_fallbacks(std::int64_t n) { fallbacks_ += n; }
  std::int64_t take_fallbacks() {
    const std::int64_t n = fallbacks_;
    fallbacks_ = 0;
    return n;
  }

 private:
  std::shared_ptr<const ImagingTable> table_from_spec(ImagingTableSpec spec, const PingRecord& record);

  EnvironmentSection section_;
  std::vector<double> depth_, speed_;
  double water_depth_, surface_z_;
  bool anchor_local_;
  double anchor_decay_m_;
  std::list<std::pair<ImagingTableSpec, std::shared_ptr<const ImagingTable>>> cache_;
  std::int64_t builds_ = 0;
  std::int64_t fallbacks_ = 0;
};

}  // namespace sonar::live
