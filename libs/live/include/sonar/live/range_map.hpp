// Echo time to horizontal range through the record's sound-speed profile (sonar-iiql; the owner, 2026-12-08: "use the
// record and have a default that is flat", then "flat only when no profile is present, otherwise use it").
//
// The chain turns a two-way time into range with the record's one speed: r_flat = c_rec * t / 2 (the detector's map is
// built on it). Where the water has a profile and every path to a target is refracted or bounced, the sound covers
// horizontal range at another effective speed and r_flat is biased (12 km in 100 m of summer water: about 200 m too far,
// the first arrivals bottom-bounced at an effective ~1494 m/s against 1522 m/s at the array). This file gives the
// correction, both engines use it (live.py through the binding `core.LiveRangeMapper`), so the two engines map alike.
//
// Method (ours). From the receive depth z_r (the array's, below the surface) a fan of rays is traced through the record's
// profile with its bed (libs/live raytrace.hpp RayFan: the chain's own ray calculation, written from the layered-profile
// derivation; not the simulator's tracer, so the chain does not invert the simulator's own numbers) and read at a range
// grid at three target depths: the nominal one (default: the array's own) and the two ends of a stated interval
// (default: the surface to the bed). At each grid range the FIRST
// arrival's one-way time T_d(r) is kept (the chain times detections on their leading edge, D-158), made non-decreasing
// along range (running maximum) and inverted linearly. For a detection at r_flat, t1 = r_flat / c_rec and
//
//     r = r_flat + (R_d(t1) - R_iso_d(t1)),    R_iso_d(t1) = sqrt((c_rec t1)^2 - (z_d - z_r)^2)
//
// with d the nominal depth: the profile's part of the correction only. R_iso is what the same first arrival gives in
// water of the record's one speed (the direct path), so a record whose profile is the record's speed everywhere maps to
// r_flat exactly, and the chain's other conventions (the slant range taken as horizontal) are kept as they were. The
// spread of the correction over the three depths, half of max - min, is the range sigma reported.
//
// Not done: the transmitter's own depth (the array's is used for both legs: monostatic); water that changes with range
// (the record carries one profile); bottom penetration; which arrival the detector really times when the first one is
// below the threshold and a later family is not (tests/python/test_range_map.py measures what that costs). A grid range
// whose nominal depth no ray reaches (a true shadow, or past the fan) has no time: a detection whose time falls there is
// left at r_flat and said to be (`status` FlatShadow).
#pragma once

#include <cstdint>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include "sonar/core/record.hpp"

namespace sonar::live {

/// The chain's `range_mapping` section (live.py DEFAULTS["range_mapping"] the same).
struct RangeMappingOptions {
  /// "auto" (default): the record's profile when it carries one whose speeds differ, else the record's one speed;
  /// "flat": always the record's one speed (the chain before sonar-iiql, bit for bit).
  std::string mode = "auto";
  /// m below the surface: the bed, an explicit override of the record's `environment.water_depth`; NaN: the record's. No
  /// bed from either: no table (a table on a guessed bed was wrong by up to 330 m; status FlatNoBed)
  double water_depth = kNaN;
  /// m: the nominal target depth the table is built for; NaN: the array's own depth (the plane the map is in, as D-353's
  /// imaging takes it: a line array measures no depth)
  double target_depth = kNaN;
  /// m: the interval whose spread is the reported range sigma; NaN: the whole water column, the surface to the bed (no
  /// bed: to the profile's deepest sample)
  double depth_lo = kNaN, depth_hi = kNaN;
  /// m/s: the one-sigma error of the record's profile (a cast's or a climatology's: the record does not say which); its
  /// share of the range sigma is r x sigma / c (ours, first order). 0 (default): none claimed, the sigma is the depth's only.
  double profile_sigma = 0.0;
  /// Which arrival a detection's time is taken as. "leading_edge" (default): the first arrival whose level is within the
  /// detection's own margin of the strongest at that range (the margin is the caller's: the chain passes the detection's
  /// SNR over `min_snr_db`, what the detector could see below its strongest; ours); "first": the first arrival whatever its
  /// level. Levels: spreading (RayFan) and, with a bottom given, |R| of the bed per bottom contact (surface |R| = 1).
  std::string arrival = "leading_edge";
  /// dB: the leading_edge margin's cap, whatever the detection's SNR: arrivals more than this below the strongest family
  /// at that range do not set the time the detector reports (ours, from the 2026-12-09 A10G runs: first arrivals 4.8 to
  /// 10 dB under the strongest family were not timed at Iceland-Faroe 12 km and Levantine 4 to 12 km; one value for every
  /// site, not tuned per site). The sigma takes the family ambiguity: half the distance to the first-arrival map.
  double arrival_margin_db = 3.0;
  double bottom_speed = 0.0, bottom_density = 0.0, bottom_attenuation = 0.0;   ///< the bed for the levels; speed 0: no bottom loss
  double step = 10.0;          ///< m: the table's range grid (ours)
  double max_angle_deg = 30.0; ///< the fan's half width at the array (ours)
  std::int64_t rays = 2001;    ///< rays in the fan (ours)
  int max_bounces = 400;       ///< surface and bottom reflections a ray may make (ours: enough for 30 deg in 50 m to 15 km)
  double depth_quantum = 0.5;  ///< m: the receive depth is rounded to this for the cache (a vehicle at a steady depth reuses its table)
  static bool same(double a, double b) { return (a != a && b != b) || a == b; }
  bool operator==(const RangeMappingOptions& o) const {
    return mode == o.mode && same(water_depth, o.water_depth) &&
           same(target_depth, o.target_depth) && same(depth_lo, o.depth_lo) && same(depth_hi, o.depth_hi) && profile_sigma == o.profile_sigma && arrival == o.arrival && arrival_margin_db == o.arrival_margin_db &&
           bottom_speed == o.bottom_speed && bottom_density == o.bottom_density && bottom_attenuation == o.bottom_attenuation && step == o.step &&
           max_angle_deg == o.max_angle_deg && rays == o.rays && max_bounces == o.max_bounces && depth_quantum == o.depth_quantum;
  }
};

enum class RangeMapStatus : int {
  Off = 0,          ///< not applied: mode flat, or the record carries no profile (or one of one speed); nothing reported
  Profile = 1,      ///< mapped through the profile
  FlatShadow = 2,   ///< the profile is there but no ray reaches the nominal depth at this time: left at r_flat, flagged
  FlatOutside = 3,  ///< the time is outside the table (outside the receive window it was sized for): left at r_flat, flagged
  FlatNoBed = 4,    ///< the profile is there but no water depth (record NaN, no override): no table, left at r_flat, flagged
};
const char* range_map_status_name(RangeMapStatus s);

struct RangeMapResult {
  double range = 0.0;        ///< m: what the chain reports (r_flat when not Profile)
  double correction = 0.0;   ///< m: range - r_flat
  double sigma = 0.0;        ///< m: half the correction's spread over the depth interval (0 when not Profile)
  RangeMapStatus status = RangeMapStatus::Off;
};

/// One table: one profile, bed, receive depth, record speed and grid.
struct RangeMapTable {
  double c_rec = 0.0, z_r = 0.0;
  std::vector<double> depths;           ///< nominal first, then the interval's ends
  std::vector<double> ranges;           ///< m, increasing
  std::vector<std::vector<double>> t1;  ///< [depth][range] one-way first-arrival time, non-decreasing over finite runs; NaN: none
  /// [depth][range]: every arrival (one-way time, level dB re its strongest), earliest first
  std::vector<std::vector<std::vector<std::pair<double, double>>>> arrivals;
  /// `margin_db` infinite: the first arrival (t1); finite: the first within margin_db of the strongest at each range.
  RangeMapResult map(double r_flat, double margin_db = std::numeric_limits<double>::infinity()) const;
};

/// The table for these inputs (no cache). `profile_depth` below the surface; `water_depth` NaN or <= 0: no bed.
std::shared_ptr<const RangeMapTable> build_range_map(const std::vector<double>& profile_depth, const std::vector<double>& profile_speed,
                                                     double water_depth, double receive_depth, double c_rec, double r_lo, double r_hi,
                                                     const RangeMappingOptions& options);

/// Forward declaration for 2-D section range mapping.
struct RaySection2D;

/// The table for a 2-D range-dependent slice (no cache).
std::shared_ptr<const RangeMapTable> build_section_range_map(const RaySection2D& sec, double receive_depth, double c_rec,
                                                             double r_lo, double r_hi, const RangeMappingOptions& options);

/// The chain's mapper: `prepare` once a ping (the table is reused while the profile, the bed, the rounded receive depth,
/// the record's speed and the window's grid stay the same; the last kCacheSize kept), then `map` per detection.
class RangeMapper {
 public:
  static constexpr std::size_t kCacheSize = 8;
  explicit RangeMapper(RangeMappingOptions options = {});
  /// Whether this ping is mapped: mode auto and the record carries a profile (>= 2 samples, equal lengths) whose speeds
  /// are not all one value. `receive_depth` below the surface; `water_depth` as resolved by the caller (NaN: none).
  bool prepare(const PingRecord& record, double receive_depth, double water_depth);
  /// Same, with an active 2-D/3-D EnvironmentSection (falls back cleanly to `prepare` when `section` is empty).
  bool prepare_section(const PingRecord& record, double receive_depth, double water_depth,
                       const EnvironmentSection& section, double min_sigma_floor = 0.0);
  /// Off when the last prepare said no; FlatNoBed when it said yes without a bed. `margin_db`: see `arrival` (ignored
  /// with arrival "first").
  RangeMapResult map(double r_flat, double margin_db = std::numeric_limits<double>::infinity()) const;
  /// Bearing-aware lookup when `prepare_section` cached multi-sector tables; delegates to `map` otherwise.
  RangeMapResult map_at_bearing(double r_flat, double margin_db = std::numeric_limits<double>::infinity(),
                                double world_bearing_rad = 0.0) const;
  bool active() const { return static_cast<bool>(table_) || static_cast<bool>(section_tables_); }
  /// Where the last prepared table's bed came from: "config" (the override), "record", or "" (none).
  const std::string& bed_source() const { return bed_source_; }
  std::int64_t builds() const { return builds_; }
  const RangeMappingOptions& options() const { return opt_; }
  /// Depth metadata is available before tracing any bearing.
  const std::vector<double>& depths() const {
    static const std::vector<double> empty;
    return table_ ? table_->depths : (section_tables_ ? section_tables_->depths : empty);
  }
  /// Count bearings whose tables are available, including identical slices sharing one table.
  std::size_t ready_bearings() const;
  /// Explicit table inspection traces the first bearing if necessary.
  const RangeMapTable* table() const {
    return table_ ? table_.get() : ((section_tables_ && !section_tables_->tables.empty()) ? section_tables_->tables.front().get().get() : nullptr);
  }

 private:
  struct Key {
    std::vector<double> depth, speed;
    double water = 0.0, z_r = 0.0, c = 0.0, lo = 0.0, hi = 0.0;
    bool operator==(const Key& o) const;
  };
  struct SectionTables {
    std::vector<double> azimuth;
    std::vector<double> depths;
    std::vector<std::shared_future<std::shared_ptr<const RangeMapTable>>> tables;
    std::vector<double> sigma;
  };
  struct SectionKey {
    std::vector<double> azimuth, range, depth, speed, sigma, bathymetry;
    std::vector<double> b_spd, b_den, b_att, b_ss, b_sa;
    double water = 0.0, z_r = 0.0, c = 0.0, lo = 0.0, hi = 0.0, sigma_floor = 0.0;
    bool operator==(const SectionKey& o) const;
  };
  RangeMappingOptions opt_;
  std::list<std::pair<Key, std::shared_ptr<const RangeMapTable>>> cache_;
  std::list<std::pair<SectionKey, std::shared_ptr<const SectionTables>>> section_cache_;
  std::shared_ptr<const RangeMapTable> table_;
  std::shared_ptr<const SectionTables> section_tables_;
  bool no_bed_ = false;
  std::string bed_source_;
  std::int64_t builds_ = 0;
};

}  // namespace sonar::live
