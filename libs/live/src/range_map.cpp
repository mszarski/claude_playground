// Echo time to horizontal range through the record's sound-speed profile (sonar-iiql). The method and what it leaves
// out: range_map.hpp.
#include "sonar/live/range_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "sonar/live/raytrace.hpp"

namespace sonar::live {
namespace {
constexpr double kDegRad = 3.14159265358979323846 / 180.0;
constexpr std::size_t kChunk = 96;   // grid ranges per fan: bounds the fan's memory (ranges x rays ends) whatever the window

// The one-way time at `t1` along one depth's table: the horizontal range, NaN when no finite pair brackets it
// (`outside` set when t1 lies before the table's first time or after its last and that end of the table is lit).
double invert(const std::vector<double>& r, const std::vector<double>& t, double t1, bool& outside) {
  outside = false;
  double first = std::numeric_limits<double>::quiet_NaN(), last = first;
  for (double v : t) {
    if (std::isfinite(v)) {
      if (!std::isfinite(first)) first = v;
      last = v;
    }
  }
  // Outside the table only where the table's own end is lit there; a time before the first lit range with the table's
  // first range in shadow (or no lit range at all) is a shadow.
  if (!std::isfinite(first)) return std::numeric_limits<double>::quiet_NaN();
  if (t1 < first || t1 > last) {
    outside = (t1 < first && std::isfinite(t.front())) || (t1 > last && std::isfinite(t.back()));
    return std::numeric_limits<double>::quiet_NaN();
  }
  for (std::size_t k = 0; k + 1 < t.size(); ++k) {
    const double a = t[k], b = t[k + 1];
    if (!(std::isfinite(a) && std::isfinite(b))) continue;
    if (t1 >= a && t1 <= b) {
      if (b == a) return r[k];
      return r[k] + (t1 - a) / (b - a) * (r[k + 1] - r[k]);
    }
  }
  return std::numeric_limits<double>::quiet_NaN();   // in a gap: a shadow between two lit stretches
}
}  // namespace

const char* range_map_status_name(RangeMapStatus s) {
  switch (s) {
    case RangeMapStatus::Profile: return "profile";
    case RangeMapStatus::FlatShadow: return "flat_shadow";
    case RangeMapStatus::FlatOutside: return "flat_outside_table";
    case RangeMapStatus::FlatNoBed: return "flat_no_bed";
    default: return "off";
  }
}

RangeMapResult RangeMapTable::map(double r_flat, double margin_db) const {
  RangeMapResult out;
  out.range = r_flat;
  if (!(std::isfinite(r_flat) && r_flat > 0.0) || depths.empty()) {
    out.status = RangeMapStatus::FlatOutside;
    return out;
  }
  const double t_one = r_flat / c_rec;
  // The arrival a detection is timed on, per range: the first one (t1), or the first within margin_db of the strongest
  // there (the leading edge of what the detector could see), made non-decreasing as t1 is.
  std::vector<double> tm;
  auto times = [&](std::size_t d) -> const std::vector<double>& {
    if (!std::isfinite(margin_db) || arrivals.empty()) return t1[d];
    tm.assign(ranges.size(), std::numeric_limits<double>::quiet_NaN());
    double run = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < ranges.size(); ++k) {
      for (const auto& a : arrivals[d][k]) {
        if (a.second >= -margin_db) {
          run = std::max(run, a.first);
          tm[k] = run;
          break;
        }
      }
    }
    return tm;
  };
  double lo = std::numeric_limits<double>::infinity(), hi = -lo, nominal = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t d = 0; d < depths.size(); ++d) {
    bool outside = false;
    const double r = invert(ranges, times(d), t_one, outside);
    if (!std::isfinite(r)) {
      if (d == 0) {
        out.status = outside ? RangeMapStatus::FlatOutside : RangeMapStatus::FlatShadow;
        return out;
      }
      continue;
    }
    const double dz = depths[d] - z_r;
    const double flat = c_rec * t_one;
    const double r_iso = std::sqrt(std::max(0.0, flat * flat - dz * dz));
    const double corr = r - r_iso;
    if (d == 0) nominal = corr;
    lo = std::min(lo, corr);
    hi = std::max(hi, corr);
  }
  out.correction = nominal;
  out.range = r_flat + nominal;
  out.sigma = 0.5 * (hi - lo);
  out.status = RangeMapStatus::Profile;
  return out;
}

std::shared_ptr<const RangeMapTable> build_range_map(const std::vector<double>& profile_depth, const std::vector<double>& profile_speed,
                                                     double water_depth, double receive_depth, double c_rec, double r_lo, double r_hi,
                                                     const RangeMappingOptions& o) {
  if (!(c_rec > 0.0) || !(r_hi > r_lo) || !(o.step > 0.0)) throw std::invalid_argument("range_map: needs c > 0, r_hi > r_lo and step > 0");
  auto tab = std::make_shared<RangeMapTable>();
  tab->c_rec = c_rec;
  const bool bed = std::isfinite(water_depth) && water_depth > 0.0;
  const RayProfile prof(profile_depth, profile_speed, bed ? water_depth : 0.0);
  const double floor = bed ? water_depth : std::numeric_limits<double>::infinity();
  // Depths held half a metre inside the water (a ray read exactly at a boundary is a reflection's corner).
  const double deepest = std::isfinite(floor) ? floor : profile_depth.back();
  auto clampz = [&](double z) { return std::clamp(z, 0.5, std::max(0.5, (std::isfinite(floor) ? floor : std::max(deepest, z + 1.0)) - 0.5)); };
  tab->z_r = clampz(receive_depth);
  const double nominal = std::isnan(o.target_depth) ? receive_depth : o.target_depth;
  const double lo = std::isnan(o.depth_lo) ? 0.0 : o.depth_lo, hi = std::isnan(o.depth_hi) ? deepest : o.depth_hi;
  tab->depths = {clampz(nominal), clampz(lo), clampz(hi)};
  for (double r = r_lo; r <= r_hi + 1e-9; r += o.step) tab->ranges.push_back(r);
  const std::size_t n_r = tab->ranges.size();
  tab->t1.assign(tab->depths.size(), std::vector<double>(n_r, std::numeric_limits<double>::quiet_NaN()));
  tab->arrivals.assign(tab->depths.size(), std::vector<std::vector<std::pair<double, double>>>(n_r));
  const bool lossy = o.bottom_speed > 0.0 && bed;
  const double c_bed = bed ? prof.c(water_depth) : 0.0;
  const double max_angle = o.max_angle_deg * kDegRad;
  std::vector<RayArrival> arr;
  for (std::size_t k0 = 0; k0 < n_r; k0 += kChunk) {
    const std::size_t k1 = std::min(n_r, k0 + kChunk);
    const std::vector<double> chunk(tab->ranges.begin() + static_cast<std::ptrdiff_t>(k0), tab->ranges.begin() + static_cast<std::ptrdiff_t>(k1));
    const RayFan fan(prof, tab->z_r, chunk, max_angle, o.rays, o.max_bounces);
    for (std::size_t k = k0; k < k1; ++k) {
      for (std::size_t d = 0; d < tab->depths.size(); ++d) {
        arr.clear();
        fan.arrivals(k - k0, tab->depths[d], arr);
        double best = std::numeric_limits<double>::infinity(), loudest = 0.0;
        auto& list = tab->arrivals[d][k];
        for (const RayArrival& a : arr) {
          best = std::min(best, a.time);
          double amp = a.amplitude;
          if (lossy && a.n_bottom > 0) {
            amp *= std::pow(std::abs(rayleigh_reflection(a.grazing_bottom, c_bed, o.bottom_speed, o.bottom_density, o.bottom_attenuation)), a.n_bottom);
          }
          list.emplace_back(a.time, amp);
          loudest = std::max(loudest, amp);
        }
        if (std::isfinite(best)) tab->t1[d][k] = best;
        std::sort(list.begin(), list.end());
        for (auto& a : list) a.second = (loudest > 0.0 && a.second > 0.0) ? 20.0 * std::log10(a.second / loudest) : -std::numeric_limits<double>::infinity();
      }
    }
  }
  // Non-decreasing along each lit stretch (a first-arrival time cannot fall with range; what does is the fan's
  // interpolation between neighbouring sheets), so that the inversion is single-valued.
  for (auto& t : tab->t1) {
    double run = -std::numeric_limits<double>::infinity();
    for (double& v : t) {
      if (!std::isfinite(v)) continue;
      run = std::max(run, v);
      v = run;
    }
  }
  return tab;
}

bool RangeMapper::Key::operator==(const Key& o) const {
  auto same = [](double a, double b) { return (a != a && b != b) || a == b; };
  return depth == o.depth && speed == o.speed && same(water, o.water) && z_r == o.z_r && c == o.c && lo == o.lo && hi == o.hi;
}

RangeMapper::RangeMapper(RangeMappingOptions options) : opt_(std::move(options)) {
  if (opt_.mode != "auto" && opt_.mode != "flat") throw std::invalid_argument("range_mapping: mode '" + opt_.mode + "' (auto or flat)");
  if (opt_.arrival != "leading_edge" && opt_.arrival != "first") throw std::invalid_argument("range_mapping: arrival '" + opt_.arrival + "' (leading_edge or first)");
  if (!(opt_.arrival_margin_db >= 0.0)) throw std::invalid_argument("range_mapping: arrival_margin_db >= 0");
  if (!(opt_.bottom_speed >= 0.0)) throw std::invalid_argument("range_mapping: bottom speed >= 0 (0: no bottom loss)");
  const bool interval_default = std::isnan(opt_.depth_lo) && std::isnan(opt_.depth_hi);
  if (!(std::isnan(opt_.target_depth) || opt_.target_depth >= 0.0) || !(interval_default || (opt_.depth_lo >= 0.0 && opt_.depth_hi >= opt_.depth_lo)) ||
      !(opt_.step > 0.0) || !(opt_.profile_sigma >= 0.0) ||
      !(opt_.max_angle_deg > 0.0 && opt_.max_angle_deg < 90.0) || opt_.rays < 2 || opt_.max_bounces < 0 || !(opt_.depth_quantum > 0.0)) {
    throw std::invalid_argument("range_mapping: target_depth_m >= 0 (NaN: the array's), depth_interval_m [lo, hi] with 0 <= lo <= hi (NaN, NaN: the column)");
  }
}

bool RangeMapper::prepare(const PingRecord& record, double receive_depth, double water_depth) {
  table_.reset();
  no_bed_ = false;
  bed_source_.clear();
  // The bed: the option's (an explicit override), else what the caller read from the record; none: no table on a guess.
  if (std::isfinite(opt_.water_depth) && opt_.water_depth > 0.0) {
    water_depth = opt_.water_depth;
    bed_source_ = "config";
  } else if (std::isfinite(water_depth) && water_depth > 0.0) {
    bed_source_ = "record";
  }
  if (opt_.mode != "auto") return false;
  const auto& pd = record.environment.profile_depth;
  const auto& ps = record.environment.profile_speed;
  if (pd.size() < 2 || pd.size() != ps.size()) return false;
  const auto mm = std::minmax_element(ps.begin(), ps.end());
  if (*mm.first == *mm.second) return false;          // one speed: the flat chain, bit for bit
  const double c = record.environment.sound_speed;
  const auto& s = record.samples;
  if (!(c > 0.0) || !(s.sample_rate > 0.0) || s.n_samples <= 0) return false;
  if (bed_source_.empty()) {
    no_bed_ = true;                                    // a profile but no bed: said per detection (FlatNoBed), no table
    return true;
  }
  // The receive window as flat ranges, then the horizontal ranges its times can reach in this water, whole grid steps.
  const double f_lo = std::max(0.0, 0.5 * c * s.start_time);
  const double f_hi = 0.5 * c * (s.start_time + static_cast<double>(s.n_samples) / s.sample_rate);
  const double c_min = *mm.first, c_max = *mm.second;
  const double span = std::max(f_hi - f_lo, opt_.step);
  const double step = std::max(opt_.step, span * c_max / c_min / 400.0);   // no more than about 400 grid ranges
  Key key{pd, ps, (std::isfinite(water_depth) && water_depth > 0.0) ? water_depth : kNaN,
          std::round(receive_depth / opt_.depth_quantum) * opt_.depth_quantum, c,
          std::max(step, std::floor(f_lo * std::min(1.0, c_min / c) / step - 2.0) * step),
          std::ceil(f_hi * std::max(1.0, c_max / c) / step + 2.0) * step};
  for (auto it = cache_.begin(); it != cache_.end(); ++it) {
    if (it->first == key) {
      cache_.splice(cache_.begin(), cache_, it);
      table_ = cache_.front().second;
      return true;
    }
  }
  RangeMappingOptions o = opt_;
  o.step = step;
  table_ = build_range_map(pd, ps, key.water, key.z_r, c, key.lo, key.hi, o);
  ++builds_;
  cache_.emplace_front(std::move(key), table_);
  if (cache_.size() > kCacheSize) cache_.pop_back();
  return true;
}

RangeMapResult RangeMapper::map(double r_flat, double margin_db) const {
  if (!table_) {
    RangeMapResult out;
    out.range = r_flat;
    if (no_bed_) out.status = RangeMapStatus::FlatNoBed;
    return out;
  }
  const bool lead = opt_.arrival != "first";
  const double margin = std::isfinite(margin_db) ? std::max(0.0, std::min(margin_db, opt_.arrival_margin_db)) : opt_.arrival_margin_db;
  RangeMapResult out = table_->map(r_flat, lead ? margin : std::numeric_limits<double>::infinity());
  if (lead && out.status == RangeMapStatus::Profile) {
    // Which family the detector timed is not known: half the distance to the first-arrival map is said in the sigma.
    const RangeMapResult first = table_->map(r_flat);
    if (first.status == RangeMapStatus::Profile) out.sigma = std::hypot(out.sigma, 0.5 * (first.range - out.range));
  }
  if (out.status == RangeMapStatus::Profile && opt_.profile_sigma > 0.0) {
    out.sigma = std::hypot(out.sigma, out.range * opt_.profile_sigma / table_->c_rec);   // the profile's own error, first order
  }
  return out;
}

}  // namespace sonar::live
