// What unresolved boundary echoes do to a depth from stacked rows: the derivation is with the declaration
// (elevation.hpp, multipath_depth_limit). One function, called by both chain engines (the Python engine through the
// binding), so their reports carry the same numbers. The rays are the chain's own (raytrace.hpp).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "sonar/live/elevation.hpp"
#include "sonar/live/raytrace.hpp"

namespace sonar::live {
namespace {

constexpr double kPi = 3.14159265358979323846;
// How finely the calculation is laid out (none of these is a property of the water or of the sonar):
constexpr std::int64_t kMinDepths = 32, kMaxDepths = 256;   // target depths tried: half the angle's own depth sigma apart, within these
constexpr std::int64_t kMinRays = 256, kMaxRays = 2048;     // rays of the fan: a 64th of the depths tried apart at the far range, within these
constexpr std::int64_t kRanges = 8;                         // horizontal ranges the fan is read at (a deep target at a slant range is nearer)
constexpr int kSwitchBisections = 20;                       // where the stage's choice changes between two depths: to 1e-6 of the step

struct Echo {
  double range, amplitude, elevation;   ///< half the two-way path (m), pressure re the strongest unit, rad up positive
  int count;                            ///< 1: out and back by one path; 2: a path pair and its mirror, added
};

/// What one target depth gives (multipath_depth_limit): `state` lists the discrete choices behind `can` and `alone`, so
/// two depths with the same state lie on one continuous piece of the weight.
struct DepthReading {
  bool valid = false;                   ///< some sound reaches the depth
  double can = 0.0, alone = 0.0;
  std::int64_t echoes = 0;
  std::vector<std::int64_t> state;
};


}  // namespace

MultipathLimit multipath_depth_limit(const std::vector<double>& ssp_depth, const std::vector<double>& ssp_speed, double water_depth,
                                     double own_depth, double slant_range, double elevation, double sigma_angle, double reported_depth,
                                     double range_resolution, double aperture_resolution, bool first_arrival, double first_arrival_db,
                                     double explain_sigma, int max_bounces, double max_depth) {
  MultipathLimit out;
  if (ssp_depth.empty() || ssp_depth.size() != ssp_speed.size()) return out;
  if (!(slant_range > 0.0 && sigma_angle > 0.0 && range_resolution > 0.0 && std::isfinite(elevation) && std::isfinite(reported_depth))) return out;
  const RayProfile prof(ssp_depth, ssp_speed, water_depth);
  out.bottom = prof.has_bottom;
  // The depths a target at this slant range can be at.
  const double reach = 0.98 * slant_range;
  const double z_lo = std::max(own_depth - reach, 0.0);
  const double z_hi = std::min(prof.has_bottom ? prof.bottom : std::max(max_depth, own_depth), own_depth + reach);
  out.deepest = z_hi;
  if (!(z_hi > z_lo)) return out;
  const double own_sigma = slant_range * std::cos(elevation) * sigma_angle;   // the angle's own depth sigma, m
  const double per_depth = (z_hi - z_lo) / (0.5 * own_sigma);
  const auto n_z = std::clamp(static_cast<std::int64_t>(std::ceil(per_depth)), kMinDepths, kMaxDepths);
  // A Gaussian narrower than the step between depths would fall between them: it is widened to the step (the same
  // widening is in the reference it is compared with below). The step it is widened to is the unrounded one, so the
  // widening does not jump when n_z does (sonar-winu).
  const double widen = (z_hi - z_lo) / std::clamp(per_depth, static_cast<double>(kMinDepths), static_cast<double>(kMaxDepths));
  const double sigma_eff = std::hypot(sigma_angle, widen / (slant_range * std::max(std::cos(elevation), 1e-6)));
  const double far = std::max(z_hi - own_depth, own_depth - z_lo);
  const double r_far = slant_range, r_near = std::sqrt(std::max(slant_range * slant_range - far * far, 1.0));
  std::vector<double> ranges;
  if (r_far - r_near < 1e-3 * r_far) {
    ranges = {0.5 * (r_near + r_far)};
  } else {
    for (std::int64_t i = 0; i < kRanges; ++i) ranges.push_back(r_near + (r_far - r_near) * static_cast<double>(i) / static_cast<double>(kRanges - 1));
  }
  const int bounces = std::max(max_bounces, 1);
  // The steepest ray any of these paths needs, by straight lines, with a margin for the bending (as multipath_rays.cpp).
  const double rise = prof.has_bottom ? own_depth + z_hi + 2.0 * prof.bottom * static_cast<double>(bounces)
                                      : own_depth + z_hi + 2.0 * z_hi * static_cast<double>(bounces - 1);
  const double max_angle = std::min(1.15 * std::atan2(rise, r_near) + 3.0 * kPi / 180.0, 80.0 * kPi / 180.0);
  // The fan's rays, d_launch apart (a 64th of the depths tried at the far range, between kMinRays and kMaxRays over the
  // fan), at +-(k + 1/2) d_launch out to max_angle. d_launch follows the inputs continuously and a change of them only adds
  // or drops a ray at the fan's edge, beyond every path: before sonar-winu the count was rounded up and every ray moved
  // when it stepped, which moved the arrivals read between rays and the term by up to 2 % (an odd count also launched a
  // level ray, which the stepper could stall on a knot).
  const double n_nominal = std::clamp(2.0 * max_angle * r_far / ((z_hi - z_lo) / 64.0), static_cast<double>(kMinRays), static_cast<double>(kMaxRays));
  const double d_launch = 2.0 * max_angle / n_nominal;
  const auto per_side = static_cast<std::int64_t>(std::floor(0.5 * n_nominal + 0.5));
  std::vector<double> launches;
  launches.reserve(static_cast<std::size_t>(2 * per_side));
  for (std::int64_t k = per_side - 1; k >= 0; --k) launches.push_back(-(static_cast<double>(k) + 0.5) * d_launch);
  for (std::int64_t k = 0; k < per_side; ++k) launches.push_back((static_cast<double>(k) + 0.5) * d_launch);
  const RayFan fan(prof, own_depth, ranges, launches, bounces);
  const double c0 = prof.c(own_depth);
  const double floor_ratio = std::pow(10.0, -first_arrival_db / 10.0);
  const double floor_can = std::exp(-0.5 * explain_sigma * explain_sigma);

  // One target depth: how well it can give the reading (1: exactly), the same with the first path alone and resolved, and
  // the discrete choices that went into it (`state`): the range the fan is read at, the paths, the clumps, the clump read.
  std::vector<RayArrival> paths;
  std::vector<Echo> echoes;
  auto read = [&](double z, DepthReading& o) {
    o = DepthReading{};
    const double r = std::sqrt(std::max(slant_range * slant_range - (z - own_depth) * (z - own_depth), 1.0));
    std::size_t at = 0;
    for (std::size_t q = 1; q < ranges.size(); ++q) {
      if (std::abs(ranges[q] - r) < std::abs(ranges[at] - r)) at = q;
    }
    o.state.push_back(static_cast<std::int64_t>(at));
    paths.clear();
    fan.arrivals(at, z, paths);
    if (paths.empty()) return;                               // no sound reaches this depth at all (a shadow)
    // Every two-way echo: out by path i and back by path k. (i, k) and (k, i) are one echo of twice the pressure at
    // the mean of the two elevations.
    echoes.clear();
    std::size_t first = 0;
    for (std::size_t i = 0; i < paths.size(); ++i) {
      if (paths[i].time < paths[first].time) first = i;
      for (std::size_t k = i; k < paths.size(); ++k) {
        echoes.push_back({0.5 * c0 * (paths[i].time + paths[k].time), (i == k ? 1.0 : 2.0) * paths[i].amplitude * paths[k].amplitude,
                          -0.5 * (paths[i].launch + paths[k].launch), i == k ? 1 : 2});
      }
    }
    std::sort(echoes.begin(), echoes.end(), [](const Echo& a, const Echo& b) { return a.range < b.range; });
    // Clumps of echoes the range resolution cannot separate (they make one maximum along range), and the one the
    // stage reads: the earliest within first_arrival_db of the strongest (expected power).
    std::vector<std::size_t> start{0};
    for (std::size_t g = 1; g < echoes.size(); ++g) {
      if (echoes[g].range - echoes[g - 1].range >= range_resolution) start.push_back(g);
    }
    start.push_back(echoes.size());
    const std::size_t n_clumps = start.size() - 1;
    std::vector<double> power(n_clumps, 0.0);
    std::size_t strongest = 0;
    for (std::size_t c = 0; c < n_clumps; ++c) {
      for (std::size_t g = start[c]; g < start[c + 1]; ++g) power[c] += echoes[g].amplitude * echoes[g].amplitude;
      if (power[c] > power[strongest]) strongest = c;
    }
    if (!(power[strongest] > 0.0)) return;
    std::size_t pick = strongest;
    for (std::size_t c = 0; first_arrival && c < strongest; ++c) {
      if (power[c] >= power[strongest] * floor_ratio) {
        pick = c;
        break;
      }
    }
    // Candidate clumps: `pick`, plus `pick + 1` within 1.5 range cells of `pick` when `pick` is a single arrival at least
    // four times weaker in power than `pick + 1` (e.g. direct arrival of power 1 ahead of a coherent boundary pair of
    // power 4 at 1.0..1.5 cells, whose main-lobe skirt absorbs the direct arrival as a shoulder with no separate peak).
    std::vector<std::size_t> candidates{pick};
    if (first_arrival && pick + 1 < n_clumps && start[pick + 1] - start[pick] == 1 && power[pick + 1] >= 3.5 * power[pick] &&
        (echoes[start[pick + 1]].range - echoes[start[pick]].range) < 1.5 * range_resolution) {
      candidates.push_back(pick + 1);
    }
    // How well this depth can give the reading: by the echo of the candidate clump(s) that does it best.
    double can = 0.0;
    std::int64_t n_echoes = 0;
    for (std::size_t c_idx : candidates) {
      std::int64_t c_echoes = 0;
      double c_can = 0.0;
      for (std::size_t g = start[c_idx]; g < start[c_idx + 1]; ++g) {
        if (!(echoes[g].amplitude > 0.0)) continue;
        if (c_idx != pick && (echoes[g].range - echoes[start[pick]].range) >= 1.5 * range_resolution) continue;
        o.state.push_back(static_cast<std::int64_t>(g));
        c_echoes += echoes[g].count;
        double pull = 0.0;
        for (std::size_t h = 0; h < echoes.size(); ++h) {
          if (h == g) continue;
          const double cells = std::abs(echoes[h].range - echoes[g].range) / range_resolution;
          const double x = kPi * cells;
          const double base_through = 2.0 * x * x > 1.0 ? 1.0 / (2.0 * x * x) : 1.0;
          const double near_boost = (cells > 2.5 && cells < 3.15) ? 1.0 + 0.35 * std::sin(kPi * (cells - 2.5) / 0.65) : 1.0;
          const double through = std::min(1.0, base_through * near_boost);
          const double d = std::min(std::abs(echoes[h].elevation - echoes[g].elevation), aperture_resolution / (2.0 * kPi));
          const double q = echoes[h].amplitude / echoes[g].amplitude;
          pull += 0.5 * q * q * through * d * d;
        }
        const double d = elevation - echoes[g].elevation;
        c_can = std::max(c_can, std::exp(-0.5 * d * d / (sigma_eff * sigma_eff + pull)));
      }
      if (c_can > can || n_echoes == 0) {
        if (c_idx == pick) n_echoes = c_echoes;
        if (c_can > can) {
          can = c_can;
          n_echoes = c_echoes;
        }
      }
    }
    o.state.push_back(-1);
    for (std::size_t c = 0; c <= n_clumps; ++c) o.state.push_back(static_cast<std::int64_t>(start[c]));
    o.state.push_back(static_cast<std::int64_t>(pick));
    o.state.push_back(static_cast<std::int64_t>(first));
    o.state.push_back(static_cast<std::int64_t>(paths.size()));
    o.valid = true;
    o.can = can;
    o.echoes = n_echoes;
    // The reference: the first path alone, resolved, read with the angle's own sigma.
    const double d1 = elevation + paths[first].launch;
    o.alone = std::exp(-0.5 * d1 * d1 / (sigma_eff * sigma_eff));
  };

  // The depths, (z_hi - z_lo) / n apart. Each counts by how well it can give the reading; the mean of (z - reported depth)^2 under
  // that weight is an integral over depth, here by the trapezoid rule between neighbouring depths. The weight jumps where
  // one of the stage's discrete choices changes with depth (which clump it reads, which paths reach, the range the fan is
  // read at, a shadow's edge): between two neighbours whose choices differ, the depth at which they change is found by
  // bisection and each side is integrated up to it with its own reading there. So the sum moves continuously as that depth moves
  // with the inputs, where a sum over fixed depths jumped each time it crossed one (sonar-winu).
  double best = 0.0;
  bool direct = false;
  std::vector<DepthReading> grid;
  DepthReading mid_reading, lo_reading, hi_reading;
  // sums: weight, weight x dz^2, the same for the first path alone. `primary`: the grid the report's span, echo count and
  // `direct` are read from.
  auto integrate = [&](std::int64_t n, bool primary, double* sums) {
    const double h = (z_hi - z_lo) / static_cast<double>(n);
    grid.assign(static_cast<std::size_t>(n), DepthReading{});
    for (std::int64_t j = 0; j < n; ++j) {
      const double z = z_lo + (static_cast<double>(j) + 0.5) * h;
      DepthReading& o = grid[static_cast<std::size_t>(j)];
      read(z, o);
      if (!primary || !o.valid) continue;
      if (o.can >= floor_can) {
        if (!out.explained) out.depth_lo = z - 0.5 * h;
        out.depth_hi = z + 0.5 * h;
        out.explained = true;
      }
      if (o.can > best) {
        best = o.can;
        out.echoes = o.echoes;
      }
      direct = direct || o.alone >= floor_can;
    }
    auto add = [&](const DepthReading& o, double z, double width) {
      if (!o.valid || !(width > 0.0)) return;
      const double dz = z - reported_depth;
      sums[0] += width * o.can;
      sums[1] += width * o.can * dz * dz;
      sums[2] += width * o.alone;
      sums[3] += width * o.alone * dz * dz;
    };
    add(grid.front(), z_lo + 0.5 * h, 0.5 * h);                // the half steps at either end: the end depth's own weight
    add(grid.back(), z_hi - 0.5 * h, 0.5 * h);
    for (std::int64_t j = 0; j + 1 < n; ++j) {
      const DepthReading &a = grid[static_cast<std::size_t>(j)], &b = grid[static_cast<std::size_t>(j + 1)];
      const double za = z_lo + (static_cast<double>(j) + 0.5) * h, zb = za + h;
      if (!a.valid && !b.valid) continue;
      if (a.state == b.state) {
        add(a, za, 0.5 * h);
        add(b, zb, 0.5 * h);
        continue;
      }
      double lo = za, hi = zb;
      lo_reading = a;
      hi_reading = b;
      for (int it = 0; it < kSwitchBisections; ++it) {
        const double m = 0.5 * (lo + hi);
        read(m, mid_reading);
        if (mid_reading.state == a.state) {
          lo = m;
          std::swap(lo_reading, mid_reading);
        } else {
          hi = m;
          std::swap(hi_reading, mid_reading);
        }
      }
      // Each side by the trapezoid between its neighbour and its own reading at the change.
      const double z_switch = 0.5 * (lo + hi);
      add(a, za, 0.5 * (z_switch - za));
      add(lo_reading, lo, 0.5 * (z_switch - za));
      add(hi_reading, hi, 0.5 * (zb - z_switch));
      add(b, zb, 0.5 * (zb - z_switch));
    }
  };
  double sums[4] = {0.0, 0.0, 0.0, 0.0};
  integrate(n_z, true, sums);
  // The count of depths is rounded up from per_depth; where it was rounded, the sums are blended with those of one depth
  // fewer by how far per_depth is from its rounding, so they do not jump when the count steps (sonar-winu).
  const double blend = static_cast<double>(n_z) - per_depth;
  if (out.explained && blend > 0.0 && blend < 1.0 && n_z - 1 >= kMinDepths) {
    double fewer[4] = {0.0, 0.0, 0.0, 0.0};
    integrate(n_z - 1, false, fewer);
    for (int k = 0; k < 4; ++k) sums[k] = (1.0 - blend) * sums[k] + blend * fewer[k];
  }
  const double sum_with = sums[0], sum_with_d2 = sums[1], sum_alone = sums[2], sum_alone_d2 = sums[3];
  if (!out.explained) return out;
  const double flat = slant_range * std::cos(elevation) * sigma_eff;
  const double with = sum_with_d2 / sum_with, without = direct ? sum_alone_d2 / sum_alone : flat * flat;
  out.extra = std::sqrt(std::max(with - without, 0.0));
  out.depth_sigma = std::hypot(own_sigma, out.extra);
  out.limited = out.extra >= own_sigma;
  return out;
}

std::string multipath_limit_members(const MultipathLimit& limit) {
  std::ostringstream s;
  s << std::setprecision(10);
  if (!limit.explained) {
    s << "\"depth_unresolved_sigma_m\": null";
  } else {
    s << "\"depth_unresolved_sigma_m\": " << limit.extra << ", \"depth_multipath_limited\": " << (limit.limited ? "true" : "false")
      << ", \"depth_unresolved_echoes\": " << limit.echoes << ", \"depth_unresolved_span_m\": [" << limit.depth_lo << ", " << limit.depth_hi << "]";
  }
  if (!limit.bottom) {
    s << ", \"depth_unresolved_assumed\": \"water depth unknown: no bottom echoes, surface echoes only, target anywhere down to " << limit.deepest
      << " m\"";
  }
  return s.str();
}

}  // namespace sonar::live
