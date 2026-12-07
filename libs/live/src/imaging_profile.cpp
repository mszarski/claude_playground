// The live chain's imaging through a depth-only sound-speed profile (D-353): the C++ port of recon/profile.py
// `profile_table` and the chain's sizing of it. See imaging_profile.hpp.
#include "sonar/live/imaging_profile.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "sonar/core/parallel.hpp"
#include "sonar/live/chain.hpp"
#include "sonar/live/doppler.hpp"
#include "sonar/live/environment.hpp"
#include "sonar/recon/backproject_kernel.hpp"
#include "sonar/sim/refraction.hpp"

namespace sonar::live {

namespace {

std::atomic<std::uint64_t> g_next_imaging_table_id{1};

/// np.geomspace(start, stop, num) for positive start and stop, as NumPy 2 computes it: log10 of both ends, np.linspace
/// between them (i * step + start, the last point the stop itself), 10 ** each, the ends put back exactly.
std::vector<double> geomspace(double start, double stop, int num) {
  const double log_start = std::log10(start), log_stop = std::log10(stop);
  const double step = (log_stop - log_start) / static_cast<double>(num - 1);
  std::vector<double> out(static_cast<std::size_t>(num));
  for (int i = 0; i < num; ++i) {
    double y = static_cast<double>(i) * step;
    y += log_start;
    if (i == num - 1) y = log_stop;
    out[static_cast<std::size_t>(i)] = std::pow(10.0, y);
  }
  out.front() = start;
  out.back() = stop;
  return out;
}

/// np.arange(start, stop, step) for doubles: ceil((stop - start) / step) values start + i * delta, delta being
/// (start + step) - start as NumPy's fill takes it.
std::vector<double> arange(double start, double stop, double step) {
  const auto n = static_cast<std::int64_t>(std::ceil((stop - start) / step));
  std::vector<double> out;
  if (n <= 0) return out;
  out.reserve(static_cast<std::size_t>(n));
  const double delta = (start + step) - start;
  out.push_back(start);
  if (n > 1) out.push_back(start + step);
  for (std::int64_t i = 2; i < n; ++i) out.push_back(start + static_cast<double>(i) * delta);
  return out;
}

/// np.interp(x, xp, fp) for one x (xp increasing).
double interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
  const std::size_t n = xp.size();
  if (n == 1) return fp[0];
  if (x < xp[0]) return fp[0];
  if (x > xp[n - 1]) return fp[n - 1];
  if (x == xp[n - 1]) return fp[n - 1];
  std::size_t j = static_cast<std::size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;
  if (xp[j] == x) return fp[j];
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  double r = slope * (x - xp[j]) + fp[j];
  if (std::isnan(r)) {
    r = slope * (x - xp[j + 1]) + fp[j + 1];
    if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
  }
  return r;
}

/// recon/profile.py `_drop_jumps` on one [nz, nr] table slice (double in, as the solver gives it): NaN at the nodes
/// around a second difference above `jump_tol` along either axis, and dsin NaN wherever excess is.
void drop_jumps_slice(double* e, double* s, std::size_t n_slice, std::int64_t nz, std::int64_t nr, double jump_tol) {
  const auto at = [nr](std::int64_t i, std::int64_t k) { return static_cast<std::size_t>(i * nr + k); };
  std::vector<std::uint8_t> bad(n_slice, 0);
  for (std::size_t q = 0; q < n_slice; ++q) bad[q] = std::isfinite(e[q]) ? 0 : 1;
  // axis 0 (depth)
  for (std::int64_t i = 0; i + 2 < nz; ++i) {
    for (std::int64_t k = 0; k < nr; ++k) {
      const double a0 = e[at(i + 1, k)] - e[at(i, k)];
      const double a1 = e[at(i + 2, k)] - e[at(i + 1, k)];
      if (std::abs(a1 - a0) > jump_tol) {
        for (std::int64_t d = 0; d < 3; ++d) bad[at(i + d, k)] = 1;
      }
    }
  }
  // axis 1 (range)
  for (std::int64_t i = 0; i < nz; ++i) {
    for (std::int64_t k = 0; k + 2 < nr; ++k) {
      const double a0 = e[at(i, k + 1)] - e[at(i, k)];
      const double a1 = e[at(i, k + 2)] - e[at(i, k + 1)];
      if (std::abs(a1 - a0) > jump_tol) {
        for (std::int64_t d = 0; d < 3; ++d) bad[at(i, k + d)] = 1;
      }
    }
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t q = 0; q < n_slice; ++q) {
    if (bad[q] != 0 && std::isfinite(e[q])) e[q] = nan;
    if (std::isnan(e[q])) s[q] = nan;
  }
}

std::unique_ptr<ImagingTable> build_table(const std::vector<double>& depth, const std::vector<double>& speed, double water_depth,
                                          const std::vector<double>& sensor_depths, double c_ref, double max_range, double z_lo,
                                          double z_hi, double dr, double dz, double dzs, int max_turns, double tol, double jump_tol,
                                          bool allow_exact) {
  const ProfileKnots prof = layered_knots(depth, speed, water_depth);
  if (prof.depth.size() > static_cast<std::size_t>(recon::kMaxProfileKnots)) {
    throw std::invalid_argument("imaging profile: at most 64 knots (the kernel's BpProfileTable)");
  }
  if (sensor_depths.empty()) throw std::invalid_argument("profile_table: needs the sensors' depths");
  for (double z : sensor_depths) {
    if (!std::isfinite(z)) throw std::invalid_argument("profile_table: needs the sensors' depths");
  }
  if (!(c_ref > 0.0) || !(max_range >= 0.0) || !(dr > 0.0) || !(dz > 0.0) || !(dzs > 0.0)) {
    throw std::invalid_argument("profile_table: c_ref, dr, dz, dzs above 0 and max_range 0 or more");
  }
  const double lo = *std::min_element(sensor_depths.begin(), sensor_depths.end());
  const double hi = *std::max_element(sensor_depths.begin(), sensor_depths.end());
  std::vector<double> distinct;
  distinct.reserve(sensor_depths.size());
  for (double z : sensor_depths) distinct.push_back(std::nearbyint(z * 1e6) / 1e6);   // np.round(zs, 6)
  std::sort(distinct.begin(), distinct.end());
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  const bool exact = allow_exact && distinct.size() <= static_cast<std::size_t>(kProfileMaxExactDepths);
  std::vector<double> nodes;
  double step = 1.0;
  if (exact) {
    nodes = distinct;
  } else {
    const auto n = static_cast<std::int64_t>(std::ceil((hi - lo) / dzs)) + 1;
    for (std::int64_t i = 0; i < n; ++i) nodes.push_back(lo + static_cast<double>(i) * dzs);
    step = dzs;
  }
  if (exact && nodes.size() > static_cast<std::size_t>(recon::kMaxProfileKnots)) {
    throw std::invalid_argument("profile_table: too many exact sensor depths");
  }
  for (double& z : nodes) z = std::min(std::max(z, 0.0), prof.bottom);
  z_lo = std::max(0.0, z_lo);
  z_hi = std::min(prof.bottom, z_hi);
  if (!(z_hi >= z_lo)) throw std::invalid_argument("profile_table: the image's depths lie outside the water");
  const auto nz = static_cast<std::int64_t>(std::ceil((z_hi - z_lo) / dz)) + 2;
  const auto nr = static_cast<std::int64_t>(std::ceil(max_range / dr)) + 2;
  auto out = std::make_unique<ImagingTable>();
  out->id = g_next_imaging_table_id.fetch_add(1, std::memory_order_relaxed);
  const std::size_t n_zs = nodes.size();
  const auto per = static_cast<std::size_t>(nz * nr);
  const std::int64_t total_rows = static_cast<std::int64_t>(n_zs) * nz;
  const auto [min_c_it, max_c_it] = std::minmax_element(prof.speed.begin(), prof.speed.end());
  const bool is_flat = (*max_c_it - *min_c_it) == 0.0;

  double margin = -1.0;
  bool any = false;
  if (is_flat && prof.speed.front() == c_ref) {
    // Flat / isovelocity profile at c_ref: straight rays with zero excess and zero dsin everywhere (< 1 ms at 12.7 km).
    out->excess.assign(n_zs * per, 0.0F);
    out->dsin.assign(n_zs * per, 0.0F);
    margin = 0.0;
    any = true;
  } else if (is_flat) {
    // Flat / isovelocity profile at c0 != c_ref (e.g. anchor_local=false): straight rays, exact slant * (1/c0 - 1/c_ref).
    const double c0 = prof.speed.front();
    const double inv_diff = (c_ref - c0) / (c0 * c_ref);
    out->excess.resize(n_zs * per);
    out->dsin.assign(n_zs * per, 0.0F);
    parallel_for_host(total_rows, [&](std::int64_t row_idx) {
      const auto i = static_cast<std::size_t>(row_idx / nz);
      const std::int64_t iz = row_idx % nz;
      const std::size_t row_base = i * per + static_cast<std::size_t>(iz * nr);
      const double zz = (z_lo + dz * static_cast<double>(iz)) - nodes[i];
      for (std::int64_t k = 0; k < nr; ++k) {
        const double rr = dr * static_cast<double>(k);
        out->excess[row_base + static_cast<std::size_t>(k)] = static_cast<float>(std::hypot(rr, zz) * inv_diff);
      }
    });
    margin = 0.0;
    any = true;
  } else {
    const sim::refraction::Profile sp(prof.depth, prof.speed, prof.has_bottom);
    const std::vector<double> grid = refracted_angle_grid();
    out->excess.resize(n_zs * per);
    out->dsin.resize(n_zs * per);

    sim::refraction::ArrivalTable all_t =
        sim::refraction::first_arrival_tables(sp, nodes, c_ref, 0.0, dr, nr, z_lo, dz, nz, max_turns, grid, tol);
    parallel_for_host(static_cast<std::int64_t>(n_zs), [&](std::int64_t is) {
      const auto base = static_cast<std::size_t>(is) * per;
      drop_jumps_slice(all_t.excess.data() + base, all_t.dsin.data() + base, per, nz, nr, jump_tol);
    });

    // Cast to float and compute the largest bend of a launch direction across all (izs, iz) rows in parallel.
    std::vector<double> row_margin(static_cast<std::size_t>(total_rows), -1.0);
    std::vector<std::uint8_t> row_any(static_cast<std::size_t>(total_rows), 0);
    parallel_for_host(total_rows, [&](std::int64_t row_idx) {
      const auto i = static_cast<std::size_t>(row_idx / nz);
      const std::int64_t iz = row_idx % nz;
      const std::size_t row_base = i * per + static_cast<std::size_t>(iz * nr);
      const double zz = (z_lo + dz * static_cast<double>(iz)) - nodes[i];
      double local_margin = -1.0;
      bool local_any = false;
      for (std::int64_t k = 0; k < nr; ++k) {
        const std::size_t idx = row_base + static_cast<std::size_t>(k);
        const float ex_f = static_cast<float>(all_t.excess[idx]);
        const float ds_f = static_cast<float>(all_t.dsin[idx]);
        out->excess[idx] = ex_f;
        out->dsin[idx] = ds_f;
        const double rr = dr * static_cast<double>(k);
        const double slant = std::hypot(rr, zz);
        const double s0 = slant > 0.0 ? zz / slant : 0.0;
        const double ds = static_cast<double>(ds_f);
        const double bend = std::abs(std::asin(std::min(std::max(s0 + ds, -1.0), 1.0)) - std::asin(s0));
        if (std::isfinite(bend)) {
          local_any = true;
          local_margin = std::max(local_margin, bend);
        }
      }
      row_margin[static_cast<std::size_t>(row_idx)] = local_margin;
      row_any[static_cast<std::size_t>(row_idx)] = local_any ? 1 : 0;
    });
    for (std::int64_t row_idx = 0; row_idx < total_rows; ++row_idx) {
      if (row_any[static_cast<std::size_t>(row_idx)] != 0) {
        any = true;
        margin = std::max(margin, row_margin[static_cast<std::size_t>(row_idx)]);
      }
    }
  }

  recon::BpProfileTable& v = out->view;
  v.excess = out->excess.data();
  v.dsin = out->dsin.data();
  v.n_zs = static_cast<std::int32_t>(nodes.size());
  v.nz = static_cast<std::int32_t>(nz);
  v.nr = static_cast<std::int32_t>(nr);
  v.zs0 = nodes.front();
  v.dzs = step;
  v.z0 = z_lo;
  v.dz = dz;
  v.r0 = 0.0;
  v.dr = dr;
  v.c_ref = c_ref;
  v.n_knots = static_cast<std::int32_t>(prof.depth.size());
  std::copy(prof.depth.begin(), prof.depth.end(), v.knot_z);
  std::copy(prof.speed.begin(), prof.speed.end(), v.knot_c);
  v.angle_margin = static_cast<float>((any ? margin : 0.0) + 1e-3);
  v.zs_exact = exact ? 1 : 0;
  if (exact) std::copy(nodes.begin(), nodes.end(), v.zs_nodes);
  return out;
}

void sensor_reference_points(const PingRecord& record, Vec3d& centre, Vec3d& ref, Vec3d& tx) {
  const std::size_t n_rx = record.geometry.rx.size();
  if (n_rx == 0) throw std::invalid_argument("imaging profile: the record has no receive elements");
  centre = Vec3d{};
  for (std::size_t i = 0; i < n_rx; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    centre += lever;
  }
  centre = centre / static_cast<double>(n_rx);
  ref = world_position(record.geometry.rx_pose, centre);
  tx = world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm);
}

ImagingTableSpec finish_table_spec(const PingRecord& record, const Vec3d& centre, const Vec3d& tx, double reach,
                                   double z_min, double z_max, double surface_z) {
  const Pose& rx = record.geometry.rx_pose;
  ImagingTableSpec s;
  s.c_ref = record.environment.sound_speed;
  if (!(s.c_ref > 0.0)) throw std::invalid_argument("imaging profile: the record has no sound speed");
  // recon/profile.py table_for: the echo's longest flight, the receiver's travel during it.
  const double flight = 2.0 * std::hypot(reach, (z_max - z_min) + 100.0) / (0.9 * s.c_ref);
  reach += 0.5 + norm(rx.velocity) * flight;
  // The receive reference point's depth through the flight (its vertical velocity and attitude rates), and the
  // transmitter's: a still platform gives two depths, each a table of its own as recon/profile.py makes them.
  const bool still = rx.velocity.z == 0.0 && rx.rates.x == 0.0 && rx.rates.y == 0.0 && rx.rates.z == 0.0;
  s.allow_exact = still;
  const int n_t = still ? 1 : 9;
  for (int k = 0; k < n_t; ++k) {
    const double t = flight * static_cast<double>(k) / 8.0;
    s.sensor_depths.push_back(world_position(rx, centre, t).z - surface_z);
  }
  s.sensor_depths.push_back(tx.z - surface_z);
  // Rounded outwards to whole steps (ours): the bounds move only when the geometry moves by about half a step, so a
  // steady platform keeps one table; round depths (24.0 m) lie half a step from a bound.
  s.max_range = (std::floor(reach / kProfileDr + 0.5) + 1.0) * kProfileDr;
  s.z_lo = (std::floor((z_min - surface_z) / kProfileDz + 0.5) - 1.0) * kProfileDz;
  s.z_hi = (std::floor((z_max - surface_z) / kProfileDz + 0.5) + 1.0) * kProfileDz;
  return s;
}

bool finite_vec3(const Vec3d& v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool safe_vec3(const Vec3d& v) {
  return finite_vec3(v) && std::abs(v.x) < 1e100 && std::abs(v.y) < 1e100 && std::abs(v.z) < 1e100;
}

}  // namespace

std::vector<double> refracted_angle_grid() {
  static const std::vector<double> grid = [] {
    const double half_pi = 0.5 * 3.141592653589793;   // 0.5 * np.pi
    std::vector<double> g = geomspace(1e-14, 2e-3, 90);
    const std::vector<double> mid = arange(2e-3, 1.4, 5e-4);
    g.insert(g.end(), mid.begin(), mid.end());
    for (double v : geomspace(half_pi - 1.4, 1e-10, 80)) g.push_back(half_pi - v);
    std::sort(g.begin(), g.end());
    g.erase(std::unique(g.begin(), g.end()), g.end());
    return g;
  }();
  return grid;
}

ProfileKnots layered_knots(const std::vector<double>& depth, const std::vector<double>& speed, double water_depth) {
  std::vector<double> d = depth, c = speed;
  bool ok = d.size() == c.size() && !d.empty();
  for (std::size_t i = 0; ok && i < d.size(); ++i) {
    if (!std::isfinite(c[i]) || !(c[i] > 0.0) || (i > 0 && !(d[i] - d[i - 1] > 0.0))) ok = false;
  }
  if (!ok) throw std::invalid_argument("imaging profile: needs depths that increase and as many positive speeds");
  if (d.size() == 1) {
    d = {d[0], d[0] + 1.0};
    c = {c[0], c[0]};
  }
  if (d[0] > 0.0) {
    d.insert(d.begin(), 0.0);
    c.insert(c.begin(), c[0]);
  } else if (d[0] < 0.0) {
    std::vector<double> d2{0.0}, c2{interp(0.0, d, c)};
    for (std::size_t i = 0; i < d.size(); ++i) {
      if (d[i] > 0.0) {
        d2.push_back(d[i]);
        c2.push_back(c[i]);
      }
    }
    d = d2;
    c = c2;
  }
  ProfileKnots k;
  k.has_bottom = !std::isnan(water_depth);
  const double bottom = k.has_bottom ? water_depth : std::max(d.back(), 0.0) + 2.0e4;
  if (!(bottom > 0.0)) throw std::invalid_argument("imaging profile: the water depth must be > 0");
  if (d.back() < bottom) {
    const std::size_t n = d.size();
    const double g = (c[n - 1] - c[n - 2]) / (d[n - 1] - d[n - 2]);
    c.push_back(c[n - 1] + g * (bottom - d[n - 1]));
    d.push_back(bottom);
  } else if (d.back() > bottom) {
    std::vector<double> d2, c2;
    for (std::size_t i = 0; i < d.size(); ++i) {
      if (d[i] < bottom) {
        d2.push_back(d[i]);
        c2.push_back(c[i]);
      }
    }
    c2.push_back(interp(bottom, d, c));
    d2.push_back(bottom);
    d = d2;
    c = c2;
  }
  k.depth = d;
  k.speed = c;
  k.bottom = bottom;
  return k;
}

std::shared_ptr<const ImagingTable> profile_table(const std::vector<double>& depth, const std::vector<double>& speed,
                                                  double water_depth, const std::vector<double>& sensor_depths, double c_ref,
                                                  double max_range, double z_lo, double z_hi, double dr, double dz, double dzs,
                                                  int max_turns, double tol, double jump_tol, bool allow_exact) {
  return build_table(depth, speed, water_depth, sensor_depths, c_ref, max_range, z_lo, z_hi, dr, dz, dzs, max_turns, tol, jump_tol,
                     allow_exact);
}

ImagingTableSpec imaging_table_spec(const PingRecord& record, const std::vector<Vec3d>& points, double surface_z) {
  Vec3d centre{}, ref{}, tx{};
  sensor_reference_points(record, centre, ref, tx);
  double reach = 0.0, z_min = std::numeric_limits<double>::infinity(), z_max = -std::numeric_limits<double>::infinity();
  bool any = false;
  for (const Vec3d& p : points) {
    if (!finite_vec3(p)) continue;
    any = true;
    reach = std::max({reach, std::hypot(p.x - ref.x, p.y - ref.y), std::hypot(p.x - tx.x, p.y - tx.y)});
    z_min = std::min(z_min, p.z);
    z_max = std::max(z_max, p.z);
  }
  if (!any) throw std::invalid_argument("imaging profile: no finite image points");
  return finish_table_spec(record, centre, tx, reach, z_min, z_max, surface_z);
}

ImagingTableSpec imaging_table_spec_for_grid(const PingRecord& record, const Vec3d& origin, const std::vector<Vec3d>& dirs,
                                             const std::vector<double>& fine_ranges, double surface_z) {
  Vec3d centre{}, ref{}, tx{};
  sensor_reference_points(record, centre, ref, tx);
  double r_min = std::numeric_limits<double>::infinity(), r_max = -std::numeric_limits<double>::infinity();
  bool any_r = false;
  for (double r : fine_ranges) {
    if (std::isfinite(r)) {
      any_r = true;
      r_min = std::min(r_min, r);
      r_max = std::max(r_max, r);
    }
  }
  if (!any_r || dirs.empty()) throw std::invalid_argument("imaging profile: no finite image points");

  double reach = 0.0, z_min = std::numeric_limits<double>::infinity(), z_max = -std::numeric_limits<double>::infinity();
  bool any = false;
  const auto accumulate_point = [&](const Vec3d& p) {
    if (!finite_vec3(p)) return;
    any = true;
    reach = std::max({reach, std::hypot(p.x - ref.x, p.y - ref.y), std::hypot(p.x - tx.x, p.y - tx.y)});
    z_min = std::min(z_min, p.z);
    z_max = std::max(z_max, p.z);
  };

  for (const Vec3d& dir : dirs) {
    if (!finite_vec3(origin) || !finite_vec3(dir)) continue;
    const Vec3d p0 = origin + dir * r_min;
    const Vec3d p1 = origin + dir * r_max;
    if (safe_vec3(p0) && safe_vec3(p1)) {
      // Along each ray origin + dir * r, horizontal distance to ref or tx is convex in r (attaining its maximum on
      // [r_min, r_max] at r_min or r_max) and z is affine in r (attaining both extrema at r_min or r_max).
      accumulate_point(p0);
      if (r_max != r_min) accumulate_point(p1);
    } else {
      for (double r : fine_ranges) accumulate_point(origin + dir * r);
    }
  }
  if (!any) throw std::invalid_argument("imaging profile: no finite image points");
  return finish_table_spec(record, centre, tx, reach, z_min, z_max, surface_z);
}

ImagingTableSpec imaging_table_spec_for_grid(const PingRecord& record, const MapGeometry& g,
                                             const std::vector<double>& fine_ranges, double surface_z) {
  return imaging_table_spec_for_grid(record, g.origin, g.dirs, fine_ranges, surface_z);
}

ImagingProfile::ImagingProfile(std::vector<double> depth, std::vector<double> speed, double water_depth, double surface_z,
                               bool anchor_local, double anchor_decay_m)
    : depth_(std::move(depth)), speed_(std::move(speed)), water_depth_(water_depth), surface_z_(surface_z),
      anchor_local_(anchor_local), anchor_decay_m_(anchor_decay_m) {
  (void)layered_knots(depth_, speed_, water_depth_);   // refuse a bad profile now, not at the first ping
  if (!std::isfinite(surface_z_)) throw std::invalid_argument("imaging profile: surface_z must be finite");
  if (!(std::isfinite(anchor_decay_m_) && anchor_decay_m_ >= 0.0)) {
    throw std::invalid_argument("imaging profile: anchor_decay_m must be finite and >= 0");
  }
}

std::int64_t ImagingProfile::fallback_count(const ImagingTable& table, const PingRecord& record, const std::vector<Vec3d>& points) {
  const recon::BpProfileTable& p = table.view;
  if (table.fallback.empty()) return 0;
  const std::size_t n_rx = record.geometry.rx.size();
  Vec3d centre{};
  for (std::size_t i = 0; i < n_rx; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    centre += lever;
  }
  if (n_rx > 0) centre = centre / static_cast<double>(n_rx);
  const Vec3d sensors[2] = {world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm),
                            world_position(record.geometry.rx_pose, centre)};
  // The kernel's lookup (backproject_kernel.hpp profile_time): out of the tables, or a corner held straight.
  const auto straight = [&](const Vec3d& s, const Vec3d& x) {
    const double range = std::hypot(x.x - s.x, x.y - s.y);
    const double ur = (range - p.r0) / p.dr, uz = (x.z - p.z0) / p.dz;
    double us = std::numeric_limits<double>::quiet_NaN();
    if (p.zs_exact != 0) {
      for (int i = 0; i < p.n_zs; ++i) {
        if (std::abs(s.z - p.zs_nodes[i]) <= 1e-4) {
          us = static_cast<double>(i);
          break;
        }
      }
    } else {
      us = p.n_zs > 1 ? (s.z - p.zs0) / p.dzs : (std::abs(s.z - p.zs0) <= 1e-4 ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    }
    if (!(ur >= 0.0 && ur <= p.nr - 1.0) || !(uz >= 0.0 && uz <= p.nz - 1.0) || !(us >= 0.0 && us <= p.n_zs - 1.0)) return true;
    auto ir = static_cast<std::int64_t>(ur), iz = static_cast<std::int64_t>(uz), is = static_cast<std::int64_t>(us);
    if (ir > p.nr - 2) ir = p.nr > 1 ? p.nr - 2 : 0;
    if (iz > p.nz - 2) iz = p.nz > 1 ? p.nz - 2 : 0;
    if (p.zs_exact == 0 && is > p.n_zs - 2) is = p.n_zs > 1 ? p.n_zs - 2 : 0;
    const int cs_n = (p.n_zs > 1 && p.zs_exact == 0) ? 2 : 1, cz_n = p.nz > 1 ? 2 : 1, cr_n = p.nr > 1 ? 2 : 1;
    for (int cs = 0; cs < cs_n; ++cs) {
      for (int cz = 0; cz < cz_n; ++cz) {
        for (int cr = 0; cr < cr_n; ++cr) {
          const std::int64_t k = ((is + cs) * p.nz + iz + cz) * static_cast<std::int64_t>(p.nr) + ir + cr;
          if (table.fallback[static_cast<std::size_t>(k)] != 0) return true;
        }
      }
    }
    return false;
  };
  std::int64_t n = 0;
  for (const Vec3d& x : points) {
    if (!finite_vec3(x)) continue;
    if (straight(sensors[0], x) || straight(sensors[1], x)) ++n;
  }
  return n;
}

std::int64_t ImagingProfile::fallback_count_for_grid(const ImagingTable& table, const PingRecord& record, const Vec3d& origin,
                                                     const std::vector<Vec3d>& dirs, const std::vector<double>& fine_ranges) {
  const recon::BpProfileTable& p = table.view;
  if (table.fallback.empty() || dirs.empty() || fine_ranges.empty()) return 0;
  const std::size_t n_rx = record.geometry.rx.size();
  Vec3d centre{};
  for (std::size_t i = 0; i < n_rx; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    centre += lever;
  }
  if (n_rx > 0) centre = centre / static_cast<double>(n_rx);
  const Vec3d sensors[2] = {world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm),
                            world_position(record.geometry.rx_pose, centre)};

  std::int64_t is_arr[2]{0, 0};
  bool sensor_out[2]{false, false};
  for (int m = 0; m < 2; ++m) {
    const Vec3d& s = sensors[m];
    double us = std::numeric_limits<double>::quiet_NaN();
    if (p.zs_exact != 0) {
      for (int i = 0; i < p.n_zs; ++i) {
        if (std::abs(s.z - p.zs_nodes[i]) <= 1e-4) {
          us = static_cast<double>(i);
          break;
        }
      }
    } else {
      us = p.n_zs > 1 ? (s.z - p.zs0) / p.dzs : (std::abs(s.z - p.zs0) <= 1e-4 ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    }
    if (!(us >= 0.0 && us <= p.n_zs - 1.0)) {
      sensor_out[m] = true;
    } else {
      auto is = static_cast<std::int64_t>(us);
      if (p.zs_exact == 0 && is > p.n_zs - 2) is = p.n_zs > 1 ? p.n_zs - 2 : 0;
      is_arr[m] = is;
    }
  }

  const int cs_n = (p.n_zs > 1 && p.zs_exact == 0) ? 2 : 1, cz_n = p.nz > 1 ? 2 : 1, cr_n = p.nr > 1 ? 2 : 1;
  const std::int64_t nr_max_cell = p.nr > 1 ? p.nr - 2 : 0;
  const std::int64_t nz_max_cell = p.nz > 1 ? p.nz - 2 : 0;

  const auto straight_sensor = [&](int m, const Vec3d& x) {
    if (sensor_out[m]) return true;
    const Vec3d& s = sensors[m];
    const double range = std::hypot(x.x - s.x, x.y - s.y);
    const double ur = (range - p.r0) / p.dr, uz = (x.z - p.z0) / p.dz;
    if (!(ur >= 0.0 && ur <= p.nr - 1.0) || !(uz >= 0.0 && uz <= p.nz - 1.0)) return true;
    if (!table.any_fallback) return false;
    auto ir = static_cast<std::int64_t>(ur), iz = static_cast<std::int64_t>(uz);
    if (ir > nr_max_cell) ir = nr_max_cell;
    if (iz > nz_max_cell) iz = nz_max_cell;
    const std::int64_t is = is_arr[m];
    for (int cs = 0; cs < cs_n; ++cs) {
      for (int cz = 0; cz < cz_n; ++cz) {
        for (int cr = 0; cr < cr_n; ++cr) {
          const std::int64_t k = ((is + cs) * p.nz + iz + cz) * static_cast<std::int64_t>(p.nr) + ir + cr;
          if (table.fallback[static_cast<std::size_t>(k)] != 0) return true;
        }
      }
    }
    return false;
  };

  const std::size_t n_r = fine_ranges.size();
  const std::size_t n_b = dirs.size();
  bool ranges_clean = true;
  for (std::size_t i = 0; i < n_r; ++i) {
    if (!std::isfinite(fine_ranges[i]) || (i > 0 && !(fine_ranges[i] >= fine_ranges[i - 1]))) {
      ranges_clean = false;
      break;
    }
  }
  const bool have_summary = !table.cell_block_summary.empty() && table.summary_is_count > 0 &&
                            table.summary_nz_cells > 0 && table.summary_n_rb > 0;

  // Certified outer-interval test over r in [r0, r1] (r0 <= r1) along `dir`:
  // returns 0 if EVERY point has straight==false, +1 if EVERY point has straight==true, -1 if mixed/boundary.
  const auto classify_span = [&](const Vec3d& dir, double r0, double r1) -> int {
    if (!safe_vec3(origin) || !safe_vec3(dir)) return -1;
    const Vec3d p0 = origin + dir * r0;
    const Vec3d p1 = origin + dir * r1;
    if (!safe_vec3(p0) || !safe_vec3(p1)) return -1;
    if (sensor_out[0] || sensor_out[1]) return 1;

    const double max_abs_r = std::max(std::abs(r0), std::abs(r1));
    const double tol_z = 1e-11 * (1.0 + std::abs(origin.z) + std::abs(dir.z) * max_abs_r);
    const double z_lo_b = std::min(p0.z, p1.z) - tol_z;
    const double z_hi_b = std::max(p0.z, p1.z) + tol_z;
    double uz_lo = (z_lo_b - p.z0) / p.dz;
    double uz_hi = (z_hi_b - p.z0) / p.dz;
    uz_lo -= 1e-11 * (1.0 + std::abs(uz_lo));
    uz_hi += 1e-11 * (1.0 + std::abs(uz_hi));
    if (uz_hi < 0.0 || uz_lo > p.nz - 1.0) return 1;

    int sensor_state[2]{-1, -1};
    for (int m = 0; m < 2; ++m) {
      const Vec3d& s = sensors[m];
      if (!safe_vec3(s)) return -1;
      const double d0 = std::hypot(p0.x - s.x, p0.y - s.y);
      const double d1 = std::hypot(p1.x - s.x, p1.y - s.y);
      const double scale = 1.0 + std::abs(origin.x) + std::abs(s.x) + std::abs(origin.y) + std::abs(s.y) +
                           (std::abs(dir.x) + std::abs(dir.y)) * max_abs_r;
      const double tol_r = 1e-11 * scale;
      const double rng_hi = std::max(d0, d1) + tol_r;
      const double ax = origin.x - s.x, ay = origin.y - s.y;
      const double B = ax * dir.x + ay * dir.y;
      const double C = dir.x * dir.x + dir.y * dir.y;
      double rng_lo = 0.0;
      if (C == 0.0 || B + C * r0 > 1e-9 * scale || B + C * r1 < -1e-9 * scale) {
        rng_lo = std::min(d0, d1) - tol_r;
      } else {
        rng_lo = std::sqrt(std::max(0.0, ax * ax + ay * ay - (B * B) / C)) - tol_r;
      }
      double ur_lo = (rng_lo - p.r0) / p.dr;
      double ur_hi = (rng_hi - p.r0) / p.dr;
      ur_lo -= 1e-11 * (1.0 + std::abs(ur_lo));
      ur_hi += 1e-11 * (1.0 + std::abs(ur_hi));
      if (ur_hi < 0.0 || ur_lo > p.nr - 1.0) return 1;

      if (ur_lo >= 0.0 && ur_hi <= p.nr - 1.0 && uz_lo >= 0.0 && uz_hi <= p.nz - 1.0) {
        if (!table.any_fallback) {
          sensor_state[m] = 0;
        } else if (have_summary) {
          const std::int64_t ir_lo = std::min<std::int64_t>(static_cast<std::int64_t>(ur_lo), nr_max_cell);
          const std::int64_t ir_hi = std::min<std::int64_t>(static_cast<std::int64_t>(ur_hi), nr_max_cell);
          const std::int64_t iz_lo = std::min<std::int64_t>(static_cast<std::int64_t>(uz_lo), nz_max_cell);
          const std::int64_t iz_hi = std::min<std::int64_t>(static_cast<std::int64_t>(uz_hi), nz_max_cell);
          const std::int64_t rb_lo = ir_lo / 64, rb_hi = ir_hi / 64;
          std::uint8_t mask = 0;
          for (std::int64_t iz = iz_lo; iz <= iz_hi && mask != 3U; ++iz) {
            const auto* row = table.cell_block_summary.data() +
                              static_cast<std::size_t>((is_arr[m] * table.summary_nz_cells + iz) * table.summary_n_rb);
            for (std::int64_t rb = rb_lo; rb <= rb_hi; ++rb) {
              mask |= row[rb];
              if (mask == 3U) break;
            }
          }
          if ((mask & 2U) == 0U) {
            sensor_state[m] = 0;
          } else if ((mask & 1U) == 0U) {
            return 1;
          }
        }
      }
    }
    return (sensor_state[0] == 0 && sensor_state[1] == 0) ? 0 : -1;
  };

  const auto count_bearing = [&](std::size_t b) -> std::int64_t {
    const Vec3d& dir = dirs[b];
    if (ranges_clean) {
      const int whole = classify_span(dir, fine_ranges.front(), fine_ranges.back());
      if (whole == 0) return 0;
      if (whole == 1) return static_cast<std::int64_t>(n_r);
      std::int64_t cnt = 0;
      for (std::size_t s0 = 0; s0 < n_r; s0 += 64) {
        const std::size_t s1 = std::min(s0 + 64, n_r) - 1;
        const int blk = classify_span(dir, fine_ranges[s0], fine_ranges[s1]);
        if (blk == 0) continue;
        if (blk == 1) {
          cnt += static_cast<std::int64_t>(s1 - s0 + 1);
          continue;
        }
        for (std::size_t s = s0; s <= s1; ++s) {
          const Vec3d x = origin + dir * fine_ranges[s];
          if (!finite_vec3(x)) continue;
          if (straight_sensor(0, x) || straight_sensor(1, x)) ++cnt;
        }
      }
      return cnt;
    }
    std::int64_t cnt = 0;
    for (std::size_t s = 0; s < n_r; ++s) {
      const Vec3d x = origin + dir * fine_ranges[s];
      if (!finite_vec3(x)) continue;
      if (straight_sensor(0, x) || straight_sensor(1, x)) ++cnt;
    }
    return cnt;
  };

  // First try single-thread whole-bearing sweep when bearings resolve without chunking; parallelize if mixed.
  std::vector<std::int64_t> per_b(n_b, -1);
  if (ranges_clean) {
    bool all_whole = true;
    std::int64_t total = 0;
    for (std::size_t b = 0; b < n_b; ++b) {
      const int whole = classify_span(dirs[b], fine_ranges.front(), fine_ranges.back());
      if (whole == 0) {
        per_b[b] = 0;
      } else if (whole == 1) {
        per_b[b] = static_cast<std::int64_t>(n_r);
        total += static_cast<std::int64_t>(n_r);
      } else {
        all_whole = false;
      }
    }
    if (all_whole) return total;
  }

  parallel_for_host(static_cast<std::int64_t>(n_b), [&](std::int64_t b_idx) {
    const auto b = static_cast<std::size_t>(b_idx);
    if (per_b[b] < 0) per_b[b] = count_bearing(b);
  });
  std::int64_t total = 0;
  for (std::int64_t v : per_b) total += v;
  return total;
}

std::int64_t ImagingProfile::fallback_count_for_grid(const ImagingTable& table, const PingRecord& record, const MapGeometry& g,
                                                     const std::vector<double>& fine_ranges) {
  return fallback_count_for_grid(table, record, g.origin, g.dirs, fine_ranges);
}

std::shared_ptr<const ImagingTable> ImagingProfile::table_from_spec(ImagingTableSpec spec, const PingRecord& record) {
  // Anchored at the array (the supplied rung's anchor_local, environment.cpp): the speed at the receive reference
  // point's depth made the record's, the difference carried to other depths with exp(-dz^2 / 2 L^2) (L 0: uniform).
  if (anchor_local_) {
    const double own = spec.sensor_depths.front();
    const double sound = record.environment.sound_speed;
    spec.knot_depth = anchored_knots(depth_, own, anchor_decay_m_);
    const double lz = anchor_decay_m_;
    const auto [min_in, max_in] = std::minmax_element(speed_.begin(), speed_.end());
    if (lz == 0.0 && (*max_in - *min_in) == 0.0) {
      spec.knot_speed.assign(spec.knot_depth.size(), sound);
    } else {
      const double dc = sound - interp(own, depth_, speed_);
      for (double z : spec.knot_depth) {
        const double dz = z - own;
        const double rho = lz > 0.0 ? std::exp(-0.5 * (dz * dz) / (lz * lz)) : 1.0;
        spec.knot_speed.push_back((z == own && own >= depth_.front() && own <= depth_.back()) ? sound : interp(z, depth_, speed_) + rho * dc);
      }
    }
  } else {
    spec.knot_depth = depth_;
    spec.knot_speed = speed_;
  }
  for (auto it = cache_.begin(); it != cache_.end(); ++it) {
    if (it->first == spec) {
      cache_.splice(cache_.begin(), cache_, it);
      return cache_.front().second;
    }
  }
  std::unique_ptr<ImagingTable> t = build_table(spec.knot_depth, spec.knot_speed, water_depth_, spec.sensor_depths, spec.c_ref, spec.max_range, spec.z_lo,
                                                spec.z_hi, kProfileDr, kProfileDz, kProfileDzs, 2, 1e-11, kProfileJumpTol,
                                                spec.allow_exact);
  // No boundary-free path: the straight line at the record's speed (excess 0, dsin 0), marked.
  recon::BpProfileTable& v = t->view;
  const std::int64_t total_rows = static_cast<std::int64_t>(v.n_zs) * v.nz;
  const auto nr = static_cast<std::int64_t>(v.nr);
  t->fallback.assign(t->excess.size(), 0);
  const auto [min_k, max_k] = std::minmax_element(spec.knot_speed.begin(), spec.knot_speed.end());
  if ((*max_k - *min_k) != 0.0) {
    std::vector<std::uint8_t> row_has_fb(static_cast<std::size_t>(total_rows), 0);
    parallel_for_host(total_rows, [&](std::int64_t row_idx) {
      const std::size_t base = static_cast<std::size_t>(row_idx * nr);
      std::uint8_t any_fb = 0;
      for (std::int64_t k = 0; k < nr; ++k) {
        const std::size_t q = base + static_cast<std::size_t>(k);
        if (std::isnan(t->excess[q]) || std::isnan(t->dsin[q])) {
          t->fallback[q] = 1;
          t->excess[q] = 0.0F;
          t->dsin[q] = 0.0F;
          any_fb = 1;
        }
      }
      row_has_fb[static_cast<std::size_t>(row_idx)] = any_fb;
    });
    for (std::uint8_t f : row_has_fb) {
      if (f != 0) {
        t->any_fallback = true;
        break;
      }
    }
  }
  if (t->any_fallback) {
    const int cs_n = (v.n_zs > 1 && v.zs_exact == 0) ? 2 : 1, cz_n = v.nz > 1 ? 2 : 1, cr_n = v.nr > 1 ? 2 : 1;
    const std::int64_t is_count = (v.zs_exact == 0 && v.n_zs > 1) ? (v.n_zs - 1) : std::max<std::int64_t>(v.n_zs, 1);
    const std::int64_t nz_cells = v.nz > 1 ? (v.nz - 1) : 1;
    const std::int64_t nr_cells = v.nr > 1 ? (v.nr - 1) : 1;
    const std::int64_t n_rb = (nr_cells + 63) / 64;
    t->summary_is_count = is_count;
    t->summary_nz_cells = nz_cells;
    t->summary_n_rb = n_rb;
    t->cell_block_summary.assign(static_cast<std::size_t>(is_count * nz_cells * n_rb), 0);
    parallel_for_host(is_count * nz_cells, [&](std::int64_t cell_row) {
      const std::int64_t is = cell_row / nz_cells;
      const std::int64_t iz = cell_row % nz_cells;
      auto* dst = t->cell_block_summary.data() + static_cast<std::size_t>(cell_row * n_rb);
      for (std::int64_t rb = 0; rb < n_rb; ++rb) {
        const std::int64_t ir0 = rb * 64;
        const std::int64_t ir1 = std::min(ir0 + 64, nr_cells);
        std::uint8_t mask = 0;
        for (std::int64_t ir = ir0; ir < ir1; ++ir) {
          bool bad = false;
          for (int cs = 0; cs < cs_n && !bad; ++cs) {
            for (int cz = 0; cz < cz_n && !bad; ++cz) {
              const auto* fb_row = t->fallback.data() + static_cast<std::size_t>(((is + cs) * v.nz + iz + cz) * nr + ir);
              for (int cr = 0; cr < cr_n; ++cr) {
                if (fb_row[cr] != 0) {
                  bad = true;
                  break;
                }
              }
            }
          }
          mask |= bad ? 2U : 1U;
        }
        dst[rb] = mask;
      }
    });
  }

  // Back into the record's frame: depth below the surface plus surface_z.
  v.z0 += surface_z_;
  v.zs0 += surface_z_;
  for (int i = 0; i < v.n_knots; ++i) v.knot_z[i] += surface_z_;
  if (v.zs_exact != 0) {
    for (int i = 0; i < v.n_zs; ++i) v.zs_nodes[i] += surface_z_;
  }
  ++builds_;
  cache_.emplace_front(spec, std::shared_ptr<const ImagingTable>(std::move(t)));
  if (cache_.size() > kCacheSize) cache_.pop_back();
  return cache_.front().second;
}

std::shared_ptr<const ImagingTable> ImagingProfile::table(const PingRecord& record, const std::vector<Vec3d>& points) {
  return table_from_spec(imaging_table_spec(record, points, surface_z_), record);
}

std::shared_ptr<const ImagingTable> ImagingProfile::table_for_grid(const PingRecord& record, const Vec3d& origin,
                                                                   const std::vector<Vec3d>& dirs,
                                                                   const std::vector<double>& fine_ranges) {
  return table_from_spec(imaging_table_spec_for_grid(record, origin, dirs, fine_ranges, surface_z_), record);
}

std::shared_ptr<const ImagingTable> ImagingProfile::table_for_grid(const PingRecord& record, const MapGeometry& g,
                                                                   const std::vector<double>& fine_ranges) {
  return table_from_spec(imaging_table_spec_for_grid(record, g.origin, g.dirs, fine_ranges, surface_z_), record);
}

double ImagingProfile::sample_range(const PingRecord& row_rec, double r_map, double bearing) const {
  if (!std::isfinite(r_map) || !std::isfinite(bearing) || cache_.empty()) return r_map;
  const double c = row_rec.environment.sound_speed;
  if (!(std::isfinite(c) && c > 0.0)) return r_map;
  Vec3d centre{}, ref{}, tx{};
  sensor_reference_points(row_rec, centre, ref, tx);
  const MapGeometry g = map_geometry(row_rec, {bearing}, false);
  if (g.dirs.empty()) return r_map;
  const Vec3d x = g.origin + g.dirs[0] * r_map;
  if (!finite_vec3(x)) return r_map;
  const auto covers_sensor = [](const recon::BpProfileTable& p, double sz) {
    if (p.zs_exact != 0) {
      for (int i = 0; i < p.n_zs; ++i) {
        if (std::abs(sz - p.zs_nodes[i]) <= 1e-4) return true;
      }
      return false;
    }
    if (p.n_zs > 1) {
      const double us = (sz - p.zs0) / p.dzs;
      return us >= 0.0 && us <= static_cast<double>(p.n_zs - 1);
    }
    return std::abs(sz - p.zs0) <= 1e-4;
  };
  const recon::BpProfileTable* best = nullptr;
  for (const auto& entry : cache_) {
    const recon::BpProfileTable& p = entry.second->view;
    if (std::abs(p.c_ref - c) <= 1e-9 && covers_sensor(p, tx.z) && covers_sensor(p, ref.z)) {
      best = &p;
      break;
    }
  }
  if (best == nullptr) best = &cache_.front().second->view;
  double dsin0 = 0.0, dsin1 = 0.0;
  const double t0 = recon::profile_time(*best, tx, x, dsin0);
  const double t1 = recon::profile_time(*best, ref, x, dsin1);
  const double e0 = std::isfinite(t0) ? (t0 - norm(x - tx) / best->c_ref) : 0.0;
  const double e1 = std::isfinite(t1) ? (t1 - norm(x - ref) / best->c_ref) : 0.0;
  const double r_sample = r_map + 0.5 * c * (e0 + e1);
  return r_sample > 0.0 ? r_sample : r_map;
}

}  // namespace sonar::live
