// The live chain's imaging through a depth-only sound-speed profile (D-353): the C++ port of recon/profile.py
// `profile_table` and the chain's sizing of it. See imaging_profile.hpp.
#include "sonar/live/imaging_profile.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "sonar/live/environment.hpp"
#include "sonar/sim/refraction.hpp"

namespace sonar::live {

namespace {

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

/// recon/profile.py `_drop_jumps` on one [nz, nr] table (double in, as the solver gives it): NaN at the nodes around a
/// second difference above `jump_tol` along either axis, and dsin NaN wherever excess is.
void drop_jumps(std::vector<double>& e, std::vector<double>& s, std::int64_t nz, std::int64_t nr, double jump_tol) {
  const auto at = [nr](std::int64_t i, std::int64_t k) { return static_cast<std::size_t>(i * nr + k); };
  std::vector<std::uint8_t> bad(e.size(), 0);
  for (std::size_t q = 0; q < e.size(); ++q) bad[q] = std::isfinite(e[q]) ? 0 : 1;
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
  for (std::size_t q = 0; q < e.size(); ++q) {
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
  const sim::refraction::Profile sp(prof.depth, prof.speed, prof.has_bottom);
  const std::vector<double> grid = refracted_angle_grid();
  auto out = std::make_unique<ImagingTable>();
  const auto per = static_cast<std::size_t>(nz * nr);
  out->excess.resize(nodes.size() * per);
  out->dsin.resize(nodes.size() * per);
  double margin = -1.0;
  bool any = false;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    sim::refraction::ArrivalTable t =
        sim::refraction::first_arrival_table(sp, nodes[i], c_ref, 0.0, dr, nr, z_lo, dz, nz, max_turns, grid, tol);
    drop_jumps(t.excess, t.dsin, nz, nr, jump_tol);
    for (std::size_t q = 0; q < per; ++q) {
      out->excess[i * per + q] = static_cast<float>(t.excess[q]);
      out->dsin[i * per + q] = static_cast<float>(t.dsin[q]);
    }
    // the largest bend of a launch direction in the tables (rad): widens the kernel's beam pre-tests
    for (std::int64_t iz = 0; iz < nz; ++iz) {
      const double zz = (z_lo + dz * static_cast<double>(iz)) - nodes[i];
      for (std::int64_t k = 0; k < nr; ++k) {
        const double rr = dr * static_cast<double>(k);
        const double slant = std::hypot(rr, zz);
        const double s0 = slant > 0.0 ? zz / slant : 0.0;
        const double ds = static_cast<double>(out->dsin[i * per + static_cast<std::size_t>(iz * nr + k)]);
        const double bend = std::abs(std::asin(std::min(std::max(s0 + ds, -1.0), 1.0)) - std::asin(s0));
        if (std::isfinite(bend)) {
          any = true;
          margin = std::max(margin, bend);
        }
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
  const std::size_t n_rx = record.geometry.rx.size();
  if (n_rx == 0) throw std::invalid_argument("imaging profile: the record has no receive elements");
  // The receive reference point (the array centre) in the body frame, and the transmitter.
  Vec3d centre{};
  for (std::size_t i = 0; i < n_rx; ++i) {
    Vec3d lever = record.geometry.rx[i].lever_arm;
    if (i < record.calibration.position_offset.size()) lever += record.calibration.position_offset[i];
    centre += lever;
  }
  centre = centre / static_cast<double>(n_rx);
  const Pose& rx = record.geometry.rx_pose;
  const Vec3d ref = world_position(rx, centre);
  const Vec3d tx = world_position(record.geometry.tx_pose, record.geometry.tx.lever_arm);
  double reach = 0.0, z_min = std::numeric_limits<double>::infinity(), z_max = -std::numeric_limits<double>::infinity();
  bool any = false;
  for (const Vec3d& p : points) {
    if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) continue;
    any = true;
    reach = std::max({reach, std::hypot(p.x - ref.x, p.y - ref.y), std::hypot(p.x - tx.x, p.y - tx.y)});
    z_min = std::min(z_min, p.z);
    z_max = std::max(z_max, p.z);
  }
  if (!any) throw std::invalid_argument("imaging profile: no finite image points");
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
    if (!(std::isfinite(x.x) && std::isfinite(x.y) && std::isfinite(x.z))) continue;
    if (straight(sensors[0], x) || straight(sensors[1], x)) ++n;
  }
  return n;
}

std::shared_ptr<const ImagingTable> ImagingProfile::table(const PingRecord& record, const std::vector<Vec3d>& points) {
  ImagingTableSpec spec = imaging_table_spec(record, points, surface_z_);
  // Anchored at the array (the supplied rung's anchor_local, environment.cpp): the speed at the receive reference
  // point's depth made the record's, the difference carried to other depths with exp(-dz^2 / 2 L^2) (L 0: uniform).
  if (anchor_local_) {
    const double own = spec.sensor_depths.front();
    const double sound = record.environment.sound_speed;
    spec.knot_depth = anchored_knots(depth_, own, anchor_decay_m_);
    const double dc = sound - interp(own, depth_, speed_);
    const double lz = anchor_decay_m_;
    for (double z : spec.knot_depth) {
      const double dz = z - own;
      const double rho = lz > 0.0 ? std::exp(-0.5 * (dz * dz) / (lz * lz)) : 1.0;
      spec.knot_speed.push_back((z == own && own >= depth_.front() && own <= depth_.back()) ? sound : interp(z, depth_, speed_) + rho * dc);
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
  t->fallback.assign(t->excess.size(), 0);
  for (std::size_t q = 0; q < t->excess.size(); ++q) {
    if (std::isnan(t->excess[q]) || std::isnan(t->dsin[q])) {
      t->fallback[q] = 1;
      t->excess[q] = 0.0F;
      t->dsin[q] = 0.0F;
    }
  }
  // Back into the record's frame: depth below the surface plus surface_z.
  recon::BpProfileTable& v = t->view;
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

}  // namespace sonar::live
