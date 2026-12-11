// Backprojection kernel body: one output point. Compiled for host and device.
#pragma once

#include <cmath>
#include <cstdint>

#include "sonar/core/directivity.hpp"
#include "sonar/recon/backproject.hpp"

#if SONAR_DEVICE_BUILD
#include <cuda_runtime.h>
#endif

namespace sonar::recon {

/// Reference delay of one group at one point, solved in double precision.
struct RefDelay {
  double tau;       ///< two-way delay via the reference point, s
  double r_tx;      ///< transmit leg, m
  double r_rx;      ///< receive leg to the reference point at arrival, m
  Vec3f v;          ///< velocity of the reference point at arrival, body frame, m/s
  Vec3f w;          ///< reference-to-point vector at arrival, body frame
  std::int64_t n0;  ///< integer part of the sample position
  float frac0;      ///< fractional part of the sample position
  float phase0;     ///< carrier phase, cycles, in [0, 1)
  float c_rx;       ///< speed for the element differentials: the ping's, or the profile's at the array
  Vec3f tx_dir;     ///< transmit direction at the transmitter (world); with a profile, the curved launch
};

/// Speed at depth z from the profile's knots (np.interp: the end speeds beyond them).
SONAR_INLINE double profile_speed(const BpProfileTable& p, double z) {
  if (p.n_knots < 1) return p.c_ref;
  if (!(z > p.knot_z[0])) return p.knot_c[0];
  for (int i = 1; i < p.n_knots; ++i) {
    if (z < p.knot_z[i]) {
      const double slope = (p.knot_c[i] - p.knot_c[i - 1]) / (p.knot_z[i] - p.knot_z[i - 1]);
      return slope * (z - p.knot_z[i - 1]) + p.knot_c[i - 1];
    }
  }
  return p.knot_c[p.n_knots - 1];
}

/// D-420: the azimuth blocks a lookup reads (BpProfileTable::n_az), from the horizontal vector (hx north, hy east):
/// block offsets `off0`, `off1` (floats) and the weight `fa` of the second. n_az 1: one block, off0 = 0, `n` 1.
SONAR_INLINE int profile_azimuth_blocks(const BpProfileTable& p, double hx, double hy, std::int64_t& off0, std::int64_t& off1,
                                        double& fa) {
  off0 = 0;
  off1 = 0;
  fa = 0.0;
  if (p.n_az <= 1) return 1;
  const std::int64_t block = static_cast<std::int64_t>(p.n_zs) * p.nz * static_cast<std::int64_t>(p.nr);
  const double n = static_cast<double>(p.n_az);
  double ua = (std::atan2(hy, hx) - p.az0) / p.daz;
  std::int64_t i0 = 0, i1 = 0;
  if (p.az_periodic != 0) {
    ua = ua - n * std::floor(ua / n);
    if (!(ua >= 0.0 && ua < n)) ua = 0.0;
    i0 = static_cast<std::int64_t>(ua);
    if (i0 > p.n_az - 1) i0 = p.n_az - 1;
    fa = ua - static_cast<double>(i0);
    i1 = (i0 + 1) % p.n_az;
  } else {
    if (!(ua > 0.0)) ua = 0.0;
    if (ua > n - 1.0) ua = n - 1.0;
    i0 = static_cast<std::int64_t>(ua);
    if (i0 > p.n_az - 2) i0 = p.n_az - 2;
    fa = ua - static_cast<double>(i0);
    i1 = i0 + 1;
  }
  off0 = i0 * block;
  off1 = i1 * block;
  return 2;
}

/// One leg through the profile (BpProfileTable): the travel time from `sensor` to `x`, hypot / c_ref in double plus
/// the tabulated excess (trilinear: sensor depth, point depth, horizontal range; with an azimuth axis, linear between
/// the two neighbouring azimuth blocks too), and the curved launch sine minus the straight one in `dsin`. NaN outside
/// the tables or where a corner has no path (a shadow zone).
SONAR_INLINE double profile_time(const BpProfileTable& p, const Vec3d& sensor, const Vec3d& x, double& dsin) {
  const double hx = x.x - sensor.x, hy = x.y - sensor.y;
  const double range = std::sqrt(hx * hx + hy * hy);
  const double slant = norm(x - sensor);
  const double nan = kNaN;
  dsin = nan;
  const double ur = (range - p.r0) / p.dr;
  const double uz = (x.z - p.z0) / p.dz;
  // Listed sensor depths (zs_exact): the sensor must be within 1e-4 m of one (the excess changes by under 3e-9 s
  // there; PHYSICS_NOTES 47.9). Else nodes zs0 + i dzs, linear between.
  double us = nan;
  if (p.zs_exact != 0) {
    for (int i = 0; i < p.n_zs; ++i) {
      if (std::abs(sensor.z - p.zs_nodes[i]) <= 1e-4) {
        us = static_cast<double>(i);
        break;
      }
    }
  } else {
    us = p.n_zs > 1 ? (sensor.z - p.zs0) / p.dzs : (std::abs(sensor.z - p.zs0) <= 1e-4 ? 0.0 : nan);
  }
  if (!(ur >= 0.0 && ur <= static_cast<double>(p.nr - 1)) || !(uz >= 0.0 && uz <= static_cast<double>(p.nz - 1)) ||
      !(us >= 0.0 && us <= static_cast<double>(p.n_zs - 1))) {
    return nan;
  }
  auto ir = static_cast<std::int64_t>(ur);
  auto iz = static_cast<std::int64_t>(uz);
  auto is = static_cast<std::int64_t>(us);
  if (ir > p.nr - 2) ir = p.nr > 1 ? p.nr - 2 : 0;
  if (iz > p.nz - 2) iz = p.nz > 1 ? p.nz - 2 : 0;
  if (p.zs_exact == 0 && is > p.n_zs - 2) is = p.n_zs > 1 ? p.n_zs - 2 : 0;
  const double fr = p.nr > 1 ? ur - static_cast<double>(ir) : 0.0;
  const double fz = p.nz > 1 ? uz - static_cast<double>(iz) : 0.0;
  const double fs = (p.n_zs > 1 && p.zs_exact == 0) ? us - static_cast<double>(is) : 0.0;
  const std::int64_t sr = p.nr > 1 ? 1 : 0, sz = p.nz > 1 ? p.nr : 0;
  const std::int64_t ss = (p.n_zs > 1 && p.zs_exact == 0) ? static_cast<std::int64_t>(p.nz) * p.nr : 0;
  std::int64_t off_a[2] = {0, 0};
  double fa = 0.0;
  const int ca_n = profile_azimuth_blocks(p, hx, hy, off_a[0], off_a[1], fa);
  double e = 0.0, d = 0.0;
  for (int ca = 0; ca < ca_n; ++ca) {
    const double wa = ca == 0 ? 1.0 - fa : fa;
    for (int cs = 0; cs < 2; ++cs) {
      const double ws = cs == 0 ? 1.0 - fs : fs;
      for (int cz = 0; cz < 2; ++cz) {
        const double wz = cz == 0 ? 1.0 - fz : fz;
        for (int cr = 0; cr < 2; ++cr) {
          const double wr = cr == 0 ? 1.0 - fr : fr;
          const std::int64_t k = off_a[ca] + (is * p.nz + iz) * static_cast<std::int64_t>(p.nr) + ir + cs * ss + cz * sz + cr * sr;
          double w = ws * wz * wr;
          if (ca_n > 1) w *= wa;   // n_az 1: the weight exactly as before
          const double ek = static_cast<double>(p.excess[k]), dk = static_cast<double>(p.dsin[k]);
          if (!(ek == ek) || !(dk == dk)) return nan;  // a corner without a path: no contribution near a shadow edge
          e += w * ek;
          d += w * dk;
        }
      }
    }
  }
  dsin = d;
  return slant / p.c_ref + e;
}
  const double hx = x.x - sensor.x, hy = x.y - sensor.y;
  const double range = std::sqrt(hx * hx + hy * hy);
  const double slant = norm(x - sensor);
  const double nan = kNaN;
  dsin = nan;
  const double ur = (range - p.r0) / p.dr;
  const double uz = (x.z - p.z0) / p.dz;
  // Listed sensor depths (zs_exact): the sensor must be within 1e-4 m of one (the excess changes by under 3e-9 s
  // there; PHYSICS_NOTES 47.9). Else nodes zs0 + i dzs, linear between.
  double us = nan;
  if (p.zs_exact != 0) {
    for (int i = 0; i < p.n_zs; ++i) {
      if (std::abs(sensor.z - p.zs_nodes[i]) <= 1e-4) {
        us = static_cast<double>(i);
        break;
      }
    }
  } else {
    us = p.n_zs > 1 ? (sensor.z - p.zs0) / p.dzs : (std::abs(sensor.z - p.zs0) <= 1e-4 ? 0.0 : nan);
  }
  if (!(ur >= 0.0 && ur <= static_cast<double>(p.nr - 1)) || !(uz >= 0.0 && uz <= static_cast<double>(p.nz - 1)) ||
      !(us >= 0.0 && us <= static_cast<double>(p.n_zs - 1))) {
    return nan;
  }
  auto ir = static_cast<std::int64_t>(ur);
  auto iz = static_cast<std::int64_t>(uz);
  auto is = static_cast<std::int64_t>(us);
  if (ir > p.nr - 2) ir = p.nr > 1 ? p.nr - 2 : 0;
  if (iz > p.nz - 2) iz = p.nz > 1 ? p.nz - 2 : 0;
  if (p.zs_exact == 0 && is > p.n_zs - 2) is = p.n_zs > 1 ? p.n_zs - 2 : 0;
  const double fr = p.nr > 1 ? ur - static_cast<double>(ir) : 0.0;
  const double fz = p.nz > 1 ? uz - static_cast<double>(iz) : 0.0;
  const double fs = (p.n_zs > 1 && p.zs_exact == 0) ? us - static_cast<double>(is) : 0.0;
  const std::int64_t sr = p.nr > 1 ? 1 : 0, sz = p.nz > 1 ? p.nr : 0;
  const std::int64_t ss = (p.n_zs > 1 && p.zs_exact == 0) ? static_cast<std::int64_t>(p.nz) * p.nr : 0;
  double e = 0.0, d = 0.0;
  for (int cs = 0; cs < 2; ++cs) {
    const double ws = cs == 0 ? 1.0 - fs : fs;
    for (int cz = 0; cz < 2; ++cz) {
      const double wz = cz == 0 ? 1.0 - fz : fz;
      for (int cr = 0; cr < 2; ++cr) {
        const double wr = cr == 0 ? 1.0 - fr : fr;
        const std::int64_t k = (is * p.nz + iz) * static_cast<std::int64_t>(p.nr) + ir + cs * ss + cz * sz + cr * sr;
        const double w = ws * wz * wr;
        const double ek = static_cast<double>(p.excess[k]), dk = static_cast<double>(p.dsin[k]);
        if (!(ek == ek) || !(dk == dk)) return nan;  // a corner without a path: no contribution near a shadow edge
        e += w * ek;
        d += w * dk;
      }
    }
  }
  dsin = d;
  return slant / p.c_ref + e;
}

/// The vector from a sensor to x as the curved path sees it: the straight vector's azimuth, the curved launch
/// elevation (straight sine + dsin), length `length` (the speed at the sensor times the travel time).
SONAR_INLINE Vec3d apparent_vector(const Vec3d& w, double dsin, double length) {
  const double h = std::sqrt(w.x * w.x + w.y * w.y);
  const double slant = norm(w);
  double s = (slant > 0.0 ? w.z / slant : 0.0) + dsin;
  s = s > 1.0 ? 1.0 : (s < -1.0 ? -1.0 : s);
  const double c = std::sqrt(1.0 - s * s);
  if (!(h > 0.0)) return Vec3d(0.0, 0.0, length * s);
  return Vec3d(length * c * w.x / h, length * c * w.y / h, length * s);
}

/// Where the kernel reads trajectory residuals from.
struct TrajectoryAccess {
  const Vec3f* table = nullptr;  ///< concatenated residual tables (host memory or device memory)
  PositionLookup mode = PositionLookup::Analytic;
#if SONAR_DEVICE_BUILD
  cudaTextureObject_t texture = 0;  ///< 2-D float4 texture: row = ping, column = table entry
#endif
};

/// Residual of the platform trajectory about its first-order model at time t.
/// The residual is small (millimetres to centimetres), which is what lets float32
/// values and 8-bit hardware interpolation weights meet the phase budget.
SONAR_INLINE Vec3d trajectory_residual(const BpGroup& g, std::int64_t ig, const TrajectoryAccess& a,
                                       double t) {
  if (a.mode == PositionLookup::Analytic || g.traj_count < 2) return Vec3d{};
  double u = (t - g.traj_t0) / g.traj_dt;
  const double last = static_cast<double>(g.traj_count - 1);
  u = u < 0.0 ? 0.0 : (u > last ? last : u);
#if defined(__CUDA_ARCH__)
  if (a.mode == PositionLookup::Texture) {
    // Hardware linear filtering between texel centres (at integer + 0.5).
    const float4 v = tex2D<float4>(a.texture, static_cast<float>(u) + 0.5F,
                                   static_cast<float>(ig) + 0.5F);
    return Vec3d(static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z));
  }
#else
  (void)ig;
#endif
  auto i = static_cast<std::int64_t>(u);
  if (i > g.traj_count - 2) i = g.traj_count - 2;
  float w = static_cast<float>(u - static_cast<double>(i));
  if (a.mode == PositionLookup::Texture) {
    // Host emulation of the texture unit: the weight is held with 8 fractional bits.
    w = std::floor(w * 256.0F + 0.5F) / 256.0F;
  }
  const Vec3f p0 = a.table[g.traj_offset + i];
  const Vec3f p1 = a.table[g.traj_offset + i + 1];
  return Vec3d(p0 + (p1 - p0) * w);
}

/// Position of the receive reference point at time t after transmit, and the body
/// attitude then.
SONAR_INLINE Vec3d reference_position(const BpGroup& g, double t, Mat3d& rot,
                                      const Vec3d& residual = Vec3d{}) {
  if (g.static_attitude != 0) {
    rot = g.rot0;  // no attitude rates: skip six float64 trigonometric calls per evaluation
  } else {
    rot = rotation_ned(g.rx_rpy.x + g.rx_rates.x * t, g.rx_rpy.y + g.rx_rates.y * t,
                       g.rx_rpy.z + g.rx_rates.z * t);
  }
  return g.rx_pos + g.rx_vel * t + rot * g.ref_lever + residual;
}

/// A reference delay with no path (a leg outside the tables or in a shadow zone): every field set, the time and the
/// split NaN, so that whatever reads it (the kernel skips it on tau) gets NaN, never an unset value.
SONAR_INLINE RefDelay no_path(RefDelay r, double tau) {
  const float nanf = static_cast<float>(kNaN);
  r.tau = tau;
  r.r_rx = kNaN;
  r.v = Vec3f(0.0F, 0.0F, 0.0F);
  r.w = Vec3f(0.0F, 0.0F, 0.0F);
  r.n0 = 0;
  r.frac0 = nanf;
  r.phase0 = nanf;
  return r;
}

SONAR_INLINE RefDelay reference_delay(const BpGroup& g, const Vec3d& x, bool stop_and_hop,
                                      std::int64_t ig = 0,
                                      const TrajectoryAccess& traj = TrajectoryAccess{},
                                      const BpProfileTable* profile = nullptr) {
  RefDelay r;
  const Vec3d from_tx = x - g.tx_pos;
  r.c_rx = static_cast<float>(g.sound_speed);
  if (profile != nullptr) {
    // Each leg's travel time through the depth-only profile (BpProfileTable); D-06's split below is unchanged.
    double dsin_tx;
    const double t_tx = profile_time(*profile, g.tx_pos, x, dsin_tx);
    r.r_tx = profile->c_ref * t_tx;
    r.tx_dir = Vec3f(apparent_vector(from_tx, dsin_tx, 1.0));
    Mat3d rot;
    Vec3d sensor = reference_position(g, 0.0, rot);
    double dsin_rx;
    double t_rx = profile_time(*profile, sensor, x, dsin_rx);
    double tau = t_tx + t_rx;
    Vec3d v_ref{};
    if (!std::isfinite(tau)) return no_path(r, tau);  // never look a NaN time up in the trajectory table
    if (!stop_and_hop) {
      for (int i = 0; i < 3; ++i) {
        sensor = reference_position(g, tau, rot, trajectory_residual(g, ig, traj, tau));
        t_rx = profile_time(*profile, sensor, x, dsin_rx);
        tau = t_tx + t_rx;
        if (!std::isfinite(tau)) return no_path(r, tau);
      }
      sensor = reference_position(g, tau, rot, trajectory_residual(g, ig, traj, tau));
      t_rx = profile_time(*profile, sensor, x, dsin_rx);
      Mat3d rot_h;
      const double h = 1e-3;
      v_ref = (reference_position(g, tau + h, rot_h, trajectory_residual(g, ig, traj, tau + h)) -
               reference_position(g, tau - h, rot_h, trajectory_residual(g, ig, traj, tau - h))) /
              (2.0 * h);
    }
    const double c_rx = profile_speed(*profile, sensor.z);
    r.c_rx = static_cast<float>(c_rx);
    const Vec3d w = apparent_vector(x - sensor, dsin_rx, c_rx * t_rx);
    r.tau = tau;
    r.r_rx = c_rx * t_rx;
    r.w = Vec3f(rot.transposed() * w);
    r.v = Vec3f(rot.transposed() * v_ref);
    const double s = (tau - g.start_time) * g.sample_rate;
    const double s_floor = std::floor(s);
    r.n0 = static_cast<std::int64_t>(s_floor);
    r.frac0 = static_cast<float>(s - s_floor);
    const double cyc = g.carrier * tau;
    r.phase0 = static_cast<float>(cyc - std::floor(cyc));
    return r;
  }
  r.r_tx = g.tx_plane_wave != 0 ? dot(from_tx, g.tx_dir) : norm(from_tx);
  r.tx_dir = g.tx_plane_wave != 0 ? Vec3f(g.tx_dir) : Vec3f(from_tx / (r.r_tx > 1e-12 ? r.r_tx : 1e-12));
  Mat3d rot;
  Vec3d w = x - reference_position(g, 0.0, rot);
  double r_rx = norm(w);
  double tau = (r.r_tx + r_rx) / g.sound_speed;
  Vec3d v_ref{};
  if (!stop_and_hop) {
    // The receiver keeps moving and turning until the echo arrives: tau is implicit.
    // The map contracts by v/c per pass, so three passes reach round-off.
    for (int i = 0; i < 3; ++i) {
      w = x - reference_position(g, tau, rot, trajectory_residual(g, ig, traj, tau));
      r_rx = norm(w);
      tau = (r.r_tx + r_rx) / g.sound_speed;
    }
    w = x - reference_position(g, tau, rot, trajectory_residual(g, ig, traj, tau));
    r_rx = norm(w);
    // Velocity of the reference point at arrival (translation plus lever-arm rotation),
    // by central difference of the exact position.
    Mat3d rot_h;
    const double h = 1e-3;
    v_ref = (reference_position(g, tau + h, rot_h, trajectory_residual(g, ig, traj, tau + h)) -
             reference_position(g, tau - h, rot_h, trajectory_residual(g, ig, traj, tau - h))) /
            (2.0 * h);
  }
  r.tau = tau;
  r.r_rx = r_rx;
  // Elements are described in the body frame, so express w there (at arrival attitude).
  r.w = Vec3f(rot.transposed() * w);
  r.v = Vec3f(rot.transposed() * v_ref);
  // Split while still in double: integer sample, fractional sample, fractional cycle.
  const double s = (tau - g.start_time) * g.sample_rate;
  const double s_floor = std::floor(s);
  r.n0 = static_cast<std::int64_t>(s_floor);
  r.frac0 = static_cast<float>(s - s_floor);
  const double cyc = g.carrier * tau;
  r.phase0 = static_cast<float>(cyc - std::floor(cyc));
  return r;
}

/// Extra delay of one element relative to its group's reference, in float32.
/// Only the differential path is computed here; its size is bounded by the aperture,
/// so float32 keeps it accurate to nanometres. `to_point` is in the body frame.
SONAR_INLINE float element_delay(const BpGroup& g, const BpRecord& e, const RefDelay& ref,
                                 Vec3f& to_point, float& r_elem) {
  to_point = ref.w - e.d;
  r_elem = norm(to_point);
  const float r_ref = static_cast<float>(ref.r_rx);
  const float denom = r_elem + r_ref;
  const float dr = denom > 1e-12F ? (dot(e.d, e.d) - 2.0F * dot(ref.w, e.d)) / denom : 0.0F;
  // The receiver moves on during the differential delay too. Each element has its own
  // range rate, -u_e . v, because it sees the point from a slightly different direction.
  const float range_rate = r_elem > 1e-12F ? -dot(to_point, ref.v) / r_elem : 0.0F;
  (void)g;
  const float c_eff = ref.c_rx - range_rate;
  return std::abs(c_eff) > 1e-6F ? dr / c_eff : 0.0F;
}

/// One-way travel time from a sensor in the water to a point, with refraction at a flat
/// interface when the point lies below it. The ray obeys Snell's law, which is the path
/// of least time (Fermat): the crossing point is found by Newton iteration on the
/// derivative of the travel time, which is convex in the crossing offset.
SONAR_INLINE double refracted_time(const Vec3d& sensor, const Vec3d& x, double c_water,
                                   double c_sediment, double interface_z) {
  const double a = interface_z - sensor.z;  // sensor height above the interface
  const double b = x.z - interface_z;       // point depth below it
  if (!(a > 0.0) || !(b > 0.0)) return norm(x - sensor) / c_water;  // no crossing: straight ray
  const double dx = x.x - sensor.x, dy = x.y - sensor.y;
  const double dist = std::sqrt(dx * dx + dy * dy);  // horizontal separation
  // u: horizontal distance from the sensor to the crossing point, in [0, dist].
  double u = dist * a / (a + b);  // straight-line crossing as the starting guess
  for (int i = 0; i < 8; ++i) {
    const double l1 = std::sqrt(u * u + a * a);
    const double l2 = std::sqrt((dist - u) * (dist - u) + b * b);
    const double f = u / (c_water * l1) - (dist - u) / (c_sediment * l2);
    const double df = a * a / (c_water * l1 * l1 * l1) + b * b / (c_sediment * l2 * l2 * l2);
    u -= f / df;
    u = u < 0.0 ? 0.0 : (u > dist ? dist : u);
  }
  return std::sqrt(u * u + a * a) / c_water + std::sqrt((dist - u) * (dist - u) + b * b) / c_sediment;
}

/// True when `dir` lies inside factor * FWHM / 2 of the boresight in both planes.
SONAR_INLINE bool in_field_of_view(const Vec3f& boresight, const Vec3f& az, const Vec3f& el,
                                   float bw_az, float bw_el, const Vec3f& dir, float factor) {
  const bool omni_az = !(bw_az == bw_az);
  const bool omni_el = !(bw_el == bw_el);
  if (omni_az && omni_el) return true;
  if (dot(dir, boresight) <= 0.0F) return false;
  const float half_pi = 1.5707963F;
  if (!omni_az) {
    const float lim = 0.5F * factor * bw_az;
    if (lim < half_pi && std::abs(dot(dir, az)) > std::sin(lim)) return false;
  }
  if (!omni_el) {
    const float lim = 0.5F * factor * bw_el;
    if (lim < half_pi && std::abs(dot(dir, el)) > std::sin(lim)) return false;
  }
  return true;
}

/// Field-of-view test widened by `margin` radians, for whole blocks of points.
SONAR_INLINE bool in_field_of_view_margin(const Vec3f& boresight, const Vec3f& az, const Vec3f& el,
                                          float bw_az, float bw_el, const Vec3f& dir, float factor,
                                          float margin) {
  const bool omni_az = !(bw_az == bw_az);
  const bool omni_el = !(bw_el == bw_el);
  if (omni_az && omni_el) return true;
  const float half_pi = 1.5707963F;
  if (margin >= half_pi) return true;
  if (dot(dir, boresight) <= -std::sin(margin)) return false;
  if (!omni_az) {
    const float lim = 0.5F * factor * bw_az + margin;
    if (lim < half_pi && std::abs(dot(dir, az)) > std::sin(lim)) return false;
  }
  if (!omni_el) {
    const float lim = 0.5F * factor * bw_el + margin;
    if (lim < half_pi && std::abs(dot(dir, el)) > std::sin(lim)) return false;
  }
  return true;
}

/// Added to the pre-test's angular margin, rad: it covers float32 rounding of the direction
/// (about 1e-7) with a wide berth, and is not an allowance for motion (those are explicit:
/// array extent, speed, turn rate and BpGroup::traj_allowance).
inline constexpr float kFovRoundingMargin = 1e-3F;

/// Azimuth factor of the two-way pattern (transmit times element; `sonar::directivity`'s sinc model, NaN = omni) at
/// the direction cosine u along the transmit azimuth axis.
SONAR_HD inline float two_way_azimuth(float u, float bw_tx, float bw_rx) {
  float d = 1.0F;
  if (bw_tx == bw_tx) d *= sinc_pi(0.886F * u / bw_tx);
  if (bw_rx == bw_rx) d *= sinc_pi(0.886F * u / bw_rx);
  return d;
}

/// Along-track ambiguity weight (sonar-v6rn, ours): s^2 rho^2 / (s^2 rho^2 + a^2), with s = P(u) the two-way pattern
/// where the point is and a^2 = P(u + du)^2 + P(u - du)^2 what the receive array's grating lobes (du = wavelength /
/// element pitch in direction cosine) let in from there. 1 where the pattern holds the grating lobe far under rho, 1/2
/// where the ambiguity-to-signal ratio a/s equals rho, toward 0 beyond: each pixel's processed azimuth band is limited
/// smoothly to the part that is unambiguous to the level rho. Python mirror: gpusonar.recon.sas.ambiguity_weight.
SONAR_HD inline float ambiguity_weight(float u, float bw_tx, float bw_rx, float du, float rho) {
  const float s = two_way_azimuth(u, bw_tx, bw_rx);
  const float a1 = two_way_azimuth(u + du, bw_tx, bw_rx);
  const float a2 = two_way_azimuth(u - du, bw_tx, bw_rx);
  const float num = s * s * rho * rho;
  const float den = num + a1 * a1 + a2 * a2;
  return den > 0.0F ? num / den : 0.0F;
}

/// Number of blocks along a grid dimension of n points.
SONAR_INLINE std::int64_t block_count(std::int64_t n, std::int64_t block) {
  return (n + block - 1) / block;
}

/// Coarse pass of ray culling: decides, per (ping, block), whether any point of the
/// block can lie in both the transmit and the receive beam of that ping.
///
/// A block is kept when any of its four corners passes the field-of-view test. The
/// paper relies on beam convexity for this, but a beam narrower than a block can pass
/// between the corners, so the test is widened by the angle the block subtends from
/// the sonar (plus the array's own extent and its motion during the flight time).
/// Kept blocks are then tested point by point, without the margin, in the main kernel.
struct CullKernel {
  const BpGroup* groups;
  const BpRecord* records;
  const Vec3d* points;
  unsigned char* mask;  ///< [n_groups * n_blocks]
  std::int64_t rows, cols, block;
  std::int64_t blocks_r, blocks_c;
  float fov_factor;
  float aperture_radius;  ///< largest element offset from a group's reference, m
  float extra_margin = 0.0F;  ///< rad added to every angular margin (a profile's bending: BpProfileTable::angle_margin)

  SONAR_HD void operator()(std::int64_t idx) const {
    const std::int64_t n_blocks = blocks_r * blocks_c;
    const std::int64_t ig = idx / n_blocks;
    const std::int64_t ib = idx % n_blocks;
    const std::int64_t br = ib / blocks_c, bc = ib % blocks_c;
    const std::int64_t r0 = br * block, c0 = bc * block;
    std::int64_t r1 = r0 + block - 1, c1 = c0 + block - 1;
    if (r1 > rows - 1) r1 = rows - 1;
    if (c1 > cols - 1) c1 = cols - 1;
    const Vec3d corner[4] = {points[r0 * cols + c0], points[r0 * cols + c1],
                             points[r1 * cols + c0], points[r1 * cols + c1]};
    const Vec3d centre = (corner[0] + corner[1] + corner[2] + corner[3]) * 0.25;
    double radius = 0.0;
    for (int k = 0; k < 4; ++k) {
      const double d = norm(corner[k] - centre);
      if (d > radius) radius = d;
    }

    const BpGroup& g = groups[ig];
    Mat3d rot;
    const Vec3d rx = reference_position(g, 0.0, rot);
    const BpRecord& e = records[g.first_record];  // elements of a ping share their pattern
    const float half_pi = 1.5707963F;
    bool keep = false;
    for (int k = 0; k < 4 && !keep; ++k) {
      // Receive side.
      const Vec3d to_rx = corner[k] - rx;
      const double dist_rx = norm(to_rx);
      const double reach = radius + static_cast<double>(aperture_radius) + static_cast<double>(g.traj_allowance);
      float margin_rx = half_pi;
      if (dist_rx > reach) {
        const double flight = 2.0 * (dist_rx + radius) / g.sound_speed;
        const double drift = norm(g.rx_vel) * flight;        // receiver motion before arrival
        const double turn = norm(g.rx_rates) * flight;       // attitude change before arrival
        const double a = std::asin((reach + drift) / dist_rx < 1.0 ? (reach + drift) / dist_rx : 1.0) + turn +
                         static_cast<double>(kFovRoundingMargin) + static_cast<double>(extra_margin);
        margin_rx = a < static_cast<double>(half_pi) ? static_cast<float>(a) : half_pi;
      }
      const Vec3f dir_rx = Vec3f(rot.transposed() * (to_rx / (dist_rx > 1e-12 ? dist_rx : 1e-12)));
      if (!in_field_of_view_margin(e.boresight, e.az, e.el, e.bw_az, e.bw_el, dir_rx, fov_factor,
                                   margin_rx)) {
        continue;
      }
      // Transmit side (tested separately: the pair may be bistatic).
      if (g.tx_plane_wave != 0) {
        keep = true;
        break;
      }
      const Vec3d to_tx = corner[k] - g.tx_pos;
      const double dist_tx = norm(to_tx);
      float margin_tx = half_pi;
      if (dist_tx > radius) {
        const double a_tx = std::asin(radius / dist_tx) + static_cast<double>(kFovRoundingMargin) +
                            static_cast<double>(extra_margin);
        margin_tx = a_tx < static_cast<double>(half_pi) ? static_cast<float>(a_tx) : half_pi;
      }
      const Vec3f dir_tx = Vec3f(to_tx / (dist_tx > 1e-12 ? dist_tx : 1e-12));
      if (in_field_of_view_margin(g.tx_boresight, g.tx_az, g.tx_el, g.tx_bw_az, g.tx_bw_el, dir_tx,
                                  fov_factor, margin_tx)) {
        keep = true;
      }
    }
    mask[idx] = keep ? 1 : 0;
  }
};

struct BpKernel {
  const BpGroup* groups;
  const BpRecord* records;
  const float* samples;      ///< interleaved complex
  const Vec3d* points;
  const float* sinc_table;   ///< [(kSincPhases + 1) * kSincTaps]
  float* image;              ///< interleaved complex, accumulated into
  float* weight_sum;         ///< may be null
  std::int64_t n_groups;
  BpOptions opt;
  const unsigned char* mask = nullptr;  ///< culling mask [n_groups * n_blocks], or null
  TrajectoryAccess traj;
  std::int64_t blocks_c = 0, n_blocks = 0;

  /// Interpolate record samples `s` (n complex values) at position n + frac.
  SONAR_HD bool interpolate(const float* s, std::int64_t n_samples, std::int64_t n, float frac,
                            float& re, float& im) const {
    if (!(frac >= 0.0F && frac <= 1.0F)) return false;
    switch (opt.interp) {
      case Interp::Nearest: {
        const std::int64_t i = frac >= 0.5F ? n + 1 : n;
        if (i < 0 || i >= n_samples) return false;
        re = s[2 * i];
        im = s[2 * i + 1];
        return true;
      }
      case Interp::Linear: {
        if (n < 0 || n + 1 >= n_samples) return false;
        const float a = 1.0F - frac;
        re = a * s[2 * n] + frac * s[2 * n + 2];
        im = a * s[2 * n + 1] + frac * s[2 * n + 3];
        return true;
      }
      case Interp::Sinc:
      default: {
        const std::int64_t first = n - (kSincTaps / 2 - 1);
        if (first < 0 || first + kSincTaps > n_samples) return false;
        // Blend the two nearest tabulated phases.
        const float pos = frac * static_cast<float>(kSincPhases);
        int p = static_cast<int>(pos);
        if (p < 0) p = 0;
        if (p >= kSincPhases) p = kSincPhases - 1;
        const float b = pos - static_cast<float>(p);
        const float* h0 = sinc_table + p * kSincTaps;
        const float* h1 = h0 + kSincTaps;
        float ar = 0.0F, ai = 0.0F;
        for (int k = 0; k < kSincTaps; ++k) {
          const float h = h0[k] + b * (h1[k] - h0[k]);
          ar += h * s[2 * (first + k)];
          ai += h * s[2 * (first + k) + 1];
        }
        re = ar;
        im = ai;
        return true;
      }
    }
  }

  /// Contribution of one group to point x. Returns the weight that contributed.
  SONAR_HD float group_sum(const BpGroup& g, std::int64_t ig, const Vec3d& x, float& acc_re,
                           float& acc_im) const {
    const float two_pi = 6.2831853F;
    if (opt.fov_factor > 0.0F && g.n_records > 0) {
      // Cheap float32 pre-test before the float64 delay solve: most GPUs run float64 at
      // a small fraction of their float32 rate, and most (point, ping) pairs of a
      // stripmap image are out of beam. The test uses the transmit-time geometry and is
      // widened by everything that can change before the echo arrives (array extent,
      // platform motion, attitude change), so it only rejects pairs the exact per-element
      // test below would reject too.
      const Vec3d w0 = x - (g.rx_pos + g.rot0 * g.ref_lever);
      const Vec3f wb = Vec3f(g.rot0.transposed() * w0);
      const float dist = norm(wb);
      const float flight = 2.0F * dist / static_cast<float>(g.sound_speed);
      const float reach = g.aperture + g.speed * flight + g.traj_allowance;  // + trajectory residual allowance
      if (dist > reach) {
        const float ratio = reach / dist;
        const float margin = std::asin(ratio < 1.0F ? ratio : 1.0F) + g.turn_rate * flight + kFovRoundingMargin +
                             (opt.profile ? opt.profile_table.angle_margin : 0.0F);
        const BpRecord& e0 = records[g.first_record];  // elements of a ping share their pattern
        if (!in_field_of_view_margin(e0.boresight, e0.az, e0.el, e0.bw_az, e0.bw_el, wb / dist,
                                     opt.fov_factor, margin)) {
          return 0.0F;
        }
      }
    }
    const RefDelay ref = reference_delay(g, x, opt.stop_and_hop, ig, traj, opt.profile ? &opt.profile_table : nullptr);
    if (!std::isfinite(ref.tau)) return 0.0F;

    float tx_gain = 1.0F;
    if (opt.fov_factor > 0.0F || opt.directivity_weight) {
      const Vec3f tx_dir = ref.tx_dir;
      if (opt.fov_factor > 0.0F &&
          !in_field_of_view(g.tx_boresight, g.tx_az, g.tx_el, g.tx_bw_az, g.tx_bw_el, tx_dir,
                            opt.fov_factor)) {
        return 0.0F;
      }
      if (opt.directivity_weight) {
        const ElementAxes<float> axes{g.tx_boresight, g.tx_az, g.tx_el};
        tx_gain = directivity(axes, g.tx_bw_az, g.tx_bw_el, tx_dir);
      }
    }
    if (opt.ambiguity_du > 0.0F) {
      // Along-track ambiguity weight (sonar-v6rn): taper this ping's look at the point by how much of the receive
      // array's grating lobe the two-way pattern lets in at that look angle. Off (ambiguity_du = 0): unchanged.
      tx_gain *= ambiguity_weight(dot(ref.tx_dir, g.tx_az), g.tx_bw_az, records[g.first_record].bw_az,
                                  opt.ambiguity_du, opt.ambiguity_level);
    }

    const float fs = static_cast<float>(g.sample_rate);
    const float fc = static_cast<float>(g.carrier);
    float wsum = 0.0F;
    for (std::int64_t ir = 0; ir < g.n_records; ++ir) {
      const BpRecord& e = records[g.first_record + ir];
      Vec3f to_point;
      float r_elem;
      const float dtau = element_delay(g, e, ref, to_point, r_elem);
      float wgt = e.weight * tx_gain;
      if (opt.fov_factor > 0.0F || opt.directivity_weight) {
        const Vec3f dir = r_elem > 1e-12F ? to_point / r_elem : e.boresight;
        if (opt.fov_factor > 0.0F && r_elem > 1e-12F &&
            !in_field_of_view(e.boresight, e.az, e.el, e.bw_az, e.bw_el, dir, opt.fov_factor)) {
          continue;
        }
        if (opt.directivity_weight && r_elem > 1e-12F) {
          const ElementAxes<float> axes{e.boresight, e.az, e.el};
          wgt *= directivity(axes, e.bw_az, e.bw_el, dir);
        }
      }
      if (opt.spreading == 1) {
        wgt *= std::sqrt(static_cast<float>(ref.r_tx) * r_elem);
      } else if (opt.spreading == 2) {
        wgt *= static_cast<float>(ref.r_tx) * r_elem;
      }

      std::int64_t n;
      float frac, cyc = 0.0F;
      if (opt.refraction) {
        // Each leg is its own Snell path, so the differential shortcut does not apply:
        // the full delay of this element is computed in double. Near-field volumes are
        // small, so the extra cost is acceptable.
        Mat3d rot;
        const Vec3d ref_pos = reference_position(g, opt.stop_and_hop ? 0.0 : ref.tau, rot,
                                                 trajectory_residual(g, ig, traj, ref.tau));
        const Vec3d elem = ref_pos + rot * Vec3d(e.d);
        const double tau_e =
            refracted_time(g.tx_pos, x, g.sound_speed, opt.sediment_speed, opt.interface_z) +
            refracted_time(elem, x, g.sound_speed, opt.sediment_speed, opt.interface_z);
        const double sp = (tau_e - g.start_time) * g.sample_rate;
        if (!std::isfinite(sp) || sp < -1e15 || sp > 1e15) continue;
        const double sp_floor = std::floor(sp);
        n = static_cast<std::int64_t>(sp_floor);
        frac = static_cast<float>(sp - sp_floor);
        const double c2 = g.carrier * tau_e;
        cyc = static_cast<float>(c2 - std::floor(c2));
      } else {
        const float pos = ref.frac0 + dtau * fs;
        if (!std::isfinite(pos)) continue;
        const float pos_floor = std::floor(pos);
        n = ref.n0 + static_cast<std::int64_t>(pos_floor);
        frac = pos - pos_floor;
        if (fc != 0.0F) cyc = ref.phase0 + fc * dtau;
      }
      float re, im;
      const float* s = samples + 2 * (g.sample_offset + ir * g.n_samples);
      if (!interpolate(s, g.n_samples, n, frac, re, im)) continue;

      if (fc != 0.0F) {
        cyc -= std::floor(cyc);
        const float cs = std::cos(two_pi * cyc), sn = std::sin(two_pi * cyc);
        const float rr = re * cs - im * sn;
        im = re * sn + im * cs;
        re = rr;
      }
      acc_re += wgt * re;
      acc_im += wgt * im;
      wsum += wgt;
    }
    return wsum;
  }

  SONAR_HD static double r_tx_safe(double r) { return r > 1e-12 ? r : 1e-12; }

  SONAR_HD void operator()(std::int64_t ip) const {
    const Vec3d x = points[ip];
    float acc_re = 0.0F, acc_im = 0.0F, wsum = 0.0F;
    std::int64_t ib = 0;
    if (mask != nullptr) {
      ib = (ip / opt.grid_cols / opt.cull_block) * blocks_c + (ip % opt.grid_cols) / opt.cull_block;
    }
    for (std::int64_t ig = 0; ig < n_groups; ++ig) {
      if (mask != nullptr && mask[ig * n_blocks + ib] == 0) continue;
      wsum += group_sum(groups[ig], ig, x, acc_re, acc_im);
    }
    image[2 * ip] += acc_re;
    image[2 * ip + 1] += acc_im;
    if (weight_sum != nullptr) weight_sum[ip] += wsum;
  }
};

/// The kernel above on the device, launched from backproject_cuda.cu: the one translation unit that instantiates it for
/// CUDA. A kernel template instantiated in two .cu files (non-relocatable device code) registers one host stub twice
/// with two device bodies, and which body runs then depends on the program's link and load order; with different
/// compile options per file (backproject_cuda.cu is not built with --fmad=false) two programs gave different numbers
/// (the batched Doppler bank, docs/tasks/DOPPLER.md D8). Other device code launches BpKernel through this only.
void launch_on_device(const BpKernel& kernel, std::int64_t n_points);

}  // namespace sonar::recon
