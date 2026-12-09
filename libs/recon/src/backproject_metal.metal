// Metal 3 time-domain backprojection kernels (FLS, SAS, and flank imaging):
//   - cull_points_kernel: coarse block-corner FOV cone + motion/aperture margin culling
//   - backproject_points_kernel: 48-bit ds_float 3-iteration reference_delay + trajectory
//     residual interpolation + FP32 inner element loop (Nearest/Linear/Sinc interpolation,
//     carrier rotation, separable sinc directivity, spreading, Snell refraction, multi-ping sum)
//   - the sound-speed profile correction (sonar-cto5): ds_reference_delay_profile_core from ds_float.hpp, the same
//     source tests/cpp/test_metal.cpp and core.debug_delays(arithmetic="metal") run on the host
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"

using namespace metal;
using namespace sonar;

struct MetalBpGroup {
  DsBpGroup ds;
  float aperture;
  float speed;
  float turn_rate;
  float traj_allowance;
  long first_record;
  long n_records;
  long sample_offset;
  long n_samples;
  float tx_bx, tx_by, tx_bz;
  float tx_ax, tx_ay, tx_az;
  float tx_ex, tx_ey, tx_ez;
  float tx_bw_az;
  float tx_bw_el;
  float pad0;
};

struct MetalBpRecord {
  float dx, dy, dz;
  float bx, by, bz;
  float ax, ay, az;
  float ex, ey, ez;
  float bw_az;
  float bw_el;
  float weight;
  float pad0;
};

struct MetalCullParams {
  long n_groups;
  long rows;
  long cols;
  long block;
  long blocks_r;
  long blocks_c;
  float fov_factor;
  float aperture_radius;
  float extra_margin;  // rad added to every angular margin: the profile's largest bend (0 without one)
  float pad0;
};

struct MetalBpKernelParams {
  long n_points;
  long n_groups;
  long grid_cols;
  long blocks_c;
  long n_blocks;
  int cull_block;
  int interp;
  int stop_and_hop;
  int directivity_weight;
  int spreading;
  int position_lookup;
  int refraction;
  int has_mask;
  int has_weight_sum;
  int incoherent;
  int pad0;
  float fov_factor;
  float pad1;
  ds_float interface_z;
  ds_float sediment_speed;
  int profile;         // 1: the sound-speed profile correction (buffers 10-12)
  float angle_margin;  // rad: DsProfileHeader::angle_margin, widens the beam pre-test
  float ambiguity_du;     // sonar-v6rn: the along-track ambiguity weight (0: off)
  float ambiguity_level;
};

inline float bp_sinc_pi(float x) {
  const float a = 3.14159265358979f * x;
  if (fabs(a) < 1.0e-4f) return 1.0f - a * a * (1.0f / 6.0f);
  return sin(a) / a;
}

inline float bp_directivity(float bx, float by, float bz,
                            float ax, float ay, float az,
                            float ex, float ey, float ez,
                            float bw_az, float bw_el,
                            float dx, float dy, float dz) {
  const bool omni_az = !(bw_az == bw_az);
  const bool omni_el = !(bw_el == bw_el);
  if (omni_az && omni_el) return 1.0f;
  if (dx * bx + dy * by + dz * bz <= 0.0f) return 0.0f;
  float d = 1.0f;
  if (!omni_az) d *= bp_sinc_pi(0.886f * (dx * ax + dy * ay + dz * az) / bw_az);
  if (!omni_el) d *= bp_sinc_pi(0.886f * (dx * ex + dy * ey + dz * ez) / bw_el);
  return d;
}

// Mirror of sonar::recon::two_way_azimuth / ambiguity_weight (backproject_kernel.hpp, sonar-v6rn).
inline float bp_two_way_azimuth(float u, float bw_tx, float bw_rx) {
  float d = 1.0f;
  if (bw_tx == bw_tx) d *= bp_sinc_pi(0.886f * u / bw_tx);
  if (bw_rx == bw_rx) d *= bp_sinc_pi(0.886f * u / bw_rx);
  return d;
}

inline float bp_ambiguity_weight(float u, float bw_tx, float bw_rx, float du, float rho) {
  const float s = bp_two_way_azimuth(u, bw_tx, bw_rx);
  const float a1 = bp_two_way_azimuth(u + du, bw_tx, bw_rx);
  const float a2 = bp_two_way_azimuth(u - du, bw_tx, bw_rx);
  const float num = s * s * rho * rho;
  const float den = num + a1 * a1 + a2 * a2;
  return den > 0.0f ? num / den : 0.0f;
}

inline bool bp_in_fov(float bx, float by, float bz,
                      float ax, float ay, float az,
                      float ex, float ey, float ez,
                      float bw_az, float bw_el,
                      float dx, float dy, float dz,
                      float factor) {
  const bool omni_az = !(bw_az == bw_az);
  const bool omni_el = !(bw_el == bw_el);
  if (omni_az && omni_el) return true;
  if (dx * bx + dy * by + dz * bz <= 0.0f) return false;
  const float half_pi = 1.5707963f;
  if (!omni_az) {
    const float lim = 0.5f * factor * bw_az;
    if (lim < half_pi && fabs(dx * ax + dy * ay + dz * az) > sin(lim)) return false;
  }
  if (!omni_el) {
    const float lim = 0.5f * factor * bw_el;
    if (lim < half_pi && fabs(dx * ex + dy * ey + dz * ez) > sin(lim)) return false;
  }
  return true;
}

inline bool bp_in_fov_margin(float bx, float by, float bz,
                             float ax, float ay, float az,
                             float ex, float ey, float ez,
                             float bw_az, float bw_el,
                             float dx, float dy, float dz,
                             float factor, float margin) {
  const bool omni_az = !(bw_az == bw_az);
  const bool omni_el = !(bw_el == bw_el);
  if (omni_az && omni_el) return true;
  const float half_pi = 1.5707963f;
  if (margin >= half_pi) return true;
  if (dx * bx + dy * by + dz * bz <= -sin(margin)) return false;
  if (!omni_az) {
    const float lim = 0.5f * factor * bw_az + margin;
    if (lim < half_pi && fabs(dx * ax + dy * ay + dz * az) > sin(lim)) return false;
  }
  if (!omni_el) {
    const float lim = 0.5f * factor * bw_el + margin;
    if (lim < half_pi && fabs(dx * ex + dy * ey + dz * ez) > sin(lim)) return false;
  }
  return true;
}

inline bool bp_interpolate(device const float* s, long n_samples, long n, float frac,
                           int interp_mode, device const float* sinc_table,
                           thread float& re, thread float& im) {
  if (!(frac >= 0.0f && frac <= 1.0f)) return false;
  if (interp_mode == 0) {
    const long i = frac >= 0.5f ? n + 1 : n;
    if (i < 0 || i >= n_samples) return false;
    re = s[2 * i];
    im = s[2 * i + 1];
    return true;
  }
  if (interp_mode == 1) {
    if (n < 0 || n + 1 >= n_samples) return false;
    const float a = 1.0f - frac;
    re = a * s[2 * n] + frac * s[2 * n + 2];
    im = a * s[2 * n + 1] + frac * s[2 * n + 3];
    return true;
  }
  const int kSincTaps = 8;
  const int kSincPhases = 128;
  const long first = n - (kSincTaps / 2 - 1);
  if (first < 0 || first + kSincTaps > n_samples) return false;
  const float pos = frac * float(kSincPhases);
  int p = clamp(int(pos), 0, kSincPhases - 1);
  const float b = pos - float(p);
  device const float* h0 = sinc_table + p * kSincTaps;
  device const float* h1 = h0 + kSincTaps;
  float ar = 0.0f, ai = 0.0f;
  for (int k = 0; k < kSincTaps; ++k) {
    const float h = h0[k] + b * (h1[k] - h0[k]);
    ar += h * s[2 * (first + k)];
    ai += h * s[2 * (first + k) + 1];
  }
  re = ar;
  im = ai;
  return true;
}

kernel void cull_points_kernel(constant MetalCullParams& p [[buffer(0)]],
                               device const MetalBpGroup* groups [[buffer(1)]],
                               device const MetalBpRecord* records [[buffer(2)]],
                               device const ds_vec3* points [[buffer(3)]],
                               device uchar* mask [[buffer(4)]],
                               uint gid [[thread_position_in_grid]]) {
  const long n_blocks = p.blocks_r * p.blocks_c;
  const long total = p.n_groups * n_blocks;
  const long idx = long(gid);
  if (idx >= total) return;

  const long ig = idx / n_blocks;
  const long ib = idx % n_blocks;
  const long br = ib / p.blocks_c;
  const long bc = ib % p.blocks_c;
  const long r0 = br * p.block;
  const long c0 = bc * p.block;
  const long r1 = min(r0 + p.block - 1, p.rows - 1);
  const long c1 = min(c0 + p.block - 1, p.cols - 1);

  const ds_vec3 corner[4] = {
      points[r0 * p.cols + c0],
      points[r0 * p.cols + c1],
      points[r1 * p.cols + c0],
      points[r1 * p.cols + c1],
  };
  const ds_float quarter = {0.25f, 0.0f};
  const ds_vec3 centre = ds_vec3_scale(
      ds_vec3_add(ds_vec3_add(corner[0], corner[1]), ds_vec3_add(corner[2], corner[3])), quarter);

  float radius = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const float d = ds_to_float(ds_norm(ds_vec3_sub(corner[k], centre)));
    if (d > radius) radius = d;
  }

  MetalBpGroup g = groups[ig];
  ds_mat3 rot;
  const ds_vec3 rx = ds_reference_position_core(
      g.ds, ds_float{0.0f, 0.0f}, rot, ds_vec3_from_f3(0.0f, 0.0f, 0.0f));
  device const MetalBpRecord& e = records[g.first_record];
  const float half_pi = 1.5707963f;
  const float kFovMargin = 1.0e-3f;
  const float c_sound = ds_to_float(g.ds.sound_speed);

  bool keep = false;
  for (int k = 0; k < 4 && !keep; ++k) {
    const ds_vec3 to_rx = ds_vec3_sub(corner[k], rx);
    const float dist_rx = ds_to_float(ds_norm(to_rx));
    const float reach = radius + p.aperture_radius + g.traj_allowance;
    float margin_rx = half_pi;
    if (dist_rx > reach) {
      const float flight = 2.0f * (dist_rx + radius) / c_sound;
      const float drift = g.speed * flight;
      const float turn = g.turn_rate * flight;
      const float arg = min((reach + drift) / dist_rx, 1.0f);
      const float a = asin(arg) + turn + kFovMargin + p.extra_margin;
      margin_rx = min(a, half_pi);
    }
    const float inv_rx = 1.0f / max(dist_rx, 1.0e-12f);
    const ds_vec3 body_rx = ds_mat3_transpose_mul_vec(rot, to_rx);
    const float drx = ds_to_float(body_rx.x) * inv_rx;
    const float dry = ds_to_float(body_rx.y) * inv_rx;
    const float drz = ds_to_float(body_rx.z) * inv_rx;
    if (!bp_in_fov_margin(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                          e.bw_az, e.bw_el, drx, dry, drz, p.fov_factor, margin_rx)) {
      continue;
    }
    if (g.ds.tx_plane_wave != 0) {
      keep = true;
      break;
    }
    const ds_vec3 to_tx = ds_vec3_sub(corner[k], g.ds.tx_pos);
    const float dist_tx = ds_to_float(ds_norm(to_tx));
    float margin_tx = half_pi;
    if (dist_tx > radius) {
      margin_tx = min(asin(min(radius / dist_tx, 1.0f)) + kFovMargin + p.extra_margin, half_pi);
    }
    const float inv_tx = 1.0f / max(dist_tx, 1.0e-12f);
    const float dtx = ds_to_float(to_tx.x) * inv_tx;
    const float dty = ds_to_float(to_tx.y) * inv_tx;
    const float dtz = ds_to_float(to_tx.z) * inv_tx;
    if (bp_in_fov_margin(g.tx_bx, g.tx_by, g.tx_bz, g.tx_ax, g.tx_ay, g.tx_az,
                         g.tx_ex, g.tx_ey, g.tx_ez, g.tx_bw_az, g.tx_bw_el,
                         dtx, dty, dtz, p.fov_factor, margin_tx)) {
      keep = true;
    }
  }
  mask[idx] = keep ? uchar(1) : uchar(0);
}

kernel void backproject_points_kernel(constant MetalBpKernelParams& p [[buffer(0)]],
                                      device const MetalBpGroup* groups [[buffer(1)]],
                                      device const MetalBpRecord* records [[buffer(2)]],
                                      device const float* samples [[buffer(3)]],
                                      device const ds_vec3* points [[buffer(4)]],
                                      device const float* sinc_table [[buffer(5)]],
                                      device const DsTrajEntry* traj_table [[buffer(6)]],
                                      device const uchar* mask [[buffer(7)]],
                                      device float* image [[buffer(8)]],
                                      device float* weight_sum [[buffer(9)]],
                                      constant DsProfileHeader& prof [[buffer(10)]],
                                      device const float* prof_excess [[buffer(11)]],
                                      device const float* prof_dsin [[buffer(12)]],
                                      uint gid [[thread_position_in_grid]]) {
  const long ip = long(gid);
  if (ip >= p.n_points) return;

  const ds_vec3 x = points[ip];
  float acc_re = 0.0f, acc_im = 0.0f, wsum = 0.0f;
  long ib = 0;
  if (p.has_mask != 0 && p.cull_block > 0) {
    const long cb = long(p.cull_block);
    ib = ((ip / p.grid_cols) / cb) * p.blocks_c + ((ip % p.grid_cols) / cb);
  }

  const float two_pi = 6.2831853f;
  const float kFovMargin = 1.0e-3f;

  for (long ig = 0; ig < p.n_groups; ++ig) {
    if (p.has_mask != 0 && mask[ig * p.n_blocks + ib] == 0) continue;
    MetalBpGroup g = groups[ig];
    if (g.n_records <= 0) continue;

    const float c_sound = ds_to_float(g.ds.sound_speed);
    if (p.fov_factor > 0.0f) {
      const ds_vec3 ref0 = ds_vec3_add(g.ds.rx_pos, ds_mat3_mul_vec(g.ds.rot0, g.ds.ref_lever));
      const ds_vec3 wb_ds = ds_mat3_transpose_mul_vec(g.ds.rot0, ds_vec3_sub(x, ref0));
      const float wbx = ds_to_float(wb_ds.x);
      const float wby = ds_to_float(wb_ds.y);
      const float wbz = ds_to_float(wb_ds.z);
      const float dist = sqrt(wbx * wbx + wby * wby + wbz * wbz);
      const float flight = 2.0f * dist / c_sound;
      const float reach = g.aperture + g.speed * flight + g.traj_allowance;
      if (dist > reach) {
        const float ratio = min(reach / dist, 1.0f);
        const float margin = asin(ratio) + g.turn_rate * flight + kFovMargin +
                             (p.profile != 0 ? p.angle_margin : 0.0f);
        device const MetalBpRecord& e0 = records[g.first_record];
        const float inv_d = 1.0f / dist;
        if (!bp_in_fov_margin(e0.bx, e0.by, e0.bz, e0.ax, e0.ay, e0.az, e0.ex, e0.ey, e0.ez,
                              e0.bw_az, e0.bw_el, wbx * inv_d, wby * inv_d, wbz * inv_d,
                              p.fov_factor, margin)) {
          continue;
        }
      }
    }

    const DsRefDelay ref =
        p.profile != 0
            ? ds_reference_delay_profile_core(g.ds, prof, prof_excess, prof_dsin, x, p.stop_and_hop != 0, traj_table,
                                              p.position_lookup)
            : ds_reference_delay_core(g.ds, x, p.stop_and_hop != 0, traj_table, p.position_lookup);
    if (!ds_isfinite(ref.tau)) continue;
    const float c_elem = p.profile != 0 ? ref.c_rx : c_sound;  // the speed at the array along the curved path

    float tx_gain = 1.0f;
    if (p.fov_factor > 0.0f || p.directivity_weight != 0) {
      float tdx = 0.0f, tdy = 0.0f, tdz = 0.0f;
      if (p.profile != 0) {
        tdx = ref.tdx;  // the curved launch (a plane-wave transmit is refused with a profile)
        tdy = ref.tdy;
        tdz = ref.tdz;
      } else if (g.ds.tx_plane_wave != 0) {
        tdx = ds_to_float(g.ds.tx_dir.x);
        tdy = ds_to_float(g.ds.tx_dir.y);
        tdz = ds_to_float(g.ds.tx_dir.z);
      } else {
        const float inv_rtx = 1.0f / max(ds_to_float(ref.r_tx), 1.0e-12f);
        const ds_vec3 from_tx = ds_vec3_sub(x, g.ds.tx_pos);
        tdx = ds_to_float(from_tx.x) * inv_rtx;
        tdy = ds_to_float(from_tx.y) * inv_rtx;
        tdz = ds_to_float(from_tx.z) * inv_rtx;
      }
      if (p.fov_factor > 0.0f &&
          !bp_in_fov(g.tx_bx, g.tx_by, g.tx_bz, g.tx_ax, g.tx_ay, g.tx_az,
                     g.tx_ex, g.tx_ey, g.tx_ez, g.tx_bw_az, g.tx_bw_el,
                     tdx, tdy, tdz, p.fov_factor)) {
        continue;
      }
      if (p.directivity_weight != 0) {
        tx_gain = bp_directivity(g.tx_bx, g.tx_by, g.tx_bz, g.tx_ax, g.tx_ay, g.tx_az,
                                 g.tx_ex, g.tx_ey, g.tx_ez, g.tx_bw_az, g.tx_bw_el,
                                 tdx, tdy, tdz);
      }
    }
    if (p.ambiguity_du > 0.0f) {
      float adx = 0.0f, ady = 0.0f, adz = 0.0f;
      if (p.profile != 0) {
        adx = ref.tdx;
        ady = ref.tdy;
        adz = ref.tdz;
      } else if (g.ds.tx_plane_wave != 0) {
        adx = ds_to_float(g.ds.tx_dir.x);
        ady = ds_to_float(g.ds.tx_dir.y);
        adz = ds_to_float(g.ds.tx_dir.z);
      } else {
        const float inv_rtx = 1.0f / max(ds_to_float(ref.r_tx), 1.0e-12f);
        const ds_vec3 from_tx = ds_vec3_sub(x, g.ds.tx_pos);
        adx = ds_to_float(from_tx.x) * inv_rtx;
        ady = ds_to_float(from_tx.y) * inv_rtx;
        adz = ds_to_float(from_tx.z) * inv_rtx;
      }
      tx_gain *= bp_ambiguity_weight(adx * g.tx_ax + ady * g.tx_ay + adz * g.tx_az, g.tx_bw_az,
                                     records[g.first_record].bw_az, p.ambiguity_du, p.ambiguity_level);
    }

    const float fs = ds_to_float(g.ds.sample_rate);
    const float fc = ds_to_float(g.ds.carrier);
    const float r_tx_f = ds_to_float(ref.r_tx);
    float grp_re = 0.0f, grp_im = 0.0f;

    ds_mat3 ref_rot;
    ds_vec3 ref_world = ds_vec3_from_f3(0.0f, 0.0f, 0.0f);
    ds_float tau_tx_refr = {0.0f, 0.0f};
    if (p.refraction != 0) {
      const ds_float t_eval = p.stop_and_hop != 0 ? ds_float{0.0f, 0.0f} : ref.tau;
      const ds_vec3 res = ds_trajectory_residual_core(g.ds, traj_table, p.position_lookup, ref.tau);
      ref_world = ds_reference_position_core(g.ds, t_eval, ref_rot, res);
      tau_tx_refr = ds_refracted_time_core(
          g.ds.tx_pos, x, g.ds.sound_speed, p.sediment_speed, p.interface_z);
    }

    for (long ir = 0; ir < g.n_records; ++ir) {
      device const MetalBpRecord& e = records[g.first_record + ir];
      float tpx = 0.0f, tpy = 0.0f, tpz = 0.0f, r_elem = 0.0f;
      const float dtau = ds_element_delay_f(ref, e.dx, e.dy, e.dz, c_elem, tpx, tpy, tpz, r_elem);

      float wgt = e.weight * tx_gain;
      if (p.fov_factor > 0.0f || p.directivity_weight != 0) {
        const float inv_re = r_elem > 1.0e-12f ? (1.0f / r_elem) : 0.0f;
        const float dx = r_elem > 1.0e-12f ? tpx * inv_re : e.bx;
        const float dy = r_elem > 1.0e-12f ? tpy * inv_re : e.by;
        const float dz = r_elem > 1.0e-12f ? tpz * inv_re : e.bz;
        if (p.fov_factor > 0.0f && r_elem > 1.0e-12f &&
            !bp_in_fov(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                       e.bw_az, e.bw_el, dx, dy, dz, p.fov_factor)) {
          continue;
        }
        if (p.directivity_weight != 0 && r_elem > 1.0e-12f) {
          wgt *= bp_directivity(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                                e.bw_az, e.bw_el, dx, dy, dz);
        }
      }
      if (p.spreading == 1) {
        wgt *= sqrt(max(r_tx_f * r_elem, 0.0f));
      } else if (p.spreading == 2) {
        wgt *= r_tx_f * r_elem;
      }

      long n = 0;
      float frac = 0.0f;
      float cyc = 0.0f;
      if (p.refraction != 0) {
        const ds_vec3 elem_world = ds_vec3_add(
            ref_world, ds_mat3_mul_vec(ref_rot, ds_vec3_from_f3(e.dx, e.dy, e.dz)));
        const ds_float tau_e = ds_add(
            tau_tx_refr,
            ds_refracted_time_core(elem_world, x, g.ds.sound_speed, p.sediment_speed, p.interface_z));
        const ds_float sp = ds_mul(ds_sub(tau_e, g.ds.start_time), g.ds.sample_rate);
        if (!ds_isfinite(sp) || fabs(sp.hi) > 1.0e15f) continue;
        n = ds_floor_int64(sp, frac);
        if (fc != 0.0f) cyc = ds_frac_cycles_f(g.ds.carrier, tau_e);
      } else if (!ds_element_split(ref, dtau, fs, fc, n, frac, cyc)) {
        continue;
      }

      float re = 0.0f, im = 0.0f;
      device const float* s = samples + 2 * (g.sample_offset + ir * g.n_samples);
      if (!bp_interpolate(s, g.n_samples, n, frac, p.interp, sinc_table, re, im)) continue;

      if (fc != 0.0f) {
        cyc -= floor(cyc);
        const float cs = cos(two_pi * cyc), sn = sin(two_pi * cyc);
        const float rr = re * cs - im * sn;
        im = re * sn + im * cs;
        re = rr;
      }
      grp_re += wgt * re;
      grp_im += wgt * im;
      wsum += wgt;
    }

    if (p.incoherent != 0) {
      acc_re += sqrt(grp_re * grp_re + grp_im * grp_im);
    } else {
      acc_re += grp_re;
      acc_im += grp_im;
    }
  }

  image[2 * ip] += acc_re;
  image[2 * ip + 1] += acc_im;
  if (p.has_weight_sum != 0) weight_sum[ip] += wsum;
}
