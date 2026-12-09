// Metal 3 echo synthesis pipeline (ASASIN Eq. 1 generalised to bistatic, moving, multipath geometry):
// two-stage zero-atomic sample-tiled synthesis supporting CW (0), LFM (1), Gaussian (2),
// Arbitrary sampled (3), and D-283 HFM (4) waveforms with 48-bit ds_float travel-time and phase
// evaluation and deterministic threadgroup tile accumulation.
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"

using namespace metal;
using namespace sonar;

struct MetalSynthElement {
  ds_vec3 position;
  ds_vec3 velocity;
  float bx, by, bz;
  float ax, ay, az;
  float ex, ey, ez;
  float beamwidth_az;
  float beamwidth_el;
  ds_float clock_offset;
  ds_float clock_drift;
  ds_vec3 lever_arm;
};

struct MetalSynthPath {
  ds_vec3 q;
  ds_vec3 q_velocity;
  ds_vec3 p;
  ds_vec3 p_velocity;
  ds_vec3 q_accel;
  ds_vec3 p_accel;
  float amp_re;
  float amp_im;
};

struct MetalSynthParams {
  int waveform_type;
  int complex_baseband;
  int spreading;
  int arrival_passes_out;
  int arrival_passes_back;
  int n_bands;
  long n_samples;
  long n_fine;
  long n_channels;
  long n_paths;
  ds_float f_start;
  ds_float f_stop;
  ds_float duration;
  float window_alpha;
  float amplitude;
  ds_float sound_speed;
  ds_float sample_rate;
  ds_float start_time;
  ds_float center_frequency;
  ds_vec3 platform_acceleration;
  float absorption_f_min;
  float absorption_f_max;
  float absorption_db_per_m[16];
  MetalSynthElement tx;
  ds_float env_rate;
  ds_float env_offset;
  ds_float env_carrier;
  float knot_frequency[33];
  int hfm_reseed_interval;  // sonar-td8u: HFM phase re-seed interval (samples)
  // A steered transmit line (core/directivity.hpp line_directivity): its unit axis (world) and b.a; NaN x: none.
  float tx_line_x, tx_line_y, tx_line_z, tx_line_offset;
  int n_trajectory;
  ds_float ping_time;
};

struct MetalSynthBatchParams {
  long chan_offset;
  long batch_chans;
  long path_offset;
  long batch_paths;
  long n_tiles;
  long n_seg;     // sonar-7n1z: path-order segments of a channel's active list (1: none)
  long seg_len;   // active pairs a segment
  long pad0;
};

struct MetalPreparedPair {
  ds_float t0;
  ds_float tm;
  ds_float t1;
  ds_float ua;
  ds_float ub;
  ds_float start;
  ds_float inv_fs;
  float a_re;
  float a_im;
  long n_first;
  long n_last;
  int aux;
  int pad0;
  float knot[33];
  int pad1;
};

inline float synth_sinc_pi(float x) {
  const float a = 3.14159265358979f * x;
  if (fabs(a) < 1.0e-4f) return 1.0f - a * a * (1.0f / 6.0f);
  return sin(a) / a;
}

inline float synth_directivity(float bx, float by, float bz,
                               float ax, float ay, float az,
                               float ex, float ey, float ez,
                               float bw_az, float bw_el,
                               float dx, float dy, float dz,
                               float freq_ratio) {
  const bool omni_az = !(bw_az == bw_az);
  const bool omni_el = !(bw_el == bw_el);
  if (omni_az && omni_el) return 1.0f;
  if (dx * bx + dy * by + dz * bz <= 0.0f) return 0.0f;
  float d = 1.0f;
  if (!omni_az) d *= synth_sinc_pi(0.886f * freq_ratio * (dx * ax + dy * ay + dz * az) / bw_az);
  if (!omni_el) d *= synth_sinc_pi(0.886f * freq_ratio * (dx * ex + dy * ey + dz * ez) / bw_el);
  return d;
}

inline float synth_tx_directivity(constant MetalSynthParams& p, float dx, float dy, float dz, float freq_ratio) {
  if (!(p.tx_line_x == p.tx_line_x)) {
    return synth_directivity(p.tx.bx, p.tx.by, p.tx.bz, p.tx.ax, p.tx.ay, p.tx.az, p.tx.ex, p.tx.ey, p.tx.ez,
                             p.tx.beamwidth_az, p.tx.beamwidth_el, dx, dy, dz, freq_ratio);
  }
  const bool omni_az = !(p.tx.beamwidth_az == p.tx.beamwidth_az);
  const bool omni_el = !(p.tx.beamwidth_el == p.tx.beamwidth_el);
  if (omni_az && omni_el) return 1.0f;
  if (dx * p.tx.bx + dy * p.tx.by + dz * p.tx.bz <= 0.0f) return 0.0f;
  float d = 1.0f;
  if (!omni_az) d *= synth_sinc_pi(0.886f * freq_ratio * (dx * p.tx.ax + dy * p.tx.ay + dz * p.tx.az) / p.tx.beamwidth_az);
  if (!omni_el) {
    const float along = dx * p.tx_line_x + dy * p.tx_line_y + dz * p.tx_line_z - p.tx_line_offset;
    d *= synth_sinc_pi(0.886f * freq_ratio * along / p.tx.beamwidth_el);
  }
  return d;
}

inline float synth_absorption_db_per_m(constant MetalSynthParams& p, float f) {
  const float span = p.absorption_f_max - p.absorption_f_min;
  if (!(span > 0.0f)) return p.absorption_db_per_m[0];
  float x = (f - p.absorption_f_min) / span * 15.0f;
  x = clamp(x, 0.0f, 15.0f);
  int i = int(x);
  if (i > 14) i = 14;
  const float w = x - float(i);
  return (1.0f - w) * p.absorption_db_per_m[i] + w * p.absorption_db_per_m[i + 1];
}

inline float synth_tukey(float x, float alpha) {
  if (x < 0.0f || x > 1.0f) return 0.0f;
  if (alpha <= 0.0f) return 1.0f;
  const float pi = 3.14159265358979f;
  const float edge = 0.5f * alpha;
  if (x < edge) return 0.5f * (1.0f - cos(pi * x / edge));
  if (x > 1.0f - edge) return 0.5f * (1.0f - cos(pi * (1.0f - x) / edge));
  return 1.0f;
}

inline float synth_envelope(constant MetalSynthParams& p, float u, float dur) {
  if (u < 0.0f || u > dur) return 0.0f;
  if (p.waveform_type == 2) {
    const float bw = ds_to_float(ds_sub(p.f_stop, p.f_start));
    const float sigma = 0.37478798f / bw;
    const float d = u - 0.5f * dur;
    const float q = d / sigma;
    return exp(-0.5f * q * q);
  }
  return synth_tukey(u / dur, p.window_alpha);
}

inline ds_float synth_waveform_phase(constant MetalSynthParams& p, ds_float u) {
  if (p.waveform_type == 0) {
    return ds_mul(p.f_start, u);
  }
  if (p.waveform_type == 1) {
    const ds_float df = ds_sub(p.f_stop, p.f_start);
    const ds_float slope = ds_div(df, p.duration);
    const ds_float half_slope = {0.5f * slope.hi, 0.5f * slope.lo};
    return ds_mul(ds_add(p.f_start, ds_mul(half_slope, u)), u);
  }
  if (p.waveform_type == 2) {
    const ds_float sum_f = ds_add(p.f_start, p.f_stop);
    const ds_float fc = {0.5f * sum_f.hi, 0.5f * sum_f.lo};
    const ds_float half_dur = {0.5f * p.duration.hi, 0.5f * p.duration.lo};
    return ds_mul(fc, ds_sub(u, half_dur));
  }
  if (p.waveform_type == 4) {
    const ds_float inv_f1 = ds_div(ds_float{1.0f, 0.0f}, p.f_stop);
    const ds_float inv_f0 = ds_div(ds_float{1.0f, 0.0f}, p.f_start);
    const ds_float k = ds_div(ds_sub(inv_f1, inv_f0), p.duration);
    const ds_float x = ds_mul(ds_mul(k, p.f_start), u);
    if (ds_abs(x).hi < 1.0e-9f) {
      const ds_float half_x = {0.5f * x.hi, 0.5f * x.lo};
      return ds_mul(ds_mul(p.f_start, u), ds_sub(ds_float{1.0f, 0.0f}, half_x));
    }
    return ds_div(ds_log1p(x), k);
  }
  return {0.0f, 0.0f};
}

inline ds_float synth_eval_cycles_analytic(constant MetalSynthParams& params,
                                           threadgroup const MetalPreparedPair& p,
                                           ds_float inv_nom_fs,
                                           bool baseband,
                                           long n_idx) {
  const ds_float n_norm = quick_two_sum(float(n_idx >> 12) * 4096.0f, float(n_idx & 4095));
  const ds_float t = ds_add(p.start, ds_mul(n_norm, p.inv_fs));
  const ds_float u = ds_mul(ds_sub(t, p.t0),
                            ds_add(ds_mul(p.ua, ds_sub(t, p.t1)), ds_mul(p.ub, ds_sub(t, p.tm))));
  ds_float cyc = ds_mod1(synth_waveform_phase(params, u));
  if (baseband) {
    const ds_float t_nom = ds_add(params.start_time, ds_mul(n_norm, inv_nom_fs));
    cyc = ds_mod1(ds_sub(cyc, ds_frac_cycles(params.center_frequency, t_nom)));
  }
  return cyc;
}

inline ds_float synth_eval_cycles_sampled(constant MetalSynthParams& params,
                                          threadgroup const MetalPreparedPair& p,
                                          ds_float inv_nom_fs,
                                          bool baseband,
                                          long n_idx) {
  const ds_float n_norm = quick_two_sum(float(n_idx >> 12) * 4096.0f, float(n_idx & 4095));
  const ds_float t = ds_add(p.start, ds_mul(n_norm, p.inv_fs));
  const ds_float u = ds_mul(ds_sub(t, p.t0),
                            ds_add(ds_mul(p.ua, ds_sub(t, p.t1)), ds_mul(p.ub, ds_sub(t, p.tm))));
  ds_float cyc = ds_frac_cycles(params.env_carrier, u);
  if (baseband) {
    const ds_float t_nom = ds_add(params.start_time, ds_mul(n_norm, inv_nom_fs));
    cyc = ds_mod1(ds_sub(cyc, ds_frac_cycles(params.center_frequency, t_nom)));
  }
  return cyc;
}

inline void synth_accumulate_block_sampled(constant MetalSynthParams& params,
                                           threadgroup const MetalPreparedPair& p,
                                           device const float2* env_table,
                                           ds_float inv_nom_fs,
                                           long tile_n0,
                                           long tile_n1,
                                           long b_idx,
                                           long k_first,
                                           threadgroup float* s_tile) {
  const float two_pi = 6.283185307f;
  const bool baseband = params.complex_baseband != 0;
  const float T_f = ds_to_float(params.duration);
  const int n_bands = params.n_bands;
  const bool flat = p.aux != 0;
  const long columns = long(n_bands) + 1;
  const float pos_max = float(params.n_fine - 3);
  const long kBlock = 16;

  const long n0 = p.n_first + (k_first + b_idx) * kBlock;
  long n_end = min(n0 + kBlock - 1, p.n_last);
  if (n_end > tile_n1) n_end = tile_n1;

  const ds_float c0 = synth_eval_cycles_sampled(params, p, inv_nom_fs, baseband, n0);
  const ds_float c1 = synth_eval_cycles_sampled(params, p, inv_nom_fs, baseband, n0 + 1);
  const ds_float c2 = synth_eval_cycles_sampled(params, p, inv_nom_fs, baseband, n0 + 2);
  const float dc1 = ds_to_float(ds_sub(c1, c0));
  const float dc2 = ds_to_float(ds_add(ds_sub(c2, ds_mul_f(c1, 2.0f)), c0));
  const float phi0 = ds_to_float(c0);

  float z_re = cos(two_pi * phi0), z_im = sin(two_pi * phi0);
  float r_re = cos(two_pi * dc1), r_im = sin(two_pi * dc1);
  const float q_re = cos(two_pi * dc2), q_im = sin(two_pi * dc2);

  for (long n = n0; n <= n_end; ++n) {
    if (n >= tile_n0) {
      const ds_float n_norm = quick_two_sum(float(n >> 12) * 4096.0f, float(n & 4095));
      const ds_float t = ds_add(p.start, ds_mul(n_norm, p.inv_fs));
      const ds_float u_ds = ds_mul(ds_sub(t, p.t0),
                                   ds_add(ds_mul(p.ua, ds_sub(t, p.t1)), ds_mul(p.ub, ds_sub(t, p.tm))));
      const float u = ds_to_float(u_ds);
      if (u >= 0.0f && u <= T_f) {
        float pos = ds_to_float(ds_add(ds_mul(u_ds, params.env_rate), params.env_offset));
        pos = clamp(pos, 1.0f, pos_max);
        const long i0 = long(pos);
        const float f = pos - float(i0);
        const float fm = f - 1.0f, fp = f + 1.0f, f2 = f - 2.0f;
        const float wt0 = -f * fm * f2 * (1.0f / 6.0f);
        const float wt1 = fp * fm * f2 * 0.5f;
        const float wt2 = -fp * f * f2 * 0.5f;
        const float wt3 = fp * f * fm * (1.0f / 6.0f);
        const float wt[4] = {wt0, wt1, wt2, wt3};
        device const float2* row = env_table + (i0 - 1) * columns;
        float e_re = 0.0f, e_im = 0.0f;
        if (flat) {
          for (int k = 0; k < 4; ++k) {
            const float2 v = row[long(k) * columns + long(n_bands)];
            e_re += wt[k] * v.x;
            e_im += wt[k] * v.y;
          }
          e_re *= p.knot[0];
          e_im *= p.knot[0];
        } else {
          for (int k = 0; k < 4; ++k) {
            device const float2* v = row + long(k) * columns;
            float s_re = 0.0f, s_im = 0.0f;
            for (int i = 0; i < n_bands; ++i) {
              s_re += p.knot[i] * v[i].x;
              s_im += p.knot[i] * v[i].y;
            }
            e_re += wt[k] * s_re;
            e_im += wt[k] * s_im;
          }
        }
        const float b_re = p.a_re * e_re - p.a_im * e_im;
        const float b_im = p.a_re * e_im + p.a_im * e_re;
        const long off = n - tile_n0;
        if (baseband) {
          s_tile[2 * off] += b_re * z_re - b_im * z_im;
          s_tile[2 * off + 1] += b_re * z_im + b_im * z_re;
        } else {
          s_tile[off] += b_re * z_re - b_im * z_im;
        }
      }
    }
    const float nz_re = z_re * r_re - z_im * r_im;
    z_im = z_re * r_im + z_im * r_re;
    z_re = nz_re;
    const float nr_re = r_re * q_re - r_im * q_im;
    r_im = r_re * q_im + r_im * q_re;
    r_re = nr_re;
  }
}

inline void synth_accumulate_block_analytic(constant MetalSynthParams& params,
                                            threadgroup const MetalPreparedPair& p,
                                            ds_float inv_nom_fs,
                                            long tile_n0,
                                            long tile_n1,
                                            long b_idx,
                                            long k_first,
                                            long block,
                                            threadgroup float* s_tile) {
  const float two_pi = 6.283185307f;
  const bool baseband = params.complex_baseband != 0;
  const float T_f = ds_to_float(params.duration);
  const int n_knots = p.aux;
  const float knots_per_sec = float(n_knots) / T_f;

  const long n0 = p.n_first + (k_first + b_idx) * block;
  long n_end = min(n0 + block - 1, p.n_last);
  if (n_end > tile_n1) n_end = tile_n1;

  const ds_float c0 = synth_eval_cycles_analytic(params, p, inv_nom_fs, baseband, n0);
  const ds_float c1 = synth_eval_cycles_analytic(params, p, inv_nom_fs, baseband, n0 + 1);
  const ds_float c2 = synth_eval_cycles_analytic(params, p, inv_nom_fs, baseband, n0 + 2);
  const float dc1 = ds_to_float(ds_sub(c1, c0));
  const float dc2 = ds_to_float(ds_add(ds_sub(c2, ds_mul_f(c1, 2.0f)), c0));
  const float phi0 = ds_to_float(c0);

  float z_re = cos(two_pi * phi0), z_im = sin(two_pi * phi0);
  float r_re = cos(two_pi * dc1), r_im = sin(two_pi * dc1);
  const float q_re = cos(two_pi * dc2), q_im = sin(two_pi * dc2);

  for (long n = n0; n <= n_end; ++n) {
    if (n >= tile_n0) {
      const ds_float n_norm = quick_two_sum(float(n >> 12) * 4096.0f, float(n & 4095));
      const ds_float t = ds_add(p.start, ds_mul(n_norm, p.inv_fs));
      const float u = ds_to_float(ds_mul(ds_sub(t, p.t0),
                                         ds_add(ds_mul(p.ua, ds_sub(t, p.t1)), ds_mul(p.ub, ds_sub(t, p.tm)))));
      const float env = synth_envelope(params, u, T_f);
      if (env != 0.0f) {
        float x = clamp(u * knots_per_sec, 0.0f, float(n_knots));
        int ik = int(x);
        if (ik > n_knots - 1) ik = n_knots - 1;
        x -= float(ik);
        const float amp = env * ((1.0f - x) * p.knot[ik] + x * p.knot[ik + 1]);
        if (amp != 0.0f) {
          const long off = n - tile_n0;
          if (baseband) {
            s_tile[2 * off] += amp * (p.a_re * z_re - p.a_im * z_im);
            s_tile[2 * off + 1] += amp * (p.a_re * z_im + p.a_im * z_re);
          } else {
            s_tile[off] += amp * (p.a_re * z_re - p.a_im * z_im);
          }
        }
      }
    }
    const float nz_re = z_re * r_re - z_im * r_im;
    z_im = z_re * r_im + z_im * r_re;
    z_re = nz_re;
    const float nr_re = r_re * q_re - r_im * q_im;
    r_im = r_re * q_im + r_im * q_re;
    r_re = nr_re;
  }
}

// Stage A1: 1 thread per (channel, path) pair in the batch; evaluates arrival geometry and knots.
kernel void synth_prepare_pairs_kernel(constant MetalSynthParams& params [[buffer(0)]],
                                       constant MetalSynthBatchParams& batch [[buffer(1)]],
                                       device const MetalSynthElement* rx [[buffer(2)]],
                                       device const MetalSynthPath* paths [[buffer(3)]],
                                       device MetalPreparedPair* prepared [[buffer(4)]],
                                       device uchar* active_flag [[buffer(5)]],
                                       device const DsSynthTrajSample* traj_table [[buffer(6)]],
                                       uint gid [[thread_position_in_grid]]) {
  const long total = batch.batch_chans * batch.batch_paths;
  if (long(gid) >= total) return;
  const long idx = long(gid);
  const long ic_local = idx / batch.batch_paths;
  const long ip = idx % batch.batch_paths;

  device const MetalSynthElement& e = rx[batch.chan_offset + ic_local];
  device const MetalSynthPath& path = paths[batch.path_offset + ip];
  if (path.amp_re == 0.0f && path.amp_im == 0.0f) {
    active_flag[idx] = uchar(0);
    return;
  }

  const ds_float c = params.sound_speed;
  const ds_float T = params.duration;
  const ds_float half_T = {0.5f * T.hi, 0.5f * T.lo};

  ds_float ro0, rb0, rom, rbm, ro1, rb1;
  const ds_float t0 = ds_arrival_time_ext_core(
      params.tx.position, params.tx.velocity, params.tx.lever_arm,
      e.position, e.velocity, e.lever_arm,
      path.q, path.q_velocity, path.q_accel,
      path.p, path.p_velocity, path.p_accel,
      params.platform_acceleration, c, ds_float{0.0f, 0.0f},
      traj_table, params.n_trajectory, params.ping_time,
      params.arrival_passes_out, params.arrival_passes_back, ro0, rb0);
  const ds_float tm = ds_arrival_time_ext_core(
      params.tx.position, params.tx.velocity, params.tx.lever_arm,
      e.position, e.velocity, e.lever_arm,
      path.q, path.q_velocity, path.q_accel,
      path.p, path.p_velocity, path.p_accel,
      params.platform_acceleration, c, half_T,
      traj_table, params.n_trajectory, params.ping_time,
      params.arrival_passes_out, params.arrival_passes_back, rom, rbm);
  const ds_float t1 = ds_arrival_time_ext_core(
      params.tx.position, params.tx.velocity, params.tx.lever_arm,
      e.position, e.velocity, e.lever_arm,
      path.q, path.q_velocity, path.q_accel,
      path.p, path.p_velocity, path.p_accel,
      params.platform_acceleration, c, T,
      traj_table, params.n_trajectory, params.ping_time,
      params.arrival_passes_out, params.arrival_passes_back, ro1, rb1);

  // A non-finite arrival is skipped, never cast to an integer below: the host kernel's guard (synth_kernel.hpp pair(),
  // sonar-6u7a), here for Metal.
  if (!(isfinite(t0.hi) && isfinite(t0.lo) && isfinite(tm.hi) && isfinite(tm.lo) && isfinite(t1.hi) && isfinite(t1.lo))) {
    active_flag[idx] = uchar(0);
    return;
  }

  const ds_float fs = ds_mul(params.sample_rate, ds_add(ds_float{1.0f, 0.0f}, e.clock_drift));
  const ds_float start = ds_add(params.start_time, e.clock_offset);

  float frac_lo = 0.0f, frac_hi = 0.0f;
  long n_first = ds_floor_int64(ds_mul(ds_sub(t0, start), fs), frac_lo);
  if (frac_lo > 0.0f) n_first += 1;
  long n_last = ds_floor_int64(ds_mul(ds_sub(t1, start), fs), frac_hi);
  if (n_first < 0) n_first = 0;
  if (n_last > params.n_samples - 1) n_last = params.n_samples - 1;
  if (n_last < n_first) {
    active_flag[idx] = uchar(0);
    return;
  }

  const float rom_f = ds_to_float(rom);
  const float rbm_f = ds_to_float(rbm);
  const ds_float ts_mid = ds_add(half_T, ds_div(rom, c));
  const ds_float ts_mid2 = ds_mul(ts_mid, ts_mid);
  const ds_float half_ts_mid2 = {0.5f * ts_mid2.hi, 0.5f * ts_mid2.lo};
  const bool use_traj = params.n_trajectory >= 2;
  const ds_vec3 tx_pos = use_traj
                             ? ds_eval_synth_traj_element_pos(traj_table, params.n_trajectory, params.tx.lever_arm,
                                                              ds_add(params.ping_time, half_T))
                             : ds_vec3_add(params.tx.position, ds_vec3_scale(params.tx.velocity, half_T));
  const ds_vec3 q_at_mid = ds_vec3_add(ds_vec3_add(path.q, ds_vec3_scale(path.q_velocity, ts_mid)),
                                       ds_vec3_scale(path.q_accel, half_ts_mid2));
  const ds_vec3 q_mid = ds_vec3_sub(q_at_mid, tx_pos);
  const ds_vec3 rx_mid = use_traj
                             ? ds_eval_synth_traj_element_pos(traj_table, params.n_trajectory, e.lever_arm,
                                                              ds_add(params.ping_time, tm))
                             : ds_vec3_add(e.position, ds_vec3_scale(e.velocity, tm));
  const ds_vec3 p_at_mid = ds_vec3_add(ds_vec3_add(path.p, ds_vec3_scale(path.p_velocity, ts_mid)),
                                       ds_vec3_scale(path.p_accel, half_ts_mid2));
  const ds_vec3 p_mid = ds_vec3_sub(p_at_mid, rx_mid);

  const float inv_rom = 1.0f / max(rom_f, 1.0e-12f);
  const float inv_rbm = 1.0f / max(rbm_f, 1.0e-12f);
  const float odx = ds_to_float(q_mid.x) * inv_rom;
  const float ody = ds_to_float(q_mid.y) * inv_rom;
  const float odz = ds_to_float(q_mid.z) * inv_rom;
  const float bdx = ds_to_float(p_mid.x) * inv_rbm;
  const float bdy = ds_to_float(p_mid.y) * inv_rbm;
  const float bdz = ds_to_float(p_mid.z) * inv_rbm;

  float gain = params.amplitude;
  if (params.spreading != 0) gain /= max(rom_f * rbm_f, 1.0e-24f);
  const float path_len = rom_f + rbm_f;
  const float f_ref = ds_to_float(params.center_frequency);

  MetalPreparedPair desc;
  if (params.waveform_type == 3) {
    const int n_bands = params.n_bands;
    for (int i = 0; i < n_bands; ++i) {
      const float freq = params.knot_frequency[i];
      const float ratio = f_ref > 0.0f ? freq / f_ref : 1.0f;
      const float d_tx = synth_tx_directivity(params, odx, ody, odz, ratio);
      const float d_rx = synth_directivity(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                                           e.beamwidth_az, e.beamwidth_el, bdx, bdy, bdz, ratio);
      desc.knot[i] = gain * d_tx * d_rx * pow(10.0f, -synth_absorption_db_per_m(params, freq) * path_len * 0.05f);
    }
    for (int i = n_bands; i < 33; ++i) desc.knot[i] = 0.0f;
    bool flat = true;
    for (int i = 1; i < n_bands; ++i) {
      if (fabs(desc.knot[i] - desc.knot[0]) > 1.0e-6f * fabs(desc.knot[0])) flat = false;
    }
    if (flat && desc.knot[0] == 0.0f) {
      active_flag[idx] = uchar(0);
      return;
    }
    desc.aux = flat ? 1 : 0;
  } else {
    const float f0_f = ds_to_float(params.f_start);
    const float f1_f = ds_to_float(params.f_stop);
    const bool swept = (params.waveform_type == 1 || params.waveform_type == 4) && (f1_f != f0_f);
    const int n_knots = swept ? 16 : 1;
    bool any_knot = false;
    for (int i = 0; i <= n_knots; ++i) {
      float freq = 0.0f;
      if (params.waveform_type == 1 && swept) {
        freq = f0_f + (f1_f - f0_f) * (float(i) / float(n_knots));
      } else if (params.waveform_type == 4 && swept) {
        const float s = float(i) / float(n_knots);
        freq = 1.0f / ((1.0f - s) / f0_f + s / f1_f);
      } else {
        freq = (params.waveform_type == 0 || params.waveform_type == 1 || params.waveform_type == 4)
                   ? f0_f
                   : 0.5f * (f0_f + f1_f);
      }
      const float ratio = f_ref > 0.0f ? freq / f_ref : 1.0f;
      const float d_tx = synth_tx_directivity(params, odx, ody, odz, ratio);
      const float d_rx = synth_directivity(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                                           e.beamwidth_az, e.beamwidth_el, bdx, bdy, bdz, ratio);
      const float kv = gain * d_tx * d_rx * pow(10.0f, -synth_absorption_db_per_m(params, freq) * path_len * 0.05f);
      desc.knot[i] = kv;
      if (kv != 0.0f) any_knot = true;
    }
    if (!any_knot) {
      active_flag[idx] = uchar(0);
      return;
    }
    for (int i = n_knots + 1; i < 33; ++i) desc.knot[i] = 0.0f;
    desc.aux = n_knots;
  }

  const ds_float d_m = ds_mul(ds_sub(tm, t0), ds_sub(tm, t1));
  const ds_float d_1 = ds_mul(ds_sub(t1, t0), ds_sub(t1, tm));
  desc.t0 = t0;
  desc.tm = tm;
  desc.t1 = t1;
  desc.ua = ds_div(half_T, d_m);
  desc.ub = ds_div(T, d_1);
  desc.start = start;
  desc.inv_fs = ds_div(ds_float{1.0f, 0.0f}, fs);
  desc.a_re = path.amp_re;
  desc.a_im = path.amp_im;
  desc.n_first = n_first;
  desc.n_last = n_last;
  desc.pad0 = 0;
  desc.pad1 = 0;

  prepared[idx] = desc;
  active_flag[idx] = uchar(1);
}

// Stage A2: 1 threadgroup (128 threads) per channel; deterministically compacts active pair indices.
kernel void synth_compact_pairs_kernel(constant MetalSynthBatchParams& batch [[buffer(0)]],
                                       device const uchar* active_flag [[buffer(1)]],
                                       device int* active_idx [[buffer(2)]],
                                       device int* active_count [[buffer(3)]],
                                       uint tg_id [[threadgroup_position_in_grid]],
                                       uint tid [[thread_position_in_threadgroup]]) {
  const long ic_local = long(tg_id);
  const int tid_i = int(tid);

  threadgroup int s_scan[128];
  threadgroup int s_base;
  if (tid_i == 0) s_base = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (long base = 0; base < batch.batch_paths; base += 128) {
    const long ip = base + long(tid_i);
    const int flag = (ic_local < batch.batch_chans && ip < batch.batch_paths &&
                      active_flag[ic_local * batch.batch_paths + ip] != uchar(0))
                         ? 1
                         : 0;
    s_scan[tid_i] = flag;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int offset = 1; offset < 128; offset <<= 1) {
      const int add = tid_i >= offset ? s_scan[tid_i - offset] : 0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      s_scan[tid_i] += add;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (flag != 0) {
      const int excl = s_scan[tid_i] - 1;
      active_idx[ic_local * batch.batch_paths + long(s_base + excl)] = int(ip);
    }
    const int chunk_sum = s_scan[127];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid_i == 0) s_base += chunk_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid_i == 0 && ic_local < batch.batch_chans) {
    active_count[ic_local] = s_base;
  }
}

// Stage B: 2-D grid over (sample_tile, channel), 128 threads per threadgroup, 512 samples per tile.
// Zero atomics and 100% deterministic path-ordered accumulation.
kernel void synth_accumulate_tiles_kernel(constant MetalSynthParams& params [[buffer(0)]],
                                          constant MetalSynthBatchParams& batch [[buffer(1)]],
                                          device const MetalPreparedPair* prepared [[buffer(2)]],
                                          device const int* active_idx [[buffer(3)]],
                                          device const int* active_count [[buffer(4)]],
                                          device const float2* env_table [[buffer(5)]],
                                          device float* out [[buffer(6)]],
                                          uint2 group_id [[threadgroup_position_in_grid]],
                                          uint tid [[thread_position_in_threadgroup]]) {
  const long tile_idx = long(group_id.x);
  const long ic_local = long(group_id.y);
  if (ic_local >= batch.batch_chans || tile_idx >= batch.n_tiles) return;

  const int cnt = active_count[ic_local];
  if (cnt == 0) return;

  const int tid_i = int(tid);
  const long kTileSamples = 512;
  const int kThreads = 128;
  const int kPathBatch = 16;

  const long tile_n0 = tile_idx * kTileSamples;
  if (tile_n0 >= params.n_samples) return;
  const long tile_n1 = min(tile_n0 + kTileSamples - 1, params.n_samples - 1);
  const long stride = params.complex_baseband != 0 ? 2 : 1;
  const long tile_floats = (tile_n1 - tile_n0 + 1) * stride;
  const long ic_global = batch.chan_offset + ic_local;
  device float* dst = out + (ic_global * params.n_samples + tile_n0) * stride;

  threadgroup float s_tile[1024];
  threadgroup MetalPreparedPair s_pairs[16];

  for (long i = long(tid_i); i < tile_floats; i += long(kThreads)) {
    s_tile[i] = dst[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ds_float inv_nom_fs = ds_div(ds_float{1.0f, 0.0f}, params.sample_rate);
  // D-283: re-seed HFM logarithmic phase every hfm_reseed_interval samples (Metal's default stays 4, sonar-td8u;
  // resolved and checked on the host by synthesize, never 0 here) and every 16 for quadratic CW/LFM/Gaussian.
  const long block = params.waveform_type == 4 ? long(params.hfm_reseed_interval) : 16;
  const long step_block = params.waveform_type == 3 ? 16L : block;

  for (int base = 0; base < cnt; base += kPathBatch) {
    const int batch_cnt = (base + kPathBatch <= cnt) ? kPathBatch : (cnt - base);
    if (tid_i < batch_cnt) {
      const int ip = active_idx[ic_local * batch.batch_paths + long(base + tid_i)];
      s_pairs[tid_i] = prepared[ic_local * batch.batch_paths + long(ip)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = 0; j < batch_cnt; ++j) {
      if (s_pairs[j].n_last < tile_n0 || s_pairs[j].n_first > tile_n1) continue;
      const long ov_first = max(s_pairs[j].n_first, tile_n0);
      const long ov_last = min(s_pairs[j].n_last, tile_n1);
      const long k_first = (ov_first - s_pairs[j].n_first) / step_block;
      const long k_last = (ov_last - s_pairs[j].n_first) / step_block;
      const long n_blocks = k_last - k_first + 1;

      for (long b_idx = long(tid_i); b_idx < n_blocks; b_idx += long(kThreads)) {
        if (params.waveform_type == 3) {
          synth_accumulate_block_sampled(params, s_pairs[j], env_table, inv_nom_fs, tile_n0, tile_n1,
                                         b_idx, k_first, s_tile);
        } else {
          synth_accumulate_block_analytic(params, s_pairs[j], inv_nom_fs, tile_n0, tile_n1,
                                          b_idx, k_first, block, s_tile);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (long i = long(tid_i); i < tile_floats; i += long(kThreads)) {
    dst[i] = s_tile[i];
  }
}

// sonar-7n1z (the owner, 2026-12-09: "make GPU as fast as possible (cuda and metal), by default. no need for bit for
// bit"): the default Stage B, the Metal mirror of synth_cuda.cu `synth_accumulate_tiles_parallel_kernel`. Up to
// kRowFloats / (512 x stride) pairs of a (tile, channel) threadgroup run at once (8 real passband, 4 baseband: the
// 32 KB of threadgroup memory), each into its own row; the rows are added into the tile sample by sample in path
// order. Only pairs overlapping the tile are taken (a scan over the next 128 active pairs, path order). With
// batch.n_seg > 1, a channel's active list is cut into segments of batch.seg_len pairs (grid z), each summed into a
// zeroed partial tile, and synth_add_partials_kernel adds the partials to the record in segment order (deterministic;
// float sums regrouped). Written, never compiled or run (docs/METAL.md).
kernel void synth_accumulate_tiles_parallel_kernel(constant MetalSynthParams& params [[buffer(0)]],
                                                   constant MetalSynthBatchParams& batch [[buffer(1)]],
                                                   device const MetalPreparedPair* prepared [[buffer(2)]],
                                                   device const int* active_idx [[buffer(3)]],
                                                   device const int* active_count [[buffer(4)]],
                                                   device const float2* env_table [[buffer(5)]],
                                                   device float* out [[buffer(6)]],
                                                   device float* partial [[buffer(7)]],
                                                   uint3 group_id [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_position_in_threadgroup]]) {
  const long tile_idx = long(group_id.x);
  const long ic_local = long(group_id.y);
  const long seg = long(group_id.z);
  if (ic_local >= batch.batch_chans || tile_idx >= batch.n_tiles) return;
  const int tid_i = int(tid);
  const long kTileSamples = 512;
  const int kThreads = 128;
  const long kRowFloats = 4096;
  const long tile_n0 = tile_idx * kTileSamples;
  if (tile_n0 >= params.n_samples) return;
  const long tile_n1 = min(tile_n0 + kTileSamples - 1, params.n_samples - 1);
  const long stride = params.complex_baseband != 0 ? 2 : 1;
  const long tile_floats = (tile_n1 - tile_n0 + 1) * stride;
  const long row = kTileSamples * stride;
  const int at_once = int(kRowFloats / row);
  const bool segmented = batch.n_seg > 1;
  device float* dst = segmented
                          ? partial + ((seg * batch.batch_chans + ic_local) * params.n_samples + tile_n0) * stride
                          : out + ((batch.chan_offset + ic_local) * params.n_samples + tile_n0) * stride;

  threadgroup float s_tile[1024];
  threadgroup float s_rows[4096];
  threadgroup MetalPreparedPair s_pairs[8];
  threadgroup int s_scan[128];
  threadgroup int s_sel[8];
  threadgroup long s_nb[9];
  threadgroup long s_kf[8];
  threadgroup int s_nsel;
  threadgroup long s_next;
  threadgroup long s_span[2];

  for (long i = long(tid_i); i < tile_floats; i += long(kThreads)) s_tile[i] = segmented ? 0.0f : dst[i];
  const long cnt = long(active_count[ic_local]);
  long a0 = 0, a1 = cnt;
  if (segmented) {
    a0 = seg * batch.seg_len;
    a1 = min(cnt, a0 + batch.seg_len);
  }
  const ds_float inv_nom_fs = ds_div(ds_float{1.0f, 0.0f}, params.sample_rate);
  const long block = params.waveform_type == 4 ? long(params.hfm_reseed_interval) : 16;
  const long step_block = params.waveform_type == 3 ? 16L : block;
  device const MetalPreparedPair* chan_pairs = prepared + ic_local * batch.batch_paths;
  device const int* chan_idx = active_idx + ic_local * batch.batch_paths;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (long cursor = a0; cursor < a1;) {
    const long idx = cursor + long(tid_i);
    int flag = 0;
    int ip = 0;
    if (idx < a1) {
      ip = chan_idx[idx];
      flag = (chan_pairs[ip].n_last < tile_n0 || chan_pairs[ip].n_first > tile_n1) ? 0 : 1;
    }
    s_scan[tid_i] = flag;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int offset = 1; offset < kThreads; offset <<= 1) {
      const int add = tid_i >= offset ? s_scan[tid_i - offset] : 0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      s_scan[tid_i] += add;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int total = s_scan[kThreads - 1];
    if (flag != 0 && s_scan[tid_i] <= at_once) s_sel[s_scan[tid_i] - 1] = ip;
    if (total >= at_once) {
      if (flag != 0 && s_scan[tid_i] == at_once) s_next = idx + 1;
    } else if (tid_i == 0) {
      s_next = cursor + long(kThreads);
    }
    if (tid_i == 0) s_nsel = total < at_once ? total : at_once;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nsel = s_nsel;
    if (nsel > 0) {
      if (tid_i < nsel) s_pairs[tid_i] = chan_pairs[s_sel[tid_i]];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid_i == 0) {
        s_nb[0] = 0;
        long lo = tile_n1, hi = tile_n0;
        for (int j = 0; j < nsel; ++j) {
          const long ov_first = max(s_pairs[j].n_first, tile_n0);
          const long ov_last = min(s_pairs[j].n_last, tile_n1);
          s_kf[j] = (ov_first - s_pairs[j].n_first) / step_block;
          s_nb[j + 1] = s_nb[j] + ((ov_last - s_pairs[j].n_first) / step_block - s_kf[j] + 1);
          lo = min(lo, ov_first);
          hi = max(hi, ov_last);
        }
        s_span[0] = (lo - tile_n0) * stride;      // round 3: only the span the round's pairs reach
        s_span[1] = (hi - tile_n0 + 1) * stride;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const long span_lo = s_span[0], span_n = s_span[1] - s_span[0];
      for (long i = long(tid_i); i < long(nsel) * span_n; i += long(kThreads)) {
        s_rows[(i / span_n) * row + span_lo + i % span_n] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const long items = s_nb[nsel];
      for (long item = long(tid_i); item < items; item += long(kThreads)) {
        int j = 0;
        while (item >= s_nb[j + 1]) ++j;
        if (params.waveform_type == 3) {
          synth_accumulate_block_sampled(params, s_pairs[j], env_table, inv_nom_fs, tile_n0, tile_n1,
                                         item - s_nb[j], s_kf[j], s_rows + long(j) * row);
        } else {
          synth_accumulate_block_analytic(params, s_pairs[j], inv_nom_fs, tile_n0, tile_n1,
                                          item - s_nb[j], s_kf[j], block, s_rows + long(j) * row);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (long i = span_lo + long(tid_i); i < span_lo + span_n; i += long(kThreads)) {
        float v = s_tile[i];
        for (int j = 0; j < nsel; ++j) {
          const float c = s_rows[long(j) * row + i];
          if (as_type<uint>(c) != 0u) v += c;
        }
        s_tile[i] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cursor = min(s_next, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (long i = long(tid_i); i < tile_floats; i += long(kThreads)) dst[i] = s_tile[i];
}

// out[slab] += partial[0] + partial[1] + ... in segment order (sonar-7n1z; deterministic).
kernel void synth_add_partials_kernel(constant MetalSynthParams& params [[buffer(0)]],
                                      constant MetalSynthBatchParams& batch [[buffer(1)]],
                                      device const float* partial [[buffer(2)]],
                                      device float* out [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]]) {
  const long stride = params.complex_baseband != 0 ? 2 : 1;
  const long per_seg = batch.batch_chans * params.n_samples * stride;
  const long i = long(gid);
  if (i >= per_seg) return;
  const long at = batch.chan_offset * params.n_samples * stride + i;
  float v = out[at];
  for (long s = 0; s < batch.n_seg; ++s) v += partial[s * per_seg + i];
  out[at] = v;
}
