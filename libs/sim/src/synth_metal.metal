// Metal 3 echo synthesis kernel (ASASIN Eq. 1 generalised to bistatic, moving, multipath geometry).
// Supports CW (0), LFM (1), Gaussian (2), Arbitrary sampled (3), and D-283 HFM (4) waveforms
// with 48-bit ds_float travel-time & phase evaluation and atomic_float channel accumulation.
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
};

struct MetalSynthPath {
  ds_vec3 q;
  ds_vec3 q_velocity;
  ds_vec3 p;
  ds_vec3 p_velocity;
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
  int hfm_reseed_interval;  // sonar-td8u: HFM phase re-seed interval (samples); in the slot of the former pad_end
  // A steered transmit line (core/directivity.hpp line_directivity): its unit axis (world) and b.a; NaN x: none.
  float tx_line_x, tx_line_y, tx_line_z, tx_line_offset;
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

// The transmitter's pattern: a steered line's cone when tx_line_x is set (core/directivity.hpp line_directivity),
// else the element's.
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
    const float sigma = 0.37478798f / bw;  // sqrt(2 ln 2) / pi / bw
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
    // D-283 Hyperbolic FM: phase_cycles = log1p(k * f_start * u) / k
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

inline void synth_pair_sampled(constant MetalSynthParams& params,
                               device const MetalSynthElement& e,
                               device const MetalSynthPath& path,
                               device const float2* env_table,
                               device atomic_float* out,
                               long ic) {
  const float two_pi = 6.283185307f;
  const ds_float c = params.sound_speed;
  const ds_float T = params.duration;
  const ds_float half_T = {0.5f * T.hi, 0.5f * T.lo};

  ds_float ro0, rb0, rom, rbm, ro1, rb1;
  const ds_float t0 = ds_arrival_time_core(
      params.tx.position, params.tx.velocity, e.position, e.velocity,
      path.q, path.q_velocity, path.p, path.p_velocity,
      params.platform_acceleration, c, ds_float{0.0f, 0.0f},
      params.arrival_passes_out, params.arrival_passes_back, ro0, rb0);
  const ds_float tm = ds_arrival_time_core(
      params.tx.position, params.tx.velocity, e.position, e.velocity,
      path.q, path.q_velocity, path.p, path.p_velocity,
      params.platform_acceleration, c, half_T,
      params.arrival_passes_out, params.arrival_passes_back, rom, rbm);
  const ds_float t1 = ds_arrival_time_core(
      params.tx.position, params.tx.velocity, e.position, e.velocity,
      path.q, path.q_velocity, path.p, path.p_velocity,
      params.platform_acceleration, c, T,
      params.arrival_passes_out, params.arrival_passes_back, ro1, rb1);

  const ds_float fs = ds_mul(params.sample_rate, ds_add(ds_float{1.0f, 0.0f}, e.clock_drift));
  const ds_float start = ds_add(params.start_time, e.clock_offset);

  float frac_lo = 0.0f, frac_hi = 0.0f;
  long n_first = ds_floor_int64(ds_mul(ds_sub(t0, start), fs), frac_lo);
  if (frac_lo > 0.0f) n_first += 1;
  long n_last = ds_floor_int64(ds_mul(ds_sub(t1, start), fs), frac_hi);
  if (n_first < 0) n_first = 0;
  if (n_last > params.n_samples - 1) n_last = params.n_samples - 1;
  if (n_last < n_first) return;

  const float rom_f = ds_to_float(rom);
  const float rbm_f = ds_to_float(rbm);
  const ds_float ts_mid = ds_add(half_T, ds_div(rom, c));
  const ds_vec3 tx_pos = ds_vec3_add(params.tx.position, ds_vec3_scale(params.tx.velocity, half_T));
  const ds_vec3 q_mid = ds_vec3_sub(ds_vec3_add(path.q, ds_vec3_scale(path.q_velocity, ts_mid)), tx_pos);
  const ds_vec3 rx_mid = ds_vec3_add(e.position, ds_vec3_scale(e.velocity, tm));
  const ds_vec3 p_mid = ds_vec3_sub(ds_vec3_add(path.p, ds_vec3_scale(path.p_velocity, ts_mid)), rx_mid);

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
  const int n_bands = params.n_bands;
  float knot[33];
  for (int i = 0; i < n_bands; ++i) {
    const float freq = params.knot_frequency[i];
    const float ratio = f_ref > 0.0f ? freq / f_ref : 1.0f;
    const float d_tx = synth_tx_directivity(params, odx, ody, odz, ratio);
    const float d_rx = synth_directivity(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                                         e.beamwidth_az, e.beamwidth_el, bdx, bdy, bdz, ratio);
    knot[i] = gain * d_tx * d_rx * pow(10.0f, -synth_absorption_db_per_m(params, freq) * path_len * 0.05f);
  }
  bool flat = true;
  for (int i = 1; i < n_bands; ++i) {
    if (fabs(knot[i] - knot[0]) > 1.0e-6f * fabs(knot[0])) flat = false;
  }
  if (flat && knot[0] == 0.0f) return;

  const float a_re = path.amp_re;
  const float a_im = path.amp_im;
  const long stride = params.complex_baseband != 0 ? 2 : 1;
  device atomic_float* dst = out + ic * params.n_samples * stride;

  const ds_float d_m = ds_mul(ds_sub(tm, t0), ds_sub(tm, t1));
  const ds_float d_1 = ds_mul(ds_sub(t1, t0), ds_sub(t1, tm));
  const ds_float ua = ds_div(half_T, d_m);
  const ds_float ub = ds_div(T, d_1);
  const ds_float inv_fs = ds_div(ds_float{1.0f, 0.0f}, fs);
  const ds_float inv_nom_fs = ds_div(ds_float{1.0f, 0.0f}, params.sample_rate);
  const bool baseband = params.complex_baseband != 0;
  const float T_f = ds_to_float(T);
  const long columns = long(n_bands) + 1;
  const float pos_max = float(params.n_fine - 3);

  auto eval_cycles = [&](long n_idx) -> ds_float {
    const ds_float n_ds = {float(n_idx >> 12) * 4096.0f, float(n_idx & 4095)};
    const ds_float n_norm = quick_two_sum(n_ds.hi, n_ds.lo);
    const ds_float t = ds_add(start, ds_mul(n_norm, inv_fs));
    const ds_float u = ds_mul(ds_sub(t, t0),
                              ds_add(ds_mul(ua, ds_sub(t, t1)), ds_mul(ub, ds_sub(t, tm))));
    ds_float cyc = ds_frac_cycles(params.env_carrier, u);
    if (baseband) {
      const ds_float t_nom = ds_add(params.start_time, ds_mul(n_norm, inv_nom_fs));
      cyc = ds_mod1(ds_sub(cyc, ds_frac_cycles(params.center_frequency, t_nom)));
    }
    return cyc;
  };

  const long kBlock = 16;
  for (long n0 = n_first; n0 <= n_last; n0 += kBlock) {
    const ds_float c0 = eval_cycles(n0);
    const ds_float c1 = eval_cycles(n0 + 1);
    const ds_float c2 = eval_cycles(n0 + 2);
    const float dc1 = ds_to_float(ds_sub(c1, c0));
    const float dc2 = ds_to_float(ds_add(ds_sub(c2, ds_mul_f(c1, 2.0f)), c0));
    const float phi0 = ds_to_float(c0);

    float z_re = cos(two_pi * phi0), z_im = sin(two_pi * phi0);
    float r_re = cos(two_pi * dc1), r_im = sin(two_pi * dc1);
    const float q_re = cos(two_pi * dc2), q_im = sin(two_pi * dc2);
    const long n_end = min(n0 + kBlock - 1, n_last);

    for (long n = n0; n <= n_end; ++n) {
      const ds_float n_norm = quick_two_sum(float(n >> 12) * 4096.0f, float(n & 4095));
      const ds_float t = ds_add(start, ds_mul(n_norm, inv_fs));
      const ds_float u_ds = ds_mul(ds_sub(t, t0),
                                   ds_add(ds_mul(ua, ds_sub(t, t1)), ds_mul(ub, ds_sub(t, tm))));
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
          e_re *= knot[0];
          e_im *= knot[0];
        } else {
          for (int k = 0; k < 4; ++k) {
            device const float2* v = row + long(k) * columns;
            float s_re = 0.0f, s_im = 0.0f;
            for (int i = 0; i < n_bands; ++i) {
              s_re += knot[i] * v[i].x;
              s_im += knot[i] * v[i].y;
            }
            e_re += wt[k] * s_re;
            e_im += wt[k] * s_im;
          }
        }
        const float b_re = a_re * e_re - a_im * e_im;
        const float b_im = a_re * e_im + a_im * e_re;
        if (baseband) {
          atomic_fetch_add_explicit(&dst[2 * n], b_re * z_re - b_im * z_im, memory_order_relaxed);
          atomic_fetch_add_explicit(&dst[2 * n + 1], b_re * z_im + b_im * z_re, memory_order_relaxed);
        } else {
          atomic_fetch_add_explicit(&dst[n], b_re * z_re - b_im * z_im, memory_order_relaxed);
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
}

kernel void synth_pairs_kernel(constant MetalSynthParams& params [[buffer(0)]],
                               device const MetalSynthElement* rx [[buffer(1)]],
                               device const MetalSynthPath* paths [[buffer(2)]],
                               device const float2* env_table [[buffer(3)]],
                               device atomic_float* out [[buffer(4)]],
                               uint gid [[thread_position_in_grid]]) {
  const long total = params.n_channels * params.n_paths;
  if (long(gid) >= total) return;
  const long ic = long(gid) / params.n_paths;
  const long ip = long(gid) % params.n_paths;

  if (params.waveform_type == 3) {
    synth_pair_sampled(params, rx[ic], paths[ip], env_table, out, ic);
    return;
  }

  const float two_pi = 6.283185307f;
  device const MetalSynthElement& e = rx[ic];
  device const MetalSynthPath& path = paths[ip];
  const ds_float c = params.sound_speed;
  const ds_float T = params.duration;
  const ds_float half_T = {0.5f * T.hi, 0.5f * T.lo};

  ds_float ro0, rb0, rom, rbm, ro1, rb1;
  const ds_float t0 = ds_arrival_time_core(
      params.tx.position, params.tx.velocity, e.position, e.velocity,
      path.q, path.q_velocity, path.p, path.p_velocity,
      params.platform_acceleration, c, ds_float{0.0f, 0.0f},
      params.arrival_passes_out, params.arrival_passes_back, ro0, rb0);
  const ds_float tm = ds_arrival_time_core(
      params.tx.position, params.tx.velocity, e.position, e.velocity,
      path.q, path.q_velocity, path.p, path.p_velocity,
      params.platform_acceleration, c, half_T,
      params.arrival_passes_out, params.arrival_passes_back, rom, rbm);
  const ds_float t1 = ds_arrival_time_core(
      params.tx.position, params.tx.velocity, e.position, e.velocity,
      path.q, path.q_velocity, path.p, path.p_velocity,
      params.platform_acceleration, c, T,
      params.arrival_passes_out, params.arrival_passes_back, ro1, rb1);

  const ds_float fs = ds_mul(params.sample_rate, ds_add(ds_float{1.0f, 0.0f}, e.clock_drift));
  const ds_float start = ds_add(params.start_time, e.clock_offset);

  float frac_lo = 0.0f, frac_hi = 0.0f;
  long n_first = ds_floor_int64(ds_mul(ds_sub(t0, start), fs), frac_lo);
  if (frac_lo > 0.0f) n_first += 1;
  long n_last = ds_floor_int64(ds_mul(ds_sub(t1, start), fs), frac_hi);
  if (n_first < 0) n_first = 0;
  if (n_last > params.n_samples - 1) n_last = params.n_samples - 1;
  if (n_last < n_first) return;

  const float rom_f = ds_to_float(rom);
  const float rbm_f = ds_to_float(rbm);
  const ds_float ts_mid = ds_add(half_T, ds_div(rom, c));
  const ds_vec3 tx_pos = ds_vec3_add(params.tx.position, ds_vec3_scale(params.tx.velocity, half_T));
  const ds_vec3 q_mid = ds_vec3_sub(ds_vec3_add(path.q, ds_vec3_scale(path.q_velocity, ts_mid)), tx_pos);
  const ds_vec3 rx_mid = ds_vec3_add(e.position, ds_vec3_scale(e.velocity, tm));
  const ds_vec3 p_mid = ds_vec3_sub(ds_vec3_add(path.p, ds_vec3_scale(path.p_velocity, ts_mid)), rx_mid);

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

  const float f0_f = ds_to_float(params.f_start);
  const float f1_f = ds_to_float(params.f_stop);
  const bool swept = (params.waveform_type == 1 || params.waveform_type == 4) && (f1_f != f0_f);
  const int n_knots = swept ? 16 : 1;
  float knot[17];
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
    knot[i] = gain * d_tx * d_rx * pow(10.0f, -synth_absorption_db_per_m(params, freq) * path_len * 0.05f);
  }

  const float T_f = ds_to_float(T);
  const float knots_per_sec = float(n_knots) / T_f;
  const float a_re = path.amp_re;
  const float a_im = path.amp_im;
  const long stride = params.complex_baseband != 0 ? 2 : 1;
  device atomic_float* dst = out + ic * params.n_samples * stride;

  const ds_float d_m = ds_mul(ds_sub(tm, t0), ds_sub(tm, t1));
  const ds_float d_1 = ds_mul(ds_sub(t1, t0), ds_sub(t1, tm));
  const ds_float ua = ds_div(half_T, d_m);
  const ds_float ub = ds_div(T, d_1);
  const ds_float inv_fs = ds_div(ds_float{1.0f, 0.0f}, fs);
  const ds_float inv_nom_fs = ds_div(ds_float{1.0f, 0.0f}, params.sample_rate);
  const bool baseband = params.complex_baseband != 0;

  auto eval_cycles = [&](long n_idx) -> ds_float {
    const ds_float n_norm = quick_two_sum(float(n_idx >> 12) * 4096.0f, float(n_idx & 4095));
    const ds_float t = ds_add(start, ds_mul(n_norm, inv_fs));
    const ds_float u = ds_mul(ds_sub(t, t0),
                              ds_add(ds_mul(ua, ds_sub(t, t1)), ds_mul(ub, ds_sub(t, tm))));
    ds_float cyc = ds_mod1(synth_waveform_phase(params, u));
    if (baseband) {
      const ds_float t_nom = ds_add(params.start_time, ds_mul(n_norm, inv_nom_fs));
      cyc = ds_mod1(ds_sub(cyc, ds_frac_cycles(params.center_frequency, t_nom)));
    }
    return cyc;
  };

  // D-283: re-seed HFM logarithmic phase every hfm_reseed_interval samples (Metal's default stays 4, sonar-td8u;
  // resolved and checked on the host by synthesize, never 0 here) and every 16 for quadratic CW/LFM/Gaussian.
  const long block = params.waveform_type == 4 ? long(params.hfm_reseed_interval) : 16;
  for (long n0 = n_first; n0 <= n_last; n0 += block) {
    const ds_float c0 = eval_cycles(n0);
    const ds_float c1 = eval_cycles(n0 + 1);
    const ds_float c2 = eval_cycles(n0 + 2);
    const float dc1 = ds_to_float(ds_sub(c1, c0));
    const float dc2 = ds_to_float(ds_add(ds_sub(c2, ds_mul_f(c1, 2.0f)), c0));
    const float phi0 = ds_to_float(c0);

    float z_re = cos(two_pi * phi0), z_im = sin(two_pi * phi0);
    float r_re = cos(two_pi * dc1), r_im = sin(two_pi * dc1);
    const float q_re = cos(two_pi * dc2), q_im = sin(two_pi * dc2);
    const long n_end = min(n0 + block - 1, n_last);

    for (long n = n0; n <= n_end; ++n) {
      const ds_float n_norm = quick_two_sum(float(n >> 12) * 4096.0f, float(n & 4095));
      const ds_float t = ds_add(start, ds_mul(n_norm, inv_fs));
      const float u = ds_to_float(ds_mul(ds_sub(t, t0),
                                         ds_add(ds_mul(ua, ds_sub(t, t1)), ds_mul(ub, ds_sub(t, tm)))));
      const float env = synth_envelope(params, u, T_f);
      if (env != 0.0f) {
        float x = clamp(u * knots_per_sec, 0.0f, float(n_knots));
        int ik = int(x);
        if (ik > n_knots - 1) ik = n_knots - 1;
        x -= float(ik);
        const float amp = env * ((1.0f - x) * knot[ik] + x * knot[ik + 1]);
        if (amp != 0.0f) {
          if (baseband) {
            atomic_fetch_add_explicit(&dst[2 * n], amp * (a_re * z_re - a_im * z_im), memory_order_relaxed);
            atomic_fetch_add_explicit(&dst[2 * n + 1], amp * (a_re * z_im + a_im * z_re), memory_order_relaxed);
          } else {
            atomic_fetch_add_explicit(&dst[n], amp * (a_re * z_re - a_im * z_im), memory_order_relaxed);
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
}
