// Metal 3 scattering-function reverberation kernels:
//   - reverb_shape_kernel: time-varying sigma(t) shaping + Doppler phasor
//   - reverb_pulse_kernel: shifted pulse + D-251 per-frequency Doppler 2x8 Blackman-sinc resampler
//   - reverb_product_kernel: component spectrum x pulse spectrum
//   - reverb_steer_kernel: steered scatterer bin accumulation across hydrophones
//   - reverb_pad_kernel & reverb_window_kernel: rate upsampling pad + window/carrier extraction
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"

using namespace metal;
using namespace sonar;

struct MetalReverbShapeParams {
  long n_low;
  long n_coarse;
  long total_items;
  ds_float time0;
  ds_float inv_fs_low;
  float fs_low;
  float dphi;
  int shared_density;
  int pad0;
};

struct MetalReverbPulseParams {
  long n_low;
  long n_taps;
  long total_items;
  ds_float inv_fs_low;
  ds_float center_frequency;
  int per_frequency;
  int pad0;
};

struct MetalReverbProductParams {
  long n_low;
  long total_items;
  int shared_pulse;
  int pad0;
};

struct MetalReverbSteerParams {
  long n_sectors;
  long n_channels;
  long n_low;
  int block;
  int uniform_line;
};

struct MetalReverbPadParams {
  long n_low;
  long n_full;
  long total_items;
  long pad0;
};

struct MetalReverbWindowParams {
  long n;
  long n_full;
  long start;
  long decimation;
  long total_items;
  ds_float start_time;
  ds_float inv_sample_rate;
  ds_float center_frequency;
  int carrier;
  int real_output;
};

inline void reverb_ds_phasor(ds_float turns, thread float& c, thread float& s) {
  const float frac = ds_to_float(ds_mod1(turns));
  const float a = 6.283185307f * frac;
  c = cos(a);
  s = sin(a);
}

inline float reverb_interp_coarse(float x, device const float* xp, device const float* fp, long n) {
  if (!(x >= xp[0] && x <= xp[n - 1])) return 0.0f;
  long lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const long mid = (lo + hi) / 2;
    if (xp[mid] <= x) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  if (xp[hi] <= x) lo = hi;
  if (lo == n - 1 || xp[lo] == x) return fp[lo];
  const float denom = xp[lo + 1] - xp[lo];
  const float slope = denom != 0.0f ? (fp[lo + 1] - fp[lo]) / denom : 0.0f;
  return slope * (x - xp[lo]) + fp[lo];
}

// D-251: 2 x 8 tap Blackman-windowed sinc resampler for per-frequency Doppler pulse scaling.
inline void reverb_scaled_pulse_msl(device const float* pulse, long n_taps, long n_low, long k,
                                    ds_float eta, thread float& re_out, thread float& im_out) {
  const int h = 8;
  const float pi = 3.14159265358979f;
  const long s = 2 * k <= n_low ? k : k - n_low;
  const ds_float s_ds = quick_two_sum(float(s >> 12) * 4096.0f, float(s & 4095));
  const ds_float x = ds_mul(eta, s_ds);
  float fr = 0.0f;
  const long j0 = ds_floor_int64(x, fr);
  const long first = j0 - long(h) + 1;
  long m = first % n_low;
  if (m < 0) m += n_low;
  re_out = 0.0f;
  im_out = 0.0f;
  if (!(m < n_taps || m + 2 * long(h) - 1 >= n_low)) return;

  const float sp = sin(pi * fr);
  float ca = cos(pi * (fr + float(h - 1)) / float(h));
  float sa = sin(pi * (fr + float(h - 1)) / float(h));
  const float cs = cos(pi / float(h));
  const float ss = sin(pi / float(h));
  for (int t = 0; t < 2 * h; ++t) {
    const int i = t - h + 1;
    long idx = m + long(t);
    while (idx >= n_low) idx -= n_low;
    if (idx < n_taps) {
      const float d = fr - float(i);
      const float sinc = d == 0.0f ? 1.0f : ((i % 2 == 0) ? sp : -sp) / (pi * d);
      const float window = 0.42f + 0.5f * ca + 0.08f * (2.0f * ca * ca - 1.0f);
      const float w = sinc * window;
      re_out += w * pulse[2 * idx];
      im_out += w * pulse[2 * idx + 1];
    }
    const float nc = ca * cs + sa * ss;
    sa = sa * cs - ca * ss;
    ca = nc;
  }
}

kernel void reverb_shape_kernel(constant MetalReverbShapeParams& p [[buffer(0)]],
                                device float* x [[buffer(1)]],
                                device const float* coarse [[buffer(2)]],
                                device const float* density [[buffer(3)]],
                                device const ds_float* doppler [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long j = i / p.n_low;
  const long k = i % p.n_low;
  const ds_float k_ds = quick_two_sum(float(k >> 12) * 4096.0f, float(k & 4095));
  const ds_float dt = ds_mul(k_ds, p.inv_fs_low);
  const float t = ds_to_float(ds_add(p.time0, dt));
  device const float* row = density + (p.shared_density != 0 ? 0 : j) * p.n_coarse;
  const float dens = max(reverb_interp_coarse(t, coarse, row, p.n_coarse), 0.0f);
  const float sigma = sqrt(dens / p.fs_low * p.dphi * 0.5f);
  const float re = sigma * x[2 * i];
  const float im = sigma * x[2 * i + 1];
  const ds_float d = doppler[j];
  if (d.hi == 0.0f && d.lo == 0.0f) {
    x[2 * i] = re;
    x[2 * i + 1] = im;
    return;
  }
  float c = 1.0f, s = 0.0f;
  reverb_ds_phasor(ds_frac_cycles(d, dt), c, s);
  x[2 * i] = re * c - im * s;
  x[2 * i + 1] = re * s + im * c;
}

kernel void reverb_pulse_kernel(constant MetalReverbPulseParams& p [[buffer(0)]],
                                device const float* pulse [[buffer(1)]],
                                device const ds_float* doppler [[buffer(2)]],
                                device float* out_p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long j = i / p.n_low;
  const long k = i % p.n_low;
  const ds_float d = doppler[j];
  const bool has_doppler = (d.hi != 0.0f || d.lo != 0.0f);

  if (p.per_frequency != 0 && has_doppler) {
    const ds_float eta = ds_add(ds_float{1.0f, 0.0f}, ds_div(d, p.center_frequency));
    float re = 0.0f, im = 0.0f;
    reverb_scaled_pulse_msl(pulse, p.n_taps, p.n_low, k, eta, re, im);
    const long s = 2 * k <= p.n_low ? k : k - p.n_low;
    const ds_float s_ds = quick_two_sum(float(s >> 12) * 4096.0f, float(s & 4095));
    float c = 1.0f, sn = 0.0f;
    reverb_ds_phasor(ds_frac_cycles(d, ds_mul(s_ds, p.inv_fs_low)), c, sn);
    out_p[2 * i] = re * c - im * sn;
    out_p[2 * i + 1] = re * sn + im * c;
    return;
  }

  if (k >= p.n_taps) {
    out_p[2 * i] = 0.0f;
    out_p[2 * i + 1] = 0.0f;
    return;
  }
  const float re = pulse[2 * k];
  const float im = pulse[2 * k + 1];
  if (!has_doppler) {
    out_p[2 * i] = re;
    out_p[2 * i + 1] = im;
    return;
  }
  const ds_float k_ds = quick_two_sum(float(k >> 12) * 4096.0f, float(k & 4095));
  float c = 1.0f, sn = 0.0f;
  reverb_ds_phasor(ds_frac_cycles(d, ds_mul(k_ds, p.inv_fs_low)), c, sn);
  out_p[2 * i] = re * c - im * sn;
  out_p[2 * i + 1] = re * sn + im * c;
}

kernel void reverb_product_kernel(constant MetalReverbProductParams& p [[buffer(0)]],
                                  device float* x [[buffer(1)]],
                                  device const float* pulse_spec [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long at = p.shared_pulse != 0 ? (i % p.n_low) : i;
  const float a = x[2 * i], b = x[2 * i + 1];
  const float pr = pulse_spec[2 * at], pi = pulse_spec[2 * at + 1];
  x[2 * i] = a * pr - b * pi;
  x[2 * i + 1] = a * pi + b * pr;
}

kernel void reverb_steer_kernel(constant MetalReverbSteerParams& p [[buffer(0)]],
                                device const float* spectra [[buffer(1)]],
                                device const float* lead [[buffer(2)]],
                                device const float* omega [[buffer(3)]],
                                device atomic_float* total [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
  const long f0 = long(gid) * long(p.block);
  if (f0 >= p.n_low) return;
  const int nb = int(min(p.n_low - f0, long(p.block)));
  float row_re[16], row_im[16];
  float step_re[16], step_im[16];

  for (long m = 0; m < p.n_sectors; ++m) {
    device const float* s = spectra + 2 * (m * p.n_low + f0);
    device const float* l = lead + m * p.n_channels;
    if (p.uniform_line != 0) {
      const float first = l[0];
      const float stride = l[1] - l[0];
      for (int b = 0; b < nb; ++b) {
        const float a0 = omega[f0 + b] * first;
        const float c0 = cos(a0), s0 = sin(a0);
        row_re[b] = s[2 * b] * c0 - s[2 * b + 1] * s0;
        row_im[b] = s[2 * b] * s0 + s[2 * b + 1] * c0;
        const float a1 = omega[f0 + b] * stride;
        step_re[b] = cos(a1);
        step_im[b] = sin(a1);
      }
      for (long ch = 0; ch < p.n_channels; ++ch) {
        device atomic_float* t = total + 2 * (ch * p.n_low + f0);
        for (int b = 0; b < nb; ++b) {
          atomic_fetch_add_explicit(&t[2 * b], row_re[b], memory_order_relaxed);
          atomic_fetch_add_explicit(&t[2 * b + 1], row_im[b], memory_order_relaxed);
          const float re = row_re[b] * step_re[b] - row_im[b] * step_im[b];
          const float im = row_re[b] * step_im[b] + row_im[b] * step_re[b];
          row_re[b] = re;
          row_im[b] = im;
        }
      }
    } else {
      for (long ch = 0; ch < p.n_channels; ++ch) {
        device atomic_float* t = total + 2 * (ch * p.n_low + f0);
        const float lc = l[ch];
        for (int b = 0; b < nb; ++b) {
          const float a = lc * omega[f0 + b];
          const float c = cos(a), sn = sin(a);
          atomic_fetch_add_explicit(&t[2 * b], s[2 * b] * c - s[2 * b + 1] * sn, memory_order_relaxed);
          atomic_fetch_add_explicit(&t[2 * b + 1], s[2 * b] * sn + s[2 * b + 1] * c, memory_order_relaxed);
        }
      }
    }
  }
}

kernel void reverb_pad_kernel(constant MetalReverbPadParams& p [[buffer(0)]],
                              device const float* total [[buffer(1)]],
                              device float* series [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long ch = i / p.n_full;
  const long k = i % p.n_full;
  const long half_low = p.n_low / 2;
  long src = -1;
  if (k < half_low) {
    src = k;
  } else if (k >= p.n_full - (p.n_low - half_low)) {
    src = k - (p.n_full - p.n_low);
  }
  if (src < 0) {
    series[2 * i] = 0.0f;
    series[2 * i + 1] = 0.0f;
  } else {
    series[2 * i] = total[2 * (ch * p.n_low + src)];
    series[2 * i + 1] = total[2 * (ch * p.n_low + src) + 1];
  }
}

kernel void reverb_window_kernel(constant MetalReverbWindowParams& p [[buffer(0)]],
                                 device const float* series [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long ch = i / p.n;
  const long k = i % p.n;
  const long at = p.start + k;
  float re = 0.0f, im = 0.0f;
  if (at >= 0 && at < p.n_full) {
    const float scale = 1.0f / float(p.n_full);
    re = series[2 * (ch * p.n_full + at)] * scale;
    im = series[2 * (ch * p.n_full + at) + 1] * scale;
  }
  if (p.decimation > 1) {
    const float gain = float(p.decimation);
    re *= gain;
    im *= gain;
  }
  if (p.carrier != 0) {
    const ds_float k_ds = quick_two_sum(float(k >> 12) * 4096.0f, float(k & 4095));
    const ds_float t = ds_add(p.start_time, ds_mul(k_ds, p.inv_sample_rate));
    float c = 1.0f, s = 0.0f;
    reverb_ds_phasor(ds_frac_cycles(p.center_frequency, t), c, s);
    const float r2 = re * c - im * s;
    const float i2 = re * s + im * c;
    re = r2;
    im = i2;
  }
  if (p.real_output != 0) {
    out[i] = re;
  } else {
    out[2 * i] = re;
    out[2 * i + 1] = im;
  }
}
