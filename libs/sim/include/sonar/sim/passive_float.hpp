// The one-way passive sources' per-sample sums in double-single and single precision (sonar-jc0k): the arithmetic of the
// Metal kernel (libs/sim/src/passive_metal.metal `passive_sample_kernel`; Metal has no double), written once in the
// dialect shared by MSL 3.0 and C++20 (as ds_float.hpp) so the host runs the same source: passive_stream.cpp
// `passive_run_float_host`, held against the double kernels by tests/python/test_metal_emulation.py.
//
// What needs more than float (ours), and how it is carried:
//   - the tone phase f (T0 + u): T0 is the scenario time (hours of run: 1e4 s), u the emission time; at 6 kHz that is
//     6e7 cycles, where float's spacing is 4 cycles. Carried as ds_float (48 bits) and reduced modulo 1 by
//     ds_frac_cycles before any float rounding: ~1e-13 cycles;
//   - the receive time t = start + clock_offset + x / (fs (1 + drift)) and the ray delay (up to ~17 s at 12.7 km):
//     float's spacing at 16 s is 1.9e-6 s (0.011 cycles at 6 kHz); ds_float keeps 1e-13 s;
//   - the series position (u - first) rate: an index of up to 1e6 to 1e7 samples with its fraction; ds_float, split by
//     ds_floor_int64 into an exact integer and a float fraction;
//   - the sample index x itself: exact as ds_float for any index below 2^48.
// Single precision (24 bits) where the double kernel's quantity is bounded and smooth: the interpolation weight alpha
// within a knot interval, the gains, the tone amplitudes, the windowed-sinc weights, the series values and the sum
// over rays (float accumulation: relative error ~ N_terms x 6e-8 of the sample's own terms at worst).
#pragma once

#include "sonar/core/ds_float.hpp"

namespace sonar {

/// Every scalar of one passive job (passive_stream.hpp PassiveDeviceJob), shared by the host packer and the shader.
struct PassiveFloatParams {
  sonar_ds_int64 n, n_ch, n_knots, n_paths, n_tones, series_len, n_gain_tones;
  sonar_ds_int32 tones, baseband, analytic_tones, series_is_complex, kaiser, directional, taps, kaiser_max_idx;
  ds_float start, inv_fs, fc, time_zero, series_first, series_rate, series_carrier;
};

/// Sample index i as an exact ds_float (exact for |i| < 2^48).
SONAR_DS_INLINE ds_float passive_ds_index(sonar_ds_int64 i) {
  const float hi = static_cast<float>(i);
  const float lo = static_cast<float>(i - static_cast<sonar_ds_int64>(hi));
  return quick_two_sum(hi, lo);
}

/// The knot interval of sample x as the host's incremental search ends it: the number of knots[1 .. n_knots - 2] < x.
SONAR_DS_INLINE sonar_ds_int64 passive_knot_interval(SONAR_DS_ADDRESS_DEVICE_IN ds_float* knots, sonar_ds_int64 n_knots,
                                                     ds_float x) {
  sonar_ds_int64 lo = 1;
  sonar_ds_int64 hi = n_knots - 1;
  while (lo < hi) {
    const sonar_ds_int64 mid = (lo + hi) / 2;
    if (ds_cmp(knots[mid], x) < 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo - 1;
}

/// frac(c) in [0, 1) of a float number of cycles already reduced to a few units.
SONAR_DS_INLINE float passive_wrap1(float c) {
  float r = c - ds_floor_f(c);
  if (r >= 1.0f) r -= 1.0f;
  return r;
}

/// The windowed-sinc tap weight of passive_stream.cpp (tap_weight), in float.
SONAR_DS_INLINE float passive_tap_weight(SONAR_DS_ADDRESS_CONST PassiveFloatParams& p,
                                         SONAR_DS_ADDRESS_DEVICE_IN float* kaiser_table, float z, float sin_pi_frac,
                                         int k) {
  const float kPi = 3.14159265358979f;
  const float half = 0.5f * static_cast<float>(p.taps);
  const float az = ds_fabs_f(z);
  if (az > half) return 0.0f;
  float sinc;
  if (az < 1e-4f) {
    const float pz = kPi * z;
    sinc = 1.0f - pz * pz / 6.0f;
  } else {
    const float num = (k & 1) != 0 ? -sin_pi_frac : sin_pi_frac;
    sinc = num / (kPi * z);
  }
  if (p.kaiser == 0) {
    const float cs = ds_cos_f(kPi * z / static_cast<float>(p.taps));
    return cs * cs * sinc;
  }
  const float x = (az < half ? az : half) * 1024.0f;
  int ti = static_cast<int>(x);
  if (ti > p.kaiser_max_idx) ti = p.kaiser_max_idx;
  const float tf = x - static_cast<float>(ti);
  return ((1.0f - tf) * kaiser_table[ti] + tf * kaiser_table[ti + 1]) * sinc;
}

/// One (channel, sample) of the passive job: the sum over rays (tones, or the interpolated series) written to
/// out_re / out_im (the caller adds it to the record). idx = ch * n + i.
SONAR_DS_INLINE void passive_float_sample(SONAR_DS_ADDRESS_CONST PassiveFloatParams& p, sonar_ds_int64 idx,
                                          SONAR_DS_ADDRESS_DEVICE_IN ds_float* knots,
                                          SONAR_DS_ADDRESS_DEVICE_IN ds_float* clock_offset,
                                          SONAR_DS_ADDRESS_DEVICE_IN ds_float* inv_rate,
                                          SONAR_DS_ADDRESS_DEVICE_IN ds_float* delay,
                                          SONAR_DS_ADDRESS_DEVICE_IN float* gain,
                                          SONAR_DS_ADDRESS_DEVICE_IN float* tone_scale,
                                          SONAR_DS_ADDRESS_DEVICE_IN ds_float* tone_freq,
                                          SONAR_DS_ADDRESS_DEVICE_IN float* tone_phase_cycles,
                                          SONAR_DS_ADDRESS_DEVICE_IN float* amp,
                                          SONAR_DS_ADDRESS_DEVICE_IN float* series,
                                          SONAR_DS_ADDRESS_DEVICE_IN float* kaiser_table,
                                          SONAR_DS_ADDRESS_THREAD float& out_re, SONAR_DS_ADDRESS_THREAD float& out_im) {
  const float kTwoPi = 6.28318530717959f;
  const float kPi = 3.14159265358979f;
  const sonar_ds_int64 ch = idx / p.n;
  const sonar_ds_int64 i = idx % p.n;
  const ds_float x = passive_ds_index(i);
  const sonar_ds_int64 j0 = passive_knot_interval(knots, p.n_knots, x);
  const float span = p.n > 1 ? ds_to_float(ds_sub(knots[j0 + 1], knots[j0])) : 0.0f;
  const float alpha = span > 0.0f ? ds_to_float(ds_sub(x, knots[j0])) / span : 0.0f;
  const ds_float t_true = ds_add(ds_add(p.start, clock_offset[ch]), ds_mul(x, inv_rate[ch]));
  const ds_float t_nom = ds_add(p.start, ds_mul(x, p.inv_fs));
  // The carrier taken off a baseband record: frac(fc t_nom), once a sample.
  const float base_cyc = p.baseband != 0 ? ds_frac_cycles_f(p.fc, t_nom) : 0.0f;
  const bool complex_tones = p.baseband != 0 || p.analytic_tones != 0;
  float acc_re = 0.0f;
  float acc_im = 0.0f;
  for (sonar_ds_int64 r = 0; r < p.n_paths; ++r) {
    const sonar_ds_int64 dk = (r * p.n_ch + ch) * p.n_knots;
    const float ddel = ds_to_float(ds_sub(delay[dk + j0 + 1], delay[dk + j0]));
    const ds_float dly = ds_add(delay[dk + j0], ds_from_float(alpha * ddel));
    const ds_float u = ds_sub(t_true, dly);
    const float a_re = amp[2 * r];
    const float a_im = amp[2 * r + 1];
    if (p.tones != 0) {
      const ds_float tz = ds_add(p.time_zero, u);
      float tot_re = 0.0f;
      float tot_im = 0.0f;
      for (sonar_ds_int64 m = 0; m < p.n_tones; ++m) {
        const sonar_ds_int64 gk = ((r * p.n_ch + ch) * p.n_gain_tones + (p.directional != 0 ? m : 0)) * p.n_knots;
        const float g = gain[gk + j0] + alpha * (gain[gk + j0 + 1] - gain[gk + j0]);
        const float cyc = passive_wrap1(ds_frac_cycles_f(tone_freq[m], tz) + tone_phase_cycles[m] - base_cyc);
        const float ang = kTwoPi * cyc;
        const float s = tone_scale[r * p.n_tones + m] * g;
        tot_re += s * ds_cos_f(ang);
        if (complex_tones) tot_im += s * ds_sin_f(ang);
      }
      if (complex_tones) {
        acc_re += a_re * tot_re - a_im * tot_im;
        acc_im += a_re * tot_im + a_im * tot_re;
      } else {
        acc_re += a_re * tot_re;
      }
      continue;
    }
    const sonar_ds_int64 gk = (r * p.n_ch + ch) * p.n_knots;
    const float gn = gain[gk + j0] + alpha * (gain[gk + j0 + 1] - gain[gk + j0]);
    float frac = 0.0f;
    const sonar_ds_int64 n0 = ds_floor_int64(ds_mul(ds_sub(u, p.series_first), p.series_rate), frac);
    // sin(pi frac) from the nearer integer: sin(pi (1 - frac)) = sin(pi frac), and 1 - frac is exact for frac >= 1/2.
    // Formed as sin(kPi * frac) near frac = 1 it would carry float pi's error (8.7e-8) against a value ~ pi (1 - frac):
    // measured 2.5e-4 of the peak on flank_passive_moving_ships where the delay walks through whole samples.
    const float sin_pi_frac = ds_sin_f(kPi * (frac < 0.5f ? frac : 1.0f - frac));
    const int half_taps = p.taps / 2;
    const sonar_ds_int64 sbase = 2 * r * p.series_len;
    float v_re = 0.0f;
    float v_im = 0.0f;
    for (int k = -half_taps; k < half_taps; ++k) {
      const sonar_ds_int64 at = n0 - k;
      if (at < 0 || at >= p.series_len) continue;
      const float w = passive_tap_weight(p, kaiser_table, frac + static_cast<float>(k), sin_pi_frac, k);
      v_re += w * series[sbase + 2 * at];
      if (p.series_is_complex != 0) v_im += w * series[sbase + 2 * at + 1];
    }
    float r_re = 1.0f;
    float r_im = 0.0f;
    if (p.baseband != 0 || p.series_carrier.hi != 0.0f) {
      const float carrier = p.series_carrier.hi != 0.0f ? ds_frac_cycles_f(p.series_carrier, u) : 0.0f;
      const float ang = kTwoPi * passive_wrap1(carrier - base_cyc);
      r_re = ds_cos_f(ang);
      r_im = ds_sin_f(ang);
    }
    const float vr_re = gn * (v_re * r_re - v_im * r_im);
    const float vr_im = gn * (v_re * r_im + v_im * r_re);
    acc_re += a_re * vr_re - a_im * vr_im;
    if (p.baseband != 0) acc_im += a_re * vr_im + a_im * vr_re;
  }
  out_re = acc_re;
  out_im = acc_im;
}

}  // namespace sonar
