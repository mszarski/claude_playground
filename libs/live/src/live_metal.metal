// Metal 3 compute shaders for the long-range live sonar chain (`libs/live`):
//   1. Multiscale detector + D-288 hull highlight statistic (`detector_*_kernel`)
//   2. D-287 tiled multi-hypothesis Doppler sweep bank + tone bank (`bank_*_kernel`, `tone_*_kernel`)
//   3. Batched far-field, sub-band MVDR, and complex-to-power (`farfield_sum_kernel`, `mvdr_*_kernel`)
//   4. Sparse Bayesian Learning DOA (`sbl_cov_kernel`, `sbl_factor_kernel`, `sbl_update_kernel`)
//
// Zero FP64 types appear in this shader: all cumulative sums, travel times, Cholesky factors,
// and carrier phases use 48-bit `ds_float` compiled with safe IEEE-754 math (`MTLMathModeSafe`).
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"

using namespace metal;
using namespace sonar;

inline ds_float live_long_to_ds(long v) {
  const long hi = v / 4096L;
  const long lo = v - hi * 4096L;
  return quick_two_sum(float(hi) * 4096.0f, float(lo));
}

inline ds_float live_log_pos_ds(ds_float a) {
  return ds_log1p(ds_sub(a, ds_float{1.0f, 0.0f}));
}

inline ds_float live_floor_min_ds(ds_float mean) {
  if (mean.hi < 1.0e-36f) return {1.0e-36f, 0.0f};
  return mean;
}

// ============================================================================
// 1. Multiscale Detector & D-288 Hull Highlight Kernels
// ============================================================================

struct MetalDetMedianParams {
  long n_b;
  long n_cells;
  long train;
  long pad0;
};

struct MetalDetRowParams {
  long n_b;
  long n_cells;
  long train;
  int sloped;
  int pad0;
};

struct MetalDetCellParams {
  long n_b;
  long n_cells;
  long fine_stride;
  long fine_offset;
  long n_scales;
  long k;
  long guard;
  long train;
  int has_level_out;
  int has_so_bias;
};

struct MetalDetHullParams {
  long n_b;
  long n_cells;
  long m_blocks;
  long bc;
  long k_hi;
  long hull_guard;
  long train;
  int use_given_level;
  int has_so_bias;
};

kernel void detector_median_kernel(constant MetalDetMedianParams& p [[buffer(0)]],
                                   device const float* cell_mean [[buffer(1)]],
                                   device float* scratch [[buffer(2)]],
                                   device ds_float* median [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= 4L * p.n_b) return;
  const long b = i / 4L;
  const long which = i % 4L;
  const long first = which == 0L ? 0L : (which == 1L ? p.train : (which == 2L ? p.n_cells - 2L * p.train : p.n_cells - p.train));
  device const float* row = cell_mean + b * p.n_cells + first;
  device float* v = scratch + i * p.train;

  for (long q = 0; q < p.train; ++q) {
    const float x = row[q];
    long pos = q;
    while (pos > 0 && v[pos - 1] > x) {
      v[pos] = v[pos - 1];
      --pos;
    }
    v[pos] = x;
  }
  const long h = p.train / 2L;
  if (p.train == 0L) {
    median[i] = {0.0f, 0.0f};
  } else if ((p.train & 1L) != 0L) {
    median[i] = ds_from_float(v[h]);
  } else {
    const ds_float sum = two_sum(v[h - 1], v[h]);
    median[i] = {0.5f * sum.hi, 0.5f * sum.lo};
  }
}

kernel void detector_row_kernel(constant MetalDetRowParams& p [[buffer(0)]],
                                device const float* cell_mean [[buffer(1)]],
                                device const ds_float* median [[buffer(2)]],
                                device ds_float* csum [[buffer(3)]],
                                device ds_float* slope [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
  const long b = long(gid);
  if (b >= p.n_b) return;
  device const float* row = cell_mean + b * p.n_cells;
  device ds_float* c = csum + b * (p.n_cells + 1L);
  c[0] = {0.0f, 0.0f};
  for (long j = 0; j < p.n_cells; ++j) {
    c[j + 1] = ds_add(c[j], ds_from_float(row[j]));
  }
  ds_float near_s = {0.0f, 0.0f};
  ds_float far_s = {0.0f, 0.0f};
  if (p.sloped != 0 && p.train > 0) {
    const ds_float t_ds = live_long_to_ds(p.train);
    device const ds_float* m = median + 4L * b;
    if (ds_to_float(m[0]) > 0.0f && ds_to_float(m[1]) > 0.0f) {
      near_s = ds_div(live_log_pos_ds(ds_div(m[0], m[1])), t_ds);
    }
    if (ds_to_float(m[2]) > 0.0f && ds_to_float(m[3]) > 0.0f) {
      far_s = ds_div(live_log_pos_ds(ds_div(m[2], m[3])), t_ds);
    }
  }
  slope[2L * b] = near_s;
  slope[2L * b + 1L] = far_s;
}

kernel void detector_cell_kernel(constant MetalDetCellParams& p [[buffer(0)]],
                                 device const float* fine [[buffer(1)]],
                                 device const ds_float* csum [[buffer(2)]],
                                 device const ds_float* slope [[buffer(3)]],
                                 device const ds_float* offset [[buffer(4)]],
                                 device const ds_float* threshold [[buffer(5)]],
                                 device const long* cells [[buffer(6)]],
                                 device ds_float* level [[buffer(7)]],
                                 device float* background [[buffer(8)]],
                                 device float* peak [[buffer(9)]],
                                 device uchar* flag [[buffer(10)]],
                                 device const ds_float* so_inv_bias [[buffer(11)]],
                                 uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  const long total = p.n_b * p.n_cells;
  if (i >= total) return;
  const long b = i / p.n_cells;
  const long j = i % p.n_cells;
  device const ds_float* c = csum + b * (p.n_cells + 1L);

  const long lo0 = clamp(j - p.guard - p.train, 0L, p.n_cells);
  const long lo1 = clamp(j - p.guard, 0L, p.n_cells);
  const long hi0 = clamp(j + p.guard + 1L, 0L, p.n_cells);
  const long hi1 = clamp(j + p.guard + 1L + p.train, 0L, p.n_cells);
  ds_float mean = {0.0f, 0.0f};
  if (p.has_so_bias != 0 && ds_to_float(so_inv_bias[j]) > 0.0f) {
    const ds_float m_lo = ds_div(ds_sub(c[lo1], c[lo0]), live_long_to_ds(lo1 - lo0));
    const ds_float m_hi = ds_div(ds_sub(c[hi1], c[hi0]), live_long_to_ds(hi1 - hi0));
    mean = ds_mul(ds_cmp(m_lo, m_hi) < 0 ? m_lo : m_hi, so_inv_bias[j]);
  } else {
    const long count = max((lo1 - lo0) + (hi1 - hi0), 1L);
    const ds_float sum = ds_add(ds_sub(c[lo1], c[lo0]), ds_sub(c[hi1], c[hi0]));
    mean = ds_div(sum, live_long_to_ds(count));

    const ds_float off = offset[j];
    if (off.hi != 0.0f || off.lo != 0.0f) {
      const ds_float sl = (off.hi > 0.0f || (off.hi == 0.0f && off.lo > 0.0f)) ? slope[2L * b] : slope[2L * b + 1L];
      ds_float ex = ds_mul(sl, off);
      const float ex_f = ds_to_float(ex);
      if (ex_f < -2.3f) ex = {-2.3f, 9.53674316e-08f};
      if (ex_f > 2.3f) ex = {2.3f, -9.53674316e-08f};
      mean = ds_mul(mean, ds_exp(ex));
    }
  }
  if (p.has_level_out != 0) level[i] = mean;
  background[i] = ds_to_float(mean);

  device const float* f = fine + b * p.fine_stride + p.fine_offset + j * p.k;
  float top = 0.0f;
  for (long s = 0; s < p.k; ++s) top = top < f[s] ? f[s] : top;
  peak[i] = top;

  const ds_float flr = live_floor_min_ds(mean);
  bool hit = ds_cmp(ds_from_float(top), ds_mul(threshold[j], flr)) > 0;
  for (long s = 1; s < p.n_scales && !hit; ++s) {
    const long m = cells[s];
    const long a = j - (m - 1L) / 2L;
    const long e = a + m;
    if (a < 0L || e > p.n_cells) continue;
    const ds_float win_mean = ds_div(ds_sub(c[e], c[a]), live_long_to_ds(m));
    hit = ds_cmp(win_mean, ds_mul(threshold[s * p.n_cells + j], flr)) > 0;
  }
  flag[i] = hit ? uchar(1) : uchar(0);
}

kernel void detector_given_cell_kernel(constant MetalDetCellParams& p [[buffer(0)]],
                                       device const float* fine [[buffer(1)]],
                                       device const ds_float* csum [[buffer(2)]],
                                       device const ds_float* given_level [[buffer(3)]],
                                       device const ds_float* threshold [[buffer(4)]],
                                       device const long* cells [[buffer(5)]],
                                       device ds_float* level [[buffer(6)]],
                                       device float* background [[buffer(7)]],
                                       device float* peak [[buffer(8)]],
                                       device uchar* flag [[buffer(9)]],
                                       uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  const long total = p.n_b * p.n_cells;
  if (i >= total) return;
  const long b = i / p.n_cells;
  const long j = i % p.n_cells;
  const ds_float mean = given_level[i];
  if (p.has_level_out != 0) level[i] = mean;
  background[i] = ds_to_float(mean);

  device const float* f = fine + b * p.fine_stride + p.fine_offset + j * p.k;
  float top = 0.0f;
  for (long s = 0; s < p.k; ++s) top = top < f[s] ? f[s] : top;
  peak[i] = top;

  const ds_float flr = live_floor_min_ds(mean);
  bool hit = ds_cmp(ds_from_float(top), ds_mul(threshold[j], flr)) > 0;
  if (p.n_scales > 1L) {
    device const ds_float* c = csum + b * (p.n_cells + 1L);
    for (long s = 1; s < p.n_scales && !hit; ++s) {
      const long m = cells[s];
      const long a = j - (m - 1L) / 2L;
      const long e = a + m;
      if (a < 0L || e > p.n_cells) continue;
      const ds_float win_mean = ds_div(ds_sub(c[e], c[a]), live_long_to_ds(m));
      hit = ds_cmp(win_mean, ds_mul(threshold[s * p.n_cells + j], flr)) > 0;
    }
  }
  flag[i] = hit ? uchar(1) : uchar(0);
}

kernel void detector_hull_kernel(constant MetalDetHullParams& p [[buffer(0)]],
                                 device const ds_float* csum [[buffer(1)]],
                                 device const ds_float* slope [[buffer(2)]],
                                 device const ds_float* given_level [[buffer(3)]],
                                 device const float* peak [[buffer(4)]],
                                 device const ds_float* hull_offset [[buffer(5)]],
                                 device const ds_float* thr0 [[buffer(6)]],
                                 device const ds_float* hull_thr [[buffer(7)]],
                                 device float* scratch [[buffer(8)]],
                                 device uchar* flag [[buffer(9)]],
                                 device float* hull_stat [[buffer(10)]],
                                 device float* hull_equiv [[buffer(11)]],
                                 device const ds_float* so_inv_bias [[buffer(12)]],
                                 uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  const long total = p.n_b * p.n_cells;
  if (i >= total) return;
  const long b = i / p.n_cells;
  const long j = i % p.n_cells;
  const long w_cells = p.m_blocks * p.bc;
  const long a = j - (w_cells - 1L) / 2L;
  const long e = a + w_cells;
  if (a < 0L || e > p.n_cells) {
    hull_stat[i] = 0.0f;
    hull_equiv[i] = 0.0f;
    return;
  }

  device const float* p_row = peak + b * p.n_cells;
  ds_float mean = {0.0f, 0.0f};
  if (p.use_given_level != 0) {
    mean = given_level[i];
  } else {
    device const ds_float* c = csum + b * (p.n_cells + 1L);
    const long lo0 = clamp(j - p.hull_guard - p.train, 0L, p.n_cells);
    const long lo1 = clamp(j - p.hull_guard, 0L, p.n_cells);
    const long hi0 = clamp(j + p.hull_guard + 1L, 0L, p.n_cells);
    const long hi1 = clamp(j + p.hull_guard + 1L + p.train, 0L, p.n_cells);
    if (p.has_so_bias != 0 && ds_to_float(so_inv_bias[j]) > 0.0f) {
      const ds_float m_lo = ds_div(ds_sub(c[lo1], c[lo0]), live_long_to_ds(lo1 - lo0));
      const ds_float m_hi = ds_div(ds_sub(c[hi1], c[hi0]), live_long_to_ds(hi1 - hi0));
      mean = ds_mul(ds_cmp(m_lo, m_hi) < 0 ? m_lo : m_hi, so_inv_bias[j]);
    } else {
      const long count = max((lo1 - lo0) + (hi1 - hi0), 1L);
      mean = ds_div(ds_add(ds_sub(c[lo1], c[lo0]), ds_sub(c[hi1], c[hi0])), live_long_to_ds(count));
      const ds_float off = hull_offset[j];
      if (off.hi != 0.0f || off.lo != 0.0f) {
        const ds_float sl = (off.hi > 0.0f || (off.hi == 0.0f && off.lo > 0.0f)) ? slope[2L * b] : slope[2L * b + 1L];
        ds_float ex = ds_mul(sl, off);
        const float ex_f = ds_to_float(ex);
        if (ex_f < -2.3f) ex = {-2.3f, 9.53674316e-08f};
        if (ex_f > 2.3f) ex = {2.3f, -9.53674316e-08f};
        mean = ds_mul(mean, ds_exp(ex));
      }
    }
  }

  const ds_float flr = live_floor_min_ds(mean);
  ds_float stat = {0.0f, 0.0f};
  if (p.k_hi >= p.m_blocks) {
    ds_float sum = {0.0f, 0.0f};
    for (long m = 0; m < p.m_blocks; ++m) {
      float bp = 0.0f;
      for (long c_off = 0; c_off < p.bc; ++c_off) {
        const float v = p_row[a + m * p.bc + c_off];
        bp = bp < v ? v : bp;
      }
      sum = ds_add(sum, ds_from_float(bp));
    }
    stat = ds_div(sum, live_long_to_ds(p.m_blocks));
  } else if (p.k_hi <= 64L) {
    float local_top[64];
    for (long q = 0; q < p.k_hi; ++q) local_top[q] = -1.0f;
    for (long m = 0; m < p.m_blocks; ++m) {
      float bp = 0.0f;
      for (long c_off = 0; c_off < p.bc; ++c_off) {
        const float v = p_row[a + m * p.bc + c_off];
        bp = bp < v ? v : bp;
      }
      if (bp <= local_top[p.k_hi - 1L]) continue;
      long pos = p.k_hi - 1L;
      while (pos > 0L && local_top[pos - 1L] < bp) {
        local_top[pos] = local_top[pos - 1L];
        --pos;
      }
      local_top[pos] = bp;
    }
    ds_float sum = {0.0f, 0.0f};
    for (long q = 0; q < p.k_hi; ++q) sum = ds_add(sum, ds_from_float(local_top[q]));
    stat = ds_div(sum, live_long_to_ds(p.k_hi));
  } else {
    device float* top = scratch + i * p.k_hi;
    for (long q = 0; q < p.k_hi; ++q) top[q] = -1.0f;
    for (long m = 0; m < p.m_blocks; ++m) {
      float bp = 0.0f;
      for (long c_off = 0; c_off < p.bc; ++c_off) {
        const float v = p_row[a + m * p.bc + c_off];
        bp = bp < v ? v : bp;
      }
      if (bp <= top[p.k_hi - 1L]) continue;
      long pos = p.k_hi - 1L;
      while (pos > 0L && top[pos - 1L] < bp) {
        top[pos] = top[pos - 1L];
        --pos;
      }
      top[pos] = bp;
    }
    ds_float sum = {0.0f, 0.0f};
    for (long q = 0; q < p.k_hi; ++q) sum = ds_add(sum, ds_from_float(top[q]));
    stat = ds_div(sum, live_long_to_ds(p.k_hi));
  }

  hull_stat[i] = ds_to_float(stat);
  const ds_float h_thr = hull_thr[j];
  if (ds_cmp(stat, ds_mul(h_thr, flr)) > 0) {
    const float h_thr_f = ds_to_float(h_thr);
    const float denom = max(h_thr_f - 1.0f, 1.0e-6f);
    const float ratio = ds_to_float(ds_div(stat, flr));
    const float thr0_f = ds_to_float(thr0[j]);
    hull_equiv[i] = 1.0f + (thr0_f - 1.0f) * ((ratio - 1.0f) / denom);
    if (flag[i] == uchar(0)) flag[i] = uchar(2);
  } else {
    hull_equiv[i] = 0.0f;
  }
}

// ============================================================================
// 2. D-287 Tiled Batched Doppler Sweep Bank & Tone Bank Kernels
// ============================================================================

struct MetalLiveBpGroup {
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

struct MetalLiveBpRecord {
  float dx, dy, dz;
  float bx, by, bz;
  float ax, ay, az;
  float ex, ey, ez;
  float bw_az;
  float bw_el;
  float weight;
  float pad0;
};

struct MetalBankPadParams {
  long n;
  long n_fft;
  long total_items;
  long pad0;
};

struct MetalBankMulParams {
  long n_ch;
  long n_fft;
  long total_items;
  long pad0;
};

struct MetalBankCropParams {
  long n;
  long n_fft;
  long total_items;
  float scale;
  float pad0;
};

struct MetalBankFillParams {
  long total_items;
  float value;
  int has_which;
};

struct MetalBankBpRowParams {
  ds_vec3 origin;
  long per_beam;
  long h0;
  long hc;
  long total_ch;
  long row_ch_offset;
  long n_pts;
  long stride;
  int interp;
  int stop_and_hop;
  int directivity_weight;
  int spreading;
  int fuse_max;
  int accumulate_row;
  float fov_factor;
  float pad0;
};

struct MetalBankFoldMaxParams {
  long per_beam;
  long h0;
  long hc;
  long n_points;
  long stride;
  long pad0;
};

struct MetalBankCellMeanParams {
  long n_b;
  long stride;
  long k;
  long skip;
  long kept;
  long total_items;
};

struct MetalBankNormFoldParams {
  long per_beam;
  long h0;
  long hc;
  long n_b;
  long stride;
  long n_cells;
  long k;
  long skip;
  long kept;
  long total_items;
};

struct MetalBankCellsMaxParams {
  long stride;
  long k;
  long n_cells;
  long total_items;
};

struct MetalBankNormMapParams {
  long stride;
  long k;
  long n_cells;
  long skip;
  long total_items;
  long pad0;
};

struct MetalBankSliceParams {
  long src_cols;
  long skip;
  long kept;
  long total_items;
};

inline float live_sinc_pi(float x) {
  const float a = 3.14159265358979f * x;
  if (fabs(a) < 1.0e-4f) return 1.0f - a * a * (1.0f / 6.0f);
  return sin(a) / a;
}

inline float live_directivity(float bx, float by, float bz,
                              float ax, float ay, float az,
                              float ex, float ey, float ez,
                              float bw_az, float bw_el,
                              float dx, float dy, float dz) {
  const bool omni_az = !(bw_az == bw_az);
  const bool omni_el = !(bw_el == bw_el);
  if (omni_az && omni_el) return 1.0f;
  if (dx * bx + dy * by + dz * bz <= 0.0f) return 0.0f;
  float d = 1.0f;
  if (!omni_az) d *= live_sinc_pi(0.886f * (dx * ax + dy * ay + dz * az) / bw_az);
  if (!omni_el) d *= live_sinc_pi(0.886f * (dx * ex + dy * ey + dz * ez) / bw_el);
  return d;
}

inline bool live_in_fov(float bx, float by, float bz,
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

inline bool live_in_fov_margin(float bx, float by, float bz,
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

kernel void bank_pad_kernel(constant MetalBankPadParams& p [[buffer(0)]],
                            device const float* in [[buffer(1)]],
                            device float* x [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long k = i % p.n_fft;
  const long r = i / p.n_fft;
  if (k < p.n) {
    x[2 * i] = in[2 * (r * p.n + k)];
    x[2 * i + 1] = in[2 * (r * p.n + k) + 1];
  } else {
    x[2 * i] = 0.0f;
    x[2 * i + 1] = 0.0f;
  }
}

kernel void bank_multiply_kernel(constant MetalBankMulParams& p [[buffer(0)]],
                                 device const float* x [[buffer(1)]],
                                 device const float* h [[buffer(2)]],
                                 device float* y [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long k = i % p.n_fft;
  const long c = (i / p.n_fft) % p.n_ch;
  const long t = i / (p.n_fft * p.n_ch);
  const float a = x[2 * (c * p.n_fft + k)];
  const float b = x[2 * (c * p.n_fft + k) + 1];
  const float hr = h[2 * (t * p.n_fft + k)];
  const float hi = h[2 * (t * p.n_fft + k) + 1];
  y[2 * i] = a * hr - b * hi;
  y[2 * i + 1] = a * hi + b * hr;
}

kernel void bank_crop_kernel(constant MetalBankCropParams& p [[buffer(0)]],
                             device const float* y [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long k = i % p.n;
  const long r = i / p.n;
  out[2 * i] = y[2 * (r * p.n_fft + k)] * p.scale;
  out[2 * i + 1] = y[2 * (r * p.n_fft + k) + 1] * p.scale;
}

kernel void bank_fill_kernel(constant MetalBankFillParams& p [[buffer(0)]],
                             device float* v [[buffer(1)]],
                             device int* w [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  v[i] = p.value;
  if (p.has_which != 0) w[i] = -1;
}

kernel void bank_bp_row_kernel(constant MetalBankBpRowParams& p [[buffer(0)]],
                               device const MetalLiveBpGroup* groups [[buffer(1)]],
                               device const MetalLiveBpRecord* records [[buffer(2)]],
                               device const float* samples [[buffer(3)]],
                               device const ds_float* start_times [[buffer(4)]],
                               device const ds_vec3* dirs [[buffer(5)]],
                               device const ds_float* ranges [[buffer(6)]],
                               device const long* first [[buffer(7)]],
                               device float* pwr [[buffer(8)]],
                               device float* best [[buffer(9)]],
                               device int* which [[buffer(10)]],
                               uint gid [[thread_position_in_grid]]) {
  const long ip = long(gid);
  if (ip >= p.n_pts) return;

  const long b = ip / p.stride;
  const long q = ip % p.stride;
  const long f = first[b];
  const long t_lo = max(f - p.h0, 0L);
  const long t_end = min(f + p.per_beam - p.h0, p.hc);
  if (t_lo >= t_end) return;

  const MetalLiveBpGroup g = groups[0];
  const ds_vec3 x = ds_vec3_add(p.origin, ds_vec3_scale(dirs[b], ranges[q]));
  const float c_sound = ds_to_float(g.ds.sound_speed);
  const float kFovMargin = 1.0e-3f;

  if (p.fov_factor > 0.0f && g.n_records > 0) {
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
      const float margin = asin(ratio) + g.turn_rate * flight + kFovMargin;
      device const MetalLiveBpRecord& e0 = records[g.first_record];
      const float inv_d = 1.0f / dist;
      if (!live_in_fov_margin(e0.bx, e0.by, e0.bz, e0.ax, e0.ay, e0.az, e0.ex, e0.ey, e0.ez,
                              e0.bw_az, e0.bw_el, wbx * inv_d, wby * inv_d, wbz * inv_d,
                              p.fov_factor, margin)) {
        if (p.fuse_max != 0 && 0.0f > best[ip]) {
          best[ip] = 0.0f;
          which[ip] = int(p.h0 + t_lo);
        }
        return;
      }
    }
  }

  const DsRefDelay ref = ds_reference_delay_core(g.ds, x, p.stop_and_hop != 0, nullptr, 0);
  if (!ds_isfinite(ref.tau)) {
    if (p.fuse_max != 0 && 0.0f > best[ip]) {
      best[ip] = 0.0f;
      which[ip] = int(p.h0 + t_lo);
    }
    return;
  }

  float tx_gain = 1.0f;
  if (p.fov_factor > 0.0f || p.directivity_weight != 0) {
    float tdx = 0.0f, tdy = 0.0f, tdz = 0.0f;
    if (g.ds.tx_plane_wave != 0) {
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
        !live_in_fov(g.tx_bx, g.tx_by, g.tx_bz, g.tx_ax, g.tx_ay, g.tx_az,
                     g.tx_ex, g.tx_ey, g.tx_ez, g.tx_bw_az, g.tx_bw_el,
                     tdx, tdy, tdz, p.fov_factor)) {
      if (p.fuse_max != 0 && 0.0f > best[ip]) {
        best[ip] = 0.0f;
        which[ip] = int(p.h0 + t_lo);
      }
      return;
    }
    if (p.directivity_weight != 0) {
      tx_gain = live_directivity(g.tx_bx, g.tx_by, g.tx_bz, g.tx_ax, g.tx_ay, g.tx_az,
                                 g.tx_ex, g.tx_ey, g.tx_ez, g.tx_bw_az, g.tx_bw_el,
                                 tdx, tdy, tdz);
    }
  }

  const float two_pi = 6.2831853f;
  const float fs = ds_to_float(g.ds.sample_rate);
  const float fc = ds_to_float(g.ds.carrier);
  const float r_ref = ds_to_float(ref.r_rx);
  const float r_tx_f = ds_to_float(ref.r_tx);
  float top = p.fuse_max != 0 ? best[ip] : 0.0f;
  int win = p.fuse_max != 0 ? which[ip] : -1;

  const int kTile = 8;
  for (long t_base = t_lo; t_base < t_end; t_base += kTile) {
    const int count = int(min(t_end - t_base, long(kTile)));
    long n0_base = 0;
    int dn0[8];
    float frac0[8];
    float acc_re[8];
    float acc_im[8];
    for (int m = 0; m < kTile; ++m) {
      acc_re[m] = 0.0f;
      acc_im[m] = 0.0f;
      dn0[m] = 0;
      frac0[m] = 0.0f;
      if (m < count) {
        const ds_float s = ds_mul(ds_sub(ref.tau, start_times[p.h0 + t_base + m]), g.ds.sample_rate);
        float f_rem = 0.0f;
        const long n0_m = ds_floor_int64(s, f_rem);
        if (m == 0) n0_base = n0_m;
        dn0[m] = int(n0_m - n0_base);
        frac0[m] = f_rem;
      }
    }

    for (long ir = 0; ir < g.n_records; ++ir) {
      device const MetalLiveBpRecord& e = records[g.first_record + ir];
      const float tpx = ref.wx - e.dx;
      const float tpy = ref.wy - e.dy;
      const float tpz = ref.wz - e.dz;
      const float r_elem = sqrt(tpx * tpx + tpy * tpy + tpz * tpz);
      const float denom = r_elem + r_ref;
      const float d2 = e.dx * e.dx + e.dy * e.dy + e.dz * e.dz;
      const float wd = ref.wx * e.dx + ref.wy * e.dy + ref.wz * e.dz;
      const float dr = denom > 1.0e-12f ? (d2 - 2.0f * wd) / denom : 0.0f;
      const float range_rate = r_elem > 1.0e-12f
                                   ? -(tpx * ref.vx + tpy * ref.vy + tpz * ref.vz) / r_elem
                                   : 0.0f;
      const float c_eff = c_sound - range_rate;
      const float dtau = fabs(c_eff) > 1.0e-6f ? dr / c_eff : 0.0f;

      float wgt = e.weight * tx_gain;
      if (p.fov_factor > 0.0f || p.directivity_weight != 0) {
        const float inv_re = r_elem > 1.0e-12f ? (1.0f / r_elem) : 0.0f;
        const float dx = r_elem > 1.0e-12f ? tpx * inv_re : e.bx;
        const float dy = r_elem > 1.0e-12f ? tpy * inv_re : e.by;
        const float dz = r_elem > 1.0e-12f ? tpz * inv_re : e.bz;
        if (p.fov_factor > 0.0f && r_elem > 1.0e-12f &&
            !live_in_fov(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                        e.bw_az, e.bw_el, dx, dy, dz, p.fov_factor)) {
          continue;
        }
        if (p.directivity_weight != 0 && r_elem > 1.0e-12f) {
          wgt *= live_directivity(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                                  e.bw_az, e.bw_el, dx, dy, dz);
        }
      }
      if (p.spreading == 1) {
        wgt *= sqrt(max(r_tx_f * r_elem, 0.0f));
      } else if (p.spreading == 2) {
        wgt *= r_tx_f * r_elem;
      }

      const float dtau_fs = dtau * fs;
      if (!isfinite(dtau_fs)) continue;
      float cs = 1.0f, sn = 0.0f;
      if (fc != 0.0f) {
        float cyc = ref.phase0 + fc * dtau;
        cyc -= floor(cyc);
        cs = cos(two_pi * cyc);
        sn = sin(two_pi * cyc);
      }

      device const float* s_row = samples + 2 * ((p.row_ch_offset + ir) * g.n_samples);
      const long t_stride = 2 * p.total_ch * g.n_samples;
      for (int m = 0; m < kTile; ++m) {
        if (m < count) {
          const float pos = frac0[m] + dtau_fs;
          if (isfinite(pos)) {
            const float pos_floor = floor(pos);
            const long n_idx = n0_base + long(dn0[m]) + long(pos_floor);
            const float frac = pos - pos_floor;
            if (frac >= 0.0f && frac <= 1.0f) {
              device const float* s = s_row + (t_base + m) * t_stride;
              float re = 0.0f, im = 0.0f;
              bool ok = false;
              if (p.interp == 0) {
                const long idx = frac >= 0.5f ? n_idx + 1L : n_idx;
                if (idx >= 0L && idx < g.n_samples) {
                  re = s[2 * idx];
                  im = s[2 * idx + 1];
                  ok = true;
                }
              } else if (n_idx >= 0L && n_idx + 1L < g.n_samples) {
                const float a = 1.0f - frac;
                re = a * s[2 * n_idx] + frac * s[2 * n_idx + 2];
                im = a * s[2 * n_idx + 1] + frac * s[2 * n_idx + 3];
                ok = true;
              }
              if (ok) {
                if (fc != 0.0f) {
                  const float rr = re * cs - im * sn;
                  im = re * sn + im * cs;
                  re = rr;
                }
                acc_re[m] += wgt * re;
                acc_im[m] += wgt * im;
              }
            }
          }
        }
      }
    }

    for (int m = 0; m < kTile; ++m) {
      if (m < count) {
        const float p_val = acc_re[m] * acc_re[m] + acc_im[m] * acc_im[m];
        if (p.fuse_max != 0) {
          if (p_val > top) {
            top = p_val;
            win = int(p.h0 + t_base + m);
          }
        } else {
          const long idx = (t_base + m) * p.n_pts + ip;
          if (p.accumulate_row != 0) pwr[idx] += p_val;
          else pwr[idx] = p_val;
        }
      }
    }
  }

  if (p.fuse_max != 0) {
    best[ip] = top;
    which[ip] = win;
  }
}

kernel void bank_fold_max_kernel(constant MetalBankFoldMaxParams& p [[buffer(0)]],
                                 device const float* pwr [[buffer(1)]],
                                 device const long* first [[buffer(2)]],
                                 device float* best [[buffer(3)]],
                                 device int* which [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.n_points) return;
  const long f = first[i / p.stride];
  for (long t = 0; t < p.hc; ++t) {
    const long h = p.h0 + t;
    if (h < f || h >= f + p.per_beam) continue;
    const float pv = pwr[t * p.n_points + i];
    if (pv > best[i]) {
      best[i] = pv;
      which[i] = int(h);
    }
  }
}

kernel void bank_cell_mean_kernel(constant MetalBankCellMeanParams& p [[buffer(0)]],
                                  device const float* pwr [[buffer(1)]],
                                  device float* cells [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long j = i % p.kept;
  const long r = i / p.kept;
  const long base = r * p.stride + (p.skip + j) * p.k;
  ds_float sum = {0.0f, 0.0f};
  for (long q = 0; q < p.k; ++q) sum = ds_add(sum, ds_from_float(pwr[base + q]));
  cells[i] = ds_to_float(ds_div(sum, live_long_to_ds(p.k)));
}

kernel void bank_norm_fold_kernel(constant MetalBankNormFoldParams& p [[buffer(0)]],
                                  device const float* pwr [[buffer(1)]],
                                  device const ds_float* level [[buffer(2)]],
                                  device const float* cells [[buffer(3)]],
                                  device const long* first [[buffer(4)]],
                                  device float* ratio [[buffer(5)]],
                                  device float* cell_ratio [[buffer(6)]],
                                  device ds_float* reference [[buffer(7)]],
                                  device int* which [[buffer(8)]],
                                  uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long b = i / p.kept;
  const long j = i % p.kept;
  const long f = first[b];
  const long cell = b * p.n_cells + p.skip + j;
  for (long t = 0; t < p.hc; ++t) {
    const long h = p.h0 + t;
    if (h < f || h >= f + p.per_beam) continue;
    const long at = (t * p.n_b + b) * p.kept + j;
    const ds_float lev = level[at];
    const ds_float flr = live_floor_min_ds(lev);
    if (h == f + (p.per_beam - 1L) / 2L) reference[cell] = lev;
    const float c = ds_to_float(ds_div(ds_from_float(cells[at]), flr));
    if (c > cell_ratio[cell]) cell_ratio[cell] = c;
    for (long q = 0; q < p.k; ++q) {
      const long idx = b * p.stride + (p.skip + j) * p.k + q;
      const float r = ds_to_float(ds_div(ds_from_float(pwr[t * p.n_b * p.stride + idx]), flr));
      if (r > ratio[idx]) {
        ratio[idx] = r;
        which[idx] = int(h);
      }
    }
  }
}

kernel void bank_cells_of_max_kernel(constant MetalBankCellsMaxParams& p [[buffer(0)]],
                                     device const float* best [[buffer(1)]],
                                     device float* cells [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long b = i / p.n_cells;
  const long j = i % p.n_cells;
  ds_float sum = {0.0f, 0.0f};
  for (long q = 0; q < p.k; ++q) sum = ds_add(sum, ds_from_float(best[b * p.stride + j * p.k + q]));
  cells[i] = ds_to_float(ds_div(sum, live_long_to_ds(p.k)));
}

kernel void bank_norm_map_kernel(constant MetalBankNormMapParams& p [[buffer(0)]],
                                 device float* fine [[buffer(1)]],
                                 device const float* cell_ratio [[buffer(2)]],
                                 device const ds_float* reference [[buffer(3)]],
                                 device float* cells [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long b = i / p.n_cells;
  const long j = i % p.n_cells;
  device float* row = fine + b * p.stride + j * p.k;
  if (j < p.skip) {
    cells[i] = 0.0f;
    for (long q = 0; q < p.k; ++q) row[q] = 0.0f;
    return;
  }
  const ds_float ref = reference[i];
  const float cr = max(cell_ratio[i], 0.0f);
  cells[i] = ds_to_float(ds_mul_f(ref, cr));
  for (long q = 0; q < p.k; ++q) {
    const float r = max(row[q], 0.0f);
    row[q] = ds_to_float(ds_mul_f(ref, r));
  }
}

kernel void bank_slice_float_kernel(constant MetalBankSliceParams& p [[buffer(0)]],
                                    device const float* src [[buffer(1)]],
                                    device float* dst [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long b = i / p.kept;
  const long j = i % p.kept;
  dst[i] = src[b * p.src_cols + p.skip + j];
}

kernel void bank_slice_ds_kernel(constant MetalBankSliceParams& p [[buffer(0)]],
                                 device const ds_float* src [[buffer(1)]],
                                 device ds_float* dst [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long b = i / p.kept;
  const long j = i % p.kept;
  dst[i] = src[b * p.src_cols + p.skip + j];
}

// --- Tone Doppler Bank Kernels ----------------------------------------------

struct MetalToneCutParams {
  long N;
  long M;
  long h;
  long shift;
  long total_items;
  long pad0;
};

struct MetalToneScaleParams {
  long total_items;
  float scale;
  float pad0;
};

struct MetalToneBankParams {
  long M;
  long L;
  long H;
  long J;
  long NL;
  long total_items;
  ds_float gain_factor;
};

struct MetalToneCfarParams {
  long J;
  long NL;
  long guard;
  long train;
  long total_items;
  long pad0;
};

struct MetalToneLeakParams {
  long J;
  long NL;
  long total_items;
  float margin;
  float pad0;
};

kernel void tone_cut_kernel(constant MetalToneCutParams& p [[buffer(0)]],
                            device const float* spec [[buffer(1)]],
                            device float* dec [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long m = i % p.M;
  const long b = i / p.M;
  long q = 0;
  if (m <= p.h) {
    q = m;
  } else if (m >= p.M - p.h) {
    q = m - p.M;
  } else {
    dec[2 * i] = 0.0f;
    dec[2 * i + 1] = 0.0f;
    return;
  }
  const long src = ((p.shift + q) % p.N + p.N) % p.N;
  dec[2 * i] = spec[2 * (b * p.N + src)];
  dec[2 * i + 1] = spec[2 * (b * p.N + src) + 1];
}

kernel void tone_scale_kernel(constant MetalToneScaleParams& p [[buffer(0)]],
                              device float* x [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  x[i] = x[i] * p.scale;
}

kernel void tone_bank_kernel(constant MetalToneBankParams& p [[buffer(0)]],
                             device const float* dec [[buffer(1)]],
                             device const ds_float* phasor [[buffer(2)]],
                             device const long* first [[buffer(3)]],
                             device float* power [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long l = i % p.NL;
  const long j = (i / p.NL) % p.J;
  const long b = i / (p.NL * p.J);
  const long k = first[b] + j;
  device const float* z = dec + 2 * (b * p.M + l * p.H);
  device const ds_float* ph = phasor + 2 * k * p.L;

  ds_float ar = {0.0f, 0.0f};
  ds_float ai = {0.0f, 0.0f};
  for (long m = 0; m < p.L; ++m) {
    const float zr = z[2 * m], zi = z[2 * m + 1];
    const ds_float pr = ph[2 * m], pi = ph[2 * m + 1];
    ar = ds_add(ar, ds_sub(ds_mul_f(pr, zr), ds_mul_f(pi, zi)));
    ai = ds_add(ai, ds_add(ds_mul_f(pi, zr), ds_mul_f(pr, zi)));
  }
  const ds_float mag2 = ds_add(ds_mul(ar, ar), ds_mul(ai, ai));
  power[i] = ds_to_float(ds_mul(mag2, p.gain_factor));
}

kernel void tone_cfar_kernel(constant MetalToneCfarParams& p [[buffer(0)]],
                             device const float* power [[buffer(1)]],
                             device const uchar* notched [[buffer(2)]],
                             device const ds_float* factor [[buffer(3)]],
                             device float* ratio [[buffer(4)]],
                             device uchar* flag [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long l = i % p.NL;
  const long j = (i / p.NL) % p.J;
  const long b = i / (p.NL * p.J);
  ratio[i] = 0.0f;
  flag[i] = uchar(0);
  if (notched[b * p.J + j] != uchar(0)) return;

  ds_float sum = {0.0f, 0.0f};
  long count = 0;
  for (long d = p.guard + 1L; d <= p.guard + p.train; ++d) {
    for (int side = 0; side < 2; ++side) {
      const long q = side == 0 ? j - d : j + d;
      if (q < 0L || q >= p.J || notched[b * p.J + q] != uchar(0)) continue;
      sum = ds_add(sum, ds_from_float(power[(b * p.J + q) * p.NL + l]));
      ++count;
    }
  }
  if (count == 0L || !(ds_to_float(sum) > 0.0f)) return;
  const ds_float mean = ds_div(sum, live_long_to_ds(count));
  const ds_float x = ds_div(ds_from_float(power[i]), mean);
  ratio[i] = ds_to_float(x);
  flag[i] = ds_cmp(x, factor[count]) > 0 ? uchar(1) : uchar(0);
}

kernel void tone_leak_kernel(constant MetalToneLeakParams& p [[buffer(0)]],
                             device const float* power [[buffer(1)]],
                             device const float* ratio [[buffer(2)]],
                             device const uchar* notched [[buffer(3)]],
                             device const float* env [[buffer(4)]],
                             device uchar* flag [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items || flag[i] == uchar(0)) return;
  const long l = i % p.NL;
  const long j = (i / p.NL) % p.J;
  const long b = i / (p.NL * p.J);
  const float me = power[i];
  float leak = 0.0f;
  for (long q = 0; q < p.J; ++q) {
    if (q == j) continue;
    const long at = (b * p.J + q) * p.NL + l;
    const bool source = notched[b * p.J + q] != uchar(0) || ratio[at] > 0.0f;
    if (!source) continue;
    const float other = power[at];
    if (other <= me) continue;
    const long d = q > j ? (q - j) : (j - q);
    leak = max(leak, other * env[d]);
  }
  flag[i] = me > p.margin * leak ? uchar(1) : uchar(0);
}

// ============================================================================
// 3. Far-field Beamformer, Sub-band MVDR, and Range-Bearing Power Kernels
// ============================================================================

struct MetalFarfieldParams {
  long n;
  long n_el;
  long total_items;
  ds_float df;
  ds_float fc;
  float scale;
  float pad0;
};

struct MetalMvdrBandParams {
  long n;
  long n_el;
  long total_items;
  float scale;
  float pad0;
};

struct MetalMvdrTransposeParams {
  long n;
  long n_el;
  long total_items;
  long pad0;
};

struct MetalMvdrOuterParams {
  long n;
  long n_el;
  long n_blocks;
  long block;
  long total_items;
  long pad0;
};

struct MetalMvdrTotalParams {
  long n_el;
  long n_blocks;
  long total_items;
  long pad0;
};

struct MetalMvdrFactorParams {
  long n;
  long n_el;
  long n_blocks;
  long block;
  long guard_blocks;
  long total_items;
  ds_float loading;
};

struct MetalMvdrSteerParams {
  long n_el;
  long n_b;
  long total_items;
  long pad0;
};

struct MetalMvdrSolveParams {
  long n_el;
  long n_blocks;
  long n_b;
  long total_items;
};

struct MetalMvdrApplyParams {
  long n;
  long n_el;
  long n_blocks;
  long n_b;
  long n_sub;
  long block;
  long total_items;
  long pad0;
};

struct MetalComplexPowerParams {
  long total_items;
  long pad0;
};

kernel void farfield_sum_kernel(constant MetalFarfieldParams& p [[buffer(0)]],
                                device const float* x [[buffer(1)]],
                                device const float* w [[buffer(2)]],
                                device const ds_float* tau [[buffer(3)]],
                                device float* out [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long b = i / p.n;
  const long k = i % p.n;
  const long signed_k = k < (p.n + 1L) / 2L ? k : (k - p.n);
  const ds_float f = ds_add(p.fc, ds_mul(live_long_to_ds(signed_k), p.df));
  device const ds_float* t = tau + b * p.n_el;

  float re = 0.0f, im = 0.0f;
  for (long e = 0; e < p.n_el; ++e) {
    const float frac = ds_frac_cycles_f(f, ds_neg(t[e]));
    const float angle = 6.283185307f * frac;
    const float c = cos(angle), s = sin(angle);
    const float xr = w[e] * x[2 * (e * p.n + k)];
    const float xi = w[e] * x[2 * (e * p.n + k) + 1];
    re += xr * c - xi * s;
    im += xr * s + xi * c;
  }
  out[2 * i] = re * p.scale;
  out[2 * i + 1] = im * p.scale;
}

kernel void mvdr_band_kernel(constant MetalMvdrBandParams& p [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device const int* band [[buffer(2)]],
                             device const int* sub [[buffer(3)]],
                             device float* y [[buffer(4)]],
                             device const float* weight [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long k = i % p.n;
  const long c = (i / p.n) % p.n_el;
  const long s = i / (p.n * p.n_el);
  // The bin's share of this sub-band (beamform_kernel.hpp MvdrBandKernel the same).
  const float share = band[k] < 0 ? 0.0f : (band[k] == sub[s] ? weight[k] : (band[k] + 1 == sub[s] ? 1.0f - weight[k] : 0.0f));
  if (share > 0.0f) {
    y[2 * i] = x[2 * (c * p.n + k)] * (p.scale * share);
    y[2 * i + 1] = x[2 * (c * p.n + k) + 1] * (p.scale * share);
  } else {
    y[2 * i] = 0.0f;
    y[2 * i + 1] = 0.0f;
  }
}

kernel void mvdr_transpose_kernel(constant MetalMvdrTransposeParams& p [[buffer(0)]],
                                  device const float* y [[buffer(1)]],
                                  device float* xt [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long e = i % p.n_el;
  const long t = (i / p.n_el) % p.n;
  const long s = i / (p.n * p.n_el);
  const long src = (s * p.n_el + e) * p.n + t;
  xt[2 * i] = y[2 * src];
  xt[2 * i + 1] = y[2 * src + 1];
}

kernel void mvdr_outer_kernel(constant MetalMvdrOuterParams& p [[buffer(0)]],
                              device const float* xt [[buffer(1)]],
                              device ds_float* outer [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  if (index >= p.total_items) return;
  const long q = index % p.n_el;
  const long row_p = (index / p.n_el) % p.n_el;
  if (q > row_p) return;
  const long blk = (index / (p.n_el * p.n_el)) % p.n_blocks;
  const long s = index / (p.n_el * p.n_el * p.n_blocks);
  const long t0 = blk * p.block;
  const long t1 = min(t0 + p.block, p.n);
  device const float* row = xt + 2 * (s * p.n + t0) * p.n_el;

  ds_float re = {0.0f, 0.0f};
  ds_float im = {0.0f, 0.0f};
  for (long t = t0; t < t1; ++t, row += 2 * p.n_el) {
    const float ar = row[2 * row_p], ai = row[2 * row_p + 1];
    const float br = row[2 * q], bi = row[2 * q + 1];
    re = ds_add(re, ds_add(two_prod(ar, br), two_prod(ai, bi)));
    im = ds_add(im, ds_sub(two_prod(ai, br), two_prod(ar, bi)));
  }
  outer[2 * index] = re;
  outer[2 * index + 1] = im;
}

kernel void mvdr_total_kernel(constant MetalMvdrTotalParams& p [[buffer(0)]],
                              device const ds_float* outer [[buffer(1)]],
                              device ds_float* total [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  if (index >= p.total_items) return;
  const long q = index % p.n_el;
  const long row_p = (index / p.n_el) % p.n_el;
  if (q > row_p) return;
  const long s = index / (p.n_el * p.n_el);
  const long at = row_p * p.n_el + q;
  ds_float re = {0.0f, 0.0f};
  ds_float im = {0.0f, 0.0f};
  for (long i = 0; i < p.n_blocks; ++i) {
    device const ds_float* m = outer + 2 * ((s * p.n_blocks + i) * p.n_el * p.n_el + at);
    re = ds_add(re, m[0]);
    im = ds_add(im, m[1]);
  }
  total[2 * index] = re;
  total[2 * index + 1] = im;
}

kernel void mvdr_factor_kernel(constant MetalMvdrFactorParams& p [[buffer(0)]],
                               device const ds_float* outer [[buffer(1)]],
                               device const ds_float* total [[buffer(2)]],
                               device ds_float* r [[buffer(3)]],
                               device int* status [[buffer(4)]],
                               device const ds_float* least [[buffer(5)]],
                               uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  if (index >= p.total_items) return;
  const long i = index % p.n_blocks;
  const long s = index / p.n_blocks;
  const long nn = p.n_el * p.n_el;
  const long j0 = max(i - p.guard_blocks, 0L);
  const long j1 = min(i + p.guard_blocks + 1L, p.n_blocks);
  long count = p.n;
  for (long j = j0; j < j1; ++j) count -= ((j + 1L) * p.block <= p.n ? p.block : (p.n - j * p.block));
  device const ds_float* tot = total + 2 * s * nn;
  device const ds_float* o = outer + 2 * s * p.n_blocks * nn;
  device ds_float* m = r + 2 * index * nn;
  const ds_float inv = ds_div(ds_float{1.0f, 0.0f}, live_long_to_ds(max(count, 1L)));

  ds_float trace = {0.0f, 0.0f};
  for (long row_p = 0; row_p < p.n_el; ++row_p) {
    for (long q = 0; q <= row_p; ++q) {
      const long at = 2 * (row_p * p.n_el + q);
      ds_float re = tot[at], im = tot[at + 1];
      for (long j = j0; j < j1; ++j) {
        re = ds_sub(re, o[2 * j * nn + at]);
        im = ds_sub(im, o[2 * j * nn + at + 1]);
      }
      m[at] = ds_mul(re, inv);
      m[at + 1] = row_p == q ? ds_float{0.0f, 0.0f} : ds_mul(im, inv);
    }
    trace = ds_add(trace, m[2 * (row_p * p.n_el + row_p)]);
  }
  const ds_float by_power = ds_mul(p.loading, ds_div(trace, live_long_to_ds(p.n_el)));
  // At least noise_loading times the sub-band's noise floor (beamform_kernel.hpp MvdrFactorKernel the same).
  const ds_float floor_s = least[s];
  const ds_float load = (by_power.hi > floor_s.hi || (by_power.hi == floor_s.hi && by_power.lo >= floor_s.lo)) ? by_power : floor_s;
  for (long row_p = 0; row_p < p.n_el; ++row_p) {
    const long at = 2 * (row_p * p.n_el + row_p);
    m[at] = ds_add(m[at], load);
  }
  for (long j = 0; j < p.n_el; ++j) {
    ds_float d = m[2 * (j * p.n_el + j)];
    for (long k = 0; k < j; ++k) {
      const ds_float lr = m[2 * (j * p.n_el + k)];
      const ds_float li = m[2 * (j * p.n_el + k) + 1];
      d = ds_sub(d, ds_add(ds_mul(lr, lr), ds_mul(li, li)));
    }
    if (!(ds_to_float(d) > 0.0f) || !ds_isfinite(d)) {
      status[index] = 1;
      return;
    }
    const ds_float diag = ds_sqrt(d);
    m[2 * (j * p.n_el + j)] = diag;
    m[2 * (j * p.n_el + j) + 1] = {0.0f, 0.0f};
    for (long row_p = j + 1L; row_p < p.n_el; ++row_p) {
      ds_float re = m[2 * (row_p * p.n_el + j)];
      ds_float im = m[2 * (row_p * p.n_el + j) + 1];
      for (long k = 0; k < j; ++k) {
        const ds_float ar = m[2 * (row_p * p.n_el + k)], ai = m[2 * (row_p * p.n_el + k) + 1];
        const ds_float br = m[2 * (j * p.n_el + k)], bi = m[2 * (j * p.n_el + k) + 1];
        re = ds_sub(re, ds_add(ds_mul(ar, br), ds_mul(ai, bi)));
        im = ds_sub(im, ds_sub(ds_mul(ai, br), ds_mul(ar, bi)));
      }
      m[2 * (row_p * p.n_el + j)] = ds_div(re, diag);
      m[2 * (row_p * p.n_el + j) + 1] = ds_div(im, diag);
    }
  }
  status[index] = 0;
}

kernel void mvdr_steer_kernel(constant MetalMvdrSteerParams& p [[buffer(0)]],
                              device const ds_float* tau [[buffer(1)]],
                              device const ds_float* f_abs [[buffer(2)]],
                              device ds_float* a [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  if (index >= p.total_items) return;
  const long s = index / (p.n_b * p.n_el);
  const ds_float turns = ds_frac_cycles(f_abs[s], tau[index % (p.n_b * p.n_el)]);
  const ds_float kTwoPi = {6.283185482e+00f, -1.748455531e-07f};
  ds_float sn, cs;
  ds_sincos(ds_mul(kTwoPi, turns), sn, cs);
  a[2 * index] = cs;
  a[2 * index + 1] = sn;
}

kernel void mvdr_solve_kernel(constant MetalMvdrSolveParams& p [[buffer(0)]],
                              device const ds_float* r [[buffer(1)]],
                              device const int* status [[buffer(2)]],
                              device const ds_float* a [[buffer(3)]],
                              device ds_float* work [[buffer(4)]],
                              device float* coeff [[buffer(5)]],
                              device int* singular [[buffer(6)]],
                              uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  if (index >= p.total_items) return;
  const long b = index % p.n_b;
  const long si = index / p.n_b;
  const long s = si / p.n_blocks;
  device float* cf = coeff + 2 * index * p.n_el;
  if (status[si] != 0) {
    for (long e = 0; e < 2 * p.n_el; ++e) cf[e] = 0.0f;
    singular[index] = 0;
    return;
  }
  device const ds_float* l = r + 2 * si * p.n_el * p.n_el;
  device const ds_float* av = a + 2 * (s * p.n_b + b) * p.n_el;
  device ds_float* z = work + 2 * index * p.n_el;

  for (long e = 0; e < p.n_el; ++e) {
    ds_float re = av[2 * e], im = av[2 * e + 1];
    for (long j = 0; j < e; ++j) {
      const ds_float lr = l[2 * (e * p.n_el + j)], li = l[2 * (e * p.n_el + j) + 1];
      re = ds_sub(re, ds_sub(ds_mul(lr, z[2 * j]), ds_mul(li, z[2 * j + 1])));
      im = ds_sub(im, ds_add(ds_mul(lr, z[2 * j + 1]), ds_mul(li, z[2 * j])));
    }
    const ds_float d = l[2 * (e * p.n_el + e)];
    z[2 * e] = ds_div(re, d);
    z[2 * e + 1] = ds_div(im, d);
  }
  for (long e = p.n_el - 1L; e >= 0L; --e) {
    ds_float re = z[2 * e], im = z[2 * e + 1];
    for (long j = e + 1L; j < p.n_el; ++j) {
      const ds_float lr = l[2 * (j * p.n_el + e)], li = ds_neg(l[2 * (j * p.n_el + e) + 1]);
      re = ds_sub(re, ds_sub(ds_mul(lr, z[2 * j]), ds_mul(li, z[2 * j + 1])));
      im = ds_sub(im, ds_add(ds_mul(lr, z[2 * j + 1]), ds_mul(li, z[2 * j])));
    }
    const ds_float d = l[2 * (e * p.n_el + e)];
    z[2 * e] = ds_div(re, d);
    z[2 * e + 1] = ds_div(im, d);
  }
  ds_float gr = {0.0f, 0.0f}, gi = {0.0f, 0.0f};
  for (long e = 0; e < p.n_el; ++e) {
    const ds_float ar = av[2 * e], ai = av[2 * e + 1];
    gr = ds_add(gr, ds_add(ds_mul(ar, z[2 * e]), ds_mul(ai, z[2 * e + 1])));
    gi = ds_add(gi, ds_sub(ds_mul(ar, z[2 * e + 1]), ds_mul(ai, z[2 * e])));
  }
  const ds_float g2 = ds_add(ds_mul(gr, gr), ds_mul(gi, gi));
  if (!(ds_to_float(g2) > 0.0f) || !ds_isfinite(g2)) {
    for (long e = 0; e < 2 * p.n_el; ++e) cf[e] = 0.0f;
    singular[index] = 1;
    return;
  }
  const ds_float scale = ds_div(live_long_to_ds(p.n_el), g2);
  for (long e = 0; e < p.n_el; ++e) {
    const ds_float qr = ds_add(ds_mul(z[2 * e], gr), ds_mul(z[2 * e + 1], gi));
    const ds_float qi = ds_sub(ds_mul(z[2 * e + 1], gr), ds_mul(z[2 * e], gi));
    cf[2 * e] = ds_to_float(ds_mul(scale, qr));
    cf[2 * e + 1] = -ds_to_float(ds_mul(scale, qi));
  }
  singular[index] = 0;
}

kernel void mvdr_apply_kernel(constant MetalMvdrApplyParams& p [[buffer(0)]],
                              device const float* xt [[buffer(1)]],
                              device const float* coeff [[buffer(2)]],
                              device float* out [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  if (index >= p.total_items) return;
  const long kGroup = 8L;
  const long t = index % p.n;
  const long b0 = (index / p.n) * kGroup;
  const long rows = min(kGroup, p.n_b - b0);
  const long i = t / p.block;
  float re[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float im[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (long s = 0; s < p.n_sub; ++s) {
    device const float* x = xt + 2 * (s * p.n + t) * p.n_el;
    device const float* c = coeff + 2 * ((s * p.n_blocks + i) * p.n_b + b0) * p.n_el;
    for (long g = 0; g < rows; ++g, c += 2 * p.n_el) {
      float ar = 0.0f, ai = 0.0f;
      for (long e = 0; e < p.n_el; ++e) {
        ar += c[2 * e] * x[2 * e] - c[2 * e + 1] * x[2 * e + 1];
        ai += c[2 * e] * x[2 * e + 1] + c[2 * e + 1] * x[2 * e];
      }
      re[g] += ar;
      im[g] += ai;
    }
  }
  for (long g = 0; g < rows; ++g) {
    out[2 * ((b0 + g) * p.n + t)] += re[g];
    out[2 * ((b0 + g) * p.n + t) + 1] += im[g];
  }
}

kernel void complex_to_power_kernel(constant MetalComplexPowerParams& p [[buffer(0)]],
                                    device const float* image [[buffer(1)]],
                                    device float* power [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const float re = image[2 * i];
  const float im = image[2 * i + 1];
  power[i] = re * re + im * im;
}

// ============================================================================
// 4. Sparse Bayesian Learning (SBL) DOA Kernels in 48-bit ds_float
// ============================================================================

struct MetalSblParams {
  long n;
  long m;
  long n_f;
  long n_active;
  long n_snapshots;
  long pad0;
};

kernel void sbl_cov_kernel(constant MetalSblParams& p [[buffer(0)]],
                           device const ds_float* a [[buffer(1)]],
                           device const ds_float* gamma [[buffer(2)]],
                           device const int* active [[buffer(3)]],
                           device const ds_float* sigma2 [[buffer(4)]],
                           device ds_float* cov [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  const long nn = p.n * p.n;
  if (index >= p.n_f * nn) return;
  const long f = index / nn;
  const long rest = index % nn;
  const long i = rest / p.n;
  const long j = rest % p.n;
  if (j > i) return;

  device const ds_float* af = a + 2 * f * p.m * p.n;
  ds_float re = (i == j) ? sigma2[f] : ds_float{0.0f, 0.0f};
  ds_float im = {0.0f, 0.0f};
  for (long k = 0; k < p.n_active; ++k) {
    const long col = long(active[k]);
    device const ds_float* v = af + 2 * col * p.n;
    const ds_float g = gamma[col];
    const ds_float ar = v[2 * i], ai = v[2 * i + 1];
    const ds_float br = v[2 * j], bi = v[2 * j + 1];
    re = ds_add(re, ds_mul(g, ds_add(ds_mul(ar, br), ds_mul(ai, bi))));
    im = ds_add(im, ds_mul(g, ds_sub(ds_mul(ai, br), ds_mul(ar, bi))));
  }
  device ds_float* out = cov + 2 * (f * nn + i * p.n + j);
  out[0] = re;
  out[1] = im;
}

kernel void sbl_factor_kernel(constant MetalSblParams& p [[buffer(0)]],
                              device ds_float* cov [[buffer(1)]],
                              device const ds_float* y [[buffer(2)]],
                              device ds_float* z [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
  const long f = long(gid);
  if (f >= p.n_f) return;
  device ds_float* c = cov + 2 * f * p.n * p.n;
  for (long j = 0; j < p.n; ++j) {
    ds_float d = c[2 * (j * p.n + j)];
    for (long k = 0; k < j; ++k) {
      device const ds_float* e = c + 2 * (j * p.n + k);
      d = ds_sub(d, ds_add(ds_mul(e[0], e[0]), ds_mul(e[1], e[1])));
    }
    const ds_float d_clamped = live_floor_min_ds(d);
    const ds_float diag = ds_sqrt(d_clamped);
    c[2 * (j * p.n + j)] = diag;
    c[2 * (j * p.n + j) + 1] = {0.0f, 0.0f};
    for (long i = j + 1L; i < p.n; ++i) {
      ds_float re = c[2 * (i * p.n + j)];
      ds_float im = c[2 * (i * p.n + j) + 1];
      for (long k = 0; k < j; ++k) {
        device const ds_float* cp = c + 2 * (i * p.n + k);
        device const ds_float* cq = c + 2 * (j * p.n + k);
        re = ds_sub(re, ds_add(ds_mul(cp[0], cq[0]), ds_mul(cp[1], cq[1])));
        im = ds_sub(im, ds_sub(ds_mul(cp[1], cq[0]), ds_mul(cp[0], cq[1])));
      }
      c[2 * (i * p.n + j)] = ds_div(re, diag);
      c[2 * (i * p.n + j) + 1] = ds_div(im, diag);
    }
  }
  for (long l = 0; l < p.n_snapshots; ++l) {
    device const ds_float* yl = y + 2 * (f * p.n_snapshots + l) * p.n;
    device ds_float* zl = z + 2 * (f * p.n_snapshots + l) * p.n;
    for (long i = 0; i < p.n; ++i) {
      ds_float re = yl[2 * i], im = yl[2 * i + 1];
      for (long k = 0; k < i; ++k) {
        device const ds_float* cp = c + 2 * (i * p.n + k);
        re = ds_sub(re, ds_sub(ds_mul(cp[0], zl[2 * k]), ds_mul(cp[1], zl[2 * k + 1])));
        im = ds_sub(im, ds_add(ds_mul(cp[0], zl[2 * k + 1]), ds_mul(cp[1], zl[2 * k])));
      }
      const ds_float diag = c[2 * (i * p.n + i)];
      zl[2 * i] = ds_div(re, diag);
      zl[2 * i + 1] = ds_div(im, diag);
    }
  }
}

kernel void sbl_update_kernel(constant MetalSblParams& p [[buffer(0)]],
                              device const ds_float* a [[buffer(1)]],
                              device const ds_float* cov [[buffer(2)]],
                              device const ds_float* z [[buffer(3)]],
                              device const int* active [[buffer(4)]],
                              device ds_float* num [[buffer(5)]],
                              device ds_float* den [[buffer(6)]],
                              uint gid [[thread_position_in_grid]]) {
  const long index = long(gid);
  if (index >= p.n_f * p.n_active) return;
  const long f = index / p.n_active;
  const long k = index % p.n_active;
  device const ds_float* v = a + 2 * (f * p.m + long(active[k])) * p.n;
  device const ds_float* c = cov + 2 * f * p.n * p.n;

  ds_float w[128];  // 2 * kSblMaxChannels (64)
  ds_float norm_sum = {0.0f, 0.0f};
  for (long i = 0; i < p.n; ++i) {
    ds_float re = v[2 * i], im = v[2 * i + 1];
    for (long q = 0; q < i; ++q) {
      device const ds_float* cp = c + 2 * (i * p.n + q);
      re = ds_sub(re, ds_sub(ds_mul(cp[0], w[2 * q]), ds_mul(cp[1], w[2 * q + 1])));
      im = ds_sub(im, ds_add(ds_mul(cp[0], w[2 * q + 1]), ds_mul(cp[1], w[2 * q])));
    }
    const ds_float diag = c[2 * (i * p.n + i)];
    w[2 * i] = ds_div(re, diag);
    w[2 * i + 1] = ds_div(im, diag);
    norm_sum = ds_add(norm_sum, ds_add(ds_mul(w[2 * i], w[2 * i]), ds_mul(w[2 * i + 1], w[2 * i + 1])));
  }

  ds_float sum = {0.0f, 0.0f};
  for (long l = 0; l < p.n_snapshots; ++l) {
    device const ds_float* zl = z + 2 * (f * p.n_snapshots + l) * p.n;
    ds_float re = {0.0f, 0.0f}, im = {0.0f, 0.0f};
    for (long i = 0; i < p.n; ++i) {
      re = ds_add(re, ds_add(ds_mul(w[2 * i], zl[2 * i]), ds_mul(w[2 * i + 1], zl[2 * i + 1])));
      im = ds_add(im, ds_sub(ds_mul(w[2 * i], zl[2 * i + 1]), ds_mul(w[2 * i + 1], zl[2 * i])));
    }
    sum = ds_add(sum, ds_add(ds_mul(re, re), ds_mul(im, im)));
  }
  num[index] = ds_div(sum, live_long_to_ds(p.n_snapshots));
  den[index] = norm_sum;
}

// ============================================================================
// 5. Resident Plain Backprojection Power & Cell Reduction (with SSP Profile)
// ============================================================================

struct MetalLiveBpRowParams {
  ds_vec3 origin;
  long n_points;
  long n_groups;
  long fine_stride;
  int stop_and_hop;
  int directivity_weight;
  int spreading;
  int profile;
  int accumulate_fine;
  int write_row_pwr;
  int write_fine;
  float fov_factor;
  float angle_margin;
  float pad0;
};

struct MetalLiveBpCellParams {
  long total_cells;
  long fine_stride;
  long n_cells;
  long k;
  long skip_cells;
  long kept_cells;
  int cell_peak;
  int accumulate;
  int has_kept_out;
  int pad0;
};

kernel void live_bp_row_power_kernel(constant MetalLiveBpRowParams& p [[buffer(0)]],
                                     device const MetalLiveBpGroup* groups [[buffer(1)]],
                                     device const MetalLiveBpRecord* records [[buffer(2)]],
                                     device const float* samples [[buffer(3)]],
                                     device const ds_vec3* dirs [[buffer(4)]],
                                     device const ds_float* ranges [[buffer(5)]],
                                     device float* row_pwr [[buffer(6)]],
                                     device float* fine_out [[buffer(7)]],
                                     constant DsProfileHeader& prof [[buffer(10)]],
                                     device const float* prof_excess [[buffer(11)]],
                                     device const float* prof_dsin [[buffer(12)]],
                                     uint gid [[thread_position_in_grid]]) {
  const long ip = long(gid);
  if (ip >= p.n_points) return;

  const long b = ip / p.fine_stride;
  const long s_idx = ip % p.fine_stride;
  const ds_vec3 x = ds_vec3_add(p.origin, ds_vec3_scale(dirs[b], ranges[s_idx]));

  float acc_re = 0.0f, acc_im = 0.0f;
  const float two_pi = 6.2831853f;
  const float kFovMargin = 1.0e-3f;

  for (long ig = 0; ig < p.n_groups; ++ig) {
    const MetalLiveBpGroup g = groups[ig];
    if (g.n_records <= 0L) continue;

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
        device const MetalLiveBpRecord& e0 = records[g.first_record];
        const float inv_d = 1.0f / dist;
        if (!live_in_fov_margin(e0.bx, e0.by, e0.bz, e0.ax, e0.ay, e0.az, e0.ex, e0.ey, e0.ez,
                                e0.bw_az, e0.bw_el, wbx * inv_d, wby * inv_d, wbz * inv_d,
                                p.fov_factor, margin)) {
          continue;
        }
      }
    }

    const DsRefDelay ref =
        p.profile != 0
            ? ds_reference_delay_profile_core(g.ds, prof, prof_excess, prof_dsin, x, p.stop_and_hop != 0, nullptr, 0)
            : ds_reference_delay_core(g.ds, x, p.stop_and_hop != 0, nullptr, 0);
    if (!ds_isfinite(ref.tau)) continue;
    const float c_elem = p.profile != 0 ? ref.c_rx : c_sound;

    float tx_gain = 1.0f;
    if (p.fov_factor > 0.0f || p.directivity_weight != 0) {
      float tdx = 0.0f, tdy = 0.0f, tdz = 0.0f;
      if (p.profile != 0) {
        tdx = ref.tdx;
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
          !live_in_fov(g.tx_bx, g.tx_by, g.tx_bz, g.tx_ax, g.tx_ay, g.tx_az,
                       g.tx_ex, g.tx_ey, g.tx_ez, g.tx_bw_az, g.tx_bw_el,
                       tdx, tdy, tdz, p.fov_factor)) {
        continue;
      }
      if (p.directivity_weight != 0) {
        tx_gain = live_directivity(g.tx_bx, g.tx_by, g.tx_bz, g.tx_ax, g.tx_ay, g.tx_az,
                                   g.tx_ex, g.tx_ey, g.tx_ez, g.tx_bw_az, g.tx_bw_el,
                                   tdx, tdy, tdz);
      }
    }

    const float fs = ds_to_float(g.ds.sample_rate);
    const float fc = ds_to_float(g.ds.carrier);
    const float r_tx_f = ds_to_float(ref.r_tx);
    float grp_re = 0.0f, grp_im = 0.0f;

    for (long ir = 0; ir < g.n_records; ++ir) {
      device const MetalLiveBpRecord& e = records[g.first_record + ir];
      float tpx = 0.0f, tpy = 0.0f, tpz = 0.0f, r_elem = 0.0f;
      const float dtau = ds_element_delay_f(ref, e.dx, e.dy, e.dz, c_elem, tpx, tpy, tpz, r_elem);

      float wgt = e.weight * tx_gain;
      if (p.fov_factor > 0.0f || p.directivity_weight != 0) {
        const float inv_re = r_elem > 1.0e-12f ? (1.0f / r_elem) : 0.0f;
        const float dx = r_elem > 1.0e-12f ? tpx * inv_re : e.bx;
        const float dy = r_elem > 1.0e-12f ? tpy * inv_re : e.by;
        const float dz = r_elem > 1.0e-12f ? tpz * inv_re : e.bz;
        if (p.fov_factor > 0.0f && r_elem > 1.0e-12f &&
            !live_in_fov(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
                        e.bw_az, e.bw_el, dx, dy, dz, p.fov_factor)) {
          continue;
        }
        if (p.directivity_weight != 0 && r_elem > 1.0e-12f) {
          wgt *= live_directivity(e.bx, e.by, e.bz, e.ax, e.ay, e.az, e.ex, e.ey, e.ez,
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
      if (!ds_element_split(ref, dtau, fs, fc, n, frac, cyc)) continue;
      if (!(frac >= 0.0f && frac <= 1.0f) || n < 0L || n + 1L >= g.n_samples) continue;

      device const float* smp = samples + 2L * (g.sample_offset + ir * g.n_samples);
      const float a = 1.0f - frac;
      float re = a * smp[2L * n] + frac * smp[2L * n + 2L];
      float im = a * smp[2L * n + 1L] + frac * smp[2L * n + 3L];

      if (fc != 0.0f) {
        cyc -= floor(cyc);
        const float cs = cos(two_pi * cyc), sn = sin(two_pi * cyc);
        const float rr = re * cs - im * sn;
        im = re * sn + im * cs;
        re = rr;
      }
      grp_re += wgt * re;
      grp_im += wgt * im;
    }

    acc_re += grp_re;
    acc_im += grp_im;
  }

  const float pwr = acc_re * acc_re + acc_im * acc_im;
  if (p.write_row_pwr != 0) row_pwr[ip] = pwr;
  if (p.write_fine != 0) fine_out[ip] = p.accumulate_fine != 0 ? (fine_out[ip] + pwr) : pwr;
}

kernel void live_bp_cell_reduce_kernel(constant MetalLiveBpCellParams& p [[buffer(0)]],
                                       device const float* row_pwr [[buffer(1)]],
                                       device float* full_cells [[buffer(2)]],
                                       device float* kept_out [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
  const long ic = long(gid);
  if (ic >= p.total_cells) return;

  const long b = ic / p.n_cells;
  const long j = ic % p.n_cells;
  device const float* src = row_pwr + b * p.fine_stride + j * p.k;

  ds_float sum = {0.0f, 0.0f};
  float top = 0.0f;
  for (long q = 0; q < p.k; ++q) {
    const float v = src[q];
    sum = ds_add(sum, ds_from_float(v));
    if (v > top) top = v;
  }
  const float val = p.cell_peak != 0 ? top : ds_to_float(ds_div(sum, live_long_to_ds(p.k)));
  const float next = p.accumulate != 0 ? (full_cells[ic] + val) : val;
  full_cells[ic] = next;
  if (p.has_kept_out != 0 && j >= p.skip_cells) {
    kept_out[b * p.kept_cells + (j - p.skip_cells)] = next;
  }
}
