// Metal 3 2-D cell-averaging CFAR along range on [n_rows (bearing), n_cols (range)] power maps.
// Training sums and threshold comparisons use 48-bit ds_float to match the host reference.
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"

using namespace metal;
using namespace sonar;

struct MetalCfarParams {
  long total_cells;
  long n_cols;
  int guard;
  int train;
  int has_ratio;
  int pad0;
};

kernel void cell_averaging_cfar_kernel(constant MetalCfarParams& p [[buffer(0)]],
                                       device const float* power [[buffer(1)]],
                                       device const ds_float* factor [[buffer(2)]],
                                       device uchar* detections [[buffer(3)]],
                                       device float* ratio [[buffer(4)]],
                                       uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_cells) return;

  const long col = i % p.n_cols;
  device const float* row = power + (i - col);
  const long lo0 = max(col - long(p.guard) - long(p.train), 0L);
  const long lo1 = max(col - long(p.guard), 0L);
  const long hi0 = min(col + long(p.guard) + 1L, p.n_cols);
  const long hi1 = min(col + long(p.guard) + 1L + long(p.train), p.n_cols);

  ds_float sum = {0.0f, 0.0f};
  for (long k = lo0; k < lo1; ++k) sum = ds_add(sum, ds_from_float(row[k]));
  for (long k = hi0; k < hi1; ++k) sum = ds_add(sum, ds_from_float(row[k]));

  const long count = (lo1 - lo0) + (hi1 - hi0);
  if (count < 1) {
    detections[i] = uchar(0);
    if (p.has_ratio != 0) ratio[i] = 0.0f;
    return;
  }

  const ds_float count_ds = quick_two_sum(float(count >> 12) * 4096.0f, float(count & 4095));
  const ds_float mean = ds_div(sum, count_ds);
  const ds_float p_val = ds_from_float(row[col]);
  const ds_float thresh = ds_mul(factor[count], mean);
  detections[i] = ds_cmp(p_val, thresh) > 0 ? uchar(1) : uchar(0);

  if (p.has_ratio != 0) {
    const float m_f = ds_to_float(mean);
    ratio[i] = m_f > 0.0f ? (row[col] / m_f) : (row[col] > 0.0f ? INFINITY : 0.0f);
  }
}
