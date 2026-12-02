// Metal 3 kernels for passband-to-baseband analytic conversion and matched-filter
// pulse compression (paired with Apple Accelerate vDSP batched FFTs on unified memory).
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"

using namespace metal;
using namespace sonar;

struct MetalDspLoadParams {
  long total_items;
  int is_real;
  int pad0;
};

struct MetalDspBandParams {
  long n;
  long n_out;
  long k0;
  long half_bins;
  long total_items;
  float taper_bins;
  float pad0;
};

struct MetalDspScaleParams {
  long total_items;
  float scale_re;
  float scale_im;
};

struct MetalDspPadParams {
  long n;
  long n_fft;
  long total_items;
  long pad0;
};

struct MetalDspMultiplyParams {
  long n_fft;
  long total_items;
};

struct MetalDspCropParams {
  long n;
  long n_fft;
  long total_items;
  float scale;
  float pad0;
};

kernel void dsp_load_kernel(constant MetalDspLoadParams& p [[buffer(0)]],
                            device const float* in [[buffer(1)]],
                            device float* x [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  if (p.is_real != 0) {
    x[2 * i] = in[i];
    x[2 * i + 1] = 0.0f;
  } else {
    x[2 * i] = in[2 * i];
    x[2 * i + 1] = in[2 * i + 1];
  }
}

kernel void dsp_band_kernel(constant MetalDspBandParams& p [[buffer(0)]],
                            device const float* x [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long d = i % p.n_out;
  const long c = i / p.n_out;
  long k = 0;
  if (d <= p.half_bins) {
    k = d;
  } else if (d >= p.n_out - p.half_bins) {
    k = d - p.n_out;
  } else {
    y[2 * i] = 0.0f;
    y[2 * i + 1] = 0.0f;
    return;
  }
  long src = (p.k0 + k) % p.n;
  if (src < 0) src += p.n;
  float w = 1.0f;
  const float from_edge = float(p.half_bins - (k < 0 ? -k : k));
  if (p.taper_bins > 0.0f && from_edge < p.taper_bins) {
    w = 0.5f * (1.0f - cos(3.14159265358979f * from_edge / p.taper_bins));
  }
  y[2 * i] = x[2 * (c * p.n + src)] * w;
  y[2 * i + 1] = x[2 * (c * p.n + src) + 1] * w;
}

kernel void dsp_scale_kernel(constant MetalDspScaleParams& p [[buffer(0)]],
                             device float* y [[buffer(1)]],
                             uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const float a = y[2 * i], b = y[2 * i + 1];
  y[2 * i] = a * p.scale_re - b * p.scale_im;
  y[2 * i + 1] = a * p.scale_im + b * p.scale_re;
}

kernel void dsp_pad_kernel(constant MetalDspPadParams& p [[buffer(0)]],
                           device const float* in [[buffer(1)]],
                           device float* x [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long k = i % p.n_fft;
  const long c = i / p.n_fft;
  if (k < p.n) {
    x[2 * i] = in[2 * (c * p.n + k)];
    x[2 * i + 1] = in[2 * (c * p.n + k) + 1];
  } else {
    x[2 * i] = 0.0f;
    x[2 * i + 1] = 0.0f;
  }
}

kernel void dsp_multiply_kernel(constant MetalDspMultiplyParams& p [[buffer(0)]],
                                device float* x [[buffer(1)]],
                                device const float* h [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long k = i % p.n_fft;
  const float a = x[2 * i], b = x[2 * i + 1];
  const float hr = h[2 * k], hi = h[2 * k + 1];
  x[2 * i] = a * hr - b * hi;
  x[2 * i + 1] = a * hi + b * hr;
}

kernel void dsp_crop_kernel(constant MetalDspCropParams& p [[buffer(0)]],
                            device const float* x [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
  const long i = long(gid);
  if (i >= p.total_items) return;
  const long k = i % p.n;
  const long c = i / p.n;
  out[2 * i] = x[2 * (c * p.n_fft + k)] * p.scale;
  out[2 * i + 1] = x[2 * (c * p.n_fft + k) + 1] * p.scale;
}
