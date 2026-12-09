// Metal 3 kernel of the convolution seabed's pairs (sonar-lnnh): one thread a (kept point, element) pair of one
// time-compression bin, its four cubic Lagrange weights added into the n_knots impulse trains with float atomics. Metal has
// no double, so the arithmetic is libs/sim/include/sonar/sim/conv_seabed_float.hpp `conv_float_pair` (relative delays:
// the host keeps each point's arrival at the array centre in double; the device adds the element's small difference),
// compiled and tested on the host as `conv_seabed_ping_float_host` (tests/python/test_conv_seabed_cpp.py: 3.2e-6 of the
// peak against the double path). sonar-jc0k: the FFTs of the trains and of the pulse, their products summed over bins
// and the inverse FFT are on the device too (conv_fft_stage_kernel, conv_mac_kernel; float, libs/sim/include/sonar/sim/
// conv_fft_float.hpp, shared with the host emulation); the cull, the preparation, the pulse's samples and the
// decimation stay host C++ on unified memory (conv_seabed_metal.mm). Float atomics: the sum order varies run to run (float rounding, about 1e-7 of the local
// level). Written to the same interface as the CUDA path; never compiled or run on Apple hardware.
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"
#include "sonar/sim/conv_fft_float.hpp"

using namespace metal;
using namespace sonar;

struct MetalConvParams {
  long n_fft;
  long M;
  long count;
  long offset;
  float c;
  float fc;
  float fu;
  float f_mid;
  float duration;
  float ratio[4];
  float alpha[4];
  float minv[16];
  float xf_lo;
  float xf_hi;
  float v[3];
  int spreading;
  int passes;
  int n_knots;
  int ramp_order;
  float band;
};

struct MetalConvElement {
  float d[3];
  float axes[9];
  float bw_az;
  float bw_el;
  int has_az;
  int has_el;
};

struct MetalConvPoint {
  float p[3];
  float r_ref;
  float t0;
  float frac0;
  float xfrac0;
  float r_o;
  float kappa_rel;
  float are[4];
  float aim[4];
  float pad0;
  long j_base;
};

inline float conv_metal_sinc(float x) {
  if (x == 0.0f) return 1.0f;
  const float a = 3.14159265f * x;
  return sin(a) / a;
}

inline float conv_metal_directivity(device const MetalConvElement& e, float ux, float uy, float uz, float ratio) {
  if (e.has_az == 0 && e.has_el == 0) return 1.0f;
  if (!(ux * e.axes[0] + uy * e.axes[1] + uz * e.axes[2] > 0.0f)) return 0.0f;
  float g = 1.0f;
  if (e.has_az != 0) g *= conv_metal_sinc(0.886f * ratio * (ux * e.axes[3] + uy * e.axes[4] + uz * e.axes[5]) / e.bw_az);
  if (e.has_el != 0) g *= conv_metal_sinc(0.886f * ratio * (ux * e.axes[6] + uy * e.axes[7] + uz * e.axes[8]) / e.bw_el);
  return g;
}

inline void conv_metal_add(device atomic_float* trains, long at, float re, float im) {
  atomic_fetch_add_explicit(&trains[2 * at], re, memory_order_relaxed);
  atomic_fetch_add_explicit(&trains[2 * at + 1], im, memory_order_relaxed);
}

kernel void conv_seabed_pairs_kernel(constant MetalConvParams& s [[buffer(0)]],
                                     device const MetalConvPoint* points [[buffer(1)]],
                                     device const MetalConvElement* elements [[buffer(2)]],
                                     device atomic_float* trains [[buffer(3)]],
                                     device atomic_uint* n_ok [[buffer(4)]],
                                     uint gid [[thread_position_in_grid]]) {
  const long idx = static_cast<long>(gid);
  if (idx >= s.count * s.M) return;
  const long k = idx / s.M;
  const long m = idx % s.M;
  device const MetalConvPoint& q = points[k];
  device const MetalConvElement& e = elements[m];
  float eps = 0.0f;
  float rbmr = 0.0f;
  for (int pass = 0; pass < s.passes; ++pass) {
    const float tt = q.t0 + eps;
    const float dx = e.d[0] + s.v[0] * tt;
    const float dy = e.d[1] + s.v[1] * tt;
    const float dz = e.d[2] + s.v[2] * tt;
    const float wx = q.p[0] - dx;
    const float wy = q.p[1] - dy;
    const float wz = q.p[2] - dz;
    const float rb = sqrt(wx * wx + wy * wy + wz * wz);
    rbmr = ((dx * dx + dy * dy + dz * dz) - 2.0f * (q.p[0] * dx + q.p[1] * dy + q.p[2] * dz)) / (rb + q.r_ref);
    eps = rbmr / s.c;
  }
  const float xf = q.xfrac0 + s.fu * eps;
  const float jf = floor(xf);
  const float x_abs = static_cast<float>(q.j_base) + xf;
  if (!(x_abs >= s.xf_lo && x_abs <= s.xf_hi)) return;
  const float tt = q.t0 + eps;
  const float wx = q.p[0] - (e.d[0] + s.v[0] * tt);
  const float wy = q.p[1] - (e.d[1] + s.v[1] * tt);
  const float wz = q.p[2] - (e.d[2] + s.v[2] * tt);
  const float rw = sqrt(wx * wx + wy * wy + wz * wz);
  const float ux = wx / rw;
  const float uy = wy / rw;
  const float uz = wz / rw;
  const float rb = q.r_ref + rbmr;
  const float path = q.r_o + rb;
  const float spread = s.spreading != 0 ? 1.0f / (q.r_o * rb) : 1.0f;
  float cyc = q.frac0 + s.fc * eps;
  cyc = cyc - floor(cyc);
  const float ph = -6.28318531f * cyc;
  const float cr = cos(ph);
  const float ci = sin(ph);
  const float ln10_20 = 0.115129255f;
  float kr[4];
  float ki[4];
  for (int i = 0; i < 4; ++i) {
    kr[i] = 0.0f;
    ki[i] = 0.0f;
  }
  for (int i = 0; i < s.n_knots; ++i) {
    const float g = conv_metal_directivity(e, ux, uy, uz, s.ratio[i]) * exp(-s.alpha[i] * path * ln10_20) * spread;
    const float er = q.are[i] * g;
    const float ei = q.aim[i] * g;
    kr[i] = er * cr - ei * ci;
    ki[i] = er * ci + ei * cr;
  }
  float w[12];
  for (int k = 0; k < s.n_knots; ++k) {
    float wr = 0.0f;
    float wi = 0.0f;
    for (int i = 0; i < s.n_knots; ++i) {
      wr += s.minv[k * 4 + i] * kr[i];
      wi += s.minv[k * 4 + i] * ki[i];
    }
    w[2 * k] = wr;
    w[2 * k + 1] = wi;
  }
  // The time-compression remainder (conv_seabed_float.hpp `conv_float_pair`; second order since sonar-lnnh, ported
  // here by sonar-jc0k): n_trains = n_knots + ramp_order.
  const float kappa = q.kappa_rel - (s.v[0] * ux + s.v[1] * uy + s.v[2] * uz) / s.c;
  const float th1 = 6.28318531f * s.f_mid * kappa * s.duration;
  if (s.ramp_order <= 0) {
    const float mr = w[0];
    const float mi = w[1];
    w[2] += mi * th1;   // w_1 += w_0 (-i th1), conv_seabed.hpp conv_pair
    w[3] -= mr * th1;
  } else {
    const float th2 = 6.28318531f * s.band * kappa * s.duration;
    const float r_re[3] = {1.0f, 0.0f, -0.5f * th1 * th1};
    const float r_im[3] = {0.0f, -th1, -th2};
    float c[8];
    for (int k = 0; k < 2 * s.n_knots; ++k) c[k] = w[k];
    const int D = s.n_knots + s.ramp_order;
    for (int j = 0; j < D; ++j) {
      float wr = 0.0f;
      float wi = 0.0f;
      for (int k = 0; k < s.n_knots; ++k) {
        const int r = j - k;
        if (r < 0 || r > s.ramp_order || r > 2) continue;
        wr += c[2 * k] * r_re[r] - c[2 * k + 1] * r_im[r];
        wi += c[2 * k] * r_im[r] + c[2 * k + 1] * r_re[r];
      }
      w[2 * j] = wr;
      w[2 * j + 1] = wi;
    }
  }
  const float f = xf - jf;
  float L[4];
  L[0] = -f * (f - 1.0f) * (f - 2.0f) / 6.0f;
  L[1] = (f + 1.0f) * (f - 1.0f) * (f - 2.0f) / 2.0f;
  L[2] = -(f + 1.0f) * f * (f - 2.0f) / 2.0f;
  L[3] = (f + 1.0f) * f * (f - 1.0f) / 6.0f;
  atomic_fetch_add_explicit(&n_ok[m], 1u, memory_order_relaxed);
  const long first = q.j_base + static_cast<long>(jf) + s.offset - 1;
  for (int t = 0; t < 4; ++t) {
    const long j = first + t;
    if (j < 0 || j >= s.n_fft) continue;
    for (int kk = 0; kk < s.n_knots + s.ramp_order; ++kk) {
      conv_metal_add(trains, (kk * s.M + m) * s.n_fft + j, w[2 * kk] * L[t], w[2 * kk + 1] * L[t]);
    }
  }
}

// sonar-jc0k: one radix-2 Stockham stage over a batch of rows (conv_fft_float.hpp), one thread a butterfly.
kernel void conv_fft_stage_kernel(constant ConvFftParams& p [[buffer(0)]],
                                  device const float* src [[buffer(1)]],
                                  device float* dst [[buffer(2)]],
                                  device const float* tw [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
  const long t = static_cast<long>(gid);
  if (t >= p.rows * (p.n / 2)) return;
  conv_fft_butterfly(p, t, src, dst, tw);
}

// sonar-jc0k: spec[m, j] += sum_k F[k, m, j] P[k, j], one thread a (element, bin of the FFT).
kernel void conv_mac_kernel(constant ConvMacParams& p [[buffer(0)]],
                            device const float* F [[buffer(1)]],
                            device const float* P [[buffer(2)]],
                            device float* spec [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
  const long t = static_cast<long>(gid);
  if (t >= p.M * p.n) return;
  conv_fft_mac(p, t, F, P, spec);
}
