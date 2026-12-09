// The convolution seabed's pairs in single precision (sonar-lnnh): the arithmetic of the Metal kernel
// (libs/sim/src/conv_seabed_metal.metal `conv_seabed_pairs_kernel`; Metal has no double), here as host C++ so it is
// compiled and tested on Linux (conv_seabed.cpp `conv_seabed_ping_float_host`, tests/python/test_conv_seabed_cpp.py).
// The structs are field for field those of conv_seabed_metal.metal and conv_seabed_metal.mm (checked by the test).
//
// Float cannot hold a delay of 0.07 s to the 1e-10 s a 330 kHz carrier needs, nor a 50 m range to the micrometre, so the
// host prepares each point in double and the device works with small differences only (ours):
//   - t0 = ts + R / c, R = |q - array centre|: the arrival at the array centre, kept on the host;
//   - per element, eps = (|p - D| - R) / c with p = q - centre (float) and D = (element - centre) + v t (float, under a
//     metre): |p - D| - R = (D . D - 2 p . D) / (|p - D| + R), a difference formed without cancellation;
//   - the carrier's cycles frac(fc (t0 - T/2)) and the fine-grid index (t0 - T/2 - start) fu split into an integer and a
//     fraction on the host; the device adds fc eps and fu eps.
// Measured against the double host path: tests/python/test_conv_seabed_cpp.py (printed).
#pragma once

#include <cmath>
#include <cstdint>

namespace sonar::sim {

struct ConvFloatParams {
  std::int64_t n_fft;
  std::int64_t M;
  std::int64_t count;
  std::int64_t offset;
  float c;
  float fc;
  float fu;
  float f_mid;
  float duration;
  float ratio0;
  float ratio1;
  float alpha0;
  float alpha1;
  float xf_lo;
  float xf_hi;
  float v[3];
  std::int32_t spreading;
  std::int32_t passes;
};

struct ConvFloatElement {
  float d[3];
  float axes[9];
  float bw_az;
  float bw_el;
  std::int32_t has_az;
  std::int32_t has_el;
};

struct ConvFloatPoint {
  float p[3];
  float r_ref;
  float t0;
  float frac0;
  float xfrac0;
  float r_o;
  float kappa_rel;
  float a0re;
  float a0im;
  float a1re;
  float a1im;
  float pad0;
  std::int64_t j_base;
};

inline float conv_float_sinc(float x) {
  if (x == 0.0f) return 1.0f;
  const float a = 3.14159265f * x;
  return std::sin(a) / a;
}

inline float conv_float_directivity(const ConvFloatElement& e, float ux, float uy, float uz, float ratio) {
  if (!e.has_az && !e.has_el) return 1.0f;
  if (!(ux * e.axes[0] + uy * e.axes[1] + uz * e.axes[2] > 0.0f)) return 0.0f;
  float g = 1.0f;
  if (e.has_az) g *= conv_float_sinc(0.886f * ratio * (ux * e.axes[3] + uy * e.axes[4] + uz * e.axes[5]) / e.bw_az);
  if (e.has_el) g *= conv_float_sinc(0.886f * ratio * (ux * e.axes[6] + uy * e.axes[7] + uz * e.axes[8]) / e.bw_el);
  return g;
}

/// One (point, element) pair: false outside the window, else the two trains' weights (re, im), the first fine-grid
/// index and the four Lagrange weights (conv_seabed.hpp `conv_pair` in single precision with relative delays).
inline bool conv_float_pair(const ConvFloatParams& s, const ConvFloatPoint& q, const ConvFloatElement& e, float* wm,
                            float* wd, std::int64_t* first, float* L) {
  float eps = 0.0f, wx = 0.0f, wy = 0.0f, wz = 0.0f, rbmr = 0.0f;
  for (int k = 0; k < s.passes; ++k) {
    const float tt = q.t0 + eps;
    const float dx = e.d[0] + s.v[0] * tt, dy = e.d[1] + s.v[1] * tt, dz = e.d[2] + s.v[2] * tt;
    wx = q.p[0] - dx;
    wy = q.p[1] - dy;
    wz = q.p[2] - dz;
    const float rb = std::sqrt(wx * wx + wy * wy + wz * wz);
    rbmr = ((dx * dx + dy * dy + dz * dz) - 2.0f * (q.p[0] * dx + q.p[1] * dy + q.p[2] * dz)) / (rb + q.r_ref);
    eps = rbmr / s.c;
  }
  const float xf = q.xfrac0 + s.fu * eps;
  const float jf = std::floor(xf);
  const float x_abs = static_cast<float>(q.j_base) + xf;
  if (!(x_abs >= s.xf_lo && x_abs <= s.xf_hi)) return false;
  const float tt = q.t0 + eps;
  wx = q.p[0] - (e.d[0] + s.v[0] * tt);
  wy = q.p[1] - (e.d[1] + s.v[1] * tt);
  wz = q.p[2] - (e.d[2] + s.v[2] * tt);
  const float rw = std::sqrt(wx * wx + wy * wy + wz * wz);
  const float ux = wx / rw, uy = wy / rw, uz = wz / rw;
  const float rb = q.r_ref + rbmr;
  const float d0 = conv_float_directivity(e, ux, uy, uz, s.ratio0);
  const float d1 = conv_float_directivity(e, ux, uy, uz, s.ratio1);
  const float path = q.r_o + rb;
  const float spread = s.spreading ? 1.0f / (q.r_o * rb) : 1.0f;
  float cyc = q.frac0 + s.fc * eps;
  cyc = cyc - std::floor(cyc);
  const float ph = -6.28318531f * cyc;
  const float cr = std::cos(ph), ci = std::sin(ph);
  const float ln10_20 = 0.115129255f;
  const float g0 = d0 * std::exp(-s.alpha0 * path * ln10_20) * spread;
  const float g1 = d1 * std::exp(-s.alpha1 * path * ln10_20) * spread;
  const float e0r = q.a0re * g0, e0i = q.a0im * g0, e1r = q.a1re * g1, e1i = q.a1im * g1;
  const float e0re = e0r * cr - e0i * ci, e0im = e0r * ci + e0i * cr;
  const float e1re = e1r * cr - e1i * ci, e1im = e1r * ci + e1i * cr;
  const float mr = 0.5f * (e0re + e1re), mi = 0.5f * (e0im + e1im);
  const float kappa = q.kappa_rel - (s.v[0] * ux + s.v[1] * uy + s.v[2] * uz) / s.c;
  const float ramp = -6.28318531f * s.f_mid * kappa * s.duration;
  wm[0] = mr;
  wm[1] = mi;
  wd[0] = e1re - e0re - mi * ramp;
  wd[1] = e1im - e0im + mr * ramp;
  const float f = xf - jf;
  L[0] = -f * (f - 1.0f) * (f - 2.0f) / 6.0f;
  L[1] = (f + 1.0f) * (f - 1.0f) * (f - 2.0f) / 2.0f;
  L[2] = -(f + 1.0f) * f * (f - 2.0f) / 2.0f;
  L[3] = (f + 1.0f) * f * (f - 1.0f) / 6.0f;
  *first = q.j_base + static_cast<std::int64_t>(jf) + s.offset - 1;
  return true;
}

}  // namespace sonar::sim
