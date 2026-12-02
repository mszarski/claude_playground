// Portable 48-bit double-single (float2 hi + lo) arithmetic shared by C++20 host code
// and Apple Metal Shading Language 3.0 kernels.
//
// Apple GPUs lack hardware FP64, while sonar travel-time and carrier-phase equations
// (arrival_time in synth_kernel.hpp, reference_delay in backproject_kernel.hpp) need
// sub-nanosecond delay resolution at 16 s (12 km two-way Popoto range) and sub-millicycle
// phase accuracy up to 5 MHz (FLS l12_5d). Representing critical scalars as an
// unevaluated sum `hi + lo` with Knuth two_sum and Dekker-Veltkamp FMA two_prod yields
// 48 bits of mantissa (~7.1e-15 relative precision, ~0.11 ps at 16 s).
//
// On Metal, shaders MUST be compiled with MTLMathModeSafe / fastMathEnabled = NO so
// error-free transformations are never contracted or reordered.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define SONAR_DS_INLINE inline
#define SONAR_DS_NO_CONTRACT
#define SONAR_DS_ADDRESS_CONST constant
#define SONAR_DS_ADDRESS_DEVICE device
using sonar_ds_int64 = long;
using sonar_ds_int32 = int;
#else
#include <cmath>
#include <cstdint>
#if defined(__clang__)
#define SONAR_DS_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define SONAR_DS_NO_CONTRACT
#endif
#define SONAR_DS_INLINE inline
#define SONAR_DS_ADDRESS_CONST const
#define SONAR_DS_ADDRESS_DEVICE const
using sonar_ds_int64 = std::int64_t;
using sonar_ds_int32 = std::int32_t;
#endif

namespace sonar {

struct ds_float {
  float hi;
  float lo;
};

struct ds_vec3 {
  ds_float x;
  ds_float y;
  ds_float z;
};

struct ds_mat3 {
  ds_float m[3][3];
};

// ---------------------------------------------------------------------------
// Low-level math wrappers (identical semantics in C++20 and MSL 3.0)
// ---------------------------------------------------------------------------

SONAR_DS_INLINE float ds_fma_f(float a, float b, float c) {
#ifdef __METAL_VERSION__
  return metal::fma(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

SONAR_DS_INLINE float ds_sqrt_f(float a) {
#ifdef __METAL_VERSION__
  return metal::sqrt(a);
#else
  return std::sqrt(a);
#endif
}

SONAR_DS_INLINE float ds_floor_f(float a) {
#ifdef __METAL_VERSION__
  return metal::floor(a);
#else
  return std::floor(a);
#endif
}

SONAR_DS_INLINE float ds_trunc_f(float a) {
#ifdef __METAL_VERSION__
  return metal::trunc(a);
#else
  return std::trunc(a);
#endif
}

SONAR_DS_INLINE float ds_rint_f(float a) {
#ifdef __METAL_VERSION__
  return metal::rint(a);
#else
  return std::nearbyint(a);
#endif
}

SONAR_DS_INLINE float ds_ldexp_f(float a, int exp_val) {
#ifdef __METAL_VERSION__
  return metal::ldexp(a, exp_val);
#else
  return std::ldexp(a, exp_val);
#endif
}

SONAR_DS_INLINE float ds_log_one_plus_f(float a) {
#ifdef __METAL_VERSION__
  return metal::log(1.0f + a);
#else
  return std::log1p(a);
#endif
}

SONAR_DS_INLINE bool ds_isfinite_f(float a) {
#ifdef __METAL_VERSION__
  return metal::isfinite(a);
#else
  return std::isfinite(a);
#endif
}

SONAR_DS_INLINE ds_float ds_from_float(float a) { return {a, 0.0f}; }
SONAR_DS_INLINE float ds_to_float(ds_float a) { return a.hi + a.lo; }
SONAR_DS_INLINE bool ds_isfinite(ds_float a) { return ds_isfinite_f(a.hi) && ds_isfinite_f(a.lo); }

// ---------------------------------------------------------------------------
// Error-free transformations (Knuth & Dekker-Veltkamp via hardware FMA)
// ---------------------------------------------------------------------------

/// Error-free sum when |a| >= |b| (or a == 0).
#if defined(__GNUC__) && !defined(__clang__) && !defined(__METAL_VERSION__)
__attribute__((optimize("no-associative-math")))
#endif
SONAR_DS_INLINE ds_float quick_two_sum(float a, float b) {
  SONAR_DS_NO_CONTRACT
  const float s = a + b;
  const float v = s - a;
  const float e = b - v;
  return {s, e};
}

/// Knuth's branchless error-free sum for arbitrary float operands.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__METAL_VERSION__)
__attribute__((optimize("no-associative-math")))
#endif
SONAR_DS_INLINE ds_float two_sum(float a, float b) {
  SONAR_DS_NO_CONTRACT
  const float s = a + b;
  const float v = s - a;
  const float e = (a - (s - v)) + (b - v);
  return {s, e};
}

/// Error-free product using single-rounding IEEE-754 FMA: p + e == a * b.
SONAR_DS_INLINE ds_float two_prod(float a, float b) {
  SONAR_DS_NO_CONTRACT
  const float p = a * b;
  const float e = ds_fma_f(a, b, -p);
  return {p, e};
}

// ---------------------------------------------------------------------------
// 48-bit double-single arithmetic
// ---------------------------------------------------------------------------

SONAR_DS_INLINE ds_float ds_neg(ds_float a) { return {-a.hi, -a.lo}; }

SONAR_DS_INLINE ds_float ds_abs(ds_float a) {
  return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? ds_neg(a) : a;
}

/// Accurate double-word addition (Joldes et al. 2017, Algorithm 6):
/// preserves ~48 bits even under heavy cancellation.
SONAR_DS_INLINE ds_float ds_add(ds_float a, ds_float b) {
  SONAR_DS_NO_CONTRACT
  const ds_float s = two_sum(a.hi, b.hi);
  const ds_float t = two_sum(a.lo, b.lo);
  const ds_float c = quick_two_sum(s.hi, s.lo + t.hi);
  return quick_two_sum(c.hi, c.lo + t.lo);
}

SONAR_DS_INLINE ds_float ds_sub(ds_float a, ds_float b) {
  return ds_add(a, ds_neg(b));
}

SONAR_DS_INLINE ds_float ds_mul(ds_float a, ds_float b) {
  SONAR_DS_NO_CONTRACT
  const ds_float p = two_prod(a.hi, b.hi);
  const float cross = ds_fma_f(a.lo, b.hi, a.hi * b.lo);
  return quick_two_sum(p.hi, p.lo + cross);
}

SONAR_DS_INLINE ds_float ds_mul_f(ds_float a, float b) {
  SONAR_DS_NO_CONTRACT
  const ds_float p = two_prod(a.hi, b);
  return quick_two_sum(p.hi, ds_fma_f(a.lo, b, p.lo));
}

/// Three-stage Hida-Li-Bailey double-word division (~48-bit accuracy).
SONAR_DS_INLINE ds_float ds_div(ds_float a, ds_float b) {
  SONAR_DS_NO_CONTRACT
  const float q1 = a.hi / b.hi;
  ds_float r = ds_sub(a, ds_mul_f(b, q1));
  const float q2 = r.hi / b.hi;
  r = ds_sub(r, ds_mul_f(b, q2));
  const float q3 = r.hi / b.hi;
  const ds_float s = quick_two_sum(q1, q2);
  return ds_add(s, ds_float{q3, 0.0f});
}

/// Square root via float 1/sqrt seed + two Newton ds_float polish steps + Karp residual polish.
SONAR_DS_INLINE ds_float ds_sqrt(ds_float a) {
  const float approx = a.hi + a.lo;
  if (!(approx > 0.0f)) return {0.0f, 0.0f};
  ds_float y = {1.0f / ds_sqrt_f(approx), 0.0f};
  // Newton polish 1 for y = 1 / sqrt(a): y <- y + 0.5 * y * (1 - a * y^2)
  for (int step = 0; step < 2; ++step) {
    const ds_float y2 = ds_mul(y, y);
    const ds_float rem = ds_sub(ds_float{1.0f, 0.0f}, ds_mul(a, y2));
    const ds_float half_rem = {0.5f * rem.hi, 0.5f * rem.lo};
    y = ds_add(y, ds_mul(y, half_rem));
  }
  const ds_float x = ds_mul(a, y);
  const ds_float res = ds_sub(a, ds_mul(x, x));
  const ds_float half_y = {0.5f * y.hi, 0.5f * y.lo};
  return ds_add(x, ds_mul(half_y, res));
}

SONAR_DS_INLINE int ds_cmp(ds_float a, ds_float b) {
  const ds_float d = ds_sub(a, b);
  if (d.hi > 0.0f || (d.hi == 0.0f && d.lo > 0.0f)) return 1;
  if (d.hi < 0.0f || (d.hi == 0.0f && d.lo < 0.0f)) return -1;
  return 0;
}

// ---------------------------------------------------------------------------
// 48-bit elementary functions (exp, expm1, log1p, sincos)
// ---------------------------------------------------------------------------

SONAR_DS_INLINE ds_float ds_expm1_poly(ds_float r) {
  // Degree-12 Horner evaluation of exp(r) - 1 on |r| <= 0.35 (truncation < 2e-18).
  const ds_float c12 = {2.087675588e-09f, 1.108283981e-16f};
  const ds_float c11 = {2.505210794e-08f, 4.417623045e-16f};
  const ds_float c10 = {2.755731998e-07f, -7.575112209e-15f};
  const ds_float c9 = {2.755731884e-06f, 3.793571224e-14f};
  const ds_float c8 = {2.480158764e-05f, -3.406996094e-13f};
  const ds_float c7 = {1.984127011e-04f, -2.725596875e-12f};
  const ds_float c6 = {1.388888923e-03f, -3.363109444e-11f};
  const ds_float c5 = {8.333333768e-03f, -4.346172033e-10f};
  const ds_float c4 = {4.166666791e-02f, -1.241763470e-09f};
  const ds_float c3 = {1.666666716e-01f, -4.967053879e-09f};
  const ds_float c2 = {5.000000000e-01f, 0.000000000e+00f};

  ds_float p = c12;
  p = ds_add(c11, ds_mul(r, p));
  p = ds_add(c10, ds_mul(r, p));
  p = ds_add(c9, ds_mul(r, p));
  p = ds_add(c8, ds_mul(r, p));
  p = ds_add(c7, ds_mul(r, p));
  p = ds_add(c6, ds_mul(r, p));
  p = ds_add(c5, ds_mul(r, p));
  p = ds_add(c4, ds_mul(r, p));
  p = ds_add(c3, ds_mul(r, p));
  p = ds_add(c2, ds_mul(r, p));
  const ds_float r2 = ds_mul(r, r);
  return ds_add(r, ds_mul(r2, p));
}

SONAR_DS_INLINE ds_float ds_exp(ds_float x) {
  const ds_float kLn2 = {6.931471825e-01f, -1.904654212e-09f};
  const ds_float kInvLn2 = {1.442695022e+00f, 1.925963034e-08f};
  float kf = ds_rint_f(ds_to_float(ds_mul(x, kInvLn2)));
  if (kf > 120.0f) kf = 120.0f;
  if (kf < -120.0f) kf = -120.0f;
  const int k = static_cast<int>(kf);
  const ds_float r = ds_sub(x, ds_mul_f(kLn2, kf));
  const ds_float er = ds_add(ds_float{1.0f, 0.0f}, ds_expm1_poly(r));
  return {ds_ldexp_f(er.hi, k), ds_ldexp_f(er.lo, k)};
}

SONAR_DS_INLINE ds_float ds_expm1(ds_float x) {
  if (ds_abs(x).hi < 0.35f) return ds_expm1_poly(x);
  return ds_sub(ds_exp(x), ds_float{1.0f, 0.0f});
}

/// 48-bit log(1 + x) for x > -1 (used by HFM hyperbolic phase).
SONAR_DS_INLINE ds_float ds_log1p(ds_float x) {
  if (ds_abs(x).hi < 1.0e-4f) {
    // 5-term alternating series on |x| < 1e-4: truncation < 1e-24.
    const ds_float c5 = {2.000000030e-01f, -2.980232239e-09f};
    const ds_float c4 = {-2.500000000e-01f, 0.0f};
    const ds_float c3 = {3.333333433e-01f, -9.934107759e-09f};
    const ds_float c2 = {-5.000000000e-01f, 0.0f};
    ds_float p = c5;
    p = ds_add(c4, ds_mul(x, p));
    p = ds_add(c3, ds_mul(x, p));
    p = ds_add(c2, ds_mul(x, p));
    p = ds_add(ds_float{1.0f, 0.0f}, ds_mul(x, p));
    return ds_mul(x, p);
  }
  const float y0_f = ds_log_one_plus_f(ds_to_float(x));
  const ds_float y0 = {y0_f, 0.0f};
  const ds_float e0 = ds_expm1(y0);
  const ds_float u = ds_div(ds_sub(x, e0), ds_add(ds_float{1.0f, 0.0f}, e0));
  const ds_float u2 = ds_mul(u, u);
  const ds_float half_u2 = {0.5f * u2.hi, 0.5f * u2.lo};
  return ds_add(y0, ds_sub(u, half_u2));
}

SONAR_DS_INLINE void ds_sincos(ds_float angle, ds_float& s_out, ds_float& c_out) {
  const ds_float kHalfPi = {1.570796371e+00f, -4.371138829e-08f};
  const ds_float kInvHalfPi = {6.366197467e-01f, 2.568255297e-08f};
  const float kf = ds_rint_f(ds_to_float(ds_mul(angle, kInvHalfPi)));
  const ds_float r = ds_sub(angle, ds_mul_f(kHalfPi, kf));
  const ds_float r2 = ds_mul(r, r);

  // sin(r) = r * (1 - r^2/3! + r^4/5! - ... + r^12/13!)
  const ds_float s13 = {1.605904437e-10f, -5.352526512e-18f};
  const ds_float s11 = {-2.505210794e-08f, -4.417623045e-16f};
  const ds_float s9 = {2.755731884e-06f, 3.793571224e-14f};
  const ds_float s7 = {-1.984127011e-04f, 2.725596875e-12f};
  const ds_float s5 = {8.333333768e-03f, -4.346172033e-10f};
  const ds_float s3 = {-1.666666716e-01f, 4.967053879e-09f};
  ds_float ps = s13;
  ps = ds_add(s11, ds_mul(r2, ps));
  ps = ds_add(s9, ds_mul(r2, ps));
  ps = ds_add(s7, ds_mul(r2, ps));
  ps = ds_add(s5, ds_mul(r2, ps));
  ps = ds_add(s3, ds_mul(r2, ps));
  const ds_float sr = ds_add(r, ds_mul(r, ds_mul(r2, ps)));

  // cos(r) = 1 - r^2/2! + r^4/4! - ... + r^12/12!
  const ds_float c12 = {2.087675588e-09f, 1.108283981e-16f};
  const ds_float c10 = {-2.755731998e-07f, 7.575112209e-15f};
  const ds_float c8 = {2.480158764e-05f, -3.406996094e-13f};
  const ds_float c6 = {-1.388888923e-03f, 3.363109444e-11f};
  const ds_float c4 = {4.166666791e-02f, -1.241763470e-09f};
  const ds_float c2 = {-5.000000000e-01f, 0.0f};
  ds_float pc = c12;
  pc = ds_add(c10, ds_mul(r2, pc));
  pc = ds_add(c8, ds_mul(r2, pc));
  pc = ds_add(c6, ds_mul(r2, pc));
  pc = ds_add(c4, ds_mul(r2, pc));
  pc = ds_add(c2, ds_mul(r2, pc));
  const ds_float cr = ds_add(ds_float{1.0f, 0.0f}, ds_mul(r2, pc));

  const int q = ((static_cast<int>(kf) % 4) + 4) % 4;
  if (q == 0) {
    s_out = sr;
    c_out = cr;
  } else if (q == 1) {
    s_out = cr;
    c_out = ds_neg(sr);
  } else if (q == 2) {
    s_out = ds_neg(sr);
    c_out = ds_neg(cr);
  } else {
    s_out = ds_neg(cr);
    c_out = sr;
  }
}

// ---------------------------------------------------------------------------
// 3-D vectors and NED rotations in ds_float
// ---------------------------------------------------------------------------

SONAR_DS_INLINE ds_vec3 ds_vec3_make(ds_float x, ds_float y, ds_float z) { return {x, y, z}; }

SONAR_DS_INLINE ds_vec3 ds_vec3_from_f3(float x, float y, float z) {
  return {ds_from_float(x), ds_from_float(y), ds_from_float(z)};
}

SONAR_DS_INLINE ds_vec3 ds_vec3_add(ds_vec3 a, ds_vec3 b) {
  return {ds_add(a.x, b.x), ds_add(a.y, b.y), ds_add(a.z, b.z)};
}

SONAR_DS_INLINE ds_vec3 ds_vec3_sub(ds_vec3 a, ds_vec3 b) {
  return {ds_sub(a.x, b.x), ds_sub(a.y, b.y), ds_sub(a.z, b.z)};
}

SONAR_DS_INLINE ds_vec3 ds_vec3_scale(ds_vec3 a, ds_float s) {
  return {ds_mul(a.x, s), ds_mul(a.y, s), ds_mul(a.z, s)};
}

SONAR_DS_INLINE ds_float ds_dot(ds_vec3 a, ds_vec3 b) {
  return ds_add(ds_add(ds_mul(a.x, b.x), ds_mul(a.y, b.y)), ds_mul(a.z, b.z));
}

SONAR_DS_INLINE ds_float ds_norm(ds_vec3 a) {
  return ds_sqrt(ds_dot(a, a));
}

SONAR_DS_INLINE ds_vec3 ds_mat3_mul_vec(SONAR_DS_ADDRESS_CONST ds_mat3& m, ds_vec3 v) {
  return {
      ds_add(ds_add(ds_mul(m.m[0][0], v.x), ds_mul(m.m[0][1], v.y)), ds_mul(m.m[0][2], v.z)),
      ds_add(ds_add(ds_mul(m.m[1][0], v.x), ds_mul(m.m[1][1], v.y)), ds_mul(m.m[1][2], v.z)),
      ds_add(ds_add(ds_mul(m.m[2][0], v.x), ds_mul(m.m[2][1], v.y)), ds_mul(m.m[2][2], v.z)),
  };
}

SONAR_DS_INLINE ds_vec3 ds_mat3_transpose_mul_vec(SONAR_DS_ADDRESS_CONST ds_mat3& m, ds_vec3 v) {
  return {
      ds_add(ds_add(ds_mul(m.m[0][0], v.x), ds_mul(m.m[1][0], v.y)), ds_mul(m.m[2][0], v.z)),
      ds_add(ds_add(ds_mul(m.m[0][1], v.x), ds_mul(m.m[1][1], v.y)), ds_mul(m.m[2][1], v.z)),
      ds_add(ds_add(ds_mul(m.m[0][2], v.x), ds_mul(m.m[1][2], v.y)), ds_mul(m.m[2][2], v.z)),
  };
}

SONAR_DS_INLINE ds_mat3 ds_rotation_ned(ds_float roll, ds_float pitch, ds_float yaw) {
  ds_float sr, cr, sp, cp, sy, cy;
  ds_sincos(roll, sr, cr);
  ds_sincos(pitch, sp, cp);
  ds_sincos(yaw, sy, cy);
  ds_mat3 r;
  r.m[0][0] = ds_mul(cp, cy);
  r.m[0][1] = ds_sub(ds_mul(cy, ds_mul(sp, sr)), ds_mul(cr, sy));
  r.m[0][2] = ds_add(ds_mul(cr, ds_mul(cy, sp)), ds_mul(sr, sy));
  r.m[1][0] = ds_mul(cp, sy);
  r.m[1][1] = ds_add(ds_mul(cr, cy), ds_mul(sp, ds_mul(sr, sy)));
  r.m[1][2] = ds_sub(ds_mul(cr, ds_mul(sp, sy)), ds_mul(cy, sr));
  r.m[2][0] = ds_neg(sp);
  r.m[2][1] = ds_mul(cp, sr);
  r.m[2][2] = ds_mul(cp, cr);
  return r;
}

// ---------------------------------------------------------------------------
// Exact floor / modulo-1 / fractional carrier cycles
// ---------------------------------------------------------------------------

SONAR_DS_INLINE bool ds_in_unit_interval(ds_float r) {
  if (r.hi < 0.0f || (r.hi == 0.0f && r.lo < 0.0f)) return false;
  if (r.hi > 1.0f) return false;
  if (r.hi == 1.0f && r.lo >= 0.0f) return false;
  return true;
}

/// Split `a` into exact integer floor `n0` and remainder `frac_out = float(a - n0)`.
SONAR_DS_INLINE sonar_ds_int64 ds_floor_int64(ds_float a, float& frac_out) {
  sonar_ds_int64 n0 = 0;
  ds_float rem = quick_two_sum(a.hi, a.lo);
  for (int step = 0; step < 4; ++step) {
    if (ds_in_unit_interval(rem)) break;
    const float f = (rem.hi == 1.0f && rem.lo < 0.0f) ? 0.0f : ds_floor_f(rem.hi);
    n0 += static_cast<sonar_ds_int64>(f);
    rem = ds_sub(rem, ds_float{f, 0.0f});
  }
  frac_out = rem.hi + rem.lo;
  return n0;
}

/// Reduce `a` modulo 1 into [0, 1) keeping ~48 bits of precision.
SONAR_DS_INLINE ds_float ds_mod1(ds_float a) {
  // Subtracting trunc(f) from any finite IEEE-754 binary32 float is exact (Sterbenz's lemma
  // for |f| >= 1, identity for |f| < 1, zero for |f| >= 2^23).
  const float r_hi = a.hi - ds_trunc_f(a.hi);
  const float r_lo = a.lo - ds_trunc_f(a.lo);
  ds_float rem = two_sum(r_hi, r_lo);
  for (int step = 0; step < 3; ++step) {
    if (ds_in_unit_interval(rem)) break;
    const float f = (rem.hi == 1.0f && rem.lo < 0.0f) ? 0.0f : ds_floor_f(rem.hi);
    rem = ds_sub(rem, ds_float{f, 0.0f});
  }
  return rem;
}

/// Compute `fmod(fc * tau, 1.0)` in [0, 1) to ~48 bits of mantissa.
/// Each cross-product of `fc = fc.hi + fc.lo` and `tau = tau.hi + tau.lo` is formed via
/// error-free FMA `two_prod` and reduced modulo 1 before summation, preventing integer
/// cycle count growth from consuming mantissa bits even above 1e8 cycles.
SONAR_DS_INLINE ds_float ds_frac_cycles(ds_float fc, ds_float tau) {
  const ds_float p0 = two_prod(fc.hi, tau.hi);
  const ds_float p1 = two_prod(fc.hi, tau.lo);
  const ds_float p2 = two_prod(fc.lo, tau.hi);
  const ds_float p3 = two_prod(fc.lo, tau.lo);

  ds_float s = two_sum(p0.hi - ds_trunc_f(p0.hi), p0.lo - ds_trunc_f(p0.lo));
  s = ds_add(s, two_sum(p1.hi - ds_trunc_f(p1.hi), p1.lo - ds_trunc_f(p1.lo)));
  s = ds_add(s, two_sum(p2.hi - ds_trunc_f(p2.hi), p2.lo - ds_trunc_f(p2.lo)));
  s = ds_add(s, two_sum(p3.hi - ds_trunc_f(p3.hi), p3.lo - ds_trunc_f(p3.lo)));
  return ds_mod1(s);
}

SONAR_DS_INLINE float ds_frac_cycles_f(ds_float fc, ds_float tau) {
  const ds_float c = ds_frac_cycles(fc, tau);
  float f = c.hi + c.lo;
  if (f >= 1.0f) f -= 1.0f;
  if (f < 0.0f) f += 1.0f;
  return f;
}

// ---------------------------------------------------------------------------
// Shared travel-time solvers (compiled identically by Metal 3 and C++20)
// ---------------------------------------------------------------------------

/// Fixed-point two-way arrival-time solve (exact ds_float counterpart of sim::arrival_time).
SONAR_DS_INLINE ds_float ds_arrival_time_core(
    ds_vec3 tx_pos0, ds_vec3 tx_vel, ds_vec3 rx_pos0, ds_vec3 rx_vel,
    ds_vec3 path_q, ds_vec3 path_q_vel, ds_vec3 path_p, ds_vec3 path_p_vel,
    ds_vec3 accel, ds_float c, ds_float u, int passes_out, int passes_back,
    ds_float& r_out, ds_float& r_back) {
  const ds_float u2 = ds_mul(u, u);
  const ds_float half_u2 = {0.5f * u2.hi, 0.5f * u2.lo};
  const ds_vec3 tx_pos = ds_vec3_add(ds_vec3_add(tx_pos0, ds_vec3_scale(tx_vel, u)),
                                     ds_vec3_scale(accel, half_u2));
  ds_float ts = u;
  r_out = {0.0f, 0.0f};
  for (int i = 0; i < passes_out; ++i) {
    const ds_vec3 q_at_ts = ds_vec3_add(path_q, ds_vec3_scale(path_q_vel, ts));
    r_out = ds_norm(ds_vec3_sub(q_at_ts, tx_pos));
    ts = ds_add(u, ds_div(r_out, c));
  }
  const ds_vec3 p_pos = ds_vec3_add(path_p, ds_vec3_scale(path_p_vel, ts));
  ds_float t = ts;
  r_back = {0.0f, 0.0f};
  for (int i = 0; i < passes_back; ++i) {
    const ds_float t2 = ds_mul(t, t);
    const ds_float half_t2 = {0.5f * t2.hi, 0.5f * t2.lo};
    const ds_vec3 rx_at_t = ds_vec3_add(ds_vec3_add(rx_pos0, ds_vec3_scale(rx_vel, t)),
                                        ds_vec3_scale(accel, half_t2));
    r_back = ds_norm(ds_vec3_sub(p_pos, rx_at_t));
    t = ds_add(ts, ds_div(r_back, c));
  }
  return t;
}

struct DsBpGroup {
  ds_vec3 tx_pos;
  ds_vec3 tx_dir;
  sonar_ds_int32 tx_plane_wave;
  sonar_ds_int32 static_attitude;
  ds_vec3 rx_pos;
  ds_vec3 rx_vel;
  ds_vec3 rx_rpy;
  ds_vec3 rx_rates;
  ds_vec3 ref_lever;
  ds_mat3 rot0;
  ds_float sound_speed;
  ds_float start_time;
  ds_float sample_rate;
  ds_float carrier;
  sonar_ds_int64 traj_offset;
  sonar_ds_int32 traj_count;
  sonar_ds_int32 pad0;
  ds_float traj_t0;
  ds_float traj_dt;
};

struct DsTrajEntry {
  float x;
  float y;
  float z;
  float pad;
};

struct DsRefDelay {
  ds_float tau;
  ds_float r_tx;
  ds_float r_rx;
  float vx, vy, vz;
  float wx, wy, wz;
  sonar_ds_int64 n0;
  float frac0;
  float phase0;
  ds_float phase_ds;
};

/// Interpolate platform trajectory residual table (mode: 0 Analytic, 1 SoftwareTable, 2 Texture 8-bit).
SONAR_DS_INLINE ds_vec3 ds_trajectory_residual_core(
    SONAR_DS_ADDRESS_CONST DsBpGroup& g,
    SONAR_DS_ADDRESS_DEVICE DsTrajEntry* traj_table,
    sonar_ds_int32 lookup_mode,
    ds_float t) {
  if (lookup_mode == 0 || traj_table == nullptr || g.traj_count < 2) {
    return ds_vec3_from_f3(0.0f, 0.0f, 0.0f);
  }
  ds_float u = ds_div(ds_sub(t, g.traj_t0), g.traj_dt);
  const float last_f = static_cast<float>(g.traj_count - 1);
  if (u.hi < 0.0f || (u.hi == 0.0f && u.lo < 0.0f)) {
    u = {0.0f, 0.0f};
  } else if (ds_to_float(u) > last_f) {
    u = {last_f, 0.0f};
  }
  float frac = 0.0f;
  sonar_ds_int64 i = ds_floor_int64(u, frac);
  if (i < 0) {
    i = 0;
    frac = 0.0f;
  }
  if (i > static_cast<sonar_ds_int64>(g.traj_count - 2)) {
    i = static_cast<sonar_ds_int64>(g.traj_count - 2);
    frac = 1.0f;
  }
  float w = frac;
  if (lookup_mode == 2) {
    w = ds_floor_f(w * 256.0f + 0.5f) / 256.0f;
  }
  const DsTrajEntry p0 = traj_table[g.traj_offset + i];
  const DsTrajEntry p1 = traj_table[g.traj_offset + i + 1];
  return ds_vec3_from_f3(p0.x + (p1.x - p0.x) * w,
                         p0.y + (p1.y - p0.y) * w,
                         p0.z + (p1.z - p0.z) * w);
}

SONAR_DS_INLINE ds_vec3 ds_reference_position_core(
    SONAR_DS_ADDRESS_CONST DsBpGroup& g, ds_float t, ds_mat3& rot, ds_vec3 residual) {
  if (g.static_attitude != 0) {
    rot = g.rot0;
  } else {
    rot = ds_rotation_ned(ds_add(g.rx_rpy.x, ds_mul(g.rx_rates.x, t)),
                          ds_add(g.rx_rpy.y, ds_mul(g.rx_rates.y, t)),
                          ds_add(g.rx_rpy.z, ds_mul(g.rx_rates.z, t)));
  }
  const ds_vec3 base = ds_vec3_add(g.rx_pos, ds_vec3_scale(g.rx_vel, t));
  const ds_vec3 arm = ds_mat3_mul_vec(rot, g.ref_lever);
  return ds_vec3_add(ds_vec3_add(base, arm), residual);
}

/// Three-iteration group reference delay in 48-bit ds_float (counterpart of recon::reference_delay).
SONAR_DS_INLINE DsRefDelay ds_reference_delay_core(
    SONAR_DS_ADDRESS_CONST DsBpGroup& g,
    ds_vec3 x,
    bool stop_and_hop,
    SONAR_DS_ADDRESS_DEVICE DsTrajEntry* traj_table,
    sonar_ds_int32 lookup_mode) {
  DsRefDelay r;
  const ds_vec3 from_tx = ds_vec3_sub(x, g.tx_pos);
  r.r_tx = g.tx_plane_wave != 0 ? ds_dot(from_tx, g.tx_dir) : ds_norm(from_tx);

  ds_mat3 rot;
  ds_vec3 w = ds_vec3_sub(
      x, ds_reference_position_core(g, ds_float{0.0f, 0.0f}, rot, ds_vec3_from_f3(0.0f, 0.0f, 0.0f)));
  ds_float r_rx = ds_norm(w);
  ds_float tau = ds_div(ds_add(r.r_tx, r_rx), g.sound_speed);
  ds_vec3 v_ref = ds_vec3_from_f3(0.0f, 0.0f, 0.0f);

  if (!stop_and_hop) {
    for (int i = 0; i < 3; ++i) {
      const ds_vec3 res = ds_trajectory_residual_core(g, traj_table, lookup_mode, tau);
      w = ds_vec3_sub(x, ds_reference_position_core(g, tau, rot, res));
      r_rx = ds_norm(w);
      tau = ds_div(ds_add(r.r_tx, r_rx), g.sound_speed);
    }
    const ds_vec3 res = ds_trajectory_residual_core(g, traj_table, lookup_mode, tau);
    w = ds_vec3_sub(x, ds_reference_position_core(g, tau, rot, res));
    r_rx = ds_norm(w);

    // Central difference at h = 1e-3 s for reference-point arrival velocity.
    const ds_float h = {1.0e-3f, -4.74974513e-11f};        // 0.001 exact to 48 bits
    const ds_float inv_2h = {500.0f, 0.0f};                // 1 / (2 * 1e-3) = 500 exact
    const ds_float t_plus = ds_add(tau, h);
    const ds_float t_minus = ds_sub(tau, h);
    ds_mat3 rot_h;
    const ds_vec3 p_plus = ds_reference_position_core(
        g, t_plus, rot_h, ds_trajectory_residual_core(g, traj_table, lookup_mode, t_plus));
    const ds_vec3 p_minus = ds_reference_position_core(
        g, t_minus, rot_h, ds_trajectory_residual_core(g, traj_table, lookup_mode, t_minus));
    v_ref = ds_vec3_scale(ds_vec3_sub(p_plus, p_minus), inv_2h);
  }

  r.tau = tau;
  r.r_rx = r_rx;
  const ds_vec3 w_body = ds_mat3_transpose_mul_vec(rot, w);
  const ds_vec3 v_body = ds_mat3_transpose_mul_vec(rot, v_ref);
  r.wx = ds_to_float(w_body.x);
  r.wy = ds_to_float(w_body.y);
  r.vz = ds_to_float(v_body.z);
  r.vx = ds_to_float(v_body.x);
  r.vy = ds_to_float(v_body.y);
  r.wz = ds_to_float(w_body.z);

  const ds_float s = ds_mul(ds_sub(tau, g.start_time), g.sample_rate);
  r.n0 = ds_floor_int64(s, r.frac0);
  r.phase_ds = ds_frac_cycles(g.carrier, tau);
  r.phase0 = r.phase_ds.hi + r.phase_ds.lo;
  if (r.phase0 >= 1.0f) r.phase0 -= 1.0f;
  if (r.phase0 < 0.0f) r.phase0 += 1.0f;
  return r;
}

/// Snell/Fermat two-medium refracted one-way travel time in ds_float (8 Newton steps).
SONAR_DS_INLINE ds_float ds_refracted_time_core(
    ds_vec3 sensor, ds_vec3 x, ds_float c_water, ds_float c_sediment, ds_float interface_z) {
  const ds_float a = ds_sub(interface_z, sensor.z);
  const ds_float b = ds_sub(x.z, interface_z);
  if (!(ds_to_float(a) > 0.0f) || !(ds_to_float(b) > 0.0f)) {
    return ds_div(ds_norm(ds_vec3_sub(x, sensor)), c_water);
  }
  const ds_float dx = ds_sub(x.x, sensor.x);
  const ds_float dy = ds_sub(x.y, sensor.y);
  const ds_float dist = ds_sqrt(ds_add(ds_mul(dx, dx), ds_mul(dy, dy)));
  const ds_float a2 = ds_mul(a, a);
  const ds_float b2 = ds_mul(b, b);
  ds_float u = ds_div(ds_mul(dist, a), ds_add(a, b));
  for (int i = 0; i < 8; ++i) {
    const ds_float rem = ds_sub(dist, u);
    const ds_float l1 = ds_sqrt(ds_add(ds_mul(u, u), a2));
    const ds_float l2 = ds_sqrt(ds_add(ds_mul(rem, rem), b2));
    const ds_float f = ds_sub(ds_div(u, ds_mul(c_water, l1)), ds_div(rem, ds_mul(c_sediment, l2)));
    const ds_float df = ds_add(ds_div(a2, ds_mul(c_water, ds_mul(l1, ds_mul(l1, l1)))),
                               ds_div(b2, ds_mul(c_sediment, ds_mul(l2, ds_mul(l2, l2)))));
    u = ds_sub(u, ds_div(f, df));
    if (ds_to_float(u) < 0.0f) u = {0.0f, 0.0f};
    if (ds_cmp(u, dist) > 0) u = dist;
  }
  const ds_float rem = ds_sub(dist, u);
  return ds_add(ds_div(ds_sqrt(ds_add(ds_mul(u, u), a2)), c_water),
                ds_div(ds_sqrt(ds_add(ds_mul(rem, rem), b2)), c_sediment));
}

}  // namespace sonar

// BEGIN_SONAR_DS_HOST_ONLY
#ifndef __METAL_VERSION__
#include "sonar/core/vec.hpp"

namespace sonar {

inline ds_float ds_from_double(double d) {
  if (!std::isfinite(d)) return {static_cast<float>(d), 0.0f};
  const auto hi = static_cast<float>(d);
  const auto lo = static_cast<float>(d - static_cast<double>(hi));
  return {hi, lo};
}

inline double ds_to_double(ds_float a) {
  return static_cast<double>(a.hi) + static_cast<double>(a.lo);
}

inline ds_vec3 ds_vec3_from_double(const Vec3d& v) {
  return {ds_from_double(v.x), ds_from_double(v.y), ds_from_double(v.z)};
}

inline Vec3d ds_vec3_to_double(ds_vec3 v) {
  return {ds_to_double(v.x), ds_to_double(v.y), ds_to_double(v.z)};
}

inline ds_mat3 ds_mat3_from_double(const Mat3d& m) {
  ds_mat3 out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) out.m[r][c] = ds_from_double(m.m[r][c]);
  }
  return out;
}

/// Host C++ wrapper executing the exact Metal `ds_arrival_time_core` solver on `ds_float` inputs
/// converted from `double`, enabling Linux CI tests to measure numerical parity against FP64.
inline ds_float ds_arrival_time(
    const Vec3d& tx_pos, const Vec3d& tx_vel, const Vec3d& rx_pos, const Vec3d& rx_vel,
    const Vec3d& path_q, const Vec3d& path_q_vel, const Vec3d& path_p, const Vec3d& path_p_vel,
    double c, double u, double& r_out, double& r_back,
    const Vec3d& accel = Vec3d{}, int passes_out = 4, int passes_back = 4) {
  ds_float ro{}, rb{};
  const ds_float t = ds_arrival_time_core(
      ds_vec3_from_double(tx_pos), ds_vec3_from_double(tx_vel),
      ds_vec3_from_double(rx_pos), ds_vec3_from_double(rx_vel),
      ds_vec3_from_double(path_q), ds_vec3_from_double(path_q_vel),
      ds_vec3_from_double(path_p), ds_vec3_from_double(path_p_vel),
      ds_vec3_from_double(accel), ds_from_double(c), ds_from_double(u),
      passes_out, passes_back, ro, rb);
  r_out = ds_to_double(ro);
  r_back = ds_to_double(rb);
  return t;
}

/// Host C++ wrapper executing the exact Metal `ds_reference_delay_core` solver.
inline DsRefDelay ds_reference_delay(
    const Vec3d& tx_pos, const Vec3d& tx_dir, int tx_plane_wave,
    const Vec3d& rx_pos, const Vec3d& rx_vel, const Vec3d& rx_rpy, const Vec3d& rx_rates,
    const Vec3d& ref_lever, const Mat3d& rot0, int static_attitude,
    double sound_speed, double start_time, double sample_rate, double carrier,
    const Vec3d& point, bool stop_and_hop = false,
    const DsTrajEntry* traj_table = nullptr, std::int64_t traj_offset = 0,
    std::int32_t traj_count = 0, double traj_t0 = 0.0, double traj_dt = 1.0,
    std::int32_t lookup_mode = 0) {
  DsBpGroup g{};
  g.tx_pos = ds_vec3_from_double(tx_pos);
  g.tx_dir = ds_vec3_from_double(tx_dir);
  g.tx_plane_wave = tx_plane_wave;
  g.static_attitude = static_attitude;
  g.rx_pos = ds_vec3_from_double(rx_pos);
  g.rx_vel = ds_vec3_from_double(rx_vel);
  g.rx_rpy = ds_vec3_from_double(rx_rpy);
  g.rx_rates = ds_vec3_from_double(rx_rates);
  g.ref_lever = ds_vec3_from_double(ref_lever);
  g.rot0 = ds_mat3_from_double(rot0);
  g.sound_speed = ds_from_double(sound_speed);
  g.start_time = ds_from_double(start_time);
  g.sample_rate = ds_from_double(sample_rate);
  g.carrier = ds_from_double(carrier);
  g.traj_offset = traj_offset;
  g.traj_count = traj_count;
  g.traj_t0 = ds_from_double(traj_t0);
  g.traj_dt = ds_from_double(traj_dt);
  return ds_reference_delay_core(g, ds_vec3_from_double(point), stop_and_hop, traj_table, lookup_mode);
}

}  // namespace sonar
#endif
// END_SONAR_DS_HOST_ONLY
