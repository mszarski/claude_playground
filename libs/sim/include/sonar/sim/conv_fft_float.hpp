// The convolution seabed's FFT stage in single precision (sonar-jc0k): a radix-2 Stockham FFT (one butterfly a thread,
// one dispatch a stage, out of place between two buffers; Govindaraju et al. 2008, "High performance discrete Fourier
// transforms on graphics processors", the radix-2 FftIteration: via secondary, the standard algorithm) and the
// per-bin multiply-accumulate of the trains' spectra with the compressed pulse's, written once in the dialect shared by
// MSL 3.0 and C++20 so the host runs the same source (conv_seabed.cpp `conv_seabed_ping_float_host`, the Metal
// path's emulation; tests/python/test_conv_seabed_cpp.py).
//
// Size limits: n a power of two (the convolution bed's n_fft always is: fast_seabed.py rounds it up), n >= 2; rows x n/2
// butterflies a dispatch below 2^32 (the shader's thread index is a uint); two float2 buffers of rows x n (the trains
// [n_knots, M, n_fft] and their ping-pong copy). Twiddles from a table exp(-2 pi i k / n), k < n/2, formed on the host
// in double and rounded once to float. Accuracy (ours): float32 FFTs err by ~ log2(n) x 6e-8 of the transform's RMS;
// measured against the double path in the test.
#pragma once

#include "sonar/core/ds_float.hpp"

namespace sonar {

struct ConvFftParams {
  sonar_ds_int64 n;        ///< transform length (power of two)
  sonar_ds_int64 rows;     ///< transforms in the batch
  sonar_ds_int64 ns;       ///< this stage's half-span: 1, 2, 4, ..., n / 2
  sonar_ds_int32 inverse;  ///< 1: exp(+2 pi i ...) (no 1/n scaling)
  sonar_ds_int32 pad0;
};

/// Butterfly t (0 <= t < rows n / 2) of one Stockham stage: src -> dst, interleaved (re, im) rows of n.
SONAR_DS_INLINE void conv_fft_butterfly(SONAR_DS_ADDRESS_CONST ConvFftParams& p, sonar_ds_int64 t,
                                        SONAR_DS_ADDRESS_DEVICE_IN float* src, SONAR_DS_ADDRESS_DEVICE float* dst,
                                        SONAR_DS_ADDRESS_DEVICE_IN float* tw) {
  const sonar_ds_int64 half = p.n / 2;
  const sonar_ds_int64 row = t / half;
  const sonar_ds_int64 j = t % half;
  const sonar_ds_int64 base = 2 * row * p.n;
  const float ar = src[base + 2 * j];
  const float ai = src[base + 2 * j + 1];
  const float br = src[base + 2 * (j + half)];
  const float bi = src[base + 2 * (j + half) + 1];
  const sonar_ds_int64 k = j % p.ns;
  const sonar_ds_int64 ti = k * (p.n / (2 * p.ns));
  const float wr = tw[2 * ti];
  const float wi = p.inverse != 0 ? -tw[2 * ti + 1] : tw[2 * ti + 1];
  const float xr = br * wr - bi * wi;
  const float xi = br * wi + bi * wr;
  const sonar_ds_int64 d = (j / p.ns) * p.ns * 2 + k;
  dst[base + 2 * d] = ar + xr;
  dst[base + 2 * d + 1] = ai + xi;
  dst[base + 2 * (d + p.ns)] = ar - xr;
  dst[base + 2 * (d + p.ns) + 1] = ai - xi;
}

struct ConvMacParams {
  sonar_ds_int64 n;        ///< n_fft
  sonar_ds_int64 M;        ///< elements
  sonar_ds_int32 n_knots;
  sonar_ds_int32 pad0;
};

/// spec[m, j] += sum_k F[k, m, j] P[k, j] for t = m n + j (one bin's trains' spectra F [n_knots, M, n], the bin's pulse
/// spectra P [n_knots, n], the spectrum accumulated over bins spec [M, n]; interleaved complex float).
SONAR_DS_INLINE void conv_fft_mac(SONAR_DS_ADDRESS_CONST ConvMacParams& p, sonar_ds_int64 t,
                                  SONAR_DS_ADDRESS_DEVICE_IN float* F, SONAR_DS_ADDRESS_DEVICE_IN float* P,
                                  SONAR_DS_ADDRESS_DEVICE float* spec) {
  const sonar_ds_int64 m = t / p.n;
  const sonar_ds_int64 j = t % p.n;
  float sr = spec[2 * t];
  float si = spec[2 * t + 1];
  for (int k = 0; k < p.n_knots; ++k) {
    const sonar_ds_int64 f = 2 * ((k * p.M + m) * p.n + j);
    const sonar_ds_int64 q = 2 * (k * p.n + j);
    sr += F[f] * P[q] - F[f + 1] * P[q + 1];
    si += F[f] * P[q + 1] + F[f + 1] * P[q];
  }
  spec[2 * t] = sr;
  spec[2 * t + 1] = si;
}

}  // namespace sonar
