// The far-field beamformers in their batched form: what the CUDA backend runs.
//
// The reference host code (beamform.cpp) works bearing by bearing and sub-band by sub-band
// on the CPU threads. Here the same sums are a short sequence of whole-array steps on an
// executor (sonar/dsp/exec_host.hpp): CudaExec in beamform_cuda.cu, and HostExec in
// beamform.cpp so that this formulation is tested on a machine without a device.
//
//   farfield   transform of every channel; the weighted, steered sum for every bearing and
//              bin (FarfieldSumKernel); inverse transform of every beam.
//   mvdr       transform of every channel; then, for as many sub-bands at a time as the
//              memory budget allows: the sub-band of every channel in time (MvdrBandKernel,
//              one batched inverse transform, MvdrTransposeKernel); x x^H of every range
//              block and their sum (MvdrOuterKernel, MvdrTotalKernel); the training covariance
//              of every block with its loading and its Cholesky factor (MvdrFactorKernel);
//              the weights of every block and bearing (MvdrSolveKernel); the weights applied
//              and the sub-bands summed (MvdrApplyKernel).
//
// The covariances are accumulated in double precision from the single-precision samples
// (the reference forms each block's product in single precision), so the two agree to the
// rounding of the reference, magnified by the conditioning of the loaded covariance.
//
// C++17: this header is compiled by nvcc.
#pragma once

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "sonar/live/beamform_kernel.hpp"

namespace sonar::live {

/// Seconds in each step of the batched beamformers since the last reset, and calls.
struct BeamformProfile {
  double transfer = 0.0;   ///< uploads and downloads
  double transform = 0.0;  ///< the transforms of the channels (both beamformers) and of the beams (far field)
  double sum = 0.0;        ///< FarfieldSumKernel
  double band = 0.0;       ///< MvdrBandKernel, the sub-band transforms, MvdrTransposeKernel
  double outer = 0.0;      ///< MvdrOuterKernel, MvdrTotalKernel
  double factor = 0.0;     ///< MvdrFactorKernel
  double solve = 0.0;      ///< MvdrSteerKernel, MvdrSolveKernel
  double apply = 0.0;      ///< MvdrApplyKernel
  std::int64_t farfield_calls = 0, mvdr_calls = 0;
};

class BeamformStopwatch {
 public:
  BeamformStopwatch() : t_(std::chrono::steady_clock::now()) {}
  void lap(double& to) {
    const auto now = std::chrono::steady_clock::now();
    to += std::chrono::duration<double>(now - t_).count();
    t_ = now;
  }

 private:
  std::chrono::steady_clock::time_point t_;
};

/// `samples` [n_el][n] interleaved complex (conditioned), `w` [n_el], `tau` [n_b][n_el];
/// `out` [n_b][n] interleaved complex.
/// The beams left where they were made (the executor's memory), [n_b][n] interleaved complex: what farfield_batched
/// downloads, and what the tone's Doppler filter bank takes on the device (doppler_batched.hpp).
template <class Exec>
auto farfield_batched_device(Exec& ex, const float* samples, const float* w, const double* tau, std::int64_t n,
                             std::int64_t n_el, std::int64_t n_b, double df, double fc, BeamformProfile& profile) {
  BeamformStopwatch watch;
  auto x = ex.upload(samples, static_cast<std::size_t>(2 * n_el * n));
  auto d_w = ex.upload(w, static_cast<std::size_t>(n_el));
  auto d_tau = ex.upload(tau, static_cast<std::size_t>(n_b * n_el));
  auto beams = ex.template alloc<float>(static_cast<std::size_t>(2 * n_b * n));
  watch.lap(profile.transfer);
  ex.fft(x.data(), n, n_el, false);
  watch.lap(profile.transform);
  ex.run(n_b * n, FarfieldSumKernel{x.data(), d_w.data(), d_tau.data(), beams.data(), n, n_el, df, fc,
                                    1.0F / static_cast<float>(n)});
  watch.lap(profile.sum);
  ex.fft(beams.data(), n, n_b, true);
  watch.lap(profile.transform);
  ++profile.farfield_calls;
  return beams;
}

template <class Exec>
void farfield_batched(Exec& ex, const float* samples, const float* w, const double* tau, std::int64_t n,
                      std::int64_t n_el, std::int64_t n_b, double df, double fc, float* out, BeamformProfile& profile) {
  auto beams = farfield_batched_device(ex, samples, w, tau, n, n_el, n_b, df, fc, profile);
  BeamformStopwatch watch;
  ex.download(beams, out);
  watch.lap(profile.transfer);
}

/// The noise floor of an n_el x n_el covariance (beamform.hpp; defined in beamform.cpp, host only).
double mvdr_noise_floor(const double* covariance, std::int64_t n_el);

/// The white-noise-gain constraint of one (sub-band, block) (MvdrOptions::wng_db; beamform.cpp, host only; flank.py
/// _wng_limit the same): `r` the unloaded training covariance [n_el][n_el] row major, `load` the loading the weights were
/// made with, `a` [n_b][n_el] the steering vectors, `coeff` [n_b][n_el] their n_el conj(w). Each beam whose noise gain
/// n_el |w|^2 exceeds `kappa` is made again with the least loading >= `load` that meets it (bisection on its logarithm).
/// Returns the number of beams made again.
std::int64_t mvdr_wng_limit(const std::complex<double>* r, std::int64_t n_el, double load, double kappa,
                            const std::complex<double>* a, std::int64_t n_b, std::complex<float>* coeff);

struct MvdrBatchedInput {
  const float* samples;       ///< [n_el][n] interleaved complex (conditioned)
  const double* tau;          ///< [n_b][n_el]
  const std::int32_t* band;   ///< [n] the lower sub-band of each frequency bin, or -1 (mvdr_subband_weights)
  const float* band_weight;   ///< [n] the share of sub-band band[i]; band[i] + 1 takes the rest
  const std::int32_t* sub;    ///< [n_sub] the sub-bands that have bins, increasing
  const double* f_abs;        ///< [n_sub] their centre frequencies, Hz
  std::int64_t n, n_el, n_b, n_sub;
  std::int64_t block, guard_blocks;
  double loading;
  double noise_loading;       ///< the loading is at least this many times the sub-band's noise floor (0: off)
  double wng_kappa;           ///< the white-noise-gain limit as a power ratio (mvdr_wng_limit; 0: off)
  float* coeff_out;           ///< [n_sub][n_blocks][n_b][n_el] complex: the weights applied (n_el conj(w)), or null
};

/// Device memory the sub-band arrays of one run may take, bytes.
constexpr std::int64_t kMvdrBatchBytes = std::int64_t{1} << 30;

/// Result of mvdr_batched.
enum class MvdrBatchedStatus {
  Ok,
  NotPositiveDefinite,  ///< a covariance has no Cholesky factor: the caller uses the reference code (LU)
  Singular,             ///< a^H R^-1 a is zero or not finite somewhere
};

/// `out` [n_b][n] interleaved complex, host memory, written.
template <class Exec>
MvdrBatchedStatus mvdr_batched(Exec& ex, const MvdrBatchedInput& in, float* out, BeamformProfile& profile) {
  BeamformStopwatch watch;
  ++profile.mvdr_calls;
  const std::int64_t n = in.n, n_el = in.n_el, n_b = in.n_b;
  const std::int64_t n_blocks = (n + in.block - 1) / in.block;
  const std::int64_t nn = n_el * n_el;
  auto x = ex.upload(in.samples, static_cast<std::size_t>(2 * n_el * n));
  auto d_tau = ex.upload(in.tau, static_cast<std::size_t>(n_b * n_el));
  auto d_band = ex.upload(in.band, static_cast<std::size_t>(n));
  auto d_band_weight = ex.upload(in.band_weight, static_cast<std::size_t>(n));
  auto d_out = ex.template alloc<float>(static_cast<std::size_t>(2 * n_b * n));
  ex.zero(d_out);
  watch.lap(profile.transfer);
  ex.fft(x.data(), n, n_el, false);
  watch.lap(profile.transform);

  // Bytes of the arrays below for one sub-band.
  const std::int64_t per_sub = 2 * (8 * n_el * n) + 2 * (16 * n_blocks * nn) + 16 * nn + 24 * n_blocks * n_b * n_el +
                               16 * n_b * n_el + 4 * n_blocks * (n_b + 1);
  std::int64_t run = kMvdrBatchBytes / per_sub;
  if (run < 1) run = 1;
  if (run > in.n_sub) run = in.n_sub;
  const auto count = [&](std::int64_t per) { return static_cast<std::size_t>(run * per); };
  auto y = ex.template alloc<float>(count(2 * n_el * n));
  auto xt = ex.template alloc<float>(count(2 * n_el * n));
  auto outer = ex.template alloc<double>(count(2 * n_blocks * nn));
  auto total = ex.template alloc<double>(count(2 * nn));
  auto r = ex.template alloc<double>(count(2 * n_blocks * nn));
  auto steer = ex.template alloc<double>(count(2 * n_b * n_el));
  auto work = ex.template alloc<double>(count(2 * n_blocks * n_b * n_el));
  auto coeff = ex.template alloc<float>(count(2 * n_blocks * n_b * n_el));
  auto status = ex.template alloc<std::int32_t>(count(n_blocks));
  auto singular = ex.template alloc<std::int32_t>(count(n_blocks * n_b));
  std::vector<std::int32_t> h_status(count(n_blocks)), h_singular(count(n_blocks * n_b));
  std::vector<double> h_total(count(2 * nn)), h_floor(static_cast<std::size_t>(run), 0.0);
  std::vector<double> h_outer, h_steer;
  std::vector<float> h_coeff;
  if (in.wng_kappa > 0.0 || in.coeff_out != nullptr) h_coeff.resize(count(2 * n_blocks * n_b * n_el));
  if (in.wng_kappa > 0.0) {
    h_outer.resize(count(2 * n_blocks * nn));
    h_steer.resize(count(2 * n_b * n_el));
  }
  const std::int64_t n_groups = (n_b + kMvdrApplyGroup - 1) / kMvdrApplyGroup;

  MvdrBatchedStatus result = MvdrBatchedStatus::Ok;
  for (std::int64_t first = 0; first < in.n_sub; first += run) {
    const std::int64_t n_sub = in.n_sub - first < run ? in.n_sub - first : run;
    auto d_sub = ex.upload(in.sub + first, static_cast<std::size_t>(n_sub));
    auto d_f = ex.upload(in.f_abs + first, static_cast<std::size_t>(n_sub));
    ex.run(n_sub * n_el * n, MvdrBandKernel{x.data(), d_band.data(), d_band_weight.data(), d_sub.data(), y.data(), n, n_el,
                                            1.0F / static_cast<float>(n)});
    ex.fft(y.data(), n, n_sub * n_el, true);
    ex.run(n_sub * n * n_el, MvdrTransposeKernel{y.data(), xt.data(), n, n_el});
    watch.lap(profile.band);
    ex.run(n_sub * n_blocks * nn, MvdrOuterKernel{xt.data(), outer.data(), n, n_el, n_blocks, in.block});
    ex.run(n_sub * nn, MvdrTotalKernel{outer.data(), total.data(), n_el, n_blocks});
    watch.lap(profile.outer);
    // The loading's lower bound: noise_loading times each sub-band's noise floor, from its covariance over the whole
    // record (a few n_el x n_el eigenvalue problems, on the host: beamform.cpp mvdr_noise_floor).
    std::fill(h_floor.begin(), h_floor.end(), 0.0);
    if (in.noise_loading > 0.0) {
      ex.download(total, h_total.data());
      for (std::int64_t s = 0; s < n_sub; ++s) {
        h_floor[static_cast<std::size_t>(s)] =
            in.noise_loading * mvdr_noise_floor(h_total.data() + 2 * s * nn, n_el) / static_cast<double>(n);
      }
    }
    auto d_floor = ex.upload(h_floor.data(), static_cast<std::size_t>(n_sub));
    ex.run(n_sub * n_blocks, MvdrFactorKernel{outer.data(), total.data(), d_floor.data(), r.data(), status.data(), n, n_el,
                                              n_blocks, in.block, in.guard_blocks, in.loading});
    watch.lap(profile.factor);
    ex.run(n_sub * n_b * n_el, MvdrSteerKernel{d_tau.data(), d_f.data(), steer.data(), n_el, n_b});
    ex.run(n_sub * n_blocks * n_b, MvdrSolveKernel{r.data(), status.data(), steer.data(), work.data(), coeff.data(),
                                                   singular.data(), n_el, n_blocks, n_b});
    watch.lap(profile.solve);
    ex.download(status, h_status.data());
    ex.download(singular, h_singular.data());
    watch.lap(profile.transfer);
    for (std::int64_t k = 0; k < n_sub * n_blocks; ++k) {
      if (h_status[static_cast<std::size_t>(k)] != 0) return MvdrBatchedStatus::NotPositiveDefinite;
    }
    for (std::int64_t k = 0; k < n_sub * n_blocks * n_b; ++k) {
      if (h_singular[static_cast<std::size_t>(k)] != 0) result = MvdrBatchedStatus::Singular;
    }
    if (in.wng_kappa > 0.0 || in.coeff_out != nullptr) {
      // The white-noise-gain limit on the host (mvdr_wng_limit), for the few beams that exceed it, and the weights kept.
      ex.download(coeff, h_coeff.data());
      if (in.wng_kappa > 0.0) {
        bool loaded = false;
        std::int64_t changed = 0;
        for (std::int64_t s = 0; s < n_sub; ++s) {
          for (std::int64_t i = 0; i < n_blocks; ++i) {
            auto* cf = reinterpret_cast<std::complex<float>*>(h_coeff.data()) + (s * n_blocks + i) * n_b * n_el;
            bool over = false;
            for (std::int64_t b = 0; b < n_b && !over; ++b) {
              double norm = 0.0;
              for (std::int64_t e = 0; e < n_el; ++e) norm += std::norm(std::complex<double>(cf[b * n_el + e]));
              over = norm / static_cast<double>(n_el) > in.wng_kappa;
            }
            if (!over) continue;
            if (!loaded) {
              ex.download(outer, h_outer.data());
              ex.download(total, h_total.data());
              ex.download(steer, h_steer.data());
              loaded = true;
            }
            // The block's training covariance and loading, as MvdrFactorKernel forms them.
            const std::int64_t j0 = i - in.guard_blocks > 0 ? i - in.guard_blocks : 0;
            const std::int64_t j1 = i + in.guard_blocks + 1 < n_blocks ? i + in.guard_blocks + 1 : n_blocks;
            std::int64_t cnt = n;
            for (std::int64_t j = j0; j < j1; ++j) cnt -= (j + 1) * in.block <= n ? in.block : n - j * in.block;
            std::vector<std::complex<double>> rr(static_cast<std::size_t>(nn));
            double trace = 0.0;
            for (std::int64_t p = 0; p < n_el; ++p) {
              for (std::int64_t q = 0; q <= p; ++q) {
                const std::int64_t at = 2 * (p * n_el + q);
                double re = h_total[static_cast<std::size_t>(2 * s * nn + at)], im = h_total[static_cast<std::size_t>(2 * s * nn + at + 1)];
                for (std::int64_t j = j0; j < j1; ++j) {
                  re -= h_outer[static_cast<std::size_t>(2 * (s * n_blocks + j) * nn + at)];
                  im -= h_outer[static_cast<std::size_t>(2 * (s * n_blocks + j) * nn + at + 1)];
                }
                const std::complex<double> v(re / static_cast<double>(cnt), p == q ? 0.0 : im / static_cast<double>(cnt));
                rr[static_cast<std::size_t>(p * n_el + q)] = v;
                rr[static_cast<std::size_t>(q * n_el + p)] = std::conj(v);
              }
              trace += rr[static_cast<std::size_t>(p * n_el + p)].real();
            }
            const double by_power = in.loading * (trace / static_cast<double>(n_el));
            const double load = by_power > h_floor[static_cast<std::size_t>(s)] ? by_power : h_floor[static_cast<std::size_t>(s)];
            changed += mvdr_wng_limit(rr.data(), n_el, load, in.wng_kappa,
                                      reinterpret_cast<const std::complex<double>*>(h_steer.data()) + s * n_b * n_el, n_b, cf);
          }
        }
        if (changed > 0) coeff = ex.upload(h_coeff.data(), h_coeff.size());
      }
      if (in.coeff_out != nullptr) {
        std::copy(h_coeff.begin(), h_coeff.begin() + 2 * n_sub * n_blocks * n_b * n_el,
                  in.coeff_out + 2 * first * n_blocks * n_b * n_el);
      }
    }
    ex.run(n_groups * n, MvdrApplyKernel{xt.data(), coeff.data(), d_out.data(), n, n_el, n_blocks, n_b, n_sub, in.block});
    watch.lap(profile.apply);
  }
  ex.download(d_out, out);
  watch.lap(profile.transfer);
  return result;
}

}  // namespace sonar::live
