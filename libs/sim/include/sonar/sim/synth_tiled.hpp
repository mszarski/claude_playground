// Two-stage zero-atomic sample-tiled echo synthesis (Stage A: pair preparation + culling;
// Stage B: sample-tile accumulation in deterministic path order).
// Shared between the CUDA backend (synth_cuda.cu) and host parity tests (test_sim_synth.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "sonar/sim/synth_kernel.hpp"

namespace sonar::sim {

inline constexpr std::int64_t kSynthTileSamples = 512;
inline constexpr int kSynthTileThreads = 64;
inline constexpr int kSynthPathBatch = 8;
inline constexpr std::int64_t kSynthMaxPairsPerBatch = 262144;

/// Compact pre-evaluated descriptor for one active (channel, path) pair.
struct PreparedSynthPair {
  double t0;
  double tm;
  double t1;
  double ua;
  double ub;
  double start;
  double inv_fs;
  double a_re;
  double a_im;
  std::int64_t n_first;
  std::int64_t n_last;
  int aux;  // analytic: n_knots (1 or 16); sampled (type 3): flat ? 1 : 0
  int pad;
  double knot[kMaxEnvelopeBands];
};

/// Stage A: evaluate retarded arrival endpoints, sample window overlap, directivity, spreading,
/// and frequency-dependent absorption knots for (rx[ic], paths[ip]). Returns false when culled.
SONAR_HD inline bool prepare_synth_pair(const SynthParams& params, const SynthElement& e,
                                        const SynthPath& path, PreparedSynthPair& out) {
  if (path.amp_re == 0.0f && path.amp_im == 0.0f) return false;
  const WaveformParams& w = params.waveform;
  const double c = params.sound_speed;
  const double T = w.duration;

  double ro0 = 0.0, rb0 = 0.0, rom = 0.0, rbm = 0.0, ro1 = 0.0, rb1 = 0.0;
  const double t0 = arrival_time_ext(params, e, path, 0.0, ro0, rb0);
  const double tm = arrival_time_ext(params, e, path, 0.5 * T, rom, rbm);
  const double t1 = arrival_time_ext(params, e, path, T, ro1, rb1);
  // A non-finite arrival is skipped, never cast to an integer below: the host kernel's guard (synth_kernel.hpp pair(),
  // sonar-6u7a), here for CUDA.
  if (!(std::isfinite(t0) && std::isfinite(tm) && std::isfinite(t1))) return false;

  const double fs = params.sample_rate * (1.0 + e.clock_drift);
  const double start = params.start_time + e.clock_offset;
  double nf = std::ceil((t0 - start) * fs);
  double nl = std::floor((t1 - start) * fs);
  if (nf < 0.0) nf = 0.0;
  if (nl > static_cast<double>(params.n_samples - 1)) {
    nl = static_cast<double>(params.n_samples - 1);
  }
  if (nl < nf) return false;

  const double ts_mid = 0.5 * T + rom / c;
  const bool use_traj = (params.trajectory != nullptr && params.n_trajectory >= 2);
  const Vec3d tx_pos = use_traj
                           ? eval_synth_traj_element_pos(params.trajectory, params.n_trajectory,
                                                         params.tx.lever_arm, params.ping_time + 0.5 * T)
                           : (params.tx.position + params.tx.velocity * (0.5 * T));
  const Vec3d rx_pos = use_traj
                           ? eval_synth_traj_element_pos(params.trajectory, params.n_trajectory,
                                                         e.lever_arm, params.ping_time + tm)
                           : (e.position + e.velocity * tm);
  const Vec3d out_dir = (path.q + path.q_velocity * ts_mid + path.q_accel * (0.5 * ts_mid * ts_mid) - tx_pos) / rom;
  const Vec3d back_dir = (path.p + path.p_velocity * ts_mid + path.p_accel * (0.5 * ts_mid * ts_mid) - rx_pos) / rbm;
  double gain = w.amplitude;
  if (params.spreading) gain /= (rom * rbm);
  const double path_len = rom + rbm;
  const double f_ref = params.center_frequency;

  if (w.type == 3) {
    const EnvelopeTable& tb = params.envelope;
    const int n_bands = tb.n_bands;
    for (int i = 0; i < n_bands; ++i) {
      const double freq = tb.knot_frequency[i];
      const double ratio = f_ref > 0.0 ? freq / f_ref : 1.0;
      out.knot[i] = gain *
                    tx_directivity(params.tx, out_dir, ratio) *
                    directivity(e.axes, e.beamwidth_az, e.beamwidth_el, back_dir, ratio) *
                    std::pow(10.0, -absorption_db_per_m(params, freq) * path_len / 20.0);
    }
    for (int i = n_bands; i < kMaxEnvelopeBands; ++i) out.knot[i] = 0.0;
    bool flat = true;
    for (int i = 1; i < n_bands; ++i) {
      if (std::fabs(out.knot[i] - out.knot[0]) > 1e-12 * std::fabs(out.knot[0])) flat = false;
    }
    if (flat && out.knot[0] == 0.0) return false;
    out.aux = flat ? 1 : 0;
  } else {
    constexpr int kKnots = 16;
    const bool swept = (w.type == 1 || w.type == 4) && w.f_stop != w.f_start;
    const int n_knots = swept ? kKnots : 1;
    bool any_knot = false;
    for (int i = 0; i <= n_knots; ++i) {
      double freq = 0.0;
      if (w.type == 1 && swept) {
        freq = w.f_start + (w.f_stop - w.f_start) * i / n_knots;
      } else if (w.type == 4 && swept) {
        const double s = static_cast<double>(i) / n_knots;
        freq = 1.0 / ((1.0 - s) / w.f_start + s / w.f_stop);
      } else {
        freq = (w.type == 0 || w.type == 1 || w.type == 4) ? w.f_start : 0.5 * (w.f_start + w.f_stop);
      }
      const double ratio = f_ref > 0.0 ? freq / f_ref : 1.0;
      const double kv = gain *
                        tx_directivity(params.tx, out_dir, ratio) *
                        directivity(e.axes, e.beamwidth_az, e.beamwidth_el, back_dir, ratio) *
                        std::pow(10.0, -absorption_db_per_m(params, freq) * path_len / 20.0);
      out.knot[i] = kv;
      if (kv != 0.0) any_knot = true;
    }
    if (!any_knot) return false;
    for (int i = n_knots + 1; i < kMaxEnvelopeBands; ++i) out.knot[i] = 0.0;
    out.aux = n_knots;
  }

  const double d_m = (tm - t0) * (tm - t1);
  const double d_1 = (t1 - t0) * (t1 - tm);
  out.t0 = t0;
  out.tm = tm;
  out.t1 = t1;
  out.ua = 0.5 * T / d_m;
  out.ub = T / d_1;
  out.start = start;
  out.inv_fs = 1.0 / fs;
  out.a_re = static_cast<double>(path.amp_re);
  out.a_im = static_cast<double>(path.amp_im);
  out.n_first = static_cast<std::int64_t>(nf);
  out.n_last = static_cast<std::int64_t>(nl);
  out.pad = 0;
  return true;
}

/// Stage B helper: evaluate one recurrence block `k = k_first + b_idx` of `p` inside sample
/// tile `[tile_n0, tile_n1]`, writing disjoint sample indices into `tile_out` without atomics.
/// The float tile of the ordered and row kernels: each value rounded to float and added (the bits of before).
struct FloatTileSink {
  float* tile;
  SONAR_HD void real(std::int64_t off, double v) const { tile[off] += static_cast<float>(v); }
  SONAR_HD void complex(std::int64_t off, double re, double im) const {
    tile[2 * off] += static_cast<float>(re);
    tile[2 * off + 1] += static_cast<float>(im);
  }
};

/// `accumulate_synth_tile_pair_block` with its sample values handed to `sink` (real(off, v) or complex(off, re, im),
/// off from tile_n0) instead of added to a float tile: the fixed-point CUDA Stage B (sonar-7n1z) takes them as doubles.
template <typename Sink>
SONAR_HD inline void accumulate_synth_tile_pair_block_to(
    const SynthParams& params, const PreparedSynthPair& p, std::int64_t tile_n0,
    std::int64_t tile_n1, std::int64_t b_idx, std::int64_t k_first, std::int64_t block,
    double u_flat_lo, double u_flat_hi, const Sink& sink) {
  const double pi2 = 6.283185307179586476925;
  const WaveformParams& w = params.waveform;
  const double T = w.duration;
  const bool baseband = params.complex_baseband;
  const std::int64_t n0 = p.n_first + (k_first + b_idx) * block;
  std::int64_t n_end = n0 + block - 1 < p.n_last ? n0 + block - 1 : p.n_last;
  if (n_end > tile_n1) n_end = tile_n1;

  if (w.type == 3) {
    const EnvelopeTable& tb = params.envelope;
    const int n_bands = tb.n_bands;
    const bool flat = p.aux != 0;
    const std::int64_t columns = n_bands + 1;
    const double pos_max = static_cast<double>(tb.n_fine - 3);

    auto cycles = [&](std::int64_t n) {
      const double t = p.start + static_cast<double>(n) * p.inv_fs;
      double cyc = tb.carrier * ((t - p.t0) * (p.ua * (t - p.t1) + p.ub * (t - p.tm)));
      if (baseband) cyc -= params.center_frequency * (params.start_time + static_cast<double>(n) / params.sample_rate);
      return cyc - std::floor(cyc);
    };

    const double c0 = cycles(n0), c1 = cycles(n0 + 1), c2 = cycles(n0 + 2);
    double z_re = std::cos(pi2 * c0), z_im = std::sin(pi2 * c0);
    double r_re = std::cos(pi2 * (c1 - c0)), r_im = std::sin(pi2 * (c1 - c0));
    const double q_re = std::cos(pi2 * (c2 - 2.0 * c1 + c0)), q_im = std::sin(pi2 * (c2 - 2.0 * c1 + c0));

    for (std::int64_t n = n0; n <= n_end; ++n) {
      if (n >= tile_n0) {
        const double t = p.start + static_cast<double>(n) * p.inv_fs;
        const double u = (t - p.t0) * (p.ua * (t - p.t1) + p.ub * (t - p.tm));
        if (u >= 0.0 && u <= T) {
          double pos = u * tb.rate + tb.offset;
          if (pos < 1.0) pos = 1.0;
          if (pos > pos_max) pos = pos_max;
          const auto i0 = static_cast<std::int64_t>(pos);
          const double f = pos - static_cast<double>(i0);
          const double fm = f - 1.0, fp = f + 1.0, f2 = f - 2.0;
          const double wt[4] = {-f * fm * f2 / 6.0, fp * fm * f2 / 2.0, -fp * f * f2 / 2.0, fp * f * fm / 6.0};
          const double* row = tb.data + 2 * (i0 - 1) * columns;
          double e_re = 0.0, e_im = 0.0;
          if (flat) {
            for (int k = 0; k < 4; ++k) {
              const double* v = row + 2 * (k * columns + n_bands);
              e_re += wt[k] * v[0];
              e_im += wt[k] * v[1];
            }
            e_re *= p.knot[0];
            e_im *= p.knot[0];
          } else {
            for (int k = 0; k < 4; ++k) {
              const double* v = row + 2 * k * columns;
              double s_re = 0.0, s_im = 0.0;
              for (int i = 0; i < n_bands; ++i) {
                s_re += p.knot[i] * v[2 * i];
                s_im += p.knot[i] * v[2 * i + 1];
              }
              e_re += wt[k] * s_re;
              e_im += wt[k] * s_im;
            }
          }
          const double b_re = p.a_re * e_re - p.a_im * e_im;
          const double b_im = p.a_re * e_im + p.a_im * e_re;
          const std::int64_t off = n - tile_n0;
          if (baseband) {
            sink.complex(off, b_re * z_re - b_im * z_im, b_re * z_im + b_im * z_re);
          } else {
            sink.real(off, b_re * z_re - b_im * z_im);
          }
        }
      }
      const double nz_re = z_re * r_re - z_im * r_im;
      z_im = z_re * r_im + z_im * r_re;
      z_re = nz_re;
      const double nr_re = r_re * q_re - r_im * q_im;
      r_im = r_re * q_im + r_im * q_re;
      r_re = nr_re;
    }
    return;
  }

  const int n_knots = p.aux;
  const double knots_per_second = static_cast<double>(n_knots) / T;

  auto cycles = [&](std::int64_t n) {
    const double t = p.start + static_cast<double>(n) * p.inv_fs;
    double cyc = waveform_phase(w, (t - p.t0) * (p.ua * (t - p.t1) + p.ub * (t - p.tm)));
    if (baseband) cyc -= params.center_frequency * (params.start_time + static_cast<double>(n) / params.sample_rate);
    return cyc - std::floor(cyc);
  };

  const double c0 = cycles(n0), c1 = cycles(n0 + 1), c2 = cycles(n0 + 2);
  double z_re = std::cos(pi2 * c0), z_im = std::sin(pi2 * c0);
  double r_re = std::cos(pi2 * (c1 - c0)), r_im = std::sin(pi2 * (c1 - c0));
  const double q_re = std::cos(pi2 * (c2 - 2.0 * c1 + c0)), q_im = std::sin(pi2 * (c2 - 2.0 * c1 + c0));

  for (std::int64_t n = n0; n <= n_end; ++n) {
    if (n >= tile_n0) {
      const double t = p.start + static_cast<double>(n) * p.inv_fs;
      const double u = (t - p.t0) * (p.ua * (t - p.t1) + p.ub * (t - p.tm));
      const double env = (u >= u_flat_lo && u <= u_flat_hi) ? 1.0 : waveform_envelope(w, u);
      if (env != 0.0) {
        double x = u * knots_per_second;
        int ik = static_cast<int>(x);
        if (ik > n_knots - 1) ik = n_knots - 1;
        x -= ik;
        const double amp = env * ((1.0 - x) * p.knot[ik] + x * p.knot[ik + 1]);
        if (amp != 0.0) {
          const std::int64_t off = n - tile_n0;
          if (baseband) {
            sink.complex(off, amp * (p.a_re * z_re - p.a_im * z_im), amp * (p.a_re * z_im + p.a_im * z_re));
          } else {
            sink.real(off, amp * (p.a_re * z_re - p.a_im * z_im));
          }
        }
      }
    }
    const double nz_re = z_re * r_re - z_im * r_im;
    z_im = z_re * r_im + z_im * r_re;
    z_re = nz_re;
    const double nr_re = r_re * q_re - r_im * q_im;
    r_im = r_re * q_im + r_im * q_re;
    r_re = nr_re;
  }
}

/// Stage B helper: evaluate one recurrence block `k = k_first + b_idx` of `p` inside sample
/// tile `[tile_n0, tile_n1]`, writing disjoint sample indices into `tile_out` without atomics.
SONAR_HD inline void accumulate_synth_tile_pair_block(
    const SynthParams& params, const PreparedSynthPair& p, std::int64_t tile_n0,
    std::int64_t tile_n1, std::int64_t b_idx, std::int64_t k_first, std::int64_t block,
    double u_flat_lo, double u_flat_hi, float* tile_out) {
  accumulate_synth_tile_pair_block_to(params, p, tile_n0, tile_n1, b_idx, k_first, block, u_flat_lo, u_flat_hi,
                                      FloatTileSink{tile_out});
}

/// Host reference execution of the exact 2-stage tiled synthesis pipeline (for CPU parity tests).
inline void synthesize_tiled_host_reference(const SynthParams& params,
                                            const std::vector<SynthElement>& rx,
                                            const std::vector<SynthPath>& paths, float* out,
                                            std::int64_t max_pairs_per_batch = kSynthMaxPairsPerBatch) {
  if (params.n_samples <= 0 || rx.empty() || paths.empty()) return;
  SynthParams resolved = params;
  if (resolved.hfm_reseed_interval == 0) resolved.hfm_reseed_interval = hfm_reseed_default(Backend::Cuda);

  const auto n_channels = static_cast<std::int64_t>(rx.size());
  const auto n_paths = static_cast<std::int64_t>(paths.size());
  const std::int64_t stride = resolved.complex_baseband ? 2 : 1;
  const std::int64_t block =
      resolved.waveform.type == 4 ? static_cast<std::int64_t>(resolved.hfm_reseed_interval) : 16;

  double u_flat_lo = 1.0, u_flat_hi = -1.0;
  if (resolved.waveform.type != 2 && resolved.waveform.type != 3) {
    if (resolved.waveform.window_alpha <= 0.0) {
      u_flat_lo = 0.0;
      u_flat_hi = resolved.waveform.duration;
    } else if (resolved.waveform.window_alpha < 1.0) {
      const double T = resolved.waveform.duration;
      u_flat_lo = (0.5 * resolved.waveform.window_alpha * T) * (1.0 + 1e-11);
      u_flat_hi = ((1.0 - 0.5 * resolved.waveform.window_alpha) * T) * (1.0 - 1e-11);
    }
  }

  std::int64_t chunk_paths = max_pairs_per_batch / n_channels;
  if (chunk_paths < 1) chunk_paths = 1;
  if (chunk_paths > n_paths) chunk_paths = n_paths;

  std::vector<PreparedSynthPair> prepared(static_cast<std::size_t>(n_channels * chunk_paths));
  std::vector<std::uint8_t> active_flag(static_cast<std::size_t>(n_channels * chunk_paths), 0);
  std::vector<std::int32_t> active_idx(static_cast<std::size_t>(n_channels * chunk_paths), 0);
  std::vector<std::int32_t> active_count(static_cast<std::size_t>(n_channels), 0);

  const std::int64_t n_tiles = (resolved.n_samples + kSynthTileSamples - 1) / kSynthTileSamples;

  for (std::int64_t path_off = 0; path_off < n_paths; path_off += chunk_paths) {
    const std::int64_t batch_paths =
        path_off + chunk_paths <= n_paths ? chunk_paths : (n_paths - path_off);

    // Stage A1: prepare pairs & cull.
    for (std::int64_t ic = 0; ic < n_channels; ++ic) {
      for (std::int64_t ip = 0; ip < batch_paths; ++ip) {
        const auto slot = static_cast<std::size_t>(ic * batch_paths + ip);
        active_flag[slot] =
            prepare_synth_pair(resolved, rx[static_cast<std::size_t>(ic)],
                               paths[static_cast<std::size_t>(path_off + ip)], prepared[slot])
                ? 1U
                : 0U;
      }
    }

    // Stage A2: deterministic per-channel active compaction.
    for (std::int64_t ic = 0; ic < n_channels; ++ic) {
      std::int32_t cnt = 0;
      for (std::int64_t ip = 0; ip < batch_paths; ++ip) {
        if (active_flag[static_cast<std::size_t>(ic * batch_paths + ip)] != 0U) {
          active_idx[static_cast<std::size_t>(ic * batch_paths + cnt)] = static_cast<std::int32_t>(ip);
          ++cnt;
        }
      }
      active_count[static_cast<std::size_t>(ic)] = cnt;
    }

    // Stage B: zero-atomic tile accumulation in deterministic path order.
    float s_tile[kSynthTileSamples * 2];
    for (std::int64_t ic = 0; ic < n_channels; ++ic) {
      const std::int32_t cnt = active_count[static_cast<std::size_t>(ic)];
      if (cnt == 0) continue;
      for (std::int64_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
        const std::int64_t tile_n0 = tile_idx * kSynthTileSamples;
        const std::int64_t tile_n1 = tile_n0 + kSynthTileSamples - 1 < resolved.n_samples - 1
                                         ? tile_n0 + kSynthTileSamples - 1
                                         : resolved.n_samples - 1;
        const std::int64_t tile_floats = (tile_n1 - tile_n0 + 1) * stride;
        float* dst = out + (ic * resolved.n_samples + tile_n0) * stride;
        for (std::int64_t i = 0; i < tile_floats; ++i) s_tile[i] = dst[i];

        for (std::int32_t a = 0; a < cnt; ++a) {
          const std::int32_t ip = active_idx[static_cast<std::size_t>(ic * batch_paths + a)];
          const PreparedSynthPair& p = prepared[static_cast<std::size_t>(ic * batch_paths + ip)];
          if (p.n_last < tile_n0 || p.n_first > tile_n1) continue;
          const std::int64_t ov_first = p.n_first > tile_n0 ? p.n_first : tile_n0;
          const std::int64_t ov_last = p.n_last < tile_n1 ? p.n_last : tile_n1;
          const std::int64_t k_first = (ov_first - p.n_first) / block;
          const std::int64_t k_last = (ov_last - p.n_first) / block;
          const std::int64_t n_blocks = k_last - k_first + 1;
          for (std::int64_t b_idx = 0; b_idx < n_blocks; ++b_idx) {
            accumulate_synth_tile_pair_block(resolved, p, tile_n0, tile_n1, b_idx, k_first, block,
                                             u_flat_lo, u_flat_hi, s_tile);
          }
        }

        for (std::int64_t i = 0; i < tile_floats; ++i) dst[i] = s_tile[i];
      }
    }
  }
}

/// The fixed-point accumulation of the CUDA default Stage B (synth_cuda.cu, round 2 of sonar-7n1z): an integer sink.
struct FixedTileSinkHost {
  std::int64_t* acc;
  double scale;
  void real(std::int64_t off, double v) const { acc[off] += std::llrint(v * scale); }
  void complex(std::int64_t off, double re, double im) const {
    acc[2 * off] += std::llrint(re * scale);
    acc[2 * off + 1] += std::llrint(im * scale);
  }
};

/// Host emulation of synth_cuda.cu's fixed-point Stage B, for CPU tests of its bound, scale and rounding: per batch
/// and channel the scale 2^k <= 2^60 / (sum over the active pairs of 2 |a| max knot), every sample value rounded to
/// an integer at that scale and summed exactly, the sum divided by the scale and added to the float record. The
/// result does not depend on the order of the pairs (integer sums), which `n_seg` lets a test confirm.
inline void synthesize_tiled_fixed_host_reference(const SynthParams& params, const std::vector<SynthElement>& rx,
                                                  const std::vector<SynthPath>& paths, float* out,
                                                  std::int64_t max_pairs_per_batch, std::int64_t n_seg = 1) {
  if (params.n_samples <= 0 || rx.empty() || paths.empty()) return;
  SynthParams resolved = params;
  if (resolved.hfm_reseed_interval == 0) resolved.hfm_reseed_interval = hfm_reseed_default(Backend::Cuda);
  const auto n_channels = static_cast<std::int64_t>(rx.size());
  const auto n_paths = static_cast<std::int64_t>(paths.size());
  const std::int64_t stride = resolved.complex_baseband ? 2 : 1;
  const std::int64_t block = resolved.waveform.type == 4 ? static_cast<std::int64_t>(resolved.hfm_reseed_interval) : 16;
  double u_flat_lo = 1.0, u_flat_hi = -1.0;
  if (resolved.waveform.type != 2 && resolved.waveform.type != 3) {
    if (resolved.waveform.window_alpha <= 0.0) {
      u_flat_lo = 0.0;
      u_flat_hi = resolved.waveform.duration;
    } else if (resolved.waveform.window_alpha < 1.0) {
      const double T = resolved.waveform.duration;
      u_flat_lo = (0.5 * resolved.waveform.window_alpha * T) * (1.0 + 1e-11);
      u_flat_hi = ((1.0 - 0.5 * resolved.waveform.window_alpha) * T) * (1.0 - 1e-11);
    }
  }
  double vmax_flat = 0.0, vmax_band = 0.0;
  if (resolved.waveform.type == 3 && resolved.envelope.data != nullptr) {
    const std::int64_t cols = resolved.envelope.n_bands + 1;
    for (std::int64_t m = 0; m < resolved.envelope.n_fine; ++m) {
      for (std::int64_t i = 0; i < cols; ++i) {
        const double* v = resolved.envelope.data + 2 * (m * cols + i);
        const double a = std::hypot(v[0], v[1]);
        if (i == resolved.envelope.n_bands) vmax_flat = std::max(vmax_flat, a); else vmax_band = std::max(vmax_band, a);
      }
    }
  }
  std::int64_t chunk_paths = std::max<std::int64_t>(1, std::min(n_paths, max_pairs_per_batch / n_channels));
  const std::int64_t n_tiles = (resolved.n_samples + kSynthTileSamples - 1) / kSynthTileSamples;
  std::vector<std::int64_t> acc(static_cast<std::size_t>(resolved.n_samples * stride));
  std::vector<PreparedSynthPair> prepared(static_cast<std::size_t>(chunk_paths));
  for (std::int64_t path_off = 0; path_off < n_paths; path_off += chunk_paths) {
    const std::int64_t batch_paths = std::min(chunk_paths, n_paths - path_off);
    for (std::int64_t ic = 0; ic < n_channels; ++ic) {
      std::vector<std::int64_t> active;
      double bound = 0.0;
      for (std::int64_t ip = 0; ip < batch_paths; ++ip) {
        auto& q = prepared[static_cast<std::size_t>(ip)];
        if (!prepare_synth_pair(resolved, rx[static_cast<std::size_t>(ic)], paths[static_cast<std::size_t>(path_off + ip)], q)) continue;
        active.push_back(ip);
        double m = 0.0;
        if (resolved.waveform.type == 3) {
          if (q.aux != 0) m = std::fabs(q.knot[0]) * vmax_flat;
          else for (int i = 0; i < resolved.envelope.n_bands; ++i) m += std::fabs(q.knot[i]) * vmax_band;
        } else {
          for (int i = 0; i <= q.aux && i < kMaxEnvelopeBands; ++i) m = std::fmax(m, std::fabs(q.knot[i]));
        }
        bound += 2.0 * std::hypot(q.a_re, q.a_im) * m;
      }
      if (!(bound > 0.0) || !std::isfinite(bound)) continue;
      int e = 0;
      std::frexp(1.152921504606846976e18 / bound, &e);
      const double sc = std::ldexp(1.0, e - 1);
      std::fill(acc.begin(), acc.end(), 0);
      const auto cnt = static_cast<std::int64_t>(active.size());
      const std::int64_t seg_len = (cnt + n_seg - 1) / n_seg;
      for (std::int64_t seg = n_seg - 1; seg >= 0; --seg) {            // segments in reverse: the order must not matter
        for (std::int64_t a = std::min(cnt, (seg + 1) * seg_len) - 1; a >= seg * seg_len; --a) {
          const auto& q = prepared[static_cast<std::size_t>(active[static_cast<std::size_t>(a)])];
          for (std::int64_t t = 0; t < n_tiles; ++t) {
            const std::int64_t tile_n0 = t * kSynthTileSamples;
            const std::int64_t tile_n1 = std::min(tile_n0 + kSynthTileSamples - 1, resolved.n_samples - 1);
            if (q.n_last < tile_n0 || q.n_first > tile_n1) continue;
            const std::int64_t ov_first = std::max(q.n_first, tile_n0), ov_last = std::min(q.n_last, tile_n1);
            const std::int64_t kf = (ov_first - q.n_first) / block;
            const std::int64_t nb = (ov_last - q.n_first) / block - kf + 1;
            const FixedTileSinkHost sink{acc.data() + tile_n0 * stride, sc};
            for (std::int64_t b = 0; b < nb; ++b) {
              accumulate_synth_tile_pair_block_to(resolved, q, tile_n0, tile_n1, b, kf, block, u_flat_lo, u_flat_hi, sink);
            }
          }
        }
      }
      float* dst = out + ic * resolved.n_samples * stride;
      for (std::size_t i = 0; i < acc.size(); ++i) {
        if (acc[i] != 0) dst[i] += static_cast<float>(static_cast<double>(acc[i]) / sc);
      }
    }
  }
}

/// Host emulation of the CUDA default Stage B (synth_cuda.cu `synth_accumulate_tiles_parallel_kernel`, sonar-7n1z),
/// step for step, for CPU tests of its logic: in each (tile, channel, segment), the next `pairs_at_once` active pairs
/// that overlap the tile within a window of `window` candidates (path order) are evaluated into their own zeroed
/// rows, then added into the tile sample by sample in path order; with `n_seg` > 1 each segment of `seg_len` active
/// pairs sums into a zeroed partial tile and the partials are added to the record in segment order.
inline void synthesize_tiled_parallel_host_reference(const SynthParams& params, const std::vector<SynthElement>& rx,
                                                     const std::vector<SynthPath>& paths, float* out,
                                                     std::int64_t max_pairs_per_batch, int pairs_at_once,
                                                     std::int64_t n_seg, int window = 128) {
  if (params.n_samples <= 0 || rx.empty() || paths.empty()) return;
  SynthParams resolved = params;
  if (resolved.hfm_reseed_interval == 0) resolved.hfm_reseed_interval = hfm_reseed_default(Backend::Cuda);
  const auto n_channels = static_cast<std::int64_t>(rx.size());
  const auto n_paths = static_cast<std::int64_t>(paths.size());
  const std::int64_t stride = resolved.complex_baseband ? 2 : 1;
  const std::int64_t block =
      resolved.waveform.type == 4 ? static_cast<std::int64_t>(resolved.hfm_reseed_interval) : 16;
  double u_flat_lo = 1.0, u_flat_hi = -1.0;
  if (resolved.waveform.type != 2 && resolved.waveform.type != 3) {
    if (resolved.waveform.window_alpha <= 0.0) {
      u_flat_lo = 0.0;
      u_flat_hi = resolved.waveform.duration;
    } else if (resolved.waveform.window_alpha < 1.0) {
      const double T = resolved.waveform.duration;
      u_flat_lo = (0.5 * resolved.waveform.window_alpha * T) * (1.0 + 1e-11);
      u_flat_hi = ((1.0 - 0.5 * resolved.waveform.window_alpha) * T) * (1.0 - 1e-11);
    }
  }
  std::int64_t chunk_paths = max_pairs_per_batch / n_channels;
  if (chunk_paths < 1) chunk_paths = 1;
  if (chunk_paths > n_paths) chunk_paths = n_paths;
  const std::int64_t n_tiles = (resolved.n_samples + kSynthTileSamples - 1) / kSynthTileSamples;
  const std::int64_t row = kSynthTileSamples * stride;
  const std::int64_t per_seg = n_channels * resolved.n_samples * stride;
  std::vector<PreparedSynthPair> prepared(static_cast<std::size_t>(n_channels * chunk_paths));
  std::vector<std::vector<std::int32_t>> active(static_cast<std::size_t>(n_channels));
  std::vector<float> partial(n_seg > 1 ? static_cast<std::size_t>(n_seg * per_seg) : 0U);
  std::vector<float> rows(static_cast<std::size_t>(pairs_at_once * row));
  std::vector<float> s_tile(static_cast<std::size_t>(2 * kSynthTileSamples));
  for (std::int64_t path_off = 0; path_off < n_paths; path_off += chunk_paths) {
    const std::int64_t batch_paths = path_off + chunk_paths <= n_paths ? chunk_paths : (n_paths - path_off);
    std::int64_t max_cnt = 0;
    for (std::int64_t ic = 0; ic < n_channels; ++ic) {
      auto& act = active[static_cast<std::size_t>(ic)];
      act.clear();
      for (std::int64_t ip = 0; ip < batch_paths; ++ip) {
        auto& slot = prepared[static_cast<std::size_t>(ic * batch_paths + ip)];
        if (prepare_synth_pair(resolved, rx[static_cast<std::size_t>(ic)],
                               paths[static_cast<std::size_t>(path_off + ip)], slot)) {
          act.push_back(static_cast<std::int32_t>(ip));
        }
      }
      max_cnt = std::max<std::int64_t>(max_cnt, static_cast<std::int64_t>(act.size()));
    }
    if (max_cnt == 0) continue;
    const std::int64_t seg_len = (max_cnt + n_seg - 1) / n_seg;
    for (std::int64_t seg = 0; seg < n_seg; ++seg) {
      for (std::int64_t ic = 0; ic < n_channels; ++ic) {
        const auto& act = active[static_cast<std::size_t>(ic)];
        const auto cnt = static_cast<std::int64_t>(act.size());
        const std::int64_t a0 = n_seg > 1 ? seg * seg_len : 0;
        const std::int64_t a1 = n_seg > 1 ? std::min(cnt, a0 + seg_len) : cnt;
        for (std::int64_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
          const std::int64_t tile_n0 = tile_idx * kSynthTileSamples;
          const std::int64_t tile_n1 = std::min(tile_n0 + kSynthTileSamples - 1, resolved.n_samples - 1);
          const std::int64_t tile_floats = (tile_n1 - tile_n0 + 1) * stride;
          float* dst = n_seg > 1 ? partial.data() + (seg * n_channels + ic) * resolved.n_samples * stride + tile_n0 * stride
                                 : out + (ic * resolved.n_samples + tile_n0) * stride;
          for (std::int64_t i = 0; i < tile_floats; ++i) s_tile[static_cast<std::size_t>(i)] = n_seg > 1 ? 0.0F : dst[i];
          for (std::int64_t cursor = a0; cursor < a1;) {
            std::vector<std::int32_t> sel;
            std::int64_t next = cursor + window;
            for (std::int64_t idx = cursor; idx < std::min(cursor + window, a1); ++idx) {
              const std::int32_t ip = act[static_cast<std::size_t>(idx)];
              const auto& q = prepared[static_cast<std::size_t>(ic * batch_paths + ip)];
              if (q.n_last < tile_n0 || q.n_first > tile_n1) continue;
              sel.push_back(ip);
              if (static_cast<int>(sel.size()) == pairs_at_once) {
                next = idx + 1;
                break;
              }
            }
            const auto nsel = static_cast<int>(sel.size());
            std::fill(rows.begin(), rows.begin() + nsel * row, 0.0F);
            for (int j = 0; j < nsel; ++j) {
              const auto& q = prepared[static_cast<std::size_t>(ic * batch_paths + sel[static_cast<std::size_t>(j)])];
              const std::int64_t ov_first = q.n_first > tile_n0 ? q.n_first : tile_n0;
              const std::int64_t ov_last = q.n_last < tile_n1 ? q.n_last : tile_n1;
              const std::int64_t kf = (ov_first - q.n_first) / block;
              const std::int64_t nb = (ov_last - q.n_first) / block - kf + 1;
              for (std::int64_t b = 0; b < nb; ++b) {
                accumulate_synth_tile_pair_block(resolved, q, tile_n0, tile_n1, b, kf, block, u_flat_lo, u_flat_hi,
                                                 rows.data() + j * row);
              }
            }
            for (std::int64_t i = 0; i < tile_floats; ++i) {
              float v = s_tile[static_cast<std::size_t>(i)];
              for (int j = 0; j < nsel; ++j) {
                const float c = rows[static_cast<std::size_t>(j * row + i)];
                if (c != 0.0F || std::signbit(c)) v += c;     // __float_as_uint(c) != 0 on the device
              }
              s_tile[static_cast<std::size_t>(i)] = v;
            }
            cursor = std::min(next, a1);
          }
          for (std::int64_t i = 0; i < tile_floats; ++i) dst[i] = s_tile[static_cast<std::size_t>(i)];
        }
      }
    }
    if (n_seg > 1) {
      for (std::int64_t i = 0; i < per_seg; ++i) {
        float v = out[i];
        for (std::int64_t sg = 0; sg < n_seg; ++sg) v += partial[static_cast<std::size_t>(sg * per_seg + i)];
        out[i] = v;
      }
    }
  }
}

}  // namespace sonar::sim
