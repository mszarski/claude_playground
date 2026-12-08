// The synthesis kernel body: one (path, channel) pair. Compiled for host and device.
#pragma once

#include <cmath>
#include <cstdint>

#include "sonar/sim/synth.hpp"

namespace sonar::sim {

/// When a pulse emitted at time u reaches a receiver via path (q, p).
/// Also returns the two leg lengths.
SONAR_INLINE double arrival_time(const SynthElement& tx, const SynthElement& rx,
                                 const SynthPath& path, double c, double u, double& r_out,
                                 double& r_back, const Vec3d& accel = Vec3d{}, int passes_out = 4,
                                 int passes_back = 4) {
  const Vec3d tx_pos = tx.position + tx.velocity * u + accel * (0.5 * u * u);
  // Time the wavefront meets the (slowly moving) outbound point.
  double ts = u;
  for (int i = 0; i < passes_out; ++i) {
    r_out = norm(path.q + path.q_velocity * ts - tx_pos);
    ts = u + r_out / c;
  }
  // Time the scattered sound meets the moving receiver.
  const Vec3d p_pos = path.p + path.p_velocity * ts;
  double t = ts;
  for (int i = 0; i < passes_back; ++i) {
    r_back = norm(p_pos - (rx.position + rx.velocity * t + accel * (0.5 * t * t)));
    t = ts + r_back / c;
  }
  return t;
}

SONAR_INLINE bool vec3_nonzero(const Vec3d& v) {
  return v.x != 0.0 || v.y != 0.0 || v.z != 0.0;
}

/// Generalized two-way arrival-time solver supporting sub-ping C^1 Hermite ownship INS trajectory
/// (`params.trajectory`, `params.n_trajectory >= 2`) and intra-ping reflector acceleration (`path.q_accel`, `path.p_accel`).
/// Falls back bit-identically (0 ULP) to `arrival_time` when neither is active.
SONAR_INLINE double arrival_time_ext(const SynthParams& params, const SynthElement& rx,
                                     const SynthPath& path, double u, double& r_out, double& r_back) {
  const bool use_traj = (params.trajectory != nullptr && params.n_trajectory >= 2);
  const bool has_q_acc = vec3_nonzero(path.q_accel);
  const bool has_p_acc = vec3_nonzero(path.p_accel);
  if (!use_traj && !has_q_acc && !has_p_acc) {
    return arrival_time(params.tx, rx, path, params.sound_speed, u, r_out, r_back,
                        params.platform_acceleration, params.arrival_passes_out, params.arrival_passes_back);
  }
  const double c = params.sound_speed;
  const Vec3d tx_pos = use_traj
                           ? eval_synth_traj_element_pos(params.trajectory, params.n_trajectory,
                                                         params.tx.lever_arm, params.ping_time + u)
                           : (params.tx.position + params.tx.velocity * u +
                              params.platform_acceleration * (0.5 * u * u));
  double ts = u;
  for (int i = 0; i < params.arrival_passes_out; ++i) {
    const Vec3d q_pos = path.q + path.q_velocity * ts + path.q_accel * (0.5 * ts * ts);
    r_out = norm(q_pos - tx_pos);
    ts = u + r_out / c;
  }
  const Vec3d p_pos = path.p + path.p_velocity * ts + path.p_accel * (0.5 * ts * ts);
  double t = ts;
  for (int i = 0; i < params.arrival_passes_back; ++i) {
    const Vec3d rx_pos = use_traj
                             ? eval_synth_traj_element_pos(params.trajectory, params.n_trajectory,
                                                           rx.lever_arm, params.ping_time + t)
                             : (rx.position + rx.velocity * t +
                                params.platform_acceleration * (0.5 * t * t));
    r_back = norm(p_pos - rx_pos);
    t = ts + r_back / c;
  }
  return t;
}

SONAR_INLINE double absorption_db_per_m(const SynthParams& p, double f) {
  const double span = p.absorption_f_max - p.absorption_f_min;
  if (!(span > 0.0)) return p.absorption_db_per_m[0];
  double x = (f - p.absorption_f_min) / span * (kAbsorptionTableSize - 1);
  if (x < 0.0) x = 0.0;
  if (x > kAbsorptionTableSize - 1) x = kAbsorptionTableSize - 1;
  int i = static_cast<int>(x);
  if (i > kAbsorptionTableSize - 2) i = kAbsorptionTableSize - 2;
  const double w = x - i;
  return (1.0 - w) * p.absorption_db_per_m[i] + w * p.absorption_db_per_m[i + 1];
}

/// The transmitter's pattern: a steered line's cone when `line_axis` is set, else the element's.
SONAR_INLINE double tx_directivity(const SynthElement& tx, const Vec3d& dir, double ratio) {
  if (tx.line_axis.x == tx.line_axis.x) {
    return line_directivity(tx.axes, tx.beamwidth_az, tx.beamwidth_el, dir, tx.line_axis, tx.line_offset, ratio);
  }
  return directivity(tx.axes, tx.beamwidth_az, tx.beamwidth_el, dir, ratio);
}

/// Adds `value` to `*dst`. Host: plain add (the caller guarantees one thread per
/// channel). Device: atomic add.
struct HostAccumulate {
  SONAR_HD void operator()(float* dst, float value) const { *dst += value; }
};

template <typename Accumulate>
struct SynthKernel {
  SynthParams params;
  const SynthElement* rx;
  const SynthPath* paths;
  float* out;
  std::int64_t n_channels;
  std::int64_t n_paths;
  Accumulate accumulate;

  /// Add path `ip` to channel `ic`.
  SONAR_HD void pair(std::int64_t ic, std::int64_t ip) const {
    if (params.waveform.type == 3) {
      pair_sampled(ic, ip);
      return;
    }
    const double pi2 = 6.283185307179586476925;
    const SynthElement& e = rx[ic];
    const SynthPath& path = paths[ip];
    if (path.amp_re == 0.0f && path.amp_im == 0.0f) return;
    const WaveformParams& w = params.waveform;
    const double c = params.sound_speed;
    const double T = w.duration;

    // Exact arrival times of the start, middle and end of the pulse. Emission time
    // as a function of arrival time is then a quadratic through these three points,
    // which captures Doppler and range curvature over the pulse.
    double ro0 = 0.0, rb0 = 0.0, rom = 0.0, rbm = 0.0, ro1 = 0.0, rb1 = 0.0;
    const double t0 = arrival_time_ext(params, e, path, 0.0, ro0, rb0);
    const double tm = arrival_time_ext(params, e, path, 0.5 * T, rom, rbm);
    const double t1 = arrival_time_ext(params, e, path, T, ro1, rb1);
    // A non-finite arrival is skipped, never cast to an integer below (sonar-6u7a; synthesize refuses non-finite
    // input, so only a degenerate geometry gets here). Same in synth_tiled.hpp (CUDA) and synth_metal.metal.
    if (!(std::isfinite(t0) && std::isfinite(tm) && std::isfinite(t1))) return;

    // Channel sample clock.
    const double fs = params.sample_rate * (1.0 + e.clock_drift);
    const double start = params.start_time + e.clock_offset;
    double n_first = std::ceil((t0 - start) * fs);
    double n_last = std::floor((t1 - start) * fs);
    if (n_first < 0.0) n_first = 0.0;
    if (n_last > static_cast<double>(params.n_samples - 1)) {
      n_last = static_cast<double>(params.n_samples - 1);
    }
    if (n_last < n_first) return;

    // Geometry-dependent amplitude at mid-pulse.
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

    const double a_re = static_cast<double>(path.amp_re);
    const double a_im = static_cast<double>(path.amp_im);
    const std::int64_t stride = params.complex_baseband ? 2 : 1;
    float* dst = out + ic * params.n_samples * stride;

    // Lagrange weights for u(t) through (t0, 0), (tm, T/2), (t1, T).
    const double d_m = (tm - t0) * (tm - t1);
    const double d_1 = (t1 - t0) * (t1 - tm);

    // The frequency-dependent part of the amplitude (both beam patterns and absorption)
    // is smooth in frequency, and the pulse's frequency is constant (CW, Gaussian),
    // linear in emission time (LFM) or hyperbolic in emission time (HFM). It is evaluated
    // at kKnots + 1 emission times and interpolated between them, instead of at every sample:
    // two pattern evaluations and a power per sample were most of the cost of a long pulse.
    constexpr int kKnots = 16;
    double knot[kKnots + 1];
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
      knot[i] = gain *
                tx_directivity(params.tx, out_dir, ratio) *
                directivity(e.axes, e.beamwidth_az, e.beamwidth_el, back_dir, ratio) *
                std::pow(10.0, -absorption_db_per_m(params, freq) * path_len / 20.0);
      if (knot[i] != 0.0) any_knot = true;
    }
    if (!any_knot) return;
    const double knots_per_second = n_knots / T;

    double u_flat_lo = 1.0, u_flat_hi = -1.0;
    if (w.type != 2) {
      if (w.window_alpha <= 0.0) {
        u_flat_lo = 0.0;
        u_flat_hi = T;
      } else if (w.window_alpha < 1.0) {
        u_flat_lo = (0.5 * w.window_alpha * T) * (1.0 + 1e-11);
        u_flat_hi = ((1.0 - 0.5 * w.window_alpha) * T) * (1.0 - 1e-11);
      }
    }

    // Emission time as a function of arrival time, u(t) = (t - t0) (ua (t - t1) + ub (t - tm)).
    const double ua = 0.5 * T / d_m, ub = T / d_1;
    const double inv_fs = 1.0 / fs;
    const bool baseband = params.complex_baseband;
    // Phase (cycles) of sample n: the pulse's phase at its emission time, less the mixer's
    // phase for a baseband receiver (which mixes on its nominal clock).
    auto cycles = [&](std::int64_t n) {
      const double t = start + static_cast<double>(n) * inv_fs;
      double cyc = waveform_phase(w, (t - t0) * (ua * (t - t1) + ub * (t - tm)));
      if (baseband) cyc -= params.center_frequency * (params.start_time + static_cast<double>(n) / params.sample_rate);
      return cyc - std::floor(cyc);
    };

    // The phasor is advanced by a recurrence and re-seeded exactly every block samples:
    // z[n+1] = z[n] r[n], r[n+1] = r[n] q. That is exact for a phase quadratic in n; for HFM
    // (logarithmic phase) re-seeding every 4 samples holds the single extrapolated step below
    // float32 rounding. The HFM interval is params.hfm_reseed_interval, resolved by `synthesize` (default
    // hfm_reseed_default: 8 on host and CUDA since sonar-td8u, 4 before; off at step k of a block by
    // phi''' k (k - 1) (k - 2) / 6 cycles, docs/PHYSICS_NOTES.md Sec. 48).
    const std::int64_t block = w.type == 4 ? static_cast<std::int64_t>(params.hfm_reseed_interval) : 16;
    const auto first = static_cast<std::int64_t>(n_first), last = static_cast<std::int64_t>(n_last);
    for (std::int64_t n0 = first; n0 <= last; n0 += block) {
      const double c0 = cycles(n0), c1 = cycles(n0 + 1), c2 = cycles(n0 + 2);
      double z_re = std::cos(pi2 * c0), z_im = std::sin(pi2 * c0);
      double r_re = std::cos(pi2 * (c1 - c0)), r_im = std::sin(pi2 * (c1 - c0));
      const double q_re = std::cos(pi2 * (c2 - 2.0 * c1 + c0)), q_im = std::sin(pi2 * (c2 - 2.0 * c1 + c0));
      const std::int64_t n_end = n0 + block - 1 < last ? n0 + block - 1 : last;
      for (std::int64_t n = n0; n <= n_end; ++n) {
        const double t = start + static_cast<double>(n) * inv_fs;
        const double u = (t - t0) * (ua * (t - t1) + ub * (t - tm));
        const double env = (u >= u_flat_lo && u <= u_flat_hi) ? 1.0 : waveform_envelope(w, u);
        if (env != 0.0) {
          double x = u * knots_per_second;
          int ik = static_cast<int>(x);
          if (ik > n_knots - 1) ik = n_knots - 1;
          x -= ik;
          const double amp = env * ((1.0 - x) * knot[ik] + x * knot[ik + 1]);
          if (amp != 0.0) {
            if (baseband) {
              accumulate(dst + 2 * n, static_cast<float>(amp * (a_re * z_re - a_im * z_im)));
              accumulate(dst + 2 * n + 1, static_cast<float>(amp * (a_re * z_im + a_im * z_re)));
            } else {
              accumulate(dst + n, static_cast<float>(amp * (a_re * z_re - a_im * z_im)));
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
  }

  /// The same for a sampled pulse (waveform type 3): the closed-form pulse is replaced by
  /// the envelope table, read with a four-point cubic at the exactly solved emission time.
  /// The echo is b(u(t)) exp(2 pi i F u(t)): envelope and carrier are both time-scaled.
  /// Follows python/gpusonar/sim/waveform.py synthesize_into (the reference) step by step.
  SONAR_HD void pair_sampled(std::int64_t ic, std::int64_t ip) const {
    const double pi2 = 6.283185307179586476925;
    const SynthElement& e = rx[ic];
    const SynthPath& path = paths[ip];
    const WaveformParams& w = params.waveform;
    const EnvelopeTable& tb = params.envelope;
    const double c = params.sound_speed;
    const double T = w.duration;

    double ro0 = 0.0, rb0 = 0.0, rom = 0.0, rbm = 0.0, ro1 = 0.0, rb1 = 0.0;
    const double t0 = arrival_time_ext(params, e, path, 0.0, ro0, rb0);
    const double tm = arrival_time_ext(params, e, path, 0.5 * T, rom, rbm);
    const double t1 = arrival_time_ext(params, e, path, T, ro1, rb1);
    if (!(std::isfinite(t0) && std::isfinite(tm) && std::isfinite(t1))) return;   // as in pair() (sonar-6u7a)

    const double fs = params.sample_rate * (1.0 + e.clock_drift);
    const double start = params.start_time + e.clock_offset;
    double n_first = std::ceil((t0 - start) * fs);
    double n_last = std::floor((t1 - start) * fs);
    if (n_first < 0.0) n_first = 0.0;
    if (n_last > static_cast<double>(params.n_samples - 1)) {
      n_last = static_cast<double>(params.n_samples - 1);
    }
    if (n_last < n_first) return;

    // Geometry-dependent amplitude at mid-pulse, at each knot frequency.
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
    const int n_bands = tb.n_bands;
    double knot[kMaxEnvelopeBands] = {};
    for (int i = 0; i < n_bands; ++i) {
      const double freq = tb.knot_frequency[i];
      const double ratio = f_ref > 0.0 ? freq / f_ref : 1.0;
      knot[i] = gain *
                tx_directivity(params.tx, out_dir, ratio) *
                directivity(e.axes, e.beamwidth_az, e.beamwidth_el, back_dir, ratio) *
                std::pow(10.0, -absorption_db_per_m(params, freq) * path_len / 20.0);
    }
    // A gain that does not vary across the band multiplies the whole envelope (the last
    // column of the table) instead of each part.
    bool flat = true;
    for (int i = 1; i < n_bands; ++i) {
      if (std::fabs(knot[i] - knot[0]) > 1e-12 * std::fabs(knot[0])) flat = false;
    }
    if (flat && knot[0] == 0.0) return;

    const double a_re = static_cast<double>(path.amp_re);
    const double a_im = static_cast<double>(path.amp_im);
    const std::int64_t stride = params.complex_baseband ? 2 : 1;
    float* dst = out + ic * params.n_samples * stride;

    // Emission time as a function of arrival time: the quadratic through (t0, 0),
    // (tm, T/2), (t1, T).
    const double d_m = (tm - t0) * (tm - t1);
    const double d_1 = (t1 - t0) * (t1 - tm);
    const double ua = 0.5 * T / d_m, ub = T / d_1;
    const double inv_fs = 1.0 / fs;
    const bool baseband = params.complex_baseband;
    // Carrier phase (cycles) of sample n, less the mixer's phase for a baseband receiver
    // (which mixes on its nominal clock). Exactly quadratic in n, so the recurrence below
    // has no truncation error.
    auto cycles = [&](std::int64_t n) {
      const double t = start + static_cast<double>(n) * inv_fs;
      double cyc = tb.carrier * ((t - t0) * (ua * (t - t1) + ub * (t - tm)));
      if (baseband) cyc -= params.center_frequency * (params.start_time + static_cast<double>(n) / params.sample_rate);
      return cyc - std::floor(cyc);
    };

    const std::int64_t columns = n_bands + 1;
    const double pos_max = static_cast<double>(tb.n_fine - 3);
    constexpr std::int64_t kBlock = 16;
    const auto first = static_cast<std::int64_t>(n_first), last = static_cast<std::int64_t>(n_last);
    for (std::int64_t n0 = first; n0 <= last; n0 += kBlock) {
      const double c0 = cycles(n0), c1 = cycles(n0 + 1), c2 = cycles(n0 + 2);
      double z_re = std::cos(pi2 * c0), z_im = std::sin(pi2 * c0);
      double r_re = std::cos(pi2 * (c1 - c0)), r_im = std::sin(pi2 * (c1 - c0));
      const double q_re = std::cos(pi2 * (c2 - 2.0 * c1 + c0)), q_im = std::sin(pi2 * (c2 - 2.0 * c1 + c0));
      const std::int64_t n_end = n0 + kBlock - 1 < last ? n0 + kBlock - 1 : last;
      for (std::int64_t n = n0; n <= n_end; ++n) {
        const double t = start + static_cast<double>(n) * inv_fs;
        const double u = (t - t0) * (ua * (t - t1) + ub * (t - tm));
        if (u >= 0.0 && u <= T) {
          // Four-point Lagrange (cubic) read of the table about fine index `pos`.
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
            e_re *= knot[0];
            e_im *= knot[0];
          } else {
            for (int k = 0; k < 4; ++k) {
              const double* v = row + 2 * k * columns;
              double s_re = 0.0, s_im = 0.0;
              for (int i = 0; i < n_bands; ++i) {
                s_re += knot[i] * v[2 * i];
                s_im += knot[i] * v[2 * i + 1];
              }
              e_re += wt[k] * s_re;
              e_im += wt[k] * s_im;
            }
          }
          // Path amplitude times envelope times carrier phasor.
          const double b_re = a_re * e_re - a_im * e_im;
          const double b_im = a_re * e_im + a_im * e_re;
          if (baseband) {
            accumulate(dst + 2 * n, static_cast<float>(b_re * z_re - b_im * z_im));
            accumulate(dst + 2 * n + 1, static_cast<float>(b_re * z_im + b_im * z_re));
          } else {
            accumulate(dst + n, static_cast<float>(b_re * z_re - b_im * z_im));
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
  }
};

}  // namespace sonar::sim
