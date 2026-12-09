#include "sonar/sim/passive_stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "pocketfft_hdronly.h"
#include "sonar/core/directivity.hpp"
#include "sonar/core/parallel.hpp"
#include "sonar/sim/synth.hpp"

namespace sonar::sim {
namespace {

using Cd = std::complex<double>;
constexpr double kPi = 3.14159265358979323846;
constexpr int kKaiserSteps = 1024;

double bessel_i0(double x) {
  const double u = 0.25 * x * x;
  double term = 1.0;
  double total = 1.0;
  for (int k = 1; k <= 48; ++k) {
    term *= u / (static_cast<double>(k) * static_cast<double>(k));
    total += term;
    if (term <= 1e-17 * total) break;
  }
  return total;
}

std::vector<double> make_kaiser_table(int taps, double beta) {
  const int n_grid = (taps * kKaiserSteps) / 2 + 1;
  std::vector<double> table(static_cast<std::size_t>(n_grid), 1.0);
  const double denom = bessel_i0(beta);
  const double half = 0.5 * static_cast<double>(taps);
  for (int i = 0; i < n_grid; ++i) {
    const double g = half * static_cast<double>(i) / static_cast<double>(n_grid - 1);
    const double r = g / half;
    const double arg = std::max(1.0 - r * r, 0.0);
    table[static_cast<std::size_t>(i)] = bessel_i0(beta * std::sqrt(arg)) / denom;
  }
  return table;
}

inline void retarded_delay_one(const Vec3d& p, const Vec3d& w, const Vec3d& rx_p, const Vec3d& rx_v, double t,
                               double c, double& s_out, Vec3d& dir_out) {
  const Vec3d a = p + w * t - rx_p - rx_v * t;
  const double aw = dot(a, w);
  const double kk = c * c - dot(w, w);
  const double s = (-aw + std::sqrt(aw * aw + kk * dot(a, a))) / kk;
  const Vec3d d = a - w * s;
  s_out = s;
  dir_out = d * (1.0 / std::max(c * s, 1e-12));
}

double knot_phase_error_for_ray(const PassivePath& path, const std::vector<SynthElement>& rx,
                                const std::vector<double>& knots, double start_time, double fs, double c,
                                double f_top) {
  const auto n_ch = static_cast<std::int64_t>(rx.size());
  const auto n_knots = static_cast<std::int64_t>(knots.size());
  if (n_knots < 3 || n_ch == 0) return 0.0;
  double max_d2 = 0.0;
  for (std::int64_t ch = 0; ch < n_ch; ++ch) {
    const SynthElement& el = rx[static_cast<std::size_t>(ch)];
    const double inv_rate = 1.0 / (fs * (1.0 + el.clock_drift));
    double s_prev2 = 0.0;
    double s_prev1 = 0.0;
    Vec3d dir_unused{};
    for (std::int64_t j = 0; j < n_knots; ++j) {
      const double t = start_time + el.clock_offset + knots[static_cast<std::size_t>(j)] * inv_rate;
      double s_cur = 0.0;
      retarded_delay_one(path.p, path.velocity, el.position, el.velocity, t, c, s_cur, dir_unused);
      if (j >= 2) {
        max_d2 = std::max(max_d2, std::abs(s_cur - 2.0 * s_prev1 + s_prev2));
      }
      s_prev2 = s_prev1;
      s_prev1 = s_cur;
    }
  }
  return 2.0 * kPi * f_top * max_d2 / 8.0;
}

struct KnotPlan {
  std::vector<double> knots;
  double interval_used = 0.0;
  double worst_phase_rad = 0.0;
  double f_top_hz = 0.0;
};

KnotPlan build_knot_plan(const PingRecord& record, const std::vector<SynthElement>& rx,
                         const std::vector<PassivePath>& paths, const PassiveStreamOptions& options) {
  const Samples& smp = record.samples;
  const bool baseband = smp.kind == SampleKind::ComplexBaseband;
  const double fs = smp.sample_rate;
  const double start = smp.start_time;
  const std::int64_t n = smp.n_samples;
  const double fc = smp.center_frequency;
  const double c = record.environment.sound_speed;
  if (!(options.knot_interval > 0.0) || !std::isfinite(options.knot_interval)) {
    throw std::invalid_argument("passive_stream: knot_interval must be positive");
  }
  if (!(fs > 0.0) || !(c > 0.0) || !std::isfinite(c)) {
    throw std::invalid_argument("passive_stream: sample_rate and sound_speed must be positive");
  }
  const double f_top = options.f_top > 0.0 ? options.f_top : (baseband ? (fc + 0.5 * fs) : 0.5 * fs);
  double interval = options.knot_interval;
  double worst = 0.0;
  std::vector<double> knots;
  for (int it = 0; it < 12; ++it) {
    const std::int64_t n_knots =
        std::max<std::int64_t>(static_cast<std::int64_t>(std::ceil(static_cast<double>(n) / fs / interval)) + 1, 2);
    knots.resize(static_cast<std::size_t>(n_knots));
    if (n <= 1) {
      std::fill(knots.begin(), knots.end(), 0.0);
    } else {
      for (std::int64_t j = 0; j < n_knots; ++j) {
        knots[static_cast<std::size_t>(j)] =
            static_cast<double>(j) * static_cast<double>(n - 1) / static_cast<double>(n_knots - 1);
      }
      knots.back() = static_cast<double>(n - 1);
    }
    worst = 0.0;
    for (const PassivePath& path : paths) {
      worst = std::max(worst, knot_phase_error_for_ray(path, rx, knots, start, fs, c, f_top));
    }
    if (!options.auto_knot_interval || worst <= options.knot_phase_tolerance || n_knots >= n) {
      break;
    }
    interval *= 0.5;
  }
  return {std::move(knots), interval, worst, f_top};
}

bool any_directional(const std::vector<SynthElement>& rx) {
  for (const SynthElement& e : rx) {
    if ((e.beamwidth_az == e.beamwidth_az) || (e.beamwidth_el == e.beamwidth_el)) return true;
  }
  return false;
}

struct RayKnots {
  std::vector<double> delay;     ///< [n_ch * n_knots]
  std::vector<double> gain;      ///< [n_ch * n_knots] (1 / (c * delay) or 1.0)
  std::vector<double> gain_pat;  ///< [n_ch * n_knots] (gain * pattern(ratio=1))
  std::vector<Vec3d> direction;  ///< [n_ch * n_knots]
  double mean_range = 0.0;
};

RayKnots evaluate_ray_knots(const PassivePath& path, const std::vector<SynthElement>& rx,
                            const std::vector<double>& knots, double start_time, double fs, double c, bool spreading) {
  const auto n_ch = static_cast<std::int64_t>(rx.size());
  const auto n_knots = static_cast<std::int64_t>(knots.size());
  const auto total = static_cast<std::size_t>(n_ch * n_knots);
  RayKnots rk;
  rk.delay.resize(total);
  rk.gain.resize(total);
  rk.gain_pat.resize(total);
  rk.direction.resize(total);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t ch = 0; ch < n_ch; ++ch) {
    const SynthElement& el = rx[static_cast<std::size_t>(ch)];
    const double inv_rate = 1.0 / (fs * (1.0 + el.clock_drift));
    const auto base = static_cast<std::size_t>(ch * n_knots);
    for (std::int64_t j = 0; j < n_knots; ++j) {
      const auto idx = base + static_cast<std::size_t>(j);
      const double t = start_time + el.clock_offset + knots[static_cast<std::size_t>(j)] * inv_rate;
      double s_val = 0.0;
      Vec3d dir{};
      retarded_delay_one(path.p, path.velocity, el.position, el.velocity, t, c, s_val, dir);
      const double g = spreading ? (1.0 / std::max(c * s_val, 1e-9)) : 1.0;
      const double pat = directivity(el.axes, el.beamwidth_az, el.beamwidth_el, dir, 1.0);
      rk.delay[idx] = s_val;
      rk.gain[idx] = g;
      rk.gain_pat[idx] = g * pat;
      rk.direction[idx] = dir;
    }
  }

  double sum_range = 0.0;
  for (std::size_t i = 0; i < total; ++i) sum_range += c * rk.delay[i];
  rk.mean_range = total > 0 ? (sum_range / static_cast<double>(total)) : 0.0;
  return rk;
}

/// sonar-7n1z: the fields every device job shares (passive_cuda.cu).
PassiveDeviceJob device_job_base(const PingRecord& record, const std::vector<SynthElement>& rx, const KnotPlan& plan,
                                 std::int64_t n_paths) {
  const Samples& smp = record.samples;
  PassiveDeviceJob job;
  job.baseband = smp.kind == SampleKind::ComplexBaseband;
  job.n = smp.n_samples;
  job.n_ch = static_cast<std::int64_t>(rx.size());
  job.n_knots = static_cast<std::int64_t>(plan.knots.size());
  job.n_paths = n_paths;
  job.start = smp.start_time;
  job.fs = smp.sample_rate;
  job.fc = smp.center_frequency;
  job.knots = plan.knots;
  for (const SynthElement& el : rx) {
    job.clock_offset.push_back(el.clock_offset);
    job.inv_rate.push_back(1.0 / (smp.sample_rate * (1.0 + el.clock_drift)));
  }
  return job;
}

void run_device_job(const PassiveDeviceJob& job, const PassiveStreamOptions& options, double* out_real,
                    std::complex<double>* out_complex) {
  if (options.metal_arithmetic) {
    passive_run_float_host(job, out_real, out_complex);
    return;
  }
  if (options.backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    passive_run_metal(job, out_real, out_complex, options.device);
    return;
#else
    throw std::runtime_error("passive sources: built without the Metal backend");
#endif
  }
#if SONAR_HAVE_CUDA
  passive_run_cuda(job, out_real, out_complex, options.device);
#else
  (void)job;
  (void)out_real;
  (void)out_complex;
  throw std::runtime_error("passive sources: built without the CUDA backend");
#endif
}

/// The device job path: CUDA, Metal (sonar-jc0k) or the Metal arithmetic on the host (test hook).
bool use_device_job(const PassiveStreamOptions& options) {
  return options.metal_arithmetic || options.backend == Backend::Cuda || options.backend == Backend::Metal;
}

void check_backend(const PassiveStreamOptions& options) {
  if (options.metal_arithmetic) return;
#if !(defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL)
  if (options.backend == Backend::Metal) throw std::runtime_error("passive sources: built without the Metal backend");
#endif
#if !SONAR_HAVE_CUDA
  if (options.backend == Backend::Cuda) throw std::runtime_error("passive sources: built without the CUDA backend");
#endif
}

}  // namespace

PassiveStreamResult synthesize_passive_tones(const PingRecord& record,
                                             const std::vector<PassivePath>& paths,
                                             const std::vector<PassiveTone>& tones,
                                             const PassiveStreamOptions& options,
                                             double* out_real,
                                             std::complex<double>* out_complex) {
  const Samples& smp = record.samples;
  const bool baseband = smp.kind == SampleKind::ComplexBaseband;
  if (smp.kind == SampleKind::ComplexAnalytic) {
    throw std::invalid_argument("synthesize_passive_tones: analytic output is not supported");
  }
  check_backend(options);
  if (baseband ? (out_complex == nullptr) : (out_real == nullptr)) {
    throw std::invalid_argument("synthesize_passive_tones: output buffer does not match sample kind");
  }
  const std::vector<SynthElement> rx = elements_from_record(record);
  const KnotPlan plan = build_knot_plan(record, rx, paths, options);
  PassiveStreamResult result{plan.interval_used, plan.worst_phase_rad, plan.f_top_hz};
  if (smp.n_samples <= 0 || rx.empty() || paths.empty() || tones.empty()) return result;

  const double fs = smp.sample_rate;
  const double start = smp.start_time;
  const std::int64_t n = smp.n_samples;
  const double fc = smp.center_frequency;
  const double c = record.environment.sound_speed;
  const bool directional = any_directional(rx) && (fc > 0.0);

  // Keep only in-band tones (matching sources.py lines 395-398).
  std::vector<PassiveTone> active;
  active.reserve(tones.size());
  for (const PassiveTone& tone : tones) {
    if (baseband && std::abs(tone.frequency - fc) >= 0.5 * fs) continue;
    if (!baseband && tone.frequency >= 0.5 * fs) continue;
    active.push_back(tone);
  }
  if (active.empty()) return result;

  const auto n_ch = static_cast<std::int64_t>(rx.size());
  const auto n_knots = static_cast<std::int64_t>(plan.knots.size());

  if (use_device_job(options)) {
    // sonar-7n1z: the knot tables here, the per-sample sums on the device (passive_cuda.cu).
    PassiveDeviceJob job = device_job_base(record, rx, plan, static_cast<std::int64_t>(paths.size()));
    job.tones = true;
    job.analytic_tones = options.analytic_tones;
    job.time_zero = options.time_zero;
    job.n_tones = static_cast<std::int64_t>(active.size());
    for (const PassiveTone& tone : active) {
      job.tone_freq.push_back(tone.frequency);
      job.tone_phase.push_back(tone.phase);
    }
    for (const PassivePath& path : paths) {
      const RayKnots rk = evaluate_ray_knots(path, rx, plan.knots, start, fs, c, options.spreading);
      job.delay.insert(job.delay.end(), rk.delay.begin(), rk.delay.end());
      job.amplitude.push_back(path.amplitude);
      for (const PassiveTone& tone : active) {
        job.tone_scale.push_back(tone.peak_amplitude * std::pow(10.0, -tone.absorption_db_per_m * rk.mean_range / 20.0));
      }
      for (std::int64_t ch = 0; ch < n_ch; ++ch) {
        const SynthElement& el = rx[static_cast<std::size_t>(ch)];
        const auto kbase = static_cast<std::size_t>(ch * n_knots);
        if (!directional) {
          job.gain.insert(job.gain.end(), rk.gain_pat.begin() + static_cast<std::ptrdiff_t>(kbase),
                          rk.gain_pat.begin() + static_cast<std::ptrdiff_t>(kbase + static_cast<std::size_t>(n_knots)));
          continue;
        }
        for (const PassiveTone& tone : active) {
          const double ratio = tone.frequency / fc;
          for (std::int64_t jk = 0; jk < n_knots; ++jk) {
            const auto at = kbase + static_cast<std::size_t>(jk);
            job.gain.push_back(rk.gain[at] * directivity(el.axes, el.beamwidth_az, el.beamwidth_el, rk.direction[at], ratio));
          }
        }
      }
    }
    run_device_job(job, options, out_real, out_complex);
    return result;
  }

  for (const PassivePath& path : paths) {
    const RayKnots rk = evaluate_ray_knots(path, rx, plan.knots, start, fs, c, options.spreading);
    std::vector<double> tone_scale(active.size());
    for (std::size_t m = 0; m < active.size(); ++m) {
      const double loss = std::pow(10.0, -active[m].absorption_db_per_m * rk.mean_range / 20.0);
      tone_scale[m] = active[m].peak_amplitude * loss;
    }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t ch = 0; ch < n_ch; ++ch) {
      const SynthElement& el = rx[static_cast<std::size_t>(ch)];
      const double inv_rate = 1.0 / (fs * (1.0 + el.clock_drift));
      const auto kbase = static_cast<std::size_t>(ch * n_knots);
      const double* delay_k = rk.delay.data() + kbase;
      const double* gain_pat_k = rk.gain_pat.data() + kbase;

      // Per-tone knot gains when elements are directional (frequency-scaled directivity).
      std::vector<double> dir_gain;
      if (directional) {
        dir_gain.resize(active.size() * static_cast<std::size_t>(n_knots));
        for (std::size_t m = 0; m < active.size(); ++m) {
          const double ratio = active[m].frequency / fc;
          for (std::int64_t j = 0; j < n_knots; ++j) {
            const auto jj = static_cast<std::size_t>(j);
            const double pat = directivity(el.axes, el.beamwidth_az, el.beamwidth_el, rk.direction[kbase + jj], ratio);
            dir_gain[m * static_cast<std::size_t>(n_knots) + jj] = rk.gain[kbase + jj] * pat;
          }
        }
      }

      std::int64_t j_cur = 0;
      const auto row_offset = static_cast<std::size_t>(ch * n);
      for (std::int64_t i = 0; i < n; ++i) {
        const auto x = static_cast<double>(i);
        while (j_cur + 2 < n_knots && x > plan.knots[static_cast<std::size_t>(j_cur + 1)]) ++j_cur;
        const auto j0 = static_cast<std::size_t>(j_cur);
        const double span = n > 1 ? (plan.knots[j0 + 1] - plan.knots[j0]) : 0.0;
        const double alpha = span > 0.0 ? (x - plan.knots[j0]) / span : 0.0;

        const double delay = delay_k[j0] + alpha * (delay_k[j0 + 1] - delay_k[j0]);
        const double gain_base = gain_pat_k[j0] + alpha * (gain_pat_k[j0 + 1] - gain_pat_k[j0]);
        const double t_true = start + el.clock_offset + x * inv_rate;
        const double u = t_true - delay;
        const double t_nom = start + x / fs;

        if (baseband) {
          Cd total{0.0, 0.0};
          for (std::size_t m = 0; m < active.size(); ++m) {
            double g_tone = gain_base;
            if (directional) {
              const double* dg = dir_gain.data() + m * static_cast<std::size_t>(n_knots);
              g_tone = dg[j0] + alpha * (dg[j0 + 1] - dg[j0]);
            }
            const double cycles =
                active[m].frequency * (options.time_zero + u) + active[m].phase / (2.0 * kPi) - fc * t_nom;
            const double ang = 2.0 * kPi * (cycles - std::floor(cycles));
            total += (tone_scale[m] * g_tone) * Cd(std::cos(ang), std::sin(ang));
          }
          out_complex[row_offset + static_cast<std::size_t>(i)] += path.amplitude * total;
        } else if (options.analytic_tones) {
          Cd total{0.0, 0.0};
          for (std::size_t m = 0; m < active.size(); ++m) {
            double g_tone = gain_base;
            if (directional) {
              const double* dg = dir_gain.data() + m * static_cast<std::size_t>(n_knots);
              g_tone = dg[j0] + alpha * (dg[j0 + 1] - dg[j0]);
            }
            const double cycles = active[m].frequency * (options.time_zero + u) + active[m].phase / (2.0 * kPi);
            const double ang = 2.0 * kPi * (cycles - std::floor(cycles));
            total += (tone_scale[m] * g_tone) * Cd(std::cos(ang), std::sin(ang));
          }
          out_real[row_offset + static_cast<std::size_t>(i)] += (path.amplitude * total).real();
        } else {
          double total = 0.0;
          for (std::size_t m = 0; m < active.size(); ++m) {
            double g_tone = gain_base;
            if (directional) {
              const double* dg = dir_gain.data() + m * static_cast<std::size_t>(n_knots);
              g_tone = dg[j0] + alpha * (dg[j0 + 1] - dg[j0]);
            }
            const double cycles = active[m].frequency * (options.time_zero + u) + active[m].phase / (2.0 * kPi);
            const double ang = 2.0 * kPi * (cycles - std::floor(cycles));
            total += (tone_scale[m] * g_tone) * std::cos(ang);
          }
          out_real[row_offset + static_cast<std::size_t>(i)] += path.amplitude.real() * total;
        }
      }
    }
  }
  return result;
}

PassiveStreamResult synthesize_passive_stream(const PingRecord& record,
                                              const std::vector<PassivePath>& paths,
                                              const std::complex<double>* series,
                                              std::int64_t series_len,
                                              bool series_is_complex,
                                              double series_rate,
                                              double series_first,
                                              double series_carrier,
                                              const double* absorption_db_per_m,
                                              const PassiveStreamOptions& options,
                                              double* out_real,
                                              std::complex<double>* out_complex) {
  const Samples& smp = record.samples;
  const bool baseband = smp.kind == SampleKind::ComplexBaseband;
  if (smp.kind == SampleKind::ComplexAnalytic) {
    throw std::invalid_argument("synthesize_passive_stream: analytic output is not supported");
  }
  check_backend(options);
  if (baseband ? (out_complex == nullptr) : (out_real == nullptr)) {
    throw std::invalid_argument("synthesize_passive_stream: output buffer does not match sample kind");
  }
  if (options.interp_taps < 2 || (options.interp_taps % 2) != 0) {
    throw std::invalid_argument("synthesize_passive_stream: interp_taps must be an even number, at least 2");
  }
  const std::vector<SynthElement> rx = elements_from_record(record);
  const KnotPlan plan = build_knot_plan(record, rx, paths, options);
  PassiveStreamResult result{plan.interval_used, plan.worst_phase_rad, plan.f_top_hz};
  if (smp.n_samples <= 0 || rx.empty() || paths.empty() || series == nullptr || series_len <= 0) {
    return result;
  }
  if (!(series_rate > 0.0) || !std::isfinite(series_rate)) {
    throw std::invalid_argument("synthesize_passive_stream: series_rate must be positive");
  }

  const double fs = smp.sample_rate;
  const double start = smp.start_time;
  const std::int64_t n = smp.n_samples;
  const double fc = smp.center_frequency;
  const double c = record.environment.sound_speed;
  const int taps = options.interp_taps;
  const int half_taps = taps / 2;
  const bool kaiser = options.use_kaiser;
  const std::vector<double> kaiser_table = kaiser ? make_kaiser_table(taps, options.interp_beta) : std::vector<double>{};
  const int kaiser_max_idx = kaiser ? static_cast<int>(kaiser_table.size()) - 2 : 0;
  const double half_taps_d = 0.5 * static_cast<double>(taps);

  bool has_absorption = false;
  if (absorption_db_per_m != nullptr) {
    for (std::int64_t m = 0; m < series_len; ++m) {
      if (absorption_db_per_m[m] != 0.0) {
        has_absorption = true;
        break;
      }
    }
  }

  const auto m_size = static_cast<std::size_t>(series_len);
  const pocketfft::shape_t fft_shape{m_size};
  const pocketfft::stride_t fft_stride{static_cast<std::ptrdiff_t>(sizeof(Cd))};
  std::vector<Cd> spectrum;
  if (has_absorption) {
    spectrum.assign(series, series + m_size);
    pocketfft::c2c(fft_shape, fft_stride, fft_stride, {0}, true, spectrum.data(), spectrum.data(), 1.0);
  }

  std::vector<Cd> shaped_c;
  std::vector<double> shaped_r;
  if (!has_absorption) {
    if (series_is_complex) {
      shaped_c.assign(series, series + m_size);
    } else {
      shaped_r.resize(m_size);
      for (std::size_t m = 0; m < m_size; ++m) shaped_r[m] = series[m].real();
    }
  } else {
    shaped_c.resize(m_size);
    if (!series_is_complex) shaped_r.resize(m_size);
  }

  const auto n_ch = static_cast<std::int64_t>(rx.size());
  const auto n_knots = static_cast<std::int64_t>(plan.knots.size());

  auto tap_weight = [&](double z, double sin_pi_frac, int k) -> double {
    const double az = std::abs(z);
    if (az > half_taps_d) return 0.0;
    double sinc = 0.0;
    if (az < 1e-4) {
      const double pz = kPi * z;
      sinc = 1.0 - pz * pz / 6.0;
    } else {
      const double num = (k & 1) != 0 ? -sin_pi_frac : sin_pi_frac;
      sinc = num / (kPi * z);
    }
    if (!kaiser) {
      const double cs = std::cos(kPi * z / static_cast<double>(taps));
      return cs * cs * sinc;
    }
    const double x = std::min(az, half_taps_d) * static_cast<double>(kKaiserSteps);
    const int ti = std::min(static_cast<int>(x), kaiser_max_idx);
    const double tf = x - static_cast<double>(ti);
    const double win = (1.0 - tf) * kaiser_table[static_cast<std::size_t>(ti)] +
                       tf * kaiser_table[static_cast<std::size_t>(ti + 1)];
    return win * sinc;
  };

  if (use_device_job(options)) {
    // sonar-7n1z: each ray's knot tables and shaped series here, the per-sample interpolation on the device.
    PassiveDeviceJob job = device_job_base(record, rx, plan, static_cast<std::int64_t>(paths.size()));
    job.tones = false;
    job.series_is_complex = series_is_complex;
    job.kaiser = kaiser;
    job.taps = taps;
    job.kaiser_table = kaiser_table;
    job.series_len = series_len;
    job.series_first = series_first;
    job.series_rate = series_rate;
    job.series_carrier = series_carrier;
    job.series.reserve(paths.size() * m_size);
    for (const PassivePath& path : paths) {
      const RayKnots rk = evaluate_ray_knots(path, rx, plan.knots, start, fs, c, options.spreading);
      job.delay.insert(job.delay.end(), rk.delay.begin(), rk.delay.end());
      job.gain.insert(job.gain.end(), rk.gain_pat.begin(), rk.gain_pat.end());
      job.amplitude.push_back(path.amplitude);
      if (has_absorption) {
        for (std::size_t m = 0; m < m_size; ++m) {
          shaped_c[m] = spectrum[m] * std::pow(10.0, -absorption_db_per_m[m] * rk.mean_range / 20.0);
        }
        pocketfft::c2c(fft_shape, fft_stride, fft_stride, {0}, false, shaped_c.data(), shaped_c.data(),
                       1.0 / static_cast<double>(series_len));
        for (std::size_t m = 0; m < m_size; ++m) {
          job.series.push_back(series_is_complex ? shaped_c[m] : Cd{shaped_c[m].real(), 0.0});
        }
      } else {
        for (std::size_t m = 0; m < m_size; ++m) {
          job.series.push_back(series_is_complex ? shaped_c[m] : Cd{shaped_r[m], 0.0});
        }
      }
    }
    run_device_job(job, options, out_real, out_complex);
    return result;
  }

  for (const PassivePath& path : paths) {
    const RayKnots rk = evaluate_ray_knots(path, rx, plan.knots, start, fs, c, options.spreading);

    if (has_absorption) {
      for (std::size_t m = 0; m < m_size; ++m) {
        shaped_c[m] = spectrum[m] * std::pow(10.0, -absorption_db_per_m[m] * rk.mean_range / 20.0);
      }
      pocketfft::c2c(fft_shape, fft_stride, fft_stride, {0}, false, shaped_c.data(), shaped_c.data(),
                     1.0 / static_cast<double>(series_len));
      if (!series_is_complex) {
        for (std::size_t m = 0; m < m_size; ++m) shaped_r[m] = shaped_c[m].real();
      }
    }

    const Cd* sc_ptr = series_is_complex ? shaped_c.data() : nullptr;
    const double* sr_ptr = series_is_complex ? nullptr : shaped_r.data();

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t ch = 0; ch < n_ch; ++ch) {
      const SynthElement& el = rx[static_cast<std::size_t>(ch)];
      const double inv_rate = 1.0 / (fs * (1.0 + el.clock_drift));
      const auto kbase = static_cast<std::size_t>(ch * n_knots);
      const double* delay_k = rk.delay.data() + kbase;
      const double* gain_pat_k = rk.gain_pat.data() + kbase;

      std::int64_t j_cur = 0;
      const auto row_offset = static_cast<std::size_t>(ch * n);
      for (std::int64_t i = 0; i < n; ++i) {
        const auto x = static_cast<double>(i);
        while (j_cur + 2 < n_knots && x > plan.knots[static_cast<std::size_t>(j_cur + 1)]) ++j_cur;
        const auto j0 = static_cast<std::size_t>(j_cur);
        const double span = n > 1 ? (plan.knots[j0 + 1] - plan.knots[j0]) : 0.0;
        const double alpha = span > 0.0 ? (x - plan.knots[j0]) / span : 0.0;

        const double delay = delay_k[j0] + alpha * (delay_k[j0 + 1] - delay_k[j0]);
        const double gain = gain_pat_k[j0] + alpha * (gain_pat_k[j0 + 1] - gain_pat_k[j0]);
        const double t_true = start + el.clock_offset + x * inv_rate;
        const double u = t_true - delay;

        const double pos = (u - series_first) * series_rate;
        const double n0_d = std::floor(pos);
        const double frac = pos - n0_d;
        const auto n0 = static_cast<std::int64_t>(n0_d);
        const double sin_pi_frac = std::sin(kPi * frac);
        const bool interior = (n0 - (half_taps - 1) >= 0) && (n0 + half_taps < series_len);

        Cd val{0.0, 0.0};
        if (series_is_complex) {
          if (interior) {
            for (int k = -half_taps; k < half_taps; ++k) {
              const double w = tap_weight(frac + static_cast<double>(k), sin_pi_frac, k);
              val += w * sc_ptr[static_cast<std::size_t>(n0 - k)];
            }
          } else {
            for (int k = -half_taps; k < half_taps; ++k) {
              const std::int64_t idx = n0 - k;
              if (idx >= 0 && idx < series_len) {
                const double w = tap_weight(frac + static_cast<double>(k), sin_pi_frac, k);
                val += w * sc_ptr[static_cast<std::size_t>(idx)];
              }
            }
          }
        } else {
          double val_r = 0.0;
          if (interior) {
            for (int k = -half_taps; k < half_taps; ++k) {
              const double w = tap_weight(frac + static_cast<double>(k), sin_pi_frac, k);
              val_r += w * sr_ptr[static_cast<std::size_t>(n0 - k)];
            }
          } else {
            for (int k = -half_taps; k < half_taps; ++k) {
              const std::int64_t idx = n0 - k;
              if (idx >= 0 && idx < series_len) {
                const double w = tap_weight(frac + static_cast<double>(k), sin_pi_frac, k);
                val_r += w * sr_ptr[static_cast<std::size_t>(idx)];
              }
            }
          }
          val = Cd{val_r, 0.0};
        }

        if (baseband) {
          const double t_nom = start + x / fs;
          const double cycles = series_carrier * u - fc * t_nom;
          const double ang = 2.0 * kPi * (cycles - std::floor(cycles));
          const Cd rot{std::cos(ang), std::sin(ang)};
          out_complex[row_offset + static_cast<std::size_t>(i)] += path.amplitude * (gain * (val * rot));
        } else if (series_carrier != 0.0) {
          const double cycles = series_carrier * u;
          const double ang = 2.0 * kPi * (cycles - std::floor(cycles));
          const Cd rot{std::cos(ang), std::sin(ang)};
          out_real[row_offset + static_cast<std::size_t>(i)] += (path.amplitude * (gain * (val * rot))).real();
        } else {
          out_real[row_offset + static_cast<std::size_t>(i)] += (path.amplitude * (gain * val)).real();
        }
      }
    }
  }
  return result;
}

// ---------------------------------------------------------------------------------------------------------------------
// sonar-jc0k: the Metal kernel's numbers and its arithmetic on the host.

namespace {

/// Whether a tone job carries one gain table a tone (passive_cuda.cu's test, repeated).
bool job_directional(const PassiveDeviceJob& job) {
  return job.tones && static_cast<std::int64_t>(job.gain.size()) == job.n_paths * job.n_ch * job.n_tones * job.n_knots &&
         job.n_tones > 1;
}

std::vector<ds_float> to_ds(const std::vector<double>& v) {
  std::vector<ds_float> out;
  out.reserve(std::max<std::size_t>(v.size(), 1));
  for (const double d : v) out.push_back(ds_from_double(d));
  if (out.empty()) out.push_back(ds_float{0.0f, 0.0f});
  return out;
}

std::vector<float> to_f(const std::vector<double>& v) {
  std::vector<float> out(v.begin(), v.end());
  if (out.empty()) out.push_back(0.0f);
  return out;
}

}  // namespace

PassiveFloatJob passive_float_pack(const PassiveDeviceJob& job) {
  PassiveFloatJob f;
  const bool directional = job_directional(job);
  PassiveFloatParams& p = f.p;
  p.n = job.n;
  p.n_ch = job.n_ch;
  p.n_knots = job.n_knots;
  p.n_paths = job.n_paths;
  p.n_tones = job.n_tones;
  p.series_len = job.series_len;
  p.n_gain_tones = directional ? job.n_tones : 1;
  p.tones = job.tones ? 1 : 0;
  p.baseband = job.baseband ? 1 : 0;
  p.analytic_tones = job.analytic_tones ? 1 : 0;
  p.series_is_complex = job.series_is_complex ? 1 : 0;
  p.kaiser = job.kaiser ? 1 : 0;
  p.directional = directional ? 1 : 0;
  p.taps = job.taps;
  p.kaiser_max_idx = job.kaiser_table.empty() ? 0 : static_cast<std::int32_t>(job.kaiser_table.size()) - 2;
  p.start = ds_from_double(job.start);
  p.inv_fs = ds_from_double(1.0 / job.fs);
  p.fc = ds_from_double(job.fc);
  p.time_zero = ds_from_double(job.time_zero);
  p.series_first = ds_from_double(job.series_first);
  p.series_rate = ds_from_double(job.series_rate);
  p.series_carrier = ds_from_double(job.series_carrier);
  f.knots = to_ds(job.knots);
  f.clock_offset = to_ds(job.clock_offset);
  f.inv_rate = to_ds(job.inv_rate);
  f.delay = to_ds(job.delay);
  f.tone_freq = to_ds(job.tone_freq);
  f.gain = to_f(job.gain);
  f.tone_scale = to_f(job.tone_scale);
  // The tone's phase as cycles in [0, 1), reduced in double (phi / 2 pi can be any size).
  for (const double ph : job.tone_phase) {
    const double cyc = ph / (2.0 * kPi);
    f.tone_phase_cycles.push_back(static_cast<float>(cyc - std::floor(cyc)));
  }
  if (f.tone_phase_cycles.empty()) f.tone_phase_cycles.push_back(0.0f);
  for (const Cd& a : job.amplitude) {
    f.amp.push_back(static_cast<float>(a.real()));
    f.amp.push_back(static_cast<float>(a.imag()));
  }
  if (f.amp.empty()) f.amp.assign(2, 0.0f);
  f.series.reserve(2 * job.series.size());
  for (const Cd& s : job.series) {
    f.series.push_back(static_cast<float>(s.real()));
    f.series.push_back(static_cast<float>(s.imag()));
  }
  if (f.series.empty()) f.series.assign(2, 0.0f);
  f.kaiser = to_f(job.kaiser_table);
  if (f.kaiser.size() < 2) f.kaiser.assign(2, 0.0f);
  return f;
}

void passive_run_float_host(const PassiveDeviceJob& job, double* out_real, std::complex<double>* out_complex) {
  if (job.n <= 0 || job.n_ch <= 0 || job.n_paths <= 0) return;
  const PassiveFloatJob f = passive_float_pack(job);
  double* out = job.baseband ? reinterpret_cast<double*>(out_complex) : out_real;
  parallel_for_host(job.n_ch, [&](std::int64_t ch) {
    for (std::int64_t i = 0; i < job.n; ++i) {
      const std::int64_t idx = ch * job.n + i;
      float re = 0.0f, im = 0.0f;
      passive_float_sample(f.p, idx, f.knots.data(), f.clock_offset.data(), f.inv_rate.data(), f.delay.data(),
                           f.gain.data(), f.tone_scale.data(), f.tone_freq.data(), f.tone_phase_cycles.data(),
                           f.amp.data(), f.series.data(), f.kaiser.data(), re, im);
      if (job.baseband) {
        out[2 * idx] += static_cast<double>(re);
        out[2 * idx + 1] += static_cast<double>(im);
      } else {
        out[idx] += static_cast<double>(re);
      }
    }
  });
}

}  // namespace sonar::sim
