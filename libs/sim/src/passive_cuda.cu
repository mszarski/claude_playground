// CUDA backend of the one-way passive sources (sonar-7n1z): the per-sample loops of passive_stream.cpp
// `synthesize_passive_tones` / `synthesize_passive_stream`, one device thread a (channel, sample), walking the rays in
// order and adding their sum into the record once. The host builds everything the loops read (passive_stream.cpp:
// the knot plan, each ray's knot tables, the per-tone directivity gains and the absorption-shaped series), so the
// device repeats only the per-sample arithmetic, in double precision and in the host's order within a ray. Not the host
// to the bit (the sum over rays is formed before it is added to the record; the device's sin/cos and contracted
// multiply-adds differ in the last bits): tests/python/test_passive_cuda.py holds them to a stated tolerance.
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include "sonar/core/parallel_cuda.hpp"
#include "sonar/sim/passive_stream.hpp"

namespace sonar::sim {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr int kKaiserStepsD = 1024;

struct DevJob {
  bool tones, baseband, analytic_tones, series_is_complex, kaiser, directional;
  std::int64_t n, n_ch, n_knots, n_paths, n_tones, series_len, n_gain_tones;
  int taps, kaiser_max_idx;
  double start, fs, fc, time_zero, series_first, series_rate, series_carrier;
  const double* knots;
  const double* clock_offset;
  const double* inv_rate;
  const double* delay;
  const double* gain;
  const double* tone_scale;
  const double* tone_freq;
  const double* tone_phase;
  const double* amp;       // [n_paths, 2]
  const double* series;    // [n_paths, series_len, 2]
  const double* kaiser_table;
  double* out;             // [n_ch, n] (x2 when baseband)
};

/// The knot interval of sample x as the host's incremental search ends it: the number of knots[1 .. n_knots - 2] < x.
SONAR_HD inline std::int64_t knot_interval(const double* knots, std::int64_t n_knots, double x) {
  std::int64_t lo = 1, hi = n_knots - 1;      // count over [1, n_knots - 2]
  while (lo < hi) {
    const std::int64_t mid = (lo + hi) / 2;
    if (knots[mid] < x) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo - 1;
}

SONAR_HD inline double tap_weight(const DevJob& j, double z, double sin_pi_frac, int k) {
  const double half = 0.5 * static_cast<double>(j.taps);
  const double az = ::fabs(z);
  if (az > half) return 0.0;
  double sinc;
  if (az < 1e-4) {
    const double pz = kPiD * z;
    sinc = 1.0 - pz * pz / 6.0;
  } else {
    const double num = (k & 1) != 0 ? -sin_pi_frac : sin_pi_frac;
    sinc = num / (kPiD * z);
  }
  if (!j.kaiser) {
    const double cs = ::cos(kPiD * z / static_cast<double>(j.taps));
    return cs * cs * sinc;
  }
  const double x = (az < half ? az : half) * static_cast<double>(kKaiserStepsD);
  int ti = static_cast<int>(x);
  if (ti > j.kaiser_max_idx) ti = j.kaiser_max_idx;
  const double tf = x - static_cast<double>(ti);
  return ((1.0 - tf) * j.kaiser_table[ti] + tf * j.kaiser_table[ti + 1]) * sinc;
}

struct PassiveKernel {
  DevJob j;
  SONAR_HD void operator()(std::int64_t idx) const {
    const std::int64_t ch = idx / j.n, i = idx % j.n;
    const double x = static_cast<double>(i);
    const std::int64_t j0 = knot_interval(j.knots, j.n_knots, x);
    const double span = j.n > 1 ? (j.knots[j0 + 1] - j.knots[j0]) : 0.0;
    const double alpha = span > 0.0 ? (x - j.knots[j0]) / span : 0.0;
    const double t_true = j.start + j.clock_offset[ch] + x * j.inv_rate[ch];
    const double t_nom = j.start + x / j.fs;
    double acc_re = 0.0, acc_im = 0.0;
    for (std::int64_t p = 0; p < j.n_paths; ++p) {
      const double* dk = j.delay + (p * j.n_ch + ch) * j.n_knots;
      const double delay = dk[j0] + alpha * (dk[j0 + 1] - dk[j0]);
      const double u = t_true - delay;
      const double a_re = j.amp[2 * p], a_im = j.amp[2 * p + 1];
      if (j.tones) {
        double tot_re = 0.0, tot_im = 0.0;
        for (std::int64_t m = 0; m < j.n_tones; ++m) {
          const double* gk = j.gain + ((p * j.n_ch + ch) * j.n_gain_tones + (j.directional ? m : 0)) * j.n_knots;
          const double g = gk[j0] + alpha * (gk[j0 + 1] - gk[j0]);
          double cycles = j.tone_freq[m] * (j.time_zero + u) + j.tone_phase[m] / (2.0 * kPiD);
          if (j.baseband) cycles = cycles - j.fc * t_nom;
          const double ang = 2.0 * kPiD * (cycles - ::floor(cycles));
          const double s = j.tone_scale[p * j.n_tones + m] * g;
          tot_re += s * ::cos(ang);
          if (j.baseband || j.analytic_tones) tot_im += s * ::sin(ang);
        }
        if (j.baseband || j.analytic_tones) {
          acc_re += a_re * tot_re - a_im * tot_im;
          acc_im += a_re * tot_im + a_im * tot_re;
        } else {
          acc_re += a_re * tot_re;
        }
        continue;
      }
      const double* gk = j.gain + (p * j.n_ch + ch) * j.n_knots;
      const double gain = gk[j0] + alpha * (gk[j0 + 1] - gk[j0]);
      const double pos = (u - j.series_first) * j.series_rate;
      const double n0_d = ::floor(pos);
      const double frac = pos - n0_d;
      const auto n0 = static_cast<std::int64_t>(n0_d);
      const double sin_pi_frac = ::sin(kPiD * frac);
      const int half_taps = j.taps / 2;
      const double* sp = j.series + 2 * p * j.series_len;
      double v_re = 0.0, v_im = 0.0;
      for (int k = -half_taps; k < half_taps; ++k) {
        const std::int64_t at = n0 - k;
        if (at < 0 || at >= j.series_len) continue;
        const double w = tap_weight(j, frac + static_cast<double>(k), sin_pi_frac, k);
        v_re += w * sp[2 * at];
        if (j.series_is_complex) v_im += w * sp[2 * at + 1];
      }
      double r_re = 1.0, r_im = 0.0;
      if (j.baseband || j.series_carrier != 0.0) {
        double cycles = j.series_carrier * u;
        if (j.baseband) cycles = cycles - j.fc * t_nom;
        const double ang = 2.0 * kPiD * (cycles - ::floor(cycles));
        r_re = ::cos(ang);
        r_im = ::sin(ang);
      }
      const double vr_re = gain * (v_re * r_re - v_im * r_im), vr_im = gain * (v_re * r_im + v_im * r_re);
      acc_re += a_re * vr_re - a_im * vr_im;
      if (j.baseband) acc_im += a_re * vr_im + a_im * vr_re;
    }
    if (j.baseband) {
      j.out[2 * idx] += acc_re;
      j.out[2 * idx + 1] += acc_im;
    } else {
      j.out[idx] += acc_re;
    }
  }
};

}  // namespace

void passive_run_cuda(const PassiveDeviceJob& job, double* out_real, std::complex<double>* out_complex, int device) {
  if (job.n <= 0 || job.n_ch <= 0 || job.n_paths <= 0) return;
  cuda_check(cudaSetDevice(device), "select device");
  const std::size_t n_out = static_cast<std::size_t>(job.n_ch * job.n) * (job.baseband ? 2U : 1U);
  double* host_out = job.baseband ? reinterpret_cast<double*>(out_complex) : out_real;
  DeviceBuffer<double> d_out(host_out, n_out);
  DeviceBuffer<double> d_knots(job.knots), d_off(job.clock_offset), d_rate(job.inv_rate), d_delay(job.delay),
      d_gain(job.gain), d_scale(job.tone_scale.empty() ? std::vector<double>{0.0} : job.tone_scale),
      d_freq(job.tone_freq.empty() ? std::vector<double>{0.0} : job.tone_freq),
      d_phase(job.tone_phase.empty() ? std::vector<double>{0.0} : job.tone_phase),
      d_kaiser(job.kaiser_table.empty() ? std::vector<double>{0.0} : job.kaiser_table);
  DeviceBuffer<double> d_amp(reinterpret_cast<const double*>(job.amplitude.data()), 2 * job.amplitude.size());
  DeviceBuffer<double> d_series(job.series.empty() ? nullptr : reinterpret_cast<const double*>(job.series.data()),
                                2 * job.series.size());
  const bool directional = !job.tones ? false : (static_cast<std::int64_t>(job.gain.size()) ==
                                                 job.n_paths * job.n_ch * job.n_tones * job.n_knots && job.n_tones > 1);
  DevJob j{job.tones, job.baseband, job.analytic_tones, job.series_is_complex, job.kaiser, directional,
           job.n, job.n_ch, job.n_knots, job.n_paths, job.n_tones, job.series_len, directional ? job.n_tones : 1,
           job.taps, job.kaiser_table.empty() ? 0 : static_cast<int>(job.kaiser_table.size()) - 2,
           job.start, job.fs, job.fc, job.time_zero, job.series_first, job.series_rate, job.series_carrier,
           d_knots.data(), d_off.data(), d_rate.data(), d_delay.data(), d_gain.data(), d_scale.data(), d_freq.data(),
           d_phase.data(), d_amp.data(), d_series.data(), d_kaiser.data(), d_out.data()};
  parallel_for_cuda(job.n_ch * job.n, PassiveKernel{j});
  d_out.download(host_out);
}

}  // namespace sonar::sim
