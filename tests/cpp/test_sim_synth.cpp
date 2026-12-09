// The synthesis kernel's sampled-pulse branch and arrival-time solve (sonar/sim/synth.hpp,
// synth_kernel.hpp), and the path pairing with per-ray range rates (sonar/sim/paths.hpp).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "sonar/sim/paths.hpp"
#include "sonar/sim/synth.hpp"
#include "sonar/sim/synth_kernel.hpp"
#include "sonar/sim/synth_tiled.hpp"

using namespace sonar;  // NOLINT(google-build-using-namespace)

namespace {

constexpr double kC = 1500.0;
constexpr double kF0 = 8000.0;
constexpr double kDuration = 0.02;

sim::SynthElement element(const Vec3d& position, const Vec3d& velocity) {
  sim::SynthElement e;
  e.position = position;
  e.velocity = velocity;
  e.axes = element_axes(Vec3d{0.0, 1.0, 0.0});
  return e;  // beamwidths NaN: omnidirectional
}

/// A rectangular CW ping (type 0), or the same as a sampled pulse (type 3).
sim::SynthParams params(int type, bool baseband) {
  sim::SynthParams p;
  p.waveform.type = type;
  p.waveform.f_start = p.waveform.f_stop = kF0;
  p.waveform.duration = kDuration;
  p.sound_speed = kC;
  p.sample_rate = baseband ? 16000.0 : 48000.0;
  p.start_time = 0.5;
  p.n_samples = static_cast<std::int64_t>(0.06 * p.sample_rate);
  p.complex_baseband = baseband;
  p.center_frequency = kF0;
  p.tx = element(Vec3d{0.0, 0.0, 0.0}, Vec3d{1.0, 2.0, 0.0});
  return p;
}

/// An envelope table of `bands` equal parts of 1 and their sum.
std::vector<double> ones_table(std::int64_t n_fine, int bands) {
  std::vector<double> t(static_cast<std::size_t>(2 * n_fine * (bands + 1)), 0.0);
  for (std::int64_t m = 0; m < n_fine; ++m) {
    for (int i = 0; i < bands; ++i) t[static_cast<std::size_t>(2 * (m * (bands + 1) + i))] = 1.0 / bands;
    t[static_cast<std::size_t>(2 * (m * (bands + 1) + bands))] = 1.0;
  }
  return t;
}

void attach(sim::SynthParams& p, const std::vector<double>& table, std::int64_t n_fine, int bands) {
  p.envelope.data = table.data();
  p.envelope.n_fine = n_fine;
  p.envelope.n_bands = bands;
  p.envelope.rate = static_cast<double>(n_fine - 6) / kDuration;
  p.envelope.offset = 2.0;
  p.envelope.carrier = kF0;
  for (int i = 0; i < bands; ++i) p.envelope.knot_frequency[i] = kF0;
}

std::vector<sim::SynthPath> two_paths() {
  sim::SynthPath a;
  a.q = a.p = Vec3d{0.0, 400.0, 5.0};
  a.q_velocity = a.p_velocity = Vec3d{0.0, -12.0, 0.0};
  sim::SynthPath b;
  b.q = Vec3d{20.0, 395.0, -30.0};
  b.p = Vec3d{20.0, 395.0, 40.0};
  b.q_velocity = Vec3d{0.3, 0.0, 0.0};
  b.amp_re = 0.2F;
  b.amp_im = -0.7F;
  return {a, b};
}

}  // namespace

TEST(Synth, ArrivalTimePassesConvergeToTheClosedForm) {
  // A point closing at v on a still, co-located transmitter and receiver: sound emitted at
  // 0 returns at 2 r0 / (c + v). What n passes leave outbound is about (r0 / c)(v / c)^n.
  const double r0 = 400.0, v = 12.0;
  const sim::SynthElement at_origin = element(Vec3d{}, Vec3d{});
  sim::SynthPath path;
  path.q = path.p = Vec3d{0.0, r0, 0.0};
  path.q_velocity = path.p_velocity = Vec3d{0.0, -v, 0.0};
  const double exact = 2.0 * r0 / (kC + v);
  double r_out = 0.0, r_back = 0.0;
  const double t_default = sim::arrival_time(at_origin, at_origin, path, kC, 0.0, r_out, r_back);
  const double t34 = sim::arrival_time(at_origin, at_origin, path, kC, 0.0, r_out, r_back, Vec3d{}, 3, 4);
  const double t44 = sim::arrival_time(at_origin, at_origin, path, kC, 0.0, r_out, r_back, Vec3d{}, 4, 4);
  EXPECT_EQ(t_default, t44);  // the defaults are (4, 4)
  const double left = (r0 / kC) * std::pow(v / kC, 3);  // 0.137 us
  EXPECT_NEAR(std::abs(t34 - exact), left, 0.1 * left);
  EXPECT_NEAR(std::abs(t44 - exact), left * v / kC, 0.2 * left * v / kC);
  const double t88 = sim::arrival_time(at_origin, at_origin, path, kC, 0.0, r_out, r_back, Vec3d{}, 8, 8);
  EXPECT_NEAR(t88, exact, 1e-15);
}

TEST(Synth, SampledPulseWithAConstantEnvelopeIsTheAnalyticTone) {
  // b(u) = 1: the sampled branch gives exp(2 pi i F u(t)), which is the analytic kernel's
  // rectangular CW pulse. Same pass count on both.
  const std::vector<sim::SynthElement> rx{element(Vec3d{0.1, 0.0, 0.0}, Vec3d{1.0, 2.0, 0.0}),
                                         element(Vec3d{-0.4, 0.0, 0.2}, Vec3d{1.0, 2.0, 0.1})};
  const auto paths = two_paths();
  for (const bool baseband : {true, false}) {
    for (const int bands : {1, 4}) {
      sim::SynthParams cw = params(0, baseband);
      cw.arrival_passes_out = cw.arrival_passes_back = sim::kSampledArrivalPasses;
      cw.platform_acceleration = Vec3d{0.2, 0.0, 0.1};
      const std::size_t n = rx.size() * static_cast<std::size_t>(cw.n_samples) * (baseband ? 2U : 1U);
      std::vector<float> ref(n, 0.0F), out(n, 0.0F);
      sim::synthesize(Backend::Host, cw, rx, paths, ref.data());

      sim::SynthParams sampled = cw;
      sampled.waveform.type = 3;
      const std::int64_t n_fine = 1000;
      const auto table = ones_table(n_fine, bands);
      attach(sampled, table, n_fine, bands);
      sim::synthesize(Backend::Host, sampled, rx, paths, out.data());

      double peak = 0.0, worst = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        peak = std::max(peak, static_cast<double>(std::abs(ref[i])));
        worst = std::max(worst, static_cast<double>(std::abs(ref[i] - out[i])));
      }
      EXPECT_GT(peak, 1e-6);
      EXPECT_LT(worst, 5e-7 * peak) << "baseband " << baseband << ", bands " << bands;
    }
  }
}

TEST(Synth, SampledPulseReadsTheEnvelopeAtTheEmissionTime) {
  // A still geometry and an envelope b(u) = u / T (a ramp, which the cubic reads exactly):
  // sample n of the baseband record is (u / T) exp(2 pi i F (u - t)) / (r_out r_back),
  // u = t - (r_out + r_back) / c.
  sim::SynthParams p = params(3, true);
  p.tx = element(Vec3d{}, Vec3d{});
  const std::vector<sim::SynthElement> rx{element(Vec3d{0.5, 0.0, 0.0}, Vec3d{})};
  sim::SynthPath path;
  path.q = path.p = Vec3d{30.0, 400.0, -20.0};
  const std::int64_t n_fine = 806;
  std::vector<double> table(static_cast<std::size_t>(2 * n_fine * 2), 0.0);
  for (std::int64_t m = 0; m < n_fine; ++m) {
    const double u = (static_cast<double>(m) - 2.0) / 800.0;  // u / T at fine sample m
    table[static_cast<std::size_t>(4 * m)] = table[static_cast<std::size_t>(4 * m + 2)] = u;
  }
  attach(p, table, n_fine, 1);
  std::vector<float> out(static_cast<std::size_t>(2 * p.n_samples), 0.0F);
  sim::synthesize(Backend::Host, p, rx, {path}, out.data());
  const double r_out = norm(path.q), r_back = norm(path.p - rx[0].position);
  int inside = 0;
  for (std::int64_t n = 0; n < p.n_samples; ++n) {
    const double t = p.start_time + static_cast<double>(n) / p.sample_rate;
    const double u = t - (r_out + r_back) / kC;
    std::complex<double> expected{0.0, 0.0};
    if (u >= 0.0 && u <= kDuration) {
      expected = std::polar(u / kDuration / (r_out * r_back), 2.0 * M_PI * kF0 * (u - t));
      ++inside;
    } else if (std::abs(u) < 1e-9 || std::abs(u - kDuration) < 1e-9) {
      continue;  // a sample on the pulse's edge may fall either side
    }
    EXPECT_NEAR(out[static_cast<std::size_t>(2 * n)], expected.real(), 2e-12) << n;
    EXPECT_NEAR(out[static_cast<std::size_t>(2 * n + 1)], expected.imag(), 2e-12) << n;
  }
  EXPECT_GT(inside, 300);
}

TEST(Synth, SampledPulseNeedsItsTable) {
  sim::SynthParams p = params(3, true);
  const std::vector<sim::SynthElement> rx{element(Vec3d{}, Vec3d{})};
  std::vector<float> out(static_cast<std::size_t>(2 * p.n_samples), 0.0F);
  EXPECT_THROW(sim::synthesize(Backend::Host, p, rx, two_paths(), out.data()), std::invalid_argument);
  const auto table = ones_table(100, 1);
  attach(p, table, 100, 1);
  EXPECT_NO_THROW(sim::synthesize(Backend::Host, p, rx, two_paths(), out.data()));
  p.envelope.n_bands = sim::kMaxEnvelopeBands + 1;
  EXPECT_THROW(sim::synthesize(Backend::Host, p, rx, two_paths(), out.data()), std::invalid_argument);
  p.envelope.n_bands = 1;
  p.arrival_passes_out = 0;
  EXPECT_THROW(sim::synthesize(Backend::Host, p, rx, two_paths(), out.data()), std::invalid_argument);
}

TEST(Synth, CudaAndHostAgreeOnASampledPulse) {
  if (!cuda_available()) GTEST_SKIP() << "no CUDA device";
  const std::vector<sim::SynthElement> rx{element(Vec3d{0.1, 0.0, 0.0}, Vec3d{1.0, 2.0, 0.0}),
                                         element(Vec3d{-0.4, 0.0, 0.2}, Vec3d{1.0, 2.0, 0.1})};
  const auto paths = two_paths();
  for (const bool baseband : {true, false}) {
    sim::SynthParams p = params(3, baseband);
    p.arrival_passes_out = p.arrival_passes_back = sim::kSampledArrivalPasses;
    const std::int64_t n_fine = 1000;
    const int bands = 4;
    auto table = ones_table(n_fine, bands);
    // An envelope with structure, and absorption that makes the gain vary across the band.
    for (std::int64_t m = 0; m < n_fine; ++m) {
      for (int i = 0; i <= bands; ++i) {
        const double x = static_cast<double>(m) / static_cast<double>(n_fine);
        const double scale = i == bands ? 1.0 : 1.0 / bands;
        table[static_cast<std::size_t>(2 * (m * (bands + 1) + i))] = scale * std::cos(9.0 * x);
        table[static_cast<std::size_t>(2 * (m * (bands + 1) + i) + 1)] = scale * std::sin(5.0 * x);
      }
    }
    attach(p, table, n_fine, bands);
    for (int i = 0; i < bands; ++i) p.envelope.knot_frequency[i] = 6000.0 + 1000.0 * i;
    p.absorption_f_min = 6000.0;
    p.absorption_f_max = 10000.0;
    for (int i = 0; i < sim::kAbsorptionTableSize; ++i) p.absorption_db_per_m[i] = 0.002 + 0.0005 * i;
    const std::size_t n = rx.size() * static_cast<std::size_t>(p.n_samples) * (baseband ? 2U : 1U);
    std::vector<float> host(n, 0.0F), device(n, 0.0F);
    sim::synthesize(Backend::Host, p, rx, paths, host.data());
    sim::synthesize(Backend::Cuda, p, rx, paths, device.data());
    double peak = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      peak = std::max(peak, static_cast<double>(std::abs(host[i])));
      worst = std::max(worst, static_cast<double>(std::abs(host[i] - device[i])));
    }
    EXPECT_GT(peak, 1e-7);
    EXPECT_LT(worst, 1e-6 * peak) << "baseband " << baseband;
  }
}

// --- the HFM re-seed interval (opt-in, sonar-td8u) ----------------------------------------------------------------

namespace {

/// The shipped 12 km sweep (4-6 kHz, 2 s, D-256) at the 12 km scenes' baseband rate (8 kHz), one path at 12 km.
sim::SynthParams hfm_params(int type = 4) {
  sim::SynthParams p;
  p.waveform.type = type;
  p.waveform.f_start = 4000.0;
  p.waveform.f_stop = 6000.0;
  p.waveform.duration = 2.0;
  p.waveform.window_alpha = 0.1;
  p.sound_speed = kC;
  p.sample_rate = 8000.0;
  p.start_time = 2.0 * 12000.0 / kC - 0.1;
  p.n_samples = static_cast<std::int64_t>(2.3 * p.sample_rate);
  p.complex_baseband = true;
  p.center_frequency = 5000.0;
  p.tx = element(Vec3d{0.0, 0.0, 10.0}, Vec3d{1.5, 0.0, 0.0});
  return p;
}

std::vector<float> run_hfm(const sim::SynthParams& p, Backend backend = Backend::Host) {
  const std::vector<sim::SynthElement> rx{element(Vec3d{0.0, 0.15, 10.0}, Vec3d{1.5, 0.0, 0.0})};
  sim::SynthPath path;
  path.q = path.p = Vec3d{740.0, 12000.0, 4.0};
  path.q_velocity = path.p_velocity = Vec3d{-6.0, 0.0, 0.0};
  std::vector<float> out(static_cast<std::size_t>(2 * p.n_samples), 0.0F);
  sim::synthesize(backend, p, rx, {path}, out.data());
  return out;
}

/// Largest phase error (rad) of the recurrence at interval b: 2 pi D3 (b-1)(b-2)(b-3)/6, with D3 = 2 k^2 f^3 / fs^3 the
/// third difference of the phase (cycles) at the top of the sweep, k = (1/f1 - 1/f0) / T, times 1.01^3 for du/dt
/// (Doppler under 8 m/s). docs/PHYSICS_NOTES.md Sec. 48.
double stepping_bound(int b) {
  const double k = (1.0 / 6000.0 - 1.0 / 4000.0) / 2.0;
  const double d3 = 2.0 * k * k * 6000.0 * 6000.0 * 6000.0 * std::pow(1.01, 3) / std::pow(8000.0, 3);
  return 6.283185307179586 * d3 * std::max(b - 1, 0) * std::max(b - 2, 0) * std::max(b - 3, 0) / 6.0;
}

double peak_of(const std::vector<float>& a) {
  double peak = 0.0;
  for (std::size_t i = 0; i + 1 < a.size(); i += 2) {
    peak = std::max(peak, std::hypot(static_cast<double>(a[i]), static_cast<double>(a[i + 1])));
  }
  return peak;
}

double worst_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double worst = 0.0;
  for (std::size_t i = 0; i + 1 < a.size(); i += 2) {
    worst = std::max(worst, std::hypot(static_cast<double>(a[i]) - static_cast<double>(b[i]),
                                       static_cast<double>(a[i + 1]) - static_cast<double>(b[i + 1])));
  }
  return worst;
}

}  // namespace

TEST(Synth, HfmReseedDefaultIsEightOnHostAndCudaAndFourOnMetal) {
  // The owner, 2026-12-04: "yes 8 for cpu and cuda, metal stays at 4". Before: 4 on every backend (D-335).
  EXPECT_EQ(sim::hfm_reseed_default(Backend::Host), 8);
  EXPECT_EQ(sim::hfm_reseed_default(Backend::Cuda), 8);
  EXPECT_EQ(sim::hfm_reseed_default(Backend::Metal), 4);
  EXPECT_EQ(sim::kHfmReseedLegacy, 4);
  sim::SynthParams p = hfm_params();
  EXPECT_EQ(p.hfm_reseed_interval, 0);              // 0: the backend's default, resolved by synthesize
  const auto by_default = run_hfm(p);
  EXPECT_GT(peak_of(by_default), 0.0);
  p.hfm_reseed_interval = 8;
  EXPECT_EQ(run_hfm(p), by_default);                // the host's default is 8, bit for bit
  p.hfm_reseed_interval = 4;
  const auto legacy = run_hfm(p);
  EXPECT_NE(legacy, by_default);                    // 4 is still selectable and is not the default record
  EXPECT_LE(worst_diff(legacy, by_default) / peak_of(legacy), stepping_bound(8) + stepping_bound(4) + std::pow(2.0, -23));
}

TEST(Synth, HfmReseedIntervalOtherThanAPowerOfTwoUpToSixteenIsRefused) {
  for (int n : {0, 1, 2, 4, 8, 16}) EXPECT_TRUE(sim::hfm_reseed_interval_valid(n)) << n;
  for (int n : {-4, 3, 5, 6, 12, 32, 64}) {
    EXPECT_FALSE(sim::hfm_reseed_interval_valid(n)) << n;
    sim::SynthParams p = hfm_params();
    p.hfm_reseed_interval = n;
    EXPECT_THROW(run_hfm(p), std::invalid_argument) << n;
  }
  // Refused whatever the pulse: a value that is not an interval is a mistake even where it would be ignored.
  sim::SynthParams lfm = hfm_params(1);
  lfm.hfm_reseed_interval = 3;
  EXPECT_THROW(run_hfm(lfm), std::invalid_argument);
}

TEST(Synth, HfmReseedIntervalStaysInsideTheThirdDerivativeBound) {
  sim::SynthParams p = hfm_params();
  p.hfm_reseed_interval = 1;
  const auto exact = run_hfm(p);                    // the phase evaluated at every sample
  const double peak = peak_of(exact);
  const double f32 = std::pow(2.0, -23);            // the stored samples' rounding, both records
  double previous = 0.0;
  for (int b : {4, 8, 16}) {
    p.hfm_reseed_interval = b;
    const double d = worst_diff(run_hfm(p), exact) / peak;
    EXPECT_LE(d, stepping_bound(b) + f32) << "interval " << b;
    if (b > 4) EXPECT_GT(d, previous) << "interval " << b;
    previous = d;
    std::cout << "[hfm reseed] interval " << b << ": max |x - x1| / peak " << d << ", bound "
              << stepping_bound(b) + f32 << "\n";
  }
}

TEST(Synth, HfmReseedIntervalLeavesOtherPulsesAlone) {
  for (int type : {0, 1, 2}) {
    sim::SynthParams p = hfm_params(type);
    if (type == 0) p.waveform.f_stop = p.waveform.f_start;
    const auto base = run_hfm(p);
    EXPECT_GT(peak_of(base), 0.0) << type;
    for (int b : {1, 8, 16}) {
      p.hfm_reseed_interval = b;
      EXPECT_EQ(run_hfm(p), base) << "type " << type << " interval " << b;
    }
  }
}

TEST(Synth, CudaHonoursTheHfmReseedInterval) {
  if (!cuda_available()) GTEST_SKIP() << "no CUDA device";
  for (int b : {0, 4, 8, 16}) {                     // 0: each backend's default, 8 on both
    sim::SynthParams p = hfm_params();
    p.hfm_reseed_interval = b;
    const auto host = run_hfm(p, Backend::Host);
    const auto device = run_hfm(p, Backend::Cuda);
    EXPECT_LT(worst_diff(host, device), 1e-6 * peak_of(host)) << "interval " << b;
  }
}

TEST(Synth, TiledTwoStagePipelineMatchesHostAcrossAllWaveformsAndBatches) {
  // Verify the exact Stage A (prepare_synth_pair + deterministic compaction) and Stage B
  // (512-sample tile accumulation across tile boundaries) shared with synth_cuda.cu against
  // Backend::Host across CW (0), LFM (1), Gaussian (2), Sampled (3), and 12 km HFM (4),
  // both baseband and real passband, with clock drift/offset, acceleration, directional
  // elements, culled paths, non-zero initial output, and forced multi-batch path chunking.
  std::vector<sim::SynthElement> rx(5);
  for (int i = 0; i < 5; ++i) {
    rx[static_cast<std::size_t>(i)] =
        element(Vec3d{0.12 * i, -0.05 * i, 10.0 + 0.02 * i}, Vec3d{1.6, -0.3, 0.05});
    rx[static_cast<std::size_t>(i)].clock_offset = 1.5e-6 * (i - 2);
    rx[static_cast<std::size_t>(i)].clock_drift = 2.0e-6 * (i - 2);
    rx[static_cast<std::size_t>(i)].beamwidth_az = 0.9;
    rx[static_cast<std::size_t>(i)].beamwidth_el = 0.7;
  }
  rx[4].axes = element_axes(Vec3d{0.0, -1.0, 0.0});  // facing away: culled by directivity!

  std::vector<sim::SynthPath> paths;
  for (int ip = 0; ip < 18; ++ip) {
    sim::SynthPath sp{};
    sp.q = Vec3d{25.0 * (ip - 8), 380.0 + 9.0 * ip, 8.0 + 1.5 * ip};
    sp.p = Vec3d{25.0 * (ip - 8) + 2.0, 382.0 + 9.0 * ip, 12.0 - 1.2 * ip};
    sp.q_velocity = Vec3d{-3.5 + 0.4 * ip, -6.0, 0.1};
    sp.p_velocity = sp.q_velocity;
    if (ip % 5 == 2) {
      sp.amp_re = 0.0F;  // culled zero-amplitude path
      sp.amp_im = 0.0F;
    } else if (ip % 7 == 3) {
      sp.q = sp.p = Vec3d{0.0, 25000.0, 10.0};  // culled out-of-window path
      sp.amp_re = 1.0F;
    } else {
      sp.amp_re = static_cast<float>(0.35 * std::cos(0.7 * ip));
      sp.amp_im = static_cast<float>(0.35 * std::sin(0.7 * ip));
    }
    paths.push_back(sp);
  }

  for (const bool baseband : {true, false}) {
    for (const int type : {0, 1, 2, 3, 4}) {
      sim::SynthParams p;
      p.waveform.type = type;
      p.waveform.f_start = 6000.0;
      p.waveform.f_stop = type == 0 ? 6000.0 : 9500.0;
      p.waveform.duration = 0.035;  // > 512 samples so pulses cross multiple 512-sample tiles
      p.waveform.window_alpha = 0.15;
      p.waveform.amplitude = 1.25;
      p.sound_speed = kC;
      p.sample_rate = baseband ? 24000.0 : 48000.0;
      p.start_time = 0.46;
      p.n_samples = static_cast<std::int64_t>(0.09 * p.sample_rate);
      p.complex_baseband = baseband;
      p.center_frequency = 7750.0;
      p.platform_acceleration = Vec3d{0.08, -0.04, 0.02};
      p.absorption_f_min = 5000.0;
      p.absorption_f_max = 11000.0;
      for (int i = 0; i < sim::kAbsorptionTableSize; ++i) {
        p.absorption_db_per_m[i] = 0.0004 + 0.0001 * i;
      }
      p.tx = element(Vec3d{0.0, 0.0, 10.0}, Vec3d{1.6, -0.3, 0.05});
      p.tx.beamwidth_az = 1.1;
      p.tx.beamwidth_el = 0.8;
      p.hfm_reseed_interval = 8;

      const std::int64_t n_fine = 600;
      const int bands = 4;
      std::vector<double> table;
      if (type == 3) {
        p.arrival_passes_out = p.arrival_passes_back = sim::kSampledArrivalPasses;
        table = ones_table(n_fine, bands);
        for (std::int64_t m = 0; m < n_fine; ++m) {
          const double x = static_cast<double>(m) / static_cast<double>(n_fine);
          for (int i = 0; i <= bands; ++i) {
            const double sc = i == bands ? 1.0 : 1.0 / bands;
            table[static_cast<std::size_t>(2 * (m * (bands + 1) + i))] = sc * std::sin(3.14159 * x);
            table[static_cast<std::size_t>(2 * (m * (bands + 1) + i) + 1)] = sc * 0.4 * std::cos(6.0 * x);
          }
        }
        p.envelope.data = table.data();
        p.envelope.n_fine = n_fine;
        p.envelope.n_bands = bands;
        p.envelope.rate = static_cast<double>(n_fine - 6) / p.waveform.duration;
        p.envelope.offset = 2.0;
        p.envelope.carrier = p.center_frequency;
        for (int i = 0; i < bands; ++i) p.envelope.knot_frequency[i] = 6000.0 + 1000.0 * i;
      }

      const std::size_t stride = baseband ? 2U : 1U;
      const std::size_t n_out = rx.size() * static_cast<std::size_t>(p.n_samples) * stride;
      std::vector<float> ref(n_out), tiled(n_out);
      for (std::size_t i = 0; i < n_out; ++i) {
        const float init = 1.0e-5F * static_cast<float>(static_cast<int>(i % 13) - 6);
        ref[i] = init;
        tiled[i] = init;
      }

      sim::synthesize(Backend::Host, p, rx, paths, ref.data());
      // Force max_pairs_per_batch = 17 so 5 channels * 18 paths splits into 6 path batches!
      sim::synthesize_tiled_host_reference(p, rx, paths, tiled.data(), 17);

      double peak = 0.0, worst = 0.0;
      for (std::size_t i = 0; i < n_out; ++i) {
        peak = std::max(peak, static_cast<double>(std::abs(ref[i])));
        worst = std::max(worst, static_cast<double>(std::abs(ref[i] - tiled[i])));
      }
      EXPECT_GT(peak, 1e-5) << "type " << type << " baseband " << baseband;
      EXPECT_LT(worst, 1e-7 * peak) << "type " << type << " baseband " << baseband
                                    << " worst=" << worst << " peak=" << peak;

      // sonar-7n1z: the CUDA default Stage B (pairs at once, path-order segments), emulated on the host with small
      // windows so that its pair selection runs over many rounds. One segment: the ordered pipeline to the bit.
      // Three segments (the float sums regrouped): within the same bound of the host kernel as the ordered pipeline.
      for (const int at_once : {1, 3, 16}) {
        std::vector<float> par1(n_out), par3(n_out);
        for (std::size_t i = 0; i < n_out; ++i) par1[i] = par3[i] = 1.0e-5F * static_cast<float>(static_cast<int>(i % 13) - 6);
        sim::synthesize_tiled_parallel_host_reference(p, rx, paths, par1.data(), 17, at_once, 1, 5);
        EXPECT_EQ(par1, tiled) << "type " << type << " baseband " << baseband << " at_once " << at_once;
        sim::synthesize_tiled_parallel_host_reference(p, rx, paths, par3.data(), 17, at_once, 3, 5);
        double worst3 = 0.0;
        for (std::size_t i = 0; i < n_out; ++i) {
          worst3 = std::max(worst3, static_cast<double>(std::abs(ref[i] - par3[i])));
        }
        EXPECT_LT(worst3, 1e-7 * peak) << "type " << type << " baseband " << baseband << " at_once " << at_once;
      }
      // Round 2 (sonar-7n1z): the fixed-point Stage B, emulated. Within the same bound of the host kernel, and the
      // same record whatever the segments and the order the pairs are added in (exact integer sums).
      std::vector<float> fx1(n_out), fx7(n_out);
      for (std::size_t i = 0; i < n_out; ++i) fx1[i] = fx7[i] = 1.0e-5F * static_cast<float>(static_cast<int>(i % 13) - 6);
      sim::synthesize_tiled_fixed_host_reference(p, rx, paths, fx1.data(), 17, 1);
      sim::synthesize_tiled_fixed_host_reference(p, rx, paths, fx7.data(), 17, 7);
      EXPECT_EQ(fx1, fx7) << "type " << type << " baseband " << baseband;
      double worst_fx = 0.0;
      for (std::size_t i = 0; i < n_out; ++i) worst_fx = std::max(worst_fx, static_cast<double>(std::abs(ref[i] - fx1[i])));
      EXPECT_LT(worst_fx, 1e-7 * peak) << "type " << type << " baseband " << baseband << " worst=" << worst_fx;
    }
  }
}

TEST(Synth, CudaParallelStageBMatchesTheOrderedKernelAndTheHostOnADenseScene) {
  // sonar-7n1z: the default CUDA Stage B (pairs at once, path-order segments when the tiles x channels blocks do not
  // fill the device) against the ordered kernel (GPUSONAR_SYNTH_KERNEL=ordered) and the host, on a dense SAS-like
  // scene: a 2 ms LFM, 4,000 scatterers spread over 360 m of range (about 16 overlap a sample), 8 channels, 8 tiles,
  // so segments are used. Deterministic run to run; within the host bound of CudaTiledPipelineIsDeterministicAndMatchesHost
  // (1e-6 of the peak). (A first version used a 2 s pulse over which all 12,000 paths overlapped every sample: its
  // record cancelled to 6e-14 while each term was far larger, so no summation order met a bound relative to that peak.
  // The host emulation of this scene, synthesize_tiled_parallel_host_reference with 2 to 64 segments, is within
  // 1.8e-7 of the peak of the host kernel; with a 10 ms pulse, 80 overlaps, 5.1e-7: the regrouped float32 sums drift
  // with the number of paths that overlap a sample.)
  if (!cuda_available()) GTEST_SKIP() << "no CUDA device";
  sim::SynthParams p = hfm_params(1);
  p.waveform.duration = 0.002;
  p.start_time = 2.0 * 11900.0 / kC;
  p.n_samples = 4000;
  std::vector<sim::SynthElement> rx(8);
  for (int i = 0; i < 8; ++i) rx[static_cast<std::size_t>(i)] = element(Vec3d{0.0, 0.15 * i, 10.0}, Vec3d{1.5, 0.0, 0.0});
  std::vector<sim::SynthPath> paths(4000);
  for (int ip = 0; ip < 4000; ++ip) {
    auto& sp = paths[static_cast<std::size_t>(ip)];
    sp.q = Vec3d{40.0 * std::sin(0.013 * ip), 11905.0 + 360.0 * ip / 4000.0, 4.0 + 0.001 * ip};
    sp.p = sp.q;
    sp.amp_re = static_cast<float>(0.5 * std::cos(0.37 * ip));
    sp.amp_im = static_cast<float>(0.5 * std::sin(0.37 * ip));
  }
  const std::size_t n_out = rx.size() * static_cast<std::size_t>(p.n_samples) * 2U;
  std::vector<float> host(n_out, 0.0F), ordered(n_out, 0.0F), fast_a(n_out, 0.0F), fast_b(n_out, 0.0F);
  sim::synthesize(Backend::Host, p, rx, paths, host.data());
  setenv("GPUSONAR_SYNTH_KERNEL", "ordered", 1);
  sim::synthesize(Backend::Cuda, p, rx, paths, ordered.data());
  unsetenv("GPUSONAR_SYNTH_KERNEL");
  sim::synthesize(Backend::Cuda, p, rx, paths, fast_a.data());
  sim::synthesize(Backend::Cuda, p, rx, paths, fast_b.data());
  EXPECT_EQ(fast_a, fast_b);
  EXPECT_GT(peak_of(host), 0.0);
  std::cout << "dense scene: peak " << peak_of(host) << ", |ordered - host| " << worst_diff(host, ordered)
            << ", |fast - host| " << worst_diff(host, fast_a) << ", |fast - ordered| " << worst_diff(ordered, fast_a)
            << "\n";
  EXPECT_LT(worst_diff(host, ordered), 1e-6 * peak_of(host));
  EXPECT_LT(worst_diff(host, fast_a), 1e-6 * peak_of(host));
  EXPECT_LT(worst_diff(ordered, fast_a), 1e-6 * peak_of(host));
  // The other Stage B options (sonar-7n1z): fixed-point and lanes, within the same bounds, deterministic.
  for (const char* kernel : {"fixed", "lanes"}) {
    std::vector<float> opt_a(n_out, 0.0F), opt_b(n_out, 0.0F);
    setenv("GPUSONAR_SYNTH_KERNEL", kernel, 1);
    sim::synthesize(Backend::Cuda, p, rx, paths, opt_a.data());
    sim::synthesize(Backend::Cuda, p, rx, paths, opt_b.data());
    unsetenv("GPUSONAR_SYNTH_KERNEL");
    EXPECT_EQ(opt_a, opt_b) << kernel;
    EXPECT_LT(worst_diff(host, opt_a), 1e-6 * peak_of(host)) << kernel;
  }
}

TEST(Synth, CudaTiledPipelineIsDeterministicAndMatchesHost) {
  if (!cuda_available()) GTEST_SKIP() << "no CUDA device";
  sim::SynthParams p = hfm_params();
  std::vector<sim::SynthElement> rx(8);
  for (int i = 0; i < 8; ++i) {
    rx[static_cast<std::size_t>(i)] =
        element(Vec3d{0.0, 0.15 * i, 10.0}, Vec3d{1.5, 0.0, 0.0});
  }
  std::vector<sim::SynthPath> paths(40);
  for (int ip = 0; ip < 40; ++ip) {
    paths[static_cast<std::size_t>(ip)].q = Vec3d{700.0 + 3.0 * ip, 11980.0 + 2.0 * ip, 4.0 + 0.2 * ip};
    paths[static_cast<std::size_t>(ip)].p = paths[static_cast<std::size_t>(ip)].q;
    paths[static_cast<std::size_t>(ip)].q_velocity = Vec3d{-5.0, 0.2 * (ip % 5), 0.0};
    paths[static_cast<std::size_t>(ip)].p_velocity = paths[static_cast<std::size_t>(ip)].q_velocity;
    paths[static_cast<std::size_t>(ip)].amp_re = static_cast<float>(0.5 * std::cos(0.4 * ip));
    paths[static_cast<std::size_t>(ip)].amp_im = static_cast<float>(0.5 * std::sin(0.4 * ip));
  }
  const std::size_t n_out = rx.size() * static_cast<std::size_t>(p.n_samples) * 2U;
  std::vector<float> host(n_out, 0.0F), cuda_a(n_out, 0.0F), cuda_b(n_out, 0.0F);
  sim::synthesize(Backend::Host, p, rx, paths, host.data());
  sim::synthesize(Backend::Cuda, p, rx, paths, cuda_a.data());
  sim::synthesize(Backend::Cuda, p, rx, paths, cuda_b.data());
  EXPECT_EQ(cuda_a, cuda_b);  // 100% bit-for-bit run-to-run determinism on CUDA
  EXPECT_LT(worst_diff(host, cuda_a), 1e-6 * peak_of(host));
}

TEST(Paths, TwoWayPathsCarryARangeRatePerRay) {
  sim::ImageSourceConfig cfg;  // direct and surface image
  cfg.sound_speed = kC;
  cfg.max_order = 1;
  const Vec3d tx{0.0, 0.0, 10.0}, rx{0.0, 1.0, 10.0};
  const std::vector<double> points{30.0, 0.0, 20.0, 50.0, 5.0, 15.0};
  const auto out = sim::image_source_eigenrays(cfg, tx, points.data(), 2);
  const auto back = sim::image_source_eigenrays(cfg, rx, points.data(), 2);
  ASSERT_EQ(out.n_rays, 2);
  const std::vector<std::complex<double>> amplitude{{2.0, 0.0}, {1.0, 0.0}};
  // The surface-bounce ray of each leg lengthens: 0.5 m/s out, -0.25 m/s back.
  const std::vector<double> rate_out{0.0, 0.5, 0.0, 0.5}, rate_back{0.0, -0.25, 0.0, -0.25};
  const std::vector<double> velocity{1.0, 0.0, 0.0, 0.0, 2.0, 0.0};
  const std::size_t room = 8;
  std::vector<double> q(3 * room), p(3 * room), vq(3 * room, 99.0), vp(3 * room, 99.0);
  std::vector<std::complex<double>> amp(room);

  const std::int64_t kept = sim::two_way_paths_doppler(
      sim::view(out), sim::view(back), tx, rx, amplitude.data(), velocity.data(), nullptr, nullptr,
      sim::RangeRates{rate_out.data(), rate_back.data()}, q.data(), p.data(), amp.data(), vq.data(), vp.data());
  ASSERT_EQ(kept, 8);
  // The positions and amplitudes are those of the plain pairing.
  const auto plain = sim::two_way_paths(sim::view(out), sim::view(back), tx, rx, amplitude.data(), velocity.data(),
                                        nullptr, nullptr);
  ASSERT_EQ(plain.size(), 8);
  for (std::size_t i = 0; i < 3 * room; ++i) {
    EXPECT_EQ(q[i], plain.q[i]);
    EXPECT_EQ(p[i], plain.p[i]);
  }
  // Order: scatterer, outbound ray, return ray.
  for (std::int64_t i = 0; i < 2; ++i) {
    for (std::int64_t a = 0; a < 2; ++a) {
      for (std::int64_t b = 0; b < 2; ++b) {
        const auto at = static_cast<std::size_t>(i * 4 + a * 2 + b);
        EXPECT_EQ(amp[at], plain.amplitude[at]);
        for (std::size_t x = 0; x < 3; ++x) {
          const double v = velocity[static_cast<std::size_t>(3 * i) + x];
          const double launch_out = out.launch[static_cast<std::size_t>(3 * (i * 2 + a)) + x];
          const double launch_back = back.launch[static_cast<std::size_t>(3 * (i * 2 + b)) + x];
          EXPECT_DOUBLE_EQ(vq[3 * at + x], v + rate_out[static_cast<std::size_t>(i * 2 + a)] * launch_out);
          EXPECT_DOUBLE_EQ(vp[3 * at + x], v + rate_back[static_cast<std::size_t>(i * 2 + b)] * launch_back);
        }
      }
    }
  }
  // Direct-direct pair of the first scatterer: no rate, the scatterer's own velocity.
  EXPECT_EQ(vq[0], 1.0);
  EXPECT_EQ(vp[0], 1.0);

  // One leg only, and no scatterer velocities: the other end stays still.
  const std::int64_t kept_out = sim::two_way_paths_doppler(
      sim::view(out), sim::view(back), tx, rx, amplitude.data(), nullptr, nullptr, nullptr,
      sim::RangeRates{rate_out.data(), nullptr}, q.data(), p.data(), amp.data(), vq.data(), vp.data());
  ASSERT_EQ(kept_out, 8);
  for (std::size_t i = 0; i < 3 * room; ++i) EXPECT_EQ(vp[i], 0.0);
  EXPECT_DOUBLE_EQ(vq[3 * 2 + 2], 0.5 * out.launch[3 * 1 + 2]);  // scatterer 0, bounce ray out
  // The speed of the apparent position along the ray is the range rate.
  EXPECT_NEAR(std::sqrt(vq[6] * vq[6] + vq[7] * vq[7] + vq[8] * vq[8]), 0.5, 1e-15);

  EXPECT_THROW(sim::two_way_paths_doppler(sim::view(out), sim::view(back), tx, rx, amplitude.data(), nullptr, nullptr,
                                          nullptr, sim::RangeRates{}, q.data(), p.data(), amp.data(), vq.data(), nullptr),
               std::invalid_argument);
}

// D-387 A1 (sonar-6u7a): a non-finite scatterer gave NaN arrival times, whose sample window the kernels cast to an
// integer (undefined behaviour; in practice a NaN in sample 0 of every channel). `synthesize` refuses non-finite input
// by name before any backend runs, and each kernel copy skips a pair whose arrival times are not finite.
TEST(Synth, NonFiniteInputIsRefusedBeforeTheKernels) {
  const sim::SynthParams p = params(0, false);
  const std::vector<sim::SynthElement> rx{element(Vec3d{}, Vec3d{})};
  std::vector<float> out(static_cast<std::size_t>(p.n_samples), 0.0F);
  for (const double bad : {std::nan(""), HUGE_VAL, -HUGE_VAL}) {
    auto paths = two_paths();
    paths[1].q.x = bad;
    EXPECT_THROW(sim::synthesize(Backend::Host, p, rx, paths, out.data()), std::invalid_argument);
    paths = two_paths();
    paths[0].amp_re = static_cast<float>(bad);
    EXPECT_THROW(sim::synthesize(Backend::Host, p, rx, paths, out.data()), std::invalid_argument);
    auto rx_bad = rx;
    rx_bad[0].velocity.y = bad;
    EXPECT_THROW(sim::synthesize(Backend::Host, p, rx_bad, two_paths(), out.data()), std::invalid_argument);
    sim::SynthParams p_bad = p;
    p_bad.tx.position.z = bad;
    EXPECT_THROW(sim::synthesize(Backend::Host, p_bad, rx, two_paths(), out.data()), std::invalid_argument);
  }
  EXPECT_NO_THROW(sim::synthesize(Backend::Host, p, rx, two_paths(), out.data()));
}

TEST(Synth, KernelsSkipAPairWhoseArrivalIsNotFinite) {
  for (const int type : {0, 1, 4}) {
    sim::SynthParams p = params(type, false);
    if (type != 0) p.waveform.f_stop = 1.2 * kF0;
    p.hfm_reseed_interval = 8;
    const std::vector<sim::SynthElement> rx{element(Vec3d{}, Vec3d{})};
    for (const double bad : {std::nan(""), HUGE_VAL, -HUGE_VAL}) {
      std::vector<sim::SynthPath> paths = two_paths();
      paths[0].q.y = bad;
      paths[0].p.y = bad;
      std::vector<float> out(static_cast<std::size_t>(p.n_samples), 0.0F);
      const sim::SynthKernel<sim::HostAccumulate> k{p, rx.data(), paths.data(), out.data(), 1, 1, sim::HostAccumulate{}};
      k.pair(0, 0);                                         // the host kernel
      for (float v : out) ASSERT_EQ(v, 0.0F) << "type " << type << " input " << bad;
      sim::PreparedSynthPair prep{};
      EXPECT_FALSE(sim::prepare_synth_pair(p, rx[0], paths[0], prep));   // the CUDA kernels' stage A
    }
  }
}
