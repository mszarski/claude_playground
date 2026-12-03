// Stage 2 of the long-range array's reference design, in C++ on records built here where the
// answer is known in closed form: the decimate-first stage (a tone through it, streaming against
// whole-ping, two boards on their own clocks), blanking, the navigation receiver (water depth from
// altitude and the loss of bottom lock, pings outside the fixes' span, what it leaves in a record),
// the values carried in metadata.extra_json, and the sound-speed ladder (rungs, the built profile,
// the depth sigma's limit). tests/python/test_decimate.py, test_blanking.py, test_nav_adapter.py and
// test_profile_ladder.py hold the same code against simulated pings and the Python stages.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "sonar/live/chain.hpp"
#include "sonar/live/decimate.hpp"
#include "sonar/live/environment.hpp"
#include "sonar/live/sync.hpp"
#include "sonar/live/udp_source.hpp"

using namespace sonar;        // NOLINT(google-build-using-namespace)
using namespace sonar::live;  // NOLINT(google-build-using-namespace)

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFs = 102400.0;

// A raw record: `boards` boards of four inputs each, a 4-6 kHz pulse, a window of `n` samples from 0.1 s.
PingRecord raw_record(std::int64_t boards, std::int64_t n) {
  PingRecord r;
  r.samples.resize(4 * boards, n, SampleKind::RealPassband);
  r.samples.sample_rate = kFs;
  r.samples.start_time = 0.1;
  r.transmit.waveform.type = WaveformType::Lfm;
  r.transmit.waveform.f_start = 4000.0;
  r.transmit.waveform.f_stop = 6000.0;
  r.transmit.waveform.duration = 0.05;
  r.environment.sound_speed = 1500.0;
  r.metadata.adc_full_scale = 2.5;
  for (std::int64_t c = 0; c < 4 * boards; ++c) {
    Element el;
    el.lever_arm = Vec3d{0.15 * static_cast<double>(c), 0.0, 0.0};
    r.geometry.rx.push_back(el);
  }
  set_default_channel_tables(r);
  r.metadata.boards.clear();
  r.metadata.channel_board.clear();
  for (std::int64_t b = 0; b < boards; ++b) {
    Board board;
    board.reference_channel = static_cast<std::int32_t>(4 * b);
    r.metadata.boards.push_back(board);
    for (int k = 0; k < 4; ++k) r.metadata.channel_board.push_back(static_cast<std::int32_t>(b));
  }
  return r;
}

// The reference burst (a Hann-windowed chirp, as sync.cpp builds it) at time t after its start.
double burst_at(const Reference& ref, double t) {
  if (t < 0.0 || t > ref.duration) return 0.0;
  const double k = (ref.f_stop - ref.f_start) / ref.duration, w = std::sin(kPi * t / ref.duration);
  return w * w * std::cos(2.0 * kPi * (ref.f_start * t + 0.5 * k * t * t));
}

// The board resampler's 16 weights at fractional position `frac` from the formula, a sine and a cosine a tap (sync.cpp
// until sonar-fy6).
void direct_weights(double frac, double* w) {
  constexpr int half = 8;
  for (int k = -half + 1; k <= half; ++k) {
    const double d = static_cast<double>(k) - frac;
    const double sinc = std::abs(d) < 1e-12 ? 1.0 : std::sin(kPi * d) / (kPi * d);
    w[k + half - 1] = sinc * (0.5 + 0.5 * std::cos(kPi * d / half));
  }
}

// The board resampler one channel row at a time (sync.cpp until sonar-drc; the reference for the tests below): every
// sample's weights computed again for every row, from the formula (`direct`, sync.cpp until sonar-fy6) or from
// resample_weights (sync.cpp since).
void resample_row_by_row(float* x, std::int64_t n, double offset, double drift, double fs, bool direct) {
  constexpr int taps = 16, half = taps / 2;
  std::vector<float> out(static_cast<std::size_t>(n), 0.0F);
  for (std::int64_t m = 0; m < n; ++m) {
    const double pos = (static_cast<double>(m) / fs - offset) * fs * (1.0 + drift);
    const auto base = static_cast<std::int64_t>(std::floor(pos));
    const double frac = pos - static_cast<double>(base);
    double w[taps];
    if (direct) {
      direct_weights(frac, w);
    } else {
      resample_weights(frac, w);
    }
    double acc = 0.0;
    for (int k = -half + 1; k <= half; ++k) {
      const std::int64_t idx = base + k;
      if (idx < 0 || idx >= n) continue;
      acc += w[k + half - 1] * static_cast<double>(x[idx]);
    }
    out[static_cast<std::size_t>(m)] = static_cast<float>(acc);
  }
  std::copy(out.begin(), out.end(), x);
}

// The decimate-first stage's baseband correction one channel at a time (decimate.cpp correct_baseband until sonar-59u;
// the reference for the test below): every sample's weights and carrier turn computed again for every channel, the
// weights from the formula (`direct`) or from resample_weights.
void correct_channel_by_channel(PingRecord& record, const std::vector<double>& offset, const std::vector<double>& drift_ppm, bool direct) {
  Samples& s = record.samples;
  const std::int64_t n = s.n_samples;
  const double fs = s.sample_rate, fc = s.center_frequency;
  constexpr int taps = 16, half = taps / 2;
  for (std::int64_t c = 0; c < s.n_channels; ++c) {
    const auto b = static_cast<std::size_t>(record.metadata.channel_board[static_cast<std::size_t>(c)]);
    const double o = offset[b], d = drift_ppm[b] * 1e-6;
    if (o == 0.0 && d == 0.0) continue;
    std::complex<float>* x = s.channel_complex(c);
    std::vector<std::complex<float>> y(static_cast<std::size_t>(n));
    for (std::int64_t m = 0; m < n; ++m) {
      const double pos = (static_cast<double>(m) / fs - o) * fs * (1.0 + d);
      const auto base = static_cast<std::int64_t>(std::floor(pos));
      const double frac = pos - static_cast<double>(base);
      double w[taps];
      if (direct) {
        direct_weights(frac, w);
      } else {
        resample_weights(frac, w);
      }
      std::complex<double> acc = 0.0;
      for (int k = -half + 1; k <= half; ++k) {
        const std::int64_t idx = base + k;
        if (idx < 0 || idx >= n) continue;
        acc += w[k + half - 1] * std::complex<double>(x[idx]);
      }
      const double cycles = fc * (static_cast<double>(m) - pos) / fs;
      const double ph = -2.0 * kPi * (cycles - std::floor(cycles));
      y[static_cast<std::size_t>(m)] = std::complex<float>(acc * std::complex<double>(std::cos(ph), std::sin(ph)));
    }
    std::copy(y.begin(), y.end(), x);
  }
}

// The largest difference between a weight from three trig calls and the formula's, over every tap and position below
// (measured 2.8e-16 with this C++ library's sine and cosine, 2.5e-16 with numpy's; the weights are at most 1): a weight's
// last bit or two.
constexpr double kWeightBound = 4.5e-16;

}  // namespace

TEST(Sync, ResampleWeightsFromThreeTrigCallsAreTheFormulasTapByTap) {
  // sonar-fy6: resample_weights makes a position's 16 weights from sin(pi frac), cos(pi frac / 8) and sin(pi frac / 8).
  // Tap by tap against the formula over a dense set of fractions, the ones at the ends (0, the smallest, next to 1/2 and
  // to 1) and the fractions the chain makes (positions (m / fs - offset) fs (1 + drift) of a board late or early,
  // with or without drift).
  std::vector<double> fracs;
  for (int i = 0; i < 200000; ++i) fracs.push_back(static_cast<double>(i) / 200000.0);
  for (double f : {0.0, std::numeric_limits<double>::denorm_min(), 1e-300, 1e-13, 1e-12, 1.1e-12, 1e-9, 0.5, std::nextafter(0.5, 0.0),
                   std::nextafter(0.5, 1.0), std::nextafter(1.0, 0.0), 1.0 - 1e-12, 1.0 - 1.1e-12, 1.0 - 1e-9, 1.0 - 1e-15}) {
    fracs.push_back(f);
  }
  for (double offset : {3.1e-4, -1.7e-4, 2.1e-3, 1.234567e-5}) {
    for (double drift : {0.0, 12e-6, -55.5e-6}) {
      for (std::int64_t m = 0; m < 20000; m += 7) {
        const double pos = (static_cast<double>(m) / kFs - offset) * kFs * (1.0 + drift);
        fracs.push_back(pos - std::floor(pos));
      }
    }
  }
  double worst = 0.0;
  for (double f : fracs) {
    ASSERT_GE(f, 0.0);
    ASSERT_LT(f, 1.0);
    double got[16], want[16];
    resample_weights(f, got);
    direct_weights(f, want);
    for (int k = 0; k < 16; ++k) {
      ASSERT_TRUE(std::isfinite(got[k])) << f << " " << k;
      worst = std::max(worst, std::abs(got[k] - want[k]));
    }
  }
  std::printf("resample_weights against the formula: largest difference %.3g over %zu positions\n", worst, fracs.size());
  EXPECT_LE(worst, kWeightBound);
  // On a sample: the tap at k = 0 is 1 and every other tap 0, exactly, so the sample is passed on as it is.
  double w[16];
  resample_weights(0.0, w);
  for (int k = -7; k <= 8; ++k) EXPECT_EQ(w[k + 7], k == 0 ? 1.0 : 0.0) << k;
  // Next to the following sample (frac = 1 - 2^-53, 1 - 1e-9): its tap (k = 1) is 1 to a bit or two, as the formula's;
  // sin(pi frac) taken as is there (not from frac - 1) is off by up to 3e-16 / (pi (1 - frac)) relatively: all of it at 1 - 2^-53.
  for (double f : {std::nextafter(1.0, 0.0), 1.0 - 1e-9}) {
    resample_weights(f, w);
    EXPECT_NEAR(w[8], 1.0, kWeightBound) << f;
  }
}

TEST(Sync, BoardsResampledTogetherGiveTheRowByRowSamplesToTheBit) {
  // sonar-drc: synchronise() computes a board's sinc weights once a block of samples for all its rows, in groups of
  // rows. Its samples must be the row-by-row resampler's with the same weights, to the bit, with the clocks it
  // estimated: three boards of 4, 11 (more than one group) and 1 inputs, a window that is not a whole number of blocks,
  // a board 2.1 ms late (taps past the start) and one early (taps past the end), drifts both ways. Each board's first
  // input carries the reference bursts as its clock sees them, every input noise and a tone.
  // sonar-fy6: the weights come from three trig calls a sample, not a sine and a cosine a tap; against the formula's
  // weights every sample is within one float spacing of its value plus 16 x kWeightBound x the largest input.
  const std::int64_t n = 3 * 4096 + 1237;
  const std::vector<std::int64_t> counts = {4, 11, 1};
  const std::vector<double> late = {0.0, 2.1e-3, -1.3e-3}, fast = {0.0, 35e-6, -20e-6};
  Reference ref;
  ref.lead = 5e-3;
  ref.tail = 10e-3;
  ref.search_time = 3e-3;
  PingRecord r = raw_record(1, n);
  r.samples.resize(16, n, SampleKind::RealPassband);
  r.samples.sample_rate = kFs;
  r.geometry.rx.resize(16);
  r.metadata.boards.assign(3, Board{});
  r.metadata.channel_board.clear();
  r.metadata.channel_element.clear();
  std::uint64_t state = 12345U;
  auto noise = [&state] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) / 9007199254740992.0 - 0.5;
  };
  const double t_a = ref.lead, t_b = static_cast<double>(n) / kFs - ref.tail - ref.duration;
  std::int64_t c = 0;
  for (std::size_t b = 0; b < counts.size(); ++b) {
    r.metadata.boards[b].reference_channel = static_cast<std::int32_t>(c);
    for (std::int64_t k = 0; k < counts[b]; ++k, ++c) {
      r.metadata.channel_board.push_back(static_cast<std::int32_t>(b));
      r.metadata.channel_element.push_back(static_cast<std::int32_t>(c));
      for (std::int64_t i = 0; i < n; ++i) {
        const double since = late[b] + static_cast<double>(i) / (kFs * (1.0 + fast[b]));
        double v = 1e-3 * std::cos(2.0 * kPi * (4700.0 + 37.0 * static_cast<double>(c)) * since) + 1e-4 * noise();
        if (k == 0) v += 2e-3 * (burst_at(ref, since - t_a) + burst_at(ref, since - t_b));
        r.samples.channel(c)[i] = static_cast<float>(v);
      }
    }
  }
  PingRecord got = r;
  const SyncResult s = synchronise(got, ref);
  ASSERT_EQ(s.offset.size(), 3U);
  EXPECT_NEAR(s.offset[1], late[1], 1e-6);
  EXPECT_NEAR(s.offset[2], late[2], 1e-6);
  EXPECT_NEAR(s.drift_ppm[1], 35.0, 1.0);
  EXPECT_NEAR(s.drift_ppm[2], -20.0, 1.0);
  PingRecord want = r, formula = r;
  for (std::int64_t ch = 0; ch < 16; ++ch) {
    const auto b = static_cast<std::size_t>(want.metadata.channel_board[static_cast<std::size_t>(ch)]);
    if (s.offset[b] == 0.0 && s.drift_ppm[b] == 0.0) continue;
    resample_row_by_row(want.samples.channel(ch), n, s.offset[b], s.drift_ppm[b] * 1e-6, kFs, false);
    resample_row_by_row(formula.samples.channel(ch), n, s.offset[b], s.drift_ppm[b] * 1e-6, kFs, true);
  }
  ASSERT_EQ(got.samples.data.size(), want.samples.data.size());
  float largest = 0.0F;
  for (float v : r.samples.data) largest = std::max(largest, std::abs(v));
  std::size_t moved = 0, ulps[4] = {0, 0, 0, 0};
  for (std::size_t i = 0; i < want.samples.data.size(); ++i) {
    ASSERT_EQ(got.samples.data[i], want.samples.data[i]) << i;   // exact: the same float, not a near one
    moved += want.samples.data[i] != r.samples.data[i] ? 1 : 0;
    const float g = got.samples.data[i], f = formula.samples.data[i];
    const float spacing = std::nextafter(std::max(std::abs(g), std::abs(f)), std::numeric_limits<float>::infinity()) -
                          std::max(std::abs(g), std::abs(f));
    ASSERT_LE(std::abs(static_cast<double>(g) - f), spacing + 16.0 * kWeightBound * largest) << i;
    float step = f;
    std::size_t apart = 0;
    while (step != g && apart < 3) {
      step = std::nextafter(step, g);
      ++apart;
    }
    ++ulps[apart];
  }
  std::printf("against the formula's weights: %zu samples equal, %zu one float apart, %zu two, %zu more\n", ulps[0], ulps[1], ulps[2],
              ulps[3]);
  EXPECT_GT(moved, want.samples.data.size() / 2);   // the boards that run late or early were resampled
}

TEST(Decimate, PlanFollowsTheBandAndATonePassesWithItsPhase) {
  PingRecord r = raw_record(1, 40000);
  const DecimatePlan plan = plan_decimation(r, {});
  EXPECT_EQ(plan.factor, 17);                       // floor(102400 / (2 x 1.5 x 2000))
  EXPECT_DOUBLE_EQ(plan.carrier, 5000.0);
  EXPECT_DOUBLE_EQ(plan.passband, 1500.0);
  EXPECT_NEAR(plan.stopband, kFs / 17.0 - 1500.0, 1e-9);
  EXPECT_EQ(plan.taps.size() % 2, 1U);
  EXPECT_NEAR(plan.delay_s(), 0.5 * static_cast<double>(plan.taps.size() - 1) / kFs, 1e-15);
  // cos(2 pi f t + phi) in the band comes out as exp(j (2 pi (f - fc) t + phi)), t from the transmit; a tone at the
  // synchronisation reference's frequency does not come out at all.
  const double f = 5600.0, phi = 0.7;
  for (std::int64_t i = 0; i < r.samples.n_samples; ++i) {
    const double t = r.samples.start_time + static_cast<double>(i) / kFs;
    r.samples.channel(0)[i] = static_cast<float>(std::cos(2.0 * kPi * f * t + phi));
    r.samples.channel(1)[i] = static_cast<float>(std::cos(2.0 * kPi * 43000.0 * t));
  }
  PingRecord whole = r;
  DecimateOptions on;
  on.enabled = true;
  decimate_record(whole, on);
  ASSERT_TRUE(whole.samples.is_complex());
  EXPECT_EQ(whole.samples.n_samples, (r.samples.n_samples - 1) / 17 + 1);
  EXPECT_DOUBLE_EQ(whole.samples.center_frequency, 5000.0);
  EXPECT_DOUBLE_EQ(whole.samples.start_time, 0.1);
  for (std::int64_t m = 40; m < whole.samples.n_samples - 40; ++m) {
    const double t = 0.1 + static_cast<double>(m) * 17.0 / kFs;
    const std::complex<double> want = std::polar(1.0, 2.0 * kPi * (f - 5000.0) * t + phi);
    EXPECT_LT(std::abs(std::complex<double>(whole.samples.channel_complex(0)[m]) - want), 0.01) << m;
    EXPECT_LT(std::abs(whole.samples.channel_complex(1)[m]), 2e-4F) << m;
  }
  // Streaming, row by row in uneven pieces: the same samples exactly.
  PingDecimator dec(r, on);
  std::vector<float> rows(static_cast<std::size_t>(r.samples.n_samples * 4));
  for (std::int64_t i = 0; i < r.samples.n_samples; ++i) {
    for (std::int64_t c = 0; c < 4; ++c) rows[static_cast<std::size_t>(i * 4 + c)] = r.samples.channel(c)[i];
  }
  std::int64_t at = 0;
  for (std::int64_t n : {1, 5, 128, 1000, 7, 100000}) {
    const std::int64_t take = std::min(n, r.samples.n_samples - at);
    dec.feed(rows.data() + at * 4, take);
    at += take;
  }
  PingRecord like = r;
  dec.finish(like);
  ASSERT_EQ(like.samples.data.size(), whole.samples.data.size());
  for (std::size_t i = 0; i < like.samples.data.size(); ++i) ASSERT_EQ(like.samples.data[i], whole.samples.data[i]) << i;
  // A band that does not fit is refused, not bent.
  DecimateOptions bad = on;
  bad.f_low = 60000.0;
  bad.f_high = 70000.0;
  EXPECT_THROW(plan_decimation(r, bad), std::invalid_argument);
}

TEST(Decimate, ClocksComeFromTheKeptStretchesAndTheBasebandIsCorrected) {
  // Two boards: the second samples 180 us late and 20 ppm fast. A 5.3 kHz tone on every input, the reference bursts
  // on each board's first input, each as that board's clock sees it.
  const std::int64_t n = 60000;
  const double offset = 180e-6, drift = 20e-6;
  PingRecord r = raw_record(2, n);
  Reference ref;
  const double t_a = ref.lead, t_b = static_cast<double>(n) / kFs - ref.tail - ref.duration;      // from the window's opening
  for (std::int64_t c = 0; c < 8; ++c) {
    const bool late = c >= 4;
    for (std::int64_t i = 0; i < n; ++i) {
      // Sample i of a board was taken at true time start + offset + i / (fs (1 + drift)).
      const double since = (late ? offset : 0.0) + static_cast<double>(i) / (kFs * (late ? 1.0 + drift : 1.0));
      double v = 1e-3 * std::cos(2.0 * kPi * 5300.0 * (r.samples.start_time + since));
      if (c % 4 == 0) v += 2e-3 * (burst_at(ref, since - t_a) + burst_at(ref, since - t_b));
      r.samples.channel(c)[i] = static_cast<float>(v);
    }
  }
  PingRecord full = r;
  const SyncResult a = synchronise(full, ref);
  DecimateOptions on;
  on.enabled = true;
  PingRecord staged = r;
  const SyncResult b = decimate_record(staged, on, &ref);
  ASSERT_TRUE(a.ok);
  ASSERT_TRUE(b.ok);
  EXPECT_NEAR(b.offset[1], offset, 1e-6);
  EXPECT_NEAR(b.drift_ppm[1], 20.0, 0.5);
  EXPECT_NEAR(b.offset[1], a.offset[1], 1e-9);        // the same stretches, the same estimate
  EXPECT_NEAR(b.drift_ppm[1], a.drift_ppm[1], 1e-3);
  EXPECT_EQ(staged.metadata.boards[1].synchronised, 1);
  SyncResult facts;
  ASSERT_TRUE(decimated_sync_facts(staged, facts));
  EXPECT_TRUE(facts.ok);
  EXPECT_NEAR(facts.offset[1], b.offset[1], 1e-15);
  // After the correction the late board's tone has the first board's phase; without it, it is 0.95 of a cycle out.
  PingRecord uncorrected = r;
  decimate_record(uncorrected, on);
  const std::int64_t m = staged.samples.n_samples / 2;
  const auto phase_between = [&](const PingRecord& rec) {
    return std::arg(std::complex<double>(rec.samples.channel_complex(5)[m]) * std::conj(std::complex<double>(rec.samples.channel_complex(1)[m])));
  };
  EXPECT_NEAR(phase_between(staged), 0.0, 0.02);
  EXPECT_GT(std::abs(phase_between(uncorrected)), 0.2);
  // A record decimated without a reference says nothing about clocks.
  SyncResult none;
  PingRecord plain = uncorrected;
  EXPECT_FALSE(decimated_sync_facts(plain, none));
}

TEST(Decimate, BoardsCorrectedTogetherGiveTheChannelByChannelSamplesToTheBit) {
  // sonar-59u: correct_baseband computes a board's weights and carrier turns once a block of samples for up to 8 of its
  // channels, every board's blocks in parallel. Its samples must be the channel-by-channel loop's with the same
  // weights, to the bit: five boards of 4, 11 (more than one group), 1, 3 and 2 channels whose channels are
  // interleaved in the record, one on the first board's clock (left as it is), one 2.1 ms late (taps past the start),
  // one early (taps past the end), one with drift alone; a window that is not a whole number of blocks.
  // The weights come from three trig calls a sample (resample_weights), not a sine and a cosine a tap: against the
  // formula's weights (the loop before sonar-59u) every part of every sample is within one float spacing of its value
  // plus 16 x kWeightBound x the largest input.
  const std::int64_t n = 3 * 256 + 117;
  const double fs = 512000.0 / 17.0, fc = 43000.0;
  const std::vector<std::int32_t> board_of = {0, 1, 1, 2, 1, 1, 3, 1, 4, 1, 0, 1, 1, 3, 1, 0, 1, 4, 1, 0, 3};
  const std::vector<double> offset = {0.0, 2.1e-3, -1.3e-3, 0.0, 7.7e-5}, drift_ppm = {0.0, 35.0, -20.0, 12.5, 0.0};
  PingRecord r;
  const auto n_ch = static_cast<std::int64_t>(board_of.size());
  r.samples.resize(n_ch, n, SampleKind::ComplexBaseband);
  r.samples.sample_rate = fs;
  r.samples.center_frequency = fc;
  r.metadata.channel_board = board_of;
  r.metadata.boards.assign(offset.size(), Board{});
  std::uint64_t state = 2718281U;
  auto noise = [&state] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) / 9007199254740992.0 - 0.5;
  };
  for (std::int64_t c = 0; c < n_ch; ++c) {
    for (std::int64_t i = 0; i < n; ++i) {
      const double ph = 2.0 * kPi * (0.013 + 0.002 * static_cast<double>(c)) * static_cast<double>(i);
      r.samples.channel_complex(c)[i] = std::complex<float>(static_cast<float>(1e-3 * std::cos(ph) + 1e-4 * noise()),
                                                            static_cast<float>(1e-3 * std::sin(ph) + 1e-4 * noise()));
    }
  }
  PingRecord got = r, want = r, formula = r;
  correct_baseband(got, offset, drift_ppm);
  correct_channel_by_channel(want, offset, drift_ppm, false);
  correct_channel_by_channel(formula, offset, drift_ppm, true);
  double largest = 0.0;
  for (const float v : r.samples.data) largest = std::max(largest, static_cast<double>(std::abs(v)));
  largest *= std::sqrt(2.0);              // the largest complex input's magnitude, at most
  std::size_t moved = 0, ulps[4] = {0, 0, 0, 0};
  const auto spacing = [](float a, float b) {
    const float big = std::max(std::abs(a), std::abs(b));
    return static_cast<double>(std::nextafter(big, std::numeric_limits<float>::infinity()) - big);
  };
  for (std::int64_t c = 0; c < n_ch; ++c) {
    for (std::int64_t i = 0; i < n; ++i) {
      const std::complex<float> g = got.samples.channel_complex(c)[i], w = want.samples.channel_complex(c)[i];
      ASSERT_EQ(g.real(), w.real()) << c << " " << i;   // exact: the same float, not a near one
      ASSERT_EQ(g.imag(), w.imag()) << c << " " << i;
      moved += g != r.samples.channel_complex(c)[i] ? 1 : 0;
      const std::complex<float> f = formula.samples.channel_complex(c)[i];
      for (const auto& [gp, fp] : {std::pair{g.real(), f.real()}, std::pair{g.imag(), f.imag()}}) {
        ASSERT_LE(std::abs(static_cast<double>(gp) - fp), spacing(gp, fp) + 16.0 * kWeightBound * largest) << c << " " << i;
        float step = fp;
        std::size_t apart = 0;
        while (step != gp && apart < 3) {
          step = std::nextafter(step, gp);
          ++apart;
        }
        ++ulps[apart];
      }
    }
    if (board_of[static_cast<std::size_t>(c)] == 0) {
      EXPECT_TRUE(std::equal(got.samples.channel_complex(c), got.samples.channel_complex(c) + n, r.samples.channel_complex(c))) << c;
    }
  }
  std::printf("against the formula's weights: %zu parts equal, %zu one float apart, %zu two, %zu more\n", ulps[0], ulps[1], ulps[2],
              ulps[3]);
  EXPECT_GT(moved, static_cast<std::size_t>((n_ch - 4) * n) * 9 / 10);   // every channel of a board that moves was resampled
  // A channel whose board has no clock is refused.
  PingRecord bad = r;
  bad.metadata.channel_board[3] = 5;
  EXPECT_THROW(correct_baseband(bad, offset, drift_ppm), std::invalid_argument);
}

TEST(Blanking, ZeroesFromTheTransmitWithARaisedCosineReturn) {
  PingRecord r = raw_record(1, 20000);
  for (float& v : r.samples.data) v = 1.0F;
  BlankingOptions b;
  b.enabled = true;
  b.recovery_s = 0.07;
  b.taper_s = 0.01;
  EXPECT_DOUBLE_EQ(b.until(r), 0.12);                 // 0.05 s of pulse and the recovery
  blank_interval(r, -1e300, b.until(r), b.taper_s);
  for (std::int64_t i = 0; i < r.samples.n_samples; i += 97) {
    const double t = 0.1 + static_cast<double>(i) / kFs, out = t - 0.12;
    const double want = out <= 0.0 ? 0.0 : out >= 0.01 ? 1.0 : 0.5 - 0.5 * std::cos(kPi * out / 0.01);
    EXPECT_NEAR(r.samples.channel(2)[i], want, 1e-6) << i;
  }
}

TEST(Navigation, WaterDepthFromAltitudeHoldsThroughALossOfBottomLock) {
  WaterDepthOptions o;
  o.from_altitude = true;
  o.altitude_sigma_m = 0.3;
  o.depth_sigma_m = 0.4;
  o.hold_s = 30.0;
  o.hold_sigma_m_per_s = 0.1;
  WaterDepthTracker w(o);
  const std::int64_t s = 1000000000LL;
  WaterDepth d = w.update(0, 0.0, 0.0, 20.0, 80.0, true);
  EXPECT_DOUBLE_EQ(d.depth, 100.0);
  EXPECT_DOUBLE_EQ(d.sigma, 0.5);
  EXPECT_FALSE(d.held);
  d = w.update(10 * s, 20.0, 0.0, 22.0, std::nan(""), true);      // no altitude: the last value, less certain
  EXPECT_TRUE(d.held);
  EXPECT_DOUBLE_EQ(d.depth, 100.0);
  EXPECT_NEAR(d.sigma, std::sqrt(0.25 + 1.0 + 1.0), 1e-12);        // 0.1 m/s x 10 s and 0.05 m/m x 20 m, in quadrature
  d = w.update(20 * s, 40.0, 0.0, 22.0, 75.0, false);              // an altitude the log does not vouch for
  EXPECT_TRUE(d.held);
  EXPECT_TRUE(std::isnan(w.update(45 * s, 90.0, 0.0, 22.0, -1.0, true).depth));    // held too long: unknown
  EXPECT_DOUBLE_EQ(w.update(46 * s, 92.0, 0.0, 22.0, 70.0, true).depth, 92.0);
  EXPECT_TRUE(std::isnan(WaterDepthTracker().update(0, 0.0, 0.0, 20.0, 80.0, true).depth));   // not asked for: nothing
}

TEST(Navigation, PingsOutsideTheFixesTakeTheNearestAndTheRecordCarriesWhatWasSaid) {
  NavOptions o;
  o.water_depth.from_altitude = true;
  live::Navigation nav(o);
  PingRecord rec = raw_record(1, 2048);
  EXPECT_FALSE(nav.apply(rec));                                    // no fix yet
  for (int i = 0; i < 40; ++i) {
    char json[512];
    std::snprintf(json, sizeof(json),
                  "{\"time_ns\": %lld, \"x\": %.3f, \"y\": 0.0, \"z\": %.3f, \"roll\": %.4f, \"pitch\": 0.0, \"yaw\": 0.0, \"vx\": 1.5, \"vy\": 0.0, "
                  "\"vz\": 0.5, \"sound_speed\": %.2f, \"altitude\": %.3f, \"bottom_lock\": %s, \"roll_sigma\": 0.0005, \"altitude_sigma\": 0.2}",
                  1000000000LL + i * 100000000LL, 0.15 * i, 20.0 + 0.05 * i, 0.001 * i, 1500.0 - 0.1 * i, 80.0 - 0.05 * i, i < 30 ? "true" : "false");
    ASSERT_TRUE(nav.push(json));
  }
  EXPECT_FALSE(nav.push("{\"x\": 1.0}"));                          // no time: not a fix
  EXPECT_EQ(nav.size(), 40U);
  // Between fixes: interpolated; the water depth from the Doppler log; history, depth and log samples in the record.
  PingRecord r = raw_record(1, 2048);
  r.transmit.time_ns = 1000000000LL + 1050000000LL;                // halfway between fixes 10 and 11
  ASSERT_TRUE(nav.apply(r));
  EXPECT_NEAR(r.geometry.rx_pose.position.z, 20.525, 1e-9);
  EXPECT_NEAR(r.environment.water_depth, 100.0, 1e-6);
  EXPECT_GT(r.navigation.ins.size(), 20U);
  EXPECT_EQ(r.navigation.depth.size(), r.navigation.ins.size());
  EXPECT_EQ(r.navigation.dvl.size(), r.navigation.ins.size());
  EXPECT_NEAR(r.navigation.dvl.front().velocity_body.x, 1.5, 1e-9);
  const std::string& extra = r.metadata.extra_json;
  EXPECT_DOUBLE_EQ(extra_number(extra, "sound_speed_measured", 0.0), 1.0);
  EXPECT_DOUBLE_EQ(extra_number(extra, "roll_sigma", 0.0), 0.0005);
  EXPECT_DOUBLE_EQ(extra_number(extra, "water_depth_sigma_m", 0.0), 0.2);
  EXPECT_DOUBLE_EQ(extra_number(extra, "water_depth_held_s", -1.0), 0.0);
  const auto samples = extra_rows(extra, "sound_speed_samples", 5);
  ASSERT_GE(samples.size(), 3U);                                   // one every half metre of depth: 2 m of dive
  EXPECT_NEAR(samples[1][3] - samples[0][3], 0.5, 1e-6);
  // The next ping gets the samples taken since, not the same ones again.
  PingRecord next = raw_record(1, 2048);
  next.transmit.time_ns = r.transmit.time_ns + 1;
  ASSERT_TRUE(nav.apply(next));
  EXPECT_TRUE(extra_rows(next.metadata.extra_json, "sound_speed_samples", 5).empty());
  // Before the first fix and after the last: the nearest one, all of it and nothing past it.
  const std::vector<std::pair<std::int64_t, int>> outside{{0, 0}, {900000000000LL, 39}};
  for (const auto& [t_ns, index] : outside) {
    PingRecord q = raw_record(1, 2048);
    q.transmit.time_ns = t_ns;
    ASSERT_TRUE(nav.apply(q));
    EXPECT_NEAR(q.geometry.rx_pose.position.z, 20.0 + 0.05 * index, 1e-9);
    EXPECT_NEAR(q.geometry.rx_pose.rpy.x, 0.001 * index, 1e-12);
    EXPECT_NEAR(q.geometry.rx_pose.velocity.z, 0.5, 1e-12);
    EXPECT_NEAR(q.environment.sound_speed, 1500.0 - 0.1 * index, 1e-9);
    EXPECT_DOUBLE_EQ(q.geometry.tx_pose.position.z, q.geometry.rx_pose.position.z);
  }
}

TEST(ExtraJson, ValuesAreSetReplacedAndReadBesideWhatIsThere) {
  std::string extra;
  extra_set(extra, "nav", "{\"roll_sigma\": 0.001}");
  EXPECT_EQ(extra, "{\"nav\": {\"roll_sigma\": 0.001}}");
  extra = "{\"gpusonar\": {\"compressed\": true}, \"note\": \"a, b] }\"}";
  extra_set(extra, "decimated", "{\"factor\": 17, \"rows\": [[1, 2.5, -3e-2], [4, null, 6], [7, 8, 9]]}");
  extra_set(extra, "nav", "{\"roll_sigma\": 0.001}");
  extra_set(extra, "nav", "{\"roll_sigma\": 0.002, \"water_depth_sigma_m\": 1.5}");     // replaced, not added again
  EXPECT_EQ(extra.find("\"nav\""), extra.rfind("\"nav\""));
  EXPECT_DOUBLE_EQ(extra_number(extra, "roll_sigma", 0.0), 0.002);
  EXPECT_DOUBLE_EQ(extra_number(extra, "factor", 0.0), 17.0);
  EXPECT_DOUBLE_EQ(extra_number(extra, "absent", -4.0), -4.0);
  EXPECT_DOUBLE_EQ(extra_number(extra, "compressed", -4.0), -4.0);  // true is not a number
  const auto rows = extra_rows(extra, "rows", 3);
  ASSERT_EQ(rows.size(), 2U);                                       // the row with a null in it is not three numbers
  EXPECT_DOUBLE_EQ(rows[0][2], -0.03);
  EXPECT_DOUBLE_EQ(rows[1][0], 7.0);
  EXPECT_NE(extra.find("\"note\": \"a, b] }\""), std::string::npos);  // what was there is still there
}

TEST(Ladder, RungsInOrderABuiltProfileAndTheSigmasLimit) {
  ProfileOptions o;
  o.enabled = true;
  o.sample_sigma = 0.1;
  o.age_sigma_per_hour = 0.5;
  SoundSpeedLadder ladder(o);
  const std::vector<double> none;
  EXPECT_EQ(ladder.evaluate(0, 0.0, 0.0, 50.0, 1490.0, false, 200.0, none, none, 0.0, 0.05).rung, "prior");
  EXPECT_EQ(ladder.evaluate(0, 0.0, 0.0, 50.0, 1490.0, true, 200.0, none, none, 0.0, 0.05).rung, "local");
  for (double z = 40.0; z <= 60.0; z += 1.0) ladder.add(0, 0.0, 0.0, z, 1490.0 - 0.1 * (z - 50.0));
  const std::int64_t hour = 3600LL * 1000000000LL;
  const LadderProfile built = ladder.evaluate(hour, 0.0, 0.0, 50.0, 1490.0, true, 200.0, none, none, 0.017, 0.05);
  ASSERT_EQ(built.rung, "built");
  EXPECT_EQ(built.bins, 11);
  EXPECT_NEAR(built.span_lo, 40.5, 0.51);
  EXPECT_DOUBLE_EQ(built.depth.front(), 0.0);
  for (std::size_t i = 1; i + 1 < built.depth.size(); ++i) EXPECT_NEAR(built.sigma[i], std::hypot(0.1, 0.5), 1e-12);   // an hour old
  // Outside the sampled depths: the assumed gradient, and a sigma wider by the prior's gradient per metre.
  EXPECT_NEAR(built.speed.front(), built.speed[1] - 0.017 * built.depth[1], 1e-9);
  EXPECT_NEAR(built.sigma.front(), built.sigma[1] + 0.05 * built.depth[1], 1e-9);
  EXPECT_EQ(ladder.evaluate(0, 0.0, 0.0, 50.0, 1490.0, true, 200.0, {0.0, 200.0}, {1500.0, 1503.4}, 0.0, 0.05).rung, "supplied");
  // A profile nobody vouches for: the depth sigma is the prior's range^2 sigma_g / 2c.
  const double sigma = profile_depth_sigma(60.0, 1.0 * kPi / 180.0, 2000.0, {0.0, 5000.0}, {1500.0, 1500.0}, {1e9, 1e9}, 0.05);
  EXPECT_NEAR(sigma, refraction_sigma(2000.0, 1500.0, 0.05), 0.03 * refraction_sigma(2000.0, 1500.0, 0.05));
  // And a profile that is vouched for gives less.
  EXPECT_LT(profile_depth_sigma(60.0, 1.0 * kPi / 180.0, 2000.0, {0.0, 5000.0}, {1500.0, 1500.0}, {0.1, 0.1}, 0.05), 0.5 * sigma);
  ProfileOptions bad = o;
  bad.ladder = {"guess"};
  EXPECT_THROW(SoundSpeedLadder{bad}, std::invalid_argument);
  ProfileOptions family = o;
  family.ladder = {"family"};
  family.family = "mixed_layer";
  EXPECT_THROW(SoundSpeedLadder(family).evaluate(0, 0.0, 0.0, 50.0, 1490.0, true, 200.0, none, none, 0.0, 0.05), std::invalid_argument);
}

TEST(Ladder, SuppliedSigmaProfileAnchorLocalCastAnchorAndEnsemble) {
  const std::vector<double> ref_d{0.0, 30.0, 70.0, 250.0, 1000.0};
  const std::vector<double> ref_c{1500.0, 1500.5, 1494.5, 1488.0, 1500.75};
  const std::vector<double> ref_s{2.0, 2.5, 2.5, 0.4, 0.4};
  auto interp_vec = [](const std::vector<double>& x, const std::vector<double>& y, double at) {
    if (at <= x.front()) return y.front();
    if (at >= x.back()) return y.back();
    const auto hi = static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), at) - x.begin());
    const double w = (at - x[hi - 1]) / (x[hi] - x[hi - 1]);
    return y[hi - 1] + w * (y[hi] - y[hi - 1]);
  };
  // Unanchored depth-dependent sigma_profile: exact knot values and length/positivity checks.
  ProfileOptions sup;
  sup.enabled = true;
  sup.supplied_sigma_profile = ref_s;
  const LadderProfile unanchored = SoundSpeedLadder(sup).evaluate(0, 0.0, 0.0, 50.0, 1500.5, true, 1000.0, ref_d, ref_c, 0.0, 0.05);
  ASSERT_EQ(unanchored.rung, "supplied");
  EXPECT_EQ(unanchored.depth, ref_d);
  EXPECT_EQ(unanchored.speed, ref_c);
  EXPECT_EQ(unanchored.sigma, ref_s);
  EXPECT_TRUE(std::isnan(unanchored.span_lo));
  ProfileOptions bad_len = sup;
  bad_len.supplied_sigma_profile = {2.0, 2.5};
  EXPECT_THROW(SoundSpeedLadder(bad_len).evaluate(0, 0.0, 0.0, 50.0, 1500.5, true, 1000.0, ref_d, ref_c, 0.0, 0.05), std::invalid_argument);
  ProfileOptions bad_val = sup;
  bad_val.supplied_sigma_profile = {2.0, 0.0, 2.5, 0.4, 0.4};
  EXPECT_THROW(SoundSpeedLadder{bad_val}, std::invalid_argument);

  // Gaussian-anchored supplied profile (L_z = 75 m, sigma_s = 0.1 m/s): exact at own depth, zero kink, decays to deep ref.
  ProfileOptions anc = sup;
  anc.supplied_anchor_local = true;
  anc.supplied_anchor_decay_m = 75.0;
  anc.supplied_sample_sigma = 0.1;
  const double own = 50.0, c_ref_own = interp_vec(ref_d, ref_c, own), c_meas = c_ref_own + 3.0;
  const LadderProfile got = SoundSpeedLadder(anc).evaluate(0, 0.0, 0.0, own, c_meas, true, 1000.0, ref_d, ref_c, 0.0, 0.05);
  ASSERT_EQ(got.rung, "supplied");
  ASSERT_TRUE(std::binary_search(got.depth.begin(), got.depth.end(), own));
  EXPECT_DOUBLE_EQ(interp_vec(got.depth, got.speed, own), c_meas);
  EXPECT_NEAR(interp_vec(got.depth, got.sigma, own), 0.1, 1e-12);
  // Zero artificial derivative kink at own = 50 m (inside linear segment [30, 70] where dc_ref/dz = -0.15 /s).
  const double slope_left = (interp_vec(got.depth, got.speed, own) - interp_vec(got.depth, got.speed, own - 2.0)) / 2.0;
  const double slope_right = (interp_vec(got.depth, got.speed, own + 2.0) - interp_vec(got.depth, got.speed, own)) / 2.0;
  EXPECT_NEAR(slope_left, -0.15, 0.005);
  EXPECT_NEAR(slope_right, -0.15, 0.005);
  EXPECT_NEAR(slope_right - slope_left, 0.0, 0.006);
  // Deep water (z = 600 m, > 7 L_z below own): speed and sigma revert to the deep ocean reference.
  EXPECT_NEAR(interp_vec(got.depth, got.speed, 600.0), interp_vec(ref_d, ref_c, 600.0), 1e-6);
  EXPECT_NEAR(interp_vec(got.depth, got.sigma, 600.0), 0.4, 1e-6);
  // Graceful fallback when local sound speed is unmeasured.
  const LadderProfile unmeas = SoundSpeedLadder(anc).evaluate(0, 0.0, 0.0, own, c_meas, false, 1000.0, ref_d, ref_c, 0.0, 0.05);
  EXPECT_EQ(unmeas.depth, ref_d);
  EXPECT_EQ(unmeas.speed, ref_c);
  EXPECT_EQ(unmeas.sigma, ref_s);

  // Ensemble on anchored supplied: span [0, 125], outside gradient-anomaly members below 125 m + depth-dependent +-sigma(z) members.
  anc.ensemble = true;
  anc.ensemble_gradients = {-0.15, 0.017};
  anc.ensemble_extents = {40.0};
  const LadderProfile got_ens = SoundSpeedLadder(anc).evaluate(0, 0.0, 0.0, own, c_meas, true, 1000.0, ref_d, ref_c, 0.0, 0.05);
  EXPECT_DOUBLE_EQ(got_ens.span_lo, 0.0);
  EXPECT_DOUBLE_EQ(got_ens.span_hi, 125.0);
  std::vector<double> knots;
  std::vector<std::vector<double>> speeds;
  profile_ensemble(anc, got_ens, own, c_meas, 0.0, 0.05, 1000.0, knots, speeds);
  ASSERT_EQ(speeds.size(), 5U);   // member 0 + 2 gradient members below 125 m + 2 sigma members
  // Member 1 has gb = -0.15 /s on [125, 165], parallel to member 0 beyond 165 m.
  EXPECT_NEAR((interp_vec(knots, speeds[1], 165.0) - interp_vec(knots, speeds[1], 125.0)) / 40.0, -0.15, 1e-9);
  EXPECT_NEAR((interp_vec(knots, speeds[1], 400.0) - interp_vec(knots, speeds[0], 400.0)),
              (interp_vec(knots, speeds[1], 165.0) - interp_vec(knots, speeds[0], 165.0)), 1e-9);

  // Cast anchoring on built: eliminates single-bin dc/dz spike when absorb/add sees only own depth.
  const std::string cast_path = ::testing::TempDir() + "q72_cast_test.txt";
  {
    std::ofstream f(cast_path);
    for (int z = 0; z <= 100; z += 2) f << z << " 1500.0\n";
  }
  ProfileOptions plain_cast;
  plain_cast.enabled = true;
  plain_cast.sample_sigma = 0.1;
  plain_cast.cast = cast_path;
  SoundSpeedLadder spiked(plain_cast);
  spiked.add(1000, 0.0, 0.0, 50.0, 1503.0);
  const LadderProfile lp_spiked = spiked.evaluate(1000, 0.0, 0.0, 50.0, 1503.0, true, 100.0, {}, {}, 0.0, 0.05);
  double max_grad_spiked = 0.0;
  for (std::size_t i = 0; i + 1 < lp_spiked.depth.size(); ++i) {
    if (lp_spiked.depth[i + 1] <= 100.0) {
      max_grad_spiked = std::max(max_grad_spiked, std::abs((lp_spiked.speed[i + 1] - lp_spiked.speed[i]) / (lp_spiked.depth[i + 1] - lp_spiked.depth[i])));
    }
  }
  EXPECT_GT(max_grad_spiked, 1.4);   // without cast_anchor_local: +/-1.5 /s artificial kink around 50 m

  ProfileOptions smooth_cast = plain_cast;
  smooth_cast.cast_anchor_local = true;
  smooth_cast.cast_anchor_decay_m = 50.0;
  SoundSpeedLadder smooth(smooth_cast);
  smooth.add(1000, 0.0, 0.0, 50.0, 1503.0);
  const LadderProfile lp_smooth = smooth.evaluate(1000, 0.0, 0.0, 50.0, 1503.0, true, 100.0, {}, {}, 0.0, 0.05);
  std::remove(cast_path.c_str());
  EXPECT_DOUBLE_EQ(interp_vec(lp_smooth.depth, lp_smooth.speed, 50.0), 1503.0);
  double max_grad_near_own = 0.0;
  for (std::size_t i = 0; i + 1 < lp_smooth.depth.size(); ++i) {
    if (lp_smooth.depth[i] >= 44.0 && lp_smooth.depth[i + 1] <= 56.0) {
      max_grad_near_own = std::max(max_grad_near_own,
                                   std::abs((lp_smooth.speed[i + 1] - lp_smooth.speed[i]) / (lp_smooth.depth[i + 1] - lp_smooth.depth[i])));
    }
  }
  EXPECT_LT(max_grad_near_own, 0.015);   // smooth Gaussian shift: zero derivative at 50 m
}

// Provenance (sonar-gjtk): a climatology's spread has a floor, a measured cast grows toward the climatology with distance,
// and the own-ship sound speed checks the profile where the vehicle is. Without `supplied_source` nothing changes.
TEST(Ladder, ProvenanceFloorCastDistanceAndOwnShipCheck) {
  const std::vector<double> d{0.0, 50.0, 200.0, 600.0, 1000.0};
  const std::vector<double> c{1510.0, 1509.0, 1492.0, 1486.0, 1492.0};
  const std::vector<double> cast_sigma{2.0, 2.5, 1.5, 0.8, 0.5}, clim{6.0, 7.0, 7.0, 7.0, 4.0};
  ProfileOptions base;
  base.enabled = true;
  base.supplied_anchor_local = true;
  base.supplied_anchor_decay_m = 75.0;
  base.supplied_sample_sigma = 0.2;
  // A climatology with a cast's sigma is refused (the floor, 3 m/s by default); with its spread it is taken.
  ProfileOptions tight = base;
  tight.supplied_sigma_profile = cast_sigma;
  tight.supplied_source = "climatology";
  EXPECT_THROW(SoundSpeedLadder{tight}, std::invalid_argument);
  ProfileOptions wide = tight;
  wide.supplied_sigma_profile = clim;
  const LadderProfile lc = SoundSpeedLadder(wide).evaluate(0, 0.0, 0.0, 225.0, 1500.0, true, kNaN, d, c, 0.0, 0.05);
  EXPECT_EQ(lc.rung, "supplied");
  EXPECT_TRUE(lc.nonlinear);
  EXPECT_TRUE(lc.sigma_far.empty());
  // The cap: the prior's 0.05 / s plus the profile's own steepest departure from the assumed gradient (0 here).
  double steepest = 0.0;
  for (std::size_t k = 0; k + 1 < lc.depth.size(); ++k) {
    steepest = std::max(steepest, std::abs((lc.speed[k + 1] - lc.speed[k]) / (lc.depth[k + 1] - lc.depth[k])));
  }
  EXPECT_NEAR(lc.gradient_sigma, 0.05 + steepest, 1e-12);
  EXPECT_GT(steepest, 0.09);                                   // the anchored thermocline: steeper than the prior allows
  ProfileOptions bad = wide;
  bad.supplied_source = "forecast";
  EXPECT_THROW(SoundSpeedLadder{bad}, std::invalid_argument);
  bad = wide;
  bad.supplied_sigma_profile.clear();
  EXPECT_THROW(SoundSpeedLadder{bad}, std::invalid_argument);   // a climatology without its spread
  // A measured cast needs the spread it grows toward, and its correlation along a path is the closed form.
  ProfileOptions cast = base;
  cast.supplied_sigma_profile = cast_sigma;
  cast.supplied_source = "measured";
  EXPECT_THROW(SoundSpeedLadder{cast}, std::invalid_argument);
  cast.supplied_climatology_sigma = clim;
  SoundSpeedLadder at_start(cast);
  // The cast is where the vehicle was at the first ping (no position, no time given).
  const LadderProfile first = at_start.evaluate(0, 100.0, 200.0, 225.0, 1491.5, true, kNaN, d, c, 0.0, 0.05);
  const LadderProfile later = at_start.evaluate(1000000000, 100.0, 3200.0, 225.0, 1491.5, true, kNaN, d, c, 0.0, 0.05);
  EXPECT_DOUBLE_EQ(first.cast_distance, 0.0);
  EXPECT_DOUBLE_EQ(later.cast_distance, 3000.0);
  EXPECT_DOUBLE_EQ(later.decorrelation, 10000.0);
  ASSERT_EQ(later.sigma_far.size(), later.sigma.size());
  for (double r : {1.0, 1500.0, 12000.0}) {
    const double a = r / 5000.0, f = 2.0 / a - 2.0 * (1.0 - std::exp(-a)) / (a * a);
    EXPECT_NEAR(cast_correlation(0.0, 5000.0, r), f, 1e-6) << r;
    EXPECT_NEAR(cast_correlation(3000.0, 5000.0, r), std::exp(-0.6) * f, 1e-6) << r;
  }
  EXPECT_DOUBLE_EQ(cast_correlation(1000.0, 0.0, 5000.0), 1.0);
  const std::vector<double> near = sigma_at_range(later.sigma, later.sigma_far, 0.0, 5000.0, 1.0);
  const std::vector<double> far12 = sigma_at_range(later.sigma, later.sigma_far, 0.0, 5000.0, 12000.0);
  const std::vector<double> farther = sigma_at_range(later.sigma, later.sigma_far, 10000.0, 5000.0, 12000.0);
  for (std::size_t i = 0; i < near.size(); ++i) {
    EXPECT_NEAR(near[i], later.sigma[i], 1e-3 * later.sigma_far[i]);     // at the cast: the cast's sigma
    EXPECT_GE(far12[i], near[i]);
    EXPECT_GE(farther[i], far12[i]);
    EXPECT_LE(farther[i], later.sigma_far[i] + 1e-12);
  }
  const double rho = cast_correlation(0.0, 5000.0, 12000.0);
  const std::size_t k600 = static_cast<std::size_t>(std::find(later.depth.begin(), later.depth.end(), 600.0) - later.depth.begin());
  ASSERT_LT(k600, later.depth.size());
  EXPECT_NEAR(far12[k600], std::sqrt(rho * rho * 0.8 * 0.8 + (1.0 - rho * rho) * 7.0 * 7.0), 1e-9);
  // A given position wins over the vehicle's.
  ProfileOptions placed = cast;
  placed.supplied_cast_position = {0.0, 0.0};
  EXPECT_DOUBLE_EQ(SoundSpeedLadder(placed).evaluate(0, 300.0, 400.0, 225.0, 1491.5, true, kNaN, d, c, 0.0, 0.05).cast_distance, 500.0);
  // The own-ship check: 1500 m/s at 225 m against the profile's 1491.6 m/s. Within the climatology's spread: consistent.
  wide.supplied_svs_check = true;
  const LadderProfile ok = SoundSpeedLadder(wide).evaluate(0, 0.0, 0.0, 225.0, 1500.0, true, kNaN, d, c, 0.0, 0.05);
  EXPECT_EQ(ok.check, "consistent");
  EXPECT_NEAR(ok.misfit, 1500.0 - (1492.0 - 6.0 * 25.0 / 400.0), 1e-9);
  EXPECT_NEAR(ok.misfit_sigma, std::hypot(7.0, 0.2), 1e-9);
  // Against the cast's sigma (1.46 m/s there): 5.8 sigma, flagged and widened to the misfit away from the anchor.
  cast.supplied_svs_check = true;
  const LadderProfile widened = SoundSpeedLadder(cast).evaluate(0, 0.0, 0.0, 225.0, 1500.0, true, kNaN, d, c, 0.0, 0.05);
  EXPECT_EQ(widened.check, "widened");
  EXPECT_EQ(widened.rung, "supplied");
  const std::size_t k1000 = widened.depth.size() - 1;
  EXPECT_NEAR(widened.sigma[k1000], std::abs(widened.misfit), 1e-6);   // 0.5 m/s claimed, 8.4 m/s now
  EXPECT_LT(widened.sigma[static_cast<std::size_t>(std::find(widened.depth.begin(), widened.depth.end(), 225.0) - widened.depth.begin())], 0.21);
  // Beyond the fallback threshold the supplied rung is not used: the next rung (local, the prior).
  cast.supplied_svs_fallback_sigmas = 4.0;
  const LadderProfile fell = SoundSpeedLadder(cast).evaluate(0, 0.0, 0.0, 225.0, 1500.0, true, kNaN, d, c, 0.0, 0.05);
  EXPECT_EQ(fell.check, "fallback");
  EXPECT_EQ(fell.rung, "local");
  EXPECT_TRUE(fell.depth.empty());
  // Not measured at the vehicle: said so, nothing checked.
  EXPECT_EQ(SoundSpeedLadder(wide).evaluate(0, 0.0, 0.0, 225.0, 1500.0, false, kNaN, d, c, 0.0, 0.05).check, "unmeasured");
  // Without a provenance or the check: exactly as before (no cap, no full tilt, no growth, no flag).
  ProfileOptions legacy = base;
  legacy.supplied_sigma_profile = cast_sigma;
  const LadderProfile old = SoundSpeedLadder(legacy).evaluate(0, 0.0, 0.0, 225.0, 1500.0, true, kNaN, d, c, 0.0, 0.05);
  EXPECT_TRUE(old.check.empty() && !old.nonlinear && old.sigma_far.empty() && std::isnan(old.gradient_sigma));
  // The full tilt counts where bending is not linear: never less than the linear sensitivity.
  const double lev = std::asin((225.0 - 150.0) / 12000.0);
  const double lin = profile_depth_sigma(225.0, lev, 12000.0, lc.depth, lc.speed, lc.sigma, lc.gradient_sigma, 0.0, true, false);
  const double both = profile_depth_sigma(225.0, lev, 12000.0, lc.depth, lc.speed, lc.sigma, lc.gradient_sigma, 0.0, true, true);
  EXPECT_GE(both, lin);
}
