// The detector at the range resolution (libs/live detector.hpp) and the statistics it is built on
// (libs/detect statistic.hpp), in C++ on maps built here:
//   - the tail of a weighted sum of exponentials against the Erlang and hypoexponential closed forms,
//     its inverse, and the cell-averaging factor as its one-sample special case;
//   - the weights of a mean of correlated samples in the two limits where they are known;
//   - the plan: more rows or a longer integration lower the threshold, a smaller budget raises it;
//   - a point echo is one detection at its place with its sample's ratio, not its cell's mean;
//   - a strong echo's range and bearing sidelobes are not detections; a second echo above them is;
//   - two echoes further apart than the merge distance are two, nearer are one;
//   - a background that falls with range is followed at the ends of the map, where the plain mean
//     of a one-sided window is low.
//   - the statistic on the device (and its kernels on host threads) gives the host reference's flags and detections.
// tests/python/test_detector.py holds the same against simulated pings, both engines and Monte Carlo.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "sonar/core/platform.hpp"

#include "sonar/detect/cfar.hpp"
#include "sonar/detect/statistic.hpp"
#include "sonar/live/derive.hpp"
#include "sonar/live/detector.hpp"

using namespace sonar;        // NOLINT(google-build-using-namespace)
using namespace sonar::live;  // NOLINT(google-build-using-namespace)

namespace {

constexpr double kPi = 3.14159265358979323846;

TEST(Statistic, TailOfOneSampleIsErlangInTheRows) {
  for (double x : {2.0, 9.0, 18.0}) {
    EXPECT_NEAR(detect::weighted_exponential_tail({1.0}, 1, x), std::exp(-x), 1e-15);
    const double y = 3.0 * x;
    EXPECT_NEAR(detect::weighted_exponential_tail({1.0}, 3, x) / (std::exp(-y) * (1.0 + y + 0.5 * y * y)), 1.0, 1e-12);
  }
}

TEST(Statistic, SaddlepointTailAgainstTheHypoexponentialClosedForm) {
  // X = sum w_i E_i with distinct weights: P(X > x) = sum_i exp(-x / w_i) prod_{j != i} w_i / (w_i - w_j).
  const std::vector<double> w{0.5, 0.3, 0.2};
  for (double x : {2.0, 4.0, 6.0, 9.0}) {
    double exact = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
      double c = 1.0;
      for (std::size_t j = 0; j < w.size(); ++j) {
        if (j != i) c *= w[i] / (w[i] - w[j]);
      }
      exact += c * std::exp(-x / w[i]);
    }
    EXPECT_NEAR(detect::weighted_exponential_tail(w, 1, x) / exact, 1.0, 0.05) << x;   // 1e-1 down to 4e-8
  }
  // Equal weights are an Erlang: the saddlepoint formula against the exact one.
  const std::vector<double> equal(6, 1.0 / 6.0);
  for (double x : {2.0, 3.0, 4.5}) {
    EXPECT_NEAR(detect::weighted_exponential_tail(equal, 1, x) / detect::weighted_exponential_tail({1.0}, 6, x), 1.0, 0.03) << x;
  }
}

TEST(Statistic, ThresholdIsTheInverseAndTheCellAveragingFactorIsItsOneSampleCase) {
  const std::vector<double> w{0.4, 0.3, 0.2, 0.1};
  for (double pfa : {1e-3, 1e-6, 1e-9}) {
    for (int rows : {1, 3}) {
      const double t = detect::weighted_exponential_threshold(w, rows, pfa);
      EXPECT_NEAR(detect::weighted_exponential_tail(w, rows, t) / pfa, 1.0, 1e-6);
    }
    EXPECT_NEAR(detect::weighted_exponential_threshold({1.0}, 1, pfa), -std::log(pfa), 1e-9);
    for (int n : {16, 300, 2400}) {
      EXPECT_NEAR(detect::weighted_exponential_threshold({1.0}, 1, pfa) * detect::training_correction(pfa, n),
                  detect::cfar_threshold_factor(pfa, n), 1e-9 * detect::cfar_threshold_factor(pfa, n));
    }
  }
  // More looks, in the mean or in the rows: a lower threshold over the mean.
  EXPECT_LT(detect::weighted_exponential_threshold({1.0}, 3, 1e-6), detect::weighted_exponential_threshold({1.0}, 1, 1e-6));
  EXPECT_LT(detect::weighted_exponential_threshold(std::vector<double>(8, 0.125), 1, 1e-6), detect::weighted_exponential_threshold(w, 1, 1e-6));
}

TEST(Statistic, WeightsOfAMeanInTheLimitsWhereTheyAreKnown) {
  // Uncorrelated samples: n equal weights. Fully correlated: one. A flat band sampled at its resolution: uncorrelated.
  const auto independent = detect::mean_power_weights({1.0, 0.0, 0.0, 0.0}, 4);
  ASSERT_EQ(independent.size(), 4U);
  for (double v : independent) EXPECT_NEAR(v, 0.25, 1e-12);
  const auto same = detect::mean_power_weights({1.0, 1.0, 1.0, 1.0}, 4);
  EXPECT_NEAR(same[0], 1.0, 1e-9);
  EXPECT_NEAR(detect::equivalent_looks(same), 1.0, 1e-9);
  // The correlation is the replica's own autocorrelation (white noise through the matched filter). An untapered sweep
  // of 200 cycles of band has a band flat to a per cent: sampled at its resolution the samples are uncorrelated.
  PingRecord r;
  r.transmit.waveform.type = WaveformType::Lfm;
  r.transmit.waveform.f_start = 4000.0;
  r.transmit.waveform.f_stop = 6000.0;
  r.transmit.waveform.duration = 0.1;
  const auto at_resolution = sample_correlation(r.transmit.waveform, 1500.0, 0.375, 8);
  EXPECT_NEAR(detect::equivalent_looks(detect::mean_power_weights(at_resolution, 8)), 8.0, 0.05);
  // The chain's map: 8 samples a quarter of a metre apart are 2 m, 5.33 resolutions: between 5.33 and 8 looks.
  const double looks = detect::equivalent_looks(detect::mean_power_weights(sample_correlation(r.transmit.waveform, 1500.0, 0.25, 8), 8));
  EXPECT_GT(looks, 5.33);
  EXPECT_LT(looks, 6.5);
  // Past the exact size the variance-equivalent number is used: the same looks within a few per cent.
  const auto corr = sample_correlation(r.transmit.waveform, 1500.0, 0.25, 64);
  EXPECT_NEAR(detect::equivalent_looks(detect::mean_power_weights(corr, 64, 16)) / detect::equivalent_looks(detect::mean_power_weights(corr, 64)), 1.0, 0.02);
  // A taper narrows the band: fewer looks in the same cell (a Tukey taper of 10 %: 5.5 against 5.8).
  Waveform tapered = r.transmit.waveform;
  tapered.window_alpha = 0.1;
  const double fewer = detect::equivalent_looks(detect::mean_power_weights(sample_correlation(tapered, 1500.0, 0.25, 8), 8));
  EXPECT_LT(fewer, looks - 0.15);
  EXPECT_GT(fewer, looks - 0.6);
  // A pulse that does not sweep: the triangle of its own length (the replica is sampled 260 times over the pulse).
  r.transmit.waveform.type = WaveformType::Cw;
  r.transmit.waveform.f_stop = 4000.0;
  const auto tone = sample_correlation(r.transmit.waveform, 1500.0, 7.5, 12);
  EXPECT_NEAR(tone[5], 0.5, 0.005);
  EXPECT_NEAR(tone[10], 0.0, 0.005);
}

// One row of 32 hydrophones at 0.15 m, 4-6 kHz: the long-range array's.
PingRecord row_record() {
  PingRecord r;
  r.samples.resize(32, 16, SampleKind::RealPassband);
  r.samples.sample_rate = 32000.0;
  r.transmit.waveform.type = WaveformType::Lfm;
  r.transmit.waveform.f_start = 4000.0;
  r.transmit.waveform.f_stop = 6000.0;
  r.transmit.waveform.duration = 0.1;
  r.environment.sound_speed = 1500.0;
  for (int e = 0; e < 32; ++e) {
    Element el;
    el.lever_arm = Vec3d{(e - 15.5) * 0.15, 0.0, 0.0};
    el.boresight = Vec3d{0.0, 1.0, 0.0};
    r.geometry.rx.push_back(el);
  }
  r.geometry.tx_pose = r.geometry.rx_pose;
  set_default_channel_tables(r);
  return r;
}

struct Map {
  std::int64_t n_b = 161, n_cells = 700, k = 8;
  std::vector<double> bearings, fine_ranges, cell_ranges;
  std::vector<float> fine, mean;
  DetectorPlan plan;
  std::int64_t guard = 50, train = 150;

  explicit Map(unsigned seed, std::int64_t rows = 1, const DetectorOptions& options = {}, double merge_m = 15.0) {
    for (std::int64_t b = 0; b < n_b; ++b) bearings.push_back((-40.0 + 0.5 * static_cast<double>(b)) * kPi / 180.0);
    for (std::int64_t i = 0; i < n_cells * k; ++i) fine_ranges.push_back(1000.0 + 0.25 * static_cast<double>(i));
    for (std::int64_t j = 0; j < n_cells; ++j) cell_ranges.push_back(1000.0 + 2.0 * static_cast<double>(j) + 0.875);
    std::mt19937 gen(seed);
    std::exponential_distribution<float> noise(1.0F);
    fine.resize(static_cast<std::size_t>(n_b * n_cells * k));
    for (float& v : fine) {
      v = 0.0F;
      for (std::int64_t q = 0; q < rows; ++q) v += noise(gen);          // rows of unit noise added in power
    }
    const PingRecord rec = row_record();
    plan = plan_detector(rec, sonar_facts(rec), options, n_cells, k, 0.25, bearings, rows, guard, train, true, merge_m);
  }
  void add(std::int64_t b, std::int64_t sample, float power) { fine[static_cast<std::size_t>(b * n_cells * k + sample)] += power; }
  std::vector<Detection> detect() {
    mean.assign(static_cast<std::size_t>(n_b * n_cells), 0.0F);
    for (std::int64_t i = 0; i < n_b * n_cells; ++i) {
      double s = 0.0;
      for (std::int64_t q = 0; q < k; ++q) s += static_cast<double>(fine[static_cast<std::size_t>(i * k + q)]);
      mean[static_cast<std::size_t>(i)] = static_cast<float>(s / static_cast<double>(k));
    }
    std::vector<float> background;
    return multiscale_detect(fine.data(), n_cells * k, 0, mean.data(), n_b, n_cells, fine_ranges, cell_ranges, bearings, guard, train, plan, background);
  }
};

TEST(Detector, PlanFollowsTheBudgetTheRowsAndTheLength) {
  const Map one(1), three(1, 3);
  DetectorOptions strict;
  strict.false_alarms_per_ping = 1e-5;
  const Map tight(1, 1, strict);
  ASSERT_EQ(one.plan.scales.size(), 2U);              // the sample and the cell
  EXPECT_EQ(one.plan.scales[0].cells, 0);
  EXPECT_EQ(one.plan.scales[1].cells, 1);
  // One sample of one row: the threshold is -ln(pfa), and the tests times the pfa of the two lengths are the budget.
  EXPECT_NEAR(one.plan.scales[0].factor, -std::log(one.plan.scales[0].pfa), 1e-9);
  EXPECT_NEAR(one.plan.scales[0].tests * one.plan.scales[0].pfa + one.plan.scales[1].tests * one.plan.scales[1].pfa, 1e-3, 1e-9);
  EXPECT_NEAR(10.0 * std::log10(one.plan.scales[0].factor), 12.9, 0.3);       // 13 dB for a sample, 7 dB for the mean of a cell
  EXPECT_NEAR(10.0 * std::log10(one.plan.scales[1].factor), 7.2, 0.3);
  EXPECT_LT(three.plan.scales[0].factor, 0.5 * one.plan.scales[0].factor);    // three rows: 9.4 dB
  EXPECT_GT(tight.plan.scales[0].factor, one.plan.scales[0].factor + 4.0);    // a hundredth of the budget: ln(100) more
  EXPECT_EQ(one.plan.merge_cells, 7);                                         // 15 m in 2 m cells
  // The envelope: 1 in the beam's core and the next cell, the compressed pulse's sidelobes beyond, the window's in bearing.
  EXPECT_EQ(one.plan.range_envelope[1], 1.0);
  EXPECT_NEAR(10.0 * std::log10(one.plan.range_envelope[2]), -24.5, 0.2);     // 1 / (pi 5.33)^2
  EXPECT_EQ(one.plan.bearing_envelope[0], 1.0);
  EXPECT_LT(one.plan.bearing_envelope[static_cast<std::size_t>(0.3 / one.plan.u_step)], 2e-3);
  DetectorOptions longer;
  longer.integrate_cells = {1, 4, 16, 400};                                   // 400 cells: longer than the guard, dropped
  const Map with(1, 1, longer);
  ASSERT_EQ(with.plan.scales.size(), 4U);
  EXPECT_LT(with.plan.scales[3].factor, with.plan.scales[2].factor);
  EXPECT_LT(with.plan.scales[2].factor, with.plan.scales[1].factor);
  // The envelope is that of the hydrophones the record has: a dead board (8 of 32 gone from the middle) leaves sidelobes
  // near -12 dB where the whole row's are below -31 dB, and the plan knows it.
  PingRecord gap = row_record();
  gap.geometry.rx.erase(gap.geometry.rx.begin() + 12, gap.geometry.rx.begin() + 20);
  const std::vector<double> bearings(one.bearings);
  const DetectorPlan holed = plan_detector(gap, sonar_facts(row_record()), {}, one.n_cells, one.k, 0.25, bearings, 1, one.guard, one.train, true, 15.0);
  double whole = 0.0, with_gap = 0.0;
  for (std::size_t i = static_cast<std::size_t>(0.15 / one.plan.u_step); i < static_cast<std::size_t>(0.5 / one.plan.u_step); ++i) {
    whole = std::max(whole, one.plan.bearing_envelope[i]);
    with_gap = std::max(with_gap, holed.bearing_envelope[i]);
  }
  EXPECT_LT(whole, 1e-3);
  EXPECT_GT(with_gap, 2e-2);
}

TEST(Detector, TheMeasuredNoiseModelStretchesTheCellsCorrelationAndCountsTheHullsSamples) {
  // cfar.noise_model map (opt-in, sonar-cl0q): the cell-mean looks measured on a map (map_cell_looks) and a plan made
  // with them. Fewer looks than the replica's: one cell mean holds that many, its threshold rises, the sample test does
  // not move; as many or more: the replica's plan exactly. The hull counts every sample of its window as a draw.
  DetectorOptions hull;
  hull.hull_span_m = 100.0;
  const Map replica(1, 3, hull);
  DetectorOptions fewer = hull;
  fewer.noise_looks = 4.6;
  fewer.hull_sample_draws = true;
  const Map measured(1, 3, fewer);
  EXPECT_NEAR(detect::equivalent_looks(measured.plan.scales[1].weights), 4.6, 5e-3);
  EXPECT_GT(measured.plan.dilation, 1.0);
  EXPECT_GT(measured.plan.scales[1].factor, replica.plan.scales[1].factor);
  EXPECT_EQ(measured.plan.scales[0].factor, replica.plan.scales[0].factor);
  ASSERT_GT(measured.plan.hull.blocks, 0);
  EXPECT_EQ(measured.plan.hull.draws, measured.plan.hull.blocks * measured.plan.hull.block_cells * measured.k);
  EXPECT_LT(replica.plan.hull.draws, measured.plan.hull.draws);
  EXPECT_GT(measured.plan.hull.factor, replica.plan.hull.factor);
  DetectorOptions more = hull;
  more.noise_looks = 50.0;
  const Map same(1, 3, more);
  EXPECT_EQ(same.plan.dilation, 1.0);
  EXPECT_EQ(same.plan.scales[1].factor, replica.plan.scales[1].factor);
  // Opt-in per-scale budgets (sonar-5scv): unset leaves the plan bit-for-bit identical; set, each scale's tests x pfa
  // equals its own budget and disabling hull_span_m leaves the sample and cell scales untouched.
  DetectorOptions sep = fewer;
  sep.false_alarms_per_ping = 2.0e-4 / 3.0;
  sep.cell_false_alarms_per_ping = 5.0e-6;
  sep.hull_false_alarms_per_ping = 2.0e-6;
  const Map sep_map(1, 3, sep);
  DetectorOptions d349 = fewer;
  d349.false_alarms_per_ping = 2.0e-4;
  const Map d349_map(1, 3, d349);
  EXPECT_DOUBLE_EQ(sep_map.plan.scales[0].factor, d349_map.plan.scales[0].factor);
  EXPECT_NEAR(sep_map.plan.scales[0].tests * sep_map.plan.scales[0].pfa, sep.false_alarms_per_ping, 1e-12);
  EXPECT_NEAR(sep_map.plan.scales[1].tests * sep_map.plan.scales[1].pfa, 5.0e-6, 1e-12);
  EXPECT_NEAR(sep_map.plan.hull.tests * sep_map.plan.hull.pfa, 2.0e-6, 1e-12);
  EXPECT_GT(sep_map.plan.scales[1].factor, d349_map.plan.scales[1].factor);
  EXPECT_GT(sep_map.plan.hull.factor, d349_map.plan.hull.factor);
  DetectorOptions sep_nohull = sep;
  sep_nohull.hull_span_m = 0.0;
  const Map sep_nh_map(1, 3, sep_nohull);
  EXPECT_DOUBLE_EQ(sep_nh_map.plan.scales[0].factor, sep_map.plan.scales[0].factor);
  EXPECT_DOUBLE_EQ(sep_nh_map.plan.scales[1].factor, sep_map.plan.scales[1].factor);
  DetectorOptions sep_multi = sep;
  sep_multi.integrate_cells = {1, 4};
  const Map sep_m_map(1, 3, sep_multi);
  ASSERT_EQ(sep_m_map.plan.scales.size(), 3U);
  EXPECT_NEAR(sep_m_map.plan.scales[1].tests * sep_m_map.plan.scales[1].pfa +
                  sep_m_map.plan.scales[2].tests * sep_m_map.plan.scales[2].pfa,
              5.0e-6, 1e-12);
  DetectorOptions bad_cell = sep;
  bad_cell.cell_false_alarms_per_ping = 0.0;
  EXPECT_THROW((void)Map(1, 3, bad_cell), std::invalid_argument);
  DetectorOptions bad_hull = sep;
  bad_hull.hull_false_alarms_per_ping = -1e-6;
  EXPECT_THROW((void)Map(1, 3, bad_hull), std::invalid_argument);
  // The measurement: independent Gamma(a) cells read a per row (3 rows); an echo and its neighbours' raised background
  // are left out; a map too short for a whole window reads NaN.
  std::mt19937 gen(3);
  const double a = 13.5;
  std::gamma_distribution<double> cell(a, 1.0 / a);
  std::vector<float> m(40 * 900);
  for (float& v : m) v = static_cast<float>(cell(gen));
  m[5 * 900 + 400] = 1e5F;
  EXPECT_NEAR(3.0 * map_cell_looks(m.data(), 40, 900, 50, 150, 3), a, 0.03 * a);
  EXPECT_TRUE(std::isnan(map_cell_looks(m.data(), 40, 300, 50, 150, 3)));
  EXPECT_DOUBLE_EQ(rounded_looks(4.567), 4.57);
}

TEST(Detector, TheSingleSampleTestIsTheFirstScaleWhateverTheLengthsAndAnotherPlanIsRefused) {
  // sonar-d99: the flag test, the arrivals and the leading edge read scale 0 as the single sample. integrate_cells
  // without 1 leaves out the cell mean, never the sample.
  DetectorOptions o;
  o.integrate_cells = {2, 4};
  o.range_estimate = RangeEstimate::First;
  Map m(3, 1, o);
  ASSERT_EQ(m.plan.scales.size(), 3U);
  EXPECT_EQ(m.plan.scales[0].cells, 0);
  EXPECT_EQ(m.plan.scales[1].cells, 2);
  EXPECT_EQ(m.plan.scales[2].cells, 4);
  EXPECT_EQ(m.plan.sample_factor(), m.plan.scales[0].factor);
  // A weak first arrival 4 cells before a stronger one: the leading edge is the first, its arrivals above the sample's threshold.
  m.add(60, 300 * 8 + 3, 40.0F);
  m.add(60, 304 * 8 + 3, 160.0F);
  const auto hits = m.detect();
  ASSERT_EQ(hits.size(), 1U);
  EXPECT_NEAR(hits[0].range, 1000.0 + 0.25 * (300 * 8 + 3), 1e-9);
  ASSERT_EQ(hits[0].arrivals.size(), 2U);
  for (const Arrival& a : hits[0].arrivals) EXPECT_GT(a.snr_db, 10.0 * std::log10(m.plan.scales[0].factor));
  // A plan whose first scale is a mean (built by hand) is refused, not read as the sample's.
  Map bad(3, 1, o);
  bad.plan.scales.erase(bad.plan.scales.begin());
  EXPECT_THROW(bad.detect(), std::invalid_argument);
  EXPECT_THROW(check_plan(bad.plan), std::invalid_argument);
  EXPECT_THROW((void)bad.plan.sample_factor(), std::invalid_argument);
  Map twice(3, 1, o);
  twice.plan.scales[1].cells = 0;
  EXPECT_THROW(twice.detect(), std::invalid_argument);
  EXPECT_NO_THROW(check_plan(m.plan));
}

TEST(Detector, NoiseAloneGivesNothingAndAPointEchoIsOneDetectionAtItsSampleRatio) {
  Map m(7);
  EXPECT_TRUE(m.detect().empty());
  // 16 dB in one sample: its 2 m cell's mean is up by 16 dB - 9 dB = 7 dB only; the detector until now needed 10.7 dB there.
  m.add(60, 300 * 8 + 3, 40.0F);
  const auto hits = m.detect();
  ASSERT_EQ(hits.size(), 1U);
  EXPECT_NEAR(hits[0].snr_db, 16.0, 0.6);
  EXPECT_NEAR(hits[0].range, 1000.0 + 0.25 * (300 * 8 + 3), 1.0);
  EXPECT_NEAR(hits[0].bearing, m.bearings[60], 1e-9);
  EXPECT_EQ(hits[0].extent, 2.0);
  // An echo spread evenly over a cell at 8 dB a sample: no sample reaches 13 dB, the cell's mean passes its own 7 dB.
  Map spread(8);
  for (int q = 0; q < 8; ++q) spread.fine[static_cast<std::size_t>(40 * spread.n_cells * 8 + 200 * 8 + q)] = 7.3F;
  const auto found = spread.detect();
  ASSERT_EQ(found.size(), 1U);
  EXPECT_LT(found[0].snr_db, 10.0 * std::log10(spread.plan.scales[0].factor));
}

TEST(Detector, SidelobesOfAStrongEchoAreNotDetectionsAndASecondEchoAboveThemIs) {
  Map m(11);
  const std::int64_t b0 = 80, s0 = 350 * 8 + 4;
  const double p0 = 1e6;                                             // 60 dB
  // The echo with its range sidelobes (sinc^2 of the compressed pulse) and its beam (Hann: cos^4-like core, -32 dB sidelobes).
  for (std::int64_t b = 0; b < m.n_b; ++b) {
    const double du = std::abs(std::sin(m.bearings[static_cast<std::size_t>(b)]) - std::sin(m.bearings[static_cast<std::size_t>(b0)]));
    const double x = du / 0.0625;                                    // in beamwidths (wavelength / aperture)
    const double beam = x < 2.0 ? std::pow(std::cos(0.25 * kPi * x), 4.0) : 6e-4 / (x * x);
    for (std::int64_t s = s0 - 320; s <= s0 + 320; ++s) {       // 80 m either side: inside the guard
      const double r = 0.25 * static_cast<double>(s - s0) / 0.375;
      const double pulse = std::abs(r) < 1e-9 ? 1.0 : std::pow(std::sin(kPi * r) / (kPi * r), 2.0);
      m.add(b, s, static_cast<float>(p0 * beam * pulse));
    }
  }
  auto hits = m.detect();
  ASSERT_EQ(hits.size(), 1U);
  EXPECT_NEAR(hits[0].snr_db, 60.0, 0.5);
  EXPECT_NEAR(hits[0].range, m.fine_ranges[static_cast<std::size_t>(s0)], 0.5);
  EXPECT_LE(hits[0].extent, 6.0);                                    // the cell and its neighbours, not the sidelobes
  // Its bearing: the whole half-power beam is kept, both sides (no cell of it is put down to another's sidelobes), and
  // the weights fall to nothing at its ends: within a twentieth of a degree on a half-degree grid.
  EXPECT_NEAR(hits[0].bearing, m.bearings[static_cast<std::size_t>(b0)], 0.05 * kPi / 180.0);
  EXPECT_GE(hits[0].cells, 9);
  // A second echo 60 m further and 20 degrees off, 35 dB down (25 dB): well above the first one's sidelobes there. Found.
  m.add(b0 + 40, s0 + 240, static_cast<float>(p0 * 10.0 / 3.16e4));
  hits = m.detect();
  ASSERT_EQ(hits.size(), 2U);
  // A third 20 m behind the first on its own bearing at 23 dB: within the margin of the first one's range sidelobes
  // there (-43.6 dB + 10 dB under 60 dB is 26.4 dB): not told apart from them, not reported.
  m.add(b0, s0 + 80, 200.0F);
  EXPECT_EQ(m.detect().size(), 2U);
}

TEST(Detector, TwoEchoesBeyondTheMergeDistanceAreTwoAndNearerAreOne) {
  // In range: merge_cells + 1 = 8 cells (16 m) or less apart are one detection.
  for (const auto& [cells_apart, want] : std::vector<std::pair<std::int64_t, std::size_t>>{{2, 1}, {8, 1}, {10, 2}, {40, 2}}) {
    Map m(21);
    m.add(70, 300 * 8, 300.0F);
    m.add(70, (300 + cells_apart) * 8, 300.0F);
    const auto hits = m.detect();
    ASSERT_EQ(hits.size(), want) << cells_apart;
    if (want == 1) EXPECT_EQ(hits[0].extent, 2.0 * static_cast<double>(cells_apart + 1));
  }
  // In bearing at one range: within half the half-power beamwidth (2.6 degrees here) they are one detection; on the
  // skirt of the other's beam (3.5 degrees: within the margin of its own response there) the weaker is put down to it;
  // beyond one and a half half-power beamwidths (7.9 degrees) they are two.
  for (const auto& [steps, want] : std::vector<std::pair<std::int64_t, std::size_t>>{{3, 1}, {5, 1}, {7, 1}, {18, 2}, {40, 2}}) {
    Map m(22);
    m.add(80, 300 * 8, 300.0F);
    m.add(80 + steps, 300 * 8, 300.0F);
    EXPECT_EQ(m.detect().size(), want) << steps;
  }
  // No merging asked for: touching cells only.
  Map plain(21, 1, {}, 0.0);
  plain.add(70, 300 * 8, 300.0F);
  plain.add(70, 302 * 8, 300.0F);
  EXPECT_EQ(plain.detect().size(), 2U);
}

// cfar range_edge_correction pulse (opt-in, sonar-8h09): the leading edge referenced to the compressed pulse.
TEST(Detector, ThePulseReferencedEdgeReadsAPointEchoAtItsPeakAndKeepsANearerArrival) {
  const PingRecord rec = row_record();
  // The envelope: peak 1, non-increasing, the replica's own compressed pulse; only with the option, only with `first`.
  DetectorOptions o;
  o.range_estimate = RangeEstimate::First;
  o.range_edge = RangeEdge::Pulse;
  Map m(31, 1, o);
  ASSERT_FALSE(m.plan.edge_envelope.empty());
  EXPECT_DOUBLE_EQ(m.plan.edge_envelope[0], 1.0);
  for (std::size_t j = 1; j < m.plan.edge_envelope.size(); ++j) EXPECT_LE(m.plan.edge_envelope[j], m.plan.edge_envelope[j - 1]);
  EXPECT_NEAR(m.plan.edge_step_m, 0.0625, 1e-12);
  EXPECT_NE(m.plan.json().find("\"range_edge_correction\": \"pulse\""), std::string::npos);
  DetectorOptions plain_first;
  plain_first.range_estimate = RangeEstimate::First;
  Map off(31, 1, plain_first);
  EXPECT_TRUE(off.plan.edge_envelope.empty());
  EXPECT_EQ(off.plan.json().find("range_edge"), std::string::npos);
  DetectorOptions centroid;
  centroid.range_edge = RangeEdge::Pulse;
  EXPECT_THROW(Map(31, 1, centroid), std::invalid_argument);
  EXPECT_THROW(parse_range_edge("on"), std::invalid_argument);
  // A point echo 40 dB over the noise at a sample, its compressed pulse laid along range: off reads its skirt, more
  // than half a metre early; pulse within 3 cm.
  const std::int64_t s0 = 300 * 8 + 5;
  const double truth = m.fine_ranges[static_cast<std::size_t>(s0)];
  const std::vector<double> p = pulse_power(rec.transmit.waveform, 1500.0, 0.25, 64, true);
  for (Map* map : {&m, &off}) {
    for (std::int64_t j = -63; j <= 63; ++j) map->add(70, s0 + j, static_cast<float>(1e4 * p[static_cast<std::size_t>(std::abs(j))]));
  }
  const auto edged = m.detect(), plain = off.detect();
  ASSERT_EQ(edged.size(), 1U);
  ASSERT_EQ(plain.size(), 1U);
  EXPECT_LT(plain[0].range, truth - 0.5);
  EXPECT_NEAR(edged[0].range, truth, 0.03);
  EXPECT_EQ(edged[0].centroid_range, plain[0].centroid_range);       // only the range moves
  // A weaker arrival 1.5 m in front (13 dB under the strong one, 2.7 dB above its pulse's skirt there with the noise
  // and scalloping allowance): pulse reads it.
  Map two(32, 1, o);
  for (std::int64_t j = -63; j <= 63; ++j) {
    two.add(70, s0 + j, static_cast<float>(1e4 * p[static_cast<std::size_t>(std::abs(j))]));
    two.add(70, s0 - 6 + j, static_cast<float>(500.0 * p[static_cast<std::size_t>(std::abs(j))]));
  }
  const auto both = two.detect();
  ASSERT_EQ(both.size(), 1U);
  EXPECT_NEAR(both[0].range, truth - 1.5, 0.03);
  // An arrival that is no local peak: an echo that rises steadily for 3 m (x1.5 a sample, 20 dB at its start) into one
  // 41 dB peak, steeper on its near side than the pulse's skirt. Its samples stand above what the peak's pulse explains:
  // the range is their first, the leading edge, where the plain edge puts it too.
  Map shoulder(33, 1, o), shoulder_off(33, 1, plain_first);
  for (Map* map : {&shoulder, &shoulder_off}) {
    for (std::int64_t j = 0; j <= 12; ++j) {
      map->add(70, s0 - 12 + j, static_cast<float>(100.0 * std::pow(1.5, static_cast<double>(j))));
      if (j < 12) map->add(70, s0 + 12 - j, static_cast<float>(100.0 * std::pow(1.5, static_cast<double>(j))));
    }
  }
  const auto rise = shoulder.detect(), rise_off = shoulder_off.detect();
  ASSERT_EQ(rise.size(), 1U);
  ASSERT_EQ(rise_off.size(), 1U);
  EXPECT_NEAR(rise[0].range, truth - 3.0, 1e-9);
  EXPECT_EQ(rise[0].range, rise_off[0].range);
}

TEST(Detector, BackgroundFollowsASlopeAtTheEndsOfTheMap) {
  // Power falling 3 dB per 300 cells: the plain mean of a one-sided window is low by the slope times the centroid's
  // offset (125 cells at the very end: 1.25 dB); the detector's background is within 0.15 dB everywhere.
  const std::int64_t n_b = 4, n_cells = 1200, guard = 50, train = 150;
  std::vector<float> power(static_cast<std::size_t>(n_b * n_cells));
  const double slope = std::log(2.0) / 300.0;
  std::mt19937 gen(3);
  std::gamma_distribution<double> looks(40.0, 1.0 / 40.0);            // a cell mean of 40 looks
  for (std::int64_t b = 0; b < n_b; ++b) {
    for (std::int64_t j = 0; j < n_cells; ++j) power[static_cast<std::size_t>(b * n_cells + j)] = static_cast<float>(std::exp(-slope * static_cast<double>(j)) * looks(gen));
  }
  std::vector<double> level, worth;
  detector_background(power.data(), n_b, n_cells, guard, train, level, worth);
  double worst = 0.0, plain_first = 0.0;
  for (std::int64_t b = 0; b < n_b; ++b) {
    for (std::int64_t j = 0; j < n_cells; ++j) {
      worst = std::max(worst, std::abs(10.0 * std::log10(level[static_cast<std::size_t>(b * n_cells + j)] / std::exp(-slope * static_cast<double>(j)))));
    }
    double s = 0.0;
    for (std::int64_t j = guard + 1; j <= guard + train; ++j) s += static_cast<double>(power[static_cast<std::size_t>(b * n_cells + j)]);
    plain_first += 10.0 * std::log10(s / static_cast<double>(train)) / static_cast<double>(n_b);
  }
  EXPECT_LT(worst, 0.35);
  EXPECT_NEAR(plain_first, -1.25, 0.15);
  // In the middle the window is balanced and worth all its cells; at the end it is worth a fifth of one side.
  EXPECT_NEAR(worth[600], 300.0, 1e-9);
  EXPECT_NEAR(worth[0], 150.0 / (1.0 + kPi * 0.7 + 2.0 * 0.8367), 3.0);
  // A map too short for a slope: the plain mean.
  detector_background(power.data(), n_b, 200, guard, train, level, worth);
  double s = 0.0;
  for (std::int64_t j = guard + 1; j <= guard + train && j < 200; ++j) s += static_cast<double>(power[static_cast<std::size_t>(j)]);
  EXPECT_NEAR(level[0], s / 149.0, 1e-9);
}

// --- the statistic on the device (multiscale_cells with Backend::Cuda) against the host reference ---------------------
//
// The maps of the tests above (noise; a point echo; a 60 dB echo with its sidelobes and two weaker ones; two echoes
// inside the merge distance; the longer integration lengths; a background that falls with range; one so steep at both
// ends that the slope correction is clamped (exp(+-2.3)); a map whose cells
// start part-way along its rows, as after blanking). Agreement asked for: the same flags and strongest samples, the
// background within 1e-12 of the host's (exp and log of two maths libraries), and the same detections.

struct StatisticCase {
  std::string name;
  Map map;
  std::int64_t offset_cells = 0;     // cells of each row before the map starts (fine_offset = offset_cells * k)
};

std::vector<StatisticCase> statistic_cases() {
  std::vector<StatisticCase> out;
  out.push_back({"noise", Map(7)});
  out.push_back({"point echo", Map(7)});
  out.back().map.add(60, 300 * 8 + 3, 40.0F);
  out.push_back({"strong echo, sidelobes and two weaker", Map(11)});
  {
    Map& m = out.back().map;
    const std::int64_t b0 = 80, s0 = 350 * 8 + 4;
    for (std::int64_t b = 0; b < m.n_b; ++b) {
      const double du = std::abs(std::sin(m.bearings[static_cast<std::size_t>(b)]) - std::sin(m.bearings[static_cast<std::size_t>(b0)]));
      const double x = du / 0.0625;
      const double beam = x < 2.0 ? std::pow(std::cos(0.25 * kPi * x), 4.0) : 6e-4 / (x * x);
      for (std::int64_t s = s0 - 320; s <= s0 + 320; ++s) {
        const double r = 0.25 * static_cast<double>(s - s0) / 0.375;
        const double pulse = std::abs(r) < 1e-9 ? 1.0 : std::pow(std::sin(kPi * r) / (kPi * r), 2.0);
        m.add(b, s, static_cast<float>(1e6 * beam * pulse));
      }
    }
    m.add(b0 + 40, s0 + 240, static_cast<float>(1e7 / 3.16e4));
    m.add(b0, s0 + 80, 200.0F);
  }
  out.push_back({"two echoes inside the merge distance", Map(21)});
  out.back().map.add(70, 300 * 8, 300.0F);
  out.back().map.add(70, 308 * 8, 300.0F);
  DetectorOptions longer;
  longer.integrate_cells = {1, 4, 16};
  out.push_back({"integration over 4 and 16 cells", Map(5, 1, longer)});
  for (std::int64_t s = 0; s < 40 * 8; ++s) out.back().map.add(90, 400 * 8 + s, 1.2F);        // 80 m at 3.4 dB a sample
  out.push_back({"three rows, a background falling with range", Map(9, 3)});
  {
    Map& m = out.back().map;
    for (std::int64_t b = 0; b < m.n_b; ++b) {
      for (std::int64_t i = 0; i < m.n_cells * m.k; ++i) m.fine[static_cast<std::size_t>(b * m.n_cells * m.k + i)] *= static_cast<float>(std::exp(-0.003 * static_cast<double>(i / m.k)));
    }
    m.add(30, 20 * 8 + 2, 400.0F);                                    // near the near end, where the window is one-sided
    m.add(120, 690 * 8 + 5, 30.0F);
  }
  // Steep at both ends (-0.05 a cell in ln(power), 33 dB over one training length of 150 cells; flat between cells 300 and 400): the
  // slope times the training centroid's offset passes 2.3 at both ends, so both bounds of the clamp (exp(+-2.3)) are taken.
  out.push_back({"steep at both ends: the slope correction clamped", Map(17)});
  {
    Map& m = out.back().map;
    for (std::int64_t b = 0; b < m.n_b; ++b) {
      for (std::int64_t i = 0; i < m.n_cells * m.k; ++i) {
        const double j = static_cast<double>(i / m.k);
        m.fine[static_cast<std::size_t>(b * m.n_cells * m.k + i)] *= static_cast<float>(std::exp(-0.05 * (std::min(j, 300.0) + std::max(j - 400.0, 0.0))));
      }
    }
    m.add(100, 350 * 8 + 4, 300.0F);
  }
  out.push_back({"cells starting part-way along the rows", Map(13), 25});
  out.back().map.add(40, 500 * 8 + 1, 60.0F);
  DetectorOptions so_opts;
  so_opts.background = CfarBackground::SmallestOf;
  so_opts.hull_span_m = 40.0;
  so_opts.tail_span_m = 50.0;
  so_opts.tail_decay_db = 6.0;
  out.push_back({"smallest_of background with hull scale and causal tail merge", Map(29, 2, so_opts)});
  out.back().map.add(55, 320 * 8 + 3, 250.0F);
  out.back().map.add(55, 338 * 8 + 2, 35.0F);
  return out;
}

struct CaseInputs {
  std::vector<float> mean;
  std::int64_t n_cells = 0, stride = 0, offset = 0;
};

// The cell means of a case, after its first `offset_cells` cells are dropped (the map plan is that of the whole map).
CaseInputs inputs(const StatisticCase& c) {
  const Map& m = c.map;
  CaseInputs in;
  in.n_cells = m.n_cells - c.offset_cells;
  in.stride = m.n_cells * m.k;
  in.offset = c.offset_cells * m.k;
  in.mean.assign(static_cast<std::size_t>(m.n_b * in.n_cells), 0.0F);
  for (std::int64_t b = 0; b < m.n_b; ++b) {
    for (std::int64_t j = 0; j < in.n_cells; ++j) {
      double s = 0.0;
      for (std::int64_t q = 0; q < m.k; ++q) s += static_cast<double>(m.fine[static_cast<std::size_t>(b * in.stride + in.offset + j * m.k + q)]);
      in.mean[static_cast<std::size_t>(b * in.n_cells + j)] = static_cast<float>(s / static_cast<double>(m.k));
    }
  }
  return in;
}

// How far `other` is from the reference `ref`; fails on any flag or strongest sample that differs.
double compare_cells(const DetectorCells& ref, const DetectorCells& other, const std::string& name) {
  EXPECT_EQ(ref.flag.size(), other.flag.size()) << name;
  EXPECT_EQ(ref.level.size(), other.level.size()) << name;
  std::int64_t flags = 0, flagged = 0, peaks = 0;
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.flag.size() && i < other.flag.size(); ++i) {
    flags += ref.flag[i] != other.flag[i] ? 1 : 0;
    flagged += ref.flag[i];
    peaks += ref.peak[i] != other.peak[i] ? 1 : 0;
    worst = std::max(worst, std::abs(other.level[i] - ref.level[i]) / std::max(std::abs(ref.level[i]), 1e-300));
  }
  EXPECT_EQ(flags, 0) << name << ": flags that differ, of " << flagged << " flagged";
  EXPECT_EQ(peaks, 0) << name;
  return worst;
}

std::vector<Detection> group(const StatisticCase& c, const CaseInputs& in, DetectorCells cells) {
  const Map& m = c.map;
  std::vector<double> cell_ranges(m.cell_ranges.begin() + c.offset_cells, m.cell_ranges.end());
  std::vector<float> background;
  return multiscale_group(m.fine.data(), in.stride, in.offset, m.n_b, in.n_cells, m.fine_ranges, cell_ranges, m.bearings, m.plan, cells, background);
}

void compare_detections(const std::vector<Detection>& a, const std::vector<Detection>& b, const std::string& name) {
  ASSERT_EQ(a.size(), b.size()) << name;
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].range, b[i].range) << name;
    EXPECT_EQ(a[i].bearing, b[i].bearing) << name;
    EXPECT_EQ(a[i].cells, b[i].cells) << name;
    EXPECT_EQ(a[i].extent, b[i].extent) << name;
    EXPECT_NEAR(a[i].snr_db, b[i].snr_db, 1e-5) << name;            // over the float background
    EXPECT_EQ(a[i].arrivals.size(), b[i].arrivals.size()) << name;
  }
}

TEST(DetectorKernels, OnHostThreadsTheyGiveTheReferenceExactly) {
  // What the CPU build can check of the device path: its kernel bodies, run by parallel_for_host, against the loops.
  std::size_t with_detections = 0;
  for (StatisticCase& c : statistic_cases()) {
    const CaseInputs in = inputs(c);
    const Map& m = c.map;
    DetectorCells ref, kernels;
    multiscale_cells(Backend::Host, m.fine.data(), in.stride, in.offset, in.mean.data(), m.n_b, in.n_cells, m.guard, m.train, m.plan, ref);
    multiscale_cells_kernels_on_host(m.fine.data(), in.stride, in.offset, in.mean.data(), m.n_b, in.n_cells, m.guard, m.train, m.plan, kernels);
    EXPECT_EQ(compare_cells(ref, kernels, c.name), 0.0) << c.name;          // the same compiler and maths library: bit for bit
    const auto a = group(c, in, ref), b = group(c, in, kernels);
    compare_detections(a, b, c.name);
    with_detections += a.empty() ? 0U : 1U;
    // multiscale_detect on the host is the reference statistic followed by the grouping.
    std::vector<double> cell_ranges(m.cell_ranges.begin() + c.offset_cells, m.cell_ranges.end());
    std::vector<float> background;
    compare_detections(a, multiscale_detect(m.fine.data(), in.stride, in.offset, in.mean.data(), m.n_b, in.n_cells, m.fine_ranges, cell_ranges,
                                            m.bearings, m.guard, m.train, m.plan, background), c.name);
  }
  EXPECT_GE(with_detections, 8U);                                       // all but the noise-only map detect something
}

TEST(DetectorDevice, GivesTheHostsFlagsAndDetections) {
  if (!cuda_available()) GTEST_SKIP() << "needs a CUDA build and a device (this build: CUDA " << (cuda_compiled() ? "compiled, no device" : "not compiled") << ")";
  double worst = 0.0;
  for (StatisticCase& c : statistic_cases()) {
    const CaseInputs in = inputs(c);
    const Map& m = c.map;
    DetectorCells ref, device;
    multiscale_cells(Backend::Host, m.fine.data(), in.stride, in.offset, in.mean.data(), m.n_b, in.n_cells, m.guard, m.train, m.plan, ref);
    multiscale_cells(Backend::Cuda, m.fine.data(), in.stride, in.offset, in.mean.data(), m.n_b, in.n_cells, m.guard, m.train, m.plan, device);
    const double d = compare_cells(ref, device, c.name);
    EXPECT_LT(d, 1e-12) << c.name;
    worst = std::max(worst, d);
    compare_detections(group(c, in, ref), group(c, in, device), c.name);
  }
  std::printf("[ DEVICE   ] the background's largest relative difference from the host's over every case: %.3g\n", worst);
}

TEST(Detector, SmallestOfBackgroundIsUnbiasedAndImmuneToFarWindowClutter) {
  // Exact closed form at integer a = 1: E[min(Exp(1), Exp(1))] = 1/2.
  EXPECT_NEAR(smallest_of_mean_factor(1.0), 0.5, 1e-15);
  EXPECT_NEAR(smallest_of_mean_factor(2.0), 0.625, 1e-15);
  // Monte Carlo check: unit-mean Gamma(a) cells give an unbiased smallest-of estimate near 1.0, and worth == train.
  std::mt19937 gen(42);
  const double looks = 6.0;
  std::gamma_distribution<double> cell(looks, 1.0 / looks);
  const std::int64_t n_b = 40, n_cells = 400, guard = 20, train = 50;
  std::vector<float> m(static_cast<std::size_t>(n_b * n_cells));
  for (float& v : m) v = static_cast<float>(cell(gen));
  std::vector<double> bg_so, worth_so;
  detector_background(m.data(), n_b, n_cells, guard, train, bg_so, worth_so, CfarBackground::SmallestOf, looks);
  EXPECT_EQ(worth_so[200], static_cast<double>(train));
  double sum = 0.0;
  for (std::int64_t b = 0; b < n_b; ++b) sum += bg_so[static_cast<std::size_t>(b * n_cells + 200)];
  EXPECT_NEAR(sum / static_cast<double>(n_b), 1.0, 0.03);

  // Far-window self-clutter masks the target at cell 300 (1600.75 m) under Mean CFAR, whereas SmallestOf CFAR sees the
  // clean near window and recovers the target's unmasked SNR (> 20 dB).
  Map mean_map(31, 2);
  DetectorOptions so_opt;
  so_opt.background = CfarBackground::SmallestOf;
  Map so_map(31, 2, so_opt);
  for (Map* mp : {&mean_map, &so_map}) {
    mp->add(80, 300 * 8 + 3, 250.0F);
    for (std::int64_t c = 351; c <= 450; ++c) {
      for (std::int64_t q = 0; q < 8; ++q) mp->add(80, c * 8 + q, 80.0F);   // +19 dB multipath tail filling the far window
    }
  }
  const auto has_target = [](const std::vector<Detection>& dets, double* snr_out = nullptr) {
    for (const Detection& d : dets) {
      if (std::abs(d.range - 1600.75) < 5.0) {
        if (snr_out != nullptr) *snr_out = d.snr_db;
        return true;
      }
    }
    return false;
  };
  double snr_so = 0.0;
  EXPECT_FALSE(has_target(mean_map.detect()));
  ASSERT_TRUE(has_target(so_map.detect(), &snr_so));
  EXPECT_GT(snr_so, 20.0);
}

TEST(Detector, CausalTailMergeAbsorbsWeakerTailWithoutMergingIndependentTarget) {
  DetectorOptions base;
  base.range_estimate = RangeEstimate::First;
  DetectorOptions merged = base;
  merged.tail_span_m = 60.0;
  merged.tail_decay_db = 6.0;

  // 1. Primary + weaker tail 40 m behind (20 cells > merge_cells + 1 = 8): 2 detections by default, 1 with tail_span_m.
  Map plain_tail(37, 1, base), merged_tail(37, 1, merged);
  for (Map* mp : {&plain_tail, &merged_tail}) {
    mp->add(80, 300 * 8 + 2, 500.0F);
    mp->add(80, 320 * 8 + 4, 40.0F);     // 40 m behind, ~11 dB weaker (> 6 dB decay)
  }
  const auto d_plain = plain_tail.detect();
  const auto d_merged = merged_tail.detect();
  ASSERT_EQ(d_plain.size(), 2U);
  ASSERT_EQ(d_merged.size(), 1U);
  EXPECT_EQ(d_merged[0].range, d_plain[0].range);           // leading-edge range untouched
  EXPECT_GE(d_merged[0].arrivals.size(), 2U);               // tail peak preserved inside arrivals

  // 2. Two independent targets of comparable SNR 40 m apart: kept separate even with tail_span_m = 60 m.
  Map two_targets(41, 1, merged);
  two_targets.add(80, 300 * 8 + 2, 500.0F);
  two_targets.add(80, 320 * 8 + 4, 300.0F);                 // ~2.2 dB weaker (< 6 dB decay): independent target!
  const auto d_two = two_targets.detect();
  ASSERT_EQ(d_two.size(), 2U);
  EXPECT_NEAR(d_two[1].range - d_two[0].range, 40.5, 1.0);
}

}  // namespace
