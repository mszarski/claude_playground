// The chain's detector at the range resolution: `cell_statistic: multiscale`.
//
// The map is computed finer than the range resolution and was always averaged into range cells
// (2 m for the long-range arrays) before detection. An echo one resolution long then reads
// 10 log10(samples per cell x 0.75) below its peak (7.7 dB at 4-6 kHz), and the cell-averaging
// threshold for ONE exponential sample was applied to a mean of several, so the false-alarm
// probability asked for was never the one obtained (docs/DEPLOYMENT.md, "What snr_db is").
//
// Here every range cell is tested at several integration lengths, each against the threshold of its
// own statistic (detect/statistic.hpp):
//
//     its strongest SAMPLE           (a point echo: nothing is averaged away)
//     its MEAN                       (an echo that fills the cell)
//     and, when asked for (`cfar.integrate_cells`), the mean of several cells (an echo tens of metres long)
//
// over the same background as before (the mean of the cells `cfar.train_m` either side beyond
// `cfar.guard_m`), corrected where that window is one-sided (below). The false-alarm budget is stated
// per PING (`cfar.false_alarms_per_ping`) and shared between the lengths and the map's independent
// cells, so the thresholds follow from the map's size instead of a typed per-cell probability.
//
// A cell that passes any test is flagged. Flagged cells that a stronger cell's own sidelobes explain
// (the compressed pulse's along range, the aperture window's along bearing, with a margin) are
// dropped: a strong echo is one detection, not a mainlobe and a fringe of sidelobe fragments. Flagged
// cells are then grouped: two belong together when they are no further apart in range than the
// tracker can tell apart (`cfar.merge_m`, default its range sigma) and no further apart in bearing
// than half the beam's half-power width (touching cells always do), so a target's highlights, the
// arrivals of one multipath group and the two halves of a weak echo's beam are ONE detection, and
// two targets further apart than that in either are two. It reports its strongest sample over the
// background (`snr_db`), its energy-weighted range, its bearing (the bearings of the group weighted
// by their energy above half the strongest one's) and its extent in range.
//
// The background at the ends of the map. Near either end the training window has cells on one side
// only, and reverberation falls with range: the mean of cells that all lie beyond the cell under test
// is then below the level at the cell (1.7 dB at the near end of the flank_patrol scenario). With a
// threshold of 10.7 dB on a statistic that needed 6 that went unnoticed; with a threshold matched to
// the statistic it is a row of false alarms. So where the window is not balanced the mean is moved
// along the slope of the background, exp(slope x offset of the training cells' centroid), the slope
// being that between the medians of the first (last) two training lengths of the same bearing.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/live/derive.hpp"
#include "sonar/live/detections.hpp"

namespace sonar::live {

/// What a detection's range is (DetectorOptions::range_estimate).
///   Centroid  the energy-weighted mean range of the group's samples (the default; the detector as it was).
///   First     the leading edge: the nearest sample of the group whose power over the background of its cell exceeds
///             the single-sample threshold (scales[0].factor, the test its `arrivals` are held to), on the strongest
///             of the group's bearings at each sample; the nearest cell's centre when no sample does (a group flagged
///             by a longer integration only). In a channel the direct arrival comes first and the surface and bottom
///             arrivals after it, so the centroid of the group lies behind the target (flank_12km: +49.5 m, the
///             leading edge -0.8 m; sonar-2hz). Ours (D-157). The live chain's default
///             with cell_multiscale (ChainOptions::range_estimate, D-158); the detector's own default stays Centroid.
enum class RangeEstimate { Centroid, First };
/// "centroid" or "first"; throws std::invalid_argument for anything else.
RangeEstimate parse_range_estimate(const std::string& name);
const char* range_estimate_name(RangeEstimate r);

/// What the leading edge (RangeEstimate::First) is referenced to (DetectorOptions::range_edge; opt-in, sonar-8h09).
///   Off    the first sample over the single-sample threshold, as since D-157 (the default; bit for bit).
///   Pulse  the leading edge of the nearest arrival that is not the compressed pulse of another: a point echo S over
///          its background crosses the threshold F where S |rho(x)|^2 = F, rho the compressed pulse (the record's own
///          replica's autocorrelation), on its skirt and range sidelobes, about (c / (2 pi B)) sqrt(S / F) before its
///          peak for a flat band: the higher the SNR the earlier (-1.0 m at 34 dB, -1.9 m at 37 dB on a 4-6 kHz sweep).
///          The group's local peaks over the threshold are taken strongest first; one whose power is no more than
///          kEdgeNoise x what a stronger kept peak's pulse puts there (DetectorPlan::edge_envelope, scalloped by the
///          sampling) is that peak's skirt or sidelobe, else it is an arrival of its own. The range is the nearest
///          arrival's: the power-weighted mean range of the group's samples within one range resolution of its peak
///          sample; but where two adjacent samples over the threshold before that peak are not explained by any kept
///          peak's pulse, an arrival that is no local peak lies there (the direct path on the rising side of stronger
///          paths a metre or two behind it, in shallow water) and the range is the first of them (its leading edge).
///          So a point echo reads at its peak and an extended echo at its nearest highlight (D-178's intent), not at
///          the skirt's far end. Ours.
enum class RangeEdge { Off, Pulse };
/// "off" or "pulse"; throws std::invalid_argument for anything else.
RangeEdge parse_range_edge(const std::string& name);
const char* range_edge_name(RangeEdge r);
/// RangeEdge::Pulse: a local peak is put down to a stronger one's compressed pulse when its power is no more than this
/// times what that pulse's envelope puts at its offset (3 dB: a sidelobe near the threshold is raised by noise by up to
/// that much in about one in 100 samples at 13 dB; ours).
constexpr double kEdgeNoise = 2.0;
/// The table of the compressed pulse's power envelope (DetectorPlan::edge_envelope) reaches at most this far, m; beyond
/// it the envelope is taken as zero (a 2 kHz sweep's sidelobes there are below -60 dB).
constexpr double kEdgeEnvelopeMaxM = 128.0;

/// How the multiscale detector estimates each cell's background from the `train` cells either side beyond `guard`
/// (DetectorOptions::background, opt-in, sonar-lmxz).
///   Mean        the cell-averaging mean over both sides, moved along the end-median slope where one-sided (the default;
///               bit-for-bit).
///   SmallestOf  Trunk (1978) smallest-of split-window estimator (`via secondary`, Richards 2014 Sec. 7.4), unbiased for
///               unit-mean Gamma half-window averages by `smallest_of_mean_factor(min(n_lo, n_hi) * train_looks_per_cell)`
///               (`ours`) where both half-windows hold at least max(1, train / 2) cells, and `Mean` closer to the ends;
///               `train_cells` is `min(n_lo, n_hi)` there. Prevents a strong leading arrival's own multipath tail in the
///               far training window from inflating its background.
enum class CfarBackground { Mean, SmallestOf };
/// "mean" or "smallest_of"; throws std::invalid_argument for anything else.
CfarBackground parse_cfar_background(const std::string& name);
const char* cfar_background_name(CfarBackground b);
/// Exact E[min(Y_1, Y_2)] = 1 - Gamma(a + 1/2) / (sqrt(pi) Gamma(a + 1)) for independent Gamma(a, rate = a) means of `a`
/// exponential looks (`a > 0`; 1 when `!(a > 0)`).
double smallest_of_mean_factor(double looks);

struct DetectorOptions {
  /// Expected false detections per ping in Gaussian noise, all integration lengths and the whole map together.
  double false_alarms_per_ping = 1e-3;
  /// Integration lengths beyond the single sample, in range cells. Empty: the cell itself. Longer ones (4, 16) gain
  /// 3 to 6 dB on an echo 5 to 100 m long in stationary noise, but their thresholds are only 1.5 to 3 dB over the
  /// background, which a slope in reverberation or a strong echo's bearing sidelobes reach: off unless asked for.
  std::vector<std::int64_t> integrate_cells;
  /// Flagged cells of one bearing no further apart than this in range are one detection, m. NaN: the tracker's range sigma.
  double merge_m = kDerive;
  /// A flagged cell is put down to a stronger cell's sidelobes when it is no more than this above the sidelobe
  /// envelope at its offset. 10 dB: a sidelobe plus noise exceeds the envelope by that much about once in 1e5 cells.
  double sidelobe_margin_db = 10.0;
  /// The bearing sidelobes of a real array do not fall below what its gain and phase errors leave: the envelope's
  /// floor, dB below the peak. -40 dB is errors of about 5 % across 32 hydrophones (an assumption, not a measurement).
  double sidelobe_floor_db = -40.0;
  /// NaN (default): the number of independent tests follows the threshold and the rows, with the measured constants
  /// of kSearchSample / kSearchMean below. A number: every test counts that many per range resolution (or cell) and
  /// beamwidth, whatever the threshold and the rows (2.5 is the detector as it was before the table).
  double search_factor = kDerive;
  /// A detection's range: the centroid of its samples (default) or its leading edge (RangeEstimate). It places the
  /// detection and gives its time, transmit + range / c (D-156).
  RangeEstimate range_estimate = RangeEstimate::Centroid;
  /// What the leading edge is referenced to (RangeEdge): Off (default) or Pulse; Pulse needs range_estimate First.
  RangeEdge range_edge = RangeEdge::Off;
  /// dB every test's threshold is raised by (each scale's factor times 10^(x / 10)): the live chain's Doppler bank sets
  /// it to the shift that keeps the false-alarm rate on the maximum over its hypotheses (doppler.hpp). 0: the plan as
  /// it was, bit for bit.
  double threshold_offset_db = 0.0;
  /// m: the live chain's Doppler bank (doppler.hpp) leaves a strong echo a pedestal along range, its mismatched hypotheses
  /// spread over +-|mismatch| x T: out to this distance the range sidelobe envelope is raised to the sweep's mismatch
  /// loss at the mismatch that reaches it, sweep_mismatch(pi B x / c)^2 (x m from the stronger cell). 0: as it was.
  double pedestal_m = 0.0;
  /// Opt-in sparse hull-highlight scale (sonar-2bjq; 0, default: off, bit-identical). Above 0, tests each window of
  /// `hull_span_m` m along range on the mean of its `hull_highlights` strongest disjoint sub-blocks (at least one range
  /// resolution each; 2 m cells on the long-range arrays) against a background estimated outside the hull span, and
  /// merges flagged cells on a beam within `hull_span_m` unless `merge_m` was explicitly given.
  double hull_span_m = 0.0;
  std::int64_t hull_highlights = 5;
  /// Opt-in (sonar-cl0q; NaN, default: off, the plan as it was). The equivalent looks of ONE row's cell mean measured on
  /// the map (map_cell_looks): when fewer than the replica's, the correlation between map samples the cell statistics are
  /// planned with (the cell means' weights, the hull's sub-blocks, the training looks) is the replica's stretched along
  /// range until a cell mean holds this many looks. Noise that is not white across the band after beamforming (an
  /// ambient spectrum's slope, the array's rejection of isotropic noise varying with frequency) is correlated over more
  /// samples than the replica's autocorrelation says, and a cell mean then holds fewer looks than planned
  /// (docs/PHYSICS_NOTES.md Sec. 49). The chain sets it each ping with `cfar.noise_model: map`.
  double noise_looks = kDerive;
  /// Opt-in (sonar-cl0q; false, default: as it was). The hull scale's top-K model counts every map sample of its window
  /// as a draw (blocks x block cells x samples per cell), not the sub-blocks' variance-equivalent looks: the strongest
  /// sample of a sub-block exceeds a high level in more independent ways than its mean has looks (Sec. 49). Set with
  /// `cfar.noise_model: map`.
  bool hull_sample_draws = false;
  /// Opt-in (sonar-5scv; NaN, default: off, the cell scales share `false_alarms_per_ping` as before). Above 0, the
  /// integration lengths of `integrate_cells` (the 2 m cell mean by default) split this budget among themselves instead
  /// of drawing from `false_alarms_per_ping`, decoupling cell-mean tail calibration from the single-sample threshold.
  double cell_false_alarms_per_ping = kDerive;
  /// Opt-in (sonar-5scv; NaN, default: off, the hull scale shares `false_alarms_per_ping` as before). Above 0, the
  /// sparse hull-highlight scale (`hull_span_m > 0`) takes this false-alarm budget per ping instead of drawing from
  /// `false_alarms_per_ping`, decoupling hull order-statistic calibration from the single-sample planning threshold.
  double hull_false_alarms_per_ping = kDerive;
  /// Opt-in background estimator (sonar-lmxz; Mean, default: bit-for-bit).
  CfarBackground background = CfarBackground::Mean;
  /// Opt-in causal multipath-tail merge (sonar-lmxz; 0, default: off, bit-for-bit). Above 0, a weaker group within
  /// `tail_span_m` m behind a stronger earlier group's `first_range` on the same beam (within `merge_u` in sin(bearing))
  /// whose peak ratio is at least `tail_decay_db` dB below the stronger group's is absorbed into the stronger group.
  double tail_span_m = 0.0;
  double tail_decay_db = 6.0;
};

/// Opt-in (sonar-cl0q): the equivalent looks of one row's cell mean on a map of cell means [n_bearing][n_cells] (power),
/// `rows` maps added in power: mean^2 / variance of each cell over its background (the plain mean of the `train` cells
/// either side beyond `guard`), over the cells whose training window is whole and holds no echo (no cell at or above
/// `clip` over its own background within guard + train either side, itself included: an echo raises its neighbours'
/// background), divided by `rows`. NaN when fewer than 100 cells are left or there is no variance. Accumulated in
/// double, bearing by bearing then cell by cell; gpusonar.detect.map_cell_looks is the same arithmetic.
double map_cell_looks(const float* cell_mean, std::int64_t n_bearing, std::int64_t n_cells, std::int64_t guard, std::int64_t train,
                      std::int64_t rows, double clip = 4.0);
/// The value the chain plans with: map_cell_looks rounded to 0.01 (so that the plan is made again only when it moves).
double rounded_looks(double looks);

/// How many separate false detections a map of noise gives: the measured part.
///
/// The map is sampled finer than a range resolution and a beamwidth, the largest sample is searched for, and flagged
/// cells are grouped, so the number of independent tests is not the number of cells. Above a threshold x (over the
/// mean noise power) on a statistic that is a sum of a = rows x looks unit exponentials over a, u = a x:
///   the single sample     separate maxima of a field smooth in range and in bearing: their number over the
///                         exceedance probability grows as u (the region above the threshold about a maximum of
///                         height h has area pi (h - u) / (u sqrt|L|), L the field's roughness; PHYSICS_NOTES Sec. 29.3)
///                             tests = kSearchSample[rows] x beams x extent / resolution x u
///   a mean over cells     independent from cell to cell in range and smooth in bearing only: upcrossings along
///                         bearing over the exceedance probability (Rice), sqrt(u) x the hazard of the statistic
///                             tests = kSearchMean[rows] x beams x extent / length x sqrt(u) x (-d ln P(> x) / dx) / a
/// The constants are MEASURED: tools/detector_search_factor.py, 400 noise-only pings of the long-range array for each
/// of one, two and three rows (0.8 km window, bearings -60 to 60 degrees every 0.5, 2 m cells of 8 samples, Hann
/// aperture), each test alone at 3, 1, 0.3 and 0.1 false detections a ping, 1203 to 2204 detections per entry (2.4 to
/// 2.9 % each). With the growth above they do not depend on the budget within those errors (the single sample: 0.176 to
/// 0.211 over all twelve entries), and the rows are in u: a flat factor of 2.5 read 0.86, 1.16 and 1.24 of the budget
/// for one, two and three rows at these budgets, and more as the budget tightens. More than three rows: the three-row
/// value (not measured). Another map (bearing step, samples per cell, window) needs the tool run again.
/// At the default budget (1e-3 a ping) the whole detector was counted directly on 40 000 to 100 000 noise-only pings per
/// map and row count on a GPU (tools/detector_search_factor.py --at-default; issue sonar-ydi): 0.73 to 1.01 of the budget
/// on the long-range, flank and static arrays; one row runs just under it (95 %: 0.63 to 0.98 and 0.60 to 0.95), the
/// others hold it. Kept as they are: under the budget is the safe side, and it costs under 0.1 dB of threshold. There
/// the single sample alone runs at about 0.67 of its share (the growth in u counts too many tests that high; why is not found) and the
/// two-row cell mean at about 1.26; the two make up for each other in the whole detector.
inline constexpr double kSearchSample[3] = {0.191, 0.208, 0.192};
inline constexpr double kSearchMean[3] = {0.515, 0.532, 0.598};

struct DetectorScale {
  std::int64_t cells = 0;       ///< 0: the strongest sample of the cell; m >= 1: the mean of m cells about it
  double length_m = 0.0;        ///< what is integrated, m (the range resolution for the sample)
  double looks = 1.0;           ///< independent looks of one row's statistic (variance-equivalent)
  double tests = 0.0;           ///< independent tests of this length in the map, at this test's threshold
  double search = 0.0;          ///< the constant they were counted with (kSearchSample / kSearchMean, or the option's)
  double pfa = 0.0;             ///< false-alarm probability per test
  double factor = 0.0;          ///< threshold over the true mean noise power
  std::vector<double> weights;  ///< the statistic's weights (statistic.hpp)
};

struct DetectorHull {
  double span_m = 0.0;            ///< configured hull_span_m (0: off)
  std::int64_t blocks = 0;        ///< M disjoint sub-blocks in the hull window (0: off)
  std::int64_t block_cells = 1;   ///< range cells per sub-block (>= 1, at least one range resolution)
  std::int64_t highlights = 0;    ///< K <= blocks: strongest sub-blocks averaged
  std::int64_t guard_cells = 0;   ///< guard cells either side for the hull background (outside the hull span)
  double looks = 1.0;             ///< equivalent looks of one sub-block (one row)
  double tests = 0.0;             ///< effective independent tests across the map
  double search = 0.0;            ///< search constant used
  double pfa = 0.0;               ///< false-alarm probability per test
  double cfar_pfa = 0.0;          ///< exp(-x0 * hazard(x0)): hazard-matched probability for training_correction
  double factor = 0.0;            ///< threshold over the true mean noise power
  std::int64_t draws = 0;         ///< independent draws of the top-K model (blocks x block looks, or every sample: hull_sample_draws)
};

struct DetectorPlan {
  std::vector<DetectorScale> scales;
  DetectorHull hull;                     ///< opt-in sparse hull-highlight scale (blocks == 0 when off)
  double noise_looks = kDerive;          ///< DetectorOptions::noise_looks as planned with (NaN: the replica's)
  double dilation = 1.0;                 ///< how far the replica's correlation was stretched along range (1: not)
  double cell_false_alarms_per_ping = kDerive;  ///< DetectorOptions::cell_false_alarms_per_ping (NaN: shared)
  double hull_false_alarms_per_ping = kDerive;  ///< DetectorOptions::hull_false_alarms_per_ping (NaN: shared)
  std::int64_t rows = 1;                 ///< maps added in power (stacked rows)
  std::int64_t samples_per_cell = 1;
  double cell_m = 0.0, step_m = 0.0, resolution_m = 0.0;
  double beams = 0.0;                    ///< independent beams in the bearing sector
  double train_looks_per_cell = 1.0;     ///< independent exponential looks one training cell holds (rows included)
  double margin = 10.0;                  ///< sidelobe margin, power ratio
  double aperture_m = 0.0;
  std::int64_t merge_cells = 0;          ///< flagged cells up to this many cells + 1 apart in range may be one detection
  double merge_u = 0.0;                  ///< ... when no further apart than this in sin(bearing): half the half-power beamwidth
  /// Range sidelobe envelope by cells apart (index 0 and 1: the mainlobe, 1.0).
  std::vector<double> range_envelope;
  /// Bearing sidelobe envelope against |sin(bearing) - sin(bearing of the stronger cell)|, sampled every `u_step`;
  /// 1.0 inside the mainlobe.
  std::vector<double> bearing_envelope;
  double u_step = 0.0;
  /// The source ratio (strongest sample over background) below which a cell's sidelobes cannot reach the threshold.
  double source_ratio = 0.0;
  /// DetectorOptions::range_estimate: how a detection's range is taken.
  RangeEstimate range_estimate = RangeEstimate::Centroid;
  /// DetectorOptions::range_edge. With Pulse: `edge_envelope[j]` is the largest power of the compressed pulse (peak 1)
  /// at j x `edge_step_m` or further from its peak, either side (non-increasing; the record's own replica, as the chain
  /// compresses it, dsp::make_replica); `edge_scallop` the pulse's power half a map step off its peak (what the
  /// strongest sample of an echo may lack of its peak). Empty with Off.
  RangeEdge range_edge = RangeEdge::Off;
  std::vector<double> edge_envelope;
  double edge_step_m = 0.0;
  double edge_scallop = 1.0;
  /// Opt-in background estimator and causal multipath-tail merge (sonar-lmxz; defaults Mean and 0).
  CfarBackground background = CfarBackground::Mean;
  double tail_span_m = 0.0;
  double tail_decay_db = 6.0;
  std::string json() const;
  /// The threshold of scale `s` over the background estimated from `count` training cells.
  double threshold(std::size_t s, double count) const;
  /// The threshold of the sparse hull-highlight scale over the background estimated from `count` training cells.
  double hull_threshold(double count) const;
  /// The single-sample test's threshold over the true mean noise power: scales[0].factor. plan_detector always puts
  /// that test first (`cells` 0), whatever `integrate_cells` holds; the flag test, the arrivals and the leading edge
  /// (RangeEstimate::First) all read scale 0 as it. Throws std::invalid_argument for a plan whose first scale is not
  /// the single sample (a plan built by hand; sonar-d99).
  double sample_factor() const;
};
/// Throws std::invalid_argument unless the plan's first scale is the single-sample test and every other one a mean of
/// one cell or more (what multiscale_cells and multiscale_group assume; sonar-d99).
void check_plan(const DetectorPlan& plan);

/// The amplitude correlation of matched-filtered white noise between map samples `step` metres apart, lags 0..n-1:
/// the autocorrelation of the replica the chain compresses with (the pulse with its taper), which is the transform of
/// that replica's own power spectrum. For a flat band it would be sinc(lag step / resolution) and for an untapered
/// tone the triangle of its length; a taper narrows the band and so lowers the looks a cell mean holds (a 10 % Tukey
/// taper on a sweep: 5.47 looks in a 2 m cell at 4 to 6 kHz where the sinc gives 5.80, and 5.42 measured on the map).
std::vector<double> sample_correlation(const Waveform& waveform, double sound_speed, double step, std::int64_t n);

/// The compressed pulse's power against range offset, peak 1: |r(2 x / c)|^2 / |r(0)|^2 with r the autocorrelation of
/// the replica the chain compresses with (dsp::make_replica), at x = j `step` m, j = 0..n-1, on the near side
/// (`near` true: the echo's samples before its peak) or the far side. By FFT, the replica sampled a whole number of
/// times per `step` and finely enough for the band (as sample_correlation). RangeEdge::Pulse's envelope is built from it.
std::vector<double> pulse_power(const Waveform& waveform, double sound_speed, double step, std::int64_t n, bool near);

/// The detector's plan for a map of `n_cells` range cells of `samples_per_cell` samples `step` apart and the
/// bearings given, `rows` maps added in power, a background of `train_cells` cells either side. `hann`: the
/// aperture window of the map. `record` gives the band, the pulse and the array. `lines`: the channels of each line
/// whose map is added (stacked rows); empty: every channel, one line. The bearing sidelobe envelope is that of the
/// hydrophones the record has, where they are: a dead board leaves a gap in a row and sidelobes the envelope must know.
DetectorPlan plan_detector(const PingRecord& record, const SonarFacts& facts, const DetectorOptions& options,
                           std::int64_t n_cells, std::int64_t samples_per_cell, double step, const std::vector<double>& bearings,
                           std::int64_t rows, std::int64_t guard_cells, std::int64_t train_cells, bool hann, double merge_m,
                           const std::vector<std::vector<std::int64_t>>& lines = {});

/// The detector's background of every cell of `cell_mean` [n_bearing][n_cells]: the mean of the `train` cells either
/// side beyond `guard`, moved along the background's slope where that window is not balanced (see the top of this
/// file), or (CfarBackground::SmallestOf) the unbiased smallest-of split-window estimate where both sides hold at least
/// max(1, train / 2) cells. `train_cells` [n_cells] receives the number of independent training cells the estimate is worth.
void detector_background(const float* cell_mean, std::int64_t n_bearing, std::int64_t n_cells, std::int64_t guard, std::int64_t train,
                         std::vector<double>& background, std::vector<double>& train_cells,
                         CfarBackground mode = CfarBackground::Mean, double train_looks_per_cell = 1.0);
/// The window detector_background uses on `n_cells` cells: each cell's offset of its training cells' centroid (cells; 0
/// where balanced) and whether the background follows a slope. What the kernels of detector_kernel.hpp are given when
/// the background is computed batched (the sweep bank's combine cfar on the device, doppler_batched.hpp).
void detector_background_window(std::int64_t n_cells, std::int64_t guard, std::int64_t train, std::vector<double>& offset, bool& sloped);

/// The detector's statistic, cell by cell [n_bearing * n_cells]: what multiscale_detect tests before it drops sidelobes
/// and groups.
struct DetectorCells {
  /// false: the device path leaves `level` empty (one array fewer brought back; the chain does not read it).
  bool with_level = true;
  std::vector<double> level;          ///< the background (detector_background)
  std::vector<float> background;      ///< the same in float, as the detector reports it
  std::vector<float> peak;            ///< the cell's strongest sample
  std::vector<unsigned char> flag;    ///< 1 where a standard test passes, 2 where only the opt-in hull scale passes
  std::vector<float> hull_stat;       ///< top-K sub-block mean where the opt-in hull scale ran (empty when off)
  std::vector<float> hull_equiv;      ///< threshold-matched single-sample equivalent ratio where hull scale passed (empty when off)
};

struct SweepBankDeviceMaps;

/// The statistic of multiscale_detect on `backend`. Backend::Host is the reference (the loops of detector.cpp);
/// Backend::Cuda runs the same operations on the device (detector_kernel.hpp), one thread per cell, and gives the
/// reference's flags: its background differs from the host's by the last bits of exp and log (tests/cpp/test_detector.cpp,
/// DetectorDevice; tests/python/test_detector_device.py). `fine` and `cell_mean` are host memory unless `device_maps`
/// supplies the already-resident device combined map from `sweep_bank_maps` (sonar-j1f9: avoids re-uploading it).
/// Not held: a map with a NaN in the first or last two training lengths of a bearing (the slope's medians), where the
/// host's std::sort and the device's insertion sort order the NaN differently (detector_kernel.hpp).
/// `given_level` (optional, [n_bearing * n_cells]): the background to test against instead of the one estimated from
/// `cell_mean` (the thresholds still count the training cells the window holds). The live chain's Doppler bank with combine
/// cfar gives each beam's centre hypothesis' own background (doppler.hpp).
void multiscale_cells(Backend backend, const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, const float* cell_mean,
                      std::int64_t n_bearing, std::int64_t n_cells, std::int64_t guard_cells, std::int64_t train_cells,
                      const DetectorPlan& plan, DetectorCells& out, int device = 0, const double* given_level = nullptr,
                      const SweepBankDeviceMaps* device_maps = nullptr);

/// The kernels of the device path run on host threads instead: what the CPU build can test of them against the reference.
void multiscale_cells_kernels_on_host(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, const float* cell_mean,
                                      std::int64_t n_bearing, std::int64_t n_cells, std::int64_t guard_cells, std::int64_t train_cells,
                                      const DetectorPlan& plan, DetectorCells& out, const double* given_level = nullptr);

/// Detect on `fine` [n_bearing][fine_stride] (power; the cells start at sample `fine_offset` of each row) with
/// `cell_mean` [n_bearing][n_cells] its cell means. `background` receives the background of each cell
/// [n_bearing * n_cells]. Detections carry range (m), bearing (rad), snr_db, cells, first_range and extent.
/// `backend`: where the statistic (multiscale_cells) runs; dropping sidelobes and grouping run on the host.
/// `device_maps` (optional): already-resident device arrays from `sweep_bank_maps` on Backend::Cuda.
std::vector<Detection> multiscale_detect(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, const float* cell_mean,
                                         std::int64_t n_bearing, std::int64_t n_cells, const std::vector<double>& fine_ranges,
                                         const std::vector<double>& cell_ranges, const std::vector<double>& bearings,
                                         std::int64_t guard_cells, std::int64_t train_cells, const DetectorPlan& plan,
                                         std::vector<float>& background, Backend backend = Backend::Host, int device = 0,
                                         const double* given_level = nullptr,
                                         const SweepBankDeviceMaps* device_maps = nullptr);

/// What each beam passes, at range cell `cell`, of an echo from bearing index `b0`: [n_bearing] power ratios at most 1
/// (the chain with beamformer mvdr: MvdrWeights::response; sonar-gw0o). Empty function: none.
using BearingResponse = std::function<const std::vector<double>&(std::int64_t b0, std::int64_t cell)>;

/// multiscale_detect after its statistic: sidelobes dropped and flagged cells grouped, from `statistic` (its flags are
/// changed). `background` receives statistic.background. `response` (optional; detect.py multiscale's bearing_response
/// the same): a flagged cell is also put down to a stronger cell's sidelobes against that response where it exceeds the
/// plan's (conventional) bearing envelope.
std::vector<Detection> multiscale_group(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, std::int64_t n_bearing,
                                        std::int64_t n_cells, const std::vector<double>& fine_ranges, const std::vector<double>& cell_ranges,
                                        const std::vector<double>& bearings, const DetectorPlan& plan, DetectorCells& statistic,
                                        std::vector<float>& background, const BearingResponse& response = {});

}  // namespace sonar::live
