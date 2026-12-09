#include "sonar/live/detector.hpp"
#include "sonar/live/doppler.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "sonar/core/parallel.hpp"
#include "sonar/detect/statistic.hpp"
#include "sonar/live/detector_kernel.hpp"
#include "sonar/live/doppler_batched.hpp"
#include "sonar/live/live_metal.hpp"
#include "sonar/dsp/fft.hpp"
#include "sonar/dsp/pulse_compression.hpp"

namespace sonar::live {
namespace {

constexpr double kPi = 3.14159265358979323846;
// How finely the replica is sampled for its autocorrelation (sample_correlation): this many samples per 1 / band, and
// at least this many over the pulse (a tone has no band to go by). Sampling choices, not properties of a sonar.
constexpr double kReplicaSamplesPerBand = 4.0, kReplicaSamplesPerPulse = 256.0;
// No test is run at a false-alarm probability above this, however loose the budget (as before the table).
constexpr double kLargestTestProbability = 0.1;

}  // namespace

std::vector<double> sample_correlation(const Waveform& w, double sound_speed, double step, std::int64_t n) {
  // White noise through the matched filter has the replica's own power spectrum, so its amplitude correlation between
  // two map samples is the replica's autocorrelation at their two-way time apart. The replica is the one the chain
  // compresses with (dsp::make_replica: the pulse with its taper, at baseband about the band's centre, where a
  // symmetric pulse's autocorrelation is real), sampled a whole number of times per map sample and finely enough for
  // the band and for the pulse's length. A flat band would give sinc(2 B x / c) and a rectangular tone the triangle of
  // its length; a swept pulse with a 10 % Tukey taper is 6 % narrower in band than that sinc assumes.
  std::vector<double> r(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)), 0.0);
  r[0] = 1.0;
  const double tau = 2.0 * step / sound_speed;
  if (!(tau > 0.0 && w.duration > 0.0) || r.size() == 1) return r;
  const double band = std::abs(w.f_stop - w.f_start);
  const double finest = std::max(kReplicaSamplesPerBand * band, kReplicaSamplesPerPulse / w.duration);
  const auto per_step = static_cast<std::int64_t>(std::max(std::ceil(finest * tau), 1.0));
  const std::vector<std::complex<float>> h = dsp::make_replica(w, static_cast<double>(per_step) / tau, w.center());
  double energy = 0.0;
  for (const std::complex<float>& v : h) energy += std::norm(std::complex<double>(v));
  if (!(energy > 0.0)) return r;
  for (std::size_t d = 1; d < r.size(); ++d) {
    const std::size_t lag = d * static_cast<std::size_t>(per_step);
    std::complex<double> sum{0.0, 0.0};
    for (std::size_t k = lag; k < h.size(); ++k) sum += std::complex<double>(h[k]) * std::conj(std::complex<double>(h[k - lag]));
    r[d] = sum.real() / energy;
  }
  return r;
}

double DetectorPlan::threshold(std::size_t s, double count) const {
  const DetectorScale& sc = scales.at(s);
  return sc.factor * detect::training_correction(sc.pfa, count * train_looks_per_cell);
}

double DetectorPlan::hull_threshold(double count) const {
  return hull.factor * detect::training_correction(hull.cfar_pfa, count * train_looks_per_cell);
}

void check_plan(const DetectorPlan& plan) {
  if (plan.scales.empty() || plan.scales[0].cells != 0) {
    throw std::invalid_argument("detector plan: its first scale must be the single-sample test (cells 0); plan_detector puts it there");
  }
  for (std::size_t s = 1; s < plan.scales.size(); ++s) {
    if (plan.scales[s].cells < 1) throw std::invalid_argument("detector plan: scales after the first are means of one cell or more");
  }
  if (plan.hull.blocks < 0 || (plan.hull.blocks > 0 && (plan.hull.block_cells < 1 || plan.hull.highlights < 1 || plan.hull.highlights > plan.hull.blocks))) {
    throw std::invalid_argument("detector plan: invalid hull scale parameters");
  }
  if (!std::isfinite(plan.tail_span_m) || plan.tail_span_m < 0.0 || !std::isfinite(plan.tail_decay_db) || plan.tail_decay_db < 0.0) {
    throw std::invalid_argument("detector plan: invalid tail merge parameters");
  }
}

double DetectorPlan::sample_factor() const {
  check_plan(*this);
  return scales[0].factor;
}

RangeEstimate parse_range_estimate(const std::string& name) {
  if (name == "centroid") return RangeEstimate::Centroid;
  if (name == "first") return RangeEstimate::First;
  throw std::invalid_argument("cfar range_estimate '" + name + "': one of centroid, first");
}

const char* range_estimate_name(RangeEstimate r) { return r == RangeEstimate::First ? "first" : "centroid"; }

RangeEdge parse_range_edge(const std::string& name) {
  if (name == "off") return RangeEdge::Off;
  if (name == "pulse") return RangeEdge::Pulse;
  throw std::invalid_argument("cfar range_edge_correction '" + name + "': one of off, pulse");
}

const char* range_edge_name(RangeEdge r) { return r == RangeEdge::Pulse ? "pulse" : "off"; }

CfarBackground parse_cfar_background(const std::string& name) {
  if (name == "mean") return CfarBackground::Mean;
  if (name == "smallest_of") return CfarBackground::SmallestOf;
  throw std::invalid_argument("cfar background '" + name + "': one of mean, smallest_of");
}

const char* cfar_background_name(CfarBackground b) { return b == CfarBackground::SmallestOf ? "smallest_of" : "mean"; }

double smallest_of_mean_factor(double looks) {
  if (!(looks > 0.0) || !std::isfinite(looks)) return 1.0;
  if (looks >= 1.0e4) {
    const double inv = 1.0 / looks;
    return 1.0 - (1.0 - 0.125 * inv + (1.0 / 128.0) * inv * inv) / std::sqrt(kPi * looks);
  }
  return 1.0 - std::exp(std::lgamma(looks + 0.5) - std::lgamma(looks + 1.0)) / std::sqrt(kPi);
}

std::vector<double> pulse_power(const Waveform& w, double sound_speed, double step, std::int64_t n, bool near) {
  // The matched filter's output for an echo of the replica is the replica's autocorrelation; its power, peak 1. The
  // replica as the chain compresses with it (dsp::make_replica at baseband about the band's centre: the same filter as
  // pulse_compress's), sampled a whole number of times per `step` of two-way time, finely enough for the band and the
  // pulse (sample_correlation's rule). An echo at lag +t correlates with the replica at -t: the near side (the echo's
  // samples before its peak) is r(-t).
  std::vector<double> p(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)), 0.0);
  p[0] = 1.0;
  const double tau = 2.0 * step / sound_speed;
  if (!(tau > 0.0 && w.duration > 0.0) || p.size() == 1) return p;
  const double band = std::abs(w.f_stop - w.f_start);
  const double finest = std::max(kReplicaSamplesPerBand * band, kReplicaSamplesPerPulse / w.duration);
  const auto per_step = static_cast<std::size_t>(std::max(std::ceil(finest * tau), 1.0));
  const std::vector<std::complex<float>> h = dsp::make_replica(w, static_cast<double>(per_step) / tau, w.center());
  if (h.empty()) return p;
  const std::size_t n_fft = dsp::good_fft_size(2 * h.size() + 1);
  std::vector<std::complex<float>> x(n_fft, {0.0F, 0.0F});
  std::copy(h.begin(), h.end(), x.begin());
  dsp::fft(x, false);
  for (auto& v : x) v = std::complex<float>(std::norm(v), 0.0F);
  dsp::fft(x, true);
  const double zero = std::norm(std::complex<double>(x[0]));
  if (!(zero > 0.0)) return p;
  for (std::size_t j = 1; j < p.size(); ++j) {
    const std::size_t lag = j * per_step;
    if (lag >= h.size()) break;      // beyond the pulse's length: no overlap
    // x[m] = sum_k h[k + m] conj(h[k]): an echo delayed by lag m (its sample m after the peak) is x[m] (far side); the
    // near side is x[-m] = x[n_fft - m].
    p[j] = std::norm(std::complex<double>(near ? x[n_fft - lag] : x[lag])) / zero;
  }
  return p;
}

std::string DetectorPlan::json() const {
  std::ostringstream s;
  s << std::setprecision(6);
  s << "{\"rows\": " << rows << ", \"samples_per_cell\": " << samples_per_cell << ", \"cell_m\": " << cell_m << ", \"step_m\": " << step_m
    << ", \"resolution_m\": " << resolution_m << ", \"beams\": " << beams << ", \"train_looks_per_cell\": " << train_looks_per_cell
    << ", \"merge_cells\": " << merge_cells << ", \"merge_deg\": " << std::asin(std::min(merge_u, 1.0)) * 180.0 / kPi << ", \"sidelobe_margin_db\": " << 10.0 * std::log10(margin) << ", \"source_snr_db\": " << 10.0 * std::log10(source_ratio) << ", \"scales\": [";
  for (std::size_t i = 0; i < scales.size(); ++i) {
    const DetectorScale& c = scales[i];
    s << (i ? ", " : "") << "{\"cells\": " << c.cells << ", \"length_m\": " << c.length_m << ", \"looks\": " << c.looks << ", \"tests\": " << c.tests
      << ", \"search\": " << c.search
      << ", \"pfa\": " << c.pfa << ", \"threshold_db\": " << 10.0 * std::log10(c.factor) << "}";
  }
  s << "]";
  // Said only when not the default, so that the default plan's line is the one it was.
  if (hull.blocks > 0) {
    s << ", \"hull\": {\"span_m\": " << hull.span_m << ", \"blocks\": " << hull.blocks << ", \"block_cells\": " << hull.block_cells
      << ", \"highlights\": " << hull.highlights << ", \"guard_cells\": " << hull.guard_cells << ", \"looks\": " << hull.looks
      << ", \"tests\": " << hull.tests << ", \"search\": " << hull.search << ", \"pfa\": " << hull.pfa
      << ", \"threshold_db\": " << 10.0 * std::log10(hull.factor) << "}";
  }
  if (is_given(noise_looks)) s << ", \"noise_looks\": " << noise_looks << ", \"dilation\": " << dilation << ", \"hull_draws\": " << hull.draws;
  if (is_given(cell_false_alarms_per_ping)) s << ", \"cell_false_alarms_per_ping\": " << cell_false_alarms_per_ping;
  if (is_given(hull_false_alarms_per_ping)) s << ", \"hull_false_alarms_per_ping\": " << hull_false_alarms_per_ping;
  if (range_estimate != RangeEstimate::Centroid) s << ", \"range_estimate\": \"" << range_estimate_name(range_estimate) << "\"";
  if (range_edge != RangeEdge::Off) s << ", \"range_edge_correction\": \"" << range_edge_name(range_edge) << "\"";
  if (background != CfarBackground::Mean) s << ", \"background\": \"" << cfar_background_name(background) << "\"";
  if (tail_span_m > 0.0) s << ", \"tail_span_m\": " << tail_span_m << ", \"tail_decay_db\": " << tail_decay_db;
  s << "}";
  return s.str();
}

double map_cell_looks(const float* cell_mean, std::int64_t n_bearing, std::int64_t n_cells, std::int64_t guard, std::int64_t train,
                      std::int64_t rows, double clip) {
  if (cell_mean == nullptr || n_bearing < 1 || guard < 0 || train < 1 || rows < 1) return kDerive;
  const std::int64_t first = guard + train, last = n_cells - guard - train;     // cells whose training window is whole
  if (last <= first) return kDerive;
  const std::int64_t reach = guard + train;
  double n = 0.0, sum = 0.0, sum2 = 0.0;
  std::vector<double> prefix(static_cast<std::size_t>(n_cells + 1), 0.0), ratio(static_cast<std::size_t>(n_cells), 0.0);
  std::vector<std::int64_t> hot(static_cast<std::size_t>(n_cells + 1), 0);
  for (std::int64_t b = 0; b < n_bearing; ++b) {
    const float* line = cell_mean + b * n_cells;
    for (std::int64_t j = 0; j < n_cells; ++j) prefix[static_cast<std::size_t>(j + 1)] = prefix[static_cast<std::size_t>(j)] + static_cast<double>(line[j]);
    // Each cell over its background; a cell at or above `clip` is an echo (hot).
    for (std::int64_t j = first; j < last; ++j) {
      const double lo = prefix[static_cast<std::size_t>(j - guard)] - prefix[static_cast<std::size_t>(j - guard - train)];
      const double hi = prefix[static_cast<std::size_t>(j + guard + 1 + train)] - prefix[static_cast<std::size_t>(j + guard + 1)];
      const double bg = (lo + hi) / (2.0 * static_cast<double>(train));
      ratio[static_cast<std::size_t>(j)] = bg > 0.0 ? static_cast<double>(line[j]) / bg : -1.0;
    }
    for (std::int64_t j = 0; j < n_cells; ++j) {
      const double r = ratio[static_cast<std::size_t>(j)];
      hot[static_cast<std::size_t>(j + 1)] = hot[static_cast<std::size_t>(j)] + (j >= first && j < last && !(r < clip) ? 1 : 0);
    }
    // Measured: every cell with a whole training window and no echo within it (an echo raises its neighbours' background).
    for (std::int64_t j = first; j < last; ++j) {
      const double r = ratio[static_cast<std::size_t>(j)];
      if (!(r >= 0.0)) continue;
      const std::int64_t a = std::max<std::int64_t>(j - reach, 0), e = std::min<std::int64_t>(j + reach + 1, n_cells);
      if (hot[static_cast<std::size_t>(e)] - hot[static_cast<std::size_t>(a)] > 0) continue;
      n += 1.0;
      sum += r;
      sum2 += r * r;
    }
  }
  if (n < 100.0) return kDerive;
  const double mean = sum / n, var = sum2 / n - mean * mean;
  if (!(var > 0.0)) return kDerive;
  return mean * mean / var / static_cast<double>(rows);
}

double rounded_looks(double looks) { return std::isfinite(looks) ? std::floor(looks * 100.0 + 0.5) / 100.0 : looks; }

DetectorPlan plan_detector(const PingRecord& record, const SonarFacts& facts, const DetectorOptions& options, std::int64_t n_cells,
                           std::int64_t samples_per_cell, double step, const std::vector<double>& bearings, std::int64_t rows,
                           std::int64_t guard_cells, std::int64_t train_cells, bool hann, double merge_m,
                           const std::vector<std::vector<std::int64_t>>& lines) {
  if (n_cells < 1 || samples_per_cell < 1 || !(step > 0.0) || bearings.empty() || rows < 1 || train_cells < 1) {
    throw std::invalid_argument("plan_detector: an empty map");
  }
  if (!(std::isfinite(options.false_alarms_per_ping) && options.false_alarms_per_ping > 0.0)) {
    throw std::invalid_argument("cfar.false_alarms_per_ping must be positive");
  }
  const bool own_cell_pfa = is_given(options.cell_false_alarms_per_ping);
  const bool own_hull_pfa = is_given(options.hull_false_alarms_per_ping);
  if (own_cell_pfa && !(std::isfinite(options.cell_false_alarms_per_ping) && options.cell_false_alarms_per_ping > 0.0)) {
    throw std::invalid_argument("cfar.cell_false_alarms_per_ping must be positive");
  }
  if (own_hull_pfa && !(std::isfinite(options.hull_false_alarms_per_ping) && options.hull_false_alarms_per_ping > 0.0)) {
    throw std::invalid_argument("cfar.hull_false_alarms_per_ping must be positive");
  }
  if (!std::isfinite(options.hull_span_m) || options.hull_span_m < 0.0) {
    throw std::invalid_argument("cfar.hull_span_m must be finite and >= 0");
  }
  if (options.hull_highlights < 1) {
    throw std::invalid_argument("cfar.hull_highlights must be >= 1");
  }
  if (!std::isfinite(options.tail_span_m) || options.tail_span_m < 0.0) {
    throw std::invalid_argument("cfar.tail_span_m must be finite and >= 0");
  }
  if (!std::isfinite(options.tail_decay_db) || options.tail_decay_db < 0.0) {
    throw std::invalid_argument("cfar.tail_decay_db must be finite and >= 0");
  }
  const Waveform& w = record.transmit.waveform;
  const double c = facts.sound_speed;
  DetectorPlan p;
  p.range_estimate = options.range_estimate;
  p.cell_false_alarms_per_ping = options.cell_false_alarms_per_ping;
  p.hull_false_alarms_per_ping = options.hull_false_alarms_per_ping;
  p.background = options.background;
  p.tail_span_m = options.tail_span_m;
  p.tail_decay_db = options.tail_decay_db;
  p.rows = rows;
  p.samples_per_cell = samples_per_cell;
  p.step_m = step;
  p.cell_m = step * static_cast<double>(samples_per_cell);
  p.resolution_m = facts.range_resolution;
  p.margin = std::pow(10.0, options.sidelobe_margin_db / 10.0);
  p.aperture_m = facts.aperture;
  const double eff_merge_m = (!is_given(options.merge_m) && options.hull_span_m > 0.0) ? std::max(merge_m, options.hull_span_m) : merge_m;
  p.merge_cells = eff_merge_m > 0.0 ? static_cast<std::int64_t>(std::floor(eff_merge_m / p.cell_m + 1e-9)) : 0;
  // Independent beams across the sector: its width in sin(bearing) over one beamwidth (wavelength / aperture).
  const double sector = std::abs(std::sin(bearings.back()) - std::sin(bearings.front()));
  p.beams = std::clamp(facts.beamwidth > 0.0 ? sector / facts.beamwidth + 1.0 : 1.0, 1.0, static_cast<double>(bearings.size()));

  std::vector<std::int64_t> lengths = options.integrate_cells;
  if (lengths.empty()) lengths = {1};
  std::sort(lengths.begin(), lengths.end());
  lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
  std::vector<std::int64_t> kept;
  for (std::int64_t m : lengths) {
    if (m < 1) throw std::invalid_argument("cfar.integrate_cells: lengths of one cell or more");
    // A length the guard does not cover would have its own echo in its background; one the map cannot hold is no test.
    if (m == 1 || (m <= guard_cells && 2 * m <= n_cells)) kept.push_back(m);
  }
  std::int64_t hull_bc = 1, hull_m = 0;
  if (options.hull_span_m > 0.0) {
    hull_bc = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil(p.resolution_m / p.cell_m - 1e-9)));
    hull_m = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::ceil(options.hull_span_m / (static_cast<double>(hull_bc) * p.cell_m) - 1e-9)) + 1);
    if (hull_m < 2 || hull_m * hull_bc > n_cells - 2) hull_m = 0;
  }
  const std::int64_t longest = std::max(kept.empty() ? std::int64_t{1} : kept.back(), hull_m > 0 ? hull_bc : std::int64_t{1});
  std::vector<double> corr = sample_correlation(w, c, step, longest * samples_per_cell);
  if (is_given(options.noise_looks)) {
    // Opt-in (sonar-cl0q): the noise on this map is correlated over more samples than the replica says when a cell mean
    // holds fewer looks than the replica gives it. The replica's correlation stretched along range by s (its value at lag
    // d step / s) until one cell holds the measured looks: the looks fall as s grows. Never relaxed: measured looks at or
    // above the replica's leave the plan as it was. Stretched at most 16 times.
    if (!(options.noise_looks > 0.0)) throw std::invalid_argument("plan_detector: noise_looks must be positive");
    p.noise_looks = options.noise_looks;
    const auto cell_looks = [&](double s) {
      return detect::equivalent_looks(detect::mean_power_weights(sample_correlation(w, c, step / s, samples_per_cell), samples_per_cell));
    };
    if (options.noise_looks < cell_looks(1.0)) {
      double lo = 1.0, hi = 16.0;
      if (cell_looks(hi) >= options.noise_looks) {
        lo = hi;
      } else {
        for (int it = 0; it < 40; ++it) {
          const double mid = 0.5 * (lo + hi);
          (cell_looks(mid) > options.noise_looks ? lo : hi) = mid;
        }
      }
      p.dilation = 0.5 * (lo + hi);
      corr = sample_correlation(w, c, step / p.dilation, longest * samples_per_cell);
    }
  }
  const double extent = p.cell_m * static_cast<double>(n_cells);
  const auto n_shared = static_cast<double>(
      1 + (own_cell_pfa ? std::size_t{0} : kept.size()) + ((hull_m > 0 && !own_hull_pfa) ? 1U : 0U));
  const double sample_share = options.false_alarms_per_ping / n_shared;
  const double cell_share = own_cell_pfa
                                ? options.cell_false_alarms_per_ping / static_cast<double>(std::max<std::size_t>(kept.size(), 1U))
                                : sample_share;
  const double hull_share = own_hull_pfa ? options.hull_false_alarms_per_ping : sample_share;
  const auto add = [&](std::int64_t cells, double length, std::vector<double> weights) {
    DetectorScale s;
    s.cells = cells;
    s.length_m = length;
    s.looks = detect::equivalent_looks(weights);
    const double places = p.beams * extent / std::max(length, p.resolution_m);   // range resolutions (or cells) x beamwidths
    const double share = cells == 0 ? sample_share : cell_share;
    if (is_given(options.search_factor)) {
      s.search = options.search_factor;
      s.tests = std::max(s.search * places, 1.0);
      s.pfa = std::min(share / s.tests, kLargestTestProbability);
      s.factor = detect::weighted_exponential_threshold(weights, rows, s.pfa);
    } else {
      // The tests grow with the threshold (detector.hpp, kSearchSample): the threshold x at which
      // tail(x) x tests(x) is this test's share of the budget. The product falls with x beyond the statistic's mean.
      const auto row = static_cast<std::size_t>(std::min<std::int64_t>(rows, 3) - 1);
      s.search = cells == 0 ? kSearchSample[row] : kSearchMean[row];
      const double a = static_cast<double>(rows) * s.looks;
      const auto count = [&](double x) {
        const double u = a * x;
        double growth = u;
        if (cells > 0) {
          // The hazard of the statistic itself, per unit of u: -d ln P(> x) / dx / a.
          const double h = 1e-4 * x;
          const double hazard = (std::log(detect::weighted_exponential_tail(weights, rows, x - h)) -
                                 std::log(detect::weighted_exponential_tail(weights, rows, x + h))) / (2.0 * h * a);
          growth = std::sqrt(u) * std::max(hazard, 0.0);
        }
        return std::max(s.search * places * growth, 1.0);
      };
      double lo = detect::weighted_exponential_threshold(weights, rows, kLargestTestProbability), hi = lo;
      if (detect::weighted_exponential_tail(weights, rows, lo) * count(lo) > share) {
        while (detect::weighted_exponential_tail(weights, rows, hi) * count(hi) > share) hi *= 2.0;
        for (int it = 0; it < 80; ++it) {
          const double mid = 0.5 * (lo + hi);
          (detect::weighted_exponential_tail(weights, rows, mid) * count(mid) > share ? lo : hi) = mid;
        }
      }
      s.factor = 0.5 * (lo + hi);
      s.tests = count(s.factor);
      s.pfa = detect::weighted_exponential_tail(weights, rows, s.factor);
    }
    s.weights = std::move(weights);
    p.scales.push_back(std::move(s));
  };
  add(0, p.resolution_m, {1.0});
  for (std::int64_t m : kept) add(m, p.cell_m * static_cast<double>(m), detect::mean_power_weights(corr, m * samples_per_cell));
  if (hull_m > 0) {
    DetectorHull h;
    h.span_m = options.hull_span_m;
    h.blocks = hull_m;
    h.block_cells = hull_bc;
    h.highlights = std::min(options.hull_highlights, hull_m);
    const std::int64_t w_cells = hull_m * hull_bc;
    h.guard_cells = std::max(guard_cells, w_cells);
    const std::vector<double> w_block = detect::mean_power_weights(corr, hull_bc * samples_per_cell);
    const double block_looks = detect::equivalent_looks(w_block);
    // The draws of the top-K model: the sub-blocks' variance-equivalent looks, or (hull_sample_draws, sonar-cl0q) every map
    // sample of the window, what the sub-blocks' strongest samples are drawn from (detector.hpp, DetectorOptions).
    const std::int64_t m_eff =
        options.hull_sample_draws ? std::max(h.highlights, hull_m * hull_bc * samples_per_cell)
                                  : std::max(h.highlights, static_cast<std::int64_t>(std::llround(static_cast<double>(hull_m) * block_looks)));
    h.draws = m_eff;
    h.looks = 1.0;
    const double a_sample = static_cast<double>(rows);
    const double total_looks = static_cast<double>(h.highlights) * a_sample;
    const double range_places =
        1.0 + static_cast<double>(h.highlights) * static_cast<double>(std::max<std::int64_t>(n_cells - w_cells, 0)) /
                  static_cast<double>(hull_m);
    const double places_hull = p.beams * range_places;
    const double share = hull_share;
    if (is_given(options.search_factor)) {
      h.search = options.search_factor;
      h.tests = std::max(h.search * places_hull, 1.0);
      h.pfa = std::min(share / h.tests, kLargestTestProbability);
      h.factor = detect::topk_gamma_threshold(m_eff, h.highlights, a_sample, h.pfa);
    } else {
      const auto row = static_cast<std::size_t>(std::min<std::int64_t>(rows, 3) - 1);
      h.search = kSearchMean[row];
      const auto count_hull = [&](double x) {
        const double dx = 1e-4 * x;
        const double hx = (std::log(std::max(detect::topk_gamma_tail(m_eff, h.highlights, a_sample, x - dx), 1e-300)) -
                           std::log(std::max(detect::topk_gamma_tail(m_eff, h.highlights, a_sample, x + dx), 1e-300))) /
                          (2.0 * dx);
        const double u = total_looks * x;
        const double growth = std::sqrt(u) * std::max(hx / total_looks, 0.0);
        return std::max(h.search * places_hull * growth, 1.0);
      };
      double lo = detect::topk_gamma_threshold(m_eff, h.highlights, a_sample, kLargestTestProbability), hi = lo;
      if (detect::topk_gamma_tail(m_eff, h.highlights, a_sample, lo) * count_hull(lo) > share) {
        while (detect::topk_gamma_tail(m_eff, h.highlights, a_sample, hi) * count_hull(hi) > share) hi *= 1.5;
        for (int it = 0; it < 80; ++it) {
          const double mid = 0.5 * (lo + hi);
          (detect::topk_gamma_tail(m_eff, h.highlights, a_sample, mid) * count_hull(mid) > share ? lo : hi) = mid;
        }
      }
      h.factor = 0.5 * (lo + hi);
      h.tests = count_hull(h.factor);
      h.pfa = detect::topk_gamma_tail(m_eff, h.highlights, a_sample, h.factor);
    }
    const double dx = 1e-4 * h.factor;
    const double hx = (std::log(std::max(detect::topk_gamma_tail(m_eff, h.highlights, a_sample, h.factor - dx), 1e-300)) -
                       std::log(std::max(detect::topk_gamma_tail(m_eff, h.highlights, a_sample, h.factor + dx), 1e-300))) /
                      (2.0 * dx);
    const double b0 = std::max(h.factor * hx, -std::log(std::max(h.pfa, 1e-300)));
    h.cfar_pfa = std::clamp(std::exp(-std::min(b0, 690.0)), 1e-300, 0.5);
    p.hull = h;
  }
  if (options.threshold_offset_db != 0.0) {
    // Every test's threshold moved by the same factor (the Doppler bank's shift, doppler.hpp): 0 dB leaves the plan as it was.
    if (!std::isfinite(options.threshold_offset_db)) throw std::invalid_argument("plan_detector: threshold_offset_db is not finite");
    const double scale = std::pow(10.0, options.threshold_offset_db / 10.0);
    for (DetectorScale& s : p.scales) s.factor *= scale;
    if (p.hull.blocks > 0) p.hull.factor *= scale;
  }
  p.train_looks_per_cell = static_cast<double>(rows) * detect::equivalent_looks(detect::mean_power_weights(corr, samples_per_cell));

  // Range sidelobes of the compressed pulse, by whole cells between two cells' nearest edges.
  const bool swept = std::abs(w.f_stop - w.f_start) > 0.0;
  p.range_envelope.assign(static_cast<std::size_t>(n_cells + 1), 1.0);
  for (std::int64_t d = 2; d <= n_cells; ++d) {
    const double x = static_cast<double>(d - 1) * p.cell_m / p.resolution_m;
    p.range_envelope[static_cast<std::size_t>(d)] = x < 1.0 ? 1.0 : (swept ? std::min(1.0, 1.0 / (kPi * kPi * x * x)) : 1e-12);
  }
  if (options.pedestal_m > 0.0 && swept) {
    // The Doppler bank's pedestal (doppler.hpp): the mismatch delta spreads an echo over +-delta T, at the peak loss
    // sweep_mismatch(pi B T delta / c)^2; at x m that is delta = x / T, independent of T: sweep_mismatch(pi x / (2 res))^2.
    for (std::int64_t d = 2; d <= n_cells; ++d) {
      const double x = static_cast<double>(d - 1) * p.cell_m;
      if (x > options.pedestal_m) break;
      const double m = sweep_mismatch(kPi * x / (2.0 * p.resolution_m));
      p.range_envelope[static_cast<std::size_t>(d)] = std::max(p.range_envelope[static_cast<std::size_t>(d)], std::min(1.0, m * m));
    }
  }
  if (options.range_edge == RangeEdge::Pulse) {
    // RangeEdge::Pulse (opt-in): the compressed pulse's power envelope from the record's own replica, every quarter of a
    // map step, out to the pulse's own length in range (c T / 2: no overlap beyond) or kEdgeEnvelopeMaxM, whichever is
    // nearer; the larger of its two sides, then the largest from each offset outward (non-increasing).
    if (options.range_estimate != RangeEstimate::First) {
      throw std::invalid_argument("plan_detector: range_edge_correction pulse is a setting of range_estimate first");
    }
    p.range_edge = RangeEdge::Pulse;
    p.edge_step_m = 0.25 * step;
    const double reach = std::min(0.5 * c * w.duration + p.resolution_m, kEdgeEnvelopeMaxM);
    const auto n_edge = static_cast<std::int64_t>(std::ceil(reach / p.edge_step_m)) + 1;
    const std::vector<double> near = pulse_power(w, c, p.edge_step_m, n_edge, true), far = pulse_power(w, c, p.edge_step_m, n_edge, false);
    p.edge_envelope.assign(near.size(), 0.0);
    double top = 0.0;
    for (std::size_t j = near.size(); j-- > 0;) {
      top = std::max({top, near[j], far[j]});
      p.edge_envelope[j] = std::min(top, 1.0);
    }
    p.edge_scallop = p.edge_envelope.size() > 2 ? p.edge_envelope[2] : 1.0;      // half a map step off the peak
  }
  // Bearing sidelobes: the pattern of each line of hydrophones as the record has them (a dead board is a gap), with the
  // map's aperture window laid as the map lays it, averaged over the band (which fills the nulls) and over the lines
  // (their maps are added in power).
  std::vector<std::vector<std::int64_t>> use = lines;
  if (use.empty()) {
    use.emplace_back();
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(record.geometry.rx.size()); ++i) use[0].push_back(i);
  }
  const std::int64_t n_u = 2048;
  p.u_step = 2.0 / static_cast<double>(n_u);
  std::vector<double> pattern(static_cast<std::size_t>(n_u + 1), 0.0);
  const int n_f = 9;
  for (const std::vector<std::int64_t>& line : use) {
    const auto n_el = line.size();
    if (n_el == 0) throw std::invalid_argument("plan_detector: an empty line of hydrophones");
    const auto at = [&](std::size_t i) { return record.geometry.rx.at(static_cast<std::size_t>(line[i])).lever_arm; };
    Vec3d centre{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < n_el; ++i) centre = centre + at(i) / static_cast<double>(n_el);
    const Vec3d end = at(n_el - 1) - at(0);
    const Vec3d axis = n_el > 1 && dot(end, end) > 0.0 ? normalized(end) : Vec3d{1.0, 0.0, 0.0};
    std::vector<double> x_el(n_el), weight(n_el, 1.0);
    double lo = 1e300, hi = -1e300, w_sum = 0.0;
    for (std::size_t i = 0; i < n_el; ++i) {
      x_el[i] = dot(at(i) - centre, axis);
      lo = std::min(lo, x_el[i]);
      hi = std::max(hi, x_el[i]);
    }
    const double span = hi - lo, pitch = span / static_cast<double>(std::max<std::size_t>(n_el - 1, 1));
    for (std::size_t i = 0; i < n_el; ++i) {
      if (hann && span > 0.0) {
        const double cw = std::cos(kPi * x_el[i] / (span + pitch));
        weight[i] = cw * cw;
      }
      w_sum += weight[i];
    }
    for (std::int64_t iu = 0; iu <= n_u; ++iu) {
      const double u = p.u_step * static_cast<double>(iu);
      double acc = 0.0;
      for (int q = 0; q < n_f; ++q) {
        const double f = facts.f_low + (facts.f_high - facts.f_low) * (static_cast<double>(q) + 0.5) / n_f;
        std::complex<double> z(0.0, 0.0);
        for (std::size_t i = 0; i < n_el; ++i) z += weight[i] * std::polar(1.0, 2.0 * kPi * f / c * x_el[i] * u);
        acc += std::norm(z) / (w_sum * w_sum);
      }
      pattern[static_cast<std::size_t>(iu)] += acc / n_f / static_cast<double>(use.size());
    }
  }
  // Cells closer in bearing than half the half-power beamwidth are one echo's beam (a weak echo's beam can be flagged in
  // two pieces); never less than one step of the bearing grid, so touching cells always belong together.
  std::int64_t half = 1;
  while (half < n_u && pattern[static_cast<std::size_t>(half)] >= 0.5) ++half;
  p.merge_u = p.u_step * static_cast<double>(half);
  for (std::size_t b = 1; b < bearings.size(); ++b) p.merge_u = std::max(p.merge_u, std::abs(std::sin(bearings[b]) - std::sin(bearings[b - 1])));
  // The detection itself is the half-power part of the beam (and the cells next to it in range): the envelope is 1
  // there. Beyond, it is the beam's own skirt and then its sidelobe peaks (the largest value from here to one
  // beamwidth further out, so that the nulls between sidelobes are bridged), never below the floor. Two echoes at one
  // range are therefore two detections when their half-power beams are further apart than merge_u: more than one and
  // a half half-power beamwidths between them.
  const std::int64_t main = half;
  const auto lobe = std::max<std::int64_t>(std::llround(facts.beamwidth / p.u_step), 1);
  const double floor = std::pow(10.0, options.sidelobe_floor_db / 10.0);
  p.bearing_envelope.assign(pattern.size(), 1.0);
  double out_max = floor;
  for (std::int64_t iu = main; iu <= n_u; ++iu) {
    double top = 0.0;
    for (std::int64_t q = iu; q <= std::min(iu + lobe, n_u); ++q) top = std::max(top, pattern[static_cast<std::size_t>(q)]);
    p.bearing_envelope[static_cast<std::size_t>(iu)] = std::clamp(top, floor, 1.0);
    out_max = std::max(out_max, p.bearing_envelope[static_cast<std::size_t>(iu)]);
  }
  out_max = std::max(out_max, n_cells >= 2 ? p.range_envelope[2] : 0.0);
  p.source_ratio = p.scales[0].factor / (p.margin * std::min(out_max, 1.0));
  return p;
}

namespace {

double median(std::vector<double>& v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t h = v.size() / 2;
  return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

/// RangeEdge::Pulse: the range of the nearest arrival of a group that is not another's compressed pulse (detector.hpp
/// RangeEdge). `line`: (sample, power over background), sorted by sample, the strongest of the group's bearings at each.
/// NaN when no sample exceeds `factor` (the caller keeps the leading edge's own fallback). detect.py _pulse_edge_range is
/// the same arithmetic in the same order.
double pulse_edge_range(const std::vector<std::pair<std::int64_t, double>>& line, const std::vector<double>& fine_ranges,
                        std::int64_t fine_offset, double factor, const DetectorPlan& plan) {
  const auto at = [&](std::int64_t s) { return fine_ranges[static_cast<std::size_t>(fine_offset + s)]; };
  // The local peaks over the threshold, as the arrivals are found (a run of samples the group does not hold ends one).
  std::vector<std::size_t> peaks;
  for (std::size_t q = 0; q < line.size(); ++q) {
    const bool left = q > 0 && line[q - 1].first == line[q].first - 1, right = q + 1 < line.size() && line[q + 1].first == line[q].first + 1;
    if (line[q].second <= factor) continue;
    if ((left && line[q - 1].second >= line[q].second) || (right && line[q + 1].second > line[q].second)) continue;
    peaks.push_back(q);
  }
  if (peaks.empty()) return std::numeric_limits<double>::quiet_NaN();
  // Strongest first (ties: the nearer first). A peak no more than kEdgeNoise times what a stronger kept peak's pulse puts
  // at its offset (the envelope at the offset less one map step, for where each lies between samples; the kept peak's
  // own peak up to 1 / edge_scallop above its sample) is that peak's skirt or sidelobe.
  std::stable_sort(peaks.begin(), peaks.end(), [&](std::size_t a, std::size_t b) { return line[a].second > line[b].second; });
  const double slack = plan.step_m, h = plan.edge_step_m;
  const auto envelope = [&](double dx) {
    const double x = std::max(dx - slack, 0.0);
    const auto j = static_cast<std::size_t>(std::floor(x / h));
    return j < plan.edge_envelope.size() ? plan.edge_envelope[j] : 0.0;
  };
  std::vector<std::size_t> kept;
  const auto skirt = [&](std::size_t q) {
    for (std::size_t k : kept) {
      const double dx = std::abs(at(line[q].first) - at(line[k].first));
      if (line[q].second <= kEdgeNoise * line[k].second / plan.edge_scallop * envelope(dx)) return true;
    }
    return false;
  };
  std::size_t nearest = peaks.front();
  for (std::size_t q : peaks) {
    if (skirt(q)) continue;
    kept.push_back(q);
    if (line[q].first < line[nearest].first) nearest = q;
  }
  // An arrival that is no local peak (the direct path on the rising side of later, stronger paths a metre or two behind
  // it, in shallow water): two adjacent samples over the threshold before the nearest arrival's peak that no kept
  // peak's pulse explains. The range is then the first of them, the leading edge of that arrival.
  for (std::size_t q = 0; q + 1 < line.size() && line[q].first < line[nearest].first; ++q) {
    if (line[q].second <= factor || line[q + 1].first != line[q].first + 1 || line[q + 1].second <= factor) continue;
    if (!skirt(q) && !skirt(q + 1)) return at(line[q].first);
  }
  // Its range: the power-weighted mean of the group's samples within one range resolution of its peak sample.
  const double r0 = at(line[nearest].first);
  double w_sum = 0.0, r_sum = 0.0;
  for (const auto& v : line) {
    const double r = at(v.first);
    if (std::abs(r - r0) > plan.resolution_m) continue;
    w_sum += v.second;
    r_sum += v.second * r;
  }
  return w_sum > 0.0 ? r_sum / w_sum : r0;
}

// Training cells of each range cell (the same for every bearing): [j - guard - train, j - guard) and (j + guard, j + guard + train];
// the offset of their centroid from the cell, and what the estimate is worth in independent training cells.
struct BackgroundWindow {
  std::vector<std::int64_t> lo0, lo1, hi0, hi1;
  std::vector<double> offset;
  std::vector<double> so_inv_bias;
  bool sloped = false;
};

BackgroundWindow background_window(std::int64_t n_cells, std::int64_t guard, std::int64_t train, std::vector<double>& train_cells,
                                   CfarBackground mode = CfarBackground::Mean, double train_looks_per_cell = 1.0) {
  BackgroundWindow bw;
  train_cells.assign(static_cast<std::size_t>(n_cells), 1.0);
  bw.lo0.assign(static_cast<std::size_t>(n_cells), 0);
  bw.lo1 = bw.lo0;
  bw.hi0 = bw.lo0;
  bw.hi1 = bw.lo0;
  bw.offset.assign(static_cast<std::size_t>(n_cells), 0.0);     // of the training cells' centroid from the cell, cells
  if (mode == CfarBackground::SmallestOf) bw.so_inv_bias.assign(static_cast<std::size_t>(n_cells), 0.0);
  std::vector<std::int64_t>&lo0 = bw.lo0, &lo1 = bw.lo1, &hi0 = bw.hi0, &hi1 = bw.hi1;
  std::vector<double>& offset = bw.offset;
  const bool sloped = n_cells >= 2 * train && train >= 8;
  bw.sloped = sloped;
  const auto t = static_cast<double>(train);
  const std::int64_t min_half = std::max<std::int64_t>(1, train / 2);
  for (std::int64_t j = 0; j < n_cells; ++j) {
    const auto q = static_cast<std::size_t>(j);
    lo0[q] = std::clamp<std::int64_t>(j - guard - train, 0, n_cells);
    lo1[q] = std::clamp<std::int64_t>(j - guard, 0, n_cells);
    hi0[q] = std::clamp<std::int64_t>(j + guard + 1, 0, n_cells);
    hi1[q] = std::clamp<std::int64_t>(j + guard + 1 + train, 0, n_cells);
    const std::int64_t c_lo = lo1[q] - lo0[q], c_hi = hi1[q] - hi0[q];
    if (mode == CfarBackground::SmallestOf && c_lo >= min_half && c_hi >= min_half) {
      const auto n_min = static_cast<double>(std::min(c_lo, c_hi));
      train_cells[q] = n_min;
      bw.so_inv_bias[q] = 1.0 / smallest_of_mean_factor(n_min * train_looks_per_cell);
      continue;
    }
    const auto n_lo = static_cast<double>(c_lo), n_hi = static_cast<double>(c_hi);
    const double count = std::max(n_lo + n_hi, 1.0);
    const auto g = static_cast<double>(guard);
    if (sloped) offset[q] = (n_hi * (g + 0.5 * (n_hi + 1.0)) - n_lo * (g + 0.5 * (n_lo + 1.0))) / count;
    // What the slope costs: the two medians it is the ratio of (pi / 2 of a mean's variance each), and that one of
    // them shares its cells with the mean.
    const double r = std::abs(offset[q]) / t;
    train_cells[q] = 1.0 / (1.0 / count + (3.14159265358979323846 * r * r + 2.0 * r) / t);
  }
  return bw;
}

}  // namespace

void detector_background(const float* cell_mean, std::int64_t n_b, std::int64_t n_cells, std::int64_t guard, std::int64_t train,
                         std::vector<double>& background, std::vector<double>& train_cells,
                         CfarBackground mode, double train_looks_per_cell) {
  background.assign(static_cast<std::size_t>(n_b * n_cells), 0.0);
  const BackgroundWindow bw = background_window(n_cells, guard, train, train_cells, mode, train_looks_per_cell);
  const std::vector<std::int64_t>&lo0 = bw.lo0, &lo1 = bw.lo1, &hi0 = bw.hi0, &hi1 = bw.hi1;
  const std::vector<double>& offset = bw.offset;
  const std::vector<double>& so_inv_bias = bw.so_inv_bias;
  const bool sloped = bw.sloped;
  const auto t = static_cast<double>(train);
  std::vector<double> csum(static_cast<std::size_t>(n_cells + 1)), block;
  for (std::int64_t b = 0; b < n_b; ++b) {
    const float* row = cell_mean + b * n_cells;
    csum[0] = 0.0;
    for (std::int64_t j = 0; j < n_cells; ++j) csum[static_cast<std::size_t>(j + 1)] = csum[static_cast<std::size_t>(j)] + static_cast<double>(row[j]);
    double slope_near = 0.0, slope_far = 0.0;                             // d ln(power) / d cell, positive when it falls with range
    if (sloped) {
      const auto med = [&](std::int64_t first) {
        block.assign(row + first, row + first + train);
        return median(block);
      };
      const double a0 = med(0), a1 = med(train), z0 = med(n_cells - 2 * train), z1 = med(n_cells - train);
      if (a0 > 0.0 && a1 > 0.0) slope_near = std::log(a0 / a1) / t;
      if (z0 > 0.0 && z1 > 0.0) slope_far = std::log(z0 / z1) / t;
    }
    for (std::int64_t j = 0; j < n_cells; ++j) {
      const auto q = static_cast<std::size_t>(j);
      if (!so_inv_bias.empty() && so_inv_bias[q] > 0.0) {
        const double m_lo = (csum[static_cast<std::size_t>(lo1[q])] - csum[static_cast<std::size_t>(lo0[q])]) / static_cast<double>(lo1[q] - lo0[q]);
        const double m_hi = (csum[static_cast<std::size_t>(hi1[q])] - csum[static_cast<std::size_t>(hi0[q])]) / static_cast<double>(hi1[q] - hi0[q]);
        background[static_cast<std::size_t>(b * n_cells + j)] = std::min(m_lo, m_hi) * so_inv_bias[q];
        continue;
      }
      const std::int64_t count = std::max<std::int64_t>((lo1[q] - lo0[q]) + (hi1[q] - hi0[q]), 1);
      double mean = (csum[static_cast<std::size_t>(lo1[q])] - csum[static_cast<std::size_t>(lo0[q])] + csum[static_cast<std::size_t>(hi1[q])] -
                     csum[static_cast<std::size_t>(hi0[q])]) / static_cast<double>(count);
      // The training cells' centroid lies `offset` cells beyond the cell: the level there is exp(-slope offset) of the cell's.
      if (offset[q] != 0.0) mean *= std::exp(std::clamp((offset[q] > 0.0 ? slope_near : slope_far) * offset[q], -2.3, 2.3));
      background[static_cast<std::size_t>(b * n_cells + j)] = mean;
    }
  }
}

void detector_background_window(std::int64_t n_cells, std::int64_t guard, std::int64_t train, std::vector<double>& offset, bool& sloped) {
  std::vector<double> worth;
  BackgroundWindow bw = background_window(n_cells, guard, train, worth);
  offset = std::move(bw.offset);
  sloped = bw.sloped;
}

#if SONAR_HAVE_CUDA
// detector_cuda.cu: the kernels of detector_kernel.hpp on the device.
void multiscale_cells_cuda(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, const float* cell_mean, std::int64_t n_b,
                           std::int64_t n_cells, std::int64_t guard, std::int64_t train, bool sloped, const std::vector<double>& offset,
                           const std::vector<double>& threshold, const std::vector<std::int64_t>& cells, std::int64_t k,
                           std::int64_t m_blocks, std::int64_t bc, std::int64_t k_hi, std::int64_t hull_guard,
                           const std::vector<double>& hull_offset, const std::vector<double>& hull_thr,
                           const std::vector<double>& so_inv_bias, const std::vector<double>& hull_so_inv_bias,
                           double* level, float* background, float* peak, unsigned char* flag,
                           float* hull_stat, float* hull_equiv, int device);
bool multiscale_cells_cuda_resident(const SweepBankDeviceMaps& dm, std::int64_t fine_stride, std::int64_t fine_offset, std::int64_t n_b,
                                    std::int64_t n_cells, std::int64_t guard, std::int64_t train, bool sloped, const std::vector<double>& offset,
                                    const std::vector<double>& threshold, const std::vector<std::int64_t>& cells, std::int64_t k,
                                    std::int64_t m_blocks, std::int64_t bc, std::int64_t k_hi, std::int64_t hull_guard,
                                    const std::vector<double>& hull_offset, const std::vector<double>& hull_thr,
                                    const std::vector<double>& so_inv_bias, const std::vector<double>& hull_so_inv_bias,
                                    bool use_given_level, double* level, float* background, float* peak, unsigned char* flag,
                                    float* hull_stat, float* hull_equiv, int device);
#endif

namespace {

// Each test's threshold over the background by range cell, [n_scales * n_cells] (multiscale_detect's thr[s][j]), and the
// background window's geometry.
BackgroundWindow cell_thresholds(const DetectorPlan& plan, std::int64_t n_cells, std::int64_t guard, std::int64_t train,
                                 std::vector<double>& threshold, std::vector<std::int64_t>& cells) {
  std::vector<double> worth;
  BackgroundWindow bw = background_window(n_cells, guard, train, worth, plan.background, plan.train_looks_per_cell);
  threshold.assign(plan.scales.size() * static_cast<std::size_t>(n_cells), 0.0);
  cells.clear();
  for (std::size_t s = 0; s < plan.scales.size(); ++s) {
    cells.push_back(plan.scales[s].cells);
    for (std::int64_t j = 0; j < n_cells; ++j) {
      threshold[s * static_cast<std::size_t>(n_cells) + static_cast<std::size_t>(j)] = plan.threshold(s, worth[static_cast<std::size_t>(j)]);
    }
  }
  return bw;
}

std::int64_t effective_hull_guard(std::int64_t n_cells, std::int64_t guard, const DetectorPlan& plan) {
  if (plan.hull.blocks <= 0) return guard;
  const std::int64_t w_cells = plan.hull.blocks * plan.hull.block_cells;
  const std::int64_t cap = std::max<std::int64_t>((w_cells + 1) / 2, n_cells / 2 - 2);
  return std::max(guard, std::min(plan.hull.guard_cells, cap));
}

BackgroundWindow hull_thresholds(const DetectorPlan& plan, std::int64_t n_cells, std::int64_t hull_guard, std::int64_t train,
                                 std::vector<double>& hull_thr) {
  std::vector<double> worth;
  BackgroundWindow bw = background_window(n_cells, hull_guard, train, worth, plan.background, plan.train_looks_per_cell);
  hull_thr.assign(static_cast<std::size_t>(n_cells), 0.0);
  for (std::int64_t j = 0; j < n_cells; ++j) {
    hull_thr[static_cast<std::size_t>(j)] = plan.hull_threshold(worth[static_cast<std::size_t>(j)]);
  }
  return bw;
}

}  // namespace

void multiscale_cells_kernels_on_host(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, const float* cell_mean,
                                      std::int64_t n_b, std::int64_t n_cells, std::int64_t guard, std::int64_t train,
                                      const DetectorPlan& plan, DetectorCells& out, const double* given_level) {
  check_plan(plan);
  std::vector<double> threshold;
  std::vector<std::int64_t> cells;
  const BackgroundWindow bw = cell_thresholds(plan, n_cells, guard, train, threshold, cells);
  const auto n = static_cast<std::size_t>(n_b * n_cells);
  out.level.assign(n, 0.0);
  out.background.assign(n, 0.0F);
  out.peak.assign(n, 0.0F);
  out.flag.assign(n, 0);
  if (given_level != nullptr) {
    std::vector<double> csum(cells.size() > 1 ? static_cast<std::size_t>(n_b * (n_cells + 1)) : 0U), slope(cells.size() > 1 ? static_cast<std::size_t>(2 * n_b) : 0U);
    if (cells.size() > 1) parallel_for_host(n_b, DetectorRowKernel{cell_mean, nullptr, csum.data(), slope.data(), n_cells, train, false});
    parallel_for_host(n_b * n_cells, DetectorGivenCellKernel{fine, fine_stride, fine_offset, csum.data(), given_level, threshold.data(),
                                                             cells.data(), static_cast<std::int64_t>(cells.size()), n_cells,
                                                             plan.samples_per_cell, out.level.data(), out.background.data(), out.peak.data(),
                                                             out.flag.data()});
    if (plan.hull.blocks > 0) {
      const std::int64_t m_blocks = plan.hull.blocks, bc = plan.hull.block_cells, k_hi = plan.hull.highlights;
      const std::int64_t h_guard = effective_hull_guard(n_cells, guard, plan);
      std::vector<double> hull_thr;
      (void)hull_thresholds(plan, n_cells, h_guard, train, hull_thr);
      std::vector<double> h_scratch((k_hi > 64 && k_hi < m_blocks) ? n * static_cast<std::size_t>(k_hi) : 0U);
      out.hull_stat.assign(n, 0.0F);
      out.hull_equiv.assign(n, 0.0F);
      parallel_for_host(n_b * n_cells, DetectorHullKernel{nullptr, nullptr, given_level, out.peak.data(), nullptr, threshold.data(), hull_thr.data(),
                                                          h_scratch.data(), n_cells, m_blocks, bc, k_hi, h_guard, train, out.flag.data(),
                                                          out.hull_stat.data(), out.hull_equiv.data()});
    } else {
      out.hull_stat.clear();
      out.hull_equiv.clear();
    }
    return;
  }
  std::vector<double> scratch(bw.sloped ? static_cast<std::size_t>(n_b * 4 * train) : 0U), median(static_cast<std::size_t>(4 * n_b), 0.0);
  std::vector<double> csum(static_cast<std::size_t>(n_b * (n_cells + 1))), slope(static_cast<std::size_t>(2 * n_b));
  if (bw.sloped) parallel_for_host(4 * n_b, DetectorMedianKernel{cell_mean, scratch.data(), median.data(), n_cells, train});
  parallel_for_host(n_b, DetectorRowKernel{cell_mean, median.data(), csum.data(), slope.data(), n_cells, train, bw.sloped});
  const double* so_ptr = bw.so_inv_bias.empty() ? nullptr : bw.so_inv_bias.data();
  parallel_for_host(n_b * n_cells, DetectorCellKernel{fine, fine_stride, fine_offset, csum.data(), slope.data(), bw.offset.data(), threshold.data(),
                                                      cells.data(), static_cast<std::int64_t>(cells.size()), n_cells, plan.samples_per_cell, guard,
                                                      train, out.level.data(), out.background.data(), out.peak.data(), out.flag.data(), so_ptr});
  if (plan.hull.blocks > 0) {
    const std::int64_t m_blocks = plan.hull.blocks, bc = plan.hull.block_cells, k_hi = plan.hull.highlights;
    const std::int64_t h_guard = effective_hull_guard(n_cells, guard, plan);
    std::vector<double> hull_thr;
    const BackgroundWindow hbw = hull_thresholds(plan, n_cells, h_guard, train, hull_thr);
    std::vector<double> h_scratch((k_hi > 64 && k_hi < m_blocks) ? n * static_cast<std::size_t>(k_hi) : 0U);
    out.hull_stat.assign(n, 0.0F);
    out.hull_equiv.assign(n, 0.0F);
    const double* h_so_ptr = hbw.so_inv_bias.empty() ? nullptr : hbw.so_inv_bias.data();
    parallel_for_host(n_b * n_cells, DetectorHullKernel{csum.data(), slope.data(), nullptr, out.peak.data(), hbw.offset.data(), threshold.data(), hull_thr.data(),
                                                        h_scratch.data(), n_cells, m_blocks, bc, k_hi, h_guard, train, out.flag.data(),
                                                        out.hull_stat.data(), out.hull_equiv.data(), h_so_ptr});
  } else {
    out.hull_stat.clear();
    out.hull_equiv.clear();
  }
}

void multiscale_cells(Backend backend, const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, const float* cell_mean,
                      std::int64_t n_b, std::int64_t n_cells, std::int64_t guard, std::int64_t train, const DetectorPlan& plan,
                      DetectorCells& out, int device, const double* given_level, const SweepBankDeviceMaps* device_maps) {
  (void)device;       // used by the CUDA backend only
  (void)device_maps;  // used by the CUDA backend only
  check_plan(plan);
  if (backend == Backend::Cuda && (given_level == nullptr || device_maps != nullptr)) {
#if SONAR_HAVE_CUDA
    std::vector<double> threshold;
    std::vector<std::int64_t> cells;
    const BackgroundWindow bw = cell_thresholds(plan, n_cells, guard, train, threshold, cells);
    const auto n = static_cast<std::size_t>(n_b * n_cells);
    out.level.assign(out.with_level ? n : 0U, 0.0);
    out.background.assign(n, 0.0F);
    out.peak.assign(n, 0.0F);
    out.flag.assign(n, 0);
    std::vector<double> hull_offset, hull_thr, hull_so_inv_bias;
    const std::int64_t m_blocks = plan.hull.blocks, bc = plan.hull.block_cells, k_hi = plan.hull.highlights;
    const std::int64_t h_guard = effective_hull_guard(n_cells, guard, plan);
    if (m_blocks > 0) {
      BackgroundWindow hbw = hull_thresholds(plan, n_cells, h_guard, train, hull_thr);
      hull_offset = std::move(hbw.offset);
      hull_so_inv_bias = std::move(hbw.so_inv_bias);
      out.hull_stat.assign(n, 0.0F);
      out.hull_equiv.assign(n, 0.0F);
    } else {
      out.hull_stat.clear();
      out.hull_equiv.clear();
    }
    float* hull_stat_ptr = m_blocks > 0 ? out.hull_stat.data() : nullptr;
    float* hull_equiv_ptr = m_blocks > 0 ? out.hull_equiv.data() : nullptr;
    if (device_maps != nullptr &&
        multiscale_cells_cuda_resident(*device_maps, fine_stride, fine_offset, n_b, n_cells, guard, train, bw.sloped, bw.offset,
                                       threshold, cells, plan.samples_per_cell, m_blocks, bc, k_hi, h_guard, hull_offset, hull_thr,
                                       bw.so_inv_bias, hull_so_inv_bias,
                                       given_level != nullptr, out.with_level ? out.level.data() : nullptr, out.background.data(),
                                       out.peak.data(), out.flag.data(), hull_stat_ptr, hull_equiv_ptr, device)) {
      ++doppler_profile_accumulator().detector_resident_calls;
      return;
    }
    if (given_level == nullptr) {
      multiscale_cells_cuda(fine, fine_stride, fine_offset, cell_mean, n_b, n_cells, guard, train, bw.sloped, bw.offset, threshold, cells,
                            plan.samples_per_cell, m_blocks, bc, k_hi, h_guard, hull_offset, hull_thr,
                            bw.so_inv_bias, hull_so_inv_bias,
                            out.with_level ? out.level.data() : nullptr, out.background.data(), out.peak.data(),
                            out.flag.data(), hull_stat_ptr, hull_equiv_ptr, device);
      return;
    }
#else
    throw std::runtime_error("multiscale_cells: built without the CUDA backend");
#endif
  }
  if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    std::vector<double> threshold;
    std::vector<std::int64_t> cells;
    const BackgroundWindow bw = cell_thresholds(plan, n_cells, guard, train, threshold, cells);
    const auto n = static_cast<std::size_t>(n_b * n_cells);
    out.level.assign(out.with_level ? n : 0U, 0.0);
    out.background.assign(n, 0.0F);
    out.peak.assign(n, 0.0F);
    out.flag.assign(n, 0);
    std::vector<double> hull_offset, hull_thr, hull_so_inv_bias;
    const std::int64_t m_blocks = plan.hull.blocks, bc = plan.hull.block_cells, k_hi = plan.hull.highlights;
    const std::int64_t h_guard = effective_hull_guard(n_cells, guard, plan);
    if (m_blocks > 0) {
      BackgroundWindow hbw = hull_thresholds(plan, n_cells, h_guard, train, hull_thr);
      hull_offset = std::move(hbw.offset);
      hull_so_inv_bias = std::move(hbw.so_inv_bias);
      out.hull_stat.assign(n, 0.0F);
      out.hull_equiv.assign(n, 0.0F);
    } else {
      out.hull_stat.clear();
      out.hull_equiv.clear();
    }
    float* hull_stat_ptr = m_blocks > 0 ? out.hull_stat.data() : nullptr;
    float* hull_equiv_ptr = m_blocks > 0 ? out.hull_equiv.data() : nullptr;
    if (device_maps != nullptr &&
        multiscale_cells_metal_resident(*device_maps, fine_stride, fine_offset, n_b, n_cells, guard, train, bw.sloped, bw.offset,
                                        threshold, cells, plan.samples_per_cell, m_blocks, bc, k_hi, h_guard, hull_offset, hull_thr,
                                        bw.so_inv_bias, hull_so_inv_bias,
                                        given_level != nullptr, out.with_level ? out.level.data() : nullptr, out.background.data(),
                                        out.peak.data(), out.flag.data(), hull_stat_ptr, hull_equiv_ptr, device)) {
      ++doppler_profile_accumulator().detector_resident_calls;
      return;
    }
    multiscale_cells_metal(fine, fine_stride, fine_offset, cell_mean, n_b, n_cells, guard, train, bw.sloped, bw.offset, threshold, cells,
                           plan.samples_per_cell, m_blocks, bc, k_hi, h_guard, hull_offset, hull_thr,
                           bw.so_inv_bias, hull_so_inv_bias, given_level,
                           out.with_level ? out.level.data() : nullptr, out.background.data(), out.peak.data(),
                           out.flag.data(), hull_stat_ptr, hull_equiv_ptr, device);
    return;
#else
    throw std::runtime_error("Metal backend is not compiled in this build (SONAR_HAVE_METAL=OFF)");
#endif
  }
  // The reference.
  const std::int64_t k = plan.samples_per_cell;
  const auto n = static_cast<std::size_t>(n_b * n_cells);
  std::vector<double>& level = out.level;
  std::vector<double> worth;
  detector_background(cell_mean, n_b, n_cells, guard, train, level, worth, plan.background, plan.train_looks_per_cell);
  if (given_level != nullptr) std::copy_n(given_level, static_cast<std::size_t>(n_b * n_cells), level.begin());   // the Doppler bank's (cfar)
  std::vector<float>& background = out.background;
  background.assign(n, 0.0F);
  std::vector<float>& peak = out.peak;
  peak.assign(n, 0.0F);
  std::vector<unsigned char>& flag = out.flag;
  flag.assign(n, 0);
  std::vector<std::vector<double>> thr(plan.scales.size(), std::vector<double>(static_cast<std::size_t>(n_cells)));
  for (std::int64_t j = 0; j < n_cells; ++j) {
    for (std::size_t s = 0; s < plan.scales.size(); ++s) thr[s][static_cast<std::size_t>(j)] = plan.threshold(s, worth[static_cast<std::size_t>(j)]);
  }
  const bool with_hull = plan.hull.blocks > 0;
  std::vector<double> hull_level, hull_worth, hull_thr;
  if (with_hull) {
    const std::int64_t h_guard = effective_hull_guard(n_cells, guard, plan);
    detector_background(cell_mean, n_b, n_cells, h_guard, train, hull_level, hull_worth, plan.background, plan.train_looks_per_cell);
    if (given_level != nullptr) std::copy_n(given_level, n, hull_level.begin());
    hull_thr.resize(static_cast<std::size_t>(n_cells));
    for (std::int64_t j = 0; j < n_cells; ++j) hull_thr[static_cast<std::size_t>(j)] = plan.hull_threshold(hull_worth[static_cast<std::size_t>(j)]);
    out.hull_stat.assign(n, 0.0F);
    out.hull_equiv.assign(n, 0.0F);
  } else {
    out.hull_stat.clear();
    out.hull_equiv.clear();
  }
  std::vector<double> csum(static_cast<std::size_t>(n_cells + 1)), top_buf;
  if (with_hull) top_buf.resize(static_cast<std::size_t>(plan.hull.highlights));
  for (std::int64_t b = 0; b < n_b; ++b) {
    const float* row = cell_mean + b * n_cells;
    const float* fine_row = fine + b * fine_stride + fine_offset;
    csum[0] = 0.0;
    for (std::int64_t j = 0; j < n_cells; ++j) {
      csum[static_cast<std::size_t>(j + 1)] = csum[static_cast<std::size_t>(j)] + static_cast<double>(row[j]);
      float top = 0.0F;
      for (std::int64_t s = 0; s < k; ++s) top = std::max(top, fine_row[j * k + s]);
      peak[static_cast<std::size_t>(b * n_cells + j)] = top;
    }
    const float* p_row = peak.data() + b * n_cells;
    for (std::int64_t j = 0; j < n_cells; ++j) {
      const auto q = static_cast<std::size_t>(j);
      const auto i = static_cast<std::size_t>(b * n_cells + j);
      const double mean = level[i];
      background[i] = static_cast<float>(mean);
      const float top = p_row[j];
      const double floor = std::max(mean, 1e-300);
      bool hit = static_cast<double>(top) > thr[0][q] * floor;
      for (std::size_t s = 1; s < plan.scales.size() && !hit; ++s) {
        const std::int64_t m = plan.scales[s].cells, a = j - (m - 1) / 2, e = a + m;
        if (a < 0 || e > n_cells) continue;
        hit = (csum[static_cast<std::size_t>(e)] - csum[static_cast<std::size_t>(a)]) / static_cast<double>(m) > thr[s][q] * floor;
      }
      flag[i] = hit ? 1 : 0;
      if (with_hull) {
        const std::int64_t m_blocks = plan.hull.blocks, bc = plan.hull.block_cells, k_hi = plan.hull.highlights;
        const std::int64_t w_cells = m_blocks * bc;
        const std::int64_t a = j - (w_cells - 1) / 2, e = a + w_cells;
        if (a < 0 || e > n_cells) {
          out.hull_stat[i] = 0.0F;
          out.hull_equiv[i] = 0.0F;
          continue;
        }
        const double floor_h = std::max(hull_level[i], 1e-300);
        double stat = 0.0;
        if (k_hi >= m_blocks) {
          double sum = 0.0;
          for (std::int64_t m = 0; m < m_blocks; ++m) {
            float bp = 0.0F;
            for (std::int64_t c_off = 0; c_off < bc; ++c_off) bp = std::max(bp, p_row[a + m * bc + c_off]);
            sum += static_cast<double>(bp);
          }
          stat = sum / static_cast<double>(m_blocks);
        } else {
          std::fill(top_buf.begin(), top_buf.end(), -1.0);
          for (std::int64_t m = 0; m < m_blocks; ++m) {
            float bp = 0.0F;
            for (std::int64_t c_off = 0; c_off < bc; ++c_off) bp = std::max(bp, p_row[a + m * bc + c_off]);
            const double bm = static_cast<double>(bp);
            if (bm <= top_buf[static_cast<std::size_t>(k_hi - 1)]) continue;
            std::int64_t p = k_hi - 1;
            while (p > 0 && top_buf[static_cast<std::size_t>(p - 1)] < bm) {
              top_buf[static_cast<std::size_t>(p)] = top_buf[static_cast<std::size_t>(p - 1)];
              --p;
            }
            top_buf[static_cast<std::size_t>(p)] = bm;
          }
          double sum = 0.0;
          for (std::int64_t r = 0; r < k_hi; ++r) sum += top_buf[static_cast<std::size_t>(r)];
          stat = sum / static_cast<double>(k_hi);
        }
        out.hull_stat[i] = static_cast<float>(stat);
        if (stat > hull_thr[q] * floor_h) {
          const double denom = std::max(hull_thr[q] - 1.0, 1e-6);
          out.hull_equiv[i] = static_cast<float>(1.0 + (thr[0][q] - 1.0) * ((stat / floor_h - 1.0) / denom));
          if (!flag[i]) flag[i] = 2;
        } else {
          out.hull_equiv[i] = 0.0F;
        }
      }
    }
  }
}

std::vector<Detection> multiscale_detect(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, const float* cell_mean,
                                         std::int64_t n_b, std::int64_t n_cells, const std::vector<double>& fine_ranges,
                                         const std::vector<double>& cell_ranges, const std::vector<double>& bearings,
                                         std::int64_t guard, std::int64_t train, const DetectorPlan& plan, std::vector<float>& background,
                                         Backend backend, int device, const double* given_level,
                                         const SweepBankDeviceMaps* device_maps) {
  DetectorCells statistic;
  statistic.with_level = false;
  multiscale_cells(backend, fine, fine_stride, fine_offset, cell_mean, n_b, n_cells, guard, train, plan, statistic, device, given_level,
                   device_maps);
  return multiscale_group(fine, fine_stride, fine_offset, n_b, n_cells, fine_ranges, cell_ranges, bearings, plan, statistic, background);
}

std::vector<Detection> multiscale_group(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset, std::int64_t n_b,
                                        std::int64_t n_cells, const std::vector<double>& fine_ranges, const std::vector<double>& cell_ranges,
                                        const std::vector<double>& bearings, const DetectorPlan& plan, DetectorCells& statistic,
                                        std::vector<float>& background, const BearingResponse& response) {
  // The arrivals and the leading edge are held to the single-sample threshold (sonar-d99: never another scale's).
  const double sample_factor = plan.sample_factor();
  const std::int64_t k = plan.samples_per_cell;
  const auto n = static_cast<std::size_t>(n_b * n_cells);
  background = statistic.background;
  const std::vector<float>& peak = statistic.peak;
  std::vector<unsigned char>& flag = statistic.flag;
  const bool with_hull = plan.hull.blocks > 0 && statistic.hull_stat.size() == n && statistic.hull_equiv.size() == n;
  const double src_ratio =
      with_hull ? std::min(plan.source_ratio, plan.source_ratio * (plan.hull.factor / plan.scales[0].factor)) : plan.source_ratio;

  // Cells that a stronger cell's sidelobes explain are dropped, strongest source first.
  std::vector<std::int64_t> flagged, sources;
  for (std::int64_t i = 0; i < n_b * n_cells; ++i) {
    if (!flag[static_cast<std::size_t>(i)]) continue;
    flagged.push_back(i);
    if (static_cast<double>(peak[static_cast<std::size_t>(i)]) >= src_ratio * static_cast<double>(background[static_cast<std::size_t>(i)])) sources.push_back(i);
  }
  std::stable_sort(sources.begin(), sources.end(), [&](std::int64_t a, std::int64_t b) { return peak[static_cast<std::size_t>(a)] > peak[static_cast<std::size_t>(b)]; });
  std::vector<double> sin_b(bearings.size());
  for (std::size_t b = 0; b < bearings.size(); ++b) sin_b[b] = std::sin(bearings[b]);
  const auto n_env = static_cast<std::int64_t>(plan.bearing_envelope.size());
  const std::int64_t hull_half = with_hull ? (plan.hull.blocks * plan.hull.block_cells) / 2 : 0;
  // A cell inside the core of a stronger source (its half-power beam, the next range cell) is that source's own: it is
  // not dropped by another source's sidelobe rule. Without this every strong cell of one echo ate into the others'
  // side of the beam and the group, and its bearing, came out lopsided. It is still a source itself: a second arrival a
  // cell behind the first has sidelobes of its own.
  std::vector<unsigned char> owned(n, 0);
  for (std::int64_t src : sources) {
    if (!flag[static_cast<std::size_t>(src)]) continue;
    const std::int64_t b0 = src / n_cells, j0 = src % n_cells;
    const double p0 = static_cast<double>(peak[static_cast<std::size_t>(src)]);
    for (std::int64_t i : flagged) {
      if (!flag[static_cast<std::size_t>(i)] || i == src) continue;
      const double pq = static_cast<double>(peak[static_cast<std::size_t>(i)]);
      if (pq >= p0) continue;
      const std::int64_t b = i / n_cells, j = i % n_cells;
      const double du = std::abs(sin_b[static_cast<std::size_t>(b)] - sin_b[static_cast<std::size_t>(b0)]);
      const double e_b = plan.bearing_envelope[static_cast<std::size_t>(std::min<std::int64_t>(std::llround(du / plan.u_step), n_env - 1))];
      // Off the source's bearing its energy is spread in range by the array's own length: that many cells are let off.
      const std::int64_t smear = static_cast<std::int64_t>(std::floor(0.25 * plan.aperture_m * du / plan.cell_m + 0.5));   // whole cells, to the nearest
      const std::int64_t dc = std::max<std::int64_t>(std::abs(j - j0) - smear, 0);
      const double e_r = plan.range_envelope[static_cast<std::size_t>(std::min<std::int64_t>(dc, n_cells))];
      if (e_r >= 1.0 && e_b >= 1.0) {                                // inside the core: part of this detection
        owned[static_cast<std::size_t>(i)] = 1;
        continue;
      }
      if (owned[static_cast<std::size_t>(i)]) continue;
      // The adaptive beams' own response to the source's bearing at this cell's range, where it could decide (sonar-gw0o).
      const auto adaptive = [&](double e) {
        return response ? std::max(e, response(b0, j)[static_cast<std::size_t>(b)]) : e;
      };
      if (with_hull && flag[static_cast<std::size_t>(i)] == 2) {
        const std::int64_t dc_h = std::max<std::int64_t>(std::abs(j - j0) - smear - hull_half, 0);
        if (e_b < 1.0 || dc_h >= 2) {
          const double e_rh = plan.range_envelope[static_cast<std::size_t>(std::min<std::int64_t>(dc_h, n_cells))];
          const double hq = static_cast<double>(statistic.hull_stat[static_cast<std::size_t>(i)]);
          const double e_bs = response && hq <= plan.margin * e_rh * p0 ? adaptive(e_b) : e_b;
          if (hq <= plan.margin * e_rh * e_bs * p0) flag[static_cast<std::size_t>(i)] = 0;
        }
      } else {
        const double e_bs = response && pq <= plan.margin * e_r * p0 ? adaptive(e_b) : e_b;
        if (pq <= plan.margin * e_r * e_bs * p0) flag[static_cast<std::size_t>(i)] = 0;
      }
    }
  }

  const std::int64_t reach = plan.merge_cells + 1;
  std::vector<float> cell_hull_equiv;
  if (with_hull) {
    cell_hull_equiv.assign(n, 0.0F);
    const std::int64_t m_blocks = plan.hull.blocks, bc = plan.hull.block_cells, k_hi = plan.hull.highlights;
    const std::int64_t w_cells = m_blocks * bc;
    std::vector<unsigned char> orig_flag1(static_cast<std::size_t>(n_cells), 0);
    std::vector<std::int64_t> hull_js;
    std::vector<double> bm(static_cast<std::size_t>(m_blocks)), other_bm;
    std::vector<std::int64_t> order(static_cast<std::size_t>(m_blocks));
    for (std::int64_t b = 0; b < n_b; ++b) {
      hull_js.clear();
      for (std::int64_t c = 0; c < n_cells; ++c) {
        const auto idx = static_cast<std::size_t>(b * n_cells + c);
        const unsigned char f = flag[idx];
        orig_flag1[static_cast<std::size_t>(c)] = f == 1 ? 1 : 0;
        if (f != 0 && statistic.hull_equiv[idx] > 0.0F) hull_js.push_back(c);
        if (f == 2) flag[idx] = 0;
      }
      if (hull_js.empty()) continue;
      std::size_t pos = 0;
      while (pos < hull_js.size()) {
        std::size_t end_pos = pos + 1;
        while (end_pos < hull_js.size() && hull_js[end_pos] - hull_js[end_pos - 1] <= reach) ++end_pos;
        std::int64_t j_best = hull_js[pos];
        float eq_best = statistic.hull_equiv[static_cast<std::size_t>(b * n_cells + j_best)];
        for (std::size_t u = pos; u < end_pos; ++u) {
          const std::int64_t j = hull_js[u];
          const float eq = statistic.hull_equiv[static_cast<std::size_t>(b * n_cells + j)];
          if (eq > eq_best) {
            eq_best = eq;
            j_best = j;
          }
        }
        pos = end_pos;
        const std::int64_t a_best = j_best - (w_cells - 1) / 2;
        if (a_best < 0 || a_best + w_cells > n_cells) continue;
        bool any_flag1 = false;
        std::int64_t c_peak = a_best;
        double p_max = -1.0;
        for (std::int64_t c = a_best; c < a_best + w_cells; ++c) {
          if (orig_flag1[static_cast<std::size_t>(c)]) any_flag1 = true;
          const double pc = static_cast<double>(peak[static_cast<std::size_t>(b * n_cells + c)]);
          if (pc > p_max) {
            p_max = pc;
            c_peak = c;
          }
        }
        const double bg_best = std::max(static_cast<double>(background[static_cast<std::size_t>(b * n_cells + j_best)]), 1e-300);
        const bool peak_is_source = p_max >= src_ratio * bg_best;
        other_bm.clear();
        for (std::int64_t m = 0; m < m_blocks; ++m) {
          double bp = 0.0;
          std::int64_t d_min = n_cells;
          for (std::int64_t c = a_best + m * bc; c < a_best + (m + 1) * bc; ++c) {
            d_min = std::min(d_min, std::abs(c - c_peak));
            bp = std::max(bp, static_cast<double>(peak[static_cast<std::size_t>(b * n_cells + c)]));
          }
          bm[static_cast<std::size_t>(m)] = bp;
          order[static_cast<std::size_t>(m)] = m;
          if (d_min <= 1) continue;
          if (peak_is_source && bm[static_cast<std::size_t>(m)] <= plan.margin * plan.range_envelope[static_cast<std::size_t>(d_min)] * p_max) {
            continue;
          }
          other_bm.push_back(bm[static_cast<std::size_t>(m)]);
        }
        if (any_flag1 && k_hi > 1) {
          if (other_bm.empty()) continue;
          std::sort(other_bm.begin(), other_bm.end(), std::greater<double>());
          const std::size_t take = std::min<std::size_t>(other_bm.size(), static_cast<std::size_t>(k_hi - 1));
          double osum = 0.0;
          for (std::size_t r = 0; r < take; ++r) osum += other_bm[r];
          if (osum / static_cast<double>(take) <= 0.8 * plan.hull.factor * bg_best) continue;
        }
        std::stable_sort(order.begin(), order.end(), [&](std::int64_t x, std::int64_t y) {
          return bm[static_cast<std::size_t>(x)] > bm[static_cast<std::size_t>(y)];
        });
        const double max_bm = bm[static_cast<std::size_t>(order[0])];
        const double cut = std::min(std::max(0.5 * plan.hull.factor * bg_best, 0.25 * max_bm), 0.999999 * max_bm);
        for (std::int64_t r = 0; r < k_hi; ++r) {
          const std::int64_t m = order[static_cast<std::size_t>(r)];
          if (bm[static_cast<std::size_t>(m)] <= cut) continue;
          for (std::int64_t c = a_best + m * bc; c < a_best + (m + 1) * bc; ++c) {
            const auto idx = static_cast<std::size_t>(b * n_cells + c);
            flag[idx] = 1;
            cell_hull_equiv[idx] = std::max(cell_hull_equiv[idx], eq_best);
          }
        }
      }
    }
    flagged.clear();
    for (std::int64_t i = 0; i < n_b * n_cells; ++i) {
      if (flag[static_cast<std::size_t>(i)]) flagged.push_back(i);
    }
  }

  // One detection per group of flagged cells that belong together: no further apart than merge_cells + 1 in range and
  // merge_u in sin(bearing). Touching cells (diagonals included) always are.
  std::vector<std::int64_t> b_lo(static_cast<std::size_t>(n_b)), b_hi(b_lo);
  for (std::int64_t b = 0; b < n_b; ++b) {
    std::int64_t lo = b, hi = b;
    while (lo > 0 && std::abs(sin_b[static_cast<std::size_t>(lo - 1)] - sin_b[static_cast<std::size_t>(b)]) <= plan.merge_u + 1e-12) --lo;
    while (hi < n_b - 1 && std::abs(sin_b[static_cast<std::size_t>(hi + 1)] - sin_b[static_cast<std::size_t>(b)]) <= plan.merge_u + 1e-12) ++hi;
    b_lo[static_cast<std::size_t>(b)] = lo;
    b_hi[static_cast<std::size_t>(b)] = hi;
  }
  std::vector<std::vector<std::int64_t>> groups;
  std::vector<unsigned char> seen(n, 0);
  std::vector<std::int64_t> stack;
  for (std::int64_t start : flagged) {
    if (!flag[static_cast<std::size_t>(start)] || seen[static_cast<std::size_t>(start)]) continue;
    std::vector<std::int64_t> comp;
    stack.assign(1, start);
    seen[static_cast<std::size_t>(start)] = 1;
    while (!stack.empty()) {
      const std::int64_t i = stack.back();
      stack.pop_back();
      comp.push_back(i);
      const std::int64_t row = i / n_cells, col = i % n_cells;
      for (std::int64_t r2 = b_lo[static_cast<std::size_t>(row)]; r2 <= b_hi[static_cast<std::size_t>(row)]; ++r2) {
        for (std::int64_t c2 = std::max<std::int64_t>(col - reach, 0); c2 <= std::min(col + reach, n_cells - 1); ++c2) {
          const std::int64_t j = r2 * n_cells + c2;
          if (flag[static_cast<std::size_t>(j)] && !seen[static_cast<std::size_t>(j)]) {
            seen[static_cast<std::size_t>(j)] = 1;
            stack.push_back(j);
          }
        }
      }
    }
    groups.push_back(std::move(comp));
  }

  // Opt-in causal multipath-tail merge (sonar-lmxz; plan.tail_span_m > 0): a weaker later component within tail_span_m
  // behind an earlier stronger component's first_range on the same beam (within merge_u in sin(bearing)), at least
  // tail_decay_db weaker, and with no unabsorbed component between them on that beam, is absorbed into the stronger
  // component. When tail_span_m == 0 (the default), `groups` and each component's DFS order are untouched (bit-for-bit).
  if (plan.tail_span_m > 0.0 && groups.size() > 1) {
    const std::size_t G = groups.size();
    std::vector<double> first_r(G, 1e300), best_ratio(G, -1.0), peak_sin(G, 0.0);
    for (std::size_t g = 0; g < G; ++g) {
      std::int64_t best_cell = -1;
      for (std::int64_t i : groups[g]) {
        const std::int64_t row = i / n_cells, col = i % n_cells;
        first_r[g] = std::min(first_r[g], cell_ranges[static_cast<std::size_t>(col)]);
        double r = static_cast<double>(peak[static_cast<std::size_t>(i)]) /
                   std::max(static_cast<double>(background[static_cast<std::size_t>(i)]), 1e-300);
        if (with_hull) r = std::max(r, static_cast<double>(cell_hull_equiv[static_cast<std::size_t>(i)]));
        if (r > best_ratio[g] || (r == best_ratio[g] && (best_cell < 0 || i < best_cell))) {
          best_ratio[g] = r;
          best_cell = i;
          peak_sin[g] = sin_b[static_cast<std::size_t>(row)];
        }
      }
    }
    double tail_u = plan.merge_u;
    for (std::size_t b = 1; b < sin_b.size(); ++b) tail_u = std::max(tail_u, std::abs(sin_b[b] - sin_b[b - 1]));
    const double decay = std::pow(10.0, -plan.tail_decay_db / 10.0);
    std::vector<std::size_t> by_snr(G), by_range(G), absorbed_into(G);
    for (std::size_t g = 0; g < G; ++g) by_snr[g] = by_range[g] = absorbed_into[g] = g;
    std::stable_sort(by_snr.begin(), by_snr.end(), [&](std::size_t x, std::size_t y) { return best_ratio[x] > best_ratio[y]; });
    std::stable_sort(by_range.begin(), by_range.end(), [&](std::size_t x, std::size_t y) { return first_r[x] < first_r[y]; });
    for (std::size_t a : by_snr) {
      if (absorbed_into[a] != a) continue;
      for (std::size_t b : by_range) {
        if (b == a || absorbed_into[b] != b) continue;
        const double dr = first_r[b] - first_r[a];
        if (!(dr > 0.0 && dr <= plan.tail_span_m)) continue;
        if (std::abs(peak_sin[b] - peak_sin[a]) > tail_u + 1e-12) continue;
        if (best_ratio[b] > best_ratio[a] * decay) continue;
        bool intervening = false;
        for (std::size_t c = 0; c < G; ++c) {
          if (c == a || c == b || absorbed_into[c] != c) continue;
          if (first_r[a] < first_r[c] && first_r[c] < first_r[b] &&
              std::abs(peak_sin[c] - peak_sin[a]) <= tail_u + 1e-12) {
            intervening = true;
            break;
          }
        }
        if (!intervening) absorbed_into[b] = a;
      }
    }
    std::vector<std::vector<std::int64_t>> merged;
    merged.reserve(G);
    for (std::size_t g = 0; g < G; ++g) {
      if (absorbed_into[g] != g) continue;
      std::vector<std::int64_t> comp = std::move(groups[g]);
      for (std::size_t b = 0; b < G; ++b) {
        if (b != g && absorbed_into[b] == g) comp.insert(comp.end(), groups[b].begin(), groups[b].end());
      }
      std::sort(comp.begin(), comp.end());
      merged.push_back(std::move(comp));
    }
    groups = std::move(merged);
  }

  std::vector<double> row_energy(static_cast<std::size_t>(n_b), 0.0);
  std::vector<std::int64_t> rows_touched;
  std::vector<std::pair<std::int64_t, double>> profile;                // (sample along range, power over background) of a group
  std::vector<Detection> out;
  out.reserve(groups.size());
  for (const auto& comp : groups) {
    double w_sum = 0.0, r_sum = 0.0, best = 0.0, nearest = 1e300, farthest = -1e300;
    rows_touched.clear();
    profile.clear();
    const auto cells = static_cast<std::int64_t>(comp.size());
    for (std::int64_t i : comp) {
      const std::int64_t row = i / n_cells, col = i % n_cells;
      const float* fine_row = fine + row * fine_stride + fine_offset + col * k;
      if (row_energy[static_cast<std::size_t>(row)] == 0.0) rows_touched.push_back(row);
      for (std::int64_t s = 0; s < k; ++s) {
        const auto w = static_cast<double>(fine_row[s]);
        w_sum += w;
        r_sum += w * fine_ranges[static_cast<std::size_t>(fine_offset + col * k + s)];
        row_energy[static_cast<std::size_t>(row)] += w;
        profile.emplace_back(col * k + s, w / std::max(static_cast<double>(background[static_cast<std::size_t>(i)]), 1e-300));
      }
      nearest = std::min(nearest, cell_ranges[static_cast<std::size_t>(col)]);
      farthest = std::max(farthest, cell_ranges[static_cast<std::size_t>(col)]);
      const double ratio = static_cast<double>(peak[static_cast<std::size_t>(i)]) / std::max(static_cast<double>(background[static_cast<std::size_t>(i)]), 1e-300);
      best = std::max(best, ratio);
      if (with_hull) best = std::max(best, static_cast<double>(cell_hull_equiv[static_cast<std::size_t>(i)]));
    }
    // Range: the energy-weighted mean of the group's samples. Bearing: the mean over its bearings weighted by what each
    // holds, over all its range cells, above half the strongest one's energy. The group ends at the beam's half-power
    // points on the bearing grid, and a plain energy-weighted mean over a beam cut there is pulled towards the grid;
    // weights that fall to nothing at the cut are not. (The energy, not the strongest sample: that scallops by a
    // decibel from beam to beam with where the echo falls between samples, which was 0.3 degrees of bearing.)
    // The level is half the strongest bearing's energy, or what the group's outermost bearings hold when that is more
    // (a beam wider than the modelled one is cut above its half-power points): the weights are zero at both ends.
    std::sort(rows_touched.begin(), rows_touched.end());
    double top = 0.0, bw_sum = 0.0, b_sum = 0.0, plain_sum = 0.0, plain_b = 0.0;
    for (std::int64_t r : rows_touched) top = std::max(top, row_energy[static_cast<std::size_t>(r)]);
    const double level = std::max({0.5 * top, row_energy[static_cast<std::size_t>(rows_touched.front())],
                                   row_energy[static_cast<std::size_t>(rows_touched.back())]});
    for (std::int64_t r : rows_touched) {
      const double e = row_energy[static_cast<std::size_t>(r)], w = std::max(e - level, 0.0);
      bw_sum += w;
      b_sum += w * bearings[static_cast<std::size_t>(r)];
      plain_sum += e;
      plain_b += e * bearings[static_cast<std::size_t>(r)];
      row_energy[static_cast<std::size_t>(r)] = 0.0;
    }
    // One or two bearings, or the strongest at an end: nothing stands above the level, the plain mean is all there is.
    Detection d{r_sum / w_sum, bw_sum > 0.0 ? b_sum / bw_sum : plain_b / plain_sum, 10.0 * std::log10(best), cells};
    d.first_range = nearest;
    d.centroid_range = d.range;
    d.extent = farthest - nearest + plan.cell_m;
    // Its arrivals: along range, the strongest sample over the group's bearings; the local peaks of that above the
    // single-sample threshold (a run of samples the group does not hold ends a peak), the 8 strongest, nearest first.
    std::sort(profile.begin(), profile.end());
    std::vector<std::pair<std::int64_t, double>> line;
    for (const auto& q : profile) {
      if (!line.empty() && line.back().first == q.first) line.back().second = std::max(line.back().second, q.second);
      else line.push_back(q);
    }
    std::vector<std::pair<double, std::int64_t>> peaks;                // (ratio, sample)
    for (std::size_t q = 0; q < line.size(); ++q) {
      const bool left = q > 0 && line[q - 1].first == line[q].first - 1, right = q + 1 < line.size() && line[q + 1].first == line[q].first + 1;
      if (line[q].second <= sample_factor) continue;
      if ((left && line[q - 1].second >= line[q].second) || (right && line[q + 1].second > line[q].second)) continue;
      peaks.emplace_back(line[q].second, line[q].first);
    }
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (peaks.size() > 8) peaks.resize(8);
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    for (const auto& q : peaks) d.arrivals.push_back({fine_ranges[static_cast<std::size_t>(fine_offset + q.second)], 10.0 * std::log10(q.first)});
    if (plan.range_estimate == RangeEstimate::First) {
      // The leading edge (RangeEstimate::First): the nearest sample above the single-sample threshold, else the nearest
      // cell's centre. Its placement and its time (transmit + range / c) follow from it in the chain.
      d.range = nearest;
      for (const auto& q : line) {
        if (q.second > sample_factor) {
          d.range = fine_ranges[static_cast<std::size_t>(fine_offset + q.first)];
          break;
        }
      }
      if (plan.range_edge == RangeEdge::Pulse) {
        const double edge = pulse_edge_range(line, fine_ranges, fine_offset, sample_factor, plan);
        if (std::isfinite(edge)) d.range = edge;
      }
    }
    out.push_back(d);
  }
  return out;
}

}  // namespace sonar::live
