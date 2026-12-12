// Depth of a target from the timing of its own multipath: one row of hydrophones is enough.
//
// A submerged target's echo arrives several times: out and back along the direct path, and with a
// reflection at the sea surface on the way out, on the way back, or both (in shallow water also off
// the bottom). For flat boundaries and straight rays, with the projector at depth z_p, the array at
// z_a, the target at z_t a horizontal distance r away:
//
//   one way    tau(z) = (sqrt(r^2 + (z_t + z)^2) - sqrt(r^2 + (z_t - z)^2)) / c  ~  2 z z_t / (r c)
//   two way    delay 0                     amplitude 1                direct out, direct back
//              tau(z_a)                    mu                         direct out, surface back
//              tau(z_p)                    mu                         surface out, direct back
//              tau(z_p) + tau(z_a)         mu^2                       surface both ways
//              mu = -exp(-Gamma^2 / 2) 10^(-L / 20): the surface inverts the echo
//
// so z_t follows from the delays, the range and the sonar's own depth, without the elevation angle
// and (to first order) without the sound-speed profile. For every candidate depth the whole pattern
// (delays, amplitudes, signs, carrier phases) is correlated with the compressed beam output y around
// the detection (baseband, band B about fc, noise power sigma^2):
//
//   T(z, t0) = | sum_k conj(a_k) exp(+i 2 pi fc tau_k) y(t0 + tau_k) |^2
//              / sum_jk a_j conj(a_k) exp(-i 2 pi fc (tau_j - tau_k)) sinc(B (tau_j - tau_k))
//   L(z)     = max_t0 T / sigma^2          L_1 = max_t |y|^2 / sigma^2 (one arrival)
//
// the generalised likelihood ratio for "this pattern, amplitude and time unknown". Resolved arrivals
// ("delay") and overlapping ones (the Lloyd-mirror ripple of the echo's spectrum, period 1 / tau:
// "ripple") are the same statistic. A depth is reported when L(z) - L_1 >= min_gain. Within a ping
// the carrier fringes of L(z) give the fine depth; along a track the fringe envelope is added up over
// pings. Sigma is the spread of exp(L) over depth. python/gpusonar/multipath_depth.py is the NumPy
// reference of everything here and says when the method cannot work; docs/PHYSICS_NOTES.md derives it.
//
// The chain is asked for one thing only: the compressed complex beam samples around a detection
// (`beam_samples`, chain.hpp). A detector that merges a target's arrivals into one detection says where
// they lie (first_range, extent) and the fit is centred there; when the arrivals are so far apart that
// they come as two detections, the window about either holds them all (it reaches the largest spread
// searched either way), and each gets the same depth.
#pragma once

#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "sonar/core/record.hpp"
#include "sonar/live/raytrace.hpp"

namespace sonar::live {

struct MultipathOptions {
  bool enabled = false;
  double max_depth = 500.0;            ///< m: deepest target depth searched (less when the water is shallower)
  double min_delay_bandwidth = 3.0;    ///< shallowest depth searched: where (tau_tx + tau_rx) x bandwidth is this
  double window_s = 0.25;              ///< longest two-way multipath spread searched
  double range_slack = 4.0;            ///< m: the detection's range may be this far from any one of the target's arrivals
  std::int64_t oversample = 8;         ///< samples of the beam window per 1 / bandwidth
  std::int64_t fringe_points = 8;      ///< depths tried per carrier fringe
  std::int64_t noise_cells = 128;      ///< 1 / bandwidth cells ahead of the earliest possible arrival that give the noise power
  double min_gain = 12.0;              ///< a depth needs L(z) - L_1 of at least this
  double ambiguity_drop = 3.0;         ///< a rival depth within this of the best log-likelihood: ambiguous
  std::int64_t max_detections = 16;    ///< strongest detections examined per ping
  double min_snr_db = -1e300;          ///< detections weaker than this are not examined
  double surface_coefficient = -1.0;   ///< flat-surface pressure reflection coefficient
  double surface_rms_height = 0.0;     ///< m: coherent reflection exp(-Gamma^2 / 2), Gamma = 2 k h sin(grazing)
  double surface_loss_db = 0.0;        ///< further loss per surface bounce (bubbles)
  double surface_min_amplitude = 0.5;  ///< a one-leg surface echo weaker than this re the direct one: no_surface_path
  bool bottom = false;                 ///< a bottom's Rayleigh reflection (with the water depth): the next three (five: rock)
  double bottom_speed = 0.0, bottom_density = 0.0, bottom_attenuation = 0.0;  ///< m/s, re water, dB per wavelength
  double bottom_shear_speed = 0.0, bottom_shear_attenuation = 0.0;            ///< m/s (0: a fluid), dB per wavelength: an elastic bottom (rock)
  std::int64_t bottom_order = 2;       ///< boundary reflections per leg with a bottom (1: d, s, b; 2: also sb, bs)
  double bottom_grazing_limit_deg = 45.0;  ///< water depth known, no bottom given: a bottom path shallower than this makes the depth ambiguous
  double water_depth = 0.0;            ///< m; 0: the record's environment.water_depth (navigation's, else unknown)
  double surface_z = 0.0;              ///< z of the sea surface in the navigation's frame
  double own_depth_sigma = 0.0;        ///< m: the navigation's depth accuracy
  double model_sigma_fraction = 0.0;   ///< further relative error of the delays' model: sigma gains depth x this
  /// Refraction. A mean vertical sound-speed gradient g bends both paths; to first order the surface echo's delay grows
  /// by the factor 1 + r^2 g / (2 c (z_own + z_t)). `gradient` (1/s; 0: none) takes that out of the depth; what is not
  /// known of it, `gradient_sigma` (1/s), goes into the sigma as z_t r^2 gradient_sigma / (2 c (z_own + z_t)).
  /// The default is the prior the elevation depth uses (elevation.gradient_sigma_per_s, a placeholder).
  double gradient = 0.0, gradient_sigma = 0.05;
  double track_gate = 60.0;            ///< m: a detection within this of a track's position is that track's
  double track_step = 0.5;             ///< m: depth step of a track's accumulated likelihood
  double track_min_gain = 12.0;        ///< the accumulated gain a track's depth needs
  double track_memory_pings = 0.0;     ///< 0: all pings count alike; n: older ones fade with exp(-1 / n) per ping
  double consistency_sigma = 3.0;      ///< with a stacked-row depth: combined when they agree within this many sigma
  /// Opt-in: a depth that carries a note (bottom_unmodelled, bottom_order, shadow: the pattern may be fitting paths it
  /// does not model) is not reported as a depth. Its small fit sigma says nothing about which explanation is true.
  /// The detection then has depth null, the note as its reason and the fitted value as `multipath_candidate_m`; it adds
  /// nothing to a track's depth.
  bool withhold_flagged = false;
  /// Rays (opt-in). The predicted pattern (delays, amplitudes, which paths exist) comes from rays traced through the
  /// profile the chain hands over each ping (the sound-speed ladder's; raytrace.hpp) instead of straight lines and
  /// flat images. `gradient` is then not used: the profile carries it. Depths where no direct or no once-surface-
  /// reflected path joins sonar and target are not searched, and when there is none the reason says which is missing.
  bool rays = false;
  std::int64_t ray_fan = 1200;         ///< rays per fan (one fan per leg and detection, read at two ranges)
  std::int64_t ray_surface_order = 2;  ///< surface reflections per leg in the pattern when no bottom is given
  double ray_min_amplitude = 0.02;     ///< arrivals of a leg weaker than this re its direct one are left out of the pattern
  double ray_sigma_fan_fraction = 0.5; ///< the fans of the tilted and ensemble profiles have this share of ray_fan
  /// A loss per surface bounce that depends on the grazing angle (a named bubble law evaluated by the configuration:
  /// sim/surface.py through multipath_depth.cpp_options): dB at these grazing angles (rad, increasing), added to surface_loss_db.
  std::vector<double> surface_loss_grazing, surface_loss_table_db;
};

/// The water the rays are traced through, handed over by the chain each ping (the ladder's rung, or
/// the straight line / assumed gradient when it holds nothing).
struct MultipathProfile {
  std::vector<double> depth, speed;    ///< knots, m below the surface and m/s
  std::vector<double> sigma;           ///< m/s at the knots: what the rung claims; empty: no claim (the gradient prior alone)
  double gradient_sigma = 0.0;         ///< 1/s: the prior that caps sigma away from the vehicle (environment.hpp)
  std::string rung;                    ///< for the report
  std::vector<std::vector<double>> ensemble;   ///< speeds of further profiles on the same knots, all consistent with what is known
  /// A measured cast (environment.hpp LadderProfile): the sigma grows toward sigma_far with the detection's range (sigma_at_range).
  std::vector<double> sigma_far;
  double cast_distance = 0.0, decorrelation = 0.0;
  /// Non-empty: no timing depth through this water, and why (water_profile: "profile_unanchored", a climatology not tied to
  /// the own-ship sound speed this ping; the timing stage then stated a ship 4 m deep as 238.3 +- 15.3 m, sonar-gjtk).
  std::string withhold;
  /// Optional 2-D range-dependent slice along look/bearing when active (zero impact when has_section == false).
  bool has_section = false;
  RaySection2D section;
  std::vector<double> section_sigma;
  std::uint64_t section_hash = 0;
};

class RayPattern;

/// One option by name, as `multipath_depth_<member>=value` (and `multipath_depth=1`: enabled). False: not one of these.
bool set_multipath_option(MultipathOptions& o, const std::string& key, const std::string& value);

struct MultipathGeometry {
  double range = 0.0;                  ///< slant range of the detection: half its two-way path, m
  double array_depth = 0.0, projector_depth = 0.0;   ///< m below the surface
  double sound_speed = 1500.0, f_centre = 0.0, bandwidth = 0.0;
  double water_depth = 0.0;            ///< m; 0: unknown
  double slack = 0.0;                  ///< m: how far `range` may be from any one arrival (0: the options' range_slack)
  std::shared_ptr<const RayPattern> rays{};   ///< rays through a profile (options.rays); null: flat boundaries, straight rays
  std::vector<std::complex<double>> pulse_corr{};    ///< baseband replica autocorrelation at lags k * corr_dt (peak 1); empty: flat-band sinc
  double corr_dt = 0.0;                ///< s: lag step of pulse_corr
};

/// Complex baseband autocorrelation of `waveform` about `f_centre` (peak 1) at non-negative lags 0..max_lag, step `corr_dt_out` (s).
std::vector<std::complex<double>> multipath_pulse_correlation(const Waveform& waveform, double f_centre, double bandwidth, double max_lag,
                                                              double& corr_dt_out);

struct MultipathEstimate {
  bool valid = false;
  double depth = kNaN, sigma = kNaN;   ///< m below the surface; sigma is everything
  double refraction_sigma = 0.0;       ///< m: the part of sigma that is the unknown gradient (common to every ping, and to the elevation depth)
  double gain = kNaN;                  ///< L(depth) - L_1
  std::int64_t arrivals = 0;           ///< arrivals of the pattern at that depth (a track: pings added up)
  std::string method = "none";         ///< "delay", "ripple", "track", "none"
  bool ambiguous = false;
  std::vector<double> alternatives;    ///< rival depths, m
  std::string reason;                  ///< why there is no depth: merged, no_surface_path, single_arrival, window; with a depth:
                                       ///< bottom_unmodelled, bottom_order (the pattern leaves out paths that may be there: ambiguous)
  double snr_db = kNaN;                ///< 10 log10 L_1
  // With rays:
  std::string profile_source;          ///< the rung the rays went through
  double searched_lo = kNaN, searched_hi = kNaN;   ///< m: the depths searched (where a direct and a surface path exist and resolve)
  std::vector<double> ensemble;        ///< the depth through each member of the profile ensemble, m (empty: none)
  double candidate = kNaN;             ///< m: the fitted depth that was withheld (withhold_flagged)
  double shadow_lo = kNaN, shadow_hi = kNaN;       ///< m: the shallowest and deepest depth the direct path does not reach at this range
  std::vector<double> grid, envelope;  ///< the fringe envelope L(z) - L_1, for a track to add up
};

/// The two-way arrivals of a target at depth z whose direct echo has two-way time t0: delays after
/// the direct one (s) and amplitudes re the direct one. Arrival 0 is direct-direct.
void multipath_pattern(double z, double t0, const MultipathGeometry& g, const MultipathOptions& o, std::vector<double>& delay,
                       std::vector<std::complex<double>>& amp, std::vector<double>* rx_dz_slowness = nullptr);
/// tau(z_p) + tau(z_a) at the detection's range, s; and the corresponding bottom-bounce delay when water_depth > 0.
double multipath_surface_delay(double z, const MultipathGeometry& g);
double multipath_bottom_delay(double z, const MultipathGeometry& g);
/// Depths searched, `fringe_points` per carrier fringe (empty: the arrivals merge at every depth).
std::vector<double> multipath_depth_grid(const MultipathGeometry& g, const MultipathOptions& o);
/// Two-way times re the detection's own of the window's samples: first, step, count, and how many
/// leading samples hold only noise, for a largest spread `spread` (s).
void multipath_window_times(const MultipathGeometry& g, const MultipathOptions& o, double spread, double& t_first, double& dt,
                            std::int64_t& n, std::int64_t& n_noise);
/// Compressed output of the array steered at cone `bearing` (rad from broadside, the map's convention) at two-way times
/// t_first + k dt about the two-way time of slant range `range`, as baseband samples (an arrival delayed by tau carries
/// the phase -2 pi fc tau). These are the chain's own `beam_samples` (chain.hpp), unweighted; with `rows` (stacked
/// rows) the rows' samples are added, which holds for arrivals within a few degrees of the horizontal. The record is conditioned.
std::vector<std::complex<double>> multipath_window(const PingRecord& record, double bearing, double range, double t_first, double dt, std::int64_t n,
                                                   const std::vector<std::vector<std::int64_t>>& rows = {}, Backend backend = Backend::Host,
                                                   int device = 0);
/// Target depth from one beam window.
MultipathEstimate multipath_estimate(const std::complex<double>* y, std::int64_t n, double t_first, double dt, std::int64_t n_noise,
                                     const MultipathGeometry& g, const MultipathOptions& o);
/// The rays of one detection's fit through `profile` (options.rays): put into the geometry's `rays`.
std::shared_ptr<const RayPattern> multipath_rays(const MultipathProfile& profile, const MultipathGeometry& g, const MultipathOptions& o);
/// What the rays say of depth z: 1: a direct path on both legs; 2: a once-surface-reflected path on both; 3: both; 4: a once-bottom-reflected path on both.
int multipath_ray_paths(const RayPattern& rays, double z);
/// One sigma (m) of the depth z from what the profile's rung does not know (the tilt of environment.hpp, through the rays),
/// and the depths whose surface delay through each ensemble member equals the profile's own at z.
double multipath_ray_sigma(const RayPattern& rays, double z);
std::vector<double> multipath_ray_ensemble(const RayPattern& rays, double z);
/// The two-way pattern at depth z through the rays (false: a direct or boundary path is missing there), the delay of the
/// echo reflected at the surface (or bottom) both ways (NaN: missing), the deepest depth the rays cover, and the profile they went through.
bool multipath_ray_pattern(const RayPattern& rays, double z, double t0, std::vector<double>& delay, std::vector<std::complex<double>>& amp,
                           std::vector<double>* rx_dz_slowness = nullptr);
double multipath_ray_surface_delay(const RayPattern& rays, double z);
double multipath_ray_bottom_delay(const RayPattern& rays, double z);
double multipath_ray_z_hi(const RayPattern& rays);
const MultipathProfile& multipath_ray_profile(const RayPattern& rays);
/// dB lost at one surface reflection at a grazing angle (rad): surface_loss_db plus the table's value there.
double multipath_surface_loss_db(const MultipathOptions& o, double grazing);
/// Whether a detection at (r_i, b_i, snr_i) is within the physical surface/bottom multipath lag and bearing gate of an
/// earlier in-water primary detection at (r_j, b_j, snr_j) on the same ping.
bool is_secondary_multipath_arrival(double r_i, double b_i, double snr_i, double r_j, double b_j, double snr_j, bool outside_water_j,
                                    double own_depth, double water_depth, double max_depth, int bounces, double bearing_gate,
                                    double range_slack = 8.0);

/// The fit's geometry for a detection at slant range `range` from `origin`. `first_range`, `extent` (m; NaN: not known):
/// where the detection's arrivals lie, as a merging detector reports them; the fit is then centred on that stretch and
/// any sample of it may be the strongest arrival.
MultipathGeometry multipath_geometry(const PingRecord& record, const Vec3d& origin, double range, const MultipathOptions& o,
                                     double first_range = kNaN, double extent = kNaN);
/// Target depth for one detection of a conditioned record.
MultipathEstimate multipath_detection(const PingRecord& record, const Vec3d& origin, double bearing, double range, const MultipathOptions& o,
                                      double first_range = kNaN, double extent = kNaN, const std::vector<std::vector<std::int64_t>>& rows = {},
                                      Backend backend = Backend::Host, int device = 0, const MultipathProfile* profile = nullptr,
                                      MultipathGeometry* used = nullptr);

struct MultipathFused {
  double depth = kNaN, sigma = kNaN;
  bool consistent = false;
  std::int64_t selected = 0;           ///< index into [the reported depth, the alternatives...]
};
/// The multipath depth with a depth from the rows' elevation and the depths of its other candidates:
/// the candidate nearest the multipath depth is taken; within `consistency_sigma` the two are combined
/// by inverse variance, else the multipath depth stands and `consistent` is false.
/// `refraction_mp`, `refraction_el`: the parts of the two sigmas that are the unknown gradient; they are one error, not two,
/// so only the rest is averaged down and the gradient's part is carried through with the weights.
MultipathFused multipath_fuse(double depth_mp, double sigma_mp, double depth_el, double sigma_el, const std::vector<double>& alternatives,
                              double consistency_sigma, double refraction_mp = 0.0, double refraction_el = 0.0);
/// The first-order refraction correction: the depth whose surface delay in a mean gradient equals the flat formula's at
/// `flat_depth`, and one sigma of what the gradient's uncertainty leaves (m).
void multipath_refraction(double flat_depth, const MultipathGeometry& g, const MultipathOptions& o, double& depth, double& sigma);

/// What the chain hands over for each detection and each track of a ping.
struct MultipathHit {
  double range = 0.0;                  ///< slant range, m
  double bearing = 0.0;                ///< cone bearing, rad from broadside (the map's)
  double first_range = kNaN, extent = kNaN;   ///< m: the stretch of range its arrivals span (a merging detector); NaN: not known
  double x = 0.0, y = 0.0;             ///< where the tracker has it (its own frame)
  double snr_db = 0.0;
  bool has_depth = false;              ///< a depth from the rows' elevation, m below the surface, with its sigma
  double depth = 0.0, depth_sigma = 0.0, depth_refraction_sigma = 0.0;
  std::vector<double> depth_alternatives;   ///< depths (below the surface, folded into the water) of the other candidate elevations
  bool outside_water = false;          ///< straight-line elevation depth lies outside the water column (a bounce, not an in-water target)
};
struct MultipathTrack {
  std::int64_t id = 0;
  double x = 0.0, y = 0.0;             ///< the tracker's frame
  bool has_depth = false;
  double depth = 0.0, depth_sigma = 0.0;
};
struct MultipathReport {
  std::vector<std::string> detections, tracks;   ///< JSON members to add to each (no braces; empty: nothing)
  double seconds = 0.0;
};

/// The stage: every ping's detections, and the tracks' accumulated depths. Both chain engines call
/// this one class, so their reports carry the same fields.
class MultipathDepth {
 public:
  explicit MultipathDepth(const MultipathOptions& options = {}) : opt_(options) {}
  MultipathReport process(const PingRecord& record, const Vec3d& origin, const std::vector<MultipathHit>& hits,
                          const std::vector<MultipathTrack>& tracks, const std::vector<std::vector<std::int64_t>>& rows = {},
                          Backend backend = Backend::Host, int device = 0, double bearing_gate = kNaN);
  /// One ping's envelope into a track's sum, and what the sum says now (for tests and the Python reference).
  void add(std::int64_t track, const MultipathEstimate& estimate, const MultipathGeometry& g);
  MultipathEstimate track(std::int64_t id) const;
  const MultipathOptions& options() const { return opt_; }
  /// The water for this ping's rays (options.rays); without one the stage traces through isovelocity water.
  void set_profile(const MultipathProfile& profile) { profile_ = profile; }

 private:
  struct Sum {
    std::vector<double> total;
    std::int64_t pings = 0, last_ping = 0;
    MultipathGeometry geometry;                     ///< of the last ping added
    double lobe = 0.0, model = 0.0, cell = 0.0;   ///< cell: the coarsest fringe cell among the pings added, m
  };
  MultipathOptions opt_;
  MultipathProfile profile_;
  std::map<std::int64_t, Sum> sums_;
  std::int64_t pings_ = 0;
};

}  // namespace sonar::live
