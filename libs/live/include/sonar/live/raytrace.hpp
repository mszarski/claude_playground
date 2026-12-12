// Rays and eigenrays through a layered sound-speed profile: the chain's one ray calculation.
//
// The C++ counterpart of python/gpusonar/raytrace.py (the reference; tests/python/test_raytrace_cpp.py
// holds the two together), written from the same derivation and nothing else: the profile is
// piecewise linear in depth, so in every layer a ray is an arc of a circle and everything is closed
// form. z is depth (down positive), theta the grazing angle, s = sin(theta) signed (positive: going
// down), p = cos(theta) / c the Snell constant of the ray, g = dc/dz of the layer:
//
//     ds/dr = -p g               s is linear in range inside a layer, through a turning point too
//     c = sqrt(1 - s^2) / p      which gives the depth, z = z_1 + (c - c_1) / g
//     t_b - t_a = (atanh(s_a) - atanh(s_b)) / g
//
// A ray is stepped from layer boundary to layer boundary, mirrored at the surface and at the bottom.
// No Bellhop source was read or copied (Bellhop is run as a separate program in the tests, as an oracle).
//
// Three users, one calculation:
//   ray_depth_arcs   the depth an arrival seen at an elevation started at (the stacked rows' depth)
//   RayFan           a fan of rays from one depth, read at one or more ranges: every arrival at any
//                    depth there, by interpolation along the wavefront (below). The multipath-depth
//                    estimator's predicted pattern and the coverage picture's loss come from it.
//   eigenrays        the reference's own search (fan, bracket, bisection), for tests and single cases
//
// Interpolation along the wavefront. At a fixed range the rays of a fan that share a reflection
// history end on one continuous sheet of the wavefront. On it the travel time's gradient is the
// slowness vector: dt/dz = s / c (s at the ray's end), dt/dr = p. So between two neighbouring rays
// that straddle a depth the arrival there has, by a cubic Hermite polynomial in z, a travel time good
// to far below a carrier period, a launch angle (linear), and the spreading of the tube between the
// two rays: I(r) / I(1 m) = cos(theta_0) / (r |dz / dtheta_0| cos(theta_r)). Where two neighbours have
// different histories (one has reflected and the other not) the launch angle between them is halved
// until each part has one history, so a sheet reaches the boundary it ends on. At a caustic
// dz / dtheta_0 -> 0: the amplitude is clipped at `caustic_clip` times the spherical value and the
// arrival is marked; no caustic phase is applied.
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace sonar::live {

/// c(z), linear between knots, from the surface (z = 0) to the bottom (`water_depth` <= 0 or not
/// finite: no bottom, the last gradient continues 20 km down). As raytrace.Profile.
struct RayProfile {
  std::vector<double> depth, speed, gradient;
  double bottom = 0.0;
  bool has_bottom = false;
  RayProfile() = default;
  RayProfile(const std::vector<double>& depths, const std::vector<double>& speeds, double water_depth = 0.0);
  double c(double z) const;
  /// Index of the layer a ray at depth z moving down (or up) is in.
  std::size_t layer(double z, bool down) const;
};

struct RayEnd {
  double z = 0.0, time = 0.0, s = 0.0;   ///< depth, travel time, sin of the grazing angle there (positive: going down)
  int n_surface = 0, n_bottom = 0, turns = 0;
  bool ok = false;                       ///< false: it never got there
};

/// One ray, followed in range; `to(r)` may be called with increasing ranges.
class RayStepper {
 public:
  RayStepper(const RayProfile& profile, double z0, double launch);   ///< launch: rad, positive DOWN
  RayStepper(const RayProfile& profile, double z0, double c0, std::size_t layer_down, std::size_t layer_up, double launch);
  RayEnd to(double r_end, int max_bounces = 1 << 30, std::int64_t max_steps = 100000);
  RayEnd to_geom(double r_end, int max_bounces = 1 << 30, std::int64_t max_steps = 100000);
  double p() const { return p_; }

 private:
  template <bool kWithTime>
  RayEnd step_to(double r_end, int max_bounces, std::int64_t max_steps);

  static constexpr std::size_t kCacheKnots = 64;
  const RayProfile* prof_;
  double p_, s_, z_, r_ = 0.0, t_ = 0.0, atanh_s_ = 0.0;
  std::int64_t knot_ = -1;
  std::size_t init_layer_ = 0;
  int ns_ = 0, nb_ = 0, turns_ = 0;
  bool dead_ = false, have_atanh_ = false, have_init_layer_ = false;
  std::int64_t anchor_knot_ = -1, anchor_steps_ = 0, cyc_steps_ = 0, total_steps_ = 0;
  double anchor_s_ = 0.0, anchor_r_ = 0.0, anchor_t_ = 0.0, cyc_dr_ = 0.0, cyc_dt_ = 0.0;
  int anchor_ns_ = 0, anchor_nb_ = 0, anchor_turns_ = 0, cyc_ns_ = 0, cyc_nb_ = 0, cyc_turns_ = 0;
  std::uint64_t knot_mask_ = 0;
  std::uint64_t knot_atanh_mask_ = 0;
  double knot_s_[kCacheKnots];
  double knot_atanh_[kCacheKnots];
};

/// The ray leaving depth z0 at grazing angle `launch` (rad, positive DOWN), at horizontal range r_end.
RayEnd ray_trace(const RayProfile& profile, double z0, double launch, double r_end);

/// Depth at which an arrival seen at `elevation` (rad, UP positive) at `receiver_depth` started, back
/// along the ray for the one-way travel time slant_range / c(receiver), in closed form layer by
/// layer (bisection on range for the travel time). As raytrace.ray_depth.
double ray_depth_arcs(double receiver_depth, double elevation, double slant_range, const std::vector<double>& ssp_depth,
                      const std::vector<double>& ssp_speed, double water_depth = 0.0, double sound_speed = 0.0);
RayEnd ray_depth_arcs_end(double receiver_depth, double elevation, double slant_range, const std::vector<double>& ssp_depth,
                          const std::vector<double>& ssp_speed, double water_depth = 0.0, double sound_speed = 0.0);

/// Whether sound can arrive at `receiver_depth` from elevation `elevation` (rad, UP positive) after a slant range
/// `slant_range` with at most `max_bounces` boundary reflections, from a depth no greater than `max_depth` (m; the water
/// depth when the profile has a bottom above it): the ray traced back from the receiver for the straight path's
/// horizontal distance. What the stacked rows' elevation search may be limited to (elevation.sector_from_rays).
bool ray_arrives(const RayProfile& profile, double receiver_depth, double elevation, double slant_range, int max_bounces, double max_depth);

/// Plane-wave pressure reflection coefficient of a fluid half-space (Rayleigh), as sim/propagation.py:
/// R = (m sin g - sqrt(n^2 - cos^2 g)) / (m sin g + sqrt(n^2 - cos^2 g)), m = rho_b / rho_w, n = c_w / c_b,
/// attenuation (dB per wavelength) as an imaginary part of c_b. With `shear_speed` > 0 (m/s; `shear_attenuation` dB per
/// wavelength) an elastic solid (rock): the simulator's coefficient itself, sonar/core/reflection.hpp `elastic_reflection`
/// (Jackson and Richardson 2007, (9.34)-(9.40)). Shear speed 0 is the fluid expression above, unchanged.
std::complex<double> rayleigh_reflection(double grazing, double c_water, double speed, double density, double attenuation, double shear_speed = 0.0,
                                         double shear_attenuation = 0.0);

struct RayBottom {
  bool given = false;                    ///< false: bottom-reflected rays are left out
  double speed = 0.0, density = 0.0, attenuation = 0.0;   ///< m/s, re water, dB per wavelength
  double shear_speed = 0.0, shear_attenuation = 0.0;      ///< m/s (0: a fluid), dB per wavelength: an elastic bottom (rock)
};

struct Eigenray {
  double launch = 0.0, arrive = 0.0;     ///< rad at the source and at the receiver, positive down (the ray's own direction)
  double time = 0.0;
  std::complex<double> amplitude;        ///< pressure re 1 m from the source (spreading and reflection coefficients; no absorption)
  int n_surface = 0, n_bottom = 0, turns = 0;
  bool caustic = false;
};

struct EigenrayOptions {
  double max_angle_deg = 60.0;
  std::int64_t n_fan = 2401;
  int max_bounces = 4;
  double surface_coefficient = -1.0;
  RayBottom bottom;
  double caustic_clip = 10.0;
};

/// Every ray joining a source at `z_source` and a receiver at `z_receiver` a horizontal `range` apart, earliest first.
std::vector<Eigenray> eigenrays(const RayProfile& profile, double z_source, double z_receiver, double range, const EigenrayOptions& options = {});
/// dB re 1 m: incoherent (frequency <= 0) or coherent at `frequency`.
double transmission_loss(const std::vector<Eigenray>& rays, double frequency = 0.0);

/// An arrival read off a fan: geometric only (reflection coefficients are the caller's, from the
/// counts and the grazing angles; no absorption).
struct RayArrival {
  double time = 0.0;
  double p = 0.0;                        ///< horizontal slowness cos(theta) / c, s/m: d time / d range at fixed depth
  double launch = 0.0, s_end = 0.0;
  double amplitude = 0.0;                ///< pressure re 1 m, spreading only (>= 0)
  double grazing_surface = 0.0, grazing_bottom = 0.0;   ///< rad, at the boundaries (Snell)
  int n_surface = 0, n_bottom = 0;
  bool caustic = false;
  bool has_bottom_refl = false;          ///< true when bottom_refl holds the per-bounce product over range-dependent geoacoustics
  std::complex<double> bottom_refl{1.0, 0.0};
};

class RayFan {
 public:
  /// `n` rays between -max_angle and +max_angle (rad) from `z_source`, read at each of `ranges` (increasing).
  /// Rays with more than `max_bounces` boundary reflections are dropped.
  RayFan(const RayProfile& profile, double z_source, const std::vector<double>& ranges, double max_angle, std::int64_t n, int max_bounces,
         double caustic_clip = 10.0);
  /// The same with the launch angles given (rad, positive down, increasing, none exactly 0): a fan that is denser where
  /// the far ranges need it.
  RayFan(const RayProfile& profile, double z_source, const std::vector<double>& ranges, const std::vector<double>& launches, int max_bounces,
         double caustic_clip = 10.0);
  /// The same when the caller knows every depth `z` that will be passed to `arrivals`: boundary-reflected sub-sheets
  /// that lie strictly outside the queried depths are pruned without altering any arrival at `query_depths`.
  RayFan(const RayProfile& profile, double z_source, const std::vector<double>& ranges, const std::vector<double>& launches, int max_bounces,
         const std::vector<double>& query_depths, double caustic_clip = 10.0);
  /// The arrivals at depth z at ranges[i_range], appended to `out` in fan order.
  void arrivals(std::size_t i_range, double z, std::vector<RayArrival>& out) const;
  const std::vector<double>& ranges() const { return ranges_; }
  double source_depth() const { return z_source_; }
  std::int64_t rays() const { return n_; }

 private:
  RayProfile prof_;
  struct Segment {
    double launch_a, launch_b;
    RayEnd a, b;
  };
  void shoot(int max_bounces);
  bool straddles_query_depth(double za, double zb) const;
  bool can_prune_boundary_tail(double launch_a, const RayEnd& a, double launch_b, const RayEnd& b, int max_bounces) const;
  void arrival(const Segment& seg, double r, double z, double c_r, double cap, std::vector<RayArrival>& out) const;
  double z_source_, c_source_, clip_;
  std::size_t layer_down_ = 0, layer_up_ = 0;
  bool has_query_filter_ = false;
  double z_query_min_ = 0.0, z_query_max_ = 0.0;
  std::vector<double> query_depths_;
  std::vector<std::vector<Segment>> edges_;   ///< [range]: the parts of a sheet between a fan ray and the boundary the sheet ends on
  std::int64_t n_;
  std::vector<double> ranges_, launch_;
  std::vector<RayEnd> ends_;             ///< [range][ray]
};

/// 2-D vertical slice (r, z) of sound speed, piecewise-linear seabed D(r), and optional bottom geoacoustics vs range.
/// Row-major speed: speed[ir * depth.size() + iz]. range[0] == 0.0.
struct RaySection2D {
  std::vector<double> range;
  std::vector<double> depth;
  std::vector<double> speed;             ///< [R * Z], m/s
  std::vector<double> bathymetry;        ///< [R], m (empty if uniform/absent)
  std::vector<double> bottom_speed;      ///< [R], m/s (empty if uniform/absent)
  std::vector<double> bottom_density;    ///< [R], re water
  std::vector<double> bottom_attenuation; ///< [R], dB/lambda
  std::vector<double> bottom_shear_speed; ///< [R], m/s
  std::vector<double> bottom_shear_attenuation; ///< [R], dB/lambda
  bool has_bottom = false;
  bool has_bottom_geo = false;
  double default_water_depth = 0.0;
  double max_bottom = 0.0;

  RaySection2D() = default;
  RaySection2D(std::vector<double> range_m, std::vector<double> depth_m, std::vector<double> speed_mps,
               std::vector<double> bathymetry_m = {}, double default_water_depth_m = 0.0,
               std::vector<double> bottom_speed_mps = {}, std::vector<double> bottom_density_rel = {},
               std::vector<double> bottom_attenuation_db_wl = {}, std::vector<double> bottom_shear_speed_mps = {},
               std::vector<double> bottom_shear_attenuation_db_wl = {});

  bool empty() const { return range.empty() || depth.size() < 2 || speed.size() != range.size() * depth.size(); }
  bool is_geometry_range_independent(double tol = 1e-12) const;
  bool is_range_independent(double tol = 1e-12) const;
  RayProfile to_ray_profile(std::size_t ir = 0) const;
  void eval(double r, double z, double& c, double& dcdr, double& dcdz) const;
  double c(double r, double z) const;
  void eval_bottom(double r, double& depth_b, double& slope) const;
  double bottom_at(double r) const;
  RayBottom bottom_geo_at(double r, const RayBottom& fallback) const;
};

struct BottomHit {
  double range = 0.0;
  double grazing = 0.0;
};

struct SectionRayEnd {
  RayEnd end;
  double grazing_surface = 0.0;
  double grazing_bottom = 0.0;
  std::vector<BottomHit> bottom_hits;
};

/// Single ray followed in horizontal range through a 2-D (r, z) section (exact 1-D RayStepper when range-independent).
class SectionRayStepper {
  static constexpr std::int64_t kDefaultMaxSteps = 200000;

 public:
  SectionRayStepper(const RaySection2D& sec, double z0, double launch, double max_step_m = 20.0);
  SectionRayEnd to(double r_end, int max_bounces = 1 << 30, std::int64_t max_steps = kDefaultMaxSteps);
  SectionRayEnd to_time(double t_end, int max_bounces = 1 << 30, std::int64_t max_steps = kDefaultMaxSteps);
  double r() const { return r_; }

 private:
  const RaySection2D* sec_ = nullptr;
  double max_step_m_ = 20.0;
  double r_ = 0.0, z_ = 0.0, theta_ = 0.0, t_ = 0.0;
  int ns_ = 0, nb_ = 0, turns_ = 0;
  double grazing_surf_ = 0.0, grazing_bot_ = 0.0;
  std::vector<BottomHit> bottom_hits_;
  bool dead_ = false;
  bool use_1d_ = false;
  RayProfile prof_1d_;
  std::vector<RayStepper> stepper_1d_;  ///< 0 or 1 element
  double c_1d_bot_ = 1500.0, p_1d_ = 0.0;

  friend class SectionRayFan;
  // Only subdivision trials retain the full-step prefix and its remaining step budget.
  SectionRayEnd step_range(double r_end, double t_limit, bool stop_at_time, int max_bounces,
                           std::int64_t& max_steps, bool keep_prefix = false);
};

SectionRayEnd ray_trace_section(const RaySection2D& sec, double z0, double launch, double r_end,
                                int max_bounces = 1 << 30, double max_step_m = 20.0);
RayEnd ray_depth_arcs_section_end(double receiver_depth, double elevation, double slant_range,
                                  const RaySection2D& sec, double sound_speed = 0.0, double max_step_m = 20.0);
double ray_depth_arcs_section(double receiver_depth, double elevation, double slant_range,
                              const RaySection2D& sec, double sound_speed = 0.0, double max_step_m = 20.0);
bool ray_arrives_section(const RaySection2D& sec, double receiver_depth, double elevation, double slant_range,
                         int max_bounces, double max_depth, double max_step_m = 20.0);

/// Fan of rays through a 2-D range-dependent section (speed, bathymetry, bottom geoacoustics).
class SectionRayFan {
 public:
  SectionRayFan(const RaySection2D& sec, double z_source, const std::vector<double>& ranges, double max_angle,
                std::int64_t n, int max_bounces, double caustic_clip = 10.0, const RayBottom& fallback_bottom = {},
                double max_step_m = 20.0);
  SectionRayFan(const RaySection2D& sec, double z_source, const std::vector<double>& ranges,
                const std::vector<double>& launches, int max_bounces, double caustic_clip = 10.0,
                const RayBottom& fallback_bottom = {}, double max_step_m = 20.0);
  SectionRayFan(const RaySection2D& sec, double z_source, const std::vector<double>& ranges,
                const std::vector<double>& launches, int max_bounces, const std::vector<double>& query_depths,
                double caustic_clip = 10.0, const RayBottom& fallback_bottom = {}, double max_step_m = 20.0);

  void arrivals(std::size_t i_range, double z, std::vector<RayArrival>& out) const;
  const std::vector<double>& ranges() const { return ranges_; }
  double source_depth() const { return z_source_; }
  std::int64_t rays() const { return n_; }

 private:
  RaySection2D sec_;
  RayBottom fallback_bottom_;
  double max_step_m_ = 20.0;
  bool use_1d_ = false;
  std::vector<RayFan> fan_1d_;

  struct Segment {
    double launch_a, launch_b;
    SectionRayEnd a, b;
  };
  void shoot(int max_bounces);
  bool straddles_query_depth(double za, double zb) const;
  void arrival(const Segment& seg, double r, double z, double cap, std::vector<RayArrival>& out) const;

  double z_source_ = 0.0, c_source_ = 1500.0, clip_ = 10.0;
  bool has_query_filter_ = false;
  double z_query_min_ = 0.0, z_query_max_ = 0.0;
  std::vector<double> query_depths_;
  std::vector<std::vector<Segment>> edges_;
  std::int64_t n_ = 0;
  std::vector<double> ranges_, launch_;
  std::vector<SectionRayEnd> ends_;
};

}  // namespace sonar::live
