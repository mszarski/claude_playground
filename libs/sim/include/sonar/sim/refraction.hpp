// Curved paths through a depth-only sound-speed profile: the `refracted` fidelity tier
// (sonar-xp9i), the C++ engine. A one-to-one port of python/gpusonar/sim/refraction.py's pure
// functions and eigenray solver, operation for operation and in the same order, so that the two
// engines agree to rounding (tests/python/test_refraction_cpp.py). The formulas, their status and
// their limits are in that file's docstring and docs/PHYSICS_NOTES.md Sec. 47.
//
// The provider's assembly of an eigenray set (boundary coefficients, the caustic phase, the
// absorption correction, the directions) stays in Python and is shared by both engines: it is
// a few array operations per ray on what `solve` returns.
//
// Units and conventions: SI; z is depth (down positive); angles are grazing angles in radians;
// p = cos(a) / c is the ray parameter. Host only.
#pragma once

#include <cstdint>
#include <vector>

namespace sonar::sim::refraction {

/// c(z), linear between knots, from the surface (depth[0] = 0) to the bottom (depth.back()),
/// as RefractedProvider's LayeredProfile leaves it (the Python side builds the knots: the
/// first speed continued to the surface, the last gradient to the bottom).
struct Profile {
  std::vector<double> depth, speed, gradient;
  double bottom = 0.0;
  bool has_bottom = true;
  int n_layers = 0;

  Profile() = default;
  Profile(std::vector<double> depth, std::vector<double> speed, bool has_bottom);
  /// np.interp(z, depth, speed).
  double c(double z) const;
  /// clip(searchsorted(depth, z, 'right') - 1, 0, n_layers - 1).
  int layer_index(double z) const;
  /// np.all(speed == speed[0]).
  bool isovelocity() const;
};

/// (p, sin^2 a, c_s) of a launch grazing angle a at a source where the speed is c_s.
struct Ray {
  double p = 0.0, s2 = 0.0, cs = 0.0;
};
Ray make_ray(double a, double c_s);
/// sin of the grazing angle where the speed is c (0 at and beyond a turning point).
double sin_at(const Ray& ray, double c);

struct Terms {
  double x = 0.0, t = 0.0, l = 0.0, att = 0.0;
};
/// Horizontal distance, travel time and arc length across za <= zb inside one linear layer.
Terms layer_terms(const Ray& ray, double za, double zb, double ca, double cb, bool zero_a, bool zero_b);
double layer_x(const Ray& ray, double za, double zb, double ca, double cb, bool zero_a, bool zero_b);
/// A monotone traversal z1 <= z2 summed layer by layer; `absorption` (dB/m per layer) or null.
Terms leg_terms(const Profile& prof, const Ray& ray, double z1, double z2, const double* absorption, bool turn1,
                bool turn2);

struct Channel {
  double top = 0.0, bot = 0.0;
  bool top_turn = false, bot_turn = false;
};
Channel channel(const Profile& prof, const Ray& ray, double zs, double a);

struct Family {
  double x = 0.0, t = 0.0, l = 0.0, att = 0.0;
  bool valid = false;
  int n_surface = 0, n_bottom = 0, turns = 0;
  double sin_arrival = 0.0, p = 0.0;
};
/// Family (d0 = -1 up / +1 down, m contacts) at launch magnitude a for field depth zt.
Family family_terms(const Profile& prof, double zs, double a, int d0, int m, double zt, const double* absorption);
/// The horizontal distance alone (what the root finder needs).
double family_x(const Profile& prof, double zs, double a, int d0, int m, double zt);

/// Eigenrays (flat arrays over the rays found), as refraction.py `solve` returns them.
struct Solution {
  bool any_bracket = false;  ///< false: NumPy returns None
  bool has_att = false;
  std::vector<std::int64_t> point, n_surface, n_bottom, turns, n_caustic, family_d0, family_m;
  std::vector<double> a, t, l, x, amplitude, sin_arrival, p, att;
  std::vector<std::uint8_t> caustic, kmah;
  std::size_t size() const { return point.size(); }
};
Solution solve(const Profile& prof, double zs, const std::vector<double>& zt, const std::vector<double>& horizontal_range,
               int max_order, int max_turns, double caustic_clip, const double* absorption, double tol,
               const std::vector<double>& angle_grid, double frequency = 0.0);

/// [R, n + 1, 2] (horizontal distance, depth) along each eigenray, row-major.
std::vector<double> ray_points(const Profile& prof, double zs, const std::vector<double>& a, const std::vector<double>& d0,
                               const std::vector<std::int64_t>& m, const std::vector<double>& zt,
                               const std::vector<double>& horizontal_range, int n);

/// The earliest path without a surface or bottom contact (direct, or turning at most
/// `max_turns` times) from a source at zs to every node of a (depth, horizontal range) grid:
/// what the imaging correction tabulates (libs/recon, BpProfileTable). Per node [nz, nr]:
/// `excess` = travel time minus hypot(R, zt - zs) / c_ref (s), `dsin` = sin of the signed launch
/// grazing angle (+ down) minus (zt - zs) / hypot(R, zt - zs); NaN where no such path exists.
/// Roots are bracketed on the same fan and closed by the Illinois method on the closed form, one
/// row of depth at a time (each row's fan is shared by all its ranges).
struct ArrivalTable {
  std::vector<double> excess, dsin;
};
ArrivalTable first_arrival_table(const Profile& prof, double zs, double c_ref, double r0, double dr, std::int64_t nr,
                                 double z0, double dz, std::int64_t nz, int max_turns, const std::vector<double>& angle_grid,
                                 double tol);
/// Multi-depth counterpart: solves all `(izs, iz)` rows (`[sensor_depths.size(), nz, nr]`) in one flat host-parallel pass.
ArrivalTable first_arrival_tables(const Profile& prof, const std::vector<double>& sensor_depths, double c_ref, double r0,
                                  double dr, std::int64_t nr, double z0, double dz, std::int64_t nz, int max_turns,
                                  const std::vector<double>& angle_grid, double tol);

/// A bed that is not level (sonar-mrjd; python/gpusonar/sim/refraction_bed.py, which this ports one to one): bed depth
/// against horizontal range along each section, vertices off[g] .. off[g+1]-1 of (r, h); hmin[g] the section's least
/// depth.
struct BedSections {
  const std::int64_t* off = nullptr;
  const double* r = nullptr;
  const double* h = nullptr;
  const double* hmin = nullptr;
};

struct BedTrace {
  double x = 0.0, t = 0.0, l = 0.0, att = 0.0, sin_arrival = 0.0, p = 0.0, p_surface = 0.0;
  bool valid = false;
  int n_surface = 0, n_bottom = 0, turns = 0;
};

/// refraction_bed.py `trace` for one ray: family (d0, m) of launch grazing angle a to depth zt over section `sec`;
/// `bed_grazing` (n_bed entries, NaN beyond the contacts) receives the local grazing angle of each bed contact.
BedTrace bed_trace(const Profile& prof, double zs, double a, int d0, int m, double zt, std::int64_t sec,
                   const BedSections& secs, const double* absorption, int n_bed, double* bed_grazing);

/// `bed_trace` over n rays on the host's threads (rays are independent); bed_grazing is [n, n_bed].
void bed_trace_batch(const Profile& prof, double zs, std::size_t n, const double* a, const std::int64_t* d0,
                     const std::int64_t* m, const double* zt, const std::int64_t* sec, const BedSections& secs,
                     const double* absorption, int n_bed, BedTrace* out, double* bed_grazing);

}  // namespace sonar::sim::refraction
