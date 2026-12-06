// Our own 2-D ray tracer for the `eigenray` tier (`propagation.paths: own`; sonar-1b94): the C++ engine of
// python/gpusonar/sim/own_rays.py `trace`, the same algorithm ray by ray (the NumPy one is vectorised over rays; every
// ray evolves on its own in both). Written from the open literature (the module docstring there names the sources);
// no Bellhop source was read. The medium's per-interval tables are built in Python (`Medium`) and handed over as they
// are, so both engines step through the same numbers.
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace sonar::sim::own_rays {

struct Medium {
  // profiles: n_sec x n_z speeds on depth grid zg (n_z), gradients n_sec x (n_z - 1)
  std::vector<double> zg, cm, gm;
  int n_sec = 1, n_z = 2;
  // range intervals: breakpoints rb (n_int + 1, the ends infinite) and per interval: the two profiles (m, m1), the
  // left profile's range r0, the gap dr, whether the interval lies between two profiles (inside), and the straight
  // surface and bed (z at a, slope, a)
  std::vector<double> rb;
  std::vector<std::int64_t> sec_m, sec_m1;
  std::vector<double> sec_r0, sec_dr;
  std::vector<std::uint8_t> sec_inside;
  std::vector<double> top_za, top_sl, top_ra, bed_za, bed_sl, bed_ra;
  double depth = 0.0, r_box = 0.0;
  // the bottom's coefficient table: grazing angle (rad), |R|, unwrapped phase (rad)
  std::vector<double> bt_g, bt_mag, bt_phase;
};

struct Crossings {
  int n_rays = 0, n_ranges = 0;
  std::vector<std::uint8_t> have;
  std::vector<double> z, tau, xi, zeta, c, q, p;
  std::vector<std::int64_t> n_surface, n_bottom, n_caustic;
  std::vector<std::complex<double>> refl;
  // the ray's most recent boundary reflection before the crossing: 0 none, 1 the surface, 2 the bed, and its coefficient
  std::vector<std::int64_t> last_kind;
  std::vector<std::complex<double>> last_coef;
  std::int64_t extra = 0;
};

// Launch-angle fan on [angle_lo_rad, angle_hi_rad] from `n_base` uniform intervals, subdivided (2:1 graded, up to 8x)
// across narrow critical/turning wedges and boundary-grazing / bottom-critical collars.
std::vector<double> launch_angles(const Medium& med, double zs, double angle_lo_rad, double angle_hi_rad, int n_base,
                                  double bottom_speed);

// Trace rays launched at angles `alpha` (rad, + down) from depth zs; record each ray's first forward crossing of
// every receiver range.
Crossings trace(const Medium& med, const std::vector<double>& alpha, double zs, const std::vector<double>& ranges,
                double h_max, double min_coefficient, double tol);

}  // namespace sonar::sim::own_rays
