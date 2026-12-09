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
  // a curved profile (sonar-nye6: 'S' spline, 'P' PCHIP; one profile, n_sec 1): in layer j (a knot interval)
  // c = cm + g dz + am dz^2 / 2 + bm dz^3 / 6 with gm the curve's slope at the layer's top knot (not the chord)
  bool curved = false;
  std::vector<double> am, bm;
  // range intervals: breakpoints rb (n_int + 1, the ends infinite) and per interval: the two profiles (m, m1), the
  // left profile's range r0, the gap dr, whether the interval lies between two profiles (inside), and the straight
  // surface and bed (z at a, slope, a)
  std::vector<double> rb;
  std::vector<std::int64_t> sec_m, sec_m1;
  std::vector<double> sec_r0, sec_dr;
  std::vector<std::uint8_t> sec_inside;
  std::vector<double> top_za, top_sl, top_ra, bed_za, bed_sl, bed_ra;
  double depth = 0.0, r_box = 0.0;
  // the bottom's coefficient table: grazing angle (rad), |R|, unwrapped phase (rad); n_bt tables of bt_g's length
  // (one per bathymetry point with range-dependent geoacoustics, at the point ranges bt_pt_r; sonar-pygu), the
  // table between two points the left one's (bt_rule 0) or linear in range (1)
  std::vector<double> bt_g, bt_mag, bt_phase;
  int n_bt = 1, bt_rule = 0;
  std::vector<double> bt_pt_r;
  // the surface (sonar-pygu): tt_kind 0 a pressure-release surface (-1 exactly), 1 the table tt_mag / tt_phase on bt_g
  int tt_kind = 0;
  std::vector<double> tt_mag, tt_phase;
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
  // with plane_wave (sonar-pygu): the second solution of the p-q equations (q1(0) = 1, p1(0) = 0) and the count of
  // zeros of q where q1 < 0 (the complex beam's branch crossings)
  std::vector<double> q1, p1;
  std::vector<std::int64_t> n_branch;
  std::int64_t extra = 0;
};

// Geometric Gaussian beams at receivers (own_rays.py `_gauss_block`, sonar-pygu): beam rows (after the image beams)
// with their reach; each beam-receiver pair weighted, then joined per node into arrivals. Returns the arrivals'
// (iz, jr, amplitude, delay, launch, arrival angle, ns, nb), node by node in (ns, nb, ray) order.
struct BeamArrivals {
  std::vector<std::int64_t> iz, jr, ns, nb;
  std::vector<std::complex<double>> a;
  std::vector<double> t, launch, arrive;
};
BeamArrivals gauss_beams(const std::vector<double>& z, const std::vector<double>& tau, const std::vector<double>& xi,
                         const std::vector<double>& zeta, const std::vector<double>& c, const std::vector<double>& q,
                         const std::vector<double>& p, const std::vector<std::complex<double>>& refl,
                         const std::vector<std::int64_t>& ns, const std::vector<std::int64_t>& nb,
                         const std::vector<std::int64_t>& n_caustic, const std::vector<std::int64_t>& ray,
                         const std::vector<std::int64_t>& jr, const std::vector<double>& sigma,
                         const std::vector<double>& alpha, const std::vector<double>& d_cell,
                         const std::vector<double>& gain, const std::vector<double>& rd, const std::vector<double>& rr,
                         double c_s, double frequency, double reach, double line_source,
                         // the hat construction (own_rays.py `_hat_arrivals`, sonar-pygu) when half_lo is not empty: each
                         // beam reaches half_lo above and half_hi below its axis, weight 1 - |d| / half, the amplitude
                         // capped at caustic_clip times spherical spreading from source_depth
                         const std::vector<double>& half_lo = {}, const std::vector<double>& half_hi = {},
                         double caustic_clip = 10.0, double source_depth = 0.0);

// The whole arrival assembly of one trace in C++ (sonar-pygu, wave 10: own_rays.py `_hat_arrivals`, `_gauss_arrivals`,
// `_cerveny_arrivals`, the pair construction of `arrivals`, the image-beam set-up of all three beams, and `_pack`'s
// ordering), so that nothing on a sector's path is NumPy under the C++ engine. NumPy stays the reference; every
// expression follows it in the same order of operations.
struct AssemblyOptions {
  int construction = 1;  // 0 pair, 1 hat (default), 2 gaussian, 3 cerveny (needs a plane-wave trace)
  int tube = 0;          // the pair construction's tube: 0 the pair's own separation, 1 |q| of dynamic ray tracing
  double frequency = 0.0, caustic_clip = 10.0, source_depth = 0.0;
  double line_source = 0.0;                       // > 0: a line source's K (own_rays.py `line_source_k`); 0 a point source
  std::vector<double> pattern_deg, pattern_db;    // a source beam pattern (empty: none), linear in dB between rows
  bool images = true;                             // image beams at the surface and the bed (hat; always for the others)
  bool full_delay = false;                        // hat: the opt-in tangential second-order delay terms (`own_delay: full`)
  bool conjugate = false;                         // reflection_phase legacy_d36: the amplitudes conjugated
};

// Arrivals node by node (node = iz * n_ranges + jr; `counts` per node, the columns in node order, within a node in
// the construction's own order: own_rays.py `_pack`'s stable sort).
struct PackedArrivals {
  std::vector<std::int64_t> counts;
  std::vector<std::complex<double>> a;
  std::vector<double> t, launch, arrive;
  std::vector<std::int64_t> ns, nb;
  std::vector<std::int64_t> n_caustic;  // the pair construction's caustic counts in its own (unsorted) order
  double c_source = 0.0;
  std::int64_t extra = 0;
};

PackedArrivals assemble(const Medium& med, const Crossings& cr, const std::vector<double>& alpha, double c_s,
                        const std::vector<double>& rd, const std::vector<double>& rr, const AssemblyOptions& opt);

// One bearing sector: the trace and its assembly (`trace` then `assemble`), and many sectors at once with OpenMP over
// the sectors (the loops inside a sector then run on the sector's thread); the results do not depend on the thread
// count or on the batching (each sector is computed by the same code, alone).
struct SectorJob {
  Medium med;
  std::vector<double> alpha, ranges, rd;
  double zs = 0.0, h_max = 1.0, min_coefficient = 1e-6, tol = 1e-9;
  AssemblyOptions opt;
};
PackedArrivals sector_arrivals(const SectorJob& job);
std::vector<PackedArrivals> sector_arrivals_batch(const std::vector<SectorJob>& jobs);

// Launch-angle fan on [angle_lo_rad, angle_hi_rad] from `n_base` uniform intervals, subdivided (2:1 graded, up to 8x)
// across narrow critical/turning wedges and boundary-grazing / bottom-critical collars.
std::vector<double> launch_angles(const Medium& med, double zs, double angle_lo_rad, double angle_hi_rad, int n_base,
                                  double bottom_speed);

// Trace rays launched at angles `alpha` (rad, + down) from depth zs; record each ray's first forward crossing of
// every receiver range.
Crossings trace(const Medium& med, const std::vector<double>& alpha, double zs, const std::vector<double>& ranges,
                double h_max, double min_coefficient, double tol, bool plane_wave = false);

}  // namespace sonar::sim::own_rays
