// Our own 3-D ray tracer for the `eigenray3d` tier (`propagation.paths: own3d`; sonar-0r95): the C++ engine of
// python/gpusonar/sim/own_rays3d.py `trace3d`, the same algorithm ray by ray (the NumPy one is vectorised over rays;
// every ray evolves on its own in both), parallel over the fan with OpenMP. Written from the open literature and our
// own derivations (the module docstring and docs/tasks/OWN_RAYS_3D.md name the sources); no Bellhop3D source was read.
// The medium's tables, the bed's closed form and the bottom's coefficient table are built in Python and handed over as
// they are, so both engines step through the same numbers. The eigenray constructions stay in Python.
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace sonar::sim::own_rays3d {

struct Medium {
  // kind 0: a c-linear profile on zg (speeds cg, layer gradients gz) plus a constant horizontal gradient (gx, gy)
  // about (ox, oy); kind 1: a trilinear grid xg x yg x zg of speeds C (x-major), padded in Python
  int kind = 0;
  std::vector<double> zg, cg, gz;
  double gx = 0.0, gy = 0.0, ox = 0.0, oy = 0.0;
  bool homogeneous = false;
  std::vector<double> xg, yg, C;
  bool planar = false;  // N x 2-D
  double c_min = 0.0;
};

struct Bed {
  // the bed in the run's frame: world = run + (sx, sy). kind 0 flat (d0), 1 plane (d0, slope sx_, sy_, point px, py),
  // 2 seamount (d0, h, cx, cy, sigma), 3 ridge (d0, h, px, py, nx, ny, sigma), 4 grid (gxs, gys, table[len(gxs)][len(gys)],
  // the numerical gradient's step `step`). The Hessian is the central difference of the gradient over h_hess.
  int kind = 0;
  double sx = 0.0, sy = 0.0;
  std::vector<double> par;
  std::vector<double> gxs, gys, table;
  double step = 0.25, h_hess = 1.0;
};

struct Params {
  double h_max = 10.0, h_bed = 1.0, tol = 1e-8, min_coefficient = 1e-6, r_box = 1000.0, tau_max = 10.0;
  int max_bounces = 1000, max_crossings = 2;
};

// Opt-in boundaries: the sea surface's shape (a Bed of its depth, positive down), the surface's reflection table
// (grazing rad, |R|, phase rad; empty: -1), and a bottom type per (x, y) node (world px x py, index[len(px)][len(py)],
// per type |R| and phase on bt_g, concatenated).
struct Extras {
  bool has_top = false;
  Bed top;
  std::vector<double> tt_g, tt_mag, tt_phase;
  std::vector<double> px, py;
  std::vector<std::int64_t> pindex;
  std::vector<double> pmag, pphase;
};

// One entry per crossing of a receiver range's cylinder (the fields of own_rays3d.py's `cross`).
struct Crossings {
  std::vector<std::int64_t> ray, ir, m, ns, nb, nc, last_kind;
  std::vector<double> x, y, z, tau, c, J;
  std::vector<double> t, dxa, dxb, dpa, dpb, gu;  // [k][3]
  std::vector<std::complex<double>> refl, last_coef;
  std::size_t size() const { return ray.size(); }
  void append(const Crossings& o);
};

// Trace the fan alpha (declinations) x beta (azimuths), rad, from (0, 0, zs) in the run's frame; record the crossings of
// the cylinders of radius `ranges` (sorted). The bottom's coefficient: |R| and unwrapped phase on grazing angles bt_g.
Crossings trace(const Medium& med, const Bed& bed, const std::vector<double>& bt_g, const std::vector<double>& bt_mag,
                const std::vector<double>& bt_phase, const std::vector<double>& alpha, const std::vector<double>& beta,
                double zs, const std::vector<double>& ranges, const Params& prm, const Extras& extras = Extras());

}  // namespace sonar::sim::own_rays3d
