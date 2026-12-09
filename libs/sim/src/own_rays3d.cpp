// Our own 3-D ray tracer, C++ engine (sonar-0r95): python/gpusonar/sim/own_rays3d.py `trace3d` ray by ray, in the same
// order of operations (compiled without fused multiply-adds, as own_rays.cpp), parallel over the fan with OpenMP.
// Sources and derivations: the Python module's docstring and docs/tasks/OWN_RAYS_3D.md. No Bellhop3D source was read.
#include "sonar/sim/own_rays3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace sonar::sim::own_rays3d {

namespace {

constexpr int P0 = 3, TAU = 6, DXA = 7, DPA = 10, DXB = 13, DPB = 16, E0 = 19, NS = 22;
using State = std::array<double, NS>;
using V3 = std::array<double, 3>;

inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// numpy.searchsorted(a, v, side="right")
inline std::int64_t search_right(const std::vector<double>& a, double v) {
  return static_cast<std::int64_t>(std::upper_bound(a.begin(), a.end(), v) - a.begin());
}

// numpy.interp on an increasing grid, held beyond the ends
double interp(const std::vector<double>& xp, const std::vector<double>& fp, double x) {
  const std::size_t n = xp.size();
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  const std::size_t j = static_cast<std::size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  return slope * (x - xp[j]) + fp[j];
}

double interp_p(const std::vector<double>& xp, const double* fp, double x) {
  const std::size_t n = xp.size();
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  const std::size_t j = static_cast<std::size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  return slope * (x - xp[j]) + fp[j];
}

// --- the medium ---------------------------------------------------------------------------------------------------

struct Med {
  const Medium& m;
  int nzc = 0, nxc = 0, nyc = 0;  // cells per axis
  int n_faces = 2;
  int axes[6] = {2, 2, 0, 0, 0, 0};
  int sides[6] = {-1, 1, 0, 0, 0, 0};
  explicit Med(const Medium& med) : m(med) {
    if (m.kind == 0) {
      nzc = static_cast<int>(m.zg.size()) - 1;
    } else {
      nxc = static_cast<int>(m.xg.size()) - 1;
      nyc = static_cast<int>(m.yg.size()) - 1;
      nzc = static_cast<int>(m.zg.size()) - 1;
      n_faces = 6;
      const int ax[6] = {0, 0, 1, 1, 2, 2}, sd[6] = {-1, 1, -1, 1, -1, 1};
      for (int i = 0; i < 6; ++i) {
        axes[i] = ax[i];
        sides[i] = sd[i];
      }
    }
  }
  std::int64_t cell(double x, double y, double z) const {
    const auto clip = [](std::int64_t v, std::int64_t hi) { return std::min<std::int64_t>(std::max<std::int64_t>(v, 0), hi); };
    if (m.kind == 0) return clip(search_right(m.zg, z) - 1, nzc - 1);
    const std::int64_t ix = clip(search_right(m.xg, x) - 1, nxc - 1), iy = clip(search_right(m.yg, y) - 1, nyc - 1),
                       iz = clip(search_right(m.zg, z) - 1, nzc - 1);
    return (ix * nyc + iy) * nzc + iz;
  }
  void split(std::int64_t cell, std::int64_t& ix, std::int64_t& iy, std::int64_t& iz) const {
    iz = cell % nzc;
    iy = (cell / nzc) % nyc;
    ix = cell / (static_cast<std::int64_t>(nzc) * nyc);
  }
  // c, grad c, Hessian (has_h false: zero)
  double eval(double x, double y, double z, std::int64_t j, double* g, double H[3][3], bool& has_h) const {
    if (m.kind == 0) {
      double c = m.cg[j] + m.gz[j] * (z - m.zg[j]);
      if (m.gx != 0.0 || m.gy != 0.0) c = c + (m.gx * (x - m.ox) + m.gy * (y - m.oy));
      g[0] = m.gx;
      g[1] = m.gy;
      g[2] = m.gz[j];
      has_h = false;
      return c;
    }
    std::int64_t ix, iy, iz;
    split(j, ix, iy, iz);
    const double hx = m.xg[ix + 1] - m.xg[ix], hy = m.yg[iy + 1] - m.yg[iy], hz = m.zg[iz + 1] - m.zg[iz];
    const double sx = (x - m.xg[ix]) / hx, sy = (y - m.yg[iy]) / hy, sz = (z - m.zg[iz]) / hz;
    const std::size_t ny = m.yg.size(), nz = m.zg.size();
    double c = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0, h01 = 0.0, h02 = 0.0, h12 = 0.0;
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        for (int d = 0; d < 2; ++d) {
          const double v = m.C[((ix + a) * ny + (iy + b)) * nz + (iz + d)];
          const double wx = a ? sx : 1.0 - sx, wy = b ? sy : 1.0 - sy, wz = d ? sz : 1.0 - sz;
          const double dx = a ? 1.0 : -1.0, dy = b ? 1.0 : -1.0, dz = d ? 1.0 : -1.0;
          c += wx * wy * wz * v;
          g0 += dx * wy * wz * v;
          g1 += wx * dy * wz * v;
          g2 += wx * wy * dz * v;
          h01 += dx * dy * wz * v;
          h02 += dx * wy * dz * v;
          h12 += wx * dy * dz * v;
        }
    g[0] = g0 / hx;
    g[1] = g1 / hy;
    g[2] = g2 / hz;
    for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 3; ++k) H[i][k] = 0.0;
    H[0][1] = H[1][0] = h01 / (hx * hy);
    H[0][2] = H[2][0] = h02 / (hx * hz);
    H[1][2] = H[2][1] = h12 / (hy * hz);
    has_h = true;
    return c;
  }
  double speed(double x, double y, double z, std::int64_t j) const {
    double g[3], H[3][3] = {};
    bool hh;
    return eval(x, y, z, j, g, H, hh);
  }
  void faces(double x, double y, double z, std::int64_t j, double* f) const {
    if (m.kind == 0) {
      f[0] = z - m.zg[j];
      f[1] = m.zg[j + 1] - z;
      return;
    }
    std::int64_t ix, iy, iz;
    split(j, ix, iy, iz);
    f[0] = x - m.xg[ix];
    f[1] = m.xg[ix + 1] - x;
    f[2] = y - m.yg[iy];
    f[3] = m.yg[iy + 1] - y;
    f[4] = z - m.zg[iz];
    f[5] = m.zg[iz + 1] - z;
  }
  bool neighbour(std::int64_t j, int row, std::int64_t& out) const {
    const std::int64_t step = (row % 2 == 0) ? -1 : 1;
    if (m.kind == 0) {
      out = j + step;
      return out >= 0 && out <= nzc - 1;
    }
    std::int64_t ix, iy, iz;
    split(j, ix, iy, iz);
    bool ok;
    if (row < 2) {
      ix += step;
      ok = ix >= 0 && ix <= nxc - 1;
    } else if (row < 4) {
      iy += step;
      ok = iy >= 0 && iy <= nyc - 1;
    } else {
      iz += step;
      ok = iz >= 0 && iz <= nzc - 1;
    }
    const auto clip = [](std::int64_t v, std::int64_t hi) { return std::min<std::int64_t>(std::max<std::int64_t>(v, 0), hi); };
    out = (clip(ix, nxc - 1) * nyc + clip(iy, nyc - 1)) * nzc + clip(iz, nzc - 1);
    return ok;
  }
};

// --- the bed ------------------------------------------------------------------------------------------------------

struct BedEval {
  const Bed& b;
  explicit BedEval(const Bed& bed) : b(bed) {}
  static void axis(const std::vector<double>& a, double v, std::size_t& lo, std::size_t& hi, double& f) {
    const std::size_t n = a.size();
    v = std::min(std::max(v, a[0]), a[n - 1]);
    std::size_t h = static_cast<std::size_t>(std::upper_bound(a.begin(), a.end(), v) - a.begin());
    h = std::min(std::max<std::size_t>(h, 1), std::max<std::size_t>(n - 1, 1));
    lo = h - 1;
    hi = h;
    f = n == 1 ? 0.0 : (v - a[lo]) / (a[hi] - a[lo]);
  }
  double grid_depth(double X, double Y) const {
    std::size_t i0, i1, j0, j1;
    double fx, fy;
    axis(b.gxs, X, i0, i1, fx);
    axis(b.gys, Y, j0, j1, fy);
    const std::size_t ny = b.gys.size();
    const auto T = [&](std::size_t i, std::size_t j) { return b.table[i * ny + j]; };
    return (T(i0, j0) * (1 - fx) + T(i1, j0) * fx) * (1 - fy) + (T(i0, j1) * (1 - fx) + T(i1, j1) * fx) * fy;
  }
  double depth(double x, double y) const {
    const double X = x + b.sx, Y = y + b.sy;
    const auto& p = b.par;
    switch (b.kind) {
      case 0: return p[0];
      case 1: return p[0] + p[1] * (X - p[3]) + p[2] * (Y - p[4]);
      case 2: return p[0] - p[1] * std::exp(-((X - p[2]) * (X - p[2]) + (Y - p[3]) * (Y - p[3])) / (2.0 * p[4] * p[4]));
      case 3: {
        const double d = (X - p[2]) * p[4] + (Y - p[3]) * p[5];
        return p[0] - p[1] * std::exp(-(d * d) / (2.0 * p[6] * p[6]));
      }
      default: return grid_depth(X, Y);
    }
  }
  void gradient(double x, double y, double& gx, double& gy) const {
    const double X = x + b.sx, Y = y + b.sy;
    const auto& p = b.par;
    switch (b.kind) {
      case 0: gx = gy = 0.0; return;
      case 1: gx = p[1]; gy = p[2]; return;
      case 2: {
        const double bump = p[1] * std::exp(-((X - p[2]) * (X - p[2]) + (Y - p[3]) * (Y - p[3])) / (2.0 * p[4] * p[4]));
        const double bb = bump / (p[4] * p[4]);
        gx = bb * (X - p[2]);
        gy = bb * (Y - p[3]);
        return;
      }
      case 3: {
        const double d = (X - p[2]) * p[4] + (Y - p[3]) * p[5];
        const double g = p[1] * std::exp(-d * d / (2.0 * p[6] * p[6])) * d / (p[6] * p[6]);
        gx = g * p[4];
        gy = g * p[5];
        return;
      }
      default: {
        const double h = b.step;
        gx = (grid_depth(X + h, Y) - grid_depth(X - h, Y)) / (2.0 * h);
        gy = (grid_depth(X, Y + h) - grid_depth(X, Y - h)) / (2.0 * h);
      }
    }
  }
  void hessian(double x, double y, double& dxx, double& dxy, double& dyy) const {
    if (b.kind == 0) {
      dxx = dxy = dyy = 0.0;
      return;
    }
    const double h = b.h_hess;
    double gxp, gyp, gxm, gym, gxq, gyq, gxr, gyr;
    gradient(x + h, y, gxp, gyp);
    gradient(x - h, y, gxm, gym);
    gradient(x, y + h, gxq, gyq);
    gradient(x, y - h, gxr, gyr);
    dxx = (gxp - gxm) / (2 * h);
    dyy = (gyq - gyr) / (2 * h);
    dxy = 0.5 * ((gyp - gym) / (2 * h) + (gxq - gxr) / (2 * h));
  }
};

// --- one ray --------------------------------------------------------------------------------------------------------

struct Tracer {
  const Med& med;
  const BedEval& bed;
  const std::vector<double>&bt_g, &bt_mag, &bt_phase;
  const Params& prm;
  const BedEval& top;
  bool has_top;
  const Extras& ex;

  std::complex<double> surface_coef(double grazing) const {
    if (ex.tt_g.empty()) return std::complex<double>(-1.0, 0.0);
    const double g = std::min(std::max(grazing, 0.0), 0.5 * M_PI);
    const double mag = interp(ex.tt_g, ex.tt_mag, g), ph = interp(ex.tt_g, ex.tt_phase, g);
    return std::complex<double>(mag, 0.0) * std::complex<double>(std::cos(ph), std::sin(ph));
  }
  std::complex<double> bottom_at(double grazing, double x, double y) const {
    if (ex.px.empty()) return bottom(grazing);
    // the nearest node: numpy.rint(numpy.interp(v, a, arange(len(a)))) clipped
    const auto node = [](const std::vector<double>& a, double v) -> std::size_t {
      const std::size_t n = a.size();
      double f;
      if (v <= a[0]) f = 0.0;
      else if (v >= a[n - 1]) f = static_cast<double>(n - 1);
      else {
        const std::size_t j = static_cast<std::size_t>(std::upper_bound(a.begin(), a.end(), v) - a.begin()) - 1;
        f = (1.0 / (a[j + 1] - a[j])) * (v - a[j]) + static_cast<double>(j);
      }
      f = std::nearbyint(f);
      return static_cast<std::size_t>(std::min(std::max(f, 0.0), static_cast<double>(n - 1)));
    };
    const std::size_t ix = node(ex.px, x + bed.b.sx), iy = node(ex.py, y + bed.b.sy);
    const std::int64_t type = ex.pindex[ix * ex.py.size() + iy];
    const std::size_t nn = bt_g.size();
    const double g = std::min(std::max(grazing, 0.0), 0.5 * M_PI);
    const double m = interp_p(bt_g, ex.pmag.data() + type * nn, g), p = interp_p(bt_g, ex.pphase.data() + type * nn, g);
    return std::complex<double>(m, 0.0) * std::complex<double>(std::cos(p), std::sin(p));
  }

  void effective(const State& S, double* g) const {
    if (!med.m.planar) return;
    const double* e = &S[E0];
    const double eg = dot3(e, g);
    for (int k = 0; k < 3; ++k) g[k] = g[k] - e[k] * eg;
  }

  void derivs(const State& S, std::int64_t j, State& d) const {
    double g[3], H[3][3] = {};
    bool hh;
    const double c = med.eval(S[0], S[1], S[2], j, g, H, hh);
    const double c2 = c * c;
    double ge[3] = {g[0], g[1], g[2]};
    effective(S, ge);
    for (int k = 0; k < 3; ++k) {
      d[k] = c * S[P0 + k];
      d[P0 + k] = -ge[k] / c2;
      d[E0 + k] = 0.0;
    }
    d[TAU] = 1.0 / c;
    for (int pair = 0; pair < 2; ++pair) {
      const int dx = pair == 0 ? DXA : DXB, dp = pair == 0 ? DPA : DPB;
      const double* DX = &S[dx];
      const double gd = dot3(g, DX);
      double dG[3] = {0.0, 0.0, 0.0};
      if (hh)
        for (int i = 0; i < 3; ++i) dG[i] = H[i][0] * DX[0] + H[i][1] * DX[1] + H[i][2] * DX[2];
      if (med.m.planar) {
        const double* e = &S[E0];
        const double edG = dot3(e, dG);
        for (int i = 0; i < 3; ++i) dG[i] = dG[i] - e[i] * edG;
        if (dx == DXB) {
          const double de[3] = {-e[1], e[0], 0.0};
          const double eg = dot3(e, g), deg = dot3(de, g);
          for (int i = 0; i < 3; ++i) dG[i] = dG[i] - de[i] * eg - e[i] * deg;
        }
      }
      const double f = 2.0 * gd / (c2 * c);
      for (int i = 0; i < 3; ++i) {
        d[dx + i] = gd * S[P0 + i] + c * S[dp + i];
        d[dp + i] = -dG[i] / c2 + f * ge[i];
      }
    }
  }

  State step(const State& S, std::int64_t j, double h) const {
    State k1, k2, k3, k4, tmp, out;
    derivs(S, j, k1);
    if (med.m.homogeneous) {
      for (int i = 0; i < NS; ++i) out[i] = S[i] + h * k1[i];
      return out;
    }
    for (int i = 0; i < NS; ++i) tmp[i] = S[i] + 0.5 * h * k1[i];
    derivs(tmp, j, k2);
    for (int i = 0; i < NS; ++i) tmp[i] = S[i] + 0.5 * h * k2[i];
    derivs(tmp, j, k3);
    for (int i = 0; i < NS; ++i) tmp[i] = S[i] + h * k3[i];
    derivs(tmp, j, k4);
    for (int i = 0; i < NS; ++i) out[i] = S[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    const double c = med.speed(out[0], out[1], out[2], j);
    const double nrm = c * std::sqrt(out[3] * out[3] + out[4] * out[4] + out[5] * out[5]);
    for (int k = 0; k < 3; ++k) out[P0 + k] /= nrm;
    return out;
  }

  int clearance(const State& S, std::int64_t j, double* d) const {
    med.faces(S[0], S[1], S[2], j, d);
    const int nf = med.n_faces;
    d[nf] = has_top ? S[2] - top.depth(S[0], S[1]) : S[2];
    d[nf + 1] = bed.depth(S[0], S[1]) - S[2];
    return nf + 2;
  }
  double min_clear(const State& S, std::int64_t j) const {
    double d[8];
    const int n = clearance(S, j, d);
    double v = d[0];
    for (int i = 1; i < n; ++i) v = std::min(v, d[i]);
    return v;
  }

  double step_limit(const State& S, std::int64_t j) const {
    const double c = med.speed(S[0], S[1], S[2], j);
    const double t[3] = {c * S[3], c * S[4], c * S[5]};
    double d[8];
    const int n = clearance(S, j, d);
    double gx, gy, ax_ = 0.0, ay_ = 0.0;
    bed.gradient(S[0], S[1], gx, gy);
    if (has_top) top.gradient(S[0], S[1], ax_, ay_);
    double reach = std::numeric_limits<double>::infinity();
    for (int r = 0; r < n; ++r) {
      double rate;
      if (r < med.n_faces) rate = -med.sides[r] * t[med.axes[r]];
      else if (r == med.n_faces) rate = t[2] - ax_ * t[0] - ay_ * t[1];
      else rate = gx * t[0] + gy * t[1] - t[2];
      double rc = rate < 0.0 ? d[r] / -rate : std::numeric_limits<double>::infinity();
      if (r == n - 1 || (r == n - 2 && has_top)) rc = std::max(rc, prm.h_bed);
      reach = std::min(reach, rc);
    }
    return std::max(std::min(prm.h_max, reach), 1e-9);
  }

  State land(const State& S0, std::int64_t j, double& h) const {
    State S1 = step(S0, j, h);
    const double d = min_clear(S1, j);
    const double tol = prm.tol;
    if (!(d < -tol)) return S1;
    double lo = 0.0, hi = h, f_lo = tol, f_hi = d, x = hi, fx = f_hi;
    int side = 0;
    bool done = false;
    for (int it = 0; it < 80; ++it) {
      const double den = f_hi - f_lo;
      double xn = den != 0.0 ? (lo * f_hi - hi * f_lo) / den : 0.5 * (lo + hi);
      if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
      const double fn = min_clear(step(S0, j, xn), j);
      if (!done) {
        x = xn;
        fx = fn;
      }
      done = done || std::abs(fx) <= tol || hi - lo < 1e-12;
      if (done) break;
      const bool left = fx > 0.0;
      if (left) {
        lo = x;
        f_lo = fx;
      } else {
        hi = x;
        f_hi = fx;
      }
      if (left && side == 1) f_hi = 0.5 * f_hi;
      if (!left && side == -1) f_lo = 0.5 * f_lo;
      side = left ? 1 : -1;
    }
    if (fx < -tol) x = lo;
    h = x;
    return step(S0, j, x);
  }

  static double jac(const State& S, double c) {
    const double t[3] = {c * S[3], c * S[4], c * S[5]};
    const double* a = &S[DXA];
    const double* b = &S[DXB];
    const double cr[3] = {b[1] * a[2] - b[2] * a[1], b[2] * a[0] - b[0] * a[2], b[0] * a[1] - b[1] * a[0]};
    return dot3(t, cr);
  }

  std::complex<double> bottom(double grazing) const {
    const double g = std::min(std::max(grazing, 0.0), 0.5 * M_PI);
    const double mag = interp(bt_g, bt_mag, g), ph = interp(bt_g, bt_phase, g);
    return std::complex<double>(mag, 0.0) * std::complex<double>(std::cos(ph), std::sin(ph));
  }

  // own_rays3d._transform for one ray; dn(dx_hit, is_beta, out) gives the normal's change
  template <class DN>
  void transform(State& s, const double* n, DN&& dn_of, const double* gu, const double* gu_new, bool reflect) const {
    const double p[3] = {s[3], s[4], s[5]};
    const double c = 1.0 / std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    const double t[3] = {c * p[0], c * p[1], c * p[2]};
    double tn = dot3(t, n);
    if (!(std::abs(tn) > 1e-12)) tn = tn < 0 ? -1e-12 : 1e-12;
    const double pn = dot3(p, n);
    double p_new[3];
    for (int k = 0; k < 3; ++k) p_new[k] = reflect ? p[k] - 2.0 * pn * n[k] : p[k];
    const double t_new[3] = {c * p_new[0], c * p_new[1], c * p_new[2]};
    for (int pair = 0; pair < 2; ++pair) {
      const int dx = pair == 0 ? DXA : DXB, dp = pair == 0 ? DPA : DPB;
      const double DX[3] = {s[dx], s[dx + 1], s[dx + 2]}, DP[3] = {s[dp], s[dp + 1], s[dp + 2]};
      const double ds = -dot3(DX, n) / tn;
      double dx_hit[3];
      for (int k = 0; k < 3; ++k) dx_hit[k] = DX[k] + t[k] * ds;
      if (reflect) {
        double dpi[3];
        for (int k = 0; k < 3; ++k) dpi[k] = DP[k] + gu[k] * ds;
        double dn[3];
        dn_of(dx_hit, dx == DXB, dn);
        const double dpin = dot3(dpi, n), pdn = dot3(p, dn);
        for (int k = 0; k < 3; ++k) {
          const double dph = dpi[k] - 2.0 * dpin * n[k] - 2.0 * pdn * n[k] - 2.0 * pn * dn[k];
          s[dx + k] = dx_hit[k] - t_new[k] * ds;
          s[dp + k] = dph - gu[k] * ds;
        }
      } else {
        for (int k = 0; k < 3; ++k) {
          s[dp + k] = DP[k] + (gu[k] - gu_new[k]) * ds;
          s[dx + k] = dx_hit[k] - t[k] * ds;
        }
      }
    }
    for (int k = 0; k < 3; ++k) s[3 + k] = p_new[k];
  }

  void events(State& s, std::int64_t& jj, std::int64_t& ns, std::int64_t& nb, std::complex<double>& refl,
              std::int64_t& last_kind, std::complex<double>& last_coef) const {
    double d[8];
    clearance(s, jj, d);
    const int nf = med.n_faces;
    bool edge[8];
    for (int i = 0; i < nf + 2; ++i) edge[i] = d[i] <= 10.0 * prm.tol;
    double g[3], H[3][3] = {};
    bool hh;
    const double c = med.eval(s[0], s[1], s[2], jj, g, H, hh);
    effective(s, g);
    double t[3] = {c * s[3], c * s[4], c * s[5]};
    const double gu[3] = {-g[0] / (c * c), -g[1] / (c * c), -g[2] / (c * c)};
    const double* e = &s[E0];
    const double ev[3] = {e[0], e[1], e[2]};
    const bool planar = med.m.planar;
    for (int which = 0; which < 2; ++which) {  // the surface, then the bed
      const bool has = which == 1 || has_top;
      const BedEval& bd = which == 0 ? top : bed;
      const double sg = which == 0 ? -1.0 : 1.0;
      double gxb = 0.0, gyb = 0.0;
      if (has) bd.gradient(s[0], s[1], gxb, gyb);
      const double L = std::sqrt(1.0 + gxb * gxb + gyb * gyb);
      const double nw[3] = {sg * gxb / L, sg * gyb / L, -sg / L};
      double nuse[3] = {nw[0], nw[1], nw[2]};
      double Lp = 1.0;
      if (planar) {
        const double en = dot3(ev, nw);
        double v[3];
        for (int k = 0; k < 3; ++k) v[k] = nw[k] - ev[k] * en;
        Lp = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (int k = 0; k < 3; ++k) nuse[k] = v[k] / Lp;
      }
      if (!(edge[nf + which] && dot3(t, nuse) < 0.0)) continue;
      const double sin_g = std::min(std::max(-dot3(t, nuse), 0.0), 1.0);
      double hxx = 0.0, hxy = 0.0, hyy = 0.0;
      if (has) bd.hessian(s[0], s[1], hxx, hxy, hyy);
      auto dn_of = [&](const double* dxh, bool isb, double* out) {
        const double dm[3] = {sg * (hxx * dxh[0] + hxy * dxh[1]), sg * (hxy * dxh[0] + hyy * dxh[1]), 0.0};
        const double ndm = dot3(nw, dm);
        double dn[3];
        for (int k = 0; k < 3; ++k) dn[k] = (dm[k] - nw[k] * ndm) / L;
        if (!planar) {
          for (int k = 0; k < 3; ++k) out[k] = dn[k];
          return;
        }
        const double edn = dot3(ev, dn);
        double dv[3];
        for (int k = 0; k < 3; ++k) dv[k] = dn[k] - ev[k] * edn;
        if (isb) {
          const double de[3] = {-ev[1], ev[0], 0.0};
          const double en = dot3(ev, nw), den = dot3(de, nw);
          for (int k = 0; k < 3; ++k) dv[k] = dv[k] - de[k] * en - ev[k] * den;
        }
        const double ndv = dot3(nuse, dv);
        for (int k = 0; k < 3; ++k) out[k] = (dv[k] - nuse[k] * ndv) / Lp;
      };
      if (which == 0 && !has_top)
        transform(s, nuse, [](const double*, bool, double* o) { o[0] = o[1] = o[2] = 0.0; }, gu, nullptr, true);
      else
        transform(s, nuse, dn_of, gu, nullptr, true);
      const double gr = std::asin(sin_g);
      const std::complex<double> rc = which == 0 ? surface_coef(gr) : bottom_at(gr, s[0], s[1]);
      if (which == 0) ns += 1; else nb += 1;
      refl *= rc;
      last_kind = which == 0 ? 1 : 2;
      last_coef = rc;
      for (int k = 0; k < 3; ++k) t[k] = c * s[3 + k];
    }
    bool done = edge[nf];
    for (int row = 0; row < nf && !done; ++row) {
      const int ax = med.axes[row], sd = med.sides[row];
      const bool moving = (sd * t[ax]) > 0.0;
      std::int64_t nj;
      const bool ok = med.neighbour(jj, row, nj);
      if (edge[row] && moving && ok) {
        double gn[3], Hn[3][3] = {};
        bool hn;
        med.eval(s[0], s[1], s[2], nj, gn, Hn, hn);
        effective(s, gn);
        const double gun[3] = {-gn[0] / (c * c), -gn[1] / (c * c), -gn[2] / (c * c)};
        double nrm[3] = {0.0, 0.0, 0.0};
        nrm[ax] = 1.0;
        transform(s, nrm, [](const double*, bool, double* o) { o[0] = o[1] = o[2] = 0.0; }, gu, gun, false);
        jj = nj;
        done = true;
      }
    }
  }
};

}  // namespace

void Crossings::append(const Crossings& o) {
  ray.insert(ray.end(), o.ray.begin(), o.ray.end());
  ir.insert(ir.end(), o.ir.begin(), o.ir.end());
  m.insert(m.end(), o.m.begin(), o.m.end());
  ns.insert(ns.end(), o.ns.begin(), o.ns.end());
  nb.insert(nb.end(), o.nb.begin(), o.nb.end());
  nc.insert(nc.end(), o.nc.begin(), o.nc.end());
  last_kind.insert(last_kind.end(), o.last_kind.begin(), o.last_kind.end());
  for (auto [dst, src] : {std::pair{&x, &o.x}, {&y, &o.y}, {&z, &o.z}, {&tau, &o.tau}, {&c, &o.c}, {&J, &o.J}, {&t, &o.t},
                          {&dxa, &o.dxa}, {&dxb, &o.dxb}, {&dpa, &o.dpa}, {&dpb, &o.dpb}, {&gu, &o.gu}})
    dst->insert(dst->end(), src->begin(), src->end());
  refl.insert(refl.end(), o.refl.begin(), o.refl.end());
  last_coef.insert(last_coef.end(), o.last_coef.begin(), o.last_coef.end());
}

Crossings trace(const Medium& medium, const Bed& bed_desc, const std::vector<double>& bt_g, const std::vector<double>& bt_mag,
                const std::vector<double>& bt_phase, const std::vector<double>& alpha, const std::vector<double>& beta,
                double zs, const std::vector<double>& ranges, const Params& prm, const Extras& ex) {
  const Med med(medium);
  const BedEval bed(bed_desc);
  const BedEval topev(ex.top);
  const bool has_top = ex.has_top;
  const Tracer tr{med, bed, bt_g, bt_mag, bt_phase, prm, topev, has_top, ex};
  const std::int64_t na = static_cast<std::int64_t>(alpha.size()), nbeta = static_cast<std::int64_t>(beta.size());
  const std::int64_t n = na * nbeta;
  const std::size_t nr = ranges.size();
  std::vector<Crossings> per_ray(static_cast<std::size_t>(n));
#pragma omp parallel for schedule(dynamic, 8)
  for (std::int64_t ray = 0; ray < n; ++ray) {
    Crossings& out = per_ray[static_cast<std::size_t>(ray)];
    const double A = alpha[ray / nbeta], B = beta[ray % nbeta];
    std::int64_t j = med.cell(0.0, 0.0, zs);
    const double c0 = med.speed(0.0, 0.0, zs, j);
    State S{};
    S[2] = zs;
    const double ca = std::cos(A), sa = std::sin(A), cb = std::cos(B), sb = std::sin(B);
    S[3] = ca * cb / c0;
    S[4] = ca * sb / c0;
    S[5] = sa / c0;
    S[10] = -sa * cb / c0;
    S[11] = -sa * sb / c0;
    S[12] = ca / c0;
    S[16] = -ca * sb / c0;
    S[17] = ca * cb / c0;
    if (medium.planar) {
      S[19] = -sb;
      S[20] = cb;
    }
    std::int64_t ns = 0, nb = 0, nc = 0, last_kind = 0, stuck = 0;
    std::complex<double> refl(1.0, 0.0), last_coef(1.0, 0.0);
    std::vector<std::int32_t> crossings(nr, 0);
    for (int it = 0; it < 1000000; ++it) {
      const State S0 = S;
      double h = tr.step_limit(S0, j);
      const State S1 = tr.land(S0, j, h);
      const double J0 = Tracer::jac(S0, med.speed(S0[0], S0[1], S0[2], j));
      const double J1 = Tracer::jac(S1, med.speed(S1[0], S1[1], S1[2], j));
      // the crossings of the range cylinders inside the step
      const double r0 = std::hypot(S0[0], S0[1]), r1 = std::hypot(S1[0], S1[1]);
      const double rlo = std::min(r0, r1), rhi = std::max(r0, r1);
      const std::int64_t a = search_right(ranges, rlo), b = search_right(ranges, rhi);
      const bool outward = r1 > r0;
      for (std::int64_t k = 0; k < b - a; ++k) {
        const std::int64_t irr = outward ? a + k : b - 1 - k;
        const std::int64_t mm = crossings[irr]++;
        if (mm >= prm.max_crossings) continue;
        const double R = ranges[irr];
        const double dlx = S1[0] - S0[0], dly = S1[1] - S0[1];
        const double qa = std::max(dlx * dlx + dly * dly, 1e-300), qb = S0[0] * dlx + S0[1] * dly,
                     qc = (S0[0] * S0[0] + S0[1] * S0[1]) - R * R;
        const double disc = std::sqrt(std::max(qb * qb - qa * qc, 0.0));
        double u = outward ? (-qb + disc) / qa : (-qb - disc) / qa;
        u = std::min(std::max(u, 0.0), 1.0);
        State Sc = tr.step(S0, j, u * h);
        double c = med.speed(Sc[0], Sc[1], Sc[2], j);
        const double rr = std::hypot(Sc[0], Sc[1]);
        const double rh0 = Sc[0] / std::max(rr, 1e-300), rh1 = Sc[1] / std::max(rr, 1e-300);
        const double trr = c * Sc[3] * rh0 + c * Sc[4] * rh1;
        const double ds = std::abs(trr) > 1e-9 ? (R - rr) / trr : 0.0;
        State dS;
        tr.derivs(Sc, j, dS);
        for (int i = 0; i < NS; ++i) Sc[i] = Sc[i] + ds * dS[i];
        double g[3], H[3][3] = {};
        bool hh;
        c = med.eval(Sc[0], Sc[1], Sc[2], j, g, H, hh);
        tr.effective(Sc, g);
        const double Jc = Tracer::jac(Sc, c);
        out.ray.push_back(ray);
        out.ir.push_back(irr);
        out.m.push_back(mm);
        out.x.push_back(Sc[0]);
        out.y.push_back(Sc[1]);
        out.z.push_back(Sc[2]);
        out.tau.push_back(Sc[TAU]);
        for (int q = 0; q < 3; ++q) {
          out.t.push_back(c * Sc[3 + q]);
          out.dxa.push_back(Sc[DXA + q]);
          out.dxb.push_back(Sc[DXB + q]);
          out.dpa.push_back(Sc[DPA + q]);
          out.dpb.push_back(Sc[DPB + q]);
          out.gu.push_back(-g[q] / (c * c));
        }
        out.c.push_back(c);
        out.J.push_back(Jc);
        out.ns.push_back(ns);
        out.nb.push_back(nb);
        out.nc.push_back(nc + ((J0 * Jc < 0.0) ? 1 : 0));
        out.refl.push_back(refl);
        out.last_kind.push_back(last_kind);
        out.last_coef.push_back(last_coef);
      }
      nc += (J0 * J1 < 0.0) ? 1 : 0;
      stuck = h < 1e-10 ? stuck + 1 : 0;
      S = S1;
      tr.events(S, j, ns, nb, refl, last_kind, last_coef);
      const double r = std::hypot(S[0], S[1]);
      bool gone = (r > prm.r_box) || (std::abs(refl) < prm.min_coefficient) || (ns + nb > prm.max_bounces);
      gone = gone || (S[TAU] > prm.tau_max) || (stuck > 50) || (S[2] < (has_top ? topev.depth(S[0], S[1]) : 0.0) - 1.0);
      gone = gone || S[2] > bed.depth(S[0], S[1]) + 1.0;
      if (gone) break;
    }
  }
  Crossings all;
  for (const auto& c : per_ray) all.append(c);
  return all;
}

}  // namespace sonar::sim::own_rays3d
