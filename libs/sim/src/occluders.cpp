// Scene.visible's sphere, box and capsule tests in C++ (sonar-7n1z). See occluders.hpp. Each expression is the NumPy
// one of python/gpusonar/sim/scene.py, in its order: sums over x, y, z left to right, np.clip as min(max(x, lo), hi),
// np.linalg.norm as sqrt of the left-to-right sum of squares. Compiled with -ffp-contract=off.
#include "sonar/sim/occluders.hpp"

#include <cmath>
#include <limits>

#include "sonar/core/parallel.hpp"

namespace sonar::sim {

namespace {

inline double clip(double x, double lo, double hi) {   // np.clip: NaN stays NaN
  if (std::isnan(x)) return x;
  return x < lo ? lo : (x > hi ? hi : x);
}

inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

inline double nmin(double a, double b) { return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : (a < b ? a : b); }
inline double nmax(double a, double b) { return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : (a > b ? a : b); }

bool sphere_clear(const double* s, const double* d, const Occluder& o, double t_end) {
  const double c[3] = {o.v[0], o.v[1], o.v[2]};
  const double r = 0.999 * o.v[3];
  const double cs[3] = {c[0] - s[0], c[1] - s[1], c[2] - s[2]};
  const double dd = dot3(d, d);
  const double t = clip(dot3(cs, d) / (dd > 1e-30 ? dd : 1e-30), 0.0, t_end);
  double q[3];
  for (int x = 0; x < 3; ++x) q[x] = (s[x] + t * d[x]) - c[x];
  return std::sqrt(dot3(q, q)) >= r;
}

bool box_clear(const double* s, const double* d, const Occluder& o, double t_end) {
  const double inf = std::numeric_limits<double>::infinity();
  double enter = -inf, leave = inf;
  for (int x = 0; x < 3; ++x) {
    const double lo = o.v[x] + 1e-4, hi = o.v[3 + x] - 1e-4;
    double near_t, far_t;
    if (std::abs(d[x]) > 0.0) {
      const double t0 = (lo - s[x]) / d[x], t1 = (hi - s[x]) / d[x];
      near_t = nmin(t0, t1);
      far_t = nmax(t0, t1);
    } else {
      const bool inside = (s[x] >= lo) && (s[x] <= hi);
      near_t = inside ? -inf : inf;
      far_t = inside ? inf : -inf;
    }
    enter = x == 0 ? near_t : nmax(enter, near_t);     // near.max(axis=1)
    leave = x == 0 ? far_t : nmin(leave, far_t);       // far.min(axis=1)
  }
  return !((enter < leave) && (leave > 0.0) && (enter < t_end));
}

bool capsule_clear(const double* s, const double* d, const Occluder& o, double t_end) {
  const double p0[3] = {o.v[0], o.v[1], o.v[2]};
  const double e[3] = {o.v[3] - p0[0], o.v[4] - p0[1], o.v[5] - p0[2]};
  const double r = 0.999 * o.v[6];
  const double w[3] = {s[0] - p0[0], s[1] - p0[1], s[2] - p0[2]};
  const double dd = dot3(d, d);
  const double aa = dd > 1e-30 ? dd : 1e-30;
  const double ee = dot3(e, e);
  const double bb = dot3(d, e), cc = dot3(d, w), ff = dot3(e, w);
  const double denom = aa * ee - bb * bb;
  double t = 0.0;
  if (denom > 1e-12 * aa * ee) t = clip((bb * ff - cc * ee) / (denom > 1e-30 ? denom : 1e-30), 0.0, t_end);
  double u = (bb * t + ff) / ee;
  if (u < 0.0) {
    t = clip(-cc / aa, 0.0, t_end);
  } else if (u > 1.0) {
    t = clip((bb - cc) / aa, 0.0, t_end);
  }
  u = clip(u, 0.0, 1.0);
  double q[3];
  for (int x = 0; x < 3; ++x) q[x] = (w[x] + t * d[x]) - u * e[x];
  return std::sqrt(dot3(q, q)) >= r;
}

}  // namespace

void occluders_visible(const double* sensor, const double* points, std::int64_t n, const Occluder* occluders,
                       std::int64_t n_occluders, double t_end, std::uint8_t* visible) {
  if (n <= 0 || n_occluders <= 0) return;
  constexpr std::int64_t kBlock = 4096;
  const std::int64_t n_blocks = (n + kBlock - 1) / kBlock;
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t i1 = std::min(n, (blk + 1) * kBlock);
    for (std::int64_t i = blk * kBlock; i < i1; ++i) {
      if (!visible[i]) continue;
      const double d[3] = {points[3 * i] - sensor[0], points[3 * i + 1] - sensor[1], points[3 * i + 2] - sensor[2]};
      bool ok = true;
      for (std::int64_t k = 0; k < n_occluders && ok; ++k) {
        const Occluder& o = occluders[k];
        if (o.kind == OccluderKind::Sphere) {
          ok = sphere_clear(sensor, d, o, t_end);
        } else if (o.kind == OccluderKind::Box) {
          ok = box_clear(sensor, d, o, t_end);
        } else {
          ok = capsule_clear(sensor, d, o, t_end);
        }
      }
      visible[i] = ok ? 1 : 0;
    }
  });
}

}  // namespace sonar::sim
