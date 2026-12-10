// CUDA backend of the triangle-mesh targets (sonar-7n1z): MeshBvh::po_evaluate and MeshBvh::sbr_evaluate of
// mesh_targets.cpp, one device thread a facet (physical optics) or a ray tube (shooting and bouncing rays), with the
// LBVH traversal, the Moller-Trumbore test and the planar-triangle phase integral written out again for the device in
// the host's order of operations, double precision throughout. The host code is not changed and stays the reference;
// the two agree to a float tolerance (fused multiply-adds and the device's sin/cos/exp differ in the last bits), held by
// tests/python/test_mesh_cuda.py. Sources and equations: mesh_targets.cpp / python/gpusonar/sim/mesh_targets.py.
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include "sonar/core/parallel_cuda.hpp"
#include "sonar/sim/mesh_targets.hpp"

namespace sonar::sim {

namespace {

constexpr double kPiD = 3.14159265358979323846;

struct Cx {
  double re, im;
};
SONAR_HD inline Cx cmul(Cx a, Cx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
SONAR_HD inline Cx cscale(double s, Cx a) { return {s * a.re, s * a.im}; }
SONAR_HD inline Cx cexpi(double phi) { return {::cos(phi), ::sin(phi)}; }

SONAR_HD inline double dmin(double a, double b) { return (b < a) ? b : a; }   // std::min
SONAR_HD inline double dmax(double a, double b) { return (a < b) ? b : a; }   // std::max

/// Device pointers of a MeshBvh (MeshBvhArrays after upload).
struct DevBvh {
  std::int64_t n_faces;
  std::int64_t leaf_base;
  bool two_sided;
  double max_edge_max;
  const std::int64_t* order;
  const Vec3d* leaf_v0;
  const Vec3d* leaf_e1;
  const Vec3d* leaf_e2;
  const double* leaf_edge_prod;
  const Vec3d* bmin;
  const Vec3d* bmax;
  const Vec3d* v0;
  const Vec3d* v1;
  const Vec3d* v2;
  const double* areas;
  const Vec3d* normals;
  const Vec3d* centroids;
  const Cx* reflection;
};

struct Slab {
  Vec3d orig, inv_d;
  bool nz_x, nz_y, nz_z;
};

SONAR_HD inline Vec3d unit3(const Vec3d& v) {
  const double n = dmax(::sqrt(dot(v, v)), 1e-300);   // unit_vec3 of mesh_targets.cpp
  return {v.x / n, v.y / n, v.z / n};
}

SONAR_HD inline Slab make_slab(const Vec3d& orig, const Vec3d& dir) {
  Slab rs{};
  rs.orig = orig;
  rs.nz_x = ::fabs(dir.x) > 1e-30;
  rs.nz_y = ::fabs(dir.y) > 1e-30;
  rs.nz_z = ::fabs(dir.z) > 1e-30;
  rs.inv_d.x = rs.nz_x ? (1.0 / dir.x) : 0.0;
  rs.inv_d.y = rs.nz_y ? (1.0 / dir.y) : 0.0;
  rs.inv_d.z = rs.nz_z ? (1.0 / dir.z) : 0.0;
  return rs;
}

SONAR_HD inline void slab_axis(bool nz, double o, double inv, double lo, double hi, double& near_t, double& far_t) {
  const double inf = static_cast<double>(INFINITY);
  if (nz) {
    const double t0 = (lo - o) * inv;
    const double t1 = (hi - o) * inv;
    near_t = dmin(t0, t1);
    far_t = dmax(t0, t1);
  } else {
    const bool in = (o >= lo) && (o <= hi);
    near_t = in ? -inf : inf;
    far_t = in ? inf : -inf;
  }
}

SONAR_HD inline bool slab_hit(const Slab& rs, const Vec3d& bmin, const Vec3d& bmax, double t_min, double t_max,
                              double& enter_out) {
  double nx, fx, ny, fy, nz, fz;
  slab_axis(rs.nz_x, rs.orig.x, rs.inv_d.x, bmin.x, bmax.x, nx, fx);
  slab_axis(rs.nz_y, rs.orig.y, rs.inv_d.y, bmin.y, bmax.y, ny, fy);
  slab_axis(rs.nz_z, rs.orig.z, rs.inv_d.z, bmin.z, bmax.z, nz, fz);
  const double enter = dmax(nx, dmax(ny, nz));
  const double leave = dmin(fx, dmin(fy, fz));
  enter_out = enter;
  return (enter <= leave) && (leave >= t_min) && (enter <= t_max);
}

SONAR_HD inline bool moller(const Vec3d& orig, const Vec3d& dir, double dir_norm, const Vec3d& v0, const Vec3d& e1,
                            const Vec3d& e2, double edge_prod, double t_min, double t_max, double& t_out) {
  const double eps = MeshBvh::kBaryEps;
  const Vec3d h = cross(dir, e2);
  const double det = dot(e1, h);
  const double scale = dmax(dir_norm * edge_prod, 1e-30);
  if (!(::fabs(det) > 1e-12 * scale)) return false;
  const double inv_det = 1.0 / det;
  const Vec3d s = orig - v0;
  const double u = inv_det * dot(s, h);
  if (u < -eps || u > 1.0 + eps) return false;
  const Vec3d q = cross(s, e1);
  const double v = inv_det * dot(dir, q);
  if (v < -eps || (u + v) > 1.0 + eps) return false;
  const double t = inv_det * dot(e2, q);
  if (!(t > t_min && t < t_max)) return false;
  t_out = t;
  return true;
}

SONAR_HD inline bool child_exists(const DevBvh& b, std::int64_t node) {
  return node < b.leaf_base || (node - b.leaf_base) < b.n_faces;
}

SONAR_HD bool occluded_one(const DevBvh& b, const Vec3d& origin, const Vec3d& target, double t_min, double t_max,
                           std::int64_t ignore_face) {
  if (b.n_faces <= 0) return false;
  const Vec3d dir = target - origin;
  const Slab rs = make_slab(origin, dir);
  double enter_root = 0.0;
  if (!slab_hit(rs, b.bmin[1], b.bmax[1], t_min, t_max, enter_root)) return false;
  const double dir_norm = ::sqrt(dot(dir, dir));
  std::int64_t stack[64];
  int sp = 0;
  stack[sp++] = 1;
  while (sp > 0) {
    const std::int64_t node = stack[--sp];
    if (node >= b.leaf_base) {
      const std::int64_t li = node - b.leaf_base;
      if (li < b.n_faces && b.order[li] != ignore_face) {
        double t_val = 0.0;
        if (moller(origin, dir, dir_norm, b.leaf_v0[li], b.leaf_e1[li], b.leaf_e2[li], b.leaf_edge_prod[li], t_min,
                   t_max, t_val)) {
          return true;
        }
      }
      continue;
    }
    const std::int64_t left = 2 * node, right = left + 1;
    double el = 0.0, er = 0.0;
    const bool hl = child_exists(b, left) && slab_hit(rs, b.bmin[left], b.bmax[left], t_min, t_max, el);
    const bool hr = child_exists(b, right) && slab_hit(rs, b.bmin[right], b.bmax[right], t_min, t_max, er);
    if (hl && hr) {
      if (el <= er) {
        stack[sp++] = right;
        stack[sp++] = left;
      } else {
        stack[sp++] = left;
        stack[sp++] = right;
      }
    } else if (hl) {
      stack[sp++] = left;
    } else if (hr) {
      stack[sp++] = right;
    }
  }
  return false;
}

SONAR_HD bool first_hit_one(const DevBvh& b, const Vec3d& origin, const Vec3d& dir, double t_min, double t_max,
                            std::int64_t ignore_face, double& best_t, std::int64_t& best_face, Vec3d& best_point) {
  const double inf = static_cast<double>(INFINITY);
  best_t = inf;
  best_face = -1;
  best_point = origin;
  if (b.n_faces <= 0) return false;
  const Slab rs = make_slab(origin, dir);
  double enter_root = 0.0;
  if (!slab_hit(rs, b.bmin[1], b.bmax[1], t_min, t_max, enter_root)) return false;
  const double dir_norm = ::sqrt(dot(dir, dir));
  double slab_tmax = t_max;
  std::int64_t best_leaf = b.n_faces;
  std::int64_t stack[64];
  int sp = 0;
  stack[sp++] = 1;
  while (sp > 0) {
    const std::int64_t node = stack[--sp];
    if (node >= b.leaf_base) {
      const std::int64_t li = node - b.leaf_base;
      if (li < b.n_faces) {
        const std::int64_t orig_face = b.order[li];
        if (orig_face != ignore_face) {
          double t_val = 0.0;
          if (moller(origin, dir, dir_norm, b.leaf_v0[li], b.leaf_e1[li], b.leaf_e2[li], b.leaf_edge_prod[li], t_min,
                     t_max, t_val)) {
            if (t_val < best_t || (t_val == best_t && li < best_leaf)) {
              best_t = t_val;
              best_face = orig_face;
              best_leaf = li;
              const double padded = best_t * (1.0 + 1e-12) + 1e-12;
              if (padded < slab_tmax) slab_tmax = padded;
            }
          }
        }
      }
      continue;
    }
    const std::int64_t left = 2 * node, right = left + 1;
    double el = 0.0, er = 0.0;
    const bool hl = child_exists(b, left) && slab_hit(rs, b.bmin[left], b.bmax[left], t_min, slab_tmax, el);
    const bool hr = child_exists(b, right) && slab_hit(rs, b.bmin[right], b.bmax[right], t_min, slab_tmax, er);
    if (hl && hr) {
      if (el <= er) {
        stack[sp++] = right;
        stack[sp++] = left;
      } else {
        stack[sp++] = left;
        stack[sp++] = right;
      }
    } else if (hl) {
      stack[sp++] = left;
    } else if (hr) {
      stack[sp++] = right;
    }
  }
  if (best_face >= 0) {
    best_point = origin + dir * best_t;
    return true;
  }
  return false;
}

/// triangle_phase_integral_one of mesh_targets.cpp.
SONAR_HD Cx phase_integral(const Vec3d& v0, const Vec3d& v1, const Vec3d& v2, double area, const Vec3d& q) {
  const Vec3d sum = v0 + v1 + v2;
  const Vec3d xc{sum.x / 3.0, sum.y / 3.0, sum.z / 3.0};
  const double phi0 = dot(v0 - xc, q), phi1 = dot(v1 - xc, q), phi2 = dot(v2 - xc, q);
  double ps0 = phi0, ps1 = phi1, ps2 = phi2, tmp;
  if (ps0 > ps1) { tmp = ps0; ps0 = ps1; ps1 = tmp; }
  if (ps1 > ps2) { tmp = ps1; ps1 = ps2; ps2 = tmp; }
  if (ps0 > ps1) { tmp = ps0; ps0 = ps1; ps1 = tmp; }
  const bool upper_closer = (ps2 - ps1) <= (ps1 - ps0);
  const double phi_a = upper_closer ? ps0 : ps2;
  const double phi_b = upper_closer ? ps1 : ps0;
  const double phi_c = upper_closer ? ps2 : ps1;
  const double mu = 0.5 * (phi_b + phi_c);
  const double delta = phi_c - phi_b;
  const double dphi = mu - phi_a;
  if (::fabs(dphi) > 1e-2) {
    const double w1 = phi_b - phi_a, w2 = phi_c - phi_a;
    const double x_sinc = 0.5 * delta / kPiD;
    const double y = kPiD * (x_sinc == 0.0 ? 1.0e-20 : x_sinc);
    const double sinc_val = ::sin(y) / y;
    const Cx exp_ia = cexpi(phi_a), exp_id = cexpi(dphi);
    const Cx bracket{::cos(0.5 * delta), -dphi * sinc_val};
    Cx inner = cmul(exp_id, bracket);
    inner.re -= 1.0;
    const Cx num = cmul(cscale(2.0 * area, exp_ia), inner);
    const double den = w1 * w2;
    return {num.re / den, num.im / den};
  }
  const double s2 = phi0 * phi0 + phi1 * phi1 + phi2 * phi2;
  const double p3 = phi0 * phi1 * phi2;
  const Cx t{1.0 - s2 / 24.0 + (s2 * s2) / 1440.0, -p3 / 60.0};
  return cscale(area, t);
}

SONAR_HD void virtual_bounce(const Vec3d& p_start, const Vec3d& p_end, double total_path, double d_tx_img, double d_rx,
                             const Vec3d& tx, const Vec3d& rx, Vec3d& p_virt, double& sp_scale) {
  Vec3d moved = (p_start + p_end) * 0.5;
  for (int iter = 0; iter < 4; ++iter) {
    const Vec3d s = unit3(tx - moved);
    const Vec3d r = unit3(rx - moved);
    const Vec3d bsum = s + r;
    const Vec3d a = tx - moved, c = rx - moved;
    const double now = ::sqrt(dot(a, a)) + ::sqrt(dot(c, c));
    const double b_norm = dmax(::sqrt(dot(bsum, bsum)), 1e-6);
    const double step = (total_path - now) / b_norm;
    moved = moved - (bsum * (1.0 / b_norm)) * step;
  }
  const Vec3d a = tx - moved, c = rx - moved;
  const double r_tx_v = ::sqrt(dot(a, a)), r_rx_v = ::sqrt(dot(c, c));
  p_virt = moved;
  sp_scale = (r_tx_v * r_rx_v) / dmax(d_tx_img * d_rx, 1e-30);
}

/// The i * reflection * scale * integral of the host: flat_phase * rho * scale * integ.
SONAR_HD inline Cx po_amplitude(Cx rho, double scale, Cx integ) {
  const Cx i_rho{-rho.im, rho.re};   // (0 + 1i) * rho
  return cmul(cscale(scale, i_rho), integ);
}

struct PoKernel {
  DevBvh b;
  Vec3d tx, rx;
  double k, k_over_2pi;
  bool self_shadow, monostatic;
  double* pts;
  Cx* amp;
  SONAR_HD void operator()(std::int64_t f) const {
    const Vec3d pt = b.centroids[f];
    pts[3 * f] = pt.x;
    pts[3 * f + 1] = pt.y;
    pts[3 * f + 2] = pt.z;
    const Vec3d s = unit3(tx - pt), r = unit3(rx - pt);
    const Vec3d nrm = b.normals[f];
    const double cs = dot(s, nrm), cr = dot(r, nrm);
    const bool lit_front = (cs > 0.0) && (cr > 0.0);
    const bool lit_back = b.two_sided && (cs < 0.0) && (cr < 0.0);
    amp[f] = {0.0, 0.0};
    if (!(lit_front || lit_back)) return;
    if (self_shadow) {
      if (occluded_one(b, tx, pt, 1e-5, 1.0 - 1e-4, f)) return;
      if (!monostatic && occluded_one(b, rx, pt, 1e-5, 1.0 - 1e-4, f)) return;
    }
    const double sign = lit_front ? 1.0 : -1.0;
    const double obliquity = 0.5 * sign * (cs + cr);
    const Vec3d q = (s + r) * k;
    const Cx integ = phase_integral(b.v0[f], b.v1[f], b.v2[f], b.areas[f], q);
    amp[f] = po_amplitude(b.reflection[f], k_over_2pi * obliquity, integ);
  }
};

struct SbrKernel {
  DevBvh b;
  const Vec3d* sv0;
  const Vec3d* sv1;
  const Vec3d* sv2;
  const Vec3d* snormals;
  const Vec3d* scentroids;
  const Cx* sreflection;
  bool s_two_sided;
  Vec3d tx, rx;
  double k, k_over_2pi, lift;
  int sbr_bounces;
  bool self_shadow;
  double* pts;
  Cx* amp;
  double rough_sigma;   // opt-in per-bounce roughness (sonar-h5es), as MeshBvh::sbr_evaluate; 0 = smooth
  SONAR_HD void operator()(std::int64_t m) const {
    const double inf = static_cast<double>(INFINITY);
    const Vec3d c1 = scentroids[m];
    pts[3 * m] = c1.x;
    pts[3 * m + 1] = c1.y;
    pts[3 * m + 2] = c1.z;
    amp[m] = {0.0, 0.0};
    const Vec3d v0 = sv0[m], v1 = sv1[m], v2 = sv2[m], snrm = snormals[m];
    const Vec3d p1 = v0 * (1.0 / 3.0 + 1.3e-6) + v1 * (1.0 / 3.0 - 0.7e-6) + v2 * (1.0 / 3.0 - 0.6e-6);
    const Vec3d s1 = unit3(tx - p1);
    const double cs1 = dot(s1, snrm);
    const bool lit1 = (cs1 > 1e-6) || (s_two_sided && (cs1 < -1e-6));
    if (!lit1) return;
    const Vec3d n1 = snrm * (cs1 > 0.0 ? 1.0 : -1.0);
    if (self_shadow && occluded_one(b, tx, p1 + n1 * lift, 1e-6, 1.0 - 1e-6, -1)) return;
    Vec3d pos = p1;
    const Vec3d p_first = p1;
    const Vec3d d1_vec = pos - tx;
    const double d1 = ::sqrt(dot(d1_vec, d1_vec));
    const Vec3d k_in = d1_vec * (1.0 / dmax(d1, 1e-30));
    Vec3d k_dir = k_in - n1 * (2.0 * dot(k_in, n1));
    const bool rough = rough_sigma > 0.0;
    double rough_q2 = 0.0;
    if (rough) {
      const double kc = -2.0 * k * dot(k_in, n1);
      rough_q2 += kc * kc;
    }
    Cx rho = sreflection[m];
    double internal_len = 0.0;
    std::int64_t cur_face = -1;
    Vec3d w0 = v0 - c1, w1 = v1 - c1, w2 = v2 - c1;
    bool have_cached = false, cached_hit = false;
    double cached_tau = inf;
    std::int64_t cached_face = -1;
    Vec3d cached_pb{};
    for (int bounce = 2; bounce <= sbr_bounces; ++bounce) {
      bool hit = false;
      double tau = inf;
      std::int64_t face_b = -1;
      Vec3d p_b{};
      if (have_cached) {
        hit = cached_hit;
        tau = cached_tau;
        face_b = cached_face;
        p_b = cached_pb;
        have_cached = false;
      } else {
        const Vec3d ray_origin = (bounce == 2) ? (pos + n1 * lift) : pos;
        const std::int64_t ign = (bounce == 2) ? -1 : cur_face;
        const double hit_tmin = (bounce == 2) ? 1e-6 : 1e-9;
        hit = first_hit_one(b, ray_origin, k_dir, hit_tmin, inf, ign, tau, face_b, p_b);
      }
      if (!hit) break;
      if (bounce == 2) {
        const Vec3d d = p_b - pos;
        tau = ::sqrt(dot(d, d));
      }
      const Vec3d nb_raw = b.normals[face_b];
      const double cos_b = -dot(k_dir, nb_raw);
      const bool front = cos_b > 1e-6;
      const bool back = b.two_sided && (cos_b < -1e-6);
      if (!(front || back)) break;
      const Vec3d nb = nb_raw * (front ? 1.0 : -1.0);
      const Vec3d kb_in = k_dir;
      const double kb_dot_n = dot(kb_in, nb);
      w0 = w0 - kb_in * (dot(w0, nb) / kb_dot_n);
      w1 = w1 - kb_in * (dot(w1, nb) / kb_dot_n);
      w2 = w2 - kb_in * (dot(w2, nb) / kb_dot_n);
      pos = p_b;
      cur_face = face_b;
      internal_len += tau;
      rho = cmul(rho, b.reflection[face_b]);
      const Vec3d k_out = kb_in - nb * (2.0 * kb_dot_n);
      k_dir = k_out;
      bool exits = true;
      if (bounce < sbr_bounces) {
        cached_hit = first_hit_one(b, pos, k_out, 1e-9, inf, cur_face, cached_tau, cached_face, cached_pb);
        have_cached = true;
        exits = !cached_hit;
      }
      if (rough && !exits) {
        const double kc = -2.0 * k * kb_dot_n;
        rough_q2 += kc * kc;
      }
      if (exits) {
        const Vec3d r_vec = rx - pos;
        const double d_rx = ::sqrt(dot(r_vec, r_vec));
        const Vec3d r_hat = r_vec * (1.0 / dmax(d_rx, 1e-30));
        bool vis_rx = dot(r_hat, nb) > 1e-6;
        if (self_shadow && vis_rx && occluded_one(b, pos, rx, 1e-6, 1.0 - 1e-5, cur_face)) vis_rx = false;
        if (vis_rx) {
          const Vec3d cr = cross(w1 - w0, w2 - w0);
          const double area_b = 0.5 * ::sqrt(dot(cr, cr));
          const Vec3d q_sbr = (r_hat - k_out) * k;
          const Cx integ = phase_integral(w0, w1, w2, area_b, q_sbr);
          const double obliq = 0.5 * dot(r_hat - kb_in, nb);
          Vec3d p_virt{};
          double sp_scale = 0.0;
          virtual_bounce(p_first, pos, d1 + internal_len + d_rx, d1 + internal_len, d_rx, tx, rx, p_virt, sp_scale);
          pts[3 * m] = p_virt.x;
          pts[3 * m + 1] = p_virt.y;
          pts[3 * m + 2] = p_virt.z;
          if (rough) {
            const double kc = 2.0 * k * obliq;
            rough_q2 += kc * kc;
            amp[m] = po_amplitude(rho, k_over_2pi * obliq * sp_scale * ::exp(-0.5 * rough_sigma * rough_sigma * rough_q2),
                                  integ);
          } else {
            amp[m] = po_amplitude(rho, k_over_2pi * obliq * sp_scale, integ);
          }
        }
        break;
      }
    }
  }
};

/// The BVH's arrays on the device for one call.
struct Uploaded {
  DeviceBuffer<std::int64_t> order;
  DeviceBuffer<Vec3d> leaf_v0, leaf_e1, leaf_e2, bmin, bmax, v0, v1, v2, normals, centroids;
  DeviceBuffer<double> leaf_edge_prod, areas;
  DeviceBuffer<Cx> reflection;
  DevBvh view{};

  explicit Uploaded(const MeshBvhArrays& a) {
    const auto f = static_cast<std::size_t>(a.n_faces);
    const auto nodes = static_cast<std::size_t>(2 * a.leaf_base);
    order = DeviceBuffer<std::int64_t>(a.order, f);
    leaf_v0 = DeviceBuffer<Vec3d>(a.leaf_v0, f);
    leaf_e1 = DeviceBuffer<Vec3d>(a.leaf_e1, f);
    leaf_e2 = DeviceBuffer<Vec3d>(a.leaf_e2, f);
    leaf_edge_prod = DeviceBuffer<double>(a.leaf_edge_prod, f);
    bmin = DeviceBuffer<Vec3d>(a.bmin, nodes);
    bmax = DeviceBuffer<Vec3d>(a.bmax, nodes);
    v0 = DeviceBuffer<Vec3d>(a.v0, f);
    v1 = DeviceBuffer<Vec3d>(a.v1, f);
    v2 = DeviceBuffer<Vec3d>(a.v2, f);
    areas = DeviceBuffer<double>(a.areas, f);
    normals = DeviceBuffer<Vec3d>(a.normals, f);
    centroids = DeviceBuffer<Vec3d>(a.centroids, f);
    reflection = DeviceBuffer<Cx>(reinterpret_cast<const Cx*>(a.reflection), f);
    view = DevBvh{a.n_faces, a.leaf_base, a.two_sided, a.max_edge_max, order.data(), leaf_v0.data(), leaf_e1.data(),
                  leaf_e2.data(), leaf_edge_prod.data(), bmin.data(), bmax.data(), v0.data(), v1.data(), v2.data(),
                  areas.data(), normals.data(), centroids.data(), reflection.data()};
  }
};

bool close3(const Vec3d& a, const Vec3d& b) {   // allclose_vec3 of mesh_targets.cpp
  return std::abs(a.x - b.x) <= 1e-8 + 1e-5 * std::abs(b.x) && std::abs(a.y - b.y) <= 1e-8 + 1e-5 * std::abs(b.y) &&
         std::abs(a.z - b.z) <= 1e-8 + 1e-5 * std::abs(b.z);
}

std::vector<Vec3d> to_vec3(const double* p, std::int64_t n) {
  std::vector<Vec3d> out(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
  return out;
}

}  // namespace

void mesh_po_evaluate_cuda(const MeshBvh& bvh, const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                           double* out_points, std::complex<double>* out_amp, int device) {
  const MeshBvhArrays a = bvh.arrays();
  if (a.n_faces <= 0) return;
  cuda_check(cudaSetDevice(device), "select device");
  Uploaded up(a);
  const auto f = static_cast<std::size_t>(a.n_faces);
  DeviceBuffer<double> pts(3 * f);
  DeviceBuffer<Cx> amp(f);
  PoKernel kern{up.view, tx, rx, k, k / (2.0 * kPiD), self_shadow, close3(tx, rx), pts.data(), amp.data()};
  parallel_for_cuda(a.n_faces, kern);
  pts.download(out_points);
  amp.download(reinterpret_cast<Cx*>(out_amp));
}

void mesh_sbr_evaluate_cuda(const MeshBvh& bvh, const MeshFacetView& sm, const Vec3d& tx, const Vec3d& rx, double k,
                            int sbr_bounces, bool self_shadow, double* out_points, std::complex<double>* out_amp,
                            int device, double rough_sigma) {
  if (sm.n_faces <= 0) return;
  const MeshBvhArrays a = bvh.arrays();
  if (a.n_faces <= 0) {
    for (std::int64_t m = 0; m < sm.n_faces; ++m) {
      for (int x = 0; x < 3; ++x) out_points[3 * m + x] = sm.centroids[3 * m + x];
      out_amp[m] = {0.0, 0.0};
    }
    return;
  }
  cuda_check(cudaSetDevice(device), "select device");
  Uploaded up(a);
  const auto m = static_cast<std::size_t>(sm.n_faces);
  DeviceBuffer<Vec3d> sv0(to_vec3(sm.v0, sm.n_faces)), sv1(to_vec3(sm.v1, sm.n_faces)), sv2(to_vec3(sm.v2, sm.n_faces));
  DeviceBuffer<Vec3d> sn(to_vec3(sm.normals, sm.n_faces)), sc(to_vec3(sm.centroids, sm.n_faces));
  DeviceBuffer<Cx> srefl(reinterpret_cast<const Cx*>(sm.reflection), m);
  DeviceBuffer<double> pts(3 * m);
  DeviceBuffer<Cx> amp(m);
  const double lift = std::max(1e-5, 1e-5 * a.max_edge_max);
  SbrKernel kern{up.view, sv0.data(), sv1.data(), sv2.data(), sn.data(), sc.data(), srefl.data(), sm.two_sided,
                 tx, rx, k, k / (2.0 * kPiD), lift, sbr_bounces, self_shadow, pts.data(), amp.data(), rough_sigma};
  parallel_for_cuda(sm.n_faces, kern);
  pts.download(out_points);
  amp.download(reinterpret_cast<Cx*>(out_amp));
}

}  // namespace sonar::sim
