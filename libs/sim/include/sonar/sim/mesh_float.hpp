// The triangle-mesh targets' physical optics (PO) and shooting-and-bouncing rays (SBR) in single precision
// (sonar-jc0k): the arithmetic of the Metal kernels (libs/sim/src/mesh_metal.metal; Metal has no double), written once
// in the dialect shared by MSL 3.0 and C++20 (as ds_float.hpp) so the host runs the same source
// (libs/sim/src/mesh_float.cpp `mesh_po_evaluate_float_host` / `mesh_sbr_evaluate_float_host`), held against the double
// host kernels (mesh_targets.cpp) by tests/python/test_metal_emulation.py. The steps are mesh_cuda.cu's, in its order.
//
// Why float is enough here, and what the host keeps in double (ours):
//   - no absolute phase is formed: the kernels return a scattering point and a complex amplitude, and the echo's phase
//     k |path| is the synthesis kernel's (ds_float on Metal). The amplitude's phase is the planar-triangle integral of
//     exp(i q . (x - x_c)) over a facet: it needs the vertices relative to their centroid, which the host forms in
//     double and rounds once (|x - x_c| <= the facet's size, so its float error is ~6e-8 of the facet, times |q| <= 2k);
//   - every position is in a local frame whose origin O is the centre of the BVH's root box (double on the host), so a
//     float coordinate's spacing is that of the mesh's own size (2^-24 x 50 m = 3e-6 m for a 100 m wreck), not of its
//     distance from the world origin. Boxes are rounded outwards (conservative);
//   - the PO scattering point is the facet centroid: the host writes it in double. The SBR point (the virtual bounce
//     point) and its spreading factor are formed on the host in double (mesh_float.cpp) from the device's exit point,
//     its path length inside the mesh and the tube's first point: the exit point carries the float frame's spacing;
//   - float changes the ray tests near edges and near the ray's start: the barycentric tolerance is kBaryEpsF = 1e-6
//     (1e-9 in double is below float's resolution and would leak rays between neighbouring triangles), the
//     self-intersection offsets are at least `t_eps` = 32 float spacings of the frame (MeshFloatParams), so a ray that
//     grazes an edge can be judged blocked by one arithmetic and clear by the other (as CUDA against the host).
#pragma once

#include "sonar/core/ds_float.hpp"

namespace sonar {

constexpr float kMeshBaryEpsF = 1e-6f;

/// The scalars of one PO or SBR evaluation (local frame).
struct MeshFloatParams {
  sonar_ds_int32 n_faces;
  sonar_ds_int32 leaf_base;
  sonar_ds_int32 two_sided;
  sonar_ds_int32 self_shadow;
  sonar_ds_int32 monostatic;
  sonar_ds_int32 sbr_bounces;
  sonar_ds_int32 s_two_sided;
  sonar_ds_int32 n_items;      ///< facets (PO) or ray tubes (SBR)
  float tx[3];
  float rx[3];
  float k;
  float k_over_2pi;
  float lift;                  ///< the SBR ray's lift off its first facet
  float t_eps;                 ///< 32 float spacings of the frame (m): the floor of every self-intersection offset
};

/// The device arrays of a MeshBvh in the local frame (pointers: device memory on Metal, host memory in the emulation).
struct MeshFloatBvh {
  SONAR_DS_ADDRESS_DEVICE_IN sonar_ds_int32* order;      ///< [F] original face of each leaf
  SONAR_DS_ADDRESS_DEVICE_IN float* leaf_v0;             ///< [F, 3] by leaf
  SONAR_DS_ADDRESS_DEVICE_IN float* leaf_e1;
  SONAR_DS_ADDRESS_DEVICE_IN float* leaf_e2;
  SONAR_DS_ADDRESS_DEVICE_IN float* leaf_edge_prod;      ///< [F]
  SONAR_DS_ADDRESS_DEVICE_IN float* bmin;                ///< [2 leaf_base, 3] heap, rounded down
  SONAR_DS_ADDRESS_DEVICE_IN float* bmax;                ///< rounded up
  SONAR_DS_ADDRESS_DEVICE_IN float* normals;             ///< [F, 3] by original face
  SONAR_DS_ADDRESS_DEVICE_IN float* centroids;           ///< [F, 3] local
  SONAR_DS_ADDRESS_DEVICE_IN float* rel;                 ///< [F, 9] v0, v1, v2 minus the centroid
  SONAR_DS_ADDRESS_DEVICE_IN float* areas;               ///< [F]
  SONAR_DS_ADDRESS_DEVICE_IN float* reflection;          ///< [F, 2]
};

struct mf3 {
  float x;
  float y;
  float z;
};

SONAR_DS_INLINE mf3 mf3_make(float x, float y, float z) {
  mf3 r = {x, y, z};
  return r;
}
SONAR_DS_INLINE mf3 mf3_load(SONAR_DS_ADDRESS_DEVICE_IN float* a, sonar_ds_int64 i) {
  return mf3_make(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
}
SONAR_DS_INLINE mf3 mf3_add(mf3 a, mf3 b) { return mf3_make(a.x + b.x, a.y + b.y, a.z + b.z); }
SONAR_DS_INLINE mf3 mf3_sub(mf3 a, mf3 b) { return mf3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
SONAR_DS_INLINE mf3 mf3_scale(mf3 a, float s) { return mf3_make(a.x * s, a.y * s, a.z * s); }
SONAR_DS_INLINE float mf3_dot(mf3 a, mf3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
SONAR_DS_INLINE mf3 mf3_cross(mf3 a, mf3 b) {
  return mf3_make(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
SONAR_DS_INLINE float mf_min(float a, float b) { return (b < a) ? b : a; }
SONAR_DS_INLINE float mf_max(float a, float b) { return (a < b) ? b : a; }
SONAR_DS_INLINE mf3 mf3_unit(mf3 v) {
  const float n = mf_max(ds_sqrt_f(mf3_dot(v, v)), 1e-30f);
  return mf3_make(v.x / n, v.y / n, v.z / n);
}

struct mfc {
  float re;
  float im;
};
SONAR_DS_INLINE mfc mfc_make(float re, float im) {
  mfc r = {re, im};
  return r;
}
SONAR_DS_INLINE mfc mfc_mul(mfc a, mfc b) { return mfc_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re); }
SONAR_DS_INLINE mfc mfc_scale(float s, mfc a) { return mfc_make(s * a.re, s * a.im); }
SONAR_DS_INLINE mfc mfc_expi(float phi) { return mfc_make(ds_cos_f(phi), ds_sin_f(phi)); }

struct MeshSlab {
  mf3 orig;
  mf3 inv_d;
  bool nz_x;
  bool nz_y;
  bool nz_z;
};

SONAR_DS_INLINE MeshSlab mesh_make_slab(mf3 orig, mf3 dir) {
  MeshSlab rs;
  rs.orig = orig;
  rs.nz_x = ds_fabs_f(dir.x) > 1e-30f;
  rs.nz_y = ds_fabs_f(dir.y) > 1e-30f;
  rs.nz_z = ds_fabs_f(dir.z) > 1e-30f;
  rs.inv_d = mf3_make(rs.nz_x ? (1.0f / dir.x) : 0.0f, rs.nz_y ? (1.0f / dir.y) : 0.0f, rs.nz_z ? (1.0f / dir.z) : 0.0f);
  return rs;
}

SONAR_DS_INLINE void mesh_slab_axis(bool nz, float o, float inv, float lo, float hi, SONAR_DS_ADDRESS_THREAD float& near_t,
                                    SONAR_DS_ADDRESS_THREAD float& far_t) {
  const float inf = INFINITY;
  if (nz) {
    const float t0 = (lo - o) * inv;
    const float t1 = (hi - o) * inv;
    near_t = mf_min(t0, t1);
    far_t = mf_max(t0, t1);
  } else {
    const bool in = (o >= lo) && (o <= hi);
    near_t = in ? -inf : inf;
    far_t = in ? inf : -inf;
  }
}

SONAR_DS_INLINE bool mesh_slab_hit(MeshSlab rs, MeshFloatBvh b, sonar_ds_int32 node, float t_min, float t_max,
                                   SONAR_DS_ADDRESS_THREAD float& enter_out) {
  float nx, fx, ny, fy, nz, fz;
  mesh_slab_axis(rs.nz_x, rs.orig.x, rs.inv_d.x, b.bmin[3 * node], b.bmax[3 * node], nx, fx);
  mesh_slab_axis(rs.nz_y, rs.orig.y, rs.inv_d.y, b.bmin[3 * node + 1], b.bmax[3 * node + 1], ny, fy);
  mesh_slab_axis(rs.nz_z, rs.orig.z, rs.inv_d.z, b.bmin[3 * node + 2], b.bmax[3 * node + 2], nz, fz);
  const float enter = mf_max(nx, mf_max(ny, nz));
  const float leave = mf_min(fx, mf_min(fy, fz));
  enter_out = enter;
  return (enter <= leave) && (leave >= t_min) && (enter <= t_max);
}

SONAR_DS_INLINE bool mesh_moller(mf3 orig, mf3 dir, float dir_norm, MeshFloatBvh b, sonar_ds_int32 li, float t_min,
                                 float t_max, SONAR_DS_ADDRESS_THREAD float& t_out) {
  const mf3 v0 = mf3_load(b.leaf_v0, li);
  const mf3 e1 = mf3_load(b.leaf_e1, li);
  const mf3 e2 = mf3_load(b.leaf_e2, li);
  const mf3 h = mf3_cross(dir, e2);
  const float det = mf3_dot(e1, h);
  const float scale = mf_max(dir_norm * b.leaf_edge_prod[li], 1e-30f);
  if (!(ds_fabs_f(det) > 1e-12f * scale)) return false;
  const float inv_det = 1.0f / det;
  const mf3 s = mf3_sub(orig, v0);
  const float u = inv_det * mf3_dot(s, h);
  if (u < -kMeshBaryEpsF || u > 1.0f + kMeshBaryEpsF) return false;
  const mf3 q = mf3_cross(s, e1);
  const float v = inv_det * mf3_dot(dir, q);
  if (v < -kMeshBaryEpsF || (u + v) > 1.0f + kMeshBaryEpsF) return false;
  const float t = inv_det * mf3_dot(e2, q);
  if (!(t > t_min && t < t_max)) return false;
  t_out = t;
  return true;
}

SONAR_DS_INLINE bool mesh_child_exists(SONAR_DS_ADDRESS_CONST MeshFloatParams& p, sonar_ds_int32 node) {
  return node < p.leaf_base || (node - p.leaf_base) < p.n_faces;
}

/// Is the segment origin + t (target - origin), t in (t_min, t_max), blocked by a facet other than ignore_face?
SONAR_DS_INLINE bool mesh_occluded(SONAR_DS_ADDRESS_CONST MeshFloatParams& p, MeshFloatBvh b, mf3 origin, mf3 target,
                                   float t_min, float t_max, sonar_ds_int32 ignore_face) {
  if (p.n_faces <= 0) return false;
  const mf3 dir = mf3_sub(target, origin);
  const MeshSlab rs = mesh_make_slab(origin, dir);
  float enter_root = 0.0f;
  if (!mesh_slab_hit(rs, b, 1, t_min, t_max, enter_root)) return false;
  const float dir_norm = ds_sqrt_f(mf3_dot(dir, dir));
  sonar_ds_int32 stack[64];
  int sp = 0;
  stack[sp++] = 1;
  while (sp > 0) {
    const sonar_ds_int32 node = stack[--sp];
    if (node >= p.leaf_base) {
      const sonar_ds_int32 li = node - p.leaf_base;
      if (li < p.n_faces && b.order[li] != ignore_face) {
        float t_val = 0.0f;
        if (mesh_moller(origin, dir, dir_norm, b, li, t_min, t_max, t_val)) return true;
      }
      continue;
    }
    const sonar_ds_int32 left = 2 * node;
    const sonar_ds_int32 right = left + 1;
    float el = 0.0f;
    float er = 0.0f;
    const bool hl = mesh_child_exists(p, left) && mesh_slab_hit(rs, b, left, t_min, t_max, el);
    const bool hr = mesh_child_exists(p, right) && mesh_slab_hit(rs, b, right, t_min, t_max, er);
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

/// The closest facet along origin + t dir, t in (t_min, t_max), other than ignore_face (ties: the lower leaf).
SONAR_DS_INLINE bool mesh_first_hit(SONAR_DS_ADDRESS_CONST MeshFloatParams& p, MeshFloatBvh b, mf3 origin, mf3 dir,
                                    float t_min, float t_max, sonar_ds_int32 ignore_face,
                                    SONAR_DS_ADDRESS_THREAD float& best_t, SONAR_DS_ADDRESS_THREAD sonar_ds_int32& best_face,
                                    SONAR_DS_ADDRESS_THREAD mf3& best_point) {
  best_t = INFINITY;
  best_face = -1;
  best_point = origin;
  if (p.n_faces <= 0) return false;
  const MeshSlab rs = mesh_make_slab(origin, dir);
  float enter_root = 0.0f;
  if (!mesh_slab_hit(rs, b, 1, t_min, t_max, enter_root)) return false;
  const float dir_norm = ds_sqrt_f(mf3_dot(dir, dir));
  float slab_tmax = t_max;
  sonar_ds_int32 best_leaf = p.n_faces;
  sonar_ds_int32 stack[64];
  int sp = 0;
  stack[sp++] = 1;
  while (sp > 0) {
    const sonar_ds_int32 node = stack[--sp];
    if (node >= p.leaf_base) {
      const sonar_ds_int32 li = node - p.leaf_base;
      if (li < p.n_faces) {
        const sonar_ds_int32 orig_face = b.order[li];
        if (orig_face != ignore_face) {
          float t_val = 0.0f;
          if (mesh_moller(origin, dir, dir_norm, b, li, t_min, t_max, t_val)) {
            if (t_val < best_t || (t_val == best_t && li < best_leaf)) {
              best_t = t_val;
              best_face = orig_face;
              best_leaf = li;
              const float padded = best_t * (1.0f + 1e-6f) + p.t_eps;
              if (padded < slab_tmax) slab_tmax = padded;
            }
          }
        }
      }
      continue;
    }
    const sonar_ds_int32 left = 2 * node;
    const sonar_ds_int32 right = left + 1;
    float el = 0.0f;
    float er = 0.0f;
    const bool hl = mesh_child_exists(p, left) && mesh_slab_hit(rs, b, left, t_min, slab_tmax, el);
    const bool hr = mesh_child_exists(p, right) && mesh_slab_hit(rs, b, right, t_min, slab_tmax, er);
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
    best_point = mf3_add(origin, mf3_scale(dir, best_t));
    return true;
  }
  return false;
}

/// triangle_phase_integral_one of mesh_targets.cpp on vertices given relative to (about) their centroid.
SONAR_DS_INLINE mfc mesh_phase_integral(mf3 v0, mf3 v1, mf3 v2, float area, mf3 q) {
  const float kPi = 3.14159265358979f;
  const mf3 sum = mf3_add(mf3_add(v0, v1), v2);
  const mf3 xc = mf3_make(sum.x / 3.0f, sum.y / 3.0f, sum.z / 3.0f);
  const float phi0 = mf3_dot(mf3_sub(v0, xc), q);
  const float phi1 = mf3_dot(mf3_sub(v1, xc), q);
  const float phi2 = mf3_dot(mf3_sub(v2, xc), q);
  float ps0 = phi0;
  float ps1 = phi1;
  float ps2 = phi2;
  float tmp;
  if (ps0 > ps1) { tmp = ps0; ps0 = ps1; ps1 = tmp; }
  if (ps1 > ps2) { tmp = ps1; ps1 = ps2; ps2 = tmp; }
  if (ps0 > ps1) { tmp = ps0; ps0 = ps1; ps1 = tmp; }
  const bool upper_closer = (ps2 - ps1) <= (ps1 - ps0);
  const float phi_a = upper_closer ? ps0 : ps2;
  const float phi_b = upper_closer ? ps1 : ps0;
  const float phi_c = upper_closer ? ps2 : ps1;
  const float mu = 0.5f * (phi_b + phi_c);
  const float delta = phi_c - phi_b;
  const float dphi = mu - phi_a;
  if (ds_fabs_f(dphi) > 1e-2f) {
    const float w1 = phi_b - phi_a;
    const float w2 = phi_c - phi_a;
    const float x_sinc = 0.5f * delta / kPi;
    const float y = kPi * (x_sinc == 0.0f ? 1.0e-20f : x_sinc);
    const float sinc_val = ds_sin_f(y) / y;
    const mfc exp_ia = mfc_expi(phi_a);
    const mfc exp_id = mfc_expi(dphi);
    const mfc bracket = mfc_make(ds_cos_f(0.5f * delta), -dphi * sinc_val);
    mfc inner = mfc_mul(exp_id, bracket);
    inner.re -= 1.0f;
    const mfc num = mfc_mul(mfc_scale(2.0f * area, exp_ia), inner);
    const float den = w1 * w2;
    return mfc_make(num.re / den, num.im / den);
  }
  const float s2 = phi0 * phi0 + phi1 * phi1 + phi2 * phi2;
  const float p3 = phi0 * phi1 * phi2;
  return mfc_scale(area, mfc_make(1.0f - s2 / 24.0f + (s2 * s2) / 1440.0f, -p3 / 60.0f));
}

/// i x reflection x scale x integral (po_amplitude of mesh_cuda.cu).
SONAR_DS_INLINE mfc mesh_po_amplitude(mfc rho, float scale, mfc integ) {
  return mfc_mul(mfc_scale(scale, mfc_make(-rho.im, rho.re)), integ);
}

/// PO of facet f (PoKernel of mesh_cuda.cu): the amplitude only (the point is the centroid, written by the host).
SONAR_DS_INLINE mfc mesh_float_po(SONAR_DS_ADDRESS_CONST MeshFloatParams& p, MeshFloatBvh b, sonar_ds_int32 f) {
  const mfc zero = mfc_make(0.0f, 0.0f);
  const mf3 pt = mf3_load(b.centroids, f);
  const mf3 tx = mf3_make(p.tx[0], p.tx[1], p.tx[2]);
  const mf3 rx = mf3_make(p.rx[0], p.rx[1], p.rx[2]);
  const mf3 s = mf3_unit(mf3_sub(tx, pt));
  const mf3 r = mf3_unit(mf3_sub(rx, pt));
  const mf3 nrm = mf3_load(b.normals, f);
  const float cs = mf3_dot(s, nrm);
  const float cr = mf3_dot(r, nrm);
  const bool lit_front = (cs > 0.0f) && (cr > 0.0f);
  const bool lit_back = p.two_sided != 0 && (cs < 0.0f) && (cr < 0.0f);
  if (!(lit_front || lit_back)) return zero;
  if (p.self_shadow != 0) {
    if (mesh_occluded(p, b, tx, pt, 1e-5f, 1.0f - 1e-4f, f)) return zero;
    if (p.monostatic == 0 && mesh_occluded(p, b, rx, pt, 1e-5f, 1.0f - 1e-4f, f)) return zero;
  }
  const float sign = lit_front ? 1.0f : -1.0f;
  const float obliquity = 0.5f * sign * (cs + cr);
  const mf3 q = mf3_scale(mf3_add(s, r), p.k);
  const mfc integ = mesh_phase_integral(mf3_load(b.rel, 3 * f), mf3_load(b.rel, 3 * f + 1), mf3_load(b.rel, 3 * f + 2),
                                        b.areas[f], q);
  const mfc rho = mfc_make(b.reflection[2 * f], b.reflection[2 * f + 1]);
  return mesh_po_amplitude(rho, p.k_over_2pi * obliquity, integ);
}

/// The SBR tube's result before the host's virtual-bounce step: `exits` set when the tube leaves the mesh towards a
/// visible receiver; amplitude without the spreading factor; exit point (local); path length inside the mesh.
struct MeshSbrOut {
  float amp_re;
  float amp_im;
  float pos[3];
  float internal_len;
  sonar_ds_int32 exits;
  sonar_ds_int32 pad0;
};

/// The SBR source facets in the local frame.
struct MeshFloatSbrFacets {
  SONAR_DS_ADDRESS_DEVICE_IN float* p1;          ///< [M, 3] the tube's first point (local)
  SONAR_DS_ADDRESS_DEVICE_IN float* rel;         ///< [M, 9] the facet's vertices minus its centroid
  SONAR_DS_ADDRESS_DEVICE_IN float* normals;     ///< [M, 3]
  SONAR_DS_ADDRESS_DEVICE_IN float* reflection;  ///< [M, 2]
};

/// One ray tube (SbrKernel of mesh_cuda.cu) up to the exit; the host forms the point and the spreading.
SONAR_DS_INLINE MeshSbrOut mesh_float_sbr(SONAR_DS_ADDRESS_CONST MeshFloatParams& p, MeshFloatBvh b,
                                          MeshFloatSbrFacets sf, sonar_ds_int32 m) {
  MeshSbrOut out;
  out.amp_re = 0.0f;
  out.amp_im = 0.0f;
  out.pos[0] = 0.0f;
  out.pos[1] = 0.0f;
  out.pos[2] = 0.0f;
  out.internal_len = 0.0f;
  out.exits = 0;
  out.pad0 = 0;
  const float inf = INFINITY;
  const mf3 tx = mf3_make(p.tx[0], p.tx[1], p.tx[2]);
  const mf3 rx = mf3_make(p.rx[0], p.rx[1], p.rx[2]);
  const mf3 snrm = mf3_load(sf.normals, m);
  const mf3 p1 = mf3_load(sf.p1, m);
  const mf3 s1 = mf3_unit(mf3_sub(tx, p1));
  const float cs1 = mf3_dot(s1, snrm);
  const bool lit1 = (cs1 > 1e-6f) || (p.s_two_sided != 0 && (cs1 < -1e-6f));
  if (!lit1) return out;
  const mf3 n1 = mf3_scale(snrm, cs1 > 0.0f ? 1.0f : -1.0f);
  if (p.self_shadow != 0 && mesh_occluded(p, b, tx, mf3_add(p1, mf3_scale(n1, p.lift)), 1e-6f, 1.0f - 1e-6f, -1)) {
    return out;
  }
  mf3 pos = p1;
  const mf3 d1_vec = mf3_sub(pos, tx);
  const float d1 = ds_sqrt_f(mf3_dot(d1_vec, d1_vec));
  const mf3 k_in = mf3_scale(d1_vec, 1.0f / mf_max(d1, 1e-30f));
  mf3 k_dir = mf3_sub(k_in, mf3_scale(n1, 2.0f * mf3_dot(k_in, n1)));
  mfc rho = mfc_make(sf.reflection[2 * m], sf.reflection[2 * m + 1]);
  float internal_len = 0.0f;
  sonar_ds_int32 cur_face = -1;
  mf3 w0 = mf3_load(sf.rel, 3 * m);
  mf3 w1 = mf3_load(sf.rel, 3 * m + 1);
  mf3 w2 = mf3_load(sf.rel, 3 * m + 2);
  bool have_cached = false;
  bool cached_hit = false;
  float cached_tau = inf;
  sonar_ds_int32 cached_face = -1;
  mf3 cached_pb = mf3_make(0.0f, 0.0f, 0.0f);
  for (int bounce = 2; bounce <= p.sbr_bounces; ++bounce) {
    bool hit = false;
    float tau = inf;
    sonar_ds_int32 face_b = -1;
    mf3 p_b = mf3_make(0.0f, 0.0f, 0.0f);
    if (have_cached) {
      hit = cached_hit;
      tau = cached_tau;
      face_b = cached_face;
      p_b = cached_pb;
      have_cached = false;
    } else {
      const mf3 ray_origin = (bounce == 2) ? mf3_add(pos, mf3_scale(n1, p.lift)) : pos;
      const sonar_ds_int32 ign = (bounce == 2) ? -1 : cur_face;
      const float hit_tmin = mf_max((bounce == 2) ? 1e-6f : 1e-9f, p.t_eps);
      hit = mesh_first_hit(p, b, ray_origin, k_dir, hit_tmin, inf, ign, tau, face_b, p_b);
    }
    if (!hit) break;
    if (bounce == 2) {
      const mf3 d = mf3_sub(p_b, pos);
      tau = ds_sqrt_f(mf3_dot(d, d));
    }
    const mf3 nb_raw = mf3_load(b.normals, face_b);
    const float cos_b = -mf3_dot(k_dir, nb_raw);
    const bool front = cos_b > 1e-6f;
    const bool back = p.two_sided != 0 && (cos_b < -1e-6f);
    if (!(front || back)) break;
    const mf3 nb = mf3_scale(nb_raw, front ? 1.0f : -1.0f);
    const mf3 kb_in = k_dir;
    const float kb_dot_n = mf3_dot(kb_in, nb);
    w0 = mf3_sub(w0, mf3_scale(kb_in, mf3_dot(w0, nb) / kb_dot_n));
    w1 = mf3_sub(w1, mf3_scale(kb_in, mf3_dot(w1, nb) / kb_dot_n));
    w2 = mf3_sub(w2, mf3_scale(kb_in, mf3_dot(w2, nb) / kb_dot_n));
    pos = p_b;
    cur_face = face_b;
    internal_len += tau;
    rho = mfc_mul(rho, mfc_make(b.reflection[2 * face_b], b.reflection[2 * face_b + 1]));
    const mf3 k_out = mf3_sub(kb_in, mf3_scale(nb, 2.0f * kb_dot_n));
    k_dir = k_out;
    bool exits = true;
    if (bounce < p.sbr_bounces) {
      cached_hit = mesh_first_hit(p, b, pos, k_out, mf_max(1e-9f, p.t_eps), inf, cur_face, cached_tau, cached_face,
                                  cached_pb);
      have_cached = true;
      exits = !cached_hit;
    }
    if (exits) {
      const mf3 r_vec = mf3_sub(rx, pos);
      const float d_rx = ds_sqrt_f(mf3_dot(r_vec, r_vec));
      const mf3 r_hat = mf3_scale(r_vec, 1.0f / mf_max(d_rx, 1e-30f));
      bool vis_rx = mf3_dot(r_hat, nb) > 1e-6f;
      if (p.self_shadow != 0 && vis_rx && mesh_occluded(p, b, pos, rx, 1e-6f, 1.0f - 1e-5f, cur_face)) vis_rx = false;
      if (vis_rx) {
        const mf3 cr = mf3_cross(mf3_sub(w1, w0), mf3_sub(w2, w0));
        const float area_b = 0.5f * ds_sqrt_f(mf3_dot(cr, cr));
        const mf3 q_sbr = mf3_scale(mf3_sub(r_hat, k_out), p.k);
        const mfc integ = mesh_phase_integral(w0, w1, w2, area_b, q_sbr);
        const float obliq = 0.5f * mf3_dot(mf3_sub(r_hat, kb_in), nb);
        const mfc a = mesh_po_amplitude(rho, p.k_over_2pi * obliq, integ);
        out.amp_re = a.re;
        out.amp_im = a.im;
        out.pos[0] = pos.x;
        out.pos[1] = pos.y;
        out.pos[2] = pos.z;
        out.internal_len = internal_len;
        out.exits = 1;
      }
      break;
    }
  }
  return out;
}

}  // namespace sonar
