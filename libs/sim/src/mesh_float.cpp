// The Metal mesh kernels' numbers and their arithmetic on the host (sonar-jc0k): packing a MeshBvh into the local
// float frame of mesh_float.hpp, the double-precision finish of an SBR tube, and the host emulation of the Metal PO and
// SBR kernels (the same mesh_float.hpp source, OpenMP over facets or tubes). The double host kernels
// (mesh_targets.cpp) are not changed and stay the reference.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

#include "sonar/core/parallel.hpp"
#include "sonar/sim/mesh_targets.hpp"

namespace sonar::sim {

namespace {

float round_down(double d) {
  float f = static_cast<float>(d);
  if (static_cast<double>(f) > d) f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  return f;
}

float round_up(double d) {
  float f = static_cast<float>(d);
  if (static_cast<double>(f) < d) f = std::nextafter(f, std::numeric_limits<float>::infinity());
  return f;
}

void push3(std::vector<float>& v, const Vec3d& a) {
  v.push_back(static_cast<float>(a.x));
  v.push_back(static_cast<float>(a.y));
  v.push_back(static_cast<float>(a.z));
}

Vec3d unit3(const Vec3d& v) {
  const double n = std::max(std::sqrt(dot(v, v)), 1e-300);
  return {v.x / n, v.y / n, v.z / n};
}

bool close3(const Vec3d& a, const Vec3d& b) {   // allclose_vec3 of mesh_targets.cpp
  return std::abs(a.x - b.x) <= 1e-8 + 1e-5 * std::abs(b.x) && std::abs(a.y - b.y) <= 1e-8 + 1e-5 * std::abs(b.y) &&
         std::abs(a.z - b.z) <= 1e-8 + 1e-5 * std::abs(b.z);
}

/// mesh_cuda.cu virtual_bounce, in double.
void virtual_bounce(const Vec3d& p_start, const Vec3d& p_end, double total_path, double d_tx_img, double d_rx,
                    const Vec3d& tx, const Vec3d& rx, Vec3d& p_virt, double& sp_scale) {
  Vec3d moved = (p_start + p_end) * 0.5;
  for (int iter = 0; iter < 4; ++iter) {
    const Vec3d s = unit3(tx - moved);
    const Vec3d r = unit3(rx - moved);
    const Vec3d bsum = s + r;
    const Vec3d a = tx - moved, c = rx - moved;
    const double now = std::sqrt(dot(a, a)) + std::sqrt(dot(c, c));
    const double b_norm = std::max(std::sqrt(dot(bsum, bsum)), 1e-6);
    const double step = (total_path - now) / b_norm;
    moved = moved - (bsum * (1.0 / b_norm)) * step;
  }
  const Vec3d a = tx - moved, c = rx - moved;
  p_virt = moved;
  sp_scale = (std::sqrt(dot(a, a)) * std::sqrt(dot(c, c))) / std::max(d_tx_img * d_rx, 1e-30);
}

}  // namespace

MeshFloatBvh MeshFloatPack::view() const {
  return MeshFloatBvh{order.data(), leaf_v0.data(), leaf_e1.data(), leaf_e2.data(), leaf_edge_prod.data(),
                      bmin.data(), bmax.data(), normals.data(), centroids.data(), rel.data(), areas.data(),
                      reflection.data()};
}

MeshFloatSbrFacets MeshFloatSbrPack::view() const {
  return MeshFloatSbrFacets{p1.data(), rel.data(), normals.data(), reflection.data()};
}

MeshFloatPack mesh_float_pack(const MeshBvh& bvh) {
  const MeshBvhArrays a = bvh.arrays();
  MeshFloatPack f;
  const auto F = static_cast<std::size_t>(a.n_faces);
  const auto nodes = static_cast<std::size_t>(2 * a.leaf_base);
  if (F == 0) return f;
  const Vec3d o = (a.bmin[1] + a.bmax[1]) * 0.5;
  f.origin[0] = o.x;
  f.origin[1] = o.y;
  f.origin[2] = o.z;
  const Vec3d half = (a.bmax[1] - a.bmin[1]) * 0.5;
  const double extent = std::max({std::abs(half.x), std::abs(half.y), std::abs(half.z), 1e-3});
  f.t_eps = static_cast<float>(32.0 * extent * std::ldexp(1.0, -23));   // 32 float spacings at the frame's extent
  f.order.resize(F);
  for (std::size_t i = 0; i < F; ++i) f.order[i] = static_cast<std::int32_t>(a.order[i]);
  for (std::size_t i = 0; i < F; ++i) {
    push3(f.leaf_v0, a.leaf_v0[i] - o);
    push3(f.leaf_e1, a.leaf_e1[i]);
    push3(f.leaf_e2, a.leaf_e2[i]);
    f.leaf_edge_prod.push_back(static_cast<float>(a.leaf_edge_prod[i]));
    push3(f.normals, a.normals[i]);
    push3(f.centroids, a.centroids[i] - o);
    push3(f.rel, a.v0[i] - a.centroids[i]);
    push3(f.rel, a.v1[i] - a.centroids[i]);
    push3(f.rel, a.v2[i] - a.centroids[i]);
    f.areas.push_back(static_cast<float>(a.areas[i]));
    f.reflection.push_back(static_cast<float>(a.reflection[i].real()));
    f.reflection.push_back(static_cast<float>(a.reflection[i].imag()));
  }
  for (std::size_t n = 0; n < nodes; ++n) {
    const Vec3d lo = a.bmin[n] - o, hi = a.bmax[n] - o;
    f.bmin.push_back(round_down(lo.x));
    f.bmin.push_back(round_down(lo.y));
    f.bmin.push_back(round_down(lo.z));
    f.bmax.push_back(round_up(hi.x));
    f.bmax.push_back(round_up(hi.y));
    f.bmax.push_back(round_up(hi.z));
  }
  return f;
}

MeshFloatSbrPack mesh_float_sbr_pack(const MeshFacetView& sm, const MeshFloatPack& frame) {
  MeshFloatSbrPack s;
  const Vec3d o{frame.origin[0], frame.origin[1], frame.origin[2]};
  for (std::int64_t m = 0; m < sm.n_faces; ++m) {
    const Vec3d v0{sm.v0[3 * m], sm.v0[3 * m + 1], sm.v0[3 * m + 2]};
    const Vec3d v1{sm.v1[3 * m], sm.v1[3 * m + 1], sm.v1[3 * m + 2]};
    const Vec3d v2{sm.v2[3 * m], sm.v2[3 * m + 1], sm.v2[3 * m + 2]};
    const Vec3d c1{sm.centroids[3 * m], sm.centroids[3 * m + 1], sm.centroids[3 * m + 2]};
    const Vec3d p1 = v0 * (1.0 / 3.0 + 1.3e-6) + v1 * (1.0 / 3.0 - 0.7e-6) + v2 * (1.0 / 3.0 - 0.6e-6);
    s.p1_world.push_back(p1.x);
    s.p1_world.push_back(p1.y);
    s.p1_world.push_back(p1.z);
    push3(s.p1, p1 - o);
    push3(s.rel, v0 - c1);
    push3(s.rel, v1 - c1);
    push3(s.rel, v2 - c1);
    push3(s.normals, Vec3d{sm.normals[3 * m], sm.normals[3 * m + 1], sm.normals[3 * m + 2]});
    s.reflection.push_back(static_cast<float>(sm.reflection[m].real()));
    s.reflection.push_back(static_cast<float>(sm.reflection[m].imag()));
  }
  return s;
}

MeshFloatParams mesh_float_params(const MeshBvh& bvh, const MeshFloatPack& frame, const Vec3d& tx, const Vec3d& rx,
                                  double k, bool self_shadow, std::int64_t n_items, int sbr_bounces, bool s_two_sided) {
  const MeshBvhArrays a = bvh.arrays();
  MeshFloatParams p{};
  p.n_faces = static_cast<std::int32_t>(a.n_faces);
  p.leaf_base = static_cast<std::int32_t>(a.leaf_base);
  p.two_sided = a.two_sided ? 1 : 0;
  p.self_shadow = self_shadow ? 1 : 0;
  p.monostatic = close3(tx, rx) ? 1 : 0;
  p.sbr_bounces = sbr_bounces;
  p.s_two_sided = s_two_sided ? 1 : 0;
  p.n_items = static_cast<std::int32_t>(n_items);
  const Vec3d o{frame.origin[0], frame.origin[1], frame.origin[2]};
  const Vec3d tl = tx - o, rl = rx - o;
  p.tx[0] = static_cast<float>(tl.x);
  p.tx[1] = static_cast<float>(tl.y);
  p.tx[2] = static_cast<float>(tl.z);
  p.rx[0] = static_cast<float>(rl.x);
  p.rx[1] = static_cast<float>(rl.y);
  p.rx[2] = static_cast<float>(rl.z);
  p.k = static_cast<float>(k);
  p.k_over_2pi = static_cast<float>(k / (2.0 * 3.14159265358979323846));
  p.t_eps = frame.t_eps;
  p.lift = std::max(static_cast<float>(std::max(1e-5, 1e-5 * a.max_edge_max)), frame.t_eps);
  return p;
}

void mesh_float_sbr_finish(const MeshFloatPack& frame, const MeshFloatSbrPack& sp, const MeshFacetView& sm,
                           const Vec3d& tx, const Vec3d& rx, const MeshSbrOut* outs, double* out_points,
                           std::complex<double>* out_amp) {
  const Vec3d o{frame.origin[0], frame.origin[1], frame.origin[2]};
  parallel_for_host(sm.n_faces, [&](std::int64_t m) {
    for (int x = 0; x < 3; ++x) out_points[3 * m + x] = sm.centroids[3 * m + x];
    out_amp[m] = {0.0, 0.0};
    const MeshSbrOut& r = outs[m];
    if (r.exits == 0) return;
    const Vec3d p_first{sp.p1_world[3 * m], sp.p1_world[3 * m + 1], sp.p1_world[3 * m + 2]};
    const Vec3d pos = o + Vec3d{r.pos[0], r.pos[1], r.pos[2]};
    const Vec3d d1v = p_first - tx, rv = rx - pos;
    const double d1 = std::sqrt(dot(d1v, d1v)), d_rx = std::sqrt(dot(rv, rv));
    const double inside = static_cast<double>(r.internal_len);
    Vec3d p_virt{};
    double sp_scale = 0.0;
    virtual_bounce(p_first, pos, d1 + inside + d_rx, d1 + inside, d_rx, tx, rx, p_virt, sp_scale);
    out_points[3 * m] = p_virt.x;
    out_points[3 * m + 1] = p_virt.y;
    out_points[3 * m + 2] = p_virt.z;
    out_amp[m] = std::complex<double>(r.amp_re, r.amp_im) * sp_scale;
  });
}

void mesh_po_evaluate_float_host(const MeshBvh& bvh, const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                                 double* out_points, std::complex<double>* out_amp) {
  const MeshBvhArrays a = bvh.arrays();
  if (a.n_faces <= 0) return;
  const MeshFloatPack frame = mesh_float_pack(bvh);
  const MeshFloatParams p = mesh_float_params(bvh, frame, tx, rx, k, self_shadow, a.n_faces, 1, false);
  const MeshFloatBvh b = frame.view();
  parallel_for_host(a.n_faces, [&](std::int64_t f) {
    out_points[3 * f] = a.centroids[f].x;
    out_points[3 * f + 1] = a.centroids[f].y;
    out_points[3 * f + 2] = a.centroids[f].z;
    const mfc r = mesh_float_po(p, b, static_cast<std::int32_t>(f));
    out_amp[f] = {r.re, r.im};
  });
}

void mesh_sbr_evaluate_float_host(const MeshBvh& bvh, const MeshFacetView& sm, const Vec3d& tx, const Vec3d& rx,
                                  double k, int sbr_bounces, bool self_shadow, double* out_points,
                                  std::complex<double>* out_amp) {
  if (sm.n_faces <= 0) return;
  const MeshFloatPack frame = mesh_float_pack(bvh);
  const MeshFloatSbrPack sp = mesh_float_sbr_pack(sm, frame);
  std::vector<MeshSbrOut> outs(static_cast<std::size_t>(sm.n_faces), MeshSbrOut{});
  if (bvh.n_faces() > 0) {
    const MeshFloatParams p = mesh_float_params(bvh, frame, tx, rx, k, self_shadow, sm.n_faces, sbr_bounces, sm.two_sided);
    const MeshFloatBvh b = frame.view();
    const MeshFloatSbrFacets sf = sp.view();
    parallel_for_host(sm.n_faces, [&](std::int64_t m) {
      outs[static_cast<std::size_t>(m)] = mesh_float_sbr(p, b, sf, static_cast<std::int32_t>(m));
    });
  }
  mesh_float_sbr_finish(frame, sp, sm, tx, rx, outs.data(), out_points, out_amp);
}

}  // namespace sonar::sim
