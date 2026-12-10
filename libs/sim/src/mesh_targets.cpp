#include "sonar/sim/mesh_targets.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "sonar/core/parallel.hpp"

namespace sonar::sim {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::int64_t kRayBlock = 256;
constexpr std::int64_t kFaceBlock = 256;
constexpr std::int64_t kTubeBlock = 64;

inline Vec3d load_vec3(const double* p, std::int64_t i) {
  const std::size_t base = static_cast<std::size_t>(3 * i);
  return {p[base], p[base + 1], p[base + 2]};
}

inline void store_vec3(double* p, std::int64_t i, const Vec3d& v) {
  const std::size_t base = static_cast<std::size_t>(3 * i);
  p[base] = v.x;
  p[base + 1] = v.y;
  p[base + 2] = v.z;
}

inline Vec3d unit_vec3(const Vec3d& v) {
  const double n = std::max(norm(v), 1e-300);
  return {v.x / n, v.y / n, v.z / n};
}

inline std::uint32_t expand_bits_10(std::uint32_t v) {
  std::uint32_t x = v & 0x3FFU;
  x = (x | (x << 16U)) & 0x030000FFU;
  x = (x | (x << 8U)) & 0x0300F00FU;
  x = (x | (x << 4U)) & 0x030C30C3U;
  x = (x | (x << 2U)) & 0x09249249U;
  return x;
}

inline std::uint32_t morton_code_30(const Vec3d& pt, const Vec3d& lo, const Vec3d& inv_span) {
  const double nx = std::clamp((pt.x - lo.x) * inv_span.x, 0.0, 1.0);
  const double ny = std::clamp((pt.y - lo.y) * inv_span.y, 0.0, 1.0);
  const double nz = std::clamp((pt.z - lo.z) * inv_span.z, 0.0, 1.0);
  const auto qx = static_cast<std::uint32_t>(std::clamp(std::floor(nx * 1024.0), 0.0, 1023.0));
  const auto qy = static_cast<std::uint32_t>(std::clamp(std::floor(ny * 1024.0), 0.0, 1023.0));
  const auto qz = static_cast<std::uint32_t>(std::clamp(std::floor(nz * 1024.0), 0.0, 1023.0));
  return (expand_bits_10(qx) << 2U) | (expand_bits_10(qy) << 1U) | expand_bits_10(qz);
}

struct RaySlab {
  Vec3d orig;
  Vec3d inv_d;
  bool nz_x = false;
  bool nz_y = false;
  bool nz_z = false;
};

inline RaySlab make_ray_slab(const Vec3d& orig, const Vec3d& dir) {
  RaySlab rs{};
  rs.orig = orig;
  rs.nz_x = std::abs(dir.x) > 1e-30;
  rs.nz_y = std::abs(dir.y) > 1e-30;
  rs.nz_z = std::abs(dir.z) > 1e-30;
  rs.inv_d.x = rs.nz_x ? (1.0 / dir.x) : 0.0;
  rs.inv_d.y = rs.nz_y ? (1.0 / dir.y) : 0.0;
  rs.inv_d.z = rs.nz_z ? (1.0 / dir.z) : 0.0;
  return rs;
}

inline bool slab_hit(const RaySlab& rs, const Vec3d& bmin, const Vec3d& bmax, double t_min,
                     double t_max, double& enter_out) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  double near_x = 0.0, far_x = 0.0;
  if (rs.nz_x) {
    const double t0 = (bmin.x - rs.orig.x) * rs.inv_d.x;
    const double t1 = (bmax.x - rs.orig.x) * rs.inv_d.x;
    near_x = std::min(t0, t1);
    far_x = std::max(t0, t1);
  } else {
    const bool in = (rs.orig.x >= bmin.x) && (rs.orig.x <= bmax.x);
    near_x = in ? -kInf : kInf;
    far_x = in ? kInf : -kInf;
  }

  double near_y = 0.0, far_y = 0.0;
  if (rs.nz_y) {
    const double t0 = (bmin.y - rs.orig.y) * rs.inv_d.y;
    const double t1 = (bmax.y - rs.orig.y) * rs.inv_d.y;
    near_y = std::min(t0, t1);
    far_y = std::max(t0, t1);
  } else {
    const bool in = (rs.orig.y >= bmin.y) && (rs.orig.y <= bmax.y);
    near_y = in ? -kInf : kInf;
    far_y = in ? kInf : -kInf;
  }

  double near_z = 0.0, far_z = 0.0;
  if (rs.nz_z) {
    const double t0 = (bmin.z - rs.orig.z) * rs.inv_d.z;
    const double t1 = (bmax.z - rs.orig.z) * rs.inv_d.z;
    near_z = std::min(t0, t1);
    far_z = std::max(t0, t1);
  } else {
    const bool in = (rs.orig.z >= bmin.z) && (rs.orig.z <= bmax.z);
    near_z = in ? -kInf : kInf;
    far_z = in ? kInf : -kInf;
  }

  const double enter = std::max(near_x, std::max(near_y, near_z));
  const double leave = std::min(far_x, std::min(far_y, far_z));
  enter_out = enter;
  return (enter <= leave) && (leave >= t_min) && (enter <= t_max);
}

inline bool moller_trumbore_one(const Vec3d& orig, const Vec3d& dir, double dir_norm,
                                const Vec3d& v0, const Vec3d& e1, const Vec3d& e2,
                                double edge_prod, double t_min, double t_max, double& t_out) {
  const Vec3d h = cross(dir, e2);
  const double det = dot(e1, h);
  const double scale = std::max(dir_norm * edge_prod, 1e-30);
  if (!(std::abs(det) > 1e-12 * scale)) return false;
  const double inv_det = 1.0 / det;
  const Vec3d s = orig - v0;
  const double u = inv_det * dot(s, h);
  if (u < -MeshBvh::kBaryEps || u > 1.0 + MeshBvh::kBaryEps) return false;
  const Vec3d q = cross(s, e1);
  const double v = inv_det * dot(dir, q);
  if (v < -MeshBvh::kBaryEps || (u + v) > 1.0 + MeshBvh::kBaryEps) return false;
  const double t = inv_det * dot(e2, q);
  if (!(t > t_min && t < t_max)) return false;
  t_out = t;
  return true;
}

inline void virtual_bounce_point(const Vec3d& p_start, const Vec3d& p_end, double total_path,
                                 double d_tx_img, double d_rx, const Vec3d& tx, const Vec3d& rx,
                                 Vec3d& p_virt, double& sp_scale) {
  Vec3d moved = (p_start + p_end) * 0.5;
  for (int iter = 0; iter < 4; ++iter) {
    const Vec3d s = unit_vec3(tx - moved);
    const Vec3d r = unit_vec3(rx - moved);
    const Vec3d b = s + r;
    const double now = norm(tx - moved) + norm(rx - moved);
    const double b_norm = std::max(norm(b), 1e-6);
    const double step = (total_path - now) / b_norm;
    moved = moved - (b * (1.0 / b_norm)) * step;
  }
  const double r_tx_v = norm(tx - moved);
  const double r_rx_v = norm(rx - moved);
  p_virt = moved;
  sp_scale = (r_tx_v * r_rx_v) / std::max(d_tx_img * d_rx, 1e-30);
}

inline bool allclose_vec3(const Vec3d& a, const Vec3d& b) {
  return std::abs(a.x - b.x) <= 1e-8 + 1e-5 * std::abs(b.x) &&
         std::abs(a.y - b.y) <= 1e-8 + 1e-5 * std::abs(b.y) &&
         std::abs(a.z - b.z) <= 1e-8 + 1e-5 * std::abs(b.z);
}

}  // namespace

std::complex<double> triangle_phase_integral_one(const Vec3d& v0, const Vec3d& v1,
                                                 const Vec3d& v2, double area,
                                                 const Vec3d& q) {
  const Vec3d sum = v0 + v1 + v2;
  const Vec3d xc{sum.x / 3.0, sum.y / 3.0, sum.z / 3.0};
  const double phi0 = dot(v0 - xc, q);
  const double phi1 = dot(v1 - xc, q);
  const double phi2 = dot(v2 - xc, q);

  double ps0 = phi0, ps1 = phi1, ps2 = phi2;
  if (ps0 > ps1) std::swap(ps0, ps1);
  if (ps1 > ps2) std::swap(ps1, ps2);
  if (ps0 > ps1) std::swap(ps0, ps1);

  const bool upper_closer = (ps2 - ps1) <= (ps1 - ps0);
  const double phi_a = upper_closer ? ps0 : ps2;
  const double phi_b = upper_closer ? ps1 : ps0;
  const double phi_c = upper_closer ? ps2 : ps1;

  const double mu = 0.5 * (phi_b + phi_c);
  const double delta = phi_c - phi_b;
  const double dphi = mu - phi_a;

  if (std::abs(dphi) > 1e-2) {
    const double w1 = phi_b - phi_a;
    const double w2 = phi_c - phi_a;
    const double x_sinc = 0.5 * delta / kPi;
    const double y = kPi * (x_sinc == 0.0 ? 1.0e-20 : x_sinc);
    const double sinc_val = std::sin(y) / y;
    const std::complex<double> exp_ia = std::exp(std::complex<double>(0.0, phi_a));
    const std::complex<double> exp_id = std::exp(std::complex<double>(0.0, dphi));
    const std::complex<double> bracket(std::cos(0.5 * delta), -dphi * sinc_val);
    return ((2.0 * area) * exp_ia * (exp_id * bracket - 1.0)) / (w1 * w2);
  }

  const double s2 = phi0 * phi0 + phi1 * phi1 + phi2 * phi2;
  const double p3 = phi0 * phi1 * phi2;
  return area * (std::complex<double>(1.0 - s2 / 24.0, -p3 / 60.0) + (s2 * s2) / 1440.0);
}

void triangle_phase_integral(const double* v0, const double* v1, const double* v2,
                             const double* areas, const double* q, bool q_shared,
                             std::int64_t n_faces, std::complex<double>* out) {
  if (n_faces <= 0) return;
  const Vec3d q0 = q_shared ? Vec3d{q[0], q[1], q[2]} : Vec3d{};

  auto eval_range = [&](std::int64_t f0, std::int64_t f1) {
    for (std::int64_t f = f0; f < f1; ++f) {
      const Vec3d qf = q_shared ? q0 : load_vec3(q, f);
      out[f] = triangle_phase_integral_one(load_vec3(v0, f), load_vec3(v1, f),
                                           load_vec3(v2, f), areas[f], qf);
    }
  };

  if (n_faces < 512) {
    eval_range(0, n_faces);
    return;
  }
  const std::int64_t n_blocks = (n_faces + kFaceBlock - 1) / kFaceBlock;
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t f0 = blk * kFaceBlock;
    const std::int64_t f1 = std::min(f0 + kFaceBlock, n_faces);
    eval_range(f0, f1);
  });
}

MeshBvh::MeshBvh(std::int64_t n_faces, const double* v0, const double* v1, const double* v2,
                 const double* areas, const double* normals, const double* centroids,
                 const double* bbox_min, const double* bbox_max,
                 const std::complex<double>* reflection, const Vec3d& bounds_lo,
                 const Vec3d& bounds_hi, double max_edge_max, bool two_sided)
    : n_faces_(n_faces), max_edge_max_(max_edge_max), two_sided_(two_sided) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  if (n_faces <= 0) {
    depth_ = 0;
    leaf_base_ = 1;
    bmin_.assign(2, Vec3d{kInf, kInf, kInf});
    bmax_.assign(2, Vec3d{-kInf, -kInf, -kInf});
    return;
  }

  const auto nf_sz = static_cast<std::size_t>(n_faces);
  mesh_v0_.resize(nf_sz);
  mesh_v1_.resize(nf_sz);
  mesh_v2_.resize(nf_sz);
  mesh_areas_.assign(areas, areas + nf_sz);
  mesh_normals_.resize(nf_sz);
  mesh_centroids_.resize(nf_sz);
  mesh_reflection_.assign(reflection, reflection + nf_sz);

  for (std::int64_t f = 0; f < n_faces; ++f) {
    const auto idx = static_cast<std::size_t>(f);
    mesh_v0_[idx] = load_vec3(v0, f);
    mesh_v1_[idx] = load_vec3(v1, f);
    mesh_v2_[idx] = load_vec3(v2, f);
    mesh_normals_[idx] = load_vec3(normals, f);
    mesh_centroids_[idx] = load_vec3(centroids, f);
  }

  const Vec3d inv_span{
      1.0 / std::max(bounds_hi.x - bounds_lo.x, 1e-12),
      1.0 / std::max(bounds_hi.y - bounds_lo.y, 1e-12),
      1.0 / std::max(bounds_hi.z - bounds_lo.z, 1e-12),
  };

  std::vector<std::uint32_t> codes(nf_sz);
  order_.resize(nf_sz);
  for (std::int64_t f = 0; f < n_faces; ++f) {
    const auto idx = static_cast<std::size_t>(f);
    codes[idx] = morton_code_30(mesh_centroids_[idx], bounds_lo, inv_span);
    order_[idx] = f;
  }
  std::stable_sort(order_.begin(), order_.end(), [&](std::int64_t a, std::int64_t b) {
    return codes[static_cast<std::size_t>(a)] < codes[static_cast<std::size_t>(b)];
  });

  depth_ = 0;
  while ((std::int64_t{1} << depth_) < n_faces) ++depth_;
  leaf_base_ = std::int64_t{1} << depth_;

  const auto n_nodes = static_cast<std::size_t>(2 * leaf_base_);
  bmin_.assign(n_nodes, Vec3d{kInf, kInf, kInf});
  bmax_.assign(n_nodes, Vec3d{-kInf, -kInf, -kInf});

  leaf_v0_.resize(nf_sz);
  leaf_e1_.resize(nf_sz);
  leaf_e2_.resize(nf_sz);
  leaf_edge_prod_.resize(nf_sz);

  for (std::int64_t i = 0; i < n_faces; ++i) {
    const auto li = static_cast<std::size_t>(i);
    const std::int64_t f = order_[li];
    const auto fi = static_cast<std::size_t>(f);
    const Vec3d e1 = mesh_v1_[fi] - mesh_v0_[fi];
    const Vec3d e2 = mesh_v2_[fi] - mesh_v0_[fi];
    leaf_v0_[li] = mesh_v0_[fi];
    leaf_e1_[li] = e1;
    leaf_e2_[li] = e2;
    leaf_edge_prod_[li] = norm(e1) * norm(e2);

    const Vec3d lo_f = load_vec3(bbox_min, f);
    const Vec3d hi_f = load_vec3(bbox_max, f);
    const auto node = static_cast<std::size_t>(leaf_base_ + i);
    bmin_[node] = {lo_f.x - kAabbPad, lo_f.y - kAabbPad, lo_f.z - kAabbPad};
    bmax_[node] = {hi_f.x + kAabbPad, hi_f.y + kAabbPad, hi_f.z + kAabbPad};
  }

  for (std::int64_t node = leaf_base_ - 1; node >= 1; --node) {
    const auto ni = static_cast<std::size_t>(node);
    const auto lc = static_cast<std::size_t>(2 * node);
    const auto rc = lc + 1U;
    bmin_[ni] = {std::min(bmin_[lc].x, bmin_[rc].x), std::min(bmin_[lc].y, bmin_[rc].y),
                 std::min(bmin_[lc].z, bmin_[rc].z)};
    bmax_[ni] = {std::max(bmax_[lc].x, bmax_[rc].x), std::max(bmax_[lc].y, bmax_[rc].y),
                 std::max(bmax_[lc].z, bmax_[rc].z)};
  }
}

bool MeshBvh::occluded_one(const Vec3d& origin, const Vec3d& target, double t_min,
                           double t_max, std::int64_t ignore_face) const {
  if (n_faces_ <= 0) return false;
  const Vec3d dir = target - origin;
  const RaySlab rs = make_ray_slab(origin, dir);
  double enter_root = 0.0;
  if (!slab_hit(rs, bmin_[1], bmax_[1], t_min, t_max, enter_root)) return false;

  const double dir_norm = norm(dir);
  std::int64_t stack[64];
  int sp = 0;
  stack[sp++] = 1;

  while (sp > 0) {
    const std::int64_t node = stack[--sp];
    if (node >= leaf_base_) {
      const std::int64_t leaf_idx = node - leaf_base_;
      if (leaf_idx < n_faces_) {
        const auto li = static_cast<std::size_t>(leaf_idx);
        if (order_[li] != ignore_face) {
          double t_val = 0.0;
          if (moller_trumbore_one(origin, dir, dir_norm, leaf_v0_[li], leaf_e1_[li],
                                  leaf_e2_[li], leaf_edge_prod_[li], t_min, t_max, t_val)) {
            return true;
          }
        }
      }
      continue;
    }

    const std::int64_t left = 2 * node;
    const std::int64_t right = left + 1;
    double enter_l = 0.0, enter_r = 0.0;
    const bool hit_l =
        (left < leaf_base_ || (left - leaf_base_) < n_faces_) &&
        slab_hit(rs, bmin_[static_cast<std::size_t>(left)], bmax_[static_cast<std::size_t>(left)],
                 t_min, t_max, enter_l);
    const bool hit_r =
        (right < leaf_base_ || (right - leaf_base_) < n_faces_) &&
        slab_hit(rs, bmin_[static_cast<std::size_t>(right)], bmax_[static_cast<std::size_t>(right)],
                 t_min, t_max, enter_r);
    if (hit_l && hit_r) {
      if (enter_l <= enter_r) {
        stack[sp++] = right;
        stack[sp++] = left;
      } else {
        stack[sp++] = left;
        stack[sp++] = right;
      }
    } else if (hit_l) {
      stack[sp++] = left;
    } else if (hit_r) {
      stack[sp++] = right;
    }
  }
  return false;
}

bool MeshBvh::first_hit_one(const Vec3d& origin, const Vec3d& dir, double t_min,
                            double t_max, std::int64_t ignore_face, double& best_t,
                            std::int64_t& best_face, Vec3d& best_point) const {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  best_t = kInf;
  best_face = -1;
  best_point = origin;
  if (n_faces_ <= 0) return false;

  const RaySlab rs = make_ray_slab(origin, dir);
  double enter_root = 0.0;
  if (!slab_hit(rs, bmin_[1], bmax_[1], t_min, t_max, enter_root)) return false;

  const double dir_norm = norm(dir);
  double slab_tmax = t_max;
  std::int64_t best_leaf = n_faces_;

  std::int64_t stack[64];
  int sp = 0;
  stack[sp++] = 1;

  while (sp > 0) {
    const std::int64_t node = stack[--sp];
    if (node >= leaf_base_) {
      const std::int64_t leaf_idx = node - leaf_base_;
      if (leaf_idx < n_faces_) {
        const auto li = static_cast<std::size_t>(leaf_idx);
        const std::int64_t orig_face = order_[li];
        if (orig_face != ignore_face) {
          double t_val = 0.0;
          if (moller_trumbore_one(origin, dir, dir_norm, leaf_v0_[li], leaf_e1_[li],
                                  leaf_e2_[li], leaf_edge_prod_[li], t_min, t_max, t_val)) {
            if (t_val < best_t || (t_val == best_t && leaf_idx < best_leaf)) {
              best_t = t_val;
              best_face = orig_face;
              best_leaf = leaf_idx;
              const double padded = best_t * (1.0 + 1e-12) + 1e-12;
              if (padded < slab_tmax) slab_tmax = padded;
            }
          }
        }
      }
      continue;
    }

    const std::int64_t left = 2 * node;
    const std::int64_t right = left + 1;
    double enter_l = 0.0, enter_r = 0.0;
    const bool hit_l =
        (left < leaf_base_ || (left - leaf_base_) < n_faces_) &&
        slab_hit(rs, bmin_[static_cast<std::size_t>(left)], bmax_[static_cast<std::size_t>(left)],
                 t_min, slab_tmax, enter_l);
    const bool hit_r =
        (right < leaf_base_ || (right - leaf_base_) < n_faces_) &&
        slab_hit(rs, bmin_[static_cast<std::size_t>(right)], bmax_[static_cast<std::size_t>(right)],
                 t_min, slab_tmax, enter_r);
    if (hit_l && hit_r) {
      if (enter_l <= enter_r) {
        stack[sp++] = right;
        stack[sp++] = left;
      } else {
        stack[sp++] = left;
        stack[sp++] = right;
      }
    } else if (hit_l) {
      stack[sp++] = left;
    } else if (hit_r) {
      stack[sp++] = right;
    }
  }

  if (best_face >= 0) {
    best_point = origin + dir * best_t;
    return true;
  }
  return false;
}

void MeshBvh::occluded_batch(const double* origins, std::int64_t n_origins,
                             const double* targets, std::int64_t n_targets, double t_min,
                             double t_max, const std::int64_t* ignore_face,
                             std::int64_t n_ignore, std::uint8_t* out) const {
  const std::int64_t n_rays = (n_origins > 0 && n_targets > 0) ? std::max(n_origins, n_targets) : 0;
  if (n_rays <= 0) return;
  if (n_faces_ <= 0) {
    std::fill(out, out + n_rays, std::uint8_t{0});
    return;
  }

  auto eval_range = [&](std::int64_t r0, std::int64_t r1) {
    for (std::int64_t i = r0; i < r1; ++i) {
      const Vec3d org = load_vec3(origins, n_origins == 1 ? 0 : i);
      const Vec3d tgt = load_vec3(targets, n_targets == 1 ? 0 : i);
      const std::int64_t ign =
          ignore_face == nullptr ? -1 : ignore_face[n_ignore == 1 ? 0 : i];
      out[i] = occluded_one(org, tgt, t_min, t_max, ign) ? 1U : 0U;
    }
  };

  if (n_rays < kRayBlock) {
    eval_range(0, n_rays);
    return;
  }
  const std::int64_t n_blocks = (n_rays + kRayBlock - 1) / kRayBlock;
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t r0 = blk * kRayBlock;
    const std::int64_t r1 = std::min(r0 + kRayBlock, n_rays);
    eval_range(r0, r1);
  });
}

void MeshBvh::first_hit_batch(const double* origins, std::int64_t n_origins,
                              const double* directions, std::int64_t n_dirs, double t_min,
                              double t_max, const std::int64_t* ignore_face,
                              std::int64_t n_ignore, std::uint8_t* out_hit, double* out_t,
                              std::int64_t* out_face, double* out_points) const {
  const std::int64_t n_rays = (n_origins > 0 && n_dirs > 0) ? std::max(n_origins, n_dirs) : 0;
  if (n_rays <= 0) return;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  if (n_faces_ <= 0) {
    std::fill(out_hit, out_hit + n_rays, std::uint8_t{0});
    std::fill(out_t, out_t + n_rays, kInf);
    std::fill(out_face, out_face + n_rays, std::int64_t{-1});
    std::fill(out_points, out_points + 3 * n_rays, 0.0);
    return;
  }

  auto eval_range = [&](std::int64_t r0, std::int64_t r1) {
    for (std::int64_t i = r0; i < r1; ++i) {
      const Vec3d org = load_vec3(origins, n_origins == 1 ? 0 : i);
      const Vec3d dir = load_vec3(directions, n_dirs == 1 ? 0 : i);
      const std::int64_t ign =
          ignore_face == nullptr ? -1 : ignore_face[n_ignore == 1 ? 0 : i];
      double bt = kInf;
      std::int64_t bf = -1;
      Vec3d bp = org;
      const bool hit = first_hit_one(org, dir, t_min, t_max, ign, bt, bf, bp);
      out_hit[i] = hit ? 1U : 0U;
      out_t[i] = bt;
      out_face[i] = bf;
      store_vec3(out_points, i, bp);
    }
  };

  if (n_rays < kRayBlock) {
    eval_range(0, n_rays);
    return;
  }
  const std::int64_t n_blocks = (n_rays + kRayBlock - 1) / kRayBlock;
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t r0 = blk * kRayBlock;
    const std::int64_t r1 = std::min(r0 + kRayBlock, n_rays);
    eval_range(r0, r1);
  });
}

void MeshBvh::po_evaluate(const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                          double* out_points, std::complex<double>* out_amp) const {
  if (n_faces_ <= 0) return;
  const bool monostatic = allclose_vec3(tx, rx);
  const std::complex<double> flat_phase(0.0, 1.0);
  const double k_over_2pi = k / (2.0 * kPi);

  auto eval_range = [&](std::int64_t f0, std::int64_t f1) {
    for (std::int64_t f = f0; f < f1; ++f) {
      const auto fi = static_cast<std::size_t>(f);
      const Vec3d pt = mesh_centroids_[fi];
      store_vec3(out_points, f, pt);

      const Vec3d s = unit_vec3(tx - pt);
      const Vec3d r = unit_vec3(rx - pt);
      const Vec3d nrm = mesh_normals_[fi];
      const double cs = dot(s, nrm);
      const double cr = dot(r, nrm);
      const bool lit_front = (cs > 0.0) && (cr > 0.0);
      const bool lit_back = two_sided_ && (cs < 0.0) && (cr < 0.0);
      if (!(lit_front || lit_back)) {
        out_amp[f] = {0.0, 0.0};
        continue;
      }

      if (self_shadow) {
        if (occluded_one(tx, pt, 1e-5, 1.0 - 1e-4, f)) {
          out_amp[f] = {0.0, 0.0};
          continue;
        }
        if (!monostatic && occluded_one(rx, pt, 1e-5, 1.0 - 1e-4, f)) {
          out_amp[f] = {0.0, 0.0};
          continue;
        }
      }

      const double sign = lit_front ? 1.0 : -1.0;
      const double obliquity = 0.5 * sign * (cs + cr);
      const Vec3d q = (s + r) * k;
      const std::complex<double> integ = triangle_phase_integral_one(
          mesh_v0_[fi], mesh_v1_[fi], mesh_v2_[fi], mesh_areas_[fi], q);
      out_amp[f] = flat_phase * mesh_reflection_[fi] * (k_over_2pi * obliquity) * integ;
    }
  };

  if (n_faces_ < 128) {
    eval_range(0, n_faces_);
    return;
  }
  const std::int64_t n_blocks = (n_faces_ + kFaceBlock - 1) / kFaceBlock;
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t f0 = blk * kFaceBlock;
    const std::int64_t f1 = std::min(f0 + kFaceBlock, n_faces_);
    eval_range(f0, f1);
  });
}

void MeshBvh::sbr_evaluate(const MeshFacetView& sm, const Vec3d& tx, const Vec3d& rx,
                           double k, int sbr_bounces, bool self_shadow, double* out_points,
                           std::complex<double>* out_amp, double rough_sigma) const {
  if (sm.n_faces <= 0) return;
  if (n_faces_ <= 0) {
    for (std::int64_t m = 0; m < sm.n_faces; ++m) {
      store_vec3(out_points, m, load_vec3(sm.centroids, m));
      out_amp[m] = {0.0, 0.0};
    }
    return;
  }

  constexpr double kInf = std::numeric_limits<double>::infinity();
  const std::complex<double> flat_phase(0.0, 1.0);
  const double k_over_2pi = k / (2.0 * kPi);
  const double lift = std::max(1e-5, 1e-5 * max_edge_max_);

  auto eval_range = [&](std::int64_t m0, std::int64_t m1) {
    for (std::int64_t m = m0; m < m1; ++m) {
      const Vec3d c1 = load_vec3(sm.centroids, m);
      store_vec3(out_points, m, c1);
      out_amp[m] = {0.0, 0.0};

      const Vec3d sv0 = load_vec3(sm.v0, m);
      const Vec3d sv1 = load_vec3(sm.v1, m);
      const Vec3d sv2 = load_vec3(sm.v2, m);
      const Vec3d snrm = load_vec3(sm.normals, m);

      const Vec3d p1 = sv0 * (1.0 / 3.0 + 1.3e-6) + sv1 * (1.0 / 3.0 - 0.7e-6) +
                       sv2 * (1.0 / 3.0 - 0.6e-6);
      const Vec3d s1 = unit_vec3(tx - p1);
      const double cs1 = dot(s1, snrm);
      const bool lit1 = (cs1 > 1e-6) || (sm.two_sided && (cs1 < -1e-6));
      if (!lit1) continue;

      const double n1_sign = cs1 > 0.0 ? 1.0 : -1.0;
      const Vec3d n1 = snrm * n1_sign;
      if (self_shadow && occluded_one(tx, p1 + n1 * lift, 1e-6, 1.0 - 1e-6, -1)) {
        continue;
      }

      Vec3d pos = p1;
      const Vec3d p_first = p1;
      const Vec3d d1_vec = pos - tx;
      const double d1 = norm(d1_vec);
      const Vec3d k_in = d1_vec * (1.0 / std::max(d1, 1e-30));
      Vec3d k_dir = k_in - n1 * (2.0 * dot(k_in, n1));
      // Opt-in per-bounce roughness (sonar-h5es): sum over the tube's bounces of (k n.(k_out - k_in))^2; the tube's
      // coherent amplitude takes exp(-sigma^2 sum / 2), the single-bounce facet factor at each bounce's own geometry.
      const bool rough = rough_sigma > 0.0;
      double rough_q2 = 0.0;
      if (rough) {
        const double kc = -2.0 * k * dot(k_in, n1);
        rough_q2 += kc * kc;
      }
      std::complex<double> rho = sm.reflection[m];
      double internal_len = 0.0;
      std::int64_t cur_face = -1;

      Vec3d w0 = sv0 - c1;
      Vec3d w1 = sv1 - c1;
      Vec3d w2 = sv2 - c1;

      bool have_cached_hit = false;
      bool cached_hit = false;
      double cached_tau = kInf;
      std::int64_t cached_face = -1;
      Vec3d cached_pb{};

      for (int bounce = 2; bounce <= sbr_bounces; ++bounce) {
        bool hit = false;
        double tau = kInf;
        std::int64_t face_b = -1;
        Vec3d p_b{};

        if (have_cached_hit) {
          hit = cached_hit;
          tau = cached_tau;
          face_b = cached_face;
          p_b = cached_pb;
          have_cached_hit = false;
        } else {
          const Vec3d ray_origin = (bounce == 2) ? (pos + n1 * lift) : pos;
          const std::int64_t ign = (bounce == 2) ? -1 : cur_face;
          const double hit_tmin = (bounce == 2) ? 1e-6 : 1e-9;
          hit = first_hit_one(ray_origin, k_dir, hit_tmin, kInf, ign, tau, face_b, p_b);
        }
        if (!hit) break;
        if (bounce == 2) {
          tau = norm(p_b - pos);
        }

        const auto fbi = static_cast<std::size_t>(face_b);
        const Vec3d nb_raw = mesh_normals_[fbi];
        const double cos_b = -dot(k_dir, nb_raw);
        const bool front = cos_b > 1e-6;
        const bool back = two_sided_ && (cos_b < -1e-6);
        if (!(front || back)) break;

        const double nb_sign = front ? 1.0 : -1.0;
        const Vec3d nb = nb_raw * nb_sign;
        const Vec3d kb_in = k_dir;
        const double kb_dot_n = dot(kb_in, nb);

        w0 = w0 - kb_in * (dot(w0, nb) / kb_dot_n);
        w1 = w1 - kb_in * (dot(w1, nb) / kb_dot_n);
        w2 = w2 - kb_in * (dot(w2, nb) / kb_dot_n);

        pos = p_b;
        cur_face = face_b;
        internal_len += tau;
        rho *= mesh_reflection_[fbi];
        const Vec3d k_out = kb_in - nb * (2.0 * kb_dot_n);
        k_dir = k_out;

        bool exits = true;
        if (bounce < sbr_bounces) {
          cached_hit = first_hit_one(pos, k_out, 1e-9, kInf, cur_face, cached_tau,
                                     cached_face, cached_pb);
          have_cached_hit = true;
          exits = !cached_hit;
        }
        if (rough && !exits) {
          const double kc = -2.0 * k * kb_dot_n;
          rough_q2 += kc * kc;
        }

        if (exits) {
          const Vec3d r_vec = rx - pos;
          const double d_rx = norm(r_vec);
          const Vec3d r_hat = r_vec * (1.0 / std::max(d_rx, 1e-30));
          const double cr_ex = dot(r_hat, nb);
          bool vis_rx = cr_ex > 1e-6;
          if (self_shadow && vis_rx) {
            if (occluded_one(pos, rx, 1e-6, 1.0 - 1e-5, cur_face)) vis_rx = false;
          }
          if (vis_rx) {
            const double area_b = 0.5 * norm(cross(w1 - w0, w2 - w0));
            const Vec3d q_sbr = (r_hat - k_out) * k;
            const std::complex<double> integ =
                triangle_phase_integral_one(w0, w1, w2, area_b, q_sbr);
            const double obliq = 0.5 * dot(r_hat - kb_in, nb);
            const double tot_path = d1 + internal_len + d_rx;
            Vec3d p_virt{};
            double sp_scale = 0.0;
            virtual_bounce_point(p_first, pos, tot_path, d1 + internal_len, d_rx, tx, rx,
                                 p_virt, sp_scale);
            store_vec3(out_points, m, p_virt);
            if (rough) {
              const double kc = 2.0 * k * obliq;
              rough_q2 += kc * kc;
              const double chi = std::exp(-0.5 * rough_sigma * rough_sigma * rough_q2);
              out_amp[m] = flat_phase * rho * (k_over_2pi * obliq * sp_scale * chi) * integ;
            } else {
              out_amp[m] = flat_phase * rho * (k_over_2pi * obliq * sp_scale) * integ;
            }
          }
          break;
        }
      }
    }
  };

  if (sm.n_faces < kTubeBlock) {
    eval_range(0, sm.n_faces);
    return;
  }
  const std::int64_t n_blocks = (sm.n_faces + kTubeBlock - 1) / kTubeBlock;
  parallel_for_host(n_blocks, [&](std::int64_t blk) {
    const std::int64_t m0 = blk * kTubeBlock;
    const std::int64_t m1 = std::min(m0 + kTubeBlock, sm.n_faces);
    eval_range(m0, m1);
  });
}

}  // namespace sonar::sim
