// Triangle-mesh targets in the Helmholtz-Kirchhoff (physical optics) approximation with
// 30-bit Morton-sorted complete binary heap LBVH ray occlusion and multi-bounce SBR
// (C++20 + OpenMP counterpart of python/gpusonar/sim/mesh_targets.py).
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "sonar/core/vec.hpp"
#include "sonar/sim/mesh_float.hpp"

namespace sonar::sim {

/// Exact closed-form planar-triangle phase integral
///   I_Delta(q) = integral_Delta exp(+i q . (x - x_c)) dS
/// over `n_faces` triangles (`v0, v1, v2` [F, 3], `areas` [F]).
/// When `q_shared` is true, `q` has shape [3]; otherwise `q` has shape [F, 3].
void triangle_phase_integral(const double* v0, const double* v1, const double* v2,
                             const double* areas, const double* q, bool q_shared,
                             std::int64_t n_faces, std::complex<double>* out);

/// Single-triangle phase integral helper.
std::complex<double> triangle_phase_integral_one(const Vec3d& v0, const Vec3d& v1,
                                                 const Vec3d& v2, double area,
                                                 const Vec3d& q);

/// Read-only view of an SBR subdivided facet mesh.
struct MeshFacetView {
  std::int64_t n_faces = 0;
  const double* v0 = nullptr;         ///< [F, 3]
  const double* v1 = nullptr;         ///< [F, 3]
  const double* v2 = nullptr;         ///< [F, 3]
  const double* normals = nullptr;    ///< [F, 3]
  const double* centroids = nullptr;  ///< [F, 3]
  const std::complex<double>* reflection = nullptr;  ///< [F]
  bool two_sided = false;
};

/// Read-only pointers to a MeshBvh's arrays (for the CUDA kernels of mesh_cuda.cu, sonar-7n1z).
struct MeshBvhArrays {
  std::int64_t n_faces = 0;
  std::int64_t leaf_base = 1;
  bool two_sided = false;
  double max_edge_max = 0.0;
  const std::int64_t* order = nullptr;      ///< [F] original face of each leaf
  const Vec3d* leaf_v0 = nullptr;           ///< [F] by leaf
  const Vec3d* leaf_e1 = nullptr;
  const Vec3d* leaf_e2 = nullptr;
  const double* leaf_edge_prod = nullptr;
  const Vec3d* bmin = nullptr;              ///< [2 * leaf_base] heap
  const Vec3d* bmax = nullptr;
  const Vec3d* v0 = nullptr;                ///< [F] by original face
  const Vec3d* v1 = nullptr;
  const Vec3d* v2 = nullptr;
  const double* areas = nullptr;
  const Vec3d* normals = nullptr;
  const Vec3d* centroids = nullptr;
  const std::complex<double>* reflection = nullptr;
};

/// 30-bit Morton-sorted complete binary AABB hierarchy + mesh facet geometry.
class MeshBvh {
 public:
  static constexpr double kAabbPad = 1e-9;
  static constexpr double kBaryEps = 1e-9;

  MeshBvh() = default;

  MeshBvh(std::int64_t n_faces, const double* v0, const double* v1, const double* v2,
          const double* areas, const double* normals, const double* centroids,
          const double* bbox_min, const double* bbox_max,
          const std::complex<double>* reflection, const Vec3d& bounds_lo,
          const Vec3d& bounds_hi, double max_edge_max, bool two_sided);

  std::int64_t n_faces() const { return n_faces_; }
  int depth() const { return depth_; }
  std::int64_t leaf_base() const { return leaf_base_; }
  double max_edge_max() const { return max_edge_max_; }
  bool two_sided() const { return two_sided_; }

  const std::vector<std::int64_t>& order() const { return order_; }

  /// Pointers to the arrays (valid while this object lives and is not changed).
  MeshBvhArrays arrays() const {
    MeshBvhArrays a;
    a.n_faces = n_faces_;
    a.leaf_base = leaf_base_;
    a.two_sided = two_sided_;
    a.max_edge_max = max_edge_max_;
    a.order = order_.data();
    a.leaf_v0 = leaf_v0_.data();
    a.leaf_e1 = leaf_e1_.data();
    a.leaf_e2 = leaf_e2_.data();
    a.leaf_edge_prod = leaf_edge_prod_.data();
    a.bmin = bmin_.data();
    a.bmax = bmax_.data();
    a.v0 = mesh_v0_.data();
    a.v1 = mesh_v1_.data();
    a.v2 = mesh_v2_.data();
    a.areas = mesh_areas_.data();
    a.normals = mesh_normals_.data();
    a.centroids = mesh_centroids_.data();
    a.reflection = mesh_reflection_.data();
    return a;
  }

  /// Single-segment occlusion query: true if `origin + t * (target - origin)` hits any
  /// triangle (other than `ignore_face`, when >= 0) for `t in (t_min, t_max)`.
  bool occluded_one(const Vec3d& origin, const Vec3d& target, double t_min, double t_max,
                    std::int64_t ignore_face = -1) const;

  /// Closest intersection along `origin + t * dir` for `t in (t_min, t_max)`.
  bool first_hit_one(const Vec3d& origin, const Vec3d& dir, double t_min, double t_max,
                     std::int64_t ignore_face, double& best_t, std::int64_t& best_face,
                     Vec3d& best_point) const;

  /// Batched segment occlusion (`origins` [n_origins, 3], `targets` [n_targets, 3],
  /// optional `ignore_face` [n_ignore]; length-1 inputs broadcast across `n_rays`).
  void occluded_batch(const double* origins, std::int64_t n_origins, const double* targets,
                      std::int64_t n_targets, double t_min, double t_max,
                      const std::int64_t* ignore_face, std::int64_t n_ignore,
                      std::uint8_t* out) const;

  /// Batched closest intersection (`origins` [n_origins, 3], `directions` [n_dirs, 3],
  /// optional `ignore_face` [n_ignore]; length-1 inputs broadcast across `n_rays`).
  void first_hit_batch(const double* origins, std::int64_t n_origins,
                       const double* directions, std::int64_t n_dirs, double t_min,
                       double t_max, const std::int64_t* ignore_face,
                       std::int64_t n_ignore, std::uint8_t* out_hit, double* out_t,
                       std::int64_t* out_face, double* out_points) const;

  /// 1-bounce Helmholtz-Kirchhoff / physical optics evaluation across all mesh facets.
  void po_evaluate(const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                   double* out_points, std::complex<double>* out_amp) const;

  /// Multi-bounce shooting-and-bouncing rays (SBR) evaluation across `sbr_mesh` ray tubes. `rough_sigma` > 0
  /// (opt-in, sonar-h5es) multiplies each tube by exp(-sigma^2 sum_b (k n_b.(k_out,b - k_in,b))^2 / 2): the facet
  /// roughness factor at every bounce's own geometry (the last bounce's out direction is the receiver's); 0 = smooth.
  void sbr_evaluate(const MeshFacetView& sbr_mesh, const Vec3d& tx, const Vec3d& rx,
                    double k, int sbr_bounces, bool self_shadow, double* out_points,
                    std::complex<double>* out_amp, double rough_sigma = 0.0) const;

 private:
  std::int64_t n_faces_ = 0;
  int depth_ = 0;
  std::int64_t leaf_base_ = 1;
  double max_edge_max_ = 0.0;
  bool two_sided_ = false;

  // Original mesh facet arrays [n_faces_]
  std::vector<Vec3d> mesh_v0_;
  std::vector<Vec3d> mesh_v1_;
  std::vector<Vec3d> mesh_v2_;
  std::vector<double> mesh_areas_;
  std::vector<Vec3d> mesh_normals_;
  std::vector<Vec3d> mesh_centroids_;
  std::vector<std::complex<double>> mesh_reflection_;

  // Morton-sorted leaf arrays [n_faces_] and complete binary AABB heap [2 * leaf_base_]
  std::vector<std::int64_t> order_;
  std::vector<Vec3d> leaf_v0_;
  std::vector<Vec3d> leaf_e1_;
  std::vector<Vec3d> leaf_e2_;
  std::vector<double> leaf_edge_prod_;
  std::vector<Vec3d> bmin_;
  std::vector<Vec3d> bmax_;
};

/// The CUDA versions of MeshBvh::po_evaluate and MeshBvh::sbr_evaluate (libs/sim/src/mesh_cuda.cu, sonar-7n1z): one
/// device thread a facet (PO) or a ray tube (SBR), the same steps as the host's in double precision; equal to the host
/// to a float tolerance, not to the bit (tests/python/test_mesh_cuda.py). Outputs are host memory. Defined only when
/// the build has CUDA (SONAR_HAVE_CUDA); callers check.
void mesh_po_evaluate_cuda(const MeshBvh& bvh, const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                           double* out_points, std::complex<double>* out_amp, int device = 0);
void mesh_sbr_evaluate_cuda(const MeshBvh& bvh, const MeshFacetView& sbr_mesh, const Vec3d& tx, const Vec3d& rx,
                            double k, int sbr_bounces, bool self_shadow, double* out_points,
                            std::complex<double>* out_amp, int device = 0, double rough_sigma = 0.0);

/// sonar-jc0k: a MeshBvh in the Metal kernels' numbers (mesh_float.hpp): a local frame about the root box's centre,
/// float arrays, boxes rounded outwards, each facet's vertices relative to its centroid. libs/sim/src/mesh_float.cpp.
struct MeshFloatPack {
  double origin[3] = {0.0, 0.0, 0.0};
  float t_eps = 0.0f;
  std::vector<std::int32_t> order;
  std::vector<float> leaf_v0, leaf_e1, leaf_e2, leaf_edge_prod, bmin, bmax, normals, centroids, rel, areas, reflection;
  MeshFloatBvh view() const;
};
MeshFloatPack mesh_float_pack(const MeshBvh& bvh);

/// The SBR source facets in the same frame (`p1_world`: the tube's first point in double, for the host's finish).
struct MeshFloatSbrPack {
  std::vector<float> p1, rel, normals, reflection;
  std::vector<double> p1_world;
  MeshFloatSbrFacets view() const;
};
MeshFloatSbrPack mesh_float_sbr_pack(const MeshFacetView& sm, const MeshFloatPack& frame);

/// The scalars of one evaluation in the local frame (lift: the double kernel's, raised to t_eps).
MeshFloatParams mesh_float_params(const MeshBvh& bvh, const MeshFloatPack& frame, const Vec3d& tx, const Vec3d& rx,
                                  double k, bool self_shadow, std::int64_t n_items, int sbr_bounces, bool s_two_sided);

/// The host's double-precision finish of a tube the device (or its emulation) left: the virtual bounce point and the
/// spreading factor (mesh_cuda.cu virtual_bounce), the amplitude scaled by it.
void mesh_float_sbr_finish(const MeshFloatPack& frame, const MeshFloatSbrPack& sp, const MeshFacetView& sm,
                           const Vec3d& tx, const Vec3d& rx, const MeshSbrOut* outs, double* out_points,
                           std::complex<double>* out_amp);

/// The Metal kernels' arithmetic on the host (OpenMP over facets / tubes): how the Metal path's numbers are checked
/// without Apple hardware (tests/python/test_metal_emulation.py).
void mesh_po_evaluate_float_host(const MeshBvh& bvh, const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                                 double* out_points, std::complex<double>* out_amp);
void mesh_sbr_evaluate_float_host(const MeshBvh& bvh, const MeshFacetView& sbr_mesh, const Vec3d& tx, const Vec3d& rx,
                                  double k, int sbr_bounces, bool self_shadow, double* out_points,
                                  std::complex<double>* out_amp);

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
/// The same on the Apple GPU (mesh_metal.mm; written, never compiled or run).
void mesh_po_evaluate_metal(const MeshBvh& bvh, const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                            double* out_points, std::complex<double>* out_amp, int device = 0);
void mesh_sbr_evaluate_metal(const MeshBvh& bvh, const MeshFacetView& sbr_mesh, const Vec3d& tx, const Vec3d& rx,
                             double k, int sbr_bounces, bool self_shadow, double* out_points,
                             std::complex<double>* out_amp, int device = 0);
#endif

}  // namespace sonar::sim
