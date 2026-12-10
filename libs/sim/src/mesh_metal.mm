// Metal path of the triangle-mesh targets (sonar-jc0k; see mesh_float.hpp and mesh_metal.metal): the host packs the
// BVH into the local float frame (`mesh_float_pack`, shared with the host emulation), the device evaluates each facet
// (PO) or ray tube (SBR), the host writes the PO points (centroids, double) and finishes each SBR tube in double
// (`mesh_float_sbr_finish`). Never compiled or run on Apple hardware.
#include "sonar/sim/mesh_targets.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "mesh_metal_shader_src.hpp"
#include "sonar/core/metal_runtime.hpp"

namespace sonar::sim {

namespace {

static_assert(sizeof(MeshFloatParams) == 72, "MeshFloatParams layout (MSL: int 4, float 4)");
static_assert(sizeof(MeshSbrOut) == 32, "MeshSbrOut layout");

template <typename T>
SharedMetalBuffer upload(int device, const std::vector<T>& v) {
  return SharedMetalBuffer::wrap_or_upload(device, v.data(), v.size() * sizeof(T));
}

/// Buffers 1-12: the BVH arrays of mesh_metal.metal's two kernels.
struct BvhBuffers {
  SharedMetalBuffer b[12];
  BvhBuffers(int device, const MeshFloatPack& f)
      : b{upload(device, f.order), upload(device, f.leaf_v0), upload(device, f.leaf_e1), upload(device, f.leaf_e2),
          upload(device, f.leaf_edge_prod), upload(device, f.bmin), upload(device, f.bmax), upload(device, f.normals),
          upload(device, f.centroids), upload(device, f.rel), upload(device, f.areas), upload(device, f.reflection)} {}
  void bind(id<MTLComputeCommandEncoder> enc) const {
    for (int i = 0; i < 12; ++i) [enc setBuffer:b[i].handle() offset:0 atIndex:static_cast<NSUInteger>(i + 1)];
  }
};

}  // namespace

void mesh_po_evaluate_metal(const MeshBvh& bvh, const Vec3d& tx, const Vec3d& rx, double k, bool self_shadow,
                            double* out_points, std::complex<double>* out_amp, int device) {
  const MeshBvhArrays a = bvh.arrays();
  if (a.n_faces <= 0) return;
  const MeshFloatPack frame = mesh_float_pack(bvh);
  const MeshFloatParams p = mesh_float_params(bvh, frame, tx, rx, k, self_shadow, a.n_faces, 1, false);
  SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device, &p, sizeof(p));
  const BvhBuffers bufs(device, frame);
  SharedMetalBuffer b_amp = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(2 * a.n_faces) * sizeof(float), true);
  id<MTLComputePipelineState> pso = metal_get_pipeline(device, "mesh_metal", metal_shaders::kMeshMetalSource, "mesh_po_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_p.handle() offset:0 atIndex:0];
    bufs.bind(enc);
    [enc setBuffer:b_amp.handle() offset:0 atIndex:13];
    metal_encode_1d(enc, pso, a.n_faces);
  });
  const float* r = b_amp.as<float>();
  for (std::int64_t f = 0; f < a.n_faces; ++f) {
    out_points[3 * f] = a.centroids[f].x;
    out_points[3 * f + 1] = a.centroids[f].y;
    out_points[3 * f + 2] = a.centroids[f].z;
    out_amp[f] = {r[2 * f], r[2 * f + 1]};
  }
}

void mesh_sbr_evaluate_metal(const MeshBvh& bvh, const MeshFacetView& sm, const Vec3d& tx, const Vec3d& rx, double k,
                             int sbr_bounces, bool self_shadow, double* out_points, std::complex<double>* out_amp,
                             int device) {
  if (sm.n_faces <= 0) return;
  const MeshFloatPack frame = mesh_float_pack(bvh);
  const MeshFloatSbrPack sp = mesh_float_sbr_pack(sm, frame);
  std::vector<MeshSbrOut> outs(static_cast<std::size_t>(sm.n_faces), MeshSbrOut{});
  if (bvh.n_faces() > 0) {
    const MeshFloatParams p = mesh_float_params(bvh, frame, tx, rx, k, self_shadow, sm.n_faces, sbr_bounces, sm.two_sided);
    SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device, &p, sizeof(p));
    const BvhBuffers bufs(device, frame);
    SharedMetalBuffer b_p1 = upload(device, sp.p1), b_rel = upload(device, sp.rel), b_n = upload(device, sp.normals),
                      b_r = upload(device, sp.reflection);
    SharedMetalBuffer b_out = SharedMetalBuffer::alloc(device, outs.size() * sizeof(MeshSbrOut), true);
    id<MTLComputePipelineState> pso = metal_get_pipeline(device, "mesh_metal", metal_shaders::kMeshMetalSource,
                                                         "mesh_sbr_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      bufs.bind(enc);
      [enc setBuffer:b_p1.handle() offset:0 atIndex:13];
      [enc setBuffer:b_rel.handle() offset:0 atIndex:14];
      [enc setBuffer:b_n.handle() offset:0 atIndex:15];
      [enc setBuffer:b_r.handle() offset:0 atIndex:16];
      [enc setBuffer:b_out.handle() offset:0 atIndex:17];
      metal_encode_1d(enc, pso, sm.n_faces);
    });
    b_out.download(outs.data(), outs.size() * sizeof(MeshSbrOut));
  }
  mesh_float_sbr_finish(frame, sp, sm, tx, rx, outs.data(), out_points, out_amp);
}

}  // namespace sonar::sim

#endif
