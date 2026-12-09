// Metal 3 kernels of the triangle-mesh targets (sonar-jc0k): physical optics one thread a facet
// (`mesh_po_kernel`) and shooting-and-bouncing rays one thread a ray tube (`mesh_sbr_kernel`), the steps of
// mesh_cuda.cu (LBVH traversal, Moller-Trumbore, the planar-triangle phase integral). Metal has no double (MSL
// Specification 4.1 section 2.1), so the arithmetic is libs/sim/include/sonar/sim/mesh_float.hpp in a local float
// frame (the host runs the same source: mesh_float.cpp, tests/python/test_metal_emulation.py); the host writes the PO
// points and finishes each SBR tube's point and spreading in double (mesh_metal.mm). No atomics: each thread owns its
// output. Never compiled or run on Apple hardware.
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"
#include "sonar/sim/mesh_float.hpp"

using namespace metal;
using namespace sonar;

kernel void mesh_po_kernel(constant MeshFloatParams& p [[buffer(0)]],
                           device const int* order [[buffer(1)]],
                           device const float* leaf_v0 [[buffer(2)]],
                           device const float* leaf_e1 [[buffer(3)]],
                           device const float* leaf_e2 [[buffer(4)]],
                           device const float* leaf_edge_prod [[buffer(5)]],
                           device const float* bmin [[buffer(6)]],
                           device const float* bmax [[buffer(7)]],
                           device const float* normals [[buffer(8)]],
                           device const float* centroids [[buffer(9)]],
                           device const float* rel [[buffer(10)]],
                           device const float* areas [[buffer(11)]],
                           device const float* reflection [[buffer(12)]],
                           device float* amp [[buffer(13)]],
                           uint gid [[thread_position_in_grid]]) {
  const int f = static_cast<int>(gid);
  if (f >= p.n_items) return;
  MeshFloatBvh b;
  b.order = order;
  b.leaf_v0 = leaf_v0;
  b.leaf_e1 = leaf_e1;
  b.leaf_e2 = leaf_e2;
  b.leaf_edge_prod = leaf_edge_prod;
  b.bmin = bmin;
  b.bmax = bmax;
  b.normals = normals;
  b.centroids = centroids;
  b.rel = rel;
  b.areas = areas;
  b.reflection = reflection;
  const mfc a = mesh_float_po(p, b, f);
  amp[2 * f] = a.re;
  amp[2 * f + 1] = a.im;
}

kernel void mesh_sbr_kernel(constant MeshFloatParams& p [[buffer(0)]],
                            device const int* order [[buffer(1)]],
                            device const float* leaf_v0 [[buffer(2)]],
                            device const float* leaf_e1 [[buffer(3)]],
                            device const float* leaf_e2 [[buffer(4)]],
                            device const float* leaf_edge_prod [[buffer(5)]],
                            device const float* bmin [[buffer(6)]],
                            device const float* bmax [[buffer(7)]],
                            device const float* normals [[buffer(8)]],
                            device const float* centroids [[buffer(9)]],
                            device const float* rel [[buffer(10)]],
                            device const float* areas [[buffer(11)]],
                            device const float* reflection [[buffer(12)]],
                            device const float* s_p1 [[buffer(13)]],
                            device const float* s_rel [[buffer(14)]],
                            device const float* s_normals [[buffer(15)]],
                            device const float* s_reflection [[buffer(16)]],
                            device MeshSbrOut* outs [[buffer(17)]],
                            uint gid [[thread_position_in_grid]]) {
  const int m = static_cast<int>(gid);
  if (m >= p.n_items) return;
  MeshFloatBvh b;
  b.order = order;
  b.leaf_v0 = leaf_v0;
  b.leaf_e1 = leaf_e1;
  b.leaf_e2 = leaf_e2;
  b.leaf_edge_prod = leaf_edge_prod;
  b.bmin = bmin;
  b.bmax = bmax;
  b.normals = normals;
  b.centroids = centroids;
  b.rel = rel;
  b.areas = areas;
  b.reflection = reflection;
  MeshFloatSbrFacets sf;
  sf.p1 = s_p1;
  sf.rel = s_rel;
  sf.normals = s_normals;
  sf.reflection = s_reflection;
  outs[m] = mesh_float_sbr(p, b, sf, m);
}
