// Straight-line shadow tests of python/gpusonar/sim/scene.py `Scene.visible` in C++ with OpenMP (sonar-7n1z): whether
// the segment from a sensor to each scatterer misses every sphere, box and capsule occluder. The arithmetic is NumPy's,
// step by step and in its order (compiled without fused multiply-adds), so the answers are NumPy's.
#pragma once

#include <cstdint>

namespace sonar::sim {

enum class OccluderKind : std::int32_t { Sphere = 0, Box = 1, Capsule = 2 };

/// One occluder: Sphere {centre x, y, z, radius}; Box {lo x, y, z, hi x, y, z}; Capsule {p0 x, y, z, p1 x, y, z,
/// radius}. Values as the scene holds them (the 0.999 radius and the 1e-4 box shrink are applied here, as NumPy does).
struct Occluder {
  OccluderKind kind = OccluderKind::Sphere;
  double v[7] = {0, 0, 0, 0, 0, 0, 0};
};

/// visible[i] &= the segment sensor -> points[i] (t in [0, t_end]) misses every occluder; `visible` [n] is read and
/// written (start it at 1 for the plain test).
void occluders_visible(const double* sensor, const double* points, std::int64_t n, const Occluder* occluders,
                       std::int64_t n_occluders, double t_end, std::uint8_t* visible);

}  // namespace sonar::sim
