// Apple Metal 3 time-domain backprojection and ray culling dispatch entry points.
#pragma once

#include <complex>
#include <cstddef>
#include <vector>

#include "sonar/recon/backproject.hpp"

namespace sonar::recon {

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

void backproject_metal(const BpInputs& inputs, const std::vector<Vec3d>& points,
                       const BpOptions& options, const std::vector<float>& sinc_table,
                       std::complex<float>* image, float* weight_sum = nullptr,
                       BpStats* stats = nullptr, const BpResident* resident = nullptr);

BpResident* bp_metal_resident_create(const BpInputs& inputs, const std::vector<float>& sinc_table, int device);
void bp_metal_resident_destroy(BpResident* resident);
int bp_metal_resident_device(const BpResident* resident);
std::size_t bp_metal_resident_bytes(const BpResident* resident);

#endif

}  // namespace sonar::recon
