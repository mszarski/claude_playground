// Apple Metal 3 cell-averaging CFAR dispatch entry point.
#pragma once

#include <cstdint>
#include <vector>

#include "sonar/detect/cfar.hpp"

namespace sonar::detect {

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

void cfar_metal(const float* power, std::int64_t n, std::int64_t n_cols,
                const CfarOptions& options, const std::vector<double>& factor,
                unsigned char* detections, float* ratio = nullptr, int device = 0);

/// Convenience alias for 2-D range x bearing cell-averaging CFAR on Backend::Metal.
inline void cell_averaging_cfar(const float* power, std::int64_t n_rows, std::int64_t n_cols,
                                const CfarOptions& options, unsigned char* detections,
                                float* ratio = nullptr, int device = 0) {
  cfar(Backend::Metal, power, n_rows, n_cols, options, detections, ratio, device);
}

#endif

}  // namespace sonar::detect
