#include "sonar/detect/cfar.hpp"

#include <cmath>
#include <stdexcept>

#include "sonar/core/parallel.hpp"
#include "sonar/detect/cfar_kernel.hpp"
#include "sonar/detect/metal_detect.hpp"

namespace sonar::detect {

#if SONAR_HAVE_CUDA
void cfar_cuda(const float* power, std::int64_t n, std::int64_t n_cols, const CfarOptions& options,
               const std::vector<double>& factor, unsigned char* detections, float* ratio, int device);
#endif

double cfar_threshold_factor(double pfa, std::int32_t n_train) {
  const auto n = static_cast<double>(n_train);
  return n * (std::pow(pfa, -1.0 / n) - 1.0);
}

CfarOptions cfar_window(double range_step, double resolution, const CfarWindow& window, double pfa) {
  if (!(range_step > 0.0) || !(resolution > 0.0) || !std::isfinite(range_step) || !std::isfinite(resolution)) {
    throw std::invalid_argument("cfar_window: range_step and resolution must be positive (metres)");
  }
  if (window.guard_resolutions < 0.0 || window.train_resolutions <= 0.0 || window.guard_m < 0.0 || window.train_m < 0.0) {
    throw std::invalid_argument("cfar_window: guard >= 0 and train > 0");
  }
  double guard_m = window.guard_resolutions * resolution;
  if (window.guard_m > 0.0) guard_m = window.guard_m > resolution ? window.guard_m : resolution;
  const double train_m = window.train_m > 0.0 ? window.train_m : window.train_resolutions * resolution;
  // A hair under the next integer still counts as that many cells (0.1 / 0.025 is 4, not 5).
  const auto cells = [&](double metres) { return static_cast<std::int32_t>(std::ceil(metres / range_step - 1e-9)); };
  CfarOptions o;
  o.pfa = pfa;
  o.guard = cells(guard_m);
  o.train = cells(train_m) < 1 ? 1 : cells(train_m);
  return o;
}

void cfar(Backend backend, const float* power, std::int64_t n_rows, std::int64_t n_cols,
          const CfarOptions& options, unsigned char* detections, float* ratio, int device) {
  if (options.guard < 0 || options.train < 1) throw std::invalid_argument("cfar: guard >= 0 and train >= 1");
  if (!(options.pfa > 0.0 && options.pfa < 1.0)) throw std::invalid_argument("cfar: pfa must be in (0, 1)");
  (void)device;  // used by the CUDA / Metal backends only
  if (n_rows <= 0 || n_cols <= 0) return;
  // The window shrinks at the edges, so the multiplier depends on the cell count.
  std::vector<double> factor(static_cast<std::size_t>(2 * options.train + 1), 0.0);
  for (std::int32_t c = 1; c <= 2 * options.train; ++c) {
    factor[static_cast<std::size_t>(c)] = cfar_threshold_factor(options.pfa, c);
  }
  const std::int64_t n = n_rows * n_cols;
  if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
    cfar_cuda(power, n, n_cols, options, factor, detections, ratio, device);
    return;
#else
    throw std::runtime_error("cfar: built without the CUDA backend");
#endif
  }
  if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    cfar_metal(power, n, n_cols, options, factor, detections, ratio, device);
    return;
#else
    throw std::runtime_error("Metal backend is not compiled in this build (SONAR_HAVE_METAL=OFF)");
#endif
  }
  const CfarKernel k{power, factor.data(), detections, ratio, n_cols, options.guard, options.train};
  parallel_for_host(n, k);
}

}  // namespace sonar::detect
