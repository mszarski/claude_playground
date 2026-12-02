#include "sonar/detect/metal_detect.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cfar_metal_shader_src.hpp"
#include "sonar/core/ds_float.hpp"
#include "sonar/core/metal_runtime.hpp"

namespace sonar::detect {

namespace {

struct MetalCfarParams {
  std::int64_t total_cells;
  std::int64_t n_cols;
  std::int32_t guard;
  std::int32_t train;
  std::int32_t has_ratio;
  std::int32_t pad0;
};

}  // namespace

void cfar_metal(const float* power, std::int64_t n, std::int64_t n_cols,
                const CfarOptions& options, const std::vector<double>& factor,
                unsigned char* detections, float* ratio, int device) {
  if (n <= 0 || n_cols <= 0) return;
  (void)metal_get_device(device);

  std::vector<ds_float> factor_ds(factor.size());
  for (std::size_t i = 0; i < factor.size(); ++i) {
    factor_ds[i] = ds_from_double(factor[i]);
  }

  const auto count = static_cast<std::size_t>(n);
  MetalCfarParams cp{n, n_cols, options.guard, options.train, ratio != nullptr ? 1 : 0, 0};

  SharedMetalBuffer b_cp = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
  SharedMetalBuffer b_pwr = SharedMetalBuffer::wrap_or_upload(device, power, count * sizeof(float));
  SharedMetalBuffer b_fac = SharedMetalBuffer::wrap_or_upload(device, factor_ds.data(), factor_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_det = SharedMetalBuffer::wrap_or_upload(device, detections, count * sizeof(unsigned char), true);
  SharedMetalBuffer b_rat = ratio != nullptr
                                ? SharedMetalBuffer::wrap_or_upload(device, ratio, count * sizeof(float), true)
                                : SharedMetalBuffer::alloc(device, 16U, true);

  id<MTLComputePipelineState> pso = metal_get_pipeline(
      device, "detect_metal", metal_shaders::kDetectMetalSource, "cell_averaging_cfar_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
    [enc setBuffer:b_pwr.handle() offset:0 atIndex:1];
    [enc setBuffer:b_fac.handle() offset:0 atIndex:2];
    [enc setBuffer:b_det.handle() offset:0 atIndex:3];
    [enc setBuffer:b_rat.handle() offset:0 atIndex:4];
    metal_encode_1d(enc, pso, n);
  });

  b_det.download(detections, count * sizeof(unsigned char));
  if (ratio != nullptr) {
    b_rat.download(ratio, count * sizeof(float));
  }
}

}  // namespace sonar::detect

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
