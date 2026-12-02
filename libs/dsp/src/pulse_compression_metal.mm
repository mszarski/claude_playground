#include "sonar/dsp/metal_dsp.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <complex>
#include <cstddef>
#include <cstdint>

#include "pulse_compression_metal_shader_src.hpp"
#include "sonar/core/metal_runtime.hpp"

namespace sonar::dsp {

namespace {

struct MetalDspLoadParams {
  std::int64_t total_items;
  std::int32_t is_real;
  std::int32_t pad0;
};

struct MetalDspBandParams {
  std::int64_t n;
  std::int64_t n_out;
  std::int64_t k0;
  std::int64_t half_bins;
  std::int64_t total_items;
  float taper_bins;
  float pad0;
};

struct MetalDspScaleParams {
  std::int64_t total_items;
  float scale_re;
  float scale_im;
};

struct MetalDspPadParams {
  std::int64_t n;
  std::int64_t n_fft;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalDspMultiplyParams {
  std::int64_t n_fft;
  std::int64_t total_items;
};

struct MetalDspCropParams {
  std::int64_t n;
  std::int64_t n_fft;
  std::int64_t total_items;
  float scale;
  float pad0;
};

}  // namespace

void baseband_metal(const float* in, bool is_real, std::int64_t n_channels, std::int64_t n,
                    std::int64_t n_out, std::int64_t k0, std::int64_t half, float taper_bins,
                    float gain, std::complex<float> rot, float* out, int device) {
  if (n_channels <= 0 || n <= 0 || n_out <= 0) return;
  const std::int64_t total_in = n_channels * n;
  const std::int64_t total_out = n_channels * n_out;
  const std::size_t in_bytes = static_cast<std::size_t>(total_in) * (is_real ? 1U : 2U) * sizeof(float);
  const std::size_t x_bytes = static_cast<std::size_t>(total_in) * 2U * sizeof(float);
  const std::size_t y_bytes = static_cast<std::size_t>(total_out) * 2U * sizeof(float);

  SharedMetalBuffer b_in = SharedMetalBuffer::wrap_or_upload(device, in, in_bytes);
  SharedMetalBuffer b_x = SharedMetalBuffer::alloc(device, x_bytes, false);
  SharedMetalBuffer b_y = SharedMetalBuffer::wrap_or_upload(device, out, y_bytes, true);

  // Step 1: Load real or complex samples into unified complex work buffer on GPU.
  MetalDspLoadParams load_p{total_in, is_real ? 1 : 0, 0};
  SharedMetalBuffer b_load_p = SharedMetalBuffer::wrap_or_upload(device, &load_p, sizeof(load_p));
  id<MTLComputePipelineState> pso_load = metal_get_pipeline(
      device, "dsp_metal", metal_shaders::kDspMetalSource, "dsp_load_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_load_p.handle() offset:0 atIndex:0];
    [enc setBuffer:b_in.handle() offset:0 atIndex:1];
    [enc setBuffer:b_x.handle() offset:0 atIndex:2];
    metal_encode_1d(enc, pso_load, total_in);
  });

  // Step 2: Forward batched FFT directly in unified memory via Accelerate vDSP + GCD.
  metal_vdsp_fft_batched(b_x.as<float>(), n, n_channels, false);

  // Step 3: Extract carrier-centred passband and apply edge taper on GPU.
  MetalDspBandParams band_p{n, n_out, k0, half, total_out, taper_bins, 0.0f};
  SharedMetalBuffer b_band_p = SharedMetalBuffer::wrap_or_upload(device, &band_p, sizeof(band_p));
  id<MTLComputePipelineState> pso_band = metal_get_pipeline(
      device, "dsp_metal", metal_shaders::kDspMetalSource, "dsp_band_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_band_p.handle() offset:0 atIndex:0];
    [enc setBuffer:b_x.handle() offset:0 atIndex:1];
    [enc setBuffer:b_y.handle() offset:0 atIndex:2];
    metal_encode_1d(enc, pso_band, total_out);
  });

  // Step 4: Unnormalised inverse batched FFT via Accelerate vDSP.
  metal_vdsp_fft_batched(b_y.as<float>(), n_out, n_channels, true);

  // Step 5: Apply complex gain + t=0 phase rotation on GPU.
  const std::complex<float> scale = gain * rot;
  MetalDspScaleParams scale_p{total_out, scale.real(), scale.imag()};
  SharedMetalBuffer b_scale_p = SharedMetalBuffer::wrap_or_upload(device, &scale_p, sizeof(scale_p));
  id<MTLComputePipelineState> pso_scale = metal_get_pipeline(
      device, "dsp_metal", metal_shaders::kDspMetalSource, "dsp_scale_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_scale_p.handle() offset:0 atIndex:0];
    [enc setBuffer:b_y.handle() offset:0 atIndex:1];
    metal_encode_1d(enc, pso_scale, total_out);
  });

  b_y.download(out, y_bytes);
}

void pulse_compress_metal(float* data, std::int64_t n_channels, std::int64_t n,
                          std::int64_t n_fft, const std::complex<float>* h, int device) {
  if (n_channels <= 0 || n <= 0 || n_fft <= 0) return;
  const std::int64_t total_samples = n_channels * n;
  const std::int64_t total_fft = n_channels * n_fft;
  const std::size_t data_bytes = static_cast<std::size_t>(total_samples) * 2U * sizeof(float);
  const std::size_t h_bytes = static_cast<std::size_t>(n_fft) * 2U * sizeof(float);
  const std::size_t x_bytes = static_cast<std::size_t>(total_fft) * 2U * sizeof(float);

  SharedMetalBuffer b_data = SharedMetalBuffer::wrap_or_upload(device, data, data_bytes, true);
  SharedMetalBuffer b_h = SharedMetalBuffer::wrap_or_upload(device, h, h_bytes);
  SharedMetalBuffer b_x = SharedMetalBuffer::alloc(device, x_bytes, false);

  MetalDspPadParams pad_p{n, n_fft, total_fft, 0};
  SharedMetalBuffer b_pad_p = SharedMetalBuffer::wrap_or_upload(device, &pad_p, sizeof(pad_p));
  id<MTLComputePipelineState> pso_pad = metal_get_pipeline(
      device, "dsp_metal", metal_shaders::kDspMetalSource, "dsp_pad_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_pad_p.handle() offset:0 atIndex:0];
    [enc setBuffer:b_data.handle() offset:0 atIndex:1];
    [enc setBuffer:b_x.handle() offset:0 atIndex:2];
    metal_encode_1d(enc, pso_pad, total_fft);
  });

  metal_vdsp_fft_batched(b_x.as<float>(), n_fft, n_channels, false);

  MetalDspMultiplyParams mul_p{n_fft, total_fft};
  SharedMetalBuffer b_mul_p = SharedMetalBuffer::wrap_or_upload(device, &mul_p, sizeof(mul_p));
  id<MTLComputePipelineState> pso_mul = metal_get_pipeline(
      device, "dsp_metal", metal_shaders::kDspMetalSource, "dsp_multiply_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_mul_p.handle() offset:0 atIndex:0];
    [enc setBuffer:b_x.handle() offset:0 atIndex:1];
    [enc setBuffer:b_h.handle() offset:0 atIndex:2];
    metal_encode_1d(enc, pso_mul, total_fft);
  });

  metal_vdsp_fft_batched(b_x.as<float>(), n_fft, n_channels, true);

  MetalDspCropParams crop_p{n, n_fft, total_samples, 1.0f / static_cast<float>(n_fft), 0.0f};
  SharedMetalBuffer b_crop_p = SharedMetalBuffer::wrap_or_upload(device, &crop_p, sizeof(crop_p));
  id<MTLComputePipelineState> pso_crop = metal_get_pipeline(
      device, "dsp_metal", metal_shaders::kDspMetalSource, "dsp_crop_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_crop_p.handle() offset:0 atIndex:0];
    [enc setBuffer:b_x.handle() offset:0 atIndex:1];
    [enc setBuffer:b_data.handle() offset:0 atIndex:2];
    metal_encode_1d(enc, pso_crop, total_samples);
  });

  b_data.download(data, data_bytes);
}

}  // namespace sonar::dsp

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
