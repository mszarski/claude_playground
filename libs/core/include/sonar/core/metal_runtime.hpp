// Apple Silicon Metal 3 unified-memory runtime and Accelerate vDSP FFT plan cache.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
#ifdef __OBJC__
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif
#endif

namespace sonar {

/// Runtime queries delegated from platform.cpp when SONAR_HAVE_METAL=1.
bool metal_runtime_available();
int metal_runtime_device_count();
const char* metal_runtime_device_name(int device);
std::int64_t metal_runtime_recommended_working_set_bytes(int device);

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

/// Clear cached Metal buffer pools and Accelerate FFT setups (test / teardown helper).
void metal_runtime_clear_caches();

/// Batched in-place interleaved complex float32 FFT via Apple Accelerate vDSP + GCD.
/// Neither forward (`inverse == false`, exp(-i 2 pi k m / n)) nor inverse (`inverse == true`,
/// exp(+i 2 pi k m / n)) is scaled, matching `sonar::dsp::fft_unscaled` and `cuFFT`.
void metal_vdsp_fft_batched(float* interleaved_data, std::int64_t n, std::int64_t batch, bool inverse);

/// Real-to-complex forward FFT via Accelerate `vDSP_fft_zrip` for power-of-two `n >= 4`,
/// falling back to `metal_vdsp_fft_batched` for general lengths. Writes `n / 2 + 1` complex
/// bins per row into `complex_out` ([batch, n / 2 + 1] interleaved float2).
void metal_vdsp_rfft_batched(const float* real_in, float* complex_out, std::int64_t n, std::int64_t batch);

#ifdef __OBJC__

/// Return the validated `MTLDevice` for index `device`, or throw `std::runtime_error`.
id<MTLDevice> metal_get_device(int device);

/// Return the shared thread-safe `MTLCommandQueue` for `device`.
id<MTLCommandQueue> metal_get_queue(int device);

/// Compile (once per device + library_key) and return the cached `MTLComputePipelineState`
/// for `kernel_name`. Shaders are compiled as Metal 3.0 with safe IEEE-754 math (`MTLMathModeSafe`
/// / `fastMathEnabled = NO`) so `ds_float` Knuth/Dekker error-free transformations remain exact.
id<MTLComputePipelineState> metal_get_pipeline(int device, const char* library_key,
                                               const char* msl_source, const char* kernel_name);

/// Encode a 1-D compute grid of `total_threads` items on an active `MTLComputeCommandEncoder`.
void metal_encode_1d(id<MTLComputeCommandEncoder> encoder,
                     id<MTLComputePipelineState> pipeline,
                     std::int64_t total_threads);

/// Create a command buffer + compute encoder on `device`, invoke `encode_fn` to bind buffers
/// and dispatch one or more kernels, commit, wait until completed, and check GPU status.
template <typename EncodeFn>
void metal_run_command_buffer(int device, EncodeFn&& encode_fn) {
  @autoreleasepool {
    id<MTLCommandQueue> queue = metal_get_queue(device);
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    if (cmd == nil) {
      throw std::runtime_error("Metal: failed to create MTLCommandBuffer");
    }
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (enc == nil) {
      throw std::runtime_error("Metal: failed to create MTLComputeCommandEncoder");
    }
    encode_fn(enc);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status == MTLCommandBufferStatusError) {
      const char* msg = cmd.error != nil ? [[cmd.error localizedDescription] UTF8String] : "unknown GPU error";
      throw std::runtime_error(std::string("Metal command buffer execution failed: ") + (msg ? msg : "unknown"));
    }
  }
}

/// Zero-copy Unified Memory buffer (`MTLResourceStorageModeShared`).
///
/// On Apple Silicon (`device.hasUnifiedMemory == YES`), page-aligned host buffers are wrapped
/// directly with `newBufferWithBytesNoCopy:` (zero allocation, zero memcpy). Unaligned host
/// buffers and scratch allocations draw from a pooled `MTLResourceStorageModeShared` slab
/// residing in unified system RAM (CPU and GPU share cache-coherent physical pages with zero
/// PCIe transfer).
class SharedMetalBuffer {
 public:
  SharedMetalBuffer() = default;
  SharedMetalBuffer(const SharedMetalBuffer&) = delete;
  SharedMetalBuffer& operator=(const SharedMetalBuffer&) = delete;
  SharedMetalBuffer(SharedMetalBuffer&& other) noexcept;
  SharedMetalBuffer& operator=(SharedMetalBuffer&& other) noexcept;
  ~SharedMetalBuffer();

  /// Allocate unified shared memory of `bytes` (pooled; at least 16 bytes on Metal).
  static SharedMetalBuffer alloc(int device, std::size_t bytes, bool zero_fill = false);

  /// Wrap page-aligned host memory zero-copy when possible, else copy into a pooled shared buffer.
  static SharedMetalBuffer wrap_or_upload(int device, const void* host_ptr, std::size_t bytes,
                                          bool writable = false);

  /// Copy contents back to `dst_host` (a no-op when zero-copy wrapped around `dst_host`).
  void download(void* dst_host, std::size_t bytes) const;

  void zero();

  id<MTLBuffer> handle() const { return buffer_; }
  void* contents() const { return buffer_ != nil ? [buffer_ contents] : nullptr; }
  template <typename T>
  T* as() const { return static_cast<T*>(contents()); }
  std::size_t size_bytes() const { return size_bytes_; }
  bool is_zero_copy() const { return zero_copy_; }

 private:
  void release();

  int device_ = 0;
  id<MTLBuffer> buffer_ = nil;
  const void* wrapped_host_ = nullptr;
  std::size_t size_bytes_ = 0;
  std::size_t capacity_bytes_ = 0;
  bool zero_copy_ = false;
  bool pooled_ = false;
};

#endif  // __OBJC__
#endif  // defined(__APPLE__) && SONAR_HAVE_METAL

}  // namespace sonar
