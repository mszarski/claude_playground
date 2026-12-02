#include "sonar/sim/metal_sim.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "reverb_metal_shader_src.hpp"
#include "sonar/core/ds_float.hpp"
#include "sonar/core/metal_runtime.hpp"

namespace sonar::sim {

namespace {

struct MetalReverbShapeParams {
  std::int64_t n_low;
  std::int64_t n_coarse;
  std::int64_t total_items;
  ds_float time0;
  ds_float inv_fs_low;
  float fs_low;
  float dphi;
  std::int32_t shared_density;
  std::int32_t pad0;
};

struct MetalReverbPulseParams {
  std::int64_t n_low;
  std::int64_t n_taps;
  std::int64_t total_items;
  ds_float inv_fs_low;
  ds_float center_frequency;
  std::int32_t per_frequency;
  std::int32_t pad0;
};

struct MetalReverbProductParams {
  std::int64_t n_low;
  std::int64_t total_items;
  std::int32_t shared_pulse;
  std::int32_t pad0;
};

struct MetalReverbSteerParams {
  std::int64_t n_sectors;
  std::int64_t n_channels;
  std::int64_t n_low;
  std::int32_t block;
  std::int32_t uniform_line;
};

struct MetalReverbPadParams {
  std::int64_t n_low;
  std::int64_t n_full;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalReverbWindowParams {
  std::int64_t n;
  std::int64_t n_full;
  std::int64_t start;
  std::int64_t decimation;
  std::int64_t total_items;
  ds_float start_time;
  ds_float inv_sample_rate;
  ds_float center_frequency;
  std::int32_t carrier;
  std::int32_t real_output;
};

template <typename T>
class MetalExecBuffer {
 public:
  MetalExecBuffer() = default;
  MetalExecBuffer(int device, std::size_t n, SharedMetalBuffer&& buf)
      : device_(device), size_(n), buf_(std::move(buf)) {}

  T* data() const { return buf_.as<T>(); }
  std::size_t size() const { return size_; }
  id<MTLBuffer> handle() const { return buf_.handle(); }
  const SharedMetalBuffer& shared() const { return buf_; }
  SharedMetalBuffer& shared() { return buf_; }

 private:
  int device_ = 0;
  std::size_t size_ = 0;
  SharedMetalBuffer buf_;
};

/// Metal 3 + Accelerate vDSP executor conforming to `sonar::sim::ReverbBatched<Exec>`.
/// Because `SharedMetalBuffer` lives in unified memory, every `T*` returned by `Buffer<T>::data()`
/// maps directly to its underlying `MTLBuffer` via pointer lookup.
class MetalReverbExec {
 public:
  template <typename T>
  using Buffer = MetalExecBuffer<T>;

  static constexpr bool on_device = false;

  explicit MetalReverbExec(int device) : device_(device) {
    (void)metal_get_device(device_);
  }

  template <typename T>
  Buffer<T> alloc(std::size_t n) {
    SharedMetalBuffer sb = SharedMetalBuffer::alloc(device_, n * sizeof(T), false);
    track(sb.contents(), sb.handle());
    return Buffer<T>(device_, n, std::move(sb));
  }

  template <typename T>
  Buffer<T> upload(const T* host, std::size_t n) {
    SharedMetalBuffer sb = SharedMetalBuffer::alloc(device_, n * sizeof(T), false);
    if (n > 0 && host != nullptr) {
      std::memcpy(sb.contents(), host, n * sizeof(T));
    }
    track(sb.contents(), sb.handle());
    return Buffer<T>(device_, n, std::move(sb));
  }

  template <typename T>
  void download(const Buffer<T>& b, T* host) {
    if (b.size() > 0 && host != nullptr) {
      b.shared().download(host, b.size() * sizeof(T));
    }
  }

  template <typename T>
  void zero(Buffer<T>& b) {
    b.shared().zero();
  }

  template <typename T>
  T* staging(int slot, std::size_t n) {
    std::vector<unsigned char>& s = staging_[slot];
    if (s.size() < n * sizeof(T)) s.resize(n * sizeof(T));
    return reinterpret_cast<T*>(s.data());
  }

  void fft(float* data, std::int64_t n, std::int64_t batch, bool inverse) {
    metal_vdsp_fft_batched(data, n, batch, inverse);
  }

  void run(std::int64_t total, const ReverbShapeKernel& k) {
    if (total <= 0) return;
    const std::int64_t count = total / k.n_low;
    std::vector<float> coarse_f(static_cast<std::size_t>(k.n_coarse));
    for (std::int64_t i = 0; i < k.n_coarse; ++i) coarse_f[static_cast<std::size_t>(i)] = static_cast<float>(k.coarse[i]);
    const std::int64_t n_dens = (k.shared ? 1 : count) * k.n_coarse;
    std::vector<float> dens_f(static_cast<std::size_t>(n_dens));
    for (std::int64_t i = 0; i < n_dens; ++i) dens_f[static_cast<std::size_t>(i)] = static_cast<float>(k.density[i]);
    std::vector<ds_float> dop_ds(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i) dop_ds[static_cast<std::size_t>(i)] = ds_from_double(k.doppler[i]);

    MetalReverbShapeParams p{};
    p.n_low = k.n_low;
    p.n_coarse = k.n_coarse;
    p.total_items = total;
    p.time0 = ds_from_double(k.time0);
    p.inv_fs_low = ds_from_double(1.0 / k.fs_low);
    p.fs_low = static_cast<float>(k.fs_low);
    p.dphi = static_cast<float>(k.dphi);
    p.shared_density = k.shared ? 1 : 0;

    SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device_, &p, sizeof(p));
    SharedMetalBuffer b_coarse = SharedMetalBuffer::wrap_or_upload(device_, coarse_f.data(), coarse_f.size() * sizeof(float));
    SharedMetalBuffer b_dens = SharedMetalBuffer::wrap_or_upload(device_, dens_f.data(), dens_f.size() * sizeof(float));
    SharedMetalBuffer b_dop = SharedMetalBuffer::wrap_or_upload(device_, dop_ds.data(), dop_ds.size() * sizeof(ds_float));
    id<MTLBuffer> b_x = lookup(k.x);
    id<MTLComputePipelineState> pso = metal_get_pipeline(
        device_, "reverb_metal", metal_shaders::kReverbMetalSource, "reverb_shape_kernel");

    metal_run_command_buffer(device_, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      [enc setBuffer:b_x offset:0 atIndex:1];
      [enc setBuffer:b_coarse.handle() offset:0 atIndex:2];
      [enc setBuffer:b_dens.handle() offset:0 atIndex:3];
      [enc setBuffer:b_dop.handle() offset:0 atIndex:4];
      metal_encode_1d(enc, pso, total);
    });
  }

  void run(std::int64_t total, const ReverbPulseKernel& k) {
    if (total <= 0) return;
    const std::int64_t count = total / k.n_low;
    std::vector<ds_float> dop_ds(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i) dop_ds[static_cast<std::size_t>(i)] = ds_from_double(k.doppler[i]);

    MetalReverbPulseParams p{};
    p.n_low = k.n_low;
    p.n_taps = k.n_taps;
    p.total_items = total;
    p.inv_fs_low = ds_from_double(1.0 / k.fs_low);
    p.center_frequency = ds_from_double(k.center_frequency);
    p.per_frequency = k.per_frequency ? 1 : 0;

    SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device_, &p, sizeof(p));
    SharedMetalBuffer b_dop = SharedMetalBuffer::wrap_or_upload(device_, dop_ds.data(), dop_ds.size() * sizeof(ds_float));
    id<MTLBuffer> b_pulse = lookup(k.pulse);
    id<MTLBuffer> b_out = lookup(k.p);
    id<MTLComputePipelineState> pso = metal_get_pipeline(
        device_, "reverb_metal", metal_shaders::kReverbMetalSource, "reverb_pulse_kernel");

    metal_run_command_buffer(device_, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      [enc setBuffer:b_pulse offset:0 atIndex:1];
      [enc setBuffer:b_dop.handle() offset:0 atIndex:2];
      [enc setBuffer:b_out offset:0 atIndex:3];
      metal_encode_1d(enc, pso, total);
    });
  }

  void run(std::int64_t total, const ReverbProductKernel& k) {
    if (total <= 0) return;
    MetalReverbProductParams p{k.n_low, total, k.shared ? 1 : 0, 0};
    SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device_, &p, sizeof(p));
    id<MTLBuffer> b_x = lookup(k.x);
    id<MTLBuffer> b_spec = lookup(k.p);
    id<MTLComputePipelineState> pso = metal_get_pipeline(
        device_, "reverb_metal", metal_shaders::kReverbMetalSource, "reverb_product_kernel");

    metal_run_command_buffer(device_, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      [enc setBuffer:b_x offset:0 atIndex:1];
      [enc setBuffer:b_spec offset:0 atIndex:2];
      metal_encode_1d(enc, pso, total);
    });
  }

  void run(std::int64_t total, const ReverbSteerKernel& k) {
    if (total <= 0) return;
    MetalReverbSteerParams p{k.n_sectors, k.n_channels, k.n_low, k.block, k.uniform ? 1 : 0};
    SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device_, &p, sizeof(p));
    id<MTLBuffer> b_spectra = lookup(k.spectra);
    id<MTLBuffer> b_lead = lookup(k.lead);
    id<MTLBuffer> b_omega = lookup(k.omega);
    id<MTLBuffer> b_total = lookup(k.total);
    id<MTLComputePipelineState> pso = metal_get_pipeline(
        device_, "reverb_metal", metal_shaders::kReverbMetalSource, "reverb_steer_kernel");

    metal_run_command_buffer(device_, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      [enc setBuffer:b_spectra offset:0 atIndex:1];
      [enc setBuffer:b_lead offset:0 atIndex:2];
      [enc setBuffer:b_omega offset:0 atIndex:3];
      [enc setBuffer:b_total offset:0 atIndex:4];
      metal_encode_1d(enc, pso, total);
    });
  }

  void run(std::int64_t total, const ReverbPadKernel& k) {
    if (total <= 0) return;
    MetalReverbPadParams p{k.n_low, k.n_full, total, 0};
    SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device_, &p, sizeof(p));
    id<MTLBuffer> b_total = lookup(k.total);
    id<MTLBuffer> b_series = lookup(k.series);
    id<MTLComputePipelineState> pso = metal_get_pipeline(
        device_, "reverb_metal", metal_shaders::kReverbMetalSource, "reverb_pad_kernel");

    metal_run_command_buffer(device_, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      [enc setBuffer:b_total offset:0 atIndex:1];
      [enc setBuffer:b_series offset:0 atIndex:2];
      metal_encode_1d(enc, pso, total);
    });
  }

  void run(std::int64_t total, const ReverbWindowKernel& k) {
    if (total <= 0) return;
    MetalReverbWindowParams p{};
    p.n = k.n;
    p.n_full = k.n_full;
    p.start = k.start;
    p.decimation = k.decimation;
    p.total_items = total;
    p.start_time = ds_from_double(k.start_time);
    p.inv_sample_rate = ds_from_double(1.0 / k.sample_rate);
    p.center_frequency = ds_from_double(k.center_frequency);
    p.carrier = k.carrier ? 1 : 0;
    p.real_output = k.real_output ? 1 : 0;

    SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device_, &p, sizeof(p));
    id<MTLBuffer> b_series = lookup(k.series);
    id<MTLBuffer> b_out = lookup(k.out);
    id<MTLComputePipelineState> pso = metal_get_pipeline(
        device_, "reverb_metal", metal_shaders::kReverbMetalSource, "reverb_window_kernel");

    metal_run_command_buffer(device_, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      [enc setBuffer:b_series offset:0 atIndex:1];
      [enc setBuffer:b_out offset:0 atIndex:2];
      metal_encode_1d(enc, pso, total);
    });
  }

  void track(const void* ptr, id<MTLBuffer> buf) {
    for (auto& kv : handles_) {
      if (kv.first == ptr) {
        kv.second = buf;
        return;
      }
    }
    handles_.emplace_back(ptr, buf);
  }

 private:
  id<MTLBuffer> lookup(const void* ptr) const {
    for (const auto& kv : handles_) {
      if (kv.first == ptr) return kv.second;
    }
    // Check resident total buffer if kept across reverb_accumulate calls.
    const auto& res = reverb_resident<MetalReverbExec>();
    if (res.total.data() == ptr) return res.total.handle();
    throw std::runtime_error("MetalReverbExec: unknown unified-memory buffer pointer");
  }

  int device_ = 0;
  std::vector<std::pair<const void*, id<MTLBuffer>>> handles_;
  std::vector<unsigned char> staging_[4];
};

}  // namespace

void reverb_accumulate_metal(const ReverbBatchSetup& setup, std::int64_t n_components,
                             ReverbShapeFn shape, void* context, float* total,
                             ReverbProfile& profile, int device) {
  MetalReverbExec ex(device);
  reverb_accumulate_batched(ex, setup, n_components, shape, context, total, profile);
}

void reverb_finish_metal(const float* total, std::int64_t n_channels, std::int64_t n_low,
                         std::int64_t n, std::int64_t decimation, std::int64_t start,
                         double sample_rate, double start_time, double center_frequency,
                         bool carrier, bool real_output, float* out, int device) {
  MetalReverbExec ex(device);
  reverb_finish_batched(ex, total, n_channels, n_low, n, decimation, start, sample_rate,
                        start_time, center_frequency, carrier, real_output, out);
}

}  // namespace sonar::sim

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
