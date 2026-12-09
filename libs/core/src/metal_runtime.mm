#include "sonar/core/metal_runtime.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

namespace sonar {

namespace {

std::size_t align_up_bytes(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1U) & ~(alignment - 1U);
}

std::size_t system_page_alignment() {
  const long ps = ::getpagesize();
  const std::size_t page = ps > 0 ? static_cast<std::size_t>(ps) : std::size_t{4096};
  return std::max<std::size_t>(page, std::size_t{4096});
}

struct PooledMetalEntry {
  int device = 0;
  std::size_t capacity = 0;
  id<MTLBuffer> buffer = nil;
  std::uint64_t stamp = 0;
};

constexpr std::size_t kMaxPooledBuffers = 48;

struct MetalRegistry {
  std::mutex mutex;
  bool initialized = false;
  std::vector<id<MTLDevice>> devices;
  std::vector<id<MTLCommandQueue>> queues;
  std::map<std::pair<int, std::string>, id<MTLLibrary>> libraries;
  std::map<std::tuple<int, std::string, std::string>, id<MTLComputePipelineState>> pipelines;

  std::mutex pool_mutex;
  std::vector<PooledMetalEntry> pool;
  std::uint64_t pool_clock = 0;

  void ensure_devices_locked() {
    if (initialized) return;
    initialized = true;
    @autoreleasepool {
      NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
      if (all != nil && [all count] > 0) {
        for (id<MTLDevice> dev in all) {
          devices.push_back(dev);
        }
      } else {
        id<MTLDevice> def = MTLCreateSystemDefaultDevice();
        if (def != nil) {
          devices.push_back(def);
        }
      }
      queues.resize(devices.size(), nil);
    }
  }
};

MetalRegistry& registry() {
  static MetalRegistry reg;
  return reg;
}

// ---------------------------------------------------------------------------
// Accelerate vDSP FFT plan cache (power-of-two + Bluestein chirp-z)
// ---------------------------------------------------------------------------

bool is_power_of_two(std::int64_t n, vDSP_Length& log2n_out) {
  if (n < 1 || (n & (n - 1)) != 0) return false;
  vDSP_Length k = 0;
  std::uint64_t u = static_cast<std::uint64_t>(n);
  while ((u >> k) > 1U) ++k;
  log2n_out = k;
  return true;
}

struct BluesteinPlan {
  std::int64_t n = 0;
  bool inverse = false;
  std::int64_t m_fft = 0;
  vDSP_Length log2m = 0;
  std::vector<float> c_re;
  std::vector<float> c_im;
  std::vector<float> b_spec_re;
  std::vector<float> b_spec_im;
};

constexpr std::size_t kMaxBluesteinPlans = 24;

struct VdspFftCache {
  std::mutex mutex;
  FFTSetup setup = nullptr;
  vDSP_Length setup_log2n = 0;
  std::list<std::shared_ptr<const BluesteinPlan>> bluestein_lru;

  ~VdspFftCache() {
    if (setup != nullptr) {
      vDSP_destroy_fftsetup(setup);
      setup = nullptr;
    }
  }

  FFTSetup ensure_setup_locked(vDSP_Length need_log2n) {
    const vDSP_Length target = std::max<vDSP_Length>(need_log2n, 4);
    if (setup != nullptr && setup_log2n >= target) {
      return setup;
    }
    FFTSetup next = vDSP_create_fftsetup(target, kFFTRadix2);
    if (next == nullptr) {
      throw std::runtime_error("Accelerate vDSP: vDSP_create_fftsetup failed");
    }
    // Note: keep older setup alive only until replaced if no concurrent callers, or grow monotonically
    // to 24 bits on first call so `setup` never needs reallocation during active dispatches.
    if (setup != nullptr) {
      vDSP_destroy_fftsetup(setup);
    }
    setup = next;
    setup_log2n = target;
    return setup;
  }

  FFTSetup get_setup(vDSP_Length need_log2n) {
    const std::lock_guard<std::mutex> lock(mutex);
    // Pre-size to at least 2^22 (4M points) on first call so concurrent readers share one immutable table.
    return ensure_setup_locked(std::max<vDSP_Length>(need_log2n, 22));
  }

  std::shared_ptr<const BluesteinPlan> get_bluestein(std::int64_t n, bool inverse) {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      for (auto it = bluestein_lru.begin(); it != bluestein_lru.end(); ++it) {
        if ((*it)->n == n && (*it)->inverse == inverse) {
          auto found = *it;
          bluestein_lru.splice(bluestein_lru.begin(), bluestein_lru, it);
          return found;
        }
      }
    }

    std::int64_t m_fft = 1;
    vDSP_Length log2m = 0;
    while (m_fft < 2 * n - 1) {
      m_fft <<= 1;
      ++log2m;
    }
    FFTSetup fft_setup = get_setup(log2m);

    auto plan = std::make_shared<BluesteinPlan>();
    plan->n = n;
    plan->inverse = inverse;
    plan->m_fft = m_fft;
    plan->log2m = log2m;
    plan->c_re.resize(static_cast<std::size_t>(n));
    plan->c_im.resize(static_cast<std::size_t>(n));
    plan->b_spec_re.assign(static_cast<std::size_t>(m_fft), 0.0f);
    plan->b_spec_im.assign(static_cast<std::size_t>(m_fft), 0.0f);

    const double pi = 3.14159265358979323846;
    const double sign = inverse ? 1.0 : -1.0;
    const std::int64_t mod_2n = 2 * n;
    for (std::int64_t k = 0; k < n; ++k) {
      const std::int64_t rem = (k * k) % mod_2n;
      const double angle = sign * pi * static_cast<double>(rem) / static_cast<double>(n);
      const float cr = static_cast<float>(std::cos(angle));
      const float ci = static_cast<float>(std::sin(angle));
      plan->c_re[static_cast<std::size_t>(k)] = cr;
      plan->c_im[static_cast<std::size_t>(k)] = ci;
      if (k == 0) {
        plan->b_spec_re[0] = cr;
        plan->b_spec_im[0] = -ci;
      } else {
        plan->b_spec_re[static_cast<std::size_t>(k)] = cr;
        plan->b_spec_im[static_cast<std::size_t>(k)] = -ci;
        plan->b_spec_re[static_cast<std::size_t>(m_fft - k)] = cr;
        plan->b_spec_im[static_cast<std::size_t>(m_fft - k)] = -ci;
      }
    }

    DSPSplitComplex b_split{plan->b_spec_re.data(), plan->b_spec_im.data()};
    vDSP_fft_zip(fft_setup, &b_split, 1, log2m, kFFTDirection_Forward);
    const float inv_m = 1.0f / static_cast<float>(m_fft);
    vDSP_vsmul(plan->b_spec_re.data(), 1, &inv_m, plan->b_spec_re.data(), 1, static_cast<vDSP_Length>(m_fft));
    vDSP_vsmul(plan->b_spec_im.data(), 1, &inv_m, plan->b_spec_im.data(), 1, static_cast<vDSP_Length>(m_fft));

    {
      const std::lock_guard<std::mutex> lock(mutex);
      bluestein_lru.push_front(plan);
      while (bluestein_lru.size() > kMaxBluesteinPlans) {
        bluestein_lru.pop_back();
      }
    }
    return plan;
  }

  void clear() {
    const std::lock_guard<std::mutex> lock(mutex);
    bluestein_lru.clear();
    if (setup != nullptr) {
      vDSP_destroy_fftsetup(setup);
      setup = nullptr;
      setup_log2n = 0;
    }
  }
};

VdspFftCache& fft_cache() {
  static VdspFftCache cache;
  return cache;
}

}  // namespace

bool metal_runtime_available() {
  MetalRegistry& reg = registry();
  const std::lock_guard<std::mutex> lock(reg.mutex);
  reg.ensure_devices_locked();
  return !reg.devices.empty();
}

int metal_runtime_device_count() {
  MetalRegistry& reg = registry();
  const std::lock_guard<std::mutex> lock(reg.mutex);
  reg.ensure_devices_locked();
  return static_cast<int>(reg.devices.size());
}

const char* metal_runtime_device_name(int device) {
  static thread_local std::string name_buf;
  MetalRegistry& reg = registry();
  const std::lock_guard<std::mutex> lock(reg.mutex);
  reg.ensure_devices_locked();
  if (device < 0 || static_cast<std::size_t>(device) >= reg.devices.size()) {
    name_buf.clear();
    return name_buf.c_str();
  }
  @autoreleasepool {
    NSString* ns = [reg.devices[static_cast<std::size_t>(device)] name];
    name_buf = ns != nil ? [ns UTF8String] : "";
  }
  return name_buf.c_str();
}

std::int64_t metal_runtime_recommended_working_set_bytes(int device) {
  id<MTLDevice> dev = metal_get_device(device);
  const uint64_t ws = [dev recommendedMaxWorkingSetSize];
  const std::int64_t floor_bytes = std::int64_t{512} << 20;
  if (ws == 0) return floor_bytes;
  return static_cast<std::int64_t>(ws > static_cast<uint64_t>(floor_bytes) ? ws : static_cast<uint64_t>(floor_bytes));
}

void metal_runtime_clear_caches() {
  {
    MetalRegistry& reg = registry();
    const std::lock_guard<std::mutex> lock(reg.pool_mutex);
    reg.pool.clear();
  }
  fft_cache().clear();
}

id<MTLDevice> metal_get_device(int device) {
  MetalRegistry& reg = registry();
  const std::lock_guard<std::mutex> lock(reg.mutex);
  reg.ensure_devices_locked();
  if (reg.devices.empty()) {
    throw std::runtime_error("Metal: no usable Apple Metal GPU device is available");
  }
  if (device < 0 || static_cast<std::size_t>(device) >= reg.devices.size()) {
    throw std::runtime_error("Metal: invalid device index " + std::to_string(device) +
                             " (device count: " + std::to_string(reg.devices.size()) + ")");
  }
  return reg.devices[static_cast<std::size_t>(device)];
}

id<MTLCommandQueue> metal_get_queue(int device) {
  MetalRegistry& reg = registry();
  const std::lock_guard<std::mutex> lock(reg.mutex);
  reg.ensure_devices_locked();
  if (device < 0 || static_cast<std::size_t>(device) >= reg.devices.size()) {
    throw std::runtime_error("Metal: invalid device index " + std::to_string(device));
  }
  const auto idx = static_cast<std::size_t>(device);
  if (reg.queues[idx] == nil) {
    reg.queues[idx] = [reg.devices[idx] newCommandQueue];
    if (reg.queues[idx] == nil) {
      throw std::runtime_error("Metal: failed to create MTLCommandQueue");
    }
  }
  return reg.queues[idx];
}

id<MTLComputePipelineState> metal_get_pipeline(int device, const char* library_key,
                                               const char* msl_source, const char* kernel_name) {
  MetalRegistry& reg = registry();
  const std::lock_guard<std::mutex> lock(reg.mutex);
  reg.ensure_devices_locked();
  if (device < 0 || static_cast<std::size_t>(device) >= reg.devices.size()) {
    throw std::runtime_error("Metal: invalid device index " + std::to_string(device));
  }
  const std::string lib_str(library_key);
  const std::string fn_str(kernel_name);
  const auto pipe_key = std::make_tuple(device, lib_str, fn_str);
  auto pipe_it = reg.pipelines.find(pipe_key);
  if (pipe_it != reg.pipelines.end()) {
    return pipe_it->second;
  }

  @autoreleasepool {
    id<MTLDevice> dev = reg.devices[static_cast<std::size_t>(device)];
    const auto lib_map_key = std::make_pair(device, lib_str);
    id<MTLLibrary> lib = nil;
    auto lib_it = reg.libraries.find(lib_map_key);
    if (lib_it != reg.libraries.end()) {
      lib = lib_it->second;
    } else {
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      opts.languageVersion = MTLLanguageVersion3_0;
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
      if (@available(macOS 15.0, *)) {
        // sonar-jc0k: mathMode alone leaves the FP32 functions (sin, cos, exp, log) on their fast variants (default
        // fast: MSL Specification 4.1 section 1.6.3, `-fmetal-math-fp32-functions`; fast cos/sin: absolute error
        // <= 2^-13 on [-pi, pi], Table 8.2). The host emulation tests assume the precise variants (<= 4 ulp, Table 8.1),
        // which fastMathEnabled = NO also selected. Apple API: MTLCompileOptions.mathFloatingPointFunctions (macOS 15).
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
      }
#else
      opts.fastMathEnabled = NO;
#endif
      NSError* err = nil;
      NSString* src = [NSString stringWithUTF8String:msl_source];
      lib = [dev newLibraryWithSource:src options:opts error:&err];
      if (lib == nil) {
        const char* detail = err != nil ? [[err localizedDescription] UTF8String] : "unknown compile error";
        throw std::runtime_error("Metal shader compilation failed (" + lib_str + "): " +
                                 (detail != nullptr ? detail : "unknown"));
      }
      reg.libraries[lib_map_key] = lib;
    }

    NSString* fn_ns = [NSString stringWithUTF8String:kernel_name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_ns];
    if (fn == nil) {
      throw std::runtime_error("Metal kernel entry point not found: " + fn_str + " in " + lib_str);
    }
    NSError* p_err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&p_err];
    if (pso == nil) {
      const char* detail = p_err != nil ? [[p_err localizedDescription] UTF8String] : "unknown pipeline error";
      throw std::runtime_error("Metal pipeline creation failed (" + fn_str + "): " +
                               (detail != nullptr ? detail : "unknown"));
    }
    reg.pipelines[pipe_key] = pso;
    return pso;
  }
}

void metal_encode_1d(id<MTLComputeCommandEncoder> encoder,
                     id<MTLComputePipelineState> pipeline,
                     std::int64_t total_threads) {
  if (total_threads <= 0) return;
  [encoder setComputePipelineState:pipeline];
  const NSUInteger max_tg = [pipeline maxTotalThreadsPerThreadgroup];
  const NSUInteger tg = std::min<NSUInteger>(256U, max_tg > 0U ? max_tg : 64U);
  const MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(total_threads), 1U, 1U);
  const MTLSize group = MTLSizeMake(tg, 1U, 1U);
  [encoder dispatchThreads:grid threadsPerThreadgroup:group];
}

// ---------------------------------------------------------------------------
// SharedMetalBuffer
// ---------------------------------------------------------------------------

SharedMetalBuffer::SharedMetalBuffer(SharedMetalBuffer&& other) noexcept
    : device_(other.device_),
      buffer_(other.buffer_),
      wrapped_host_(other.wrapped_host_),
      size_bytes_(other.size_bytes_),
      capacity_bytes_(other.capacity_bytes_),
      zero_copy_(other.zero_copy_),
      pooled_(other.pooled_) {
  other.buffer_ = nil;
  other.wrapped_host_ = nullptr;
  other.size_bytes_ = 0;
  other.capacity_bytes_ = 0;
  other.zero_copy_ = false;
  other.pooled_ = false;
}

SharedMetalBuffer& SharedMetalBuffer::operator=(SharedMetalBuffer&& other) noexcept {
  if (this != &other) {
    release();
    device_ = other.device_;
    buffer_ = other.buffer_;
    wrapped_host_ = other.wrapped_host_;
    size_bytes_ = other.size_bytes_;
    capacity_bytes_ = other.capacity_bytes_;
    zero_copy_ = other.zero_copy_;
    pooled_ = other.pooled_;
    other.buffer_ = nil;
    other.wrapped_host_ = nullptr;
    other.size_bytes_ = 0;
    other.capacity_bytes_ = 0;
    other.zero_copy_ = false;
    other.pooled_ = false;
  }
  return *this;
}

SharedMetalBuffer::~SharedMetalBuffer() { release(); }

void SharedMetalBuffer::release() {
  if (buffer_ != nil && pooled_) {
    MetalRegistry& reg = registry();
    const std::lock_guard<std::mutex> lock(reg.pool_mutex);
    if (reg.pool.size() >= kMaxPooledBuffers) {
      std::size_t oldest = 0;
      for (std::size_t i = 1; i < reg.pool.size(); ++i) {
        if (reg.pool[i].stamp < reg.pool[oldest].stamp) oldest = i;
      }
      reg.pool.erase(reg.pool.begin() + static_cast<std::ptrdiff_t>(oldest));
    }
    reg.pool.push_back(PooledMetalEntry{device_, capacity_bytes_, buffer_, ++reg.pool_clock});
  }
  buffer_ = nil;
  wrapped_host_ = nullptr;
  size_bytes_ = 0;
  capacity_bytes_ = 0;
  zero_copy_ = false;
  pooled_ = false;
}

SharedMetalBuffer SharedMetalBuffer::alloc(int device, std::size_t bytes, bool zero_fill) {
  id<MTLDevice> dev = metal_get_device(device);
  const std::size_t need = align_up_bytes(std::max<std::size_t>(bytes, 16U), 4096U);
  SharedMetalBuffer out;
  out.device_ = device;
  out.size_bytes_ = bytes;
  {
    MetalRegistry& reg = registry();
    const std::lock_guard<std::mutex> lock(reg.pool_mutex);
    std::size_t best_idx = reg.pool.size();
    for (std::size_t i = 0; i < reg.pool.size(); ++i) {
      if (reg.pool[i].device == device && reg.pool[i].capacity >= need &&
          reg.pool[i].capacity <= need * 2U) {
        if (best_idx == reg.pool.size() || reg.pool[i].capacity < reg.pool[best_idx].capacity) {
          best_idx = i;
        }
      }
    }
    if (best_idx < reg.pool.size()) {
      out.buffer_ = reg.pool[best_idx].buffer;
      out.capacity_bytes_ = reg.pool[best_idx].capacity;
      out.pooled_ = true;
      reg.pool.erase(reg.pool.begin() + static_cast<std::ptrdiff_t>(best_idx));
    }
  }
  if (out.buffer_ == nil) {
    @autoreleasepool {
      out.buffer_ = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
      if (out.buffer_ == nil) {
        throw std::runtime_error("Metal: failed to allocate shared buffer of " + std::to_string(need) + " bytes");
      }
      out.capacity_bytes_ = need;
      out.pooled_ = true;
    }
  }
  if (zero_fill && bytes > 0) {
    std::memset([out.buffer_ contents], 0, bytes);
  }
  return out;
}

SharedMetalBuffer SharedMetalBuffer::wrap_or_upload(int device, const void* host_ptr,
                                                    std::size_t bytes, bool writable) {
  (void)writable;
  if (bytes == 0 || host_ptr == nullptr) {
    return alloc(device, 16U, true);
  }
  id<MTLDevice> dev = metal_get_device(device);
  const std::size_t page = system_page_alignment();
  const auto addr = reinterpret_cast<std::uintptr_t>(host_ptr);
  if ([dev hasUnifiedMemory] && (addr % page == 0U) && (bytes % page == 0U)) {
    @autoreleasepool {
      id<MTLBuffer> wrapped = [dev newBufferWithBytesNoCopy:const_cast<void*>(host_ptr)
                                                     length:bytes
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
      if (wrapped != nil) {
        SharedMetalBuffer out;
        out.device_ = device;
        out.buffer_ = wrapped;
        out.wrapped_host_ = host_ptr;
        out.size_bytes_ = bytes;
        out.capacity_bytes_ = bytes;
        out.zero_copy_ = true;
        out.pooled_ = false;
        return out;
      }
    }
  }
  SharedMetalBuffer out = alloc(device, bytes, false);
  std::memcpy([out.buffer_ contents], host_ptr, bytes);
  return out;
}

void SharedMetalBuffer::download(void* dst_host, std::size_t bytes) const {
  if (dst_host == nullptr || bytes == 0 || buffer_ == nil) return;
  if (zero_copy_ && dst_host == wrapped_host_) return;
  std::memcpy(dst_host, [buffer_ contents], std::min(bytes, size_bytes_));
}

void SharedMetalBuffer::zero() {
  if (buffer_ != nil && size_bytes_ > 0) {
    std::memset([buffer_ contents], 0, size_bytes_);
  }
}

// ---------------------------------------------------------------------------
// Accelerate vDSP batched FFT implementation
// ---------------------------------------------------------------------------

void metal_vdsp_fft_batched(float* interleaved_data, std::int64_t n, std::int64_t batch, bool inverse) {
  if (interleaved_data == nullptr || n <= 1 || batch <= 0) return;

  vDSP_Length log2n = 0;
  if (is_power_of_two(n, log2n)) {
    FFTSetup setup = fft_cache().get_setup(log2n);
    const FFTDirection dir = inverse ? kFFTDirection_Inverse : kFFTDirection_Forward;
    const auto len = static_cast<vDSP_Length>(n);
    auto worker = ^(size_t r) {
      thread_local std::vector<float> split_buf;
      const auto need = static_cast<std::size_t>(2 * n);
      if (split_buf.size() < need) split_buf.resize(need);
      DSPSplitComplex split{split_buf.data(), split_buf.data() + n};
      float* row = interleaved_data + static_cast<std::int64_t>(r) * 2 * n;
      vDSP_ctoz(reinterpret_cast<const DSPComplex*>(row), 2, &split, 1, len);
      vDSP_fft_zip(setup, &split, 1, log2n, dir);
      vDSP_ztoc(&split, 1, reinterpret_cast<DSPComplex*>(row), 2, len);
    };
    if (batch == 1) {
      worker(0);
    } else {
      dispatch_apply(static_cast<size_t>(batch),
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), worker);
    }
    return;
  }

  // General non-power-of-two length via cached Bluestein chirp-z on vDSP_fft_zip.
  const std::shared_ptr<const BluesteinPlan> plan = fft_cache().get_bluestein(n, inverse);
  FFTSetup setup = fft_cache().get_setup(plan->log2m);
  const std::int64_t m_fft = plan->m_fft;
  const vDSP_Length log2m = plan->log2m;
  const auto len_m = static_cast<vDSP_Length>(m_fft);
  const float* c_re = plan->c_re.data();
  const float* c_im = plan->c_im.data();
  DSPSplitComplex b_split{const_cast<float*>(plan->b_spec_re.data()),
                          const_cast<float*>(plan->b_spec_im.data())};

  auto worker = ^(size_t r) {
    thread_local std::vector<float> work_buf;
    const auto need = static_cast<std::size_t>(2 * m_fft);
    if (work_buf.size() < need) work_buf.resize(need);
    float* ar = work_buf.data();
    float* ai = work_buf.data() + m_fft;
    float* row = interleaved_data + static_cast<std::int64_t>(r) * 2 * n;
    for (std::int64_t k = 0; k < n; ++k) {
      const float xr = row[2 * k];
      const float xi = row[2 * k + 1];
      const float cr = c_re[k];
      const float ci = c_im[k];
      ar[k] = xr * cr - xi * ci;
      ai[k] = xr * ci + xi * cr;
    }
    std::memset(ar + n, 0, static_cast<std::size_t>(m_fft - n) * sizeof(float));
    std::memset(ai + n, 0, static_cast<std::size_t>(m_fft - n) * sizeof(float));

    DSPSplitComplex a_split{ar, ai};
    vDSP_fft_zip(setup, &a_split, 1, log2m, kFFTDirection_Forward);
    DSPSplitComplex bs = b_split;
    vDSP_zvmul(&a_split, 1, &bs, 1, &a_split, 1, len_m, 1);
    vDSP_fft_zip(setup, &a_split, 1, log2m, kFFTDirection_Inverse);

    for (std::int64_t k = 0; k < n; ++k) {
      const float yr = ar[k];
      const float yi = ai[k];
      const float cr = c_re[k];
      const float ci = c_im[k];
      row[2 * k] = yr * cr - yi * ci;
      row[2 * k + 1] = yr * ci + yi * cr;
    }
  };

  if (batch == 1) {
    worker(0);
  } else {
    dispatch_apply(static_cast<size_t>(batch),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), worker);
  }
}

void metal_vdsp_rfft_batched(const float* real_in, float* complex_out, std::int64_t n, std::int64_t batch) {
  if (real_in == nullptr || complex_out == nullptr || n <= 0 || batch <= 0) return;
  const std::int64_t n_bins = n / 2 + 1;
  vDSP_Length log2n = 0;
  if (n >= 4 && is_power_of_two(n, log2n)) {
    FFTSetup setup = fft_cache().get_setup(log2n);
    const auto half_len = static_cast<vDSP_Length>(n / 2);
    auto worker = ^(size_t r) {
      thread_local std::vector<float> split_buf;
      const auto need = static_cast<std::size_t>(n);
      if (split_buf.size() < need) split_buf.resize(need);
      DSPSplitComplex split{split_buf.data(), split_buf.data() + n / 2};
      const float* src = real_in + static_cast<std::int64_t>(r) * n;
      float* dst = complex_out + static_cast<std::int64_t>(r) * 2 * n_bins;
      vDSP_ctoz(reinterpret_cast<const DSPComplex*>(src), 2, &split, 1, half_len);
      vDSP_fft_zrip(setup, &split, 1, log2n, kFFTDirection_Forward);
      const float half_scale = 0.5f;
      vDSP_vsmul(split.realp, 1, &half_scale, split.realp, 1, half_len);
      vDSP_vsmul(split.imagp, 1, &half_scale, split.imagp, 1, half_len);
      dst[0] = split.realp[0];
      dst[1] = 0.0f;
      for (std::int64_t k = 1; k < n / 2; ++k) {
        dst[2 * k] = split.realp[k];
        dst[2 * k + 1] = split.imagp[k];
      }
      dst[2 * (n / 2)] = split.imagp[0];
      dst[2 * (n / 2) + 1] = 0.0f;
    };
    if (batch == 1) {
      worker(0);
    } else {
      dispatch_apply(static_cast<size_t>(batch),
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), worker);
    }
    return;
  }

  // Fallback for general real transform lengths.
  std::vector<float> temp(static_cast<std::size_t>(2 * batch * n), 0.0f);
  for (std::int64_t r = 0; r < batch; ++r) {
    for (std::int64_t k = 0; k < n; ++k) {
      temp[static_cast<std::size_t>(2 * (r * n + k))] = real_in[r * n + k];
    }
  }
  metal_vdsp_fft_batched(temp.data(), n, batch, false);
  for (std::int64_t r = 0; r < batch; ++r) {
    std::memcpy(complex_out + r * 2 * n_bins, temp.data() + r * 2 * n,
                static_cast<std::size_t>(2 * n_bins) * sizeof(float));
  }
}

}  // namespace sonar

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
