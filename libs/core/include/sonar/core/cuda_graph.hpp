// RAII steady-state CUDA Graph capture and replay helper.
//
// Sources and status:
// - CUDA Runtime Stream Capture and Graph Execution API (`cudaStreamCreateWithFlags` with
//   `cudaStreamNonBlocking`, `cudaStreamBeginCapture` with `cudaStreamCaptureModeThreadLocal`,
//   `cudaStreamEndCapture`, `cudaGraphInstantiateWithFlags`, `cudaGraphLaunch`, CUDA 12 Runtime
//   API): `confirmed`.
// - `CudaGraphRunner<Key>` / `CudaGraphCache<Key>` (warm-up -> capture -> replay with fixed
//   pointers, re-capture when geometry or pointers change, host-only fallback) are our design
//   (`ours`). A related idea is in `NVIDIA/cuRF` v0.1.0 (Apache License 2.0), which was read at
//   README / architecture-document level only (docs/OPEN_SOURCE.md 3.15); whether any of its
//   source files was opened is not recorded. No cuRF code is copied.
//
// CUDA Graphs bake raw device buffer addresses and grid dimensions into the graph nodes.
// CudaGraphRunner<Key> pairs an instantiated cudaGraphExec_t with a caller-supplied Key
// describing every pointer, count, and option the captured kernel sequence depends on:
//   - Call 1 on a new Key runs eagerly on a dedicated non-blocking stream (warm-up, so
//     any lazy driver/module initialization completes outside stream capture);
//   - Call 2 on the same Key captures with cudaStreamCaptureModeThreadLocal, instantiates
//     the graph, launches it, and synchronizes the stream;
//   - Call 3+ on the same Key replays cudaGraphLaunch + cudaStreamSynchronize directly;
//   - Any change in Key automatically destroys the stale graph and repeats warm-up -> capture.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(SONAR_HAVE_CUDA) && SONAR_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

#if defined(__CUDACC__)
#include "sonar/core/parallel_cuda.hpp"
#endif

namespace sonar {

#if defined(SONAR_HAVE_CUDA) && SONAR_HAVE_CUDA

namespace detail {

inline void graph_cuda_check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA Graph: ") + what + ": " + cudaGetErrorString(status));
  }
}

}  // namespace detail

template <typename Key = std::vector<std::uint64_t>>
class CudaGraphRunner {
 public:
  CudaGraphRunner() = default;
  CudaGraphRunner(const CudaGraphRunner&) = delete;
  CudaGraphRunner& operator=(const CudaGraphRunner&) = delete;

  CudaGraphRunner(CudaGraphRunner&& o) noexcept
      : device_(o.device_),
        stream_(o.stream_),
        graph_(o.graph_),
        exec_(o.exec_),
        cached_key_(std::move(o.cached_key_)),
        has_key_(o.has_key_),
        warmup_calls_(o.warmup_calls_),
        captures_(o.captures_),
        graph_launches_(o.graph_launches_) {
    o.device_ = -1;
    o.stream_ = nullptr;
    o.graph_ = nullptr;
    o.exec_ = nullptr;
    o.has_key_ = false;
  }

  CudaGraphRunner& operator=(CudaGraphRunner&& o) noexcept {
    if (this != &o) {
      destroy_all();
      device_ = o.device_;
      stream_ = o.stream_;
      graph_ = o.graph_;
      exec_ = o.exec_;
      cached_key_ = std::move(o.cached_key_);
      has_key_ = o.has_key_;
      warmup_calls_ = o.warmup_calls_;
      captures_ = o.captures_;
      graph_launches_ = o.graph_launches_;
      o.device_ = -1;
      o.stream_ = nullptr;
      o.graph_ = nullptr;
      o.exec_ = nullptr;
      o.has_key_ = false;
    }
    return *this;
  }

  ~CudaGraphRunner() { destroy_all(); }

  cudaStream_t ensure_stream(int device) {
    detail::graph_cuda_check(cudaSetDevice(device), "select device");
    if (stream_ == nullptr || device_ != device) {
      destroy_all();
      device_ = device;
      detail::graph_cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create stream");
    }
    return stream_;
  }

  void invalidate() noexcept {
    if (device_ >= 0) cudaSetDevice(device_);
    if (exec_ != nullptr) {
      cudaGraphExecDestroy(exec_);
      exec_ = nullptr;
    }
    if (graph_ != nullptr) {
      cudaGraphDestroy(graph_);
      graph_ = nullptr;
    }
    has_key_ = false;
  }

  void reset() noexcept {
    destroy_all();
    warmup_calls_ = 0;
    captures_ = 0;
    graph_launches_ = 0;
  }

  /// Execute or replay `record_ops(cudaStream_t)`:
  /// 1st call for `key`: warm-up eager execution on `stream_`;
  /// 2nd call for `key`: thread-local stream capture + instantiate + graph launch;
  /// 3rd+ call for `key`: direct `cudaGraphLaunch` replay.
  template <typename Fn>
  void run(int device, const Key& key, Fn&& record_ops) {
    cudaStream_t s = ensure_stream(device);
    if (!has_key_ || !(key == cached_key_)) {
      invalidate();
      cached_key_ = key;
      has_key_ = true;
      record_ops(s);
      detail::graph_cuda_check(cudaStreamSynchronize(s), "warmup synchronize");
      ++warmup_calls_;
      return;
    }
    if (exec_ == nullptr) {
      detail::graph_cuda_check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
      try {
        record_ops(s);
      } catch (...) {
        cudaGraph_t abandoned = nullptr;
        cudaStreamEndCapture(s, &abandoned);
        if (abandoned != nullptr) cudaGraphDestroy(abandoned);
        has_key_ = false;
        throw;
      }
      detail::graph_cuda_check(cudaStreamEndCapture(s, &graph_), "end capture");
      detail::graph_cuda_check(cudaGraphInstantiateWithFlags(&exec_, graph_, 0ULL), "instantiate graph");
      ++captures_;
    }
    detail::graph_cuda_check(cudaGraphLaunch(exec_, s), "launch graph");
    detail::graph_cuda_check(cudaStreamSynchronize(s), "synchronize graph");
    ++graph_launches_;
  }

  std::uint64_t graph_launches() const noexcept { return graph_launches_; }
  std::uint64_t captures() const noexcept { return captures_; }
  std::uint64_t warmup_calls() const noexcept { return warmup_calls_; }
  bool has_graph() const noexcept { return exec_ != nullptr; }

 private:
  void destroy_all() noexcept {
    if (exec_ != nullptr || graph_ != nullptr || stream_ != nullptr) {
      if (device_ >= 0) cudaSetDevice(device_);
      if (exec_ != nullptr) {
        cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
      }
      if (graph_ != nullptr) {
        cudaGraphDestroy(graph_);
        graph_ = nullptr;
      }
      if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
      }
    }
    device_ = -1;
    has_key_ = false;
  }

  int device_ = -1;
  cudaStream_t stream_ = nullptr;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
  Key cached_key_{};
  bool has_key_ = false;
  std::uint64_t warmup_calls_ = 0;
  std::uint64_t captures_ = 0;
  std::uint64_t graph_launches_ = 0;
};

#else  // !(defined(SONAR_HAVE_CUDA) && SONAR_HAVE_CUDA)

template <typename Key = std::vector<std::uint64_t>>
class CudaGraphRunner {
 public:
  CudaGraphRunner() = default;
  void invalidate() noexcept {}
  void reset() noexcept {}

  template <typename Fn>
  void run(int, const Key&, Fn&&) {
    throw std::invalid_argument("cuda_graph requires Backend::Cuda");
  }

  std::uint64_t graph_launches() const noexcept { return 0; }
  std::uint64_t captures() const noexcept { return 0; }
  std::uint64_t warmup_calls() const noexcept { return 0; }
  bool has_graph() const noexcept { return false; }
};

#endif  // defined(SONAR_HAVE_CUDA) && SONAR_HAVE_CUDA

template <typename Key = std::vector<std::uint64_t>>
using CudaGraphCache = CudaGraphRunner<Key>;

#if defined(__CUDACC__)
/// Asynchronous stream-ordered parallel_for (no cudaDeviceSynchronize), safe inside CUDA Graph capture.
template <typename F>
void parallel_for_cuda_async(std::int64_t n, const F& f, cudaStream_t stream) {
  if (n <= 0) return;
  const int block = 256;
  const std::int64_t max_per_launch = static_cast<std::int64_t>(0x7fffffff) * block;
  if (n > max_per_launch) throw std::runtime_error("CUDA: parallel_for range too large");
  const auto grid = static_cast<unsigned>((n + block - 1) / block);
  parallel_for_kernel<F><<<grid, block, 0, stream>>>(n, f);
  cuda_check(cudaGetLastError(), "async kernel launch");
}
#endif

}  // namespace sonar
