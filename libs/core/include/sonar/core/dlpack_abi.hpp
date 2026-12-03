// Minimal standard DLPack v1.0 C ABI definitions and zero-copy borrowed tensor views.
//
// Sources and status:
// - DMLC DLPack v1.0 C ABI specification (`DLPackVersion`, `DLDeviceType`, `DLDevice`,
//   `DLDataTypeCode`, `DLDataType`, `DLTensor`, `DLManagedTensor`, `DLManagedTensorVersioned`,
//   https://github.com/dmlc/dlpack, Apache License 2.0): `confirmed`. Guarded by
//   `DLPACK_DLPACK_H_` so translation units that also include `<dlpack/dlpack.h>` see one
//   definition.
// - `sonar::DeviceTensorView` and `samples_dlpack_view` (borrowed, zero-allocation `DLTensor`
//   views over device/host buffers, kept alive by a `std::shared_ptr<void>` deleter) are our
//   design (`ours`). A related idea is in `NVIDIA/cuRF` v0.1.0 (Apache License 2.0), which was
//   read at README / architecture-document level only (docs/OPEN_SOURCE.md 3.15); whether any
//   of its source files was opened is not recorded. No cuRF code is copied.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sonar/core/record.hpp"

#ifndef DLPACK_DLPACK_H_
#define DLPACK_DLPACK_H_

#define DLPACK_MAJOR_VERSION 1
#define DLPACK_MINOR_VERSION 0

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  uint32_t major;
  uint32_t minor;
} DLPackVersion;

typedef enum {
  kDLCPU = 1,
  kDLCUDA = 2,
  kDLCUDAHost = 3,
  kDLOpenCL = 4,
  kDLVulkan = 7,
  kDLMetal = 8,
  kDLVPI = 9,
  kDLROCM = 10,
  kDLROCMHost = 11,
  kDLExtDev = 12,
  kDLCUDAManaged = 13,
  kDLOneAPI = 14,
  kDLWebGPU = 15,
  kDLHexagon = 16,
  kDLMAIA = 17,
} DLDeviceType;

typedef struct {
  DLDeviceType device_type;
  int32_t device_id;
} DLDevice;

typedef enum {
  kDLInt = 0U,
  kDLUInt = 1U,
  kDLFloat = 2U,
  kDLOpaqueHandle = 3U,
  kDLBfloat = 4U,
  kDLComplex = 5U,
  kDLBool = 6U,
} DLDataTypeCode;

typedef struct {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
} DLDataType;

typedef struct {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
  DLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

#define DLPACK_FLAG_BITMASK_READ_ONLY (1ULL << 0UL)
#define DLPACK_FLAG_BITMASK_IS_COPIED (1ULL << 1UL)

struct DLManagedTensorVersioned {
  DLPackVersion version;
  void* manager_ctx;
  void (*deleter)(struct DLManagedTensorVersioned* self);
  uint64_t flags;
  DLTensor dl_tensor;
};

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // DLPACK_DLPACK_H_

namespace sonar {

using SampleBuffer = Samples;

inline constexpr const char* kDlpackCapsuleName = "dltensor";
inline constexpr const char* kDlpackUsedCapsuleName = "used_dltensor";

inline std::vector<std::int64_t> contiguous_strides(const std::vector<std::int64_t>& shape) {
  std::vector<std::int64_t> strides(shape.size(), 1);
  if (shape.empty()) return strides;
  std::int64_t running = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    strides[i] = running;
    const std::int64_t dim = shape[i] > 0 ? shape[i] : 1;
    running *= dim;
  }
  return strides;
}

inline std::string dlpack_dtype_name(DLDataType dt) {
  if (dt.lanes != 1) return "unknown";
  if (dt.code == static_cast<std::uint8_t>(kDLFloat)) {
    if (dt.bits == 16) return "float16";
    if (dt.bits == 32) return "float32";
    if (dt.bits == 64) return "float64";
  } else if (dt.code == static_cast<std::uint8_t>(kDLComplex)) {
    if (dt.bits == 64) return "complex64";
    if (dt.bits == 128) return "complex128";
  } else if (dt.code == static_cast<std::uint8_t>(kDLInt)) {
    if (dt.bits == 8) return "int8";
    if (dt.bits == 16) return "int16";
    if (dt.bits == 32) return "int32";
    if (dt.bits == 64) return "int64";
  } else if (dt.code == static_cast<std::uint8_t>(kDLUInt)) {
    if (dt.bits == 8) return "uint8";
    if (dt.bits == 16) return "uint16";
    if (dt.bits == 32) return "uint32";
    if (dt.bits == 64) return "uint64";
  } else if (dt.code == static_cast<std::uint8_t>(kDLBool) && dt.bits == 8) {
    return "bool";
  }
  return "unknown";
}

namespace detail {

struct DlpackContext {
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  std::shared_ptr<void> keepalive;
  std::shared_ptr<void> extra_keepalive;
  DLManagedTensor managed{};
};

inline void dlpack_deleter(DLManagedTensor* self) {
  if (self == nullptr) return;
  delete static_cast<DlpackContext*>(self->manager_ctx);
}

}  // namespace detail

/// Lightweight zero-copy borrowed tensor view on Host, CUDA, or Metal memory.
struct DeviceTensorView {
  void* ptr = nullptr;
  DLDevice device{kDLCPU, 0};
  DLDataType dtype{static_cast<std::uint8_t>(kDLFloat), 32, 1};
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  std::shared_ptr<void> keepalive;

  DeviceTensorView() = default;
  DeviceTensorView(void* p, DLDevice dev, DLDataType dt, std::vector<std::int64_t> sh,
                   std::vector<std::int64_t> st = {}, std::shared_ptr<void> owner = {})
      : ptr(p),
        device(dev),
        dtype(dt),
        shape(std::move(sh)),
        strides(st.empty() ? contiguous_strides(shape) : std::move(st)),
        keepalive(std::move(owner)) {
    if (strides.size() != shape.size()) {
      throw std::invalid_argument("DeviceTensorView: strides rank must match shape rank");
    }
  }

  std::uintptr_t data_ptr() const { return reinterpret_cast<std::uintptr_t>(ptr); }
  int device_type() const { return static_cast<int>(device.device_type); }
  int device_id() const { return static_cast<int>(device.device_id); }
  std::pair<int, int> dlpack_device() const { return {device_type(), device_id()}; }
  std::string dtype_str() const { return dlpack_dtype_name(dtype); }

  std::size_t nbytes() const {
    std::size_t elem_count = shape.empty() ? 0 : 1;
    for (std::int64_t d : shape) {
      if (d <= 0) return 0;
      elem_count *= static_cast<std::size_t>(d);
    }
    return elem_count * (static_cast<std::size_t>(dtype.bits) * static_cast<std::size_t>(dtype.lanes) / 8U);
  }

  DLManagedTensor* to_dlpack(std::shared_ptr<void> extra_keepalive = {}) const {
    auto* ctx = new detail::DlpackContext{};
    ctx->shape = shape;
    ctx->strides = strides.empty() ? contiguous_strides(shape) : strides;
    ctx->keepalive = keepalive;
    ctx->extra_keepalive = std::move(extra_keepalive);
    DLTensor& t = ctx->managed.dl_tensor;
    t.data = ptr;
    t.device = device;
    t.ndim = static_cast<std::int32_t>(ctx->shape.size());
    t.dtype = dtype;
    t.shape = ctx->shape.empty() ? nullptr : ctx->shape.data();
    t.strides = ctx->strides.empty() ? nullptr : ctx->strides.data();
    t.byte_offset = 0;
    ctx->managed.manager_ctx = ctx;
    ctx->managed.deleter = &detail::dlpack_deleter;
    return &ctx->managed;
  }
};

/// Zero-copy 2-D [n_channels, n_samples] DLPack view of an in-memory Samples block.
inline DeviceTensorView samples_dlpack_view(Samples& s, std::shared_ptr<void> keepalive = {}) {
  if (s.n_channels < 0 || s.n_samples < 0 || s.data.size() != s.expected_size()) {
    throw std::invalid_argument("Samples: data size does not match [n_channels, n_samples]");
  }
  const DLDataType dt = s.is_complex()
                            ? DLDataType{static_cast<std::uint8_t>(kDLComplex), 64, 1}
                            : DLDataType{static_cast<std::uint8_t>(kDLFloat), 32, 1};
  std::vector<std::int64_t> shape{s.n_channels, s.n_samples};
  std::vector<std::int64_t> strides{s.n_samples > 0 ? s.n_samples : 1, 1};
  void* raw = s.data.empty() ? nullptr : static_cast<void*>(s.data.data());
  return DeviceTensorView(raw, DLDevice{kDLCPU, 0}, dt, std::move(shape), std::move(strides),
                          std::move(keepalive));
}

inline DeviceTensorView samples_dlpack_view(const std::shared_ptr<Samples>& s) {
  if (!s) throw std::invalid_argument("samples_dlpack_view: null Samples pointer");
  return samples_dlpack_view(*s, s);
}

inline DeviceTensorView samples_dlpack_view(const std::shared_ptr<PingRecord>& rec) {
  if (!rec) throw std::invalid_argument("samples_dlpack_view: null PingRecord pointer");
  return samples_dlpack_view(rec->samples, rec);
}

inline DLManagedTensor* samples_to_dlpack(Samples& s, std::shared_ptr<void> keepalive = {}) {
  return samples_dlpack_view(s, std::move(keepalive)).to_dlpack();
}

inline DLManagedTensor* samples_to_dlpack(const std::shared_ptr<PingRecord>& rec) {
  return samples_dlpack_view(rec).to_dlpack();
}

}  // namespace sonar
