// CUDA backend of the batched Doppler stages (doppler_batched.hpp): the templates there on the device, the per-device
// filter-bank cache across pings, and the device-resident map handoff to detector_cuda.cu (sonar-j1f9). Compiled with
// --fmad=false (libs/live/CMakeLists.txt): the folds compare powers and ratios, so no product may be contracted into a
// fused multiply-add. The kernels shared with the default chain are not instantiated here (doppler_batched.hpp
// run_shared): the detector's kernels run as detector_cuda.cu compiles them, the far-field beams as beamform_cuda.cu does.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "sonar/dsp/exec_cuda.hpp"
#include "sonar/live/doppler_batched.hpp"
#include "sonar/live/doppler_device.hpp"

namespace sonar::live {

namespace {

struct DeviceFilterEntry {
  int device = 0;
  std::uint64_t bank_id = 0;
  std::size_t size = 0;
  float* ptr = nullptr;
  std::uint64_t used = 0;

  DeviceFilterEntry() = default;
  DeviceFilterEntry(const DeviceFilterEntry&) = delete;
  DeviceFilterEntry& operator=(const DeviceFilterEntry&) = delete;
  ~DeviceFilterEntry() {
    if (ptr != nullptr) {
      cudaSetDevice(device);
      cudaFree(ptr);
    }
  }
};

constexpr std::size_t kMaxDeviceFilterBanks = 4;
std::mutex g_device_filter_mutex;
std::vector<std::shared_ptr<DeviceFilterEntry>> g_device_filters;
std::uint64_t g_device_filter_clock = 0;

std::shared_ptr<DeviceFilterEntry> cached_device_filters(int device, std::uint64_t bank_id, const float* host,
                                                         std::size_t count, DopplerProfile& prof,
                                                         bool count_lookup = true) {
  const std::lock_guard<std::mutex> lock(g_device_filter_mutex);
  for (const auto& e : g_device_filters) {
    if (e->device == device && e->bank_id == bank_id && e->size == count) {
      e->used = ++g_device_filter_clock;
      if (count_lookup) ++prof.device_filter_hits;
      return e;
    }
  }
  BeamformStopwatch watch;
  if (g_device_filters.size() >= kMaxDeviceFilterBanks) {
    std::size_t oldest = 0;
    for (std::size_t i = 1; i < g_device_filters.size(); ++i) {
      if (g_device_filters[i]->used < g_device_filters[oldest]->used) oldest = i;
    }
    g_device_filters.erase(g_device_filters.begin() + static_cast<std::ptrdiff_t>(oldest));
  }
  cuda_check(cudaSetDevice(device), "select device");
  auto entry = std::make_shared<DeviceFilterEntry>();
  entry->device = device;
  entry->bank_id = bank_id;
  entry->size = count;
  cuda_check(cudaMalloc(&entry->ptr, count * sizeof(float)), "allocate cached filters");
  cuda_check(cudaMemcpy(entry->ptr, host, count * sizeof(float), cudaMemcpyHostToDevice), "upload cached filters");
  entry->used = ++g_device_filter_clock;
  g_device_filters.push_back(entry);
  watch.lap(prof.transfer);
  if (count_lookup) ++prof.device_filter_misses;
  return entry;
}

}  // namespace

void clear_doppler_cuda_filter_cache() {
  const std::lock_guard<std::mutex> lock(g_device_filter_mutex);
  g_device_filters.clear();
}

std::int64_t doppler_cuda_free_bytes(int device) {
  cuda_check(cudaSetDevice(device), "select device");
  std::size_t free_bytes = 0, total_bytes = 0;
  cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory");
  return static_cast<std::int64_t>(free_bytes);
}

std::shared_ptr<SweepBankDeviceMaps> sweep_bank_cuda(const SweepBankBatchedInput& in, const SweepBankBatchedOutput& out,
                                                     DopplerProfile& prof, int device, bool keep_device_maps) {
  SweepBankBatchedInput run = in;
  std::shared_ptr<DeviceFilterEntry> filter_ref;
  if (in.filter_bank_id != 0 && in.packed_filters != nullptr && in.packed_filter_floats > 0) {
    filter_ref = cached_device_filters(device, in.filter_bank_id, in.packed_filters, in.packed_filter_floats, prof);
    run.device_filters = filter_ref->ptr;
  }
  dsp::CudaExec ex(device);
  if (!keep_device_maps) {
    sweep_bank_batched(ex, run, out, prof, static_cast<SweepBankDeviceOut<dsp::CudaExec>*>(nullptr));
    return nullptr;
  }
  SweepBankDeviceOut<dsp::CudaExec> dev_out;
  sweep_bank_batched(ex, run, out, prof, &dev_out);
  if (dev_out.kept_n_cells <= 0) return nullptr;
  auto res = std::make_shared<SweepBankDeviceMaps>();
  res->device = device;
  res->n_b = dev_out.n_b;
  res->n_cells = dev_out.kept_n_cells;
  res->fine_stride = dev_out.fine_stride;
  res->fine_offset = dev_out.fine_offset;
  res->fine = std::move(dev_out.fine);
  res->cell_mean = std::move(dev_out.kept_cells);
  res->given_level = std::move(dev_out.kept_level);
  return res;
}

void compress_with_cached_filter_cuda(float* samples, std::int64_t n_ch, std::int64_t n, std::int64_t nf,
                                      std::uint64_t bank_id, const float* host_packed, std::size_t packed_floats,
                                      std::size_t h_complex_offset, DopplerProfile& prof, int device) {
  if (n_ch <= 0 || n <= 0 || nf <= 0) return;
  std::shared_ptr<DeviceFilterEntry> filter_ref;
  const float* d_h_ptr = nullptr;
  dsp::CudaExec ex(device);
  const auto sz = [](std::int64_t v) { return static_cast<std::size_t>(v > 0 ? v : 0); };
  DeviceBuffer<float> d_h_local;
  if (bank_id != 0 && host_packed != nullptr && packed_floats > 0) {
    filter_ref = cached_device_filters(device, bank_id, host_packed, packed_floats, prof, false);
    d_h_ptr = filter_ref->ptr + 2U * h_complex_offset;
  } else {
    d_h_local = ex.upload(host_packed + 2U * h_complex_offset, sz(2 * nf));
    d_h_ptr = d_h_local.data();
  }
  BeamformStopwatch watch;
  auto d_in = ex.upload(samples, sz(2 * n_ch * n));
  auto d_x = ex.template alloc<float>(sz(2 * n_ch * nf));
  auto d_y = ex.template alloc<float>(sz(2 * n_ch * nf));
  watch.lap(prof.transfer);
  ex.run(n_ch * nf, BankPadKernel{d_in.data(), d_x.data(), n, nf});
  ex.fft(d_x.data(), nf, n_ch, false);
  ex.run(n_ch * nf, BankMultiplyKernel{d_x.data(), d_h_ptr, d_y.data(), n_ch, nf});
  ex.fft(d_y.data(), nf, n_ch, true);
  ex.run(n_ch * n, BankCropKernel{d_y.data(), d_in.data(), n, nf, 1.0F / static_cast<float>(nf)});
  watch.lap(prof.compress);
  ex.download(d_in, samples);
  watch.lap(prof.transfer);
}

// beamform_cuda.cu: the far-field beams left on the device.
DeviceBuffer<float> farfield_cuda_device(const float* samples, const float* w, const double* tau, std::int64_t n, std::int64_t n_el,
                                         std::int64_t n_b, double df, double fc, BeamformProfile& profile, int device);

void tone_bank_cuda(const ToneBankBatchedInput& in, float* power, float* ratio, unsigned char* flag, DopplerProfile& prof, int device) {
  ToneBankBatchedInput run = in;
  DeviceBuffer<float> beams;
  if (in.beams == nullptr) {
    // Made before this function's executor exists: each executor holds the staging lock while it lives.
    BeamformStopwatch watch;
    BeamformProfile unused;
    beams = farfield_cuda_device(in.samples, in.w, in.tau, in.n, in.n_el, in.n_b, in.df, in.fc, unused, device);
    watch.lap(prof.tone_beams);
    run.device_beams = beams.data();
  }
  dsp::CudaExec ex(device);
  tone_bank_batched(ex, run, power, ratio, flag, prof);
}

}  // namespace sonar::live
