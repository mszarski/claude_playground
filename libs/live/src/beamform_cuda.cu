// CUDA backend of the far-field beamformers and device-resident plain backprojection map:
// the batched formulation of beamform_batched.hpp on the device, plus the plain LiveChain's
// per-row backprojected power accumulation and cell reduction left on the device for
// multiscale_cells_cuda_resident (sonar-1m4). BpKernel is launched through
// recon::launch_on_device so backproject_cuda.cu stays its sole CUDA instantiation (D-245).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "sonar/core/allocator.hpp"
#include "sonar/core/parallel_cuda.hpp"
#include "sonar/dsp/exec_cuda.hpp"
#include "sonar/live/beamform.hpp"
#include "sonar/live/beamform_batched.hpp"
#include "sonar/live/doppler.hpp"
#include "sonar/live/doppler_device.hpp"
#include "sonar/recon/backproject_kernel.hpp"

namespace sonar::live {

namespace {

struct PlainBpPointsKernel {
  Vec3d origin;
  const Vec3d* dirs;
  const double* ranges;
  std::int64_t fine_stride;
  Vec3d* points;

  SONAR_HD void operator()(std::int64_t ip) const {
    const std::int64_t b = ip / fine_stride;
    const std::int64_t s = ip % fine_stride;
    const Vec3d d = dirs[b];
    const double r = ranges[s];
#if defined(__CUDA_ARCH__)
    points[ip] = {__dadd_rn(origin.x, __dmul_rn(d.x, r)),
                  __dadd_rn(origin.y, __dmul_rn(d.y, r)),
                  __dadd_rn(origin.z, __dmul_rn(d.z, r))};
#else
    points[ip] = origin + d * r;
#endif
  }
};

struct PlainBpFineAccumKernel {
  const float* image;
  float* fine;
  bool accumulate;

  SONAR_HD void operator()(std::int64_t ip) const {
    const float re = image[2 * ip], im = image[2 * ip + 1];
#if defined(__CUDA_ARCH__)
    const float p = __fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im));
    fine[ip] = accumulate ? __fadd_rn(fine[ip], p) : p;
#else
    const float p = re * re + im * im;
    fine[ip] = accumulate ? fine[ip] + p : p;
#endif
  }
};

struct PlainBpCellAccumKernel {
  const float* image;
  std::int64_t fine_stride;
  std::int64_t n_cells;
  std::int64_t k;
  std::int64_t skip_cells;
  std::int64_t kept_cells;
  bool cell_peak;
  bool accumulate;
  float* full_cells;
  float* kept_out;

  SONAR_HD void operator()(std::int64_t ic) const {
    const std::int64_t b = ic / n_cells;
    const std::int64_t j = ic % n_cells;
    const std::int64_t base = b * fine_stride + j * k;
    double sum = 0.0, top = 0.0;
    for (std::int64_t q = 0; q < k; ++q) {
      const float re = image[2 * (base + q)], im = image[2 * (base + q) + 1];
#if defined(__CUDA_ARCH__)
      const auto v = static_cast<double>(__fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im)));
#else
      const auto v = static_cast<double>(re * re + im * im);
#endif
      sum += v;
      if (v > top) top = v;
    }
    const auto val = static_cast<float>(cell_peak ? top : sum / static_cast<double>(k));
#if defined(__CUDA_ARCH__)
    const float next = accumulate ? __fadd_rn(full_cells[ic], val) : val;
#else
    const float next = accumulate ? full_cells[ic] + val : val;
#endif
    full_cells[ic] = next;
    if (kept_out != nullptr && j >= skip_cells) {
      kept_out[b * kept_cells + (j - skip_cells)] = next;
    }
  }
};

}  // namespace

void farfield_cuda(const float* samples, const float* w, const double* tau, std::int64_t n, std::int64_t n_el,
                   std::int64_t n_b, double df, double fc, float* out, BeamformProfile& profile, int device) {
  dsp::CudaExec ex(device);
  farfield_batched(ex, samples, w, tau, n, n_el, n_b, df, fc, out, profile);
}

MvdrBatchedStatus mvdr_cuda(const MvdrBatchedInput& in, float* out, BeamformProfile& profile, int device) {
  dsp::CudaExec ex(device);
  return mvdr_batched(ex, in, out, profile);
}

/// The beams left on the device (doppler_cuda.cu: the tone's filter bank takes them there). FarfieldSumKernel is
/// instantiated for CUDA in this file only (backproject_kernel.hpp launch_on_device says why).
DeviceBuffer<float> farfield_cuda_device(const float* samples, const float* w, const double* tau, std::int64_t n, std::int64_t n_el,
                                         std::int64_t n_b, double df, double fc, BeamformProfile& profile, int device) {
  dsp::CudaExec ex(device);
  return farfield_batched_device(ex, samples, w, tau, n, n_el, n_b, df, fc, profile);
}

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_cuda_resident(
    const std::vector<recon::BpInputs>& row_inputs, const std::vector<MapGeometry>& geometries,
    const std::vector<double>& fine_ranges, std::int64_t n_cells, std::int64_t cell_samples,
    std::int64_t skip_cells, bool cell_peak, bool keep_device_maps, int device, std::vector<float>& host_cells) {
  if (row_inputs.empty() || geometries.size() != row_inputs.size() || n_cells <= 0 || cell_samples <= 0) {
    host_cells.clear();
    return nullptr;
  }
  const auto n_b = static_cast<std::int64_t>(geometries[0].dirs.size());
  if (n_b == 0) {
    host_cells.clear();
    return nullptr;
  }
  const std::int64_t fine_stride = n_cells * cell_samples;
  const std::int64_t kept_cells = std::max<std::int64_t>(n_cells - skip_cells, 0);
  const auto n_points = static_cast<std::size_t>(n_b * fine_stride);
  const auto n_total_cells = static_cast<std::size_t>(n_b * n_cells);

  cuda_check(cudaSetDevice(device), "select device");
  std::shared_ptr<SweepBankDeviceMaps> res;
  if (keep_device_maps && kept_cells > 0) {
    res = std::make_shared<SweepBankDeviceMaps>();
    res->device = device;
    res->n_b = n_b;
    res->n_cells = kept_cells;
    res->fine_stride = fine_stride;
    res->fine_offset = skip_cells * cell_samples;
    res->fine = DeviceBuffer<float>(n_points);
    res->cell_mean = DeviceBuffer<float>(static_cast<std::size_t>(n_b * kept_cells));
  }

  std::size_t max_groups = 0, max_records = 0, max_samples = 0;
  for (const recon::BpInputs& in : row_inputs) {
    max_groups = std::max(max_groups, in.groups.size());
    max_records = std::max(max_records, in.records.size());
    max_samples = std::max(max_samples, in.samples.size());
  }

  SlabAllocator slab(Backend::Cuda);
  for (const std::size_t bytes : {static_cast<std::size_t>(fine_stride) * sizeof(double),
                                  static_cast<std::size_t>(n_b) * sizeof(Vec3d),
                                  n_points * sizeof(Vec3d),
                                  2 * n_points * sizeof(float),
                                  n_total_cells * sizeof(float),
                                  max_groups * sizeof(recon::BpGroup),
                                  max_records * sizeof(recon::BpRecord),
                                  2 * max_samples * sizeof(float)}) {
    slab.reserve(bytes);
  }
  slab.commit();

  double* d_ranges = slab.allocate_array<double>(static_cast<std::size_t>(fine_stride));
  Vec3d* d_dirs = slab.allocate_array<Vec3d>(static_cast<std::size_t>(n_b));
  Vec3d* d_points = slab.allocate_array<Vec3d>(n_points);
  float* d_image = slab.allocate_array<float>(2 * n_points);
  float* d_full_cells = slab.allocate_array<float>(n_total_cells);
  recon::BpGroup* d_groups = slab.allocate_array<recon::BpGroup>(max_groups);
  recon::BpRecord* d_records = slab.allocate_array<recon::BpRecord>(max_records);
  float* d_samples = slab.allocate_array<float>(2 * max_samples);

  cuda_check(cudaMemcpy(d_ranges, fine_ranges.data(), static_cast<std::size_t>(fine_stride) * sizeof(double),
                        cudaMemcpyHostToDevice),
             "upload fine ranges");

  recon::BpOptions bp_opt;
  bp_opt.interp = recon::Interp::Linear;
  bp_opt.device = device;

  for (std::size_t r_idx = 0; r_idx < row_inputs.size(); ++r_idx) {
    const recon::BpInputs& inputs = row_inputs[r_idx];
    const MapGeometry& g = geometries[r_idx];
    cuda_check(cudaMemcpy(d_dirs, g.dirs.data(), static_cast<std::size_t>(n_b) * sizeof(Vec3d), cudaMemcpyHostToDevice),
               "upload bearing directions");
    parallel_for_cuda(static_cast<std::int64_t>(n_points), PlainBpPointsKernel{g.origin, d_dirs, d_ranges, fine_stride, d_points});

    if (!inputs.groups.empty()) {
      cuda_check(cudaMemcpy(d_groups, inputs.groups.data(), inputs.groups.size() * sizeof(recon::BpGroup),
                            cudaMemcpyHostToDevice),
                 "upload bp groups");
    }
    if (!inputs.records.empty()) {
      cuda_check(cudaMemcpy(d_records, inputs.records.data(), inputs.records.size() * sizeof(recon::BpRecord),
                            cudaMemcpyHostToDevice),
                 "upload bp records");
    }
    if (!inputs.samples.empty()) {
      cuda_check(cudaMemcpy(d_samples, reinterpret_cast<const float*>(inputs.samples.data()),
                            2 * inputs.samples.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "upload bp samples");
    }
    cuda_check(cudaMemset(d_image, 0, 2 * n_points * sizeof(float)), "zero bp image");

    const recon::BpKernel k{d_groups, d_records, d_samples, d_points, nullptr, d_image, nullptr,
                            static_cast<std::int64_t>(inputs.groups.size()), bp_opt, nullptr,
                            recon::TrajectoryAccess{}, 0, 0};
    recon::launch_on_device(k, static_cast<std::int64_t>(n_points));

    if (res != nullptr) {
      parallel_for_cuda(static_cast<std::int64_t>(n_points),
                        PlainBpFineAccumKernel{d_image, res->fine.data(), r_idx > 0});
    }
    parallel_for_cuda(static_cast<std::int64_t>(n_total_cells),
                      PlainBpCellAccumKernel{d_image, fine_stride, n_cells, cell_samples, skip_cells, kept_cells,
                                             cell_peak, r_idx > 0, d_full_cells,
                                             res != nullptr ? res->cell_mean.data() : nullptr});
  }

  host_cells.resize(n_total_cells);
  cuda_check(cudaMemcpy(host_cells.data(), d_full_cells, n_total_cells * sizeof(float), cudaMemcpyDeviceToHost),
             "download cell powers");
  return res;
}

void download_flagged_fine_rows(const SweepBankDeviceMaps& dm, const unsigned char* flag, std::vector<float>& host_fine) {
  if (dm.fine.data() == nullptr || flag == nullptr || dm.n_b <= 0 || dm.n_cells <= 0 || dm.fine_stride <= 0) return;
  bool any = false;
  const auto total = static_cast<std::size_t>(dm.n_b * dm.n_cells);
  for (std::size_t i = 0; i < total; ++i) {
    if (flag[i] != 0) {
      any = true;
      break;
    }
  }
  if (!any) return;
  cuda_check(cudaSetDevice(dm.device), "select device");
  host_fine.assign(static_cast<std::size_t>(dm.n_b * dm.fine_stride), 0.0F);
  std::int64_t b = 0;
  while (b < dm.n_b) {
    bool row_flagged = false;
    for (std::int64_t c = 0; c < dm.n_cells; ++c) {
      if (flag[static_cast<std::size_t>(b * dm.n_cells + c)] != 0) {
        row_flagged = true;
        break;
      }
    }
    if (!row_flagged) {
      ++b;
      continue;
    }
    std::int64_t b_end = b + 1;
    while (b_end < dm.n_b) {
      bool next_flagged = false;
      for (std::int64_t c = 0; c < dm.n_cells; ++c) {
        if (flag[static_cast<std::size_t>(b_end * dm.n_cells + c)] != 0) {
          next_flagged = true;
          break;
        }
      }
      if (!next_flagged) break;
      ++b_end;
    }
    const auto off = static_cast<std::size_t>(b * dm.fine_stride);
    const auto count = static_cast<std::size_t>((b_end - b) * dm.fine_stride);
    cuda_check(cudaMemcpy(host_fine.data() + off, dm.fine.data() + off, count * sizeof(float), cudaMemcpyDeviceToHost),
               "download flagged fine rows");
    b = b_end;
  }
}

}  // namespace sonar::live
