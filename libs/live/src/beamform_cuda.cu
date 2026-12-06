// CUDA backend of the far-field beamformers and device-resident plain backprojection map:
// the batched formulation of beamform_batched.hpp on the device, plus the plain LiveChain's
// per-row backprojected power accumulation and cell reduction left on the device for
// multiscale_cells_cuda_resident (sonar-1m4). BpKernel is launched through
// recon::launch_on_device so backproject_cuda.cu stays its sole CUDA instantiation (D-245).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <utility>
#include <vector>

#include "sonar/core/allocator.hpp"
#include "sonar/core/cuda_graph.hpp"
#include "sonar/core/dlpack_abi.hpp"
#include "sonar/core/parallel_cuda.hpp"
#include "sonar/dsp/exec_cuda.hpp"
#include "sonar/live/beamform.hpp"
#include "sonar/live/beamform_batched.hpp"
#include "sonar/live/doppler.hpp"
#include "sonar/live/doppler_device.hpp"
#include "sonar/recon/backproject_kernel.hpp"

namespace sonar::recon {
void launch_on_device_stream(const BpKernel& kernel, std::int64_t n_points, cudaStream_t stream);
}  // namespace sonar::recon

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

namespace {

void fnv1a_bytes(std::uint64_t& h, const void* p, std::size_t n) {
  const auto* b = static_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

/// FNV-1a over a sound-speed profile table's scalar and knot fields, matching backproject_cuda.cu `profile_key` (`ours`).
std::uint64_t bp_profile_key(const recon::BpProfileTable* pt) {
  if (pt == nullptr || pt->n_zs <= 0 || pt->nz <= 0 || pt->nr <= 0) return 0;
  const recon::BpProfileTable& t = *pt;
  std::uint64_t h = 1469598103934665603ULL;
  const std::int32_t ints[5] = {t.n_zs, t.nz, t.nr, t.n_knots, t.zs_exact};
  const double steps[7] = {t.zs0, t.dzs, t.z0, t.dz, t.r0, t.dr, t.c_ref};
  fnv1a_bytes(h, ints, sizeof(ints));
  fnv1a_bytes(h, steps, sizeof(steps));
  fnv1a_bytes(h, &t.angle_margin, sizeof(t.angle_margin));
  fnv1a_bytes(h, t.knot_z, sizeof(t.knot_z));
  fnv1a_bytes(h, t.knot_c, sizeof(t.knot_c));
  fnv1a_bytes(h, t.zs_nodes, sizeof(t.zs_nodes));
  return h | 1ULL;
}

struct PlainBpPointsPtrKernel {
  const Vec3d* origin_ptr;
  const Vec3d* dirs;
  const double* ranges;
  std::int64_t fine_stride;
  Vec3d* points;

  SONAR_HD void operator()(std::int64_t ip) const {
    const std::int64_t b = ip / fine_stride;
    const std::int64_t s = ip % fine_stride;
    const Vec3d origin = *origin_ptr;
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

struct PlainCudaGraphKey {
  std::uintptr_t slab_base = 0;
  std::int64_t n_b = 0;
  std::int64_t fine_stride = 0;
  std::int64_t n_cells = 0;
  std::int64_t cell_samples = 0;
  std::int64_t skip_cells = 0;
  std::int64_t kept_cells = 0;
  std::uint8_t cell_peak = 0;
  std::uint8_t with_fine = 0;
  std::vector<std::size_t> row_groups;
  std::vector<std::size_t> row_records;
  std::vector<std::size_t> row_samples;
  std::vector<std::uint64_t> row_profile_keys;
  std::vector<std::uint64_t> row_table_ids;
  std::vector<std::uintptr_t> row_prof_excess;
  std::vector<std::uintptr_t> row_prof_dsin;

  bool operator==(const PlainCudaGraphKey& o) const {
    return slab_base == o.slab_base && n_b == o.n_b && fine_stride == o.fine_stride &&
           n_cells == o.n_cells && cell_samples == o.cell_samples && skip_cells == o.skip_cells &&
           kept_cells == o.kept_cells && cell_peak == o.cell_peak && with_fine == o.with_fine &&
           row_groups == o.row_groups && row_records == o.row_records && row_samples == o.row_samples &&
           row_profile_keys == o.row_profile_keys && row_table_ids == o.row_table_ids &&
           row_prof_excess == o.row_prof_excess && row_prof_dsin == o.row_prof_dsin;
  }
};

struct CachedDeviceProfile {
  std::uint64_t table_id = 0;
  std::size_t n_floats = 0;
  DeviceBuffer<float> excess;
  DeviceBuffer<float> dsin;
};

}  // namespace

struct PlainCudaGraphCache {
  static constexpr std::size_t kProfileCacheCap = 16;
  int device = -1;
  SlabAllocator res_slab{Backend::Cuda};
  SlabAllocator slab{Backend::Cuda};
  std::list<CachedDeviceProfile> prof_lru;
  std::vector<DeviceBuffer<float>> uncached_excess;
  std::vector<DeviceBuffer<float>> uncached_dsin;
  CudaGraphRunner<PlainCudaGraphKey> runner;

  void ensure_device(int dev) {
    if (device != dev) {
      if (device >= 0) {
        cudaSetDevice(device);
      }
      prof_lru.clear();
      uncached_excess.clear();
      uncached_dsin.clear();
      runner.reset();
      res_slab.release();
      slab.release();
      cuda_check(cudaSetDevice(dev), "select device");
      device = dev;
    } else {
      cuda_check(cudaSetDevice(dev), "select device");
    }
  }

  std::pair<const float*, const float*> resolve_profile(const recon::BpProfileTable* pt, std::uint64_t table_id,
                                                        std::size_t r_idx, cudaStream_t stream, bool use_stream) {
    if (pt == nullptr || pt->n_zs <= 0 || pt->nz <= 0 || pt->nr <= 0) return {nullptr, nullptr};
    const auto n_floats =
        static_cast<std::size_t>(pt->n_zs) * static_cast<std::size_t>(pt->nz) * static_cast<std::size_t>(pt->nr);
    if (table_id != 0) {
      for (auto it = prof_lru.begin(); it != prof_lru.end(); ++it) {
        if (it->table_id == table_id && it->n_floats == n_floats) {
          prof_lru.splice(prof_lru.begin(), prof_lru, it);
          return {it->excess.data(), it->dsin.data()};
        }
      }
      if (prof_lru.size() >= kProfileCacheCap) {
        prof_lru.pop_back();
      }
      DeviceBuffer<float> ex(n_floats);
      DeviceBuffer<float> ds(n_floats);
      if (use_stream) {
        cuda_check(cudaMemcpyAsync(ex.data(), pt->excess, n_floats * sizeof(float), cudaMemcpyHostToDevice, stream),
                   "upload profile excess");
        cuda_check(cudaMemcpyAsync(ds.data(), pt->dsin, n_floats * sizeof(float), cudaMemcpyHostToDevice, stream),
                   "upload profile dsin");
      } else {
        cuda_check(cudaMemcpy(ex.data(), pt->excess, n_floats * sizeof(float), cudaMemcpyHostToDevice),
                   "upload profile excess");
        cuda_check(cudaMemcpy(ds.data(), pt->dsin, n_floats * sizeof(float), cudaMemcpyHostToDevice),
                   "upload profile dsin");
      }
      prof_lru.push_front(CachedDeviceProfile{table_id, n_floats, std::move(ex), std::move(ds)});
      return {prof_lru.front().excess.data(), prof_lru.front().dsin.data()};
    }
    if (uncached_excess.size() <= r_idx) uncached_excess.resize(r_idx + 1);
    if (uncached_dsin.size() <= r_idx) uncached_dsin.resize(r_idx + 1);
    if (uncached_excess[r_idx].size() < n_floats) uncached_excess[r_idx] = DeviceBuffer<float>(n_floats);
    if (uncached_dsin[r_idx].size() < n_floats) uncached_dsin[r_idx] = DeviceBuffer<float>(n_floats);
    if (use_stream) {
      cuda_check(cudaMemcpyAsync(uncached_excess[r_idx].data(), pt->excess, n_floats * sizeof(float),
                                 cudaMemcpyHostToDevice, stream),
                 "upload profile excess");
      cuda_check(cudaMemcpyAsync(uncached_dsin[r_idx].data(), pt->dsin, n_floats * sizeof(float),
                                 cudaMemcpyHostToDevice, stream),
                 "upload profile dsin");
    } else {
      cuda_check(cudaMemcpy(uncached_excess[r_idx].data(), pt->excess, n_floats * sizeof(float), cudaMemcpyHostToDevice),
                 "upload profile excess");
      cuda_check(cudaMemcpy(uncached_dsin[r_idx].data(), pt->dsin, n_floats * sizeof(float), cudaMemcpyHostToDevice),
                 "upload profile dsin");
    }
    return {uncached_excess[r_idx].data(), uncached_dsin[r_idx].data()};
  }

  ~PlainCudaGraphCache() {
    if (device >= 0) {
      cudaSetDevice(device);
    }
    prof_lru.clear();
    uncached_excess.clear();
    uncached_dsin.clear();
    runner.reset();
    res_slab.release();
    slab.release();
  }
};

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_cuda_resident(
    const std::vector<recon::BpInputs>& row_inputs, const std::vector<MapGeometry>& geometries,
    const std::vector<double>& fine_ranges, std::int64_t n_cells, std::int64_t cell_samples,
    std::int64_t skip_cells, bool cell_peak, bool keep_device_maps, int device, std::vector<float>& host_cells,
    const std::vector<const recon::BpProfileTable*>* row_profiles,
    const std::vector<std::uint64_t>* row_table_ids,
    PlainCudaGraphCache* cache) {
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

  if (cache != nullptr) {
    cache->ensure_device(device);
  } else {
    cuda_check(cudaSetDevice(device), "select device");
  }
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

  std::size_t max_groups = 0, max_records = 0, max_samples = 0, max_prof_floats = 0;
  for (std::size_t r_idx = 0; r_idx < row_inputs.size(); ++r_idx) {
    const recon::BpInputs& in = row_inputs[r_idx];
    max_groups = std::max(max_groups, in.groups.size());
    max_records = std::max(max_records, in.records.size());
    max_samples = std::max(max_samples, in.samples.size());
    if (cache == nullptr && row_profiles != nullptr && r_idx < row_profiles->size()) {
      const recon::BpProfileTable* pt = (*row_profiles)[r_idx];
      if (pt != nullptr && pt->n_zs > 0 && pt->nz > 0 && pt->nr > 0) {
        const auto nf =
            static_cast<std::size_t>(pt->n_zs) * static_cast<std::size_t>(pt->nz) * static_cast<std::size_t>(pt->nr);
        max_prof_floats = std::max(max_prof_floats, nf);
      }
    }
  }

  SlabAllocator local_slab(Backend::Cuda);
  SlabAllocator& work_slab = cache != nullptr ? cache->res_slab : local_slab;
  const std::size_t align = work_slab.alignment();
  std::size_t req_bytes = 0;
  for (const std::size_t bytes : {static_cast<std::size_t>(fine_stride) * sizeof(double),
                                  static_cast<std::size_t>(n_b) * sizeof(Vec3d),
                                  n_points * sizeof(Vec3d),
                                  2 * n_points * sizeof(float),
                                  n_total_cells * sizeof(float),
                                  max_groups * sizeof(recon::BpGroup),
                                  max_records * sizeof(recon::BpRecord),
                                  2 * max_samples * sizeof(float),
                                  max_prof_floats * sizeof(float),
                                  max_prof_floats * sizeof(float)}) {
    req_bytes += align_up(bytes, align);
  }
  if (!work_slab.committed() || work_slab.capacity() < req_bytes) {
    work_slab.release();
    work_slab.reserve(req_bytes);
    work_slab.commit();
  } else {
    work_slab.reset();
  }

  double* d_ranges = work_slab.allocate_array<double>(static_cast<std::size_t>(fine_stride));
  Vec3d* d_dirs = work_slab.allocate_array<Vec3d>(static_cast<std::size_t>(n_b));
  Vec3d* d_points = work_slab.allocate_array<Vec3d>(n_points);
  float* d_image = work_slab.allocate_array<float>(2 * n_points);
  float* d_full_cells = work_slab.allocate_array<float>(n_total_cells);
  recon::BpGroup* d_groups = work_slab.allocate_array<recon::BpGroup>(max_groups);
  recon::BpRecord* d_records = work_slab.allocate_array<recon::BpRecord>(max_records);
  float* d_samples = work_slab.allocate_array<float>(2 * max_samples);
  float* d_local_excess = max_prof_floats > 0 ? work_slab.allocate_array<float>(max_prof_floats) : nullptr;
  float* d_local_dsin = max_prof_floats > 0 ? work_slab.allocate_array<float>(max_prof_floats) : nullptr;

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

    recon::BpOptions row_opt = bp_opt;
    const recon::BpProfileTable* prof =
        (row_profiles != nullptr && r_idx < row_profiles->size()) ? (*row_profiles)[r_idx] : nullptr;
    if (prof != nullptr && prof->n_zs > 0 && prof->nz > 0 && prof->nr > 0) {
      row_opt.profile = true;
      row_opt.profile_table = *prof;
      if (cache != nullptr) {
        const std::uint64_t tid =
            (row_table_ids != nullptr && r_idx < row_table_ids->size()) ? (*row_table_ids)[r_idx] : 0;
        const auto [d_ex, d_ds] = cache->resolve_profile(prof, tid, r_idx, nullptr, false);
        row_opt.profile_table.excess = d_ex;
        row_opt.profile_table.dsin = d_ds;
      } else {
        const auto nf =
            static_cast<std::size_t>(prof->n_zs) * static_cast<std::size_t>(prof->nz) * static_cast<std::size_t>(prof->nr);
        cuda_check(cudaMemcpy(d_local_excess, prof->excess, nf * sizeof(float), cudaMemcpyHostToDevice),
                   "upload profile excess");
        cuda_check(cudaMemcpy(d_local_dsin, prof->dsin, nf * sizeof(float), cudaMemcpyHostToDevice),
                   "upload profile dsin");
        row_opt.profile_table.excess = d_local_excess;
        row_opt.profile_table.dsin = d_local_dsin;
      }
    }

    const recon::BpKernel k{d_groups, d_records, d_samples, d_points, nullptr, d_image, nullptr,
                            static_cast<std::int64_t>(inputs.groups.size()), row_opt, nullptr,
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

// Steady-state CUDA Graph capture/replay for plain backprojection power maps (CUDA Runtime Stream
// Capture API, `confirmed`; fixed-pointer replay is our design, `ours`; a related idea in NVIDIA/cuRF
// v0.1.0, Apache-2.0, read at README level only: docs/OPEN_SOURCE.md 3.15).
std::shared_ptr<PlainCudaGraphCache> plain_cuda_graph_cache_create() {
  return std::make_shared<PlainCudaGraphCache>();
}

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_cuda_graph(
    PlainCudaGraphCache& cache, const std::vector<recon::BpInputs>& row_inputs,
    const std::vector<MapGeometry>& geometries, const std::vector<double>& fine_ranges,
    std::int64_t n_cells, std::int64_t cell_samples, std::int64_t skip_cells, bool cell_peak,
    bool keep_device_maps, int device, std::vector<float>& host_cells, std::uint64_t& graph_launches_out,
    const std::vector<const recon::BpProfileTable*>* row_profiles,
    const std::vector<std::uint64_t>* row_table_ids) {
  if (row_inputs.empty() || geometries.size() != row_inputs.size() || n_cells <= 0 || cell_samples <= 0) {
    host_cells.clear();
    graph_launches_out = cache.runner.graph_launches();
    return nullptr;
  }
  const auto n_b = static_cast<std::int64_t>(geometries[0].dirs.size());
  if (n_b == 0) {
    host_cells.clear();
    graph_launches_out = cache.runner.graph_launches();
    return nullptr;
  }
  const std::size_t n_rows = row_inputs.size();
  const std::int64_t fine_stride = n_cells * cell_samples;
  const std::int64_t kept_cells = std::max<std::int64_t>(n_cells - skip_cells, 0);
  const auto n_points = static_cast<std::size_t>(n_b * fine_stride);
  const auto n_total_cells = static_cast<std::size_t>(n_b * n_cells);
  const bool with_fine = keep_device_maps && kept_cells > 0;

  cache.ensure_device(device);

  std::size_t total_groups = 0, total_records = 0, total_samples = 0;
  PlainCudaGraphKey key;
  key.n_b = n_b;
  key.fine_stride = fine_stride;
  key.n_cells = n_cells;
  key.cell_samples = cell_samples;
  key.skip_cells = skip_cells;
  key.kept_cells = kept_cells;
  key.cell_peak = cell_peak ? 1U : 0U;
  key.with_fine = with_fine ? 1U : 0U;
  key.row_groups.reserve(n_rows);
  key.row_records.reserve(n_rows);
  key.row_samples.reserve(n_rows);
  key.row_profile_keys.reserve(n_rows);
  key.row_table_ids.reserve(n_rows);
  key.row_prof_excess.reserve(n_rows);
  key.row_prof_dsin.reserve(n_rows);
  for (const recon::BpInputs& in : row_inputs) {
    key.row_groups.push_back(in.groups.size());
    key.row_records.push_back(in.records.size());
    key.row_samples.push_back(in.samples.size());
    total_groups += in.groups.size();
    total_records += in.records.size();
    total_samples += in.samples.size();
  }

  const std::size_t align = cache.slab.alignment();
  std::size_t req_bytes = 0;
  for (const std::size_t bytes : {
           static_cast<std::size_t>(fine_stride) * sizeof(double),
           n_rows * sizeof(Vec3d),
           n_rows * static_cast<std::size_t>(n_b) * sizeof(Vec3d),
           n_points * sizeof(Vec3d),
           2 * n_points * sizeof(float),
           n_total_cells * sizeof(float),
           (with_fine ? n_points : std::size_t{0}) * sizeof(float),
           (with_fine ? static_cast<std::size_t>(n_b * kept_cells) : std::size_t{0}) * sizeof(float),
           total_groups * sizeof(recon::BpGroup),
           total_records * sizeof(recon::BpRecord),
           2 * total_samples * sizeof(float),
       }) {
    req_bytes += align_up(bytes, align);
  }

  if (!cache.slab.committed() || cache.slab.capacity() < req_bytes) {
    cache.runner.invalidate();
    cache.slab.release();
    cache.slab.reserve(req_bytes);
    cache.slab.commit();
  } else {
    cache.slab.reset();
  }

  double* d_ranges = cache.slab.allocate_array<double>(static_cast<std::size_t>(fine_stride));
  Vec3d* d_origins = cache.slab.allocate_array<Vec3d>(n_rows);
  Vec3d* d_dirs = cache.slab.allocate_array<Vec3d>(n_rows * static_cast<std::size_t>(n_b));
  Vec3d* d_points = cache.slab.allocate_array<Vec3d>(n_points);
  float* d_image = cache.slab.allocate_array<float>(2 * n_points);
  float* d_full_cells = cache.slab.allocate_array<float>(n_total_cells);
  float* d_fine = with_fine ? cache.slab.allocate_array<float>(n_points) : nullptr;
  float* d_kept_cells =
      with_fine ? cache.slab.allocate_array<float>(static_cast<std::size_t>(n_b * kept_cells)) : nullptr;
  recon::BpGroup* d_groups = cache.slab.allocate_array<recon::BpGroup>(total_groups);
  recon::BpRecord* d_records = cache.slab.allocate_array<recon::BpRecord>(total_records);
  float* d_samples = cache.slab.allocate_array<float>(2 * total_samples);
  key.slab_base = reinterpret_cast<std::uintptr_t>(d_ranges);

  cudaStream_t s_up = cache.runner.ensure_stream(device);
  cuda_check(cudaMemcpyAsync(d_ranges, fine_ranges.data(), static_cast<std::size_t>(fine_stride) * sizeof(double),
                             cudaMemcpyHostToDevice, s_up),
             "upload fine ranges");

  std::vector<Vec3d> host_origins(n_rows);
  for (std::size_t r_idx = 0; r_idx < n_rows; ++r_idx) host_origins[r_idx] = geometries[r_idx].origin;
  cuda_check(cudaMemcpyAsync(d_origins, host_origins.data(), n_rows * sizeof(Vec3d), cudaMemcpyHostToDevice, s_up),
             "upload origins");

  std::vector<const float*> row_d_excess(n_rows, nullptr);
  std::vector<const float*> row_d_dsin(n_rows, nullptr);
  std::size_t grp_cursor = 0, rec_cursor = 0, smp_cursor = 0;
  for (std::size_t r_idx = 0; r_idx < n_rows; ++r_idx) {
    const recon::BpInputs& inputs = row_inputs[r_idx];
    const MapGeometry& g = geometries[r_idx];
    cuda_check(cudaMemcpyAsync(d_dirs + r_idx * static_cast<std::size_t>(n_b), g.dirs.data(),
                               static_cast<std::size_t>(n_b) * sizeof(Vec3d), cudaMemcpyHostToDevice, s_up),
               "upload bearing directions");
    if (!inputs.groups.empty()) {
      cuda_check(cudaMemcpyAsync(d_groups + grp_cursor, inputs.groups.data(),
                                 inputs.groups.size() * sizeof(recon::BpGroup), cudaMemcpyHostToDevice, s_up),
                 "upload bp groups");
      grp_cursor += inputs.groups.size();
    }
    if (!inputs.records.empty()) {
      cuda_check(cudaMemcpyAsync(d_records + rec_cursor, inputs.records.data(),
                                 inputs.records.size() * sizeof(recon::BpRecord), cudaMemcpyHostToDevice, s_up),
                 "upload bp records");
      rec_cursor += inputs.records.size();
    }
    if (!inputs.samples.empty()) {
      cuda_check(cudaMemcpyAsync(d_samples + 2 * smp_cursor,
                                 reinterpret_cast<const float*>(inputs.samples.data()),
                                 2 * inputs.samples.size() * sizeof(float), cudaMemcpyHostToDevice, s_up),
                 "upload bp samples");
      smp_cursor += inputs.samples.size();
    }
    const recon::BpProfileTable* prof =
        (row_profiles != nullptr && r_idx < row_profiles->size()) ? (*row_profiles)[r_idx] : nullptr;
    const std::uint64_t tid =
        (row_table_ids != nullptr && r_idx < row_table_ids->size()) ? (*row_table_ids)[r_idx] : 0;
    const auto [d_ex, d_ds] = cache.resolve_profile(prof, tid, r_idx, s_up, true);
    row_d_excess[r_idx] = d_ex;
    row_d_dsin[r_idx] = d_ds;
    key.row_profile_keys.push_back(bp_profile_key(prof));
    key.row_table_ids.push_back(d_ex != nullptr ? tid : 0);
    key.row_prof_excess.push_back(reinterpret_cast<std::uintptr_t>(d_ex));
    key.row_prof_dsin.push_back(reinterpret_cast<std::uintptr_t>(d_ds));
  }
  cuda_check(cudaStreamSynchronize(s_up), "sync plain bp uploads before graph");

  recon::BpOptions bp_opt;
  bp_opt.interp = recon::Interp::Linear;
  bp_opt.device = device;

  cache.runner.run(device, key, [&](cudaStream_t stream) {
    std::size_t g_off = 0, r_off = 0, s_off = 0;
    for (std::size_t r_idx = 0; r_idx < n_rows; ++r_idx) {
      const std::size_t ng = key.row_groups[r_idx];
      const std::size_t nr = key.row_records[r_idx];
      const std::size_t ns = key.row_samples[r_idx];
      parallel_for_cuda_async(static_cast<std::int64_t>(n_points),
                              PlainBpPointsPtrKernel{d_origins + r_idx,
                                                     d_dirs + r_idx * static_cast<std::size_t>(n_b), d_ranges,
                                                     fine_stride, d_points},
                              stream);
      cuda_check(cudaMemsetAsync(d_image, 0, 2 * n_points * sizeof(float), stream), "zero bp image");
      recon::BpOptions row_opt = bp_opt;
      const recon::BpProfileTable* prof =
          (row_profiles != nullptr && r_idx < row_profiles->size()) ? (*row_profiles)[r_idx] : nullptr;
      if (prof != nullptr && prof->n_zs > 0 && prof->nz > 0 && prof->nr > 0) {
        row_opt.profile = true;
        row_opt.profile_table = *prof;
        row_opt.profile_table.excess = row_d_excess[r_idx];
        row_opt.profile_table.dsin = row_d_dsin[r_idx];
      }
      const recon::BpKernel k{d_groups + g_off, d_records + r_off, d_samples + 2 * s_off, d_points,
                              nullptr, d_image, nullptr, static_cast<std::int64_t>(ng), row_opt,
                              nullptr, recon::TrajectoryAccess{}, 0, 0};
      recon::launch_on_device_stream(k, static_cast<std::int64_t>(n_points), stream);
      if (with_fine) {
        parallel_for_cuda_async(static_cast<std::int64_t>(n_points),
                                PlainBpFineAccumKernel{d_image, d_fine, r_idx > 0}, stream);
      }
      parallel_for_cuda_async(static_cast<std::int64_t>(n_total_cells),
                              PlainBpCellAccumKernel{d_image, fine_stride, n_cells, cell_samples, skip_cells,
                                                     kept_cells, cell_peak, r_idx > 0, d_full_cells,
                                                     d_kept_cells},
                              stream);
      g_off += ng;
      r_off += nr;
      s_off += ns;
    }
  });
  graph_launches_out = cache.runner.graph_launches();

  std::shared_ptr<SweepBankDeviceMaps> res;
  if (with_fine) {
    res = std::make_shared<SweepBankDeviceMaps>();
    res->device = device;
    res->n_b = n_b;
    res->n_cells = kept_cells;
    res->fine_stride = fine_stride;
    res->fine_offset = skip_cells * cell_samples;
    res->fine = DeviceBuffer<float>(n_points);
    res->cell_mean = DeviceBuffer<float>(static_cast<std::size_t>(n_b * kept_cells));
    cuda_check(cudaMemcpy(res->fine.data(), d_fine, n_points * sizeof(float), cudaMemcpyDeviceToDevice),
               "copy device fine map");
    cuda_check(cudaMemcpy(res->cell_mean.data(), d_kept_cells,
                          static_cast<std::size_t>(n_b * kept_cells) * sizeof(float), cudaMemcpyDeviceToDevice),
               "copy device cell mean");
  }
  host_cells.resize(n_total_cells);
  cuda_check(cudaMemcpy(host_cells.data(), d_full_cells, n_total_cells * sizeof(float), cudaMemcpyDeviceToHost),
             "download cell powers");
  return res;
}

void download_device_maps_fine(const SweepBankDeviceMaps& dm, std::vector<float>& host_kept_fine) {
  if (dm.fine.data() == nullptr || dm.n_b <= 0 || dm.fine_stride <= dm.fine_offset) {
    host_kept_fine.clear();
    return;
  }
  cuda_check(cudaSetDevice(dm.device), "select device");
  const auto n_cols = static_cast<std::size_t>(dm.fine_stride - dm.fine_offset);
  host_kept_fine.resize(static_cast<std::size_t>(dm.n_b) * n_cols);
  if (dm.fine_offset == 0) {
    cuda_check(cudaMemcpy(host_kept_fine.data(), dm.fine.data(), host_kept_fine.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "download fine map");
  } else {
    cuda_check(cudaMemcpy2D(host_kept_fine.data(), n_cols * sizeof(float), dm.fine.data() + dm.fine_offset,
                            static_cast<std::size_t>(dm.fine_stride) * sizeof(float), n_cols * sizeof(float),
                            static_cast<std::size_t>(dm.n_b), cudaMemcpyDeviceToHost),
               "download kept fine map");
  }
}

DeviceTensorView device_maps_fine_dlpack(const std::shared_ptr<SweepBankDeviceMaps>& dm) {
  if (!dm || dm->fine.data() == nullptr || dm->n_b <= 0 || dm->n_cells <= 0 ||
      dm->fine_stride <= dm->fine_offset) {
    throw std::runtime_error("LiveChain::fine_power_dlpack: no device fine power map available");
  }
  const std::int64_t n_cols = dm->fine_stride - dm->fine_offset;
  return DeviceTensorView(static_cast<void*>(dm->fine.data() + dm->fine_offset),
                          DLDevice{kDLCUDA, dm->device},
                          DLDataType{static_cast<std::uint8_t>(kDLFloat), 32, 1},
                          {dm->n_b, n_cols}, {dm->fine_stride, 1}, dm);
}

}  // namespace sonar::live
