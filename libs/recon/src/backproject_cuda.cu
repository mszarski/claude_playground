// CUDA backend of the backprojection kernel. Same kernel body as the host backend.
#include <complex>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "sonar/core/allocator.hpp"
#include "sonar/core/cuda_graph.hpp"
#include "sonar/core/parallel_cuda.hpp"
#include "sonar/recon/backproject_kernel.hpp"

namespace sonar::recon {

float aperture_radius(const BpInputs& inputs);
void launch_on_device_stream(const BpKernel& kernel, std::int64_t n_points, cudaStream_t stream);

namespace {

/// Upload `count` items into a block taken from the slab.
template <typename T>
T* slab_upload(SlabAllocator& slab, const T* host, std::size_t count) {
  T* dev = slab.allocate_array<T>(count);
  if (count > 0) {
    cuda_check(cudaMemcpy(dev, host, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  return dev;
}

/// Slab bytes of the per-collection inputs.
std::size_t collection_bytes(const BpInputs& inputs, std::size_t table_size, std::size_t alignment) {
  std::size_t n = 0;
  n += align_up(inputs.groups.size() * sizeof(BpGroup), alignment);
  n += align_up(inputs.records.size() * sizeof(BpRecord), alignment);
  n += align_up(inputs.samples.size() * 2 * sizeof(float), alignment);
  n += align_up(table_size * sizeof(float), alignment);
  return n;
}

std::uint32_t bit_u32(float v) {
  std::uint32_t out = 0;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

std::uint64_t bit_u64(double v) {
  std::uint64_t out = 0;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

/// FNV-1a over a sound-speed profile table's scalars and knots, member by member (no padding bytes): with the device
/// addresses of its two tables in BpGraphKey, a captured graph is replayed only for the same table geometry and
/// profile; the tables' contents are copied into the same device blocks before every replay (ours).
void fnv(std::uint64_t& h, const void* p, std::size_t n) {
  const auto* b = static_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

std::uint64_t profile_key(const BpOptions& o) {
  if (!o.profile) return 0;
  const BpProfileTable& t = o.profile_table;
  std::uint64_t h = 1469598103934665603ULL;
  const std::int32_t ints[5] = {t.n_zs, t.nz, t.nr, t.n_knots, t.zs_exact};
  const double steps[7] = {t.zs0, t.dzs, t.z0, t.dz, t.r0, t.dr, t.c_ref};
  fnv(h, ints, sizeof(ints));
  fnv(h, steps, sizeof(steps));
  fnv(h, &t.angle_margin, sizeof(t.angle_margin));
  fnv(h, t.knot_z, sizeof(t.knot_z));
  fnv(h, t.knot_c, sizeof(t.knot_c));
  fnv(h, t.zs_nodes, sizeof(t.zs_nodes));
  return h | 1ULL;  // never 0 (0 means no profile)
}

// Capture key for steady-state CUDA Graph replay (CUDA Runtime Stream Capture API, `confirmed`).
// Our design (`ours`): capture once, replay while device pointers, shapes and options are unchanged,
// re-capture when `BpGraphKey` differs. Related idea: NVIDIA/cuRF v0.1.0 (Apache-2.0), read at README /
// architecture-document level only (docs/OPEN_SOURCE.md 3.15); no cuRF code copied.
struct BpGraphKey {
  std::uintptr_t d_groups = 0;
  std::uintptr_t d_records = 0;
  std::uintptr_t d_samples = 0;
  std::uintptr_t d_points = 0;
  std::uintptr_t d_table = 0;
  std::uintptr_t d_image = 0;
  std::uintptr_t d_wsum = 0;
  std::uintptr_t d_mask = 0;
  std::uintptr_t d_traj_table = 0;
  std::uint64_t traj_texture = 0;
  std::size_t n_groups = 0;
  std::size_t n_records = 0;
  std::size_t n_samples = 0;
  std::size_t n_points = 0;
  std::int32_t interp = 0;
  std::uint8_t stop_and_hop = 0;
  std::uint8_t directivity_weight = 0;
  std::uint8_t refraction = 0;
  std::int32_t spreading = 0;
  std::int32_t position_lookup = 0;
  std::uint32_t fov_bits = 0;
  std::uint32_t ambiguity_du_bits = 0;     ///< sonar-v6rn: the along-track ambiguity weight
  std::uint32_t ambiguity_level_bits = 0;
  std::uint32_t aperture_bits = 0;
  std::uint64_t interface_z_bits = 0;
  std::uint64_t sediment_speed_bits = 0;
  std::int32_t cull_block = 0;
  std::int64_t grid_rows = 0;
  std::int64_t grid_cols = 0;
  std::uint64_t profile = 0;          ///< profile_key: 0 without the sound-speed profile correction
  std::uintptr_t d_prof_excess = 0;   ///< its tables' device blocks
  std::uintptr_t d_prof_dsin = 0;

  bool operator==(const BpGraphKey& o) const {
    return d_groups == o.d_groups && d_records == o.d_records && d_samples == o.d_samples &&
           d_points == o.d_points && d_table == o.d_table && d_image == o.d_image &&
           d_wsum == o.d_wsum && d_mask == o.d_mask && d_traj_table == o.d_traj_table &&
           traj_texture == o.traj_texture && n_groups == o.n_groups && n_records == o.n_records &&
           n_samples == o.n_samples && n_points == o.n_points && interp == o.interp &&
           stop_and_hop == o.stop_and_hop && directivity_weight == o.directivity_weight &&
           refraction == o.refraction && spreading == o.spreading &&
           position_lookup == o.position_lookup && fov_bits == o.fov_bits &&
           ambiguity_du_bits == o.ambiguity_du_bits && ambiguity_level_bits == o.ambiguity_level_bits &&
           aperture_bits == o.aperture_bits && interface_z_bits == o.interface_z_bits &&
           sediment_speed_bits == o.sediment_speed_bits && cull_block == o.cull_block &&
           grid_rows == o.grid_rows && grid_cols == o.grid_cols && profile == o.profile &&
           d_prof_excess == o.d_prof_excess && d_prof_dsin == o.d_prof_dsin;
  }
};

void build_traj_texture(const BpInputs& inputs, cudaArray_t& traj_array, cudaTextureObject_t& traj_texture) {
  std::size_t width = 1;
  for (const BpGroup& g : inputs.groups) {
    if (static_cast<std::size_t>(g.traj_count) > width) width = static_cast<std::size_t>(g.traj_count);
  }
  const std::size_t height = inputs.groups.size();
  std::vector<float> texels(width * height * 4, 0.0F);
  for (std::size_t ig = 0; ig < height; ++ig) {
    const BpGroup& g = inputs.groups[ig];
    for (std::int32_t c = 0; c < g.traj_count; ++c) {
      const Vec3f& v = inputs.trajectory[static_cast<std::size_t>(g.traj_offset + c)];
      float* t = texels.data() + (ig * width + static_cast<std::size_t>(c)) * 4;
      t[0] = v.x;
      t[1] = v.y;
      t[2] = v.z;
    }
  }
  const cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
  cuda_check(cudaMallocArray(&traj_array, &desc, width, height), "allocate trajectory texture");
  cuda_check(cudaMemcpy2DToArray(traj_array, 0, 0, texels.data(), width * 4 * sizeof(float),
                                 width * 4 * sizeof(float), height, cudaMemcpyHostToDevice),
             "upload trajectory texture");
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = traj_array;
  cudaTextureDesc tex{};
  tex.addressMode[0] = cudaAddressModeClamp;
  tex.addressMode[1] = cudaAddressModeClamp;
  tex.filterMode = cudaFilterModeLinear;   // the hardware interpolation the paper uses
  tex.readMode = cudaReadModeElementType;
  tex.normalizedCoords = 0;
  cuda_check(cudaCreateTextureObject(&traj_texture, &res, &tex, nullptr), "create trajectory texture");
}

}  // namespace

/// The per-collection inputs on one device, in a slab of their own.
struct BpResident {
  explicit BpResident(int dev) : device(dev), slab(Backend::Cuda), work_slab(Backend::Cuda) {}
  int device;
  SlabAllocator slab;
  BpGroup* groups = nullptr;
  BpRecord* records = nullptr;
  float* samples = nullptr;
  float* table = nullptr;
  std::size_t max_groups = 0;
  std::size_t max_records = 0;
  std::size_t max_samples = 0;

  mutable std::mutex work_mutex;
  SlabAllocator work_slab;
  cudaArray_t cached_traj_array = nullptr;
  cudaTextureObject_t cached_traj_texture = 0;
  CudaGraphRunner<BpGraphKey> graph_runner;

  void free_cached_texture() noexcept {
    if (cached_traj_texture != 0) {
      cudaDestroyTextureObject(cached_traj_texture);
      cached_traj_texture = 0;
    }
    if (cached_traj_array != nullptr) {
      cudaFreeArray(cached_traj_array);
      cached_traj_array = nullptr;
    }
  }
};

BpResident* bp_resident_create(const BpInputs& inputs, const std::vector<float>& sinc_table, int device) {
  cuda_check(cudaSetDevice(device), "select device");
  auto* r = new BpResident(device);
  try {
    r->slab.reserve(collection_bytes(inputs, sinc_table.size(), r->slab.alignment()));
    r->slab.commit();
    r->groups = slab_upload(r->slab, inputs.groups.data(), inputs.groups.size());
    r->records = slab_upload(r->slab, inputs.records.data(), inputs.records.size());
    r->samples = slab_upload(r->slab, reinterpret_cast<const float*>(inputs.samples.data()),
                             2 * inputs.samples.size());
    r->table = slab_upload(r->slab, sinc_table.data(), sinc_table.size());
    r->max_groups = inputs.groups.size();
    r->max_records = inputs.records.size();
    r->max_samples = inputs.samples.size();
  } catch (...) {
    delete r;
    throw;
  }
  return r;
}

void bp_resident_destroy(BpResident* resident) {
  if (resident == nullptr) return;
  cudaSetDevice(resident->device);  // the slab must be freed on the device that holds it
  resident->free_cached_texture();
  resident->graph_runner.reset();
  delete resident;
}

void bp_resident_update(BpResident* r, const BpInputs& inputs, const std::vector<float>& sinc_table) {
  if (r == nullptr) return;
  const std::lock_guard<std::mutex> lock(r->work_mutex);
  cuda_check(cudaSetDevice(r->device), "select device");
  r->free_cached_texture();
  if (inputs.groups.size() <= r->max_groups && inputs.records.size() <= r->max_records &&
      inputs.samples.size() <= r->max_samples) {
    if (!inputs.groups.empty()) {
      cuda_check(cudaMemcpy(r->groups, inputs.groups.data(), inputs.groups.size() * sizeof(BpGroup),
                            cudaMemcpyHostToDevice),
                 "update groups");
    }
    if (!inputs.records.empty()) {
      cuda_check(cudaMemcpy(r->records, inputs.records.data(), inputs.records.size() * sizeof(BpRecord),
                            cudaMemcpyHostToDevice),
                 "update records");
    }
    if (!inputs.samples.empty()) {
      cuda_check(cudaMemcpy(r->samples, reinterpret_cast<const float*>(inputs.samples.data()),
                            2 * inputs.samples.size() * sizeof(float), cudaMemcpyHostToDevice),
                 "update samples");
    }
    return;
  }
  r->graph_runner.invalidate();
  r->slab.release();
  r->slab.reserve(collection_bytes(inputs, sinc_table.size(), r->slab.alignment()));
  r->slab.commit();
  r->groups = slab_upload(r->slab, inputs.groups.data(), inputs.groups.size());
  r->records = slab_upload(r->slab, inputs.records.data(), inputs.records.size());
  r->samples = slab_upload(r->slab, reinterpret_cast<const float*>(inputs.samples.data()),
                           2 * inputs.samples.size());
  r->table = slab_upload(r->slab, sinc_table.data(), sinc_table.size());
  r->max_groups = inputs.groups.size();
  r->max_records = inputs.records.size();
  r->max_samples = inputs.samples.size();
}

int bp_resident_device(const BpResident* resident) { return resident->device; }
std::size_t bp_resident_bytes(const BpResident* resident) {
  return resident->slab.capacity() + resident->work_slab.capacity();
}
void* bp_resident_samples_ptr(const BpResident* resident) { return resident->samples; }
std::uint64_t bp_resident_graph_launches(const BpResident* resident) {
  const std::lock_guard<std::mutex> lock(resident->work_mutex);
  return resident->graph_runner.graph_launches();
}
std::uint64_t bp_resident_graph_captures(const BpResident* resident) {
  const std::lock_guard<std::mutex> lock(resident->work_mutex);
  return resident->graph_runner.captures();
}

/// Slab bytes one backprojection call needs. This is the stage's memory report. With the
/// collection already resident on the device, only the per-call arrays count.
std::size_t backproject_memory_required(const BpInputs& inputs, std::size_t n_points,
                                        const BpOptions& options, bool with_weight_sum,
                                        std::size_t alignment, bool resident = false) {
  std::size_t n = 0;
  if (!resident) {
    n += collection_bytes(inputs, static_cast<std::size_t>((kSincPhases + 1) * kSincTaps), alignment);
  }
  n += align_up(n_points * sizeof(Vec3d), alignment);
  n += align_up(n_points * 2 * sizeof(float), alignment);
  if (options.position_lookup == PositionLookup::SoftwareTable) {
    n += align_up(inputs.trajectory.size() * sizeof(Vec3f), alignment);
  }
  if (with_weight_sum) n += align_up(n_points * sizeof(float), alignment);
  if (options.profile) {  // the sound-speed profile's two tables (sonar-xp9i phase 2)
    const BpProfileTable& p = options.profile_table;
    const auto nt = static_cast<std::size_t>(p.n_zs) * static_cast<std::size_t>(p.nz) * static_cast<std::size_t>(p.nr);
    n += 2 * align_up(nt * sizeof(float), alignment);
  }
  if (options.cull_block > 0) {
    const std::int64_t blocks = block_count(options.grid_rows, options.cull_block) *
                                block_count(options.grid_cols, options.cull_block);
    n += align_up(inputs.groups.size() * static_cast<std::size_t>(blocks), alignment);
  }
  return n;
}

void backproject_cuda(const BpInputs& inputs, const std::vector<Vec3d>& points,
                      const BpOptions& options, const std::vector<float>& sinc_table,
                      std::complex<float>* image, float* weight_sum, BpStats* stats,
                      BpResident* resident) {
  cuda_check(cudaSetDevice(options.device), "select device");
  const std::size_t n_points = points.size();

  if (options.cuda_graph && resident != nullptr) {
    const std::lock_guard<std::mutex> lock(resident->work_mutex);
    const std::size_t req = backproject_memory_required(inputs, n_points, options, weight_sum != nullptr,
                                                        resident->work_slab.alignment(), true);
    if (!resident->work_slab.committed() || resident->work_slab.capacity() < req) {
      resident->graph_runner.invalidate();
      resident->work_slab.release();
      resident->work_slab.reserve(req);
      resident->work_slab.commit();
    } else {
      resident->work_slab.reset();
    }
    auto* d_points = resident->work_slab.allocate_array<Vec3d>(n_points);
    auto* d_image = resident->work_slab.allocate_array<float>(2 * n_points);
    float* d_wsum = weight_sum != nullptr ? resident->work_slab.allocate_array<float>(n_points) : nullptr;
    Vec3f* d_traj = nullptr;
    if (!inputs.trajectory.empty() && options.position_lookup == PositionLookup::SoftwareTable) {
      d_traj = resident->work_slab.allocate_array<Vec3f>(inputs.trajectory.size());
    }
    std::int64_t br = 0, bc = 0;
    const auto n_groups = static_cast<std::int64_t>(inputs.groups.size());
    std::size_t n_mask = 0;
    unsigned char* d_mask = nullptr;
    if (options.cull_block > 0) {
      br = block_count(options.grid_rows, options.cull_block);
      bc = block_count(options.grid_cols, options.cull_block);
      n_mask = static_cast<std::size_t>(n_groups * br * bc);
      d_mask = resident->work_slab.allocate_array<unsigned char>(n_mask);
    }
    // The profile's tables (opt-in): fresh blocks of the work slab, refilled before every replay (sonar-cto5).
    BpOptions graph_options = options;
    float* d_prof_excess = nullptr;
    float* d_prof_dsin = nullptr;
    std::size_t n_prof = 0;
    if (options.profile) {
      const BpProfileTable& pt = options.profile_table;
      n_prof = static_cast<std::size_t>(pt.n_zs) * static_cast<std::size_t>(pt.nz) * static_cast<std::size_t>(pt.nr);
      d_prof_excess = resident->work_slab.allocate_array<float>(n_prof);
      d_prof_dsin = resident->work_slab.allocate_array<float>(n_prof);
      graph_options.profile_table.excess = d_prof_excess;
      graph_options.profile_table.dsin = d_prof_dsin;
    }

    cudaStream_t stream = resident->graph_runner.ensure_stream(options.device);
    cuda_check(cudaMemcpyAsync(d_points, points.data(), n_points * sizeof(Vec3d), cudaMemcpyHostToDevice, stream),
               "upload points");
    cuda_check(cudaMemcpyAsync(d_image, reinterpret_cast<const float*>(image), 2 * n_points * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
               "upload image");
    if (d_wsum != nullptr) {
      cuda_check(cudaMemcpyAsync(d_wsum, weight_sum, n_points * sizeof(float), cudaMemcpyHostToDevice, stream),
                 "upload weights");
    }
    if (d_traj != nullptr) {
      cuda_check(cudaMemcpyAsync(d_traj, inputs.trajectory.data(), inputs.trajectory.size() * sizeof(Vec3f),
                                 cudaMemcpyHostToDevice, stream),
                 "upload trajectory");
    }
    if (n_prof > 0) {
      cuda_check(cudaMemcpyAsync(d_prof_excess, options.profile_table.excess, n_prof * sizeof(float),
                                 cudaMemcpyHostToDevice, stream),
                 "upload profile excess");
      cuda_check(cudaMemcpyAsync(d_prof_dsin, options.profile_table.dsin, n_prof * sizeof(float),
                                 cudaMemcpyHostToDevice, stream),
                 "upload profile dsin");
    }
    cuda_check(cudaStreamSynchronize(stream), "sync uploads before graph");

    BpKernel k{resident->groups, resident->records, resident->samples, d_points, resident->table,
               d_image, d_wsum, n_groups, graph_options, d_mask, TrajectoryAccess{}, bc, br * bc};
    if (!inputs.trajectory.empty() && options.position_lookup != PositionLookup::Analytic) {
      k.traj.mode = options.position_lookup;
      if (options.position_lookup == PositionLookup::SoftwareTable) {
        k.traj.table = d_traj;
      } else {
        if (resident->cached_traj_texture == 0) {
          build_traj_texture(inputs, resident->cached_traj_array, resident->cached_traj_texture);
        }
        k.traj.texture = resident->cached_traj_texture;
      }
    }

    const float ap_rad = options.cull_block > 0 ? aperture_radius(inputs) : 0.0F;
    BpGraphKey key;
    key.d_groups = reinterpret_cast<std::uintptr_t>(resident->groups);
    key.d_records = reinterpret_cast<std::uintptr_t>(resident->records);
    key.d_samples = reinterpret_cast<std::uintptr_t>(resident->samples);
    key.d_points = reinterpret_cast<std::uintptr_t>(d_points);
    key.d_table = reinterpret_cast<std::uintptr_t>(resident->table);
    key.d_image = reinterpret_cast<std::uintptr_t>(d_image);
    key.d_wsum = reinterpret_cast<std::uintptr_t>(d_wsum);
    key.d_mask = reinterpret_cast<std::uintptr_t>(d_mask);
    key.d_traj_table = reinterpret_cast<std::uintptr_t>(d_traj);
    key.traj_texture = static_cast<std::uint64_t>(k.traj.texture);
    key.n_groups = inputs.groups.size();
    key.n_records = inputs.records.size();
    key.n_samples = inputs.samples.size();
    key.n_points = n_points;
    key.interp = static_cast<std::int32_t>(options.interp);
    key.stop_and_hop = options.stop_and_hop ? 1U : 0U;
    key.directivity_weight = options.directivity_weight ? 1U : 0U;
    key.refraction = options.refraction ? 1U : 0U;
    key.spreading = options.spreading;
    key.position_lookup = static_cast<std::int32_t>(k.traj.mode);
    key.fov_bits = bit_u32(options.fov_factor);
    key.ambiguity_du_bits = bit_u32(options.ambiguity_du);
    key.ambiguity_level_bits = bit_u32(options.ambiguity_level);
    key.aperture_bits = bit_u32(ap_rad);
    key.interface_z_bits = bit_u64(options.interface_z);
    key.sediment_speed_bits = bit_u64(options.sediment_speed);
    key.cull_block = options.cull_block;
    key.grid_rows = options.grid_rows;
    key.grid_cols = options.grid_cols;
    key.profile = profile_key(options);
    key.d_prof_excess = reinterpret_cast<std::uintptr_t>(d_prof_excess);
    key.d_prof_dsin = reinterpret_cast<std::uintptr_t>(d_prof_dsin);

    resident->graph_runner.run(options.device, key, [&](cudaStream_t s) {
      if (options.cull_block > 0) {
        const CullKernel ck{resident->groups, resident->records, d_points, d_mask,
                            options.grid_rows, options.grid_cols, options.cull_block,
                            br, bc, options.fov_factor, ap_rad,
                            options.profile ? options.profile_table.angle_margin : 0.0F};
        parallel_for_cuda_async(n_groups * br * bc, ck, s);
      }
      launch_on_device_stream(k, static_cast<std::int64_t>(n_points), s);
    });

    if (options.cull_block > 0 && stats != nullptr) {
      std::vector<unsigned char> host_mask(n_mask);
      cuda_check(cudaMemcpy(host_mask.data(), d_mask, n_mask, cudaMemcpyDeviceToHost), "download mask");
      stats->ping_blocks_total = static_cast<std::int64_t>(n_mask);
      stats->ping_blocks_kept = 0;
      for (unsigned char m : host_mask) stats->ping_blocks_kept += m;
    } else if (stats != nullptr) {
      *stats = BpStats{};
    }
    cuda_check(cudaMemcpy(image, d_image, 2 * n_points * sizeof(float), cudaMemcpyDeviceToHost),
               "download image");
    if (weight_sum != nullptr) {
      cuda_check(cudaMemcpy(weight_sum, d_wsum, n_points * sizeof(float), cudaMemcpyDeviceToHost),
                 "download weights");
    }
    return;
  }

  // One device allocation for the whole call (ASASIN Sec. II-C).
  SlabAllocator slab(Backend::Cuda);
  slab.reserve(backproject_memory_required(inputs, n_points, options, weight_sum != nullptr,
                                           slab.alignment(), resident != nullptr));
  slab.commit();
  const BpGroup* d_groups;
  const BpRecord* d_records;
  const float* d_samples;
  const float* d_table;
  if (resident != nullptr) {
    d_groups = resident->groups;
    d_records = resident->records;
    d_samples = resident->samples;
    d_table = resident->table;
  } else {
    d_groups = slab_upload(slab, inputs.groups.data(), inputs.groups.size());
    d_records = slab_upload(slab, inputs.records.data(), inputs.records.size());
    d_samples = slab_upload(slab, reinterpret_cast<const float*>(inputs.samples.data()),
                            2 * inputs.samples.size());
    d_table = slab_upload(slab, sinc_table.data(), sinc_table.size());
  }
  const Vec3d* d_points = slab_upload(slab, points.data(), n_points);
  // Upload the image: the kernel accumulates into what is already there.
  float* d_image = slab_upload(slab, reinterpret_cast<const float*>(image), 2 * n_points);
  float* d_wsum = weight_sum != nullptr ? slab_upload(slab, weight_sum, n_points) : nullptr;

  // The profile's tables (opt-in), uploaded for this call: the kernel reads them through its own options.
  BpOptions dev_options = options;
  if (options.profile) {
    const BpProfileTable& p = options.profile_table;
    const auto nt = static_cast<std::size_t>(p.n_zs) * static_cast<std::size_t>(p.nz) * static_cast<std::size_t>(p.nr);
    dev_options.profile_table.excess = slab_upload(slab, p.excess, nt);
    dev_options.profile_table.dsin = slab_upload(slab, p.dsin, nt);
  }
  BpKernel k{d_groups, d_records, d_samples, d_points, d_table, d_image, d_wsum,
             static_cast<std::int64_t>(inputs.groups.size()), dev_options, nullptr, TrajectoryAccess{},
             0, 0};
  // Trajectory residuals: a plain device table, or a texture with hardware filtering.
  cudaArray_t traj_array = nullptr;
  cudaTextureObject_t traj_texture = 0;
  if (!inputs.trajectory.empty() && options.position_lookup != PositionLookup::Analytic) {
    k.traj.mode = options.position_lookup;
    if (options.position_lookup == PositionLookup::SoftwareTable) {
      k.traj.table = slab_upload(slab, inputs.trajectory.data(), inputs.trajectory.size());
    } else {
      build_traj_texture(inputs, traj_array, traj_texture);
      k.traj.texture = traj_texture;
    }
  }

  // Coarse culling pass on the device, then the per-point kernel reads the mask.
  if (options.cull_block > 0) {
    const std::int64_t br = block_count(options.grid_rows, options.cull_block);
    const std::int64_t bc = block_count(options.grid_cols, options.cull_block);
    const auto n_groups = static_cast<std::int64_t>(inputs.groups.size());
    const auto n_mask = static_cast<std::size_t>(n_groups * br * bc);
    auto* d_mask = slab.allocate_array<unsigned char>(n_mask);
    const CullKernel ck{d_groups, d_records, d_points, d_mask, options.grid_rows, options.grid_cols,
                        options.cull_block, br, bc, options.fov_factor, aperture_radius(inputs),
                        options.profile ? options.profile_table.angle_margin : 0.0F};
    parallel_for_cuda(n_groups * br * bc, ck);
    k.mask = d_mask;
    k.blocks_c = bc;
    k.n_blocks = br * bc;
    if (stats != nullptr) {
      std::vector<unsigned char> host_mask(n_mask);
      cuda_check(cudaMemcpy(host_mask.data(), d_mask, n_mask, cudaMemcpyDeviceToHost), "download mask");
      stats->ping_blocks_total = static_cast<std::int64_t>(n_mask);
      stats->ping_blocks_kept = 0;
      for (unsigned char m : host_mask) stats->ping_blocks_kept += m;
    }
  } else if (stats != nullptr) {
    *stats = BpStats{};
  }
  parallel_for_cuda(static_cast<std::int64_t>(n_points), k);
  if (traj_texture != 0) cudaDestroyTextureObject(traj_texture);
  if (traj_array != nullptr) cudaFreeArray(traj_array);
  cuda_check(cudaMemcpy(image, d_image, 2 * n_points * sizeof(float), cudaMemcpyDeviceToHost),
             "download image");
  if (weight_sum != nullptr) {
    cuda_check(cudaMemcpy(weight_sum, d_wsum, n_points * sizeof(float), cudaMemcpyDeviceToHost),
               "download weights");
  }
}

void launch_on_device(const BpKernel& kernel, std::int64_t n_points) { parallel_for_cuda(n_points, kernel); }

void launch_on_device_stream(const BpKernel& kernel, std::int64_t n_points, cudaStream_t stream) {
  parallel_for_cuda_async(n_points, kernel, stream);
}

}  // namespace sonar::recon
