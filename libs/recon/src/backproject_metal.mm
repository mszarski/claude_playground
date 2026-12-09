#include "sonar/recon/metal_recon.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backproject_metal_shader_src.hpp"
#include "sonar/core/ds_float.hpp"
#include "sonar/core/metal_runtime.hpp"
#include "sonar/recon/metal_profile.hpp"

namespace sonar::recon {

float aperture_radius(const BpInputs& inputs);

namespace {

struct MetalBpGroup {
  DsBpGroup ds;
  float aperture;
  float speed;
  float turn_rate;
  float traj_allowance;
  std::int64_t first_record;
  std::int64_t n_records;
  std::int64_t sample_offset;
  std::int64_t n_samples;
  float tx_bx, tx_by, tx_bz;
  float tx_ax, tx_ay, tx_az;
  float tx_ex, tx_ey, tx_ez;
  float tx_bw_az;
  float tx_bw_el;
  float pad0;
};

struct MetalBpRecord {
  float dx, dy, dz;
  float bx, by, bz;
  float ax, ay, az;
  float ex, ey, ez;
  float bw_az;
  float bw_el;
  float weight;
  float pad0;
};

struct MetalCullParams {
  std::int64_t n_groups;
  std::int64_t rows;
  std::int64_t cols;
  std::int64_t block;
  std::int64_t blocks_r;
  std::int64_t blocks_c;
  float fov_factor;
  float aperture_radius;
  float extra_margin;
  float pad0;
};

struct MetalBpKernelParams {
  std::int64_t n_points;
  std::int64_t n_groups;
  std::int64_t grid_cols;
  std::int64_t blocks_c;
  std::int64_t n_blocks;
  std::int32_t cull_block;
  std::int32_t interp;
  std::int32_t stop_and_hop;
  std::int32_t directivity_weight;
  std::int32_t spreading;
  std::int32_t position_lookup;
  std::int32_t refraction;
  std::int32_t has_mask;
  std::int32_t has_weight_sum;
  std::int32_t incoherent;
  std::int32_t pad0;
  float fov_factor;
  float pad1;
  ds_float interface_z;
  ds_float sediment_speed;
  std::int32_t profile;
  float angle_margin;
  float ambiguity_du;     // sonar-v6rn: the along-track ambiguity weight (0: off)
  float ambiguity_level;
};

MetalBpGroup pack_group(const BpGroup& g) {
  MetalBpGroup m{};
  m.ds = pack_ds_group(g);  // metal_profile.hpp: the same packing the host emulation (debug_delays) uses

  m.aperture = g.aperture;
  m.speed = g.speed;
  m.turn_rate = g.turn_rate;
  m.traj_allowance = g.traj_allowance;
  m.first_record = g.first_record;
  m.n_records = g.n_records;
  m.sample_offset = g.sample_offset;
  m.n_samples = g.n_samples;
  m.tx_bx = g.tx_boresight.x;
  m.tx_by = g.tx_boresight.y;
  m.tx_bz = g.tx_boresight.z;
  m.tx_ax = g.tx_az.x;
  m.tx_ay = g.tx_az.y;
  m.tx_az = g.tx_az.z;
  m.tx_ex = g.tx_el.x;
  m.tx_ey = g.tx_el.y;
  m.tx_ez = g.tx_el.z;
  m.tx_bw_az = g.tx_bw_az;
  m.tx_bw_el = g.tx_bw_el;
  return m;
}

MetalBpRecord pack_record(const BpRecord& r) {
  MetalBpRecord m{};
  m.dx = r.d.x;
  m.dy = r.d.y;
  m.dz = r.d.z;
  m.bx = r.boresight.x;
  m.by = r.boresight.y;
  m.bz = r.boresight.z;
  m.ax = r.az.x;
  m.ay = r.az.y;
  m.az = r.az.z;
  m.ex = r.el.x;
  m.ey = r.el.y;
  m.ez = r.el.z;
  m.bw_az = r.bw_az;
  m.bw_el = r.bw_el;
  m.weight = r.weight;
  return m;
}

std::int64_t grid_blocks(std::int64_t n, std::int64_t block) {
  return (n + block - 1) / block;
}

}  // namespace

#if !SONAR_HAVE_CUDA
struct BpResident {
  int device = 0;
  SharedMetalBuffer groups;
  SharedMetalBuffer records;
  SharedMetalBuffer samples;
  SharedMetalBuffer sinc_table;
  SharedMetalBuffer traj_table;
  bool has_traj = false;
  std::size_t total_bytes = 0;
};
#endif

BpResident* bp_metal_resident_create(const BpInputs& inputs, const std::vector<float>& sinc_table, int device) {
#if !SONAR_HAVE_CUDA
  (void)metal_get_device(device);
  auto* r = new BpResident{};
  try {
    r->device = device;
    std::vector<MetalBpGroup> groups(inputs.groups.size());
    for (std::size_t i = 0; i < inputs.groups.size(); ++i) groups[i] = pack_group(inputs.groups[i]);
    std::vector<MetalBpRecord> records(inputs.records.size());
    for (std::size_t i = 0; i < inputs.records.size(); ++i) records[i] = pack_record(inputs.records[i]);

    const std::size_t g_bytes = groups.size() * sizeof(MetalBpGroup);
    const std::size_t r_bytes = records.size() * sizeof(MetalBpRecord);
    const std::size_t s_bytes = inputs.samples.size() * 2U * sizeof(float);
    const std::size_t t_bytes = sinc_table.size() * sizeof(float);

    r->groups = SharedMetalBuffer::wrap_or_upload(device, groups.data(), g_bytes);
    r->records = SharedMetalBuffer::wrap_or_upload(device, records.data(), r_bytes);
    r->samples = SharedMetalBuffer::wrap_or_upload(device, inputs.samples.data(), s_bytes);
    r->sinc_table = SharedMetalBuffer::wrap_or_upload(device, sinc_table.data(), t_bytes);
    r->total_bytes = g_bytes + r_bytes + s_bytes + t_bytes;

    if (!inputs.trajectory.empty()) {
      std::vector<DsTrajEntry> traj(inputs.trajectory.size());
      for (std::size_t i = 0; i < inputs.trajectory.size(); ++i) {
        traj[i] = {inputs.trajectory[i].x, inputs.trajectory[i].y, inputs.trajectory[i].z, 0.0f};
      }
      const std::size_t tr_bytes = traj.size() * sizeof(DsTrajEntry);
      r->traj_table = SharedMetalBuffer::wrap_or_upload(device, traj.data(), tr_bytes);
      r->has_traj = true;
      r->total_bytes += tr_bytes;
    } else {
      r->traj_table = SharedMetalBuffer::alloc(device, 16U, true);
    }
  } catch (...) {
    delete r;
    throw;
  }
  return r;
#else
  (void)inputs;
  (void)sinc_table;
  (void)device;
  return nullptr;
#endif
}

void bp_metal_resident_destroy(BpResident* resident) {
#if !SONAR_HAVE_CUDA
  delete resident;
#else
  (void)resident;
#endif
}

int bp_metal_resident_device(const BpResident* resident) {
#if !SONAR_HAVE_CUDA
  return resident != nullptr ? resident->device : 0;
#else
  (void)resident;
  return 0;
#endif
}

std::size_t bp_metal_resident_bytes(const BpResident* resident) {
#if !SONAR_HAVE_CUDA
  return resident != nullptr ? resident->total_bytes : 0U;
#else
  (void)resident;
  return 0U;
#endif
}

void backproject_metal(const BpInputs& inputs, const std::vector<Vec3d>& points,
                       const BpOptions& options, const std::vector<float>& sinc_table,
                       std::complex<float>* image, float* weight_sum,
                       BpStats* stats, const BpResident* resident) {
  if (points.empty() || inputs.groups.empty()) return;
  const int device = options.device;
  (void)metal_get_device(device);

  SharedMetalBuffer local_groups, local_records, local_samples, local_sinc, local_traj;
  id<MTLBuffer> h_groups = nil;
  id<MTLBuffer> h_records = nil;
  id<MTLBuffer> h_samples = nil;
  id<MTLBuffer> h_sinc = nil;
  id<MTLBuffer> h_traj = nil;
  bool has_traj = !inputs.trajectory.empty();

#if !SONAR_HAVE_CUDA
  if (resident != nullptr) {
    h_groups = resident->groups.handle();
    h_records = resident->records.handle();
    h_samples = resident->samples.handle();
    h_sinc = resident->sinc_table.handle();
    h_traj = resident->traj_table.handle();
    has_traj = resident->has_traj;
  }
#else
  (void)resident;
#endif

  if (h_groups == nil) {
    std::vector<MetalBpGroup> groups(inputs.groups.size());
    for (std::size_t i = 0; i < inputs.groups.size(); ++i) groups[i] = pack_group(inputs.groups[i]);
    std::vector<MetalBpRecord> records(inputs.records.size());
    for (std::size_t i = 0; i < inputs.records.size(); ++i) records[i] = pack_record(inputs.records[i]);

    local_groups = SharedMetalBuffer::wrap_or_upload(device, groups.data(), groups.size() * sizeof(MetalBpGroup));
    local_records = SharedMetalBuffer::wrap_or_upload(device, records.data(), records.size() * sizeof(MetalBpRecord));
    local_samples = SharedMetalBuffer::wrap_or_upload(device, inputs.samples.data(), inputs.samples.size() * 2U * sizeof(float));
    local_sinc = SharedMetalBuffer::wrap_or_upload(device, sinc_table.data(), sinc_table.size() * sizeof(float));
    if (!inputs.trajectory.empty()) {
      std::vector<DsTrajEntry> traj(inputs.trajectory.size());
      for (std::size_t i = 0; i < inputs.trajectory.size(); ++i) {
        traj[i] = {inputs.trajectory[i].x, inputs.trajectory[i].y, inputs.trajectory[i].z, 0.0f};
      }
      local_traj = SharedMetalBuffer::wrap_or_upload(device, traj.data(), traj.size() * sizeof(DsTrajEntry));
    } else {
      local_traj = SharedMetalBuffer::alloc(device, 16U, true);
    }
    h_groups = local_groups.handle();
    h_records = local_records.handle();
    h_samples = local_samples.handle();
    h_sinc = local_sinc.handle();
    h_traj = local_traj.handle();
  }

  std::vector<ds_vec3> m_points(points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    m_points[i] = ds_vec3_from_double(points[i]);
  }
  const std::size_t n_points = points.size();
  const std::size_t img_bytes = n_points * 2U * sizeof(float);
  const std::size_t w_bytes = n_points * sizeof(float);

  SharedMetalBuffer b_points = SharedMetalBuffer::wrap_or_upload(device, m_points.data(), n_points * sizeof(ds_vec3));
  SharedMetalBuffer b_image = SharedMetalBuffer::wrap_or_upload(device, image, img_bytes, true);
  SharedMetalBuffer b_wsum = weight_sum != nullptr
                                 ? SharedMetalBuffer::wrap_or_upload(device, weight_sum, w_bytes, true)
                                 : SharedMetalBuffer::alloc(device, 16U, true);

  SharedMetalBuffer b_mask;
  std::int64_t bc = 0, n_blocks = 0;
  const bool use_cull = options.cull_block > 0;
  if (use_cull) {
    const std::int64_t br = grid_blocks(options.grid_rows, options.cull_block);
    bc = grid_blocks(options.grid_cols, options.cull_block);
    n_blocks = br * bc;
    const auto n_groups = static_cast<std::int64_t>(inputs.groups.size());
    const auto total_mask = static_cast<std::size_t>(n_groups * n_blocks);
    b_mask = SharedMetalBuffer::alloc(device, total_mask, false);

    MetalCullParams cp{n_groups, options.grid_rows, options.grid_cols, options.cull_block,
                       br, bc, options.fov_factor, aperture_radius(inputs),
                       options.profile ? options.profile_table.angle_margin : 0.0F, 0.0F};
    SharedMetalBuffer b_cp = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
    id<MTLComputePipelineState> pso_cull = metal_get_pipeline(
        device, "recon_metal", metal_shaders::kReconMetalSource, "cull_points_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
      [enc setBuffer:h_groups offset:0 atIndex:1];
      [enc setBuffer:h_records offset:0 atIndex:2];
      [enc setBuffer:b_points.handle() offset:0 atIndex:3];
      [enc setBuffer:b_mask.handle() offset:0 atIndex:4];
      metal_encode_1d(enc, pso_cull, n_groups * n_blocks);
    });

    if (stats != nullptr) {
      const auto* mask_ptr = b_mask.as<unsigned char>();
      stats->ping_blocks_total = static_cast<std::int64_t>(total_mask);
      stats->ping_blocks_kept = 0;
      for (std::size_t i = 0; i < total_mask; ++i) stats->ping_blocks_kept += mask_ptr[i];
    }
  } else {
    b_mask = SharedMetalBuffer::alloc(device, 16U, true);
    if (stats != nullptr) *stats = BpStats{};
  }

  MetalBpKernelParams kp{};
  kp.n_points = static_cast<std::int64_t>(n_points);
  kp.n_groups = static_cast<std::int64_t>(inputs.groups.size());
  kp.grid_cols = options.grid_cols;
  kp.blocks_c = bc;
  kp.n_blocks = n_blocks;
  kp.cull_block = options.cull_block;
  kp.interp = static_cast<std::int32_t>(options.interp);
  kp.stop_and_hop = options.stop_and_hop ? 1 : 0;
  kp.directivity_weight = options.directivity_weight ? 1 : 0;
  kp.spreading = options.spreading;
  kp.position_lookup = has_traj ? static_cast<std::int32_t>(options.position_lookup) : 0;
  kp.refraction = options.refraction ? 1 : 0;
  kp.has_mask = use_cull ? 1 : 0;
  kp.has_weight_sum = weight_sum != nullptr ? 1 : 0;
  kp.incoherent = 0;
  kp.fov_factor = options.fov_factor;
  kp.interface_z = ds_from_double(options.interface_z);
  kp.sediment_speed = ds_from_double(options.sediment_speed);
  kp.profile = options.profile ? 1 : 0;
  kp.angle_margin = options.profile ? options.profile_table.angle_margin : 0.0F;
  kp.ambiguity_du = options.ambiguity_du;
  kp.ambiguity_level = options.ambiguity_level;

  // The sound-speed profile correction (sonar-cto5): its header as one constant buffer, its two float tables as they
  // are (uploaded for this call, as on CUDA). Without it, small placeholders keep every declared buffer bound.
  const DsProfileHeader prof_hdr = options.profile ? pack_profile_header(options.profile_table) : DsProfileHeader{};
  SharedMetalBuffer b_prof = SharedMetalBuffer::wrap_or_upload(device, &prof_hdr, sizeof(prof_hdr));
  SharedMetalBuffer b_prof_excess, b_prof_dsin;
  if (options.profile) {
    const BpProfileTable& pt = options.profile_table;
    const std::size_t nt = static_cast<std::size_t>(pt.n_zs) * static_cast<std::size_t>(pt.nz) *
                           static_cast<std::size_t>(pt.nr);
    b_prof_excess = SharedMetalBuffer::wrap_or_upload(device, pt.excess, nt * sizeof(float));
    b_prof_dsin = SharedMetalBuffer::wrap_or_upload(device, pt.dsin, nt * sizeof(float));
  } else {
    b_prof_excess = SharedMetalBuffer::alloc(device, 16U, true);
    b_prof_dsin = SharedMetalBuffer::alloc(device, 16U, true);
  }

  SharedMetalBuffer b_kp = SharedMetalBuffer::wrap_or_upload(device, &kp, sizeof(kp));
  id<MTLComputePipelineState> pso_bp = metal_get_pipeline(
      device, "recon_metal", metal_shaders::kReconMetalSource, "backproject_points_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_kp.handle() offset:0 atIndex:0];
    [enc setBuffer:h_groups offset:0 atIndex:1];
    [enc setBuffer:h_records offset:0 atIndex:2];
    [enc setBuffer:h_samples offset:0 atIndex:3];
    [enc setBuffer:b_points.handle() offset:0 atIndex:4];
    [enc setBuffer:h_sinc offset:0 atIndex:5];
    [enc setBuffer:h_traj offset:0 atIndex:6];
    [enc setBuffer:b_mask.handle() offset:0 atIndex:7];
    [enc setBuffer:b_image.handle() offset:0 atIndex:8];
    [enc setBuffer:b_wsum.handle() offset:0 atIndex:9];
    [enc setBuffer:b_prof.handle() offset:0 atIndex:10];
    [enc setBuffer:b_prof_excess.handle() offset:0 atIndex:11];
    [enc setBuffer:b_prof_dsin.handle() offset:0 atIndex:12];
    metal_encode_1d(enc, pso_bp, static_cast<std::int64_t>(n_points));
  });

  b_image.download(image, img_bytes);
  if (weight_sum != nullptr) {
    b_wsum.download(weight_sum, w_bytes);
  }
}

}  // namespace sonar::recon

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
