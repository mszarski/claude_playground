#include "sonar/sim/metal_sim.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <algorithm>
#include <cstdlib>
#include <string>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#include "sonar/core/ds_float.hpp"
#include "sonar/core/metal_runtime.hpp"
#include "synth_metal_shader_src.hpp"

namespace sonar::sim {

namespace {

constexpr std::int64_t kSynthMetalTileSamples = 512;
constexpr std::int64_t kSynthMetalMaxPairsPerBatch = 262144;
constexpr std::int64_t kSynthMetalMaxChannelSlab = 32768;

struct MetalSynthElement {
  ds_vec3 position;
  ds_vec3 velocity;
  float bx, by, bz;
  float ax, ay, az;
  float ex, ey, ez;
  float beamwidth_az;
  float beamwidth_el;
  ds_float clock_offset;
  ds_float clock_drift;
  ds_vec3 lever_arm;
};

struct MetalSynthPath {
  ds_vec3 q;
  ds_vec3 q_velocity;
  ds_vec3 p;
  ds_vec3 p_velocity;
  ds_vec3 q_accel;
  ds_vec3 p_accel;
  float amp_re;
  float amp_im;
};

struct MetalSynthParams {
  std::int32_t waveform_type;
  std::int32_t complex_baseband;
  std::int32_t spreading;
  std::int32_t arrival_passes_out;
  std::int32_t arrival_passes_back;
  std::int32_t n_bands;
  std::int64_t n_samples;
  std::int64_t n_fine;
  std::int64_t n_channels;
  std::int64_t n_paths;
  ds_float f_start;
  ds_float f_stop;
  ds_float duration;
  float window_alpha;
  float amplitude;
  ds_float sound_speed;
  ds_float sample_rate;
  ds_float start_time;
  ds_float center_frequency;
  ds_vec3 platform_acceleration;
  float absorption_f_min;
  float absorption_f_max;
  float absorption_db_per_m[kAbsorptionTableSize];
  MetalSynthElement tx;
  ds_float env_rate;
  ds_float env_offset;
  ds_float env_carrier;
  float knot_frequency[kMaxEnvelopeBands];
  std::int32_t hfm_reseed_interval;  // sonar-td8u
  // A steered transmit line (core/directivity.hpp line_directivity): its unit axis (world) and b.a; NaN x: none.
  float tx_line_x, tx_line_y, tx_line_z, tx_line_offset;
  std::int32_t n_trajectory;
  ds_float ping_time;
};

struct MetalSynthBatchParams {
  std::int64_t chan_offset;
  std::int64_t batch_chans;
  std::int64_t path_offset;
  std::int64_t batch_paths;
  std::int64_t n_tiles;
  std::int64_t n_seg;     // sonar-7n1z: path-order segments of a channel's active list (1: none)
  std::int64_t seg_len;   // active pairs a segment
  std::int64_t pad0;
};

struct MetalPreparedPair {
  ds_float t0;
  ds_float tm;
  ds_float t1;
  ds_float ua;
  ds_float ub;
  ds_float start;
  ds_float inv_fs;
  float a_re;
  float a_im;
  std::int64_t n_first;
  std::int64_t n_last;
  std::int32_t aux;
  std::int32_t pad0;
  float knot[kMaxEnvelopeBands];
  std::int32_t pad1;
};

MetalSynthElement pack_element(const SynthElement& e) {
  MetalSynthElement m{};
  m.position = ds_vec3_from_double(e.position);
  m.velocity = ds_vec3_from_double(e.velocity);
  m.bx = static_cast<float>(e.axes.boresight.x);
  m.by = static_cast<float>(e.axes.boresight.y);
  m.bz = static_cast<float>(e.axes.boresight.z);
  m.ax = static_cast<float>(e.axes.az.x);
  m.ay = static_cast<float>(e.axes.az.y);
  m.az = static_cast<float>(e.axes.az.z);
  m.ex = static_cast<float>(e.axes.el.x);
  m.ey = static_cast<float>(e.axes.el.y);
  m.ez = static_cast<float>(e.axes.el.z);
  m.beamwidth_az = static_cast<float>(e.beamwidth_az);
  m.beamwidth_el = static_cast<float>(e.beamwidth_el);
  m.clock_offset = ds_from_double(e.clock_offset);
  m.clock_drift = ds_from_double(e.clock_drift);
  m.lever_arm = ds_vec3_from_double(e.lever_arm);
  return m;
}

MetalSynthPath pack_path(const SynthPath& p) {
  MetalSynthPath m{};
  m.q = ds_vec3_from_double(p.q);
  m.q_velocity = ds_vec3_from_double(p.q_velocity);
  m.p = ds_vec3_from_double(p.p);
  m.p_velocity = ds_vec3_from_double(p.p_velocity);
  m.q_accel = ds_vec3_from_double(p.q_accel);
  m.p_accel = ds_vec3_from_double(p.p_accel);
  m.amp_re = p.amp_re;
  m.amp_im = p.amp_im;
  return m;
}

DsSynthTrajSample pack_traj(const SynthTrajSample& s) {
  DsSynthTrajSample m{};
  m.t = ds_from_double(s.t);
  m.position = ds_vec3_from_double(s.position);
  m.velocity = ds_vec3_from_double(s.velocity);
  m.rpy = ds_vec3_from_double(s.rpy);
  m.euler_rate = ds_vec3_from_double(s.euler_rate);
  return m;
}

}  // namespace

void synthesize_metal(const SynthParams& params, const std::vector<SynthElement>& rx,
                      const std::vector<SynthPath>& paths, float* out, int device) {
  if (params.n_samples <= 0 || rx.empty() || paths.empty()) return;

  MetalSynthParams mp{};
  mp.waveform_type = params.waveform.type;
  mp.complex_baseband = params.complex_baseband ? 1 : 0;
  mp.spreading = params.spreading ? 1 : 0;
  mp.arrival_passes_out = params.arrival_passes_out;
  mp.arrival_passes_back = params.arrival_passes_back;
  mp.n_bands = params.envelope.n_bands;
  mp.n_samples = params.n_samples;
  mp.n_fine = params.envelope.n_fine;
  mp.n_channels = static_cast<std::int64_t>(rx.size());
  mp.n_paths = static_cast<std::int64_t>(paths.size());
  mp.f_start = ds_from_double(params.waveform.f_start);
  mp.f_stop = ds_from_double(params.waveform.f_stop);
  mp.duration = ds_from_double(params.waveform.duration);
  mp.window_alpha = static_cast<float>(params.waveform.window_alpha);
  mp.amplitude = static_cast<float>(params.waveform.amplitude);
  mp.sound_speed = ds_from_double(params.sound_speed);
  mp.sample_rate = ds_from_double(params.sample_rate);
  mp.start_time = ds_from_double(params.start_time);
  mp.center_frequency = ds_from_double(params.center_frequency);
  mp.platform_acceleration = ds_vec3_from_double(params.platform_acceleration);
  mp.absorption_f_min = static_cast<float>(params.absorption_f_min);
  mp.absorption_f_max = static_cast<float>(params.absorption_f_max);
  for (int i = 0; i < kAbsorptionTableSize; ++i) {
    mp.absorption_db_per_m[i] = static_cast<float>(params.absorption_db_per_m[i]);
  }
  mp.tx = pack_element(params.tx);
  mp.tx_line_x = static_cast<float>(params.tx.line_axis.x);
  mp.tx_line_y = static_cast<float>(params.tx.line_axis.y);
  mp.tx_line_z = static_cast<float>(params.tx.line_axis.z);
  mp.tx_line_offset = static_cast<float>(params.tx.line_offset);
  mp.env_rate = ds_from_double(params.envelope.rate);
  mp.env_offset = ds_from_double(params.envelope.offset);
  mp.env_carrier = ds_from_double(params.envelope.carrier);
  for (int i = 0; i < kMaxEnvelopeBands; ++i) {
    mp.knot_frequency[i] = static_cast<float>(params.envelope.knot_frequency[i]);
  }
  mp.hfm_reseed_interval = params.hfm_reseed_interval;
  const bool use_traj = (params.trajectory != nullptr && params.n_trajectory >= 2);
  mp.n_trajectory = use_traj ? params.n_trajectory : 0;
  mp.ping_time = ds_from_double(params.ping_time);

  std::vector<MetalSynthElement> m_rx(rx.size());
  for (std::size_t i = 0; i < rx.size(); ++i) m_rx[i] = pack_element(rx[i]);

  std::vector<MetalSynthPath> m_paths(paths.size());
  for (std::size_t i = 0; i < paths.size(); ++i) m_paths[i] = pack_path(paths[i]);

  std::vector<DsSynthTrajSample> m_traj;
  if (use_traj) {
    m_traj.resize(static_cast<std::size_t>(params.n_trajectory));
    for (int i = 0; i < params.n_trajectory; ++i) {
      m_traj[static_cast<std::size_t>(i)] = pack_traj(params.trajectory[i]);
    }
  }

  std::vector<float> env_f32;
  if (params.waveform.type == 3 && params.envelope.data != nullptr) {
    const std::size_t n_floats = 2U * static_cast<std::size_t>(params.envelope.n_fine) *
                                 static_cast<std::size_t>(params.envelope.n_bands + 1);
    env_f32.resize(n_floats);
    for (std::size_t i = 0; i < n_floats; ++i) {
      env_f32[i] = static_cast<float>(params.envelope.data[i]);
    }
  }

  const std::size_t stride = params.complex_baseband ? 2U : 1U;
  const std::size_t out_bytes = rx.size() * static_cast<std::size_t>(params.n_samples) * stride * sizeof(float);

  SharedMetalBuffer b_params = SharedMetalBuffer::wrap_or_upload(device, &mp, sizeof(mp));
  SharedMetalBuffer b_rx = SharedMetalBuffer::wrap_or_upload(device, m_rx.data(), m_rx.size() * sizeof(MetalSynthElement));
  SharedMetalBuffer b_paths = SharedMetalBuffer::wrap_or_upload(device, m_paths.data(), m_paths.size() * sizeof(MetalSynthPath));
  SharedMetalBuffer b_traj = m_traj.empty()
                                 ? SharedMetalBuffer::alloc(device, sizeof(DsSynthTrajSample), true)
                                 : SharedMetalBuffer::wrap_or_upload(device, m_traj.data(), m_traj.size() * sizeof(DsSynthTrajSample));
  SharedMetalBuffer b_env = env_f32.empty()
                                ? SharedMetalBuffer::alloc(device, 16U, true)
                                : SharedMetalBuffer::wrap_or_upload(device, env_f32.data(), env_f32.size() * sizeof(float));
  SharedMetalBuffer b_out = SharedMetalBuffer::wrap_or_upload(device, out, out_bytes, true);

  const std::int64_t n_tiles = (mp.n_samples + kSynthMetalTileSamples - 1) / kSynthMetalTileSamples;
  const std::int64_t max_chan_slab = std::min(mp.n_channels, kSynthMetalMaxChannelSlab);
  std::int64_t chunk_paths = kSynthMetalMaxPairsPerBatch / max_chan_slab;
  if (chunk_paths < 1) chunk_paths = 1;
  if (chunk_paths > mp.n_paths) chunk_paths = mp.n_paths;

  const auto max_slab_pairs = static_cast<std::size_t>(max_chan_slab * chunk_paths);
  SharedMetalBuffer b_prepared = SharedMetalBuffer::alloc(device, max_slab_pairs * sizeof(MetalPreparedPair));
  SharedMetalBuffer b_active_flag = SharedMetalBuffer::alloc(device, max_slab_pairs * sizeof(std::uint8_t));
  SharedMetalBuffer b_active_idx = SharedMetalBuffer::alloc(device, max_slab_pairs * sizeof(std::int32_t));
  SharedMetalBuffer b_active_count = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(max_chan_slab) * sizeof(std::int32_t));

  id<MTLComputePipelineState> pso_prepare = metal_get_pipeline(
      device, "synth_metal", metal_shaders::kSynthMetalSource, "synth_prepare_pairs_kernel");
  id<MTLComputePipelineState> pso_compact = metal_get_pipeline(
      device, "synth_metal", metal_shaders::kSynthMetalSource, "synth_compact_pairs_kernel");
  // sonar-7n1z: the parallel Stage B by default; GPUSONAR_SYNTH_KERNEL=ordered keeps the one-pair-at-a-time kernel.
  const char* kernel_choice = std::getenv("GPUSONAR_SYNTH_KERNEL");
  const bool ordered = kernel_choice != nullptr && std::string(kernel_choice) == "ordered";
  // sonar-jc0k: the CUDA-only Stage B options (round 2 "fixed": 64-bit integer atomic adds, which MSL does not have,
  // MSL Specification 4.1 section 6.16.4.6: 64-bit atomics are min/max only; "lanes": measured slower on CUDA) have no
  // Metal version: say so once, loudly, and run the default.
  if (kernel_choice != nullptr && (std::string(kernel_choice) == "fixed" || std::string(kernel_choice) == "lanes")) {
    static std::once_flag warned;
    std::call_once(warned, [&] {
      std::fprintf(stderr, "gpusonar: GPUSONAR_SYNTH_KERNEL=%s has no Metal version; the Metal synthesis runs its "
                           "default Stage B (rows)\n", kernel_choice);
    });
  }
  id<MTLComputePipelineState> pso_accum = metal_get_pipeline(
      device, "synth_metal", metal_shaders::kSynthMetalSource, "synth_accumulate_tiles_kernel");
  id<MTLComputePipelineState> pso_par = metal_get_pipeline(
      device, "synth_metal", metal_shaders::kSynthMetalSource, "synth_accumulate_tiles_parallel_kernel");
  id<MTLComputePipelineState> pso_add = metal_get_pipeline(
      device, "synth_metal", metal_shaders::kSynthMetalSource, "synth_add_partials_kernel");
  // Segments: up to 512 threadgroups, a segment no shorter than 128 pairs, partial tiles within 512 MB. The active
  // counts stay on the device (one command buffer a batch), so segments are cut from the batch's path count.
  const std::int64_t base_groups = n_tiles * max_chan_slab;
  const std::int64_t per_seg_max = max_chan_slab * mp.n_samples * static_cast<std::int64_t>(stride);
  std::int64_t n_seg = 1;
  if (!ordered && base_groups < 512) {
    n_seg = (512 + base_groups - 1) / base_groups;
    n_seg = std::min(n_seg, (chunk_paths + 127) / 128);
    n_seg = std::min<std::int64_t>(n_seg, 64);
    n_seg = std::min<std::int64_t>(n_seg, std::max<std::int64_t>(1, (std::int64_t{512} << 20) / (4 * per_seg_max)));
    n_seg = std::max<std::int64_t>(n_seg, 1);
  }
  SharedMetalBuffer b_partial = SharedMetalBuffer::alloc(
      device, n_seg > 1 ? static_cast<std::size_t>(n_seg * per_seg_max) * sizeof(float) : 16U);

  for (std::int64_t chan_off = 0; chan_off < mp.n_channels; chan_off += max_chan_slab) {
    const std::int64_t batch_chans = std::min(max_chan_slab, mp.n_channels - chan_off);
    for (std::int64_t path_off = 0; path_off < mp.n_paths; path_off += chunk_paths) {
      const std::int64_t batch_paths = std::min(chunk_paths, mp.n_paths - path_off);
      MetalSynthBatchParams bp{};
      bp.chan_offset = chan_off;
      bp.batch_chans = batch_chans;
      bp.path_offset = path_off;
      bp.batch_paths = batch_paths;
      bp.n_tiles = n_tiles;
      bp.n_seg = n_seg;
      bp.seg_len = (batch_paths + n_seg - 1) / n_seg;
      bp.pad0 = 0;
      SharedMetalBuffer b_batch = SharedMetalBuffer::wrap_or_upload(device, &bp, sizeof(bp));

      const std::int64_t total_pairs = batch_chans * batch_paths;
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_params.handle() offset:0 atIndex:0];
        [enc setBuffer:b_batch.handle() offset:0 atIndex:1];
        [enc setBuffer:b_rx.handle() offset:0 atIndex:2];
        [enc setBuffer:b_paths.handle() offset:0 atIndex:3];
        [enc setBuffer:b_prepared.handle() offset:0 atIndex:4];
        [enc setBuffer:b_active_flag.handle() offset:0 atIndex:5];
        [enc setBuffer:b_traj.handle() offset:0 atIndex:6];
        metal_encode_1d(enc, pso_prepare, total_pairs);

        [enc setBuffer:b_batch.handle() offset:0 atIndex:0];
        [enc setBuffer:b_active_flag.handle() offset:0 atIndex:1];
        [enc setBuffer:b_active_idx.handle() offset:0 atIndex:2];
        [enc setBuffer:b_active_count.handle() offset:0 atIndex:3];
        [enc setComputePipelineState:pso_compact];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_chans), 1U, 1U)
            threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];

        [enc setBuffer:b_params.handle() offset:0 atIndex:0];
        [enc setBuffer:b_batch.handle() offset:0 atIndex:1];
        [enc setBuffer:b_prepared.handle() offset:0 atIndex:2];
        [enc setBuffer:b_active_idx.handle() offset:0 atIndex:3];
        [enc setBuffer:b_active_count.handle() offset:0 atIndex:4];
        [enc setBuffer:b_env.handle() offset:0 atIndex:5];
        [enc setBuffer:b_out.handle() offset:0 atIndex:6];
        if (ordered) {
          [enc setComputePipelineState:pso_accum];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_tiles), static_cast<NSUInteger>(batch_chans), 1U)
              threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
          return;
        }
        [enc setBuffer:b_partial.handle() offset:0 atIndex:7];
        [enc setComputePipelineState:pso_par];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_tiles), static_cast<NSUInteger>(batch_chans),
                                              static_cast<NSUInteger>(n_seg))
            threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
        if (n_seg > 1) {
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setBuffer:b_params.handle() offset:0 atIndex:0];
          [enc setBuffer:b_batch.handle() offset:0 atIndex:1];
          [enc setBuffer:b_partial.handle() offset:0 atIndex:2];
          [enc setBuffer:b_out.handle() offset:0 atIndex:3];
          metal_encode_1d(enc, pso_add, batch_chans * mp.n_samples * static_cast<std::int64_t>(stride));
        }
      });
    }
  }

  b_out.download(out, out_bytes);
}

}  // namespace sonar::sim

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
