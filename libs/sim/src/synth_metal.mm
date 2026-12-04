#include "sonar/sim/metal_sim.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <cstddef>
#include <cstdint>
#include <vector>

#include "sonar/core/ds_float.hpp"
#include "sonar/core/metal_runtime.hpp"
#include "synth_metal_shader_src.hpp"

namespace sonar::sim {

namespace {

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
};

struct MetalSynthPath {
  ds_vec3 q;
  ds_vec3 q_velocity;
  ds_vec3 p;
  ds_vec3 p_velocity;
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
  std::int32_t hfm_reseed_interval;  // sonar-td8u; the slot of the former pad_end (same size and offset)
  // A steered transmit line (core/directivity.hpp line_directivity): its unit axis (world) and b.a; NaN x: none.
  float tx_line_x, tx_line_y, tx_line_z, tx_line_offset;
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
  return m;
}

MetalSynthPath pack_path(const SynthPath& p) {
  MetalSynthPath m{};
  m.q = ds_vec3_from_double(p.q);
  m.q_velocity = ds_vec3_from_double(p.q_velocity);
  m.p = ds_vec3_from_double(p.p);
  m.p_velocity = ds_vec3_from_double(p.p_velocity);
  m.amp_re = p.amp_re;
  m.amp_im = p.amp_im;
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

  std::vector<MetalSynthElement> m_rx(rx.size());
  for (std::size_t i = 0; i < rx.size(); ++i) m_rx[i] = pack_element(rx[i]);

  std::vector<MetalSynthPath> m_paths(paths.size());
  for (std::size_t i = 0; i < paths.size(); ++i) m_paths[i] = pack_path(paths[i]);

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
  SharedMetalBuffer b_env = env_f32.empty()
                                ? SharedMetalBuffer::alloc(device, 16U, true)
                                : SharedMetalBuffer::wrap_or_upload(device, env_f32.data(), env_f32.size() * sizeof(float));
  SharedMetalBuffer b_out = SharedMetalBuffer::wrap_or_upload(device, out, out_bytes, true);

  id<MTLComputePipelineState> pso = metal_get_pipeline(
      device, "synth_metal", metal_shaders::kSynthMetalSource, "synth_pairs_kernel");

  const std::int64_t total_pairs = mp.n_channels * mp.n_paths;
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_params.handle() offset:0 atIndex:0];
    [enc setBuffer:b_rx.handle() offset:0 atIndex:1];
    [enc setBuffer:b_paths.handle() offset:0 atIndex:2];
    [enc setBuffer:b_env.handle() offset:0 atIndex:3];
    [enc setBuffer:b_out.handle() offset:0 atIndex:4];
    metal_encode_1d(enc, pso, total_pairs);
  });

  b_out.download(out, out_bytes);
}

}  // namespace sonar::sim

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
