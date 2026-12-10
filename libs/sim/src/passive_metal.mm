// Metal path of the one-way passive sources (sonar-jc0k; see passive_float.hpp and passive_metal.metal): the host
// builds the job (passive_stream.cpp), packs it into the kernel's double-single and float numbers
// (`passive_float_pack`, shared with the host emulation), the device forms each (channel, sample)'s sum over rays, the
// host adds it into the double record. Dispatched in slices of whole channels (at most kSliceSamples threads a command
// buffer) so one command buffer stays short. Never compiled or run on Apple hardware.
#include "sonar/sim/passive_stream.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "passive_metal_shader_src.hpp"
#include "sonar/core/metal_runtime.hpp"

namespace sonar::sim {

namespace {
constexpr std::int64_t kSliceSamples = std::int64_t{1} << 22;
}  // namespace

void passive_run_metal(const PassiveDeviceJob& job, double* out_real, std::complex<double>* out_complex, int device) {
  if (job.n <= 0 || job.n_ch <= 0 || job.n_paths <= 0) return;
  const PassiveFloatJob f = passive_float_pack(job);
  static_assert(sizeof(PassiveFloatParams) == 144, "PassiveFloatParams layout (MSL: long 8, int 4, ds_float 8)");
  SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device, &f.p, sizeof(f.p));
  SharedMetalBuffer b_knots = SharedMetalBuffer::wrap_or_upload(device, f.knots.data(), f.knots.size() * sizeof(ds_float));
  SharedMetalBuffer b_off = SharedMetalBuffer::wrap_or_upload(device, f.clock_offset.data(), f.clock_offset.size() * sizeof(ds_float));
  SharedMetalBuffer b_rate = SharedMetalBuffer::wrap_or_upload(device, f.inv_rate.data(), f.inv_rate.size() * sizeof(ds_float));
  SharedMetalBuffer b_delay = SharedMetalBuffer::wrap_or_upload(device, f.delay.data(), f.delay.size() * sizeof(ds_float));
  SharedMetalBuffer b_gain = SharedMetalBuffer::wrap_or_upload(device, f.gain.data(), f.gain.size() * sizeof(float));
  SharedMetalBuffer b_scale = SharedMetalBuffer::wrap_or_upload(device, f.tone_scale.data(), f.tone_scale.size() * sizeof(float));
  SharedMetalBuffer b_freq = SharedMetalBuffer::wrap_or_upload(device, f.tone_freq.data(), f.tone_freq.size() * sizeof(ds_float));
  SharedMetalBuffer b_phase = SharedMetalBuffer::wrap_or_upload(device, f.tone_phase_cycles.data(), f.tone_phase_cycles.size() * sizeof(float));
  SharedMetalBuffer b_amp = SharedMetalBuffer::wrap_or_upload(device, f.amp.data(), f.amp.size() * sizeof(float));
  SharedMetalBuffer b_series = SharedMetalBuffer::wrap_or_upload(device, f.series.data(), f.series.size() * sizeof(float));
  SharedMetalBuffer b_kaiser = SharedMetalBuffer::wrap_or_upload(device, f.kaiser.data(), f.kaiser.size() * sizeof(float));
  const std::int64_t ch_per_slice = std::max<std::int64_t>(1, kSliceSamples / job.n);
  const std::int64_t slice_len = std::min(job.n_ch, ch_per_slice) * job.n;
  SharedMetalBuffer b_out = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(2 * slice_len) * sizeof(float), true);
  id<MTLComputePipelineState> pso = metal_get_pipeline(device, "passive_metal", metal_shaders::kPassiveMetalSource,
                                                       "passive_sample_kernel");
  double* out = job.baseband ? reinterpret_cast<double*>(out_complex) : out_real;
  for (std::int64_t c0 = 0; c0 < job.n_ch; c0 += ch_per_slice) {
    const std::int64_t c1 = std::min(job.n_ch, c0 + ch_per_slice);
    std::int64_t base = c0 * job.n;
    std::int64_t count = (c1 - c0) * job.n;
    SharedMetalBuffer b_base = SharedMetalBuffer::wrap_or_upload(device, &base, sizeof(base));
    SharedMetalBuffer b_count = SharedMetalBuffer::wrap_or_upload(device, &count, sizeof(count));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_p.handle() offset:0 atIndex:0];
      [enc setBuffer:b_knots.handle() offset:0 atIndex:1];
      [enc setBuffer:b_off.handle() offset:0 atIndex:2];
      [enc setBuffer:b_rate.handle() offset:0 atIndex:3];
      [enc setBuffer:b_delay.handle() offset:0 atIndex:4];
      [enc setBuffer:b_gain.handle() offset:0 atIndex:5];
      [enc setBuffer:b_scale.handle() offset:0 atIndex:6];
      [enc setBuffer:b_freq.handle() offset:0 atIndex:7];
      [enc setBuffer:b_phase.handle() offset:0 atIndex:8];
      [enc setBuffer:b_amp.handle() offset:0 atIndex:9];
      [enc setBuffer:b_series.handle() offset:0 atIndex:10];
      [enc setBuffer:b_kaiser.handle() offset:0 atIndex:11];
      [enc setBuffer:b_out.handle() offset:0 atIndex:12];
      [enc setBuffer:b_base.handle() offset:0 atIndex:13];
      [enc setBuffer:b_count.handle() offset:0 atIndex:14];
      metal_encode_1d(enc, pso, count);
    });
    const float* r = b_out.as<float>();
    for (std::int64_t k = 0; k < count; ++k) {
      if (job.baseband) {
        out[2 * (base + k)] += static_cast<double>(r[2 * k]);
        out[2 * (base + k) + 1] += static_cast<double>(r[2 * k + 1]);
      } else {
        out[base + k] += static_cast<double>(r[2 * k]);
      }
    }
  }
}

}  // namespace sonar::sim

#endif
