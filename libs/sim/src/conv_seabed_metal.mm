// Metal path of the convolution seabed's ping (sonar-lnnh; see conv_seabed.hpp and conv_seabed_metal.metal): the cull,
// the preparation, the single-precision set-up, the pulse's samples and the decimation on the host (OpenMP, unified
// memory; conv_seabed.cpp); on the device, per bin: the pairs (`conv_seabed_pairs_kernel`, float atomics), the FFTs of
// the trains and of the pulse (`conv_fft_stage_kernel`, radix-2 Stockham in float, sonar-jc0k), their products summed
// over bins (`conv_mac_kernel`), and once a ping the inverse FFT of each element's spectrum. One command buffer a bin,
// dispatches ordered by memory barriers (as synth_metal.mm). What stays on the host, and why: the cull and shadows
// and the preparation (the CUDA path has them on the device; not ported to Metal yet, sonar-jc0k follow-up), the
// pulse's samples (double; a few thousand a bin), the decimation and carrier (double phase). Never compiled or run on
// Apple hardware; the same float arithmetic runs on the host as conv_seabed_ping_float_host.
#include "sonar/sim/conv_seabed.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#include "conv_seabed_metal_shader_src.hpp"
#include "sonar/core/ds_float.hpp"
#include "sonar/core/metal_runtime.hpp"
#include "sonar/core/parallel.hpp"

namespace sonar::sim {

namespace {

// Field for field conv_seabed_float.hpp's ConvFloat* structs and conv_seabed_metal.metal's.
struct MetalConvParams {
  std::int64_t n_fft;
  std::int64_t M;
  std::int64_t count;
  std::int64_t offset;
  float c;
  float fc;
  float fu;
  float f_mid;
  float duration;
  float ratio[4];
  float alpha[4];
  float minv[16];
  float xf_lo;
  float xf_hi;
  float v[3];
  std::int32_t spreading;
  std::int32_t passes;
  std::int32_t n_knots;
  std::int32_t ramp_order;
  float band;
};

struct MetalConvElement {
  float d[3];
  float axes[9];
  float bw_az;
  float bw_el;
  std::int32_t has_az;
  std::int32_t has_el;
};

struct MetalConvPoint {
  float p[3];
  float r_ref;
  float t0;
  float frac0;
  float xfrac0;
  float r_o;
  float kappa_rel;
  float are[4];
  float aim[4];
  float pad0;
  std::int64_t j_base;
};

static_assert(sizeof(MetalConvParams) == sizeof(ConvFloatParams), "MetalConvParams layout");
static_assert(sizeof(MetalConvElement) == sizeof(ConvFloatElement), "MetalConvElement layout");
static_assert(sizeof(MetalConvPoint) == sizeof(ConvFloatPoint), "MetalConvPoint layout");

}  // namespace

void conv_seabed_ping_metal(const ConvBed& bed, const ConvPingInput& in, float* out_real, std::complex<float>* out_complex,
                            ConvStats* stats, int device) {
  const ConvScalars& s = in.s;
  const std::int64_t M = in.n_elements();
  const std::int64_t n_fft = s.n_fft;
  const int K = conv_trains(s);   // trains: n_knots + ramp_order (sonar-lnnh's second-order ramp, ported: sonar-jc0k)
  {
    static std::once_flag warned;
    std::call_once(warned, [] {
      std::fprintf(stderr, "gpusonar: convolution seabed on Metal: the cull, the shadow tests and the per-point "
                           "preparation run on the host CPU (no Metal kernel yet; CUDA has them on the device)\n");
    });
  }
  std::vector<std::int64_t> kept, bins;
  std::vector<ConvPointPrep> prep;
  conv_seabed_cull_prep(bed, in, kept, bins, prep);
  ConvFloatParams fp{};
  std::vector<ConvFloatElement> fe;
  std::vector<ConvFloatPoint> pts;
  conv_seabed_float_setup(bed, in, kept, bins, prep, fp, fe, pts);
  std::vector<std::uint32_t> ok(static_cast<std::size_t>(M), 0U);
  std::int64_t n_bins = 0;
  if (M <= 0) return;
  const std::size_t row_bytes = static_cast<std::size_t>(2 * n_fft) * sizeof(float);
  SharedMetalBuffer b_spec = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(M) * row_bytes, true);
  SharedMetalBuffer b_tmp = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(std::max(K * M, std::int64_t{1})) * row_bytes, true);
  const std::vector<float> tw = conv_fft_twiddles(n_fft);
  SharedMetalBuffer b_tw = SharedMetalBuffer::wrap_or_upload(device, tw.data(), tw.size() * sizeof(float));
  id<MTLComputePipelineState> pso_fft = metal_get_pipeline(device, "conv_seabed_metal", metal_shaders::kConvSeabedMetalSource,
                                                           "conv_fft_stage_kernel");
  // One parameter buffer a stage and batch size (constant buffers are bound at offset 0).
  const auto stage_params = [&](std::int64_t rows, bool inverse) {
    std::vector<SharedMetalBuffer> out;
    for (std::int64_t ns = 1; ns < n_fft; ns *= 2) {
      const ConvFftParams p{n_fft, rows, ns, inverse ? 1 : 0, 0};
      out.push_back(SharedMetalBuffer::wrap_or_upload(device, &p, sizeof(p)));
    }
    return out;
  };
  // Encode the stages of a batch: ping-pong between `data` and `scratch`; returns true when the result ends in `data`
  // (an even number of stages), false when it ends in `scratch`.
  const auto encode_fft = [&](id<MTLComputeCommandEncoder> enc, const SharedMetalBuffer& data,
                              const SharedMetalBuffer& scratch, const std::vector<SharedMetalBuffer>& params,
                              std::int64_t rows) {
    bool in_data = true;
    for (const SharedMetalBuffer& pb : params) {
      [enc setBuffer:pb.handle() offset:0 atIndex:0];
      [enc setBuffer:(in_data ? data : scratch).handle() offset:0 atIndex:1];
      [enc setBuffer:(in_data ? scratch : data).handle() offset:0 atIndex:2];
      [enc setBuffer:b_tw.handle() offset:0 atIndex:3];
      metal_encode_1d(enc, pso_fft, rows * (n_fft / 2));
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      in_data = !in_data;
    }
    return in_data;
  };
  if (!pts.empty()) {
    SharedMetalBuffer b_pts = SharedMetalBuffer::wrap_or_upload(device, pts.data(), pts.size() * sizeof(MetalConvPoint));
    SharedMetalBuffer b_el = SharedMetalBuffer::wrap_or_upload(device, fe.data(), fe.size() * sizeof(MetalConvElement));
    SharedMetalBuffer b_tr = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(K * M) * row_bytes, true);
    SharedMetalBuffer b_P = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(K) * row_bytes, true);
    SharedMetalBuffer b_Ptmp = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(K) * row_bytes, true);
    SharedMetalBuffer b_ok = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(M) * sizeof(std::uint32_t), true);
    const ConvMacParams mac{n_fft, M, K, 0};
    SharedMetalBuffer b_mac = SharedMetalBuffer::wrap_or_upload(device, &mac, sizeof(mac));
    const std::vector<SharedMetalBuffer> p_trains = stage_params(K * M, false);
    const std::vector<SharedMetalBuffer> p_pulse = stage_params(K, false);
    id<MTLComputePipelineState> pso = metal_get_pipeline(device, "conv_seabed_metal", metal_shaders::kConvSeabedMetalSource,
                                                         "conv_seabed_pairs_kernel");
    id<MTLComputePipelineState> pso_mac = metal_get_pipeline(device, "conv_seabed_metal",
                                                             metal_shaders::kConvSeabedMetalSource, "conv_mac_kernel");
    for (std::size_t o0 = 0; o0 < bins.size();) {
      std::size_t o1 = o0;
      while (o1 < bins.size() && bins[o1] == bins[o0]) ++o1;
      ++n_bins;
      MetalConvParams p{};
      std::memcpy(&p, &fp, sizeof(p));
      p.count = static_cast<std::int64_t>(o1 - o0);
      SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device, &p, sizeof(p));
      b_tr.zero();
      conv_seabed_template_samples(s, static_cast<double>(bins[o0]) * s.kappa_width, b_P.as<float>());
      const std::size_t point_offset = o0 * sizeof(MetalConvPoint);
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_p.handle() offset:0 atIndex:0];
        [enc setBuffer:b_pts.handle() offset:point_offset atIndex:1];
        [enc setBuffer:b_el.handle() offset:0 atIndex:2];
        [enc setBuffer:b_tr.handle() offset:0 atIndex:3];
        [enc setBuffer:b_ok.handle() offset:0 atIndex:4];
        metal_encode_1d(enc, pso, p.count * M);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const bool tr_in_place = encode_fft(enc, b_tr, b_tmp, p_trains, K * M);
        const bool p_in_place = encode_fft(enc, b_P, b_Ptmp, p_pulse, K);
        [enc setBuffer:b_mac.handle() offset:0 atIndex:0];
        [enc setBuffer:(tr_in_place ? b_tr : b_tmp).handle() offset:0 atIndex:1];
        [enc setBuffer:(p_in_place ? b_P : b_Ptmp).handle() offset:0 atIndex:2];
        [enc setBuffer:b_spec.handle() offset:0 atIndex:3];
        metal_encode_1d(enc, pso_mac, M * n_fft);
      });
      o0 = o1;
    }
    b_ok.download(ok.data(), ok.size() * sizeof(std::uint32_t));
  }
  // Once a ping: the inverse FFT of each element's spectrum, then decimation and carrier on the host.
  const std::vector<SharedMetalBuffer> p_inv = stage_params(M, true);
  bool spec_in_place = true;
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) { spec_in_place = encode_fft(enc, b_spec, b_tmp, p_inv, M); });
  const float* time = (spec_in_place ? b_spec : b_tmp).as<float>();
  parallel_for_host(M, [&](std::int64_t m) { conv_seabed_decimate_row(s, m, time + 2 * m * n_fft, out_real, out_complex); });
  if (stats != nullptr) {
    stats->points += bed.size();
    stats->kept += static_cast<std::int64_t>(kept.size());
    for (const std::uint32_t v : ok) stats->pairs += static_cast<std::int64_t>(v);
    stats->bins += n_bins;
  }
}

}  // namespace sonar::sim

#endif
