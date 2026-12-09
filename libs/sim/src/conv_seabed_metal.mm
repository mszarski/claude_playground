// Metal path of the convolution seabed's ping (sonar-lnnh; see conv_seabed.hpp and conv_seabed_metal.metal): the cull,
// the preparation, the single-precision set-up, the pulse spectra, the FFTs and the decimation on the host (OpenMP,
// unified memory; conv_seabed.cpp), the pairs of each bin on the device (`conv_seabed_pairs_kernel`, float atomics).
// What has no Metal version, and why: the cull and shadows, the FFTs (double precision, pocketfft on the host; a vDSP
// float FFT would cost the 1e-6 agreement), the pulse spectra. Never compiled or run on Apple hardware.
#include "sonar/sim/conv_seabed.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
  float ratio0;
  float ratio1;
  float alpha0;
  float alpha1;
  float xf_lo;
  float xf_hi;
  float v[3];
  std::int32_t spreading;
  std::int32_t passes;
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
  float a0re;
  float a0im;
  float a1re;
  float a1im;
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
  std::vector<std::int64_t> kept, bins;
  std::vector<ConvPointPrep> prep;
  conv_seabed_cull_prep(bed, in, kept, bins, prep);
  ConvFloatParams fp{};
  std::vector<ConvFloatElement> fe;
  std::vector<ConvFloatPoint> pts;
  conv_seabed_float_setup(bed, in, kept, bins, prep, fp, fe, pts);
  std::vector<std::complex<double>> spec(static_cast<std::size_t>(M * n_fft), std::complex<double>(0.0, 0.0));
  std::vector<std::complex<double>> P(static_cast<std::size_t>(n_fft)), P1(static_cast<std::size_t>(n_fft));
  std::vector<std::uint32_t> ok(static_cast<std::size_t>(M), 0U);
  std::int64_t n_bins = 0;
  if (!pts.empty() && M > 0) {
    SharedMetalBuffer b_pts = SharedMetalBuffer::wrap_or_upload(device, pts.data(), pts.size() * sizeof(MetalConvPoint));
    SharedMetalBuffer b_el = SharedMetalBuffer::wrap_or_upload(device, fe.data(), fe.size() * sizeof(MetalConvElement));
    SharedMetalBuffer b_tr = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(4 * M * n_fft) * sizeof(float), true);
    SharedMetalBuffer b_ok = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(M) * sizeof(std::uint32_t), true);
    id<MTLComputePipelineState> pso = metal_get_pipeline(device, "conv_seabed_metal", metal_shaders::kConvSeabedMetalSource,
                                                         "conv_seabed_pairs_kernel");
    for (std::size_t o0 = 0; o0 < bins.size();) {
      std::size_t o1 = o0;
      while (o1 < bins.size() && bins[o1] == bins[o0]) ++o1;
      ++n_bins;
      MetalConvParams p{};
      std::memcpy(&p, &fp, sizeof(p));
      p.count = static_cast<std::int64_t>(o1 - o0);
      SharedMetalBuffer b_p = SharedMetalBuffer::wrap_or_upload(device, &p, sizeof(p));
      b_tr.zero();
      const std::size_t point_offset = o0 * sizeof(MetalConvPoint);
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_p.handle() offset:0 atIndex:0];
        [enc setBuffer:b_pts.handle() offset:point_offset atIndex:1];
        [enc setBuffer:b_el.handle() offset:0 atIndex:2];
        [enc setBuffer:b_tr.handle() offset:0 atIndex:3];
        [enc setBuffer:b_ok.handle() offset:0 atIndex:4];
        metal_encode_1d(enc, pso, p.count * M);
      });
      conv_seabed_templates_host(s, static_cast<double>(bins[o0]) * s.kappa_width, P.data(), P1.data());
      conv_seabed_add_bin_host(s, M, b_tr.as<std::complex<float>>(), P.data(), P1.data(), spec.data());
      o0 = o1;
    }
    b_ok.download(ok.data(), ok.size() * sizeof(std::uint32_t));
  }
  parallel_for_host(M, [&](std::int64_t m) { conv_seabed_finish_row(s, m, spec.data() + m * n_fft, out_real, out_complex); });
  if (stats != nullptr) {
    stats->points += bed.size();
    stats->kept += static_cast<std::int64_t>(kept.size());
    for (const std::uint32_t v : ok) stats->pairs += static_cast<std::int64_t>(v);
    stats->bins += n_bins;
  }
}

}  // namespace sonar::sim

#endif
