// C++ tests for zero-copy borrowed DLPack v1.0 tensor views (DMLC DLPack v1.0, Apache-2.0,
// `confirmed`; inspired by NVIDIA/cuRF v0.1.0 `include/curf/tensor.h`, Apache-2.0, `confirmed`;
// `ours`) and opt-in steady-state CUDA Graph capture/replay (CUDA Runtime Stream Capture API,
// `confirmed`; inspired by NVIDIA/cuRF v0.1.0 `BackprojectionAccumulator`, Apache-2.0,
// `confirmed`; `ours`).
#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sonar/core/cuda_graph.hpp"
#include "sonar/core/dlpack_abi.hpp"
#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/live/chain.hpp"
#include "sonar/live/options.hpp"
#include "sonar/recon/backproject.hpp"
#include "test_support.hpp"

#if SONAR_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace sonar {
namespace {

PingRecord make_short_ping(std::int64_t channels, std::int64_t samples, std::uint32_t seed) {
  PingRecord r = test::make_full_record(channels, samples, SampleKind::RealPassband, seed);
  r.transmit.waveform.duration = 0.004;
  r.samples.start_time = 0.006;
  r.metadata.boards.clear();
  return r;
}

TEST(DlpackAbi, SampleBufferFloat32ZeroCopyAndDeleterLifetimeSafety) {
  auto rec = std::make_shared<PingRecord>(
      test::make_full_record(8, 256, SampleKind::RealPassband, 7U));
  SampleBuffer& sb = rec->samples;
  ASSERT_FALSE(sb.is_complex());

  void* expected_ptr = static_cast<void*>(sb.data.data());
  DLManagedTensor* managed = samples_to_dlpack(rec);
  ASSERT_NE(managed, nullptr);
  ASSERT_NE(managed->deleter, nullptr);

  const DLTensor& t = managed->dl_tensor;
  EXPECT_EQ(t.data, expected_ptr);
  EXPECT_EQ(t.device.device_type, kDLCPU);
  EXPECT_EQ(t.device.device_id, 0);
  EXPECT_EQ(t.ndim, 2);
  ASSERT_NE(t.shape, nullptr);
  ASSERT_NE(t.strides, nullptr);
  EXPECT_EQ(t.shape[0], 8);
  EXPECT_EQ(t.shape[1], 256);
  EXPECT_EQ(t.strides[0], 256);
  EXPECT_EQ(t.strides[1], 1);
  EXPECT_EQ(t.dtype.code, static_cast<std::uint8_t>(kDLFloat));
  EXPECT_EQ(t.dtype.bits, 32U);
  EXPECT_EQ(t.dtype.lanes, 1U);
  EXPECT_EQ(t.byte_offset, 0ULL);

  // Zero-copy mutation propagates immediately without copying.
  sb.data[13] = 42.25F;
  const auto* view_floats = static_cast<const float*>(t.data);
  EXPECT_FLOAT_EQ(view_floats[13], 42.25F);

  const std::vector<float> expected_copy = sb.data;
  // Drop caller's PingRecord reference first; manager_ctx must retain ownership until deleter runs.
  rec.reset();
  for (std::size_t i = 0; i < expected_copy.size(); ++i) {
    EXPECT_FLOAT_EQ(view_floats[i], expected_copy[i]);
  }

  managed->deleter(managed);
}

TEST(DlpackAbi, SampleBufferComplex64ZeroCopyAndDeleterLifetimeSafety) {
  auto rec = std::make_shared<PingRecord>(
      test::make_full_record(4, 128, SampleKind::ComplexBaseband, 11U));
  ASSERT_TRUE(rec->samples.is_complex());

  const DeviceTensorView view = samples_dlpack_view(rec);
  EXPECT_EQ(view.dtype_str(), "complex64");
  EXPECT_EQ(view.device_type(), static_cast<int>(kDLCPU));
  EXPECT_EQ(view.device_id(), 0);
  EXPECT_EQ(view.nbytes(), 4U * 128U * 8U);
  EXPECT_EQ(view.ptr, static_cast<void*>(rec->samples.data.data()));

  DLManagedTensor* managed = samples_to_dlpack(rec);
  ASSERT_NE(managed, nullptr);
  const DLTensor& t = managed->dl_tensor;
  EXPECT_EQ(t.data, static_cast<void*>(rec->samples.data.data()));
  EXPECT_EQ(t.ndim, 2);
  EXPECT_EQ(t.shape[0], 4);
  EXPECT_EQ(t.shape[1], 128);
  EXPECT_EQ(t.strides[0], 128);
  EXPECT_EQ(t.strides[1], 1);
  EXPECT_EQ(t.dtype.code, static_cast<std::uint8_t>(kDLComplex));
  EXPECT_EQ(t.dtype.bits, 64U);
  EXPECT_EQ(t.dtype.lanes, 1U);

  const std::vector<float> expected_interleaved = rec->samples.data;
  rec.reset();
  const auto* raw_floats = static_cast<const float*>(t.data);
  for (std::size_t i = 0; i < expected_interleaved.size(); ++i) {
    EXPECT_FLOAT_EQ(raw_floats[i], expected_interleaved[i]);
  }

  managed->deleter(managed);
}

TEST(DlpackAbi, BackprojectSessionAndLiveChainHostViews) {
  PingRecord p0 = make_short_ping(8, 2048, 17U);
  live::prepare(p0, Backend::Host);
  recon::BackprojectSession session(recon::make_inputs({&p0}));

  const DeviceTensorView sv = session.samples_dlpack();
  EXPECT_EQ(sv.device_type(), static_cast<int>(kDLCPU));
  EXPECT_EQ(sv.device_id(), 0);
  EXPECT_EQ(sv.dtype_str(), "complex64");
  ASSERT_EQ(sv.shape.size(), 2U);
  EXPECT_EQ(sv.shape[0], p0.samples.n_channels);
  EXPECT_EQ(sv.shape[1], p0.samples.n_samples);
  EXPECT_EQ(sv.ptr, static_cast<const void*>(session.inputs().samples.data()));

  DLManagedTensor* sm = sv.to_dlpack();
  ASSERT_NE(sm, nullptr);
  EXPECT_EQ(sm->dl_tensor.data, sv.ptr);
  sm->deleter(sm);

  live::LiveChain chain;
  EXPECT_THROW((void)chain.fine_power_dlpack(), std::runtime_error);

  PingRecord p1 = make_short_ping(8, 4096, 23U);
  const live::Report rep = chain.process(p1);
  EXPECT_EQ(rep.json().find("cuda_graph_launches"), std::string::npos);
  EXPECT_EQ(chain.cuda_graph_launches(), 0ULL);

  const DeviceTensorView fv = chain.fine_power_dlpack();
  EXPECT_EQ(fv.device_type(), static_cast<int>(kDLCPU));
  EXPECT_EQ(fv.device_id(), 0);
  EXPECT_EQ(fv.dtype_str(), "float32");
  ASSERT_EQ(fv.shape.size(), 2U);
  EXPECT_EQ(fv.shape[0], static_cast<std::int64_t>(chain.bearings.size()));
  EXPECT_GT(fv.shape[1], 0);
  EXPECT_NE(fv.ptr, nullptr);

  DLManagedTensor* fm = fv.to_dlpack();
  ASSERT_NE(fm, nullptr);
  EXPECT_EQ(fm->dl_tensor.data, fv.ptr);
  fm->deleter(fm);
}

TEST(CudaGraph, RefusesNonCudaBackendsAndRoundTripsOptions) {
  PingRecord p0 = make_short_ping(8, 2048, 31U);
  live::prepare(p0, Backend::Host);
  const recon::BpInputs inputs = recon::make_inputs({&p0});
  const std::vector<Vec3d> pts = {{25.0, 10.0, 0.0}, {30.0, 12.0, 0.0}, {35.0, 15.0, 0.0}};
  std::vector<std::complex<float>> img(pts.size());

  recon::BackprojectOptions bp_opt;
  bp_opt.cuda_graph = true;
  EXPECT_THROW(recon::backproject(Backend::Host, inputs, pts, bp_opt, img.data()),
               std::invalid_argument);
  EXPECT_THROW(recon::backproject(Backend::Metal, inputs, pts, bp_opt, img.data()),
               std::invalid_argument);

  recon::BackprojectSession sess(inputs, true);
  EXPECT_TRUE(sess.cuda_graph());
  EXPECT_THROW(sess.backproject(Backend::Host, pts, recon::BackprojectOptions{}, img.data()),
               std::invalid_argument);
  EXPECT_THROW(sess.backproject(Backend::Metal, pts, recon::BackprojectOptions{}, img.data()),
               std::invalid_argument);

  live::ChainOptions co_host;
  co_host.backend = Backend::Host;
  co_host.cuda_graph = true;
  EXPECT_THROW((void)live::LiveChain(co_host), std::invalid_argument);

  live::ChainOptions co_metal;
  co_metal.backend = Backend::Metal;
  co_metal.cuda_graph = true;
  EXPECT_THROW((void)live::LiveChain(co_metal), std::invalid_argument);

  live::ChainOptions parsed_c;
  live::PassiveOptions parsed_p;
  EXPECT_EQ(live::options_json(parsed_c).find("\"cuda_graph\""), std::string::npos);
  live::set_option(parsed_c, parsed_p, "cuda_graph", "true");
  EXPECT_TRUE(parsed_c.cuda_graph);
  EXPECT_NE(live::options_json(parsed_c).find("\"cuda_graph\": true"), std::string::npos);

  if (!cuda_available()) {
    live::ChainOptions co_cuda;
    co_cuda.backend = Backend::Cuda;
    co_cuda.cuda_graph = true;
    EXPECT_THROW((void)live::LiveChain(co_cuda), std::invalid_argument);
    return;
  }

#if SONAR_HAVE_CUDA
  // Steady-state CUDA Graph capture and replay on a live CUDA device.
  recon::BackprojectSession eager_sess(recon::make_inputs({&p0}), false);
  recon::BackprojectSession graph_sess(recon::make_inputs({&p0}), true);
  recon::BackprojectOptions cuda_opt;
  cuda_opt.interp = recon::Interp::Linear;

  std::vector<std::complex<float>> ref_img(pts.size());
  eager_sess.backproject(Backend::Cuda, pts, cuda_opt, ref_img.data());

  for (int iter = 0; iter < 4; ++iter) {
    std::vector<std::complex<float>> got(pts.size());
    graph_sess.backproject(Backend::Cuda, pts, cuda_opt, got.data());
    ASSERT_EQ(got, ref_img);
  }
  EXPECT_EQ(graph_sess.cuda_graph_captures(), 1ULL);
  EXPECT_EQ(graph_sess.cuda_graph_launches(), 3ULL);

  const DeviceTensorView cuda_sv = graph_sess.samples_dlpack(0);
  EXPECT_EQ(cuda_sv.device_type(), static_cast<int>(kDLCUDA));
  EXPECT_EQ(cuda_sv.device_id(), 0);
  EXPECT_NE(cuda_sv.ptr, nullptr);

  // Changing output grid shape invalidates and re-captures cleanly.
  const std::vector<Vec3d> pts2 = {
      {22.0, 8.0, 0.0}, {26.0, 9.0, 0.0}, {30.0, 11.0, 0.0}, {34.0, 13.0, 0.0}, {38.0, 14.0, 0.0}};
  std::vector<std::complex<float>> ref_img2(pts2.size());
  eager_sess.backproject(Backend::Cuda, pts2, cuda_opt, ref_img2.data());
  for (int iter = 0; iter < 3; ++iter) {
    std::vector<std::complex<float>> got2(pts2.size());
    graph_sess.backproject(Backend::Cuda, pts2, cuda_opt, got2.data());
    ASSERT_EQ(got2, ref_img2);
  }
  EXPECT_EQ(graph_sess.cuda_graph_captures(), 2ULL);
  EXPECT_EQ(graph_sess.cuda_graph_launches(), 5ULL);

  live::ChainOptions co_eager;
  co_eager.backend = Backend::Cuda;
  co_eager.cuda_graph = false;
  live::ChainOptions co_graph = co_eager;
  co_graph.cuda_graph = true;

  live::LiveChain eager_chain(co_eager);
  live::LiveChain graph_chain(co_graph);
  for (int k = 0; k < 4; ++k) {
    PingRecord a = make_short_ping(8, 4096, static_cast<std::uint32_t>(100 + k));
    a.transmit.time_ns += static_cast<std::int64_t>(k) * 1'000'000'000LL;
    PingRecord b = a;
    const live::Report ra = eager_chain.process(a);
    const live::Report rb = graph_chain.process(b);
    EXPECT_EQ(ra.detections.size(), rb.detections.size());
    EXPECT_EQ(eager_chain.last_power, graph_chain.last_power);
    EXPECT_NE(rb.json().find("\"cuda_graph_launches\":"), std::string::npos);
  }
  EXPECT_EQ(graph_chain.cuda_graph_launches(), 3ULL);
  const DeviceTensorView cuda_fv = graph_chain.fine_power_dlpack();
  EXPECT_EQ(cuda_fv.device_type(), static_cast<int>(kDLCUDA));
  EXPECT_NE(cuda_fv.ptr, nullptr);
#endif
}

}  // namespace
}  // namespace sonar
