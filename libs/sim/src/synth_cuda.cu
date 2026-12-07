// CUDA backend of the echo synthesis kernel: two-stage zero-atomic sample-tiled pipeline.
// Stage A prepares active (channel, path) descriptors and deterministically compacts culled pairs;
// Stage B tiles (sample_tile, channel) in shared memory and flushes coalesced stores with zero atomics.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "sonar/core/parallel_cuda.hpp"
#include "sonar/sim/synth_tiled.hpp"

namespace sonar::sim {

namespace {

constexpr int kPrepThreads = 256;
constexpr int kCompactThreads = 256;
constexpr std::int64_t kMaxChannelSlab = 32768;

__global__ void synth_prepare_pairs_kernel(SynthParams params, const SynthElement* rx,
                                           const SynthPath* paths, std::int64_t chan_offset,
                                           std::int64_t batch_chans, std::int64_t path_offset,
                                           std::int64_t batch_paths, PreparedSynthPair* prepared,
                                           std::uint8_t* active_flag) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= batch_chans * batch_paths) return;
  const std::int64_t ic_local = i / batch_paths;
  const std::int64_t ip = i % batch_paths;
  PreparedSynthPair desc{};
  const bool keep = prepare_synth_pair(params, rx[chan_offset + ic_local], paths[path_offset + ip], desc);
  active_flag[i] = keep ? 1U : 0U;
  if (keep) prepared[i] = desc;
}

__global__ void synth_compact_pairs_kernel(const std::uint8_t* active_flag,
                                           std::int64_t batch_paths,
                                           std::int32_t* active_idx,
                                           std::int32_t* active_count) {
  const auto ic_local = static_cast<std::int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ int s_scan[kCompactThreads];
  __shared__ int s_base;
  if (tid == 0) s_base = 0;
  __syncthreads();

  for (std::int64_t base = 0; base < batch_paths; base += kCompactThreads) {
    const std::int64_t ip = base + tid;
    const int flag = (ip < batch_paths && active_flag[ic_local * batch_paths + ip] != 0U) ? 1 : 0;
    s_scan[tid] = flag;
    __syncthreads();

    for (int offset = 1; offset < kCompactThreads; offset <<= 1) {
      const int add = tid >= offset ? s_scan[tid - offset] : 0;
      __syncthreads();
      s_scan[tid] += add;
      __syncthreads();
    }

    if (flag != 0) {
      const int excl = s_scan[tid] - 1;
      active_idx[ic_local * batch_paths + s_base + excl] = static_cast<std::int32_t>(ip);
    }
    const int chunk_sum = s_scan[kCompactThreads - 1];
    __syncthreads();
    if (tid == 0) s_base += chunk_sum;
    __syncthreads();
  }

  if (tid == 0) active_count[ic_local] = s_base;
}

__global__ void synth_accumulate_tiles_kernel(SynthParams params,
                                              const PreparedSynthPair* prepared,
                                              const std::int32_t* active_idx,
                                              const std::int32_t* active_count,
                                              std::int64_t batch_paths,
                                              std::int64_t chan_offset,
                                              std::int64_t block,
                                              double u_flat_lo,
                                              double u_flat_hi,
                                              float* out) {
  const auto tile_idx = static_cast<std::int64_t>(blockIdx.x);
  const auto ic_local = static_cast<std::int64_t>(blockIdx.y);
  const std::int32_t cnt = active_count[ic_local];
  if (cnt == 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t ic_global = chan_offset + ic_local;
  const std::int64_t stride = params.complex_baseband ? 2 : 1;
  const std::int64_t tile_n0 = tile_idx * kSynthTileSamples;
  if (tile_n0 >= params.n_samples) return;
  const std::int64_t tile_n1 = tile_n0 + kSynthTileSamples - 1 < params.n_samples - 1
                                   ? tile_n0 + kSynthTileSamples - 1
                                   : params.n_samples - 1;
  const std::int64_t tile_floats = (tile_n1 - tile_n0 + 1) * stride;
  float* dst = out + (ic_global * params.n_samples + tile_n0) * stride;

  __shared__ float s_tile[kSynthTileSamples * 2];
  __shared__ PreparedSynthPair s_pairs[kSynthPathBatch];

  for (std::int64_t i = tid; i < tile_floats; i += kSynthTileThreads) {
    s_tile[i] = dst[i];
  }
  __syncthreads();

  static_assert(sizeof(PreparedSynthPair) % sizeof(double) == 0,
                "PreparedSynthPair size must be a multiple of sizeof(double)");
  constexpr int kWords = static_cast<int>(sizeof(PreparedSynthPair) / sizeof(double));

  for (std::int32_t base = 0; base < cnt; base += kSynthPathBatch) {
    const std::int32_t batch_cnt =
        (base + kSynthPathBatch <= cnt) ? kSynthPathBatch : (cnt - base);
    auto* dst_words = reinterpret_cast<double*>(s_pairs);
    const int total_words = batch_cnt * kWords;
    for (int w = tid; w < total_words; w += kSynthTileThreads) {
      const int p_slot = w / kWords;
      const int w_off = w % kWords;
      const std::int32_t ip = active_idx[ic_local * batch_paths + base + p_slot];
      const auto* src_words =
          reinterpret_cast<const double*>(&prepared[ic_local * batch_paths + ip]);
      dst_words[w] = src_words[w_off];
    }
    __syncthreads();

    for (std::int32_t j = 0; j < batch_cnt; ++j) {
      const PreparedSynthPair& p = s_pairs[j];
      if (p.n_last < tile_n0 || p.n_first > tile_n1) continue;
      const std::int64_t ov_first = p.n_first > tile_n0 ? p.n_first : tile_n0;
      const std::int64_t ov_last = p.n_last < tile_n1 ? p.n_last : tile_n1;
      const std::int64_t k_first = (ov_first - p.n_first) / block;
      const std::int64_t k_last = (ov_last - p.n_first) / block;
      const std::int64_t n_blocks = k_last - k_first + 1;
      for (std::int64_t b_idx = tid; b_idx < n_blocks; b_idx += kSynthTileThreads) {
        accumulate_synth_tile_pair_block(params, p, tile_n0, tile_n1, b_idx, k_first, block,
                                         u_flat_lo, u_flat_hi, s_tile);
      }
      __syncthreads();
    }
    __syncthreads();
  }

  for (std::int64_t i = tid; i < tile_floats; i += kSynthTileThreads) {
    dst[i] = s_tile[i];
  }
}

}  // namespace

void synthesize_cuda(const SynthParams& params, const std::vector<SynthElement>& rx,
                     const std::vector<SynthPath>& paths, float* out) {
  const auto n_channels = static_cast<std::int64_t>(rx.size());
  const auto n_paths = static_cast<std::int64_t>(paths.size());
  if (params.n_samples <= 0 || n_channels <= 0 || n_paths <= 0) return;

  const std::size_t stride = params.complex_baseband ? 2U : 1U;
  const std::size_t n_out = rx.size() * static_cast<std::size_t>(params.n_samples) * stride;
  DeviceBuffer<SynthElement> d_rx(rx);
  DeviceBuffer<SynthPath> d_paths(paths);
  DeviceBuffer<float> d_out(out, n_out);

  SynthParams device_params = params;
  DeviceBuffer<double> d_envelope;
  if (params.waveform.type == 3) {
    const std::size_t n_table = 2U * static_cast<std::size_t>(params.envelope.n_fine) *
                                static_cast<std::size_t>(params.envelope.n_bands + 1);
    d_envelope = DeviceBuffer<double>(params.envelope.data, n_table);
    device_params.envelope.data = d_envelope.data();
  }
  DeviceBuffer<SynthTrajSample> d_traj;
  if (params.trajectory != nullptr && params.n_trajectory >= 2) {
    d_traj = DeviceBuffer<SynthTrajSample>(params.trajectory, static_cast<std::size_t>(params.n_trajectory));
    device_params.trajectory = d_traj.data();
  }

  const std::int64_t block =
      device_params.waveform.type == 4
          ? static_cast<std::int64_t>(device_params.hfm_reseed_interval)
          : 16;

  double u_flat_lo = 1.0, u_flat_hi = -1.0;
  if (device_params.waveform.type != 2 && device_params.waveform.type != 3) {
    if (device_params.waveform.window_alpha <= 0.0) {
      u_flat_lo = 0.0;
      u_flat_hi = device_params.waveform.duration;
    } else if (device_params.waveform.window_alpha < 1.0) {
      const double T = device_params.waveform.duration;
      u_flat_lo = (0.5 * device_params.waveform.window_alpha * T) * (1.0 + 1e-11);
      u_flat_hi = ((1.0 - 0.5 * device_params.waveform.window_alpha) * T) * (1.0 - 1e-11);
    }
  }

  const std::int64_t n_tiles = (device_params.n_samples + kSynthTileSamples - 1) / kSynthTileSamples;
  const std::int64_t max_chan_slab = std::min(n_channels, kMaxChannelSlab);
  std::int64_t chunk_paths = kSynthMaxPairsPerBatch / max_chan_slab;
  if (chunk_paths < 1) chunk_paths = 1;
  if (chunk_paths > n_paths) chunk_paths = n_paths;

  const auto max_slab_pairs = static_cast<std::size_t>(max_chan_slab * chunk_paths);
  DeviceBuffer<PreparedSynthPair> d_prepared(max_slab_pairs);
  DeviceBuffer<std::uint8_t> d_active_flag(max_slab_pairs);
  DeviceBuffer<std::int32_t> d_active_idx(max_slab_pairs);
  DeviceBuffer<std::int32_t> d_active_count(static_cast<std::size_t>(max_chan_slab));

  for (std::int64_t chan_off = 0; chan_off < n_channels; chan_off += max_chan_slab) {
    const std::int64_t batch_chans = std::min(max_chan_slab, n_channels - chan_off);
    for (std::int64_t path_off = 0; path_off < n_paths; path_off += chunk_paths) {
      const std::int64_t batch_paths = std::min(chunk_paths, n_paths - path_off);
      const std::int64_t total_pairs = batch_chans * batch_paths;
      const auto prep_grid = static_cast<unsigned>((total_pairs + kPrepThreads - 1) / kPrepThreads);

      synth_prepare_pairs_kernel<<<prep_grid, kPrepThreads>>>(
          device_params, d_rx.data(), d_paths.data(), chan_off, batch_chans, path_off,
          batch_paths, d_prepared.data(), d_active_flag.data());
      cuda_check(cudaGetLastError(), "synth_prepare_pairs_kernel launch");

      synth_compact_pairs_kernel<<<static_cast<unsigned>(batch_chans), kCompactThreads>>>(
          d_active_flag.data(), batch_paths, d_active_idx.data(), d_active_count.data());
      cuda_check(cudaGetLastError(), "synth_compact_pairs_kernel launch");

      const dim3 tile_grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(batch_chans), 1U);
      synth_accumulate_tiles_kernel<<<tile_grid, kSynthTileThreads>>>(
          device_params, d_prepared.data(), d_active_idx.data(), d_active_count.data(),
          batch_paths, chan_off, block, u_flat_lo, u_flat_hi, d_out.data());
      cuda_check(cudaGetLastError(), "synth_accumulate_tiles_kernel launch");
    }
  }

  cuda_check(cudaDeviceSynchronize(), "synthesize_cuda execution");
  d_out.download(out);
}

}  // namespace sonar::sim
