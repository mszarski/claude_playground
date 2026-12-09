// CUDA backend of the echo synthesis kernel: two-stage zero-atomic sample-tiled pipeline.
// Stage A prepares active (channel, path) descriptors and deterministically compacts culled pairs;
// Stage B tiles (sample_tile, channel) in shared memory and flushes coalesced stores with zero atomics.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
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

// --- sonar-7n1z (the owner, 2026-12-09: "make GPU as fast as possible ... by default. no need for bit for bit") ---
// The default Stage B. The ordered kernel above walks a channel's pairs one at a time inside a (tile, channel) block,
// with ~10 of its 64 threads busy on a 150-sample SAS pair and a barrier after every pair. Here:
//  * up to P pairs of a block run at once: each thread takes a (pair, recurrence block) item, writing that pair's
//    samples into the pair's own scratch row; the rows are then added into the tile sample by sample in path order.
//    Each sample receives the same float terms in the same order as in the ordered kernel, so with one segment the
//    result is the ordered kernel's to the bit (except where a running sum is -0.0 and a term is exactly +0.0: the
//    ordered kernel then gives +0.0, this one -0.0);
//  * only pairs that overlap the tile are loaded (a block scan over the active list picks the next P in path order);
//  * a channel's active list is cut into `n_seg` path-order segments, one block each, when (tiles x channels) blocks
//    would not fill the device; each segment's block sums into its own zeroed partial tile and a second kernel adds
//    the partials to the record in segment order. That changes the grouping of the float sums (not their terms), so
//    the record moves in its last bits against the ordered kernel; it is still deterministic run to run (no atomics,
//    no dependence on thread timing).
constexpr int kParThreads = 128;

template <int P>
__global__ void synth_accumulate_tiles_parallel_kernel(SynthParams params, const PreparedSynthPair* prepared,
                                                       const std::int32_t* active_idx,
                                                       const std::int32_t* active_count, std::int64_t batch_paths,
                                                       std::int64_t chan_offset, std::int64_t batch_chans,
                                                       std::int64_t block, double u_flat_lo, double u_flat_hi,
                                                       std::int64_t seg_len, float* out, float* partial) {
  const auto tile_idx = static_cast<std::int64_t>(blockIdx.x);
  const auto ic_local = static_cast<std::int64_t>(blockIdx.y);
  const auto seg = static_cast<std::int64_t>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t stride = params.complex_baseband ? 2 : 1;
  const std::int64_t tile_n0 = tile_idx * kSynthTileSamples;
  if (tile_n0 >= params.n_samples) return;
  const std::int64_t tile_n1 =
      tile_n0 + kSynthTileSamples - 1 < params.n_samples - 1 ? tile_n0 + kSynthTileSamples - 1 : params.n_samples - 1;
  const std::int64_t tile_floats = (tile_n1 - tile_n0 + 1) * stride;
  const std::int64_t row = kSynthTileSamples * stride;          // one scratch row a pair
  float* dst = partial != nullptr
                   ? partial + ((seg * batch_chans + ic_local) * params.n_samples + tile_n0) * stride
                   : out + ((chan_offset + ic_local) * params.n_samples + tile_n0) * stride;

  extern __shared__ float s_dyn[];
  float* s_tile = s_dyn;                                         // [2 * kSynthTileSamples]
  float* s_rows = s_dyn + 2 * kSynthTileSamples;                 // [P * row]
  __shared__ PreparedSynthPair s_pairs[P];
  __shared__ int s_scan[kParThreads];
  __shared__ std::int32_t s_sel[P];
  __shared__ std::int64_t s_nb[P + 1];
  __shared__ std::int64_t s_kf[P];
  __shared__ int s_nsel;
  __shared__ std::int64_t s_next;
  __shared__ std::int64_t s_span[2];

  for (std::int64_t i = tid; i < tile_floats; i += kParThreads) s_tile[i] = partial != nullptr ? 0.0F : dst[i];
  const std::int64_t cnt = active_count[ic_local];
  std::int64_t a0 = 0, a1 = cnt;
  if (partial != nullptr) {
    a0 = seg * seg_len;
    a1 = a0 + seg_len < cnt ? a0 + seg_len : cnt;
  }
  constexpr int kWords = static_cast<int>(sizeof(PreparedSynthPair) / sizeof(double));
  const PreparedSynthPair* chan_pairs = prepared + ic_local * batch_paths;
  const std::int32_t* chan_idx = active_idx + ic_local * batch_paths;
  __syncthreads();

  for (std::int64_t cursor = a0; cursor < a1;) {
    // The next P active pairs (path order) that overlap this tile.
    const std::int64_t idx = cursor + tid;
    int flag = 0;
    std::int32_t ip = 0;
    if (idx < a1) {
      ip = chan_idx[idx];
      const PreparedSynthPair& q = chan_pairs[ip];
      flag = (q.n_last < tile_n0 || q.n_first > tile_n1) ? 0 : 1;
    }
    s_scan[tid] = flag;
    __syncthreads();
    for (int offset = 1; offset < kParThreads; offset <<= 1) {
      const int add = tid >= offset ? s_scan[tid - offset] : 0;
      __syncthreads();
      s_scan[tid] += add;
      __syncthreads();
    }
    const int total = s_scan[kParThreads - 1];
    if (flag != 0 && s_scan[tid] <= P) s_sel[s_scan[tid] - 1] = ip;
    if (total >= P) {
      if (flag != 0 && s_scan[tid] == P) s_next = idx + 1;
    } else if (tid == 0) {
      s_next = cursor + kParThreads;
    }
    if (tid == 0) s_nsel = total < P ? total : P;
    __syncthreads();
    const int nsel = s_nsel;
    if (nsel > 0) {
      auto* words = reinterpret_cast<double*>(s_pairs);
      for (int w = tid; w < nsel * kWords; w += kParThreads) {
        words[w] = reinterpret_cast<const double*>(&chan_pairs[s_sel[w / kWords]])[w % kWords];
      }
      __syncthreads();
      if (tid == 0) {
        s_nb[0] = 0;
        std::int64_t lo = tile_n1, hi = tile_n0;
        for (int j = 0; j < nsel; ++j) {
          const PreparedSynthPair& q = s_pairs[j];
          const std::int64_t ov_first = q.n_first > tile_n0 ? q.n_first : tile_n0;
          const std::int64_t ov_last = q.n_last < tile_n1 ? q.n_last : tile_n1;
          s_kf[j] = (ov_first - q.n_first) / block;
          s_nb[j + 1] = s_nb[j] + ((ov_last - q.n_first) / block - s_kf[j] + 1);
          lo = ov_first < lo ? ov_first : lo;
          hi = ov_last > hi ? ov_last : hi;
        }
        s_span[0] = (lo - tile_n0) * stride;            // the samples this round's pairs reach (sonar-7n1z round 3):
        s_span[1] = (hi - tile_n0 + 1) * stride;        // only they are zeroed and added, not the whole tile
      }
      __syncthreads();
      const std::int64_t span_lo = s_span[0], span_n = s_span[1] - s_span[0];
      for (std::int64_t i = tid; i < static_cast<std::int64_t>(nsel) * span_n; i += kParThreads) {
        s_rows[(i / span_n) * row + span_lo + i % span_n] = 0.0F;
      }
      __syncthreads();
      const std::int64_t items = s_nb[nsel];
      for (std::int64_t item = tid; item < items; item += kParThreads) {
        int j = 0;
        while (item >= s_nb[j + 1]) ++j;
        accumulate_synth_tile_pair_block(params, s_pairs[j], tile_n0, tile_n1, item - s_nb[j], s_kf[j], block,
                                         u_flat_lo, u_flat_hi, s_rows + j * row);
      }
      __syncthreads();
      for (std::int64_t i = span_lo + tid; i < span_lo + span_n; i += kParThreads) {
        float v = s_tile[i];
        for (int j = 0; j < nsel; ++j) {
          const float c = s_rows[j * row + i];
          if (__float_as_uint(c) != 0U) v += c;
        }
        s_tile[i] = v;
      }
    }
    __syncthreads();
    cursor = s_next < a1 ? s_next : a1;
    __syncthreads();
  }
  for (std::int64_t i = tid; i < tile_floats; i += kParThreads) dst[i] = s_tile[i];
}

/// out[channel, :] += partial[0][channel, :] + partial[1][channel, :] + ... (segment order, deterministic).
__global__ void synth_add_partials_kernel(const float* partial, std::int64_t n_seg, std::int64_t per_seg,
                                          std::int64_t out_offset, float* out) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= per_seg) return;
  float v = out[out_offset + i];
  for (std::int64_t s = 0; s < n_seg; ++s) v += partial[s * per_seg + i];
  out[out_offset + i] = v;
}

constexpr int kParPairs = 16;

std::size_t parallel_smem_bytes(int pairs, bool baseband) {
  return (2U * kSynthTileSamples + static_cast<std::size_t>(pairs) * kSynthTileSamples * (baseband ? 2U : 1U)) *
         sizeof(float);
}

/// "ordered" (the earlier one-pair-at-a-time kernel, kept for checking) or "parallel" (the default).
/// GPUSONAR_SYNTH_PROFILE=1 (sonar-7n1z): CUDA-event times of each stage of a synthesize_cuda call, summed over its
/// batches and printed to stderr at its end (one line a call). Off: nothing recorded.
struct StageClock {
  bool on = false;
  cudaEvent_t mark{};
  double ms[5] = {0, 0, 0, 0, 0};   // prepare, compact, stage B, partials, other
  std::int64_t batches = 0, segments = 0;
  StageClock() {
    const char* v = std::getenv("GPUSONAR_SYNTH_PROFILE");
    on = v != nullptr && v[0] == '1';
    if (on) {
      cudaEventCreate(&mark);
      cudaEventRecord(mark);
    }
  }
  void lap(int stage) {
    if (!on) return;
    cudaEvent_t now;
    cudaEventCreate(&now);
    cudaEventRecord(now);
    cudaEventSynchronize(now);
    float t = 0.0F;
    cudaEventElapsedTime(&t, mark, now);
    ms[stage] += t;
    cudaEventDestroy(mark);
    mark = now;
  }
  ~StageClock() {
    if (!on) return;
    cudaEventDestroy(mark);
    std::fprintf(stderr, "SYNTH_PROFILE prepare %.1f ms, compact %.1f ms, stage_b %.1f ms, partials %.1f ms, other %.1f ms; "
                 "%lld batches, %lld segments (last)\n", ms[0], ms[1], ms[2], ms[3], ms[4],
                 static_cast<long long>(batches), static_cast<long long>(segments));
  }
};

// --- sonar-7n1z, round 2: the default Stage B, fixed-point accumulation ------------------------------------------------
// The row kernel above spends most of a round zeroing and re-adding 16 tile-wide rows and scanning for pairs, while a
// dense seabed pair covers a third of a tile. Here each thread takes its own pairs (the active ones overlapping the
// block's tile, strided over the block) and adds every sample value, rounded to a 64-bit integer at a power-of-two
// scale, into the tile with shared-memory integer atomics. Integer sums are exact, so the record does not depend on
// the order of the additions, the thread timing or the number of segments: deterministic run to run. The scale is set
// per channel from a bound on any sample's sum (the sum over the batch's pairs of |amplitude| x the largest knot,
// times 2 for the envelope and interpolation weights), as 2^k <= 2^60 / bound: every partial sum fits in 63 bits and
// the quantum is 2^-60 of the bound (a float32 sum rounds at 2^-24 of its size). Values are not rounded to float before
// they are summed (the ordered kernel rounds each), so the device is nearer the exact sum than either float32 kernel.
constexpr int kFixedThreads = 256;

struct FixedTileSink {
  unsigned long long* acc;
  double scale;
  __device__ void real(std::int64_t off, double v) const {
    atomicAdd(&acc[off], static_cast<unsigned long long>(llrint(v * scale)));
  }
  __device__ void complex(std::int64_t off, double re, double im) const {
    atomicAdd(&acc[2 * off], static_cast<unsigned long long>(llrint(re * scale)));
    atomicAdd(&acc[2 * off + 1], static_cast<unsigned long long>(llrint(im * scale)));
  }
};

/// Per channel: the bound on any sample's sum and the power-of-two scale from it (0: nothing to add). One block a
/// channel; each thread sums its strided pairs in order, then a fixed tree: deterministic.
__global__ void synth_fixed_scale_kernel(SynthParams params, const PreparedSynthPair* prepared,
                                         const std::int32_t* active_idx, const std::int32_t* active_count,
                                         std::int64_t batch_paths, double vmax_flat, double vmax_band, double* scale) {
  const auto ic = static_cast<std::int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ double s_sum[kFixedThreads];
  double sum = 0.0;
  const std::int64_t cnt = active_count[ic];
  for (std::int64_t a = tid; a < cnt; a += kFixedThreads) {
    const PreparedSynthPair& q = prepared[ic * batch_paths + active_idx[ic * batch_paths + a]];
    double m = 0.0;
    if (params.waveform.type == 3) {
      if (q.aux != 0) {
        m = ::fabs(q.knot[0]) * vmax_flat;
      } else {
        for (int i = 0; i < params.envelope.n_bands; ++i) m += ::fabs(q.knot[i]) * vmax_band;
      }
    } else {
      for (int i = 0; i <= q.aux && i < kMaxEnvelopeBands; ++i) m = ::fmax(m, ::fabs(q.knot[i]));
    }
    sum += 2.0 * ::hypot(q.a_re, q.a_im) * m;
  }
  s_sum[tid] = sum;
  __syncthreads();
  for (int half = kFixedThreads / 2; half > 0; half >>= 1) {
    if (tid < half) s_sum[tid] += s_sum[tid + half];
    __syncthreads();
  }
  if (tid == 0) {
    const double bound = s_sum[0];
    double sc = 0.0;
    if (bound > 0.0 && ::isfinite(bound)) {
      int e = 0;
      ::frexp(1.152921504606846976e18 / bound, &e);       // 2^60 / bound = f 2^e, f in [0.5, 1)
      sc = ::ldexp(1.0, e - 1);                           // the largest power of two <= 2^60 / bound
    }
    scale[ic] = sc;
  }
}

__global__ void synth_accumulate_tiles_fixed_kernel(SynthParams params, const PreparedSynthPair* prepared,
                                                    const std::int32_t* active_idx, const std::int32_t* active_count,
                                                    std::int64_t batch_paths, std::int64_t block, double u_flat_lo,
                                                    double u_flat_hi, std::int64_t seg_len, const double* scale,
                                                    unsigned long long* acc_out) {
  const auto tile_idx = static_cast<std::int64_t>(blockIdx.x);
  const auto ic = static_cast<std::int64_t>(blockIdx.y);
  const auto seg = static_cast<std::int64_t>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t stride = params.complex_baseband ? 2 : 1;
  const std::int64_t tile_n0 = tile_idx * kSynthTileSamples;
  if (tile_n0 >= params.n_samples) return;
  const std::int64_t tile_n1 =
      tile_n0 + kSynthTileSamples - 1 < params.n_samples - 1 ? tile_n0 + kSynthTileSamples - 1 : params.n_samples - 1;
  const std::int64_t tile_floats = (tile_n1 - tile_n0 + 1) * stride;
  const double sc = scale[ic];
  const std::int64_t cnt = active_count[ic];
  const std::int64_t a0 = seg * seg_len;
  const std::int64_t a1 = a0 + seg_len < cnt ? a0 + seg_len : cnt;
  if (sc == 0.0 || a0 >= a1) return;
  __shared__ unsigned long long s_acc[2 * kSynthTileSamples];
  for (std::int64_t i = tid; i < tile_floats; i += kFixedThreads) s_acc[i] = 0ULL;
  __syncthreads();
  const PreparedSynthPair* chan_pairs = prepared + ic * batch_paths;
  const std::int32_t* chan_idx = active_idx + ic * batch_paths;
  const FixedTileSink sink{s_acc, sc};
  for (std::int64_t a = a0 + tid; a < a1; a += kFixedThreads) {
    const PreparedSynthPair& q = chan_pairs[chan_idx[a]];
    if (q.n_last < tile_n0 || q.n_first > tile_n1) continue;
    const std::int64_t ov_first = q.n_first > tile_n0 ? q.n_first : tile_n0;
    const std::int64_t ov_last = q.n_last < tile_n1 ? q.n_last : tile_n1;
    const std::int64_t kf = (ov_first - q.n_first) / block;
    const std::int64_t nb = (ov_last - q.n_first) / block - kf + 1;
    for (std::int64_t b = 0; b < nb; ++b) {
      accumulate_synth_tile_pair_block_to(params, q, tile_n0, tile_n1, b, kf, block, u_flat_lo, u_flat_hi, sink);
    }
  }
  __syncthreads();
  unsigned long long* dst = acc_out + (ic * params.n_samples + tile_n0) * stride;
  for (std::int64_t i = tid; i < tile_floats; i += kFixedThreads) {
    if (s_acc[i] != 0ULL) atomicAdd(&dst[i], s_acc[i]);
  }
}

/// out[slab] += float(acc / scale[channel]); acc reset to zero.
__global__ void synth_fixed_finish_kernel(unsigned long long* acc, const double* scale, std::int64_t per_channel,
                                          std::int64_t total, std::int64_t out_offset, float* out) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const unsigned long long v = acc[i];
  if (v == 0ULL) return;
  acc[i] = 0ULL;
  const double sc = scale[i / per_channel];
  out[out_offset + i] += static_cast<float>(static_cast<double>(static_cast<long long>(v)) / sc);
}

/// The largest |envelope table value| of a sampled pulse: (the flat column, the band columns).
void envelope_vmax(const SynthParams& params, double& vmax_flat, double& vmax_band) {
  vmax_flat = vmax_band = 0.0;
  if (params.waveform.type != 3 || params.envelope.data == nullptr) return;
  const std::int64_t cols = params.envelope.n_bands + 1;
  for (std::int64_t m = 0; m < params.envelope.n_fine; ++m) {
    for (std::int64_t i = 0; i < cols; ++i) {
      const double* v = params.envelope.data + 2 * (m * cols + i);
      const double a = std::hypot(v[0], v[1]);
      if (i == params.envelope.n_bands) {
        vmax_flat = std::max(vmax_flat, a);
      } else {
        vmax_band = std::max(vmax_band, a);
      }
    }
  }
}

// --- sonar-7n1z, round 4 (option "lanes"): a partial tile per warp, the lanes over a pair's recurrence blocks -----------
// For pulses that fill tiles (flank_patrol: a 64,000-sample pulse, every pair over ~125 tiles) the rows kernel spends as
// much on zeroing and adding rows as on the samples. Here warp w takes the active pairs w, w + W, w + 2W, ... of the
// block's segment in path order and adds each into its own partial tile in shared memory, lane L computing the pair's
// recurrence blocks L, L + 32, ...: the blocks of one pair cover disjoint samples, and a warp barrier separates pairs,
// so each sample of a warp's tile receives its terms in path order. The block then adds the warp tiles to the record
// tile in warp order (deterministic; the float sums regrouped by warp, as segments regroup them).
constexpr int kLaneWarps = 4;

__global__ void synth_accumulate_tiles_lanes_kernel(SynthParams params, const PreparedSynthPair* prepared,
                                                    const std::int32_t* active_idx, const std::int32_t* active_count,
                                                    std::int64_t batch_paths, std::int64_t chan_offset,
                                                    std::int64_t batch_chans, std::int64_t block, double u_flat_lo,
                                                    double u_flat_hi, std::int64_t seg_len, float* out, float* partial) {
  const auto tile_idx = static_cast<std::int64_t>(blockIdx.x);
  const auto ic_local = static_cast<std::int64_t>(blockIdx.y);
  const auto seg = static_cast<std::int64_t>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const std::int64_t stride = params.complex_baseband ? 2 : 1;
  const std::int64_t tile_n0 = tile_idx * kSynthTileSamples;
  if (tile_n0 >= params.n_samples) return;
  const std::int64_t tile_n1 =
      tile_n0 + kSynthTileSamples - 1 < params.n_samples - 1 ? tile_n0 + kSynthTileSamples - 1 : params.n_samples - 1;
  const std::int64_t tile_floats = (tile_n1 - tile_n0 + 1) * stride;
  float* dst = partial != nullptr
                   ? partial + ((seg * batch_chans + ic_local) * params.n_samples + tile_n0) * stride
                   : out + ((chan_offset + ic_local) * params.n_samples + tile_n0) * stride;
  __shared__ float s_warp[kLaneWarps][2 * kSynthTileSamples];
  for (std::int64_t i = tid; i < kLaneWarps * 2 * kSynthTileSamples; i += kLaneWarps * 32) (&s_warp[0][0])[i] = 0.0F;
  __syncthreads();
  const std::int64_t cnt = active_count[ic_local];
  std::int64_t a0 = 0, a1 = cnt;
  if (partial != nullptr) {
    a0 = seg * seg_len;
    a1 = a0 + seg_len < cnt ? a0 + seg_len : cnt;
  }
  const PreparedSynthPair* chan_pairs = prepared + ic_local * batch_paths;
  const std::int32_t* chan_idx = active_idx + ic_local * batch_paths;
  float* mine = s_warp[warp];
  for (std::int64_t a = a0 + warp; a < a1; a += kLaneWarps) {
    const PreparedSynthPair& q = chan_pairs[chan_idx[a]];
    if (q.n_last < tile_n0 || q.n_first > tile_n1) continue;          // the same for every lane of the warp
    const std::int64_t ov_first = q.n_first > tile_n0 ? q.n_first : tile_n0;
    const std::int64_t ov_last = q.n_last < tile_n1 ? q.n_last : tile_n1;
    const std::int64_t kf = (ov_first - q.n_first) / block;
    const std::int64_t nb = (ov_last - q.n_first) / block - kf + 1;
    for (std::int64_t b = lane; b < nb; b += 32) {
      accumulate_synth_tile_pair_block(params, q, tile_n0, tile_n1, b, kf, block, u_flat_lo, u_flat_hi, mine);
    }
    __syncwarp();
  }
  __syncthreads();
  for (std::int64_t i = tid; i < tile_floats; i += kLaneWarps * 32) {
    float v = partial != nullptr ? 0.0F : dst[i];
    for (int w = 0; w < kLaneWarps; ++w) v += s_warp[w][i];
    dst[i] = v;
  }
}

/// GPUSONAR_SYNTH_KERNEL: "ordered" (the one-pair-at-a-time kernel of before), "fixed" (round 2: fixed-point
/// accumulation; measured slower on the A10G: survey 22.4 s against 13.9 s a ping, mesh 7.0 s against 4.1 s) or, by
/// default, "rows" (pairs at once into float rows; round 3: only the span the round's pairs reach is zeroed and added).
std::string stage_b_kernel() {
  const char* v = std::getenv("GPUSONAR_SYNTH_KERNEL");
  const std::string k = v == nullptr ? "" : std::string(v);
  return (k == "ordered" || k == "fixed" || k == "lanes") ? k : "rows";
}
bool ordered_kernel_asked() { return stage_b_kernel() == "ordered"; }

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
  const bool ordered = ordered_kernel_asked();
  const bool fixed = stage_b_kernel() == "fixed";
  const bool lanes = stage_b_kernel() == "lanes";
  double vmax_flat = 0.0, vmax_band = 0.0;
  if (fixed) envelope_vmax(params, vmax_flat, vmax_band);
  // Pairs a batch: from the device's free memory (a third of it for the prepared pairs and their flags), not fewer
  // than the fixed 262,144 of before (sonar-7n1z; batch size does not change the result: pairs stay in path order).
  std::int64_t pairs_budget = kSynthMaxPairsPerBatch;
  if (!ordered) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const std::size_t per_pair = sizeof(PreparedSynthPair) + sizeof(std::uint8_t) + sizeof(std::int32_t);
      const auto fit = static_cast<std::int64_t>(free_b / 3 / per_pair);
      pairs_budget = std::max(pairs_budget, std::min<std::int64_t>(fit, std::int64_t{1} << 26));
    }
    cudaGetLastError();
  }
  int n_sm = 1;
  cuda_check(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, 0), "device attribute");
  const bool baseband = device_params.complex_baseband;
  int par_pairs = kParPairs;
  const std::size_t smem = parallel_smem_bytes(kParPairs, baseband);
  if (!ordered && smem > 48U * 1024U &&
      cudaFuncSetAttribute(synth_accumulate_tiles_parallel_kernel<kParPairs>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess) {
    cudaGetLastError();
    par_pairs = kParPairs / 2;                     // a device without the larger shared memory: 8 pairs at once
  }
  std::int64_t chunk_paths = pairs_budget / max_chan_slab;
  if (chunk_paths < 1) chunk_paths = 1;
  if (chunk_paths > n_paths) chunk_paths = n_paths;

  const auto max_slab_pairs = static_cast<std::size_t>(max_chan_slab * chunk_paths);
  DeviceBuffer<PreparedSynthPair> d_prepared(max_slab_pairs);
  DeviceBuffer<std::uint8_t> d_active_flag(max_slab_pairs);
  DeviceBuffer<std::int32_t> d_active_idx(max_slab_pairs);
  DeviceBuffer<std::int32_t> d_active_count(static_cast<std::size_t>(max_chan_slab));
  DeviceBuffer<float> d_partial;
  DeviceBuffer<unsigned long long> d_acc;
  DeviceBuffer<double> d_scale(static_cast<std::size_t>(max_chan_slab));

  StageClock clock;
  clock.lap(4);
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
      clock.lap(0);
      ++clock.batches;

      synth_compact_pairs_kernel<<<static_cast<unsigned>(batch_chans), kCompactThreads>>>(
          d_active_flag.data(), batch_paths, d_active_idx.data(), d_active_count.data());
      cuda_check(cudaGetLastError(), "synth_compact_pairs_kernel launch");
      clock.lap(1);

      if (ordered) {
        const dim3 tile_grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(batch_chans), 1U);
        synth_accumulate_tiles_kernel<<<tile_grid, kSynthTileThreads>>>(
            device_params, d_prepared.data(), d_active_idx.data(), d_active_count.data(),
            batch_paths, chan_off, block, u_flat_lo, u_flat_hi, d_out.data());
        cuda_check(cudaGetLastError(), "synth_accumulate_tiles_kernel launch");
        clock.lap(2);
        continue;
      }
      // Segments: enough blocks to fill the device (8 a multiprocessor), a segment no shorter than 128 active pairs,
      // the partial tiles within 512 MB.
      std::vector<std::int32_t> counts(static_cast<std::size_t>(batch_chans));
      cuda_check(cudaMemcpy(counts.data(), d_active_count.data(), counts.size() * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost), "active counts");
      const std::int64_t max_cnt = *std::max_element(counts.begin(), counts.end());
      if (max_cnt == 0) continue;
      const std::int64_t base_blocks = n_tiles * batch_chans;
      const std::int64_t per_seg = batch_chans * device_params.n_samples * static_cast<std::int64_t>(stride);
      std::int64_t n_seg = 1;
      if (base_blocks < 8 * static_cast<std::int64_t>(n_sm)) {
        n_seg = (8 * static_cast<std::int64_t>(n_sm) + base_blocks - 1) / base_blocks;
        n_seg = std::min(n_seg, (max_cnt + 127) / 128);
        n_seg = std::min<std::int64_t>(n_seg, 64);
        if (!fixed) n_seg = std::min<std::int64_t>(n_seg, std::max<std::int64_t>(1, (std::int64_t{512} << 20) / (4 * per_seg)));
        n_seg = std::max<std::int64_t>(n_seg, 1);
      }
      const std::int64_t seg_len = (max_cnt + n_seg - 1) / n_seg;
      if (fixed) {
        // Round 2 (sonar-7n1z): fixed-point accumulation, exact integer sums whatever the order.
        if (d_acc.size() < static_cast<std::size_t>(per_seg)) {
          d_acc = DeviceBuffer<unsigned long long>(static_cast<std::size_t>(per_seg));
          d_acc.zero();
        }
        synth_fixed_scale_kernel<<<static_cast<unsigned>(batch_chans), kFixedThreads>>>(
            device_params, d_prepared.data(), d_active_idx.data(), d_active_count.data(), batch_paths, vmax_flat,
            vmax_band, d_scale.data());
        cuda_check(cudaGetLastError(), "synth_fixed_scale_kernel launch");
        const dim3 grid_f(static_cast<unsigned>(n_tiles), static_cast<unsigned>(batch_chans), static_cast<unsigned>(n_seg));
        synth_accumulate_tiles_fixed_kernel<<<grid_f, kFixedThreads>>>(
            device_params, d_prepared.data(), d_active_idx.data(), d_active_count.data(), batch_paths, block, u_flat_lo,
            u_flat_hi, seg_len, d_scale.data(), d_acc.data());
        cuda_check(cudaGetLastError(), "synth_accumulate_tiles_fixed_kernel launch");
        clock.lap(2);
        clock.segments = n_seg;
        synth_fixed_finish_kernel<<<static_cast<unsigned>((per_seg + 255) / 256), 256>>>(
            d_acc.data(), d_scale.data(), device_params.n_samples * static_cast<std::int64_t>(stride), per_seg,
            chan_off * device_params.n_samples * static_cast<std::int64_t>(stride), d_out.data());
        cuda_check(cudaGetLastError(), "synth_fixed_finish_kernel launch");
        clock.lap(3);
        continue;
      }
      float* partial = nullptr;
      if (n_seg > 1) {
        if (d_partial.size() < static_cast<std::size_t>(n_seg * per_seg)) {
          d_partial = DeviceBuffer<float>(static_cast<std::size_t>(n_seg * per_seg));
        }
        partial = d_partial.data();
      }
      const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(batch_chans), static_cast<unsigned>(n_seg));
      if (lanes) {
        synth_accumulate_tiles_lanes_kernel<<<grid, kLaneWarps * 32>>>(
            device_params, d_prepared.data(), d_active_idx.data(), d_active_count.data(), batch_paths, chan_off,
            batch_chans, block, u_flat_lo, u_flat_hi, seg_len, d_out.data(), partial);
      } else if (par_pairs == kParPairs) {
        synth_accumulate_tiles_parallel_kernel<kParPairs><<<grid, kParThreads, parallel_smem_bytes(kParPairs, baseband)>>>(
            device_params, d_prepared.data(), d_active_idx.data(), d_active_count.data(), batch_paths, chan_off,
            batch_chans, block, u_flat_lo, u_flat_hi, seg_len, d_out.data(), partial);
      } else {
        synth_accumulate_tiles_parallel_kernel<kParPairs / 2>
            <<<grid, kParThreads, parallel_smem_bytes(kParPairs / 2, baseband)>>>(
                device_params, d_prepared.data(), d_active_idx.data(), d_active_count.data(), batch_paths, chan_off,
                batch_chans, block, u_flat_lo, u_flat_hi, seg_len, d_out.data(), partial);
      }
      cuda_check(cudaGetLastError(), "synth_accumulate_tiles_parallel_kernel launch");
      clock.lap(2);
      clock.segments = n_seg;
      if (n_seg > 1) {
        const auto grid_add = static_cast<unsigned>((per_seg + 255) / 256);
        synth_add_partials_kernel<<<grid_add, 256>>>(partial, n_seg, per_seg,
                                                     chan_off * device_params.n_samples * static_cast<std::int64_t>(stride),
                                                     d_out.data());
        cuda_check(cudaGetLastError(), "synth_add_partials_kernel launch");
        clock.lap(3);
      }
    }
  }

  cuda_check(cudaDeviceSynchronize(), "synthesize_cuda execution");
  d_out.download(out);
}

}  // namespace sonar::sim
