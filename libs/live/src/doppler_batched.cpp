// D8: the host side of the batched Doppler stages (doppler_batched.hpp): the memory and batch arithmetic, the cached
// matched-filter bank across pings (sonar-j1f9), the single-row and multi-row backprojection inputs, and the executor:
// HostExec here, CudaExec in doppler_cuda.cu.
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "sonar/core/parallel.hpp"
#include "sonar/dsp/exec_host.hpp"
#include "sonar/dsp/fft.hpp"
#include "sonar/dsp/pulse_compression.hpp"
#include "sonar/live/detector.hpp"
#include "sonar/live/doppler.hpp"
#include "sonar/live/doppler_batched.hpp"
#include "sonar/live/elevation.hpp"
#include "sonar/live/live_metal.hpp"
#include "sonar/recon/backproject.hpp"

namespace sonar::live {

namespace {
DopplerProfile g_doppler_profile;

std::uint64_t double_bits(double v) {
  std::uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

std::uint32_t float_bits(float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

struct HypFilterKey {
  int type = 0;
  std::uint64_t f_start = 0, f_stop = 0, duration = 0, window_alpha = 0, replica_rate = 0;
  std::vector<std::uint32_t> replica;
  std::uint64_t sample_rate = 0, center_frequency = 0, scale = 0;
  std::int64_t n_samples = 0;

  bool operator==(const HypFilterKey& o) const {
    return type == o.type && f_start == o.f_start && f_stop == o.f_stop && duration == o.duration &&
           window_alpha == o.window_alpha && replica_rate == o.replica_rate && sample_rate == o.sample_rate &&
           center_frequency == o.center_frequency && scale == o.scale && n_samples == o.n_samples &&
           replica == o.replica;
  }
};

struct CachedHypFilter {
  std::int64_t n_fft = 0;
  std::vector<std::complex<float>> spec;
};

struct BankFilterKey {
  int type = 0;
  std::uint64_t f_start = 0, f_stop = 0, duration = 0, window_alpha = 0, replica_rate = 0;
  std::vector<std::uint32_t> replica;
  std::uint64_t sample_rate = 0, center_frequency = 0, sound_speed = 0;
  std::int64_t n_samples = 0;
  std::vector<std::uint64_t> rates;
  std::vector<std::uint64_t> scales;

  bool operator==(const BankFilterKey& o) const {
    return type == o.type && f_start == o.f_start && f_stop == o.f_stop && duration == o.duration &&
           window_alpha == o.window_alpha && replica_rate == o.replica_rate && sample_rate == o.sample_rate &&
           center_frequency == o.center_frequency && sound_speed == o.sound_speed && n_samples == o.n_samples &&
           rates == o.rates && scales == o.scales && replica == o.replica;
  }
};

constexpr std::size_t kMaxCachedBanks = 8;
constexpr std::size_t kMaxCachedHypFilters = 256;

std::mutex g_filter_mutex;
std::uint64_t g_next_bank_id = 0;
std::list<std::pair<BankFilterKey, std::shared_ptr<const CachedFilterBank>>> g_bank_cache;
std::list<std::pair<HypFilterKey, std::shared_ptr<const CachedHypFilter>>> g_hyp_cache;

BankFilterKey make_bank_key(const PingRecord& base, const DopplerPlan& plan) {
  const Waveform& w = base.transmit.waveform;
  const Samples& s = base.samples;
  BankFilterKey k;
  k.type = static_cast<int>(w.type);
  k.f_start = double_bits(w.f_start);
  k.f_stop = double_bits(w.f_stop);
  k.duration = double_bits(w.duration);
  k.window_alpha = double_bits(w.window_alpha);
  k.replica_rate = double_bits(w.replica_sample_rate);
  if (w.type == WaveformType::Arbitrary && !w.replica.empty()) {
    k.replica.resize(w.replica.size());
    for (std::size_t i = 0; i < w.replica.size(); ++i) k.replica[i] = float_bits(w.replica[i]);
  }
  k.sample_rate = double_bits(s.sample_rate);
  k.center_frequency = double_bits(s.center_frequency);
  k.sound_speed = double_bits(base.environment.sound_speed);
  k.n_samples = s.n_samples;
  k.rates.resize(plan.rates.size());
  for (std::size_t i = 0; i < plan.rates.size(); ++i) k.rates[i] = double_bits(plan.rates[i]);
  k.scales.resize(plan.scales.size());
  for (std::size_t i = 0; i < plan.scales.size(); ++i) k.scales[i] = double_bits(plan.scales[i]);
  return k;
}

std::shared_ptr<const CachedHypFilter> get_or_build_hyp_filter(const PingRecord& base, const BankFilterKey& bk, double scale) {
  HypFilterKey hk;
  hk.type = bk.type;
  hk.f_start = bk.f_start;
  hk.f_stop = bk.f_stop;
  hk.duration = bk.duration;
  hk.window_alpha = bk.window_alpha;
  hk.replica_rate = bk.replica_rate;
  hk.replica = bk.replica;
  hk.sample_rate = bk.sample_rate;
  hk.center_frequency = bk.center_frequency;
  hk.scale = double_bits(scale);
  hk.n_samples = bk.n_samples;
  {
    const std::lock_guard<std::mutex> lock(g_filter_mutex);
    for (auto it = g_hyp_cache.begin(); it != g_hyp_cache.end(); ++it) {
      if (it->first == hk) {
        auto found = it->second;
        g_hyp_cache.splice(g_hyp_cache.begin(), g_hyp_cache, it);
        return found;
      }
    }
  }
  auto built = std::make_shared<CachedHypFilter>();
  dsp::PulseCompressionOptions pc;
  pc.doppler_scale = scale;
  built->spec = dsp::compression_filter(base.transmit.waveform, base.samples.sample_rate, base.samples.center_frequency,
                                        base.samples.n_samples, pc, built->n_fft);
  {
    const std::lock_guard<std::mutex> lock(g_filter_mutex);
    for (auto it = g_hyp_cache.begin(); it != g_hyp_cache.end(); ++it) {
      if (it->first == hk) {
        g_hyp_cache.splice(g_hyp_cache.begin(), g_hyp_cache, it);
        return it->second;
      }
    }
    g_hyp_cache.emplace_front(std::move(hk), built);
    while (g_hyp_cache.size() > kMaxCachedHypFilters) g_hyp_cache.pop_back();
  }
  return built;
}

PingRecord header_record(const PingRecord& base, const std::vector<std::int64_t>* row_channels) {
  PingRecord out;
  out.transmit = base.transmit;
  out.geometry = base.geometry;
  out.navigation = base.navigation;
  out.calibration = base.calibration;
  out.environment = base.environment;
  out.metadata = base.metadata;
  const std::int64_t n_ch = row_channels != nullptr ? static_cast<std::int64_t>(row_channels->size()) : base.samples.n_channels;
  out.samples.resize(n_ch, 1, base.samples.kind);
  out.samples.sample_rate = base.samples.sample_rate;
  out.samples.center_frequency = base.samples.center_frequency;
  out.samples.start_time = base.samples.start_time;
  out.samples.storage = base.samples.storage;
  out.samples.storage_scale = base.samples.storage_scale;
  if (row_channels != nullptr) {
    const auto n_old = static_cast<std::size_t>(base.samples.n_channels);
    auto keep = [&](auto& v, const auto& from) {
      if (from.size() != n_old) return;
      v.clear();
      v.reserve(row_channels->size());
      for (std::int64_t c : *row_channels) v.push_back(from[static_cast<std::size_t>(c)]);
    };
    keep(out.geometry.rx, base.geometry.rx);
    keep(out.calibration.gain, base.calibration.gain);
    keep(out.calibration.phase, base.calibration.phase);
    keep(out.calibration.delay, base.calibration.delay);
    keep(out.calibration.position_offset, base.calibration.position_offset);
  }
  return out;
}

}  // namespace

DopplerProfile doppler_profile() { return g_doppler_profile; }
void doppler_profile_reset() { g_doppler_profile = DopplerProfile{}; }
DopplerProfile& doppler_profile_accumulator() { return g_doppler_profile; }

#if SONAR_HAVE_CUDA
// doppler_cuda.cu: the same templates on the device, with device-cached filter banks and optional resident output maps.
std::shared_ptr<SweepBankDeviceMaps> sweep_bank_cuda(const SweepBankBatchedInput& in, const SweepBankBatchedOutput& out,
                                                     DopplerProfile& prof, int device, bool keep_device_maps);
void compress_with_cached_filter_cuda(float* samples, std::int64_t n_ch, std::int64_t n, std::int64_t nf,
                                      std::uint64_t bank_id, const float* host_packed, std::size_t packed_floats,
                                      std::size_t h_complex_offset, DopplerProfile& prof, int device);
std::int64_t doppler_cuda_free_bytes(int device);
void clear_doppler_cuda_filter_cache();
#endif

void clear_doppler_filter_cache() {
  {
    const std::lock_guard<std::mutex> lock(g_filter_mutex);
    g_bank_cache.clear();
    g_hyp_cache.clear();
  }
#if SONAR_HAVE_CUDA
  clear_doppler_cuda_filter_cache();
#endif
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  clear_doppler_metal_filter_cache();
#endif
}

std::shared_ptr<const CachedFilterBank> cached_doppler_filter_bank(const PingRecord& base, const DopplerPlan& plan, DopplerProfile& prof,
                                                                   bool count_lookup) {
  const BankFilterKey key = make_bank_key(base, plan);
  {
    const std::lock_guard<std::mutex> lock(g_filter_mutex);
    for (auto it = g_bank_cache.begin(); it != g_bank_cache.end(); ++it) {
      if (it->first == key) {
        auto found = it->second;
        g_bank_cache.splice(g_bank_cache.begin(), g_bank_cache, it);
        if (count_lookup) ++prof.filter_hits;
        return found;
      }
    }
  }
  if (count_lookup) ++prof.filter_misses;
  const std::size_t n_h = plan.scales.size();
  std::vector<std::shared_ptr<const CachedHypFilter>> hyps(n_h);
  std::size_t total_complex = 0;
  for (std::size_t h = 0; h < n_h; ++h) {
    hyps[h] = get_or_build_hyp_filter(base, key, plan.scales[h]);
    total_complex += static_cast<std::size_t>(hyps[h]->n_fft);
  }
  auto bank = std::make_shared<CachedFilterBank>();
  bank->n_fft.resize(n_h);
  bank->offsets.resize(n_h);
  bank->packed.resize(2 * total_complex);
  bank->ptrs.resize(n_h);
  std::size_t cursor = 0;
  for (std::size_t h = 0; h < n_h; ++h) {
    const auto nf = static_cast<std::size_t>(hyps[h]->n_fft);
    bank->n_fft[h] = hyps[h]->n_fft;
    bank->offsets[h] = cursor;
    std::memcpy(bank->packed.data() + 2 * cursor, hyps[h]->spec.data(), 2 * nf * sizeof(float));
    bank->ptrs[h] = bank->packed.data() + 2 * cursor;
    cursor += nf;
  }
  {
    const std::lock_guard<std::mutex> lock(g_filter_mutex);
    for (auto it = g_bank_cache.begin(); it != g_bank_cache.end(); ++it) {
      if (it->first == key) {
        g_bank_cache.splice(g_bank_cache.begin(), g_bank_cache, it);
        return it->second;
      }
    }
    bank->id = ++g_next_bank_id;
    g_bank_cache.emplace_front(key, bank);
    while (g_bank_cache.size() > kMaxCachedBanks) g_bank_cache.pop_back();
  }
  return bank;
}

void compress_with_cached_filter(PingRecord& trial, const CachedFilterBank& bank, std::int64_t h,
                                 Backend backend, int device, DopplerProfile* prof) {
  Samples& s = trial.samples;
  if (s.n_samples <= 0 || s.n_channels <= 0) return;
  if (h < 0 || static_cast<std::size_t>(h) >= bank.n_fft.size()) {
    throw std::out_of_range("compress_with_cached_filter: hypothesis index out of range");
  }
  DopplerProfile& acc = prof != nullptr ? *prof : g_doppler_profile;
  const std::int64_t nf_signed = bank.n_fft[static_cast<std::size_t>(h)];
  if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
    compress_with_cached_filter_cuda(s.data.data(), s.n_channels, s.n_samples, nf_signed, bank.id,
                                     bank.packed.data(), bank.packed.size(),
                                     bank.offsets[static_cast<std::size_t>(h)], acc, device);
    return;
#else
    (void)device;
    (void)acc;
    throw std::runtime_error("compress_with_cached_filter: built without the CUDA backend");
#endif
  }
  if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    compress_with_cached_filter_metal(s.data.data(), s.n_channels, s.n_samples, nf_signed, bank.id,
                                      bank.packed.data(), bank.packed.size(),
                                      bank.offsets[static_cast<std::size_t>(h)], acc, device);
    return;
#else
    (void)device;
    (void)acc;
    throw std::runtime_error("Metal backend is not compiled in this build (SONAR_HAVE_METAL=OFF)");
#endif
  }
  (void)device;
  (void)acc;
  const auto n = static_cast<std::size_t>(s.n_samples);
  const auto n_fft = static_cast<std::size_t>(nf_signed);
  const auto* h_spec = reinterpret_cast<const std::complex<float>*>(bank.ptrs[static_cast<std::size_t>(h)]);
  parallel_for_host(s.n_channels, [&](std::int64_t c) {
    std::vector<std::complex<float>> x(n_fft, {0.0F, 0.0F});
    std::complex<float>* ch = s.channel_complex(c);
    std::copy(ch, ch + n, x.begin());
    dsp::fft(x, false);
    for (std::size_t i = 0; i < n_fft; ++i) x[i] *= h_spec[i];
    dsp::fft(x, true);
    std::copy(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(n), ch);
  });
}

SweepBankBytes sweep_bank_bytes(std::int64_t n_ch, std::int64_t n, std::int64_t max_fft, std::int64_t n_h, std::int64_t n_b,
                                std::int64_t n_cells, std::int64_t k, std::int64_t skip, std::int64_t train, bool cfar, bool sloped) {
  // Every buffer of sweep_bank_batched, in bytes (8 a complex float, 4 a float or int32, 8 a double, 24 a Vec3d).
  const std::int64_t stride = n_cells * k, n_pts = n_b * stride, kept = std::max<std::int64_t>(n_cells - skip, 0);
  SweepBankBytes b;
  b.fixed = 8 * n_ch * n                  // the record
            + 8 * n_ch * max_fft          // its channels' spectra
            + static_cast<std::int64_t>(sizeof(recon::BpGroup)) * n_h + static_cast<std::int64_t>(sizeof(recon::BpRecord)) * n_ch
            + 24 * n_b + 8 * stride + 8 * n_b   // directions, ranges, first
            + 24 * n_pts                  // points
            + 4 * n_pts + 4 * n_pts       // best (or ratio), which
            + 4 * n_b * n_cells;          // cells
  if (cfar) b.fixed += 4 * n_b * n_cells + 8 * n_b * n_cells + 8 * kept * 2 + 8;   // cell_ratio, reference, offset, threshold
  b.per_hypothesis = 8 * max_fft          // its filter
                     + 8 * n_ch * max_fft // its products (then inverse transforms)
                     + 8 * n_ch * n       // its compressed samples
                     + 8 * n_pts;         // its map
  if (cfar) {
    b.per_hypothesis += n_b * (4 * kept                     // cell means
                               + (sloped ? 8 * 4 * train : 0) + 8 * 4 + 8 * (kept + 1) + 8 * 2   // median scratch, medians, csum, slope
                               + 8 * kept + 4 * kept + 4 * kept + kept);                       // level, background, peak, flag
  }
  return b;
}

std::int64_t sweep_bank_batch(const SweepBankBytes& bytes, std::int64_t n_h, std::int64_t budget, std::int64_t asked) {
  if (n_h <= 0) return 0;
  if (asked > 0) return std::min(asked, n_h);
  if (bytes.per_hypothesis <= 0) return n_h;
  const std::int64_t room = budget - bytes.fixed;
  return std::clamp<std::int64_t>(room / bytes.per_hypothesis, 1, n_h);
}

std::vector<std::int64_t> sweep_bank_runs(const std::vector<std::int64_t>& n_fft, std::int64_t batch) {
  std::vector<std::int64_t> runs;
  const auto n_h = static_cast<std::int64_t>(n_fft.size());
  const std::int64_t b = std::max<std::int64_t>(batch, 1);
  for (std::int64_t h0 = 0; h0 < n_h;) {
    std::int64_t hc = 1;
    while (h0 + hc < n_h && hc < b && n_fft[static_cast<std::size_t>(h0 + hc)] == n_fft[static_cast<std::size_t>(h0)]) ++hc;
    runs.push_back(h0);
    runs.push_back(hc);
    h0 += hc;
  }
  return runs;
}

SweepBankMaps sweep_bank_maps(const PingRecord& base, const std::vector<std::vector<std::int64_t>>& rows, const DopplerPlan& plan,
                              const std::vector<MapGeometry>& geometries, const std::vector<double>& fine_ranges, std::int64_t n_cells,
                              std::int64_t k, std::int64_t skip, std::int64_t guard, std::int64_t train, Backend backend, int device,
                              std::int64_t batch, bool keep_device_maps) {
  DopplerProfile& prof = doppler_profile_accumulator();
  const auto t0 = std::chrono::steady_clock::now();
  const Samples& s = base.samples;
  if (s.kind != SampleKind::ComplexBaseband) throw std::invalid_argument("sweep_bank_maps: the record must be complex baseband before compression");
  const auto n_h = static_cast<std::int64_t>(plan.rates.size());
  const bool stacked = !rows.empty();
  const std::size_t n_rows = stacked ? rows.size() : 1U;
  if (geometries.size() != n_rows) throw std::invalid_argument("sweep_bank_maps: one MapGeometry per row is required");
  const auto n_b = static_cast<std::int64_t>(geometries[0].dirs.size());
  for (const MapGeometry& g : geometries) {
    if (static_cast<std::int64_t>(g.dirs.size()) != n_b) throw std::invalid_argument("sweep_bank_maps: row geometries must share n_bearings");
  }
  if (static_cast<std::int64_t>(fine_ranges.size()) != n_cells * k) throw std::invalid_argument("sweep_bank_maps: fine_ranges must hold n_cells x k ranges");
  if (static_cast<std::int64_t>(plan.first.size()) != n_b) throw std::invalid_argument("sweep_bank_maps: the plan's beams and the geometry's differ");
  if (n_h < 1) throw std::invalid_argument("sweep_bank_maps: the plan has no hypothesis");

  // Cached matched-filter spectra across pings (sonar-j1f9).
  const std::shared_ptr<const CachedFilterBank> filter_bank = cached_doppler_filter_bank(base, plan, prof);

  // Backprojection inputs per row, without duplicating the sample array on the host.
  std::int64_t total_ch = 0;
  std::vector<recon::BpGroup> row_groups(n_rows);
  std::vector<std::int64_t> row_ch_offsets(n_rows, 0);
  std::vector<Vec3d> row_origins(n_rows);
  std::vector<Vec3d> row_dirs;
  row_dirs.reserve(n_rows * static_cast<std::size_t>(n_b));
  std::vector<recon::BpRecord> all_records;
  for (std::size_t r = 0; r < n_rows; ++r) {
    const PingRecord hdr = header_record(base, stacked ? &rows[r] : nullptr);
    const std::vector<const PingRecord*> pings{&hdr};
    const std::vector<std::vector<float>> weights{geometries[r].weights};
    const recon::BpInputs bp = recon::make_inputs(pings, &weights);
    if (bp.groups.size() != 1) throw std::logic_error("sweep_bank_maps: one ping's inputs expected");
    recon::BpGroup grp = bp.groups[0];
    grp.first_record = total_ch;
    grp.sample_offset = 0;
    grp.n_samples = s.n_samples;
    row_groups[r] = grp;
    row_ch_offsets[r] = total_ch;
    row_origins[r] = geometries[r].origin;
    row_dirs.insert(row_dirs.end(), geometries[r].dirs.begin(), geometries[r].dirs.end());
    all_records.insert(all_records.end(), bp.records.begin(), bp.records.end());
    total_ch += hdr.samples.n_channels;
  }

  std::vector<float> packed_samples;
  const float* samples_ptr = s.data.data();
  if (stacked) {
    bool identity = (total_ch == s.n_channels);
    std::int64_t idx = 0;
    for (std::size_t r = 0; r < n_rows && identity; ++r) {
      for (std::int64_t c : rows[r]) {
        if (c != idx++) {
          identity = false;
          break;
        }
      }
    }
    if (!identity) {
      const auto per_ch = static_cast<std::size_t>(2 * s.n_samples);
      packed_samples.resize(static_cast<std::size_t>(total_ch) * per_ch);
      std::size_t dst = 0;
      for (std::size_t r = 0; r < n_rows; ++r) {
        for (std::int64_t c : rows[r]) {
          if (c < 0 || c >= s.n_channels) throw std::invalid_argument("sweep_bank_maps: row channel out of range");
          std::memcpy(packed_samples.data() + dst, s.channel(c), per_ch * sizeof(float));
          dst += per_ch;
        }
      }
      samples_ptr = packed_samples.data();
    }
  }

  std::vector<double> start_times(static_cast<std::size_t>(n_h));
  for (std::int64_t h = 0; h < n_h; ++h) {
    double t = base.samples.start_time;
    if (h != plan.zero) t += plan.shifts[static_cast<std::size_t>(h)];
    start_times[static_cast<std::size_t>(h)] = t;
  }
  recon::BpOptions o;                       // range_bearing_image's
  o.interp = recon::Interp::Linear;
  o.device = device;

  SweepBankBatchedInput in;
  in.samples = samples_ptr;
  in.n_ch = total_ch;
  in.n = s.n_samples;
  in.n_h = n_h;
  in.n_fft = filter_bank->n_fft.data();
  in.filters = filter_bank->ptrs.data();
  in.filter_bank_id = filter_bank->id;
  in.packed_filters = filter_bank->packed.data();
  in.packed_filter_floats = filter_bank->packed.size();
  in.filter_offsets = filter_bank->offsets.data();
  in.records = all_records.data();
  in.bp = o;
  in.n_rows = static_cast<std::int64_t>(n_rows);
  in.row_groups = row_groups.data();
  in.row_ch_offsets = row_ch_offsets.data();
  in.row_origins = row_origins.data();
  in.row_dirs = row_dirs.data();
  in.start_times = start_times.data();
  in.origin = row_origins[0];
  in.dirs = row_dirs.data();
  in.ranges = fine_ranges.data();
  in.n_b = n_b;
  in.n_cells = n_cells;
  in.k = k;
  in.first = plan.first.data();
  in.per_beam = plan.per_beam;
  in.cfar = plan.combine == DopplerCombine::Cfar;
  in.skip = std::clamp<std::int64_t>(skip, 0, n_cells);
  in.guard = guard;
  in.train = train;
  std::vector<double> offset;
  if (in.cfar) detector_background_window(n_cells - in.skip, guard, train, offset, in.sloped);
  in.offset = offset.data();
  std::int64_t max_fft = 1;
  for (std::int64_t v : filter_bank->n_fft) max_fft = std::max(max_fft, v);
  const SweepBankBytes bytes = sweep_bank_bytes(in.n_ch, in.n, max_fft, n_h, n_b, n_cells, k, in.skip, train, in.cfar, in.sloped);

  SweepBankMaps m;
  const auto n_fine = static_cast<std::size_t>(n_b * n_cells * k);
  m.fine.resize(n_fine);
  m.which.resize(n_fine);
  m.cells.resize(static_cast<std::size_t>(n_b * n_cells));
  if (in.cfar) m.level.resize(static_cast<std::size_t>(n_b * n_cells));
  SweepBankBatchedOutput out{m.fine.data(), m.which.data(), m.cells.data(), in.cfar ? m.level.data() : nullptr};
  ++prof.pings;
  if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
    // Half of what the device has free: the rest is cuFFT's work memory (its plans for the batch's transforms) and
    // the chain's other stages.
    const std::int64_t budget = doppler_cuda_free_bytes(device) / 2;
    in.batch = sweep_bank_batch(bytes, n_h, budget, batch);
    m.batch = in.batch;
    prof.prepare += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    m.device_maps = sweep_bank_cuda(in, out, prof, device, keep_device_maps);
    return m;
#else
    (void)keep_device_maps;
    throw std::runtime_error("sweep_bank_maps: built without the CUDA backend");
#endif
  }
  if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    const std::int64_t budget = doppler_metal_working_set_bytes(device) / 2;
    in.batch = sweep_bank_batch(bytes, n_h, budget, batch);
    m.batch = in.batch;
    prof.prepare += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    m.device_maps = sweep_bank_metal(in, out, prof, device, keep_device_maps);
    return m;
#else
    (void)keep_device_maps;
    throw std::runtime_error("Metal backend is not compiled in this build (SONAR_HAVE_METAL=OFF)");
#endif
  }
  (void)keep_device_maps;
  // On the host the formulation is for tests: a budget of 1 GiB unless the batch is given.
  in.batch = sweep_bank_batch(bytes, n_h, std::int64_t{1} << 30, batch);
  m.batch = in.batch;
  prof.prepare += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  dsp::HostExec ex;
  sweep_bank_batched(ex, in, out, prof);
  return m;
}

SweepBankMaps sweep_bank_maps(const PingRecord& base, const DopplerPlan& plan, const MapGeometry& geometry, const std::vector<double>& fine_ranges,
                              std::int64_t n_cells, std::int64_t k, std::int64_t skip, std::int64_t guard, std::int64_t train, Backend backend,
                              int device, std::int64_t batch, bool keep_device_maps) {
  return sweep_bank_maps(base, {}, plan, {geometry}, fine_ranges, n_cells, k, skip, guard, train, backend, device, batch, keep_device_maps);
}

}  // namespace sonar::live
