#include "sonar/live/live_metal.hpp"

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "live_metal_shader_src.hpp"
#include "sonar/core/ds_float.hpp"
#include "sonar/core/metal_runtime.hpp"
#include "sonar/live/chain.hpp"
#include "sonar/live/imaging_profile.hpp"
#include "sonar/recon/metal_profile.hpp"
#include "sonar/recon/metal_recon.hpp"
#include "sonar/recon/sinc_table.hpp"

namespace sonar::live {

#if !SONAR_HAVE_CUDA
struct SweepBankDeviceMaps {
  int device = 0;
  std::int64_t n_b = 0;
  std::int64_t n_cells = 0;
  std::int64_t fine_stride = 0;
  std::int64_t fine_offset = 0;
  SharedMetalBuffer fine;
  SharedMetalBuffer cell_mean;
  SharedMetalBuffer given_level_ds;
  bool has_given_level = false;
};
#endif

namespace {

std::vector<ds_float> to_ds_vector(const double* src, std::size_t n) {
  std::vector<ds_float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = ds_from_double(src[i]);
  return out;
}

std::vector<ds_float> to_ds_vector(const std::vector<double>& src) {
  return to_ds_vector(src.data(), src.size());
}

// --- Parameter structs mirroring live_metal.metal ------------------------------------

struct MetalDetMedianParams {
  std::int64_t n_b;
  std::int64_t n_cells;
  std::int64_t train;
  std::int64_t pad0;
};

struct MetalDetRowParams {
  std::int64_t n_b;
  std::int64_t n_cells;
  std::int64_t train;
  std::int32_t sloped;
  std::int32_t pad0;
};

struct MetalDetCellParams {
  std::int64_t n_b;
  std::int64_t n_cells;
  std::int64_t fine_stride;
  std::int64_t fine_offset;
  std::int64_t n_scales;
  std::int64_t k;
  std::int64_t guard;
  std::int64_t train;
  std::int32_t has_level_out;
  std::int32_t has_so_bias;
};

struct MetalDetHullParams {
  std::int64_t n_b;
  std::int64_t n_cells;
  std::int64_t m_blocks;
  std::int64_t bc;
  std::int64_t k_hi;
  std::int64_t hull_guard;
  std::int64_t train;
  std::int32_t use_given_level;
  std::int32_t has_so_bias;
};

struct MetalLiveBpGroup {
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

struct MetalLiveBpRecord {
  float dx, dy, dz;
  float bx, by, bz;
  float ax, ay, az;
  float ex, ey, ez;
  float bw_az;
  float bw_el;
  float weight;
  float pad0;
};

struct MetalBankPadParams {
  std::int64_t n;
  std::int64_t n_fft;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalBankMulParams {
  std::int64_t n_ch;
  std::int64_t n_fft;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalBankCropParams {
  std::int64_t n;
  std::int64_t n_fft;
  std::int64_t total_items;
  float scale;
  float pad0;
};

struct MetalBankFillParams {
  std::int64_t total_items;
  float value;
  std::int32_t has_which;
};

struct MetalBankBpRowParams {
  ds_vec3 origin;
  std::int64_t per_beam;
  std::int64_t h0;
  std::int64_t hc;
  std::int64_t total_ch;
  std::int64_t row_ch_offset;
  std::int64_t n_pts;
  std::int64_t stride;
  std::int32_t interp;
  std::int32_t stop_and_hop;
  std::int32_t directivity_weight;
  std::int32_t spreading;
  std::int32_t fuse_max;
  std::int32_t accumulate_row;
  float fov_factor;
  float pad0;
};

struct MetalBankFoldMaxParams {
  std::int64_t per_beam;
  std::int64_t h0;
  std::int64_t hc;
  std::int64_t n_points;
  std::int64_t stride;
  std::int64_t pad0;
};

struct MetalBankCellMeanParams {
  std::int64_t n_b;
  std::int64_t stride;
  std::int64_t k;
  std::int64_t skip;
  std::int64_t kept;
  std::int64_t total_items;
};

struct MetalBankNormFoldParams {
  std::int64_t per_beam;
  std::int64_t h0;
  std::int64_t hc;
  std::int64_t n_b;
  std::int64_t stride;
  std::int64_t n_cells;
  std::int64_t k;
  std::int64_t skip;
  std::int64_t kept;
  std::int64_t total_items;
};

struct MetalBankCellsMaxParams {
  std::int64_t stride;
  std::int64_t k;
  std::int64_t n_cells;
  std::int64_t total_items;
};

struct MetalBankNormMapParams {
  std::int64_t stride;
  std::int64_t k;
  std::int64_t n_cells;
  std::int64_t skip;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalBankSliceParams {
  std::int64_t src_cols;
  std::int64_t skip;
  std::int64_t kept;
  std::int64_t total_items;
};

struct MetalToneCutParams {
  std::int64_t N;
  std::int64_t M;
  std::int64_t h;
  std::int64_t shift;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalToneScaleParams {
  std::int64_t total_items;
  float scale;
  float pad0;
};

struct MetalToneBankParams {
  std::int64_t M;
  std::int64_t L;
  std::int64_t H;
  std::int64_t J;
  std::int64_t NL;
  std::int64_t total_items;
  ds_float gain_factor;
};

struct MetalToneCfarParams {
  std::int64_t J;
  std::int64_t NL;
  std::int64_t guard;
  std::int64_t train;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalToneLeakParams {
  std::int64_t J;
  std::int64_t NL;
  std::int64_t total_items;
  float margin;
  float pad0;
};

struct MetalFarfieldParams {
  std::int64_t n;
  std::int64_t n_el;
  std::int64_t total_items;
  ds_float df;
  ds_float fc;
  float scale;
  float pad0;
};

struct MetalMvdrBandParams {
  std::int64_t n;
  std::int64_t n_el;
  std::int64_t total_items;
  float scale;
  float pad0;
};

struct MetalMvdrTransposeParams {
  std::int64_t n;
  std::int64_t n_el;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalMvdrOuterParams {
  std::int64_t n;
  std::int64_t n_el;
  std::int64_t n_blocks;
  std::int64_t block;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalMvdrTotalParams {
  std::int64_t n_el;
  std::int64_t n_blocks;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalMvdrFactorParams {
  std::int64_t n;
  std::int64_t n_el;
  std::int64_t n_blocks;
  std::int64_t block;
  std::int64_t guard_blocks;
  std::int64_t total_items;
  ds_float loading;
};

struct MetalMvdrSteerParams {
  std::int64_t n_el;
  std::int64_t n_b;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalMvdrSolveParams {
  std::int64_t n_el;
  std::int64_t n_blocks;
  std::int64_t n_b;
  std::int64_t total_items;
};

struct MetalMvdrApplyParams {
  std::int64_t n;
  std::int64_t n_el;
  std::int64_t n_blocks;
  std::int64_t n_b;
  std::int64_t n_sub;
  std::int64_t block;
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalComplexPowerParams {
  std::int64_t total_items;
  std::int64_t pad0;
};

struct MetalSblParams {
  std::int64_t n;
  std::int64_t m;
  std::int64_t n_f;
  std::int64_t n_active;
  std::int64_t n_snapshots;
  std::int64_t pad0;
};

struct MetalLiveBpRowParams {
  ds_vec3 origin;
  std::int64_t n_points;
  std::int64_t n_groups;
  std::int64_t fine_stride;
  std::int32_t stop_and_hop;
  std::int32_t directivity_weight;
  std::int32_t spreading;
  std::int32_t profile;
  std::int32_t accumulate_fine;
  std::int32_t write_row_pwr;
  std::int32_t write_fine;
  float fov_factor;
  float angle_margin;
  float pad0;
};

struct MetalLiveBpCellParams {
  std::int64_t total_cells;
  std::int64_t fine_stride;
  std::int64_t n_cells;
  std::int64_t k;
  std::int64_t skip_cells;
  std::int64_t kept_cells;
  std::int32_t cell_peak;
  std::int32_t accumulate;
  std::int32_t has_kept_out;
  std::int32_t pad0;
};

MetalLiveBpGroup pack_live_group(const recon::BpGroup& g) {
  MetalLiveBpGroup m{};
  m.ds.tx_pos = ds_vec3_from_double(g.tx_pos);
  m.ds.tx_dir = ds_vec3_from_double(g.tx_dir);
  m.ds.tx_plane_wave = g.tx_plane_wave;
  m.ds.static_attitude = g.static_attitude;
  m.ds.rx_pos = ds_vec3_from_double(g.rx_pos);
  m.ds.rx_vel = ds_vec3_from_double(g.rx_vel);
  m.ds.rx_rpy = ds_vec3_from_double(g.rx_rpy);
  m.ds.rx_rates = ds_vec3_from_double(g.rx_rates);
  m.ds.ref_lever = ds_vec3_from_double(g.ref_lever);
  m.ds.rot0 = ds_mat3_from_double(g.rot0);
  m.ds.sound_speed = ds_from_double(g.sound_speed);
  m.ds.start_time = ds_from_double(g.start_time);
  m.ds.sample_rate = ds_from_double(g.sample_rate);
  m.ds.carrier = ds_from_double(g.carrier);
  m.ds.traj_offset = g.traj_offset;
  m.ds.traj_count = g.traj_count;
  m.ds.traj_t0 = ds_from_double(g.traj_t0);
  m.ds.traj_dt = ds_from_double(g.traj_dt);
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

MetalLiveBpRecord pack_live_record(const recon::BpRecord& r) {
  MetalLiveBpRecord m{};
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

id<MTLComputePipelineState> live_pso(int device, const char* name) {
  return metal_get_pipeline(device, "live_metal", metal_shaders::kLiveMetalSource, name);
}

// --- LRU device filter-bank & sound-speed profile caches -----------------------------

struct MetalFilterBankEntry {
  int device = 0;
  std::uint64_t bank_id = 0;
  std::size_t float_count = 0;
  SharedMetalBuffer buffer;
  std::uint64_t used = 0;
};

struct MetalProfileTableEntry {
  int device = 0;
  std::uint64_t table_id = 0;
  std::size_t float_count = 0;
  SharedMetalBuffer header;
  SharedMetalBuffer excess;
  SharedMetalBuffer dsin;
  std::uint64_t used = 0;
};

constexpr std::size_t kMaxMetalFilterBanks = 4;
constexpr std::size_t kMaxMetalProfileTables = 16;
std::mutex g_metal_filter_mutex;
std::vector<std::shared_ptr<MetalFilterBankEntry>> g_metal_filters;
std::vector<std::shared_ptr<MetalProfileTableEntry>> g_metal_profiles;
std::uint64_t g_metal_filter_clock = 0;

std::shared_ptr<MetalFilterBankEntry> cached_metal_filters(
    int device, std::uint64_t bank_id, const float* host_packed, std::size_t count, DopplerProfile& prof,
    bool count_lookup = true) {
  const std::lock_guard<std::mutex> lock(g_metal_filter_mutex);
  for (const auto& e : g_metal_filters) {
    if (e->device == device && e->bank_id == bank_id && e->float_count == count) {
      e->used = ++g_metal_filter_clock;
      if (count_lookup) ++prof.device_filter_hits;
      return e;
    }
  }
  BeamformStopwatch watch;
  if (g_metal_filters.size() >= kMaxMetalFilterBanks) {
    std::size_t oldest = 0;
    for (std::size_t i = 1; i < g_metal_filters.size(); ++i) {
      if (g_metal_filters[i]->used < g_metal_filters[oldest]->used) oldest = i;
    }
    g_metal_filters.erase(g_metal_filters.begin() + static_cast<std::ptrdiff_t>(oldest));
  }
  auto entry = std::make_shared<MetalFilterBankEntry>();
  entry->device = device;
  entry->bank_id = bank_id;
  entry->float_count = count;
  entry->buffer = SharedMetalBuffer::wrap_or_upload(device, host_packed, count * sizeof(float));
  entry->used = ++g_metal_filter_clock;
  g_metal_filters.push_back(entry);
  watch.lap(prof.transfer);
  if (count_lookup) ++prof.device_filter_misses;
  return entry;
}

std::shared_ptr<MetalProfileTableEntry> cached_metal_profile(
    int device, std::uint64_t table_id, const recon::BpProfileTable& pt) {
  const auto count =
      static_cast<std::size_t>(pt.n_zs) * static_cast<std::size_t>(pt.nz) * static_cast<std::size_t>(pt.nr);
  if (table_id != 0) {
    const std::lock_guard<std::mutex> lock(g_metal_filter_mutex);
    for (const auto& e : g_metal_profiles) {
      if (e->device == device && e->table_id == table_id && e->float_count == count) {
        e->used = ++g_metal_filter_clock;
        return e;
      }
    }
    if (g_metal_profiles.size() >= kMaxMetalProfileTables) {
      std::size_t oldest = 0;
      for (std::size_t i = 1; i < g_metal_profiles.size(); ++i) {
        if (g_metal_profiles[i]->used < g_metal_profiles[oldest]->used) oldest = i;
      }
      g_metal_profiles.erase(g_metal_profiles.begin() + static_cast<std::ptrdiff_t>(oldest));
    }
    const DsProfileHeader hdr = recon::pack_profile_header(pt);
    auto entry = std::make_shared<MetalProfileTableEntry>();
    entry->device = device;
    entry->table_id = table_id;
    entry->float_count = count;
    entry->header = SharedMetalBuffer::wrap_or_upload(device, &hdr, sizeof(hdr));
    entry->excess = SharedMetalBuffer::wrap_or_upload(device, pt.excess, count * sizeof(float));
    entry->dsin = SharedMetalBuffer::wrap_or_upload(device, pt.dsin, count * sizeof(float));
    entry->used = ++g_metal_filter_clock;
    g_metal_profiles.push_back(entry);
    return entry;
  }
  const DsProfileHeader hdr = recon::pack_profile_header(pt);
  auto entry = std::make_shared<MetalProfileTableEntry>();
  entry->device = device;
  entry->table_id = 0;
  entry->float_count = count;
  entry->header = SharedMetalBuffer::wrap_or_upload(device, &hdr, sizeof(hdr));
  entry->excess = SharedMetalBuffer::wrap_or_upload(device, pt.excess, count * sizeof(float));
  entry->dsin = SharedMetalBuffer::wrap_or_upload(device, pt.dsin, count * sizeof(float));
  return entry;
}

void run_detector_handles(
    int device, id<MTLBuffer> h_fine, id<MTLBuffer> h_mean,
    id<MTLBuffer> h_given_ds, bool use_given,
    std::int64_t fine_stride, std::int64_t fine_offset,
    std::int64_t n_b, std::int64_t n_cells, std::int64_t guard, std::int64_t train, bool sloped,
    const std::vector<double>& offset, const std::vector<double>& threshold,
    const std::vector<std::int64_t>& cells, std::int64_t k,
    std::int64_t m_blocks, std::int64_t bc, std::int64_t k_hi, std::int64_t hull_guard,
    const std::vector<double>& hull_offset, const std::vector<double>& hull_thr,
    const std::vector<double>& so_inv_bias, const std::vector<double>& hull_so_inv_bias,
    double* level_out, float* background_out, float* peak_out, unsigned char* flag_out,
    float* hull_stat_out, float* hull_equiv_out) {
  const auto n = static_cast<std::size_t>(n_b * n_cells);
  const bool need_bg = !use_given;
  const bool need_csum = need_bg || cells.size() > 1U;
  const bool with_hull = m_blocks > 0;
  const bool has_so = need_bg && !so_inv_bias.empty();
  const bool has_hso = with_hull && need_bg && !hull_so_inv_bias.empty();

  const std::vector<ds_float> off_ds = need_bg ? to_ds_vector(offset) : std::vector<ds_float>{};
  const std::vector<ds_float> thr_ds = to_ds_vector(threshold);
  const std::vector<ds_float> h_off_ds = (with_hull && need_bg) ? to_ds_vector(hull_offset) : std::vector<ds_float>{};
  const std::vector<ds_float> h_thr_ds = with_hull ? to_ds_vector(hull_thr) : std::vector<ds_float>{};
  const std::vector<ds_float> so_ds = has_so ? to_ds_vector(so_inv_bias) : std::vector<ds_float>{};
  const std::vector<ds_float> h_so_ds = has_hso ? to_ds_vector(hull_so_inv_bias) : std::vector<ds_float>{};

  SharedMetalBuffer b_off = off_ds.empty() ? SharedMetalBuffer::alloc(device, 16U, true)
                                           : SharedMetalBuffer::wrap_or_upload(device, off_ds.data(), off_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_thr = SharedMetalBuffer::wrap_or_upload(device, thr_ds.data(), thr_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_cells = SharedMetalBuffer::wrap_or_upload(device, cells.data(), cells.size() * sizeof(std::int64_t));
  SharedMetalBuffer b_hoff = h_off_ds.empty() ? SharedMetalBuffer::alloc(device, 16U, true)
                                              : SharedMetalBuffer::wrap_or_upload(device, h_off_ds.data(), h_off_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_hthr = h_thr_ds.empty() ? SharedMetalBuffer::alloc(device, 16U, true)
                                              : SharedMetalBuffer::wrap_or_upload(device, h_thr_ds.data(), h_thr_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_so = so_ds.empty() ? SharedMetalBuffer::alloc(device, 16U, true)
                                         : SharedMetalBuffer::wrap_or_upload(device, so_ds.data(), so_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_hso = h_so_ds.empty() ? SharedMetalBuffer::alloc(device, 16U, true)
                                            : SharedMetalBuffer::wrap_or_upload(device, h_so_ds.data(), h_so_ds.size() * sizeof(ds_float));

  const std::size_t n_scratch = (need_bg && sloped) ? static_cast<std::size_t>(n_b * 4 * train) : 0U;
  const std::size_t n_median = need_bg ? static_cast<std::size_t>(4 * n_b) : 0U;
  const std::size_t n_csum = need_csum ? static_cast<std::size_t>(n_b * (n_cells + 1)) : 0U;
  const std::size_t n_slope = need_csum ? static_cast<std::size_t>(2 * n_b) : 0U;
  const std::size_t n_hull_scr = (with_hull && k_hi > 64 && k_hi < m_blocks) ? n * static_cast<std::size_t>(k_hi) : 0U;

  SharedMetalBuffer b_scratch = SharedMetalBuffer::alloc(device, n_scratch * sizeof(float), false);
  SharedMetalBuffer b_median = SharedMetalBuffer::alloc(device, n_median * sizeof(ds_float), true);
  SharedMetalBuffer b_csum = SharedMetalBuffer::alloc(device, n_csum * sizeof(ds_float), false);
  SharedMetalBuffer b_slope = SharedMetalBuffer::alloc(device, n_slope * sizeof(ds_float), false);
  SharedMetalBuffer b_level = SharedMetalBuffer::alloc(device, (level_out != nullptr ? n : 1U) * sizeof(ds_float), false);
  SharedMetalBuffer b_bg = SharedMetalBuffer::wrap_or_upload(device, background_out, n * sizeof(float), true);
  SharedMetalBuffer b_peak = SharedMetalBuffer::wrap_or_upload(device, peak_out, n * sizeof(float), true);
  SharedMetalBuffer b_flag = SharedMetalBuffer::wrap_or_upload(device, flag_out, n * sizeof(unsigned char), true);
  SharedMetalBuffer b_hscr = SharedMetalBuffer::alloc(device, n_hull_scr * sizeof(float), false);
  SharedMetalBuffer b_hstat = with_hull && hull_stat_out != nullptr
                                  ? SharedMetalBuffer::wrap_or_upload(device, hull_stat_out, n * sizeof(float), true)
                                  : SharedMetalBuffer::alloc(device, 16U, true);
  SharedMetalBuffer b_hequiv = with_hull && hull_equiv_out != nullptr
                                   ? SharedMetalBuffer::wrap_or_upload(device, hull_equiv_out, n * sizeof(float), true)
                                   : SharedMetalBuffer::alloc(device, 16U, true);

  MetalDetMedianParams mp{n_b, n_cells, train, 0};
  MetalDetRowParams rp{n_b, n_cells, train, (!use_given && sloped) ? 1 : 0, 0};
  MetalDetCellParams cp{n_b, n_cells, fine_stride, fine_offset,
                        static_cast<std::int64_t>(cells.size()), k, guard, train,
                        level_out != nullptr ? 1 : 0, has_so ? 1 : 0};
  MetalDetHullParams hp{n_b, n_cells, m_blocks, bc, k_hi, hull_guard, train, use_given ? 1 : 0, has_hso ? 1 : 0};

  SharedMetalBuffer b_mp = SharedMetalBuffer::wrap_or_upload(device, &mp, sizeof(mp));
  SharedMetalBuffer b_rp = SharedMetalBuffer::wrap_or_upload(device, &rp, sizeof(rp));
  SharedMetalBuffer b_cp = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
  SharedMetalBuffer b_hp = SharedMetalBuffer::wrap_or_upload(device, &hp, sizeof(hp));

  id<MTLComputePipelineState> pso_med = (need_bg && sloped) ? live_pso(device, "detector_median_kernel") : nil;
  id<MTLComputePipelineState> pso_row = need_csum ? live_pso(device, "detector_row_kernel") : nil;
  id<MTLComputePipelineState> pso_cell = use_given ? live_pso(device, "detector_given_cell_kernel")
                                                   : live_pso(device, "detector_cell_kernel");
  id<MTLComputePipelineState> pso_hull = with_hull ? live_pso(device, "detector_hull_kernel") : nil;

  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    if (pso_med != nil) {
      [enc setBuffer:b_mp.handle() offset:0 atIndex:0];
      [enc setBuffer:h_mean offset:0 atIndex:1];
      [enc setBuffer:b_scratch.handle() offset:0 atIndex:2];
      [enc setBuffer:b_median.handle() offset:0 atIndex:3];
      metal_encode_1d(enc, pso_med, 4 * n_b);
    }
    if (pso_row != nil) {
      [enc setBuffer:b_rp.handle() offset:0 atIndex:0];
      [enc setBuffer:h_mean offset:0 atIndex:1];
      [enc setBuffer:b_median.handle() offset:0 atIndex:2];
      [enc setBuffer:b_csum.handle() offset:0 atIndex:3];
      [enc setBuffer:b_slope.handle() offset:0 atIndex:4];
      metal_encode_1d(enc, pso_row, n_b);
    }
    if (use_given) {
      [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
      [enc setBuffer:h_fine offset:0 atIndex:1];
      [enc setBuffer:b_csum.handle() offset:0 atIndex:2];
      [enc setBuffer:h_given_ds offset:0 atIndex:3];
      [enc setBuffer:b_thr.handle() offset:0 atIndex:4];
      [enc setBuffer:b_cells.handle() offset:0 atIndex:5];
      [enc setBuffer:b_level.handle() offset:0 atIndex:6];
      [enc setBuffer:b_bg.handle() offset:0 atIndex:7];
      [enc setBuffer:b_peak.handle() offset:0 atIndex:8];
      [enc setBuffer:b_flag.handle() offset:0 atIndex:9];
      metal_encode_1d(enc, pso_cell, n_b * n_cells);
    } else {
      [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
      [enc setBuffer:h_fine offset:0 atIndex:1];
      [enc setBuffer:b_csum.handle() offset:0 atIndex:2];
      [enc setBuffer:b_slope.handle() offset:0 atIndex:3];
      [enc setBuffer:b_off.handle() offset:0 atIndex:4];
      [enc setBuffer:b_thr.handle() offset:0 atIndex:5];
      [enc setBuffer:b_cells.handle() offset:0 atIndex:6];
      [enc setBuffer:b_level.handle() offset:0 atIndex:7];
      [enc setBuffer:b_bg.handle() offset:0 atIndex:8];
      [enc setBuffer:b_peak.handle() offset:0 atIndex:9];
      [enc setBuffer:b_flag.handle() offset:0 atIndex:10];
      [enc setBuffer:b_so.handle() offset:0 atIndex:11];
      metal_encode_1d(enc, pso_cell, n_b * n_cells);
    }
    if (pso_hull != nil) {
      id<MTLBuffer> dummy = b_off.handle();
      [enc setBuffer:b_hp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_csum.handle() offset:0 atIndex:1];
      [enc setBuffer:b_slope.handle() offset:0 atIndex:2];
      [enc setBuffer:(use_given ? h_given_ds : dummy) offset:0 atIndex:3];
      [enc setBuffer:b_peak.handle() offset:0 atIndex:4];
      [enc setBuffer:b_hoff.handle() offset:0 atIndex:5];
      [enc setBuffer:b_thr.handle() offset:0 atIndex:6];
      [enc setBuffer:b_hthr.handle() offset:0 atIndex:7];
      [enc setBuffer:b_hscr.handle() offset:0 atIndex:8];
      [enc setBuffer:b_flag.handle() offset:0 atIndex:9];
      [enc setBuffer:b_hstat.handle() offset:0 atIndex:10];
      [enc setBuffer:b_hequiv.handle() offset:0 atIndex:11];
      [enc setBuffer:b_hso.handle() offset:0 atIndex:12];
      metal_encode_1d(enc, pso_hull, n_b * n_cells);
    }
  });

  if (level_out != nullptr) {
    const auto* lev_ds = b_level.as<ds_float>();
    for (std::size_t i = 0; i < n; ++i) level_out[i] = ds_to_double(lev_ds[i]);
  }
  b_bg.download(background_out, n * sizeof(float));
  b_peak.download(peak_out, n * sizeof(float));
  b_flag.download(flag_out, n * sizeof(unsigned char));
  if (with_hull && hull_stat_out != nullptr) b_hstat.download(hull_stat_out, n * sizeof(float));
  if (with_hull && hull_equiv_out != nullptr) b_hequiv.download(hull_equiv_out, n * sizeof(float));
}

SharedMetalBuffer farfield_metal_shared(const float* samples, const float* w, const double* tau,
                                        std::int64_t n, std::int64_t n_el, std::int64_t n_b,
                                        double df, double fc, BeamformProfile& profile, int device) {
  BeamformStopwatch watch;
  const auto x_floats = static_cast<std::size_t>(2 * n_el * n);
  const auto b_floats = static_cast<std::size_t>(2 * n_b * n);
  SharedMetalBuffer b_x = SharedMetalBuffer::alloc(device, x_floats * sizeof(float), false);
  std::memcpy(b_x.contents(), samples, x_floats * sizeof(float));
  SharedMetalBuffer b_w = SharedMetalBuffer::wrap_or_upload(device, w, static_cast<std::size_t>(n_el) * sizeof(float));
  const std::vector<ds_float> tau_ds = to_ds_vector(tau, static_cast<std::size_t>(n_b * n_el));
  SharedMetalBuffer b_tau = SharedMetalBuffer::wrap_or_upload(device, tau_ds.data(), tau_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_beams = SharedMetalBuffer::alloc(device, b_floats * sizeof(float), false);
  watch.lap(profile.transfer);

  metal_vdsp_fft_batched(b_x.as<float>(), n, n_el, false);
  watch.lap(profile.transform);

  MetalFarfieldParams fp{n, n_el, n_b * n, ds_from_double(df), ds_from_double(fc), 1.0f / static_cast<float>(n), 0.0f};
  SharedMetalBuffer b_fp = SharedMetalBuffer::wrap_or_upload(device, &fp, sizeof(fp));
  id<MTLComputePipelineState> pso = live_pso(device, "farfield_sum_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_fp.handle() offset:0 atIndex:0];
    [enc setBuffer:b_x.handle() offset:0 atIndex:1];
    [enc setBuffer:b_w.handle() offset:0 atIndex:2];
    [enc setBuffer:b_tau.handle() offset:0 atIndex:3];
    [enc setBuffer:b_beams.handle() offset:0 atIndex:4];
    metal_encode_1d(enc, pso, n_b * n);
  });
  watch.lap(profile.sum);

  metal_vdsp_fft_batched(b_beams.as<float>(), n, n_b, true);
  watch.lap(profile.transform);
  ++profile.farfield_calls;
  return b_beams;
}

}  // namespace

// ============================================================================
// 1. Multiscale Detector Entry Points
// ============================================================================

void multiscale_cells_metal(const float* fine, std::int64_t fine_stride, std::int64_t fine_offset,
                            const float* cell_mean, std::int64_t n_b, std::int64_t n_cells,
                            std::int64_t guard, std::int64_t train, bool sloped,
                            const std::vector<double>& offset, const std::vector<double>& threshold,
                            const std::vector<std::int64_t>& cells, std::int64_t k,
                            std::int64_t m_blocks, std::int64_t bc, std::int64_t k_hi,
                            std::int64_t hull_guard, const std::vector<double>& hull_offset,
                            const std::vector<double>& hull_thr,
                            const std::vector<double>& so_inv_bias, const std::vector<double>& hull_so_inv_bias,
                            const double* given_level,
                            double* level, float* background, float* peak, unsigned char* flag,
                            float* hull_stat, float* hull_equiv, int device) {
  if (n_b <= 0 || n_cells <= 0) return;
  (void)metal_get_device(device);
  const auto n = static_cast<std::size_t>(n_b * n_cells);
  const auto n_fine = static_cast<std::size_t>(n_b * fine_stride);

  SharedMetalBuffer b_fine = SharedMetalBuffer::wrap_or_upload(device, fine, n_fine * sizeof(float));
  SharedMetalBuffer b_mean = SharedMetalBuffer::wrap_or_upload(device, cell_mean, n * sizeof(float));
  SharedMetalBuffer b_given;
  if (given_level != nullptr) {
    const std::vector<ds_float> g_ds = to_ds_vector(given_level, n);
    b_given = SharedMetalBuffer::wrap_or_upload(device, g_ds.data(), n * sizeof(ds_float));
  } else {
    b_given = SharedMetalBuffer::alloc(device, 16U, true);
  }

  run_detector_handles(device, b_fine.handle(), b_mean.handle(), b_given.handle(), given_level != nullptr,
                       fine_stride, fine_offset, n_b, n_cells, guard, train, sloped,
                       offset, threshold, cells, k, m_blocks, bc, k_hi, hull_guard,
                       hull_offset, hull_thr, so_inv_bias, hull_so_inv_bias,
                       level, background, peak, flag, hull_stat, hull_equiv);
}

bool multiscale_cells_metal_resident(const SweepBankDeviceMaps& dm, std::int64_t fine_stride,
                                     std::int64_t fine_offset, std::int64_t n_b, std::int64_t n_cells,
                                     std::int64_t guard, std::int64_t train, bool sloped,
                                     const std::vector<double>& offset, const std::vector<double>& threshold,
                                     const std::vector<std::int64_t>& cells, std::int64_t k,
                                     std::int64_t m_blocks, std::int64_t bc, std::int64_t k_hi,
                                     std::int64_t hull_guard, const std::vector<double>& hull_offset,
                                     const std::vector<double>& hull_thr,
                                     const std::vector<double>& so_inv_bias, const std::vector<double>& hull_so_inv_bias,
                                     bool use_given_level,
                                     double* level, float* background, float* peak, unsigned char* flag,
                                     float* hull_stat, float* hull_equiv, int device) {
#if !SONAR_HAVE_CUDA
  const auto n = static_cast<std::size_t>(n_b * n_cells);
  if (dm.device != device || dm.n_b != n_b || dm.n_cells != n_cells ||
      dm.fine_stride != fine_stride || dm.fine_offset != fine_offset ||
      dm.fine.handle() == nil || dm.cell_mean.handle() == nil ||
      dm.cell_mean.size_bytes() != n * sizeof(float)) {
    return false;
  }
  if (use_given_level && (!dm.has_given_level || dm.given_level_ds.handle() == nil ||
                          dm.given_level_ds.size_bytes() != n * sizeof(ds_float))) {
    return false;
  }
  (void)metal_get_device(device);
  run_detector_handles(device, dm.fine.handle(), dm.cell_mean.handle(),
                       use_given_level ? dm.given_level_ds.handle() : dm.fine.handle(), use_given_level,
                       fine_stride, fine_offset, n_b, n_cells, guard, train, sloped,
                       offset, threshold, cells, k, m_blocks, bc, k_hi, hull_guard,
                       hull_offset, hull_thr, so_inv_bias, hull_so_inv_bias,
                       level, background, peak, flag, hull_stat, hull_equiv);
  return true;
#else
  (void)dm; (void)fine_stride; (void)fine_offset; (void)n_b; (void)n_cells;
  (void)guard; (void)train; (void)sloped; (void)offset; (void)threshold;
  (void)cells; (void)k; (void)m_blocks; (void)bc; (void)k_hi; (void)hull_guard;
  (void)hull_offset; (void)hull_thr; (void)so_inv_bias; (void)hull_so_inv_bias;
  (void)use_given_level; (void)level;
  (void)background; (void)peak; (void)flag; (void)hull_stat; (void)hull_equiv; (void)device;
  return false;
#endif
}

// ============================================================================
// 2. Batched Doppler Sweep & Tone Banks
// ============================================================================

void clear_doppler_metal_filter_cache() {
  const std::lock_guard<std::mutex> lock(g_metal_filter_mutex);
  g_metal_filters.clear();
  g_metal_profiles.clear();
}

std::int64_t doppler_metal_working_set_bytes(int device) {
  return metal_runtime_recommended_working_set_bytes(device);
}

std::shared_ptr<SweepBankDeviceMaps> sweep_bank_metal(
    const SweepBankBatchedInput& in, const SweepBankBatchedOutput& out,
    DopplerProfile& prof, int device, bool keep_device_maps) {
  (void)metal_get_device(device);
  BeamformStopwatch watch;
  const auto sz = [](std::int64_t v) { return static_cast<std::size_t>(v > 0 ? v : 0); };

  const std::int64_t stride = in.n_cells * in.k;
  const std::int64_t n_pts = in.n_b * stride;
  const std::int64_t kept = in.n_cells - in.skip;
  const std::int64_t n_ch = in.n_ch;
  const std::int64_t n = in.n;
  const std::int64_t n_rows = std::max<std::int64_t>(in.n_rows, 1);
  const bool fuse_max = (n_rows == 1) && !in.cfar;

  std::vector<std::int64_t> lengths(in.n_fft, in.n_fft + in.n_h);
  std::int64_t max_fft = 1;
  for (std::int64_t v : lengths) max_fft = std::max(max_fft, v);
  const std::int64_t batch = std::clamp<std::int64_t>(in.batch, 1, std::max<std::int64_t>(in.n_h, 1));
  const std::vector<std::int64_t> runs = sweep_bank_runs(lengths, batch);

  std::vector<double> legacy_starts;
  const double* host_starts = in.start_times;
  if (host_starts == nullptr && in.groups != nullptr) {
    legacy_starts.resize(sz(in.n_h));
    for (std::int64_t h = 0; h < in.n_h; ++h) legacy_starts[sz(h)] = in.groups[h].start_time;
    host_starts = legacy_starts.data();
  }
  const recon::BpGroup* host_row_groups = in.row_groups != nullptr ? in.row_groups : in.groups;
  const std::int64_t zero_offset = 0;
  const std::int64_t* host_row_offsets = in.row_ch_offsets != nullptr ? in.row_ch_offsets : &zero_offset;
  const Vec3d* host_row_origins = in.row_origins != nullptr ? in.row_origins : &in.origin;
  const Vec3d* host_row_dirs = in.row_dirs != nullptr ? in.row_dirs : in.dirs;

  std::vector<MetalLiveBpGroup> m_groups(sz(n_rows));
  for (std::int64_t r = 0; r < n_rows; ++r) m_groups[sz(r)] = pack_live_group(host_row_groups[r]);
  std::vector<MetalLiveBpRecord> m_records(sz(n_ch));
  for (std::int64_t c = 0; c < n_ch; ++c) m_records[sz(c)] = pack_live_record(in.records[c]);
  std::vector<ds_vec3> m_dirs(sz(n_rows * in.n_b));
  for (std::int64_t i = 0; i < n_rows * in.n_b; ++i) m_dirs[sz(i)] = ds_vec3_from_double(host_row_dirs[i]);
  const std::vector<ds_float> m_starts = to_ds_vector(host_starts, sz(in.n_h));
  const std::vector<ds_float> m_ranges = to_ds_vector(in.ranges, sz(stride));
  watch.lap(prof.prepare);

  std::shared_ptr<MetalFilterBankEntry> filter_ref;
  if (in.filter_bank_id != 0 && in.packed_filters != nullptr && in.packed_filter_floats > 0) {
    filter_ref = cached_metal_filters(device, in.filter_bank_id, in.packed_filters, in.packed_filter_floats, prof);
  }

  SharedMetalBuffer b_in = SharedMetalBuffer::wrap_or_upload(device, in.samples, sz(2 * n_ch * n) * sizeof(float));
  SharedMetalBuffer b_groups = SharedMetalBuffer::wrap_or_upload(device, m_groups.data(), m_groups.size() * sizeof(MetalLiveBpGroup));
  SharedMetalBuffer b_records = SharedMetalBuffer::wrap_or_upload(device, m_records.data(), m_records.size() * sizeof(MetalLiveBpRecord));
  SharedMetalBuffer b_starts = SharedMetalBuffer::wrap_or_upload(device, m_starts.data(), m_starts.size() * sizeof(ds_float));
  SharedMetalBuffer b_dirs = SharedMetalBuffer::wrap_or_upload(device, m_dirs.data(), m_dirs.size() * sizeof(ds_vec3));
  SharedMetalBuffer b_ranges = SharedMetalBuffer::wrap_or_upload(device, m_ranges.data(), m_ranges.size() * sizeof(ds_float));
  SharedMetalBuffer b_first = SharedMetalBuffer::wrap_or_upload(device, in.first, sz(in.n_b) * sizeof(std::int64_t));

  SharedMetalBuffer b_x = SharedMetalBuffer::alloc(device, sz(2 * n_ch * max_fft) * sizeof(float), false);
  SharedMetalBuffer b_y = SharedMetalBuffer::alloc(device, sz(2 * batch * n_ch * max_fft) * sizeof(float), false);
  SharedMetalBuffer b_c = SharedMetalBuffer::alloc(device, sz(2 * batch * n_ch * n) * sizeof(float), false);
  SharedMetalBuffer b_pwr = SharedMetalBuffer::alloc(device, sz(fuse_max ? 1 : batch * n_pts) * sizeof(float), false);
  SharedMetalBuffer b_best = SharedMetalBuffer::alloc(device, sz(n_pts) * sizeof(float), false);
  SharedMetalBuffer b_which = SharedMetalBuffer::alloc(device, sz(n_pts) * sizeof(std::int32_t), false);
  SharedMetalBuffer b_cells = SharedMetalBuffer::alloc(device, sz(in.n_b * in.n_cells) * sizeof(float), false);

  const std::int64_t rows = in.cfar ? batch * in.n_b : 0;
  const std::int64_t kc = in.cfar ? std::max<std::int64_t>(kept, 0) : 0;
  SharedMetalBuffer b_cell_ratio = SharedMetalBuffer::alloc(device, sz(in.cfar ? in.n_b * in.n_cells : 1) * sizeof(float), false);
  SharedMetalBuffer b_reference = SharedMetalBuffer::alloc(device, sz(in.cfar ? in.n_b * in.n_cells : 1) * sizeof(ds_float), true);
  SharedMetalBuffer b_cellmean = SharedMetalBuffer::alloc(device, sz(rows * kc) * sizeof(float), false);
  SharedMetalBuffer b_scratch = SharedMetalBuffer::alloc(device, sz(in.cfar && in.sloped ? 4 * rows * in.train : 1) * sizeof(float), false);
  SharedMetalBuffer b_median = SharedMetalBuffer::alloc(device, sz(4 * rows) * sizeof(ds_float), true);
  SharedMetalBuffer b_csum = SharedMetalBuffer::alloc(device, sz(rows * (kc + 1)) * sizeof(ds_float), false);
  SharedMetalBuffer b_slope = SharedMetalBuffer::alloc(device, sz(2 * rows) * sizeof(ds_float), false);
  SharedMetalBuffer b_level = SharedMetalBuffer::alloc(device, sz(rows * kc) * sizeof(ds_float), false);
  SharedMetalBuffer b_bg = SharedMetalBuffer::alloc(device, sz(rows * kc) * sizeof(float), false);
  SharedMetalBuffer b_peak = SharedMetalBuffer::alloc(device, sz(rows * kc) * sizeof(float), false);
  SharedMetalBuffer b_flag = SharedMetalBuffer::alloc(device, sz(rows * kc) * sizeof(unsigned char), false);

  const std::vector<ds_float> zeros_ds(sz(std::max<std::int64_t>(kc, 1)), ds_float{0.0f, 0.0f});
  const std::vector<ds_float> off_ds = in.cfar && in.offset != nullptr ? to_ds_vector(in.offset, sz(kc)) : zeros_ds;
  const std::int64_t scale_cells = 0;
  SharedMetalBuffer b_offset = SharedMetalBuffer::wrap_or_upload(device, off_ds.data(), off_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_threshold = SharedMetalBuffer::wrap_or_upload(device, zeros_ds.data(), zeros_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_scales = SharedMetalBuffer::wrap_or_upload(device, &scale_cells, sizeof(std::int64_t));
  watch.lap(prof.transfer);

  // Initialize running fold arrays.
  {
    MetalBankFillParams fp1{n_pts, -1.0f, 1};
    SharedMetalBuffer b_fp1 = SharedMetalBuffer::wrap_or_upload(device, &fp1, sizeof(fp1));
    MetalBankFillParams fp2{in.n_b * in.n_cells, -1.0f, 0};
    SharedMetalBuffer b_fp2 = SharedMetalBuffer::wrap_or_upload(device, &fp2, sizeof(fp2));
    id<MTLComputePipelineState> pso_fill = live_pso(device, "bank_fill_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_fp1.handle() offset:0 atIndex:0];
      [enc setBuffer:b_best.handle() offset:0 atIndex:1];
      [enc setBuffer:b_which.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_fill, n_pts);
      if (in.cfar) {
        [enc setBuffer:b_fp2.handle() offset:0 atIndex:0];
        [enc setBuffer:b_cell_ratio.handle() offset:0 atIndex:1];
        [enc setBuffer:b_which.handle() offset:0 atIndex:2];
        metal_encode_1d(enc, pso_fill, in.n_b * in.n_cells);
      }
    });
  }
  watch.lap(prof.fold);

  id<MTLComputePipelineState> pso_pad = live_pso(device, "bank_pad_kernel");
  id<MTLComputePipelineState> pso_mul = live_pso(device, "bank_multiply_kernel");
  id<MTLComputePipelineState> pso_crop = live_pso(device, "bank_crop_kernel");
  id<MTLComputePipelineState> pso_bp = live_pso(device, "bank_bp_row_kernel");
  id<MTLComputePipelineState> pso_fold_max = live_pso(device, "bank_fold_max_kernel");
  id<MTLComputePipelineState> pso_cell_mean = in.cfar ? live_pso(device, "bank_cell_mean_kernel") : nil;
  id<MTLComputePipelineState> pso_det_med = (in.cfar && in.sloped) ? live_pso(device, "detector_median_kernel") : nil;
  id<MTLComputePipelineState> pso_det_row = in.cfar ? live_pso(device, "detector_row_kernel") : nil;
  id<MTLComputePipelineState> pso_det_cell = in.cfar ? live_pso(device, "detector_cell_kernel") : nil;
  id<MTLComputePipelineState> pso_norm_fold = in.cfar ? live_pso(device, "bank_norm_fold_kernel") : nil;

  std::int64_t x_fft = -1;
  for (std::size_t r = 0; r + 1U < runs.size(); r += 2U) {
    const std::int64_t h0 = runs[r];
    const std::int64_t hc = runs[r + 1U];
    const std::int64_t nf = lengths[sz(h0)];

    SharedMetalBuffer staged_h;
    id<MTLBuffer> h_buf = nil;
    NSUInteger h_byte_offset = 0;
    if (filter_ref != nullptr && in.filter_offsets != nullptr) {
      h_buf = filter_ref->buffer.handle();
      h_byte_offset = static_cast<NSUInteger>(2U * in.filter_offsets[sz(h0)] * sizeof(float));
    } else {
      std::vector<float> tmp(sz(2 * hc * nf));
      for (std::int64_t t = 0; t < hc; ++t) {
        std::memcpy(tmp.data() + 2 * t * nf, in.filters[h0 + t], sz(2 * nf) * sizeof(float));
      }
      staged_h = SharedMetalBuffer::wrap_or_upload(device, tmp.data(), tmp.size() * sizeof(float));
      h_buf = staged_h.handle();
    }
    watch.lap(prof.transfer);

    if (nf != x_fft) {
      MetalBankPadParams pp{n, nf, n_ch * nf, 0};
      SharedMetalBuffer b_pp = SharedMetalBuffer::wrap_or_upload(device, &pp, sizeof(pp));
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_pp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_in.handle() offset:0 atIndex:1];
        [enc setBuffer:b_x.handle() offset:0 atIndex:2];
        metal_encode_1d(enc, pso_pad, n_ch * nf);
      });
      metal_vdsp_fft_batched(b_x.as<float>(), nf, n_ch, false);
      x_fft = nf;
    }

    {
      MetalBankMulParams mp{n_ch, nf, hc * n_ch * nf, 0};
      SharedMetalBuffer b_mp = SharedMetalBuffer::wrap_or_upload(device, &mp, sizeof(mp));
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_mp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_x.handle() offset:0 atIndex:1];
        [enc setBuffer:h_buf offset:h_byte_offset atIndex:2];
        [enc setBuffer:b_y.handle() offset:0 atIndex:3];
        metal_encode_1d(enc, pso_mul, hc * n_ch * nf);
      });
      metal_vdsp_fft_batched(b_y.as<float>(), nf, hc * n_ch, true);
      MetalBankCropParams cp{n, nf, hc * n_ch * n, 1.0f / static_cast<float>(nf), 0.0f};
      SharedMetalBuffer b_cp = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_y.handle() offset:0 atIndex:1];
        [enc setBuffer:b_c.handle() offset:0 atIndex:2];
        metal_encode_1d(enc, pso_crop, hc * n_ch * n);
      });
    }
    watch.lap(prof.compress);

    if (!fuse_max) b_pwr.zero();
    for (std::int64_t row = 0; row < n_rows; ++row) {
      MetalBankBpRowParams rp{};
      rp.origin = ds_vec3_from_double(host_row_origins[row]);
      rp.per_beam = in.per_beam;
      rp.h0 = h0;
      rp.hc = hc;
      rp.total_ch = n_ch;
      rp.row_ch_offset = host_row_offsets[row];
      rp.n_pts = n_pts;
      rp.stride = stride;
      rp.interp = static_cast<std::int32_t>(in.bp.interp);
      rp.stop_and_hop = in.bp.stop_and_hop ? 1 : 0;
      rp.directivity_weight = in.bp.directivity_weight ? 1 : 0;
      rp.spreading = in.bp.spreading;
      rp.fuse_max = fuse_max ? 1 : 0;
      rp.accumulate_row = row > 0 ? 1 : 0;
      rp.fov_factor = in.bp.fov_factor;

      SharedMetalBuffer b_rp = SharedMetalBuffer::wrap_or_upload(device, &rp, sizeof(rp));
      const NSUInteger grp_off = static_cast<NSUInteger>(sz(row) * sizeof(MetalLiveBpGroup));
      const NSUInteger dir_off = static_cast<NSUInteger>(sz(row * in.n_b) * sizeof(ds_vec3));
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_rp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_groups.handle() offset:grp_off atIndex:1];
        [enc setBuffer:b_records.handle() offset:0 atIndex:2];
        [enc setBuffer:b_c.handle() offset:0 atIndex:3];
        [enc setBuffer:b_starts.handle() offset:0 atIndex:4];
        [enc setBuffer:b_dirs.handle() offset:dir_off atIndex:5];
        [enc setBuffer:b_ranges.handle() offset:0 atIndex:6];
        [enc setBuffer:b_first.handle() offset:0 atIndex:7];
        [enc setBuffer:b_pwr.handle() offset:0 atIndex:8];
        [enc setBuffer:b_best.handle() offset:0 atIndex:9];
        [enc setBuffer:b_which.handle() offset:0 atIndex:10];
        metal_encode_1d(enc, pso_bp, n_pts);
      });
    }
    watch.lap(prof.map);

    if (!in.cfar) {
      if (!fuse_max) {
        MetalBankFoldMaxParams fmp{in.per_beam, h0, hc, n_pts, stride, 0};
        SharedMetalBuffer b_fmp = SharedMetalBuffer::wrap_or_upload(device, &fmp, sizeof(fmp));
        metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
          [enc setBuffer:b_fmp.handle() offset:0 atIndex:0];
          [enc setBuffer:b_pwr.handle() offset:0 atIndex:1];
          [enc setBuffer:b_first.handle() offset:0 atIndex:2];
          [enc setBuffer:b_best.handle() offset:0 atIndex:3];
          [enc setBuffer:b_which.handle() offset:0 atIndex:4];
          metal_encode_1d(enc, pso_fold_max, n_pts);
        });
      }
    } else if (kc > 0) {
      const std::int64_t nr = hc * in.n_b;
      MetalBankCellMeanParams cmp{in.n_b, stride, in.k, in.skip, kc, nr * kc};
      MetalDetMedianParams dmp{nr, kc, in.train, 0};
      MetalDetRowParams drp{nr, kc, in.train, in.sloped ? 1 : 0, 0};
      MetalDetCellParams dcp{nr, kc, kc, 0, 1, 1, in.guard, in.train, 1, 0};
      MetalBankNormFoldParams nfp{in.per_beam, h0, hc, in.n_b, stride, in.n_cells, in.k, in.skip, kc, in.n_b * kc};

      SharedMetalBuffer b_cmp = SharedMetalBuffer::wrap_or_upload(device, &cmp, sizeof(cmp));
      SharedMetalBuffer b_dmp = SharedMetalBuffer::wrap_or_upload(device, &dmp, sizeof(dmp));
      SharedMetalBuffer b_drp = SharedMetalBuffer::wrap_or_upload(device, &drp, sizeof(drp));
      SharedMetalBuffer b_dcp = SharedMetalBuffer::wrap_or_upload(device, &dcp, sizeof(dcp));
      SharedMetalBuffer b_nfp = SharedMetalBuffer::wrap_or_upload(device, &nfp, sizeof(nfp));

      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_cmp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_pwr.handle() offset:0 atIndex:1];
        [enc setBuffer:b_cellmean.handle() offset:0 atIndex:2];
        metal_encode_1d(enc, pso_cell_mean, nr * kc);

        if (pso_det_med != nil) {
          [enc setBuffer:b_dmp.handle() offset:0 atIndex:0];
          [enc setBuffer:b_cellmean.handle() offset:0 atIndex:1];
          [enc setBuffer:b_scratch.handle() offset:0 atIndex:2];
          [enc setBuffer:b_median.handle() offset:0 atIndex:3];
          metal_encode_1d(enc, pso_det_med, 4 * nr);
        }

        [enc setBuffer:b_drp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_cellmean.handle() offset:0 atIndex:1];
        [enc setBuffer:b_median.handle() offset:0 atIndex:2];
        [enc setBuffer:b_csum.handle() offset:0 atIndex:3];
        [enc setBuffer:b_slope.handle() offset:0 atIndex:4];
        metal_encode_1d(enc, pso_det_row, nr);

        [enc setBuffer:b_dcp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_cellmean.handle() offset:0 atIndex:1];
        [enc setBuffer:b_csum.handle() offset:0 atIndex:2];
        [enc setBuffer:b_slope.handle() offset:0 atIndex:3];
        [enc setBuffer:b_offset.handle() offset:0 atIndex:4];
        [enc setBuffer:b_threshold.handle() offset:0 atIndex:5];
        [enc setBuffer:b_scales.handle() offset:0 atIndex:6];
        [enc setBuffer:b_level.handle() offset:0 atIndex:7];
        [enc setBuffer:b_bg.handle() offset:0 atIndex:8];
        [enc setBuffer:b_peak.handle() offset:0 atIndex:9];
        [enc setBuffer:b_flag.handle() offset:0 atIndex:10];
        metal_encode_1d(enc, pso_det_cell, nr * kc);

        [enc setBuffer:b_nfp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_pwr.handle() offset:0 atIndex:1];
        [enc setBuffer:b_level.handle() offset:0 atIndex:2];
        [enc setBuffer:b_cellmean.handle() offset:0 atIndex:3];
        [enc setBuffer:b_first.handle() offset:0 atIndex:4];
        [enc setBuffer:b_best.handle() offset:0 atIndex:5];
        [enc setBuffer:b_cell_ratio.handle() offset:0 atIndex:6];
        [enc setBuffer:b_reference.handle() offset:0 atIndex:7];
        [enc setBuffer:b_which.handle() offset:0 atIndex:8];
        metal_encode_1d(enc, pso_norm_fold, in.n_b * kc);
      });
    }
    watch.lap(prof.fold);
    prof.hypotheses += hc;
    ++prof.batches;
  }

  if (!in.cfar) {
    MetalBankCellsMaxParams cm{stride, in.k, in.n_cells, in.n_b * in.n_cells};
    SharedMetalBuffer b_cm = SharedMetalBuffer::wrap_or_upload(device, &cm, sizeof(cm));
    id<MTLComputePipelineState> pso_cm = live_pso(device, "bank_cells_of_max_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_cm.handle() offset:0 atIndex:0];
      [enc setBuffer:b_best.handle() offset:0 atIndex:1];
      [enc setBuffer:b_cells.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_cm, in.n_b * in.n_cells);
    });
  } else {
    MetalBankNormMapParams nm{stride, in.k, in.n_cells, in.skip, in.n_b * in.n_cells, 0};
    SharedMetalBuffer b_nm = SharedMetalBuffer::wrap_or_upload(device, &nm, sizeof(nm));
    id<MTLComputePipelineState> pso_nm = live_pso(device, "bank_norm_map_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_nm.handle() offset:0 atIndex:0];
      [enc setBuffer:b_best.handle() offset:0 atIndex:1];
      [enc setBuffer:b_cell_ratio.handle() offset:0 atIndex:2];
      [enc setBuffer:b_reference.handle() offset:0 atIndex:3];
      [enc setBuffer:b_cells.handle() offset:0 atIndex:4];
      metal_encode_1d(enc, pso_nm, in.n_b * in.n_cells);
    });
  }
  watch.lap(prof.fold);

  b_best.download(out.fine, sz(n_pts) * sizeof(float));
  b_which.download(out.which, sz(n_pts) * sizeof(std::int32_t));
  b_cells.download(out.cells, sz(in.n_b * in.n_cells) * sizeof(float));
  if (in.cfar && out.level != nullptr) {
    const auto* ref_ds = b_reference.as<ds_float>();
    for (std::size_t i = 0; i < sz(in.n_b * in.n_cells); ++i) {
      out.level[i] = ds_to_double(ref_ds[i]);
    }
  }

  std::shared_ptr<SweepBankDeviceMaps> res;
#if !SONAR_HAVE_CUDA
  if (keep_device_maps && kept > 0) {
    res = std::make_shared<SweepBankDeviceMaps>();
    res->device = device;
    res->n_b = in.n_b;
    res->n_cells = kept;
    res->fine_stride = stride;
    res->fine_offset = in.skip * in.k;
    res->fine = std::move(b_best);
    res->has_given_level = in.cfar;
    if (in.skip == 0) {
      res->cell_mean = std::move(b_cells);
      if (in.cfar) res->given_level_ds = std::move(b_reference);
    } else {
      SharedMetalBuffer b_kept_cells = SharedMetalBuffer::alloc(device, sz(in.n_b * kept) * sizeof(float), false);
      SharedMetalBuffer b_kept_lev = in.cfar ? SharedMetalBuffer::alloc(device, sz(in.n_b * kept) * sizeof(ds_float), false)
                                             : SharedMetalBuffer::alloc(device, 16U, true);
      MetalBankSliceParams sp{in.n_cells, in.skip, kept, in.n_b * kept};
      SharedMetalBuffer b_sp = SharedMetalBuffer::wrap_or_upload(device, &sp, sizeof(sp));
      id<MTLComputePipelineState> pso_sf = live_pso(device, "bank_slice_float_kernel");
      id<MTLComputePipelineState> pso_sd = in.cfar ? live_pso(device, "bank_slice_ds_kernel") : nil;
      metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:b_sp.handle() offset:0 atIndex:0];
        [enc setBuffer:b_cells.handle() offset:0 atIndex:1];
        [enc setBuffer:b_kept_cells.handle() offset:0 atIndex:2];
        metal_encode_1d(enc, pso_sf, in.n_b * kept);
        if (pso_sd != nil) {
          [enc setBuffer:b_sp.handle() offset:0 atIndex:0];
          [enc setBuffer:b_reference.handle() offset:0 atIndex:1];
          [enc setBuffer:b_kept_lev.handle() offset:0 atIndex:2];
          metal_encode_1d(enc, pso_sd, in.n_b * kept);
        }
      });
      res->cell_mean = std::move(b_kept_cells);
      res->given_level_ds = std::move(b_kept_lev);
    }
  }
#else
  (void)keep_device_maps;
#endif
  watch.lap(prof.transfer);
  ++prof.batched_calls;
  return res;
}

void compress_with_cached_filter_metal(float* samples, std::int64_t n_ch, std::int64_t n, std::int64_t nf,
                                       std::uint64_t bank_id, const float* host_packed, std::size_t packed_floats,
                                       std::size_t h_complex_offset, DopplerProfile& prof, int device) {
  if (n_ch <= 0 || n <= 0 || nf <= 0) return;
  (void)metal_get_device(device);
  const auto sz = [](std::int64_t v) { return static_cast<std::size_t>(v > 0 ? v : 0); };

  std::shared_ptr<MetalFilterBankEntry> filter_ref;
  SharedMetalBuffer staged_h;
  id<MTLBuffer> h_buf = nil;
  NSUInteger h_byte_offset = 0;
  if (bank_id != 0 && host_packed != nullptr && packed_floats > 0) {
    filter_ref = cached_metal_filters(device, bank_id, host_packed, packed_floats, prof, false);
    h_buf = filter_ref->buffer.handle();
    h_byte_offset = static_cast<NSUInteger>(2U * h_complex_offset * sizeof(float));
  } else {
    staged_h = SharedMetalBuffer::wrap_or_upload(device, host_packed + 2U * h_complex_offset, sz(2 * nf) * sizeof(float));
    h_buf = staged_h.handle();
  }

  BeamformStopwatch watch;
  SharedMetalBuffer b_in = SharedMetalBuffer::wrap_or_upload(device, samples, sz(2 * n_ch * n) * sizeof(float), true);
  SharedMetalBuffer b_x = SharedMetalBuffer::alloc(device, sz(2 * n_ch * nf) * sizeof(float), false);
  SharedMetalBuffer b_y = SharedMetalBuffer::alloc(device, sz(2 * n_ch * nf) * sizeof(float), false);
  watch.lap(prof.transfer);

  id<MTLComputePipelineState> pso_pad = live_pso(device, "bank_pad_kernel");
  id<MTLComputePipelineState> pso_mul = live_pso(device, "bank_multiply_kernel");
  id<MTLComputePipelineState> pso_crop = live_pso(device, "bank_crop_kernel");

  {
    MetalBankPadParams pp{n, nf, n_ch * nf, 0};
    SharedMetalBuffer b_pp = SharedMetalBuffer::wrap_or_upload(device, &pp, sizeof(pp));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_pp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_in.handle() offset:0 atIndex:1];
      [enc setBuffer:b_x.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_pad, n_ch * nf);
    });
    metal_vdsp_fft_batched(b_x.as<float>(), nf, n_ch, false);

    MetalBankMulParams mp{n_ch, nf, n_ch * nf, 0};
    SharedMetalBuffer b_mp = SharedMetalBuffer::wrap_or_upload(device, &mp, sizeof(mp));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_mp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_x.handle() offset:0 atIndex:1];
      [enc setBuffer:h_buf offset:h_byte_offset atIndex:2];
      [enc setBuffer:b_y.handle() offset:0 atIndex:3];
      metal_encode_1d(enc, pso_mul, n_ch * nf);
    });
    metal_vdsp_fft_batched(b_y.as<float>(), nf, n_ch, true);

    MetalBankCropParams cp{n, nf, n_ch * n, 1.0f / static_cast<float>(nf), 0.0f};
    SharedMetalBuffer b_cp = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_y.handle() offset:0 atIndex:1];
      [enc setBuffer:b_in.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_crop, n_ch * n);
    });
  }
  watch.lap(prof.compress);
  b_in.download(samples, sz(2 * n_ch * n) * sizeof(float));
  watch.lap(prof.transfer);
}

void tone_bank_metal(const ToneBankBatchedInput& in, float* power, float* ratio,
                     unsigned char* flag, DopplerProfile& prof, int device) {
  (void)metal_get_device(device);
  const auto sz = [](std::int64_t v) { return static_cast<std::size_t>(v > 0 ? v : 0); };
  const std::int64_t cells = in.n_b * in.J * in.NL;

  SharedMetalBuffer b_beams;
  if (in.beams == nullptr) {
    BeamformStopwatch watch;
    BeamformProfile unused;
    b_beams = farfield_metal_shared(in.samples, in.w, in.tau, in.n, in.n_el, in.n_b, in.df, in.fc, unused, device);
    watch.lap(prof.tone_beams);
  } else {
    BeamformStopwatch watch;
    b_beams = SharedMetalBuffer::wrap_or_upload(device, in.beams, sz(2 * in.n_b * in.n) * sizeof(float));
    watch.lap(prof.transfer);
  }

  BeamformStopwatch watch;
  SharedMetalBuffer b_buf = SharedMetalBuffer::alloc(device, sz(2 * in.n_b * in.N) * sizeof(float), false);
  SharedMetalBuffer b_dec = SharedMetalBuffer::alloc(device, sz(2 * in.n_b * in.M) * sizeof(float), false);
  const std::vector<ds_float> ph_ds = to_ds_vector(in.phasor, sz(2 * in.n_r * in.L));
  const std::vector<ds_float> fac_ds = to_ds_vector(in.factor, sz(2 * in.train + 1));
  std::vector<float> env_f(sz(in.J + 1));
  for (std::size_t i = 0; i < env_f.size(); ++i) env_f[i] = static_cast<float>(in.env[i]);

  SharedMetalBuffer b_ph = SharedMetalBuffer::wrap_or_upload(device, ph_ds.data(), ph_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_first = SharedMetalBuffer::wrap_or_upload(device, in.first, sz(in.n_b) * sizeof(std::int64_t));
  SharedMetalBuffer b_notch = SharedMetalBuffer::wrap_or_upload(device, in.notched, sz(in.n_b * in.J) * sizeof(unsigned char));
  SharedMetalBuffer b_fac = SharedMetalBuffer::wrap_or_upload(device, fac_ds.data(), fac_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_env = SharedMetalBuffer::wrap_or_upload(device, env_f.data(), env_f.size() * sizeof(float));
  SharedMetalBuffer b_power = SharedMetalBuffer::wrap_or_upload(device, power, sz(cells) * sizeof(float), true);
  SharedMetalBuffer b_ratio = SharedMetalBuffer::wrap_or_upload(device, ratio, sz(cells) * sizeof(float), true);
  SharedMetalBuffer b_flag = SharedMetalBuffer::wrap_or_upload(device, flag, sz(cells) * sizeof(unsigned char), true);
  watch.lap(prof.transfer);

  {
    MetalBankPadParams pp{in.n, in.N, in.n_b * in.N, 0};
    SharedMetalBuffer b_pp = SharedMetalBuffer::wrap_or_upload(device, &pp, sizeof(pp));
    id<MTLComputePipelineState> pso_pad = live_pso(device, "bank_pad_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_pp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_beams.handle() offset:0 atIndex:1];
      [enc setBuffer:b_buf.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_pad, in.n_b * in.N);
    });
  }
  metal_vdsp_fft_batched(b_buf.as<float>(), in.N, in.n_b, false);

  {
    MetalToneCutParams cp{in.N, in.M, in.h, in.shift, in.n_b * in.M, 0};
    SharedMetalBuffer b_cp = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
    id<MTLComputePipelineState> pso_cut = live_pso(device, "tone_cut_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_buf.handle() offset:0 atIndex:1];
      [enc setBuffer:b_dec.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_cut, in.n_b * in.M);
    });
  }
  metal_vdsp_fft_batched(b_dec.as<float>(), in.M, in.n_b, true);

  {
    MetalToneScaleParams sp{2 * in.n_b * in.M, 1.0f / static_cast<float>(in.M), 0.0f};
    MetalToneBankParams bp{in.M, in.L, in.H, in.J, in.NL, cells, ds_from_double(in.scale * in.scale / in.sw2)};
    SharedMetalBuffer b_sp = SharedMetalBuffer::wrap_or_upload(device, &sp, sizeof(sp));
    SharedMetalBuffer b_bp = SharedMetalBuffer::wrap_or_upload(device, &bp, sizeof(bp));
    id<MTLComputePipelineState> pso_sc = live_pso(device, "tone_scale_kernel");
    id<MTLComputePipelineState> pso_bk = live_pso(device, "tone_bank_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_sp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_dec.handle() offset:0 atIndex:1];
      metal_encode_1d(enc, pso_sc, 2 * in.n_b * in.M);

      [enc setBuffer:b_bp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_dec.handle() offset:0 atIndex:1];
      [enc setBuffer:b_ph.handle() offset:0 atIndex:2];
      [enc setBuffer:b_first.handle() offset:0 atIndex:3];
      [enc setBuffer:b_power.handle() offset:0 atIndex:4];
      metal_encode_1d(enc, pso_bk, cells);
    });
  }
  watch.lap(prof.tone_bank);

  {
    MetalToneCfarParams cp{in.J, in.NL, in.guard, in.train, cells, 0};
    MetalToneLeakParams lp{in.J, in.NL, cells, static_cast<float>(in.margin), 0.0f};
    SharedMetalBuffer b_cp = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
    SharedMetalBuffer b_lp = SharedMetalBuffer::wrap_or_upload(device, &lp, sizeof(lp));
    id<MTLComputePipelineState> pso_cfar = live_pso(device, "tone_cfar_kernel");
    id<MTLComputePipelineState> pso_leak = live_pso(device, "tone_leak_kernel");
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_cp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_power.handle() offset:0 atIndex:1];
      [enc setBuffer:b_notch.handle() offset:0 atIndex:2];
      [enc setBuffer:b_fac.handle() offset:0 atIndex:3];
      [enc setBuffer:b_ratio.handle() offset:0 atIndex:4];
      [enc setBuffer:b_flag.handle() offset:0 atIndex:5];
      metal_encode_1d(enc, pso_cfar, cells);

      [enc setBuffer:b_lp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_power.handle() offset:0 atIndex:1];
      [enc setBuffer:b_ratio.handle() offset:0 atIndex:2];
      [enc setBuffer:b_notch.handle() offset:0 atIndex:3];
      [enc setBuffer:b_env.handle() offset:0 atIndex:4];
      [enc setBuffer:b_flag.handle() offset:0 atIndex:5];
      metal_encode_1d(enc, pso_leak, cells);
    });
  }
  watch.lap(prof.tone_cfar);

  b_power.download(power, sz(cells) * sizeof(float));
  b_ratio.download(ratio, sz(cells) * sizeof(float));
  b_flag.download(flag, sz(cells) * sizeof(unsigned char));
  watch.lap(prof.transfer);
}

// ============================================================================
// 3. Far-field, Sub-band MVDR & Range-Bearing Power Map
// ============================================================================

void farfield_metal(const float* samples, const float* w, const double* tau,
                    std::int64_t n, std::int64_t n_el, std::int64_t n_b,
                    double df, double fc, float* out, BeamformProfile& profile, int device) {
  if (n <= 0 || n_el <= 0 || n_b <= 0) return;
  SharedMetalBuffer beams = farfield_metal_shared(samples, w, tau, n, n_el, n_b, df, fc, profile, device);
  BeamformStopwatch watch;
  beams.download(out, static_cast<std::size_t>(2 * n_b * n) * sizeof(float));
  watch.lap(profile.transfer);
}

MvdrBatchedStatus mvdr_metal(const MvdrBatchedInput& in, float* out,
                             BeamformProfile& profile, int device) {
  (void)metal_get_device(device);
  BeamformStopwatch watch;
  ++profile.mvdr_calls;
  const std::int64_t n = in.n, n_el = in.n_el, n_b = in.n_b;
  const std::int64_t n_blocks = (n + in.block - 1) / in.block;
  const std::int64_t nn = n_el * n_el;

  SharedMetalBuffer b_x = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(2 * n_el * n) * sizeof(float), false);
  std::memcpy(b_x.contents(), in.samples, static_cast<std::size_t>(2 * n_el * n) * sizeof(float));
  const std::vector<ds_float> tau_ds = to_ds_vector(in.tau, static_cast<std::size_t>(n_b * n_el));
  SharedMetalBuffer b_tau = SharedMetalBuffer::wrap_or_upload(device, tau_ds.data(), tau_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_band = SharedMetalBuffer::wrap_or_upload(device, in.band, static_cast<std::size_t>(n) * sizeof(std::int32_t));
  SharedMetalBuffer b_band_weight = SharedMetalBuffer::wrap_or_upload(device, in.band_weight, static_cast<std::size_t>(n) * sizeof(float));
  SharedMetalBuffer b_out = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(2 * n_b * n) * sizeof(float), true);
  watch.lap(profile.transfer);

  metal_vdsp_fft_batched(b_x.as<float>(), n, n_el, false);
  watch.lap(profile.transform);

  const std::int64_t per_sub = 2 * (8 * n_el * n) + 2 * (16 * n_blocks * nn) + 16 * nn +
                               24 * n_blocks * n_b * n_el + 16 * n_b * n_el + 4 * n_blocks * (n_b + 1);
  std::int64_t run = std::clamp<std::int64_t>(kMvdrBatchBytes / std::max<std::int64_t>(per_sub, 1), 1, in.n_sub);
  const auto cnt = [&](std::int64_t per) { return static_cast<std::size_t>(run * per); };

  SharedMetalBuffer b_y = SharedMetalBuffer::alloc(device, cnt(2 * n_el * n) * sizeof(float), false);
  SharedMetalBuffer b_xt = SharedMetalBuffer::alloc(device, cnt(2 * n_el * n) * sizeof(float), false);
  SharedMetalBuffer b_outer = SharedMetalBuffer::alloc(device, cnt(2 * n_blocks * nn) * sizeof(ds_float), false);
  SharedMetalBuffer b_total = SharedMetalBuffer::alloc(device, cnt(2 * nn) * sizeof(ds_float), false);
  SharedMetalBuffer b_r = SharedMetalBuffer::alloc(device, cnt(2 * n_blocks * nn) * sizeof(ds_float), false);
  SharedMetalBuffer b_steer = SharedMetalBuffer::alloc(device, cnt(2 * n_b * n_el) * sizeof(ds_float), false);
  SharedMetalBuffer b_work = SharedMetalBuffer::alloc(device, cnt(2 * n_blocks * n_b * n_el) * sizeof(ds_float), false);
  SharedMetalBuffer b_coeff = SharedMetalBuffer::alloc(device, cnt(2 * n_blocks * n_b * n_el) * sizeof(float), false);
  SharedMetalBuffer b_status = SharedMetalBuffer::alloc(device, cnt(n_blocks) * sizeof(std::int32_t), false);
  SharedMetalBuffer b_sing = SharedMetalBuffer::alloc(device, cnt(n_blocks * n_b) * sizeof(std::int32_t), false);

  id<MTLComputePipelineState> pso_band = live_pso(device, "mvdr_band_kernel");
  id<MTLComputePipelineState> pso_tr = live_pso(device, "mvdr_transpose_kernel");
  id<MTLComputePipelineState> pso_out = live_pso(device, "mvdr_outer_kernel");
  id<MTLComputePipelineState> pso_tot = live_pso(device, "mvdr_total_kernel");
  id<MTLComputePipelineState> pso_fac = live_pso(device, "mvdr_factor_kernel");
  id<MTLComputePipelineState> pso_st = live_pso(device, "mvdr_steer_kernel");
  id<MTLComputePipelineState> pso_slv = live_pso(device, "mvdr_solve_kernel");
  id<MTLComputePipelineState> pso_app = live_pso(device, "mvdr_apply_kernel");

  const std::int64_t n_groups = (n_b + kMvdrApplyGroup - 1) / kMvdrApplyGroup;
  MvdrBatchedStatus result = MvdrBatchedStatus::Ok;

  for (std::int64_t first = 0; first < in.n_sub; first += run) {
    const std::int64_t n_sub = std::min(run, in.n_sub - first);
    SharedMetalBuffer b_sub = SharedMetalBuffer::wrap_or_upload(device, in.sub + first, static_cast<std::size_t>(n_sub) * sizeof(std::int32_t));
    const std::vector<ds_float> f_ds = to_ds_vector(in.f_abs + first, static_cast<std::size_t>(n_sub));
    SharedMetalBuffer b_f = SharedMetalBuffer::wrap_or_upload(device, f_ds.data(), f_ds.size() * sizeof(ds_float));

    MetalMvdrBandParams bp{n, n_el, n_sub * n_el * n, 1.0f / static_cast<float>(n), 0.0f};
    SharedMetalBuffer b_bp = SharedMetalBuffer::wrap_or_upload(device, &bp, sizeof(bp));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_bp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_x.handle() offset:0 atIndex:1];
      [enc setBuffer:b_band.handle() offset:0 atIndex:2];
      [enc setBuffer:b_sub.handle() offset:0 atIndex:3];
      [enc setBuffer:b_y.handle() offset:0 atIndex:4];
      [enc setBuffer:b_band_weight.handle() offset:0 atIndex:5];
      metal_encode_1d(enc, pso_band, n_sub * n_el * n);
    });
    metal_vdsp_fft_batched(b_y.as<float>(), n, n_sub * n_el, true);

    MetalMvdrTransposeParams tp{n, n_el, n_sub * n * n_el, 0};
    SharedMetalBuffer b_tp = SharedMetalBuffer::wrap_or_upload(device, &tp, sizeof(tp));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_tp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_y.handle() offset:0 atIndex:1];
      [enc setBuffer:b_xt.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_tr, n_sub * n * n_el);
    });
    watch.lap(profile.band);

    MetalMvdrOuterParams op{n, n_el, n_blocks, in.block, n_sub * n_blocks * nn, 0};
    MetalMvdrTotalParams totp{n_el, n_blocks, n_sub * nn, 0};
    MetalMvdrFactorParams fp{n, n_el, n_blocks, in.block, in.guard_blocks, n_sub * n_blocks, ds_from_double(in.loading)};
    MetalMvdrSteerParams stp{n_el, n_b, n_sub * n_b * n_el, 0};
    MetalMvdrSolveParams slvp{n_el, n_blocks, n_b, n_sub * n_blocks * n_b};

    SharedMetalBuffer b_op = SharedMetalBuffer::wrap_or_upload(device, &op, sizeof(op));
    SharedMetalBuffer b_totp = SharedMetalBuffer::wrap_or_upload(device, &totp, sizeof(totp));
    SharedMetalBuffer b_fp = SharedMetalBuffer::wrap_or_upload(device, &fp, sizeof(fp));
    SharedMetalBuffer b_stp = SharedMetalBuffer::wrap_or_upload(device, &stp, sizeof(stp));
    SharedMetalBuffer b_slvp = SharedMetalBuffer::wrap_or_upload(device, &slvp, sizeof(slvp));

    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_op.handle() offset:0 atIndex:0];
      [enc setBuffer:b_xt.handle() offset:0 atIndex:1];
      [enc setBuffer:b_outer.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_out, n_sub * n_blocks * nn);

      [enc setBuffer:b_totp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_outer.handle() offset:0 atIndex:1];
      [enc setBuffer:b_total.handle() offset:0 atIndex:2];
      metal_encode_1d(enc, pso_tot, n_sub * nn);
    });
    // The loading's lower bound: noise_loading times each sub-band's noise floor, from its covariance over the whole
    // record, on the host (beamform_batched.hpp the same).
    std::vector<ds_float> least_ds(static_cast<std::size_t>(n_sub), ds_from_double(0.0));
    if (in.noise_loading > 0.0) {
      const auto* tot = b_total.as<ds_float>();
      std::vector<double> m(static_cast<std::size_t>(2 * nn));
      for (std::int64_t s = 0; s < n_sub; ++s) {
        for (std::int64_t q = 0; q < 2 * nn; ++q) m[static_cast<std::size_t>(q)] = ds_to_double(tot[2 * s * nn + q]);
        least_ds[static_cast<std::size_t>(s)] = ds_from_double(in.noise_loading * mvdr_noise_floor(m.data(), n_el) / static_cast<double>(n));
      }
    }
    SharedMetalBuffer b_least = SharedMetalBuffer::wrap_or_upload(device, least_ds.data(), least_ds.size() * sizeof(ds_float));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_fp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_outer.handle() offset:0 atIndex:1];
      [enc setBuffer:b_total.handle() offset:0 atIndex:2];
      [enc setBuffer:b_r.handle() offset:0 atIndex:3];
      [enc setBuffer:b_status.handle() offset:0 atIndex:4];
      [enc setBuffer:b_least.handle() offset:0 atIndex:5];
      metal_encode_1d(enc, pso_fac, n_sub * n_blocks);

      [enc setBuffer:b_stp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_tau.handle() offset:0 atIndex:1];
      [enc setBuffer:b_f.handle() offset:0 atIndex:2];
      [enc setBuffer:b_steer.handle() offset:0 atIndex:3];
      metal_encode_1d(enc, pso_st, n_sub * n_b * n_el);

      [enc setBuffer:b_slvp.handle() offset:0 atIndex:0];
      [enc setBuffer:b_r.handle() offset:0 atIndex:1];
      [enc setBuffer:b_status.handle() offset:0 atIndex:2];
      [enc setBuffer:b_steer.handle() offset:0 atIndex:3];
      [enc setBuffer:b_work.handle() offset:0 atIndex:4];
      [enc setBuffer:b_coeff.handle() offset:0 atIndex:5];
      [enc setBuffer:b_sing.handle() offset:0 atIndex:6];
      metal_encode_1d(enc, pso_slv, n_sub * n_blocks * n_b);
    });
    watch.lap(profile.solve);

    const auto* h_stat = b_status.as<std::int32_t>();
    const auto* h_sing = b_sing.as<std::int32_t>();
    for (std::int64_t k = 0; k < n_sub * n_blocks; ++k) {
      if (h_stat[k] != 0) return MvdrBatchedStatus::NotPositiveDefinite;
    }
    for (std::int64_t k = 0; k < n_sub * n_blocks * n_b; ++k) {
      if (h_sing[k] != 0) result = MvdrBatchedStatus::Singular;
    }
    if (in.wng_kappa > 0.0) {
      // The white-noise-gain limit on the host for the beams that exceed it (beamform_batched.hpp the same).
      auto* cf_all = reinterpret_cast<std::complex<float>*>(b_coeff.as<float>());
      const auto* h_out = b_outer.as<ds_float>();
      const auto* h_tot = b_total.as<ds_float>();
      const auto* h_st = b_steer.as<ds_float>();
      for (std::int64_t s = 0; s < n_sub; ++s) {
        for (std::int64_t i = 0; i < n_blocks; ++i) {
          std::complex<float>* cf = cf_all + (s * n_blocks + i) * n_b * n_el;
          bool over = false;
          for (std::int64_t b = 0; b < n_b && !over; ++b) {
            double norm = 0.0;
            for (std::int64_t e = 0; e < n_el; ++e) norm += std::norm(std::complex<double>(cf[b * n_el + e]));
            over = norm / static_cast<double>(n_el) > in.wng_kappa;
          }
          if (!over) continue;
          const std::int64_t j0 = std::max<std::int64_t>(i - in.guard_blocks, 0), j1 = std::min(i + in.guard_blocks + 1, n_blocks);
          std::int64_t cnt = n;
          for (std::int64_t j = j0; j < j1; ++j) cnt -= (j + 1) * in.block <= n ? in.block : n - j * in.block;
          std::vector<std::complex<double>> rr(static_cast<std::size_t>(nn));
          double trace = 0.0;
          for (std::int64_t p = 0; p < n_el; ++p) {
            for (std::int64_t q = 0; q <= p; ++q) {
              const std::int64_t at = 2 * (p * n_el + q);
              double re = ds_to_double(h_tot[2 * s * nn + at]), im = ds_to_double(h_tot[2 * s * nn + at + 1]);
              for (std::int64_t j = j0; j < j1; ++j) {
                re -= ds_to_double(h_out[2 * (s * n_blocks + j) * nn + at]);
                im -= ds_to_double(h_out[2 * (s * n_blocks + j) * nn + at + 1]);
              }
              const std::complex<double> v(re / static_cast<double>(cnt), p == q ? 0.0 : im / static_cast<double>(cnt));
              rr[static_cast<std::size_t>(p * n_el + q)] = v;
              rr[static_cast<std::size_t>(q * n_el + p)] = std::conj(v);
            }
            trace += rr[static_cast<std::size_t>(p * n_el + p)].real();
          }
          const double by_power = in.loading * (trace / static_cast<double>(n_el));
          const double least_s = ds_to_double(least_ds[static_cast<std::size_t>(s)]);
          std::vector<std::complex<double>> steer(static_cast<std::size_t>(n_b * n_el));
          for (std::int64_t q = 0; q < n_b * n_el; ++q) {
            steer[static_cast<std::size_t>(q)] = {ds_to_double(h_st[2 * (s * n_b * n_el + q)]), ds_to_double(h_st[2 * (s * n_b * n_el + q) + 1])};
          }
          mvdr_wng_limit(rr.data(), n_el, std::max(by_power, least_s), in.wng_kappa, steer.data(), n_b, cf);
        }
      }
    }
    if (in.coeff_out != nullptr) {
      std::memcpy(in.coeff_out + 2 * first * n_blocks * n_b * n_el, b_coeff.as<float>(),
                  static_cast<std::size_t>(2 * n_sub * n_blocks * n_b * n_el) * sizeof(float));
    }

    MetalMvdrApplyParams ap{n, n_el, n_blocks, n_b, n_sub, in.block, n_groups * n, 0};
    SharedMetalBuffer b_ap = SharedMetalBuffer::wrap_or_upload(device, &ap, sizeof(ap));
    metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
      [enc setBuffer:b_ap.handle() offset:0 atIndex:0];
      [enc setBuffer:b_xt.handle() offset:0 atIndex:1];
      [enc setBuffer:b_coeff.handle() offset:0 atIndex:2];
      [enc setBuffer:b_out.handle() offset:0 atIndex:3];
      metal_encode_1d(enc, pso_app, n_groups * n);
    });
    watch.lap(profile.apply);
  }

  b_out.download(out, static_cast<std::size_t>(2 * n_b * n) * sizeof(float));
  watch.lap(profile.transfer);
  return result;
}

std::vector<float> range_bearing_power_metal(const PingRecord& record,
                                             const std::vector<double>& ranges,
                                             const std::vector<double>& bearings,
                                             bool hann, int device,
                                             ImagingProfile* imaging) {
  const MapGeometry g = map_geometry(record, bearings, hann);
  const std::vector<std::vector<float>> weights(1, g.weights);
  std::vector<Vec3d> points;
  points.reserve(ranges.size() * bearings.size());
  for (const Vec3d& dir : g.dirs) {
    for (double r : ranges) points.push_back(g.origin + dir * r);
  }
  const std::size_t n_pts = points.size();
  std::vector<float> power(n_pts, 0.0f);
  if (n_pts == 0) return power;

  const std::vector<const PingRecord*> pings{&record};
  const recon::BpInputs inputs = recon::make_inputs(pings, &weights);
  recon::BpOptions o;
  o.interp = recon::Interp::Linear;
  o.device = device;
  std::shared_ptr<const ImagingTable> table;
  if (imaging != nullptr) {
    table = imaging->table_for_grid(record, g, ranges);
    imaging->add_fallbacks(ImagingProfile::fallback_count_for_grid(*table, record, g, ranges));
    o.profile = true;
    o.profile_table = table->view;
  }
  const std::vector<float> sinc_table = recon::make_sinc_table();

  SharedMetalBuffer b_img = SharedMetalBuffer::alloc(device, n_pts * 2U * sizeof(float), true);
  recon::backproject_metal(inputs, points, o, sinc_table, b_img.as<std::complex<float>>(), nullptr, nullptr, nullptr);

  SharedMetalBuffer b_pwr = SharedMetalBuffer::wrap_or_upload(device, power.data(), n_pts * sizeof(float), true);
  MetalComplexPowerParams pp{static_cast<std::int64_t>(n_pts), 0};
  SharedMetalBuffer b_pp = SharedMetalBuffer::wrap_or_upload(device, &pp, sizeof(pp));
  id<MTLComputePipelineState> pso = live_pso(device, "complex_to_power_kernel");
  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_pp.handle() offset:0 atIndex:0];
    [enc setBuffer:b_img.handle() offset:0 atIndex:1];
    [enc setBuffer:b_pwr.handle() offset:0 atIndex:2];
    metal_encode_1d(enc, pso, static_cast<std::int64_t>(n_pts));
  });
  b_pwr.download(power.data(), n_pts * sizeof(float));
  return power;
}

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_metal_resident(
    const std::vector<recon::BpInputs>& row_inputs, const std::vector<MapGeometry>& geometries,
    const std::vector<double>& fine_ranges, std::int64_t n_cells, std::int64_t cell_samples,
    std::int64_t skip_cells, bool cell_peak, bool keep_device_maps, int device, std::vector<float>& host_cells,
    const std::vector<const recon::BpProfileTable*>* row_profiles,
    const std::vector<std::uint64_t>* row_table_ids) {
#if !SONAR_HAVE_CUDA
  if (row_inputs.empty() || geometries.size() != row_inputs.size() || n_cells <= 0 || cell_samples <= 0) {
    host_cells.clear();
    return nullptr;
  }
  const auto n_b = static_cast<std::int64_t>(geometries[0].dirs.size());
  if (n_b == 0) {
    host_cells.clear();
    return nullptr;
  }
  (void)metal_get_device(device);

  const std::size_t n_rows = row_inputs.size();
  const std::int64_t fine_stride = n_cells * cell_samples;
  const std::int64_t kept_cells = std::max<std::int64_t>(n_cells - skip_cells, 0);
  const auto n_points = static_cast<std::size_t>(n_b * fine_stride);
  const auto n_total_cells = static_cast<std::size_t>(n_b * n_cells);
  const bool with_fine = keep_device_maps && kept_cells > 0;
  const bool need_row_pwr = n_rows > 1U || !with_fine;
  const bool need_sep_kept = with_fine && skip_cells > 0;

  const std::vector<ds_float> ranges_ds = to_ds_vector(fine_ranges.data(), static_cast<std::size_t>(fine_stride));
  SharedMetalBuffer b_ranges = SharedMetalBuffer::wrap_or_upload(device, ranges_ds.data(), ranges_ds.size() * sizeof(ds_float));
  SharedMetalBuffer b_fine = with_fine ? SharedMetalBuffer::alloc(device, n_points * sizeof(float), false)
                                       : SharedMetalBuffer::alloc(device, 16U, true);
  SharedMetalBuffer b_row_pwr = need_row_pwr ? SharedMetalBuffer::alloc(device, n_points * sizeof(float), false)
                                             : SharedMetalBuffer::alloc(device, 16U, true);
  SharedMetalBuffer b_full_cells = SharedMetalBuffer::alloc(device, n_total_cells * sizeof(float), false);
  SharedMetalBuffer b_kept_cells =
      need_sep_kept ? SharedMetalBuffer::alloc(device, static_cast<std::size_t>(n_b * kept_cells) * sizeof(float), false)
                    : SharedMetalBuffer::alloc(device, 16U, true);
  DsProfileHeader empty_hdr{};
  SharedMetalBuffer b_empty_hdr = SharedMetalBuffer::wrap_or_upload(device, &empty_hdr, sizeof(empty_hdr));
  SharedMetalBuffer b_dummy = SharedMetalBuffer::alloc(device, 16U, true);

  std::vector<SharedMetalBuffer> row_b_rp(n_rows), row_b_cp(n_rows), row_b_groups(n_rows), row_b_records(n_rows),
      row_b_samples(n_rows), row_b_dirs(n_rows);
  std::vector<std::shared_ptr<MetalProfileTableEntry>> row_prof_entries(n_rows);

  for (std::size_t r_idx = 0; r_idx < n_rows; ++r_idx) {
    const recon::BpInputs& inputs = row_inputs[r_idx];
    const MapGeometry& g = geometries[r_idx];

    std::vector<MetalLiveBpGroup> groups_m(inputs.groups.size());
    for (std::size_t ig = 0; ig < inputs.groups.size(); ++ig) groups_m[ig] = pack_live_group(inputs.groups[ig]);
    row_b_groups[r_idx] = groups_m.empty()
                              ? SharedMetalBuffer::alloc(device, 16U, true)
                              : SharedMetalBuffer::wrap_or_upload(device, groups_m.data(), groups_m.size() * sizeof(MetalLiveBpGroup));

    std::vector<MetalLiveBpRecord> records_m(inputs.records.size());
    for (std::size_t ir = 0; ir < inputs.records.size(); ++ir) records_m[ir] = pack_live_record(inputs.records[ir]);
    row_b_records[r_idx] = records_m.empty()
                               ? SharedMetalBuffer::alloc(device, 16U, true)
                               : SharedMetalBuffer::wrap_or_upload(device, records_m.data(), records_m.size() * sizeof(MetalLiveBpRecord));

    row_b_samples[r_idx] = inputs.samples.empty()
                               ? SharedMetalBuffer::alloc(device, 16U, true)
                               : SharedMetalBuffer::wrap_or_upload(device, reinterpret_cast<const float*>(inputs.samples.data()),
                                                                   2U * inputs.samples.size() * sizeof(float));

    std::vector<ds_vec3> dirs_ds(static_cast<std::size_t>(n_b));
    for (std::size_t ib = 0; ib < static_cast<std::size_t>(n_b); ++ib) dirs_ds[ib] = ds_vec3_from_double(g.dirs[ib]);
    row_b_dirs[r_idx] = SharedMetalBuffer::wrap_or_upload(device, dirs_ds.data(), dirs_ds.size() * sizeof(ds_vec3));

    const recon::BpProfileTable* prof =
        (row_profiles != nullptr && r_idx < row_profiles->size()) ? (*row_profiles)[r_idx] : nullptr;
    const bool has_prof = prof != nullptr && prof->n_zs > 0 && prof->nz > 0 && prof->nr > 0;
    if (has_prof) {
      const std::uint64_t tid =
          (row_table_ids != nullptr && r_idx < row_table_ids->size()) ? (*row_table_ids)[r_idx] : 0;
      row_prof_entries[r_idx] = cached_metal_profile(device, tid, *prof);
    }

    MetalLiveBpRowParams rp{};
    rp.origin = ds_vec3_from_double(g.origin);
    rp.n_points = static_cast<std::int64_t>(n_points);
    rp.n_groups = static_cast<std::int64_t>(inputs.groups.size());
    rp.fine_stride = fine_stride;
    rp.stop_and_hop = 0;
    rp.directivity_weight = 1;
    rp.spreading = 0;
    rp.profile = has_prof ? 1 : 0;
    rp.accumulate_fine = (with_fine && r_idx > 0U) ? 1 : 0;
    rp.write_row_pwr = need_row_pwr ? 1 : 0;
    rp.write_fine = with_fine ? 1 : 0;
    rp.fov_factor = 2.0f;
    rp.angle_margin = has_prof ? prof->angle_margin : 0.0f;
    row_b_rp[r_idx] = SharedMetalBuffer::wrap_or_upload(device, &rp, sizeof(rp));

    MetalLiveBpCellParams cp{};
    cp.total_cells = static_cast<std::int64_t>(n_total_cells);
    cp.fine_stride = fine_stride;
    cp.n_cells = n_cells;
    cp.k = cell_samples;
    cp.skip_cells = skip_cells;
    cp.kept_cells = kept_cells;
    cp.cell_peak = cell_peak ? 1 : 0;
    cp.accumulate = r_idx > 0U ? 1 : 0;
    cp.has_kept_out = need_sep_kept ? 1 : 0;
    row_b_cp[r_idx] = SharedMetalBuffer::wrap_or_upload(device, &cp, sizeof(cp));
  }

  id<MTLComputePipelineState> pso_row = live_pso(device, "live_bp_row_power_kernel");
  id<MTLComputePipelineState> pso_cell = live_pso(device, "live_bp_cell_reduce_kernel");

  metal_run_command_buffer(device, [&](id<MTLComputeCommandEncoder> enc) {
    for (std::size_t r_idx = 0; r_idx < n_rows; ++r_idx) {
      const auto& pe = row_prof_entries[r_idx];
      [enc setBuffer:row_b_rp[r_idx].handle() offset:0 atIndex:0];
      [enc setBuffer:row_b_groups[r_idx].handle() offset:0 atIndex:1];
      [enc setBuffer:row_b_records[r_idx].handle() offset:0 atIndex:2];
      [enc setBuffer:row_b_samples[r_idx].handle() offset:0 atIndex:3];
      [enc setBuffer:row_b_dirs[r_idx].handle() offset:0 atIndex:4];
      [enc setBuffer:b_ranges.handle() offset:0 atIndex:5];
      [enc setBuffer:b_row_pwr.handle() offset:0 atIndex:6];
      [enc setBuffer:b_fine.handle() offset:0 atIndex:7];
      [enc setBuffer:(pe != nullptr ? pe->header.handle() : b_empty_hdr.handle()) offset:0 atIndex:10];
      [enc setBuffer:(pe != nullptr ? pe->excess.handle() : b_dummy.handle()) offset:0 atIndex:11];
      [enc setBuffer:(pe != nullptr ? pe->dsin.handle() : b_dummy.handle()) offset:0 atIndex:12];
      metal_encode_1d(enc, pso_row, static_cast<std::int64_t>(n_points));

      [enc setBuffer:row_b_cp[r_idx].handle() offset:0 atIndex:0];
      [enc setBuffer:(need_row_pwr ? b_row_pwr.handle() : b_fine.handle()) offset:0 atIndex:1];
      [enc setBuffer:b_full_cells.handle() offset:0 atIndex:2];
      [enc setBuffer:b_kept_cells.handle() offset:0 atIndex:3];
      metal_encode_1d(enc, pso_cell, static_cast<std::int64_t>(n_total_cells));
    }
  });

  host_cells.resize(n_total_cells);
  b_full_cells.download(host_cells.data(), n_total_cells * sizeof(float));

  std::shared_ptr<SweepBankDeviceMaps> res;
  if (with_fine) {
    res = std::make_shared<SweepBankDeviceMaps>();
    res->device = device;
    res->n_b = n_b;
    res->n_cells = kept_cells;
    res->fine_stride = fine_stride;
    res->fine_offset = skip_cells * cell_samples;
    res->fine = std::move(b_fine);
    res->cell_mean = need_sep_kept ? std::move(b_kept_cells) : std::move(b_full_cells);
    res->has_given_level = false;
  }
  return res;
#else
  (void)row_inputs; (void)geometries; (void)fine_ranges; (void)n_cells; (void)cell_samples;
  (void)skip_cells; (void)cell_peak; (void)keep_device_maps; (void)device; (void)row_profiles; (void)row_table_ids;
  host_cells.clear();
  return nullptr;
#endif
}

const float* fine_ptr_metal(const SweepBankDeviceMaps& dm) {
#if !SONAR_HAVE_CUDA
  return dm.fine.handle() != nil ? dm.fine.as<float>() : nullptr;
#else
  (void)dm;
  return nullptr;
#endif
}

DeviceTensorView device_maps_fine_dlpack_metal(const std::shared_ptr<SweepBankDeviceMaps>& dm) {
#if !SONAR_HAVE_CUDA
  if (!dm || dm->fine.handle() == nil || dm->n_b <= 0 || dm->n_cells <= 0 || dm->fine_stride <= dm->fine_offset) {
    throw std::runtime_error("LiveChain::fine_power_dlpack: no Metal Unified Memory fine power map available");
  }
  const std::int64_t n_cols = dm->fine_stride - dm->fine_offset;
  return DeviceTensorView(static_cast<void*>(dm->fine.as<float>() + dm->fine_offset),
                          DLDevice{kDLCPU, 0},
                          DLDataType{static_cast<std::uint8_t>(kDLFloat), 32, 1},
                          {dm->n_b, n_cols}, {dm->fine_stride, 1}, dm);
#else
  (void)dm;
  throw std::runtime_error("LiveChain::fine_power_dlpack: built with CUDA SweepBankDeviceMaps");
#endif
}

// ============================================================================
// 4. Sparse Bayesian Learning (SBL) DOA
// ============================================================================

struct SblMetalState {
  int device = 0;
  std::int64_t n = 0, m = 0, n_f = 0, n_l = 0;
  SharedMetalBuffer a;
  SharedMetalBuffer y;
  SharedMetalBuffer cov;
  SharedMetalBuffer z;
  SharedMetalBuffer gamma;
  SharedMetalBuffer sigma2;
  SharedMetalBuffer num;
  SharedMetalBuffer den;
  SharedMetalBuffer active;
};

SblMetalState* sbl_metal_open(std::int64_t n, std::int64_t m, std::int64_t n_f,
                              std::int64_t n_l, const double* a, const double* y, int device) {
  (void)metal_get_device(device);
  auto* s = new SblMetalState{};
  try {
    s->device = device;
    s->n = n;
    s->m = m;
    s->n_f = n_f;
    s->n_l = n_l;
    const std::vector<ds_float> a_ds = to_ds_vector(a, static_cast<std::size_t>(2 * n_f * m * n));
    const std::vector<ds_float> y_ds = to_ds_vector(y, static_cast<std::size_t>(2 * n_f * n_l * n));
    s->a = SharedMetalBuffer::wrap_or_upload(device, a_ds.data(), a_ds.size() * sizeof(ds_float));
    s->y = SharedMetalBuffer::wrap_or_upload(device, y_ds.data(), y_ds.size() * sizeof(ds_float));
    s->cov = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(2 * n_f * n * n) * sizeof(ds_float), false);
    s->z = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(2 * n_f * n_l * n) * sizeof(ds_float), false);
    s->gamma = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(m) * sizeof(ds_float), false);
    s->sigma2 = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(n_f) * sizeof(ds_float), false);
    s->num = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(n_f * m) * sizeof(ds_float), false);
    s->den = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(n_f * m) * sizeof(ds_float), false);
    s->active = SharedMetalBuffer::alloc(device, static_cast<std::size_t>(m) * sizeof(std::int32_t), false);
  } catch (...) {
    delete s;
    throw;
  }
  return s;
}

void sbl_metal_step(SblMetalState* s, const double* gamma, const std::int32_t* active,
                    std::int64_t n_active, const double* sigma2, double* num, double* den) {
  if (s == nullptr || n_active <= 0) return;
  auto* g_ptr = s->gamma.as<ds_float>();
  for (std::int64_t i = 0; i < s->m; ++i) g_ptr[i] = ds_from_double(gamma[i]);
  std::memcpy(s->active.contents(), active, static_cast<std::size_t>(n_active) * sizeof(std::int32_t));
  auto* s2_ptr = s->sigma2.as<ds_float>();
  for (std::int64_t f = 0; f < s->n_f; ++f) s2_ptr[f] = ds_from_double(sigma2[f]);

  MetalSblParams sp{s->n, s->m, s->n_f, n_active, s->n_l, 0};
  SharedMetalBuffer b_sp = SharedMetalBuffer::wrap_or_upload(s->device, &sp, sizeof(sp));
  id<MTLComputePipelineState> pso_cov = live_pso(s->device, "sbl_cov_kernel");
  id<MTLComputePipelineState> pso_fac = live_pso(s->device, "sbl_factor_kernel");
  id<MTLComputePipelineState> pso_upd = live_pso(s->device, "sbl_update_kernel");

  metal_run_command_buffer(s->device, [&](id<MTLComputeCommandEncoder> enc) {
    [enc setBuffer:b_sp.handle() offset:0 atIndex:0];
    [enc setBuffer:s->a.handle() offset:0 atIndex:1];
    [enc setBuffer:s->gamma.handle() offset:0 atIndex:2];
    [enc setBuffer:s->active.handle() offset:0 atIndex:3];
    [enc setBuffer:s->sigma2.handle() offset:0 atIndex:4];
    [enc setBuffer:s->cov.handle() offset:0 atIndex:5];
    metal_encode_1d(enc, pso_cov, s->n_f * s->n * s->n);

    [enc setBuffer:b_sp.handle() offset:0 atIndex:0];
    [enc setBuffer:s->cov.handle() offset:0 atIndex:1];
    [enc setBuffer:s->y.handle() offset:0 atIndex:2];
    [enc setBuffer:s->z.handle() offset:0 atIndex:3];
    metal_encode_1d(enc, pso_fac, s->n_f);

    [enc setBuffer:b_sp.handle() offset:0 atIndex:0];
    [enc setBuffer:s->a.handle() offset:0 atIndex:1];
    [enc setBuffer:s->cov.handle() offset:0 atIndex:2];
    [enc setBuffer:s->z.handle() offset:0 atIndex:3];
    [enc setBuffer:s->active.handle() offset:0 atIndex:4];
    [enc setBuffer:s->num.handle() offset:0 atIndex:5];
    [enc setBuffer:s->den.handle() offset:0 atIndex:6];
    metal_encode_1d(enc, pso_upd, s->n_f * n_active);
  });

  const auto* num_ds = s->num.as<ds_float>();
  const auto* den_ds = s->den.as<ds_float>();
  const auto count = static_cast<std::size_t>(s->n_f * n_active);
  for (std::size_t i = 0; i < count; ++i) {
    num[i] = ds_to_double(num_ds[i]);
    den[i] = ds_to_double(den_ds[i]);
  }
}

void sbl_metal_close(SblMetalState* s) { delete s; }

}  // namespace sonar::live

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL
