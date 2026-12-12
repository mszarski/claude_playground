#include "sonar/recon/backproject.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "sonar/core/directivity.hpp"
#include "sonar/core/parallel.hpp"
#include "sonar/recon/backproject_kernel.hpp"
#include "sonar/recon/metal_profile.hpp"
#include "sonar/recon/metal_recon.hpp"
#include "sonar/recon/sinc_table.hpp"

namespace sonar::recon {

#if SONAR_HAVE_CUDA
void backproject_cuda(const BpInputs& inputs, const std::vector<Vec3d>& points,
                      const BpOptions& options, const std::vector<float>& sinc_table,
                      std::complex<float>* image, float* weight_sum, BpStats* stats,
                      BpResident* resident);
BpResident* bp_resident_create(const BpInputs& inputs, const std::vector<float>& sinc_table, int device);
void bp_resident_destroy(BpResident* resident);
void bp_resident_update(BpResident* resident, const BpInputs& inputs, const std::vector<float>& sinc_table);
int bp_resident_device(const BpResident* resident);
std::size_t bp_resident_bytes(const BpResident* resident);
void* bp_resident_samples_ptr(const BpResident* resident);
std::uint64_t bp_resident_graph_launches(const BpResident* resident);
std::uint64_t bp_resident_graph_captures(const BpResident* resident);
#endif

namespace {

void check_options(const BpOptions& o, const BpInputs* inputs = nullptr) {
  if (o.refraction && (!(o.sediment_speed > 0.0) || !std::isfinite(o.sediment_speed) || !std::isfinite(o.interface_z))) {
    throw std::invalid_argument(
        "backproject: refraction needs the sediment's sound speed and the interface depth; there is no default");
  }
  if (!o.profile) return;
  const BpProfileTable& p = o.profile_table;
  if (o.refraction) {
    throw std::invalid_argument("backproject: the sound-speed profile correction and the sediment interface "
                                "(refraction) cannot be combined");
  }
  if (p.n_az < 1 || (p.n_az > 1 && (!std::isfinite(p.az0) || !std::isfinite(p.daz) || !(p.daz > 0))) ||
      p.excess == nullptr || p.dsin == nullptr || p.n_zs < 1 || p.nz < 1 || p.nr < 1 || !(p.dzs > 0.0) ||
      !(p.dz > 0.0) || !(p.dr > 0.0) || !(p.c_ref > 0.0) || !std::isfinite(p.c_ref) || p.n_knots < 1 ||
      p.n_knots > kMaxProfileKnots || !(p.angle_margin >= 0.0F) || (p.zs_exact != 0 && p.n_zs > kMaxProfileKnots)) {
    throw std::invalid_argument("backproject: the sound-speed profile table is incomplete (tables, sizes > 0, "
                                "steps > 0, c_ref > 0, 1 to kMaxProfileKnots knots)");
  }
  if (inputs != nullptr) {
    for (const BpGroup& g : inputs->groups) {
      if (g.tx_plane_wave != 0) {
        throw std::invalid_argument("backproject: the sound-speed profile correction does not take a plane-wave "
                                    "transmit");
      }
    }
  }
}

bool culling_enabled(const BpOptions& o, std::size_t n_points) {
  if (o.cull_block <= 0) return false;
  if (!(o.fov_factor > 0.0F)) {
    throw std::invalid_argument("backproject: culling needs a field-of-view limit (fov_factor > 0)");
  }
  if (o.grid_rows <= 0 || o.grid_cols <= 0 ||
      static_cast<std::size_t>(o.grid_rows * o.grid_cols) != n_points) {
    throw std::invalid_argument("backproject: culling needs grid_rows x grid_cols == number of points");
  }
  return true;
}

}  // namespace

float aperture_radius(const BpInputs& inputs) {
  float r = 0.0F;
  for (const BpRecord& e : inputs.records) {
    const float d = norm(e.d);
    if (d > r) r = d;
  }
  return r;
}

std::vector<unsigned char> cull_mask(const BpInputs& inputs, const std::vector<Vec3d>& points,
                                     const BpOptions& options) {
  if (!culling_enabled(options, points.size())) return {};
  const std::int64_t br = block_count(options.grid_rows, options.cull_block);
  const std::int64_t bc = block_count(options.grid_cols, options.cull_block);
  const auto n_groups = static_cast<std::int64_t>(inputs.groups.size());
  std::vector<unsigned char> mask(static_cast<std::size_t>(n_groups * br * bc));
  const CullKernel k{inputs.groups.data(), inputs.records.data(), points.data(), mask.data(),
                     options.grid_rows, options.grid_cols, options.cull_block, br, bc,
                     options.fov_factor, aperture_radius(inputs),
                     options.profile ? options.profile_table.angle_margin : 0.0F};
  parallel_for_host(n_groups * br * bc, k);
  return mask;
}

namespace {

/// Catmull-Rom interpolation of irregularly indexed samples at fractional index u.
Vec3d cubic(const std::vector<Vec3d>& v, double u) {
  const auto n = static_cast<std::int64_t>(v.size());
  auto i = static_cast<std::int64_t>(std::floor(u));
  if (i > n - 2) i = n - 2;
  if (i < 0) i = 0;
  const double f = u - static_cast<double>(i);
  const Vec3d& p1 = v[static_cast<std::size_t>(i)];
  const Vec3d& p2 = v[static_cast<std::size_t>(i + 1)];
  // One-sided ends: extrapolate the missing neighbour linearly.
  const Vec3d p0 = i > 0 ? v[static_cast<std::size_t>(i - 1)] : p1 * 2.0 - p2;
  const Vec3d p3 = i + 2 < n ? v[static_cast<std::size_t>(i + 2)] : p2 * 2.0 - p1;
  const double f2 = f * f, f3 = f2 * f;
  return (p0 * (-f3 + 2.0 * f2 - f) + p1 * (3.0 * f3 - 5.0 * f2 + 2.0) +
          p2 * (-3.0 * f3 + 4.0 * f2 + f) + p3 * (f3 - f2)) * 0.5;
}

/// Residual table of one ping from its INS samples, which must be uniformly spaced.
void append_trajectory(const PingRecord& p, int upsample, BpGroup& g, std::vector<Vec3f>& table) {
  const auto& ins = p.navigation.ins;
  if (upsample <= 0 || ins.size() < 2) return;
  const double dt = (ins.back().t - ins.front().t) / static_cast<double>(ins.size() - 1);
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument("backproject: INS sample times must be finite and strictly increasing");
  }
  for (std::size_t k = 1; k < ins.size(); ++k) {
    if (std::abs((ins[k].t - ins[k - 1].t) - dt) > 1e-6 * dt) {
      throw std::invalid_argument("backproject: INS samples must be uniformly spaced to build the "
                                  "trajectory table; resample them first");
    }
  }
  std::vector<Vec3d> residual(ins.size());
  for (std::size_t k = 0; k < ins.size(); ++k) {
    residual[k] = ins[k].position - (p.geometry.rx_pose.position + p.geometry.rx_pose.velocity * ins[k].t);
  }
  const std::size_t n_out = (ins.size() - 1) * static_cast<std::size_t>(upsample) + 1;
  g.traj_offset = static_cast<std::int64_t>(table.size());
  g.traj_count = static_cast<std::int32_t>(n_out);
  g.traj_t0 = ins.front().t;
  g.traj_dt = dt / upsample;
  for (std::size_t k = 0; k < n_out; ++k) {
    const Vec3f r(cubic(residual, static_cast<double>(k) / upsample));
    const float size = norm(r);
    if (size > g.traj_residual_max) g.traj_residual_max = size;
    table.push_back(r);
  }
}

}  // namespace

BpInputs make_inputs(const std::vector<const PingRecord*>& pings,
                     const std::vector<std::vector<float>>* weights, int trajectory_upsample,
                     float trajectory_allowance) {
  BpInputs in;
  std::size_t total_samples = 0, total_records = 0;
  for (const PingRecord* p : pings) {
    if (p == nullptr) throw std::invalid_argument("backproject: null ping");
    if (!p->samples.is_complex()) {
      throw std::invalid_argument(
          "backproject: samples must be complex (baseband or analytic); run to_baseband first");
    }
    if (p->samples.data.size() != p->samples.expected_size()) {
      throw std::invalid_argument("backproject: ping samples are not allocated");
    }
    if (static_cast<std::int64_t>(p->geometry.rx.size()) != p->samples.n_channels) {
      throw std::invalid_argument("backproject: one receive element per channel is required");
    }
    if (!(p->environment.sound_speed > 0.0) || !std::isfinite(p->environment.sound_speed)) {
      throw std::invalid_argument("backproject: a ping has no sound speed (environment.sound_speed)");
    }
    total_samples += static_cast<std::size_t>(p->samples.n_channels * p->samples.n_samples);
    total_records += static_cast<std::size_t>(p->samples.n_channels);
  }
  if (weights != nullptr && weights->size() != pings.size()) {
    throw std::invalid_argument("backproject: weights must have one entry per ping");
  }
  in.groups.reserve(pings.size());
  in.records.reserve(total_records);
  in.samples.resize(total_samples);

  std::int64_t sample_cursor = 0;
  for (std::size_t ip = 0; ip < pings.size(); ++ip) {
    const PingRecord& p = *pings[ip];
    const auto n = static_cast<std::size_t>(p.samples.n_channels);
    const Pose& rx_pose = p.geometry.rx_pose;

    // Element positions (with calibrated offsets) and their mean as the reference point.
    std::vector<Vec3d> lever(n);
    Vec3d mean_lever{};
    for (std::size_t i = 0; i < n; ++i) {
      lever[i] = p.geometry.rx[i].lever_arm;
      if (i < p.calibration.position_offset.size()) lever[i] += p.calibration.position_offset[i];
      mean_lever += lever[i];
    }
    mean_lever = mean_lever / static_cast<double>(n);

    BpGroup g;
    g.tx_pos = world_position(p.geometry.tx_pose, p.geometry.tx.lever_arm);
    g.tx_plane_wave = p.transmit.kind == TransmitKind::PlaneWave ? 1 : 0;
    g.tx_dir = world_direction(p.geometry.tx_pose, p.transmit.direction);
    g.rx_pos = rx_pose.position;
    g.rx_vel = rx_pose.velocity;
    g.rx_rpy = rx_pose.rpy;
    g.rx_rates = rx_pose.rates;
    g.ref_lever = mean_lever;
    g.rot0 = rotation_ned(rx_pose.rpy.x, rx_pose.rpy.y, rx_pose.rpy.z);
    g.static_attitude = (rx_pose.rates.x == 0.0 && rx_pose.rates.y == 0.0 && rx_pose.rates.z == 0.0) ? 1 : 0;
    g.speed = static_cast<float>(norm(rx_pose.velocity));
    g.turn_rate = static_cast<float>(norm(rx_pose.rates));
    for (std::size_t i = 0; i < n; ++i) {
      const auto r = static_cast<float>(norm(lever[i] - mean_lever));
      if (r > g.aperture) g.aperture = r;
    }
    g.sound_speed = p.environment.sound_speed;
    g.start_time = p.samples.start_time;
    g.sample_rate = p.samples.sample_rate;
    g.carrier = p.samples.kind == SampleKind::ComplexBaseband ? p.samples.center_frequency : 0.0;
    g.first_record = static_cast<std::int64_t>(in.records.size());
    g.n_records = static_cast<std::int64_t>(n);
    g.sample_offset = sample_cursor;
    g.n_samples = p.samples.n_samples;
    const ElementAxes<double> tx_axes = element_axes(p.geometry.tx.boresight);
    g.tx_boresight = Vec3f(world_direction(p.geometry.tx_pose, tx_axes.boresight));
    g.tx_az = Vec3f(world_direction(p.geometry.tx_pose, tx_axes.az));
    g.tx_el = Vec3f(world_direction(p.geometry.tx_pose, tx_axes.el));
    g.tx_bw_az = static_cast<float>(p.geometry.tx.beamwidth_az);
    g.tx_bw_el = static_cast<float>(p.geometry.tx.beamwidth_el);
    append_trajectory(p, trajectory_upsample, g, in.trajectory);
    if (!std::isfinite(trajectory_allowance)) {
      throw std::invalid_argument("backproject: trajectory_allowance must be a number (negative: from the table)");
    }
    g.traj_allowance = trajectory_allowance >= 0.0F
                           ? trajectory_allowance
                           : (g.traj_residual_max > kTrajectoryAllowance ? g.traj_residual_max : kTrajectoryAllowance);
    in.groups.push_back(g);

    if (weights != nullptr && (*weights)[ip].size() != n) {
      throw std::invalid_argument("backproject: weights must have one value per channel");
    }
    for (std::size_t i = 0; i < n; ++i) {
      BpRecord e;
      e.d = Vec3f(lever[i] - mean_lever);
      const ElementAxes<double> axes = element_axes(p.geometry.rx[i].boresight);
      e.boresight = Vec3f(axes.boresight);
      e.az = Vec3f(axes.az);
      e.el = Vec3f(axes.el);
      e.bw_az = static_cast<float>(p.geometry.rx[i].beamwidth_az);
      e.bw_el = static_cast<float>(p.geometry.rx[i].beamwidth_el);
      e.weight = weights != nullptr ? (*weights)[ip][i] : 1.0F;
      in.records.push_back(e);
    }

    const auto count = static_cast<std::size_t>(p.samples.n_channels * p.samples.n_samples);
    const auto* src = reinterpret_cast<const std::complex<float>*>(p.samples.data.data());
    std::copy(src, src + count, in.samples.begin() + sample_cursor);
    sample_cursor += static_cast<std::int64_t>(count);
  }
  return in;
}

namespace {

void backproject_host(const BpInputs& inputs, const std::vector<float>& table,
                      const std::vector<Vec3d>& points, const BpOptions& options,
                      std::complex<float>* image, float* weight_sum, BpStats* stats) {
  const bool cull = culling_enabled(options, points.size());
  BpKernel k{inputs.groups.data(),
             inputs.records.data(),
             reinterpret_cast<const float*>(inputs.samples.data()),
             points.data(),
             table.data(),
             reinterpret_cast<float*>(image),
             weight_sum,
             static_cast<std::int64_t>(inputs.groups.size()),
             options,
             nullptr,
             TrajectoryAccess{},
             0,
             0};
  k.traj.table = inputs.trajectory.data();
  k.traj.mode = inputs.trajectory.empty() ? PositionLookup::Analytic : options.position_lookup;
  std::vector<unsigned char> mask;
  if (cull) {
    mask = cull_mask(inputs, points, options);
    k.mask = mask.data();
    k.blocks_c = block_count(options.grid_cols, options.cull_block);
    k.n_blocks = block_count(options.grid_rows, options.cull_block) * k.blocks_c;
  }
  if (stats != nullptr) {
    stats->ping_blocks_total = static_cast<std::int64_t>(mask.size());
    stats->ping_blocks_kept = 0;
    for (unsigned char m : mask) stats->ping_blocks_kept += m;
  }
  parallel_for_host(static_cast<std::int64_t>(points.size()), k);
}

}  // namespace

void backproject(Backend backend, const BpInputs& inputs, const std::vector<Vec3d>& points,
                 const BpOptions& options, std::complex<float>* image, float* weight_sum,
                 BpStats* stats) {
  if (options.cuda_graph) {
    if (backend != Backend::Cuda) {
      throw std::invalid_argument("backproject: cuda_graph requires Backend::Cuda");
    }
    if (!cuda_available()) {
      throw std::invalid_argument("backproject: cuda_graph requires Backend::Cuda with an available CUDA device");
    }
  }
  if (points.empty() || inputs.groups.empty()) return;
  check_options(options, &inputs);
  (void)culling_enabled(options, points.size());
  const std::vector<float> table = make_sinc_table();
  if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
    backproject_cuda(inputs, points, options, table, image, weight_sum, stats, nullptr);
    return;
#else
    throw std::runtime_error("backproject: built without the CUDA backend");
#endif
  }
  if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    backproject_metal(inputs, points, options, table, image, weight_sum, stats, nullptr);
    return;
#else
    throw std::runtime_error("Metal backend is not compiled in this build (SONAR_HAVE_METAL=OFF)");
#endif
  }
  backproject_host(inputs, table, points, options, image, weight_sum, stats);
}

BpSession::BpSession(BpInputs inputs, bool cuda_graph)
    : inputs_(std::move(inputs)), sinc_table_(make_sinc_table()), cuda_graph_(cuda_graph) {}

BpSession::~BpSession() = default;

std::size_t BpSession::resident_bytes() const {
  std::size_t n = 0;
#if SONAR_HAVE_CUDA
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& r : resident_) n += bp_resident_bytes(r.get());
#elif defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& r : resident_) n += bp_metal_resident_bytes(r.get());
#endif
  return n;
}

std::uint64_t BpSession::cuda_graph_launches() const {
  std::uint64_t total = 0;
#if SONAR_HAVE_CUDA
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& r : resident_) total += bp_resident_graph_launches(r.get());
#endif
  return total;
}

std::uint64_t BpSession::cuda_graph_captures() const {
  std::uint64_t total = 0;
#if SONAR_HAVE_CUDA
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& r : resident_) total += bp_resident_graph_captures(r.get());
#endif
  return total;
}

void BpSession::update_pings(BpInputs inputs) {
  const std::lock_guard<std::mutex> lock(mutex_);
  inputs_ = std::move(inputs);
#if SONAR_HAVE_CUDA
  for (auto& r : resident_) bp_resident_update(r.get(), inputs_, sinc_table_);
#elif defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
  resident_.clear();
#endif
}

void BpSession::ensure_cuda_resident(int device) const {
#if SONAR_HAVE_CUDA
  if (!cuda_available()) {
    if (cuda_graph_) {
      throw std::invalid_argument("BackprojectSession: cuda_graph requires an available CUDA device");
    }
    throw std::runtime_error("BackprojectSession: no usable CUDA device");
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& r : resident_) {
    if (bp_resident_device(r.get()) == device) return;
  }
  resident_.emplace_back(bp_resident_create(inputs_, sinc_table_, device), &bp_resident_destroy);
#else
  (void)device;
  if (cuda_graph_) {
    throw std::invalid_argument("BackprojectSession: cuda_graph requires Backend::Cuda");
  }
  throw std::runtime_error("backproject: built without the CUDA backend");
#endif
}

// Zero-copy borrowed DLPack v1.0 (`confirmed`) sample slab view; the view and its shared_ptr keepalive are
// our design (`ours`). Related idea: NVIDIA/cuRF v0.1.0 (Apache-2.0, README level only; docs/OPEN_SOURCE.md 3.15).
DeviceTensorView BpSession::samples_dlpack(int device, std::shared_ptr<void> keepalive) const {
  std::vector<std::int64_t> shape;
  if (inputs_.groups.size() == 1) {
    shape = {inputs_.groups[0].n_records, inputs_.groups[0].n_samples};
  } else if (inputs_.groups.size() > 1) {
    const std::int64_t r0 = inputs_.groups[0].n_records;
    const std::int64_t s0 = inputs_.groups[0].n_samples;
    bool uniform = true;
    for (const BpGroup& g : inputs_.groups) {
      if (g.n_records != r0 || g.n_samples != s0) {
        uniform = false;
        break;
      }
    }
    if (uniform) {
      shape = {static_cast<std::int64_t>(inputs_.groups.size()), r0, s0};
    } else {
      shape = {static_cast<std::int64_t>(inputs_.samples.size())};
    }
  } else {
    shape = {static_cast<std::int64_t>(inputs_.samples.size())};
  }
  const DLDataType dt{static_cast<std::uint8_t>(kDLComplex), 64, 1};

  if (device >= 0) {
    ensure_cuda_resident(device);
  }
#if SONAR_HAVE_CUDA
  {
    std::shared_ptr<BpResident> found;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      for (const auto& r : resident_) {
        if (device < 0 || bp_resident_device(r.get()) == device) {
          found = r;
          break;
        }
      }
    }
    if (found) {
      struct CombinedKeepalive {
        std::shared_ptr<BpResident> resident;
        std::shared_ptr<void> extra;
      };
      auto holder = std::make_shared<CombinedKeepalive>(CombinedKeepalive{found, std::move(keepalive)});
      return DeviceTensorView(bp_resident_samples_ptr(found.get()),
                              DLDevice{kDLCUDA, bp_resident_device(found.get())}, dt, std::move(shape), {},
                              std::move(holder));
    }
  }
#endif
  void* host_ptr = inputs_.samples.empty() ? nullptr : const_cast<std::complex<float>*>(inputs_.samples.data());
  return DeviceTensorView(host_ptr, DLDevice{kDLCPU, 0}, dt, std::move(shape), {}, std::move(keepalive));
}

void BpSession::backproject(Backend backend, const std::vector<Vec3d>& points, const BpOptions& options,
                            std::complex<float>* image, float* weight_sum, BpStats* stats) {
  BpOptions run_opt = options;
  if (cuda_graph_) run_opt.cuda_graph = true;
  if (run_opt.cuda_graph) {
    if (backend != Backend::Cuda) {
      throw std::invalid_argument("backproject: cuda_graph requires Backend::Cuda");
    }
    if (!cuda_available()) {
      throw std::invalid_argument("backproject: cuda_graph requires Backend::Cuda with an available CUDA device");
    }
  }
  if (points.empty() || inputs_.groups.empty()) return;
  check_options(run_opt, &inputs_);
  (void)culling_enabled(run_opt, points.size());
  if (backend == Backend::Cuda) {
#if SONAR_HAVE_CUDA
    std::shared_ptr<BpResident> resident;
    {
      // Upload once per device; other devices wait only while one is being filled.
      const std::lock_guard<std::mutex> lock(mutex_);
      for (const auto& r : resident_) {
        if (bp_resident_device(r.get()) == run_opt.device) resident = r;
      }
      if (resident == nullptr) {
        resident_.emplace_back(bp_resident_create(inputs_, sinc_table_, run_opt.device), &bp_resident_destroy);
        resident = resident_.back();
      }
    }
    backproject_cuda(inputs_, points, run_opt, sinc_table_, image, weight_sum, stats, resident.get());
    return;
#else
    throw std::runtime_error("backproject: built without the CUDA backend");
#endif
  }
  if (backend == Backend::Metal) {
#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL
    std::shared_ptr<BpResident> resident;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      for (const auto& r : resident_) {
        if (bp_metal_resident_device(r.get()) == run_opt.device) resident = r;
      }
      if (resident == nullptr) {
        resident_.emplace_back(bp_metal_resident_create(inputs_, sinc_table_, run_opt.device),
                               &bp_metal_resident_destroy);
        resident = resident_.back();
      }
    }
    backproject_metal(inputs_, points, run_opt, sinc_table_, image, weight_sum, stats, resident.get());
    return;
#else
    throw std::runtime_error("Metal backend is not compiled in this build (SONAR_HAVE_METAL=OFF)");
#endif
  }
  backproject_host(inputs_, sinc_table_, points, run_opt, image, weight_sum, stats);
}

void debug_delays(const BpInputs& inputs, const std::vector<Vec3d>& points, const BpOptions& options,
                  std::vector<double>& sample_position, std::vector<double>& phase_cycles, bool metal_arithmetic) {
  const std::size_t n_rec = inputs.records.size();
  check_options(options, &inputs);
  sample_position.assign(points.size() * n_rec, 0.0);
  phase_cycles.assign(points.size() * n_rec, 0.0);
  if (metal_arithmetic) {
    // The Metal kernel's arithmetic compiled for the host (sonar-cto5): the same ds_float.hpp functions
    // backproject_metal.metal calls, fed what backproject_metal.mm packs. Assumes the Metal compiler contracts and
    // reorders nothing (MTLMathModeSafe, docs/METAL.md). NaN where the kernel would skip the group.
    const DsProfileHeader hdr = options.profile ? pack_profile_header(options.profile_table) : DsProfileHeader{};
    for (std::size_t ip = 0; ip < points.size(); ++ip) {
      const ds_vec3 x = ds_vec3_from_double(points[ip]);
      for (const BpGroup& g : inputs.groups) {
        const DsBpGroup dg = pack_ds_group(g);
        const DsRefDelay ref =
            options.profile ? ds_reference_delay_profile_core(dg, hdr, options.profile_table.excess,
                                                              options.profile_table.dsin, x, options.stop_and_hop,
                                                              nullptr, 0)
                            : ds_reference_delay_core(dg, x, options.stop_and_hop, nullptr, 0);
        const float c_elem = options.profile ? ref.c_rx : ds_to_float(dg.sound_speed);
        const float fs = ds_to_float(dg.sample_rate);
        const float fc = ds_to_float(dg.carrier);
        for (std::int64_t ir = 0; ir < g.n_records; ++ir) {
          const auto rec = static_cast<std::size_t>(g.first_record + ir);
          const Vec3f d = inputs.records[rec].d;
          double pos = kNaN, cyc_out = kNaN;
          if (ds_isfinite(ref.tau)) {
            float tpx, tpy, tpz, r_elem;
            const float dtau = ds_element_delay_f(ref, d.x, d.y, d.z, c_elem, tpx, tpy, tpz, r_elem);
            std::int64_t n = 0;
            float frac = 0.0F, cyc = 0.0F;
            if (ds_element_split(ref, dtau, fs, fc, n, frac, cyc)) {
              cyc -= std::floor(cyc);
              pos = static_cast<double>(n) + static_cast<double>(frac);
              cyc_out = static_cast<double>(cyc);
            }
          }
          sample_position[ip * n_rec + rec] = pos;
          phase_cycles[ip * n_rec + rec] = cyc_out;
        }
      }
    }
    return;
  }
  for (std::size_t ip = 0; ip < points.size(); ++ip) {
    for (const BpGroup& g : inputs.groups) {
      const RefDelay ref = reference_delay(g, points[ip], options.stop_and_hop, 0, TrajectoryAccess{},
                                           options.profile ? &options.profile_table : nullptr);  // analytic path
      for (std::int64_t ir = 0; ir < g.n_records; ++ir) {
        const auto rec = static_cast<std::size_t>(g.first_record + ir);
        Vec3f to_point;
        float r_elem;
        const float dtau = element_delay(g, inputs.records[rec], ref, to_point, r_elem);
        // Reassemble exactly what the kernel uses: integer + float fraction.
        const float pos = ref.frac0 + dtau * static_cast<float>(g.sample_rate);
        sample_position[ip * n_rec + rec] = static_cast<double>(ref.n0) + static_cast<double>(pos);
        float cyc = ref.phase0 + static_cast<float>(g.carrier) * dtau;
        cyc -= std::floor(cyc);
        phase_cycles[ip * n_rec + rec] = static_cast<double>(cyc);
      }
    }
  }
}

}  // namespace sonar::recon
