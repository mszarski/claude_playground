// Time-domain backprojection: the one kernel behind FLS, SAS and flank imaging.
//
// Input is a list of records (transmit position, receive position, time series)
// grouped by ping, and a list of output points. Output is the coherent sum per
// point. See DECISIONS.md D-01 (equation), D-05 (interpolation), D-06 (precision).
//
// Units and conventions: SI; world frame north-east-down (z positive down), element
// vectors in the body frame; beamwidths are full widths at half maximum in radians;
// delays are two-way through a transmitter and a receiver that may differ (bistatic).
// The output keeps the units of the input samples: no level convention enters here.
// The sound speed of each ping and the sediment speed of a refracting interface have no
// default; `make_inputs` and `backproject` throw when one is not stated.
#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "sonar/core/dlpack_abi.hpp"
#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/core/vec.hpp"

namespace sonar::recon {

enum class Interp : std::int32_t { Nearest = 0, Linear = 1, Sinc = 2 };

/// How the receive platform's position during reception is obtained (DECISIONS.md D-07).
enum class PositionLookup : std::int32_t {
  Analytic = 0,       ///< first-order pose model only
  SoftwareTable = 1,  ///< plus a tabulated residual, linear interpolation in float32
  Texture = 2,        ///< plus the residual from GPU texture memory with hardware filtering
                      ///< (on the host backend: the same 8-bit-weight arithmetic, emulated)
};

inline constexpr int kSincTaps = 8;
inline constexpr int kSincPhases = 128;
inline constexpr double kSincKaiserBeta = 6.0;

/// One ping: the reference geometry held in double precision.
struct BpGroup {
  Vec3d tx_pos;                 ///< transmitter (or virtual source) at transmit, world
  Vec3d tx_dir;                 ///< unit direction of travel, plane-wave transmit only
  std::int32_t tx_plane_wave = 0;
  // Receive body at the transmit instant. The reference point is the body point
  // `ref_lever` (the array centre); its position at time t after transmit is
  // rx_pos + rx_vel t + R(rx_rpy + rx_rates t) ref_lever, evaluated exactly.
  Vec3d rx_pos, rx_vel, rx_rpy, rx_rates;
  Vec3d ref_lever;
  // Derived on the host so the kernel can avoid float64 work (see group_sum):
  Mat3d rot0;                      ///< body-to-world rotation at transmit
  std::int32_t static_attitude = 0;  ///< 1 when the attitude rates are zero: rot0 holds throughout
  float aperture = 0.0F;           ///< largest element offset from the reference point, m
  float speed = 0.0F;              ///< |rx_vel|, m/s
  float turn_rate = 0.0F;          ///< |rx_rates|, rad/s
  double sound_speed = kNaN;    ///< m/s; from the record, which must state it
  double start_time = 0.0;      ///< time of sample 0 after transmit
  double sample_rate = 0.0;
  double carrier = 0.0;         ///< Hz removed from the samples; 0 for analytic input
  std::int64_t first_record = 0;
  std::int64_t n_records = 0;
  std::int64_t sample_offset = 0;  ///< index of this group's first complex sample
  std::int64_t n_samples = 0;      ///< samples per record
  // Trajectory residual table: position minus the first-order model, world frame.
  std::int64_t traj_offset = 0;    ///< first entry of this ping in BpInputs::trajectory
  std::int32_t traj_count = 0;     ///< entries; 0 = no table
  double traj_t0 = 0.0;            ///< time of entry 0 after transmit, s
  double traj_dt = 1.0;            ///< spacing, s
  /// How far the platform may be from its first-order pose during this ping, m: what the
  /// cheap field-of-view pre-test of the kernel adds to the reach of the array before it
  /// rejects a (point, ping) pair. Set by make_inputs (see BpInputs::kTrajectoryAllowance).
  float traj_allowance = 0.02F;
  float traj_residual_max = 0.0F;  ///< largest norm in this ping's residual table, m; 0 without a table
  // Transmit beam, for the field-of-view test and directivity weighting.
  Vec3f tx_boresight, tx_az, tx_el;
  float tx_bw_az = 0.0F, tx_bw_el = 0.0F;  ///< NaN = omnidirectional
};

/// One receive element of one ping, relative to its group's reference point.
struct BpRecord {
  Vec3f d;        ///< offset from the group reference point, body frame, m
  Vec3f boresight, az, el;  ///< body frame
  float bw_az = 0.0F, bw_el = 0.0F;  ///< NaN = omnidirectional
  float weight = 1.0F;               ///< aperture weighting
};

/// Most knots a sound-speed profile of the imaging correction may have (BpProfileTable).
inline constexpr int kMaxProfileKnots = 64;

/// A depth-only sound-speed profile for the imaging correction (sonar-xp9i phase 2; opt-in, `BpOptions::profile`).
/// The kernel takes each leg's travel time from a table of the earliest path without a surface or bottom contact
/// (direct, or turning in the profile), built on the host by python/gpusonar/recon/profile.py from libs/sim
/// refraction.cpp: per sensor depth zs (n_zs nodes zs0 + i dzs), point depth z (nz nodes z0 + j dz) and horizontal
/// range R (nr nodes r0 + k dr), `excess` = travel time minus hypot(R, z - zs) / c_ref and `dsin` = the sine of the
/// launch grazing angle (+ down) minus the straight line's. Each leg is then hypot / c_ref in double (D-06's split
/// keeps that part exact) plus the small excess interpolated (trilinear, float tables, double weights); the receive
/// leg's direction at the array is the curved one, so the per-element differential delay keeps D-06's float32 form
/// on the apparent geometry. NaN in a table (a shadow zone: no such path) drops the contribution. The interpolation
/// error is bounded in docs/PHYSICS_NOTES.md Sec. 47 and tested against the exact solve
/// (tests/python/test_recon_profile.py). Pointers are host memory; the CUDA and Metal backends upload the tables.
struct BpProfileTable {
  const float* excess = nullptr;  ///< [n_zs, nz, nr], s
  const float* dsin = nullptr;    ///< [n_zs, nz, nr]
  std::int32_t n_zs = 0, nz = 0, nr = 0;
  double zs0 = 0.0, dzs = 1.0, z0 = 0.0, dz = 1.0, r0 = 0.0, dr = 1.0;
  double c_ref = kNaN;            ///< m/s: the speed of the tables' straight part
  std::int32_t n_knots = 0;       ///< the profile's knots, for the speed at the array (element differentials)
  double knot_z[kMaxProfileKnots] = {};
  double knot_c[kMaxProfileKnots] = {};
  float angle_margin = 0.0F;      ///< rad: largest |curved - straight| launch angle in the tables (beam pre-tests)
  /// 1: the sensor-depth nodes are the listed depths `zs_nodes` (at most kMaxProfileKnots), each sensor must be within
  /// 1e-4 m of one (else no contribution), no interpolation in sensor depth; 0: nodes zs0 + i dzs, linear between.
  std::int32_t zs_exact = 0;
  double zs_nodes[kMaxProfileKnots] = {};
  /// D-420 (range-dependent water, docs/tasks/LIVE_RANGE_DEPENDENT.md): an optional outer azimuth axis, the tables then
  /// [n_az, n_zs, nz, nr], one [n_zs, nz, nr] block per world NED azimuth az0 + i daz (rad from north towards east, of
  /// the horizontal vector from the sensor to the point), linear between neighbouring blocks; `az_periodic` 1: the
  /// blocks go once round (the last's neighbour is the first), 0: azimuths beyond the ends take the end block.
  /// n_az 1 (the default): one block for every azimuth, the layout and the arithmetic exactly as before.
  std::int32_t n_az = 1;
  std::int32_t az_periodic = 0;
  double az0 = 0.0, daz = 1.0;
};

/// The number of floats in each of a profile table's two tables (n_az * n_zs * nz * nr).
inline std::size_t profile_table_values(const BpProfileTable& p) {
  const std::size_t n_az = p.n_az > 1 ? static_cast<std::size_t>(p.n_az) : 1;
  return n_az * static_cast<std::size_t>(p.n_zs > 0 ? p.n_zs : 0) * static_cast<std::size_t>(p.nz > 0 ? p.nz : 0) *
         static_cast<std::size_t>(p.nr > 0 ? p.nr : 0);
}

struct BpOptions {
  Interp interp = Interp::Sinc;
  bool stop_and_hop = false;       ///< freeze the receiver at its transmit-time position
  float fov_factor = 0.0F;         ///< accept directions within fov_factor * FWHM / 2; 0 = no limit
  bool directivity_weight = false; ///< weight by the element patterns
  /// Along-track ambiguity weight (sonar-v6rn; recon::ambiguity_weight in backproject_kernel.hpp): the receive
  /// array's grating-lobe spacing in direction cosine (wavelength / element pitch) and the ambiguity-to-signal
  /// amplitude ratio rho at which the weight is 1/2. ambiguity_du = 0: off, the kernel unchanged bit for bit.
  float ambiguity_du = 0.0F;
  float ambiguity_level = 0.0F;
  std::int32_t spreading = 0;      ///< multiply by (R_tx R_rx)^(spreading/2): 0 none, 1, 2
  PositionLookup position_lookup = PositionLookup::Analytic;
  /// Refraction at a flat sediment-water interface (ASASIN Sec. III-B, DECISIONS.md D-23).
  /// Points with z > interface_z are in the sediment; sound travels at each ping's sound
  /// speed above the interface and at sediment_speed below it, along the Snell path.
  bool refraction = false;
  double interface_z = 0.0;      ///< m, NED (z down)
  double sediment_speed = kNaN;  ///< m/s; no default: required when `refraction` is set
  /// The imaging correction for a depth-only sound-speed profile (sonar-xp9i phase 2): travel times through the
  /// profile in place of range over each ping's one speed. Opt-in; off, the kernel is unchanged bit for bit. Not
  /// with `refraction` (the sediment interface) or a plane-wave transmit (refused).
  bool profile = false;
  BpProfileTable profile_table;
  /// Ray culling (ASASIN Sec. II-C, DECISIONS.md D-09). The output points must form a
  /// grid of grid_rows x grid_cols in row-major order. Blocks of cull_block x cull_block
  /// points whose corners all lie outside a ping's transmit or receive beam are skipped
  /// for that ping. Needs fov_factor > 0. cull_block = 0 disables culling.
  std::int32_t cull_block = 0;
  std::int64_t grid_rows = 0;
  std::int64_t grid_cols = 0;
  std::int32_t device = 0;  ///< CUDA device index (multi-GPU: one call per device, per image tile)
  bool cuda_graph = false;  ///< opt-in steady-state CUDA Graph capture/replay (Backend::Cuda only)
};

using BackprojectOptions = BpOptions;

/// What culling did, for the processing log.
struct BpStats {
  std::int64_t ping_blocks_total = 0;  ///< pings x blocks
  std::int64_t ping_blocks_kept = 0;   ///< those the kernel actually visited
};

/// The least allowance for the trajectory residual in the kernel's field-of-view pre-test, m.
/// 2 cm is what the kernel always added, and all it added until DECISIONS.md D-92: enough
/// for the millimetres to centimetres a short ping strays from its first-order pose, not
/// for a long ping or a turning platform with a navigation table
/// (docs/HARDCODED_AUDIT.md R-1), where pairs the exact test would keep were then rejected
/// at the beam edges. It is now the floor of the allowance taken from each ping's table.
inline constexpr float kTrajectoryAllowance = 0.02F;
/// `trajectory_allowance` value of make_inputs that takes the allowance from each ping's
/// own residual table (the default).
inline constexpr float kTrajectoryAllowanceFromTable = -1.0F;

/// Everything the kernel needs, in flat arrays.
struct BpInputs {
  std::vector<BpGroup> groups;
  std::vector<BpRecord> records;
  std::vector<std::complex<float>> samples;  ///< all records, concatenated
  std::vector<Vec3f> trajectory;             ///< residual tables of all pings, concatenated
};

/// Build kernel inputs from conditioned ping records (complex baseband or analytic).
/// `weights`, when given, holds one aperture weight per channel of each record.
/// `trajectory_upsample` > 0 builds each ping's residual table from its INS samples,
/// upsampled by that factor with cubic interpolation (the paper upsamples before
/// loading the texture).
/// `trajectory_allowance` (m) is the allowance for the trajectory residual in the kernel's
/// field-of-view pre-test. The default, kTrajectoryAllowanceFromTable (any negative value),
/// takes it from each ping's own residual table: max(kTrajectoryAllowance, largest residual
/// in the table). That never rejects a pair the fixed 2 cm keeps, stops rejecting pairs of
/// a ping that strays further, and is the 2 cm itself for a ping without a table. A value
/// >= 0 is used for every ping as given (kTrajectoryAllowance: the behaviour before D-92).
/// The value reaches the kernel, host or CUDA, in BpGroup::traj_allowance.
BpInputs make_inputs(const std::vector<const PingRecord*>& pings,
                     const std::vector<std::vector<float>>* weights = nullptr,
                     int trajectory_upsample = 0,
                     float trajectory_allowance = kTrajectoryAllowanceFromTable);

/// Coherent sum at each output point, added into `image` (size points.size()).
/// `weight_sum`, when not null, receives the sum of weights that contributed per point.
void backproject(Backend backend, const BpInputs& inputs, const std::vector<Vec3d>& points,
                 const BpOptions& options, std::complex<float>* image, float* weight_sum = nullptr,
                 BpStats* stats = nullptr);

/// Per-collection kernel inputs kept on a CUDA device between calls (docs/DECISIONS.md D-40).
struct BpResident;

/// A collection prepared once and imaged many times: tiles, depth layers, autofocus
/// iterations, several devices. On the CUDA backend the samples, ping and element tables
/// and the interpolation table are uploaded to a device on first use there and stay until
/// the session is destroyed; each call then moves only its points and its image. On the
/// host backend a session just saves rebuilding the inputs.
class BpSession {
 public:
  explicit BpSession(BpInputs inputs, bool cuda_graph = false);
  ~BpSession();
  BpSession(const BpSession&) = delete;
  BpSession& operator=(const BpSession&) = delete;

  const BpInputs& inputs() const { return inputs_; }
  /// Same contract as the free function `backproject`. Safe to call from several threads
  /// with different `options.device`.
  void backproject(Backend backend, const std::vector<Vec3d>& points, const BpOptions& options,
                   std::complex<float>* image, float* weight_sum = nullptr, BpStats* stats = nullptr);
  /// Bytes held on all devices so far.
  std::size_t resident_bytes() const;

  void set_cuda_graph(bool enable) { cuda_graph_ = enable; }
  bool cuda_graph() const { return cuda_graph_; }
  std::uint64_t cuda_graph_launches() const;
  std::uint64_t cuda_graph_captures() const;

  /// Replace the session's ping inputs in place (reusing resident device slabs when sizes fit).
  /// Steady-state fixed-pointer CUDA Graph replay (our design, `ours`; a related idea in NVIDIA/cuRF
  /// v0.1.0, Apache-2.0, read at README level only: docs/OPEN_SOURCE.md 3.15).
  void update_pings(BpInputs inputs);
  /// Pre-upload resident inputs to `device` on Backend::Cuda.
  void ensure_cuda_resident(int device = 0) const;
  /// Zero-copy borrowed DLPack v1.0 view (`confirmed`; DeviceTensorView is our design, `ours`; a
  /// related idea in NVIDIA/cuRF v0.1.0, README level only: docs/OPEN_SOURCE.md 3.15) of the ping samples
  /// (kDLCUDA when resident on CUDA, else kDLCPU).
  DeviceTensorView samples_dlpack(int device = -1, std::shared_ptr<void> keepalive = {}) const;

 private:
  BpInputs inputs_;
  std::vector<float> sinc_table_;
  bool cuda_graph_ = false;
  mutable std::mutex mutex_;
  mutable std::vector<std::shared_ptr<BpResident>> resident_;
};

using BackprojectSession = BpSession;

/// The culling mask on its own: one byte per (ping, block), 1 = visit. Host backend.
std::vector<unsigned char> cull_mask(const BpInputs& inputs, const std::vector<Vec3d>& points,
                                     const BpOptions& options);

/// Test hook: the delay each record contributes at each point, as the kernel computes it.
/// Returns, per (point, record): sample position (double precision equivalent) and
/// carrier phase in cycles, modulo 1. `metal_arithmetic`: the Metal kernel's double-single arithmetic
/// (ds_float.hpp, the functions backproject_metal.metal calls) run on the host instead of the double kernel's.
void debug_delays(const BpInputs& inputs, const std::vector<Vec3d>& points, const BpOptions& options,
                  std::vector<double>& sample_position, std::vector<double>& phase_cycles,
                  bool metal_arithmetic = false);

}  // namespace sonar::recon
