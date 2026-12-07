// Echo synthesis: the simulator's forward model (ASASIN Eq. 1 generalised to
// bistatic, moving, multipath geometry). See DECISIONS.md A-05.
//
// Units and conventions: SI, world frame north-east-down. `WaveformParams::amplitude` is
// the PEAK amplitude at 1 m in the record's sample units (the convention of
// record.hpp; this file never sees a level in dB, so the peak-or-rms reading of a
// source level is settled before it). Absorption is dB/m, one way, applied over the whole
// path length. Signal sign exp(+i w t).
//
// Fixed capacities, and what happens at each (docs/HARDCODED_AUDIT.md S-5 to S-7):
//  - kMaxEnvelopeBands knot frequencies for a sampled pulse: more is an error.
//  - kAbsorptionTableSize points of absorption over [absorption_f_min, absorption_f_max]:
//    a frequency outside is read at the nearest end. `synthesize` throws when that clamp
//    would change a level by more than `absorption_clamp_limit_db` over the longest path
//    in the record's window (absorption_clamp_error_db below is the measure).
//  - 16 amplitude knots along a swept pulse (synth_kernel.hpp, kKnots): beam patterns and
//    loss are interpolated linearly in frequency between them. Not checked: a pattern null
//    that crosses a wide band is under-sampled (small; stated in CONFIGURATION.md).
//  - arrival_passes_out / arrival_passes_back passes of the arrival-time solve: what is
//    left is bounded by arrival_residual below; `synthesize` throws when the bound exceeds
//    `arrival_residual_limit`, and `arrival_passes_for` gives the count a case needs.
#pragma once

#include <cstdint>
#include <vector>

#include "sonar/core/directivity.hpp"
#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/core/vec.hpp"
#include "sonar/core/waveform.hpp"
#include "sonar/sim/pose_buffer.hpp"

namespace sonar::sim {

/// A transducer in the world frame with first-order motion (plus body lever arm for sub-ping INS interpolation).
struct SynthElement {
  Vec3d position;  ///< at the transmit instant, m
  Vec3d velocity;  ///< m/s
  ElementAxes<double> axes;  ///< world frame
  double beamwidth_az = kNaN;
  double beamwidth_el = kNaN;
  /// Sample clock of this channel: true time of sample n is
  /// start_time + clock_offset + n / (sample_rate * (1 + clock_drift)).
  double clock_offset = 0.0;
  double clock_drift = 0.0;  ///< fractional frequency error (ppm * 1e-6)
  /// Transmitter only: a steered transmit line's unit axis (world frame) and b.a, the steered boresight's component
  /// along it (core/directivity.hpp `line_directivity`). NaN axis: the element pattern, as before.
  Vec3d line_axis{kNaN, kNaN, kNaN};
  double line_offset = 0.0;
  /// Body-frame lever arm (including any true calibration offset) used when `SynthParams::trajectory` is active.
  Vec3d lever_arm{};
};

/// One two-way propagation path. Outbound sound travels in a straight line from the
/// transmitter to `q`; returning sound travels in a straight line from `p` to each
/// receiver. For a direct echo q == p == the scatterer. For a boundary bounce they are
/// the scatterer's images. For a traced eigenray they are the apparent positions
/// (travel time times sound speed along the launch or arrival direction).
struct SynthPath {
  Vec3d q, q_velocity;
  Vec3d p, p_velocity;
  Vec3d q_accel{};      ///< optional intra-ping reflector acceleration (world m/s^2, default 0)
  Vec3d p_accel{};      ///< optional intra-ping return-leg reflector acceleration (world m/s^2, default 0)
  float amp_re = 1.0F;  ///< complex amplitude on top of spreading, absorption and
  float amp_im = 0.0F;  ///< directivity: target strength, reflection coefficients
};

inline constexpr int kAbsorptionTableSize = 16;

/// Most knot frequencies of the frequency-dependent gain of a sampled pulse.
inline constexpr int kMaxEnvelopeBands = 33;

/// The HFM phase re-seed interval (samples) of the kernel before the option existed (D-283 to D-335): what every
/// backend used until the owner's decision of 2026-12-04, and what Metal still uses.
inline constexpr int kHfmReseedLegacy = 4;
/// Largest interval `synthesize` takes: the longest a standalone study measured (D-330; 16 samples at 8 kHz on the
/// 12 km sweep: 8.8e-7 relative rms). Longer intervals grow the stepping error as the cube.
inline constexpr int kHfmReseedMax = 16;

/// The HFM re-seed interval a backend uses when SynthParams::hfm_reseed_interval is 0 (its default). THE one place the
/// per-backend default lives (the Python binding `synth_hfm_reseed_default` reads it). The owner, 2026-12-04: "yes 8
/// for cpu and cuda, metal stays at 4". Host and CUDA step in double (8: 3.2e-7 rad at most on the 12 km sweep at
/// 8 kHz, docs/PHYSICS_NOTES.md Sec. 48); Metal steps in float32 and has never run on Apple hardware (Sec. 48.5).
constexpr int hfm_reseed_default(Backend backend) {
  return backend == Backend::Metal ? kHfmReseedLegacy : 8;
}

/// Whether `n` is an HFM re-seed interval `synthesize` takes: 0 (the backend's default, hfm_reseed_default) or a
/// power of two from 1 to kHfmReseedMax.
constexpr bool hfm_reseed_interval_valid(int n) {
  return n == 0 || (n >= 1 && n <= kHfmReseedMax && (n & (n - 1)) == 0);
}

/// The complex envelope b(u) of a sampled (arbitrary) pulse, on a grid fine enough to be
/// read with a four-point cubic (python/gpusonar/sim/waveform.py builds it: windowed-sinc
/// interpolation of the envelope's samples onto a grid `table_factor` times finer).
/// The pulse is b(u) exp(2 pi i carrier u) for emission times 0 <= u <= duration.
///
/// For loss that depends on frequency the envelope is split into `n_bands` parts by
/// triangular weights in frequency about `knot_frequency`; a gain g_i on part i is a gain
/// piecewise linear in frequency through (knot_frequency[i], g_i). `data` holds, for each
/// fine sample, the n_bands parts and then their sum, as (re, im) pairs:
/// data[2 * (m * (n_bands + 1) + i)] is the real part of part i at fine sample m.
/// Plain data: `data` is a host pointer for the host backend and is replaced by a device
/// copy inside the CUDA backend.
struct EnvelopeTable {
  const double* data = nullptr;
  std::int64_t n_fine = 0;  ///< fine samples
  int n_bands = 0;          ///< 1 .. kMaxEnvelopeBands
  double rate = 0.0;        ///< fine samples per second of emission time
  double offset = 0.0;      ///< fine index of emission time 0
  double carrier = 0.0;     ///< Hz
  double knot_frequency[kMaxEnvelopeBands] = {};
};

struct SynthParams {
  WaveformParams waveform;
  double sound_speed = kNaN;  ///< m/s; no default: `synthesize` rejects a value that is not stated
  double sample_rate = 0.0;  ///< nominal, Hz
  double start_time = 0.0;   ///< nominal time of sample 0 after transmit, s
  std::int64_t n_samples = 0;
  bool complex_baseband = false;  ///< false: real passband output
  double center_frequency = 0.0;  ///< mixing frequency for baseband output; directivity reference
  bool spreading = true;          ///< apply 1/(R_out * R_back)
  /// Acceleration of the transmitter and every receiver (world, m/s^2): the part of the
  /// platform's motion within a ping that the record's first-order pose cannot express.
  Vec3d platform_acceleration;
  /// Absorption in dB/m, tabulated uniformly over [f_min, f_max].
  double absorption_f_min = 0.0;
  double absorption_f_max = 0.0;
  double absorption_db_per_m[kAbsorptionTableSize] = {};
  SynthElement tx;
  /// Passes of the fixed-point solves for the time sound meets the outbound point and the
  /// receiver. Each pass gains a factor (speed / c); what is left after n passes is about
  /// (R / c) (v / c)^n. Analytic pulses ran (3, 4) until the outbound residual was measured
  /// (0.007 rad at 8 kHz for 12 m/s closing at 400 m); (4, 4) leaves 5.5e-5.
  int arrival_passes_out = 4;
  int arrival_passes_back = 4;
  /// `synthesize` throws when the bound on the phase left by the passes above
  /// (arrival_residual) exceeds this, in radians. 0 or less: no check.
  double arrival_residual_limit = 0.05;
  /// `synthesize` throws when reading the absorption table outside its band would change a
  /// level by more than this (dB) over the longest path in the window. 0 or less: no check.
  double absorption_clamp_limit_db = 0.1;
  /// Waveform type 3 (Arbitrary) only: the pulse's envelope.
  EnvelopeTable envelope;
  /// Waveform type 4 (HFM) only: samples between exact evaluations of the phase; in between the phasor is stepped by
  /// a second-order recurrence, which is off at step k of a block by phi''' k (k - 1) (k - 2) / 6 cycles
  /// (docs/PHYSICS_NOTES.md Sec. 48). 0 (default): the backend's own, hfm_reseed_default (8 on host and CUDA, 4 on
  /// Metal; sonar-td8u). 4 is the kernel as it was before the option, on every backend. `synthesize` resolves 0
  /// before the kernel runs; `hfm_reseed_interval_valid` says which values it takes.
  int hfm_reseed_interval = 0;
  /// Optional sub-ping ownship C^1 Hermite trajectory knots (`n_trajectory >= 2`, device pointer on CUDA).
  /// When non-null with `n_trajectory >= 2`, Stage A1 `arrival_time` evaluates `tx` and `rx` element positions at
  /// absolute times `ping_time + u` and `ping_time + t` from this table instead of quadratic constant acceleration.
  const SynthTrajSample* trajectory = nullptr;
  int n_trajectory = 0;
  double ping_time = 0.0;
  /// When true (default), `synthesize_into` automatically builds `trajectory` from `record.navigation.ins` whenever
  /// `record.navigation.ins.size() >= 2` and `trajectory == nullptr`.
  bool use_ins_trajectory = true;
};

/// Pass count used for sampled pulses (the NumPy reference engine runs the same number).
inline constexpr int kSampledArrivalPasses = 8;

/// Upper bound on the phase error (rad) the arrival-time solves leave: {outbound, return}.
/// Each pass of a solve gains a factor (speed / c) and the first guess is off by at most
/// the leg's travel time, which is at most the end of the record's window, so what is left
/// after n passes is at most  T_end (v / c)^n 2 pi f_top,  with T_end the time of the last
/// sample, v the largest speed that enters the solve (the outbound points' for the first
/// leg; the receivers', with the platform acceleration over T_end, for the second) and
/// f_top the highest frequency of the pulse.
struct ArrivalResidual {
  double out = 0.0;
  double back = 0.0;
};
ArrivalResidual arrival_residual(const SynthParams& params, const std::vector<SynthElement>& rx,
                                 const std::vector<SynthPath>& paths);

/// The same bound from its four numbers, for one leg and `passes` passes.
double arrival_residual_bound(double window_end, double speed, double sound_speed, double frequency, int passes);

/// Fewest passes (1 to 64) that bring the bound above under `tolerance` radians.
int arrival_passes_for(double window_end, double speed, double sound_speed, double frequency, double tolerance);

/// Set both pass counts of `params` to the fewest that leave under `tolerance` radians for
/// these receivers and paths.
void set_arrival_passes(SynthParams& params, const std::vector<SynthElement>& rx,
                        const std::vector<SynthPath>& paths, double tolerance);

/// Largest change of level (dB) that reading the absorption table at its nearest end, for
/// the frequencies of this pulse that lie outside [absorption_f_min, absorption_f_max],
/// causes over the longest path in the window, against the table continued linearly. 0 when
/// every frequency the kernel reads is inside the table, or the table is flat.
double absorption_clamp_error_db(const SynthParams& params);

/// Add the echoes of `paths` into `out` ([channels, n_samples], interleaved complex
/// when complex_baseband). `out` is accumulated into, not cleared. A sampled pulse
/// (waveform type 3) needs `params.envelope`, whose data must outlive the call.
void synthesize(Backend backend, const SynthParams& params, const std::vector<SynthElement>& rx,
                const std::vector<SynthPath>& paths, float* out);

/// Geometry and sampling for `synthesize`, taken from a record whose samples block has
/// its shape, kind, rate and start time set. Board clock errors come from the metadata.
SynthParams params_from_record(const PingRecord& record);
std::vector<SynthElement> elements_from_record(const PingRecord& record);

/// Synthesize straight into record.samples (accumulating).
void synthesize_into(Backend backend, PingRecord& record, const std::vector<SynthPath>& paths,
                     const SynthParams* params_override = nullptr);

}  // namespace sonar::sim
