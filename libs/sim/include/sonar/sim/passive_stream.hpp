// One-way streaming passive synthesis on the host (OpenMP over receive channels).
//
// Evaluates exact retarded emission time u(t) = t - s(t) on a knot grid per (ray, channel),
// interpolates delay and element directivity linearly between knots, and synthesises:
//  - narrowband tones: sum_n A_n loss_n g_n cos(2 pi f_n (t0 + u) + phi_n) (or complex baseband
//    downshifted by exp(-2 pi i f_c t_nominal));
//  - broadband / arbitrary emission-time series (noise, file, or ship_signature propeller
//    cavitation): Kaiser- or Hann-windowed sinc interpolation (APL-UW TR 0702 Sec. 4.5.1,
//    eqs. 14-18) with per-ray frequency-dependent absorption.
//
// Mirrors python/gpusonar/sim/sources.py `_stream` step by step so `engine="cpp"` and
// `engine="numpy"` agree to floating-point rounding (< 1e-5 relative RMS).
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "sonar/core/record.hpp"
#include "sonar/core/vec.hpp"

namespace sonar::sim {

/// One apparent one-way propagation path from a radiating source to the receiving array.
struct PassivePath {
  Vec3d p;                                   ///< apparent source position at transmit instant, m (NED)
  Vec3d velocity;                            ///< apparent source velocity, m/s (NED)
  std::complex<double> amplitude{1.0, 0.0};  ///< excess complex amplitude relative to 1/r
};

/// One narrowband harmonic / tonal line at the source.
struct PassiveTone {
  double frequency = 0.0;            ///< Hz, absolute
  double peak_amplitude = 0.0;       ///< peak amplitude at 1 m in sample units
  double phase = 0.0;                ///< phase at scenario emission time 0, rad
  double absorption_db_per_m = 0.0;  ///< one-way absorption at `frequency`, dB/m
};

struct PassiveStreamOptions {
  double knot_interval = 4.0e-3;       ///< s between exact retarded-time solutions
  bool auto_knot_interval = false;     ///< halve `knot_interval` until phase error <= knot_phase_tolerance
  double knot_phase_tolerance = 0.01;  ///< rad target for auto_knot_interval
  double knot_phase_limit = 0.1;       ///< rad warning threshold
  double f_top = 0.0;                  ///< Hz used for knot phase error (<= 0: top of record band)
  bool spreading = true;               ///< apply 1 / (c * delay) spherical spreading
  double time_zero = 0.0;              ///< scenario time (s) added to emission time for tones
  bool analytic_tones = false;         ///< true: apply complex path reflection phase to real-record tones
  int interp_taps = 16;                ///< even number of taps >= 2 for windowed-sinc interpolation
  double interp_beta = 12.0;           ///< Kaiser shape (>= 0 when use_kaiser), ignored when !use_kaiser
  bool use_kaiser = true;              ///< true: Kaiser window; false: Hann window (TR 0702 eq. 17)
};

struct PassiveStreamResult {
  double knot_interval_used = 0.0;     ///< s
  double worst_phase_error_rad = 0.0;  ///< rad at f_top_hz
  double f_top_hz = 0.0;               ///< Hz
};

/// Synthesize narrowband tones for all (ray, channel) pairs into `out_real` ([n_channels, n_samples],
/// real passband records) or `out_complex` ([n_channels, n_samples], complex baseband records).
/// Accumulates into the output buffer.
PassiveStreamResult synthesize_passive_tones(const PingRecord& record,
                                             const std::vector<PassivePath>& paths,
                                             const std::vector<PassiveTone>& tones,
                                             const PassiveStreamOptions& options,
                                             double* out_real,
                                             std::complex<double>* out_complex);

/// Synthesize a continuous emission-time series (`noise`, `file`, or `ship_signature` cavitation)
/// for all (ray, channel) pairs into `out_real` ([n_channels, n_samples], real passband records)
/// or `out_complex` ([n_channels, n_samples], complex baseband records).
/// `series` holds `series_len` complex<double> samples starting at record emission time
/// `series_first` at rate `series_rate` Hz (real values in `.real()` when `!series_is_complex`,
/// or complex envelope about `series_carrier` Hz when `series_is_complex`).
/// Optional `absorption_db_per_m` has length `series_len` (dB/m at each FFT bin of `series`);
/// nullptr or all-zero skips the per-ray FFT absorption filter.
/// Accumulates into the output buffer.
PassiveStreamResult synthesize_passive_stream(const PingRecord& record,
                                              const std::vector<PassivePath>& paths,
                                              const std::complex<double>* series,
                                              std::int64_t series_len,
                                              bool series_is_complex,
                                              double series_rate,
                                              double series_first,
                                              double series_carrier,
                                              const double* absorption_db_per_m,
                                              const PassiveStreamOptions& options,
                                              double* out_real,
                                              std::complex<double>* out_complex);

}  // namespace sonar::sim
