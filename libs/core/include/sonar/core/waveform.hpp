// Analytic transmit waveforms, evaluated in closed form on host or device.
// Used by the simulator (exact synthesis, DECISIONS.md A-05) and to build
// matched-filter replicas.
#pragma once

#include <cmath>

#include "sonar/core/platform.hpp"

namespace sonar {

/// Plain-data waveform description (a device-friendly copy of sonar::Waveform).
struct WaveformParams {
  /// WaveformType as int: 0 CW, 1 LFM, 2 Gaussian, 3 Arbitrary (a sampled replica), 4 HFM. The
  /// closed-form functions below cover types 0, 1, 2 and 4; a type 3 pulse has no closed form
  /// and is read from its samples instead: by the simulator through sim::EnvelopeTable
  /// (synth.hpp, synth_kernel.hpp pair_sampled) and by pulse compression from the record's
  /// replica (pulse_compression.cpp build_arbitrary). Do not call them for type 3.
  int type = 0;
  double f_start = 0.0;   ///< Hz
  double f_stop = 0.0;    ///< Hz
  double duration = 0.0;  ///< s; the pulse occupies emission times [0, duration]
  double window_alpha = 0.0;  ///< Tukey taper fraction (CW, LFM, HFM)
  double amplitude = 1.0;     ///< peak amplitude at 1 m
};

/// Tukey (tapered cosine) window on x in [0, 1].
SONAR_INLINE double tukey(double x, double alpha) {
  if (x < 0.0 || x > 1.0) return 0.0;
  if (alpha <= 0.0) return 1.0;
  const double pi = 3.14159265358979323846;
  const double edge = 0.5 * alpha;
  if (x < edge) return 0.5 * (1.0 - std::cos(pi * x / edge));
  if (x > 1.0 - edge) return 0.5 * (1.0 - std::cos(pi * (1.0 - x) / edge));
  return 1.0;
}

/// Standard deviation in time of the Gaussian pulse whose amplitude spectrum is
/// -6 dB at +-bandwidth/2.
SONAR_INLINE double gaussian_sigma(double bandwidth) {
  const double pi = 3.14159265358979323846;
  return std::sqrt(2.0 * 0.6931471805599453) / (pi * bandwidth);
}

/// Hyperbolic FM phase (cycles) and instantaneous frequency (Hz) at emission time u:
/// instantaneous period 1/f(u) = 1/f_start + k u, k = (1/f_stop - 1/f_start) / duration.
SONAR_INLINE void hfm_phase_and_freq(double f_start, double f_stop, double duration, double u,
                                     double& phase_cycles, double& freq) {
  const double k = (1.0 / f_stop - 1.0 / f_start) / duration;
  const double x = k * f_start * u;
  if (std::abs(x) < 1e-12) {
    phase_cycles = f_start * u * (1.0 - 0.5 * x);
  } else {
    phase_cycles = std::log1p(x) / k;
  }
  freq = f_start / (1.0 + x);
}

/// Phase (cycles) of the pulse at emission time u, without the check that u is inside it.
SONAR_INLINE double waveform_phase(const WaveformParams& w, double u) {
  switch (w.type) {
    case 0: return w.f_start * u;
    case 1: return (w.f_start + 0.5 * (w.f_stop - w.f_start) / w.duration * u) * u;
    case 2: return 0.5 * (w.f_start + w.f_stop) * (u - 0.5 * w.duration);
    case 4: {
      double phase = 0.0, freq = 0.0;
      hfm_phase_and_freq(w.f_start, w.f_stop, w.duration, u, phase, freq);
      return phase;
    }
    default: return 0.0;
  }
}

/// Envelope of the pulse at emission time u; zero outside it.
SONAR_INLINE double waveform_envelope(const WaveformParams& w, double u) {
  if (u < 0.0 || u > w.duration) return 0.0;
  if (w.type == 2) {
    const double sigma = gaussian_sigma(w.f_stop - w.f_start);
    const double d = u - 0.5 * w.duration;
    return std::exp(-0.5 * (d / sigma) * (d / sigma));
  }
  return tukey(u / w.duration, w.window_alpha);
}

/// Evaluate the pulse at emission time u (s). Returns false outside the pulse, and for a
/// type it does not know (3, Arbitrary, included). Pulse compression builds its replicas of
/// types 0, 1, 2 and 4 with it (libs/dsp/src/pulse_compression.cpp build).
/// The analytic signal is amplitude * envelope * exp(j 2 pi phase_cycles).
/// `freq` is the instantaneous frequency (Hz), for frequency-dependent losses.
SONAR_INLINE bool waveform_eval(const WaveformParams& w, double u, double& envelope,
                                double& phase_cycles, double& freq) {
  if (u < 0.0 || u > w.duration) return false;
  switch (w.type) {
    case 0:  // CW
      envelope = tukey(u / w.duration, w.window_alpha);
      phase_cycles = w.f_start * u;
      freq = w.f_start;
      return true;
    case 1: {  // LFM
      const double k = (w.f_stop - w.f_start) / w.duration;
      envelope = tukey(u / w.duration, w.window_alpha);
      phase_cycles = (w.f_start + 0.5 * k * u) * u;
      freq = w.f_start + k * u;
      return true;
    }
    case 2: {  // Gaussian-enveloped tone, centred in the pulse window
      const double fc = 0.5 * (w.f_start + w.f_stop);
      const double sigma = gaussian_sigma(w.f_stop - w.f_start);
      const double d = u - 0.5 * w.duration;
      envelope = std::exp(-0.5 * (d / sigma) * (d / sigma));
      phase_cycles = fc * d;
      freq = fc;
      return true;
    }
    case 4: {  // HFM
      envelope = tukey(u / w.duration, w.window_alpha);
      hfm_phase_and_freq(w.f_start, w.f_stop, w.duration, u, phase_cycles, freq);
      return true;
    }
    default:
      return false;
  }
}

}  // namespace sonar

#include "sonar/core/record.hpp"

namespace sonar {

/// Device-friendly copy of a record's waveform description.
inline WaveformParams waveform_params(const Waveform& w) {
  WaveformParams p;
  p.type = static_cast<int>(w.type);
  p.f_start = w.f_start;
  p.f_stop = w.f_stop;
  p.duration = w.duration;
  p.window_alpha = w.window_alpha;
  p.amplitude = w.amplitude;
  return p;
}

}  // namespace sonar
