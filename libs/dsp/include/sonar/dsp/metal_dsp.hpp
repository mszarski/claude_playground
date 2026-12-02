// Apple Metal 3 + Accelerate vDSP matched-filter pulse compression and baseband conversion.
#pragma once

#include <complex>
#include <cstdint>

#include "sonar/core/record.hpp"
#include "sonar/dsp/baseband.hpp"
#include "sonar/dsp/pulse_compression.hpp"

namespace sonar::dsp {

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

void baseband_metal(const float* in, bool is_real, std::int64_t n_channels, std::int64_t n,
                    std::int64_t n_out, std::int64_t k0, std::int64_t half, float taper_bins,
                    float gain, std::complex<float> rot, float* out, int device = 0);

void pulse_compress_metal(float* data, std::int64_t n_channels, std::int64_t n,
                          std::int64_t n_fft, const std::complex<float>* h, int device = 0);

#endif

/// Convenience wrappers executing `to_baseband` and `pulse_compress` on `Backend::Metal`.
inline void prepare_ping(PingRecord& record, const BasebandOptions& opt = {}, int device = 0) {
  to_baseband(record, opt, Backend::Metal, device);
}

inline void compress_ping(PingRecord& record, const PulseCompressionOptions& opt = {}, int device = 0) {
  pulse_compress(record, opt, Backend::Metal, device);
}

}  // namespace sonar::dsp
