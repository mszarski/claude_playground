// Apple Metal 3 + Accelerate vDSP dispatch entry points for sonar::sim.
#pragma once

#include <cstdint>
#include <vector>

#include "sonar/sim/reverb_batched.hpp"
#include "sonar/sim/synth.hpp"

namespace sonar::sim {

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

void synthesize_metal(const SynthParams& params, const std::vector<SynthElement>& rx,
                      const std::vector<SynthPath>& paths, float* out, int device = 0);

void reverb_accumulate_metal(const ReverbBatchSetup& setup, std::int64_t n_components,
                             ReverbShapeFn shape, void* context, float* total,
                             ReverbProfile& profile, int device = 0);

void reverb_finish_metal(const float* total, std::int64_t n_channels, std::int64_t n_low,
                         std::int64_t n, std::int64_t decimation, std::int64_t start,
                         double sample_rate, double start_time, double center_frequency,
                         bool carrier, bool real_output, float* out, int device = 0);

#endif

}  // namespace sonar::sim
