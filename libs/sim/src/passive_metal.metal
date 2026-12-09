// Metal 3 kernel of the one-way passive sources (sonar-jc0k): one thread a (channel, sample), the sum over rays of the
// tones or of the interpolated emission series, as passive_cuda.cu does in double. Metal has no double (MSL
// Specification 4.1 section 2.1), so the arithmetic is libs/sim/include/sonar/sim/passive_float.hpp: ds_float for the
// times, delays, tone phases and series positions; float for weights, gains and the sum (the host runs the same source
// as `passive_run_float_host`, tests/python/test_metal_emulation.py). The host builds the knot plan, the ray tables and
// the absorption-shaped series and adds the float result into the record (passive_metal.mm). No atomics: each thread
// owns one output sample. Written to the CUDA path's interface; never compiled or run on Apple hardware.
#include <metal_stdlib>
#include "sonar/core/ds_float.hpp"
#include "sonar/sim/passive_float.hpp"

using namespace metal;
using namespace sonar;

kernel void passive_sample_kernel(constant PassiveFloatParams& p [[buffer(0)]],
                                  device const ds_float* knots [[buffer(1)]],
                                  device const ds_float* clock_offset [[buffer(2)]],
                                  device const ds_float* inv_rate [[buffer(3)]],
                                  device const ds_float* delay [[buffer(4)]],
                                  device const float* gain [[buffer(5)]],
                                  device const float* tone_scale [[buffer(6)]],
                                  device const ds_float* tone_freq [[buffer(7)]],
                                  device const float* tone_phase_cycles [[buffer(8)]],
                                  device const float* amp [[buffer(9)]],
                                  device const float* series [[buffer(10)]],
                                  device const float* kaiser_table [[buffer(11)]],
                                  device float* out [[buffer(12)]],
                                  constant long& base [[buffer(13)]],
                                  constant long& count [[buffer(14)]],
                                  uint gid [[thread_position_in_grid]]) {
  const long local = static_cast<long>(gid);
  if (local >= count) return;
  float re = 0.0f;
  float im = 0.0f;
  passive_float_sample(p, base + local, knots, clock_offset, inv_rate, delay, gain, tone_scale, tone_freq,
                       tone_phase_cycles, amp, series, kaiser_table, re, im);
  out[2 * local] = re;
  out[2 * local + 1] = im;
}
