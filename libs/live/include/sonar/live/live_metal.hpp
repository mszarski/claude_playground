// Apple Metal 3 + Accelerate vDSP entry points for sonar::live:
//   - multiscale_cells_metal / multiscale_cells_metal_resident (wired in detector.cpp)
//   - sweep_bank_metal + LRU device filter cache (wired in doppler_batched.cpp)
//   - sbl_metal_open / sbl_metal_step / sbl_metal_close (wired in doa.cpp)
//   - farfield_metal, mvdr_metal, range_bearing_power_metal, tone_bank_metal
//     (ready for Wave 2 wiring in beamform.cpp / chain.cpp / doppler.cpp)
//
// Wave 2 3-line hookups:
//   - beamform.cpp farfield_beamform: `else if (backend == Backend::Metal) farfield_metal(...);`
//   - beamform.cpp mvdr_beamform:     `else if (backend == Backend::Metal) status = mvdr_metal(...);`
//   - chain.cpp range_bearing_power:  `if (backend == Backend::Metal) return range_bearing_power_metal(...);`
//   - doppler.cpp tone_stage:         `else if (backend == Backend::Metal) tone_bank_metal(...);`
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "sonar/core/dlpack_abi.hpp"
#include "sonar/core/record.hpp"
#include "sonar/live/beamform_batched.hpp"
#include "sonar/live/doppler_batched.hpp"
#include "sonar/recon/backproject.hpp"

namespace sonar::live {

class ImagingProfile;
struct MapGeometry;
struct SblMetalState;

#if defined(__APPLE__) && defined(SONAR_HAVE_METAL) && SONAR_HAVE_METAL

// --- Multiscale detector + D-288 hull statistic (detector.cpp) -----------------------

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
                            float* hull_stat, float* hull_equiv, int device = 0);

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
                                     float* hull_stat, float* hull_equiv, int device = 0);

// --- Batched Doppler sweep & tone banks (doppler_batched.cpp / doppler.cpp) ----------

void clear_doppler_metal_filter_cache();
std::int64_t doppler_metal_working_set_bytes(int device = 0);

std::shared_ptr<SweepBankDeviceMaps> sweep_bank_metal(
    const SweepBankBatchedInput& in, const SweepBankBatchedOutput& out,
    DopplerProfile& prof, int device = 0, bool keep_device_maps = false);

void compress_with_cached_filter_metal(float* samples, std::int64_t n_ch, std::int64_t n, std::int64_t nf,
                                       std::uint64_t bank_id, const float* host_packed, std::size_t packed_floats,
                                       std::size_t h_complex_offset, DopplerProfile& prof, int device = 0);

void tone_bank_metal(const ToneBankBatchedInput& in, float* power, float* ratio,
                     unsigned char* flag, DopplerProfile& prof, int device = 0);

// --- Far-field, MVDR & range-bearing power map (beamform.cpp / chain.cpp) ------------

void farfield_metal(const float* samples, const float* w, const double* tau,
                    std::int64_t n, std::int64_t n_el, std::int64_t n_b,
                    double df, double fc, float* out, BeamformProfile& profile, int device = 0);

MvdrBatchedStatus mvdr_metal(const MvdrBatchedInput& in, float* out,
                             BeamformProfile& profile, int device = 0);

std::vector<float> range_bearing_power_metal(const PingRecord& record,
                                             const std::vector<double>& ranges,
                                             const std::vector<double>& bearings,
                                             bool hann, int device = 0,
                                             ImagingProfile* imaging = nullptr);

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_metal_resident(
    const std::vector<recon::BpInputs>& row_inputs, const std::vector<MapGeometry>& geometries,
    const std::vector<double>& fine_ranges, std::int64_t n_cells, std::int64_t cell_samples,
    std::int64_t skip_cells, bool cell_peak, bool keep_device_maps, int device, std::vector<float>& host_cells,
    const std::vector<const recon::BpProfileTable*>* row_profiles = nullptr,
    const std::vector<std::uint64_t>* row_table_ids = nullptr);

const float* fine_ptr_metal(const SweepBankDeviceMaps& dm);
DeviceTensorView device_maps_fine_dlpack_metal(const std::shared_ptr<SweepBankDeviceMaps>& dm);

// --- Sparse Bayesian Learning DOA (doa.cpp) ------------------------------------------

SblMetalState* sbl_metal_open(std::int64_t n, std::int64_t m, std::int64_t n_f,
                              std::int64_t n_l, const double* a, const double* y, int device = 0);

void sbl_metal_step(SblMetalState* s, const double* gamma, const std::int32_t* active,
                    std::int64_t n_active, const double* sigma2, double* num, double* den);

void sbl_metal_close(SblMetalState* s);

#endif  // defined(__APPLE__) && SONAR_HAVE_METAL

}  // namespace sonar::live
