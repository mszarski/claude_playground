// Far-field beamformers for a long-range (flank) array, one ping at a time, in C++: the
// counterparts of farfield_beamform and mvdr_beamform in python/gpusonar/flank.py.
//
//   farfield: conventional delay and sum with plane-wave steering, in the frequency domain.
//             It is what backprojection reduces to at long range, and cheaper per ping.
//   mvdr:     adaptive (minimum-variance distortionless-response) weights per sub-band and
//             range block, from the covariance of the other range blocks. It nulls what
//             extends in range (jammers, directional noise, reverberation) and narrows
//             the beam on what does not.
//
// Both take a conditioned record (complex baseband, pulse compressed: live::prepare) and
// give a bearing x time map whose time axis is the two-way delay to the array centre.
// Sources: docs/REFERENCES.md Sec. 12.2 (MVDR, diagonal loading; the 3e-2 loading is our choice).
#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/recon/backproject.hpp"

namespace sonar::live {

/// The receive array in the world frame. Forward is the element boresight; across is the
/// direction the elements run along (their principal axis, made perpendicular to forward
/// and pointing the way the element index increases); normal = forward x across.
struct ArrayAxes {
  Vec3d origin, forward, across, normal;
  std::vector<Vec3d> positions;  ///< world, calibration position offsets included
};
ArrayAxes array_axes(const PingRecord& record);
/// Calibrated receive centre independent of the look direction and row geometry.
Vec3d array_origin(const PingRecord& record);

/// Per-channel aperture weights: "rect", "hann" or "hamming". The window is laid across the
/// aperture and reaches its end value half a pitch beyond the outer elements.
std::vector<float> aperture_weights(const PingRecord& record, const std::string& window);

/// Plane-wave delays p_n . u / c, [n_bearing][n_elements] row major: positive where the
/// element is nearer the source and hears it earlier.
std::vector<double> steering_delays(const PingRecord& record, const std::vector<double>& bearings);

/// The weights an MVDR map was formed with (MvdrOptions::keep_weights; flank.py MvdrWeights the same), for the detector's
/// sidelobe rule: what each beam passes of an echo from another bearing (sonar-gw0o).
struct MvdrWeights {
  std::int64_t n_sub = 0, n_blocks = 0, n_b = 0, n_el = 0, block = 0;
  std::vector<std::complex<float>> coeff;  ///< [n_sub][n_blocks][n_b][n_el]: n_el conj(w), as the map applies them
  std::vector<double> f_abs;               ///< [n_sub] each sub-band's centre frequency, Hz
  std::vector<double> tau;                 ///< [n_b][n_el] steering delays, s
  std::vector<double> ranges;              ///< [n_samples] the range of every sample of the record, m
  /// [n_b]: the power each beam passes of a plane wave from bearing b0 relative to its own look direction, at most 1: the
  /// largest over the sub-bands, the range blocks of the samples in [r_lo, r_hi] and the bearings b0 - 1 .. b0 + 1.
  std::vector<double> response(std::int64_t b0, double r_lo, double r_hi) const;
};

struct BeamMap {
  std::int64_t n_bearings = 0, n_samples = 0;
  std::int64_t n_valid = 0;                ///< columns with a fully overlapped replica; later ones are not usable
  std::vector<std::complex<float>> data;   ///< [n_bearings][n_samples] row major
  std::vector<double> bearings;            ///< rad, from the boresight towards increasing element index
  std::vector<double> times;               ///< two-way time of each column, s
  std::vector<double> ranges;              ///< c t / 2, m
  std::shared_ptr<const MvdrWeights> weights;   ///< mvdr_beamform with MvdrOptions::keep_weights; else empty

  const std::complex<float>* row(std::int64_t bearing) const { return data.data() + bearing * n_samples; }
  /// The map without the tail where the matched filter only partly overlaps the data (the
  /// last pulse length of the record). Detection must not run on that tail.
  BeamMap valid() const;
};

/// Conventional far-field beamformer: B(u, f) = sum_n w_n X_n(f) exp(-j 2 pi (f + fc) p_n . u / c).
/// Each channel is delayed by its plane-wave lead, exactly (a phase ramp over frequency).
/// On the CUDA backend the transforms and the steered sums run on the device
/// (beamform_batched.hpp); `batched` runs that formulation on the host (for tests).
BeamMap farfield_beamform(const PingRecord& record, const std::vector<double>& bearings, const std::string& window = "rect",
                          Backend backend = Backend::Host, int device = 0, bool batched = false);

struct MvdrOptions {
  std::int64_t n_subbands = 32;   ///< narrow against c / aperture, so one steering vector fits each
  double loading = 3e-2;          ///< diagonal loading, as a fraction of the mean element power in the training data
  std::int64_t block = 256;       ///< samples per range block
  std::int64_t guard_blocks = 1;  ///< blocks either side of a block that are kept out of its training data
  /// The loading is at least this many times the sub-band's noise floor (mvdr_noise_floor of its covariance over the
  /// whole record): weights fitted to a covariance estimated from a few hundred snapshots otherwise have random
  /// sidelobes some 20 dB below the beam, which the detector's sidelobe rule does not expect (sonar-gw0o, ours). 0: off.
  double noise_loading = 10.0;
  /// White-noise-gain constraint (sonar-gw0o): a beam's noise gain n_el |w|^2 may exceed the conventional beam's (1) by
  /// at most this many dB; a beam that would exceed it gets the least extra loading that meets it. Without it, a strong
  /// echo in the training data close to a beam's look direction is partly nulled by that beam (signal self-nulling),
  /// whose weights then grow and whose sidelobes rose to the echo's own level. Infinity: off.
  double wng_db = 3.0;
  /// The map keeps its weights (BeamMap::weights), for the live chain's sidelobe rule (sonar-gw0o).
  bool keep_weights = false;
};

/// How each frequency bin is shared between the MVDR sub-bands of [lo, hi) (baseband Hz): `band[i]` is the lower of
/// the two sub-bands bin i falls between (-1: outside the band, dropped) and `weight[i]` its share; sub-band band[i] + 1
/// takes 1 - weight[i]. Between two sub-band centres the shares are cos^2 and sin^2 of (pi / 2) (f - centre) / width,
/// which add to one; below the first centre and above the last a bin is its sub-band's alone. Brick-wall sub-bands
/// gave the beam a gain that steps from sub-band to sub-band, periodic in frequency with the sub-band width, which puts
/// echoes c / (2 width) apart in range (sonar-gw0o, ours). flank.py mvdr_subband_weights is the same arithmetic.
void mvdr_subband_weights(std::int64_t n, double sample_rate, double lo, double hi, std::int64_t n_subbands,
                          std::vector<std::int32_t>& band, std::vector<float>& weight);

/// The noise floor of an element covariance (n_el x n_el, interleaved complex, row major, Hermitian; the lower
/// triangle is read): the mean of its smallest max(1, n_el / 2) eigenvalues (flank.py mvdr_noise_floor the same).
double mvdr_noise_floor(const double* covariance, std::int64_t n_el);

/// Adaptive beamformer. In every sub-band and range block the element covariance R comes
/// from the other range blocks (all but the block and its guards: an echo in its own
/// training data would be cancelled), and w = R^-1 a / (a^H R^-1 a). Sub-band outputs are
/// summed, which restores range resolution; the output is scaled by the number of elements
/// so that a target reads the same as in the conventional sum.
/// On the CUDA backend the sub-band transforms, covariances, Cholesky factors, solves and
/// the application of the weights run on the device (beamform_batched.hpp); `batched` runs
/// that formulation on the host (for tests). A covariance that is not positive definite
/// (possible without loading) sends the whole call to the host code, which then uses LU.
BeamMap mvdr_beamform(const PingRecord& record, const std::vector<double>& bearings, const MvdrOptions& options = {},
                      Backend backend = Backend::Host, int device = 0, bool batched = false);

/// Seconds in each step of the batched beamformers since the last reset (beamform_batched.hpp).
struct BeamformProfile;
BeamformProfile beamform_profile();
void beamform_profile_reset();

struct MapGeometry;
struct PlainCudaGraphCache;
struct SweepBankDeviceMaps;

std::shared_ptr<PlainCudaGraphCache> plain_cuda_graph_cache_create();

/// Device-resident backprojection power map for plain LiveChain on Backend::Cuda (sonar-1m4, sonar-cqy6): computes each
/// row's backprojected power directly on `device` (accumulating stacked rows in power on the device, optionally through
/// per-row `BpProfileTable` sound-speed profile tables), writes `[n_bearings * n_cells]` cell powers (`cell_peak`: max,
/// else mean) to `host_cells`, and when `keep_device_maps` is true returns device-resident `fine` and `cell_mean`
/// (after `skip_cells` blanked cells) for `multiscale_cells_cuda_resident`.
std::shared_ptr<SweepBankDeviceMaps> backprojection_power_cuda_resident(
    const std::vector<recon::BpInputs>& row_inputs, const std::vector<MapGeometry>& geometries,
    const std::vector<double>& fine_ranges, std::int64_t n_cells, std::int64_t cell_samples,
    std::int64_t skip_cells, bool cell_peak, bool keep_device_maps, int device, std::vector<float>& host_cells,
    const std::vector<const recon::BpProfileTable*>* row_profiles = nullptr,
    const std::vector<std::uint64_t>* row_table_ids = nullptr,
    PlainCudaGraphCache* cache = nullptr);

std::shared_ptr<SweepBankDeviceMaps> backprojection_power_cuda_graph(
    PlainCudaGraphCache& cache, const std::vector<recon::BpInputs>& row_inputs,
    const std::vector<MapGeometry>& geometries, const std::vector<double>& fine_ranges,
    std::int64_t n_cells, std::int64_t cell_samples, std::int64_t skip_cells, bool cell_peak,
    bool keep_device_maps, int device, std::vector<float>& host_cells, std::uint64_t& graph_launches_out,
    const std::vector<const recon::BpProfileTable*>* row_profiles = nullptr,
    const std::vector<std::uint64_t>* row_table_ids = nullptr);

/// Copies only the bearing rows of `dm.fine` that hold at least one non-zero cell in `flag` (`[dm.n_b * dm.n_cells]`)
/// into `host_fine` (`[dm.n_b * dm.fine_stride]`), so `multiscale_group` reads exact fine samples on detected beams
/// without downloading unflagged beams (0 bytes transferred on target-free pings; sonar-1m4).
void download_flagged_fine_rows(const SweepBankDeviceMaps& dm, const unsigned char* flag, std::vector<float>& host_fine);
void download_device_maps_fine(const SweepBankDeviceMaps& dm, std::vector<float>& host_kept_fine);

}  // namespace sonar::live
