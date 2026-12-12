// The long-range array chain, one ping at a time, in C++: the counterpart of
// python/gpusonar/live.py and what the standalone executable apps/sonar_live runs.
//
//   condition -> range x bearing map (backprojection kernel, far-field or MVDR beamformer) -> CFAR -> cluster
//     -> [SBL bearings at each detected range gate] -> track in a world-fixed frame
//     -> classify -> report (JSON)
//
// With `elevation` and an array of stacked rows (elevation.hpp): each row is mapped on its own and
// the rows' power added, every detection gets an elevation and a depth, its bearing is corrected
// for the elevation, and tracks carry depth. One row, or the option off: the chain as it was.
//
// and, for listening without transmitting, PassiveChain: frames -> SBL -> a bearing-time
// record for a downstream tracker.
#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "sonar/core/dlpack_abi.hpp"
#include "sonar/core/platform.hpp"
#include "sonar/core/record.hpp"
#include "sonar/live/beamform.hpp"
#include "sonar/live/coverage.hpp"
#include "sonar/live/range_map.hpp"
#include "sonar/live/decimate.hpp"
#include "sonar/live/derive.hpp"
#include "sonar/live/detections.hpp"
#include "sonar/live/detector.hpp"
#include "sonar/live/multipath_depth.hpp"
#include "sonar/live/doa.hpp"
#include "sonar/live/doppler.hpp"
#include "sonar/live/elevation.hpp"
#include "sonar/live/environment_section.hpp"
#include "sonar/live/imaging_profile.hpp"
#include "sonar/live/sync.hpp"
#include "sonar/live/tonal.hpp"

namespace sonar::live {

/// The projector's own sound reaches the hydrophones far above their full scale: for the length of
/// the pulse, and for as long after as the inputs take to recover, the samples mean nothing.
struct BlankingOptions {
  bool enabled = false;
  double recovery_s = 0.0;   ///< the inputs' recovery after the pulse ends (hardware; unconfirmed until measured)
  double taper_s = 0.0;      ///< raised-cosine return to full gain after the blanked stretch
  bool zero = true;          ///< zero the samples before conditioning (mode zero); false (ignore): leave them, only do not detect there
  /// Samples are blanked from the transmit to this long after it; echoes from nearer than min_range are not reported.
  double until(const PingRecord& record) const { return record.transmit.waveform.duration + recovery_s; }
};

/// Opt-in sub-band split grating-lobe veto (sonar-68e):
/// Array spatial aliasing places a grating lobe at sin(theta_g(f)) = sin(theta_0) -/+ c / (f d), which shifts with
/// frequency f, whereas a true target mainlobe at theta_0 is non-dispersive across frequency (Urick 1983 Ch. 3,
/// confirmed; Van Trees 2002 Optimum Array Processing Ch. 2, confirmed; sub-band consistency test ours).
struct GratingVetoOptions {
  bool enabled = false;             ///< off by default (bit-identical when false)
  double min_ratio_db = -8.0;       ///< minimum 10 log10(P_lo / P_hi) dB to retain a candidate detection
  double min_bandwidth_hz = 500.0;  ///< minimum sweep bandwidth |f_stop - f_start| (Hz) required to run the test
  std::int64_t gate_samples = 64;   ///< minimum range-gate FFT length (samples, rounded up to power of 2)
};

/// The sweep range-Doppler coupling correction (sonar-fyj, sonar-o6tv; gpusonar.live `range_doppler`). Full (default on
/// LFM and HFM sweeps when neither Doppler bank nor tone path is active): each detection's range gets
/// sweep_range_doppler_factor x the ownship's closing speed along its line of sight, and each track's reported position
/// is moved by the factor x its own closing speed (shift_for_target_doppler, detections.hpp). Ownship: the detection
/// part alone. Off: not corrected (explicit opt-out, and automatic default on CW, Gaussian, Arbitrary, sweep_bank, tone).
enum class RangeDoppler { Off, Ownship, Full };
RangeDoppler parse_range_doppler(const std::string& name);   ///< off | ownship | full
const char* range_doppler_name(RangeDoppler r);

/// s: f0 T / (f_stop - f_start) for a linear FM pulse, 0 for any other (CW, Gaussian, HFM, arbitrary) or no sweep. An echo
/// closing at v (m/s) reads f0 v T / B nearer with an up-chirp, farther with a down-chirp: range + factor x v undoes it.
/// Ours, from the LFM matched filter (gpusonar.detect.lfm_range_doppler_factor, its derivation and test).
double lfm_range_doppler_factor(const Waveform& waveform);

/// s: f0 T / (f_stop - f_start) for LFM, f_stop T / (f_stop - f_start) for HFM, 0 for CW, Gaussian, Arbitrary or no sweep.
double sweep_range_doppler_factor(const Waveform& waveform);

/// The program around the chain (apps/sonar_live, the Holoscan source): the board stream and the report datagrams.
struct StreamOptions {
  /// Bytes of one sample in a block: a signed little-endian integer, full scale 2^(8 bytes - 1) counts.
  /// The block header does not carry it, so sender and receiver are configured alike (2, 3 or 4).
  int sample_bytes = 3;
  std::int64_t buffer_bytes = 0;      ///< receive buffer asked of the system; 0: the larger of 8 MB and half a second of the stream
  double queue_mb = 1024.0;           ///< blocks waiting for the chain may hold this much; beyond it arriving blocks are dropped and counted (0: no bound)
  double idle_seconds = 30.0;         ///< the program ends when no block has arrived for this long (0: never)
  std::string bind = "0.0.0.0";       ///< the address the block and navigation sockets listen on
  std::int64_t report_max_bytes = 65000;  ///< a report line longer than this goes out as several datagrams (Report::datagrams)
  /// One stream per capture board, merged before the assembler (board_merge.hpp; sonar-6f9). Off: one whole-array stream.
  bool boards = false;
  std::string board_channels;         ///< "id:first:count,..."; empty: the template's metadata.channel_board
  int board_reference = -1;           ///< the board whose counter the merged stream has; -1: the first in the map
  bool board_zero = false;            ///< a board's missing part: false drops the span, true fills it with zeros
  double board_wait_s = 0.05;         ///< how long a board may lag the others (board_merge.hpp kBoardWaitSeconds)
  bool board_align_by_tx_mark = false;  ///< align boards on each board's first shared transmit mark (sonar-9a2)
  /// The board clock's rate error (sonar-ubg; board_merge.hpp): ppm of the whole-array stream; with boards, each board's
  /// as "id:ppm,..." (the merged stream is stamped at the reference board's). 0 / empty: as before.
  double clock_ppm = 0.0;
  std::string board_ppm;
  bool clock_scale_range = false;     ///< scale sample_rate by (1 + 1e-6 ppm) and start_time by 1 / (1 + 1e-6 ppm) (sonar-9a2)
  double min_lead_s = 0.0;            ///< warn & count pings transmitted within min_lead_s of the first received sample (sonar-6rs)
  /// The rate estimated from the blocks' arrival times (board_merge.hpp ClockEstimator), reported at the end; with
  /// clock_discipline the stamps use it once it spans clock_min_span_s with a sigma at most clock_max_sigma_ppm.
  bool clock_estimate = false, clock_discipline = false;
  double clock_bin_s = 1.0, clock_window_s = 600.0, clock_min_span_s = 300.0, clock_max_sigma_ppm = 0.5;
};

/// The map imaged through a depth-only sound-speed profile (D-353, sonar-87rm; imaging_profile.hpp): the backprojection
/// kernel takes each leg's travel time through the profile (recon::BpProfileTable) instead of range over the record's one
/// speed. `mode` "auto" (the code default): on where the configuration gives this option's own profile (`ssp_depth`/
/// `ssp_speed`; the elevation's `ssp` alone does not switch it on), with the backprojection beamformer and the Doppler
/// sweep bank off; else off, the chain bit for bit as before. "scene" (the shipped deployment files' mode): uses
/// `ssp_depth`/`ssp_speed` if given, else `elevation.ssp` when `elevation` is on, else per-ping
/// `record.environment.profile_depth`/`profile_speed` (>= 2 samples, cached across pings), and cleanly runs one-speed
/// backprojection when no profile is present or when `beamformer != "backprojection"` / `doppler.mode == SweepBank`.
/// "on": as auto, the elevation's `ssp` taken when this option gives none, and a configuration it cannot act in is
/// refused. "off": the record's one speed even with a profile (the chain before D-353). `anchor_local` (default on) and
/// `anchor_decay_m` (default 0: a uniform shift): the profile anchored to the record's speed at the array
/// (imaging_profile.hpp). With the elevation stage on, the map's range and bearing are reported: the elevation does not
/// replace them (its bearing correction would turn an already horizontal bearing a second time). live.py the same.
struct ImagingProfileOptions {
  std::string mode = "auto";
  std::vector<double> ssp_depth, ssp_speed;   ///< m (below the surface, elevation.surface_z), m/s; empty: elevation's / record's
  double water_depth = kNaN;                  ///< m: the bed for the tables (paths that touch it are not taken); NaN: none
  bool anchor_local = true;                   ///< the profile anchored to the record's speed at the array
  double anchor_decay_m = 0.0;                ///< m: the anchor's vertical Gaussian scale; 0: a uniform shift
  /// scene mode: image through a record-borne profile (environment.profile_depth/speed). On by default (sonar-gb8x:
  /// out-of-water rolled-cone pixels padded with one-speed fallback in imaging_profile.cpp); set false to opt out.
  bool record_profile = true;
};

struct ChainOptions {
  double bearing_first_deg = -40.0, bearing_last_deg = 40.0, bearing_step_deg = 0.5;  ///< from broadside
  bool hann = true;            ///< Hann aperture weighting for the map
  /// "backprojection": the kernel, exact in the near field too. "farfield": plane-wave delay
  /// and sum in the frequency domain. "mvdr": adaptive (beamform.hpp). All three run on the
  /// backend chosen below, host or CUDA (chain.cpp passes `backend` and `device` to
  /// farfield_beamform and mvdr_beamform); an MVDR covariance that is not positive definite
  /// sends that call back to the host.
  std::string beamformer = "backprojection";
  MvdrOptions mvdr;
  bool starboard = true;       ///< which side of a line array the bearings are on
  /// `look: boresight` (opt-in, sonar-tpex): the side is the one the record's elements face (look_starboard), on every
  /// ping; `starboard` is then not read. An array across the bow (a forward-looking sonar) looks ahead with it.
  bool look_boresight = false;
  // Sizes that follow from the sonar are left to be derived from the first record (derive.hpp); a number here wins.
  double range_cell_m = kDerive;   ///< power is averaged into cells this long before detection
  double cfar_pfa = 1e-5, cfar_guard_m = kDerive, cfar_train_m = kDerive;
  /// What a range cell holds of the finer map it is made from (samples no more than 0.75 of a range
  /// resolution apart). false ("mean", as always): their mean power; an echo one resolution long in a
  /// cell of k samples then reads about 10 log10(k x 0.75) dB below its peak. true ("peak"): the largest
  /// of them; the background is then the mean of such maxima, about the k-th harmonic number above the
  /// mean noise power. docs/DEPLOYMENT.md, "What snr_db is".
  bool cell_peak = false;
  /// "multiscale", the default (detector.hpp): each cell is tested on its strongest sample and on its mean (and on
  /// the means of several cells when asked), each against the threshold of its own statistic at
  /// `detector.false_alarms_per_ping`; `cfar_pfa` is then not used. false with cell_peak false: "mean", the detector
  /// until then, line for line. cell_peak with this set is refused.
  bool cell_multiscale = true;
  /// The multiscale detector's settings, except its range estimate and range edge correction (`range_estimate` and
  /// `range_edge` below): the chain refuses non-default values set on `detector` directly.
  DetectorOptions detector;
  /// cfar_noise_model (opt-in, sonar-cl0q): false ("replica", default) plans the cell statistics on the replica's
  /// correlation, as always; true ("map") measures each ping's cell-mean looks on its own map (map_cell_looks, rounded
  /// to 0.01) and plans with them (DetectorOptions::noise_looks), and counts every sample of the hull window as a draw
  /// (DetectorOptions::hull_sample_draws). `detector.noise_looks` and `hull_sample_draws` set directly are refused.
  bool cfar_noise_map = false;
  /// cfar_range_estimate, when given (the parser sets it; RangeEstimate in detector.hpp). Unset: the leading edge
  /// (`first`) with cell_multiscale, else the centroid (chain_range_estimate). Given: `first` is refused without
  /// cell_multiscale; `centroid` is always accepted. Ours (D-158, the owner's choice after sonar-1p2). The elevation
  /// search, SBL's gates, multipath_depth, blanking and the burst filter go by the centroid whichever is reported
  /// (Detection::centroid_range). With `first`, a detection the elevation places (correct_bearing, not ambiguous)
  /// reports and is timed at the elevation's own range, the one it is placed at.
  std::optional<RangeEstimate> range_estimate;
  /// cfar_range_edge_correction, when given (`off` | `pulse`). Unset: `pulse` with the leading edge
  /// (`chain_range_estimate == First`), no Doppler sweep bank (`doppler.mode == Off`) and a modulated ping
  /// (`transmit.waveform.type != Cw`), else `off` (`chain_range_edge`). Given: `pulse` is refused without `first` or
  /// with `sweep_bank`; `off` is always accepted.
  std::optional<RangeEdge> range_edge;
  /// range_doppler, when given (`off` | `ownship` | `full`). Unset: `full` on LFM/HFM sweeps when neither
  /// `doppler.mode == SweepBank` nor `doppler.tone.enabled` is active, else `off` (`chain_range_doppler`).
  /// Explicit `off` disables the correction; explicit `ownship`/`full` on `Arbitrary` or `doppler.tone` is refused.
  std::optional<RangeDoppler> range_doppler;
  /// The sweep's Doppler bank (doppler.hpp; D4), off by default. With it on, range_doppler corrects nothing more unless
  /// explicitly requested (the bank's replica matched each detection's range rate already).
  DopplerOptions doppler;
  double min_snr_db = 9.0;
  /// "map": bearings are the centroids of the detection clusters on the beamformed map.
  /// "sbl": the map finds the ranges; SBL then resolves the bearings at each range gate.
  std::string doa = "map";
  std::int64_t gate_fft = 0;   ///< samples per SBL range gate; 0 = from the array length and bandwidth
  double sbl_grid_step_deg = 0.25;
  std::int64_t sbl_max_gates = 24;           // range gates SBL is run on per ping, strongest detections first
  double sbl_min_contrast_db = 8.0;          // peak over median of a gate's conventional spectrum below which SBL is skipped
  // Bearings on a gate move by a few hundredths of a degree after 15 iterations (RESULTS.md),
  // so the active chain stops at 20: iterations, tolerance, sources, dynamic range, SNR, frequencies.
  DoaOptions sbl{20, 1e-2, 6, 20.0, 6.0, 24};
  TrackerOptions tracker{0.05, kDerive, kDerive, 4.0, 3, 2, 8.0};      // range and bearing sigma: derived
  /// s, > 0: the tracker's clock on a ping whose transmit time does not increase over the ping before (a source without
  /// timestamps) advances by this instead (sonar-4bs; gpusonar.live `tracker.ping_interval_s`). 0: off, the default:
  /// such a ping is counted (Report::pings_without_time) and the clock stays where the transmit time puts it.
  double tracker_ping_interval_s = 0.0;
  /// D5 (opt-in, with tracker.range_rate not Off): which detections' range rates the tracker takes: true, the tone path's
  /// only (doppler_path 1 or 2; "tone", the default); false, every finite rate, the sweep bank's too ("any", D-232: those
  /// scatter on extended targets). And the own ship's velocity error along the line of sight, m/s one sigma (an assumed
  /// navigation accuracy, unconfirmed), in quadrature with the rate's step. live.py range_rate_sigma the same.
  bool tracker_range_rate_tone_only = true;
  double tracker_range_rate_nav_sigma = 0.05;
  // fit limit, multipath bearing, the fit limit's growth with range: derived
  ClassifyOptions classify{1.0, 1.0, 5.0, 0.7, 4, kDerive, false, 40.0, 2.0, true, 800.0, kDerive, 2.5, 0.0, 0.0, -1.0, -1.0,
                           std::numeric_limits<double>::quiet_NaN(), 0.0, kDerive};
  bool sync = false;           ///< several capture boards: synchronise on the shared reference first
  Reference reference;
  ElevationOptions elevation;  ///< stacked rows: elevation and depth (off by default)
  std::vector<std::int64_t> dead_channels;  ///< channel rows (after synchronisation) left out of every stage
  double sound_speed = 0.0;    ///< m/s at the vehicle; > 0 replaces the record's (navigation's) value
  BlankingOptions blanking;    ///< off: nothing is blanked, as before
  /// Decimate first (decimate.hpp): a raw record is band-selected, decimated to complex baseband and
  /// (with `sync`) its boards synchronised from the reference bursts, before anything else.
  DecimateOptions decimate;
  // For the program around the chain (apps/sonar_live), not the chain itself:
  bool decimate_streaming = false;  ///< the receiver decimates as blocks arrive and the recording holds the decimated ping
  NavOptions nav;                   ///< the navigation receiver's settings
  StreamOptions stream;             ///< the board stream, its socket and queue, and the report datagrams
  MultipathOptions multipath_depth;  ///< depth from multipath timing (multipath_depth.hpp); off by default
  CoverageOptions coverage;          ///< the coverage picture in the report line (coverage.hpp); off by default
  Backend backend = Backend::Host;
  int device = 0;
  bool cuda_graph = false;           ///< opt-in steady-state CUDA Graph capture/replay on Backend::Cuda
  GratingVetoOptions grating_veto;   ///< opt-in sub-band split grating-lobe veto (sonar-68e); off by default
  ImagingProfileOptions imaging_profile;  ///< D-353: auto (on where a profile is given), on, off
  /// sonar-iiql: echo time to horizontal range through the record's profile (range_map.hpp): auto (default; a record
  /// without a profile, or with one of one speed, maps flat, bit for bit) or flat.
  RangeMappingOptions range_mapping;
  /// D-420 (pkg/w11-liverange): the range-dependent environment (environment_section.hpp): mode auto (default; a record
  /// without environment/section and no configured section or grid is today's chain, bit for bit) or off.
  EnvironmentOptions environment;
};

/// The profile the map is imaged through with these options (depth, speed), or empty vectors for the record's one speed
/// (ImagingProfileOptions). Refuses `on` where it cannot act. live.py imaging_profile_choice is the same rule.
std::pair<std::vector<double>, std::vector<double>> chain_imaging_profile(const ChainOptions& c);

/// The range estimate a chain with these options uses: `range_estimate` when given, else `first` for
/// cell_multiscale and `centroid` for mean and peak (D-158). live.py chain_range_estimate is the same rule.
RangeEstimate chain_range_estimate(const ChainOptions& c);
/// The range edge correction a chain with these options uses: `range_edge` when given, else `pulse` when
/// `chain_range_estimate == First` and `doppler.mode == Off`, and `off` otherwise. live.py chain_range_edge is the same.
RangeEdge chain_range_edge(const ChainOptions& c);
/// The sweep range-Doppler correction a chain with these options uses: `range_doppler` when given, else `full` when
/// neither `doppler.mode == SweepBank` nor `doppler.tone.enabled` is active, and `off` otherwise. live.py chain_range_doppler is the same.
RangeDoppler chain_range_doppler(const ChainOptions& c);

struct ReportDetection {
  double range_m, bearing_deg, snr_db;
  double extent_m = -1.0;                            ///< >= 0: the cluster's extent in range (multiscale detector)
  double first_range_m = 0.0;                        ///< where that extent begins: the detection covers [first_range_m - cell / 2, + extent_m]
  std::vector<Arrival> arrivals{};                   ///< its arrivals along range (detections.hpp); reported when there are two or more
  // With stacked rows (Report::rows > 0):
  bool elevation_valid = false;                      ///< an elevation was found with enough quality
  double elevation_deg = 0.0, elevation_sigma_deg = 0.0, elevation_quality = 0.0;  ///< level-referenced, up positive
  bool elevation_ambiguous = false;
  std::vector<double> elevation_alternatives_deg{};  ///< the other candidate lobes, when ambiguous
  double depth_refraction_sigma_m = 0.0;             ///< the part of depth_sigma_m that is the unknown gradient
  bool bearing_corrected = false;
  bool bearing_uncorrected = false;                  ///< correction asked for, elevation ambiguous: the row's bearing and the slant range kept
  double cone_bearing_deg = 0.0;                     ///< what the line array alone reported
  bool has_depth = false;
  double depth_m = 0.0, depth_sigma_m = 0.0, image_depth_m = 0.0;
  std::string path{};
  std::string profile_source{};                      ///< the rung of the sound-speed ladder this depth came by (ladder on)
  std::string extra{};                               ///< further JSON members from opt-in stages (multipath_depth.hpp), verbatim
  bool has_range_rate = false;                       ///< the Doppler bank's range rate is reported (doppler.report)
  double range_rate_m_s = 0.0, range_rate_step_m_s = 0.0;
  int doppler_path = -1;                             ///< >= 0 with the tone path and report on (D3): 0 sweep, 1 tone, 2 both
};
struct ReportTrack {
  std::int64_t id, parent;
  std::string kind;
  double x, y, vx, vy, speed, range_m, mean_snr_db, seen;  ///< world x north, y east
  bool depth_reported = false, has_depth = false;    ///< stacked rows with depth on; the track has taken a depth
  double depth_m = 0.0, depth_sigma_m = 0.0;
  std::string path{};
  std::string profile_source{};
  std::string extra{};                               ///< further JSON members from opt-in stages, verbatim
};
struct Report {
  std::int64_t ping = 0, sequence = 0, time_ns = 0;
  Vec3d ownship;
  /// Pings so far (this one included) that found no navigation fix and were processed where the record says it is.
  /// The chain itself takes no navigation: whoever applies it sets this (apps/sonar_live; gpusonar.live.LiveChain), 0 else.
  std::int64_t pings_without_nav = 0;
  /// Pings so far (this one included) whose navigation fix carried no velocity over ground (Navigation::velocity_given):
  /// processed with the array at rest over the round trip. Set like pings_without_nav; on the line only when above 0.
  std::int64_t pings_without_velocity = 0;
  /// Pings so far (this one included) whose transmit time did not increase over the ping before's (a source without
  /// timestamps): the tracker had no time between them, or tracker_ping_interval_s gave it (sonar-4bs). Counted by the
  /// chain itself; on the line only when above 0, after pings_without_velocity.
  std::int64_t pings_without_time = 0;
  std::int64_t imaging_fallback_pixels = -1;  ///< D-353: map points held straight this ping; -1: the profile is off (not said)
  std::vector<ReportDetection> detections;
  std::vector<ReportTrack> tracks;
  double blanking_min_range_m = -1.0;   ///< >= 0: blanking is on; nothing nearer than this is reported
  bool blanking_zero = true;
  std::vector<std::int64_t> sync_flagged;  ///< boards timed from one burst (their number) or not at all (-number - 1)
  bool synced = false, sync_ok = false;
  double sync_worst_residual_us = 0.0;
  std::vector<double> sync_offsets_us, sync_drift_ppm;
  double processing_seconds = 0.0;
  bool sbl_fallback = false;  ///< SBL was asked for on more channels than its kernels take and ran on the host reference instead
  std::int64_t rows = 0;     ///< > 0: the array's rows, and elevation fields are in the report
  std::string profile_rung{};  ///< the sound-speed ladder's rung this ping (ladder on), with what a built profile holds
  std::int64_t profile_bins = 0;
  double profile_lo = 0.0, profile_hi = 0.0;
  std::string profile_check{};             ///< the own-ship sound-speed check (supplied.svs_check): consistent, widened, fallback, unmeasured
  double profile_misfit = kNaN, profile_misfit_sigma = kNaN;   ///< m/s: measured minus profile at own depth, and its sigma
  double profile_cast_distance = kNaN;     ///< m: the vehicle from a measured cast (supplied.source measured)
  bool report_cuda_graph = false;          ///< true when cuda_graph is enabled on the chain
  std::uint64_t cuda_graph_launches = 0;   ///< cumulative CUDA Graph launches so far (emitted only when report_cuda_graph)
  bool report_grating_veto = false;        ///< true when grating_veto.enabled is true on the chain (emitted only then)
  std::int64_t grating_vetoed = 0;         ///< detections vetoed by sub-band grating-lobe consistency on this ping
  std::string extra{};       ///< further JSON members of the report line from opt-in stages, verbatim
  std::string json() const;  ///< one line, the same fields as the Python chain's report
  /// The line as UDP datagrams of at most `max_bytes`: the line itself when it fits. Otherwise several
  /// lines, each a complete report of this ping holding a share of the detections and tracks and a
  /// field "part": [k, n] (k from 1): a reader that knows nothing of parts parses each as a report with
  /// fewer detections; one that does joins the lists of the n parts with the same "ping".
  std::vector<std::string> datagrams(std::size_t max_bytes) const;

 private:
  std::string json_part(std::size_t det_first, std::size_t det_last, std::size_t track_first, std::size_t track_last,
                        std::size_t part, std::size_t parts) const;
};

/// Text of several lines as datagrams of at most `max_bytes`, whole lines in each (a single line longer
/// than that is put alone in one, which UdpSocket::send_to then refuses and reports).
std::vector<std::string> line_datagrams(const std::string& lines, std::size_t max_bytes);

/// Complex baseband and pulse compression, in place, once (the record remembers).
void prepare(PingRecord& record, Backend backend = Backend::Host, int device = 0);

/// Range x bearing power [n_bearing][n_range] by the backprojection kernel, row major.
std::vector<float> range_bearing_power(const PingRecord& record, const std::vector<double>& ranges,
                                       const std::vector<double>& bearings, bool hann, Backend backend, int device = 0);
/// The same through a depth-only sound-speed profile (D-353): `imaging` gives the kernel's table for the map's points;
/// null is the call above. Any backend (the recon kernel's profile path: host, CUDA, Metal).
std::vector<float> range_bearing_power(const PingRecord& record, const std::vector<double>& ranges,
                                       const std::vector<double>& bearings, bool hann, Backend backend, int device,
                                       ImagingProfile* imaging);

/// The compressed, beamformed COMPLEX samples of one line of hydrophones at `ranges` (m, any spacing; the map's own
/// is a quarter of a metre for 4-6 kHz) along one bearing (rad from broadside, the map's convention): what the map's
/// power is the squared magnitude of. For a module that needs the arrival structure inside a detection (the delay and
/// phase between a direct and a surface echo): take the detection's `first_range` and `extent` (or its `arrivals`) and
/// its bearing, and ask for the samples over that window. `record` must be prepared (`prepare`; LiveChain::process
/// leaves it so); with stacked rows pass one row's record (`row_record`) per call: the chain adds the rows in POWER,
/// and their complex sum is not the map. The phase is that of the backprojection kernel (range from the line's centre).
std::vector<std::complex<float>> beam_samples(const PingRecord& record, const std::vector<double>& ranges, double bearing, bool hann,
                                              Backend backend = Backend::Host, int device = 0);

/// The geometry range_bearing_power maps with (aperture weights, the array's origin, each bearing's direction).
MapGeometry map_geometry(const PingRecord& record, const std::vector<double>& bearings, bool hann);

/// D8 (docs/tasks/DOPPLER.md): the sweep bank's combined map for the baseband record `base` (before compression) by the
/// batched formulation (doppler.hpp sweep_bank_maps), on the grid, blanked cells and detector window the chain's loop uses
/// (`blank_range` m, NaN: none). What LiveChain::process does with `doppler.batched` on (or auto on the cuda backend),
/// and what the Python engine calls (gpusonar.doppler.batched_maps).
struct SweepBankStage {
  SweepBankMaps maps;
  std::vector<double> fine_ranges, ranges;
  std::int64_t n_cells = 0, cell_samples = 1, skip = 0;
};
SweepBankStage sweep_bank_stage(const PingRecord& base, const DopplerPlan& plan, const std::vector<double>& bearings, bool hann, double range_cell_m,
                                double blank_range, double cfar_guard_m, double cfar_train_m, double cfar_pfa, Backend backend, int device,
                                std::int64_t batch, const std::vector<std::vector<std::int64_t>>& rows = {}, bool keep_device_maps = false);

struct PlainCudaGraphCache;

class LiveChain {
 public:
  explicit LiveChain(const ChainOptions& options = {});
  /// Process one ping (conditioned in place). The record's pose is taken as the vehicle's.
  Report process(PingRecord& record);
  /// The options; after the first ping with every derived setting filled in.
  const ChainOptions& options() const { return opt_; }
  /// What the first ping's record resolved (derive.hpp); an empty JSON object before it.
  std::string resolved_json() const { return resolved_ ? defaults_.json() : "{}"; }
  /// The multiscale detector's plan for the last map (detector.hpp): lengths, looks, thresholds; "{}" when it is not in use.
  std::string detector_json() const { return planned_ ? plan_.json() : "{}"; }
  const DetectorPlan& detector_plan() const { return plan_; }
  /// The Doppler bank of the last ping (doppler.hpp): its hypotheses and their use; mode off when not on.
  const DopplerPlan& doppler_plan() const { return doppler_; }
  /// The tone path of the last ping (doppler.hpp tone_stage, D3): its plan and detections; plan.on false when not run.
  const ToneStage& tone_stage_result() const { return tone_; }
  /// The hypothesis (index into doppler_plan().rates) that holds each sample of the last fine map [n_bearing][n]; empty
  /// unless the bank had more than one hypothesis.
  const std::vector<std::int32_t>& last_hypotheses() const { return which_; }
  bool resolved() const { return resolved_; }
  SoundSpeedLadder& ladder() { return ladder_; }
  Coverage& coverage() { return coverage_; }
  // The last ping's map, for display and taps.
  std::vector<float> last_power;
  std::vector<double> last_ranges, bearings;
  /// Cumulative CUDA Graph launches executed by this chain instance (0 when cuda_graph is false).
  /// CUDA Runtime Stream Capture / `cudaGraphExec_t` replay (`confirmed`; the steady-state replay is
  /// our design, `ours`; a related idea in NVIDIA/cuRF v0.1.0, README level only: docs/OPEN_SOURCE.md 3.15).
  std::uint64_t cuda_graph_launches() const { return cuda_graph_launches_; }
  /// D-353 / D-362: whether the map is imaged through a profile (static or last ping's record cast), and how many profile
  /// tables the chain has built (0: off).
  bool imaging_profile() const { return imaging_ != nullptr; }
  std::int64_t imaging_table_builds() const {
    if (imaging_static_) return imaging_ ? imaging_->builds() : 0;
    std::int64_t total = evicted_imaging_builds_;
    for (const auto& kv : dynamic_imaging_cache_) total += kv.second->builds();
    return total;
  }
  /// sonar-iiql: time-to-range tables built so far (0: no ping carried a profile of more than one speed, or mode flat).
  std::int64_t range_map_builds() const { return range_map_.builds(); }
  /// Zero-copy borrowed DLPack v1.0 (`confirmed`) view of the latest ping's fine power map
  /// [n_bearings, n_fine_samples] (kDLCUDA on GPU device memory when CUDA resident maps hold it,
  /// kDLCPU on host otherwise; our design, `ours`; a related idea in NVIDIA/cuRF v0.1.0, README level
  /// only: docs/OPEN_SOURCE.md 3.15).
  DeviceTensorView fine_power_dlpack() const;
  /// Opt-in taps of what exists only inside the chain (docs/tasks/VISUALIZATION.md section 15), off by default; read
  /// only: the report is bit-identical with them on or off. python/gpusonar/live.py LiveChain `taps.chain` the same.
  void set_taps(bool tracker, bool classifier, bool detector = false) {
    tap_tracker_ = tracker;
    tap_classifier_ = classifier;
    tap_detector_ = detector;
  }
  /// The multiscale detector's background of each cell of the last map [n_bearing][n_cells] (row major, the shape and
  /// ranges of last_power / last_ranges); nullptr when the tap is off or the multiscale detector did not run then.
  const std::vector<float>* detector_tap() const { return tap_detector_ && detector_tapped_ ? &background_ : nullptr; }
  /// The tracker's tap of the last ping (Tracker::last_tap); nullptr when it is off or the tracker did not run then.
  const TrackerTap* tracker_tap() const { return tap_tracker_ && tracker_tapped_ ? &tracker_.last_tap() : nullptr; }
  /// The classifier's evidence of the last ping, one per reported track in the report's order; empty when off.
  const std::vector<ClassEvidence>& class_evidence() const { return evidence_; }
  bool classifier_tap_on() const { return tap_classifier_; }

 private:
  struct DynamicImagingKey {
    std::vector<double> depth;
    std::vector<double> speed;
    double water_depth = kNaN;
    std::uint64_t section_hash = 0;
    bool same(const std::vector<double>& d, const std::vector<double>& s, double wd) const {
      const bool wd_eq = (std::isnan(water_depth) && std::isnan(wd)) || water_depth == wd;
      return wd_eq && depth == d && speed == s;
    }
  };
  static constexpr std::size_t kDynamicImagingCacheSize = 8;
  std::shared_ptr<ImagingProfile> resolve_dynamic_imaging(const std::vector<double>& depth,
                                                          const std::vector<double>& speed, double water_depth);

  ChainOptions opt_;
  ChainDefaults defaults_;
  bool resolved_ = false;
  Tracker tracker_;
  SoundSpeedLadder ladder_;
  MultipathDepth multipath_;
  Coverage coverage_;
  std::int64_t pings_ = 0;
  std::int64_t cell_samples_ = 1;   ///< fine samples per range cell in the last map
  std::vector<float> fine_;         ///< the map before it is averaged into cells (multiscale detector), rows added
  std::vector<double> fine_ranges_;
  std::vector<float> background_;   ///< the detector's background of each cell (multiscale detector)
  DetectorPlan plan_;
  bool planned_ = false;
  std::int64_t plan_cells_ = 0, plan_train_ = 0, plan_rows_ = 0;
  double plan_offset_db_ = 0.0;     ///< the threshold offset the plan was made with (the Doppler bank's)
  double plan_noise_looks_ = kDerive;   ///< the measured looks the plan was made with (cfar_noise_map; NaN otherwise)
  /// cfar_noise_map: the plans made for each measured looks value (rounded; -1 for NaN) while nothing else moved, so that
  /// a value seen before is not planned again (live.py _looks_plans the same). Cleared when anything else moves.
  std::map<double, DetectorPlan> looks_plans_;
  double plan_divisor_ = 1.0;       ///< the budget divisor the plan was made with (the Doppler bank's, combine cfar)
  /// The pulse the plan was made for (type, f_start, f_stop, duration, window_alpha, replica_hash): a stream of two kinds
  /// of ping (the short-range mode, or two distinct sampled replicas of equal band/duration) is planned for each ping's own pulse.
  std::array<double, 6> plan_pulse_{};
  bool have_window_shape_ = false, mixed_window_ = false;
  double first_win_lo_ = 0.0, first_win_hi_ = 0.0;
  DopplerPlan doppler_;
  ToneStage tone_;
  std::vector<std::int32_t> which_;
  bool have_origin_ = false;
  Vec3d origin_;
  std::int64_t t0_ns_ = 0;
  std::int64_t last_ns_ = 0;            ///< the transmit time of the ping before
  std::int64_t clock_offset_ns_ = 0;    ///< what tracker_ping_interval_s has added to the tracker's clock (sonar-4bs)
  std::int64_t pings_without_time_ = 0; ///< Report::pings_without_time
  bool tap_tracker_ = false, tap_classifier_ = false, tracker_tapped_ = false, tap_detector_ = false, detector_tapped_ = false;
  std::vector<ClassEvidence> evidence_;
  std::uint64_t cuda_graph_launches_ = 0;
  std::shared_ptr<ImagingProfile> imaging_;   ///< D-353: the map's profile and its tables; null: the record's one speed
  bool imaging_static_ = false;               ///< true when `imaging_` was resolved at construction
  std::list<std::pair<DynamicImagingKey, std::shared_ptr<ImagingProfile>>> dynamic_imaging_cache_;
  std::int64_t evicted_imaging_builds_ = 0;
  RangeMapper range_map_;                     ///< sonar-iiql: the record's profile's time-to-range table (range_map.hpp)
  EnvironmentSectionState env_;               ///< D-420: this ping's range-dependent section, if any (environment_section.hpp)
  std::shared_ptr<PlainCudaGraphCache> plain_cuda_cache_;
  std::shared_ptr<SweepBankDeviceMaps> last_device_maps_;
  std::shared_ptr<std::vector<float>> last_fine_host_;
  std::int64_t last_fine_n_b_ = 0;
  std::int64_t last_fine_n_cols_ = 0;
  std::int64_t last_fine_stride_ = 0;
  std::int64_t last_fine_offset_ = 0;
};

struct PassiveOptions {
  double f_low = 0.0, f_high = 0.0;   ///< Hz, absolute; both 0 = the record's transmit band
  std::int64_t n_fft = 0, hop = 0, n_average = 8;   ///< n_fft 0: derived (1024, or two array transits); hop 0: half of n_fft
  double bearing_first_deg = -80.0, bearing_last_deg = 80.0, bearing_step_deg = 0.5;
  bool use_sbl = true;                ///< false: conventional beam power
  DoaOptions sbl;
  ElevationOptions elevation;         ///< stacked rows: an elevation with every bearing
  TonalOptions tonal;                 ///< Goertzel lines and DEMON (tonal.hpp); off unless tonal.enabled
  bool starboard = true;
  bool look_boresight = false;        ///< as ChainOptions::look_boresight
};

/// The side of the array its bearings are on, for one record: `starboard` as given, or with `from_boresight` (look:
/// boresight) the side the elements face. `span` is the array's axis in the world (first element to last; only its
/// horizontal part is read). Broadside on the starboard side is the axis turned 90 degrees clockwise seen from above,
/// (-span.y, span.x); the elements' boresights (body frame, each turned into the world by the receive pose, summed) are
/// on the starboard side when their horizontal part has a positive component along it. Throws std::invalid_argument
/// when that component is not finite or within 1e-6 of zero (relative): a boresight along the array or straight up or
/// down gives no side. python/gpusonar/live.py look_side is the same rule.
bool look_starboard(const PingRecord& record, const Vec3d& span, bool starboard, bool from_boresight);

struct PassiveFrame {
  double time = 0.0;                  ///< s into the record
  std::vector<DoaPeak> peaks;
  std::vector<float> spectrum;
  double noise = 0.0;
  std::vector<double> elevations;     ///< rad, level-referenced, up positive: one per peak (stacked rows), else empty
  std::vector<double> elevation_quality;
  bool sbl_fallback = false;          ///< more channels than the SBL kernels take: solved on the host reference
  std::int64_t rows_as_snapshots = 0; ///< > 0: stacked rows without the elevation option: bearings from this many rows as snapshots
};

/// The length of a passive frame in samples: n_fft + (n_average - 1) hop, with the derived sizes.
std::int64_t passive_span(const PassiveOptions& options, const PingRecord& record);

/// Bearing-time record of one stretch of data: a frame every (n_fft + (n_average - 1) hop) samples.
std::vector<PassiveFrame> passive_bearings(const PingRecord& record, const PassiveOptions& options,
                                           std::vector<double>* bearings = nullptr);

/// The frames as JSON lines: {"time_ns", "time_s", "bearings_deg": [...], "power_db": [...], "snr_db": [...]}
/// and, with stacked rows, "elevations_deg": [...], "elevation_quality": [...].
std::string passive_json(const std::vector<PassiveFrame>& frames, std::int64_t record_time_ns);

}  // namespace sonar::live
