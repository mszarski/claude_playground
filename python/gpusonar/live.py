"""The long-range array chain, one ping at a time: the part that runs on a vehicle.

    source (boards over UDP, a recording, or the simulator)
      -> record raw pings                      (always: the recording is the flight data)
      -> synchronise the capture boards        (when there are several: shared reference, sync.py)
      -> prepare (baseband, pulse compression)
      -> beamform (range x bearing)
      -> detect (cell-averaging CFAR, clustering)
      -> track in a world-fixed frame (ownship's motion removed)
      -> classify (mover / static / multipath / uncertain)
      [with `elevation` and an array of stacked rows: elevation and depth of each detection,
       bearing corrected for it, depth carried by the tracks (elevation.py)]
      -> report: one JSON object per ping, to a file and optionally a UDP port

The same object runs on simulated pings, on a replayed recording and on the live stream,
so what is tested ashore is what runs at sea. Every intermediate product can be tapped
(gpusonar/taps.py) for the first `taps.pings` pings.
"""

from __future__ import annotations

import copy
import json
import os
import socket
import time
import warnings

import numpy as np

from . import _gpusonar as core
from . import classify, detect, doppler, flank
from .taps import TapWriter

_DEFAULT_MULTISCALE = detect.multiscale

DEFAULTS = {
    "bearings_deg": [-40.0, 40.0, 0.5],        # first, last, step: from broadside
    "window": "hann",                          # aperture weighting
    "sync": None,                              # several boards: {sonar: flank_4x7} or {reference: {...}}, see sync.py
    "blanking": None,                          # {recovery_s, taper_s, mode: zero | ignore}: the projector's own sound overloads the
                                               # inputs for the pulse and their recovery after it: blank that, report no nearer
    "grating_veto": None,                      # opt-in sub-band split grating-lobe veto (sonar-68e; Urick 1983 Ch. 3, Van Trees
                                               # 2002 Ch. 2, confirmed; consistency test ours): True or {min_ratio_db, min_bandwidth_hz, gate_samples}
    "decimate": None,                          # {} or {output_rate: ..., ...}: band-select and decimate a raw ping to complex
                                               # baseband first, boards synchronised in the same stage (libs/live decimate.hpp)
    "beamformer": "backprojection",            # the kernel; or "farfield" / "mvdr" (flank.py, the C++ beamformers). All three run
                                               # on `backend` below, host or CUDA
    "backend": "auto",                         # "auto": CUDA when built and present, else host; "host"; "cuda"
    "cuda_graph": False,                       # opt-in steady-state CUDA Graph capture/replay on backend "cuda"
    "look": "starboard",                       # which side of a line array the bearings are on: starboard, port, or boresight
                                               # (the side the record's elements face, every ping: look_side; opt-in, sonar-tpex)
    # Sizes that follow from the sonar are None here: derived from the first ping's band, pulse and array by
    # libs/live derive.hpp (the one source: 2 m cells, 100 m guard, 300 m training, 15 m and 1 deg tracker sigmas, 3 deg
    # multipath gate, 60 m fit limit for a kilometre-range array of 2 kHz band or more; more for a narrower band or a
    # wider beam). A number given in the configuration wins. `LiveChain.resolved` says what was used.
    "range_cell_m": None,                      # power is averaged into cells this long before detection
    "cfar": {"pfa": 1e-5, "guard_m": None, "train_m": None,      # pfa: per cell, for cell_statistic mean and peak
             # cell_statistic multiscale (libs/live detector.hpp): the false-alarm budget is per ping, shared between the
             # integration lengths (None: the range cell, beside the single sample; [1, 4, 16] adds 4 and 16 cells) and the
             # map's independent cells; a flagged cell within sidelobe_margin_db of a stronger cell's sidelobe envelope is
             # put down to it; flagged cells of one bearing within merge_m in range (None: tracker.range_sigma) are one detection.
             "false_alarms_per_ping": 1e-3, "integrate_cells": None, "sidelobe_margin_db": 10.0, "sidelobe_floor_db": -40.0,
             # search_factor None: the independent tests follow the threshold and the rows, with measured constants
             # (libs/live detector.hpp, kSearchSample; tools/detector_search_factor.py). A number: that many tests per
             # range resolution and beamwidth whatever the threshold and the rows (2.5: the detector as it was).
             "search_factor": None, "merge_m": None,
             # range_estimate: a detection's range, "centroid" (the energy-weighted mean of its samples) or "first" (its
             # leading edge: the nearest sample over the single-sample threshold; libs/live detector.hpp RangeEstimate,
             # D-157). It places the detection and gives its time, transmit + range / c. None (not given): "first" with
             # cell_statistic multiscale, else "centroid" (D-158, chain_range_estimate); "first" given with mean or peak is
             # refused. libs/live ChainOptions::range_estimate is the same rule. The elevation search, SBL's gates,
             # blanking and the burst filter go by the centroid either way (Detection.centroid_range); with "first" a
             # detection the elevation places reports and is timed at the elevation's own range.
             "range_estimate": None,
             # range_edge_correction (sonar-8h09): "pulse" (the leading edge of the nearest arrival that is not a stronger
             # arrival's own compressed pulse — its skirt and range sidelobes, from the record's replica — at that arrival's
             # peak; libs/live detector.hpp RangeEdge) or "off" (the raw sample threshold crossing). A point echo's first
             # sample over the threshold lies (c / (2 pi B)) sqrt(S / F) before its peak (S its SNR, F the threshold): -1.9 m
             # at 37 dB on a 4-6 kHz sweep. None (not given): "pulse" with range_estimate first and doppler sweep_bank off,
             # else "off" (chain_range_edge); "pulse" given with mean, peak, centroid or sweep_bank is refused.
             "range_edge_correction": None,
             # Opt-in sparse hull-highlight scale (sonar-2bjq; 0.0, default: off, bit-identical): tests each window of
             # hull_span_m along range on the mean of its hull_highlights strongest disjoint sub-blocks against a background
             # outside the hull span, merges detections on a beam within hull_span_m (unless merge_m is given), and widens the
             # tracker's radial measurement sigma by 0.5 * hull_span_m in quadrature.
             "hull_span_m": 0.0, "hull_highlights": 5,
             # Opt-in (sonar-cl0q): "replica" (default, as always) plans the cell statistics on the replica's correlation,
             # which is the correlation of WHITE noise after compression; "map" measures each ping's cell-mean looks on
             # its own map (detect.map_cell_looks) and plans the cell mean and the hull with them, the hull counting every
             # sample of its window as a draw (libs/live detector.hpp DetectorOptions::noise_looks, hull_sample_draws;
             # docs/PHYSICS_NOTES.md Sec. 49). For noise that is not white across the band after beamforming.
             "noise_model": "replica",
             # Opt-in per-scale false-alarm budgets (sonar-5scv; None, default: off, shared from false_alarms_per_ping):
             # decouple cell-integration and sparse-hull tail calibration from the single-sample planning threshold.
             "cell_false_alarms_per_ping": None, "hull_false_alarms_per_ping": None,
             # Opt-in background estimator and causal multipath-tail merge (sonar-lmxz; defaults "mean" and 0.0: bit-identical).
             # background "smallest_of": unbiased split-window smallest-of estimator (Trunk 1978, via secondary Richards 2014
             # Sec. 7.4; Gamma debiasing ours) where both half-windows hold at least max(1, train // 2) cells, preventing a
             # strong arrival's own multipath tail in the far window from masking it. tail_span_m > 0: absorbs a weaker later
             # group within tail_span_m behind an earlier stronger group's first_range on the same beam (at least tail_decay_db
             # weaker, no unabsorbed arrival between them).
             "background": "mean", "tail_span_m": 0.0, "tail_decay_db": 6.0},
    "min_snr_db": 9.0,
    # Sweep range-Doppler coupling (sonar-fyj, sonar-o6tv): an echo closing at v reads factor x v nearer with an up-chirp
    # (farther with a down-chirp; detect.sweep_range_doppler_factor: f0 T / B for LFM, f_stop T / B for HFM). None (not
    # given, the default): "full" on LFM and HFM sweeps when neither doppler sweep_bank nor doppler tone is active, else
    # "off" (chain_range_doppler). "off": explicit opt-out. "ownship": each detection's range gets factor x the ownship's
    # closing speed along its line of sight (navigation's velocity); it is placed, reported and timed at that range.
    # "full": that, and each track's reported position is moved along the line of sight by factor x its own closing speed
    # from its fitted velocity (classify.shift_for_target_doppler). libs/live ChainOptions::range_doppler the same.
    "range_doppler": None,
    # The sweep's Doppler bank (D4, opt-in; gpusonar/doppler.py, libs/live doppler.hpp): mode "sweep_bank" compresses each
    # ping once per range-rate hypothesis (the sweep time-scaled exactly, read later by its own LFM coupling so that every
    # hypothesis shows an echo where the zero one does), keeps per map sample the largest power over its beam's hypotheses
    # (each beam centred on its own-ship rate from navigation's velocity), moves the detector's thresholds by threshold_db
    # (0 by default: measured, the false-alarm rate on the maximum is then at or under the configured one) and gives each
    # detection a coarse range rate. With it on, range_doppler takes each detection's closing speed from the bank and
    # `full` moves no track further. "off": as before. Measured to lose margin on every scene so far (DOPPLER.md D4).
    "doppler": dict(doppler.DEFAULTS),
    "cell_statistic": "multiscale",            # how a range cell of the finer map is tested (docs/DEPLOYMENT.md, "What snr_db is"):
                                               # "multiscale": on its strongest sample, its mean and the means of several cells, each
                                               # against the threshold of its own statistic; "mean": its mean power against the
                                               # one-sample threshold (the detector until now); "peak": its strongest sample likewise
    "engine": "python",                        # "cpp": libs/live does every stage after recording (what build/bin/sonar_live runs)
    "doa": "map",                              # "sbl": sparse Bayesian bearings at each detected range (engine cpp)
    "sbl": {"grid_step_deg": 0.25, "max_sources": 6, "min_snr_db": 6.0, "dynamic_range_db": 20.0,
            "max_gates": 24, "min_contrast_db": 8.0, "max_iterations": 20, "tolerance": 0.01},
    "tracker": {"range_sigma": None, "bearing_sigma_deg": None, "confirm_hits": 3, "max_misses": 2,
                "initial_speed_sigma": 8.0, "process_noise": 0.05,
                "association": "likelihood",      # or "in_order" (before D-141), or "jpda" (opt-in, sonar-tlc; Fortmann et al. 1983, Bar-Shalom et al. 2011, via secondary)
                "jpda_pd": 0.90, "jpda_clutter_density": 1.0e-5, "bearing_sigma_snr": False,
                # s: on a ping whose transmit time does not increase over the ping before (a source without timestamps)
                # the tracker's clock advances by this (sonar-4bs). None: off; such pings are counted (pings_without_time)
                "ping_interval_s": None,
                # D5 (opt-in): "update": a track takes a detection's measured range rate as a second, scalar Kalman update
                # (detect.rate_model) and the classifier's rule mover_range_rate reads the filter's velocity;
                # "update_and_gate": also a rate gate sigmas from the track's predicted one argues against the pair. "off"
                # (default): as before. range_rate_from: which detections' rates are trusted, "tone" (the tone path's:
                # doppler_path tone or both) or "any" (also the sweep bank's, which scatter by metres a second on extended
                # targets, D-232: not a measurement). range_rate_nav_sigma_m_s: the own ship's velocity error along the line
                # of sight, one sigma (an assumed navigation accuracy: unconfirmed), added in quadrature to the rate's step.
                "range_rate": "off", "range_rate_from": "tone", "range_rate_nav_sigma_m_s": 0.05},
    "elevation": None,                         # stacked rows: {} or {sector_deg: ..., ...} switches elevation and depth on (elevation.py)
    "sound_speed": None,                       # m/s at the vehicle, when navigation does not send it: replaces the record's
    # The map through a depth-only sound-speed profile (D-353, D-362; sonar-87rm): the backprojection kernel takes each leg's
    # travel time through the profile (the offline imaging correction of D-332, recon/profile.py) instead of range over the
    # record's one speed. mode "auto" (code default): on where this section gives a profile (ssp; elevation.ssp alone does not
    # switch it on), with beamformer backprojection and the Doppler sweep bank off, else off and the chain bit for bit as
    # before; "scene" (the shipped deployment files' mode): uses ssp if given, else elevation.ssp when elevation is on, else
    # per-ping record.environment.profile_depth / profile_speed (>= 2 samples, cached across pings), and cleanly runs one-speed
    # backprojection when no profile is present or when beamformer != "backprojection" / sweep_bank is on; "on": as auto,
    # elevation.ssp taken when ssp is not given, refused where it cannot act; "off": the record's one speed even with a profile
    # (the chain before D-353). ssp: any form elevation.ssp takes (depths below elevation.surface_z); water_depth_m: the bed for
    # the tables (None: none); anchor_local (default on) and anchor_decay_m (0: a uniform shift): the profile anchored to the
    # record's speed at the array as the ladder's supplied rung anchors elevation.ssp. Where the profile has no boundary-free
    # path the map keeps the one-speed delay and the report counts those points (imaging_fallback_pixels). With the elevation
    # stage on, the map's range and bearing are reported (the elevation's bearing correction is not applied a second time).
    # libs/live ChainOptions::imaging_profile is the same rule (chain_imaging_profile); both build their tables with
    # core.LiveImagingProfile (libs/live imaging_profile.hpp).
    # record_profile (default true, sonar-gb8x): scene mode images through the per-ping record profile by default (out-of-water
    # rolled-cone pixels padded with one-speed fallback in imaging_profile.cpp); set false to opt out. libs/live the same.
    "imaging_profile": {"mode": "auto", "ssp": None, "water_depth_m": None, "anchor_local": True, "anchor_decay_m": 0.0,
                        "record_profile": True},
    # sonar-iiql (the owner, 2026-12-08: "flat only when no profile is present, otherwise use it"): echo time to horizontal
    # range. "auto": through the record's sound-speed profile (environment.profile_depth / profile_speed) when it carries one
    # of more than one speed: the first arrival's two-way time against horizontal range at the nominal target depth
    # target_depth_m (None: the array's own, the plane D-353's imaging takes), from the array's depth, with a bed
    # (water_depth_m, an explicit override; None: the record's environment.water_depth; neither: no table, the detection
    # flagged flat_no_bed), the arrival the detector times (arrival: leading_edge, the first within min(the detection's SNR
    # over min_snr_db, arrival_margin_db = 3 dB) of the strongest, levels with the bottom's loss when `bottom: {speed,
    # density, attenuation}` is given, the distance to the first-arrival map in the sigma; first: the first arrival), and
    # the depth assumed in the report (range_mapping_depth_m, range_mapping_depth_interval_m), and the spread over
    # depth_interval_m ([lo, hi] m; None: the surface to the bed) reported as range_mapping_sigma_m, with profile_sigma_m_s (the
    # profile's own one-sigma error, m/s; 0: none claimed) adding r x sigma / c in quadrature; a record without a
    # profile, or one of one speed, keeps the record's one speed bit for bit. "flat": always the one speed (the chain before
    # sonar-iiql). libs/live range_map.hpp (RangeMappingOptions, the one class both engines map with) is the same; the method
    # and its limits are docs/tasks/PROFILE_RANGE.md.
    "range_mapping": {"mode": "auto", "water_depth_m": None, "target_depth_m": None, "depth_interval_m": None, "profile_sigma_m_s": 0.0,
                      "arrival": "leading_edge", "arrival_margin_db": 3.0, "bottom": None},
    # D-420 (pkg/w11-liverange): the range-dependent environment (libs/live environment_section.hpp, the one class both
    # engines resolve with; docs/tasks/LIVE_RANGE_DEPENDENT.md). mode "auto" (the one switch): the record's
    # environment/section (schema 1.2.0) when it carries one, else `section` (inline) or `file` (YAML, JSON, NPZ or HDF5:
    # a polar section azimuth_deg / range_m / depth_m / speed_m_s [, sigma_m_s, bathymetry_m, bottom_*], or a world NED
    # grid north_m / east_m / depth_m / speed_m_s [...] sliced about each ping every azimuth_step_deg), else none: today's
    # chain, bit for bit. "off": never. The guard: the section at the vehicle against the record's measured speed (and
    # profile); beyond svs_flag_sigmas its sigma is widened to the misfit, beyond svs_fallback_sigmas the ping runs 1-D.
    "environment": {"mode": "auto", "file": None, "section": None, "azimuth_step_deg": 15.0, "range_step_m": 0.0,
                    "svs_check": True, "svs_flag_sigmas": 3.0, "svs_fallback_sigmas": 6.0, "svs_sigma_m_s": 1.0,
                    "svs_sample_sigma_m_s": 0.05},
    "dead_channels": [],                       # channel rows (after synchronisation) left out of every stage
    "classify": {"min_speed": 1.0, "static_speed": 1.0, "max_fit_rms": None,
                 # Opt-in: through the measured positions at most one point the per-axis deleted-residual test finds an
                 # outlier at this false-alarm probability per track is left out of the line (classify.py, sonar-ljh,
                 # D-159; 0.01 measured); 0, the default: off.
                 "outlier_alpha": 0.0,
                 # Q64 (sonar-ya9s, owner approved): stationary cluster-hop guard on line-fitted movers; 0 (or None): off.
                 "max_step_fraction": classify.MAX_STEP_FRACTION,
                 # degrees: a track's fit limit is at least this times its range (rad x m) from the sonar; None: derived,
                 # four times a sixteenth of the beamwidth over sqrt(2) (libs/live derive.hpp, sonar-4jm)
                 "max_fit_rms_bearing_deg": None,
                 "multipath": {"max_excess_range": 800.0, "bearing_deg": None, "velocity": 2.5},
                 # sonar-izys (opt-in): short-delay causal bed-bounce grouping when channel `multipath` is off, and
                 # planar-wall mirror/mixed-path ghost classification (`[{point, normal}, ...]` or `[[x0, y0, x1, y1]]`).
                 "multipath_static": False,
                 "walls": None,
                 # Opt-in rules from the detections themselves (classify.py, ours): None is off.
                 # {"min_mover_cells": cells}. row_snr_db is refused here: the chain never runs the row test.
                 "detections": None},
}
# The derived settings: (path in the configuration, C++ option name, factor from the configuration's unit).
DERIVED = ((("range_cell_m",), "range_cell_m", 1.0), (("cfar", "guard_m"), "cfar_guard_m", 1.0), (("cfar", "train_m"), "cfar_train_m", 1.0),
           (("tracker", "range_sigma"), "tracker_range_sigma", 1.0), (("tracker", "bearing_sigma_deg"), "tracker_bearing_sigma", np.pi / 180.0),
           (("classify", "max_fit_rms"), "classify_max_fit_rms", 1.0),
           (("classify", "max_fit_rms_bearing_deg"), "classify_max_fit_rms_bearing", np.pi / 180.0),
           (("classify", "multipath", "bearing_deg"), "multipath_bearing", np.pi / 180.0))
REPORT_UDP_MAX_BYTES = 65000        # a report line longer than this goes out as several datagrams (split_report)


def _given(cfg: dict) -> dict:
    """The derived settings the configuration gave, by C++ option name and in its units."""
    out = {}
    for path, name, factor in DERIVED:
        v = cfg
        for key in path:
            v = v.get(key) if isinstance(v, dict) else None
        if v is not None:
            out[name] = float(np.radians(v)) if factor != 1.0 else float(v)
    return out


def finite_or_null(obj):
    """The report with every non-finite number (NaN, infinity) as None, so that its JSON line says `null`, as
    libs/live Report::json writes it (a `snr_db` the detector could not form, for one), and stays valid JSON."""
    if isinstance(obj, dict):
        return {k: finite_or_null(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_or_null(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    return obj


def split_report(report: dict, max_bytes: int = REPORT_UDP_MAX_BYTES) -> list[str]:
    """A report as the text of its UDP datagrams, none longer than `max_bytes`: the one line when it fits.
    Otherwise several lines, each a complete report of the same ping holding a share of the detections
    and tracks and a field "part": [k, n] (k from 1). A reader that knows nothing of parts parses each
    as a report with fewer detections; one that does joins the lists of the n parts of a ping
    (`join_report_parts`). The line is never cut. libs/live Report::datagrams does the same. Non-finite
    numbers are written as null (`finite_or_null`)."""
    report = finite_or_null(report)
    line = json.dumps(report)
    if len(line.encode()) <= max_bytes:
        return [line]
    head = dict(report, detections=[], tracks=[], part=[999, 999])
    room = max_bytes - len(json.dumps(head).encode())
    items = [("detections", d) for d in report["detections"]] + [("tracks", t) for t in report["tracks"]]
    shares, now, used = [], [], 0
    for item in items:
        size = len(json.dumps(item[1]).encode()) + 2
        if now and used + size > room:
            shares.append(now)
            now, used = [], 0
        now.append(item)
        used += size
    shares.append(now)
    out = []
    for k, share in enumerate(shares):
        part = dict(report, detections=[v for key, v in share if key == "detections"], tracks=[v for key, v in share if key == "tracks"],
                    part=[k + 1, len(shares)])
        out.append(json.dumps(part))
    return out


# --- what snr_db is, and how it relates to a link budget ---------------------------------------------------------------
#
# A link budget (gpusonar.sonar_equation, buildspec.performance) states the peak signal power over the mean noise power
# at the output of an unweighted beamformer of one row. A detection's `snr_db` is 10 log10 of what the detector saw of
# that over its background (the mean of the cells `cfar.train_m` either side along range, beyond `cfar.guard_m`), on the
# beamformed, pulse-compressed map. What it saw depends on `cell_statistic`:
#   multiscale  the strongest SAMPLE of the detection. Lower than the budget's figure by the aperture window's loss
#               against uncorrelated noise, N sum(w^2) / (sum w)^2 (1.76 dB for Hann), and by where the echo falls
#               between the map's samples (0.5 dB on average at 0.75 of a resolution or finer).
#   mean        the strongest range CELL's mean power: lower by the window and by the averaging of an echo one range
#               resolution long with the other samples of the cell (7.7 dB for a 2 m cell at 2 kHz of band).
#   peak        the strongest sample over the mean of the cells' largest samples, which is the k-th harmonic number
#               above the mean noise power (4.3 dB for k = 8).
# An echo spread over the cell in range (a long target, multipath) loses less under "mean" than this figure, which is
# for a point; and the budget's source level convention (peak or rms) is a separate 3 dB the budget must state.
# Whether a given budget SNR is DETECTED is a probability, not a threshold: `detection_probability`.

def _map_geometry(record, cfg: dict) -> dict:
    """The chain's range map for this record as the backprojection beamformer lays it: cell, samples per cell, their
    step, the number of cells, the CFAR window in cells and the derived settings."""
    given = _given(cfg)
    given["bearing_step_deg"] = float(cfg["bearings_deg"][2])
    if float(cfg["cfar"]["hull_span_m"]) > 0.0:
        given["cfar_hull_span_m"] = float(cfg["cfar"]["hull_span_m"])
    d = core.live_derive(record, given)
    w, s = record.transmit.waveform, record.samples
    c = record.environment.sound_speed
    band = abs(w.f_stop - w.f_start) or 1.0 / w.duration
    resolution = c / (2.0 * band)
    cell = float(d["range_cell_m"])
    k = max(int(np.ceil(cell / (0.75 * resolution))), 1)
    step = cell / k
    r0 = 0.5 * c * s.start_time
    r1 = 0.5 * c * (s.start_time + (s.n_samples - 1) / s.sample_rate - w.duration)
    guard, train = core.cfar_window(cell, float(resolution), guard_m=float(d["cfar_guard_m"]), train_m=float(d["cfar_train_m"]))
    return {"cell": cell, "k": k, "step": step, "n_cells": max(int((r1 - r0) / step) // k, 1), "guard": int(guard), "train": int(train),
            "resolution": resolution, "derived": d}


def _rows_of(record, cfg: dict) -> int:
    """Rows whose maps the chain adds in power: the array's rows with `elevation`, else one."""
    if cfg.get("elevation") is None:
        return 1
    from .elevation import DEFAULTS as EL
    e = _merge(EL, cfg["elevation"])
    tolerance = core.live_row_tolerance(record) if e["row_tolerance_m"] is None else float(e["row_tolerance_m"])
    rows = core.live_find_rows(record, tolerance, int(e["min_row_elements"]))
    return len(rows) if len(rows) >= 2 else 1


def detector_plan(record, cfg: dict | None = None, rows: int | None = None, noise_looks: float | None = None) -> dict:
    """The multiscale detector's plan (libs/live detector.hpp) for the map the chain makes of this record: the tests,
    their looks and thresholds for `cfar.false_alarms_per_ping`, the sidelobe envelopes, what is merged. `record` may be
    the sonar's empty template (`SonarModel.make_record`); `rows`: maps added in power (default: the array's rows when
    `elevation` is configured, else 1). `noise_looks` (with `cfar.noise_model: map` only, sonar-cl0q): the cell-mean looks
    per row a map measured (detect.map_cell_looks), as the chain plans a ping with them; None: before any map."""
    cfg = _merge(DEFAULTS, cfg)
    check_keys(cfg)                        # as live_detector_plan refuses a key it does not read (sonar-1rf)
    check_choices(cfg)
    g = _map_geometry(record, cfg)
    rows = _rows_of(record, cfg) if rows is None else int(rows)
    b = cfg["bearings_deg"]
    bearings = np.radians(np.arange(b[0], b[1] + 0.5 * b[2], b[2]))
    o = detector_options(cfg, record)
    o.setdefault("merge_m", max(float(g["derived"]["tracker_range_sigma"]), float(cfg["cfar"]["hull_span_m"])))
    if noise_looks is not None:
        o["noise_looks"] = float(noise_looks)
    plan = core.live_detector_plan(record, g["n_cells"], g["k"], g["step"], [float(v) for v in bearings], rows, g["guard"], g["train"],
                                   cfg["window"] == "hann" and cfg["beamformer"] != "mvdr", o)
    min_half = max(1, g["train"] // 2)
    j_mid = g["n_cells"] // 2
    c_lo = max(0, min(j_mid - g["guard"], g["train"]))
    c_hi = max(0, min(g["n_cells"] - (j_mid + g["guard"] + 1), g["train"]))
    if cfg["cfar"].get("background", "mean") == "smallest_of" and c_lo >= min_half and c_hi >= min_half:
        plan["train_cells"] = min(c_lo, c_hi)
    else:
        plan["train_cells"] = 2 * g["train"]
    return plan


def _window_loss(n: int, window: str) -> float:
    """The aperture window's loss against uncorrelated noise, as a power ratio >= 1."""
    if window != "hann":
        return 1.0
    u = (np.arange(n) - 0.5 * (n - 1)) / n                  # as the map lays it: zero half a pitch beyond the ends
    weights = np.cos(np.pi * u) ** 2
    return float(n * np.sum(weights**2) / np.sum(weights) ** 2)


def _cell_response(resolution: float, cell: float, k: int, swept: bool = True):
    """The compressed pulse of a point echo on the map's samples, the echo anywhere within one cell:
    [where the echo is, cell (7 about it), sample of the cell]."""
    step = cell / k
    offsets = (np.arange(400) + 0.5) / 400.0 * cell
    samples = step * np.arange(-3 * k, 4 * k)[None, :] - offsets[:, None]
    response = np.sinc(samples / resolution) ** 2 if swept else np.maximum(1.0 - np.abs(samples) / resolution, 0.0) ** 2
    return response.reshape(len(offsets), 7, k)


def snr_loss_db(record, range_cell_m: float, window: str = "hann", cell_statistic: str = "mean", row_elements: int | None = None) -> dict:
    """What the chain's `snr_db` reads below a link budget's SNR (peak signal over mean noise at an unweighted
    beamformer's output) for a point echo, dB: {"window_db", "cell_db", "total_db", "samples_per_cell"}.
    `record` gives the band and the sound speed; `row_elements` the hydrophones of one row (default: all of them).
    The cell figure is the mean over where the echo falls among the cell's samples (tests/python/test_hardcoded.py and
    test_detector.py hold it to the chain's own numbers within 1 dB)."""
    w = record.transmit.waveform
    c = record.environment.sound_speed
    band = abs(w.f_stop - w.f_start) or 1.0 / w.duration
    resolution = c / (2.0 * band)
    n = int(row_elements or record.samples.n_channels)
    window_db = float(10.0 * np.log10(_window_loss(n, window)))
    k = max(int(np.ceil(range_cell_m / (0.75 * resolution))), 1)
    cells = _cell_response(resolution, range_cell_m, k)
    if cell_statistic in ("peak", "multiscale"):
        signal = cells.max(axis=2).max(axis=1)
        # peak: the background is the mean of the largest of k independent noise powers; multiscale: the mean noise power
        background = float(np.sum(1.0 / np.arange(1, k + 1))) if cell_statistic == "peak" else 1.0
    else:
        signal = cells.mean(axis=2).max(axis=1)
        background = 1.0
    cell_db = float(-10.0 * np.log10(np.mean(signal) / background))
    return {"window_db": window_db, "cell_db": cell_db, "total_db": window_db + cell_db, "samples_per_cell": k}


def detection_threshold_db(cfg: dict | None = None, train_cells: int = 300, record=None, rows: int | None = None) -> float:
    """The `snr_db` a detection needs to be reported: the larger of `min_snr_db` and the detector's own threshold over
    its background. mean, peak: cell-averaging CFAR at `cfar.pfa` with `train_cells` training cells (10.7 dB at 1e-5).
    multiscale: the single-sample test's threshold for the map of `record` at `cfar.false_alarms_per_ping` (13.1 dB
    for one row of the long-range array's 1.4 km window at 1e-3, 9.5 dB for three rows added); a detection that only
    the cell-mean test found reads lower, down to `min_snr_db`."""
    cfg = _merge(DEFAULTS, cfg)
    if cfg["cell_statistic"] == "multiscale":
        if record is None:
            raise ValueError("detection_threshold_db: the multiscale detector's threshold follows from the map: give the record")
        plan = detector_plan(record, cfg, rows)
        s = plan["scales"][0]
        factor = s["factor"] * core.training_correction(s["pfa"], plan["train_cells"] * plan["train_looks_per_cell"])
        return float(max(cfg["min_snr_db"], 10.0 * np.log10(factor)))
    return float(max(cfg["min_snr_db"], 10.0 * np.log10(detect.cfar_threshold_factor(cfg["cfar"]["pfa"], int(train_cells)))))


def detection_probability(snr_db, record, cfg: dict | None = None, rows: int | None = None, row_elements: int | None = None,
                          fluctuation: str = "none"):
    """The probability that the chain as configured detects a POINT echo whose link-budget SNR is `snr_db` (peak signal
    over mean noise at the output of an unweighted beamformer of ONE row; a number or an array), on one ping.

    `record`: a ping or the sonar's empty template (band, window, array). `rows`: maps added in power (default: the
    array's rows when `elevation` is configured, else 1); `row_elements`: hydrophones of one row (default: the channels
    over the rows). `fluctuation`: "none" (a steady echo) or "swerling1" (its power exponentially distributed from ping
    to ping, the same in every row).

    How: the echo's power on the map is the budget's less the aperture window's loss, times the compressed pulse's
    response at the sample (or its mean over the cell) for every place the echo can fall between samples; the statistic
    with that signal is a noncentral chi-square (2 x rows degrees of freedom for a sample; 2 x rows x looks for a mean,
    which is exact for the noise and an approximation for the signal's share); it is compared with the detector's own
    threshold (multiscale: per test, with the training correction; mean and peak: the cell-averaging factor at
    `cfar.pfa`, as the chain applies it) and with `min_snr_db`. multiscale: the better of its sample test and its
    cell-mean test at each place (their union is slightly higher). tests/python/test_detector.py holds this to the
    chain on simulated pings. Sources: docs/REFERENCES.md Sec. 12.1."""
    from scipy import stats
    cfg = _merge(DEFAULTS, cfg)
    statistic = cfg["cell_statistic"]
    g = _map_geometry(record, cfg)
    rows = _rows_of(record, cfg) if rows is None else int(rows)
    n = int(row_elements or record.samples.n_channels // rows)
    w = record.transmit.waveform
    swept = abs(w.f_stop - w.f_start) > 0.0
    cells = _cell_response(g["resolution"], g["cell"], g["k"], swept)         # [place, cell, sample]
    loss = _window_loss(n, cfg["window"])
    floor = 10.0 ** (cfg["min_snr_db"] / 10.0)
    n_train = 2 * g["train"]
    corr = core.live_sample_correlation(record, g["step"], g["k"])
    w_mean = core.mean_power_weights(corr, g["k"])
    looks = core.equivalent_looks(w_mean)
    best_sample = cells.max(axis=2).max(axis=1)                                # [place]
    best_mean = cells.mean(axis=2).max(axis=1)
    tests = []                                                                 # (threshold, looks of the statistic, signal's share [place])
    if statistic == "multiscale":
        plan = detector_plan(record, cfg, rows)
        for s in plan["scales"]:
            factor = s["factor"] * core.training_correction(s["pfa"], plan["train_cells"] * plan["train_looks_per_cell"])
            if s["cells"] == 0:
                tests.append((max(factor, floor), 1.0, best_sample))
            elif s["cells"] == 1:
                tests.append((factor, looks, best_mean))
            # longer means: a point echo adds nothing they see before the two above
    elif statistic == "mean":
        tests.append((max(detect.cfar_threshold_factor(cfg["cfar"]["pfa"], n_train), floor), looks, best_mean))
    else:
        harmonic = float(np.sum(1.0 / np.arange(1, g["k"] + 1)))               # the background: the mean of the largest of k
        tests.append((max(detect.cfar_threshold_factor(cfg["cfar"]["pfa"], n_train), floor) * harmonic, 1.0, best_sample))
    snr = 10.0 ** (np.atleast_1d(np.asarray(snr_db, dtype=float)) / 10.0) / loss

    def steady(s):                                                             # s: [snr]; mean over the places of the best test
        pd = np.zeros((len(s), cells.shape[0]))
        for threshold, m, share in tests:
            dof = 2.0 * rows * m
            pd = np.maximum(pd, stats.ncx2.sf(dof * threshold, dof, np.maximum(dof * s[:, None] * share[None, :], 1e-12)))
        return pd.mean(axis=1)

    if fluctuation == "none":
        out = steady(snr)
    elif fluctuation == "swerling1":
        x, wx = np.polynomial.laguerre.laggauss(48)
        out = sum(wi * steady(snr * xi) for xi, wi in zip(x, wx))
    else:
        raise ValueError(f"fluctuation: {fluctuation!r} (none or swerling1)")
    return float(out[0]) if np.ndim(snr_db) == 0 else out


def budget_threshold_db(record, cfg: dict | None = None, range_cell_m: float | None = None, row_elements: int | None = None,
                        pd: float | None = None, rows: int | None = None, fluctuation: str = "none") -> float:
    """The link-budget SNR (peak signal over mean noise at the output of an unweighted beamformer of one row, source
    level as the record's) from which the chain as configured reports a point echo: what a range prediction should use
    as its detection threshold in place of a typed 13 dB.

    With `pd` (or cell_statistic multiscale, where it defaults to 0.5): the SNR at which `detection_probability` is
    `pd`, for `rows` maps added in power. Without, for mean and peak: detection_threshold_db + snr_loss_db, as before
    (the same thing at a probability near one half). `range_cell_m`: the cell the chain resolved (default: the
    configuration's, else the derivation's for this record)."""
    cfg = _merge(DEFAULTS, cfg)
    check_keys(cfg)                        # as live_derive refuses a key it does not read (sonar-1rf)
    if range_cell_m is not None:
        cfg = dict(cfg, range_cell_m=float(range_cell_m))
    if pd is None and cfg["cell_statistic"] != "multiscale":
        cell = cfg["range_cell_m"] or core.live_derive(record, {})["range_cell_m"]
        train = cfg["cfar"]["train_m"] or core.live_derive(record, {})["cfar_train_m"]
        loss = snr_loss_db(record, float(cell), cfg["window"], cfg["cell_statistic"], row_elements)
        return detection_threshold_db(cfg, int(round(2.0 * train / cell))) + loss["total_db"]
    from scipy import optimize
    want = 0.5 if pd is None else float(pd)
    return float(optimize.brentq(lambda s: detection_probability(s, record, cfg, rows, row_elements, fluctuation) - want, -20.0, 80.0, xtol=1e-3))


def join_report_parts(parts: list[dict]) -> dict:
    """The report the parts of one ping were split from (any order; all n must be there)."""
    parts = sorted(parts, key=lambda p: p["part"][0])
    if [p["part"][0] for p in parts] != list(range(1, parts[0]["part"][1] + 1)) or len({p["ping"] for p in parts}) != 1:
        raise ValueError("report parts: not the n parts of one ping")
    out = {k: v for k, v in parts[0].items() if k != "part"}
    out["detections"] = [d for p in parts for d in p["detections"]]
    out["tracks"] = [t for p in parts for t in p["tracks"]]
    return out


def _merge(base: dict, over: dict | None) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


# The words a chain setting may be; libs/live options.cpp refuses anything else in the same way.
CHOICES = {"beamformer": ("backprojection", "farfield", "mvdr"), "look": ("starboard", "port", "boresight"), "window": ("hann", "rect"),
           "backend": ("auto", "host", "cuda", "metal")}


def look_side(record, look: str, axis=None) -> str:
    """The side of the line array the chain's bearings are on for this record: "starboard" or "port". `look` starboard
    or port is that side; `look: boresight` (opt-in, sonar-tpex) is the side the record's receive elements face: their
    boresights (body frame, `geometry.rx[i].boresight`) turned into the world by the receive pose and summed, against
    broadside on the starboard side, the array's axis `axis` (first element to last, world x, y; default from
    `rx_positions`) turned 90 degrees clockwise seen from above, (-axis[1], axis[0]). An array across the bow (a
    forward-looking sonar, elements facing ahead) then looks ahead whichever way its elements are numbered. A boresight
    with no horizontal component across the array (along it, or straight up or down: within 1e-6 relative) gives no side
    and is refused. libs/live chain.cpp look_starboard is the same rule."""
    if look != "boresight":
        return look
    if axis is None:
        rx = record.rx_positions()
        axis = rx[-1, :2] - rx[0, :2]
    rot = np.asarray(core.rotation_ned(*record.geometry.rx_pose.rpy), dtype=float)
    b = rot @ np.sum([np.asarray(e.boresight, dtype=float) for e in record.geometry.rx], axis=0)
    na, nb = float(np.hypot(axis[0], axis[1])), float(np.hypot(b[0], b[1]))
    s = float(-axis[1] * b[0] + axis[0] * b[1])
    if not (na > 0.0 and nb > 0.0 and np.isfinite(s)) or abs(s) <= 1e-6 * na * nb:
        raise ValueError("LiveChain: look: boresight: the elements' boresight lies along the array or straight up or down on this "
                         "ping, so it gives no side; give look starboard or port")
    return "starboard" if s > 0.0 else "port"


def check_choices(cfg: dict) -> None:
    """Refuse a (merged) chain configuration whose `beamformer`, `look`, `window` or `backend` is not one of its words:
    `look: Starboard` would otherwise look to port and a misspelt window be rectangular."""
    for key, allowed in CHOICES.items():
        if cfg.get(key) not in allowed:
            raise ValueError(f"chain.{key}: {cfg.get(key)!r} ({', '.join(allowed[:-1])} or {allowed[-1]})")
    cg = cfg.get("cuda_graph", False)
    if not isinstance(cg, (bool, np.bool_)):
        raise ValueError(f"chain.cuda_graph: {cg!r} (expected true or false)")
    if cg and cfg.get("backend") in ("host", "metal"):
        raise ValueError(f"chain.cuda_graph: requires backend 'cuda', not {cfg.get('backend')!r}")
    rd = cfg.get("range_doppler")
    if rd is not None and rd not in detect.RANGE_DOPPLER:
        raise ValueError(f"chain.range_doppler: {rd!r} ({', '.join(detect.RANGE_DOPPLER[:-1])} or "
                         f"{detect.RANGE_DOPPLER[-1]})")
    if doppler.on(cfg.get("doppler")) and cfg.get("cell_statistic", DEFAULTS["cell_statistic"]) != "multiscale":
        raise ValueError(f"chain.doppler: mode sweep_bank needs cell_statistic multiscale (its thresholds carry the bank's shift), not "
                         f"{cfg.get('cell_statistic')!r} (libs/live LiveChain refuses it too)")
    if doppler.on(cfg.get("doppler")) and cfg.get("beamformer", DEFAULTS["beamformer"]) != "backprojection":
        raise ValueError(f"chain.doppler: mode sweep_bank needs beamformer backprojection (its hypotheses' maps share one range grid), not "
                         f"{cfg.get('beamformer')!r} (libs/live LiveChain refuses it too)")
    if doppler.tone_on(cfg.get("doppler")) and rd not in (None, "off"):
        raise ValueError("chain.doppler: tone needs range_doppler off (a tone detection's range has no sweep coupling to correct; "
                         "libs/live LiveChain refuses it too)")
    if doppler.tone_on(cfg.get("doppler")) and cfg.get("elevation") is not None:
        raise ValueError("chain.doppler: tone is not made for the elevation option yet (a tone detection's coarse range has no elevation "
                         "search; libs/live LiveChain refuses it too)")
    check_range_rate(cfg.get("tracker") or {})
    check_tracker_jpda(cfg.get("tracker") or {})
    grating_veto_options(cfg.get("grating_veto"))
    estimate = (cfg.get("cfar") or {}).get("range_estimate")
    if estimate is not None and estimate not in RANGE_ESTIMATES:
        raise ValueError(f"chain.cfar.range_estimate: {estimate!r} ({' or '.join(RANGE_ESTIMATES)})")
    if estimate not in (None, "centroid") and cfg.get("cell_statistic") != "multiscale":
        raise ValueError(f"chain.cfar.range_estimate: {estimate!r} is a setting of cell_statistic multiscale, not "
                         f"{cfg.get('cell_statistic')!r} (libs/live LiveChain refuses it too)")
    edge = (cfg.get("cfar") or {}).get("range_edge_correction")
    if edge is not None and edge not in RANGE_EDGES:
        raise ValueError(f"chain.cfar.range_edge_correction: {edge!r} ({' or '.join(RANGE_EDGES)})")
    if edge not in (None, "off") and chain_range_estimate(cfg) != "first":
        raise ValueError("chain.cfar.range_edge_correction: pulse is a setting of the leading edge (cfar.range_estimate first, "
                         "cell_statistic multiscale; libs/live LiveChain refuses it too)")
    if edge not in (None, "off") and doppler.on(cfg.get("doppler")):
        raise ValueError("chain.cfar.range_edge_correction: pulse is not made for doppler sweep_bank (its hypotheses' pulses are not "
                         "the replica's; libs/live LiveChain refuses it too)")
    cfar_cfg = cfg.get("cfar") or {}
    hull_span = cfar_cfg.get("hull_span_m", 0.0)
    if isinstance(hull_span, bool) or not (isinstance(hull_span, (int, float, np.number)) and np.isfinite(float(hull_span)) and float(hull_span) >= 0.0):
        raise ValueError(f"chain.cfar.hull_span_m: {hull_span!r} (a finite length, 0 (off) or more)")
    hull_hi = cfar_cfg.get("hull_highlights", 5)
    if isinstance(hull_hi, bool) or not (isinstance(hull_hi, (int, np.integer)) and int(hull_hi) >= 1):
        raise ValueError(f"chain.cfar.hull_highlights: {hull_hi!r} (whole number, 1 or more)")
    noise_model = cfar_cfg.get("noise_model", "replica")
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"chain.cfar.noise_model: {noise_model!r} ({' or '.join(NOISE_MODELS)})")
    if noise_model != "replica" and cfg.get("cell_statistic", DEFAULTS["cell_statistic"]) != "multiscale":
        raise ValueError("chain.cfar.noise_model: is a setting of cell_statistic multiscale (libs/live LiveChain refuses it too)")
    if float(hull_span) > 0.0 and cfg.get("cell_statistic", DEFAULTS["cell_statistic"]) != "multiscale":
        raise ValueError(f"chain.cfar.hull_span_m: is a setting of cell_statistic multiscale, not "
                         f"{cfg.get('cell_statistic')!r} (libs/live LiveChain refuses it too)")
    for sub_key in ("cell_false_alarms_per_ping", "hull_false_alarms_per_ping"):
        sub_v = cfar_cfg.get(sub_key)
        if sub_v is not None:
            if isinstance(sub_v, bool) or not (isinstance(sub_v, (int, float, np.number)) and np.isfinite(float(sub_v)) and float(sub_v) > 0.0):
                raise ValueError(f"chain.cfar.{sub_key}: {sub_v!r} (finite, above 0; None: shares false_alarms_per_ping)")
            if cfg.get("cell_statistic", DEFAULTS["cell_statistic"]) != "multiscale":
                raise ValueError(f"chain.cfar.{sub_key}: is a setting of cell_statistic multiscale, not "
                                 f"{cfg.get('cell_statistic')!r} (libs/live LiveChain refuses it too)")
    bg_mode = cfar_cfg.get("background", "mean")
    if bg_mode not in detect.CFAR_BACKGROUNDS:
        raise ValueError(f"chain.cfar.background: {bg_mode!r} ({' or '.join(detect.CFAR_BACKGROUNDS)})")
    if bg_mode != "mean" and cfg.get("cell_statistic", DEFAULTS["cell_statistic"]) != "multiscale":
        raise ValueError("chain.cfar.background: is a setting of cell_statistic multiscale (libs/live LiveChain refuses it too)")
    if bg_mode != "mean" and doppler.on(cfg.get("doppler")) and (cfg.get("doppler") or {}).get("combine") == "cfar":
        raise ValueError("chain.cfar.background: smallest_of is not made for doppler combine cfar (libs/live LiveChain refuses it too)")
    tail_span = cfar_cfg.get("tail_span_m", 0.0)
    if isinstance(tail_span, bool) or not (isinstance(tail_span, (int, float, np.number)) and np.isfinite(float(tail_span)) and float(tail_span) >= 0.0):
        raise ValueError(f"chain.cfar.tail_span_m: {tail_span!r} (a finite length, 0 (off) or more)")
    tail_decay = cfar_cfg.get("tail_decay_db", 6.0)
    if isinstance(tail_decay, bool) or not (isinstance(tail_decay, (int, float, np.number)) and np.isfinite(float(tail_decay)) and float(tail_decay) >= 0.0):
        raise ValueError(f"chain.cfar.tail_decay_db: {tail_decay!r} (a finite number of dB, 0 or more)")
    if float(tail_span) > 0.0 and cfg.get("cell_statistic", DEFAULTS["cell_statistic"]) != "multiscale":
        raise ValueError(f"chain.cfar.tail_span_m: is a setting of cell_statistic multiscale, not "
                         f"{cfg.get('cell_statistic')!r} (libs/live LiveChain refuses it too)")
    check_classify_fit(_merge(DEFAULTS["classify"], cfg.get("classify")))


NOISE_MODELS = ("replica", "map")        # chain.cfar.noise_model (sonar-cl0q); libs/live options.cpp the same words
RANGE_RATE_FROM = ("tone", "any")        # chain.tracker.range_rate_from (D5); libs/live the same words
GRATING_VETO_KEYS = ("enabled", "min_ratio_db", "min_bandwidth_hz", "gate_samples")


def check_tracker_jpda(t: dict) -> None:
    """chain.tracker association, jpda_pd, jpda_clutter_density and bearing_sigma_snr (sonar-tlc), refused as libs/live refuses them."""
    assoc = t.get("association", "likelihood")
    if assoc not in detect.ASSOCIATIONS:
        raise ValueError(f"chain.tracker.association: {assoc!r} (one of {', '.join(detect.ASSOCIATIONS)})")
    pd = t.get("jpda_pd", 0.90)
    if isinstance(pd, bool) or not (isinstance(pd, (int, float, np.number)) and np.isfinite(float(pd)) and 0.0 < float(pd) < 1.0):
        raise ValueError(f"chain.tracker.jpda_pd: {pd!r} (in (0, 1))")
    lc = t.get("jpda_clutter_density", 1.0e-5)
    if isinstance(lc, bool) or not (isinstance(lc, (int, float, np.number)) and np.isfinite(float(lc)) and float(lc) > 0.0):
        raise ValueError(f"chain.tracker.jpda_clutter_density: {lc!r} (positive finite number)")
    bs = t.get("bearing_sigma_snr", False)
    if not isinstance(bs, (bool, np.bool_)):
        raise ValueError(f"chain.tracker.bearing_sigma_snr: {bs!r} (expected true or false)")


def grating_veto_options(grating_veto) -> dict | None:
    """`chain.grating_veto` checked (sonar-68e): None/False (off) or {min_ratio_db, min_bandwidth_hz, gate_samples}."""
    if grating_veto is None or grating_veto is False:
        return None
    if grating_veto is True:
        return {"min_ratio_db": -8.0, "min_bandwidth_hz": 500.0, "gate_samples": 64}
    if not isinstance(grating_veto, dict):
        raise ValueError("chain.grating_veto: true, false or {enabled, min_ratio_db, min_bandwidth_hz, gate_samples}")
    _refuse_unknown(grating_veto, GRATING_VETO_KEYS, "chain.grating_veto.")
    enabled = grating_veto.get("enabled", True)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError(f"chain.grating_veto.enabled: {enabled!r} (true or false)")
    min_ratio_db = grating_veto.get("min_ratio_db", -8.0)
    if isinstance(min_ratio_db, bool) or not (isinstance(min_ratio_db, (int, float, np.number)) and np.isfinite(float(min_ratio_db))):
        raise ValueError(f"chain.grating_veto.min_ratio_db: {min_ratio_db!r} (a finite number)")
    min_bw = grating_veto.get("min_bandwidth_hz", 500.0)
    if isinstance(min_bw, bool) or not (isinstance(min_bw, (int, float, np.number)) and np.isfinite(float(min_bw)) and float(min_bw) >= 0.0):
        raise ValueError(f"chain.grating_veto.min_bandwidth_hz: {min_bw!r} (a finite number >= 0)")
    gate_samples = grating_veto.get("gate_samples", 64)
    if isinstance(gate_samples, bool) or not (isinstance(gate_samples, (int, np.integer)) and int(gate_samples) >= 8):
        raise ValueError(f"chain.grating_veto.gate_samples: {gate_samples!r} (whole number, 8 or more)")
    if not bool(enabled):
        return None
    return {"min_ratio_db": float(min_ratio_db), "min_bandwidth_hz": float(min_bw), "gate_samples": int(gate_samples)}


def check_range_rate(t: dict) -> None:
    """chain.tracker.range_rate (D5), refused as libs/live refuses it: one of detect.RANGE_RATE; range_rate_from one of
    RANGE_RATE_FROM; range_rate_nav_sigma_m_s finite, zero or more."""
    mode = t.get("range_rate", "off")
    if mode not in detect.RANGE_RATE:
        raise ValueError(f"chain.tracker.range_rate: {mode!r} (one of {', '.join(detect.RANGE_RATE)})")
    src = t.get("range_rate_from", "tone")
    if src not in RANGE_RATE_FROM:
        raise ValueError(f"chain.tracker.range_rate_from: {src!r} (tone or any)")
    nav = t.get("range_rate_nav_sigma_m_s", 0.05)
    if not (isinstance(nav, (int, float)) and np.isfinite(float(nav)) and float(nav) >= 0.0):
        raise ValueError(f"chain.tracker.range_rate_nav_sigma_m_s: {nav!r} (m/s, finite, zero or more)")


def range_rate_sigma(h, mode: str, source: str, nav_sigma: float) -> float:
    """D5: the one-sigma (m/s) the tracker takes a detection's range rate with, or NaN (not used): the rate and its step
    finite, the detection's path trusted (source "tone": doppler_path tone or both, the tone's bank; "any": every rate,
    the sweep bank's too), and then sqrt(step^2 + nav_sigma^2): one hypothesis step (half the tone's resolution, c / (4 f
    T); the parabola refines within it: on the scenes measured the error stayed within one step, D-241, D-243; ours) and
    the own ship's velocity error. libs/live chain.cpp the same."""
    if mode == "off" or not (np.isfinite(h.range_rate) and np.isfinite(h.range_rate_step)):
        return float("nan")
    if source == "tone" and h.doppler_path not in (1, 2):
        return float("nan")
    return float(np.sqrt(h.range_rate_step**2 + nav_sigma**2))


# The chain's own keys: DEFAULTS' and the two opt-in hooks read with .get (multipath_depth.py, coverage.py).
CHAIN_KEYS = (*DEFAULTS, "multipath_depth", "coverage")
# The keys of the chain's sub-sections whose defaults are None above (their keys are read with .get and a default where
# they are used: cpp_chain_options, sync_reference, elevation.py). The other sections are checked where they are read:
# decimate (decimate_options), blanking (blanking_options), multipath_depth (multipath_depth.options), coverage
# (coverage.cpp_options), classify.detections (classify.check_detection_rules), elevation.profile (elevation.profile_options).
SECTION_KEYS = {"sync": ("sonar", "sonar_overrides", "reference", "min_quality", "search_time", "tolerance_us"),
                "elevation.sector_from_depth": ("bounces", "margin_deg"),
                "elevation.sector_from_rays": ("bounces", "margin_deg", "max_depth_m"),
                "elevation.multipath_sigma": ("bounces", "max_depth_m")}


def _refuse_unknown(given: dict, known, where: str) -> None:
    """A key of `given` not in `known` is refused by name, with the nearest known key when one is near (difflib):
    a misspelt key would otherwise leave its setting at the default without a word (sonar-6hf)."""
    import difflib
    for key in given:
        if key not in known:
            near = difflib.get_close_matches(str(key), [str(k) for k in known], n=1)
            raise ValueError(f"{where}{key}: unknown key" + (f"; did you mean {near[0]!r}?" if near else f" (known: {', '.join(sorted(known))})"))


def check_keys(cfg: dict) -> None:
    """Refuse a key the chain configuration (merged over DEFAULTS or not) does not have, at the top and in each section:
    `classify: {min_sped: 2}` would otherwise run with min_speed 1. libs/live's dictionary (core.LiveChainCpp) and its
    key=value options (options.cpp) refuse an unknown key in the same way."""
    from .elevation import DEFAULTS as EL
    _refuse_unknown(cfg, CHAIN_KEYS, "chain.")
    for name in ("cfar", "sbl", "tracker", "classify", "doppler", "imaging_profile", "range_mapping", "environment"):
        if isinstance(cfg.get(name), dict):
            _refuse_unknown(cfg[name], DEFAULTS[name], f"chain.{name}.")
    if isinstance((cfg.get("classify") or {}).get("multipath"), dict):
        _refuse_unknown(cfg["classify"]["multipath"], DEFAULTS["classify"]["multipath"], "chain.classify.multipath.")
    if isinstance(cfg.get("sync"), dict):
        _refuse_unknown(cfg["sync"], SECTION_KEYS["sync"], "chain.sync.")
    if isinstance(cfg.get("grating_veto"), dict):
        _refuse_unknown(cfg["grating_veto"], GRATING_VETO_KEYS, "chain.grating_veto.")
    e = cfg.get("elevation")
    if isinstance(e, dict):
        _refuse_unknown(e, EL, "chain.elevation.")
        for name in ("sector_from_depth", "sector_from_rays", "multipath_sigma"):
            if isinstance(e.get(name), dict):
                _refuse_unknown(e[name], SECTION_KEYS["elevation." + name], f"chain.elevation.{name}.")


def check_ping_interval(s):
    """chain.tracker.ping_interval_s: None (off) or seconds above 0, as libs/live refuses it (sonar-4bs). Returns it as a
    float (None as None)."""
    if s is None:
        return None
    if not (np.isfinite(float(s)) and float(s) > 0.0):
        raise ValueError(f"chain.tracker.ping_interval_s = {s}: seconds above 0 (None: off)")
    return float(s)


def check_classify_fit(c: dict) -> None:
    """chain.classify's fit and multipath settings, refused as libs/live refuses them."""
    a = float(c["outlier_alpha"])
    if not 0.0 <= a < 1.0:
        raise ValueError(f"chain.classify.outlier_alpha = {c['outlier_alpha']}: from 0 (off) to below 1")
    b = c.get("max_fit_rms_bearing_deg")
    if b is not None and not (np.isfinite(float(b)) and float(b) >= 0.0):
        raise ValueError(f"chain.classify.max_fit_rms_bearing_deg = {b}: a finite angle, 0 (off) or more (None: derived)")
    msf = c.get("max_step_fraction", classify.MAX_STEP_FRACTION)
    if msf is not None:
        if isinstance(msf, bool) or not (isinstance(msf, (int, float, np.number)) and np.isfinite(float(msf)) and 0.0 <= float(msf) <= 1.0):
            raise ValueError(f"chain.classify.max_step_fraction = {msf!r}: from 0 (off) to 1 (None: off)")
    ms = c.get("multipath_static", False)
    if not isinstance(ms, (bool, np.bool_)):
        raise ValueError(f"chain.classify.multipath_static = {ms!r}: expected true or false")
    classify.check_walls(c.get("walls"))


def live_detection_rules(detections: dict | None) -> dict:
    """classify.detections for the live chain: classify.check_detection_rules, and `row_snr_db` refused, because the
    chain (either engine) never runs the row test it acts in; it stays usable through classify_tracks(linear=...)."""
    det = classify.check_detection_rules(detections)
    if det["row_snr_db"] is not None:
        raise ValueError("classify.detections.row_snr_db: the live chain never runs the row (corridor) test, so this rule "
                         "would do nothing there; it applies only to classify_tracks with linear (the gallery)")
    return det


IMAGING_PROFILE_MODES = ("auto", "on", "off", "scene")


def imaging_profile_choice(cfg: dict) -> dict | None:
    """The static profile the map is imaged through with this (merged) chain configuration, {depth, speed, water_depth,
    surface_z}, or None when no static profile applies (D-353, D-362; libs/live chain_imaging_profile is the same rule):
    `imaging_profile` mode auto takes imaging_profile.ssp only (elevation.ssp alone does not switch it on), when the
    beamformer is backprojection and the Doppler sweep bank is off; scene takes imaging_profile.ssp else elevation.ssp
    (elevation on) without raising when absent (per-ping record casts are resolved in LiveChain.process); on takes
    elevation.ssp (elevation on) when ssp is not given and refuses a configuration it cannot act in; off is the chain
    before D-353."""
    from .elevation import normalise_ssp
    ip = cfg.get("imaging_profile")
    if ip is None:
        ip = {}
    if not isinstance(ip, dict):
        raise ValueError(f"chain.imaging_profile: {ip!r} (a section: mode, ssp, water_depth_m)")
    ip = {**DEFAULTS["imaging_profile"], **ip}
    mode = ip["mode"]
    if mode not in IMAGING_PROFILE_MODES:
        raise ValueError(f"chain.imaging_profile.mode: {mode!r} (auto, on, off or scene)")
    wd = ip["water_depth_m"]
    if wd is not None and not (np.isfinite(float(wd)) and float(wd) > 0.0):
        raise ValueError(f"chain.imaging_profile.water_depth_m: {wd!r} (metres above 0; None: no bed)")
    ssp = normalise_ssp(ip["ssp"]) if ip["ssp"] else None
    if not isinstance(ip["anchor_local"], (bool, np.bool_)):
        raise ValueError(f"chain.imaging_profile.anchor_local: {ip['anchor_local']!r} (true or false)")
    if not isinstance(ip["record_profile"], (bool, np.bool_)):
        raise ValueError(f"chain.imaging_profile.record_profile: {ip['record_profile']!r} (true or false)")
    ad = ip["anchor_decay_m"]
    if ad is None or not (np.isfinite(float(ad)) and float(ad) >= 0.0):
        raise ValueError(f"chain.imaging_profile.anchor_decay_m: {ad!r} (metres, 0 for a uniform shift, or more)")
    if mode == "off":
        return None
    if ssp is None and mode == "auto":
        return None                                     # auto: only this section's own profile (D-353)
    el = cfg.get("elevation")
    surface_z = float(el.get("surface_z", 0.0)) if isinstance(el, dict) else 0.0
    if ssp is None and el is not None:
        ssp = normalise_ssp((el or {}).get("ssp"))
        if mode == "scene" and ssp is not None and wd is None and isinstance(el, dict):
            el_wd = el.get("water_depth")
            if el_wd is not None and np.isfinite(float(el_wd)) and float(el_wd) > 0.0:
                wd = float(el_wd)

    def cannot(why):
        if mode == "on":
            raise ValueError(f"chain.imaging_profile: on: {why} (libs/live LiveChain refuses it too)")
        return None
    if ssp is None:
        return cannot("no profile is given (imaging_profile.ssp, or with on elevation.ssp with elevation on)")
    if cfg.get("beamformer", DEFAULTS["beamformer"]) != "backprojection":
        return cannot("needs beamformer backprojection (the far-field beamformers have no travel times)")
    if doppler.on(cfg.get("doppler")):
        return cannot("not made for doppler sweep_bank (its hypotheses' maps are made apart from the map)")
    return {"depth": ssp["depth"], "speed": ssp["speed"], "water_depth": None if wd is None else float(wd), "surface_z": surface_z,
            "anchor_local": bool(ip["anchor_local"]), "anchor_decay_m": float(ad)}


def cpp_chain_options(cfg: dict, reference: dict | None = None) -> dict:
    """The chain section of a deployment file as the options of the C++ chain (`core.LiveChainCpp`,
    and `key=value` arguments of build/bin/sonar_live through `program_options`). `cfg` is merged over the
    defaults first. `backend` is the configuration's word (auto, host or cuda); LiveChain replaces it with
    the backend it resolved."""
    cfg = _merge(DEFAULTS, cfg)
    check_keys(cfg)
    check_choices(cfg)
    if cfg["cell_statistic"] not in CELL_STATISTICS:
        raise ValueError(f"cell_statistic: {cfg['cell_statistic']!r} (mean, peak or multiscale)")
    b, t, c, s = cfg["bearings_deg"], cfg["tracker"], cfg["classify"], cfg["sbl"]
    o = {"bearing_first_deg": b[0], "bearing_last_deg": b[1], "bearing_step_deg": b[2],
         "cfar_pfa": cfg["cfar"]["pfa"],
         "min_snr_db": cfg["min_snr_db"], "hann": cfg["window"] == "hann", "starboard": cfg["look"] == "starboard",
         **({"look_boresight": True} if cfg["look"] == "boresight" else {}),      # opt-in (sonar-tpex): said only when on
         "beamformer": cfg["beamformer"], "doa": cfg["doa"], "sbl_grid_step_deg": s["grid_step_deg"], "sbl_max_sources": int(s["max_sources"]),
         "sbl_min_snr_db": s["min_snr_db"], "sbl_dynamic_range_db": s["dynamic_range_db"],
         "sbl_max_gates": int(s["max_gates"]), "sbl_min_contrast_db": s["min_contrast_db"],
         "sbl_max_iterations": int(s["max_iterations"]), "sbl_tolerance": s["tolerance"],
         "tracker_confirm_hits": int(t["confirm_hits"]), "tracker_max_misses": int(t["max_misses"]),
         "tracker_initial_speed_sigma": t["initial_speed_sigma"], "tracker_process_noise": t["process_noise"],
         "tracker_association": t["association"],
         **({"tracker_jpda_pd": float(t["jpda_pd"]), "tracker_jpda_clutter_density": float(t["jpda_clutter_density"])}
            if t["association"] == "jpda" or float(t["jpda_pd"]) != 0.90 or float(t["jpda_clutter_density"]) != 1.0e-5 else {}),
         **({"tracker_bearing_sigma_snr": True} if bool(t["bearing_sigma_snr"]) else {}),
         **({"tracker_ping_interval_s": check_ping_interval(t["ping_interval_s"])} if t["ping_interval_s"] is not None else {}),
         # D5 (opt-in): said only when on, so every other line is as before
         **({"tracker_range_rate": t["range_rate"], "tracker_range_rate_from": t["range_rate_from"],
             "tracker_range_rate_nav_sigma_m_s": float(t["range_rate_nav_sigma_m_s"])} if t["range_rate"] != "off" else {}),
         "classify_min_speed": c["min_speed"], "classify_static_speed": c["static_speed"],
         "multipath": bool(c.get("multipath")), "backend": cfg["backend"]}
    if cfg.get("range_doppler") is not None:           # explicit choice (including "off" opt-out); None leaves C++ to resolve
        o["range_doppler"] = cfg["range_doppler"]
    o.update(doppler.all_options(cfg["doppler"]))      # opt-in (D4, D3): the flat doppler_* keys, none when off
    if cfg["cell_statistic"] == "peak":
        o["cell_peak"] = True
    o["cell_multiscale"] = cfg["cell_statistic"] == "multiscale"      # always said: the C++ default is not assumed
    if o["cell_multiscale"]:
        o.update({"cfar_" + k: v for k, v in detector_options(cfg).items()})
    # The sizes that follow from the sonar go to the C++ chain only when the configuration gives them: left out,
    # it derives them from the first ping (libs/live derive.hpp).
    given = _given(cfg)
    if not c.get("multipath") and not c.get("multipath_static"):
        given.pop("multipath_bearing", None)
    o.update(given)
    if c.get("multipath"):
        m = c["multipath"]
        o.update(multipath_max_excess_range=m["max_excess_range"], multipath_velocity=m["velocity"])
    check_classify_fit(c)
    o["classify_outlier_alpha"] = float(c["outlier_alpha"])      # always said: the C++ default is not assumed
    step_frac = 0.0 if c["max_step_fraction"] is None else float(c["max_step_fraction"])
    if step_frac != classify.MAX_STEP_FRACTION:
        o["classify_max_step_fraction"] = step_frac
    if c.get("multipath_static"):
        o["multipath_static"] = True
    if cfg.get("cuda_graph"):
        o["cuda_graph"] = True
    if c.get("walls"):
        o["classify_walls"] = classify.format_walls_text(c["walls"])
    det = live_detection_rules(c.get("detections"))
    if det["min_mover_cells"] is not None:
        o["classify_min_mover_cells"] = det["min_mover_cells"]
    if cfg.get("dead_channels"):
        o["dead_channels"] = [int(v) for v in cfg["dead_channels"]]
    if cfg.get("sound_speed"):
        o["sound_speed"] = float(cfg["sound_speed"])
    imaging_profile_choice(cfg)                         # refuses what libs/live refuses (D-353)
    ip = {**DEFAULTS["imaging_profile"], **(cfg.get("imaging_profile") or {})}
    if ip != DEFAULTS["imaging_profile"]:               # said only when not the default, so that every other line is as before
        from .elevation import normalise_ssp
        o["imaging_profile"] = ip["mode"]
        if ip["ssp"]:
            ssp = normalise_ssp(ip["ssp"])
            o["imaging_profile_ssp_depth"], o["imaging_profile_ssp_speed"] = list(ssp["depth"]), list(ssp["speed"])
        if ip["water_depth_m"] is not None:
            o["imaging_profile_water_depth_m"] = float(ip["water_depth_m"])
        o["imaging_profile_anchor_local"] = bool(ip["anchor_local"])
        o["imaging_profile_anchor_decay_m"] = float(ip["anchor_decay_m"])
        o["imaging_profile_record_profile"] = bool(ip["record_profile"])
    rm = range_mapping_options(cfg)
    if rm != DEFAULTS["range_mapping"]:                 # sonar-iiql: said only when not the default, so that every other line is as before
        o["range_mapping"] = rm["mode"]
        if rm["water_depth_m"] is not None:
            o["range_mapping_water_depth_m"] = float(rm["water_depth_m"])
        if rm["target_depth_m"] is not None:
            o["range_mapping_target_depth_m"] = float(rm["target_depth_m"])
        if rm["arrival"] != "leading_edge":
            o["range_mapping_arrival"] = rm["arrival"]
        if float(rm["arrival_margin_db"]) != 3.0:
            o["range_mapping_arrival_margin_db"] = float(rm["arrival_margin_db"])
        if rm["bottom"] is not None:
            o.update(range_mapping_bottom_speed=float(rm["bottom"]["speed"]), range_mapping_bottom_density=float(rm["bottom"]["density"]),
                     range_mapping_bottom_attenuation=float(rm["bottom"]["attenuation"]))
        if float(rm["profile_sigma_m_s"]) != 0.0:
            o["range_mapping_profile_sigma_m_s"] = float(rm["profile_sigma_m_s"])
        if rm["depth_interval_m"] is not None:
            o["range_mapping_depth_interval_m"] = [float(v) for v in rm["depth_interval_m"]]
    o.update(environment_options(cfg))                  # D-420: said only when not the default
    if decimate_options(cfg.get("decimate")) is not None:
        o["decimate"] = decimate_options(cfg["decimate"])
    if cfg.get("blanking") is not None:
        o["blanking"] = blanking_options(cfg["blanking"])
    if grating_veto_options(cfg.get("grating_veto")) is not None:
        o["grating_veto"] = grating_veto_options(cfg["grating_veto"])
    if cfg.get("multipath_depth") is not None:          # hook: depth from multipath timing (multipath_depth.py)
        from .multipath_depth import cpp_options as multipath_options
        o["multipath_depth"] = multipath_options(cfg["multipath_depth"])
    if cfg.get("coverage") is not None:                 # hook: the coverage picture (coverage.py)
        from .coverage import chain_options as coverage_options       # refuses a coverage without the site's water depth and bottom
        o["coverage"] = dict(coverage_options(cfg["coverage"]), surface_z=float((cfg.get("elevation") or {}).get("surface_z", 0.0)))
    if cfg.get("elevation") is not None:
        from .elevation import DEFAULTS as EL
        from .elevation import normalise_ssp, profile_options
        e = _merge(EL, cfg["elevation"])
        e["ssp"] = normalise_ssp(e["ssp"])
        o["elevation"] = {"first_deg": float(e["sector_deg"][0]), "last_deg": float(e["sector_deg"][1]), "step_deg": float(e["sector_deg"][2]),
                          "range_window_m": float(e["range_window_m"] or 0.0), "max_detections": int(e["max_detections"]),
                          "first_arrival": e["arrival"] == "first", "first_arrival_db": float(e["first_arrival_db"]),
                          "first_arrival_snr_db": float(e["first_arrival_snr_db"]),
                          "min_quality": float(e["min_quality"]), "ambiguity_db": float(e["ambiguity_db"]),
                          "ambiguity_sigma": float(e["ambiguity_sigma"]), "alternatives_db": float(e["alternatives_db"]),
                          "sector_from_depth": e["sector_from_depth"] is not None,
                          "sector_bounces": float((e["sector_from_depth"] or {}).get("bounces", 1)),
                          "sector_margin": float(np.radians((e["sector_from_depth"] or {}).get("margin_deg", 1.0))),
                          "water_depth_sigma": float(e["water_depth_sigma_m"]),
                          "attitude_arrival": e["attitude_time"] == "arrival",
                          "attitude_rate_sigma": float(np.radians(e["attitude_rate_sigma_deg_s"])),
                          "use_gradient": e["gradient_per_s"] is not None, "gradient": float(e["gradient_per_s"] or 0.0),
                          "ray_arcs": e["ray_method"] == "arcs",
                          "sector_from_rays": e["sector_from_rays"] is not None,
                          "sector_rays_bounces": float((e["sector_from_rays"] or {}).get("bounces", 2)),
                          "sector_rays_margin": float(np.radians((e["sector_from_rays"] or {}).get("margin_deg", 1.0))),
                          "sector_rays_max_depth": float((e["sector_from_rays"] or {}).get("max_depth_m", 500.0)),
                          "multipath_sigma": e["multipath_sigma"] is not None,
                          "multipath_sigma_bounces": float((e["multipath_sigma"] or {}).get("bounces", 2)),
                          "multipath_sigma_max_depth": float((e["multipath_sigma"] or {}).get("max_depth_m", 500.0)),
                          "gradient_sigma": float(e["gradient_sigma_per_s"]),
                          "correct_bearing": bool(e["correct_bearing"]), "depth": bool(e["depth"]), "fold": bool(e["fold"]),
                          "classify": bool(e["classify"]), "classify_sigma": float(e["classify_sigma"]),
                          "water_depth": float(e["water_depth"] or 0.0), "surface_z": float(e["surface_z"]),
                          "ssp_depth": [float(v) for v in (e["ssp"] or {}).get("depth", [])],
                          "ssp_speed": [float(v) for v in (e["ssp"] or {}).get("speed", [])],
                          "roll_sigma": float(np.radians(e["roll_sigma_deg"])), "depth_process_noise": float(e["depth_process_noise"]),
                          "min_row_elements": int(e["min_row_elements"])}
        if e["row_tolerance_m"] is not None:
            o["elevation"]["row_tolerance_m"] = float(e["row_tolerance_m"])
        if e["profile"] is not None:
            po = profile_options(e["profile"])
            _check_profile_ssp(e["ssp"], po)
            o["elevation"]["profile"] = po
    if reference is not None:
        o["sync"] = {k: (bool(reference[k]) if k == "dedicated" else float(reference[k]))
                     for k in ("f_start", "f_stop", "duration", "lead", "tail", "dedicated", "min_quality", "search_time", "tolerance_us",
                               "clip_level") if reference.get(k) is not None}
    return o


CELL_STATISTICS = ("mean", "peak", "multiscale")


def detector_options(cfg: dict, record=None) -> dict:
    """The multiscale detector's options from a (merged) chain configuration, as libs/live DetectorOptions names them."""
    f = cfg["cfar"]
    o = {"false_alarms_per_ping": float(f["false_alarms_per_ping"]), "sidelobe_margin_db": float(f["sidelobe_margin_db"]),
         "sidelobe_floor_db": float(f["sidelobe_floor_db"])}
    if f.get("cell_false_alarms_per_ping") is not None:
        o["cell_false_alarms_per_ping"] = float(f["cell_false_alarms_per_ping"])
    if f.get("hull_false_alarms_per_ping") is not None:
        o["hull_false_alarms_per_ping"] = float(f["hull_false_alarms_per_ping"])
    if f.get("search_factor") is not None:
        o["search_factor"] = float(f["search_factor"])
    if f.get("integrate_cells") is not None:
        o["integrate_cells"] = [int(v) for v in f["integrate_cells"]]
    if f.get("merge_m") is not None:
        o["merge_m"] = float(f["merge_m"])
    hull_span = float(f.get("hull_span_m", 0.0))
    hull_hi = int(f.get("hull_highlights", 5))
    if hull_span > 0.0 or hull_hi != 5:
        o["hull_span_m"] = hull_span
        o["hull_highlights"] = hull_hi
    if f.get("noise_model", "replica") != "replica":
        o["noise_model"] = str(f["noise_model"])        # opt-in (sonar-cl0q): said only when on
    if f.get("background", "mean") != "mean":
        o["background"] = str(f["background"])          # opt-in (sonar-lmxz): said only when on
    tail_span = float(f.get("tail_span_m", 0.0))
    tail_decay = float(f.get("tail_decay_db", 6.0))
    if tail_span > 0.0 or tail_decay != 6.0:
        o["tail_span_m"] = tail_span
        o["tail_decay_db"] = tail_decay
    estimate = chain_range_estimate(cfg)
    if estimate not in RANGE_ESTIMATES:
        raise ValueError(f"chain.cfar.range_estimate: {estimate!r} ({' or '.join(RANGE_ESTIMATES)})")
    o["range_estimate"] = estimate
    if f.get("range_edge_correction") is None and record is not None and record.transmit.waveform.type == core.WaveformType.Cw:
        edge = "off"
    else:
        edge = chain_range_edge(cfg)
    if edge not in RANGE_EDGES:
        raise ValueError(f"chain.cfar.range_edge_correction: {edge!r} ({' or '.join(RANGE_EDGES)})")
    o["range_edge_correction"] = edge
    return o


RANGE_ESTIMATES = ("centroid", "first")        # libs/live detector.hpp parse_range_estimate refuses anything else
RANGE_EDGES = ("off", "pulse")                 # libs/live detector.hpp parse_range_edge the same words


def chain_range_estimate(cfg: dict) -> str:
    """The range estimate a (merged) chain configuration uses: `cfar.range_estimate` when given (not None), else "first"
    with cell_statistic multiscale and "centroid" with mean or peak (D-158; libs/live chain_range_estimate)."""
    estimate = (cfg.get("cfar") or {}).get("range_estimate")
    if estimate is not None:
        return estimate
    return "first" if cfg.get("cell_statistic", DEFAULTS["cell_statistic"]) == "multiscale" else "centroid"


def chain_range_edge(cfg: dict) -> str:
    """The range edge correction a (merged) chain configuration uses: `cfar.range_edge_correction` when given (not None),
    else "pulse" with range_estimate first and doppler sweep_bank off, and "off" otherwise (libs/live chain_range_edge)."""
    edge = (cfg.get("cfar") or {}).get("range_edge_correction")
    if edge is not None:
        return edge
    return "pulse" if chain_range_estimate(cfg) == "first" and not doppler.on(cfg.get("doppler")) else "off"


def chain_range_doppler(cfg: dict, record=None) -> str:
    """The range-Doppler correction a (merged) chain configuration uses: `range_doppler` when given (not None), else
    "full" on LFM and HFM sweeps when neither doppler sweep_bank nor doppler tone is active, and "off" otherwise
    (libs/live chain_range_doppler)."""
    rd = cfg.get("range_doppler")
    if rd is not None:
        return rd
    if doppler.on(cfg.get("doppler")) or doppler.tone_on(cfg.get("doppler")):
        return "off"
    if record is not None and record.transmit.waveform.type not in (core.WaveformType.Lfm, core.WaveformType.Hfm):
        return "off"
    return "full"


def sync_reference(cfg: dict) -> dict | None:
    """The shared reference signal a chain's `sync` section names, or None."""
    sc = cfg.get("sync")
    if not sc:
        return None
    if "reference" in sc:
        ref = sc["reference"]
    else:
        from .sonar import SonarModel
        ref = SonarModel.load(sc["sonar"], sc.get("sonar_overrides")).config["receive"]["reference"]
    # Beside `reference` or `sonar`: min_quality (a burst below it, or clipped, is not used and its board is flagged),
    # search_time (s either side of where a burst is expected; default 2 ms: boards that start further apart need more)
    # and tolerance_us (what the boards must agree within; default a twentieth of a period at the top of the band).
    extra = {k: float(sc[k]) for k in ("min_quality", "search_time", "tolerance_us") if sc.get(k) is not None}
    return dict(ref, **extra) if extra else ref


def program_stage_options(o: dict, record=None, chain_cfg: dict | None = None) -> dict:
    """The opt-in stages of `cpp_chain_options` (`multipath_depth`, `coverage`: flat mappings) as key=value settings of
    build/bin/sonar_live, in place: `<stage>=1` and `<stage>_<name>=value`, lists comma-separated. With `record` (a ping
    or the sonar's template) and the chain's configuration the coverage picture's detection-probability table goes in
    too (`coverage_pd_snr_db`, `coverage_pd_value`: the program cannot make it); without it the program's report says
    that the table is missing."""
    def text(v):
        if isinstance(v, (list, tuple)):
            return ",".join(f"{float(x):.10g}" for x in v)
        return int(v) if isinstance(v, bool) else v
    for stage in ("multipath_depth", "coverage"):
        flat = o.pop(stage, None)
        if flat is None:
            continue
        o[stage] = 1
        o.update({f"{stage}_{k}": text(v) for k, v in flat.items()})
        if stage == "coverage" and record is not None:
            from .coverage import pd_table
            snr, pd = pd_table(record, {k: v for k, v in (chain_cfg or {}).items() if k != "engine"})
            o.update(coverage_pd_snr_db=text(snr), coverage_pd_value=text(pd))
    return o


def _option_text(key: str, v):
    """One value of a key=value option as build/bin/sonar_live reads it (libs/live option_value.hpp): booleans 1 / 0,
    numbers (floats to 10 significant digits), lists comma-separated, words as they are. Anything else is refused here
    rather than written as Python text that the program would misread."""
    if isinstance(v, (bool, np.bool_)):
        return int(bool(v))
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.10g}"
    if isinstance(v, str):
        if not v or any(ch in v for ch in "\n#=") or v.strip() != v:
            raise ValueError(f"{key}: {v!r} cannot be written as a key=value option")
        return v
    if isinstance(v, (list, tuple, np.ndarray)):
        items = [_option_text(key, x) for x in v]
        if any(isinstance(x, str) and "," in x for x in items):
            raise ValueError(f"{key}: {v!r}: a list item holds a comma")
        return ",".join(str(x) for x in items)
    raise ValueError(f"{key}: {v!r} ({type(v).__name__}) is not a value build/bin/sonar_live can read")


def program_options(chain: dict | None, record=None, deploy: dict | None = None) -> dict:
    """A deployment file's chain section as the key=value settings of build/bin/sonar_live: the ONE mapping that
    `tools/sonar_live.py --export-template` (the printed command) and `tools/build_from_spec.py` (chain.options) write.
    `record`: the sonar's template, for the coverage picture's detection-probability table. `deploy`: the whole
    deployment file, for the settings of the program around the chain (`source`: the board stream and decimation in
    the receiver; `nav`; `output.report_udp_max_bytes`). Returns {key: text or int}, every value as the program
    reads it (`_option_text`); nested sections are flattened to the keys libs/live options.cpp knows."""
    chain = chain or {}
    deploy = deploy or {}
    src = deploy.get("source") or {}
    o = cpp_chain_options(chain, sync_reference(chain))
    program_stage_options(o, record, chain)               # multipath_depth, coverage (with its detection-probability table)
    out = {}
    sync = o.pop("sync", None)
    out["look"] = "boresight" if o.pop("look_boresight", False) else ("starboard" if o.pop("starboard") else "port")
    o.pop("starboard", None)
    out["window"] = "hann" if o.pop("hann") else "rect"
    # Sizes the deployment file leaves out are not given either: the program derives them (derive.hpp).
    if "tracker_bearing_sigma" in o:
        out["tracker_bearing_sigma_deg"] = float(np.degrees(o.pop("tracker_bearing_sigma")))
    if "multipath_bearing" in o:
        out["multipath_bearing_deg"] = float(np.degrees(o.pop("multipath_bearing")))
    if "classify_max_fit_rms_bearing" in o:
        out["classify_max_fit_rms_bearing_deg"] = float(np.degrees(o.pop("classify_max_fit_rms_bearing")))
    # How a range cell is tested, always said: the program's own default is not assumed.
    multiscale = o.pop("cell_multiscale", False)
    out["cell_statistic"] = "peak" if o.pop("cell_peak", False) else ("multiscale" if multiscale else "mean")
    el = o.pop("elevation", None)
    blanking = o.pop("blanking", None)
    grating_veto = o.pop("grating_veto", None)
    dec = o.pop("decimate", None)
    out.update(o)
    if el is not None:
        # Stacked rows: elevation=1 and one elevation_<key> per setting (docs/CONFIGURATION.md).
        el = dict(el)
        out["elevation"] = 1
        for name in ("roll_sigma", "sector_margin", "sector_rays_margin"):
            el[f"{name}_deg"] = float(np.degrees(el.pop(name)))
        el["attitude_rate_sigma_deg_s"] = float(np.degrees(el.pop("attitude_rate_sigma")))
        for key in ("ssp_depth", "ssp_speed"):
            if not el.get(key):
                el.pop(key, None)
        profile = el.pop("profile", None)
        out.update({f"elevation_{k}": v for k, v in el.items()})
        if profile is not None:
            out["elevation_profile"] = 1
            out.update({f"elevation_profile_{k}": v for k, v in profile.items()})
    if sync:
        out["sync"] = 1
        out.update({f"sync_{k}": v for k, v in sync.items()})
    if blanking is not None:
        out["blanking"] = 1
        out.update({f"blanking_{k}": v for k, v in blanking.items()})
    if grating_veto is not None:
        out["grating_veto"] = 1
        out.update({f"grating_veto_{k}": v for k, v in grating_veto.items()})
    # Decimate first: in the receiver (source.decimate: the recording holds decimated pings) or in the chain
    # (chain.decimate: the recording holds raw pings).
    streaming = decimate_options(src.get("decimate"))
    if streaming is not None or dec is not None:
        out["decimate"] = 1
        out["decimate_streaming"] = int(streaming is not None)
        out.update({f"decimate_{k}": v for k, v in (streaming if streaming is not None else dec).items()})
    # The program around the chain: the board stream's word, socket and queue; when to give up; where to listen.
    for key, option in (("sample_bytes", "stream_sample_bytes"), ("buffer_bytes", "stream_buffer_bytes"), ("queue_mb", "stream_queue_mb"),
                        ("timeout", "idle_seconds"), ("host", "bind")):
        if src.get(key) is not None:
            out[option] = src[key]
    # Per-board streams (sonar-6f9): merged before the assembler, with the same keys (sources/board_merge.py).
    if src.get("boards") is not None:
        from .sources.board_merge import CHANNEL_KEYS, OPTION_KEYS, align_by_tx_mark_option
        boards = dict(src["boards"] or {})
        _refuse_unknown(boards, OPTION_KEYS, "source.boards.")
        align_tx = align_by_tx_mark_option(boards.get("align_by_tx_mark"), boards.get("align"), "source.boards.")
        out["stream_boards"] = 1
        if boards.get("channels") is not None:
            for k, c in enumerate(boards["channels"]):
                _refuse_unknown(c, CHANNEL_KEYS, f"source.boards.channels[{k}].")
            out["stream_board_channels"] = ",".join(f"{int(c['id'])}:{int(c['first'])}:{int(c['count'])}" for c in boards["channels"])
        for key in ("reference", "missing", "wait_s"):
            if boards.get(key) is not None:
                out[f"stream_board_{key}"] = boards[key]
        if boards.get("clock_ppm"):
            out["stream_board_ppm"] = ",".join(f"{int(k)}:{float(v)!r}" for k, v in boards["clock_ppm"].items())
        if boards.get("align_by_tx_mark") is not None or boards.get("align") is not None:
            out["stream_board_align_by_tx_mark"] = int(align_tx)
    # The boards' clocks (sonar-ubg): a configured rate error, and the estimate from arrival times (source.clock).
    from .sources.flank_stream import clock_scale_range_option, lead_seconds_option
    scale_range = clock_scale_range_option(src.get("clock_scale_range"), src.get("clock"), "source.")
    if src.get("clock_scale_range") is not None or (isinstance(src.get("clock"), dict) and "scale_range" in src["clock"]):
        out["stream_clock_scale_range"] = int(scale_range)
    if src.get("min_lead_s") is not None:
        out["stream_min_lead_s"] = lead_seconds_option(src["min_lead_s"], "source.min_lead_s")
    if src.get("clock_ppm") is not None:
        out["stream_clock_ppm"] = float(src["clock_ppm"])
    if src.get("clock") is not None:
        from .sources.board_merge import CLOCK_KEYS
        clock = dict(src["clock"] or {})
        _refuse_unknown(clock, CLOCK_KEYS, "source.clock.")
        clock.pop("scale_range", None)
        out["stream_clock_estimate"] = 1
        out.update({f"stream_clock_{k}": v for k, v in clock.items()})
    if (deploy.get("output") or {}).get("report_udp_max_bytes") is not None:
        out["report_udp_max_bytes"] = int(deploy["output"]["report_udp_max_bytes"])
    nav = deploy.get("nav") or {}
    check_nav_keys(nav)
    water = nav.get("water_depth") or {}
    if water.get("source") == "altitude":
        out["nav_water_depth_from_altitude"] = 1
        out.update({f"nav_{k}": v for k, v in dict(WATER_DEPTH_DEFAULTS, **water).items() if k != "source"})
    for key in ("keep_s", "surface_z", "profile_step_m", "history_margin_s", "lever_arm_m", "mount_rpy_deg"):
        if nav.get(key) is not None:
            out[f"nav_{key}"] = nav[key]
    if nav.get("estimate_rates") is not None:
        if not isinstance(nav["estimate_rates"], (bool, np.bool_)):
            raise ValueError(f"nav.estimate_rates: {nav['estimate_rates']!r}: true or false")
        out["nav_estimate_rates"] = int(bool(nav["estimate_rates"]))
    return {k: _option_text(k, v) for k, v in out.items()}


NAV_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "vx", "vy", "vz", "sound_speed", "water_depth", "altitude", "bottom_lock",
              "roll_sigma", "pitch_sigma", "yaw_sigma", "position_sigma", "velocity_sigma", "depth_sigma", "altitude_sigma",
              "water_depth_sigma", "sound_speed_sigma")
_F = {k: i for i, k in enumerate(NAV_FIELDS)}
_WATER = slice(len(NAV_FIELDS), len(NAV_FIELDS) + 4)       # a fix's row: NAV_FIELDS, the water depth from altitude (4),
_VELOCITY = len(NAV_FIELDS) + 4                             # 1.0 when vx, vy and vz were all sent as finite numbers,
_UNIT_RPY = slice(len(NAV_FIELDS) + 5, len(NAV_FIELDS) + 8) # unit (roll, pitch, yaw) before mount_rpy,
_RATES_GIVEN = len(NAV_FIELDS) + 8                          # and 1.0 when body angular rates were explicitly sent
_NAV_DEG = 3.14159265358979323846 / 180.0
WATER_DEPTH_DEFAULTS = {            # nav.water_depth in a deployment file
    "source": "datagram",           # "altitude": vehicle depth + the Doppler log's altitude above the bottom
    "dvl_offset_m": 0.0,            # the log's transducer below the navigation reference point, m
    "altitude_sigma_m": 0.0,        # used when a fix carries no "altitude_sigma" (datasheet; unconfirmed)
    "depth_sigma_m": 0.0,           # used when a fix carries no "depth_sigma" (datasheet; unconfirmed)
    "hold_s": 60.0,                 # without bottom lock the last value is held this long, then the depth is unknown
    "hold_sigma_m_per_s": 0.0,      # its sigma grows by this per second held
    "hold_sigma_m_per_m": 0.05,     # and by this per metre travelled (a bottom slope not ruled out; an assumption)
    "max_altitude_m": 0.0,          # an altitude above this is not believed (0: no limit)
}


def _lever_velocity_ned(r, lever_arm, omega_body) -> tuple[float, float, float]:
    """(R_ned_body * omega_body) x (R_ned_body * lever_arm), summed in the C++ order (sonar-0ca)."""
    dx = r[0, 0] * lever_arm[0] + r[0, 1] * lever_arm[1] + r[0, 2] * lever_arm[2]
    dy = r[1, 0] * lever_arm[0] + r[1, 1] * lever_arm[1] + r[1, 2] * lever_arm[2]
    dz = r[2, 0] * lever_arm[0] + r[2, 1] * lever_arm[1] + r[2, 2] * lever_arm[2]
    ox = r[0, 0] * omega_body[0] + r[0, 1] * omega_body[1] + r[0, 2] * omega_body[2]
    oy = r[1, 0] * omega_body[0] + r[1, 1] * omega_body[1] + r[1, 2] * omega_body[2]
    oz = r[2, 0] * omega_body[0] + r[2, 1] * omega_body[1] + r[2, 2] * omega_body[2]
    return (oy * dz - oz * dy, oz * dx - ox * dz, ox * dy - oy * dx)


def _estimated_omega_body(fixes, j: int) -> tuple[float, float, float]:
    """SO(3) finite-difference body angular rate (wx, wy, wz) at fix `j` from adjacent fixes' unit attitudes."""
    n = len(fixes)
    if n < 2:
        return (0.0, 0.0, 0.0)
    ja = j - 1 if j > 0 else 0
    jb = j + 1 if j + 1 < n else n - 1
    dt_ns = int(fixes[jb][0]) - int(fixes[ja][0])
    if dt_ns <= 0:
        return (0.0, 0.0, 0.0)
    dt = float(dt_ns) * 1e-9
    ra = np.asarray(core.rotation_ned(float(fixes[ja][1][_UNIT_RPY.start]),
                                      float(fixes[ja][1][_UNIT_RPY.start + 1]),
                                      float(fixes[ja][1][_UNIT_RPY.start + 2])))
    rb = np.asarray(core.rotation_ned(float(fixes[jb][1][_UNIT_RPY.start]),
                                      float(fixes[jb][1][_UNIT_RPY.start + 1]),
                                      float(fixes[jb][1][_UNIT_RPY.start + 2])))
    dr = [[ra[0, p] * rb[0, q] + ra[1, p] * rb[1, q] + ra[2, p] * rb[2, q] for q in range(3)] for p in range(3)]
    cos_a = min(max(0.5 * (dr[0][0] + dr[1][1] + dr[2][2] - 1.0), -1.0), 1.0)
    angle = float(np.arccos(cos_a))
    scale = (0.5 if angle < 1e-7 else 0.5 * angle / float(np.sin(angle))) / dt
    return (scale * (dr[2][1] - dr[1][2]), scale * (dr[0][2] - dr[2][0]), scale * (dr[1][0] - dr[0][1]))


def nav_to_array(row, lever_arm=(0.0, 0.0, 0.0), mount=None, omega_body=None) -> None:
    """The navigation unit's pose -> the array's, in place (sonar-3rv, sonar-0ca; libs/live udp_source.hpp nav_to_array is the same):
        position <- position + R(rpy) lever_arm,
        velocity <- velocity + (R(rpy) omega_body) x (R(rpy) lever_arm)   (when lever_arm != 0 and omega_body != 0),
        rpy      <- the Eq. 2 angles of R(rpy) R_mount,
    R the body-to-NED rotation of ASASIN Eq. 2 (core.rotation_ned). Zero lever arm and no mount: nothing is touched."""
    lever = any(float(q) != 0.0 for q in lever_arm)
    if not lever and mount is None:
        return
    r = np.asarray(core.rotation_ned(float(row[3]), float(row[4]), float(row[5])))
    if lever:
        for i in range(3):                     # summed in the C++ order (Mat3 * Vec3)
            row[i] += r[i, 0] * lever_arm[0] + r[i, 1] * lever_arm[1] + r[i, 2] * lever_arm[2]
        if omega_body is not None and any(float(w) != 0.0 for w in omega_body):
            dv = _lever_velocity_ned(r, lever_arm, omega_body)
            row[6] += dv[0]
            row[7] += dv[1]
            row[8] += dv[2]
    if mount is not None:
        m = [[r[i, 0] * mount[0][j] + r[i, 1] * mount[1][j] + r[i, 2] * mount[2][j] for j in range(3)] for i in range(3)]
        row[3] = np.arctan2(m[2][1], m[2][2])
        row[4] = -np.arcsin(min(max(m[2][0], -1.0), 1.0))
        row[5] = np.arctan2(m[1][0], m[0][0])


def _three(key: str, v) -> tuple:
    try:
        q = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise ValueError(f"nav.{key}: three numbers, got {v!r}") from None
    if len(q) != 3 or not all(np.isfinite(q)):
        raise ValueError(f"nav.{key}: three finite numbers, got {v!r}")
    return q


NAV_KEYS = ("port", "host", "static", "water_depth", "keep_s", "surface_z", "profile_step_m", "history_margin_s", "lever_arm_m",
            "mount_rpy_deg", "estimate_rates")


def check_nav_keys(nav: dict) -> None:
    """The `nav` section of a deployment file: a key NavListener does not take is refused by name, with the nearest
    (as NavigationCpp refuses one, sonar-1rf); before, it was passed over."""
    _refuse_unknown(nav, NAV_KEYS, "nav.")
    if nav.get("estimate_rates") is not None and not isinstance(nav["estimate_rates"], (bool, np.bool_)):
        raise ValueError(f"nav.estimate_rates: {nav['estimate_rates']!r}: true or false")
    if isinstance(nav.get("water_depth"), dict):
        _refuse_unknown(nav["water_depth"], WATER_DEPTH_DEFAULTS, "nav.water_depth.")


class NavListener:
    """The vehicle's navigation, received as JSON datagrams on a UDP port, one fix each:
        {"time_ns": ..., "x": north m, "y": east m, "z": down m, "roll": rad, "pitch": rad, "yaw": rad,
         "vx": ..., "vy": ..., "vz": ...}                                   (velocity over ground, m/s)
    and, where the vehicle has them (an inertial unit with a Doppler log does; all optional):
        body angular rates "wx", "wy", "wz" (rad/s; or "roll_rate_deg_s", "pitch_rate_deg_s", "yaw_rate_deg_s"),
        "sound_speed" (m/s at the vehicle), "altitude" (m above the bottom), "bottom_lock" (0 | 1; absent:
        locked when the altitude is a positive number), "water_depth" (m, when the vehicle works it out itself),
        and one-sigma uncertainties "roll_sigma", "pitch_sigma", "yaw_sigma" (rad), "position_sigma" (m),
        "velocity_sigma" (m/s), "depth_sigma", "altitude_sigma", "water_depth_sigma" (m), "sound_speed_sigma" (m/s).
    tools/nav_adapter.py turns a vendor's stream into these. `at(time_ns)` gives the pose at a ping's
    transmit time, interpolated between the two fixes around it (held from the nearest one outside
    them). A fixed pose can be given instead for a bench or a moored array.

    `water_depth` (WATER_DEPTH_DEFAULTS): with source "altitude" the water depth is the vehicle's depth
    plus the log's altitude, with its uncertainty, held with a growing uncertainty when bottom lock is
    lost. Fixes are kept for `keep_s` seconds: a ping is processed after its receive window has closed,
    and the attitude history of that window must still be there. The C++ counterpart is libs/live
    `Navigation`.

    `lever_arm_m` (m, the unit's body axes: forward, starboard, down) and `mount_rpy_deg` (roll, pitch, yaw in
    degrees, ASASIN Eq. 2 order, of the array's axes against the unit's): the surveyed offset from the navigation
    unit to the array's reference point (the sonar file's body origin). Each fix, `static` included, is moved to the
    array as it arrives (`nav_to_array`), including `v_array = v_nav + (R * omega_body) x (R * lever_arm_m)` when body
    angular rates are sent (or estimated from adjacent fixes' attitudes when `estimate_rates=True`; sonar-0ca)."""

    def __init__(self, port: int | None = None, host: str = "0.0.0.0", static: dict | None = None, keep: int | None = None,
                 water_depth: dict | None = None, keep_s: float = 120.0, surface_z: float = 0.0, profile_step_m: float = 0.5,
                 history_margin_s: float = 2.0, lever_arm_m=None, mount_rpy_deg=None, estimate_rates: bool = False):
        import collections
        import threading
        if not isinstance(estimate_rates, (bool, np.bool_)):
            raise ValueError(f"nav.estimate_rates: {estimate_rates!r}: true or false")
        self._fixes = collections.deque(maxlen=keep or 200000)
        self._samples = collections.deque(maxlen=2000)       # (time_ns, x, y, z, sound speed) for the profile, since the last ping
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.socket = None
        self.keep_ns = int(keep_s * 1e9)
        self.surface_z = float(surface_z)
        self.profile_step_m = float(profile_step_m)
        self.history_margin_ns = int(history_margin_s * 1e9)   # a ping's attitude history reaches this far either side of its window
        self.lever_arm = _three("lever_arm_m", lever_arm_m) if lever_arm_m is not None else (0.0, 0.0, 0.0)
        self._has_lever_arm = any(q != 0.0 for q in self.lever_arm)
        self.estimate_rates = bool(estimate_rates)
        mount = _three("mount_rpy_deg", mount_rpy_deg) if mount_rpy_deg is not None else (0.0, 0.0, 0.0)
        # The mount as C++ builds it (degrees to radians by the same factor, then rotation_ned); None when it is zero.
        self.mount = (np.asarray(core.rotation_ned(mount[0] * _NAV_DEG, mount[1] * _NAV_DEG, mount[2] * _NAV_DEG))
                      if any(q != 0.0 for q in mount) else None)
        self._water = None
        if water_depth:
            _refuse_unknown(water_depth, WATER_DEPTH_DEFAULTS, "nav.water_depth.")   # whatever its source (sonar-1rf)
        if water_depth and water_depth.get("source", "datagram") == "altitude":
            w = dict(WATER_DEPTH_DEFAULTS, **water_depth)
            w.pop("source")
            self._water = core.WaterDepthTracker(dict(w, from_altitude=True))
        if static is not None:
            # A fixed pose (a bench, a moored array) is at rest unless it says otherwise: its velocity is given, zero.
            fixed = {"vx": 0.0, "vy": 0.0, "vz": 0.0}
            fixed.update(static)
            self.push(dict(fixed, time_ns=0))
        if port is not None:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.bind((host, port))
            self.socket.settimeout(0.2)
            self.port = self.socket.getsockname()[1]
            threading.Thread(target=self._listen, daemon=True).start()

    @classmethod
    def from_config(cls, nav: dict) -> "NavListener":
        """From the `nav` section of a deployment file."""
        check_nav_keys(nav)
        return cls(**{k: nav[k] for k in NAV_KEYS if nav.get(k) is not None})

    def _listen(self) -> None:
        while not self._stop.is_set():
            try:
                self.push(json.loads(self.socket.recv(65535)))     # any datagram, whole
            except socket.timeout:
                continue
            except (OSError, ValueError, KeyError, TypeError):
                continue                       # a bad datagram is dropped, not fatal

    def push(self, fix: dict) -> None:
        def number(key, default):
            v = fix.get(key)
            return default if v is None else float(v)
        row = np.array([number(k, 0.0 if i < 9 else float("nan")) for i, k in enumerate(NAV_FIELDS)]
                       + [float("nan")] * 4 + [1.0, 0.0, 0.0, 0.0, 0.0])
        # A velocity component not sent, or not a finite number, is 0 as before; the fix is marked (velocity_given, sonar-8is).
        for i in (6, 7, 8):
            if fix.get(NAV_FIELDS[i]) is None or not np.isfinite(row[i]):
                row[i], row[_VELOCITY] = 0.0, 0.0
        omega = [0.0, 0.0, 0.0]
        rates_given = False
        for axis, (rad_key, deg_key) in enumerate((("wx", "roll_rate_deg_s"), ("wy", "pitch_rate_deg_s"), ("wz", "yaw_rate_deg_s"))):
            vr = fix.get(rad_key)
            vd = fix.get(deg_key)
            if vr is not None and not isinstance(vr, bool) and np.isfinite(float(vr)):
                omega[axis] = float(vr)
                rates_given = True
            elif vd is not None and not isinstance(vd, bool) and np.isfinite(float(vd)):
                omega[axis] = float(vd) * _NAV_DEG
                rates_given = True
        row[_UNIT_RPY] = row[3:6]
        row[_RATES_GIVEN] = 1.0 if rates_given else 0.0
        time_ns = int(fix["time_ns"])
        if self._water is not None:
            lock = True if np.isnan(row[_F["bottom_lock"]]) else bool(row[_F["bottom_lock"]])
            row[_WATER] = self._water.update(time_ns, row[0], row[1], row[2] - self.surface_z, row[_F["altitude"]], lock,
                                                       row[_F["altitude_sigma"]], row[_F["depth_sigma"]])
        unit = (float(row[0]), float(row[1]), float(row[2]))   # the unit's own position: the (depth, sound speed) samples
        nav_to_array(row, self.lever_arm, self.mount, omega if rates_given else None)   # the pose kept is the array's (sonar-3rv, sonar-0ca)
        with self._lock:
            self._fixes.append((time_ns, row))
            while len(self._fixes) > 1 and self._fixes[0][0] < time_ns - self.keep_ns:
                self._fixes.popleft()
            c = row[_F["sound_speed"]]
            if np.isfinite(c) and c > 0.0 and (not self._samples or abs(unit[2] - self._samples[-1][3]) >= self.profile_step_m):
                self._samples.append((time_ns, *unit, c))

    def _row_with_estimated_rate(self, fixes, j: int):
        row = fixes[j][1]
        if not self.estimate_rates or not self._has_lever_arm or row[_RATES_GIVEN] or len(fixes) < 2:
            return row
        omega = _estimated_omega_body(fixes, j)
        if not any(w != 0.0 for w in omega):
            return row
        out = row.copy()
        rj = np.asarray(core.rotation_ned(float(out[_UNIT_RPY.start]), float(out[_UNIT_RPY.start + 1]), float(out[_UNIT_RPY.start + 2])))
        dv = _lever_velocity_ned(rj, self.lever_arm, omega)
        out[6] += dv[0]
        out[7] += dv[1]
        out[8] += dv[2]
        return out

    def _around(self, time_ns: int):
        """(the fixes, the index of the first at or after `time_ns`), or None before any fix has arrived."""
        with self._lock:
            fixes = list(self._fixes)
        if not fixes:
            return None
        times = np.array([f[0] for f in fixes], dtype=np.int64)
        return fixes, int(np.searchsorted(times, time_ns))

    @staticmethod
    def _given(fixes, i) -> bool:
        if i == 0 or i == len(fixes) or len(fixes) == 1:
            return bool(fixes[min(i, len(fixes) - 1)][1][_VELOCITY])
        return bool(fixes[i - 1][1][_VELOCITY] and fixes[i][1][_VELOCITY])

    def _pose(self, fixes, i, time_ns: int):
        if i == 0 or i == len(fixes) or len(fixes) == 1:
            row = self._row_with_estimated_rate(fixes, min(i, len(fixes) - 1))
        else:
            r0 = self._row_with_estimated_rate(fixes, i - 1)
            r1 = self._row_with_estimated_rate(fixes, i)
            t0, t1 = np.int64(fixes[i - 1][0]), np.int64(fixes[i][0])
            w = (time_ns - t0) / max(t1 - t0, 1)
            row = (1.0 - w) * r0 + w * r1
            # Angles go the short way round.
            row[3:6] = r0[3:6] + w * np.angle(np.exp(1j * (r1[3:6] - r0[3:6])))
        return row[0:3], row[3:6], row[6:9]

    def velocity_given(self, time_ns: int) -> bool:
        """Whether the pose `at(time_ns)` has a velocity over ground from navigation: every fix it comes from (the two
        around the time, or the one it is held from) sent vx, vy and vz as finite numbers. Without it the velocity is
        zero there and the backprojection does not follow the array's own motion over the round trip (-24 m at
        12 km; sonar-2hz, sonar-8is). False before any fix. The C++ counterpart: libs/live Navigation::velocity_given."""
        got = self._around(time_ns)
        return False if got is None else self._given(*got)

    def at(self, time_ns: int):
        """(position [3], rpy [3], velocity [3]) at `time_ns`, or None before any fix has arrived."""
        got = self._around(time_ns)
        return None if got is None else self._pose(*got, time_ns)

    def at_with_velocity(self, time_ns: int):
        """(`at(time_ns)`, `velocity_given(time_ns)`) from one snapshot of the fixes (a fix arriving between two calls
        cannot make them disagree), or None before any fix has arrived."""
        got = self._around(time_ns)
        return None if got is None else (self._pose(*got, time_ns), self._given(*got))

    def _nearest(self, time_ns: int):
        with self._lock:
            fixes = list(self._fixes)
        return min(fixes, key=lambda f: abs(f[0] - time_ns))[1] if fixes else None

    def extras(self, time_ns: int):
        """(sound speed, water depth) of the fix nearest `time_ns`; NaN where navigation does not send one
        (the water depth is the one sent, else the one from altitude + depth when that is configured)."""
        row = self._nearest(time_ns)
        if row is None:
            return float("nan"), float("nan")
        water = row[_F["water_depth"]]
        if not (np.isfinite(water) and water > 0.0):
            water = row[len(NAV_FIELDS)]
        return float(row[_F["sound_speed"]]), float(water)

    def facts(self, time_ns: int) -> dict:
        """What goes into a ping's record under metadata.extra_json "nav": the uncertainties the nearest fix
        carried, whether the sound speed is a measurement, how the water depth was got, and the
        (seconds after the transmit, x, y, z, sound speed) samples taken since the last ping (they are handed
        out once)."""
        row = self._nearest(time_ns)
        out = {}
        if row is None:
            return out
        if np.isfinite(row[_F["sound_speed"]]) and row[_F["sound_speed"]] > 0.0:
            out["sound_speed_measured"] = 1
        water = row[_F["water_depth"]]
        if np.isfinite(water) and water > 0.0:
            if np.isfinite(row[_F["water_depth_sigma"]]):
                out["water_depth_sigma_m"] = float(row[_F["water_depth_sigma"]])
        elif np.isfinite(row[len(NAV_FIELDS)]):
            out["water_depth_sigma_m"] = float(row[len(NAV_FIELDS) + 1])
            out["water_depth_held_s"] = float(row[len(NAV_FIELDS) + 3]) if row[len(NAV_FIELDS) + 2] else 0.0
        for key in ("roll_sigma", "pitch_sigma", "yaw_sigma", "position_sigma", "velocity_sigma", "depth_sigma", "altitude_sigma",
                    "sound_speed_sigma"):
            if np.isfinite(row[_F[key]]):
                out[key] = float(row[_F[key]])
        with self._lock:
            samples = list(self._samples)
            self._samples.clear()
        if samples:
            out["sound_speed_samples"] = [[round((t - time_ns) * 1e-9, 6), round(x, 3), round(y, 3), round(z, 3), round(c, 4)]
                                          for t, x, y, z, c in samples]
        return out

    def history(self, first_ns: int, last_ns: int, margin_ns: int | None = None):
        """The fixes from `margin_ns` (default: `history_margin_s`) before `first_ns` to as long after `last_ns`: [(time_ns, row)]."""
        margin_ns = self.history_margin_ns if margin_ns is None else margin_ns
        with self._lock:
            fixes = list(self._fixes)
        return [(fixes[j][0], self._row_with_estimated_rate(fixes, j))
                for j in range(len(fixes)) if first_ns - margin_ns <= fixes[j][0] <= last_ns + margin_ns]

    def close(self) -> None:
        self._stop.set()
        if self.socket:
            self.socket.close()


def apply_pose(record, position, rpy, velocity=(0.0, 0.0, 0.0)) -> None:
    """Put the vehicle's pose into a record (both the projector's and the array's)."""
    g = record.geometry
    for name in ("tx_pose", "rx_pose"):
        pose = getattr(g, name)
        pose.position, pose.rpy, pose.velocity = (tuple(float(v) for v in a) for a in (position, rpy, velocity))
        setattr(g, name, pose)
    record.geometry = g


def apply_history(record, fixes, surface_z: float = 0.0) -> None:
    """Put navigation fixes [(time_ns, row)] around a ping into the record as its attitude history
    (navigation.ins, times in seconds after the transmit): what `elevation.attitude_time: arrival`
    reads, and what a replay of the recording then has too. Fixes that carry them also leave the
    vehicle's depth (navigation.depth) and the Doppler log's altitude and velocity over ground in the
    vehicle's axes (navigation.dvl; altitude NaN without bottom lock)."""
    out, depth, dvl = [], [], []
    for time_ns, row in fixes:
        a = core.InsSample()
        a.t = (time_ns - record.transmit.time_ns) * 1e-9
        a.position, a.rpy, a.velocity = (tuple(float(v) for v in row[k:k + 3]) for k in (0, 3, 6))
        out.append(a)
        if len(row) <= 11:
            continue
        d = core.DepthSample()
        d.t, d.depth = a.t, float(row[2] - surface_z)
        depth.append(d)
        altitude, lock = row[_F["altitude"]], row[_F["bottom_lock"]]
        if np.isfinite(altitude) or not np.isnan(lock):
            q = core.DvlSample()
            q.t = a.t
            q.velocity_body = tuple(float(v) for v in np.asarray(core.rotation_ned(*a.rpy)).T @ row[6:9])
            q.altitude = float(altitude) if (np.isnan(lock) or lock != 0.0) and np.isfinite(altitude) and altitude > 0.0 else float("nan")
            dvl.append(q)
    nav = record.navigation
    nav.ins = out
    if depth:
        nav.depth = depth
    if dvl:
        nav.dvl = dvl
    record.navigation = nav


def apply_nav_facts(record, facts: dict) -> None:
    """What navigation said about its own numbers for this ping, into the record (metadata.extra_json "nav")."""
    if not facts:
        return
    m = record.metadata
    extra = json.loads(m.extra_json or "{}")
    extra["nav"] = facts
    m.extra_json = json.dumps(extra)
    record.metadata = m


def nav_facts(record) -> dict:
    try:
        return json.loads(record.metadata.extra_json or "{}").get("nav") or {}
    except ValueError:
        return {}


def decimated_sync(record) -> dict | None:
    """The clock facts a record carries when the decimate-first stage has synchronised its boards."""
    try:
        d = json.loads(record.metadata.extra_json or "{}").get("decimated") or {}
    except ValueError:
        return None
    boards = record.metadata.boards
    if "sync_residual_us" not in d or not boards or not all(b.synchronised for b in boards):
        return None
    out = {"ok": bool(d["sync_ok"]), "worst_residual_us": float(d["sync_residual_us"]),
           "offsets_us": [float(b.clock_offset * 1e6) for b in boards], "drift_ppm": [float(b.clock_drift_ppm) for b in boards]}
    flagged = _flag_list((d.get("sync_flagged") or [[]])[0])
    if flagged:
        out["flagged"] = flagged
    return out


def blanking_options(blanking) -> dict | None:
    """`chain.blanking` checked: {recovery_s, taper_s, mode}."""
    if blanking is None or blanking is False:
        return None
    b = dict({"recovery_s": 0.0, "taper_s": 0.0, "mode": "zero"}, **({} if blanking is True else blanking))
    if set(b) - {"recovery_s", "taper_s", "mode"} or b["mode"] not in ("zero", "ignore"):
        raise ValueError("blanking: {recovery_s, taper_s, mode: zero | ignore}")
    return {"recovery_s": float(b["recovery_s"]), "taper_s": float(b["taper_s"]), "mode": b["mode"]}


def _flag_list(flagged) -> list:
    """Boards timed from one reference burst (their number) or not at all (-number - 1), as the report lists them."""
    return [int(b) if f == 1 else -int(b) - 1 for b, f in enumerate(flagged) if f]


DECIMATE_KEYS = ("f_low", "f_high", "band_margin", "output_rate", "oversample", "ripple_db", "stopband_db", "taps")


def decimate_options(decimate) -> dict | None:
    """`decimate` of a deployment file ({} or True: every default) as the options of the stage (libs/live decimate.hpp)."""
    if decimate is None or decimate is False:
        return None
    d = {} if decimate is True else dict(decimate)
    if d.pop("enabled", True) is False:
        return None
    d.pop("reference", None)
    _refuse_unknown(d, DECIMATE_KEYS + ("blank_until_s", "blank_taper_s"), "decimate.")
    return {k: v for k, v in d.items() if v is not None}


def apply_environment(record, sound_speed=float("nan"), water_depth=float("nan")) -> None:
    """The vehicle's own sound speed and the water depth it reports, into the record."""
    e = record.environment
    if np.isfinite(sound_speed) and sound_speed > 0.0:
        e.sound_speed = float(sound_speed)
    if np.isfinite(water_depth) and water_depth > 0.0:
        e.water_depth = float(water_depth)
    record.environment = e


def _positive(v):
    """A depth that is a finite number above 0, else None (sonar-iiql: the bed's sources, as libs/live chain.cpp tests them)."""
    if v is None:
        return None
    v = float(v)
    return v if np.isfinite(v) and v > 0.0 else None


def range_mapping_options(cfg: dict) -> dict:
    """The (merged) chain's `range_mapping` section, checked (sonar-iiql; libs/live RangeMapper refuses the same)."""
    rm = cfg.get("range_mapping")
    if rm is None:
        rm = {}
    if not isinstance(rm, dict):
        raise ValueError(f"chain.range_mapping: {rm!r} (a section: mode, water_depth_m, target_depth_m, depth_interval_m)")
    rm = {**DEFAULTS["range_mapping"], **rm}
    if rm["mode"] not in ("auto", "flat"):
        raise ValueError(f"chain.range_mapping.mode: {rm['mode']!r} (auto or flat)")
    wd = rm["water_depth_m"]
    if wd is not None and _positive(wd) is None:
        raise ValueError(f"chain.range_mapping.water_depth_m: {wd!r} (metres above 0; None: elevation.water_depth, the record's, coverage.water_depth_m)")
    td = rm["target_depth_m"]
    if td is not None and not (np.isfinite(float(td)) and float(td) >= 0.0):
        raise ValueError(f"chain.range_mapping.target_depth_m: {td!r} (metres, 0 or more; None: the array's depth)")
    di = rm["depth_interval_m"]
    if di is not None and not (isinstance(di, (list, tuple)) and len(di) == 2 and all(v is not None and np.isfinite(float(v)) for v in di)
                               and 0.0 <= float(di[0]) <= float(di[1])):
        raise ValueError(f"chain.range_mapping.depth_interval_m: {di!r} ([lo, hi] metres, 0 <= lo <= hi; None: the surface to the bed)")
    am = rm["arrival_margin_db"]
    if am is None or not (np.isfinite(float(am)) and float(am) >= 0.0):
        raise ValueError(f"chain.range_mapping.arrival_margin_db: {am!r} (dB, 0 or more)")
    if rm["arrival"] not in ("leading_edge", "first"):
        raise ValueError(f"chain.range_mapping.arrival: {rm['arrival']!r} (leading_edge or first)")
    b = rm["bottom"]
    if b is not None and not (isinstance(b, dict) and set(b) == {"speed", "density", "attenuation"}
                              and all(np.isfinite(float(b[k])) and float(b[k]) >= 0.0 for k in b) and float(b["speed"]) > 0.0):
        raise ValueError(f"chain.range_mapping.bottom: {b!r} ({{speed m/s, density re water, attenuation dB/wavelength}}, or None: no bottom loss)")
    ps = rm["profile_sigma_m_s"]
    if ps is None or not (np.isfinite(float(ps)) and float(ps) >= 0.0):
        raise ValueError(f"chain.range_mapping.profile_sigma_m_s: {ps!r} (m/s, 0 or more)")
    return rm


_SECTION_FIELDS = {          # file / inline key -> (flat option suffix, scale); azimuth in degrees or radians
    "range_m": ("range", 1.0), "range": ("range", 1.0), "depth_m": ("depth", 1.0), "depth": ("depth", 1.0),
    "speed_m_s": ("speed", 1.0), "speed": ("speed", 1.0), "sigma_m_s": ("sigma", 1.0), "sigma": ("sigma", 1.0),
    "bathymetry_m": ("bathymetry", 1.0), "bathymetry": ("bathymetry", 1.0),
    "bottom_speed_m_s": ("bottom_speed", 1.0), "bottom_speed": ("bottom_speed", 1.0),
    "bottom_density": ("bottom_density", 1.0),
    "bottom_attenuation_db_wavelength": ("bottom_attenuation", 1.0), "bottom_attenuation": ("bottom_attenuation", 1.0),
    "bottom_shear_speed_m_s": ("bottom_shear_speed", 1.0), "bottom_shear_speed": ("bottom_shear_speed", 1.0),
    "bottom_shear_attenuation_db_wavelength": ("bottom_shear_attenuation", 1.0),
    "bottom_shear_attenuation": ("bottom_shear_attenuation", 1.0),
    "azimuth_deg": ("azimuth", float(np.pi / 180.0)), "azimuth": ("azimuth", 1.0),
    "north_m": ("north", 1.0), "east_m": ("east", 1.0),
}


def load_environment_bundle(path: str) -> dict:
    """A section or grid bundle from a file (D-420): YAML or JSON (a mapping), NPZ, or HDF5 (datasets at the root or under
    /environment/section). Keys as chain.environment.section takes them."""
    import os
    ext = os.path.splitext(str(path))[1].lower()
    if ext in (".yaml", ".yml", ".json"):
        from .config import load_yaml
        got = load_yaml(path)
        return got.get("section", got) if isinstance(got.get("section"), dict) else got
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: (str(z[k]) if z[k].dtype.kind in "US" else z[k]) for k in z.files}
    if ext in (".h5", ".hdf5", ".nc"):
        import h5py
        out = {}
        with h5py.File(path, "r") as f:
            g = f["environment/section"] if "environment/section" in f else f
            for k in g.keys():
                if isinstance(g[k], h5py.Dataset):
                    out[k] = g[k][()]
            for k in ("bundle_id", "provenance"):
                if k in g.attrs:
                    v = g.attrs[k]
                    out[k] = v.decode() if isinstance(v, bytes) else str(v)
        return out
    raise ValueError(f"chain.environment.file: {path!r} (.yaml, .yml, .json, .npz, .h5 or .hdf5)")


def environment_options(cfg: dict) -> dict:
    """The chain's `environment` section (D-420) as the flat key -> text options libs/live reads (options.cpp,
    core.LiveEnvironmentSection), checked by libs/live itself; {} for the defaults, so that every other line is as before."""
    env = cfg.get("environment")
    if env is None:
        env = {}
    if not isinstance(env, dict):
        raise ValueError(f"chain.environment: {env!r} (a section: mode, file, section, azimuth_step_deg, svs_*)")
    env = {**DEFAULTS["environment"], **env}
    if env["mode"] not in ("auto", "off"):
        raise ValueError(f"chain.environment.mode: {env['mode']!r} (auto or off)")
    if env["file"] is not None and env["section"] is not None:
        raise ValueError("chain.environment: file or section, not both")
    flat = {}
    if env["mode"] != "auto":
        flat["environment"] = env["mode"]
    for key, opt in (("azimuth_step_deg", "azimuth_step_deg"), ("range_step_m", "range_step_m"),
                     ("svs_flag_sigmas", "svs_flag_sigmas"), ("svs_fallback_sigmas", "svs_fallback_sigmas"),
                     ("svs_sigma_m_s", "svs_sigma_m_s"), ("svs_sample_sigma_m_s", "svs_sample_sigma_m_s")):
        if float(env[key]) != float(DEFAULTS["environment"][key]):
            flat[f"environment_{opt}"] = repr(float(env[key]))
    if bool(env["svs_check"]) != True:  # noqa: E712
        flat["environment_svs_check"] = "false"
    bundle = load_environment_bundle(env["file"]) if env["file"] is not None else env["section"]
    if bundle is not None:
        if not isinstance(bundle, dict):
            raise ValueError(f"chain.environment.section: {bundle!r} (a mapping)")
        kind = "grid" if ("north_m" in bundle or "east_m" in bundle) else "section"
        for k, v in bundle.items():
            if k in ("bundle_id", "provenance"):
                if k == "bundle_id":
                    flat[f"environment_{kind}_bundle_id"] = str(v)
                continue
            if k not in _SECTION_FIELDS:
                raise ValueError(f"chain.environment.section: unknown key {k!r} ({', '.join(sorted(_SECTION_FIELDS))})")
            name, scale = _SECTION_FIELDS[k]
            if kind == "section" and name in ("north", "east") or kind == "grid" and name in ("range", "azimuth"):
                raise ValueError(f"chain.environment.section: {k!r} does not belong in a {kind}")
            vals = np.asarray(v, dtype=float).ravel() * scale
            flat[f"environment_{kind}_{name}"] = ",".join(repr(float(x)) for x in vals)
    # libs/live checks them (shapes, increasing grids, positive speeds) as the C++ chain will.
    return {k: v for k, v in core.live_environment_option_pairs(flat)} if flat else {}


def _finite(v):
    """A number for the report line, None (null) when it is not finite (libs/live chain.cpp num())."""
    return float(v) if np.isfinite(v) else None


# Opt-in taps of what exists only inside the chain (docs/tasks/VISUALIZATION.md section 15): `taps={"chain": [...]}`
# (with or without a `dir`). Each ping then leaves them in `LiveChain.chain_taps` ({name: object or None}) and, for the
# pings a TapWriter writes, in its directory as NAME.json. Read only: the report line is bit-identical with them on or off
# (tests/python/test_live_cpp.py). Both engines: the C++ chain behind the same names (LiveChainCpp.set_taps / tap).
#   tracker:    detect.TRACKER_TAP (gates, associations, covariances, births, confirmations, drops)
#   classifier: classify.CLASS_EVIDENCE per reported track, in the report's order
#   detector:   the multiscale detector's background of each cell of the map {background [n_bearing, n_cells] float32
#               (power, the beamform tap's shape), ranges [n_cells] m, plan (the detector's plan: each statistic's
#               threshold factor over the background)}; None on a ping it did not run (another cell_statistic)
CHAIN_TAPS = ("tracker", "classifier", "detector")


def _write_chain_tap(tap: TapWriter, name: str, obj) -> None:
    """One opt-in chain tap into a TapWriter: JSON, or for the detector its background as an array and its plan."""
    if name == "detector" and obj is not None:
        tap.arrays("detector", background=np.asarray(obj["background"]), ranges=np.asarray(obj["ranges"]))
        tap.json("detector_plan", obj.get("plan"))
    else:
        tap.json(name, obj)


def _check_profile_ssp(ssp: dict | None, po: dict | None) -> None:
    if ssp and po and po.get("supplied_sigma_profile"):
        n_sig, n_ssp = len(po["supplied_sigma_profile"]), len(ssp["depth"])
        if n_sig != n_ssp:
            raise ValueError(f"elevation.profile.supplied.sigma_profile_m_s: length ({n_sig}) must match elevation.ssp ({n_ssp})")


class LiveChain:
    """Process ping records as they arrive. `process(record)` returns the report for that ping."""

    def __init__(self, config: dict | None = None, *, recording: str | None = None, report_path: str | None = None,
                 report_udp: tuple | None = None, taps: dict | None = None, nav: NavListener | None = None,
                 report_udp_max_bytes: int = REPORT_UDP_MAX_BYTES):
        self.cfg = copy.deepcopy(_merge(DEFAULTS, config))
        check_keys(self.cfg)                   # refuses a misspelt key, which would otherwise leave its setting at the default
        live_detection_rules(self.cfg["classify"].get("detections"))        # refuses an unknown, negative or row rule now
        check_classify_fit(self.cfg["classify"])
        interval = check_ping_interval(self.cfg["tracker"]["ping_interval_s"])
        self._ping_interval_ns = 0 if interval is None else int(round(interval * 1e9))
        self.pings_without_time = 0            # pings whose transmit time did not increase over the ping before (sonar-4bs)
        self._last_ns = None                   # the transmit time of the ping before
        self._clock_offset_ns = 0              # what ping_interval_s has added to the tracker's clock
        self.resolved = None                   # what the first ping resolved of the settings left to be derived (derive.hpp)
        self.report_udp_max_bytes = int(report_udp_max_bytes)
        self.reports_split = 0                 # reports that went out as several datagrams
        self.sbl_fallbacks = 0                 # pings whose SBL ran on the host reference (more channels than its kernels take)
        t = self.cfg["tracker"]
        self._elevation = None
        self._ladder = None                    # the sound-speed ladder (elevation.profile), Python engine
        self._decimate = decimate_options(self.cfg.get("decimate"))
        self._blanking = blanking_options(self.cfg.get("blanking"))
        self._grating_veto = grating_veto_options(self.cfg.get("grating_veto"))
        self._blank_range = None               # m: nothing nearer is reported (blanking on), this ping
        if self.cfg.get("elevation") is not None:
            from .elevation import DEFAULTS as EL
            from .elevation import normalise_ssp, profile_options
            self._elevation = _merge(EL, self.cfg["elevation"])
            self._elevation["ssp"] = normalise_ssp(self._elevation["ssp"])
            if self._elevation["profile"] is not None:
                po = profile_options(self._elevation["profile"])
                _check_profile_ssp(self._elevation["ssp"], po)
                if self.cfg["engine"] != "cpp" and self.cfg["doa"] != "sbl":
                    self._ladder = core.SoundSpeedLadder(po)
        # D-353 / D-362: the map through the configuration's sound-speed profile (auto: where one is given; scene: static
        # ssp or elevation.ssp when present, else per-ping record.environment.profile_depth / profile_speed); the tables
        # come from libs/live (core.LiveImagingProfile), as the C++ chain's do.
        choice = imaging_profile_choice(self.cfg)
        self._imaging = None
        self._imaging_static = choice is not None
        self._imaging_dynamic_cache = []
        self._evicted_imaging_builds = 0
        if choice is not None and self.cfg["engine"] != "cpp":
            self._imaging = core.LiveImagingProfile(choice["depth"], choice["speed"],
                                                    float("nan") if choice["water_depth"] is None else choice["water_depth"],
                                                    choice["surface_z"], choice["anchor_local"], choice["anchor_decay_m"])
        self._imaging_fallbacks = 0            # map points held straight this ping (the report's imaging_fallback_pixels)
        rm_cfg = range_mapping_options(self.cfg)        # sonar-iiql: refused here as libs/live refuses it
        self._range_map = None                 # the record's profile's time-to-range table, Python engine (the C++ engine runs its own)
        if self.cfg["engine"] != "cpp" and self.cfg["doa"] != "sbl":
            nan = float("nan")
            di = rm_cfg["depth_interval_m"] or (nan, nan)
            self._range_map = core.LiveRangeMapper(rm_cfg["mode"], nan if rm_cfg["water_depth_m"] is None else float(rm_cfg["water_depth_m"]),
                                                   nan if rm_cfg["target_depth_m"] is None else float(rm_cfg["target_depth_m"]),
                                                   float(di[0]), float(di[1]), profile_sigma=float(rm_cfg["profile_sigma_m_s"]),
                                                   arrival=rm_cfg["arrival"], arrival_margin_db=float(rm_cfg["arrival_margin_db"]), **({f"bottom_{k}": float(v) for k, v in rm_cfg["bottom"].items()}
                                                                                 if rm_cfg["bottom"] else {}))
        self.tracker = None                    # built at the first ping, once its sigmas are known (Python engine)
        self._multipath = None                 # hook: depth from multipath timing, Python engine (the C++ engine runs it itself)
        if self.cfg.get("multipath_depth") is not None and self.cfg["engine"] != "cpp" and self.cfg["doa"] != "sbl":
            from .multipath_depth import ChainStage
            self._multipath = ChainStage(self.cfg["multipath_depth"])
        self._coverage = None                  # hook: the coverage picture, Python engine (the C++ engine runs it itself)
        self._coverage_table = self.cfg.get("coverage") is None     # the detection-probability table is made at the first ping
        # D-420: this ping's range-dependent section, Python engine (the C++ engine runs its own; the one class both resolve with)
        env_opts = environment_options(self.cfg)
        self._env = core.LiveEnvironmentSection(env_opts) if self.cfg["engine"] != "cpp" else None
        if self.cfg.get("coverage") is not None and self.cfg["engine"] != "cpp" and self.cfg["doa"] != "sbl":
            from .coverage import chain_options as coverage_options
            self._coverage = core.Coverage(dict(coverage_options(self.cfg["coverage"]), surface_z=float((self.cfg.get("elevation") or {}).get("surface_z", 0.0))))
        if self._elevation is not None and self._elevation["ray_method"] not in ("steps", "arcs"):
            raise ValueError(f"elevation.ray_method: {self._elevation['ray_method']!r} (steps or arcs)")
        b = self.cfg["bearings_deg"]
        self.bearings = np.radians(np.arange(b[0], b[1] + 0.5 * b[2], b[2]))
        self._writer = core.RecordWriter(recording) if recording else None
        self._report = open(report_path, "w", encoding="utf-8") if report_path else None
        self._udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), tuple(report_udp)) if report_udp else None
        self._tap_cfg = taps or {}
        self._chain_taps = tuple(self._tap_cfg.get("chain") or ())
        bad = [n for n in self._chain_taps if n not in CHAIN_TAPS]
        if bad:
            raise ValueError(f"taps.chain: {bad}: each one of {CHAIN_TAPS}")
        self.chain_taps = None                 # the last ping's opt-in chain taps ({name: object or None})
        self.nav = nav                         # None: the records already carry the pose (simulation, replay)
        self.pings_without_nav = 0
        self.pings_without_velocity = 0        # pings whose fix carried no velocity over ground (NavListener.velocity_given)
        self._reference = sync_reference(self.cfg)
        self.boards_out_of_sync = 0
        check_choices(self.cfg)
        want = self.cfg["backend"]
        if self.cfg["cuda_graph"] and not core.cuda_available():
            raise ValueError("chain.cuda_graph: requires backend 'cuda' and a usable CUDA device")
        if want == "cuda" and not core.cuda_available():   # asking for CUDA means CUDA; auto is the one that falls back
            raise RuntimeError("backend: cuda, but no CUDA device is usable here (built without CUDA or no device); "
                               "use backend auto to run on the host when there is none")
        if want == "metal" and not core.metal_available():
            raise RuntimeError("backend: metal, but no Metal device is usable here (built without Metal or no device); "
                               "use backend auto to run on the host when there is none")
        if want == "cuda" or (want == "auto" and core.cuda_available()):
            self.backend = core.Backend.Cuda
        elif want == "metal" or (want == "auto" and core.metal_available()):
            self.backend = core.Backend.Metal
        else:
            self.backend = core.Backend.Host
        if self.cfg["cell_statistic"] not in CELL_STATISTICS:
            raise ValueError(f"cell_statistic: {self.cfg['cell_statistic']!r} (mean, peak or multiscale)")
        self.detector = None                   # the multiscale detector's plan for the last map (libs/live detector.hpp)
        self._plan_key = None
        self._looks_plans = {}                 # cfar.noise_model map: the plans made, by key (libs/live looks_plans_)
        if self.cfg["doa"] not in ("map", "sbl"):
            raise ValueError(f"doa: {self.cfg['doa']!r} (map or sbl)")
        if self.cfg["engine"] not in ("python", "cpp"):
            raise ValueError(f"engine: {self.cfg['engine']!r} (python or cpp)")
        self._cpp = None
        self._bp_graph_sessions = []
        self._py_cuda_graph_launches = 0
        self._last_fine = None
        self._gpu_map_runner = None
        self._gpu_map_state = None
        if self.cfg["engine"] == "cpp" or self.cfg["doa"] == "sbl":
            # One C++ object does synchronisation, conditioning, beamforming, detection, bearings,
            # tracking and classification; this class keeps the navigation, recording, taps and report.
            self._cpp = core.LiveChainCpp(dict(cpp_chain_options(self.cfg, self._reference), backend=self.backend))
            if self._chain_taps:
                self._cpp.set_taps(list(self._chain_taps))
        self._origin = None                    # world position of the array at the first ping
        self._t0 = None
        self.pings = 0
        self.last = {}                         # the most recent beam map and detections, for display
        self._bank = self._which = self._normalised = None        # the Doppler bank's plan and its hypothesis per map sample, this ping (D4)

    @property
    def imaging_profile(self) -> bool:
        """D-353 / D-362: True when the map is imaged through a sound-speed profile (static, or the last ping's record cast
        under mode 'scene')."""
        if self._cpp is not None:
            return bool(self._cpp.imaging_profile)
        return self._imaging is not None

    @property
    def imaging_table_builds(self) -> int:
        """D-353 / D-362: cumulative profile tables built by this chain instance (0 when off)."""
        if self._cpp is not None:
            return int(self._cpp.imaging_table_builds)
        if self._imaging_static:
            return int(self._imaging.builds) if self._imaging is not None else 0
        return int(self._evicted_imaging_builds + sum(int(p.builds) for _, p in self._imaging_dynamic_cache))

    @property
    def range_map_builds(self) -> int:
        """sonar-iiql: time-to-range tables built from the records' profiles so far (0: none carried one of more than one speed,
        or range_mapping mode flat)."""
        if self._cpp is not None:
            return int(self._cpp.range_map_builds)
        return int(self._range_map.builds) if self._range_map is not None else 0

    def _resolve_dynamic_imaging(self, record) -> None:
        if self._imaging_static:
            return
        self._imaging = None
        ip = {**DEFAULTS["imaging_profile"], **(self.cfg.get("imaging_profile") or {})}
        if (ip["mode"] != "scene" or not ip["record_profile"] or self.cfg.get("beamformer", DEFAULTS["beamformer"]) != "backprojection"
                or doppler.on(self.cfg.get("doppler"))):
            return
        env = record.environment
        pd = [float(v) for v in env.profile_depth]
        ps = [float(v) for v in env.profile_speed]
        section = self._env.section if self._env is not None and self._env.active else None
        if section is None and (len(pd) < 2 or len(pd) != len(ps)):
            return
        wd = ip["water_depth_m"]
        if wd is not None:
            wd = float(wd)
        else:
            r_wd = float(env.water_depth)
            if np.isfinite(r_wd) and r_wd > 0.0 and (section is not None or r_wd >= max(pd)):
                wd = r_wd
            else:
                wd = None
        if section is not None and section.bathymetry:
            wd = max(section.bathymetry)
        if wd is None:
            # sonar-iiql: a cast with no bed is not imaged through (its boundary-free paths run on in water that is not
            # there); the one-speed map, as before the records carried casts. libs/live chain.cpp the same.
            return
        key = ("section", self._env.digest, wd) if section is not None else (tuple(pd), tuple(ps), wd)
        for idx, (k_cached, prof_cached) in enumerate(self._imaging_dynamic_cache):
            if k_cached == key:
                if idx > 0:
                    self._imaging_dynamic_cache.insert(0, self._imaging_dynamic_cache.pop(idx))
                self._imaging = prof_cached
                return
        surface_z = float(self._elevation["surface_z"]) if self._elevation is not None else 0.0
        if section is not None:
            prof = core.LiveImagingProfile(section, wd, surface_z)
        else:
            prof = core.LiveImagingProfile(pd, ps, wd, surface_z, bool(ip["anchor_local"]), float(ip["anchor_decay_m"]))
        self._imaging_dynamic_cache.insert(0, (key, prof))
        if len(self._imaging_dynamic_cache) > 8:
            _, evicted = self._imaging_dynamic_cache.pop()
            self._evicted_imaging_builds += int(evicted.builds)
        self._imaging = prof

    @property
    def cuda_graph_launches(self) -> int:
        """Cumulative CUDA Graph launches executed by this chain instance (CUDA Runtime Stream Capture API,
        `confirmed`; the steady-state replay is our design, `ours`; a related idea in `NVIDIA/cuRF` v0.1.0,
        Apache-2.0, README level only: docs/OPEN_SOURCE.md 3.15)."""
        if self._cpp is not None:
            return int(self._cpp.cuda_graph_launches)
        launches = int(self._gpu_map_runner.cuda_graph_launches) if self._gpu_map_runner is not None else 0
        if self._bp_graph_sessions and self._bp_graph_sessions[0] is not None:
            launches += int(self._bp_graph_sessions[0].cuda_graph_launches())
        return launches

    def fine_power_dlpack(self):
        """Zero-copy borrowed DLPack v1.0 `DeviceTensorView` (`confirmed`; the view is our design, `ours`; a
        related idea in `NVIDIA/cuRF` v0.1.0, Apache-2.0, README level only: docs/OPEN_SOURCE.md 3.15) of the latest
        ping's fine power map `[n_bearings, n_fine_samples]`."""
        if self._cpp is not None:
            return self._cpp.fine_power_dlpack()
        if self._gpu_map_state is not None and self._last_fine is None and self._gpu_map_runner is not None:
            return self._gpu_map_runner.fine_power_dlpack()
        if self._last_fine is None:
            raise RuntimeError("LiveChain.fine_power_dlpack: no fine power map available")
        return core.DeviceTensorView(self._last_fine)

    # -- one ping ----------------------------------------------------------------------------

    def process(self, record) -> dict:
        t_wall = time.perf_counter()
        # A non-finite sample rate, start time or pulse is refused by name (libs/live derive.hpp check_record, which
        # LiveChain::process calls the same way): it broke both engines with unrelated errors (sonar-6u7a).
        core.live_check_record(record)
        self._last_fine = None
        self._gpu_map_state = None
        if self._gpu_map_runner is not None:
            self._gpu_map_runner.reset_current()
        index = self.pings
        self.pings += 1
        tap = None
        if self._tap_cfg.get("dir") and index < int(self._tap_cfg.get("pings", 1)):
            tap = TapWriter(f"{self._tap_cfg['dir']}/ping{index:04d}")
        if self.nav is not None:
            got = self.nav.at_with_velocity(record.transmit.time_ns)    # the pose and its velocity flag, one snapshot
            if got is None:
                self.pings_without_nav += 1    # processed where the record says it is; counted and reported
            else:
                fix, velocity_given = got
                if not velocity_given:
                    # Processed with the array at rest over the round trip: counted and reported (sonar-8is).
                    if self.pings_without_velocity == 0:
                        warnings.warn("navigation sends no velocity (vx, vy, vz); counted in pings_without_velocity", RuntimeWarning, stacklevel=2)
                    self.pings_without_velocity += 1
                apply_pose(record, *fix)
                apply_environment(record, *self.nav.extras(record.transmit.time_ns))
                apply_nav_facts(record, self.nav.facts(record.transmit.time_ns))
                s_ = record.samples
                window_ns = int((s_.start_time + s_.n_samples / s_.sample_rate) * 1e9)
                history = self.nav.history(record.transmit.time_ns, record.transmit.time_ns + window_ns)
                if len(history) > 1:           # a fixed pose has one fix and no history
                    apply_history(record, history, self.nav.surface_z)
        if self.cfg.get("sound_speed"):
            apply_environment(record, sound_speed=float(self.cfg["sound_speed"]))
        if self._writer:
            self._writer.write(record)         # raw samples, with the pose, before anything else touches it
            self._writer.flush()
        if tap:
            tap.records("raw", [record])
        cfg = self.cfg
        if self._cpp is None:
            # D-256: the correction is the linear sweep's coupling (detect.lfm_range_doppler_factor). A sampled pulse (the hyperbolic
            # sweep the long-range baseline sends, a train, a code) has another coupling, or none, that the record does not say:
            # correcting it as 0 would be silently wrong, so it is refused. libs/live LiveChain::process the same, word for word.
            detect.refuse_unmodelled_coupling(record.transmit.waveform, cfg["range_doppler"])
        if not self._coverage_table:
            # The probability that this chain reports an echo against its link-budget SNR, from the detector's own plan
            # (detection_probability): made once, for the coverage picture of either engine.
            from .coverage import pd_table
            table = pd_table(record, {k: v for k, v in cfg.items() if k != "engine"})
            (self._cpp.set_coverage_pd if self._cpp is not None else self._coverage.set_pd_table)(*table)
            self._coverage_table = True
        if self._cpp is not None:
            report = json.loads(self._cpp.process(record))
            if self.resolved is None:
                self.resolved = json.loads(self._cpp.resolved())
            if cfg["cell_statistic"] == "multiscale":
                self.detector = json.loads(self._cpp.detector())
            self.sbl_fallbacks += bool(report.get("sbl_fallback"))
            report.update(ping=index, pings_without_nav=self.pings_without_nav,
                          processing_seconds=time.perf_counter() - t_wall)
            if report.get("pings_without_time", 0) and not self.pings_without_time:
                self._warn_without_time()
            self.pings_without_time = int(report.get("pings_without_time", 0))     # the C++ chain counts them itself
            if self.pings_without_velocity:            # only when some ping had none: every other line is the one it was
                # right after pings_without_nav, where Report::json and the Python engine put it
                ordered = {}
                for key, value in report.items():
                    ordered[key] = value
                    if key == "pings_without_nav":
                        ordered["pings_without_velocity"] = self.pings_without_velocity
                report = ordered
            if report.get("sync") and not report["sync"]["ok"]:
                self.boards_out_of_sync += 1
            power, ranges, _ = self._cpp.last_map()
            if self._chain_taps:
                self.chain_taps = {n: self._cpp.tap(n) for n in self._chain_taps}
                if self.chain_taps.get("detector") is not None:
                    self.chain_taps["detector"]["plan"] = self.detector
            if tap:
                tap.records("prepare", [record])               # conditioned in place by the C++ chain
                tap.arrays("beamform", power=power, ranges=ranges, bearings=self.bearings)
                tap.json("report", report)
                for n in self._chain_taps:
                    _write_chain_tap(tap, n, self.chain_taps[n])
            self.last = {"power": power, "ranges": ranges, "hits": report["detections"], "classes": report["tracks"]}
            return self._emit(report)
        sync_facts = None
        bl = self._blanking
        blank_until = record.transmit.waveform.duration + bl["recovery_s"] if bl else 0.0
        if self._decimate is not None and not record.samples.is_complex():
            # Decimate first: band, baseband and board clocks in one early stage (the recording above holds the raw ping).
            # Blanking is done inside it: after the reference is read, before the filter.
            blank = {"blank_until_s": blank_until, "blank_taper_s": bl["taper_s"]} if bl and bl["mode"] == "zero" else {}
            core.live_decimate_record(record, dict(self._decimate, **blank), self._reference)
        if self._reference is not None and decimated_sync(record) is not None:
            sync_facts = decimated_sync(record)                 # the decimating stage has synchronised the boards already
            if not sync_facts["ok"]:
                self.boards_out_of_sync += 1
            if tap:
                tap.records("sync", [record])
        elif self._reference is not None:
            # Boards run on their own clocks: line them up on the shared reference and drop its inputs.
            from . import sync
            rep_ = sync.synchronise(record, self._reference, enforce=False)
            sync_facts = {"ok": rep_.ok, "worst_residual_us": float(rep_.residual.max() * 1e6),
                          "offsets_us": [float(v * 1e6) for v in rep_.estimate.offset],
                          "drift_ppm": [float(v) for v in rep_.estimate.drift_ppm]}
            if rep_.estimate.flagged is not None and rep_.estimate.flagged.any():
                sync_facts["flagged"] = _flag_list(rep_.estimate.flagged)
            if not rep_.ok:
                self.boards_out_of_sync += 1   # reported; this ping's detections are still passed on, flagged
            if self._reference.get("dedicated"):
                record = sync.drop_reference_channels(record)   # those inputs carry no hydrophone
            if tap:
                tap.records("sync", [record])
        self._blank_range = None
        if bl:
            # A record the decimating stage blanked says so; its filter spreads the edge by its own delay.
            try:
                note = json.loads(record.metadata.extra_json or "{}").get("decimated") or {}
            except ValueError:
                note = {}
            if bl["mode"] == "zero" and not note.get("blanked_s"):
                core.live_blank_interval(record, -1e300, blank_until, bl["taper_s"])
            ring = float(note.get("delay_s", 0.0)) if record.samples.is_complex() else 0.0
            self._blank_range = 0.5 * record.environment.sound_speed * (blank_until + bl["taper_s"] + ring)
        if cfg["dead_channels"]:
            from . import sync
            dead = {int(v) for v in cfg["dead_channels"]}
            record = sync.select_channels(record, [r for r in range(record.samples.n_channels) if r not in dead])
        if self._env is not None:
            # Section lookup only needs the centre. Validate the look direction after resolving rows.
            origin = record.rx_positions().mean(axis=0)
            from .elevation import DEFAULTS as _EL_D
            env_surface = float((self._elevation or _EL_D)["surface_z"])
            s_ = record.samples
            env_reach = (0.5 * float(record.environment.sound_speed) * (float(s_.start_time) + float(s_.n_samples) / float(s_.sample_rate))
                         if s_.sample_rate > 0.0 else 0.0)
            self._env.update(record, float(origin[0]), float(origin[1]), float(origin[2]) - env_surface, env_reach)
        self._resolve_dynamic_imaging(record)
        # D3: a ping whose pulse is the tone alone does not size the chain (its band is 1 / T): the sizes come from the first
        # sweep ping, and a tone-only ping before it is reported but not tracked (libs/live chain.cpp the same).
        is_sweep = record.transmit.waveform.type in (core.WaveformType.Lfm, core.WaveformType.Hfm)
        tone_only_ping = (doppler.tone_on(cfg["doppler"]) and not is_sweep and
                          core.live_tone_plan(record, [float(b) for b in self.bearings], doppler.tone_options(cfg["doppler"]),
                                              float(cfg["cfar"]["false_alarms_per_ping"]))["tone_only"])
        if self.resolved is None and not tone_only_ping:
            self._resolve(record)
        if cfg["look"] == "boresight" and len(record.geometry.rx) >= 2:
            from . import elevation
            rows_pre = elevation.find_rows(record, self._row_tolerance, (self._elevation or {}).get("min_row_elements", 3))
            rx_all = record.rx_positions()
            ax_pre = (rx_all[rows_pre[0][-1], :2] - rx_all[rows_pre[0][0], :2]) if len(rows_pre) >= 2 else (rx_all[-1, :2] - rx_all[0, :2])
            look_side(record, "boresight", axis=ax_pre)
        from . import recon
        bank = base = None
        self._base = None
        self._tone = None
        tone_on = doppler.tone_on(cfg["doppler"])
        # With the tone path on, the sweep bank runs on the pings that are sweeps (libs/live chain.cpp the same).
        bank_on = doppler.on(cfg["doppler"]) and not (tone_on and record.transmit.waveform.type != core.WaveformType.Lfm)
        if bank_on or tone_on:
            # The sweep's Doppler bank (D4): its plan from this record (libs/live plan_doppler, both engines), the baseband
            # with the room its hypotheses need, and the baseband record kept before compression for the other hypotheses.
            # The tone's bank (D3, libs/live tone_stage, both engines) runs on that baseband record before compression.
            from .recon.fls import _state
            if _state(record).get("compressed"):
                raise ValueError(f"chain.doppler: {'sweep_bank' if bank_on else 'tone'} needs the record before pulse compression")
            budget = float(cfg["cfar"]["false_alarms_per_ping"])
            allowance, tone_run = 0.0, False
            if bank_on:
                bank = doppler.plan(record, self.bearings, cfg["doppler"])
                allowance = float(bank["baseband_max_range_rate"])
            if tone_on:
                tone_run, need = doppler.tone_plan_allowance(record, self.bearings, cfg["doppler"], budget)
                allowance = max(allowance, need)
            if bank is not None or tone_run:
                if not record.samples.is_complex():
                    core.to_baseband(record, max_range_rate=allowance, backend=self.backend)
                base = record.copy()
                if tone_run:
                    self._tone = doppler.tone_stage(base, self.bearings, cfg["doppler"], cfg["window"] == "hann", budget, self.backend)
                    # A train: the sweep path compresses with the sweep part of the replica alone (libs/live sweep_only_replica).
                    core.live_sweep_only_replica(record, doppler.tone_options(cfg["doppler"]), budget)
                    if self._tone["plan"]["tone_only"]:
                        # A tone-only ping: the sweep path has no map to make (libs/live chain.cpp the same).
                        self._rows = self._subs = None
                        self._bank, self._which, self._normalised = None, None, None
                        return self._after_map(record, None, None, None, index, tap, sync_facts, t_wall)
        recon.prepare([record], backend=self.backend)        # baseband and pulse compression (cuFFT on a GPU)
        if tap:
            tap.records("prepare", [record])
        rows = subs = None
        if self._elevation is not None:
            from . import elevation
            rows = elevation.find_rows(record, self._elevation["row_tolerance_m"], int(self._elevation["min_row_elements"]))
            if len(rows) < 2:
                rows = None                    # one row: exactly the chain without the option
            else:
                subs = elevation.row_records(record, rows)
        grid_start = record.samples.start_time
        # beamformer mvdr with one map a ping (no bank of several hypotheses): the maps keep their adaptive weights, whose
        # response the detector's sidelobe rule uses (sonar-gw0o; libs/live chain.cpp the same).
        self._mvdr_weights = [] if (cfg["beamformer"] == "mvdr" and (bank is None or not doppler.several(bank))) else None
        use_gpu_resident_profile = (
            self._imaging is not None
            and self.backend in (core.Backend.Cuda, core.Backend.Metal)
            and cfg["beamformer"] == "backprojection"
            and (bank is None or not doppler.several(bank))
            and os.environ.get("GPUSONAR_LIVE_NONRESIDENT_PROFILE", "") in ("", "0")
        )
        use_graph_bp = (bool(cfg["cuda_graph"]) and self.backend == core.Backend.Cuda and (bank is None or not doppler.several(bank))
                        and self._imaging is None)
        def map_of(prepared, row_subs=None, use_graph=False):
            if rows is None:
                return self._fine_map(prepared, grid_start, row_slot=0, use_graph=use_graph)
            # Each row beamformed on its own, the rows' power added: a row's bearing response
            # does not depend on the elevation the arrival comes from.
            from . import elevation
            total = None
            for idx, sub in enumerate(row_subs if row_subs is not None else elevation.row_records(prepared, rows)):
                f_, ranges_, k_ = self._fine_map(sub, grid_start, row_slot=idx, use_graph=use_graph)
                total = f_ if total is None else total + f_
            return total, ranges_, k_

        which = normalised = None
        if use_gpu_resident_profile:
            c_ = record.environment.sound_speed
            w_ = record.transmit.waveform
            band_ = abs(w_.f_stop - w_.f_start) or 1.0 / w_.duration
            s_ = record.samples
            r0_ = 0.5 * c_ * grid_start
            r1_ = 0.5 * c_ * (grid_start + (s_.n_samples - 1) / s_.sample_rate - w_.duration)
            k = max(int(np.ceil(cfg["range_cell_m"] / (0.75 * c_ / (2.0 * band_)))), 1)
            step_ = cfg["range_cell_m"] / k
            n_cells_ = int((r1_ - r0_) / step_) // k
            if n_cells_ < 3:
                raise ValueError("LiveChain: the receive window is shorter than three range cells")
            fine_ranges = r0_ + step_ * np.arange(n_cells_ * k)
            ranges_full = fine_ranges.reshape(n_cells_, k).mean(axis=1)
            skip_ = 0
            if self._blank_range is not None:
                skip_ = min(int(np.count_nonzero(ranges_full < self._blank_range)), max(n_cells_ - 3, 0))
            if self._gpu_map_runner is None:
                self._gpu_map_runner = core.LiveGpuMapRunner(self.backend, 0)
            row_recs = [record] if subs is None else list(subs)
            power_gpu, fb_ = self._gpu_map_runner.run(
                row_recs, [float(b) for b in self.bearings], fine_ranges.tolist(), int(n_cells_), int(k), int(skip_),
                cfg["window"] == "hann", cfg["cell_statistic"] == "peak",
                bool(cfg["cuda_graph"]) and self.backend == core.Backend.Cuda, self._imaging,
            )
            self._imaging_fallbacks += int(fb_)
            if bool(cfg["cuda_graph"]) and self.backend == core.Backend.Cuda:
                self._py_cuda_graph_launches = int(self._gpu_map_runner.cuda_graph_launches)
            self._gpu_map_state = (power_gpu, ranges_full[skip_:], fine_ranges, skip_)
            fine = power_gpu
        elif bank is None or not doppler.several(bank):
            fine, fine_ranges, k = map_of(record, subs, use_graph=use_graph_bp)
        elif doppler.batched(cfg["doppler"], self.backend):
            # D8: every hypothesis, the zero one too, from the baseband record by the batched formulation (on the device with
            # the cuda backend: one upload a ping, the combined map and the detector's inputs back in one download); the
            # function libs/live chain.cpp calls (doppler.batched_maps, sweep_bank_stage), single-row and stacked rows alike.
            st = doppler.batched_maps(base, self.bearings, cfg["doppler"], cfg["window"] == "hann", cfg["range_cell_m"], self._blank_range,
                                      cfg["cfar"]["guard_m"], cfg["cfar"]["train_m"], cfg["cfar"]["pfa"], self.backend, rows=rows)
            fine, fine_ranges, k, which = st["fine"], st["fine_ranges"], int(st["k"]), st["which"]
            if st["level"] is not None:
                normalised = (st["cells"], st["level"])
        elif doppler.merged(cfg["doppler"])["combine"] == "cfar":
            # D3, combine cfar: each hypothesis' map normalised by its own background (the detector's estimate on its own
            # cell means, over the cells the detector keeps), the largest normalised value per sample over the beam's
            # hypotheses (doppler.NormalisedFold; libs/live fold_normalised); the detector is handed that maximum times the
            # beam's centre hypothesis' background, and that background as its own.
            fold = None
            for h, (f_, fine_ranges, k) in doppler.hypothesis_maps(record, base, bank, lambda rec: map_of(rec, subs if rec is record else None),
                                                                  self.backend):
                if fold is None:
                    n_ = f_.shape[1] // k * k
                    ranges_ = np.asarray(fine_ranges)[:n_].reshape(-1, k).mean(axis=1)
                    skip = 0
                    if self._blank_range is not None:
                        skip = min(int(np.count_nonzero(ranges_ < self._blank_range)), max(len(ranges_) - 3, 0))
                    w_ = record.transmit.waveform
                    res_ = record.environment.sound_speed / (2.0 * (abs(w_.f_stop - w_.f_start) or 1.0 / w_.duration))
                    guard_, train_ = core.cfar_window(float(ranges_[1] - ranges_[0]), float(res_), guard_m=float(cfg["cfar"]["guard_m"]),
                                                      train_m=float(cfg["cfar"]["train_m"]))
                    fold = doppler.NormalisedFold(len(self.bearings), len(ranges_), k, skip)
                fold.fold(bank, h, f_, guard_, train_)
            fine, cells_, level_ = fold.maps()
            fine_ranges = np.asarray(fine_ranges)[:fine.shape[1]]
            which, normalised = fold.which, (cells_, level_)
        else:
            # Each hypothesis compressed from the same baseband record (the zero one is `record`, compressed by prepare)
            # and mapped by the chain's beamformer; each beam keeps the largest power over its own hypotheses
            # (doppler.fold; libs/live fold_hypothesis). On the CUDA backend each compression and map runs on the device.
            fine = None
            for h, (f_, fine_ranges, k) in doppler.hypothesis_maps(record, base, bank, lambda rec: map_of(rec, subs if rec is record else None),
                                                                  self.backend):
                fine, which = doppler.fold(bank, h, f_, fine, which)
        self._rows, self._subs = rows, subs
        self._base = base
        self._bank, self._which, self._normalised = bank, which, normalised
        return self._after_map(record, fine, fine_ranges, k, index, tap, sync_facts, t_wall)

    def _resolve(self, record) -> None:
        """Every size the configuration left out, from this sonar's band, pulse and array: once, at the first ping
        (libs/live derive.hpp, the same function the C++ chain calls)."""
        cfg = self.cfg
        given = _given(cfg)
        given["bearing_step_deg"] = float(cfg["bearings_deg"][2])
        if float(cfg["cfar"]["hull_span_m"]) > 0.0:
            given["cfar_hull_span_m"] = float(cfg["cfar"]["hull_span_m"])
        if self._elevation is not None:
            given["min_row_elements"] = int(self._elevation["min_row_elements"])
            if self._elevation["row_tolerance_m"] is not None:
                given["row_tolerance_m"] = float(self._elevation["row_tolerance_m"])
        d = core.live_derive(record, given)
        for path, name, factor in DERIVED:
            node = cfg
            for key in path[:-1]:
                node = node.get(key) if isinstance(node, dict) else None
            if isinstance(node, dict) and node.get(path[-1]) is None:
                node[path[-1]] = float(np.degrees(d[name])) if factor != 1.0 else float(d[name])
        if self._elevation is not None:
            self._elevation["row_tolerance_m"] = float(d["row_tolerance_m"])
        t = cfg["tracker"]
        self._row_tolerance = float(d["row_tolerance_m"])
        self._bearing_sigma = float(d["tracker_bearing_sigma"])      # rad, as derived: no trip through degrees
        self._multipath_bearing = float(d["multipath_bearing"])
        self._fit_rms_bearing = float(d["classify_max_fit_rms_bearing"])      # rad, as derived
        self.tracker = detect.Tracker(range_sigma=t["range_sigma"], bearing_sigma=self._bearing_sigma,
                                      confirm_hits=t["confirm_hits"], max_misses=t["max_misses"],
                                      initial_speed_sigma=t["initial_speed_sigma"], process_noise=t["process_noise"],
                                      depth_process_noise=(self._elevation or {}).get("depth_process_noise", 0.5),
                                      association=t["association"], range_rate=t["range_rate"],
                                      hull_span_m=float(cfg["cfar"]["hull_span_m"]),
                                      jpda_pd=float(t["jpda_pd"]),
                                      jpda_clutter_density=float(t["jpda_clutter_density"]),
                                      bearing_sigma_snr=bool(t["bearing_sigma_snr"]))
        self.tracker.tap = "tracker" in self._chain_taps             # opt-in, read only
        self.resolved = json.loads(d["json"])

    def _sample_range(self, row_rec, r_map: float, bearing: float) -> float:
        if self._imaging is None or not np.isfinite(r_map):
            return float(r_map)
        return float(self._imaging.sample_range(row_rec, float(r_map), float(bearing)))

    def _apply_grating_veto(self, record, hits: list, rows, subs) -> tuple[list, int]:
        """Opt-in sub-band split grating-lobe veto (sonar-68e):
        Urick (1983) Ch. 3 & Van Trees (2002) Optimum Array Processing Ch. 2 (confirmed: array spatial aliasing places a
        grating lobe at sin(theta_g(f)) = sin(theta_0) -/+ c / (f d), shifting with frequency f whereas a true target
        mainlobe at theta_0 is non-dispersive across frequency; sub-band consistency test ours). libs/live chain.cpp
        apply_grating_veto the same."""
        gv = self._grating_veto
        if gv is None or not hits:
            return hits, 0
        w = record.transmit.waveform
        if w.type not in (core.WaveformType.Lfm, core.WaveformType.Hfm):
            return hits, 0
        f_lo = float(min(w.f_start, w.f_stop))
        f_hi = float(max(w.f_start, w.f_stop))
        band = f_hi - f_lo
        if not (band >= gv["min_bandwidth_hz"]):
            return hits, 0
        s = record.samples
        if not s.is_complex() or s.n_channels < 2 or s.n_samples < 8:
            return hits, 0
        c = float(record.environment.sound_speed)
        if not (np.isfinite(c) and c > 0.0):
            return hits, 0

        from .recon import fls as _fls
        if rows is not None and subs is not None:
            row_recs = subs
        else:
            tol = self._row_tolerance if getattr(self, "_row_tolerance", None) is not None else core.live_row_tolerance(record)
            min_el = int((self._elevation or {}).get("min_row_elements", 3))
            lines = core.live_find_rows(record, float(tol), min_el)
            if len(lines) >= 2:
                from . import elevation
                row_recs = elevation.row_records(record, lines)
            else:
                row_recs = [record]

        win_name = "hann" if (self.cfg["window"] == "hann" and self.cfg["beamformer"] != "mvdr") else "rect"
        geoms = []
        max_length = 0.0
        for sub in row_recs:
            origin, forward, across, _ = _fls.array_frame(sub)
            positions = np.asarray(sub.rx_positions(), dtype=np.float64)
            weights = _fls.aperture_weights(sub, win_name).astype(np.float64)
            u = (positions - origin) @ across
            max_length = max(max_length, max(0.0, float(np.max(u) - np.min(u))))
            geoms.append((sub, origin, forward, across, positions, weights))

        want = float(s.sample_rate) * (2.0 * max_length / c + 8.0 / band)
        n_fft = 16
        while n_fft < gv["gate_samples"] or float(n_fft) < want:
            n_fft *= 2

        hann_win = (0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(n_fft, dtype=np.float64) + 0.5) / float(n_fft))).astype(np.float32)
        f_mid = 0.5 * (f_lo + f_hi)
        lo_idx, lo_freq, hi_idx, hi_freq = [], [], [], []
        half_n = (n_fft + 1) // 2
        for k in range(n_fft):
            signed_k = k if k < half_n else k - n_fft
            fk = float(s.center_frequency) + float(signed_k) * float(s.sample_rate) / float(n_fft)
            if f_lo <= fk <= f_mid and fk > 0.0:
                lo_idx.append(k)
                lo_freq.append(fk)
            elif f_mid < fk <= f_hi and fk > 0.0:
                hi_idx.append(k)
                hi_freq.append(fk)
        if not lo_idx or not hi_idx:
            return hits, 0
        lo_idx_arr = np.asarray(lo_idx, dtype=np.int64)
        hi_idx_arr = np.asarray(hi_idx, dtype=np.int64)
        lo_freq_arr = np.asarray(lo_freq, dtype=np.float64)
        hi_freq_arr = np.asarray(hi_freq, dtype=np.float64)

        spherical = self.cfg["beamformer"] == "backprojection"
        kept = []
        vetoed = 0
        for det in hits:
            r_det = float(det.centroid_range) if np.isfinite(det.centroid_range) else float(det.range)
            r_sample = self._sample_range(geoms[0][0], r_det, float(det.bearing)) if geoms else r_det
            two_way = 2.0 * r_sample / c
            pos_f = (two_way - float(s.start_time)) * float(s.sample_rate)
            centre = int(np.floor(pos_f + 0.5)) if pos_f >= 0.0 else int(np.ceil(pos_f - 0.5))
            first = centre - n_fft // 2

            sum_lo = 0.0
            sum_hi = 0.0
            for sub, origin, forward, across, positions, weights in geoms:
                rs = sub.samples
                arr = rs.array
                n_ch, n_samp = arr.shape
                seg = np.zeros((n_ch, n_fft), dtype=np.complex64)
                s_lo = max(0, first)
                s_hi = min(n_samp, first + n_fft)
                if s_hi > s_lo:
                    w_lo = s_lo - first
                    w_hi = s_hi - first
                    seg[:, w_lo:w_hi] = arr[:, s_lo:s_hi] * hann_win[None, w_lo:w_hi]
                spec = np.fft.fft(seg, axis=1).astype(np.complex64).astype(np.complex128)
                x_lo = spec[:, lo_idx_arr]
                x_hi = spec[:, hi_idx_arr]

                direction = forward * np.cos(det.bearing) + across * np.sin(det.bearing)
                if spherical:
                    q = origin + direction * r_det
                    tau = (r_det - np.linalg.norm(q[None, :] - positions, axis=1)) / c
                else:
                    tau = ((positions - origin) @ direction) / c
                steer_lo = weights[:, None] * np.exp(-2j * np.pi * tau[:, None] * lo_freq_arr[None, :])
                steer_hi = weights[:, None] * np.exp(-2j * np.pi * tau[:, None] * hi_freq_arr[None, :])
                y_lo = np.sum(x_lo * steer_lo, axis=0)
                y_hi = np.sum(x_hi * steer_hi, axis=0)
                sum_lo += float(np.sum(np.abs(y_lo) ** 2))
                sum_hi += float(np.sum(np.abs(y_hi) ** 2))

            p_lo = sum_lo / float(len(lo_freq_arr))
            p_hi = sum_hi / float(len(hi_freq_arr))
            ratio_db = 10.0 * float(np.log10((p_lo + 1e-300) / (p_hi + 1e-300)))
            if ratio_db < gv["min_ratio_db"]:
                vetoed += 1
            else:
                kept.append(det)
        return kept, vetoed

    def _fine_map(self, record, grid_start=None, row_slot: int = 0, use_graph: bool = False):
        """Power over bearing x fine range for one line of hydrophones, the fine ranges and
        the number of fine samples per range cell. `grid_start` (s): the range grid from this window start instead of the
        record's (the Doppler bank: every hypothesis on the zero one's grid; libs/live line_map the same)."""
        cfg = self.cfg
        if cfg["beamformer"] == "backprojection":
            # Delay and sum by the backprojection kernel onto range x bearing: exact in the near
            # field too, and the same code on the host and on a GPU.
            c = record.environment.sound_speed
            w = record.transmit.waveform
            band = abs(w.f_stop - w.f_start) or 1.0 / w.duration
            s_ = record.samples
            t0 = s_.start_time if grid_start is None else grid_start
            r0 = 0.5 * c * t0
            r1 = 0.5 * c * (t0 + (s_.n_samples - 1) / s_.sample_rate - w.duration)
            k = max(int(np.ceil(cfg["range_cell_m"] / (0.75 * c / (2.0 * band)))), 1)   # samples of the image per cell
            step = cfg["range_cell_m"] / k
            n_cells = int((r1 - r0) / step) // k
            if n_cells < 3:
                raise ValueError("LiveChain: the receive window is shorter than three range cells")
            fine_r = r0 + step * np.arange(n_cells * k)
            if use_graph:
                # Steady-state fixed-pointer CUDA Graph replay via persistent BackprojectSession
                # (CUDA Runtime Stream Capture API, `confirmed`; our design, `ours`; a related idea in
                # `NVIDIA/cuRF` v0.1.0, README level only: docs/OPEN_SOURCE.md 3.15).
                from .recon import fls as _fls
                all_pos = record.rx_positions()
                _, forward, _, _ = _fls.array_frame(record)
                origin = all_pos.mean(axis=0)
                centred = all_pos - origin
                _, _, vt = np.linalg.svd(centred, full_matrices=False)
                across = vt[0] - forward * (vt[0] @ forward)
                across /= np.linalg.norm(across)
                if (all_pos[-1] - all_pos[0]) @ across < 0:
                    across = -across
                pts = _fls.polar_points(origin, forward, across, fine_r, self.bearings)
                weights = [_fls.aperture_weights(record, cfg["window"], all_pos).tolist()]
                while len(self._bp_graph_sessions) <= row_slot:
                    self._bp_graph_sessions.append(None)
                sess = self._bp_graph_sessions[row_slot]
                if sess is None:
                    sess = core.BackprojectSession([record], weights=weights, cuda_graph=True)
                    self._bp_graph_sessions[row_slot] = sess
                else:
                    sess.update_pings([record], weights=weights)
                flat = sess.backproject(pts.reshape(-1, 3), interp="linear", backend=self.backend)
                self._py_cuda_graph_launches = int(self._bp_graph_sessions[0].cuda_graph_launches())
                return (np.abs(flat.reshape(pts.shape[:2])) ** 2).T, fine_r, k
            if self._imaging is not None:
                # D-353: through the profile. The fan as flank.backprojection_map lays it (fls.fan_image), the kernel given
                # the profile's tables for its points (libs/live chain.cpp range_bearing_image the same).
                from .recon import fls as _fls
                _fls.prepare([record], backend=self.backend)     # as fan_image: a no-op on a prepared record
                all_pos = record.rx_positions()
                _, forward, _, _ = _fls.array_frame(record)
                origin = all_pos.mean(axis=0)
                _, _, vt = np.linalg.svd(all_pos - origin, full_matrices=False)
                across = vt[0] - forward * (vt[0] @ forward)
                across /= np.linalg.norm(across)
                if (all_pos[-1] - all_pos[0]) @ across < 0:
                    across = -across
                dirs = np.cos(self.bearings)[:, None] * forward[None, :] + np.sin(self.bearings)[:, None] * across[None, :]
                pts = _fls.polar_points(origin, forward, across, fine_r, self.bearings)
                weights = [_fls.aperture_weights(record, cfg["window"], all_pos).tolist()]
                if os.environ.get("GPUSONAR_LIVE_NONRESIDENT_PROFILE") == "d353":
                    table = self._imaging.table(record, pts.reshape(-1, 3))
                    self._imaging_fallbacks += int(self._imaging.fallbacks(record, pts.reshape(-1, 3)))
                else:
                    fine_r_list = fine_r.tolist()
                    table = self._imaging.table_for_grid(record, origin, dirs, fine_r_list)
                    self._imaging_fallbacks += int(self._imaging.fallbacks_for_grid(record, origin, dirs, fine_r_list))
                flat = core.backproject([record], pts.reshape(-1, 3), interp="linear", weights=weights, backend=self.backend,
                                        refraction=table)
                return (np.abs(flat.reshape(pts.shape[:2])) ** 2).T, fine_r, k
            fan = flank.backprojection_map(record, fine_r, self.bearings, window=cfg["window"], interp="linear",
                                           backend=self.backend)
            return (np.abs(fan.image) ** 2).T, fine_r, k      # [bearing, range]
        else:
            keep = getattr(self, "_mvdr_weights", None) is not None
            raw = (flank.mvdr_beamform(record, self.bearings, backend=self.backend, keep_weights=keep) if cfg["beamformer"] == "mvdr"
                   else flank.farfield_beamform(record, self.bearings, window=cfg["window"], backend=self.backend))
            if keep and raw.weights is not None:
                self._mvdr_weights.append(raw.weights)
            sample_m = raw.ranges[1] - raw.ranges[0]
            bm = raw.valid()
            fine, fine_ranges = np.abs(bm.data) ** 2, bm.ranges
            k = max(int(np.floor(cfg["range_cell_m"] / sample_m + 0.5)), 1)
            if fine.shape[1] // k < 3:
                raise ValueError("LiveChain: the receive window is shorter than three range cells")
            return fine, fine_ranges, k

    def _after_map(self, record, fine, fine_ranges, k, index, tap, sync_facts, t_wall):
        cfg = self.cfg
        rows, subs = self._rows, self._subs
        bank = self._bank
        if fine is None:
            # A ping whose pulse is the tone alone (D3): no map of the sweep path is made (a tone's zero-Doppler map is its
            # reverberation at c T / 2); its detections are the tone path's alone.
            hits, power, ranges, background_map, grating_vetoed = [], None, None, None, 0
        else:
            peak = cfg["cell_statistic"] == "peak"
            looks = float(np.sum(1.0 / np.arange(1, k + 1))) if peak else 1.0     # mean of the largest of k noise samples over their mean
            multi = cfg["cell_statistic"] == "multiscale"
            if self._gpu_map_state is not None:
                power, ranges, fine_ranges_full, skip_ = self._gpu_map_state
                level = None
                bank, which = self._bank, None
                shift = float(bank["threshold_db"]) if bank is not None else 0.0
                fine = None
                fine_ranges = fine_ranges_full[skip_ * k:]
            else:
                n = fine.shape[1] // k * k
                cells = fine[:, :n].reshape(len(self.bearings), -1, k)
                power = cells.max(axis=2) if peak else cells.mean(axis=2)
                level = None
                if getattr(self, "_normalised", None) is not None:       # the Doppler bank, combine cfar (D3): its cells and background
                    power, level = self._normalised[0][:, :n // k], self._normalised[1][:, :n // k]
                ranges = fine_ranges[:n].reshape(-1, k).mean(axis=1)
                fine, fine_ranges = fine[:, :n], np.asarray(fine_ranges)[:n]
                bank, which = self._bank, (self._which[:, :n] if self._which is not None else None)
                shift = float(bank["threshold_db"]) if bank is not None else 0.0      # the Doppler bank's threshold shift (0 without it)
                if self._blank_range is not None:
                    # The map starts where whole echoes do: the detector neither reports nearer nor trains on the blanked cells.
                    skip = min(int(np.count_nonzero(ranges < self._blank_range)), max(len(ranges) - 3, 0))
                    power, ranges = power[:, skip:], ranges[skip:]
                    if level is not None:
                        level = level[:, skip:]
                    fine, fine_ranges = fine[:, skip * k:], fine_ranges[skip * k:]
                    if which is not None:
                        which = which[:, skip * k:]
                self._last_fine = np.ascontiguousarray(fine, dtype=np.float32)
            cell = ranges[1] - ranges[0]
            # The window in cells of this map, by the library's one conversion (libs/detect cfar_window: rounded up, the
            # guard at least one range resolution): the C++ chain calls the same function.
            w_ = record.transmit.waveform
            resolution = record.environment.sound_speed / (2.0 * (abs(w_.f_stop - w_.f_start) or 1.0 / w_.duration))
            guard, train = core.cfar_window(float(cell), float(resolution), guard_m=float(cfg["cfar"]["guard_m"]), train_m=float(cfg["cfar"]["train_m"]))
            background_map = None
            if multi:
                # Each cell on its strongest sample, its mean and the means of several cells, against the thresholds of those
                # statistics; sidelobes of a stronger cell dropped; touching cells one detection (libs/live detector.hpp).
                n_rows = len(rows) if rows is not None else 1
                divisor = float(bank.get("budget_divisor", 1.0)) if bank is not None else 1.0
                # The plan is the pulse's too (its replica's autocorrelation, its range sidelobes): a stream of two kinds of ping
                # (the short-range mode: the sweep cut short, docs/design/short_range_mode.md) is planned for each ping's own pulse,
                # whatever its window (libs/live chain.cpp the same).
                import struct as _struct
                import zlib as _zlib
                rep_crc = (_zlib.crc32(np.asarray(w_.replica, dtype=np.float32).tobytes(),
                                       _zlib.crc32(_struct.pack("<d", float(w_.replica_sample_rate))))
                           if w_.type == core.WaveformType.Arbitrary and len(w_.replica) else 0)
                pulse = (int(w_.type), float(w_.f_start), float(w_.f_stop), float(w_.duration), float(w_.window_alpha), int(rep_crc))
                # cfar.noise_model map (opt-in, sonar-cl0q): this ping's cell-mean looks on its own map (libs/live the same).
                noise_looks = (detect.rounded_looks(detect.map_cell_looks(power, int(guard), int(train), n_rows))
                               if cfg["cfar"].get("noise_model", "replica") == "map" else None)
                key = (power.shape[1], k, train, n_rows, shift, None if bank is None else float(bank["pedestal_m"]), divisor, pulse,
                       float(cfg["cfar"]["hull_span_m"]), int(cfg["cfar"]["hull_highlights"]),
                       str(cfg["cfar"]["background"]), float(cfg["cfar"]["tail_span_m"]), float(cfg["cfar"]["tail_decay_db"]),
                       None if noise_looks is None or not np.isfinite(noise_looks) else float(noise_looks))
                if self._plan_key != key and noise_looks is not None and key in self._looks_plans:
                    # cfar.noise_model map: a plan made before for these looks (the others unchanged) is taken again.
                    self._plan = self._looks_plans[key]
                    self._plan_key, self.detector = key, json.loads(self._plan["json"])
                if self._plan_key != key:
                    o = detector_options(cfg, record)
                    if noise_looks is not None and np.isfinite(noise_looks):
                        o["noise_looks"] = float(noise_looks)
                    if divisor != 1.0:
                        o["false_alarms_per_ping"] = float(o["false_alarms_per_ping"]) / divisor     # combine cfar: the union bound
                        if o.get("cell_false_alarms_per_ping") is not None:
                            o["cell_false_alarms_per_ping"] = float(o["cell_false_alarms_per_ping"]) / divisor
                        if o.get("hull_false_alarms_per_ping") is not None:
                            o["hull_false_alarms_per_ping"] = float(o["hull_false_alarms_per_ping"]) / divisor
                    if bank is not None:
                        o["threshold_offset_db"] = shift            # the Doppler bank's shift on every test (libs/live the same)
                        o["pedestal_m"] = float(bank["pedestal_m"])  # and its pedestal along range
                    o.setdefault("merge_m", max(float(cfg["tracker"]["range_sigma"]), float(cfg["cfar"]["hull_span_m"])))
                    o["row_tolerance_m"] = self._row_tolerance
                    if self._elevation is not None:
                        o["min_row_elements"] = int(self._elevation["min_row_elements"])
                    self._plan = core.live_detector_plan(record, power.shape[1], k, float(cell) / k, [float(v) for v in self.bearings], n_rows,
                                                         int(guard), int(train), cfg["window"] == "hann" and cfg["beamformer"] != "mvdr", o)
                    self._plan_key, self.detector = key, json.loads(self._plan["json"])
                    if noise_looks is not None:
                        if len(self._looks_plans) >= 512 or any(k_[:-1] != key[:-1] for k_ in self._looks_plans):
                            self._looks_plans.clear()       # another map, budget or pulse: the plans made for the old are dropped
                        self._looks_plans[key] = self._plan
                if self._gpu_map_state is not None and level is None and detect.multiscale is _DEFAULT_MULTISCALE:
                    raw_dets, background_map = self._gpu_map_runner.multiscale_detect(
                        power, fine_ranges_full.tolist(), ranges.tolist(), [float(v) for v in self.bearings],
                        int(guard), int(train), self._plan,
                    )
                    hits = [
                        detect.Detection(
                            d["range_m"], d["bearing"], d["snr_db"], d["cells"],
                            first_range=d["first_range_m"], extent=d["extent_m"],
                            arrivals=list(d["arrivals"]), centroid_range=d["centroid_range_m"],
                        )
                        for d in raw_dets
                    ]
                else:
                    if self._gpu_map_state is not None and fine is None:
                        fine = self._gpu_map_runner.download_fine()
                        self._last_fine = fine
                    response = None
                    if getattr(self, "_mvdr_weights", None):
                        # MVDR's own beams: what each passes of a stronger echo's bearing at a cell's range, the largest over
                        # the rows' weights (flank.MvdrWeights.response; libs/live chain.cpp the same).
                        weights_, half_, cache_ = self._mvdr_weights, 0.5 * float(cell), {}
                        cell_r = np.asarray(ranges, dtype=float)

                        def response(b0, j):
                            if (b0, j) not in cache_:
                                r_ = float(cell_r[j])
                                cache_[(b0, j)] = np.max([w.response(b0, r_ - half_, r_ + half_) for w in weights_], axis=0)
                            return cache_[(b0, j)]
                    if level is None:
                        # Only with MVDR: the call for the other beamformers is exactly as before.
                        extra = {} if response is None else {"bearing_response": response}
                        hits, background_map = detect.multiscale(fine, power, fine_ranges, ranges, self.bearings, guard, train, self._plan,
                                                                 **extra)
                    else:
                        hits, background_map = detect.multiscale(fine, power, fine_ranges, ranges, self.bearings, guard, train, self._plan, level=level)
                if "detector" in self._chain_taps:        # the opt-in detector tap: reads only
                    self._detector_tap = {"background": np.asarray(background_map, dtype=np.float32), "ranges": [float(v) for v in ranges],
                                          "plan": self.detector}
                if bank is not None:
                    # Each detection's coarse range rate: the hypothesis of the strongest sample of the maximum map along its
                    # nearest bearing over the range it covers (doppler.detection_hypothesis; libs/live chain.cpp the same).
                    half = 0.5 * float(ranges[1] - ranges[0])
                    for h in hits:
                        start = h.first_range if np.isfinite(h.first_range) else h.range
                        lo, hi = start - half, start + (h.extent if np.isfinite(h.extent) else 0.0) + half
                        i_ = (doppler.detection_hypothesis(fine, which, fine_ranges, self.bearings, h.bearing, lo, hi) if which is not None
                              else int(bank["zero"]))
                        if i_ >= 0:
                            h.doppler_hypothesis = int(i_)
                            h.range_rate, h.range_rate_step = float(bank["rates"][i_]), float(bank["step"])
                    if doppler.several(bank):
                        veto_db = float(doppler.merged(cfg["doppler"])["sidelobe_veto_db"])
                        if veto_db > 0.0:
                            hits = doppler.filter_sweep_bank_sidelobes(
                                hits, record.transmit.waveform, float(record.environment.sound_speed), self._plan, veto_db
                            )
            else:
                hit_map = detect.cfar(power, pfa=cfg["cfar"]["pfa"], guard=guard, train=train, backend=self.backend)
                hits = detect.cluster(hit_map, power, ranges, self.bearings, guard=guard, train=train)
            # Blanking and the reference-burst filter judge a detection by its centroid, whichever range it reports (D-158;
            # libs/live chain.cpp the same): their limits were set for it (with the leading edge the far limit would pass an
            # echo up to its spread later than before).
            def _at(h):
                return h.centroid_range if np.isfinite(h.centroid_range) else h.range
            hits = [h for h in hits if h.snr_db > cfg["min_snr_db"] + shift and (self._blank_range is None or _at(h) >= self._blank_range)]
            if self._reference is not None and not self._reference.get("dedicated"):
                # A reference summed into hydrophone inputs leaves its two bursts in the data, one just
                # after the window opens and one just before it closes: no detections are taken there.
                c = record.environment.sound_speed
                s_ = record.samples
                t_open, t_close = s_.start_time, s_.start_time + s_.n_samples / s_.sample_rate
                pulse, burst = record.transmit.waveform.duration, float(self._reference["duration"])
                lo = 0.5 * c * (t_open + float(self._reference["lead"]) + burst)
                hi = 0.5 * c * (t_close - float(self._reference["tail"]) - pulse - burst)
                hits = [h for h in hits if lo < _at(h) < hi]
            hits, grating_vetoed = self._apply_grating_veto(record, hits, rows, subs)
            if tap:
                tap.arrays("beamform", power=power.astype(np.float32), ranges=ranges, bearings=self.bearings)
        tone = getattr(self, "_tone", None)
        tone_run_ = doppler.tone_on(cfg["doppler"])             # the report says the path with the tone option on (libs/live the same)
        if tone is not None and tone["plan"]["on"]:
            # D3: the tone path's detections join the sweep's (doppler.merge_tone; libs/live the same). On a ping whose pulse
            # is the tone alone the zero-Doppler map is the tone's reverberation at c T / 2: its detections are not reported.
            if tone["plan"]["tone_only"]:
                hits = []
            alone = doppler.merge_tone(hits, tone)
            if self._blank_range is not None:
                alone = [h for h in alone if h.range >= self._blank_range]
            if self._reference is not None and not self._reference.get("dedicated"):
                c_ = record.environment.sound_speed
                s_ = record.samples
                t_open, t_close = s_.start_time, s_.start_time + s_.n_samples / s_.sample_rate
                pulse, burst = record.transmit.waveform.duration, float(self._reference["duration"])
                lo_ = 0.5 * c_ * (t_open + float(self._reference["lead"]) + burst)
                hi_ = 0.5 * c_ * (t_close - float(self._reference["tail"]) - pulse - burst)
                alone = [h for h in alone if lo_ < h.range < hi_]
            hits = hits + alone

        # World position of each detection: the array's own position and heading come with the record.
        from .recon import fls as _fls
        origin, _, across_w, _ = _fls.array_frame(record)
        axis = across_w[:2]
        look = look_side(record, cfg["look"], axis)      # the side the bearings are on this ping (boresight: the elements')
        # D-420: this ping's range-dependent section (libs/live environment_section.hpp), resolved at the array's position:
        # none without one in the record or the configuration (the chain below then runs as before). chain.cpp the same.
        env_on, env_extra = False, {}
        if self._env is not None:
            env_on = self._env.active
            env_text = self._env.report_json()
            env_extra = json.loads("{" + env_text + "}") if env_text else {}
        def ping_profile(time_ns, x, y, own, sound, measured, water, depths, speeds, gradient, gradient_sigma):
            if env_on:
                side = 1.0 if look == "starboard" else -1.0
                bearing = float(np.arctan2(side * axis[0], -side * axis[1]))
                return self._env.ladder_profile(self._ladder, bearing, own, sound, water, gradient_sigma)
            return self._ladder.evaluate(time_ns, x, y, own, sound, measured, water, depths, speeds, gradient, gradient_sigma)

        el_cfg = self._elevation if rows is not None else None
        els = [None] * len(hits)
        ladder = None                          # the rung of the sound-speed ladder this ping (elevation.profile)
        limit_water = None                     # the water the multipath term of the depth sigma is worked out in (elevation.multipath_sigma)
        if el_cfg is not None:
            # What navigation said about its own numbers for this ping (absent: the configuration's).
            said = nav_facts(record)
            el_cfg = dict(el_cfg, roll_sigma_deg=max(el_cfg["roll_sigma_deg"], float(np.degrees(said.get("roll_sigma", 0.0)))))
            if not el_cfg["water_depth"]:
                el_cfg["water_depth_sigma_m"] = float(np.hypot(el_cfg["water_depth_sigma_m"], said.get("water_depth_sigma_m", 0.0)))
            # Stacked rows: the elevation of the strongest detections, from the whole array.
            from . import elevation
            frame = elevation.array_frame(record, rows, look)
            origin, axis = frame.origin, frame.along[:2]
            mean = background_map if multi else detect._window_mean(np.asarray(power, dtype=float), guard, train)[0]
            order = sorted(range(len(hits)), key=lambda i: -hits[i].snr_db)[:int(el_cfg["max_detections"])]
            # The elevation is searched about the cluster's centroid, whichever range the detection reports (D-158; libs/live
            # chain.cpp the same): from the leading edge the search, 1.5 cells beyond it, can stop short of the echo's peak.
            def _el_at(h):
                if float(cfg["cfar"]["hull_span_m"]) > 0.0:
                    if h.arrivals:
                        return float(max(h.arrivals, key=lambda a: a[1])[0])
                    if self._imaging is None and np.isfinite(h.first_range):
                        return float(h.first_range)
                return h.centroid_range if np.isfinite(h.centroid_range) else h.range
            el_range = [_el_at(h) for h in hits]
            background = [float(mean[int(np.argmin(np.abs(self.bearings - hits[i].bearing))),
                                     int(np.argmin(np.abs(ranges - el_range[i])))]) / looks for i in order]
            window = "rect" if cfg["beamformer"] == "mvdr" else cfg["window"]
            if el_cfg["sector_from_rays"] is not None or (el_cfg["multipath_sigma"] is not None and el_cfg["depth"]):
                # hook (opt-in): the elevations sound can arrive from, and the echoes that share a range cell, by rays through
                # the water held this ping (as the C++ chain)
                from .elevation import profile_options as _po
                own_ = float(origin[2] - el_cfg["surface_z"])
                water_ = el_cfg["water_depth"] or record.environment.water_depth
                water_ = float(water_) if water_ and np.isfinite(water_) and water_ > 0.0 else float("nan")
                ssp_ = el_cfg["ssp"] or {"depth": [], "speed": []}
                if self._ladder is not None and el_cfg["depth"]:
                    measured = self._ladder.absorb(record, el_cfg["surface_z"]) or bool(cfg.get("sound_speed"))
                    ladder = ping_profile(int(record.transmit.time_ns), float(origin[0]), float(origin[1]), own_, float(record.environment.sound_speed),
                                                   bool(measured), water_, ssp_["depth"], ssp_["speed"], float(el_cfg["gradient_per_s"] or 0.0),
                                                   float(el_cfg["gradient_sigma_per_s"]))
                through = core.live_water_profile(_po(el_cfg["profile"]) if el_cfg["profile"] is not None else None, ladder, ssp_["depth"], ssp_["speed"],
                                                  el_cfg["gradient_per_s"] is not None, float(el_cfg["gradient_per_s"] or 0.0), float(el_cfg["gradient_sigma_per_s"]),
                                                  own_, float(record.environment.sound_speed), water_)
                limit_water = (through["depth"], through["speed"])
                if el_cfg["sector_from_rays"] is not None:
                    el_cfg = dict(el_cfg, _sector_profile=(through["depth"], through["speed"]))
            el_ref_rec = subs[0] if subs else record
            el_hits = [(self._sample_range(el_ref_rec, el_range[i], hits[i].bearing),
                        hits[i].bearing,
                        self._sample_range(el_ref_rec, hits[i].first_range, hits[i].bearing))
                       for i in order]
            hit_subs = None
            doppler_scales = None
            if bank is not None and doppler.several(bank) and self._base is not None and order:
                from .recon.fls import _set_state
                zero_h = int(bank["zero"])
                hyp_subs_cache: dict[int, list] = {}
                hit_subs = []
                doppler_scales = []
                for i in order:
                    h_win = int(hits[i].doppler_hypothesis) if (hits[i].doppler_hypothesis >= 0 and hits[i].doppler_path != 1) else zero_h
                    if h_win < 0 or h_win == zero_h or h_win >= len(bank["scales"]):
                        hit_subs.append(subs)
                        doppler_scales.append(1.0)
                    else:
                        if h_win not in hyp_subs_cache:
                            trial = self._base.copy()
                            trial.transmit = record.transmit
                            core.pulse_compress(trial, window="none", doppler_scale=float(bank["scales"][h_win]), backend=self.backend)
                            trial.samples.start_time = trial.samples.start_time + float(bank["shifts"][h_win])
                            _set_state(trial, compressed=True, replica_window="none")
                            hyp_subs_cache[h_win] = elevation.row_records(trial, rows)
                        hit_subs.append(hyp_subs_cache[h_win])
                        doppler_scales.append(float(bank["scales"][h_win]))
            got = elevation.estimate(record, rows, subs, el_hits, background, frame,
                                     el_cfg, noise_weight=sum(elevation.weight_power(len(r), window) for r in rows),
                                     range_cell=cfg["range_cell_m"], backend=self.backend,
                                     hit_subs=hit_subs, doppler_scales=doppler_scales)
            self._base = None
            for i, e in zip(order, got):
                els[i] = e
            water = el_cfg["water_depth"] or record.environment.water_depth
            water = float(water) if water and np.isfinite(water) and water > 0.0 else None
            sound = record.environment.sound_speed
            profile = None                         # depth along a ray instead of the straight line
            own_depth = float(origin[2] - el_cfg["surface_z"])
            if ladder is not None:
                if ladder["depth"]:                # climbed already, for the rays' sector
                    profile = (ladder["depth"], ladder["speed"])
            elif self._ladder is not None and el_cfg["depth"]:
                # The best rung this ping: fed from the record, so a replay climbs the ladder the same way.
                measured = self._ladder.absorb(record, el_cfg["surface_z"]) or bool(cfg.get("sound_speed"))
                ssp = el_cfg["ssp"] or {"depth": [], "speed": []}
                ladder = ping_profile(int(record.transmit.time_ns), float(origin[0]), float(origin[1]), own_depth, float(sound), bool(measured),
                                               water if water is not None else float("nan"), ssp["depth"], ssp["speed"],
                                               float(el_cfg["gradient_per_s"] or 0.0), float(el_cfg["gradient_sigma_per_s"]))
                if ladder["depth"]:
                    profile = (ladder["depth"], ladder["speed"])
            elif el_cfg["ssp"]:
                profile = (el_cfg["ssp"]["depth"], el_cfg["ssp"]["speed"])
            if profile is None and el_cfg["gradient_per_s"] is not None:
                profile = elevation.gradient_profile(origin[2] - el_cfg["surface_z"], sound, float(el_cfg["gradient_per_s"]), water)
        # hook: the water this ping's rays go through (libs/live raytrace.hpp), opt-in: the multipath depth with `rays`, the
        # coverage picture, and the profile ensemble. One row has no elevation, but it has a ladder all the same.
        # Mirrors the C++ chain's hook; the profile itself is assembled by the same C++ function (water_profile).
        from .elevation import DEFAULTS as EL_DEFAULTS
        ecfg = self._elevation if self._elevation is not None else EL_DEFAULTS
        want_rays = (self._multipath is not None and bool(self._multipath.cfg["rays"])) or self._coverage is not None
        ensemble_on = el_cfg is not None and el_cfg["depth"] and bool((ecfg["profile"] or {}).get("ensemble"))
        rays_water, rays_depth = None, float(origin[2] - ecfg["surface_z"])
        rays_bottom = ecfg["water_depth"] or record.environment.water_depth
        rays_bottom = float(rays_bottom) if rays_bottom and np.isfinite(rays_bottom) and rays_bottom > 0.0 else float("nan")
        if want_rays or ensemble_on:
            from .elevation import profile_options as _profile_options
            if ladder is None and self._ladder is not None and want_rays:
                measured = self._ladder.absorb(record, ecfg["surface_z"]) or bool(cfg.get("sound_speed"))
                ssp_ = ecfg["ssp"] or {"depth": [], "speed": []}
                ladder = ping_profile(int(record.transmit.time_ns), float(origin[0]), float(origin[1]), rays_depth,
                                               float(record.environment.sound_speed), bool(measured), rays_bottom, ssp_["depth"], ssp_["speed"],
                                               float(ecfg["gradient_per_s"] or 0.0), float(ecfg["gradient_sigma_per_s"]))
            ssp_ = ecfg["ssp"] or {"depth": [], "speed": []}
            rays_water = core.live_water_profile(_profile_options(ecfg["profile"]) if ecfg["profile"] is not None else None, ladder, ssp_["depth"],
                                                 ssp_["speed"], ecfg["gradient_per_s"] is not None, float(ecfg["gradient_per_s"] or 0.0),
                                                 float(ecfg["gradient_sigma_per_s"]), rays_depth, float(record.environment.sound_speed), rays_bottom)
        arcs = el_cfg is not None and el_cfg["ray_method"] == "arcs"

        def ensemble_span(level, rng, depth_m):
            """The same arrival through every member of the profile ensemble: where the depth may lie."""
            if rays_water is None or not rays_water["ensemble"]:
                return {}
            zs = [depth_m] + [ecfg["surface_z"] + core.ray_depth_arcs(rays_depth, level, rng, rays_water["depth"], member, 0.0 if np.isnan(rays_bottom) else rays_bottom, float(sound))
                              for member in rays_water["ensemble"]]
            return {"depth_ensemble_m": [float(min(zs)), float(max(zs))]}

        axis = axis / max(np.linalg.norm(axis), 1e-12)
        side = 1.0 if look == "starboard" else -1.0
        broadside = side * np.array([-axis[1], axis[0]])

        def world_bearing(b):
            """D-420: a detection's world NED bearing (rad from north towards east) from its bearing off broadside."""
            lk = np.sin(b) * axis + np.cos(b) * broadside
            return float(np.arctan2(lk[1], lk[0]))

        def bend(level, rng, wb=0.0):
            """What the angle cannot know: how the ray bent on the way. The prior alone, or what the profile's rung claims
            (with a provenance, elevation.profile.supplied.source: how far its cast holds, the cap its error obeys, the full
            tilt as well; libs/live chain.cpp the same). D-420: with a section, its sigma tilted along the bearing `wb`."""
            if env_on:
                rung = ladder is not None and bool(ladder["depth"])
                g_cap = ladder["gradient_sigma"] if (rung and np.isfinite(ladder["gradient_sigma"])) else float(el_cfg["gradient_sigma_per_s"])
                return float(self._env.depth_sigma(own_depth, float(level), float(rng), float(wb), float(g_cap),
                                                   bool(rung and ladder["nonlinear"]), float(sound)))
            if ladder is not None and ladder["depth"]:
                sig = core.live_sigma_at_range(ladder["sigma"], ladder["sigma_far"], ladder["cast_distance"], ladder["decorrelation"], float(rng))
                g_cap = ladder["gradient_sigma"] if np.isfinite(ladder["gradient_sigma"]) else float(el_cfg["gradient_sigma_per_s"])
                if arcs:
                    return core.live_profile_depth_sigma(own_depth, level, rng, ladder["depth"], ladder["speed"], sig,
                                                         float(g_cap), water or 0.0, True, bool(ladder["nonlinear"]), float(sound))
                return core.live_profile_depth_sigma(own_depth, level, rng, ladder["depth"], ladder["speed"], sig,
                                                     float(g_cap), water or 0.0, False, bool(ladder["nonlinear"]), float(sound))
            return elevation.refraction_sigma(rng, sound, el_cfg["gradient_sigma_per_s"])

        def multipath_term(level, rng, sigma, depth_m, secondary: bool = False):
            """What echoes sharing the range cell add to a depth read at `level` with the angle's own sigma (rad): the
            term in metres and the report's members (elevation.multipath_sigma; the C++ chain's own function)."""
            if el_cfg is None or el_cfg["multipath_sigma"] is None or limit_water is None or not limit_water[0]:
                return 0.0, {}
            if secondary:
                has_bot = water is not None and water > 0.0
                deepest = float(water) if has_bot else float(el_cfg["multipath_sigma"].get("max_depth_m", 500.0))
                d_rel = float(np.clip(depth_m - el_cfg["surface_z"], 0.0, deepest))
                extra_m = float(np.hypot(0.5 * deepest - d_rel, deepest / np.sqrt(12.0))) if deepest > 0.0 else 0.0
                own_sig = float(rng * np.cos(level) * sigma)
                members = {"depth_unresolved_sigma_m": extra_m, "depth_multipath_limited": bool(extra_m >= own_sig),
                           "depth_unresolved_echoes": 2, "depth_unresolved_span_m": [0.0, deepest]}
                if not has_bot:
                    members["depth_unresolved_assumed"] = (f"water depth unknown: no bottom echoes, surface echoes only, "
                                                           f"target anywhere down to {deepest:.10g} m")
                return extra_m, members
            wf = record.transmit.waveform
            f_lo, f_hi = min(wf.f_start, wf.f_stop), max(wf.f_start, wf.f_stop)
            band = f_hi - f_lo if f_hi > f_lo else 1.0 / wf.duration
            tall = float(np.max(frame.heights) - np.min(frame.heights))
            lim = core.elevation_multipath_limit(
                limit_water[0], limit_water[1], water or 0.0, own_depth, rng, level, sigma, float(depth_m - el_cfg["surface_z"]), 0.5 * sound / band,
                sound / (0.5 * (f_lo + f_hi)) / tall if tall > 0.0 else 2.0, el_cfg["arrival"] == "first", float(el_cfg["first_arrival_db"]),
                float(el_cfg.get("ambiguity_sigma", 3.0)), int(el_cfg["multipath_sigma"].get("bounces", 2)),
                float(el_cfg["multipath_sigma"].get("max_depth_m", 500.0)))
            extra_m = float(lim["extra"])
            if not lim["explained"] and float(lim["deepest"]) > 0.0:
                deepest = float(lim["deepest"])
                d_rel = float(np.clip(depth_m - el_cfg["surface_z"], 0.0, deepest))
                extra_m = float(np.hypot(0.5 * deepest - d_rel, deepest / np.sqrt(12.0)))
            return extra_m, json.loads("{" + lim["members"] + "}")

        hit_outside_water = [False] * len(hits)
        hit_secondary = [False] * len(hits)
        if el_cfg is not None and el_cfg["depth"]:
            for j, ej in enumerate(els):
                if ej is None or not ej.valid or ej.ambiguous:
                    continue
                level_j = float(np.arcsin(np.clip(-ej.world[2], -1.0, 1.0)))
                image_j = float(origin[2] + ej.range * ej.world[2])
                # The straight-line image has not received the section correction.
                image_sigma = (elevation.refraction_sigma(ej.range, sound, el_cfg["gradient_sigma_per_s"]) if env_on
                               else bend(level_j, ej.range, world_bearing(hits[j].bearing)))
                sig_j = float(np.hypot(ej.range * np.cos(level_j) * ej.sigma, image_sigma))
                hit_outside_water[j] = bool(elevation.outside_water(image_j, sig_j, water, el_cfg["surface_z"],
                                                                    el_cfg["classify_sigma"], el_cfg["water_depth_sigma_m"]))
        if hits:
            from .elevation import tx_position as _tx_pos
            surf_z_ = float(el_cfg["surface_z"]) if el_cfg is not None else 0.0
            own_mp_depth = max(0.0, float(origin[2]) - surf_z_, float(_tx_pos(record)[2]) - surf_z_)
            water_mp = float(water) if (el_cfg is not None and water is not None and water > 0.0) else (
                float(record.environment.water_depth) if np.isfinite(record.environment.water_depth) and record.environment.water_depth > 0.0 else 0.0)
            mp_sig_cfg = (el_cfg["multipath_sigma"] or {}) if (el_cfg is not None and el_cfg["multipath_sigma"] is not None) else {}
            max_mp_depth = water_mp if water_mp > 0.0 else float(mp_sig_cfg.get("max_depth_m", 500.0))
            mp_bounces = max(1, int(mp_sig_cfg.get("bounces", 2)))
            mp_gate = float(getattr(self, "_multipath_bearing", float("nan")))
            r_first = [float(h.first_range if np.isfinite(h.first_range) else h.range) for h in hits]
            for i_, hi_ in enumerate(hits):
                for j_, hj_ in enumerate(hits):
                    if i_ == j_:
                        continue
                    if core.live_is_secondary_multipath_arrival(r_first[i_], float(hi_.bearing), float(hi_.snr_db),
                                                                r_first[j_], float(hj_.bearing), float(hj_.snr_db),
                                                                hit_outside_water[j_], own_mp_depth, water_mp, max_mp_depth,
                                                                mp_bounces, mp_gate):
                        hit_secondary[i_] = True
                        break

        if self._origin is None:
            self._origin, self._t0 = origin.copy(), record.transmit.time_ns
        elif record.transmit.time_ns <= self._last_ns:
            # No time since the ping before (a source without timestamps; sonar-4bs): counted, and with a ping interval
            # given the tracker's clock advances by it. Ordinary pings (increasing transmit times) never come here: their
            # clock is as before, bit for bit. libs/live chain.cpp the same.
            if not self.pings_without_time:
                self._warn_without_time()
            self.pings_without_time += 1
            if self._ping_interval_ns:
                self._clock_offset_ns += self._last_ns - record.transmit.time_ns + self._ping_interval_ns
        self._last_ns = record.transmit.time_ns
        t = (record.transmit.time_ns - self._t0 + self._clock_offset_ns) * 1e-9
        # A monostatic echo shows the target where it was when the sound reached it: transmit + range / c, with the c that
        # turned the two-way time into range (the record's, after `sound_speed`). D-156; libs/live chain.cpp the same.
        c_range = float(record.environment.sound_speed)
        local = []
        extra = [None] * len(hits)             # what elevation adds to each detection's report
        # The range each detection reports and is timed by: the detector's, or with the leading edge (D-158) the
        # elevation's own where the elevation places it (below), so that its position, range_m and time are one range.
        out_range = [h.range for h in hits]
        placed_by_elevation = chain_range_estimate(cfg) == "first"
        # sonar-fyj (opt-in): the LFM coupling of the ownship's own motion, factor x its closing speed along each line of
        # sight (the mean of the transmit and receive poses' velocities, from navigation), added to the range.
        # A velocity that is not finite is not known: no correction then (the factor 0), rather than a NaN range.
        v_own = 0.5 * (np.asarray(record.geometry.tx_pose.velocity, dtype=float) + np.asarray(record.geometry.rx_pose.velocity, dtype=float))
        # With the Doppler bank on, every hypothesis' map is aligned to the zero one (doppler.hypothesis_maps): a detection shows
        # where it shows without the bank, coupling and all, and carries the bank's range rate. The correction then takes the
        # bank's estimate as each detection's closing speed (-range_rate: the target's part and the own ship's together), and
        # `full` moves no track further: its target part is in every detection already (no double correction; libs/live the same).
        rd_mode = chain_range_doppler(cfg, record)
        sweep_factor = detect.sweep_range_doppler_factor(record.transmit.waveform) if rd_mode != "off" else 0.0
        rd_factor = sweep_factor if (np.all(np.isfinite(v_own)) or bank is not None) else 0.0

        def closing(h, u):
            if bank is not None:
                return -h.range_rate if np.isfinite(h.range_rate) else 0.0
            return float(v_own[:len(u)] @ u)
        # D5 (opt-in): the platform for a detection's range rate, in the tracker's frame (across = east, forward = north,
        # relative to the first ping's origin), and its velocity over ground (navigation's; not finite: the rate is not used).
        tr_cfg = cfg["tracker"]
        own_xy = origin[:2] - self._origin[:2]
        # sonar-iiql: echo time to horizontal range through the record's sound-speed profile (libs/live range_map.hpp, the
        # one class both engines map with), the default (`range_mapping: auto`) for a record that carries a profile of more
        # than one speed; without one, or mode flat, the record's one speed, bit for bit. The bed: range_mapping.water_depth_m,
        # elevation.water_depth, the record's, coverage.water_depth_m. A detection the profile's map (D-353) placed on a
        # curved path keeps that range. libs/live chain.cpp the same.
        rm_on = False
        rm_extra = [None] * len(hits)
        rm_shift = [0.0] * len(hits)           # the mapped correction, carried to the detection's other ranges in the report
        if self._range_map is not None and hits:
            rm_water = _positive(record.environment.water_depth)     # the override, range_mapping.water_depth_m, is the mapper's
            rm_surface = float(self._elevation["surface_z"]) if self._elevation is not None else 0.0
            rm_wd = float("nan") if rm_water is None else rm_water
            # D-420: with a section this ping, one table per azimuth sector through it, read along each detection's bearing.
            rm_on = bool(self._range_map.prepare_section(record, float(origin[2]) - rm_surface, rm_wd, self._env.section, float(self._env.sigma_floor))
                         if env_on else self._range_map.prepare(record, float(origin[2]) - rm_surface, rm_wd))
        rm_ref = subs[0] if (self._imaging is not None and subs and hits) else record   # sample_ref_rec in chain.cpp
        for i, h in enumerate(hits):
            look = np.sin(h.bearing) * axis + np.cos(h.bearing) * broadside
            rm = None
            if rm_on:
                # The two-way time as a one-speed range: the map's, or through the profile's map (D-353) the travel time its
                # curved path stands for; the table maps that time whatever path the map assumed (libs/live chain.cpp the same).
                r_time = self._sample_range(rm_ref, h.range, h.bearing) if self._imaging is not None else float(h.range)
                margin = float(h.snr_db) - float(cfg["min_snr_db"]) if np.isfinite(h.snr_db) else float("inf")
                rm = (self._range_map.map_at_bearing(float(r_time), margin, world_bearing(h.bearing)) if env_on
                      else self._range_map.map(float(r_time), margin))   # (range, correction, sigma, status); the leading edge's margin
                rm_shift[i] = float(rm[0]) - float(h.range) if rm[3] == "profile" else 0.0
                rm_extra[i] = {"range_mapping": rm[3], "range_mapping_source": "section" if env_on else "record", "range_flat_m": float(r_time),
                               **({"range_mapping_bed": self._range_map.bed_source} if self._range_map.bed_source else {}),
                               **({"range_mapping_depth_m": dz_[0], "range_mapping_depth_interval_m": [dz_[1], dz_[2]]}
                                  if (dz_ := list(self._range_map.depths)) else {}),
                               **({"range_mapping_sigma_m": rm[2]} if rm[3] == "profile" else {})}
            rm_mapped = rm is not None and rm[3] == "profile"
            h_base = rm[0] if rm_mapped else h.range
            h_range = h_base + rd_factor * closing(h, look[:2]) if rd_factor else h_base
            out_range[i] = h_range
            p = origin[:2] - self._origin[:2] + h_range * look
            depth = depth_sigma = float("nan")
            alternatives = None
            e = els[i]
            if el_cfg is not None:
                extra[i] = {"elevation_deg": None}
            if e is not None and e.valid:
                u = np.asarray(e.world)
                level = float(np.arcsin(np.clip(-u[2], -1.0, 1.0)))       # elevation above the horizontal, roll and pitch applied
                extra[i] = {"elevation_deg": float(np.degrees(level)), "elevation_sigma_deg": float(np.degrees(e.sigma)),
                            "elevation_quality": e.quality, "elevation_ambiguous": e.ambiguous}
                if el_cfg["correct_bearing"] and not e.ambiguous and self._imaging is None:
                    # The line array gave the cone angle; with the elevation the horizontal bearing follows. Through the
                    # profile (D-353) the map's bearing is the horizontal one already and its range the curved path's: the
                    # elevation replaces neither (libs/live chain.cpp the same).
                    e_base = e.range + rm_shift[i] if rm_mapped else e.range     # sonar-iiql: the profile's part, as the row's
                    e_range = e_base + rd_factor * closing(h, u) if rd_factor else e_base    # sonar-fyj, along its own line
                    p = origin[:2] - self._origin[:2] + e_range * u[:2]
                    if placed_by_elevation:
                        # D-158: placed at the elevation's range (the earliest arrival of the window searched about the
                        # centroid, elevation.arrival first; else its strongest): its range_m and time are that range too.
                        # With centroid given, as before D-158: placed there, reported and timed at the centroid.
                        out_range[i] = float(e_range)
                    extra[i].update(cone_bearing_deg=float(np.degrees(h.bearing)),
                                    bearing_deg=float(np.degrees(np.arctan2(u[:2] @ axis, u[:2] @ broadside))))
                elif el_cfg["correct_bearing"] and self._imaging is None:
                    # An ambiguous elevation is one of several candidates, and which is picked changes from ping to ping:
                    # placing the detection by it would move it by the range times the difference between their cosines
                    # (a kilometre at 12 km) and break its track. The row's own bearing and the slant range are kept, and said.
                    extra[i]["bearing_corrected"] = False
                if e.ambiguous and e.alternatives:
                    extra[i]["elevation_alternatives_deg"] = [float(np.degrees(np.arcsin(np.clip(-w[2], -1.0, 1.0)))) for w in e.alternatives]
                if el_cfg["depth"]:
                    image = float(origin[2] + e.range * u[2])             # straight-line depth: outside the water for a bounce
                    sigma_z = float(e.range * np.cos(level) * e.sigma)    # from the angle: noise, roll, attitude timing
                    folded, path = (elevation.fold_depth(image, water, el_cfg["surface_z"]) if el_cfg["fold"]
                                    else (image, "direct"))
                    if env_on:
                        # D-420: back along the ray through the range-dependent section, along the detection's bearing.
                        folded = el_cfg["surface_z"] + float(self._env.ray_depth(float(origin[2] - el_cfg["surface_z"]), level, float(e.range),
                                                                                  world_bearing(h.bearing), float(sound)))
                    elif profile is not None:
                        # Back along the ray through the profile, not the straight line.
                        folded = el_cfg["surface_z"] + elevation.ray_depth(origin[2] - el_cfg["surface_z"], level, e.range, profile[0], profile[1], water,
                                                                           method=el_cfg["ray_method"], sound_speed=sound)
                    # What the angle cannot know: the gradient along the path, and the water depth a bottom bounce is folded about.
                    bent = bend(level, e.range, world_bearing(h.bearing))
                    fold_sigma = 2.0 * el_cfg["water_depth_sigma_m"] if path in ("bottom", "multiple") else 0.0
                    extra[i].update(depth_m=folded, depth_sigma_m=float(np.sqrt(sigma_z**2 + bent**2 + fold_sigma**2)),
                                    depth_refraction_sigma_m=bent, image_depth_m=image, path=path)
                    if ladder is not None:
                        extra[i]["depth_profile_source"] = ladder["rung"]
                    extra[i].update(ensemble_span(level, e.range, folded))
                    depth, depth_sigma = image, sigma_z
                    more, members = multipath_term(level, float(e.range), float(e.sigma), folded, hit_secondary[i])
                    if members:
                        # What the rows cannot know: which of the echoes sharing the range cell they read. It is the same
                        # boundary ping after ping, so the track's filter is not given it to average (the track's sigma gains it).
                        extra[i].update(members)
                        extra[i]["depth_sigma_m"] = float(np.sqrt(sigma_z**2 + bent**2 + fold_sigma**2 + more**2))
                    if e.ambiguous:
                        # The track, if it has a depth already, takes the candidate that fits it.
                        alternatives = [float(origin[2] + e.range * w[2]) for w in e.alternatives]
            # The tracker's measurement is (range, bearing) about the frame origin, across then forward.
            local.append(detect.Detection(float(np.hypot(*p)), float(np.arctan2(p[1], p[0])), h.snr_db, h.cells, depth, depth_sigma,
                                          depth_alternatives=alternatives, time=t + float(out_range[i]) / c_range,
                                          range_sigma=h.range_sigma))       # a tone's coarse range (D3); NaN: the tracker's
            if bank is None and h.doppler_path != 1:
                pw_ = record.transmit.waveform
                sweep_ = float(pw_.f_stop) - float(pw_.f_start)
                m_ = local[-1]
                if pw_.type in (core.WaveformType.Lfm, core.WaveformType.Hfm) and sweep_ != 0.0:
                    m_.rd_coupling = detect.sweep_range_doppler_factor(pw_)
                elif pw_.type == core.WaveformType.Arbitrary and sweep_ != 0.0 and rd_mode == "off":
                    m_.rd_coupling = float(pw_.f_stop) * float(pw_.duration) / sweep_
                if np.isfinite(m_.rd_coupling):
                    m_.rd_ownship_removed = bool(rd_factor != 0.0)
                    m_.platform_x, m_.platform_y = float(own_xy[1]), float(own_xy[0])
                    m_.platform_vx, m_.platform_vy = float(v_own[1]), float(v_own[0])
            if tr_cfg["range_rate"] != "off":
                m_ = local[-1]
                m_.range_rate, m_.range_rate_step = float(h.range_rate), float(h.range_rate_step)
                m_.range_rate_sigma = range_rate_sigma(h, tr_cfg["range_rate"], tr_cfg["range_rate_from"],
                                                       float(tr_cfg["range_rate_nav_sigma_m_s"]))
                m_.platform_x, m_.platform_y = float(own_xy[1]), float(own_xy[0])
                m_.platform_vx, m_.platform_vy = float(v_own[1]), float(v_own[0])
        obs_win = None
        if ranges is not None and len(ranges):
            win_lo, win_hi = float(ranges[0]), float(ranges[-1])
            if self._reference is not None and not self._reference.get("dedicated"):
                c_ref = float(record.environment.sound_speed)
                s_ref = record.samples
                t_open, t_close = s_ref.start_time, s_ref.start_time + s_ref.n_samples / s_ref.sample_rate
                pulse_d, burst_d = record.transmit.waveform.duration, float(self._reference["duration"])
                win_lo = max(win_lo, 0.5 * c_ref * (t_open + float(self._reference["lead"]) + burst_d))
                win_hi = min(win_hi, 0.5 * c_ref * (t_close - float(self._reference["tail"]) - pulse_d - burst_d))
            first_shape = getattr(self, "_first_window_shape", None)
            if first_shape is None:
                self._first_window_shape = (win_lo, win_hi)
            elif abs(win_lo - first_shape[0]) > 1e-3 or abs(win_hi - first_shape[1]) > 1e-3:
                self._mixed_window = True
            if getattr(self, "_mixed_window", False) and self.tracker is not None:
                obs_win = {"active": True, "min_range": win_lo, "max_range": win_hi,
                           "origin_x": float(own_xy[1]), "origin_y": float(own_xy[0]),
                           "margin": 2.0 * float(self.tracker.range_sigma)}
        if self.tracker is not None:
            self.tracker.last_tap = None
        detector_tap, self._detector_tap = getattr(self, "_detector_tap", None), None
        tracks = self.tracker.update(t, local, obs_win) if self.tracker is not None else []      # D3: a tone-only ping before the first sweep
        evidence = [] if "classifier" in self._chain_taps else None   # the opt-in classifier tap, read only
        c = cfg["classify"]
        own = origin[:2] - self._origin[:2]
        mp = dict(c["multipath"], bearing=getattr(self, "_multipath_bearing", float("nan")), origin=(own[1], own[0])) if c.get("multipath") else None
        walls_tr = [dict(w, px=w["py"] - float(self._origin[1]), py=w["px"] - float(self._origin[0]),
                         nx=w["ny"], ny=w["nx"],
                         t_lo=-w["t_hi"] if w["bounded"] else 0.0, t_hi=-w["t_lo"] if w["bounded"] else 0.0)
                    for w in classify.check_walls(c.get("walls"))]
        # Positions at the report's time (the ping's transmit time), not at each track's last detection (D-156). Echo
        # grouping after the elevation step below, which finds the bounces (sonar-bal).
        classes = classify.classify_tracks(tracks, min_speed=c["min_speed"], static_speed=c["static_speed"],
                                           max_fit_rms=c["max_fit_rms"], multipath=None, detections=c.get("detections"), time=t,
                                           outlier_alpha=c["outlier_alpha"], max_fit_rms_bearing=getattr(self, "_fit_rms_bearing", 0.0),
                                           origin=(own[1], own[0]), evidence=evidence,
                                           range_rate=cfg["tracker"]["range_rate"] != "off",
                                           max_step_fraction=c["max_step_fraction"])
        if rd_mode == "full" and bank is None:
            # sonar-fyj, sonar-o6tv: the target's own part, from its fitted velocity, on the reported position (before anything reads it).
            classify.shift_for_target_doppler(classes, sweep_factor, (own[1], own[0]))
        track_extra = {}
        bounces = []                           # tracks whose straight-line depth lies outside the water
        if el_cfg is not None and el_cfg["depth"]:
            by_id = {tr.id: tr for tr in tracks}
            for c_ in classes:
                tr = by_id[c_.id]
                if not np.isfinite(tr.depth):
                    track_extra[c_.id] = {"depth_m": None}
                    continue
                slant = float(np.hypot(np.hypot(c_.position[1] - own[0], c_.position[0] - own[1]), tr.depth - origin[2]))
                wb_track = float(np.arctan2(c_.position[0] - own[1], c_.position[1] - own[0]))   # D-420: the track's world bearing
                bent = bend(float(np.arcsin(np.clip((origin[2] - tr.depth) / slant, -1.0, 1.0))), slant, wb_track)
                folded, path = (elevation.fold_depth(tr.depth, water, el_cfg["surface_z"]) if el_cfg["fold"] else (tr.depth, "direct"))
                fold_sigma = 2.0 * el_cfg["water_depth_sigma_m"] if path in ("bottom", "multiple") else 0.0
                # The filter averages what differs from ping to ping; the bending of the ray does not.
                sigma_z = float(np.sqrt(tr.depth_var + bent**2 + fold_sigma**2))
                if env_on:
                    folded = el_cfg["surface_z"] + float(self._env.ray_depth(float(origin[2] - el_cfg["surface_z"]),
                                                                              float(np.arcsin((origin[2] - tr.depth) / slant)), float(slant),
                                                                              wb_track, float(sound)))
                elif profile is not None:
                    # The track's straight-line depth as an arrival angle at its range, then along the ray.
                    folded = el_cfg["surface_z"] + elevation.ray_depth(origin[2] - el_cfg["surface_z"], float(np.arcsin((origin[2] - tr.depth) / slant)),
                                                                       slant, profile[0], profile[1], water, method=el_cfg["ray_method"],
                                                                       sound_speed=sound)
                track_extra[c_.id] = {"depth_m": folded, "depth_sigma_m": sigma_z, "path": path}
                track_extra[c_.id].update(ensemble_span(float(np.arcsin(np.clip((origin[2] - tr.depth) / slant, -1.0, 1.0))), slant, folded))
                level_ = float(np.arcsin(np.clip((origin[2] - tr.depth) / slant, -1.0, 1.0)))
                more, members = multipath_term(level_, slant, float(np.sqrt(tr.depth_var) / (slant * max(np.cos(level_), 1e-6))), folded)
                if members:
                    # The same boundary echoes ping after ping: what they add is not averaged away by the filter.
                    track_extra[c_.id].update(members)
                    track_extra[c_.id]["depth_sigma_m"] = float(np.hypot(sigma_z, more))
                if ladder is not None:
                    track_extra[c_.id]["depth_profile_source"] = ladder["rung"]
                image_sigma = elevation.refraction_sigma(slant, sound, el_cfg["gradient_sigma_per_s"]) if env_on else bent
                if el_cfg["classify"] and elevation.outside_water(tr.depth, float(np.hypot(np.sqrt(tr.depth_var), image_sigma)), water, el_cfg["surface_z"],
                                                                  el_cfg["classify_sigma"], el_cfg["water_depth_sigma_m"]):
                    bounces.append(c_.id)      # its straight-line depth is above the surface or below the bottom: a bounce
        # A bounce is multipath; before echo grouping, so that it is never a group's object (sonar-bal: made multipath
        # after grouping, an object left its members a parent that was itself multipath). classify.group_echoes.
        before_grouping = [(c_.kind, c_.parent) for c_ in classes] if evidence is not None else None
        group_bed = bool(c.get("multipath_static"))
        if mp or group_bed or walls_tr:
            if mp:
                classify.group_echoes(classes, mp, bounces)
            if group_bed:
                mp_cfg = c.get("multipath") or {}
                max_ex = float(mp_cfg["max_excess_range"]) if "max_excess_range" in mp_cfg else 6.0
                classify.group_bed_echoes(classes, origin=(own[1], own[0]), max_excess_range=max_ex,
                                          bearing=float(getattr(self, "_multipath_bearing", 0.05235987755982988)),
                                          velocity=float(mp_cfg.get("velocity", 2.5)), bounces=bounces)
            if walls_tr:
                mp_cfg = c.get("multipath") or {}
                classify.group_wall_ghosts(classes, walls_tr, origin=(own[1], own[0]),
                                           max_fit_rms=c["max_fit_rms"],
                                           max_fit_rms_bearing=float(getattr(self, "_fit_rms_bearing", 0.0)),
                                           static_speed=float(c["static_speed"]),
                                           velocity=float(mp_cfg.get("velocity", 2.5)), bounces=bounces)
        else:
            for c_ in classes:
                if c_.id in bounces:
                    c_.kind = "multipath"
        if evidence is not None:
            classify.evidence_after_grouping(evidence, before_grouping, classes, bounces)
        report = {
            "ping": index, "sequence": int(record.metadata.sequence), "time_ns": int(record.transmit.time_ns),
            "ownship_xyz": [float(v) for v in origin], "pings_without_nav": self.pings_without_nav,
            # only when some ping had no velocity from navigation (sonar-8is): every other line is the one it was
            **({"pings_without_velocity": self.pings_without_velocity} if self.pings_without_velocity else {}),
            **({"pings_without_time": self.pings_without_time} if self.pings_without_time else {}),       # sonar-4bs
            # D-353: map points held at the one-speed delay this ping (no boundary-free path); only with the profile on
            **({"imaging_fallback_pixels": self._take_imaging_fallbacks()} if self._imaging is not None else {}),
            "sync": sync_facts,
            "detections": [dict({"range_m": out_range[i_], "bearing_deg": float(np.degrees(h.bearing)), "snr_db": h.snr_db},
                                **({"extent_m": h.extent, "first_range_m": h.first_range + rm_shift[i_] if rm_shift[i_] else h.first_range}
                                   if np.isfinite(h.extent) else {}),
                                **({"arrivals": [[a[0] + rm_shift[i_], *a[1:]] if rm_shift[i_] else list(a) for a in h.arrivals]}
                                   if h.arrivals and len(h.arrivals) > 1 else {}), **(x or {}),
                                **(rm_extra[i_] or {}),                    # sonar-iiql: only where the record's profile was used or failed
                                **env_extra,                               # D-420: only where a section was carried or configured
                                # opt-in (D4; owner question 6): the bank's coarse range rate and its resolution
                                **({"range_rate_m_s": _finite(h.range_rate), "range_rate_step_m_s": _finite(h.range_rate_step)}
                                   if (bank is not None or tone_run_) and cfg["doppler"]["report"] else {}),
                                # D3: which path found it, with the tone path on
                                **({"doppler_path": ("sweep", "tone", "both")[h.doppler_path]}
                                   if tone_run_ and cfg["doppler"]["report"] else {}))
                           for i_, (h, x) in enumerate(zip(hits, extra))],
            "tracks": [{"id": c_.id, "kind": c_.kind, "parent": c_.parent,
                        # World coordinates: x north, y east, metres, in the frame the records use.
                        "x": float(c_.position[1] + self._origin[0]), "y": float(c_.position[0] + self._origin[1]),
                        "vx": c_.velocity[1], "vy": c_.velocity[0], "speed_m_s": c_.speed,
                        "range_m": float(np.hypot(c_.position[1] - own[0], c_.position[0] - own[1])),
                        "mean_snr_db": c_.mean_snr_db, "seen": c_.seen, **track_extra.get(c_.id, {})} for c_ in classes],
            "processing_seconds": time.perf_counter() - t_wall,
        }
        if self._blank_range is not None:
            report["blanking"] = {"min_range_m": float(self._blank_range), "mode": self._blanking["mode"]}
        if el_cfg is not None:
            report["rows"] = len(rows)
        if ladder is not None:
            report["profile"] = {"rung": ladder["rung"]}
            if ladder["bins"] > 0:
                report["profile"].update(bins=int(ladder["bins"]), span_m=[ladder["span_lo"], ladder["span_hi"]])
            if ladder["check"]:                # the own-ship sound-speed check (elevation.profile.supplied.svs_check)
                report["profile"]["svs_check"] = ladder["check"]
                if np.isfinite(ladder["misfit"]):
                    report["profile"].update(svs_misfit_m_s=float(ladder["misfit"]), svs_misfit_sigma_m_s=float(ladder["misfit_sigma"]))
            if ladder["decorrelation"] > 0.0:
                report["profile"]["cast_distance_m"] = float(ladder["cast_distance"])
        if self._multipath is not None:        # hook: adds report members only
            mp_ref_rec = subs[0] if subs else record
            mp_sr_fn = (lambda r_m, b: self._sample_range(mp_ref_rec, r_m, b)) if self._imaging is not None else None
            self._multipath.annotate(record, report, origin, hits, local, self._origin, rows=rows,
                                     surface_z=el_cfg["surface_z"] if el_cfg is not None else 0.0,
                                     water=water if el_cfg is not None else None, backend=self.backend, profile=rays_water,
                                     outside_water=hit_outside_water,
                                     bearing_gate=float(getattr(self, "_multipath_bearing", float("nan"))),
                                     sample_range_fn=mp_sr_fn)
        if self._coverage is not None:         # hook: one member of the report line, refreshed when something changed
            report.update(json.loads("{" + self._coverage.update(record, tuple(float(v) for v in origin), rays_bottom, rays_water,
                                                                    self._env if env_on else None, float(np.arctan2(broadside[1], broadside[0]))) + "}"))
        if cfg.get("cuda_graph"):
            report["cuda_graph_launches"] = self.cuda_graph_launches
        if self._grating_veto is not None:
            report["grating_vetoed"] = int(grating_vetoed)
        report = finite_or_null(report)           # null where libs/live writes null: a non-finite snr_db, for one
        if self._chain_taps:
            self.chain_taps = {"tracker": self.tracker.last_tap if self.tracker is not None else None,
                               "classifier": evidence, "detector": detector_tap}
            self.chain_taps = {n: self.chain_taps[n] for n in self._chain_taps}
        if tap:
            tap.json("report", report)
            for n in self._chain_taps:
                _write_chain_tap(tap, n, self.chain_taps[n])
        self.last = {"power": power, "ranges": ranges, "hits": hits, "classes": classes}
        return self._emit(report)

    def _take_imaging_fallbacks(self) -> int:
        n, self._imaging_fallbacks = self._imaging_fallbacks, 0
        return int(n)

    def _warn_without_time(self) -> None:
        """Said once, at the first ping whose transmit time did not increase over the ping before (sonar-4bs)."""
        how = ("the tracker's clock advanced by tracker.ping_interval_s" if self._ping_interval_ns
               else "without tracker.ping_interval_s the tracker has no time between such pings")
        warnings.warn("a ping's transmit time did not increase over the ping before (a source without timestamps?); "
                      f"counted in pings_without_time; {how}", RuntimeWarning, stacklevel=3)

    def _emit(self, report: dict) -> dict:
        report = finite_or_null(report)
        line = json.dumps(report, allow_nan=False)
        if self._report:
            self._report.write(line + "\n")
            self._report.flush()
        if self._udp:
            # A line too long for a datagram goes out as several complete lines ("part": [k, n]); it is never cut.
            sock, addr = self._udp
            datagrams = [line] if len(line) <= self.report_udp_max_bytes else split_report(report, self.report_udp_max_bytes)
            self.reports_split += len(datagrams) > 1
            for text in datagrams:
                try:
                    sock.sendto(text.encode(), addr)
                except OSError:
                    pass                       # nobody listening is not a reason to stop
        return report

    def run(self, source, max_pings: int | None = None) -> list[dict]:
        """Process every record a source yields."""
        reports = []
        for record in source:
            reports.append(self.process(record))
            if max_pings is not None and len(reports) >= max_pings:
                break
        return reports

    def close(self) -> None:
        if self._writer:
            self._writer.close()
        if self._report:
            self._report.close()
        if self._udp:
            self._udp[0].close()
        if self.nav is not None:
            self.nav.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
