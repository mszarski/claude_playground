"""Fast synthesis of a dense point seabed: impulses on a fine grid, one convolution with the pulse (sonar-43ov).

Opt-in on a `type: seafloor` scene item: `synthesis: convolution`. The item's scatterers are drawn exactly as
for the point bed (the same `seafloor_patch` call, the same generator, so every other item of the scene draws
the same numbers and the bed is the same world field: the same positions and complex Gaussian amplitudes, fixed
for the whole run, so every ping and every element samples the same field and the bed stays coherent across the
synthetic aperture). Only HOW their echoes are put into the record changes:

- point bed (the reference, `synthesis: points`, the default): each (scatterer, element) pair goes through the
  synthesis kernel, which evaluates the pulse sample by sample over its whole length (T fs samples a pair: 150 on
  the MINSAS scenes), with the delay warped across the pulse (no stop-and-hop) and the amplitude interpolated
  between 16 frequency knots (directivity and absorption across the band);
- `synthesis: convolution` (this module, `ours`): each pair adds four complex weights (a cubic Lagrange
  fractional delay) to that element's impulse train on a grid U times finer than the record's sampling; each
  element's train is then convolved once with the transmitted pulse (FFT) and decimated to the record's samples.
  The cost per pair is O(1) instead of O(T fs).

What the fast path approximates (stated limits, measured in docs/tasks/SAS_IMAGE_QUALITY.md section 14):
- one delay per pair: the arrival of the middle of the pulse, minus T/2; the time compression within the pulse by
  bins of kappa (each bin its own compressed pulse) and the remainder to first order on train 1;
- the amplitude across the band through BAND_KNOTS (4) knots, a cubic in time along the pulse (the transmit and
  element patterns and the absorption at each knot's instantaneous frequency; sonar-lnnh; two knots before): off the
  main lobe the record differs from the point kernel's by -58 to -67 dB of that patch's own energy with the
  second-order ramp (about -37 dB before it) (measured in
  docs/tasks/SAS_IMAGE_QUALITY.md section 14.4; near broadside -60 dB);
- straight paths only (the `free_field` tier): any other provider raises;
- shadows: straight-line visibility from the projector and from the array centre against the scene's occluders
  (as the point bed without the per-path treatment); no wake curtain, no cross-ping echoes, no INS trajectory
  table (the pose's first-order motion, as `synthesize_into` without one), no clock errors or element position
  errors (refused when the record carries them), no rotation-rate lever-arm velocity;
- the beam floor (`synthesis.beam_floor_db`) and the receive window cull exactly as for the point bed.

Engines (sonar-lnnh): on the C++ engine the whole ping is C++ (`core.SimConvSeabed`, libs/sim/src/conv_seabed.cpp:
cull, cone-limited shadows, preparation, trains, per-bin FFTs, decimation), on the ping's backend: the host, CUDA
(libs/sim/src/conv_seabed_cuda.cu: the bed uploaded once a run and kept on the device, every stage there, the trains
summed in fixed point so a record is the same run to run) or Metal (libs/sim/src/conv_seabed_metal.mm: the pairs on the
device, the rest on the host; written, never compiled). GPUSONAR_CONVBED_BACKEND=host keeps the host C++ on a device
ping. Mesh occluders are tested here (their visibility passed in as a mask); spheres, boxes and capsules in C++. The
NumPy engine keeps this module's NumPy code, the reference (`trains_numpy`); the C++ engine agrees with it to the
float tolerance stated in tests/python/test_conv_seabed_cpp.py.
"""

from __future__ import annotations

import dataclasses
import logging
import os

import numpy as np

from .. import _gpusonar as core
from . import engine as _engine
from . import stage_timer as _timer

METHODS = ("points", "convolution")

# Fine grid: at least this many fine samples per cycle of the highest baseband frequency of the pulse (ours: cubic
# Lagrange interpolation error at 1/16 of the fine rate is below -80 dB; measured in tests/python/test_fast_seabed.py).
SAMPLES_PER_CYCLE = 16.0
# Doppler bins (ours): a bin's compressed pulse is exact at its centre; the remainder's phase at the pulse's ends is at
# most this (rad) and is carried to second order on the whole amplitude polynomial (RAMP_ORDER), so the bins can be
# twice as wide as with the first-order ramp of sonar-43ov (0.15): measured in docs/tasks/SAS_IMAGE_QUALITY.md 9.4.
KAPPA_BIN_PHASE = 0.3
ARRIVAL_PASSES = 3
# Knots of the amplitude across the pulse (ours, sonar-lnnh): the patterns' sidelobes change across a 12 % band faster
# than a straight line follows (a scatterer 5 m ahead of broadside at 50 m on `sas_minsas_speckle`: -22.7 dB record error
# with two knots); 4 knots, a cubic, one more impulse train each.
BAND_KNOTS = 4
# Order of the time-compression remainder's phase ramp within a bin (sonar-lnnh): one more impulse train each.
RAMP_ORDER = 2


class FastBed:
    """One `synthesis: convolution` seabed: its fixed scatterers (positions [n, 3], complex amplitudes [n], unit
    normals [n, 3] or NaN for a horizontal bed)."""

    def __init__(self, positions, amplitudes, normals=None, label: str = "seabed"):
        self.positions = np.ascontiguousarray(positions, dtype=float)
        self.amplitudes = np.asarray(amplitudes, dtype=complex)
        n = len(self.positions)
        self.normals = (np.full((n, 3), np.nan) if normals is None
                        else np.ascontiguousarray(np.broadcast_to(np.asarray(normals, dtype=float), (n, 3))))
        self.label = label

    def __len__(self):
        return len(self.positions)


def _bounding_sphere(occ):
    """(centre [3], radius) enclosing an occluder of Scene.occluders, or None when not known (then every point is tested)."""
    kind, a, b = occ
    if kind == "sphere":
        return np.asarray(a, dtype=float), float(b)
    if kind == "box":
        lo, hi = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
    if kind == "capsule":
        p0, p1 = (np.asarray(v, dtype=float) for v in a)
        return 0.5 * (p0 + p1), 0.5 * float(np.linalg.norm(p1 - p0)) + float(b)
    v = None
    if kind == "mesh":                 # a TriangleMesh, or the MeshBVH a MeshShape registers (sim/mesh_targets.py)
        v = getattr(a, "vertices", None)
        if v is None:
            v = getattr(getattr(a, "mesh", None), "vertices", None)
    if v is not None and len(v):
        lo, hi = np.min(v, axis=0), np.max(v, axis=0)
        return 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
    return None


def _visible(scene, sensor, pts):
    """Scene.visible(sensor, pts), each occluder tested only on the points inside the cone from `sensor` that holds its
    bounding sphere (a line outside that cone cannot meet it): the same answer, at the cost of one dot product a point
    for the rest (ours; sonar-43ov)."""
    import dataclasses
    sensor = np.asarray(sensor, dtype=float)
    d = pts - sensor
    r = np.linalg.norm(d, axis=1)
    ok = np.ones(len(pts), dtype=bool)
    for occ in scene.occluders:
        one = dataclasses.replace(scene, occluders=[occ])
        bs = _bounding_sphere(occ)
        if bs is None:
            ok &= one.visible(sensor, pts)
            continue
        c, rad = bs
        to_c = c - sensor
        dist = float(np.linalg.norm(to_c))
        if dist <= rad * 1.001:                                      # the sensor inside the sphere: test all
            ok &= one.visible(sensor, pts)
            continue
        cos_cone = np.sqrt(max(1.0 - (rad * 1.001 / dist) ** 2, 0.0))
        cand = np.flatnonzero(((d @ to_c) >= cos_cone * dist * r) & (r >= dist - rad * 1.001))
        if len(cand):
            ok[cand] &= one.visible(sensor, pts[cand])
    return ok


def check_method(item: dict) -> str:
    """The item's `synthesis` (absent: points; a SAS scenario's run fills it in first, `resolve_defaults`)."""
    m = item.get("synthesis", "points")
    if m not in METHODS:
        raise ValueError(f"seafloor synthesis: {m!r} unknown; one of {list(METHODS)}")
    return m


_ANALYTIC_WAVES = ("cw", "lfm", "hfm", "gaussian")
_log = logging.getLogger("gpusonar.sim.fast_seabed")


def unsupported_reason(item: dict, cfg: dict, sonar, provider) -> str | None:
    """Why the convolution bed cannot take this `type: seafloor` item in this scenario (None: it can). The same
    conditions the convolution path refuses at build or ping time, read from the configuration before the run, plus
    what it does not model and a SAS run may use (cross-ping echoes, an INS pose table, wake curtains)."""
    if getattr(provider, "tier", None) != "free_field":
        return f"the {getattr(provider, 'tier', '?')} tier (the convolution bed takes the free_field tier only)"
    if cfg.get("basin_reverberation"):
        return "basin reverberation"
    if item.get("model", "lambert") != "lambert" or item.get("lambert_mu_db") is None:
        return "not a Lambert bed (a `model`, or no lambert_mu_db)"
    if any(float(v) != 0.0 for v in (item.get("velocity") or (0.0, 0.0, 0.0))):
        return "a moving bed"
    w = sonar.waveform_config
    if getattr(sonar, "sampled_waveform", None) is not None or str(w.get("type", "")).lower() not in _ANALYTIC_WAVES:
        return f"the {w.get('type')!r} pulse (analytic CW, LFM, HFM and Gaussian only)"
    if getattr(sonar, "beam_plan", None) is not None:
        return "steered transmit lines, beams or a coded schedule"
    for b in getattr(sonar, "boards", []) or []:
        if any(float(b.get(k, 0.0)) != 0.0 for k in ("clock_offset", "clock_drift_ppm", "jitter_rms")):
            return "board clock errors"
    pings = cfg.get("pings") or {}
    if pings.get("cross_ping") or (pings.get("short_range") or {}).get("cross_ping"):
        return "cross-ping echoes (not modelled for the convolution bed)"
    if (cfg.get("platform") or {}).get("pose_ticks"):
        return "an INS pose table (platform.pose_ticks; not modelled for the convolution bed)"
    for other in cfg.get("scene") or []:
        if isinstance(other, dict) and other.get("wake") and (other["wake"] or {}).get("cast_curtain", True):
            return "a wake curtain (not modelled for the convolution bed)"
    return None


_logged: set = set()


def log_once(key, msg, *args):
    """One log line per process for each `key` (the fallbacks of the opt-in static scatterers)."""
    if key not in _logged:
        _logged.add(key)
        _log.warning(msg, *args)


def static_unsupported(record, provider, *, coded=None, accelerations=False, retarded=False) -> str | None:
    """Why the opt-in `synthesis.static_scatterers: convolution` cannot take this ping (None: it can): the convolution
    synthesizer's own limits (sonar-lnnh)."""
    if getattr(provider, "tier", None) != "free_field":
        return f"the {getattr(provider, 'tier', '?')} tier (free_field only)"
    if getattr(provider, "basin", None) is not None:
        return "basin reverberation"
    if coded is not None:
        return "coded transmit"
    if accelerations or retarded:
        return "accelerating or pose-table targets"
    s = record.samples
    if s.kind == core.SampleKind.ComplexAnalytic:
        return "analytic records"
    if record.transmit.waveform.type == core.WaveformType.Arbitrary:
        return "a sampled pulse"
    from ..transmit_beams import transmit_line_of
    if transmit_line_of(record) is not None:
        return "a steered transmit line"
    cal = record.calibration
    if any(np.any(np.asarray(p, dtype=float)) for p in (cal.position_offset or [])):
        return "element position errors"
    for b in record.metadata.boards:
        if b.clock_offset != 0.0 or b.clock_drift_ppm != 0.0:
            return "board clock errors"
    return None


def add_static_paths(record, q, amp, *, absorption, spreading: bool = True, engine: str | None = None, backend=None):
    """The echoes of still, monostatic scatterers (the simulator's kept paths: positions q [n, 3], final complex
    amplitudes with Lambert's law, shadows and the beam floor applied) by the convolution synthesizer, shaped and typed
    as the record's samples (opt-in `synthesis.static_scatterers: convolution`, sonar-lnnh)."""
    q = np.ascontiguousarray(q, dtype=float)
    amp = np.asarray(amp, dtype=complex)
    if not len(q):
        return None
    if _engine.resolve(engine) == "cpp" and hasattr(core, "SimConvSeabed"):
        obj = core.SimConvSeabed(q, amp, np.full((len(q), 3), np.nan))
        sc, e_pos, pats = cpp_scalars(record, np.array(record.tx_position()), record.rx_positions().mean(axis=0),
                                      absorption, spreading, None)
        sc["raw"] = 1
        be = conv_backend(backend)
        out, _ = obj.ping(sc, e_pos, pats, np.zeros(0, dtype=np.int32), np.zeros((0, 7)), None, backend=be, device=0)
        _engine.ran("synthesis", _engine.on_backend(be))
        return out
    _, add = _synthesize(record, q, amp, absorption, spreading, engine)
    return add


def static_default(cfg: dict, sonar) -> str:
    """`synthesis.static_scatterers` of a scenario (sonar-lnnh; the owner, 2026-12-09: the fast path for static
    scatterers is the SAS default alongside the seabed): the key when given; absent, `convolution` in a SAS-mode
    scenario (each ping then checks what it supports: `static_unsupported`, moving items stay on the point kernel) and
    `points` in every other mode. A SAS scenario that names `synthesis: points` on a seafloor item asks for the point
    kernel's reference: the absent key is `points` there too, with one log line."""
    syn = cfg.get("synthesis") or {}
    if "static_scatterers" in syn:
        return syn["static_scatterers"]
    if str(getattr(sonar, "mode", "")).lower() != "sas":
        return "points"
    named = [it.get("label", "seafloor") for it in cfg.get("scene") or []
             if isinstance(it, dict) and it.get("type") == "seafloor" and it.get("synthesis") == "points"]
    if named:
        log_once(("static-named-points", tuple(named)), "seafloor %s names the point bed: the static scatterers stay on "
                 "the point kernel too (set synthesis.static_scatterers to choose)", ", ".join(map(repr, named)))
        return "points"
    return "convolution"


def resolve_defaults(items, cfg: dict, sonar, provider) -> list:
    """The scenario's scene items with the seabed synthesis filled in (the owner, 2026-12-09: "make the fast seabed
    the default for sas"; sonar-lnnh): a `type: seafloor` item with no `synthesis` key in a SAS-mode scenario (the
    sonar's `mode: sas`) gets `convolution` where the convolution bed supports the scenario (`unsupported_reason`)
    and `points` otherwise, with one log line naming the bed and why. Other modes, and items that name `synthesis`,
    are left as they are (an explicit `convolution` that the scenario cannot take still refuses by name)."""
    if str(getattr(sonar, "mode", "")).lower() != "sas":
        return items
    out = []
    for item in items or []:
        if isinstance(item, dict) and item.get("type") == "seafloor" and "synthesis" not in item:
            why = unsupported_reason(item, cfg, sonar, provider)
            item = dict(item, synthesis="convolution" if why is None else "points")
            if why is not None:
                _log.warning("seafloor %r: the SAS default convolution bed does not take %s; using the point bed "
                             "(set `synthesis: points` to choose it, sonar-lnnh)", item.get("label", "seafloor"), why)
        out.append(item)
    return out


def _body_axes(boresight):
    """core/directivity.hpp element_axes, in NumPy."""
    b = np.asarray(boresight, dtype=float)
    b = b / np.linalg.norm(b)
    ref = np.array([0.0, 0.0, 1.0])
    along = ref @ b
    if abs(along) > 0.999:
        ref = np.array([1.0, 0.0, 0.0])
        az = ref - b * (ref @ b)
        az /= np.linalg.norm(az)
        return b, az, np.cross(b, az)
    el = ref - b * along
    el /= np.linalg.norm(el)
    return b, np.cross(el, b), el


def _world_axes(pose, element):
    r = np.asarray(core.rotation_ned(*pose.rpy))
    return tuple(r @ v for v in _body_axes(element.boresight))


def _directivity(axes, bw_az, bw_el, d, ratio):
    """Signed sinc pattern (core/directivity.hpp `directivity`) for unit directions d [..., 3]."""
    bw_az, bw_el = float(bw_az), float(bw_el)
    if not (np.isfinite(bw_az) or np.isfinite(bw_el)):
        return np.ones(d.shape[:-1])
    b, az, el = axes
    g = np.where(d @ b > 0.0, 1.0, 0.0)
    if np.isfinite(bw_az):
        g = g * np.sinc(0.886 * ratio * (d @ az) / bw_az)
    if np.isfinite(bw_el):
        g = g * np.sinc(0.886 * ratio * (d @ el) / bw_el)
    return g


def _lagrange4(t):
    """Cubic Lagrange weights for nodes -1, 0, 1, 2 at t in [0, 1): [..., 4]."""
    return np.stack([-t * (t - 1.0) * (t - 2.0) / 6.0, (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
                     -(t + 1.0) * t * (t - 2.0) / 2.0, (t + 1.0) * t * (t - 1.0) / 6.0], axis=-1)


def oversampling(record) -> int:
    w = record.transmit.waveform
    fc = record.samples.center_frequency
    f_hi = max(abs(w.f_start - fc), abs(w.f_stop - fc), 1.0)
    return int(max(1, np.ceil(SAMPLES_PER_CYCLE * f_hi / record.samples.sample_rate)))


def _check_record(record):
    if record.samples.kind == core.SampleKind.ComplexAnalytic:
        raise ValueError("seafloor synthesis: convolution: analytic records are not supported (real or baseband)")
    if record.transmit.waveform.type == core.WaveformType.Arbitrary:
        raise ValueError("seafloor synthesis: convolution: analytic waveforms only (CW, LFM, HFM, Gaussian)")
    cal = record.calibration
    if any(np.any(np.asarray(p, dtype=float)) for p in (cal.position_offset or [])):
        raise ValueError("seafloor synthesis: convolution: element position errors are not modelled; use the point bed")
    for b in record.metadata.boards:
        if b.clock_offset != 0.0 or b.clock_drift_ppm != 0.0:
            raise ValueError("seafloor synthesis: convolution: board clock errors are not modelled; use the point bed")


def add_fast_beds(record, scene, provider, *, tx_position, rx_reference, absorption, spreading: bool = True,
                  beam_floor_db=None, stats: dict | None = None, engine: str | None = None, backend=None):
    """The echoes of every `synthesis: convolution` bed of `scene` for `record`: an array shaped and typed as
    record.samples.array to be added to it (the caller adds it: sim/overlap.py may still be writing the record), or
    None. `absorption` is simulator.absorption_table's (f_min, f_max, table) in dB/m. `stats` (optional dict) gets
    `points`, `kept` (after the beam floor and the shadows) and `pairs` (kept x elements inside the window).
    `backend` (core.Backend; None: the host) is where the C++ engine runs it."""
    beds = getattr(scene, "fast_beds", None) or []
    if not beds:
        return None
    if getattr(provider, "tier", None) != "free_field":
        raise ValueError("seafloor synthesis: convolution needs the free_field tier (straight paths only)")
    _check_record(record)
    if _engine.resolve(engine) == "cpp" and hasattr(core, "SimConvSeabed"):
        return _add_cpp(record, scene, beds, tx_position=tx_position, rx_reference=rx_reference, absorption=absorption,
                        spreading=spreading, beam_floor_db=beam_floor_db, stats=stats, backend=backend)
    pts_l, amp_l = [], []
    tx_position = np.asarray(tx_position, dtype=float)
    rx_reference = np.asarray(rx_reference, dtype=float)
    floor = None if beam_floor_db is None else 10.0 ** (float(beam_floor_db) / 10.0)
    if floor is not None:
        from . import reverb
        tx_gain = reverb.tx_power_pattern(record, np.asarray(core.rotation_ned(*record.geometry.tx_pose.rpy)))
        rx_gain = reverb.element_power_pattern(record.geometry.rx[0], np.asarray(core.rotation_ned(*record.geometry.rx_pose.rpy)))
    with _timer.section("fast_seabed.cull_and_shadow"):
        for bed in beds:
            pts, amp = bed.positions, bed.amplitudes
            d_out = pts - tx_position
            r_out = np.linalg.norm(d_out, axis=1)
            d_back = pts - rx_reference
            r_back = np.linalg.norm(d_back, axis=1)
            keep = amp != 0
            if floor is not None:
                # The point bed's beam floor (simulator.simulate_ping), on the same directions.
                gain = np.ones(len(pts))
                if tx_gain is not None:
                    gain = gain * tx_gain(d_out / np.maximum(r_out, 1e-12)[:, None])
                if rx_gain is not None:
                    gain = gain * rx_gain(d_back / np.maximum(r_back, 1e-12)[:, None])
                keep &= gain >= floor
            idx = np.flatnonzero(keep)
            if scene.occluders and len(idx):
                seen = _visible(scene, tx_position, pts[idx]) & _visible(scene, rx_reference, pts[idx])
                idx = idx[seen]
            # Lambert's law, as propagation.pair_eigenrays: sqrt(sin g_in sin g_out), the sines from the bed's normal
            # (or the vertical for a horizontal bed), the return leg from the array centre.
            u_out = d_out[idx] / r_out[idx, None]
            u_back = d_back[idx] / r_back[idx, None]
            nrm = bed.normals[idx]
            has = np.isfinite(nrm).all(axis=1)
            n_safe = np.where(has[:, None], nrm, 0.0)
            s_in = np.where(has, np.maximum(-(u_out * n_safe).sum(axis=1), 0.0), np.abs(u_out[:, 2]))
            s_out = np.where(has, np.maximum(-(u_back * n_safe).sum(axis=1), 0.0), np.abs(u_back[:, 2]))
            pts_l.append(pts[idx])
            amp_l.append(amp[idx] * np.sqrt(s_in * s_out))
    pts = np.concatenate(pts_l) if pts_l else np.zeros((0, 3))
    amp = np.concatenate(amp_l) if amp_l else np.zeros(0, dtype=complex)
    if stats is not None:
        stats["points"] = stats.get("points", 0) + int(sum(len(b) for b in beds))
        stats["kept"] = stats.get("kept", 0) + int(len(pts))
    if not len(pts):
        return None
    with _timer.section("fast_seabed.synthesis"):
        n_pairs, add = _synthesize(record, pts, amp, absorption, spreading, engine)
    if stats is not None:
        stats["pairs"] = stats.get("pairs", 0) + n_pairs
    return add


_WAVE = {"Cw": 0, "Lfm": 1, "Hfm": 2, "Gaussian": 3}
_OCC = {"sphere": 0, "box": 1, "capsule": 2}


def conv_backend(backend):
    """Where the C++ engine runs a ping's convolution beds: the ping's backend, or the host with
    GPUSONAR_CONVBED_BACKEND=host."""
    if backend is None or os.environ.get("GPUSONAR_CONVBED_BACKEND", "").lower() == "host":
        return core.Backend.Host
    return backend


def _cpp_bed(scene):
    """(core.SimConvSeabed, positions [P, 3]): the scene's convolution beds as one bed, made once a scene (the bed is static for the run; on
    CUDA it is uploaded at its first ping and kept on the device)."""
    beds = scene.fast_beds
    key = tuple(id(b) for b in beds)
    have = getattr(scene, "_conv_cpp", None)
    if have is not None and have[0] == key:
        return have[1], have[2]
    positions = np.concatenate([b.positions for b in beds])
    obj = core.SimConvSeabed(positions, np.concatenate([b.amplitudes for b in beds]), np.concatenate([b.normals for b in beds]))
    scene._conv_cpp = (key, obj, positions)
    return obj, positions


def _pattern(pose, element):
    """[11]: world boresight, azimuth and elevation axes, then the two beamwidths (core/directivity.hpp)."""
    return np.concatenate([np.concatenate(_world_axes(pose, element)), [float(element.beamwidth_az), float(element.beamwidth_el)]])


def _omni(element) -> bool:
    return not (np.isfinite(float(element.beamwidth_az)) or np.isfinite(float(element.beamwidth_el)))


def cpp_scalars(record, tx_position, rx_reference, absorption, spreading, beam_floor_db):
    """The scalars, element positions [M, 3] and element patterns [M, 11] of core.SimConvSeabed.ping: `_synthesize`'s
    set-up, in the same formulas."""
    s = record.samples
    fs, n, start = float(s.sample_rate), int(s.n_samples), float(s.start_time)
    fc = float(s.center_frequency)
    w = record.transmit.waveform
    T = float(w.duration)
    U = oversampling(record)
    fu = fs * U
    n_pulse = int(np.floor(T * fu)) + 1                                     # len(reverb.baseband_pulse(w, fu, fc))
    off = n_pulse + 8
    n_fft = 1 << int(np.ceil(np.log2(off + n * U + n_pulse + 16)))
    _, f_knots, minv = band_knots(w)
    f_mid = 0.5 * (float(f_knots[0]) + float(f_knots[-1]))
    ratios = [float(f) / fc if fc > 0 else 1.0 for f in f_knots]
    f_lo, f_hi, table = absorption
    tab = np.asarray(table, dtype=float)

    def alpha_at(f):
        x = 0.0 if f_hi <= f_lo else float(np.clip((f - f_lo) / (f_hi - f_lo) * (len(tab) - 1), 0, len(tab) - 1))
        i0 = min(int(x), len(tab) - 2)
        return (1.0 - (x - i0)) * tab[i0] + (x - i0) * tab[i0 + 1]
    g = record.geometry
    tx_pose, rx_pose = g.tx_pose, g.rx_pose
    R_tx = np.asarray(core.rotation_ned(*tx_pose.rpy))
    R_rx = np.asarray(core.rotation_ned(*rx_pose.rpy))
    e_pos = np.array([np.asarray(rx_pose.position, dtype=float) + R_rx @ np.asarray(e.lever_arm, dtype=float) for e in g.rx])
    sc = {
        "tx_position": np.asarray(tx_position, dtype=float), "rx_reference": np.asarray(rx_reference, dtype=float),
        "floor": None if beam_floor_db is None else 10.0 ** (float(beam_floor_db) / 10.0),
        "floor_tx": None if _omni(g.tx) else _pattern(tx_pose, g.tx),
        "floor_rx": None if _omni(g.rx[0]) else _pattern(rx_pose, g.rx[0]),
        "t_end": 1.0 - 1e-4,
        "tx_pos": np.asarray(tx_pose.position, dtype=float) + R_tx @ np.asarray(g.tx.lever_arm, dtype=float),
        "tx_vel": np.asarray(tx_pose.velocity, dtype=float), "rx_vel": np.asarray(rx_pose.velocity, dtype=float),
        "rx_mean": e_pos.mean(axis=0), "tx_dir": _pattern(tx_pose, g.tx),
        "ratios": np.asarray(ratios, dtype=float), "alphas": np.asarray([alpha_at(float(f)) for f in f_knots]),
        "minv": np.ascontiguousarray(minv, dtype=float), "ramp_order": RAMP_ORDER,
        "band": float(f_knots[-1]) - float(f_knots[0]),
        "c": float(record.environment.sound_speed), "fc": fc, "fs": fs, "start": start, "duration": T, "f_mid": f_mid,
        "kappa_width": KAPPA_BIN_PHASE / (np.pi * max(f_mid, 1.0) * T), "fu": fu, "t_lo": start - T,
        "t_hi": start + n / fs, "n": n, "n_fft": n_fft, "offset": off, "U": U, "passes": ARRIVAL_PASSES,
        "spreading": 1 if spreading else 0, "baseband": 1 if s.kind == core.SampleKind.ComplexBaseband else 0,
        "wave": _WAVE[w.type.name], "f0": float(w.f_start), "f1": float(w.f_stop), "amplitude": float(w.amplitude),
        "window_alpha": float(w.window_alpha),
    }
    pats = np.array([_pattern(rx_pose, e) for e in g.rx])
    return sc, e_pos, pats


def _occluder_arrays(occluders):
    """(kinds [K] int32, values [K, 7]) of the spheres, boxes and capsules (as sim/scene.py `_visible_cpp`), and the
    other occluders (meshes)."""
    kinds, values, rest = [], [], []
    for kind, a, b in occluders:
        if kind == "sphere":
            values.append(list(np.asarray(a, dtype=float)) + [float(b), 0.0, 0.0, 0.0])
        elif kind == "box":
            values.append(list(np.asarray(a, dtype=float)) + list(np.asarray(b, dtype=float)) + [0.0])
        elif kind == "capsule":
            p0, p1 = (np.asarray(v, dtype=float) for v in a)
            values.append(list(p0) + list(p1) + [float(b)])
        else:
            rest.append((kind, a, b))
            continue
        kinds.append(_OCC[kind])
    return np.asarray(kinds, dtype=np.int32), np.asarray(values, dtype=float).reshape(-1, 7), rest


def _add_cpp(record, scene, beds, *, tx_position, rx_reference, absorption, spreading, beam_floor_db, stats, backend):
    """add_fast_beds on the C++ engine: one call for the whole ping (core.SimConvSeabed.ping)."""
    from ..transmit_beams import transmit_line_of
    if transmit_line_of(record) is not None:
        raise ValueError("seafloor synthesis: convolution: steered transmit lines are not supported")
    obj, positions = _cpp_bed(scene)
    with _timer.section("fast_seabed.setup"):
        sc, e_pos, pats = cpp_scalars(record, tx_position, rx_reference, absorption, spreading, beam_floor_db)
        kinds, values, rest = _occluder_arrays(scene.occluders)
        hidden, meshes = None, None
        if rest:
            # Meshes (sonar-lnnh): their C++ LBVH (sim/mesh_targets.py) and bounding sphere; the C++ tests each on the
            # points above the beam floor inside its cone. Anything else (a mesh without a C++ BVH): tested here.
            meshes, other = [], []
            for occ in rest:
                bvh = getattr(occ[1], "_get_cpp_bvh", None) if occ[0] == "mesh" else None
                bs = _bounding_sphere(occ)
                if bvh is not None and bs is not None:
                    meshes.append((bvh(), np.array([*bs[0], bs[1]], dtype=float)))
                else:
                    other.append(occ)
            if other:
                cand = obj.floor_candidates(sc, e_pos, pats)
                hidden = np.zeros(len(positions), dtype=np.uint8)
                pts = positions[cand]
                for occ in other:
                    one = dataclasses.replace(scene, occluders=[occ])
                    for sensor in (tx_position, rx_reference):
                        hidden[cand] |= (~_visible(one, sensor, pts)).astype(np.uint8)
    be = conv_backend(backend)
    with _timer.section("fast_seabed.ping"):
        out, st = obj.ping(sc, e_pos, pats, kinds, values, hidden, backend=be, device=0, meshes=meshes or None)
    _engine.ran("synthesis", _engine.on_backend(be))
    if stats is not None:
        for k in ("points", "kept", "pairs"):
            stats[k] = stats.get(k, 0) + int(st[k])
    if not st["kept"]:
        return None
    return out


def _analytic(w, u):
    """env(u) exp(2 pi i phase(u)) of an analytic waveform at emission times u (s), zero outside [0, T]: the formulas
    of sim/reverb.py `baseband_pulse` (core/waveform.hpp) before the demodulation."""
    t, f0, f1 = float(w.duration), float(w.f_start), float(w.f_stop)
    x = u / t
    env = np.where((x >= 0.0) & (x <= 1.0), 1.0, 0.0)
    alpha = float(w.window_alpha)
    if alpha > 0 and w.type != core.WaveformType.Gaussian:
        edge = 0.5 * alpha
        env = env * np.where(x < edge, 0.5 * (1 - np.cos(np.pi * x / edge)),
                             np.where(x > 1 - edge, 0.5 * (1 - np.cos(np.pi * (1 - x) / edge)), 1.0))
    if w.type == core.WaveformType.Cw:
        phase = f0 * u
    elif w.type == core.WaveformType.Lfm:
        phase = (f0 + 0.5 * (f1 - f0) / t * u) * u
    elif w.type == core.WaveformType.Hfm:
        k = (1.0 / f1 - 1.0 / f0) / t
        xk = k * f0 * u
        with np.errstate(invalid="ignore", divide="ignore"):
            phase = np.where(np.abs(xk) < 1e-12, f0 * u * (1.0 - 0.5 * xk), np.log1p(np.maximum(xk, -0.999999)) / k)
    elif w.type == core.WaveformType.Gaussian:
        sigma = np.sqrt(2 * np.log(2)) / (np.pi * (f1 - f0))
        env = env * np.exp(-0.5 * ((u - 0.5 * t) / sigma) ** 2)
        phase = 0.5 * (f0 + f1) * (u - 0.5 * t)
    else:
        raise ValueError("seafloor synthesis: convolution: unsupported waveform")
    return env * np.exp(2j * np.pi * phase)


def _templates(w, fc, fu, kappa, n_fft, n_knots=2):
    """Spectra [n_knots, n_fft] of the received baseband pulse of a scatterer whose echo is compressed by 1 + kappa
    about the pulse's middle, p_k(u') = A s((T/2) + (u' - T/2) / (1 + kappa)) exp(-2 pi i fc u'), on the fine grid
    u' = j / fu (negative times wrapped to the end of the buffer), times x^k, x = u' / T - 1/2: train k's pulse."""
    T = float(w.duration)
    margin = int(np.ceil(abs(kappa) * T * fu)) + 4
    j = np.arange(-margin, int(np.floor(T * fu)) + 1 + margin)
    up = j / fu
    pk = float(w.amplitude) * _analytic(w, 0.5 * T + (up - 0.5 * T) / (1.0 + kappa)) * np.exp(-2j * np.pi * fc * up)
    out = np.zeros((n_knots, n_fft), dtype=complex)
    x = up / T - 0.5
    for k in range(n_knots):
        out[k, j % n_fft] = pk * x ** k
    return np.fft.fft(out, axis=1)


def band_knots(w, n_knots: int = None):
    """(x [K], f [K], minv [K, K]): the knots across the pulse, x = u / T - 1/2 from -1/2 to 1/2 evenly, the
    instantaneous frequency there (LFM linear, HFM 1 / (1/f0 + k u); CW and Gaussian: one frequency), and the inverse
    of the Vandermonde matrix V[i, k] = x_i^k: the amplitude across the pulse is the polynomial sum_k c_k x^k through
    the knots, c = minv @ a (sonar-lnnh; two knots: the mid-band value and the band difference of sonar-43ov)."""
    K = int(BAND_KNOTS if n_knots is None else n_knots)
    x = np.linspace(-0.5, 0.5, K)
    T, f0, f1 = float(w.duration), float(w.f_start), float(w.f_stop)
    u = (x + 0.5) * T
    if w.type == core.WaveformType.Lfm:
        f = f0 + (f1 - f0) * (x + 0.5)
    elif w.type == core.WaveformType.Hfm and f1 != f0:
        f = 1.0 / (1.0 / f0 + (1.0 / f1 - 1.0 / f0) / T * u)
    elif w.type == core.WaveformType.Cw:
        f = np.full(K, f0)
    else:
        f = np.full(K, 0.5 * (f0 + f1))
    minv = np.linalg.inv(np.vander(x, K, increasing=True))
    return x, f, minv


def _synthesize(record, pts, amp, absorption, spreading, engine=None):
    s = record.samples
    fs, n, start = float(s.sample_rate), int(s.n_samples), float(s.start_time)
    fc = float(s.center_frequency)
    w = record.transmit.waveform
    T = float(w.duration)
    c = float(record.environment.sound_speed)
    U = oversampling(record)
    fu = fs * U
    n_pulse = int(np.floor(T * fu)) + 1                                   # len(reverb.baseband_pulse(w, fu, fc))
    n_fine = n * U
    off = n_pulse + 8                                                     # room for pulses that start before sample 0
    n_fft = 1 << int(np.ceil(np.log2(off + n_fine + n_pulse + 16)))
    # The amplitude across the pulse: a polynomial in x = u / T - 1/2 through BAND_KNOTS knots (the transmit and element
    # patterns and the absorption at each knot's instantaneous frequency; the kernel interpolates 16 knots): one impulse
    # train per power of x, train k convolved with p(u) x^k (sonar-lnnh; two knots, a straight line, before).
    _, f_knots, minv = band_knots(w)
    K = len(f_knots)
    f_mid = 0.5 * (float(f_knots[0]) + float(f_knots[-1]))
    ratios = [float(f) / fc if fc > 0 else 1.0 for f in f_knots]
    f_lo, f_hi, table = absorption
    tab = np.asarray(table, dtype=float)

    def alpha_at(f):
        x = 0.0 if f_hi <= f_lo else float(np.clip((f - f_lo) / (f_hi - f_lo) * (len(tab) - 1), 0, len(tab) - 1))
        i0 = min(int(x), len(tab) - 2)
        return (1.0 - (x - i0)) * tab[i0] + (x - i0) * tab[i0 + 1]
    alphas = [alpha_at(float(f)) for f in f_knots]

    g = record.geometry
    tx_pose, rx_pose = g.tx_pose, g.rx_pose
    R_tx = np.asarray(core.rotation_ned(*tx_pose.rpy))
    tx_pos = np.asarray(tx_pose.position, dtype=float) + R_tx @ np.asarray(g.tx.lever_arm, dtype=float)
    tx_vel = np.asarray(tx_pose.velocity, dtype=float)
    tx_axes = _world_axes(tx_pose, g.tx)
    from ..transmit_beams import transmit_line_of
    if transmit_line_of(record) is not None:
        raise ValueError("seafloor synthesis: convolution: steered transmit lines are not supported")
    R_rx = np.asarray(core.rotation_ned(*rx_pose.rpy))
    rx_vel = np.asarray(rx_pose.velocity, dtype=float)

    # Outbound leg, shared by every element: emission of the middle of the pulse.
    tx_mid = tx_pos + tx_vel * (0.5 * T)
    d_o = pts - tx_mid
    r_o = np.linalg.norm(d_o, axis=1)
    ts = 0.5 * T + r_o / c                                               # the pulse's middle reaches the scatterer
    tx_vel_c = tx_vel / c
    kappa_tx = -(d_o / r_o[:, None]) @ tx_vel_c                         # the projector's share of the time compression
    # The pulse's time compression, per scatterer from the array centre (sorted into bins, each bin its own compressed
    # pulse; inside a bin the remainder, kappa - kappa_bin, is the first-order ramp on train 1).
    rx_ref = np.mean([np.asarray(rx_pose.position, dtype=float) + R_rx @ np.asarray(e.lever_arm, dtype=float)
                     for e in g.rx], axis=0)
    d_ref = pts - rx_ref
    kappa_pt = kappa_tx - (d_ref / np.linalg.norm(d_ref, axis=1)[:, None]) @ (rx_vel / c)
    width = KAPPA_BIN_PHASE / (np.pi * max(f_mid, 1.0) * T)              # end-of-pulse phase of a bin's remainder <= this
    bins = np.rint(kappa_pt / width).astype(np.int64)
    a_tx = [amp * _directivity(tx_axes, g.tx.beamwidth_az, g.tx.beamwidth_el, d_o / r_o[:, None], r) for r in ratios]

    t_lo, t_hi = start - T, start + n / fs                                # pulse start inside [t_lo, t_hi] overlaps the window
    e_pos = np.array([np.asarray(rx_pose.position, dtype=float) + R_rx @ np.asarray(e.lever_arm, dtype=float) for e in g.rx])
    e_axes = np.array([np.concatenate(_world_axes(rx_pose, e)) for e in g.rx])
    e_bw = np.array([[float(e.beamwidth_az), float(e.beamwidth_el)] for e in g.rx])
    _engine.ran("synthesis", "numpy")
    spec = np.zeros((len(g.rx), n_fft), dtype=complex)
    n_pairs = 0
    for b in np.unique(bins):
        sel = np.flatnonzero(bins == b)
        k_b = float(b) * width
        trains, counts = trains_numpy(
            pts=pts[sel], a_tx=[a[sel] for a in a_tx], ts=ts[sel], r_o=r_o[sel], kappa_tx=kappa_tx[sel] - k_b, e_pos=e_pos,
            e_axes=e_axes, e_bw=e_bw, rx_vel=rx_vel, c=c, ratios=ratios, alphas=alphas, minv=minv,
            spreading=bool(spreading), fc=fc, start=start, fu=fu, T=T, off=off, n_fft=n_fft, t_lo=t_lo, t_hi=t_hi,
            f_mid=f_mid, band=float(f_knots[-1]) - float(f_knots[0]))
        P = _templates(w, fc, fu, k_b, n_fft, len(trains))
        for k in range(len(trains)):
            spec += np.fft.fft(trains[k], axis=1) * P[k][None, :]
        n_pairs += int(np.sum(counts))
    out = np.fft.ifft(spec, axis=1)[:, off:off + n_fine:U][:, :n]
    if s.kind == core.SampleKind.ComplexBaseband:
        add = out.astype(np.complex64)
    else:
        tn = start + np.arange(n) / fs
        add = (out * np.exp(2j * np.pi * fc * tn)[None, :]).real.astype(np.float32)
    return n_pairs, add


def trains_numpy(*, pts, a_tx, ts, r_o, kappa_tx, e_pos, e_axes, e_bw, rx_vel, c, ratios, alphas, minv, spreading, fc,
                 start, fu, T, off, n_fft, t_lo, t_hi, f_mid, band=0.0):
    """The impulse trains [K + RAMP_ORDER, M, n_fft] (train j: the coefficient of x^j of the amplitude polynomial times
    the time-compression remainder's phase) and the pairs inside the window per element: the NumPy reference of the C++ path
    (libs/sim/include/sonar/sim/conv_seabed.hpp `conv_pair`)."""
    M = len(e_pos)
    K = len(ratios)
    D = K + RAMP_ORDER                                                    # trains: the amplitude cubic times the ramp
    trains = np.zeros((D, M, n_fft), dtype=complex)
    counts = np.zeros(M, dtype=np.int64)
    for m in range(M):
        axes = (e_axes[m, 0:3], e_axes[m, 3:6], e_axes[m, 6:9])
        t = ts.copy()
        for _ in range(ARRIVAL_PASSES):                                  # the element moves while the echo returns
            r_b = np.linalg.norm(pts - (e_pos[m] + rx_vel * t[:, None]), axis=1)
            t = ts + r_b / c
        tau = t - 0.5 * T                                                 # arrival of the pulse's start, one delay
        ok = (tau >= t_lo) & (tau <= t_hi)
        counts[m] = int(ok.sum())
        if not counts[m]:
            continue
        d_b = pts[ok] - (e_pos[m] + rx_vel * t[ok, None])
        r_bo, path = r_b[ok], r_o[ok] + r_b[ok]
        spread = 1.0 / (r_o[ok] * r_bo) if spreading else 1.0
        phase = np.exp(-2j * np.pi * fc * tau[ok])
        knots = [a_tx[i][ok] * _directivity(axes, e_bw[m, 0], e_bw[m, 1], d_b / r_bo[:, None], ratios[i])
                 * 10.0 ** (-alphas[i] * path / 20.0) * spread * phase for i in range(K)]
        xf = (tau[ok] - start) * fu
        j0 = np.floor(xf)
        lag = _lagrange4(xf - j0)                                         # w p(j - xf) ~ sum_k L_k w p(j - (j0 + k))
        j0 = j0.astype(np.int64)
        idx = np.stack([j0 - 1, j0, j0 + 1, j0 + 2], axis=1) + off
        good = (idx >= 0) & (idx < n_fft)
        ig = idx[good]

        def train(wgt):
            val = (wgt[:, None] * lag)[good]
            return (np.bincount(ig, weights=val.real, minlength=n_fft)[:n_fft]
                    + 1j * np.bincount(ig, weights=val.imag, minlength=n_fft)[:n_fft])
        coef = [sum(minv[k, i] * knots[i] for i in range(K)) for k in range(K)]
        # Time compression within the pulse relative to the bin's: kappa = -(v_tx . u_out + v_rx . u_back) / c less the
        # bin's, the phase exp(-i theta x), theta = 2 pi f_mid kappa T, x = u / T - 1/2, to order RAMP_ORDER in theta,
        # applied to the whole amplitude polynomial (sonar-lnnh: only to its constant term before, which left a quadratic
        # phase error near pattern nulls, where the amplitude changes fast across the band).
        kappa = kappa_tx[ok] - (d_b / r_bo[:, None]) @ rx_vel / c
        # The phase is 2 pi kappa (u - T/2) f(u), f(u) = f_mid + band x across a chirp: theta1 x + theta2 x^2.
        theta1 = 2.0 * np.pi * f_mid * kappa * T
        theta2 = 2.0 * np.pi * band * kappa * T
        ramp = [np.ones_like(theta1, dtype=complex), -1j * theta1]
        if RAMP_ORDER >= 2:
            ramp.append(-1j * theta2 - 0.5 * theta1 ** 2)
        for j in range(D):
            acc = 0.0
            for k in range(K):
                if 0 <= j - k <= RAMP_ORDER:
                    acc = acc + coef[k] * ramp[j - k]
            trains[j, m] = train(acc)
    return trains, counts
