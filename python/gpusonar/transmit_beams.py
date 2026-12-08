"""A transmit LINE with a list of transmit BEAMS and a per-ping SCHEDULE of them (a classic Mills cross: a vertical
transmit line crossed with the horizontal receive line; docs/FLS_3D_DESIGN.md Sec. 7, sonar-v3at).

    transmit:
      line:  {axis: [0, 0, 1], count: 24, pitch: 5.288e-3}       # the projector line (body frame), ours/unconfirmed
      beams:
        - {id: v20, aliases: [wide], elements: {first: 9, count: 6}, beamwidth_el_deg: transmit}
        - {id: v5}                                                # the whole line driven: 0.886 lambda / L
        - {id: n1, steer_deg: -7.5}
      default_beam: v20                                           # its level is the configured source level
      schedule: [[n1], [n2], [n3], [n4]]                          # one SET of beams per ping, cycled over pings

A beam: `id`; `steer_deg` (elevation, positive UP, about the transmit boresight the `fov` block or `transmit.boresight`
gives; time-delay steering, so the steer does not move across the band); `elements` (the driven sub-aperture of the
line, {first, count}; default the whole line); `beamwidth_el_deg` (FWHM at the band centre: a number in degrees, or
`transmit` for the width the transmit block gives as before this package, i.e. `fov.vertical_deg`,
`transmit.beamwidth_el` or `transmit.aperture_height`; without it the driven aperture's `0.886 lambda / L`,
lambda = c / f_c, c the record's sound speed, as `sonar.py` `_beamwidth` does for `aperture_height`); `waveform`
(a reference: only `transmit`, the sonar's `transmit.waveform`, is built; per-beam waveforms are coded mode);
`aliases` (other ids the schedule and `default_beam` may use for this beam; the record names the beam by `id`);
`level_re_default_db` (this beam's source level in dB relative to the default beam's, overriding the rule below).

`transmit.default_beam` (an id or alias; default: the first beam) is the sonar's own beam: the schedule when none is
given is `[[default_beam]]`, and the sonar's configured source level (`transmit.waveform.source_level_db_rms`, or its
uncalibrated `amplitude`) is THIS beam's level. Every other beam's level is scaled from it by its driven elements at
equal per-element drive: `20 log10(n_beam / n_default)` dB (ours: on the beam axis the n elements' pressures add in
phase, time-delay steering included, so the axial pressure is n times one element's and the level 20 log10 n above it:
the far-field coherent sum whose normalised form is the pattern `line_pattern` gives, 1 on the axis; mutual radiation
impedance between elements and a drive limit per element are not modelled). A quarter of the line against the whole
line: 20 log10(6 / 24) = -12.04 dB. `level_re_default_db` on a beam replaces the rule for that
beam (a drive that is not equal per element); on the default beam it is refused unless 0. A scene that overrides
`transmit.beams` replaces the list, and with it `default_beam` must name a beam of the new list.

A schedule entry is the set of beams sent in one ping. A list schedule sends one beam per ping (wide and narrow modes);
a list entry of several beams is refused. Ping `sequence` takes entry `sequence % len(schedule)`.

CODED mode (opt-in; docs/FLS_3D_DESIGN.md Sec. 7.5, SIM-2, sonar-j530) sends several beams in ONE ping, each with its
own waveform, so that one ping gives the levels narrow mode needs from a cycle (no platform motion between them):

    transmit:
      schedule: {mode: coded, coding: subband, beams: [n1, n2, n3, n4], guard_fraction: 0.1, window_alpha: 0.25}
      schedule: {mode: coded, coding: up_down_chirp, beams: [n2, n3]}

- `subband` (M >= 2 beams): the sonar's LFM band [f_start, f_stop] (width B) cut into M equal sub-bands; beam m (in
  the order listed) sweeps sub-band m with a guard of `guard_fraction` (default 0.1, ours) of the sub-band removed,
  half at each edge, in the sweep's direction, over the full duration T, with a Tukey window of `window_alpha` (default
  0.25, ours). The bands do not overlap, so the cross-beam leakage after a matched filter is the replica's skirt at the
  guard (ours: measured in tests/python/test_mills_cross.py); range resolution is M / (1 - guard) times coarser
  (c / (2 B_sub)).
- `up_down_chirp` (M = 2): beam 0 sweeps f_start -> f_stop and beam 1 f_stop -> f_start over the full band and duration,
  with the sonar's own window: full range resolution; the cross-correlation of the two is spread over the pulse, its
  peak about -10 log10(B T) dB below the matched peak (ours, the usual time-bandwidth argument, via secondary).
- Only an analytic `lfm` transmit is coded (a sampled or HFM pulse is refused). The record carries the sonar's own
  waveform (the full band) and, in metadata.extra_json gpusonar.transmit_coded, one entry per beam: id, steer, width,
  body-frame boresight and line axis, level and waveform (`coded_table`; no schema change). The simulator synthesizes
  every beam's echo into the one record (sim/simulator.py); recon/mills_cross.py `coded_images` separates them by
  matched filtering with each beam's replica. Not modelled: the drive of an element carrying M signals at once (its
  peak is up to M times one beam's: amplifier and projector limits), mutual coupling.

`transmit.subaperture_level_mode` (opt-in, SIM-2, sonar-dzz8, sonar-il2r): "configured" (the default: the rule above,
whatever a beam's `shading`) or "physical": a beam's level re the default beam's is
20 log10((n_beam g_beam) / (n_default g_default)), g the coherent gain (1/N) sum_n w_n of its amplitude shading over its
driven elements (uniform 1; `hann`, the periodic Hann window w_n = 0.5 (1 - cos(2 pi n / N)), exactly 0.5: -6.02 dB,
ours from the window's definition; Harris (1978) Proc. IEEE 66(1) Table 1 lists the same 0.50, unconfirmed: not reread).
A beam's `shading` (`uniform` the default, or `hann`) also sets its width when none is stated: 0.886 lambda / L uniform,
1.44 lambda / L Hann (Harris 1978 Table 1's 3-dB bandwidths in bins, 0.89 and 1.44; unconfirmed, not reread). The
synthesized and fitted pattern stays the uniform line's sinc at that width (ours: a Hann line's lower sidelobes are not
modelled).

The record carries the ping's beam with no schema change: its transmit element (`geometry.tx`) gets the beam's
boresight and beamwidth, and its waveform's `source_level_db` and `amplitude` (existing fields) the beam's level. A
STEERED line's pattern is a cone about the line axis, not the tilted plane of a tilted element pattern (Sec. 7.4);
`transmit_line_of(record)` returns what the synthesis needs for it, read from the beam block that `make_record` writes
into `metadata.extra_json` (free-form, RECORD_FORMAT.md) for every ping of a steered beam, of a schedule of more than one entry, or of a beam that is not the default. A sonar without `transmit.beams` is
what it was: nothing here runs.
"""

from __future__ import annotations

import json

import numpy as np

EXTRA_KEY = "transmit_beam"          # under extra_json["gpusonar"]
CODED_KEY = "transmit_coded"         # under extra_json["gpusonar"]: coded mode's beam table (SIM-2)
CODED_MODE = ("several beams in one ping are coded transmit: give `transmit.schedule: {mode: coded, coding: subband | "
              "up_down_chirp, beams: [...]}`; a per-beam waveform key is not built (sonar-j530)")
CODINGS = ("subband", "up_down_chirp")
LEVEL_MODES = ("configured", "physical")
SHADINGS = ("uniform", "hann")
# 3-dB width of a shaded line in units of lambda / L (sin space): uniform 0.886 (as before; Urick via secondary); Hann 1.44
# (Harris 1978 Table 1, unconfirmed: not reread here).
_WIDTH_FACTOR = {"uniform": 0.886, "hann": 1.44}


def coherent_gain(shading: str, n: int) -> float:
    """(1/N) sum_n w_n of a beam's amplitude shading over its N driven elements: 1 uniform; 0.5 for the periodic Hann
    window w_n = 0.5 (1 - cos(2 pi n / N)), n = 0..N-1 (ours, exact for N >= 2)."""
    if shading == "uniform":
        return 1.0
    w = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(int(n)) / int(n)))
    return float(np.mean(w))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if not n > 0.0:
        raise ValueError("zero-length vector")
    return v / n


def has_beams(cfg: dict) -> bool:
    return bool((cfg.get("transmit") or {}).get("beams"))


def line_axis(line: dict, boresight) -> np.ndarray:
    """The line's unit axis in the body frame, made perpendicular to the unsteered transmit boresight (a mount tilt
    tilts the line with it) and pointing down (+z), so that a positive (up) steer is -axis."""
    b0 = _unit(boresight)
    a = _unit(line.get("axis", [0.0, 0.0, 1.0]))
    a = a - b0 * float(a @ b0)
    if float(np.linalg.norm(a)) < 0.5:
        raise ValueError("transmit.line.axis: within 30 deg of the transmit boresight; the line must cross it")
    a = _unit(a)
    if abs(float(a[2])) < 0.9:
        raise ValueError("transmit.line.axis: the steer is in elevation, so the line must be vertical (within about 25 deg "
                         "of the body z axis once made perpendicular to the transmit boresight)")
    return a if a[2] > 0.0 else -a


def steered_boresight(boresight, axis: np.ndarray, steer_rad: float) -> np.ndarray:
    """The boresight steered UP by `steer_rad` in the plane of the boresight and the line axis."""
    b0 = _unit(boresight)
    return _unit(np.cos(steer_rad) * b0 - np.sin(steer_rad) * axis)


def validate(cfg: dict) -> dict | None:
    """Check `transmit.line`, `transmit.beams` and `transmit.schedule` of a resolved sonar config (after `apply_fov`).
    Returns the parsed block {line: {axis, count, pitch}, beams: {id: beam}, schedule: [[id]], order: [ids]}, or None
    for a sonar without beams. Raises ValueError with what is wrong."""
    tx = cfg.get("transmit") or {}
    if not has_beams(cfg):
        for key in ("line", "schedule", "default_beam"):
            if tx.get(key) is not None:
                raise ValueError(f"transmit.{key} without transmit.beams: give the beams the line sends")
        return None
    line = tx.get("line")
    if not isinstance(line, dict):
        raise ValueError("transmit.beams needs transmit.line {axis, count, pitch}")
    try:
        count = int(line["count"])
        pitch = float(line["pitch"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("transmit.line: `count` (elements) and `pitch` (m) are required") from None
    if count < 1 or count != float(line["count"]):
        raise ValueError(f"transmit.line.count: a whole number of elements >= 1, not {line['count']!r}")
    if not pitch > 0.0:
        raise ValueError(f"transmit.line.pitch: > 0 m, not {pitch!r}")
    if line.get("length") is not None and abs(float(line["length"]) - count * pitch) > 1e-6 * max(1.0, count * pitch):
        raise ValueError(f"transmit.line.length {line['length']} m is not count x pitch = {count * pitch:.6g} m")
    boresight = tx.get("boresight") or (cfg.get("array") or {}).get("boresight") or [1.0, 0.0, 0.0]
    axis = line_axis(line, boresight)

    wf = tx.get("waveform") or {}
    f_top = max(float(wf.get("f_start", 0.0)), float(wf.get("f_stop", wf.get("f_start", 0.0))))
    c = float(cfg.get("nominal_sound_speed", 1500.0))
    beams: dict = {}
    order: list = []
    raw = tx["beams"]
    if not isinstance(raw, list):
        raise ValueError("transmit.beams: a list of {id, steer_deg, elements, beamwidth_el_deg, waveform}")
    allowed = {"id", "aliases", "steer_deg", "elements", "beamwidth_el_deg", "waveform", "level_re_default_db", "shading"}
    level_mode = tx.get("subaperture_level_mode", "configured")
    if level_mode not in LEVEL_MODES:
        raise ValueError(f"transmit.subaperture_level_mode {level_mode!r}: one of {', '.join(LEVEL_MODES)}")
    names: dict = {}                     # id or alias -> id
    for i, b in enumerate(raw):
        if not isinstance(b, dict) or b.get("id") in (None, ""):
            raise ValueError(f"transmit.beams[{i}]: every beam needs an `id`")
        bid = str(b["id"])
        extra = set(b) - allowed
        if extra:
            raise ValueError(f"transmit.beams[{bid}]: unknown keys {sorted(extra)} (known: {sorted(allowed)})")
        aliases = b.get("aliases") or []
        if isinstance(aliases, str) or not isinstance(aliases, list):
            raise ValueError(f"transmit.beams[{bid}].aliases: a list of ids, not {aliases!r}")
        for name in [bid] + [str(a) for a in aliases]:
            if not name:
                raise ValueError(f"transmit.beams[{bid}].aliases: an alias must be a non-empty id")
            if name in names:
                raise ValueError(f"transmit.beams: id {name!r} given twice")
            names[name] = bid
        if b.get("waveform") not in (None, "transmit"):
            raise ValueError(f"transmit.beams[{bid}].waveform {b['waveform']!r}: only `transmit` (the sonar's "
                             f"transmit.waveform); {CODED_MODE}")
        steer = float(b.get("steer_deg", 0.0))
        if not abs(steer) < 90.0:
            raise ValueError(f"transmit.beams[{bid}].steer_deg {steer}: within +/-90 deg")
        el = b.get("elements")
        first, n_drv = 0, count
        if el is not None:
            try:
                first, n_drv = int(el["first"]), int(el["count"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"transmit.beams[{bid}].elements: {{first, count}} of the line") from None
            if first < 0 or n_drv < 1 or first + n_drv > count:
                raise ValueError(f"transmit.beams[{bid}].elements {{first: {first}, count: {n_drv}}}: outside the "
                                 f"line's {count} elements")
        # Grating lobes of the steered line: a lobe sits where sin = sin(steer) -/+ lambda / pitch (the uniform-line
        # relation REFERENCES.md lists as confirmed, D-306), so none reaches real angles while
        # pitch <= lambda_min / (1 + |sin steer|); lambda_min at the top of the band and the nominal sound speed.
        if f_top > 0.0 and steer != 0.0 and n_drv > 1:
            lam_min = c / f_top
            limit = lam_min / (1.0 + abs(np.sin(np.radians(steer))))
            if pitch > limit:
                max_steer = np.degrees(np.arcsin(min(1.0, lam_min / pitch - 1.0))) if lam_min / pitch > 1.0 else 0.0
                raise ValueError(
                    f"transmit.beams[{bid}].steer_deg {steer}: a grating lobe enters at the top of the band "
                    f"({f_top / 1e3:g} kHz): pitch {pitch * 1e3:.4g} mm > lambda_min / (1 + |sin steer|) = "
                    f"{limit * 1e3:.4g} mm; this line steers to at most {max_steer:.2f} deg")
        width = b.get("beamwidth_el_deg")
        if width is not None and width != "transmit":
            try:
                width = float(width)
            except (TypeError, ValueError):
                raise ValueError(f"transmit.beams[{bid}].beamwidth_el_deg: degrees or `transmit`, not {width!r}") from None
            if not 0.0 < width < 180.0:
                raise ValueError(f"transmit.beams[{bid}].beamwidth_el_deg {width}: in (0, 180) deg")
        shading = b.get("shading", "uniform")
        if shading not in SHADINGS:
            raise ValueError(f"transmit.beams[{bid}].shading {shading!r}: one of {', '.join(SHADINGS)}")
        if shading == "hann" and n_drv < 2:
            raise ValueError(f"transmit.beams[{bid}].shading hann: needs at least 2 driven elements")
        if isinstance(width, float) and el is not None and f_top > 0.0:
            # A stated width and the driven elements must describe the same beam (within 20 % at the band centre and
            # the nominal sound speed): a guard against a sub-aperture that does not fit. `transmit` is not checked: it
            # keeps whatever the transmit block resolves to (a scene's fov override included).
            f_c = 0.5 * (float(wf.get("f_start", 0.0)) + float(wf.get("f_stop", wf.get("f_start", 0.0))))
            own = np.degrees(_WIDTH_FACTOR[shading] * (c / f_c) / (n_drv * pitch))
            if not 1.0 / 1.2 <= own / width <= 1.2:
                raise ValueError(f"transmit.beams[{bid}]: the {n_drv} driven elements give {own:.2f} deg, "
                                 f"beamwidth_el_deg is {width:g} deg (more than 20 % apart)")
        level = b.get("level_re_default_db")
        if level is not None:
            try:
                level = float(level)
            except (TypeError, ValueError):
                raise ValueError(f"transmit.beams[{bid}].level_re_default_db: dB, not {level!r}") from None
            if not np.isfinite(level):
                raise ValueError(f"transmit.beams[{bid}].level_re_default_db: a finite number of dB, not {level!r}")
        beams[bid] = {"id": bid, "steer_deg": steer, "first": first, "count": n_drv, "width": width,
                      "aliases": [str(a) for a in aliases], "level_given": level}
        if shading != "uniform":
            beams[bid]["shading"] = shading
        order.append(bid)

    default = tx.get("default_beam")
    if default is None:
        default = order[0]
    elif str(default) not in names:
        raise ValueError(f"transmit.default_beam {default!r}: no such beam (beams: {sorted(names)}); a scene that "
                         f"replaces transmit.beams names the default beam of its list")
    default = names[str(default)]
    if beams[default]["level_given"] not in (None, 0.0):
        raise ValueError(f"transmit.beams[{default}].level_re_default_db {beams[default]['level_given']:g}: the default "
                         f"beam's level is the sonar's configured source level (0 dB here)")
    n_default = beams[default]["count"]

    def gain(beam):
        return coherent_gain(beam.get("shading", "uniform"), beam["count"]) if level_mode == "physical" else 1.0
    for bid, beam in beams.items():
        # Equal per-element drive: the axial pressure of n in-phase elements is n times one element's (ours); with
        # subaperture_level_mode physical, times the shading's coherent gain (SIM-2).
        rule = 0.0 if bid == default else float(20.0 * np.log10(beam["count"] * gain(beam) / (n_default * gain(beams[default]))))
        beam["level_db"] = beam["level_given"] if beam["level_given"] is not None else rule

    sched = tx.get("schedule")
    coded = None
    if isinstance(sched, dict):
        coded = _coded_schedule(sched, names, order, wf)
        sched = [coded["beams"]]
    if sched is None:
        sched = [[default]]
    if not isinstance(sched, list) or not sched:
        raise ValueError("transmit.schedule: a non-empty list of pings, each a list of beam ids, e.g. [[wide]]")
    out = []
    for k, entry in enumerate(sched):
        ids = entry if isinstance(entry, list) else [entry]
        if len(ids) != 1 and coded is None:
            raise ValueError(f"transmit.schedule[{k}] {ids}: one beam per ping; {CODED_MODE}")
        for bid in ids:
            if str(bid) not in names:
                raise ValueError(f"transmit.schedule[{k}]: no beam {bid!r} (beams: {order})")
        out.append([names[str(x)] for x in ids])
    parsed = {"line": {"axis": axis, "count": count, "pitch": pitch}, "beams": beams, "schedule": out, "order": order,
              "default": default}
    if level_mode != "configured":
        parsed["level_mode"] = level_mode
    if coded is not None:
        for bid in coded["beams"]:
            if beams[bid]["width"] == "transmit":
                raise ValueError(f"transmit.schedule: coded beam {bid!r} has beamwidth_el_deg: transmit; a coded beam "
                                 f"states its width in degrees or takes its aperture's")
        parsed["coded"] = coded
    return parsed


CODED_KEYS = {"mode", "coding", "beams", "guard_fraction", "window_alpha"}


def _coded_schedule(sched: dict, names: dict, order: list, wf: dict) -> dict:
    """Parse `transmit.schedule: {mode: coded, ...}` (SIM-2): {coding, beams [ids], guard_fraction, window_alpha}."""
    extra = set(sched) - CODED_KEYS
    if extra:
        raise ValueError(f"transmit.schedule: unknown keys {sorted(extra)} (known: {sorted(CODED_KEYS)})")
    if sched.get("mode") != "coded":
        raise ValueError(f"transmit.schedule: a mapping is coded mode ({{mode: coded, ...}}), not mode {sched.get('mode')!r}; "
                         f"wide and narrow modes are a list of pings, e.g. [[wide]]")
    coding = sched.get("coding")
    if coding not in CODINGS:
        raise ValueError(f"transmit.schedule.coding {coding!r}: one of {', '.join(CODINGS)}")
    ids = sched.get("beams")
    if not isinstance(ids, list) or len(ids) < 2:
        raise ValueError("transmit.schedule.beams: a list of at least two beam ids (coded mode sends them in one ping)")
    for bid in ids:
        if str(bid) not in names:
            raise ValueError(f"transmit.schedule.beams: no beam {bid!r} (beams: {order})")
    ids = [names[str(b)] for b in ids]
    if len(set(ids)) != len(ids):
        raise ValueError(f"transmit.schedule.beams {ids}: a beam twice")
    if coding == "up_down_chirp" and len(ids) != 2:
        raise ValueError(f"transmit.schedule: up_down_chirp codes exactly 2 beams, not {len(ids)}")
    if str(wf.get("type", "")).lower() != "lfm":
        raise ValueError(f"transmit.schedule: coded mode needs an analytic lfm transmit.waveform, not "
                         f"{wf.get('type')!r} (a sampled or HFM coded pulse is not built)")
    guard = float(sched.get("guard_fraction", 0.1))
    alpha = float(sched.get("window_alpha", 0.25))
    if not 0.0 <= guard < 1.0:
        raise ValueError(f"transmit.schedule.guard_fraction {guard}: in [0, 1)")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"transmit.schedule.window_alpha {alpha}: in [0, 1]")
    if coding == "up_down_chirp" and ("guard_fraction" in sched or "window_alpha" in sched):
        raise ValueError("transmit.schedule: guard_fraction and window_alpha are subband's; up_down_chirp keeps the "
                         "sonar's own window")
    return {"coding": coding, "beams": ids, "guard_fraction": guard, "window_alpha": alpha}


def coded_waveforms(parsed: dict, f_start: float, f_stop: float, duration: float, window_alpha: float) -> list:
    """Per coded beam (in the schedule's order): {f_start, f_stop, duration, window_alpha} of its LFM (SIM-2)."""
    coded = parsed["coded"]
    m = len(coded["beams"])
    if coded["coding"] == "up_down_chirp":
        return [{"f_start": f_start, "f_stop": f_stop, "duration": duration, "window_alpha": window_alpha},
                {"f_start": f_stop, "f_stop": f_start, "duration": duration, "window_alpha": window_alpha}]
    lo, hi = min(f_start, f_stop), max(f_start, f_stop)
    sub = (hi - lo) / m
    pad = 0.5 * coded["guard_fraction"] * sub
    out = []
    for k in range(m):
        a, b = lo + k * sub + pad, lo + (k + 1) * sub - pad
        if f_stop < f_start:
            a, b = b, a
        out.append({"f_start": float(a), "f_stop": float(b), "duration": duration, "window_alpha": coded["window_alpha"]})
    return out


def coded_table(parsed: dict, record) -> list | None:
    """Coded mode's beam table for a record `make_record` made (its transmit unsteered, its waveform the sonar's own):
    one entry per beam with id, steer_deg, beamwidth_el (rad, at the beam's band centre and the record's sound speed),
    boresight and line_axis (body frame), elements, level_re_default_db, shading and waveform. None when not coded."""
    if not parsed or parsed.get("coded") is None:
        return None
    w = record.transmit.waveform
    c = float(record.environment.sound_speed)
    tx = record.geometry.tx
    waves = coded_waveforms(parsed, float(w.f_start), float(w.f_stop), float(w.duration), float(w.window_alpha))
    out = []
    for slot, (bid, wave) in enumerate(zip(parsed["coded"]["beams"], waves)):
        beam = parsed["beams"][bid]
        f_c = 0.5 * (wave["f_start"] + wave["f_stop"])
        width = beam_width_rad(beam, parsed["line"], c / f_c, float(tx.beamwidth_el))
        bore = np.asarray(tx.boresight, dtype=float)
        if beam["steer_deg"] != 0.0:
            bore = steered_boresight(bore, parsed["line"]["axis"], np.radians(beam["steer_deg"]))
        block = beam_block(parsed, beam, slot, width)
        block.update({"coding": parsed["coded"]["coding"], "boresight": [float(v) for v in bore],
                      "shading": beam.get("shading", "uniform"), "waveform": {"type": "lfm", **wave}})
        out.append(block)
    return out


def coded_of(record) -> list | None:
    """The coded beam table a record carries (simulate_ping), or None."""
    try:
        extra = json.loads(record.metadata.extra_json or "{}")
    except ValueError:
        return None
    return ((extra.get("gpusonar") or {}).get(CODED_KEY)) if isinstance(extra, dict) else None


_WAVE_FIELDS = ("f_start", "f_stop", "duration", "window_alpha", "amplitude", "source_level_db")


def beam_fields(record) -> tuple:
    """A snapshot (plain values) of what `apply_coded_beam` changes, for `restore_beam_fields`."""
    w = record.transmit.waveform
    tx = record.geometry.tx
    return (tuple(float(getattr(w, k)) for k in _WAVE_FIELDS), tuple(float(v) for v in tx.boresight),
            float(tx.beamwidth_el), record.metadata.extra_json)


def restore_beam_fields(record, snap: tuple) -> None:
    wave, bore, width, extra = snap
    t = record.transmit
    w = t.waveform
    for k, v in zip(_WAVE_FIELDS, wave):
        setattr(w, k, v)
    t.waveform = w
    record.transmit = t
    geo = record.geometry
    txe = geo.tx
    txe.boresight = bore
    txe.beamwidth_el = width
    geo.tx = txe
    record.geometry = geo
    meta = record.metadata
    meta.extra_json = extra
    record.metadata = meta


def apply_coded_beam(record, entry: dict) -> None:
    """Make `record` beam `entry`'s (a coded table entry): its waveform band, window and level, its transmit element's
    boresight and width, and its beam block (so the synthesis and the imaging see a one-beam ping of that beam). The
    level is the entry's level_re_default_db on top of the record's own (the default beam's, coded mode's carrier)."""
    t = record.transmit
    w = t.waveform
    wave = entry["waveform"]
    w.f_start, w.f_stop = float(wave["f_start"]), float(wave["f_stop"])
    w.duration, w.window_alpha = float(wave["duration"]), float(wave["window_alpha"])
    level = float(entry["level_re_default_db"])
    if level != 0.0:
        w.amplitude = w.amplitude * 10.0 ** (level / 20.0)
        w.source_level_db = w.source_level_db + level
    t.waveform = w
    record.transmit = t
    geo = record.geometry
    txe = geo.tx
    txe.boresight = tuple(float(v) for v in entry["boresight"])
    txe.beamwidth_el = float(entry["beamwidth_el"])
    geo.tx = txe
    record.geometry = geo
    extra = json.loads(record.metadata.extra_json or "{}")
    block = {k: entry[k] for k in ("id", "slot", "slots", "steer_deg", "beamwidth_el", "line_axis", "elements",
                                   "level_re_default_db")}
    extra.setdefault("gpusonar", {})[EXTRA_KEY] = block
    meta = record.metadata
    meta.extra_json = json.dumps(extra)
    record.metadata = meta


def beam_for(parsed: dict, sequence: int) -> dict:
    """The beam of ping `sequence` (one beam per ping). Coded mode (SIM-2): the record's carrier, an unsteered beam of
    the whole line at the default beam's level (id "coded"); its beams are in `coded_table`."""
    slot = int(sequence) % len(parsed["schedule"])
    if parsed.get("coded") is not None:
        n = parsed["line"]["count"]
        return {"id": "coded", "steer_deg": 0.0, "first": 0, "count": n, "width": None, "aliases": [],
                "level_given": 0.0, "level_db": 0.0}, slot
    return parsed["beams"][parsed["schedule"][slot][0]], slot


def beam_width_rad(beam: dict, line: dict, wavelength: float, transmit_width: float) -> float:
    """FWHM (rad, broadside of the line, band centre) of a beam: explicit, the transmit block's, or 0.886 lambda / L."""
    if beam["width"] == "transmit":
        return float(transmit_width)
    if beam["width"] is not None:
        return float(np.radians(beam["width"]))
    return _WIDTH_FACTOR[beam.get("shading", "uniform")] * float(wavelength) / (beam["count"] * line["pitch"])


def level_db(parsed: dict, beam: dict) -> float:
    """The beam's source level in dB relative to the default beam's (0 for the default beam; validate())."""
    return float(beam["level_db"])


def records_beam(parsed: dict, beam: dict) -> bool:
    """Whether a ping of this beam carries the beam block in extra_json: a steered beam, a beam that is not the default,
    or any beam of a schedule of more than one ping. The default beam alone leaves the record as it was."""
    return beam["steer_deg"] != 0.0 or len(parsed["schedule"]) > 1 or beam["id"] != parsed.get("default")


def beam_block(parsed: dict, beam: dict, slot: int, width_rad: float) -> dict:
    return {"id": beam["id"], "slot": int(slot), "slots": len(parsed["schedule"]),
            "steer_deg": float(beam["steer_deg"]), "beamwidth_el": float(width_rad),
            "line_axis": [float(v) for v in parsed["line"]["axis"]],
            "elements": [int(beam["first"]), int(beam["count"])], "level_re_default_db": level_db(parsed, beam)}


def beam_of(record) -> dict | None:
    """The beam block a record carries (make_record), or None."""
    try:
        extra = json.loads(record.metadata.extra_json or "{}")
    except ValueError:
        return None
    return ((extra.get("gpusonar") or {}).get(EXTRA_KEY)) if isinstance(extra, dict) else None


def transmit_line_of(record):
    """Body-frame line axis (3 floats) when the record's transmit is a STEERED line (cone pattern), else None. An
    unsteered line's cone about its axis is the plane of the element pattern exactly, so nothing changes there."""
    b = beam_of(record)
    if not b or float(b.get("steer_deg", 0.0)) == 0.0:
        return None
    return tuple(float(v) for v in b["line_axis"])


def line_pattern(direction, boresight, line_axis_v, bw_az: float, bw_el: float, ratio=1.0):
    """Amplitude pattern of a steered transmit line towards unit `direction` [..., 3] (all vectors in one frame):
    sinc(0.886 r (d.a - b.a) / bw_el) for the line (a cone about its axis, time-delay steered; the uniform line's
    pattern in sin-space, Urick 1983 Ch. 3, via secondary; the cone form is ours) times the element's azimuth
    factor sinc(0.886 r d.az / bw_az), front half-space of the boresight. `bw_el` is the line's broadside FWHM.
    Mirrors libs/core directivity.hpp `line_directivity`."""
    d = np.asarray(direction, dtype=float)
    b = _unit(boresight)
    a = _unit(line_axis_v)
    if abs(b[2]) <= 0.999:
        el = _unit(np.array([0.0, 0.0, 1.0]) - b * b[2])
        az = np.cross(el, b)
    else:
        az = _unit(np.array([1.0, 0.0, 0.0]) - b * b[0])
    scalar = np.ndim(ratio) == 0
    r = np.atleast_1d(np.asarray(ratio, dtype=float))
    out = np.ones(d.shape[:-1] + r.shape)
    if np.isfinite(bw_az):
        out = out * np.sinc(0.886 * r * (d @ az)[..., None] / bw_az)
    if np.isfinite(bw_el):
        out = out * np.sinc(0.886 * r * ((d @ a) - float(b @ a))[..., None] / bw_el)
    out = np.where(((d @ b) > 0.0)[..., None], out, 0.0)
    return out[..., 0] if scalar else out
