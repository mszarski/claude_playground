"""A transmit LINE with a list of transmit BEAMS and a per-ping SCHEDULE of them (a classic Mills cross: a vertical
transmit line crossed with the horizontal receive line; docs/FLS_3D_DESIGN.md Sec. 7, sonar-v3at).

    transmit:
      line:  {axis: [0, 0, 1], count: 24, pitch: 5.288e-3}       # the projector line (body frame), ours/unconfirmed
      beams:
        - {id: wide, steer_deg: 0.0, elements: {first: 9, count: 6}, beamwidth_el_deg: transmit}
        - {id: n1, steer_deg: -7.5}                               # the whole line driven: 0.886 lambda / L
      schedule: [[wide]]                                          # one SET of beams per ping, cycled over pings

A beam: `id`; `steer_deg` (elevation, positive UP, about the transmit boresight the `fov` block or `transmit.boresight`
gives; time-delay steering, so the steer does not move across the band); `elements` (the driven sub-aperture of the
line, {first, count}; default the whole line); `beamwidth_el_deg` (FWHM at the band centre: a number in degrees, or
`transmit` for the width the transmit block gives as before this package, i.e. `fov.vertical_deg`,
`transmit.beamwidth_el` or `transmit.aperture_height`; without it the driven aperture's `0.886 lambda / L`,
lambda = c / f_c, c the record's sound speed, as `sonar.py` `_beamwidth` does for `aperture_height`); `waveform`
(a reference: only `transmit`, the sonar's `transmit.waveform`, is built; per-beam waveforms are coded mode).

A schedule entry is the set of beams sent in one ping. One beam per ping is built (wide and narrow modes); several
beams in one ping is coded mode (docs/FLS_3D_DESIGN.md Sec. 7.5, sonar-j530) and is refused here. Ping `sequence`
takes entry `sequence % len(schedule)`.

The record carries the ping's beam with no schema change: its transmit element (`geometry.tx`) gets the beam's
boresight and beamwidth. A STEERED line's pattern is a cone about the line axis, not the tilted plane of a tilted
element pattern (Sec. 7.4); `transmit_line_of(record)` returns what the synthesis needs for it, read from the beam
block that `make_record` writes into `metadata.extra_json` (free-form, RECORD_FORMAT.md) for every ping of a steered
beam or of a schedule of more than one entry. A sonar without `transmit.beams` is what it was: nothing here runs.
"""

from __future__ import annotations

import json

import numpy as np

EXTRA_KEY = "transmit_beam"          # under extra_json["gpusonar"]
CODED_MODE = "coded transmit (several beams in one ping, or a per-beam waveform) is not built (sonar-j530)"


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
        for key in ("line", "schedule"):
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
    allowed = {"id", "steer_deg", "elements", "beamwidth_el_deg", "waveform"}
    for i, b in enumerate(raw):
        if not isinstance(b, dict) or b.get("id") in (None, ""):
            raise ValueError(f"transmit.beams[{i}]: every beam needs an `id`")
        bid = str(b["id"])
        extra = set(b) - allowed
        if extra:
            raise ValueError(f"transmit.beams[{bid}]: unknown keys {sorted(extra)} (known: {sorted(allowed)})")
        if bid in beams:
            raise ValueError(f"transmit.beams: id {bid!r} given twice")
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
        if isinstance(width, float) and el is not None and f_top > 0.0:
            # A stated width and the driven elements must describe the same beam (within 20 % at the band centre and
            # the nominal sound speed): a guard against a sub-aperture that does not fit. `transmit` is not checked: it
            # keeps whatever the transmit block resolves to (a scene's fov override included).
            f_c = 0.5 * (float(wf.get("f_start", 0.0)) + float(wf.get("f_stop", wf.get("f_start", 0.0))))
            own = np.degrees(0.886 * (c / f_c) / (n_drv * pitch))
            if not 1.0 / 1.2 <= own / width <= 1.2:
                raise ValueError(f"transmit.beams[{bid}]: the {n_drv} driven elements give {own:.2f} deg, "
                                 f"beamwidth_el_deg is {width:g} deg (more than 20 % apart)")
        beams[bid] = {"id": bid, "steer_deg": steer, "first": first, "count": n_drv, "width": width}
        order.append(bid)

    sched = tx.get("schedule")
    if sched is None:
        sched = [[order[0]]]
    if not isinstance(sched, list) or not sched:
        raise ValueError("transmit.schedule: a non-empty list of pings, each a list of beam ids, e.g. [[wide]]")
    out = []
    for k, entry in enumerate(sched):
        ids = entry if isinstance(entry, list) else [entry]
        if len(ids) != 1:
            raise ValueError(f"transmit.schedule[{k}] {ids}: one beam per ping; {CODED_MODE}")
        for bid in ids:
            if str(bid) not in beams:
                raise ValueError(f"transmit.schedule[{k}]: no beam {bid!r} (beams: {order})")
        out.append([str(x) for x in ids])
    return {"line": {"axis": axis, "count": count, "pitch": pitch}, "beams": beams, "schedule": out, "order": order}


def beam_for(parsed: dict, sequence: int) -> dict:
    """The beam of ping `sequence` (one beam per ping)."""
    slot = int(sequence) % len(parsed["schedule"])
    return parsed["beams"][parsed["schedule"][slot][0]], slot


def beam_width_rad(beam: dict, line: dict, wavelength: float, transmit_width: float) -> float:
    """FWHM (rad, broadside of the line, band centre) of a beam: explicit, the transmit block's, or 0.886 lambda / L."""
    if beam["width"] == "transmit":
        return float(transmit_width)
    if beam["width"] is not None:
        return float(np.radians(beam["width"]))
    return 0.886 * float(wavelength) / (beam["count"] * line["pitch"])


def records_beam(parsed: dict, beam: dict) -> bool:
    """Whether a ping of this beam carries the beam block in extra_json: a steered beam, or any beam of a schedule of
    more than one ping. The single unsteered default leaves the record as it was."""
    return beam["steer_deg"] != 0.0 or len(parsed["schedule"]) > 1


def beam_block(parsed: dict, beam: dict, slot: int, width_rad: float) -> dict:
    return {"id": beam["id"], "slot": int(slot), "slots": len(parsed["schedule"]),
            "steer_deg": float(beam["steer_deg"]), "beamwidth_el": float(width_rad),
            "line_axis": [float(v) for v in parsed["line"]["axis"]],
            "elements": [int(beam["first"]), int(beam["count"])]}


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
