"""Narrow mode of a Mills-cross FLS (docs/FLS_3D_DESIGN.md Sec. 7.3, sonar-v3at): a coarse elevation from the levels of
one steer cycle.

A cross sonar in narrow mode sends one narrow vertical beam a ping, steered across a cycle of pings
(`transmit.schedule: [[n1], [n2], [n3], [n4]]`, python/gpusonar/transmit_beams.py). Each ping is imaged on the same
range x bearing fan as wide mode (`cycle_images`: `recon.fan_image`'s fan of the first ping, held fixed in the world);
the receive line is the same for every ping, so a pixel's levels across the cycle differ only by the transmit beams'
levels towards the pixel's elevation. `narrow_elevation` fits the known transmit patterns (the steered line's cone,
`transmit_beams.line_pattern`, read from each record's beam block and transmit element) to those levels: the least-
squares scale and elevation per pixel on a grid, refined by a parabola. `combine_steers` gives the 2-D product of a
cycle (the maximum or the power sum over its pings).

What it assumes (ours): the pixel holds the same scatterer in every ping of the cycle (a target that moves between
pings puts different parts of its response into the pixel: `cell` takes each ping's maximum over a small window to
allow for a shift of a few cells; the platform's own motion is taken out by `cycle_images`); one scatterer per pixel
(two at different elevations in one range-bearing cell give a level-weighted elevation between them); the beams'
patterns as modelled (the pattern a real line has would have to be measured). The elevation is the LAUNCH angle at the
transmitter: through a sound-speed profile the depth of the pixel is where the ray launched there is after the pixel's
travel time (`launch_depth`), not `range sin(elevation)`.

Elevation convention: radians, positive DOWN (fls3d.py Sec. 4.1 of docs/FLS_3D_DESIGN.md), from the horizontal
plane through the transmitter.

Coded mode (SIM-2, opt-in `transmit.schedule: {mode: coded, ...}`): ONE ping carries every beam, each with its own
waveform (transmit_beams.py). `coded_records` gives one copy of the ping per beam, made that beam's (waveform band,
level, transmit element, beam block), and `coded_images` images each copy with its own replica (`recon.fan_image`:
the matched filter of beam m's sub-band or sweep direction keeps beam m's echoes and leaves the others as leakage);
`narrow_elevation(coded_images(r, ...), coded_records(r))` then fits the beams' levels as for a cycle, from one ping: no
platform or target motion between the levels. What it costs: subband coding's range resolution (each beam has 1 / M
of the band, less the guards); up_down_chirp's cross-beam leakage (about -10 log10(B T) dB, spread in range).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import _gpusonar as core
from ..transmit_beams import beam_of, line_pattern


@dataclass
class NarrowEstimate:
    elevation_rad: np.ndarray     # [n_range, n_bearing], positive down; NaN where no level
    scale: np.ndarray             # the fitted power on the beams' common axis (image units squared)
    residual: np.ndarray          # relative residual of the fit, |P - A g|^2 / |P|^2 (0 = a perfect fit)
    depth_m: np.ndarray           # straight-ray depth of each pixel: transmitter depth + range sin(elevation)
    steers_deg: list              # the cycle's steers, in the order of the images
    edge: np.ndarray              # True where the best grid elevation is at the edge of the search (not resolved)


def _cycle_geometry(records):
    """Per record: (steer_deg, boresight_world, line_axis_world, bw_az, bw_el, tx_position)."""
    out = []
    for r in records:
        block = beam_of(r)
        if block is None:
            raise ValueError("narrow_elevation: a record without a transmit beam block (metadata.extra_json "
                             "gpusonar.transmit_beam): image a cross sonar's narrow-mode schedule")
        rot = np.asarray(core.rotation_ned(*r.geometry.tx_pose.rpy))
        b = rot @ np.asarray(r.geometry.tx.boresight, dtype=float)
        a = rot @ np.asarray(block["line_axis"], dtype=float)
        out.append((float(block["steer_deg"]), b / np.linalg.norm(b), a / np.linalg.norm(a),
                    float(r.geometry.tx.beamwidth_az), float(r.geometry.tx.beamwidth_el), np.asarray(r.tx_position(0.0))))
    return out


def _levels(images, cell):
    p = np.stack([np.abs(np.asarray(getattr(im, "image", im))) ** 2 for im in images])
    if cell:
        from scipy import ndimage
        dr, db = (cell, cell) if np.isscalar(cell) else cell
        p = np.stack([ndimage.maximum_filter(x, size=(2 * int(dr) + 1, 2 * int(db) + 1), mode="nearest") for x in p])
    return p


REPLICA_WINDOW = "hann"     # cycle_images' default replica window (sonar-z7v9; D-344 used "none")


def cycle_images(records, ranges, bearings_rad, *, interp: str = "sinc", window: str = "hann",
                 replica_window: str = REPLICA_WINDOW, backend=core.Backend.Host,
                 sound_speed_profile: dict | None = None, image_depth=None) -> list:
    """One image a ping of a steer cycle, every one on the FIRST ping's fan points (fixed in the world), so that a
    static scatterer stays in its pixel while the platform moves between pings (ownship motion compensated; a target's
    own motion is not). The first image is `recon.fan_image([records[0]], ...)`; the others image their ping on its
    points with the same weights rule. `sound_speed_profile` and `image_depth` as `fan_image`.

    `replica_window` defaults to "hann" (the owner's choice, 2026-12-04, sonar-z7v9): a pixel's level across the cycle
    must hold its own echo only, and the rectangular replica's range sidelobes carry a neighbour's (three echoes 0.2 m
    apart read 8.94 deg for 7.50 with "none", D-344). "none" (the default before) and the other `recon.prepare`
    windows stay selectable."""
    from .fls import FanImage, aperture_weights, fan_image, prepare
    records = list(records)
    first = fan_image([records[0]], ranges, bearings_rad, interp=interp, window=window, replica_window=replica_window,
                      backend=backend, sound_speed_profile=sound_speed_profile, image_depth=image_depth)
    out = [first]
    pts = np.asarray(first.points, dtype=float)
    for r in records[1:]:
        prepare([r], compress=True, window=replica_window, backend=backend)
        extra = {}
        if sound_speed_profile is not None:
            from .profile import table_for
            extra["refraction"] = table_for([r], pts, sound_speed_profile)
        w = aperture_weights(r, window, np.asarray(r.rx_positions())).tolist()
        flat = core.backproject([r], pts.reshape(-1, 3), interp=interp, weights=[w], backend=backend, **extra)
        out.append(FanImage(np.asarray(flat).reshape(pts.shape[:2]), first.ranges, first.bearings, pts))
    return out


def coded_records(record) -> list:
    """One copy of a coded ping per beam (transmit_beams.coded_of / apply_coded_beam), in the table's order."""
    from ..transmit_beams import apply_coded_beam, coded_of
    table = coded_of(record)
    if not table:
        raise ValueError("coded_records: the record carries no coded beam table (metadata.extra_json "
                         "gpusonar.transmit_coded): simulate a cross sonar with transmit.schedule {mode: coded, ...}")
    out = []
    for entry in table:
        r = record.copy()
        apply_coded_beam(r, entry)
        out.append(r)
    return out


def coded_images(record, ranges, bearings_rad, *, interp: str = "sinc", window: str = "hann",
                 replica_window: str = REPLICA_WINDOW, backend=core.Backend.Host,
                 sound_speed_profile: dict | None = None, image_depth=None) -> list:
    """One image per coded beam of ONE ping (SIM-2): `recon.fan_image` of each `coded_records` copy, all on the same
    (ranges, bearings) fan (one ping: one pose). Pass the images with `coded_records(record)` to `narrow_elevation`.
    Keywords as `cycle_images`."""
    from .fls import fan_image
    return [fan_image([r], ranges, bearings_rad, interp=interp, window=window, replica_window=replica_window,
                      backend=backend, sound_speed_profile=sound_speed_profile, image_depth=image_depth)
            for r in coded_records(record)]


def combine_steers(images, how: str = "max") -> np.ndarray:
    """The 2-D image of a steer cycle: the per-pixel maximum ("max") or sum ("power") of the pings' powers."""
    p = _levels(images, 0)
    if how == "max":
        return p.max(axis=0)
    if how == "power":
        return p.sum(axis=0)
    raise ValueError(f"combine_steers: how is 'max' or 'power', not {how!r}")


def narrow_elevation(images, records, *, search_deg=(-15.0, 15.0), step_deg: float = 0.05, cell=0,
                     floor_db: float = -40.0) -> NarrowEstimate:
    """Elevation per pixel from one steer cycle: `images` (FanImage or complex arrays, one per ping, on one grid; their
    `points` give each pixel's bearing and slant range) and the `records` they were imaged from (one record per
    image: each carries its beam). `search_deg`: the elevations tried (positive down); `cell`: half-size (range cells,
    bearing cells) of the maximum taken in each ping before the fit, for a target that shifts between pings; pixels
    whose strongest level is more than `floor_db` below the image's maximum get NaN."""
    images, records = list(images), list(records)
    if len(images) != len(records) or len(images) < 2:
        raise ValueError("narrow_elevation: one record per image, at least two pings of a steer cycle")
    geo = _cycle_geometry(records)
    pts = np.asarray(images[0].points, dtype=float)
    p = _levels(images, cell)                                            # [K, n_range, n_bearing]
    tx0 = np.mean([g[5] for g in geo], axis=0)
    d = pts - tx0
    rng = np.linalg.norm(d, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = d / rng[..., None]
    # The pixel's cone about the receive line is what the fan fixes (sin of its bearing, the component along the line);
    # the elevation moves the direction on that cone. Forward is the horizontal part of the mean boresight.
    fwd = np.mean([g[1] for g in geo], axis=0)
    fwd[2] = 0.0
    fwd /= np.linalg.norm(fwd)
    down = np.array([0.0, 0.0, 1.0])
    across = np.cross(down, fwd)
    s_b = np.clip(u @ across, -1.0, 1.0)                                # sin(bearing) of each pixel
    els = np.radians(np.arange(search_deg[0], search_deg[1] + 0.5 * step_deg, step_deg))
    best = np.full(p.shape[1:], -np.inf)
    best_i = np.zeros(p.shape[1:], dtype=int)
    score = np.empty((len(els),) + p.shape[1:])
    for i, e in enumerate(els):
        se = np.sin(e)
        f = np.sqrt(np.clip(1.0 - s_b ** 2 - se ** 2, 0.0, None))
        dirs = f[..., None] * fwd + s_b[..., None] * across + se * down
        g = np.stack([line_pattern(dirs, b, a, bwa, bwe) ** 2 for (_, b, a, bwa, bwe, _) in geo])   # [K, ...]
        num = np.sum(p * g, axis=0)
        den = np.sum(g * g, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sc = np.where(den > 0.0, num * num / den, -np.inf)
        score[i] = sc
        better = sc > best
        best = np.where(better, sc, best)
        best_i = np.where(better, i, best_i)
    # parabola through the score around the best grid elevation
    i0 = np.clip(best_i, 1, len(els) - 2)
    take = lambda k: np.take_along_axis(score, k[None], axis=0)[0]      # noqa: E731
    a_, b_, c_ = take(i0 - 1), take(i0), take(i0 + 1)
    den = a_ - 2.0 * b_ + c_
    with np.errstate(invalid="ignore", divide="ignore"):
        off = np.where(den < 0.0, 0.5 * (a_ - c_) / den, 0.0)
    off = np.clip(np.nan_to_num(off), -0.5, 0.5)
    edge = (best_i == 0) | (best_i == len(els) - 1)
    el = np.where(edge, els[best_i], els[i0] + off * np.radians(step_deg))
    # the fit's scale and residual at the chosen elevation
    se = np.sin(el)
    f = np.sqrt(np.clip(1.0 - s_b ** 2 - se ** 2, 0.0, None))
    dirs = f[..., None] * fwd + s_b[..., None] * across + se[..., None] * down
    g = np.stack([line_pattern(dirs, b, a, bwa, bwe) ** 2 for (_, b, a, bwa, bwe, _) in geo])
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.sum(p * g, axis=0) / np.sum(g * g, axis=0)
        resid = np.sum((p - scale * g) ** 2, axis=0) / np.sum(p * p, axis=0)
    strong = p.max(axis=0) >= p.max() * 10.0 ** (floor_db / 10.0)
    el = np.where(strong, el, np.nan)
    depth = tx0[2] + rng * np.sin(el)
    return NarrowEstimate(el, scale, resid, depth, [g_[0] for g_ in geo], edge & strong)


def launch_depth(profile: dict, z0: float, launch_rad: float, slant_range: float, sound_speed: float) -> float:
    """Depth (m) where the ray launched from depth `z0` at `launch_rad` (positive down) is after the one-way travel
    time `slant_range / sound_speed` (the image's range at its one speed) through `profile` {depth_m, speed_m_s,
    water_depth_m} (python/gpusonar/raytrace.py, ours): the narrow-mode depth of a pixel in a profile."""
    from .. import raytrace
    prof = raytrace.Profile(np.asarray(profile.get("depth_m", profile.get("depth")), dtype=float),
                            np.asarray(profile.get("speed_m_s", profile.get("speed")), dtype=float),
                            profile.get("water_depth_m", profile.get("water_depth")))
    t = float(slant_range) / float(sound_speed)
    lo, hi = 0.0, float(slant_range) * 1.05
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ray = raytrace.trace(prof, float(z0), float(launch_rad), mid)
        if not ray.ok or ray.time > t:
            hi = mid
        else:
            lo = mid
    return float(raytrace.trace(prof, float(z0), float(launch_rad), lo).z)
