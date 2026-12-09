"""Synthetic aperture imaging with known navigation: stripmap and rail.

The shared backprojection kernel does the work, over many pings. This module builds
the seafloor grid (ASASIN Sec. II-B, Fig. 3 and 4) and runs it with ray culling.

Units and conventions: metres, world frame north-east-down. z is positive DOWN and the
sea surface is z = 0 unless the scenario puts its origin elsewhere (many scenes put it on
the seabed, with the sonar at negative z). The imaging plane `plane_z` is a z in that
frame. Its default, 0.0, is therefore the seabed only for a scene whose origin is on the
seabed; for a survey whose origin is at the surface it is the surface, and the image is
defocused without any message (docs/HARDCODED_AUDIT.md R-4). `plane_z="seafloor"` takes
the plane from the records instead (`seafloor_z`). No level enters here: images keep the
units of the samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import _gpusonar as core
from .fls import prepare


@dataclass
class StripmapGrid:
    x: np.ndarray        # along-track axis, m
    y: np.ndarray        # cross-track (ground range) axis, m, signed like the boresight
    z: float             # depth of the imaging plane, m (NED)
    points: np.ndarray   # [nx, ny, 3]

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.x), len(self.y)


def seafloor_z(records, tolerance: float = 0.5) -> tuple[float, str]:
    """(z of the seabed under the collection, where it came from), from the records alone.

    From the DVL: each ping's z plus its altitude, averaged over the pings that have bottom
    lock ("dvl"). Without a DVL altitude: `environment.water_depth`, taken as a z, which is
    right when the surface is at z = 0 ("water_depth"). With neither the seabed is not
    known and a ValueError says so. When both are there and differ by more than
    `tolerance` metres the DVL wins and the source reads "dvl (water_depth differs by ...)":
    the scenario's origin is then not at the surface.
    """
    found = []
    for r in records:
        z = float(r.geometry.rx_pose.position[2])
        for d in r.navigation.dvl[:1]:
            if np.isfinite(d.altitude):
                found.append(z + float(d.altitude))
    depth = float(records[0].environment.water_depth) if len(records) else float("nan")
    if found:
        z_dvl = float(np.mean(found))
        if np.isfinite(depth) and abs(depth - z_dvl) > tolerance:
            return z_dvl, f"dvl (water_depth differs by {depth - z_dvl:+.2f} m)"
        return z_dvl, "dvl"
    if np.isfinite(depth):
        return depth, "water_depth"
    raise ValueError("the records carry neither a DVL altitude nor environment.water_depth: the seabed's z is not "
                     "known. Give plane_z (or seafloor_z) as a number")


def resolve_plane_z(records, plane_z) -> float:
    """A number as given; "seafloor" from the records (`seafloor_z`)."""
    if isinstance(plane_z, str):
        if plane_z != "seafloor":
            raise ValueError("plane_z must be a z in metres or 'seafloor'")
        return seafloor_z(records)[0]
    return float(plane_z)


def stripmap_grid(records, ground_range, pixel, *, plane_z: float | str = 0.0, beamwidth_az=None,
                  full_support: bool = True) -> StripmapGrid:
    """Seafloor grid for a straight-line collection.

    `plane_z` is the z (down) of the imaging plane: a number, or "seafloor" to take it from
    the records' DVL altitude or water depth. The default 0.0 is the seabed only when the
    scenario's origin is on the seabed.

    Along-track extent follows the paper (DECISIONS.md D-11): with `full_support` the
    grid starts `y_max * tan(beamwidth_az / 2)` after the first ping and ends the same
    distance before the last, so even the far-range corners are seen across the whole
    beam and resolution is constant over the image. `ground_range` is (near, far) along
    the direction the sonar looks; `pixel` is (dx, dy) or one number.
    """
    first, last = records[0], records[-1]
    p0 = first.rx_positions().mean(axis=0)
    p1 = last.rx_positions().mean(axis=0)
    track = p1 - p0
    length = float(np.linalg.norm(track[:2]))
    if length <= 0.0:
        raise ValueError("stripmap_grid needs a collection that moves along track")
    along = np.array([track[0], track[1], 0.0]) / length
    # Horizontal direction the array looks in.
    r = core.rotation_ned(*first.geometry.rx_pose.rpy)
    look = r @ np.asarray(first.geometry.rx[0].boresight)
    across = look - along * (look @ along)
    across[2] = 0.0
    across /= np.linalg.norm(across)

    near, far = float(ground_range[0]), float(ground_range[1])
    if beamwidth_az is None:
        beamwidth_az = first.geometry.rx[0].beamwidth_az
    margin = far * np.tan(0.5 * beamwidth_az) if (full_support and np.isfinite(beamwidth_az)) else 0.0
    if 2.0 * margin >= length:
        raise ValueError(
            f"collection is {length:.2f} m long but full angular support at {far:.1f} m needs more "
            f"than {2 * margin:.2f} m; lengthen the track or pass full_support=False")
    plane_z = resolve_plane_z(records, plane_z)
    dx, dy = (pixel, pixel) if np.isscalar(pixel) else pixel
    s = np.arange(margin, length - margin + 0.5 * dx, dx)
    g = np.arange(near, far + 0.5 * dy, dy)
    origin = np.array([p0[0], p0[1], plane_z])
    pts = origin + s[:, None, None] * along + g[None, :, None] * across
    return StripmapGrid(s, g, plane_z, pts)


AMBIGUITY_METHODS = ("none", "weight", "adaptive")
AMBIGUITY_DEFAULTS = {
    "method": "weight",   # sonar-v6rn: the owner's 2026-12-08 decision ("use ambiguity suppression"); "none" = before
    "level_db": -20.0,    # ambiguity-to-signal amplitude ratio at which a look's weight is 1/2 (ours, by measurement)
    "max_widening": 1.2,  # the weight is applied only if the predicted along-track -3 dB width stays within this many
                          # times D/2 (D the transmit aperture); else the image is as before. None: no limit (ours)
    # `adaptive` only (opt-in, sonar-v6rn follow-up, ours): the weighted image where the local energy of the band's
    # edge looks over its centre exceeds what a scatterer gives by more than the margin (a copy), the full image elsewhere
    "window_m": 0.3,             # side of the square window the local energies are averaged over, m
    "margin_db": [3.0, 9.0],     # edge/centre energy ratio over the scatterer's own: full image below, weighted above
}


def _parse_ambiguity_options(spec) -> dict:
    """Normalise `ambiguity_suppression`: None/False/"none" (off), True/"weight", or {method, level_db}."""
    if spec is None or spec is False:
        return {**AMBIGUITY_DEFAULTS, "method": "none"}
    if spec is True:
        return dict(AMBIGUITY_DEFAULTS)
    if isinstance(spec, str):
        spec = {"method": spec}
    if not isinstance(spec, dict):
        raise ValueError(f"ambiguity_suppression: expected a method name, bool, None or dict, got {type(spec).__name__}")
    for k in spec:
        if k not in AMBIGUITY_DEFAULTS:
            raise ValueError(f"ambiguity_suppression.{k}: unknown key (keys: {sorted(AMBIGUITY_DEFAULTS)})")
    cfg = {**AMBIGUITY_DEFAULTS, **spec}
    cfg["method"] = str(cfg["method"]).strip().lower()
    if cfg["method"] not in AMBIGUITY_METHODS:
        raise ValueError(f"ambiguity_suppression.method: must be one of {AMBIGUITY_METHODS}, got {cfg['method']!r}")
    if not np.isfinite(float(cfg["level_db"])) or float(cfg["level_db"]) >= 0.0:
        raise ValueError("ambiguity_suppression.level_db: must be a finite number of dB below 0")
    if not float(cfg["window_m"]) > 0.0:
        raise ValueError("ambiguity_suppression.window_m: must be > 0")
    lo_hi = [float(v) for v in cfg["margin_db"]]
    if len(lo_hi) != 2 or not lo_hi[0] < lo_hi[1]:
        raise ValueError("ambiguity_suppression.margin_db: must be [low, high] with low < high")
    if cfg["max_widening"] is not None and not float(cfg["max_widening"]) > 0.0:
        raise ValueError("ambiguity_suppression.max_widening: must be a positive factor or null")
    return cfg


def grating_spacing(records) -> float | None:
    """The receive array's along-track grating-lobe spacing in direction cosine, wavelength / element pitch (ours).

    The pitch is that of the receive elements' lever arms along the transmit's azimuth axis (body frame; stacked
    rows share it); the wavelength is the records' sound speed over the centre frequency. None when there is no
    grating lobe to suppress: fewer than two elements along track, or a spacing of 1 or more (the lobe is then
    outside the visible directions of every look the beams allow).
    """
    r0 = records[0]
    geo = r0.geometry
    rx = list(geo.rx)
    if len(rx) < 2:
        return None
    _, az_tx, _ = _element_axes(geo.tx.boresight)
    s = np.sort(np.array([float(np.dot(np.asarray(e.lever_arm, float), az_tx)) for e in rx]))
    d = np.diff(s)
    d = d[d > 1e-5]
    if d.size == 0:
        return None
    pitch = float(np.median(d))
    w = r0.transmit.waveform
    fc = float(r0.samples.center_frequency) or 0.5 * (float(w.f_start) + float(w.f_stop))
    du = float(r0.environment.sound_speed) / max(fc, 1.0) / pitch
    return du if du < 1.0 else None


def ambiguity_weight(u, bw_tx: float, bw_rx: float, du: float, level_db: float):
    """NumPy mirror of the kernel's `recon::ambiguity_weight` (backproject_kernel.hpp; sonar-v6rn, ours)."""
    def p(v):
        out = np.ones_like(np.asarray(v, float))
        for bw in (bw_tx, bw_rx):
            if np.isfinite(bw):
                out = out * np.sinc(0.886 * np.asarray(v, float) / bw)
        return out
    rho = 10.0 ** (level_db / 20.0)
    s, a1, a2 = p(u), p(np.asarray(u) + du), p(np.asarray(u) - du)
    num = s * s * rho * rho
    den = num + a1 * a1 + a2 * a2
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def predicted_width(records, du: float | None, level_db: float | None, *, fov_factor: float,
                    directivity_weight: bool) -> tuple[float, float]:
    """(along-track -3 dB width, D/2) in metres from the two-way azimuth pattern model (ours).

    The image's along-track response is the sum over the processed looks u of weight(u) P(u) exp(2 i k u x): the
    `fov_factor` band of the transmit beam, the directivity taper if asked, and the ambiguity weight if `du` is given.
    D = 0.886 lambda / (transmit FWHM). It matched the measured MINSAS widths within 0.05 cm
    (docs/tasks/SAS_IMAGE_QUALITY.md section 12).
    """
    r0 = records[0]
    w = r0.transmit.waveform
    fc = float(r0.samples.center_frequency) or 0.5 * (float(w.f_start) + float(w.f_stop))
    lam = float(r0.environment.sound_speed) / max(fc, 1.0)
    bw_tx = float(r0.geometry.tx.beamwidth_az)
    bw_rx = float(r0.geometry.rx[0].beamwidth_az)
    half_d = 0.5 * 0.886 * lam / bw_tx
    u_max = float(np.sin(min(0.5 * fov_factor * bw_tx, 0.5 * np.pi))) if fov_factor > 0 else 1.0
    u = np.linspace(-u_max, u_max, 801)

    def p(v):
        out = np.where(np.abs(v) <= 1.0, 1.0, 0.0)
        for bw in (bw_tx, bw_rx):
            if np.isfinite(bw):
                out = out * np.sinc(0.886 * v / bw)
        return out

    wgt = p(u) if directivity_weight else np.ones_like(u)
    if du is not None:
        rho = 10.0 ** (level_db / 20.0)
        s, a2 = p(u), p(u + du) ** 2 + p(u - du) ** 2
        den = s * s * rho * rho + a2
        wgt = wgt * np.where(den > 0, s * s * rho * rho / np.where(den > 0, den, 1.0), 0.0)
    x = np.linspace(-8.0 * half_d, 8.0 * half_d, 2001)
    resp = np.abs(np.exp(2j * (2 * np.pi / lam) * np.outer(x, u)) @ (wgt * p(u))) ** 2
    above = np.nonzero(resp >= 0.5 * resp.max())[0]
    return float(x[above[-1]] - x[above[0]]), half_d


def _ambiguity_arg(records, spec, *, fov_factor: float = 1.13, directivity_weight: bool = False,
                   info: dict | None = None):
    """The kernel's `ambiguity` argument (du, rho) for `ambiguity_suppression`, or None (off, nothing to do, or the
    predicted main lobe beyond `max_widening` x D/2). `info`, when given, receives what was decided and why."""
    cfg = _parse_ambiguity_options(spec)
    out = {"method": cfg["method"], "applied": False}
    if info is not None:
        info.update(out)
    if cfg["method"] == "none":
        return None
    du = grating_spacing(records)
    if du is None:
        out["reason"] = "no grating lobe in view"
    elif not np.isfinite(float(records[0].geometry.tx.beamwidth_az)):
        out["reason"] = "omnidirectional transmit: no pattern to weight by"
        du = None
    else:
        out["grating_spacing"] = du
        if cfg["max_widening"] is not None and cfg["method"] == "weight":
            width, half_d = predicted_width(records, du, float(cfg["level_db"]), fov_factor=fov_factor,
                                            directivity_weight=directivity_weight)
            out.update(predicted_width_m=width, half_aperture_m=half_d)
            if width > float(cfg["max_widening"]) * half_d:
                out["reason"] = (f"predicted along-track width {width * 100:.2f} cm exceeds "
                                 f"{float(cfg['max_widening'])} x D/2 = {float(cfg['max_widening']) * half_d * 100:.2f} cm")
                du = None
    if info is not None:
        info.update(out, applied=du is not None)
    if du is None:
        return None
    return (du, float(10.0 ** (float(cfg["level_db"]) / 20.0)))


def _edge_to_centre_ratio(records, du: float, level_db: float, *, fov_factor: float,
                          directivity_weight: bool) -> float:
    """What a scatterer's own image gives for |full - weighted|^2 over |weighted|^2 (energy, Parseval over the processed
    looks of the pattern model; ours): the reference the adaptive blend measures copies against."""
    r0 = records[0]
    bw_tx = float(r0.geometry.tx.beamwidth_az)
    bw_rx = float(r0.geometry.rx[0].beamwidth_az)
    u_max = float(np.sin(min(0.5 * fov_factor * bw_tx, 0.5 * np.pi))) if fov_factor > 0 else 1.0
    u = np.linspace(-u_max, u_max, 801)
    base = np.ones_like(u)
    for bw in (bw_tx, bw_rx):
        if np.isfinite(bw):
            base = base * np.sinc(0.886 * u / bw)
    sig = base * (base if directivity_weight else 1.0)
    w = ambiguity_weight(u, bw_tx, bw_rx, du, level_db)
    return float(np.sum(((1.0 - w) * sig) ** 2) / max(np.sum((w * sig) ** 2), 1e-30))


def _adaptive_blend(full: np.ndarray, weighted: np.ndarray, points: np.ndarray, r0: float, cfg: dict):
    """full where the local edge/centre energy ratio is a scatterer's own, weighted where a copy raises it (ours).

    Both images are linear in the data: weighted = sum of w * looks, full - weighted = sum of (1 - w) * looks (the
    band's edge looks, where a grating-lobe copy lives). A scatterer's image holds them in the ratio r0 of its pattern;
    a copy holds mostly edge looks. The mask is 1 up to margin_db[0] over r0 and 0 from margin_db[1], linear in dB.
    """
    from scipy import ndimage
    shape = full.shape
    steps = []
    for axis in (0, 1):
        if shape[axis] > 1:
            d = np.diff(points, axis=axis)
            steps.append(max(float(np.median(np.linalg.norm(d, axis=-1))), 1e-6))
        else:
            steps.append(1.0)
    size = tuple(max(1, int(round(float(cfg["window_m"]) / st))) if n > 1 else 1 for st, n in zip(steps, shape))
    edge = ndimage.uniform_filter(np.abs(full - weighted).astype(np.float64) ** 2, size=size)
    centre = ndimage.uniform_filter(np.abs(weighted).astype(np.float64) ** 2, size=size)
    ratio_db = 10.0 * np.log10((edge + 1e-30) / (centre + 1e-30) / max(r0, 1e-30))
    lo, hi = (float(v) for v in cfg["margin_db"])
    m = np.clip((hi - ratio_db) / (hi - lo), 0.0, 1.0)
    return (weighted + m * (full - weighted)).astype(full.dtype, copy=False), m


MULTIPATH_MODES = ("off", "auto", "insas_gate", "subaperture", "combined")

MULTIPATH_DEFAULTS = {
    "mode": "auto",               # "off", "auto", "insas_gate", "subaperture", "combined"
    "n_sublooks": 6,              # azimuth squint sub-looks M >= 2 (`ours`; multi-look CF `via secondary`)
    "coherence_floor": 0.62,      # sub-look coherence below which amplitude weight reaches floor_gain (`ours`)
    "coherence_ceil": 0.88,       # sub-look coherence at/above which amplitude weight is 1.0 (`ours`)
    "pool_size": 3,               # minimum spatial max-pool width (pixels) preserving mainlobe 3 dB width (`ours`)
    "floor_gain": 0.05,           # linear amplitude floor (-26.02 dB) avoiding zero/NaN log levels (`ours`)
    "row_tolerance_m": None,      # None -> min(2 cm, lambda_min / 4), matching elevation.py (`ours`)
    "window_size": 3,             # local box window (pixels) for InSAS complex interferogram (`ours`)
    "min_row_coherence": 0.65,    # inter-row plane-wave coherence gate (`ours`)
    "min_height_m": -0.25,        # m above imaging plane; < 0 rejects underground bottom-bounce mirrors (`ours`)
    "max_height_m": None,         # m above imaging plane; None -> altitude - 0.5 m (`ours`)
    "height_transition_m": 0.20,  # smooth linear ramp width (m) at height gate edges (`ours`)
    "suppress_mixed_bed": True,   # underground-mirror-witnessed `db + bd` mixed bed-bounce gate (`ours`)
}


@dataclass
class MultipathGateResult:
    """Complex SAS image after multipath suppression together with physical diagnostic maps (`ours`)."""
    image: np.ndarray                             # [n0, n1] complex suppressed SAS image
    raw_image: np.ndarray                         # [n0, n1] complex unattenuated SAS image
    gain: np.ndarray                              # [n0, n1] float32 linear amplitude weight in [floor_gain, 1]
    mode: str                                     # resolved mode ("off", "subaperture", "insas_gate", "combined")
    n_rows: int                                   # detected vertical receive stave rows
    subaperture_coherence: np.ndarray | None = None    # [n0, n1] raw azimuth sub-look coherence in [0, 1]
    interferometric_height_m: np.ndarray | None = None  # [n0, n1] InSAS height above imaging plane, m
    row_coherence: np.ndarray | None = None            # [n0, n1] InSAS inter-row complex coherence in [0, 1]
    stats: dict | None = None


def _parse_multipath_options(spec) -> dict:
    """Normalise `multipath_suppression` (`None`/`False`/`'off'`, `True`/`'auto'`, mode string, or dict)."""
    import difflib
    if spec is None or spec is False:
        return {**MULTIPATH_DEFAULTS, "mode": "off"}
    if spec is True:
        return {**MULTIPATH_DEFAULTS, "mode": "auto"}
    if isinstance(spec, str):
        mode = spec.strip().lower()
        if mode not in MULTIPATH_MODES:
            raise ValueError(f"multipath_suppression: mode must be one of {MULTIPATH_MODES}, got {spec!r}")
        return {**MULTIPATH_DEFAULTS, "mode": mode}
    if not isinstance(spec, dict):
        raise ValueError(f"multipath_suppression: expected mode string, bool, None, or dict, got {type(spec).__name__}")
    for k in spec:
        if k not in MULTIPATH_DEFAULTS:
            near = difflib.get_close_matches(str(k), MULTIPATH_DEFAULTS.keys(), n=1)
            hint = f"; did you mean {near[0]!r}?" if near else ""
            raise ValueError(f"multipath_suppression.{k}: unknown key{hint}")
    cfg = {**MULTIPATH_DEFAULTS, **spec}
    mode = str(cfg["mode"]).strip().lower()
    if mode not in MULTIPATH_MODES:
        raise ValueError(f"multipath_suppression.mode: must be one of {MULTIPATH_MODES}, got {cfg['mode']!r}")
    cfg["mode"] = mode
    if int(cfg["n_sublooks"]) < 2:
        raise ValueError("multipath_suppression.n_sublooks: must be >= 2")
    if not (0.0 <= float(cfg["floor_gain"]) <= 1.0):
        raise ValueError("multipath_suppression.floor_gain: must lie in [0, 1]")
    if not (0.0 <= float(cfg["coherence_floor"]) < float(cfg["coherence_ceil"]) <= 1.0):
        raise ValueError("multipath_suppression: require 0 <= coherence_floor < coherence_ceil <= 1")
    return cfg


def _element_axes(boresight) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Python counterpart of `sonar::element_axes` in `sonar/core/directivity.hpp` (`confirmed`)."""
    b = np.asarray(boresight, dtype=float)
    b = b / np.linalg.norm(b)
    ref = np.array([0.0, 0.0, 1.0])
    along = float(np.dot(ref, b))
    if abs(along) > 0.999:
        ref = np.array([1.0, 0.0, 0.0])
        along = float(np.dot(ref, b))
        az = ref - b * along
        az /= np.linalg.norm(az)
        return b, az, np.cross(b, az)
    el = ref - b * along
    el /= np.linalg.norm(el)
    return b, np.cross(el, b), el


def _rotate_around(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation of vector `v` around unit `axis` by `angle_rad`."""
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return v * c + np.cross(axis, v) * s + axis * float(np.dot(axis, v)) * (1.0 - c)


def _resolution_pool_shape(records, points: np.ndarray, fov_factor: float, min_pool: int) -> tuple[int, int]:
    """Resolution-adaptive max-pool window (odd pixels per axis) spanning ~1.25 mainlobe widths (`ours`).

    Evaluating sub-look coherence pixel-by-pixel narrows a point target's -3 dB width because the
    full-aperture -3 dB skirt is by definition where sub-looks dephase by pi/2 (CF = 0.5). Pooling
    CF over one diffraction cell [Delta_x, Delta_r] holds the peak coherence constant across the
    mainlobe, preserving the exact D/2 along-track and c/(2B) range -3 dB widths and peak level.
    """
    n0, n1 = points.shape[:2]
    r0 = records[0]
    c0 = float(r0.environment.sound_speed)
    w = r0.transmit.waveform
    fc = float(r0.samples.center_frequency) or 0.5 * (float(w.f_start) + float(w.f_stop))
    lam = c0 / max(fc, 1.0)
    bw_f = abs(float(w.f_stop) - float(w.f_start)) or (1.0 / max(float(w.duration), 1e-9))
    res_r = 0.886 * c0 / (2.0 * bw_f)

    tx_bw = float(r0.geometry.tx.beamwidth_az)
    rx_bw = float(r0.geometry.rx[0].beamwidth_az)
    bw_az = min(b for b in (tx_bw, rx_bw) if np.isfinite(b) and b > 0.0) if (
        (np.isfinite(tx_bw) and tx_bw > 0.0) or (np.isfinite(rx_bw) and rx_bw > 0.0)
    ) else float("nan")
    if fov_factor > 0.0 and np.isfinite(bw_az):
        sin_half = np.sin(min(0.5 * fov_factor * bw_az, 0.5 * np.pi))
        res_x = 0.5 * lam / max(sin_half, 1e-4)
    else:
        p_first = records[0].rx_positions().mean(axis=0)
        p_last = records[-1].rx_positions().mean(axis=0)
        L = max(float(np.linalg.norm(p_last - p_first)), 1e-3)
        R_mid = float(np.linalg.norm(points[n0 // 2, n1 // 2] - 0.5 * (p_first + p_last)))
        res_x = 0.886 * lam * max(R_mid, 0.1) / (2.0 * L)

    # Identify physical step sizes along axis 0 and axis 1 of `points`.
    p_a = records[0].rx_positions().mean(axis=0)
    p_b = records[-1].rx_positions().mean(axis=0)
    track_vec = p_b - p_a
    track_len = float(np.linalg.norm(track_vec))
    along_u = track_vec / track_len if track_len > 1e-9 else np.array([1.0, 0.0, 0.0])

    sizes = []
    for axis, n_ax in ((0, n0), (1, n1)):
        if n_ax <= 1:
            sizes.append(1)
            continue
        diffs = np.diff(points, axis=axis)
        step = float(np.median(np.linalg.norm(diffs, axis=-1)))
        if step <= 1e-9:
            sizes.append(1)
            continue
        mean_dir = diffs.reshape(-1, 3).mean(axis=0)
        norm_dir = float(np.linalg.norm(mean_dir))
        cos_along = abs(float(np.dot(mean_dir / norm_dir, along_u))) if norm_dir > 1e-12 else 1.0
        res_ax = cos_along * res_x + (1.0 - cos_along) * res_r
        half_px = int(np.ceil(1.25 * res_ax / step))
        sz = max(int(min_pool), 2 * half_px + 1)
        if sz % 2 == 0:
            sz += 1
        sizes.append(min(sz, 2 * n_ax - 1 if n_ax > 1 else 1))
    return sizes[0], sizes[1]


def _subaperture_looks(records, points: np.ndarray, n_looks: int, *, fov_factor: float,
                       bp_kwargs: dict) -> np.ndarray:
    """Form `n_looks` complex azimuth sub-look SAS images `[n_looks, n0, n1]` (`ours`).

    For stripmap collections (`fov_factor > 0` and finite `tx.beamwidth_az`), the transmit
    azimuth cone is partitioned into `n_looks` squint sectors rotated around the element
    elevation axis so every pixel along the track receives all `n_looks` squint views and
    ray culling skips `(n_looks - 1) / n_looks` of ping-blocks per look (~1x total compute).
    For spotlight/rail collections (`fov_factor <= 0` or omnidirectional `tx`), pings are
    partitioned into `n_looks` contiguous sub-apertures along the track.
    """
    shape = points.shape[:2]
    flat_pts = points.reshape(-1, 3)
    # The ambiguity weight takes the transmit pattern from the record; a squint sub-look narrows and turns it, so the
    # sub-looks (used only for the coherence map) are formed without it.
    bp_kwargs = {k: v for k, v in bp_kwargs.items() if k != "ambiguity"}
    tx_bw = float(records[0].geometry.tx.beamwidth_az)
    use_squint = fov_factor > 0.0 and np.isfinite(tx_bw) and tx_bw > 0.0
    looks = []
    if use_squint:
        for m in range(n_looks):
            frac = (m + 0.5) / n_looks - 0.5
            sub_recs = []
            for r in records:
                rc = r.copy()
                geo = rc.geometry
                tx = geo.tx
                b_tx, _, el_tx = _element_axes(tx.boresight)
                psi = frac * fov_factor * float(tx.beamwidth_az)
                tx.boresight = tuple(float(v) for v in _rotate_around(b_tx, el_tx, psi))
                tx.beamwidth_az = float(tx.beamwidth_az) / n_looks
                geo.tx = tx
                rc.geometry = geo
                sub_recs.append(rc)
            im = core.backproject(sub_recs, flat_pts, fov_factor=fov_factor, **bp_kwargs).reshape(shape)
            looks.append(im)
    else:
        chunks = [list(c) for c in np.array_split(np.arange(len(records)), n_looks) if len(c) > 0]
        for idx_list in chunks:
            sub_recs = [records[int(i)] for i in idx_list]
            im = core.backproject(sub_recs, flat_pts, fov_factor=fov_factor, **bp_kwargs).reshape(shape)
            looks.append(im)
    return np.stack(looks, axis=0)


def _closest_approach_geometry(records, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel closest-approach slant range `R_grid` and vertical sensor-to-pixel offset `H_grid` (`ours`)."""
    p0 = records[0].rx_positions().mean(axis=0)
    p1 = records[-1].rx_positions().mean(axis=0)
    track = p1 - p0
    length = float(np.linalg.norm(track))
    along = track / length if length > 1e-9 else np.array([1.0, 0.0, 0.0])
    rel = points - p0
    s_proj = np.sum(rel * along, axis=-1, keepdims=True)
    sensor_ca = p0 + np.clip(s_proj, 0.0, max(length, 0.0)) * along
    diff = points - sensor_ca
    R_grid = np.linalg.norm(diff, axis=-1)
    H_grid = diff[..., 2]   # NED: positive when imaging plane lies below the sonar
    return R_grid, H_grid


def sas_multipath_gate(records, points: np.ndarray, *, interp: str = "sinc", fov_factor: float = 1.13,
                       directivity_weight: bool = False, cull_block: int = 16, compress: bool = True,
                       replica_window: str = "none", position_lookup: str = "analytic",
                       trajectory_allowance=None, stats: dict | None = None, backend=core.Backend.Host,
                       sound_speed_profile: dict | None = None,
                       multipath_suppression: str | bool | dict | None = "auto",
                       ambiguity_suppression: str | bool | dict | None = "weight") -> MultipathGateResult:
    """Focus a complex SAS image and suppress out-of-plane surface/seabed multipath (`ours`).

    Two physical discriminants operate on the shared 3-D backprojection kernel (`Host`, `Cuda`, `Metal`):

    1. **Multi-row interferometric vertical-angle & coherence gate (`insas_gate`, >= 2 stacked rows,
       `ours`; InSAS interferogram relation `via secondary`):**
       Each receive stave row is 3-D backprojected onto `points`. Because the kernel already
       compensates the exact 3-D two-way delay to the imaging plane `points`, true on-plane
       seabed scatterers have zero residual interferometric phase (`arg(<I_up * conj(I_dn)>_W) = 0`),
       proud objects at height `h > 0` above the plane have positive phase `+k_c * B * h / R`,
       underground bottom-bounce mirror images (`bb`) have negative phase `-k_c * B * h / R < 0`,
       and overlapping multipath waves degrade inter-row coherence `|<I_up * conj(I_dn)>_W|`.
       Furthermore, when `suppress_mixed_bed` is enabled, any elevated direct target (`h_est > 0`)
       whose predicted underground mirror at `rho_b = sqrt(rho_d^2 + 4 H h_est)` is physically
       witnessed (`h_est < 0` and passive reflection energy bound) also gates its halfway coherent
       `db + bd` mixed bed-bounce ghost at `rho_m = 0.5 * (rho_d + rho_b)` (`0` triggers in free field).

    2. **Resolution-preserving azimuth sub-aperture coherence gate (`subaperture`, 1 or more rows,
       `ours`; multi-look SAR/SAS coherence factor `via secondary`):**
       Splits the synthetic aperture into `n_sublooks` azimuth squint sub-beams (`tx` cone
       sectors for stripmap, ping chunks for spotlight/rail) and forms the multi-look coherence
       `CF = |sum_m I_m|^2 / (M * sum_m |I_m|^2)`. Surface-mixed multipath (`sd + ds`) suffers a
       quadratic range-migration curvature mismatch `(rho_surf - rho_direct)^2 / (8 rho_surf rho_direct)`
       across squint angles (`CF ~ 0.4-0.6` vs `~0.94` on direct targets). Max-pooling `CF` over
       one physical resolution cell (`_resolution_pool_shape`) before applying the smooth ramp
       `[coherence_floor, coherence_ceil]` preserves 100% of the diffraction-limited `-3 dB`
       mainlobe width (`D / 2`) and peak target calibration (`0.00 dB` loss).
    """
    from scipy import ndimage
    from .. import elevation

    cfg = _parse_multipath_options(multipath_suppression)
    records = list(records)
    prepare(records, compress=compress, window=replica_window, backend=backend)
    shape = points.shape[:2]
    flat_pts = points.reshape(-1, 3)

    bp_kw: dict = dict(interp=interp, directivity_weight=directivity_weight,
                       position_lookup=position_lookup, backend=backend)
    amb_info: dict = {}
    amb = _ambiguity_arg(records, ambiguity_suppression, fov_factor=fov_factor,
                         directivity_weight=directivity_weight, info=amb_info)
    if amb_info.get("method") == "adaptive":
        raise ValueError("ambiguity_suppression: 'adaptive' is not combined with multipath_suppression; use 'weight'")
    if amb is not None:
        bp_kw["ambiguity"] = amb
    if stats is not None:
        stats["ambiguity_suppression"] = amb_info
    if cull_block > 0 and fov_factor > 0:
        bp_kw.update(cull_block=cull_block, grid_shape=shape)
    if trajectory_allowance is not None:
        bp_kw["trajectory_allowance"] = trajectory_allowance
    if sound_speed_profile is not None:
        from .profile import table_for
        bp_kw["refraction"] = table_for(records, points, sound_speed_profile)

    r0 = records[0]
    c0 = float(r0.environment.sound_speed)
    wf = r0.transmit.waveform
    f_hi = max(float(wf.f_start), float(wf.f_stop), float(r0.samples.center_frequency or 0.0), 1.0)
    tol = float(cfg["row_tolerance_m"]) if cfg["row_tolerance_m"] is not None else min(0.02, 0.25 * c0 / f_hi)
    rows = elevation.find_rows(r0, tolerance=tol)
    n_rows = len(rows)

    req_mode = cfg["mode"]
    if req_mode == "off":
        call_kw = dict(bp_kw)
        if stats is not None:
            call_kw["stats"] = stats
        raw = core.backproject(records, flat_pts, fov_factor=fov_factor, **call_kw).reshape(shape)
        ones = np.ones(shape, dtype=np.float32)
        return MultipathGateResult(raw, raw, ones, "off", max(n_rows, 1), stats=stats)

    if req_mode == "insas_gate" and n_rows < 2:
        raise ValueError(f"multipath_suppression='insas_gate' requires at least 2 stacked receive rows; found {n_rows}")

    if req_mode == "auto":
        resolved = "combined" if n_rows >= 2 else "subaperture"
    else:
        resolved = req_mode

    use_insas = resolved in ("insas_gate", "combined")
    use_subap = resolved in ("subaperture", "combined")

    floor_g = float(cfg["floor_gain"])
    pool_shape = _resolution_pool_shape(records, points, fov_factor, int(cfg["pool_size"]))
    win_sz = max(1, int(cfg["window_size"]))
    win_shape = (win_sz if shape[0] > 1 else 1, win_sz if shape[1] > 1 else 1)

    raw_img = None
    w_insas = np.ones(shape, dtype=np.float64)
    h_est_map = None
    row_coh_map = None
    mixed_triggers = 0

    if use_insas:
        n_ch = int(r0.samples.n_channels)
        row_imgs = []
        for idx_r, chs in enumerate(rows):
            ch_set = set(chs)
            w_row = [[1.0 if c in ch_set else 0.0 for c in range(n_ch)] for _ in records]
            call_kw = dict(bp_kw)
            if idx_r == 0 and stats is not None:
                call_kw["stats"] = stats
            im_r = core.backproject(records, flat_pts, fov_factor=fov_factor, weights=w_row, **call_kw).reshape(shape)
            row_imgs.append(im_r)
        # Include any leftover channels not assigned to a row if present, else sum of row_imgs is full array
        assigned = {c for chs in rows for c in chs}
        if len(assigned) == n_ch:
            raw_img = np.sum(row_imgs, axis=0)
        else:
            raw_img = core.backproject(records, flat_pts, fov_factor=fov_factor, **bp_kw).reshape(shape)

        # Order rows along the array's vertical `up` vector and choose the smallest positive adjacent baseline
        # to maximize the unambiguous height interval lambda * R / B (`ours`).
        frame = elevation.array_frame(r0, rows)
        levers = np.array([e.lever_arm for e in r0.geometry.rx], dtype=float)
        rot0 = np.asarray(core.rotation_ned(*r0.geometry.rx_pose.rpy))
        pos_world = np.asarray(r0.geometry.rx_pose.position) + levers @ rot0.T
        row_heights = np.array([(pos_world[chs].mean(axis=0) - frame.origin) @ frame.up for chs in rows], dtype=float)
        order = np.argsort(row_heights)   # ascending: down -> up
        best_pair = None
        best_B = float("inf")
        for idx_lo, idx_hi in zip(order[:-1], order[1:]):
            dB = float(row_heights[idx_hi] - row_heights[idx_lo])
            if dB > 1e-5 and dB < best_B:
                best_B = dB
                best_pair = (int(idx_hi), int(idx_lo))
        if best_pair is None:
            raise ValueError("multipath_suppression: stacked rows have zero vertical baseline separation")

        i_up, i_dn = best_pair
        I_up, I_dn = row_imgs[i_up], row_imgs[i_dn]
        prod = I_up * np.conj(I_dn)
        c_re = ndimage.uniform_filter(prod.real.astype(np.float64), size=win_shape)
        c_im = ndimage.uniform_filter(prod.imag.astype(np.float64), size=win_shape)
        p_up = ndimage.uniform_filter(np.abs(I_up).astype(np.float64) ** 2, size=win_shape)
        p_dn = ndimage.uniform_filter(np.abs(I_dn).astype(np.float64) ** 2, size=win_shape)
        row_coh_map = np.hypot(c_re, c_im) / np.sqrt(p_up * p_dn + 1e-30)
        phi = np.arctan2(c_im, c_re)

        fc = float(r0.samples.center_frequency) or 0.5 * (float(wf.f_start) + float(wf.f_stop))
        k_c = 2.0 * np.pi * fc / c0
        R_grid, H_grid = _closest_approach_geometry(records, points)
        h_est_map = phi * R_grid / max(k_c * best_B, 1e-12)

        alt_med = max(float(np.median(np.abs(H_grid))), 1.0)
        min_h = float(cfg["min_height_m"])
        max_h = float(cfg["max_height_m"]) if cfg["max_height_m"] is not None else max(alt_med - 0.5, 1.0)
        trans_h = max(float(cfg["height_transition_m"]), 1e-3)
        min_rcoh = float(cfg["min_row_coherence"])

        w_lo = np.clip((h_est_map - (min_h - trans_h)) / trans_h, 0.0, 1.0)
        w_hi = np.clip(((max_h + trans_h) - h_est_map) / trans_h, 0.0, 1.0)
        w_rc = np.clip((row_coh_map - max(min_rcoh - 0.20, 0.0)) / 0.20, 0.0, 1.0)
        w_insas = ndimage.maximum_filter(w_lo * w_hi * w_rc, size=pool_shape)

        # Underground-mirror-witnessed mixed bed-bounce (`db + bd`) gate (`ours`).
        if bool(cfg["suppress_mixed_bed"]) and shape[0] >= 4 and shape[1] >= 4:
            P = np.abs(raw_img).astype(np.float64) ** 2
            med_p = float(np.median(P))
            dR1 = abs(float(np.median(np.diff(R_grid, axis=1))))
            dR0 = abs(float(np.median(np.diff(R_grid, axis=0))))
            transposed = dR0 > dR1
            if transposed:
                P_w, h_w, c_w, R_w, H_w = P.T, h_est_map.T, row_coh_map.T, R_grid.T, H_grid.T
            else:
                P_w, h_w, c_w, R_w, H_w = P, h_est_map, row_coh_map, R_grid, H_grid

            nx_w, ny_w = P_w.shape
            dy_step = max(float(np.median(np.linalg.norm(
                np.diff(points.transpose(1, 0, 2) if transposed else points, axis=1), axis=-1))), 1e-4)
            is_pk = P_w == ndimage.maximum_filter(P_w, size=(min(5, nx_w), min(7, ny_w)))
            p_thresh = max(1000.0 * med_p, 1.0e-4 * float(P_w.max()))
            elev_pks = is_pk & (h_w >= 0.40) & (c_w >= max(min_rcoh, 0.90)) & (P_w >= p_thresh)
            w_mixed = np.ones_like(P_w)
            ixs, iys = np.nonzero(elev_pks)
            for ix, iy in zip(ixs, iys):
                hd = float(h_w[ix, iy])
                pd = float(P_w[ix, iy])
                H_loc = abs(float(H_w[ix, iy]))
                if H_loc <= 0.5:
                    continue
                rho_d = float(R_w[ix, iy])
                rho_b_pred = float(np.sqrt(rho_d**2 + 4.0 * H_loc * hd))
                R_row = R_w[ix]
                jb = int(np.argmin(np.abs(R_row - rho_b_pred)))
                tol_px = max(3, int(round((0.08 + 0.04 * hd) / dy_step)))
                j0, j1 = max(0, jb - tol_px), min(ny_w, jb + tol_px + 1)
                if abs(float(R_row[jb]) - rho_b_pred) > 0.25 + 0.08 * hd or j0 >= j1:
                    continue
                i0, i1 = max(0, ix - 2), min(nx_w, ix + 3)
                patch_h = h_w[i0:i1, j0:j1]
                patch_c = c_w[i0:i1, j0:j1]
                patch_p = P_w[i0:i1, j0:j1]
                witness = ((patch_h <= -0.55 * hd) & (patch_h >= -1.60 * hd)
                           & (patch_c >= max(min_rcoh, 0.90))
                           & (patch_p >= 0.05 * pd) & (patch_p <= 4.0 * pd))
                if np.any(witness):
                    _, wj = np.unravel_index(int(np.argmax(np.where(witness, patch_p, -1.0))), patch_p.shape)
                    rho_b_act = float(R_row[j0 + wj])
                    rho_m = 0.5 * (rho_d + rho_b_act)
                    jm = int(np.argmin(np.abs(R_row - rho_m)))
                    if abs(jm - iy) >= 4:
                        rad_y = max(4, int(round(0.10 / dy_step)))
                        rad_x = min(3, nx_w // 2)
                        sx = slice(max(0, ix - rad_x), min(nx_w, ix + rad_x + 1))
                        sy = slice(max(0, jm - rad_y), min(ny_w, jm + rad_y + 1))
                        near_bed = np.abs(h_w[sx, sy]) < 0.45 * hd
                        w_mixed[sx, sy] = np.where(near_bed, 0.0, w_mixed[sx, sy])
                        mixed_triggers += int(np.count_nonzero(near_bed))
            w_insas = w_insas * (w_mixed.T if transposed else w_mixed)

    if raw_img is None:
        call_kw = dict(bp_kw)
        if stats is not None:
            call_kw["stats"] = stats
        raw_img = core.backproject(records, flat_pts, fov_factor=fov_factor, **call_kw).reshape(shape)

    w_subap = np.ones(shape, dtype=np.float64)
    cf_map = None
    n_looks_used = 1
    if use_subap and len(records) >= 2:
        max_looks = int(cfg["n_sublooks"])
        tx_bw = float(r0.geometry.tx.beamwidth_az)
        if fov_factor > 0.0 and np.isfinite(tx_bw) and tx_bw > 0.0:
            p_first = records[0].rx_positions().mean(axis=0)
            p_last = records[-1].rx_positions().mean(axis=0)
            advance = float(np.linalg.norm(p_last - p_first)) / max(len(records) - 1, 1)
            r_mid = float(np.linalg.norm(points[shape[0] // 2, shape[1] // 2] - 0.5 * (p_first + p_last)))
            beam_span = 2.0 * r_mid * float(np.sin(min(0.5 * fov_factor * tx_bw, 0.5 * np.pi)))
            pings_in_beam = beam_span / max(advance, 1e-6)
            max_looks = min(max_looks, max(2, int(pings_in_beam // 4.0)))
        n_looks = min(max_looks, max(len(records) // 2, 2))
        n_looks_used = n_looks
        looks = _subaperture_looks(records, points, n_looks, fov_factor=fov_factor, bp_kwargs=bp_kw)
        mags2 = np.abs(looks).astype(np.float64) ** 2
        # Count illuminated sub-looks (mags2 > 0: at least one ping inside the sub-look's FOV) so track edges
        # where outer squint sectors fall beyond the collection endpoints are not penalized (`ours`).
        m_illuminated = np.maximum(np.sum(mags2 > 0.0, axis=0).astype(np.float64), 2.0)
        coh_num = np.abs(looks.sum(axis=0)).astype(np.float64) ** 2
        coh_den = m_illuminated * np.sum(mags2, axis=0) + 1e-30
        cf_map = np.clip(coh_num / coh_den, 0.0, 1.0).astype(np.float32)
        cf_pooled = ndimage.maximum_filter(cf_map.astype(np.float64), size=pool_shape)
        lo, hi = float(cfg["coherence_floor"]), float(cfg["coherence_ceil"])
        w_subap = np.clip((cf_pooled - lo) / (hi - lo), 0.0, 1.0)

    w_combined = w_insas * w_subap
    gain = (floor_g + (1.0 - floor_g) * w_combined).astype(np.float32)
    suppressed = (raw_img * gain).astype(raw_img.dtype, copy=False)

    mp_stats = {
        "mode": resolved,
        "n_rows": max(n_rows, 1),
        "n_sublooks": int(n_looks_used) if use_subap else 1,
        "pool_shape": list(pool_shape),
        "mean_gain": float(np.mean(gain)),
        "suppressed_fraction": float(np.mean(gain < 0.5)),
        "mixed_bed_triggers": int(mixed_triggers),
    }
    if stats is not None:
        stats["multipath_suppression"] = mp_stats

    return MultipathGateResult(
        image=suppressed,
        raw_image=raw_img,
        gain=gain,
        mode=resolved,
        n_rows=max(n_rows, 1),
        subaperture_coherence=cf_map,
        interferometric_height_m=None if h_est_map is None else h_est_map.astype(np.float32),
        row_coherence=None if row_coh_map is None else row_coh_map.astype(np.float32),
        stats=mp_stats,
    )


def sas_image(records, points: np.ndarray, *, interp: str = "sinc", fov_factor: float = 1.13,
              directivity_weight: bool = False, cull_block: int = 16, compress: bool = True,
              replica_window: str = "none", position_lookup: str = "analytic",
              trajectory_allowance=None, stats: dict | None = None, backend=core.Backend.Host,
              sound_speed_profile: dict | None = None,
              multipath_suppression: str | bool | dict | None = "off",
              ambiguity_suppression: str | bool | dict | None = "weight") -> np.ndarray:
    """Backproject many pings onto a 2-D grid of points [n0, n1, 3]. Returns [n0, n1] complex.

    `fov_factor` limits each ping to pixels inside that multiple of the FWHM beam. The
    default 1.13 (= 1 / 0.886) processes an angular extent of lambda / D for an element of
    length D, which is the synthetic aperture behind the classic D / 2 resolution. A larger
    factor (up to 2.26, the main lobe null to null) gives finer resolution and lets in
    more of the along-track ambiguities. The default belongs to this function alone: a
    caller that has no value of its own passes none (config-driven chains pass only the
    keys their config gives).

    `trajectory_allowance` matters with a trajectory table (`position_lookup` other than
    "analytic") and a field-of-view limit: it is how far the kernel's pre-test lets the
    platform stray from its first-order pose within a ping before it rejects a pixel. None
    or "table" (the default, DECISIONS.md D-92) takes it from each ping's own table, at
    least 0.02 m, which is what a long ping or a turning platform needs; "fixed" is 0.02 m
    for every ping, the behaviour before; a number is metres.

    `sound_speed_profile` (opt-in; sonar-xp9i phase 2): {depth_m: [...], speed_m_s: [...], water_depth_m} (or depth /
    speed / water_depth): travel times through that depth-only profile in place of range over each record's one
    speed (recon/profile.py; the kernel's BpProfileTable). Without it nothing changes.

    `multipath_suppression` (opt-in; sonar-ya2c / D-368, `ours`): `"off"` / `None` / `False`
    (the default: raw linear backprojection unchanged), `"auto"` / `True` (`"combined"` when
    `>= 2` stacked receive rows are present, else `"subaperture"`), `"insas_gate"`,
    `"subaperture"`, `"combined"`, or a dict overriding `MULTIPATH_DEFAULTS`. See
    `sas_multipath_gate` for the interferometric elevation and sub-aperture coherence equations.

    `ambiguity_suppression` (sonar-v6rn; the default since the owner's decision of 2026-12-08): `"weight"` (the
    default; `True` the same) weights each ping's look at each pixel by the along-track ambiguity weight of the
    kernel (`ambiguity_weight`): s^2 rho^2 / (s^2 rho^2 + a^2), s the two-way azimuth pattern (transmit times element)
    at the look and a the pattern at the receive array's grating lobes, wavelength / element pitch away in direction
    cosine. It limits each pixel's processed azimuth band, smoothly, to the looks whose grating-lobe copy is under
    `level_db` (default -20 dB). It removes most of the ghost the grating lobe leaves R tan(asin(wavelength / pitch))
    up and down the track, and widens the along-track main lobe (docs/tasks/SAS_IMAGE_QUALITY.md section 12).
    `"none"` (or None / False) is the image before, bit for bit; so is an array with no grating lobe in view
    (one element along track, or wavelength / pitch of 1 or more), and so is a call whose predicted along-track
    main lobe with the weight (`predicted_width`, for this call's `fov_factor` and `directivity_weight`) would exceed
    `max_widening` (1.2) x D/2: an array whose grating lobe sits inside its own transmit beam (`sas_auv`: element,
    pitch and projector all 4 cm) cannot be weighted without losing the resolution, so its images stay as they were.
    A dict sets {method, level_db, max_widening}. `stats["ambiguity_suppression"]` says what was applied and why.
    `"adaptive"` (opt-in; not with `multipath_suppression`) images twice, with and without the weight, and keeps the
    full image where the local energy of the band's edge looks over its centre is a scatterer's own and the weighted
    image where a copy raises it (`window_m`, `margin_db`; docs/tasks/SAS_IMAGE_QUALITY.md section 14): for arrays the
    guard refuses, it removes the copy (sas_auv: -16 to -32 dB) without widening the main lobe.
    """
    if multipath_suppression is None or multipath_suppression is False or (
        isinstance(multipath_suppression, str) and multipath_suppression.strip().lower() == "off"
    ):
        records = list(records)
        prepare(records, compress=compress, window=replica_window, backend=backend)
        shape = points.shape[:2]
        kw = {}
        if cull_block > 0 and fov_factor > 0:
            kw = dict(cull_block=cull_block, grid_shape=shape)
        if stats is not None:
            kw["stats"] = stats
        if trajectory_allowance is not None:
            kw["trajectory_allowance"] = trajectory_allowance
        if sound_speed_profile is not None:
            from .profile import table_for
            kw["refraction"] = table_for(records, points, sound_speed_profile)
        amb_info: dict = {}
        amb = _ambiguity_arg(records, ambiguity_suppression, fov_factor=fov_factor,
                             directivity_weight=directivity_weight, info=amb_info)
        if amb is not None:
            kw["ambiguity"] = amb
        if stats is not None:
            stats["ambiguity_suppression"] = amb_info
        img = core.backproject(records, points.reshape(-1, 3), interp=interp, fov_factor=fov_factor,
                               directivity_weight=directivity_weight, position_lookup=position_lookup,
                               backend=backend, **kw)
        if amb is not None and amb_info.get("method") == "adaptive":
            cfg = _parse_ambiguity_options(ambiguity_suppression)
            kw_full = {k: v for k, v in kw.items() if k not in ("ambiguity", "stats")}
            full = core.backproject(records, points.reshape(-1, 3), interp=interp, fov_factor=fov_factor,
                                    directivity_weight=directivity_weight, position_lookup=position_lookup,
                                    backend=backend, **kw_full).reshape(shape)
            r0 = _edge_to_centre_ratio(records, amb[0], float(cfg["level_db"]), fov_factor=fov_factor,
                                       directivity_weight=directivity_weight)
            out, m = _adaptive_blend(full, img.reshape(shape), points, r0, cfg)
            if stats is not None:
                amb_info.update(scatterer_ratio_db=float(10 * np.log10(max(r0, 1e-30))),
                                weighted_fraction=float(np.mean(m < 0.5)))
            return out
        return img.reshape(shape)
    return sas_multipath_gate(
        records, points, interp=interp, fov_factor=fov_factor, directivity_weight=directivity_weight,
        cull_block=cull_block, compress=compress, replica_window=replica_window,
        position_lookup=position_lookup, trajectory_allowance=trajectory_allowance, stats=stats,
        backend=backend, sound_speed_profile=sound_speed_profile,
        multipath_suppression=multipath_suppression, ambiguity_suppression=ambiguity_suppression,
    ).image

