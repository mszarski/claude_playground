"""Detection and tracking on range x bearing maps: normalisation, CFAR, clustering, tracks.

Inputs are power maps [n_bearing, n_range]. CFAR also exists as a C++ kernel for the host
and CUDA backends (libs/detect; `cfar(..., backend=...)`); the rest is NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


def _window_mean(power: np.ndarray, guard: int, train: int) -> np.ndarray:
    """Mean of the `train` cells on each side of every cell along range, skipping `guard`
    cells next to it. Edges use whatever cells exist."""
    n = power.shape[-1]
    csum = np.concatenate([np.zeros(power.shape[:-1] + (1,)), np.cumsum(power, axis=-1)], axis=-1)
    idx = np.arange(n)

    def span(lo, hi):
        lo = np.clip(lo, 0, n)
        hi = np.clip(hi, 0, n)
        return csum[..., hi] - csum[..., lo], (hi - lo)

    left, n_left = span(idx - guard - train, idx - guard)
    right, n_right = span(idx + guard + 1, idx + guard + 1 + train)
    raw = n_left + n_right
    count = np.maximum(raw, 1)
    return (left + right) / count, raw


def normalise(power: np.ndarray, guard: int = 4, train: int = 32) -> np.ndarray:
    """Split-window normaliser: each cell divided by the mean of its range neighbours.
    The output is a signal-to-background ratio that is flat over range."""
    p = np.asarray(power, dtype=float)
    mean, raw = _window_mean(p, guard, train)
    return np.where(raw > 0, p / np.maximum(mean, 1e-300), 0.0)


def cfar_threshold_factor(pfa: float, n_train: int) -> float:
    """Cell-averaging CFAR multiplier for exponentially distributed power (complex Gaussian
    noise): threshold = factor * mean of n_train cells gives the false-alarm rate `pfa`.
    Source: docs/REFERENCES.md Sec. 12.1."""
    return n_train * (pfa ** (-1.0 / n_train) - 1.0)


def cfar(power: np.ndarray, pfa: float = 1e-4, guard: int = 4, train: int = 32, backend=None,
         device: int = 0) -> np.ndarray:
    """Cell-averaging constant-false-alarm-rate detector along range. Returns a boolean map.

    With `backend` (core.Backend.Host or .Cuda) the C++ kernel runs instead of NumPy; it
    takes the map as float32 and gives the same detections except where a cell sits
    within rounding of its threshold.
    """
    if backend is not None:
        from . import _gpusonar as core
        return core.cfar(np.ascontiguousarray(power, dtype=np.float32), pfa=pfa, guard=guard, train=train,
                         backend=backend, device=device)
    power = np.asarray(power, dtype=float)
    mean, raw = _window_mean(power, guard, train)
    safe = np.maximum(raw, 1)
    factor = safe * (pfa ** (-1.0 / safe) - 1.0)
    return (raw > 0) & (power > factor * mean)


@dataclass
class Detection:
    range: float
    bearing: float          # rad
    snr_db: float
    cells: int
    depth: float = float("nan")         # m, straight-line depth from elevation (stacked rows); NaN: none
    depth_sigma: float = float("nan")
    first_range: float = float("nan")   # m, the nearest cell of the cluster (its leading edge)
    depth_alternatives: list | None = None   # None: `depth` is the depth. A list: the elevation was ambiguous and these are
                                             # the other candidates' depths; a track with a depth takes the one that fits
    extent: float = float("nan")        # m in range the cluster spans (the multiscale detector); NaN: not reported
    arrivals: list | None = None        # [(range m, snr dB)], nearest first: the local peaks along range inside the detection
                                        # (the multiscale detector; libs/live detections.hpp), at most the 8 strongest
    time: float | None = None           # s, when the detection shows the target: for a monostatic echo the ping's transmit
                                        # time + range / c (D-156). None (or NaN, any value that is not finite): the
                                        # ping's time given to Tracker.update (as before)
    centroid_range: float = float("nan")  # m, the energy-weighted mean range of its samples (the multiscale detector),
                                          # whichever `range` reports: the elevation search, blanking and the burst
                                          # filter go by it (D-158). NaN: `range` is the centroid (libs/live detections.hpp)
    range_rate: float = float("nan")        # m/s, the Doppler bank's winning hypothesis (relative to the platform, opening
                                            # positive): a coarse estimate; NaN: no bank (libs/live detections.hpp, D4)
    range_rate_step: float = float("nan")   # m/s, the bank's step: the estimate's resolution
    range_sigma: float = float("nan")       # m, the tracker's range sigma for this detection (a tone's coarse range, D3); NaN:
                                            # the tracker's own (libs/live detections.hpp)
    doppler_path: int = 0                   # D3: 0 the sweep's map, 1 the tone's bank alone, 2 both
    doppler_hypothesis: int = -1            # winning hypothesis index in sweep_bank's DopplerPlan (-1 when off or tone-only)
    # D5 (opt-in, Tracker range_rate): the tracker takes `range_rate` as a measurement of the track's velocity with this
    # one-sigma (m/s), where the platform (the array in the tracker's frame at the ping: across, forward, m, and their rates
    # over ground, m/s) is given and finite. NaN: the rate is not used (no rate, or one not trusted: the sweep bank's on an
    # extended target, D-232). libs/live detections.hpp the same.
    range_rate_sigma: float = float("nan")
    platform_x: float = float("nan")
    platform_y: float = float("nan")
    platform_vx: float = float("nan")
    platform_vy: float = float("nan")
    rd_coupling: float = float("nan")       # s, dR / d(rdot) of the pulse (D-269: short-range mode); NaN: unmodelled
    rd_ownship_removed: bool = False        # True when ownship's range-Doppler shift was already subtracted from `range`

    def xy(self) -> np.ndarray:
        """(across, forward) position in the array's horizontal frame."""
        return self.range * np.array([np.sin(self.bearing), np.cos(self.bearing)])


RANGE_DOPPLER = ("off", "ownship", "full")     # the live chain's `range_doppler` words (libs/live parse_range_doppler)


def lfm_range_doppler_factor(waveform) -> float:
    """s: what a closing speed (m/s) is multiplied by to undo the range-Doppler coupling of a linear FM pulse
    (sonar-fyj): f0 T / (f_stop - f_start), f0 the centre frequency, T the duration. An echo closing at v reads
    f0 v T / B nearer with an up-chirp and as much farther with a down-chirp, so range + factor x v is the range without
    it; the sign of the sweep is in the factor. 0 for a pulse that is not a linear sweep (CW, Gaussian, HFM, arbitrary) or
    has no sweep: their coupling is not modelled here.

    Source: ours, from the matched filter of an LFM pulse (the derivation in tests/python/test_lfm_range_doppler.py,
    which holds it against the simulator within 5 %): a closing echo is shifted up by f_d = 2 v f0 / c to first order in
    v / c; against the nominal replica, sweep rate B / T, the same frequencies come f_d T / B earlier, a range of
    c / 2 x f_d T / B = f0 v T / B. The range-Doppler coupling of the LFM ambiguity function is textbook material; no
    textbook was opened for this (unconfirmed). libs/live lfm_range_doppler_factor is the same."""
    from . import _gpusonar as core
    sweep = float(waveform.f_stop) - float(waveform.f_start)
    if waveform.type != core.WaveformType.Lfm or sweep == 0.0:
        return 0.0
    return 0.5 * (float(waveform.f_start) + float(waveform.f_stop)) * float(waveform.duration) / sweep


def sweep_range_doppler_factor(waveform) -> float:
    """s: what a closing speed (m/s) is multiplied by to undo the range-Doppler coupling of a swept analytic pulse:
    f0 T / (f_stop - f_start) for LFM, f_stop T / (f_stop - f_start) for HFM (doppler.hfm_range_factor), and 0 for CW,
    Gaussian, Arbitrary or zero sweep. libs/live sweep_range_doppler_factor is the same."""
    from . import _gpusonar as core
    sweep = float(waveform.f_stop) - float(waveform.f_start)
    if sweep == 0.0:
        return 0.0
    if waveform.type == core.WaveformType.Lfm:
        return 0.5 * (float(waveform.f_start) + float(waveform.f_stop)) * float(waveform.duration) / sweep
    if waveform.type == core.WaveformType.Hfm:
        return float(waveform.f_stop) * float(waveform.duration) / sweep
    return 0.0


def refuse_unmodelled_coupling(waveform, mode: str | None) -> None:
    """D-256: raise when a range-Doppler correction `mode` other than "off" is explicitly asked of a sampled pulse
    (WaveformType.Arbitrary: a train, a code, a custom sampled pulse), whose coupling is not stated in the record:
    correcting it as 0 would be silently wrong. The live chain (both engines) refuses it with the same words;
    tools/gallery.py through this function."""
    from . import _gpusonar as core
    if mode not in (None, "off") and waveform.type == core.WaveformType.Arbitrary:
        raise ValueError(f"range_doppler {mode}: the record's pulse is a sampled waveform (e.g. a hyperbolic sweep); its range-Doppler "
                         "coupling is not a linear sweep's and is not corrected: set range_doppler off")


def group_flagged(rows, cols, bearings, merge_cells: int, merge_u: float) -> np.ndarray:
    """Which flagged cells (bearing index `rows`, range-cell index `cols`) are one detection: the group number of each.
    Two cells belong together when they are no further apart than `merge_cells` + 1 cells in range and `merge_u` in
    sin(bearing), and groups are closed under that (libs/live detector.hpp, DECISIONS D-95: within what the tracker can
    tell apart in range and half the beam's half-power width in bearing; `merge_cells` and `merge_u` come from the
    detector's plan, `live.detector_plan` / `core.live_detector_plan`). `merge_u` is never taken below one step of the
    bearing grid, so touching cells always belong together. The one grouping rule of the multiscale detector and of
    `cluster(..., merge=...)`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    rows, cols = np.asarray(rows), np.asarray(cols)
    sin_b = np.sin(np.asarray(bearings, dtype=float))
    if len(sin_b) > 1:
        merge_u = max(float(merge_u), float(np.abs(np.diff(sin_b)).max()))
    reach = int(merge_cells) + 1
    # Within 1 in the largest-coordinate distance of these: within merge_u and within `reach` cells.
    pts = np.stack([sin_b[rows] / (merge_u + 1e-12), cols / (reach + 1e-9)], axis=1)
    pairs = cKDTree(pts).query_pairs(1.0, p=np.inf, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(rows), len(rows)))
    return connected_components(graph, directed=False)[1]


def cluster(detections: np.ndarray, power: np.ndarray, ranges, bearings, guard: int = 4,
            train: int = 32, merge: tuple | None = None) -> list[Detection]:
    """Group touching detection cells and report one detection per group at its
    power-weighted centroid. `merge` = (merge_cells, merge_u): cells no further apart than that in range and in
    sin(bearing) are one group as well (`group_flagged`: the multiscale detector's rule, so that the pieces of one
    object that a tracker could not keep apart are one detection)."""
    if merge is None:
        labels, n = ndimage.label(detections, structure=np.ones((3, 3), dtype=int))
    else:
        fb, fj = np.nonzero(detections)
        labels, n = np.zeros(np.shape(detections), dtype=int), 0
        if len(fb):
            member = group_flagged(fb, fj, bearings, int(merge[0]), float(merge[1]))
            labels[fb, fj] = member + 1
            n = int(member.max()) + 1
    if n == 0:
        return []
    snr = normalise(power, guard, train)
    ranges, bearings = np.asarray(ranges), np.asarray(bearings)
    out = []
    for k in range(1, n + 1):
        ib, ir = np.nonzero(labels == k)
        w = power[ib, ir]
        out.append(Detection(float((w * ranges[ir]).sum() / w.sum()),
                             float((w * bearings[ib]).sum() / w.sum()),
                             float(10 * np.log10(snr[ib, ir].max())), int(len(ib)), first_range=float(ranges[ir].min())))
    return out


# --- the detector at the range resolution (cell_statistic: multiscale) ------------------------------
#
# libs/live detector.hpp says what it is and why; the plan (integration lengths, their thresholds, the sidelobe
# envelopes) comes from there (`core.live_detector_plan`), so both engines test against the same numbers. This is
# the NumPy application of it; tests/python/test_detector.py holds it to the C++ one.

CFAR_BACKGROUNDS = ("mean", "smallest_of")


def smallest_of_mean_factor(looks: float) -> float:
    """Exact E[min(Y_1, Y_2)] = 1 - Gamma(a + 1/2) / (sqrt(pi) Gamma(a + 1)) for independent Gamma(a, rate = a) means of
    `a = looks` exponential looks (`ours`, Trunk 1978 smallest-of split-window estimator `via secondary`, Richards 2014
    Sec. 7.4; libs/live detector.hpp smallest_of_mean_factor the same)."""
    import math
    a = float(looks)
    if not (a > 0.0 and math.isfinite(a)):
        return 1.0
    if a >= 1.0e4:
        inv = 1.0 / a
        return 1.0 - (1.0 - 0.125 * inv + (1.0 / 128.0) * inv * inv) / math.sqrt(math.pi * a)
    return 1.0 - math.exp(math.lgamma(a + 0.5) - math.lgamma(a + 1.0)) / math.sqrt(math.pi)


def background(cell_mean: np.ndarray, guard: int, train: int, *, mode: str = "mean",
               train_looks_per_cell: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """The multiscale detector's background of every cell of `cell_mean` [n_bearing, n_cells], and per range cell the
    number of independent training cells it is worth. `mode` "mean" (default): the mean of the `train` cells either side
    beyond `guard`, moved along the end-median slope where unbalanced; "smallest_of" (opt-in, sonar-lmxz): the unbiased
    smallest-of split-window estimate where both sides hold at least max(1, train // 2) cells, and "mean" closer to the
    ends (libs/live detector.hpp detector_background the same)."""
    if mode not in CFAR_BACKGROUNDS:
        raise ValueError(f"cfar background {mode!r}: one of {', '.join(CFAR_BACKGROUNDS)}")
    power = np.asarray(cell_mean, dtype=float)
    n = power.shape[-1]
    mean, _ = _window_mean(power, guard, train)
    j = np.arange(n)
    lo0, lo1 = np.clip(j - guard - train, 0, n), np.clip(j - guard, 0, n)
    hi0, hi1 = np.clip(j + guard + 1, 0, n), np.clip(j + guard + 1 + train, 0, n)
    n_lo, n_hi = lo1 - lo0, hi1 - hi0
    count = np.maximum(n_lo + n_hi, 1).astype(float)
    sloped = n >= 2 * train and train >= 8
    offset = (n_hi * (guard + 0.5 * (n_hi + 1.0)) - n_lo * (guard + 0.5 * (n_lo + 1.0))) / count if sloped else np.zeros(n)
    r = np.abs(offset) / train
    worth = 1.0 / (1.0 / count + (np.pi * r * r + 2.0 * r) / train)
    if sloped:
        med = [np.median(power[..., a:a + train], axis=-1) for a in (0, train, n - 2 * train, n - train)]
        with np.errstate(divide="ignore", invalid="ignore"):
            near = np.where((med[0] > 0) & (med[1] > 0), np.log(med[0] / med[1]) / train, 0.0)
            far = np.where((med[2] > 0) & (med[3] > 0), np.log(med[2] / med[3]) / train, 0.0)
        slope = np.where(offset[None, :] > 0.0, near[..., None], far[..., None])
        mean = mean * np.exp(np.clip(slope * offset[None, :], -2.3, 2.3))
    if mode == "smallest_of":
        min_half = max(1, int(train) // 2)
        so = (n_lo >= min_half) & (n_hi >= min_half)
        if np.any(so):
            csum = np.concatenate([np.zeros(power.shape[:-1] + (1,)), np.cumsum(power, axis=-1)], axis=-1)
            m_lo = (csum[..., lo1[so]] - csum[..., lo0[so]]) / n_lo[so]
            m_hi = (csum[..., hi1[so]] - csum[..., hi0[so]]) / n_hi[so]
            n_min = np.minimum(n_lo[so], n_hi[so]).astype(float)
            inv_bias = np.array([1.0 / smallest_of_mean_factor(float(c) * float(train_looks_per_cell)) for c in n_min])
            mean = mean.copy()
            mean[..., so] = np.minimum(m_lo, m_hi) * inv_bias
            worth[so] = n_min
    return mean, worth


def map_cell_looks(cell_mean: np.ndarray, guard: int, train: int, rows: int = 1, clip: float = 4.0) -> float:
    """Opt-in (cfar.noise_model map, sonar-cl0q; libs/live detector.hpp map_cell_looks, the same arithmetic): the equivalent
    looks of one row's cell mean on a map of cell means [n_bearing, n_cells]: mean^2 / variance of each cell over its
    background (the plain mean of the `train` cells either side beyond `guard`), over the cells whose training window is
    whole and holds no echo (no cell at or above `clip` over its own background within guard + train either side, itself
    included), divided by `rows`. NaN when fewer than 100 cells are left or there is no variance."""
    p = np.asarray(cell_mean, dtype=np.float32).astype(float)
    if p.ndim != 2 or train < 1 or guard < 0 or rows < 1:
        return float("nan")
    n_c = p.shape[1]
    first, last = guard + train, n_c - guard - train
    if last <= first:
        return float("nan")
    reach = guard + train
    prefix = np.concatenate([np.zeros((p.shape[0], 1)), np.cumsum(p, axis=1)], axis=1)
    j = np.arange(first, last)
    lo = prefix[:, j - guard] - prefix[:, j - guard - train]
    hi = prefix[:, j + guard + 1 + train] - prefix[:, j + guard + 1]
    bg = (lo + hi) / (2.0 * train)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(bg > 0.0, p[:, first:last] / np.where(bg > 0.0, bg, 1.0), -1.0)
    hot = np.zeros(p.shape, dtype=np.int64)
    hot[:, first:last] = ~(r < clip)
    hot_prefix = np.concatenate([np.zeros((p.shape[0], 1), dtype=np.int64), np.cumsum(hot, axis=1)], axis=1)
    a, e = np.maximum(j - reach, 0), np.minimum(j + reach + 1, n_c)
    clean = (hot_prefix[:, e] - hot_prefix[:, a] == 0) & (r >= 0.0)
    r = r[clean]
    if r.size < 100:
        return float("nan")
    mean = float(r.sum()) / r.size
    var = float((r * r).sum()) / r.size - mean * mean
    if not var > 0.0:
        return float("nan")
    return mean * mean / var / rows


def rounded_looks(looks: float) -> float:
    """The looks the chain plans with: map_cell_looks rounded to 0.01 (libs/live rounded_looks)."""
    return float(np.floor(looks * 100.0 + 0.5) / 100.0) if np.isfinite(looks) else looks


def check_plan(plan: dict) -> None:
    """Refuses a plan whose first scale is not the single-sample test (`cells` 0) or whose other scales are not means of
    one cell or more: `multiscale` reads scale 0 as the single sample in its flag test, its arrivals and its leading
    edge. `live_detector_plan` always puts it first, whatever `integrate_cells` holds; a plan built by hand need not
    (libs/live detector.hpp check_plan; sonar-d99)."""
    scales = plan.get("scales") or []
    if not scales or int(scales[0]["cells"]) != 0:
        raise ValueError("detector plan: its first scale must be the single-sample test (cells 0); plan_detector puts it there")
    if any(int(s["cells"]) < 1 for s in scales[1:]):
        raise ValueError("detector plan: scales after the first are means of one cell or more")
    hull = plan.get("hull")
    if hull is not None:
        blocks, bc, hi = int(hull["blocks"]), int(hull["block_cells"]), int(hull["highlights"])
        if blocks < 0 or (blocks > 0 and (bc < 1 or hi < 1 or hi > blocks)):
            raise ValueError("detector plan: invalid hull scale parameters")
    bg_mode = plan.get("background", "mean")
    if bg_mode not in CFAR_BACKGROUNDS:
        raise ValueError(f"cfar background {bg_mode!r}: one of {', '.join(CFAR_BACKGROUNDS)}")
    ts, td = float(plan.get("tail_span_m", 0.0)), float(plan.get("tail_decay_db", 6.0))
    if not (np.isfinite(ts) and ts >= 0.0 and np.isfinite(td) and td >= 0.0):
        raise ValueError("detector plan: invalid tail merge parameters")


EDGE_NOISE = 2.0      # libs/live detector.hpp kEdgeNoise (3 dB)


def _pulse_edge_range(idx, line, fine_ranges, factor: float, plan: dict) -> float:
    """cfar.range_edge_correction pulse (opt-in, sonar-8h09; libs/live detector.cpp pulse_edge_range, the same arithmetic in
    the same order): the range of the group's nearest arrival that is not a stronger arrival's compressed pulse. `idx`: the
    group's samples (sorted), `line` their power over the background (the strongest of the group's bearings). NaN when
    no sample exceeds `factor`."""
    n = len(idx)
    peaks = []
    for q in range(n):
        left = q > 0 and idx[q - 1] == idx[q] - 1
        right = q + 1 < n and idx[q + 1] == idx[q] + 1
        if line[q] <= factor:
            continue
        if (left and line[q - 1] >= line[q]) or (right and line[q + 1] > line[q]):
            continue
        peaks.append(q)
    if not peaks:
        return float("nan")
    peaks.sort(key=lambda q: -line[q])          # stable: ties keep the nearer first
    slack, h, scallop = float(plan["step_m"]), float(plan["edge_step_m"]), float(plan["edge_scallop"])
    env = plan["edge_envelope"]

    def envelope(dx):
        j = int(np.floor(max(dx - slack, 0.0) / h))
        return float(env[j]) if j < len(env) else 0.0

    kept, nearest = [], peaks[0]

    def skirt(q):
        rq = float(fine_ranges[idx[q]])
        return any(float(line[q]) <= EDGE_NOISE * float(line[k]) / scallop * envelope(abs(rq - float(fine_ranges[idx[k]]))) for k in kept)

    for q in peaks:
        if skirt(q):
            continue
        kept.append(q)
        if idx[q] < idx[nearest]:
            nearest = q
    # An arrival that is no local peak (the direct path on the rising side of later, stronger paths): two adjacent samples
    # over the threshold before the nearest arrival's peak that no kept peak's pulse explains; the range is the first.
    q = 0
    while q + 1 < n and idx[q] < idx[nearest]:
        if line[q] > factor and idx[q + 1] == idx[q] + 1 and line[q + 1] > factor and not skirt(q) and not skirt(q + 1):
            return float(fine_ranges[idx[q]])
        q += 1
    r0 = float(fine_ranges[idx[nearest]])
    w_sum = r_sum = 0.0
    for q in range(n):
        r = float(fine_ranges[idx[q]])
        if abs(r - r0) > float(plan["resolution_m"]):
            continue
        w_sum += float(line[q])
        r_sum += float(line[q]) * r
    return r_sum / w_sum if w_sum > 0.0 else r0


def _adaptive_envelope(e_b: np.ndarray, maybe: np.ndarray, fb: np.ndarray, fj: np.ndarray, b0: int, bearing_response) -> np.ndarray:
    """The bearing envelope of the flagged cells `maybe` raised to the adaptive beams' response to bearing b0 at each
    cell's range (sonar-gw0o; libs/live detector.cpp the same)."""
    idx = np.flatnonzero(maybe)
    if not len(idx):
        return e_b
    out = np.array(e_b, dtype=float, copy=True)
    for i in idx:
        out[i] = max(out[i], float(bearing_response(b0, int(fj[i]))[int(fb[i])]))
    return out


def multiscale(fine: np.ndarray, cell_mean: np.ndarray, fine_ranges, cell_ranges, bearings, guard: int, train: int,
               plan: dict, level: np.ndarray | None = None, bearing_response=None) -> tuple[list[Detection], np.ndarray]:
    """Detections on a map `fine` [n_bearing, n_cells * k] (power, k samples per range cell) with `cell_mean`
    [n_bearing, n_cells] its cell means, and the background of each cell. A cell is flagged when its strongest
    sample, its mean, or the mean of several cells about it exceeds that statistic's threshold over the background
    (the mean of `train` cells either side beyond `guard`); flagged cells a stronger cell's sidelobes explain are
    dropped; touching cells are one detection at the energy-weighted position of their samples, with the strongest
    sample over the background as its snr_db and the range it spans as its extent. `level` [n_bearing, n_cells]: the
    background to test against instead of the estimate from `cell_mean` (the thresholds still count the training cells);
    the live chain's Doppler bank with combine cfar (libs/live multiscale_detect's `given_level`). None: as before.
    `bearing_response(b0, j)` (the chain with `beamformer: mvdr`, sonar-gw0o; libs/live the same): [n_bearing] the power
    each beam passes, at range cell j, of an echo from bearing index b0 (flank.MvdrWeights.response); a flagged cell is
    then also put down to a stronger cell's sidelobes against that response where it exceeds the plan's (conventional)
    bearing envelope. None: the plan's envelope alone."""
    from . import _gpusonar as core
    check_plan(plan)
    k = int(plan["samples_per_cell"])
    n_b, n_c = cell_mean.shape
    fine_ranges, cell_ranges, bearings = np.asarray(fine_ranges, dtype=float), np.asarray(cell_ranges, dtype=float), np.asarray(bearings, dtype=float)
    cells = np.asarray(fine)[:, :n_c * k].reshape(n_b, n_c, k)
    looks = float(plan["train_looks_per_cell"])
    bg_mode = str(plan.get("background", "mean"))
    mean, count = background(cell_mean, guard, train, mode=bg_mode, train_looks_per_cell=looks)
    if level is not None:
        mean = np.asarray(level, dtype=float).reshape(n_b, n_c)
    floor = np.maximum(mean, 1e-300)
    peak = cells.max(axis=2).astype(float)
    scales = plan["scales"]
    hull = plan.get("hull")
    with_hull = hull is not None and int(hull["blocks"]) > 0
    sample_factor = float(scales[0]["factor"])          # the single-sample test's: the arrivals and the leading edge (sonar-d99)
    correction = {float(c): [core.training_correction(s["pfa"], float(c) * looks) for s in scales] for c in np.unique(count)}
    thr = np.array([[s["factor"] * correction[float(c)][i] for c in count] for i, s in enumerate(scales)])      # [scale, cell]
    flag = peak > thr[0][None, :] * floor
    csum = np.concatenate([np.zeros((n_b, 1)), np.cumsum(np.asarray(cell_mean, dtype=float), axis=1)], axis=1)
    j = np.arange(n_c)
    for i, s in enumerate(scales[1:], start=1):
        m = int(s["cells"])
        a = j - (m - 1) // 2
        ok = (a >= 0) & (a + m <= n_c)
        stat = (csum[:, a[ok] + m] - csum[:, a[ok]]) / m
        flag[:, ok] |= stat > thr[i][None, ok] * floor[:, ok]
    background_map = mean.astype(np.float32)

    if with_hull:
        m_blocks, bc, k_hi = int(hull["blocks"]), int(hull["block_cells"]), int(hull["highlights"])
        w_cells = m_blocks * bc
        cap = max((w_cells + 1) // 2, n_c // 2 - 2)
        h_guard = max(int(guard), min(int(hull["guard_cells"]), cap))
        h_mean, h_count = background(cell_mean, h_guard, train, mode=bg_mode, train_looks_per_cell=looks)
        if level is not None:
            h_mean = np.asarray(level, dtype=float).reshape(n_b, n_c)
        h_floor = np.maximum(h_mean, 1e-300)
        h_corr = {float(c): core.training_correction(float(hull["cfar_pfa"]), float(c) * looks) for c in np.unique(h_count)}
        hull_thr = np.array([float(hull["factor"]) * h_corr[float(c)] for c in h_count])
        hull_stat = np.zeros((n_b, n_c), dtype=np.float32)
        hull_equiv = np.zeros((n_b, n_c), dtype=np.float32)
        flag_u8 = flag.astype(np.uint8)
        a_h = j - (w_cells - 1) // 2
        ok_h = (a_h >= 0) & (a_h + w_cells <= n_c)
        if np.any(ok_h):
            starts = a_h[ok_h][:, None] + np.arange(m_blocks)[None, :] * bc
            if bc == 1:
                bms = peak[:, starts]
            else:
                blk_idx = starts[:, :, None] + np.arange(bc)[None, None, :]
                bms = peak[:, blk_idx].max(axis=3)
            if k_hi >= m_blocks:
                stat_h = bms.mean(axis=2)
            else:
                stat_h = np.partition(bms, m_blocks - k_hi, axis=2)[:, :, m_blocks - k_hi:].mean(axis=2)
            hull_stat[:, ok_h] = stat_h.astype(np.float32)
            hit_h = stat_h > hull_thr[None, ok_h] * h_floor[:, ok_h]
            denom_h = np.maximum(hull_thr[None, ok_h] - 1.0, 1e-6)
            eq_vals = (1.0 + (thr[0][None, ok_h] - 1.0) * ((stat_h / h_floor[:, ok_h] - 1.0) / denom_h)).astype(np.float32)
            hull_equiv[:, ok_h] = np.where(hit_h, eq_vals, np.float32(0.0))
            flag_u8[:, ok_h] = np.where((flag_u8[:, ok_h] == 0) & hit_h, np.uint8(2), flag_u8[:, ok_h])

        # Sidelobe suppression including hull-only flags, followed by materializing highlight sub-blocks.
        src_ratio = min(float(plan["source_ratio"]), float(plan["source_ratio"]) * (float(hull["factor"]) / float(scales[0]["factor"])))
        env_b, env_r = np.asarray(plan["bearing_envelope"]), np.asarray(plan["range_envelope"])
        fb, fj = np.nonzero(flag_u8)
        if len(fb):
            fp = peak[fb, fj]
            f_kind = flag_u8[fb, fj]
            fh = hull_stat[fb, fj].astype(float)
            alive = np.ones(len(fb), dtype=bool)
            owned = np.zeros(len(fb), dtype=bool)
            sin_b = np.sin(bearings)
            hull_half = w_cells // 2
            is_source = np.flatnonzero(fp >= src_ratio * background_map[fb, fj].astype(float))
            for q in is_source[np.argsort(-fp[is_source], kind="stable")]:
                if not alive[q]:
                    continue
                du = np.abs(sin_b[fb] - sin_b[fb[q]])
                e_b = env_b[np.minimum(np.floor(du / plan["u_step"] + 0.5).astype(int), len(env_b) - 1)]
                smear = np.floor(0.25 * plan["aperture_m"] * du / plan["cell_m"] + 0.5).astype(int)
                e_r = env_r[np.minimum(np.maximum(np.abs(fj - fj[q]) - smear, 0), n_c)]
                weaker = alive & (fp < fp[q])
                core_mask = (e_r >= 1.0) & (e_b >= 1.0)
                owned |= weaker & core_mask
                cand = weaker & ~core_mask & ~owned
                dc_h = np.maximum(np.abs(fj - fj[q]) - smear - hull_half, 0)
                e_rh = env_r[np.minimum(dc_h, n_c)]
                e_bs = e_b
                if bearing_response is not None:
                    maybe = cand & (((f_kind != 2) & (fp <= plan["margin"] * e_r * fp[q])) |
                                    ((f_kind == 2) & ((e_b < 1.0) | (dc_h >= 2)) & (fh <= plan["margin"] * e_rh * fp[q])))
                    e_bs = _adaptive_envelope(e_b, maybe, fb, fj, int(fb[q]), bearing_response)
                drop_std = (f_kind != 2) & (fp <= plan["margin"] * e_r * e_bs * fp[q])
                drop_hull = (f_kind == 2) & ((e_b < 1.0) | (dc_h >= 2)) & (fh <= plan["margin"] * e_rh * e_bs * fp[q])
                alive &= ~(cand & (drop_std | drop_hull))
            flag_u8 = np.zeros_like(flag_u8)
            flag_u8[fb[alive], fj[alive]] = f_kind[alive]

        reach = int(plan["merge_cells"]) + 1
        cell_hull_equiv = np.zeros((n_b, n_c), dtype=np.float32)
        for b_ in range(n_b):
            orig_flag1 = flag_u8[b_] == 1
            hull_js = np.flatnonzero((flag_u8[b_] != 0) & (hull_equiv[b_] > 0.0))
            flag_u8[b_, flag_u8[b_] == 2] = 0
            if not len(hull_js):
                continue
            pos = 0
            while pos < len(hull_js):
                end_pos = pos + 1
                while end_pos < len(hull_js) and int(hull_js[end_pos] - hull_js[end_pos - 1]) <= reach:
                    end_pos += 1
                run_js = hull_js[pos:end_pos]
                pos = end_pos
                eqs = hull_equiv[b_, run_js]
                best_idx = int(np.argmax(eqs))
                j_best = int(run_js[best_idx])
                eq_best = np.float32(eqs[best_idx])
                a_best = j_best - (w_cells - 1) // 2
                if a_best < 0 or a_best + w_cells > n_c:
                    continue
                any_flag1 = bool(np.any(orig_flag1[a_best:a_best + w_cells]))
                win_peaks = peak[b_, a_best:a_best + w_cells]
                c_peak = a_best + int(np.argmax(win_peaks))
                p_max = float(peak[b_, c_peak])
                bg_best = max(float(background_map[b_, j_best]), 1e-300)
                peak_is_source = p_max >= src_ratio * bg_best
                bm = win_peaks.reshape(m_blocks, bc).max(axis=1)
                c_grid = (a_best + np.arange(w_cells)).reshape(m_blocks, bc)
                d_min = np.minimum(np.abs(c_grid - c_peak).min(axis=1), n_c)
                keep_other = d_min > 1
                if peak_is_source:
                    keep_other &= bm > float(plan["margin"]) * env_r[d_min] * p_max
                if any_flag1 and k_hi > 1:
                    other_bm = bm[keep_other]
                    if not len(other_bm):
                        continue
                    take = min(len(other_bm), k_hi - 1)
                    if float(np.sort(other_bm)[::-1][:take].mean()) <= 0.8 * float(hull["factor"]) * bg_best:
                        continue
                order = np.argsort(-bm, kind="stable")
                max_bm = float(bm[order[0]])
                cut = min(max(0.5 * float(hull["factor"]) * bg_best, 0.25 * max_bm), 0.999999 * max_bm)
                for m in order[:k_hi]:
                    if float(bm[m]) <= cut:
                        continue
                    c0, c1 = a_best + int(m) * bc, a_best + (int(m) + 1) * bc
                    flag_u8[b_, c0:c1] = 1
                    cell_hull_equiv[b_, c0:c1] = np.maximum(cell_hull_equiv[b_, c0:c1], eq_best)
        flag = flag_u8 > 0
        fb, fj = np.nonzero(flag)
    else:
        # Cells that a stronger cell's sidelobes explain are dropped, strongest source first.
        fb, fj = np.nonzero(flag)
        if len(fb):
            fp = peak[fb, fj]
            alive = np.ones(len(fb), dtype=bool)
            # A cell inside the core of a stronger source (its half-power beam, the next range cell) is that source's own:
            # not dropped by another source's sidelobe rule (it is still a source itself: a second arrival has its own sidelobes).
            owned = np.zeros(len(fb), dtype=bool)
            sin_b = np.sin(bearings)
            env_b, env_r = np.asarray(plan["bearing_envelope"]), np.asarray(plan["range_envelope"])
            is_source = np.flatnonzero(fp >= plan["source_ratio"] * background_map[fb, fj].astype(float))
            for q in is_source[np.argsort(-fp[is_source], kind="stable")]:
                if not alive[q]:
                    continue
                du = np.abs(sin_b[fb] - sin_b[fb[q]])
                e_b = env_b[np.minimum(np.floor(du / plan["u_step"] + 0.5).astype(int), len(env_b) - 1)]
                # Off the source's bearing its energy is spread in range by the array's own length: that many cells are let off.
                smear = np.floor(0.25 * plan["aperture_m"] * du / plan["cell_m"] + 0.5).astype(int)      # whole cells, to the nearest
                e_r = env_r[np.minimum(np.maximum(np.abs(fj - fj[q]) - smear, 0), n_c)]
                weaker = alive & (fp < fp[q])
                core = (e_r >= 1.0) & (e_b >= 1.0)
                owned |= weaker & core
                cand = weaker & ~core & ~owned
                if bearing_response is not None:
                    e_b = _adaptive_envelope(e_b, cand & (fp <= plan["margin"] * e_r * fp[q]), fb, fj, int(fb[q]), bearing_response)
                alive &= ~(cand & (fp <= plan["margin"] * e_r * e_b * fp[q]))
            flag = np.zeros_like(flag)
            flag[fb[alive], fj[alive]] = True
            fb, fj = fb[alive], fj[alive]

    # One detection per group of flagged cells that belong together: no further apart than merge_cells + 1 in range and
    # merge_u in sin(bearing) (touching cells always are). Groups in the order of their first cell, by bearing then range.
    out = []
    if len(fb):
        member = group_flagged(fb, fj, bearings, int(plan["merge_cells"]), float(plan["merge_u"]))
        ratio = peak / np.maximum(background_map.astype(float), 1e-300)
        if with_hull:
            ratio = np.maximum(ratio, cell_hull_equiv.astype(float))
        first = {}
        for i, g in enumerate(member):
            first.setdefault(int(g), i)
        comp_cells = [np.flatnonzero(member == g) for g in sorted(first, key=first.get)]
        tail_span = float(plan.get("tail_span_m", 0.0))
        if tail_span > 0.0 and len(comp_cells) > 1:
            sin_b_all = np.sin(bearings)
            tail_u = max(float(plan["merge_u"]), float(np.abs(np.diff(sin_b_all)).max())) if len(sin_b_all) > 1 else float(plan["merge_u"])
            decay = 10.0 ** (-float(plan.get("tail_decay_db", 6.0)) / 10.0)
            G = len(comp_cells)
            first_r = [float(cell_ranges[fj[idx]].min()) for idx in comp_cells]
            best_ratio = []
            peak_sin = []
            for idx in comp_cells:
                r_vals = ratio[fb[idx], fj[idx]]
                k_best = int(np.argmax(r_vals))
                best_ratio.append(float(r_vals[k_best]))
                peak_sin.append(float(sin_b_all[fb[idx[k_best]]]))
            by_snr = sorted(range(G), key=lambda g_: -best_ratio[g_])
            by_range = sorted(range(G), key=lambda g_: first_r[g_])
            absorbed_into = list(range(G))
            for a in by_snr:
                if absorbed_into[a] != a:
                    continue
                for b in by_range:
                    if b == a or absorbed_into[b] != b:
                        continue
                    dr = first_r[b] - first_r[a]
                    if not (0.0 < dr <= tail_span):
                        continue
                    if abs(peak_sin[b] - peak_sin[a]) > tail_u + 1e-12:
                        continue
                    if best_ratio[b] > best_ratio[a] * decay:
                        continue
                    if any(c != a and c != b and absorbed_into[c] == c
                           and first_r[a] < first_r[c] < first_r[b]
                           and abs(peak_sin[c] - peak_sin[a]) <= tail_u + 1e-12
                           for c in range(G)):
                        continue
                    absorbed_into[b] = a
            merged = []
            for g_ in range(G):
                if absorbed_into[g_] != g_:
                    continue
                parts = [comp_cells[g_]] + [comp_cells[b_] for b_ in range(G) if b_ != g_ and absorbed_into[b_] == g_]
                merged.append(np.sort(np.concatenate(parts)) if len(parts) > 1 else parts[0])
            comp_cells = merged
        for idx_c in comp_cells:
            ib, ir = fb[idx_c], fj[idx_c]
            w = cells[ib, ir, :].astype(float)                                   # [cell, sample]
            r = fine_ranges[(ir[:, None] * k + np.arange(k)[None, :])]
            near, far = float(cell_ranges[ir].min()), float(cell_ranges[ir].max())
            # Range: the energy-weighted mean of the group's samples. Bearing: the mean over its bearings weighted by what
            # each holds, over all its range cells, above half the strongest one's energy (the group ends at the beam's
            # half-power points on the bearing grid; a plain energy-weighted mean over a beam cut there is pulled towards
            # the grid, and weights that fall to nothing at the cut are not).
            rows_ = np.unique(ib)
            energy = np.array([w[ib == b_].sum() for b_ in rows_])
            # The level: half the strongest, or what the outermost bearings hold when that is more (a beam wider than the
            # modelled one is cut above its half-power points). Nothing above it (one or two bearings): the plain mean.
            soft = np.maximum(energy - max(0.5 * energy.max(), energy[0], energy[-1]), 0.0)
            if soft.sum() <= 0.0:
                soft = energy
            # Its arrivals: along range, the strongest sample over the group's bearings; the local peaks of that above the
            # single-sample threshold (a run of samples the group does not hold ends a peak), the 8 strongest, nearest first.
            sample = (ir[:, None] * k + np.arange(k)[None, :]).ravel()
            over = (w / np.maximum(background_map[ib, ir].astype(float), 1e-300)[:, None]).ravel()
            idx = np.unique(sample)
            line = np.full(len(idx), 0.0)
            np.maximum.at(line, np.searchsorted(idx, sample), over)
            left = np.concatenate([[False], idx[1:] == idx[:-1] + 1])
            right = np.concatenate([idx[:-1] == idx[1:] - 1, [False]])
            prev, nxt = np.concatenate([[0.0], line[:-1]]), np.concatenate([line[1:], [0.0]])
            is_peak = (line > sample_factor) & ~(left & (prev >= line)) & ~(right & (nxt > line))
            top = np.flatnonzero(is_peak)
            top = np.sort(top[np.argsort(-line[top], kind="stable")][:8])
            arrivals = [(float(fine_ranges[idx[q]]), float(10 * np.log10(line[q]))) for q in top]
            rng = centroid = float((w * r).sum() / w.sum())
            if plan.get("range_estimate", "centroid") == "first":
                # The leading edge (libs/live detector.hpp RangeEstimate::First, D-157): the nearest sample above the
                # single-sample threshold, else the nearest cell's centre.
                over_ = np.flatnonzero(line > sample_factor)
                rng = float(fine_ranges[idx[over_[0]]]) if len(over_) else near
                if plan.get("range_edge_correction", "off") == "pulse":
                    edge = _pulse_edge_range(idx, line, fine_ranges, sample_factor, plan)
                    if np.isfinite(edge):
                        rng = edge
            out.append(Detection(rng, float((soft * bearings[rows_]).sum() / soft.sum()),
                                 float(10 * np.log10(ratio[ib, ir].max())), int(len(ib)), first_range=near,
                                 extent=far - near + float(plan["cell_m"]), arrivals=arrivals, centroid_range=centroid))
    return out, background_map


# --- tracking -------------------------------------------------------------------------------------

@dataclass
class Track:
    id: int
    state: np.ndarray        # [x, y, vx, vy]
    cov: np.ndarray
    hits: int = 1
    misses: int = 0
    unobserved: int = 0                           # pings in a mixed-window stream whose receive window could not hold the track
    confirmed: bool = False
    history: list = field(default_factory=list)   # (time, x, y): the filtered position (the state) at each ping
    measured: list = field(default_factory=list)  # (x, y) per history row: the position of the detection the track took
                                                  # there, in the same frame; (NaN, NaN) on a row of a miss. Empty: none
                                                  # recorded (a track built from positions alone; classify then fits
                                                  # `history`, as before)
    pings: list = field(default_factory=list)     # s, per history row: the time of the ping it was added on (the time given
                                                  # to `Tracker.update`, the transmit time), where `history` holds the
                                                  # detection's own, transmit + R/c (D-156). classify uses it to refuse a
                                                  # velocity from echo delays alone (sonar-054). Empty: none recorded
    snr: list = field(default_factory=list)       # SNR (dB) of each detection it took
    cells: list = field(default_factory=list)     # flagged map cells of each detection it took (Detection.cells)
    depth: float = float("nan")                   # m, from the detections that carried one
    depth_var: float = float("inf")
    time: float = float("nan")                    # s, when `state` holds: its last detection's time, or the ping's after a miss
    rate_updates: int = 0                         # D5: range-rate measurements the track took (Tracker range_rate; 0 when off)
    last_rd_coupling: float = float("nan")        # s: rd_coupling of the last detection taken (D-269)
    rd_min: float = float("nan")
    rd_max: float = float("nan")


ASSOCIATIONS = ("likelihood", "in_order", "jpda")

# The tracker's opt-in tap (Tracker.tap; libs/live Tracker::set_tap, the same members): per update
#   time_s, gate, association; before [{id, hits, misses, confirmed}] (the tracks entering the update);
#   pairs [{track, detection, d2, cost, gated, nearest, x [2], s [sxx, sxy, syy]}]: every (track, detection) pair the
#     association compared that lies inside the gate (d2 < gate^2), and each track's nearest pair (smallest d2, the first
#     on a tie) even outside it; x the track predicted to the detection's time, s the innovation covariance there (m,
#     the tracker's frame: across, forward); cost d2 + ln|s| (likelihood association; null for in_order);
#   took [{track, detection}]; missed [ids]; dropped [{track..., reason}]; born [{track, detection}];
#   confirmed_now [ids]; after [{id, state [4], cov [16], hits, misses, confirmed, time}] (every track, tentative too).
# `detection` is the index into the detections given to the update (the report line's order in the live chain).
# With the range rate on (D5, `range_rate` not "off"), and only then: `range_rate` (the mode) and
#   rate [{track, detection, z, predicted, innovation, s, sigma}]: each range-rate update made (z the measured rate, m/s,
#     relative to the platform; predicted h(x) before the update; s its innovation variance, (m/s)^2; sigma the
#     measurement's), births included; with "update_and_gate" every pair also carries rate_d2 (innovation^2 / s at the
#     predicted state; null when the detection's rate is not used), and a pair whose rate_d2 >= gate^2 is not gated.
TRACKER_TAP = ("time_s", "gate", "association", "before", "pairs", "took", "missed", "dropped", "born",
               "confirmed_now", "after")
RANGE_RATE = ("off", "update", "update_and_gate")      # Tracker range_rate (D5); libs/live parse_range_rate the same


def rate_usable(d: "Detection") -> bool:
    """D5: the detection's range rate is a measurement for the tracker: the rate, its sigma (above 0) and the platform's
    position and velocity all finite. libs/live tracker.cpp the same."""
    vals = (getattr(d, "range_rate", np.nan), getattr(d, "range_rate_sigma", np.nan), getattr(d, "platform_x", np.nan),
            getattr(d, "platform_y", np.nan), getattr(d, "platform_vx", np.nan), getattr(d, "platform_vy", np.nan))
    return bool(np.all(np.isfinite(vals))) and d.range_rate_sigma > 0.0


def rate_model(x: np.ndarray, d: "Detection") -> tuple[float, np.ndarray] | None:
    """D5's measurement of a range rate (ours, from the geometry): the rate relative to the platform, opening positive, of a
    target at p = x[0:2] with velocity v = x[2:4] seen from a platform at o with velocity v_o (the tracker's horizontal,
    world-fixed frame: across, forward) is h(x) = u . (v - v_o), u = (p - o) / |p - o|. Its Jacobian (an extended Kalman
    update) is H = [w_t / R, u, ], R = |p - o|, w = v - v_o, w_t = w - u (u . w) its part across the line of sight. Returns
    (h, H [4]), or None with the target on the platform (R = 0). The slant's elevation is left out (the horizontal plane):
    cos 0.5 degree is 0.99996. libs/live tracker.cpp rate_model the same."""
    dx, dy = float(x[0]) - d.platform_x, float(x[1]) - d.platform_y
    r = float(np.hypot(dx, dy))
    if not r > 0.0:
        return None
    ux, uy = dx / r, dy / r
    wx, wy = float(x[2]) - d.platform_vx, float(x[3]) - d.platform_vy
    h = ux * wx + uy * wy
    return h, np.array([(wx - ux * h) / r, (wy - uy * h) / r, ux, uy])


def _tap_track(t: "Track") -> dict:
    return {"id": t.id, "state": [float(v) for v in t.state], "cov": [float(v) for v in np.asarray(t.cov).reshape(-1)],
            "hits": int(t.hits), "misses": int(t.misses), "confirmed": bool(t.confirmed), "time": float(t.time)}


def _tap_pairs_kept(rows, gate: float, rate_gate: bool = False) -> list:
    """The pairs the tap keeps (TRACKER_TAP): inside the gate, or a track's nearest. `rate_gate` (D5 update_and_gate):
    each pair carries rate_d2 and a pair whose rate_d2 >= gate^2 is not gated."""
    nearest = {}
    for i, r in enumerate(rows):
        if r[0] not in nearest or r[2] < rows[nearest[r[0]]][2]:
            nearest[r[0]] = i
    keep = set(nearest.values())
    out = []
    for i, (tid, j, d2, cost, x, s, rd2) in enumerate(rows):
        gated = d2 < gate**2 and not (rate_gate and np.isfinite(rd2) and rd2 >= gate**2)
        if gated or i in keep:
            out.append({"track": tid, "detection": int(j), "d2": float(d2), "cost": float(cost) if np.isfinite(cost) else None,
                        "gated": bool(gated), "nearest": i in keep, "x": [float(x[0]), float(x[1])],
                        "s": [float(s[0, 0]), float(s[0, 1]), float(s[1, 1])]})
            if rate_gate:
                out[-1]["rate_d2"] = float(rd2) if np.isfinite(rd2) else None
    return out


class Tracker:
    """Nearest-neighbour Kalman tracker with a constant-velocity model in the horizontal
    plane. Tracks start on any unassociated detection, are confirmed after `confirm_hits`
    updates and dropped after `max_misses` pings without one.

    `association` says how detections are shared out among tracks on each ping (D-141).
    Confirmed tracks always choose before tentative ones. "likelihood" (the default) then
    takes the (track, detection) pairs inside the gate most probable first, by the
    Gaussian negative log-likelihood d^2 + ln|S|, each track and each detection used once;
    ties go to the earlier track, then the earlier detection. "in_order" is the rule before
    D-141: each track in turn takes its nearest gated detection by d^2, so a track earlier
    in the list can take a detection that fits a later track better. That let new tracks
    climbing a boat's wake take the hull's detection from the hull's own track.
    `jpda` (opt-in, sonar-tlc): Joint Probabilistic Data Association across connected
    components of the bipartite validation matrix, followed by Gaussian mixture moment-matching
    Kalman updates.
    Sources: docs/REFERENCES.md Sec. 12.3; Fortmann, T. E., Bar-Shalom, Y. & Scheffe, M. (1983),
    "Sonar tracking of multiple targets using joint probabilistic data association," IEEE J. Ocean.
    Eng. OE-8(3), 173-184 (via secondary); Bar-Shalom, Y., Willett, P. K. & Tian, X. (2011),
    Tracking and Data Fusion: A Handbook of Algorithms, YBS Publishing (via secondary)."""

    def __init__(self, process_noise: float = 0.05, range_sigma: float = 2.0,
                 bearing_sigma: float = np.radians(1.0), gate: float = 4.0, confirm_hits: int = 3,
                 max_misses: int = 3, initial_speed_sigma: float = 10.0, depth_process_noise: float = 0.5,
                 association: str = "likelihood", range_rate: str = "off", hull_span_m: float = 0.0,
                 jpda_pd: float = 0.90, jpda_clutter_density: float = 1.0e-5,
                 bearing_sigma_snr: bool = False):
        if association not in ASSOCIATIONS:
            raise ValueError(f"tracker association {association!r}: one of {ASSOCIATIONS}")
        if range_rate not in RANGE_RATE:
            raise ValueError(f"tracker range_rate {range_rate!r}: one of {RANGE_RATE}")
        if isinstance(hull_span_m, bool) or not (isinstance(hull_span_m, (int, float, np.number)) and np.isfinite(float(hull_span_m)) and float(hull_span_m) >= 0.0):
            raise ValueError(f"tracker hull_span_m {hull_span_m!r}: must be finite and >= 0")
        if isinstance(jpda_pd, bool) or not (isinstance(jpda_pd, (int, float, np.number)) and np.isfinite(float(jpda_pd)) and 0.0 < float(jpda_pd) < 1.0):
            raise ValueError(f"tracker jpda_pd {jpda_pd!r}: must be finite and in (0, 1)")
        if isinstance(jpda_clutter_density, bool) or not (isinstance(jpda_clutter_density, (int, float, np.number)) and np.isfinite(float(jpda_clutter_density)) and float(jpda_clutter_density) > 0.0):
            raise ValueError(f"tracker jpda_clutter_density {jpda_clutter_density!r}: must be finite and > 0")
        if not isinstance(bearing_sigma_snr, (bool, np.bool_)):
            raise ValueError(f"tracker bearing_sigma_snr {bearing_sigma_snr!r}: expected true or false")
        self.association = association
        # D5 (opt-in): "update": after its position update a track takes a detection's range rate (rate_usable) as a
        # second, scalar Kalman update (sequential: the noises are independent; rate_model); "update_and_gate": also a
        # pair whose rate is gate sigmas or more from the track's predicted rate is no candidate. "off": as before.
        self.range_rate = range_rate
        self.hull_span_m = float(hull_span_m)
        self.jpda_pd = float(jpda_pd)
        self.jpda_clutter_density = float(jpda_clutter_density)
        self.bearing_sigma_snr = bool(bearing_sigma_snr)
        self.q = process_noise
        self.depth_q = depth_process_noise     # m per sqrt(s)
        self.range_sigma = range_sigma
        self.bearing_sigma = bearing_sigma
        self.gate = gate
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.initial_speed_sigma = initial_speed_sigma
        self.tracks: list[Track] = []
        self._next_id = 1
        self._took: dict = {}
        self._state_updated: set[int] = set()
        # Opt-in tap (docs/tasks/VISUALIZATION.md section 15, V6): with `tap` True each update leaves what it did in
        # `last_tap` (`TRACKER_TAP`); it only reads, so the tracks are bit-identical with it on or off. libs/live
        # Tracker::set_tap / last_tap the same.
        self.tap = False
        self.last_tap: dict | None = None
        self._tap_pairs: list | None = None
        self._tap_rate: list | None = None
        self._took_detection = None

    def _effective_bearing_sigma(self, d: Detection) -> float:
        # Opt-in SNR-adaptive bearing uncertainty (sonar-tlc, ours); bit-identical when off.
        if not self.bearing_sigma_snr or not np.isfinite(d.snr_db):
            return self.bearing_sigma
        snr_lin = 10.0 ** (float(d.snr_db) / 10.0)
        return max(0.25 * self.bearing_sigma, self.bearing_sigma / float(np.sqrt(max(snr_lin / 10.0, 0.25))))

    def _measurement_cov(self, d: Detection) -> np.ndarray:
        # Polar measurement noise rotated into Cartesian.
        s, c = np.sin(d.bearing), np.cos(d.bearing)
        j = np.array([[s, d.range * c], [c, -d.range * s]])
        rs = getattr(d, "range_sigma", float("nan"))
        rs = rs if np.isfinite(rs) else self.range_sigma      # a tone's coarse range (D3); NaN: as before
        if self.hull_span_m > 0.0:
            rs = float(np.hypot(rs, 0.5 * self.hull_span_m))
        bs = self._effective_bearing_sigma(d)
        return j @ np.diag([rs**2, bs**2]) @ j.T

    def _pair_measurement_cov(self, t: Track, d: Detection, pr_x: np.ndarray, pr_p: np.ndarray) -> np.ndarray:
        # D-269: radial variance inflated for the deterministic pulse-transition step (d.rd_coupling - t.last_rd_coupling) * rdot
        # when alternating pulses of different durations; identical to _measurement_cov on uniform streams.
        rd = getattr(d, "rd_coupling", float("nan"))
        last_rd = getattr(t, "last_rd_coupling", float("nan"))
        if not (np.isfinite(rd) and np.isfinite(last_rd) and abs(rd - last_rd) > 1e-6):
            return self._measurement_cov(d)
        dk = float(rd - last_rd)
        ox = float(d.platform_x) if np.isfinite(getattr(d, "platform_x", np.nan)) else 0.0
        oy = float(d.platform_y) if np.isfinite(getattr(d, "platform_y", np.nan)) else 0.0
        own_removed = bool(getattr(d, "rd_ownship_removed", False))
        ovx = 0.0 if own_removed else (float(d.platform_vx) if np.isfinite(getattr(d, "platform_vx", np.nan)) else 0.0)
        ovy = 0.0 if own_removed else (float(d.platform_vy) if np.isfinite(getattr(d, "platform_vy", np.nan)) else 0.0)
        dx, dy = float(pr_x[0]) - ox, float(pr_x[1]) - oy
        r = float(np.hypot(dx, dy))
        ux, uy = (dx / r, dy / r) if r > 0.0 else (float(np.sin(d.bearing)), float(np.cos(d.bearing)))
        rdot = ux * (float(pr_x[2]) - ovx) + uy * (float(pr_x[3]) - ovy)
        var_rdot = max(0.0, ux * ux * float(pr_p[2, 2]) + 2.0 * ux * uy * float(pr_p[2, 3]) + uy * uy * float(pr_p[3, 3]))
        rs = getattr(d, "range_sigma", float("nan"))
        rs = float(rs) if np.isfinite(rs) else self.range_sigma
        if self.hull_span_m > 0.0:
            rs = float(np.hypot(rs, 0.5 * self.hull_span_m))
        bs = self._effective_bearing_sigma(d)
        s, c = np.sin(d.bearing), np.cos(d.bearing)
        j = np.array([[s, d.range * c], [c, -d.range * s]])
        return j @ np.diag([rs**2 + dk**2 * (rdot**2 + var_rdot), bs**2]) @ j.T

    @staticmethod
    def _note_rd_coupling(t: Track, d: Detection) -> None:
        rd = getattr(d, "rd_coupling", float("nan"))
        if not np.isfinite(rd):
            return
        v = float(rd)
        t.last_rd_coupling = v
        t.rd_min = min(t.rd_min, v) if np.isfinite(t.rd_min) else v
        t.rd_max = max(t.rd_max, v) if np.isfinite(t.rd_max) else v

    @staticmethod
    def _take_depth(t: Track, d: Detection, gate: float = 3.0) -> None:
        """A scalar Kalman update of the track's depth with a detection's, when it has one. An
        ambiguous detection offers several candidates: a track that already has a depth takes
        the nearest if it is within `gate` sigma, and a track without one waits."""
        if not (np.isfinite(d.depth) and np.isfinite(d.depth_sigma) and d.depth_sigma > 0.0):
            return
        r = d.depth_sigma**2
        z = d.depth
        if d.depth_alternatives is not None:
            if not np.isfinite(t.depth):
                return
            z = min([d.depth] + list(d.depth_alternatives), key=lambda c: abs(c - t.depth))
            if abs(z - t.depth) > gate * np.sqrt(t.depth_var + r):
                return
        if not np.isfinite(t.depth):
            t.depth, t.depth_var = z, r
            return
        k = t.depth_var / (t.depth_var + r)
        t.depth += k * (z - t.depth)
        t.depth_var *= 1.0 - k

    def _predict(self, t: Track, to: float) -> tuple[np.ndarray, np.ndarray, float]:
        """The track's state, covariance and depth variance moved by the constant-velocity model from `t.time` to `to`.
        `to` may be earlier than `t.time` (`update` no longer asks for that since sonar-uc5: an earlier detection is
        taken at the track's time). The process noise then still grows the uncertainty: Q = G G^T q^2 is an outer product,
        positive semi-definite for either sign of dt, and the depth's random walk grows by q_d^2 |dt| (ours: a variance
        never shrinks by predicting; the same for dt >= 0 as before)."""
        dt = to - t.time
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        g = np.array([[0.5 * dt**2, 0], [0, 0.5 * dt**2], [dt, 0], [0, dt]])
        q = g @ g.T * self.q**2
        depth_var = t.depth_var + self.depth_q**2 * abs(dt) if np.isfinite(t.depth_var) else t.depth_var
        return f @ t.state, f @ t.cov @ f.T + q, depth_var

    def update(self, time: float, detections: list[Detection], observable_window: dict | None = None) -> list[Track]:
        """Advance to the ping at `time` (s) with its detections. Each detection is compared with every track predicted to
        the detection's own time (`Detection.time`, the ping's when None: a monostatic echo shows the target where it was
        when the sound reached it, transmit + range / c; D-156), a track takes its detection at that time and a new track
        is born there; a time that is not finite (NaN) counts as none, as in the C++ tracker. Tracks that take none count a
        miss and are predicted to `time`, or stay where they are if they already hold at a later time (the last detection
        they took was at transmit + R/c after this ping's transmit: a ping interval shorter than R/c), so a track never
        moves back in time. A detection timed before the time a track already holds (a nearer arrival on a ping sooner
        than R/c after the last, or pings without timestamps whose echo delays wander) is compared with and taken by that
        track at the track's own time (`_not_before`: held, dt = 0), so no history steps back in time (sonar-uc5).
        Returns the confirmed tracks."""
        h = np.eye(2, 4)
        whens = [time if d.time is None or not np.isfinite(d.time) else float(d.time) for d in detections]
        cache: dict = {}

        def predicted(ti: int, when: float):
            when = self._not_before(self.tracks[ti], when)
            key = (ti, when)
            if key not in cache:
                cache[key] = self._predict(self.tracks[ti], when)
            return cache[key]

        def on_no_detection(ti: int) -> None:
            if observable_window is not None and observable_window.get("active", False):
                pr_x, _, _ = predicted(ti, time)
                ox = float(observable_window.get("origin_x", 0.0))
                oy = float(observable_window.get("origin_y", 0.0))
                margin = float(observable_window.get("margin", 0.0))
                r_pred = float(np.hypot(pr_x[0] - ox, pr_x[1] - oy))
                if r_pred < float(observable_window["min_range"]) - margin or r_pred > float(observable_window["max_range"]) + margin:
                    self.tracks[ti].unobserved += 1
                    return
            self.tracks[ti].misses += 1

        self._took = {}                              # track id -> the position of the detection it took this ping
        self._state_updated = set()
        tap = None
        if self.tap:
            tap = {"time_s": float(time), "gate": float(self.gate), "association": self.association,
                   "before": [{"id": t.id, "hits": t.hits, "misses": t.misses, "confirmed": t.confirmed} for t in self.tracks]}
            self._tap_pairs = []
        self._tap_rate = [] if (tap is not None and self.range_rate != "off") else None
        self._took_detection = None
        if self.association == "likelihood":
            unused = self._associate_by_likelihood(detections, whens, h, predicted, on_no_detection)
        elif self.association == "jpda":
            unused = self._associate_jpda(detections, whens, h, predicted, on_no_detection)
        else:
            unused = self._associate_in_order(detections, whens, h, predicted, on_no_detection)
        for ti, t in enumerate(self.tracks):
            if t.id not in self._took_index and t.id not in self._state_updated and t.time < time:  # took nothing this ping: where it is at the ping, never earlier
                t.state, t.cov, t.depth_var = predicted(ti, time)
                t.time = time
            t.history.append((t.time, float(t.state[0]), float(t.state[1])))
            t.pings.append(float(time))
            z = self._took.get(t.id)
            t.measured.append((float(z[0]), float(z[1])) if z is not None else (float("nan"), float("nan")))
        if tap is not None:
            tap["pairs"] = _tap_pairs_kept(self._tap_pairs, self.gate, self.range_rate == "update_and_gate")
            self._tap_pairs = None
            tap["took"] = [{"track": t.id, "detection": int(self._took_index[t.id])} for t in self.tracks if t.id in self._took_index]
            tap["missed"] = [t.id for t in self.tracks if t.misses > 0]
            tap["dropped"] = [dict(_tap_track(t), reason=f"missed {t.misses} pings in a row > max_misses {self.max_misses}")
                              for t in self.tracks if t.misses > self.max_misses]
            was = {b["id"]: b["confirmed"] for b in tap["before"]}
            tap["confirmed_now"] = [t.id for t in self.tracks if t.confirmed and not was.get(t.id, False)]
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        born = []
        for j in unused:
            d = detections[j]
            cov = np.zeros((4, 4))
            cov[:2, :2] = self._measurement_cov(d)
            cov[2, 2] = cov[3, 3] = self.initial_speed_sigma**2
            xy = d.xy()
            tr = Track(self._next_id, np.array([xy[0], xy[1], 0.0, 0.0]), cov, time=whens[j])
            self._take_rate(tr, d, j)              # D5: a new track takes its first detection's rate too (none when off)
            tr.history.append((whens[j], float(xy[0]), float(xy[1])))
            tr.pings.append(float(time))
            tr.measured.append((float(xy[0]), float(xy[1])))
            tr.snr.append(d.snr_db)
            tr.cells.append(int(d.cells))
            self._take_depth(tr, d)
            self._note_rd_coupling(tr, d)
            self.tracks.append(tr)
            born.append({"track": tr.id, "detection": int(j)})
            self._next_id += 1
        if tap is not None:
            tap["born"] = born
            tap["after"] = [_tap_track(t) for t in self.tracks]
            if self.range_rate != "off":
                tap["range_rate"] = self.range_rate
                tap["rate"] = self._tap_rate
            self._tap_rate = None
            self.last_tap = tap
        return [t for t in self.tracks if t.confirmed]

    @staticmethod
    def _not_before(t: Track, when: float) -> float:
        """The time a track compares with and takes a detection at: the detection's, or the track's own when the
        detection's is earlier (sonar-uc5, ours). Predicting back past a measurement the state already holds is an
        out-of-sequence update; a single target cannot give it on pings whose transmit times increase by more than the
        echo delays differ, so it comes from another arrival or from pings without timestamps, where taking it at the
        track's time moves the measurement by the target's speed times that difference only. libs/live tracker.cpp the
        same."""
        return t.time if when < t.time else when

    def _take(self, t: Track, d: Detection, h: np.ndarray, prior, when: float) -> None:
        """The Kalman update of one track, predicted to the detection's time (`prior`: state, covariance, depth
        variance there), with that detection; `when` no earlier than the track's time (`_not_before`)."""
        r_cov = self._pair_measurement_cov(t, d, prior[0], prior[1])
        t.state, t.cov, t.depth_var = prior
        t.time = self._not_before(t, when)
        s = h @ t.cov @ h.T + r_cov
        k = t.cov @ h.T @ np.linalg.inv(s)
        z = d.xy()
        t.state = t.state + k @ (z - h @ t.state)
        t.cov = (np.eye(4) - k @ h) @ t.cov
        self._took[t.id] = z
        self._take_rate(t, d, self._took_detection)
        t.hits += 1
        t.snr.append(d.snr_db)
        t.cells.append(int(d.cells))
        self._take_depth(t, d)
        self._note_rd_coupling(t, d)
        t.misses = 0
        t.confirmed = t.confirmed or t.hits >= self.confirm_hits

    def _take_rate(self, t: Track, d: Detection, j) -> None:
        """D5: the scalar extended Kalman update of a track with its detection's range rate, after the position update
        (sequential: the two measurements' noises are independent). y = z - h(x), S = H P H^T + sigma^2, K = P H^T / S,
        x += K y, P = (I - K H) P (the position update's form). Off, or a rate not usable (rate_usable): nothing."""
        if self.range_rate == "off" or not rate_usable(d):
            return
        m = rate_model(t.state, d)
        if m is None:
            return
        h, hh = m
        r = d.range_rate_sigma**2
        ph = t.cov @ hh
        s = float(hh @ ph) + r
        k = ph / s
        y = d.range_rate - h
        t.state = t.state + k * y
        t.cov = (np.eye(4) - np.outer(k, hh)) @ t.cov
        t.rate_updates += 1
        if self._tap_rate is not None:
            self._tap_rate.append({"track": t.id, "detection": -1 if j is None else int(j), "z": float(d.range_rate),
                                   "predicted": float(h), "innovation": float(y), "s": float(s),
                                   "sigma": float(d.range_rate_sigma)})

    def _rate_d2(self, x: np.ndarray, p: np.ndarray, d: Detection) -> float:
        """D5 gate: the squared normalised innovation of the detection's rate at the track's predicted state, y^2 / S
        (the marginal of the rate alone; its correlation with the position's innovation left out: ours). NaN: not used."""
        if not rate_usable(d):
            return float("nan")
        m = rate_model(x, d)
        if m is None:
            return float("nan")
        h, hh = m
        s = float(hh @ p @ hh) + d.range_rate_sigma**2
        return float((d.range_rate - h) ** 2 / s)

    def _rate_vetoes(self, rate_d2: float) -> bool:
        """update_and_gate: a rate gate sigmas or more from the prediction argues against the pair."""
        return self.range_rate == "update_and_gate" and np.isfinite(rate_d2) and rate_d2 >= self.gate**2

    def _associate_by_likelihood(self, detections: list[Detection], whens: list[float], h: np.ndarray, predicted,
                                 on_no_detection) -> list[int]:
        """Most probable gated pairs first, confirmed tracks before tentative ones, each track predicted to each
        detection's time. Returns the indices of the detections no track took, in their original order."""
        pairs = []
        for ti, t in enumerate(self.tracks):
            for j, d in enumerate(detections):
                x, p, _ = predicted(ti, whens[j])
                s = h @ p @ h.T + self._pair_measurement_cov(t, d, x, p)
                y = d.xy() - h @ x
                d2 = float(y @ np.linalg.solve(s, y))
                rd2 = self._rate_d2(x, p, d) if self.range_rate == "update_and_gate" else float("nan")
                if d2 < self.gate**2 and not self._rate_vetoes(rd2):
                    pairs.append((not t.confirmed, d2 + float(np.log(np.linalg.det(s))), ti, j))
                if self._tap_pairs is not None:          # the tap: reads only
                    self._tap_pairs.append((t.id, j, d2, d2 + float(np.log(np.linalg.det(s))), x, s, rd2))
        pairs.sort()
        self._took_index = {}
        taken: dict[int, int] = {}
        used: set[int] = set()
        for _, _, ti, j in pairs:
            if ti in taken or j in used:
                continue
            taken[ti] = j
            used.add(j)
        for ti, t in enumerate(self.tracks):
            if ti in taken:
                j = taken[ti]
                self._took_index[t.id] = j
                self._took_detection = j
                self._take(t, detections[j], h, predicted(ti, whens[j]), whens[j])
            else:
                on_no_detection(ti)
        return [j for j in range(len(detections)) if j not in used]

    def _associate_in_order(self, detections: list[Detection], whens: list[float], h: np.ndarray, predicted,
                            on_no_detection) -> list[int]:
        """The rule before D-141. Returns the indices of the detections no track took."""
        unused = list(range(len(detections)))
        self._took_index = {}
        # Confirmed tracks choose first, each taking its nearest gated detection.
        order = sorted(range(len(self.tracks)), key=lambda ti: not self.tracks[ti].confirmed)
        for ti in order:
            t = self.tracks[ti]
            best, best_d2 = None, self.gate**2
            for j in unused:
                d = detections[j]
                x, p, _ = predicted(ti, whens[j])
                s = h @ p @ h.T + self._pair_measurement_cov(t, d, x, p)
                y = d.xy() - h @ x
                d2 = float(y @ np.linalg.solve(s, y))
                rd2 = self._rate_d2(x, p, d) if self.range_rate == "update_and_gate" else float("nan")
                if self._tap_pairs is not None:          # the tap: reads only
                    self._tap_pairs.append((t.id, j, d2, float("nan"), x, s, rd2))
                if d2 < best_d2 and not self._rate_vetoes(rd2):
                    best, best_d2 = j, d2
            if best is None:
                on_no_detection(ti)
                continue
            self._took_index[t.id] = best
            self._took_detection = best
            unused.remove(best)
            self._take(t, detections[best], h, predicted(ti, whens[best]), whens[best])
        return unused

    def _associate_jpda(self, detections: list[Detection], whens: list[float], h: np.ndarray, predicted,
                        on_no_detection) -> list[int]:
        """Joint Probabilistic Data Association (sonar-tlc):
        Fortmann, T. E., Bar-Shalom, Y. & Scheffe, M. (1983), IEEE J. Ocean. Eng. OE-8(3), 173-184 (via secondary);
        Bar-Shalom, Y., Willett, P. K. & Tian, X. (2011), Tracking and Data Fusion: A Handbook of Algorithms,
        YBS Publishing (via secondary). libs/live tracker.cpp the same."""
        ratio_scale = self.jpda_pd / ((1.0 - self.jpda_pd) * self.jpda_clutter_density * (2.0 * np.pi))
        adj_t: list[list[tuple[int, float]]] = [[] for _ in range(len(self.tracks))]
        adj_d: list[list[int]] = [[] for _ in range(len(detections))]
        for ti, t in enumerate(self.tracks):
            for j, d in enumerate(detections):
                x, p, _ = predicted(ti, whens[j])
                s = h @ p @ h.T + self._pair_measurement_cov(t, d, x, p)
                y = d.xy() - h @ x
                det_s = float(np.linalg.det(s))
                d2 = float(y @ np.linalg.solve(s, y))
                cost = d2 + float(np.log(det_s)) if det_s > 0.0 else float("nan")
                rd2 = self._rate_d2(x, p, d) if self.range_rate == "update_and_gate" else float("nan")
                if self._tap_pairs is not None:          # the tap: reads only
                    self._tap_pairs.append((t.id, j, d2, cost, x, s, rd2))
                if d2 < self.gate**2 and not self._rate_vetoes(rd2) and det_s > 0.0:
                    ell = ratio_scale * float(np.exp(-0.5 * d2)) / float(np.sqrt(det_s))
                    adj_t[ti].append((j, ell))
                    adj_d[j].append(ti)

        vis_t = [False] * len(self.tracks)
        vis_d = [False] * len(detections)
        beta_t: list[list[tuple[int, float]]] = [[] for _ in range(len(self.tracks))]
        beta_t0 = [1.0] * len(self.tracks)
        det_claim = [0.0] * len(detections)
        for ti0 in range(len(self.tracks)):
            if vis_t[ti0] or not adj_t[ti0]:
                continue
            comp_tracks: list[int] = []
            comp_dets: list[int] = []
            q_t = [ti0]
            vis_t[ti0] = True
            qi = 0
            while qi < len(q_t):
                ti = q_t[qi]
                qi += 1
                comp_tracks.append(ti)
                for j, _ in adj_t[ti]:
                    if not vis_d[j]:
                        vis_d[j] = True
                        comp_dets.append(j)
                        for tj in adj_d[j]:
                            if not vis_t[tj]:
                                vis_t[tj] = True
                                q_t.append(tj)
            comp_tracks.sort()
            comp_dets.sort()
            K, D = len(comp_tracks), len(comp_dets)
            det_pos = {j: b for b, j in enumerate(comp_dets)}
            ell = np.zeros((K, D), dtype=float)
            for a, ti in enumerate(comp_tracks):
                for j, w in adj_t[ti]:
                    b = det_pos.get(j)
                    if b is not None:
                        ell[a, b] = w
            if K <= 8:
                # Exact sum over all feasible joint association events Theta via track-subset DP: O(D * K * 2^K).
                n_masks = 1 << K
                masks = np.arange(n_masks, dtype=np.int64)
                fwd = np.zeros((D + 1, n_masks), dtype=float)
                fwd[0, 0] = 1.0
                for b in range(D):
                    cur = fwd[b]
                    nxt = cur.copy()
                    for a in range(K):
                        w = float(ell[a, b])
                        if not (w > 0.0):
                            continue
                        bit = 1 << a
                        idx = masks[(masks & bit) == 0]
                        nxt[idx | bit] += cur[idx] * w
                    fwd[b + 1] = nxt
                bwd = np.ones((D + 1, n_masks), dtype=float)
                for b in range(D - 1, -1, -1):
                    nxt = bwd[b + 1]
                    cur = nxt.copy()
                    for a in range(K):
                        w = float(ell[a, b])
                        if not (w > 0.0):
                            continue
                        bit = 1 << a
                        idx = masks[(masks & bit) == 0]
                        cur[idx] += w * nxt[idx | bit]
                    bwd[b] = cur
                z_total = max(float(bwd[0, 0]), 1e-300)
                for a, ti in enumerate(comp_tracks):
                    bit = 1 << a
                    idx = masks[(masks & bit) == 0]
                    sum_b = 0.0
                    for b in range(D):
                        w = float(ell[a, b])
                        if not (w > 0.0):
                            continue
                        zab = float(np.dot(fwd[b, idx], bwd[b + 1, idx | bit]))
                        beta = float(np.clip((w * zab) / z_total, 0.0, 1.0))
                        beta_t[ti].append((comp_dets[b], beta))
                        det_claim[comp_dets[b]] += beta
                        sum_b += beta
                    beta_t0[ti] = max(0.0, 1.0 - sum_b)
            else:
                # Giant component (> 8 tracks): 20 deterministic Sinkhorn / SPA marginal iterations in O(K * D) (ours).
                nu = np.ones((K, D), dtype=float)
                mu = np.zeros((K, D), dtype=float)
                pos = ell > 0.0
                for _ in range(20):
                    for a in range(K):
                        sa = 1.0 + float(np.sum(ell[a, pos[a]] * nu[a, pos[a]]))
                        for b in range(D):
                            w = float(ell[a, b])
                            if w > 0.0:
                                mu[a, b] = w / max(sa - w * float(nu[a, b]), 1.0)
                    for b in range(D):
                        cb = 1.0 + float(np.sum(mu[pos[:, b], b]))
                        for a in range(K):
                            if ell[a, b] > 0.0:
                                nu[a, b] = 1.0 / max(cb - float(mu[a, b]), 1.0)
                for a, ti in enumerate(comp_tracks):
                    sa = 1.0 + float(np.sum(ell[a, pos[a]] * nu[a, pos[a]]))
                    sum_b = 0.0
                    for b in range(D):
                        w = float(ell[a, b])
                        if not (w > 0.0):
                            continue
                        beta = float(np.clip((w * float(nu[a, b])) / sa, 0.0, 1.0))
                        beta_t[ti].append((comp_dets[b], beta))
                        det_claim[comp_dets[b]] += beta
                        sum_b += beta
                    beta_t0[ti] = max(0.0, 1.0 - sum_b)

        self._took_index = {}
        for ti, t in enumerate(self.tracks):
            assoc_prob = 1.0 - beta_t0[ti]
            if beta_t[ti] and assoc_prob >= 0.25:
                j_best, beta_best = beta_t[ti][0]
                for j, b in beta_t[ti]:
                    if b > beta_best:
                        j_best, beta_best = j, b
                pr_x, pr_p, pr_dvar = predicted(ti, whens[j_best])
                r_rep = np.zeros((2, 2), dtype=float)
                for j, b in beta_t[ti]:
                    r_rep += (b / assoc_prob) * self._pair_measurement_cov(t, detections[j], pr_x, pr_p)
                s_rep = h @ pr_p @ h.T + r_rep
                k_gain = pr_p @ h.T @ np.linalg.inv(s_rep)
                p_c = (np.eye(4) - k_gain @ h) @ pr_p
                nu_bar = np.zeros(2, dtype=float)
                spread = np.zeros((2, 2), dtype=float)
                for j, b in beta_t[ti]:
                    nu_j = detections[j].xy() - h @ pr_x
                    nu_bar += b * nu_j
                    spread += b * np.outer(nu_j, nu_j)
                spread -= np.outer(nu_bar, nu_bar)
                t.state = pr_x + k_gain @ nu_bar
                p_upd = beta_t0[ti] * pr_p + assoc_prob * p_c + k_gain @ spread @ k_gain.T
                t.cov = 0.5 * (p_upd + p_upd.T)
                t.depth_var = pr_dvar
                t.time = self._not_before(t, whens[j_best])
                self._state_updated.add(t.id)
                if beta_t0[ti] <= 0.5:
                    d_best = detections[j_best]
                    z_best = d_best.xy()
                    self._took_index[t.id] = j_best
                    self._took[t.id] = z_best
                    self._take_rate(t, d_best, j_best)
                    t.hits += 1
                    t.snr.append(d_best.snr_db)
                    t.cells.append(int(d_best.cells))
                    self._take_depth(t, d_best)
                    self._note_rd_coupling(t, d_best)
                    t.misses = 0
                    t.confirmed = t.confirmed or t.hits >= self.confirm_hits
                else:
                    on_no_detection(ti)
            else:
                on_no_detection(ti)
        return [j for j in range(len(detections)) if det_claim[j] < 0.25]
