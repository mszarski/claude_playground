"""Sorting confirmed tracks: which move, which stand still, which are echoes of another.

Rule-based, from the track alone (no image features, no learning):

  mover       it was seen on most pings and its positions fit a straight line through time
              whose speed is well above the scatter of the fit;
  static      it was seen on most pings and its fitted speed is small;
  multipath   it is within the range, bearing and velocity gates of a group grown from an established
              track (mover, static, line): within the gates of any member, transitively, nearer or
              farther in range. Another arrival of the same object by another path (long-range sonar
              in a channel). Of such a group the object is the established track nearest in range,
              the others its multipath;
  line        it appears to move, but along a row of other tracks: a detection sliding
              along a pipeline, a cable or a wake as the aspect changes. Motion along a
              linear feature cannot be told from the feature standing still;
  uncertain   anything else: too few points, or positions that jump about.

What this cannot do: tell a moored buoy from a rock or from a wave face that holds still,
or a boat at anchor from a boulder. Those need more than a track (extent, depth, aspect).

Opt-in, off by default (`detections`): two rules that use what the detections themselves carry on every ping,
not only where the track went. Both rules and their thresholds are ours, with no published source; the thresholds
have no default, since they depend on the map's cells and on the site (docs/CONFIGURATION.md):

  extent      a mover (after the row test) whose detections are small, the median number of flagged map cells
              over the detections it took below `min_mover_cells`, is uncertain: a wave glint or a clutter peak
              that the tracker joined into a straight line is a few cells; a hull at these ranges spans many.
              A track without recorded cells is left as it is;
  row         in the corridor test (`linear`), another track counts as part of the row only if its mean SNR is no
              more than `row_snr_db` below this track's: the echoes of one pipeline or cable are of one strength,
              and a boat running along a row of seabed clutter is much stronger than the clutter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detect import Track


@dataclass
class TrackClass:
    id: int
    kind: str                 # "mover", "static", "line", "multipath", "uncertain"
    position: tuple           # (x, y) in the tracker's frame: at `time` given to classify_tracks, else at the track's
                              # last history point (the last ping, or its last detection's time: D-156)
    velocity: tuple           # fitted (vx, vy), m/s
    speed: float              # m/s
    speed_sigma: float        # one-sigma uncertainty of the fitted speed, m/s
    fit_rms: float            # RMS distance of the positions from the fitted line, m
    seen: float               # fraction of pings since birth with a detection
    mean_snr_db: float
    parent: int | None = None  # for multipath: the id of the track it echoes
    extent_cells: float = float("nan")   # median flagged map cells of the detections it took (NaN: none recorded)


def _given(at) -> bool:
    """A time was given: not None and finite (NaN, as the C++ ClassifyOptions::time, means none)."""
    return at is not None and bool(np.isfinite(at))


OUTLIER_ALPHA = 0.0    # the outlier test off by default (owner, review of sonar-ljh); 0.01 is the probability measured on (D-159)
MAX_STEP_FRACTION = 0.65   # Q64 (sonar-ya9s, owner approved): stationary cluster-hop guard on line-fitted movers; 0.0 (or None): off


def t_two_sided(t: float, nu: int) -> float:
    """P(|T| > t) for Student's t with an integer nu >= 1 degrees of freedom, by the finite sums of Abramowitz and
    Stegun 26.7.3 (nu odd) and 26.7.4 (nu even), theta = atan(t / sqrt(nu)): A(t|nu) = P(|T| <= t) =
    (2/pi)(theta + sin theta (cos theta + 2/3 cos^3 theta + ... + (2.4...(nu-3))/(1.3...(nu-2)) cos^(nu-2) theta)) for odd
    nu (the sum absent for nu = 1), sin theta (1 + 1/2 cos^2 theta + ... + (1.3...(nu-3))/(2.4...(nu-2)) cos^(nu-2) theta)
    for even nu. Written out so that libs/live classify.cpp computes the same sums (held to scipy in test_classify)."""
    if not np.isfinite(t):
        return 0.0
    th = float(np.arctan(abs(t) / np.sqrt(nu)))
    c, sn = float(np.cos(th)), float(np.sin(th))
    c2 = c * c
    if nu % 2:
        total, term = 0.0, c
        for j in range(1, (nu - 1) // 2 + 1):        # powers 1, 3, ..., nu - 2
            total += term
            term *= c2 * (2.0 * j) / (2.0 * j + 1.0)
        a = (2.0 / np.pi) * (th + sn * total)
    else:
        total, term = 0.0, 1.0
        for j in range(nu // 2):                     # powers 0, 2, ..., nu - 2
            total += term
            term *= c2 * (2.0 * j + 1.0) / (2.0 * j + 2.0)
        a = sn * total
    return max(0.0, 1.0 - a)


def _outlier(t: np.ndarray, xy: np.ndarray, alpha: float, origin=(0.0, 0.0)) -> int | None:
    """The one point of a line fit through (t, xy) that is an outlier, or None (sonar-ljh, per-axis form after review;
    the test is ours, built from the standard deleted-residual results of least squares).

    A measured position's error is not one variance in both coordinates: in range it is the range error (about 1 m), across
    the line of sight range x bearing error (tens of metres at 12 km). So the residuals are taken in range and cross-range:
    rotated onto u, the unit vector from `origin` (the sonar, in the track's frame) to the points' mean, and its normal. One
    rotation for the track, so that each axis's residuals are those of that axis's own straight-line fit (rotating each
    residual by its own point's line of sight breaks that: at four to six points it dropped 4 to 96 % of clean tracks).
    Origin at the points' mean: the frame's own axes. Where the line of sight turns along the track, by up to angle d from
    u, the other axis's error leaks into an axis by sin d and makes its variance grow toward the track's ends; so an axis is
    tested only while the other's scatter times max sin d is at most half its own (its variance at most 1.25 times larger
    at the ends; scatter sqrt(SS / (n - 2))). Without that rule the test dropped 2.4 to 8 % of clean ten- and twenty-point
    tracks with cross-range error 50 times the range error; with it every case measured is within Monte Carlo error of
    alpha (test_classify).
    For axis a and point i the externally studentized residual t_ai = r_ai / sqrt(s2_ai (1 - h_i)), with r_ai the residual of
    the fit through all points, h_i = 1/n + (t_i - mean t)^2 / sum (t - mean t)^2 its leverage and
    s2_ai = (SS_a - r_ai^2 / (1 - h_i)) / (n - 3) the variance of the line through the other points, is Student's t with
    n - 3 degrees of freedom for independent Gaussian errors of each axis's own variance (point i is independent of the line
    through the others). The point of largest |t_ai| over both axes (ties: the earliest point, range before cross-range) is
    an outlier when its two-sided P(|T| > |t_ai|) is below alpha / m, m = n x the axes tested (Bonferroni). An axis whose
    residuals are at rounding level (RMS at most 1e-9 of the largest coordinate, or 1e-9 m: a line without scatter in it)
    is not tested. Needs four points; a point whose removal leaves no time between the others (1 - h_i <= 1e-12) is no
    candidate; alpha <= 0 (or NaN): off."""
    n = len(t)
    if not alpha > 0.0 or n < 4:
        return None
    tm = t.mean()
    tc = t - tm
    stt = float((tc**2).sum())
    v = (tc[:, None] * xy).sum(axis=0) / stt
    mean = xy.mean(axis=0)
    r = xy - (mean + tc[:, None] * v)
    # One rotation for the track: range along u, from the origin to the points' mean, cross-range along its normal.
    d = mean - np.asarray(origin, dtype=float)
    dist = float(np.hypot(d[0], d[1]))
    ux, uy = (float(d[0] / dist), float(d[1] / dist)) if dist > 0.0 and np.isfinite(dist) else (1.0, 0.0)
    axes = (r[:, 0] * ux + r[:, 1] * uy, r[:, 0] * uy - r[:, 1] * ux)      # range, cross-range
    # How far each point's own line of sight turns from u: the other axis's error leaks into an axis by its sine.
    p = xy - np.asarray(origin, dtype=float)
    pd = np.hypot(p[:, 0], p[:, 1])
    turn = 0.0
    if dist > 0.0 and np.isfinite(dist):
        for i in range(n):
            if pd[i] > 0.0:
                turn = max(turn, abs(float(p[i, 0] * uy - p[i, 1] * ux)) / float(pd[i]))
    tol = 1e-9 * max(1.0, float(np.abs(xy).max()))
    one_minus_h = 1.0 - (1.0 / n + tc**2 / stt)
    nu = n - 3
    best, best_t2 = None, -1.0
    ss = [float((ra**2).sum()) for ra in axes]
    # An axis is tested when its residuals are above rounding level and the other axis's error, leaking in by the turn of
    # the line of sight, is at most half its own scatter (variance at most 1.25 times larger at the track's ends).
    sd = [np.sqrt(q / (n - 2)) for q in ss]
    live = [np.sqrt(ss[k] / n) > tol and sd[1 - k] * turn <= 0.5 * sd[k] for k in (0, 1)]
    tested = sum(live)
    if tested == 0:
        return None
    for i in range(n):
        if not one_minus_h[i] > 1e-12:
            continue
        for k, ra in enumerate(axes):
            if not live[k]:
                continue
            d2 = float(ra[i]) ** 2 / one_minus_h[i]
            rest = (ss[k] - d2) / nu
            t2 = d2 / rest if rest > 0.0 else (np.inf if d2 > 0.0 else 0.0)
            if t2 > best_t2:
                best, best_t2 = i, t2
    if best is None:
        return None
    return best if t_two_sided(float(np.sqrt(best_t2)), nu) < alpha / (n * tested) else None


def _delays_only(t: np.ndarray, pings: np.ndarray | None) -> bool:
    """The fitted points' times differ by their echo delays as much as by their pings (sonar-054, ours): each point's time is
    its ping's transmit time plus its delay R/c (D-156), and the transmit times span no more than the delays do,
    ptp(pings) <= ptp(t - pings). A line through such points measures range against R/c, a radial speed of the order of
    the sound speed: pings that all carry one transmit time (a source without timestamps) gave tens of km/s. A real
    target never trips it: its delays span ptp(R)/c <= (|dR/dt| / c) ptp(pings), less than ptp(pings) at any radial
    speed below c. No ping times recorded (None, empty, or a row without one): not tested, as before."""
    if pings is None or not len(pings) or not np.all(np.isfinite(pings)):
        return False
    return bool(np.ptp(pings) <= np.ptp(t - pings))


def _fit(history, at, velocity, measured, outlier_alpha, origin=(0.0, 0.0), pings=None):
    """fit_velocity's line, the number of points it went through, and those points."""
    h = np.asarray(history, dtype=float)
    t, xy = h[:, 0], h[:, 1:3]
    last_t, last = t[-1], xy[-1]
    p = None
    if pings is not None and len(pings):
        p = np.asarray(pings, dtype=float).ravel()
        if len(p) != len(t):
            raise ValueError(f"fit_velocity: {len(p)} ping times for {len(t)} history rows")
    from_measured = False
    if measured is not None and len(measured):
        m = np.asarray(measured, dtype=float).reshape(-1, 2)
        if len(m) != len(t):
            raise ValueError(f"fit_velocity: {len(m)} measured rows for {len(t)} history rows")
        if not np.isnan(m).all():                # all NaN: none recorded, as an empty list (classify.cpp the same)
            ok = np.all(np.isfinite(m), axis=1)
            t, xy = t[ok], m[ok]
            p = None if p is None else p[ok]
            from_measured = True
    if len(t) < 3 or np.ptp(t) <= 0.0 or _delays_only(t, p):
        pos = last
        if _given(at) and velocity is not None and np.all(np.isfinite(velocity)):
            pos = pos + (float(at) - last_t) * np.asarray(velocity, dtype=float)
        return pos, np.zeros(2), 0.0, np.inf, len(t), None, None
    if from_measured:
        out = _outlier(t, xy, outlier_alpha, origin)
        if out is not None:
            keep = np.arange(len(t)) != out
            t, xy = t[keep], xy[keep]
    tc = t - t.mean()
    v = (tc[:, None] * xy).sum(axis=0) / (tc**2).sum()
    fit = xy.mean(axis=0) + tc[:, None] * v
    res = xy - fit
    # Two coordinates, two fitted parameters each.
    rms = float(np.sqrt((res**2).sum() / max(2 * len(t) - 4, 1)))
    # No time given: the last history row's (the track's last ping), also when the measured rows end earlier (a track
    # that missed its last pings), as the short-track rule above.
    pos = xy.mean(axis=0) + ((float(at) if _given(at) else last_t) - t.mean()) * v
    return pos, v, rms, float(rms / np.sqrt((tc**2).sum())), len(t), t, xy


def _is_cluster_hop(t: np.ndarray | None, xy: np.ndarray | None, max_step_fraction: float, static_speed: float,
                    speed: float) -> bool:
    """Q64 (sonar-ya9s, ours; libs/live classify.cpp is_cluster_hop): True when >= 4 points were fitted, one inter-point
    step accounts for >= `max_step_fraction` of the start-to-end displacement, and the combined drift rate across the
    sub-segments before and after that step lies below max(static_speed, 0.35 * speed)."""
    if t is None or xy is None or not (max_step_fraction > 0.0) or len(t) < 4:
        return False
    net = float(np.hypot(xy[-1, 0] - xy[0, 0], xy[-1, 1] - xy[0, 1]))
    if not (net > 0.0 and np.isfinite(net)):
        return False
    steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    k_max = int(np.argmax(steps))
    if not (float(steps[k_max]) >= max_step_fraction * net):
        return False
    span_l = float(np.hypot(xy[k_max, 0] - xy[0, 0], xy[k_max, 1] - xy[0, 1])) if k_max > 0 else 0.0
    dt_l = float(t[k_max] - t[0]) if k_max > 0 else 0.0
    span_r = float(np.hypot(xy[-1, 0] - xy[k_max + 1, 0], xy[-1, 1] - xy[k_max + 1, 1])) if k_max + 2 < len(t) else 0.0
    dt_r = float(t[-1] - t[k_max + 1]) if k_max + 2 < len(t) else 0.0
    dt_rest = dt_l + dt_r
    if not (dt_rest > 0.0):
        return False
    return (span_l + span_r) / dt_rest < max(static_speed, 0.35 * speed)


def fit_velocity(history, at: float | None = None, velocity=None, measured=None,
                 outlier_alpha: float = OUTLIER_ALPHA, origin=(0.0, 0.0), pings=None) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Least-squares straight line through (time, x, y) points.
    Returns the position on the line at `at` (s; None or NaN: at the time of the last row of `history`), velocity, RMS residual and the
    velocity's sigma. With fewer than three points, or no time between them (max - min), no fitted velocity and the
    last point, moved to `at` by `velocity` ((vx, vy), the track's Kalman state's) when both are given.

    `pings` (a track's `Track.pings`: the transmit time of each row of `history`; sonar-054): also no fitted velocity
    when the fitted points' transmit times span no more than their echo delays (row time less ping time) do
    (`_delays_only`): pings that all carry one transmit time. None or empty: not tested.

    `measured` (a track's `Track.measured`: (x, y) per row of `history`, NaN on a row of a miss): the line goes through
    the measured positions at their rows' times, the rows without one (not finite) left out (D-157: the filtered
    positions of a track born at zero speed lag behind a mover, +39 m along track at 12 km with the live chain's
    tracker; the measurements do not). With fewer than three measured rows (or no time between them) the short-track rule above, from the last row of
    `history` (the filtered position, where the state's `velocity` holds). None, empty or all NaN (none recorded): fit
    `history` itself.

    `outlier_alpha` (sonar-ljh): through measured positions, at most one point is left out of the line, the one the
    deleted-residual test (`_outlier`) finds an outlier at this false-alarm probability per track; 0, the default (opt-in,
    D-159), leaves every point in. A glinting echo (popoto_12km: the ship side-on at the last ping, 23 to 66 m ahead of its centre along
    track) otherwise pulls the line by its leverage at the end of the track. Filtered history is never tested: its
    points are not independent. `origin` ((x, y) in the track's frame): where the sonar is, which sets the range and
    cross-range axes the test takes the residuals in (`_outlier`); (0, 0), the frame's origin, by default."""
    return _fit(history, at, velocity, measured, outlier_alpha, (0.0, 0.0) if origin is None else origin, pings)[:4]


def fitted_points(track, outlier_alpha: float = OUTLIER_ALPHA, origin=(0.0, 0.0)) -> int:
    """How many points `fit_velocity` fits for a track: its measured rows (`Track.measured`, D-157), less a point the
    outlier test leaves out (`outlier_alpha`, about `origin`), or its history rows when it records none."""
    return int(_fit(track.history, None, None, getattr(track, "measured", None), outlier_alpha,
                    (0.0, 0.0) if origin is None else origin, getattr(track, "pings", None))[4])


def filter_speed(state, cov) -> tuple[float, float, float, tuple]:
    """D5: the Kalman filter's velocity as a speed test: (v^T P^-1 v, |v|, sqrt(u^T P u) with u = v / |v| (0 at v = 0:
    the larger axis' sigma), (vx, vy)), v = state[2:4], P = cov[2:4, 2:4]; the 2 x 2 inverse written out (libs/live
    classify.cpp the same). A P that is not positive definite gives chi2 0 (never a mover)."""
    c = np.asarray(cov, dtype=float).reshape(4, 4)
    vx, vy = float(state[2]), float(state[3])
    a, b, d = float(c[2, 2]), float(c[2, 3]), float(c[3, 3])
    det = a * d - b * b
    chi2 = (d * vx * vx - 2.0 * b * vx * vy + a * vy * vy) / det if det > 0.0 and a > 0.0 else 0.0
    sp = float(np.hypot(vx, vy))
    if sp > 0.0:
        ux, uy = vx / sp, vy / sp
        sig = float(np.sqrt(max(ux * ux * a + 2.0 * ux * uy * b + uy * uy * d, 0.0)))
    else:
        sig = float(np.sqrt(max(a, d, 0.0)))
    return float(chi2), sp, sig, (vx, vy)


WALL_KEYS = ("point", "normal", "gate_m", "bounds", "coefficient")


def check_walls(walls) -> list[dict]:
    """Normalise `walls` (None, a list of `{point, normal[, gate_m, bounds, coefficient]}` dicts, or 2-D segments
    `[x0, y0, x1, y1]`) to planar horizontal wall records matching `libs/live WallPlane`."""
    if walls is None:
        return []
    if isinstance(walls, (dict, str, bytes)):
        raise ValueError("classify walls: expected a sequence of wall dicts or [x0, y0, x1, y1] segments")
    out = []
    for idx, item in enumerate(walls):
        if isinstance(item, dict):
            unknown = set(item) - set(WALL_KEYS)
            if unknown:
                raise ValueError(f"classify walls[{idx}]: unknown key(s) {sorted(unknown)}; known: {list(WALL_KEYS)}")
            if "point" not in item or "normal" not in item:
                raise ValueError(f"classify walls[{idx}]: each wall dict needs 'point' and 'normal'")
            pt = np.asarray(item["point"], dtype=float).ravel()
            nm = np.asarray(item["normal"], dtype=float).ravel()
            if len(pt) not in (2, 3) or len(nm) not in (2, 3) or not np.all(np.isfinite(pt)) or not np.all(np.isfinite(nm)):
                raise ValueError(f"classify walls[{idx}]: 'point' and 'normal' must be 2 or 3 finite numbers")
            nh2 = float(nm[0] * nm[0] + nm[1] * nm[1])
            nh = float(np.hypot(nm[0], nm[1]))
            if not (nh > 0.0 and np.isfinite(nh)):
                raise ValueError(f"classify walls[{idx}]: zero horizontal normal")
            px, py = float(pt[0]), float(pt[1])
            if len(pt) == 3 and len(nm) == 3 and nm[2] != 0.0:
                px += float((pt[2] * nm[2] / nh2) * nm[0])
                py += float((pt[2] * nm[2] / nh2) * nm[1])
            nx, ny = float(nm[0] / nh), float(nm[1] / nh)
            gate_m = 0.0 if item.get("gate_m") is None else float(item["gate_m"])
            if not (np.isfinite(gate_m) and gate_m >= 0.0):
                raise ValueError(f"classify walls[{idx}].gate_m = {gate_m}: must be finite and >= 0")
            bounded, t_lo, t_hi = False, 0.0, 0.0
            if item.get("bounds") is not None:
                b = dict(item["bounds"])
                bad_ax = set(b) - {"x", "y", "z"}
                if bad_ax:
                    raise ValueError(f"classify walls[{idx}].bounds: unknown axis {sorted(bad_ax)}")
                lo, hi, has_2d = -np.inf, np.inf, False
                tx, ty = -ny, nx
                for axis, ab in b.items():
                    arr = np.asarray(ab, dtype=float).ravel()
                    if len(arr) != 2 or not np.all(np.isfinite(arr)) or arr[0] > arr[1]:
                        raise ValueError(f"classify walls[{idx}].bounds[{axis!r}] must be [lo, hi] with lo <= hi")
                    if axis == "x" and abs(tx) > 1e-9:
                        s0, s1 = (float(arr[0]) - px) / tx, (float(arr[1]) - px) / tx
                        lo, hi, has_2d = max(lo, min(s0, s1)), min(hi, max(s0, s1)), True
                    elif axis == "y" and abs(ty) > 1e-9:
                        s0, s1 = (float(arr[0]) - py) / ty, (float(arr[1]) - py) / ty
                        lo, hi, has_2d = max(lo, min(s0, s1)), min(hi, max(s0, s1)), True
                if has_2d:
                    bounded, t_lo, t_hi = True, float(lo), float(max(lo, hi))
            out.append({"px": px, "py": py, "nx": nx, "ny": ny, "gate_m": gate_m,
                        "bounded": bounded, "t_lo": t_lo, "t_hi": t_hi, "flip_to_origin": False})
        else:
            seg = np.asarray(item, dtype=float).ravel()
            if len(seg) != 4 or not np.all(np.isfinite(seg)):
                raise ValueError(f"classify walls[{idx}]: a wall segment must be 4 finite numbers [x0, y0, x1, y1]")
            dx, dy = float(seg[2] - seg[0]), float(seg[3] - seg[1])
            length = float(np.hypot(dx, dy))
            if not (length > 0.0 and np.isfinite(length)):
                raise ValueError(f"classify walls[{idx}]: zero-length wall segment")
            out.append({"px": float(seg[0]), "py": float(seg[1]), "nx": dy / length, "ny": -dx / length,
                        "gate_m": 0.0, "bounded": True, "t_lo": 0.0, "t_hi": length, "flip_to_origin": True})
    return out


def format_walls_text(walls) -> str:
    """Format checked walls identically to `libs/live format_walls_text` (`px:py:nx:ny:gate_m[:t_lo:t_hi][:auto]`)."""
    def _num(v: float) -> str:
        v = 0.0 if v == 0.0 else float(v)
        return f"{v:.10g}"
    parts = []
    for w in check_walls(walls):
        entry = f"{_num(w['px'])}:{_num(w['py'])}:{_num(w['nx'])}:{_num(w['ny'])}:{_num(w['gate_m'])}"
        if w["bounded"]:
            entry += f":{_num(w['t_lo'])}:{_num(w['t_hi'])}"
            if w["flip_to_origin"]:
                entry += ":auto"
        parts.append(entry)
    return ";".join(parts)


def classify_tracks(tracks: list[Track], *, min_speed: float = 0.5, static_speed: float = 0.5,
                    significance: float = 5.0, min_points: int = 4, min_seen: float = 0.7,
                    max_fit_rms: float | None = None, multipath: dict | None = None,
                    linear: dict | None = None, detections: dict | None = None, time: float | None = None,
                    outlier_alpha: float = OUTLIER_ALPHA, max_fit_rms_bearing: float = 0.0,
                    origin=None, evidence: list | None = None, range_rate: bool = False,
                    max_step_fraction: float | None = MAX_STEP_FRACTION,
                    multipath_static: bool = False, walls=None) -> list[TrackClass]:
    """Classify confirmed tracks.

    `min_speed` (m/s) and `significance` (fitted speed over its sigma, raised for short tracks
    by Student's t: 5 becomes 6.6 at eight points and 13 at four) make a mover;
    `static_speed` and `min_seen` make a static object; `max_fit_rms` (m) rejects tracks
    whose positions scatter more than the sensor's accuracy allows. `multipath` switches on
    echo grouping: {"max_excess_range": m, "bearing": rad, "velocity": m/s, "origin": (x, y)}.
    `multipath_static` (opt-in, sonar-izys) classifies causal short-delay weaker bed bounces behind established
    objects when full channel `multipath` is off. `walls` (opt-in, sonar-izys) classifies single-bounce planar-wall
    mirror and mixed-path ghosts of water-side established tracks.
    `max_step_fraction` (Q64, sonar-ya9s; default 0.65, 0 or None switches it off) demotes a line-fitted mover whose
    start-to-end displacement is dominated by a single jump between stationary clusters to `uncertain` (rule `hop`).
    """
    det = check_detection_rules(detections)
    checked_walls = check_walls(walls)
    step_frac = 0.0 if max_step_fraction is None else float(max_step_fraction)
    if not (np.isfinite(step_frac) and 0.0 <= step_frac <= 1.0):
        raise ValueError(f"classify max_step_fraction = {max_step_fraction}: from 0 (off) to 1")
    if not (0.0 <= outlier_alpha < 1.0):
        raise ValueError(f"classify outlier_alpha = {outlier_alpha}: from 0 (off) to below 1")
    if not (np.isfinite(max_fit_rms_bearing) and max_fit_rms_bearing >= 0.0):
        raise ValueError(f"classify max_fit_rms_bearing = {max_fit_rms_bearing}: a finite angle, zero (off) or more")
    out = []
    here = np.asarray(origin if origin is not None else (multipath or {}).get("origin", (0.0, 0.0)), dtype=float)
    from scipy import stats
    for tr in tracks:
        state = getattr(tr, "state", None)
        pos, v, rms, sigma, n_fit, f_t, f_xy = _fit(
            tr.history, time, None if state is None or len(state) < 4 else state[2:4],
            getattr(tr, "measured", None), outlier_alpha, here, getattr(tr, "pings", None))
        speed = float(np.hypot(*v))
        n = len(tr.history)
        unobs = int(getattr(tr, "unobserved", 0))
        n_obs = max(n - unobs, 0) if unobs > 0 else n
        # The fit's scatter is itself estimated from few points (2m - 4 degrees of freedom, m the points fitted: the
        # measured rows, D-157, less an outlier left out), so a short track needs a larger ratio for the same confidence:
        # Student's t against the normal. `min_points` and `seen` count the track's observable pings (D-269).
        dof = max(2 * n_fit - 4, 1)
        need = significance * float(stats.t.ppf(0.9995, dof) / stats.norm.ppf(0.9995))
        seen = tr.hits / max(n_obs, 1)
        snr = float(np.mean(tr.snr)) if getattr(tr, "snr", None) else float("nan")
        limit = max_fit_rms
        if max_fit_rms is not None and max_fit_rms_bearing > 0.0:
            limit = max(max_fit_rms, max_fit_rms_bearing * float(np.hypot(*(np.asarray(pos, dtype=float) - here))))
        rd_min, rd_max = getattr(tr, "rd_min", float("nan")), getattr(tr, "rd_max", float("nan"))
        if limit is not None and np.isfinite(rd_min) and np.isfinite(rd_max) and rd_max - rd_min > 1e-6:
            limit = float(np.hypot(limit, 0.5 * (rd_max - rd_min) * speed))
        steady = max_fit_rms is None or rms <= limit
        rate_mover, fchi2, fspeed, fsigma, fv = False, float("nan"), float("nan"), float("nan"), None
        if range_rate and getattr(tr, "rate_updates", 0) > 0:
            fchi2, fspeed, fsigma, fv = filter_speed(tr.state, tr.cov)
            rate_mover = fspeed >= min_speed and fchi2 >= significance**2 and seen >= min_seen
        fit_mover = speed >= min_speed and speed >= need * sigma and seen >= min_seen
        hop = steady and fit_mover and _is_cluster_hop(f_t, f_xy, step_frac, static_speed, speed)
        if n_obs < min_points or (not steady and not rate_mover):
            kind = "uncertain"
        elif steady and fit_mover and not hop:
            kind = "mover"                       # a real object is there on most pings; a glint that comes and goes is not
        elif rate_mover:
            kind = "mover"                       # D5: the filter's velocity, which the range rate informs (mover_range_rate)
            if not steady and state is not None and len(state) >= 2:
                pos = (float(state[0]), float(state[1]))
            v, speed, sigma = fv, fspeed, fsigma
        elif hop:
            kind = "uncertain"
        elif speed < static_speed and seen >= min_seen:
            kind = "static"
        elif speed < need * sigma and seen >= min_seen and speed < 3.0 * static_speed:
            kind = "static"                      # slow and not distinguishable from standing still
        else:
            kind = "uncertain"
        cells = getattr(tr, "cells", None)
        extent = float(np.median(cells)) if cells else float("nan")
        out.append(TrackClass(tr.id, kind, (float(pos[0]), float(pos[1])), (float(v[0]), float(v[1])), speed,
                              sigma, rms, float(seen), snr, extent_cells=extent))
        if evidence is not None:                 # the tap: reads only
            rule = ("few_points" if n_obs < min_points else "scatter" if (not steady and not rate_mover) else
                    ("mover" if (steady and fit_mover and not hop) or not rate_mover else "mover_range_rate") if kind == "mover" else
                    "hop" if hop else
                    {"uncertain": "uncertain_otherwise"}.get(kind) or
                    ("static_slow" if speed < static_speed and seen >= min_seen else "static_insignificant"))
            evidence.append({"id": tr.id, "rows": int(n), "fitted": int(n_fit), "speed": speed, "speed_sigma": float(sigma),
                             "need": float(need), "seen": float(seen), "fit_rms": float(rms),
                             "limit": None if limit is None else float(limit), "steady": bool(steady),
                             "extent_cells": None if not np.isfinite(extent) else extent, "rule": rule, "kind": kind,
                             "later": []})
            if range_rate:                       # D5: only with the rate on, so the tap is as before with it off
                evidence[-1].update(rate_updates=int(getattr(tr, "rate_updates", 0)),
                                    filter_speed=float(fspeed) if np.isfinite(fspeed) else None,
                                    filter_chi2=float(fchi2) if np.isfinite(fchi2) else None)
    if linear:
        xy = np.array([c.position for c in out]).reshape(-1, 2)
        for i, c in enumerate(out):
            if c.kind != "mover":
                continue
            # Other tracks in a narrow corridor ahead of and behind this one, along its own velocity.
            u = np.asarray(c.velocity) / c.speed
            d = xy - xy[i]
            along = d @ u
            across = np.abs(d[:, 0] * u[1] - d[:, 1] * u[0])
            in_row = (np.abs(along) <= linear["length"]) & (across <= linear["width"])
            if det["row_snr_db"] is not None:
                # Only echoes of about this one's strength make a row with it; NaN SNR never does.
                snr = np.array([o.mean_snr_db for o in out])
                in_row &= snr >= c.mean_snr_db - det["row_snr_db"]
            # Both ahead and astern: a boat trailing a wake has tracks astern only and stays a mover.
            if int((in_row & (along > 1e-6)).sum()) >= 1 and int((in_row & (along < -1e-6)).sum()) >= 1:
                c.kind = "line"
                if evidence is not None:
                    evidence[i]["later"].append("line")
    if det["min_mover_cells"] is not None:
        # After the corridor test, so that a row of small echoes along a pipeline stays a line; before echo grouping,
        # so that a track too small for an object under way does not explain others as its echoes.
        for i, c in enumerate(out):
            if c.kind == "mover" and c.extent_cells < det["min_mover_cells"]:
                c.kind = "uncertain"             # a glint or clutter joined into a line; NaN (no cells) leaves it
                if evidence is not None:
                    evidence[i]["later"].append("small_extent")
    if multipath or multipath_static or checked_walls:
        before = [(c.kind, c.parent) for c in out]
        if multipath:
            group_echoes(out, multipath)
        if multipath_static:
            mp_cfg = multipath or {}
            max_ex = float(mp_cfg["max_excess_range"]) if "max_excess_range" in mp_cfg else 6.0
            group_bed_echoes(out, origin=here, max_excess_range=max_ex,
                             bearing=float(mp_cfg.get("bearing", 0.05235987755982988)),
                             velocity=float(mp_cfg.get("velocity", 2.5)))
        if checked_walls:
            mp_cfg = multipath or {}
            group_wall_ghosts(out, checked_walls, origin=here, max_fit_rms=max_fit_rms,
                              max_fit_rms_bearing=max_fit_rms_bearing, static_speed=static_speed,
                              velocity=float(mp_cfg.get("velocity", 2.5)))
        if evidence is not None:
            evidence_after_grouping(evidence, before, out)
    return out


# The classifier's opt-in tap (classify_tracks `evidence`; libs/live ClassEvidence, the same members), per track:
#   id; rows (history rows) and fitted (points in the line); speed, speed_sigma (m/s); need (the significance the speed
#   must reach in sigmas, Student's t at the fit's degrees of freedom); seen (hits / rows); fit_rms and limit (m; limit
#   null: none); steady (fit_rms within the limit); extent_cells (median flagged cells; null: none); rule, the first rule
#   that gave the kind: few_points (rows < min_points), scatter (fit_rms > limit), mover (speed >= min_speed and >= need x
#   speed_sigma, seen >= min_seen), hop (cluster-hop guard), static_slow (speed < static_speed, seen >= min_seen),
#   static_insignificant (speed < need x speed_sigma, seen >= min_seen, speed < 3 static_speed), uncertain_otherwise; kind
#   (that rule's kind); later: what changed it afterwards, in order: line (the corridor test), small_extent (the
#   detections' extent rule), bounce (the live chain's elevation step), multipath:<parent id or none> (echo grouping).
CLASS_EVIDENCE = ("id", "rows", "fitted", "speed", "speed_sigma", "need", "seen", "fit_rms", "limit", "steady",
                  "extent_cells", "rule", "kind", "later")


def evidence_after_grouping(evidence: list, before: list, classes: list, bounces=()) -> list:
    """The evidence's `later` after echo grouping (or the bounces alone): `before` is [(kind, parent)] of `classes` before
    it. A class made multipath gets "bounce" when its id is in `bounces`, then "multipath:<parent>" when grouping gave it
    a parent (or none)."""
    bounces = set(bounces)
    for e, (k0, p0), c in zip(evidence, before, classes):
        if c.id in bounces:
            e["later"].append("bounce")
        if c.kind == "multipath" and (k0 != "multipath" or p0 != c.parent) and not (c.id in bounces and c.parent is None):
            e["later"].append(f"multipath:{'none' if c.parent is None else c.parent}")
    return evidence


def shift_for_target_doppler(classes: list[TrackClass], factor: float, origin=(0.0, 0.0)) -> list[TrackClass]:
    """The target's part of the LFM range-Doppler correction (sonar-fyj; the live chain's `range_doppler: full`), in
    place: each class's position is moved along the line of sight from `origin` (the sonar, in the tracker's frame) by
    `factor` (detect.lfm_range_doppler_factor) times the closing speed its fitted velocity gives, -v . u. The ownship's
    part is taken out of each detection before tracking; the target's speed is known only from its track, so its part
    is taken out of the reported position. The velocity, and the track's filter, are not changed. A position at the
    origin or a velocity that is not finite is left as it is. libs/live shift_for_target_doppler is the same."""
    o = np.asarray(origin, dtype=float)
    for c in classes:
        d = np.asarray(c.position, dtype=float) - o
        r = float(np.hypot(d[0], d[1]))
        v = np.asarray(c.velocity, dtype=float)
        if not (r > 0.0 and np.all(np.isfinite(v))):
            continue
        u = d / r
        shift = factor * -float(v @ u)
        c.position = (float(c.position[0] + shift * u[0]), float(c.position[1] + shift * u[1]))
    return classes


def group_echoes(classes: list[TrackClass], multipath: dict, bounces=()) -> list[TrackClass]:
    """Echo grouping (D-155, D-172), in place: classify_tracks' last step with `multipath` given ({"max_excess_range": m,
    "bearing": rad, "velocity": m/s, "origin": (x, y)}). Returns `classes`.

    `bounces`: ids of tracks the caller knows to be bounces (the live chain's elevation step: a straight-line depth
    outside the water; sonar-bal). Each is made multipath BEFORE grouping, so it is never an anchor nor a group's object;
    it may join a group as a member like any other track, and is then that group's object's multipath, else multipath of
    nothing (parent None). Before, the chain made them multipath after grouping: a bounce that was a group's object left
    its group's members with a parent that was itself multipath, and the object with no mover. With no bounce this is
    exactly the grouping as before. libs/live classify.cpp group_echoes the same."""
    out = classes
    bounces = set(bounces)
    for c in out:
        if c.id in bounces:
            c.kind, c.parent = "multipath", None
    origin = np.asarray(multipath.get("origin", (0.0, 0.0)), dtype=float)
    polar = {}
    for c in out:
        d = np.asarray(c.position) - origin
        polar[c.id] = (float(np.hypot(*d)), float(np.arctan2(d[0], d[1])))
    established = ("mover", "static", "line")

    def linked(a, b):
        """Within the range, bearing and velocity gates of each other (False when anything is NaN)."""
        return bool(abs(polar[a.id][0] - polar[b.id][0]) <= multipath["max_excess_range"]
                    and abs(np.angle(np.exp(1j * (polar[a.id][1] - polar[b.id][1])))) <= multipath["bearing"]
                    and np.hypot(a.velocity[0] - b.velocity[0], a.velocity[1] - b.velocity[1]) <= multipath["velocity"])

    # Anchors strongest first (NaN SNR last); an anchor is itself an established track not yet in a group.
    order = sorted(out, key=lambda c: -(c.mean_snr_db if np.isfinite(c.mean_snr_db) else -np.inf))
    taken = set()
    for anchor in order:
        if anchor.kind not in established or not linked(anchor, anchor):
            continue                         # NaN range, bearing or velocity: nothing to group by; left as it is
        while anchor.id not in taken:        # again when the anchor itself lay beyond its group's object
            group, grew = [anchor], True
            while grew:
                grew = False
                for c in out:
                    if c.id not in taken and all(c is not g for g in group) and any(linked(c, g) for g in group):
                        group.append(c)
                        grew = True
            # The anchor is established, so an established member exists. Ties in range: the lowest id.
            obj = min((c for c in group if c.kind in established), key=lambda c: (polar[c.id][0], c.id))
            for c in group:
                if abs(polar[c.id][0] - polar[obj.id][0]) > multipath["max_excess_range"]:
                    continue                 # beyond one gate of the object: not its echo (sonar-a5x)
                taken.add(c.id)
                if c is not obj:
                    c.kind, c.parent = "multipath", obj.id
    return out


def group_bed_echoes(classes: list[TrackClass], *, origin=(0.0, 0.0), max_excess_range: float = 6.0,
                     bearing: float = 0.05235987755982988, velocity: float = 2.5, bounces=()) -> list[TrackClass]:
    """Short-delay causal bed-bounce grouping (sonar-izys; libs/live group_bed_echoes), in place."""
    out = classes
    bounces = set(bounces)
    for c in out:
        if c.id in bounces and c.kind != "multipath":
            c.kind, c.parent = "multipath", None
    orig = np.asarray(origin, dtype=float)
    ranges = [float(np.hypot(c.position[0] - orig[0], c.position[1] - orig[1])) for c in out]
    bearings = [float(np.arctan2(c.position[0] - orig[0], c.position[1] - orig[1])) for c in out]
    established = ("mover", "static", "line")
    order = sorted(range(len(out)), key=lambda i: (ranges[i] if np.isfinite(ranges[i]) else np.inf, out[i].id))
    best_dr = [np.inf] * len(out)
    for obj_i in order:
        obj = out[obj_i]
        if obj.kind not in established or not (np.isfinite(ranges[obj_i]) and np.isfinite(bearings[obj_i])
                                               and np.all(np.isfinite(obj.velocity))):
            continue
        for c_i, c in enumerate(out):
            if c_i == obj_i:
                continue
            dr = ranges[c_i] - ranges[obj_i]
            if not (0.0 < dr <= max_excess_range and dr < best_dr[c_i]):
                continue
            db = abs(float(np.arctan2(np.sin(bearings[c_i] - bearings[obj_i]), np.cos(bearings[c_i] - bearings[obj_i]))))
            dv = float(np.hypot(c.velocity[0] - obj.velocity[0], c.velocity[1] - obj.velocity[1]))
            if not (db <= bearing and dv <= velocity):
                continue
            if np.isfinite(c.mean_snr_db) and np.isfinite(obj.mean_snr_db) and not (c.mean_snr_db <= obj.mean_snr_db - 3.0):
                continue
            best_dr[c_i] = dr
            old_id = c.id
            c.kind, c.parent = "multipath", obj.id
            for ch in out:
                if ch.kind == "multipath" and ch.parent == old_id:
                    ch.parent = obj.id
    return out


def group_wall_ghosts(classes: list[TrackClass], walls, *, origin=(0.0, 0.0), max_fit_rms: float | None = None,
                      max_fit_rms_bearing: float = 0.0, static_speed: float = 0.5, velocity: float = 2.5,
                      bounces=()) -> list[TrackClass]:
    """Single-bounce planar-wall mirror and mixed-path ghost classification (sonar-izys; libs/live group_wall_ghosts)."""
    out = classes
    bounces = set(bounces)
    for c in out:
        if c.id in bounces and c.kind != "multipath":
            c.kind, c.parent = "multipath", None
    checked = walls if (isinstance(walls, list) and all(isinstance(w, dict) and "px" in w for w in walls)) else check_walls(walls)
    if not checked or not out:
        return out
    orig = np.asarray(origin, dtype=float)
    ox, oy = float(orig[0]), float(orig[1])
    ranges = [float(np.hypot(c.position[0] - ox, c.position[1] - oy)) for c in out]
    established = ("mover", "static", "line")
    order = sorted(range(len(out)), key=lambda i: (ranges[i] if np.isfinite(ranges[i]) else np.inf, out[i].id))
    vel_gate = max(velocity, 2.0 * static_speed)
    fit_lim = -1.0 if max_fit_rms is None else float(max_fit_rms)
    best_dist = [np.inf] * len(out)
    for obj_i in order:
        obj = out[obj_i]
        r_obj = ranges[obj_i]
        if obj.kind not in established or not (r_obj > 0.0 and np.isfinite(r_obj)):
            continue
        px, py = float(obj.position[0]), float(obj.position[1])
        vx, vy = float(obj.velocity[0]), float(obj.velocity[1])
        uox, uoy = (px - ox) / r_obj, (py - oy) / r_obj
        for w in checked:
            nx, ny, t_lo, t_hi = w["nx"], w["ny"], w["t_lo"], w["t_hi"]
            if w["flip_to_origin"] and ((ox - w["px"]) * nx + (oy - w["py"]) * ny) < 0.0:
                nx, ny = -nx, -ny
                t_lo, t_hi = -t_hi, -t_lo
            d_own = (ox - w["px"]) * nx + (oy - w["py"]) * ny
            d_obj = (px - w["px"]) * nx + (py - w["py"]) * ny
            if not (d_obj > 1e-6 and d_own >= -1e-6):
                continue
            ix, iy = px - 2.0 * d_obj * nx, py - 2.0 * d_obj * ny
            r_img = float(np.hypot(ix - ox, iy - oy))
            if not (r_img > 0.0 and np.isfinite(r_img)):
                continue
            if w["bounded"]:
                denom = d_own + d_obj
                tau = float(np.clip(d_own / denom, 0.0, 1.0)) if denom > 0.0 else 0.5
                sx, sy = ox + tau * (ix - ox), oy + tau * (iy - oy)
                s_rel = (sx - w["px"]) * (-ny) + (sy - w["py"]) * nx
                b_slack = w["gate_m"] if w["gate_m"] > 0.0 else (1.5 * fit_lim if fit_lim > 0.0 else 2.5)
                if s_rel < t_lo - b_slack or s_rel > t_hi + b_slack:
                    continue
            uix, uiy = (ix - ox) / r_img, (iy - oy) / r_img
            r_mix = 0.5 * (r_obj + r_img)
            vn = vx * nx + vy * ny
            vix, viy = vx - 2.0 * vn * nx, vy - 2.0 * vn * ny
            vr_obj = vx * uox + vy * uoy
            vr_img = vix * uix + viy * uiy
            vr_mix = 0.5 * (vr_obj + vr_img)
            gx = (ix, ox + r_mix * uix, ox + r_mix * uox)
            gy = (iy, oy + r_mix * uiy, oy + r_mix * uoy)
            gvx = (vix, vr_mix * uix + (r_mix / r_img) * (vix - vr_img * uix),
                   vr_mix * uox + (r_mix / r_obj) * (vx - vr_obj * uox))
            gvy = (viy, vr_mix * uiy + (r_mix / r_img) * (viy - vr_img * uiy),
                   vr_mix * uoy + (r_mix / r_obj) * (vy - vr_obj * uoy))
            for c_i, c in enumerate(out):
                if c_i == obj_i or not (ranges[c_i] > r_obj + 1e-6):
                    continue
                default_gate = 1.5 * max(fit_lim, max_fit_rms_bearing * ranges[c_i]) if fit_lim > 0.0 else 2.5
                wall_gate = w["gate_m"] if w["gate_m"] > 0.0 else default_gate
                d_cand = abs((c.position[0] - w["px"]) * nx + (c.position[1] - w["py"]) * ny)
                if d_cand <= wall_gate and np.isfinite(c.mean_snr_db) and np.isfinite(obj.mean_snr_db) and c.mean_snr_db > obj.mean_snr_db + 6.0:
                    continue
                for k in range(3):
                    dist = float(np.hypot(c.position[0] - gx[k], c.position[1] - gy[k]))
                    if not (dist <= wall_gate and dist < best_dist[c_i]):
                        continue
                    if np.all(np.isfinite(c.velocity)) and np.isfinite(gvx[k]) and np.isfinite(gvy[k]):
                        if not (float(np.hypot(c.velocity[0] - gvx[k], c.velocity[1] - gvy[k])) <= vel_gate):
                            continue
                    best_dist[c_i] = dist
                    old_id = c.id
                    c.kind, c.parent = "multipath", obj.id
                    for ch in out:
                        if ch.kind == "multipath" and ch.parent == old_id:
                            ch.parent = obj.id
    return out


DETECTION_RULES = ("min_mover_cells", "row_snr_db")


def check_detection_rules(detections: dict | None) -> dict:
    """The `detections` option with every rule named (None: off); refuses unknown keys and negative values."""
    detections = dict(detections or {})
    unknown = set(detections) - set(DETECTION_RULES)
    if unknown:
        raise ValueError(f"classify detections: unknown key(s) {sorted(unknown)}; known: {list(DETECTION_RULES)}")
    out = {k: (None if detections.get(k) is None else float(detections[k])) for k in DETECTION_RULES}
    for k, v in out.items():
        if v is not None and not v >= 0.0:
            raise ValueError(f"classify detections.{k} = {v}: must be zero or more (None switches it off)")
    return out


def summary(classes: list[TrackClass]) -> dict:
    """Counts by kind."""
    kinds = ("mover", "static", "line", "multipath", "uncertain")
    return {k: sum(c.kind == k for c in classes) for k in kinds}
