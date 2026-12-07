"""Platform motion estimation for SAS (ASASIN Sec. II-D).

Sway and heave come from time delays between overlapping phase centres of consecutive
pings (displaced phase centre micronavigation), solved jointly over all pings by the
Ceres problem in libs/motion (Eq. 8). Surge comes from the DVL and attitude from the INS,
both read from the records. Delay estimation follows the paper's two-step scheme:

1. coarse delay from the quadratic-interpolated peak of the correlation magnitude;
2. fine delay from the phase of the complex correlation, ambiguous by whole carrier
   periods;
3. solve with coarse delays, unwrap the fine delays around that solution, solve again.

The delay estimator is NumPy by default (the reference); `delay_backend` selects its C++
port (`core.estimate_delays`, host or CUDA). The solver is C++ (Ceres) on the CPU.

Units and conventions: metres, seconds, world frame north-east-down (z positive down).
Delays are two-way, so a range extent of d metres is 2 d fs / c samples. `seafloor_z` is a
z in the world frame; 0.0 is the seabed only for a scene whose origin is on the seabed.

Window sizes can be given in samples (`window_samples`, `max_lag_samples`: the defaults,
tuned for one sample rate and bandwidth) or in metres of range (`window_m`, `max_lag_m`),
which are turned into samples from the record and so hold for another sonar
(docs/HARDCODED_AUDIT.md R-3). `max_lag` bounds the change of two-way range between pings
that can be measured: 12 samples is 9 mm at a prepared rate of 1 MHz and 0.9 m at 10 kHz.
A window whose correlation peaks at the edge of the lag span is dropped; the result's log
counts those, because many of them mean the span is too short, not the echoes incoherent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _gpusonar as core
from .recon.fls import prepare


@dataclass
class MotionOptions:
    n_windows: int = 8               # range windows per ping pair (k in Eq. 5)
    window_samples: int = 256        # correlation window, samples of the prepared record
    max_lag_samples: int = 12        # largest delay searched, samples either way
    window_m: float | None = None    # the window as metres of range; replaces window_samples
    max_lag_m: float | None = None   # the largest change of range between pings, m; replaces max_lag_samples
    min_coherence: float = 0.5       # measurements below this are dropped
    min_window_energy_db: float | None = -20.0  # drop a range window whose echo energy, over both pings'
                                     # overlapping channels, is more than this many dB below the ping pair's
                                     # median window (sonar-7r7; ours). Such a window holds no seabed at the
                                     # footprint measure_delays assumes (broadside, on the seafloor at the
                                     # window's slant range): what is left is range sidelobes and seabed off the
                                     # beam's main lobe, whose delays the model misreads, and without receiver
                                     # noise coherence does not catch it. -20: windows with seabed in the main
                                     # lobe spanned -9.4 to +18.3 dB of the median in minefield_sas and wreck_sas,
                                     # a window past their seabed's edge -34 to -52 dB. None: no energy test (the behaviour before sonar-7r7).
    nadir_blank_factor: float | None = 1.05  # drop pre-seabed / sea-surface mirror / steep vertical-nadir
                                     # range windows whose slant range is below this multiple of the platform's
                                     # altitude above the seabed (`ours`, sonar-ya2c / D-368). A window at
                                     # slant <= altitude holds no seabed return — only water-column echoes or the
                                     # specular sea-surface reflection above the vehicle, whose heave delay has
                                     # the opposite sign to a seabed return and skews both the median window energy
                                     # and the solved trajectory. 1.05 blanks inside ~72 deg grazing (0 windows
                                     # dropped on side-looking swath captures); None turns the blanking off.
    lambda_smooth: float = 1.0       # lambda1 in Eq. 8
    lambda_dvl: float = 1.0          # lambda2 in Eq. 8
    huber: bool = True               # Eq. 3; False = the squared loss of the Eq. 5 caption
    weight_by_coherence: bool = True
    residual_scale_periods: float = 1.0 / 16.0   # residual scale as a fraction of a carrier period
    smooth_scale: float = 2e-3       # m/s
    dvl_scale: float = 5e-3          # m
    fix_first_height: bool = False   # True: hold ping 0's height at minus its DVL altitude (D-15 as first
                                     # written; one sample's noise then offsets all heights and, through the
                                     # line of sight, the sway: sonar-jh8). False: an unknown tied to its DVL
                                     # altitude by Eq. 7 like every other ping. Ping 0's sway is held either way.
    seafloor_z: float | str = 0.0    # flat seafloor (the paper's default: origin on the seabed), or
                                     # "auto": from the records (DVL altitude, else water depth)
    bathymetry: object = None        # optional callable z(x, y) for a known seafloor: sets p_s,z (Eq. 5) and the
                                     # seabed under each ping that the DVL altitude is measured from (Eq. 7)
    delay_backend: str = "numpy"     # where delays are measured: "numpy" (correlate_window, the reference),
                                     # "host" (the C++ port, core.estimate_delays) or "cuda" (the same on the device)


@dataclass
class MotionResult:
    y: np.ndarray                    # sway position per ping, m
    z: np.ndarray                    # heave position per ping, m
    vy: np.ndarray
    vz: np.ndarray
    coarse: object                   # solver output of the first pass
    fine: object                     # solver output of the second pass
    n_measurements: int
    n_rejected: int
    unwrap_corrections: int          # fine delays moved by a whole period in pass two
    log: list = field(default_factory=list)
    windows: dict = field(default_factory=dict)   # what was used: window and lag in samples and metres,
                                                  # seafloor_z, and how many windows peaked at the lag edge


@dataclass
class _DelayMeasurementFallback:
    """Pure-Python DelayMeasurement record used by `measure_delays` when built without Ceres (`ours`)."""
    ping: int = 0
    tx_lever_1: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rx_lever_1: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tx_lever_2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rx_lever_2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    t_ref: float = 0.0
    footprint: tuple[float, float, float] = (0.0, 0.0, 0.0)
    delay: float = 0.0
    weight: float = 1.0


def _make_delay_measurement():
    cls = getattr(core, "DelayMeasurement", _DelayMeasurementFallback)
    return cls()


def _array_rows(record) -> list[list[int]]:
    """Channel index lists of each horizontal receive row (`ours`, via `elevation.find_rows`)."""
    from . import elevation
    c0 = float(record.environment.sound_speed or 1500.0)
    wf = record.transmit.waveform
    f_hi = max(float(wf.f_start), float(wf.f_stop), float(record.samples.center_frequency or 0.0), 1.0)
    tol = min(0.02, 0.25 * c0 / f_hi)
    rows = elevation.find_rows(record, tolerance=tol)
    return rows if rows else [list(range(int(record.samples.n_channels)))]


def phase_centre_shift(record_a, record_b) -> int:
    """Channel index shift s within a row such that channel k + s of the first ping and channel k
    of the second share a phase centre, from the along-track advance between the pings."""
    pa, pb = record_a.rx_positions(), record_b.rx_positions()
    row = _array_rows(record_a)[0]
    if len(row) < 2:
        return 0
    axis = pa[row[-1]] - pa[row[0]]
    pitch = np.linalg.norm(axis) / (len(row) - 1)
    axis = axis / np.linalg.norm(axis)
    advance = (pb.mean(axis=0) - pa.mean(axis=0)) @ axis
    # Phase centres sit at half the element spacing, so an advance moves them by 2 * advance / pitch.
    return int(round(2.0 * advance / pitch))


def correlate_window(s1: np.ndarray, s2: np.ndarray, centre: int, half: int, max_lag: int,
                     fs: float, fc: float):
    """Delay of s2 relative to s1 around sample `centre`.

    Returns (coarse delay, fine delay within half a period of zero, coherence). The fine
    delay is ambiguous by multiples of 1 / fc. It is the phase at the integer peak (ours);
    ASASIN Sec. II-D takes the phase at the interpolated point.
    """
    a = s1[centre - half:centre + half]
    lags = np.arange(-max_lag, max_lag + 1)
    corr = np.array([np.vdot(a, s2[centre - half + l:centre + half + l]) for l in lags])
    mag = np.abs(corr)
    i = int(np.argmax(mag))
    if i == 0 or i == len(lags) - 1:
        return None
    y0, y1, y2 = mag[i - 1], mag[i], mag[i + 1]
    frac = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    coarse = (lags[i] + frac) / fs
    # Baseband echoes carry exp(-j 2 pi fc tau), so the correlation phase is -2 pi fc delta.
    fine = -np.angle(corr[i]) / (2.0 * np.pi * fc)
    b = s2[centre - half + lags[i]:centre + half + lags[i]]
    coherence = mag[i] / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real + 1e-300)
    return coarse, fine, float(coherence)


def _ping_nav(records) -> list:
    t0 = records[0].transmit.time_ns
    out = []
    for r in records:
        pose = r.geometry.rx_pose
        nav = core.PingNav()
        nav.time = (r.transmit.time_ns - t0) * 1e-9
        nav.x, nav.y, nav.z = pose.position
        dvl = r.navigation.dvl
        nav.surge = dvl[0].velocity_body[0] if dvl else pose.velocity[0]
        nav.rpy = pose.rpy
        nav.dvl_altitude = dvl[0].altitude if dvl else float("nan")
        out.append(nav)
    return out


def window_sizes(record, options: MotionOptions) -> tuple[int, int]:
    """(window, max lag) in samples of this (prepared) record. Metres of range, when given,
    become samples through the two-way delay: n = 2 d fs / c."""
    per_m = 2.0 * record.samples.sample_rate / record.environment.sound_speed
    window, lag = int(options.window_samples), int(options.max_lag_samples)
    if options.window_m is not None:
        window = max(2 * int(np.ceil(0.5 * float(options.window_m) * per_m)), 16)
    if options.max_lag_m is not None:
        lag = max(int(np.ceil(float(options.max_lag_m) * per_m)), 2)
    if window < 4 or lag < 1:
        raise ValueError("motion: the correlation window needs at least 4 samples and the lag span at least 1")
    if window + 2 * lag >= record.samples.n_samples:
        raise ValueError(f"motion: a window of {window} samples with {lag} of lag does not fit the record's "
                         f"{record.samples.n_samples} samples")
    return window, lag


def resolve_seafloor_z(records, options: MotionOptions) -> float:
    """`options.seafloor_z` as a number: itself, or "auto" from the records."""
    if isinstance(options.seafloor_z, str):
        if options.seafloor_z != "auto":
            raise ValueError("motion: seafloor_z must be a z in metres or 'auto'")
        from .recon.sas import seafloor_z
        return seafloor_z(records)[0]
    return float(options.seafloor_z)


DELAY_BACKENDS = ("numpy", "host", "cuda", "metal", "auto")


def _delay_backend(options: MotionOptions):
    """None for the NumPy reference, else the core.Backend of the C++ port."""
    name = options.delay_backend
    if isinstance(name, core.Backend):
        if name == core.Backend.Cuda and not core.cuda_available():
            raise RuntimeError("motion: delay_backend 'cuda' needs a CUDA build and a usable device")
        if name == core.Backend.Metal and not core.metal_available():
            raise RuntimeError("motion: delay_backend 'metal' needs a Metal build and a usable device")
        return name
    if name not in DELAY_BACKENDS:
        raise ValueError(f"motion: delay_backend must be one of {DELAY_BACKENDS}, not {name!r}")
    if name == "numpy":
        return None
    if name == "cuda":
        if not core.cuda_available():
            raise RuntimeError("motion: delay_backend 'cuda' needs a CUDA build and a usable device")
        return core.Backend.Cuda
    if name == "metal":
        if not core.metal_available():
            raise RuntimeError("motion: delay_backend 'metal' needs a Metal build and a usable device")
        return core.Backend.Metal
    if name == "auto":
        return core.Backend.Cuda if core.cuda_available() else (
            core.Backend.Metal if core.metal_available() else core.Backend.Host)
    return core.Backend.Host


def window_energy_db(xa: np.ndarray, xb: np.ndarray, shift: int, centres, half: int,
                     valid_mask: np.ndarray | None = None,
                     pairs: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Echo energy of each range window, over the overlapping channels of both pings (channels
    shift.. of the first, ..n - shift of the second), in dB re the median over the windows."""
    if pairs is None:
        n = xa.shape[0]
        e = np.array([np.mean(np.abs(xa[shift:, c - half:c + half]) ** 2) +
                      np.mean(np.abs(xb[:n - shift, c - half:c + half]) ** 2) for c in centres])
    else:
        idx_a = [p[0] for p in pairs]
        idx_b = [p[1] for p in pairs]
        e = np.array([np.mean(np.abs(xa[idx_a, c - half:c + half]) ** 2) +
                      np.mean(np.abs(xb[idx_b, c - half:c + half]) ** 2) for c in centres])
    ref_pool = e[valid_mask] if (valid_mask is not None and np.any(valid_mask)) else e
    return 10.0 * np.log10((e + 1e-300) / (np.median(ref_pool) + 1e-300))


def measure_delays(records, options: MotionOptions, stats: dict | None = None):
    """Delay measurements between every consecutive ping pair. Returns a list of dicts with
    the solver's DelayMeasurement (coarse delay filled in), the fine delay and coherence.
    `stats`, when given, receives the window and lag used (samples and metres) and the
    number of windows dropped because the correlation peaked at the edge of the lag span,
    those dropped by the pre-seabed/nadir blank (`nadir_blank_factor`), and those dropped
    by the energy test (`min_window_energy_db`)."""
    out, rejected, at_edge, low_energy, in_nadir = [], 0, 0, 0, 0
    backend = _delay_backend(options)
    floor_z = resolve_seafloor_z(records, options)
    window, max_lag = window_sizes(records[0], options) if len(records) else (0, 0)
    rows = _array_rows(records[0]) if len(records) else []
    for i in range(len(records) - 1):
        ra, rb = records[i], records[i + 1]
        shift = phase_centre_shift(ra, rb)
        if shift <= 0:
            continue
        pairs = [(r[k + shift], r[k]) for r in rows if len(r) == len(rows[0]) and shift < len(r)
                 for k in range(len(r) - shift)]
        if not pairs:
            continue                                   # no overlapping phase centres
        xa, xb = ra.samples.array, rb.samples.array
        fs, fc, t0 = ra.samples.sample_rate, ra.samples.center_frequency, ra.samples.start_time
        c = ra.environment.sound_speed
        half = window // 2
        lo = half + max_lag
        hi = ra.samples.n_samples - half - max_lag
        centres = np.linspace(lo, hi, options.n_windows).astype(int)
        pose = ra.geometry.rx_pose
        rot = core.rotation_ned(*pose.rpy)
        look = rot @ np.asarray(ra.geometry.rx[0].boresight)
        look_h = np.array([look[0], look[1], 0.0])
        look_h /= np.linalg.norm(look_h)
        tx_lever = np.asarray(ra.geometry.tx.lever_arm)
        nadir = np.zeros(len(centres), dtype=bool)
        if options.nadir_blank_factor is not None:
            z_under = (float(options.bathymetry(pose.position[0], pose.position[1]))
                       if options.bathymetry is not None else floor_z)
            alt_ref = abs(z_under - float(pose.position[2]))
            if alt_ref > 0.0:
                slants = 0.5 * c * (t0 + centres / fs)
                nadir = slants < float(options.nadir_blank_factor) * alt_ref
        quiet = np.zeros(len(centres), dtype=bool)
        if options.min_window_energy_db is not None:
            pair_arg = None if len(rows) == 1 and len(rows[0]) == ra.samples.n_channels else pairs
            quiet = window_energy_db(xa, xb, shift, centres, half, valid_mask=~nadir,
                                     pairs=pair_arg) < float(options.min_window_energy_db)
        batch = None
        if backend is not None:
            # Every (channel pair, centre) of this ping pair in one call, pair-major.
            batch = core.estimate_delays(xa, xb, [p[0] for p in pairs], [p[1] for p in pairs],
                                         [int(c) for c in centres], half, max_lag, fs, fc, backend)
        for p_idx, (ca_idx, cb_idx) in enumerate(pairs):
            lever_a = np.asarray(ra.geometry.rx[ca_idx].lever_arm)
            lever_b = np.asarray(rb.geometry.rx[cb_idx].lever_arm)
            pc = np.asarray(pose.position) + rot @ (0.5 * (tx_lever + lever_a))
            for w, centre in enumerate(centres):
                if nadir[w]:
                    rejected += 1
                    in_nadir += 1
                    continue
                if quiet[w]:
                    rejected += 1
                    low_energy += 1
                    continue
                if batch is None:
                    est = correlate_window(xa[ca_idx], xb[cb_idx], int(centre), half,
                                           max_lag, fs, fc)
                else:
                    j = p_idx * len(centres) + w
                    est = ((float(batch["coarse"][j]), float(batch["fine"][j]), float(batch["coherence"][j]))
                           if batch["valid"][j] else None)
                if est is None:
                    rejected += 1
                    at_edge += 1
                    continue
                coarse, fine, coh = est
                if coh < options.min_coherence:
                    rejected += 1
                    continue
                t_ref = t0 + centre / fs
                slant = 0.5 * c * t_ref
                # Footprint: on the seafloor, at the ground range this slant range reaches.
                z_floor = floor_z
                ground = np.sqrt(max(slant**2 - (z_floor - pc[2]) ** 2, 0.0))
                ps = np.array([pc[0], pc[1], z_floor]) + ground * look_h
                if options.bathymetry is not None:
                    for _ in range(3):                 # settle the footprint on the known seafloor
                        z_floor = float(options.bathymetry(ps[0], ps[1]))
                        ground = np.sqrt(max(slant**2 - (z_floor - pc[2]) ** 2, 0.0))
                        ps = np.array([pc[0], pc[1], z_floor]) + ground * look_h
                m = _make_delay_measurement()
                m.ping = i
                m.tx_lever_1, m.rx_lever_1 = tuple(tx_lever), tuple(lever_a)
                m.tx_lever_2, m.rx_lever_2 = tuple(np.asarray(rb.geometry.tx.lever_arm)), tuple(lever_b)
                m.t_ref = float(t_ref)
                m.footprint = tuple(ps)
                m.delay = float(coarse)
                m.weight = coh if options.weight_by_coherence else 1.0
                out.append({"measurement": m, "coarse": coarse, "fine": fine, "coherence": coh, "fc": fc})
    if stats is not None and len(records):
        per_m = 2.0 * records[0].samples.sample_rate / records[0].environment.sound_speed
        stats.update(window_samples=window, max_lag_samples=max_lag, window_m=window / per_m,
                     max_lag_m=max_lag / per_m, seafloor_z=floor_z, rejected_at_lag_edge=at_edge,
                     rejected_low_energy=low_energy, rejected_nadir=in_nadir,
                     delay_backend=options.delay_backend)
    return out, rejected


def _refer_dvl(pings, altitude, floor_z: float, bathymetry, y) -> None:
    """Set each ping's dvl_altitude to its measured altitude minus the z of the seabed under
    it (at the ping's x and the given sway y), the frame the solver's Eq. 7 term assumes."""
    for nav, alt, yi in zip(pings, altitude, y):
        if not np.isfinite(alt):
            continue
        seabed = float(bathymetry(nav.x, yi)) if bathymetry is not None else floor_z
        nav.dvl_altitude = float(alt - seabed)


def estimate_motion(records, options: MotionOptions | None = None) -> MotionResult:
    """Estimate sway and heave for a straight-line collection (the two-pass scheme).

    Records must hold navigation's poses and a DVL sample each. They are prepared
    (baseband, pulse compressed) in place if they are not already.
    """
    if not core.HAVE_MOTION:
        raise RuntimeError("gpusonar was built without motion estimation (Ceres not found)")
    options = options or MotionOptions()
    records = list(records)
    prepare(records)
    pings = _ping_nav(records)
    floor_z = resolve_seafloor_z(records, options)
    # Eq. 7 in the solver reads -z = altitude, i.e. a seabed at z = 0 under every ping. A DVL
    # altitude is above the seabed under the vehicle, so it is handed over as altitude minus
    # that seabed's z: floor_z, or the known bathymetry under the ping (ours; with the
    # default flat seabed at z = 0 this is the altitude unchanged).
    altitude = [nav.dvl_altitude for nav in pings]
    _refer_dvl(pings, altitude, floor_z, options.bathymetry, [nav.y for nav in pings])
    # Origin on the seafloor below the first ping: its height starts at its DVL altitude (held
    # there only with fix_first_height; otherwise Eq. 7 weighs that sample like the others).
    if np.isfinite(pings[0].dvl_altitude):
        pings[0].z = -pings[0].dvl_altitude
    used: dict = {}
    found, rejected = measure_delays(records, options, used)
    if not found:
        hint = ""
        if used.get("rejected_at_lag_edge"):
            hint = (f" {used['rejected_at_lag_edge']} windows peaked at the edge of the lag span "
                    f"({used['max_lag_samples']} samples, {used['max_lag_m'] * 1e3:.1f} mm of range): raise max_lag_m")
        raise RuntimeError("no usable delay measurements: do consecutive pings share phase centres?" + hint)
    fc = found[0]["fc"]
    so = core.MotionSolveOptions()
    so.sound_speed = records[0].environment.sound_speed
    so.lambda_smooth, so.lambda_dvl = options.lambda_smooth, options.lambda_dvl
    so.huber = options.huber
    so.residual_scale = options.residual_scale_periods / fc
    so.smooth_scale, so.dvl_scale = options.smooth_scale, options.dvl_scale
    so.use_weights = options.weight_by_coherence
    so.fix_first_height = bool(options.fix_first_height)

    # Pass 1: coarse delays only.
    measurements = [f["measurement"] for f in found]
    coarse = core.solve_motion(pings, measurements, so)
    # Unwrap each fine delay to the period nearest the delay the coarse solution predicts.
    corrections = 0
    for f in found:
        m = f["measurement"]
        predicted = core.predict_delay(pings, m, coarse.y, coarse.z, so.sound_speed)
        n_pred = np.round((predicted - f["fine"]) * fc)
        n_coarse = np.round((f["coarse"] - f["fine"]) * fc)
        corrections += int(n_pred != n_coarse)
        m.delay = float(f["fine"] + n_pred / fc)
    # Pass 2: unwrapped fine delays, starting from the coarse trajectory.
    for nav, y, z in zip(pings, coarse.y, coarse.z):
        nav.y, nav.z = y, z
    if options.bathymetry is not None:
        # The seabed under each ping, now at the coarse pass's sway rather than the nominal track.
        # The footprints p_s are not recomputed: they stay where measure_delays put them, on
        # the bathymetry below the navigated (nominal) track.
        _refer_dvl(pings, altitude, floor_z, options.bathymetry, list(coarse.y[:len(pings)]))
    fine = core.solve_motion(pings, measurements, so)
    n = len(records)
    log = [f"pass 1 (coarse): {coarse.report}", f"pass 2 (fine): {fine.report}",
           f"windows: {used['window_samples']} samples ({used['window_m']:.3f} m), lag +/-{used['max_lag_samples']} "
           f"samples ({used['max_lag_m'] * 1e3:.1f} mm of range), seafloor z {used['seafloor_z']:.3f} m"]
    if used.get("rejected_nadir"):
        log.append(f"{used['rejected_nadir']} of {len(found) + rejected} windows lay inside "
                   f"{options.nadir_blank_factor:g}x altitude (pre-seabed / surface-mirror zone) and were dropped")
    if used.get("rejected_low_energy"):
        log.append(f"{used['rejected_low_energy']} of {len(found) + rejected} windows were more than "
                   f"{-options.min_window_energy_db:g} dB below their ping pair's median echo energy and were dropped")
    if used["rejected_at_lag_edge"]:
        log.append(f"{used['rejected_at_lag_edge']} of {len(found) + rejected} windows peaked at the edge of the lag "
                   "span and were dropped: if this is most of the rejections, the motion between pings exceeds "
                   "max_lag")
    return MotionResult(np.array(fine.y[:n]), np.array(fine.z[:n]), np.array(fine.vy), np.array(fine.vz),
                        coarse, fine, len(found), rejected, corrections, log, used)


def apply_motion(records, result: MotionResult) -> None:
    """Write the estimated sway and heave (positions and velocities) into the records' poses."""
    for r, y, z, vy, vz in zip(records, result.y, result.z, result.vy, result.vz):
        geo = r.geometry
        for name in ("rx_pose", "tx_pose"):
            pose = getattr(geo, name)
            p, v = pose.position, pose.velocity
            pose.position = (p[0], float(y), float(z))
            pose.velocity = (v[0], float(vy), float(vz))
            setattr(geo, name, pose)
        r.geometry = geo
