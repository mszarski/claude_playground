"""SPARC (the Acoustics Toolbox's time-marched FFP, GPL-3, run as a separate process) as a pulse oracle.

The owner, 2026-12-04: "yes add sparc as a test oracle". The runner and reader are tests/python/sparc_oracle.py (ours,
from `doc/sparc.htm` and the program's own input and output statements; nothing of the toolbox is copied). The
program is found through GPUSONAR_KRAKEN_DIR (`Scooter/sparc.exe` of a `tools/build_oracles.sh` build), as
`scooter.exe` is; without it the oracle tests skip (and fail under GPUSONAR_REQUIRE_ORACLES=1, oracle_gate.py).

Three groups:
1. The runner and reader without the program (the file formats, the comparison helpers): always run.
2. That we run SPARC correctly, on cases whose answer is known without it (free space, a pressure-release surface, an
   isovelocity waveguide over a fluid bottom): run whenever the program is there; seconds each.
3. The comparisons that are the reason for it (the `refracted` tier through a gradient duct, a thermocline and a
   sound channel past caustics; layered bottoms through the image-source tier): GPUSONAR_SLOW_ORACLES=1 only.
Every bound below is a measured value with a stated margin (docs/handoff/TESTS.md; the numbers in each docstring).
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import sparc_oracle as so

C_W = 1500.0


def _sparc_or_skip() -> str:
    exe = so.find_sparc()
    if exe is None:
        pytest.skip("SPARC not installed (set GPUSONAR_KRAKEN_DIR to a tools/build_oracles.sh build: Scooter/sparc.exe)")
    return exe


def _report(name: str, res) -> None:
    """With GPUSONAR_SPARC_REPORT=1 (and pytest -s) print a case's numbers as one JSON line (for the documents)."""
    if os.environ.get("GPUSONAR_SPARC_REPORT", "") not in ("", "0"):
        import json
        print("SPARC-CASE", name, json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


slow = pytest.mark.skipif(os.environ.get("GPUSONAR_SLOW_ORACLES", "") in ("", "0"),
                          reason="slow SPARC comparison (minutes): set GPUSONAR_SLOW_ORACLES=1 to run it")


# --- 1. the runner and reader, no program needed ---------------------------------------------------------------------

def test_env_file_follows_the_documented_layout():
    """`doc/sparc.htm`: KRAKEN's environment file (title, frequency, media, top option with the run type in column 5,
    each medium's mesh line and profile, bottom option, phase speeds, RMax), then source and receiver depths, the
    pulse line, its band, receiver ranges (km), output times and the time-integration line."""
    text = so.env_text([so.Medium.uniform(0.0, 50.0, 1500.0, n_mesh=500),
                        so.Medium.uniform(50.0, 80.0, 1700.0, rho=1.8, atten=0.1, n_mesh=200)],
                       top="V", bottom="R", freq=1000.0, c_low=1450.0, c_high=1.0e9, rmax_km=0.5, source_depth=10.0,
                       receiver_depths=[20.0], receiver_ranges_m=[100.0, 150.0], times=(0.0, 0.1, 2001), mode="R",
                       fmax=1900.0, tmult=0.9)
    lines = text.splitlines()
    assert lines[1:4] == ["1000.0", "2", "'CVW R'"]
    assert lines[3][5] == "R"                               # OPT(5:5): the run type
    assert lines[4] == "500 0.0 50.0" and lines[5].startswith("0.0 1500.0 0.0 1.0 0.0 0.0 /")
    assert lines[7] == "200 0.0 80.0" and lines[8] == "50.0 1700.0 0.0 1.8 0.1 0.0 /"
    assert lines[10:13] == ["'R' 0.0", "1450.0 1000000000.0", "0.5"]
    assert lines[13:17] == ["1", "10.0 /", "1", "20.0 /"]
    assert lines[17:19] == ["'FN+N'", "0.0 1900.0"]
    assert lines[19:21] == ["2", "0.1 0.15 /"]
    assert lines[21:23] == ["2001", "0.0 0.1 /"]
    assert lines[23] == "0.0 0.9 0.0 0.0 0.0"
    with pytest.raises(ValueError):
        so.env_text([so.Medium.uniform(0, 1, 1500.0, n_mesh=10)], top="A", freq=1.0, c_low=1.0, c_high=2.0, rmax_km=1.0,
                    source_depth=0.5, receiver_depths=[0.5], receiver_ranges_m=[1.0], times=[0.0, 1.0], fmax=1.0)


def test_rts_reader_and_sts_writer(tmp_path):
    """The `.rts` layout SPARC writes (KERNEL / WriteHeaderSparc: a quoted title, the count and the positions in m,
    then rows of time and values in G15.6, wrapped after 12 per line) is read back; the STSFIL rows are (t, s)."""
    path = tmp_path / "x.rts"
    vals = np.arange(13 * 3, dtype=float).reshape(3, 13) * 1e-3
    g = lambda xs: "".join(f"{v:15.6G}" for v in xs)                 # noqa: E731
    body = "".join(f"{0.01 * i:15.6G}" + g(row[:11]) + "\n" + g(row[11:]) + "\n" for i, row in enumerate(vals))
    path.write_text(" 'title'\n          13  " + " ".join(str(100.0 + k) for k in range(13)) + "\n" + body)
    pos, t, p = so.read_rts(str(path))
    assert np.allclose(pos, 100.0 + np.arange(13)) and np.allclose(t, [0.0, 0.01, 0.02])
    assert p.shape == (13, 3) and np.allclose(p, vals.T, rtol=1e-6, atol=1e-12)
    sts = so.sts_text([0.0, 1e-4], [0.0, 0.5], 12.5).splitlines()
    assert sts[1] == "1 12.5" and sts[2:] == ["0.0 0.0", "0.0001 0.5"]


def test_compare_recovers_a_known_delay_gain_and_phase():
    """The comparison helper, on the pulse itself: a copy delayed 33 us, -6.02 dB and advanced by phi (exp(+i omega t))
    gives back those numbers (delay to 1e-7 s, level to 0.01 dB: the envelope peak is read on the samples, phase to
    0.01 degree)."""
    pulse = so.GaussianPulse(1000.0)
    t = np.arange(0.0, 0.05, 1.0 / 20000.0)
    ref = so.ray_series(t, pulse, [0.01], [1.0])
    for phi in (0.0, 30.0, 90.0, -90.0, 179.0):
        test = so.ray_series(t, pulse, [0.01 + 3.3e-5], [0.5 * np.exp(1j * np.radians(phi))])
        out = so.compare(t, ref, test, fc=1000.0)
        assert out["delay"] == pytest.approx(3.3e-5, abs=1e-7)
        assert out["amp_db"] == pytest.approx(20 * math.log10(0.5), abs=0.01)   # peak envelope on 20 kHz samples
        assert out["phase_deg"] == pytest.approx(phi, abs=0.01)


def test_finder_uses_the_kraken_tree(tmp_path, monkeypatch):
    exe = tmp_path / "Scooter" / "sparc.exe"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("GPUSONAR_KRAKEN_DIR", str(tmp_path))
    assert so.find_sparc() == str(exe)
    monkeypatch.delenv("GPUSONAR_KRAKEN_DIR")
    assert so.find_sparc() is None


# --- 2. that we run SPARC correctly: answers known without it --------------------------------------------------------
# One pulse for these (ours): a Gaussian-windowed cosine, fc = 1 kHz, sigma = 1 ms (one cycle), band to fmax = 1.88 kHz
# (5.5 spectral standard deviations). Output sampled at 20 kHz. Mesh h (m) and time-step multiplier tmult are the
# case functions' arguments so that tools can halve them (the convergence check, docs/handoff/TESTS.md).

FC = 1000.0
ALPHA, BETA = 0.5, 1.0 / 12.0  # SPARC's mass lumping and implicitness (sparc.f90 CONTRIB); measured below
DT_OUT = 1.0 / 20000.0


def _times(t_end: float):
    return (0.0, t_end, int(round(t_end / DT_OUT)) + 1)


def case_free_space(h: float = 0.1, tmult: float = 0.9, mode: str = "R", alpha: float = ALPHA, beta: float = BETA):
    """Water 0-80 m between two vacuum boundaries (their images arrive >= 13 ms after the direct pulse, outside the
    window), source and receivers at 40 m, ranges 50, 100, 150 m. Against s(t - r/c) / (2 r) (PRESSURE_SCALE)."""
    pulse = so.GaussianPulse(FC)
    pt, ps = pulse.samples()
    ranges = np.array([50.0, 100.0, 150.0])
    zs = 40.0
    kw = dict(freq=FC, c_low=1450.0, c_high=1.0e9, rmax_km=0.5, source_depth=zs, fmax=pulse.fmax(), tmult=tmult,
              alpha=alpha, beta=beta, times=_times(0.11))
    out = []
    if mode == "R":
        run = so.run_sparc([so.Medium.uniform(0.0, 80.0, C_W, h=h)], pulse_t=pt, pulse_s=ps, receiver_depths=[zs],
                           receiver_ranges_m=ranges, mode="R", **kw)
        series = [(r, run.pressure[i]) for i, r in enumerate(ranges)]
    else:
        series, seconds = [], 0.0
        for r in ranges:
            run = so.run_sparc([so.Medium.uniform(0.0, 80.0, C_W, h=h)], pulse_t=pt, pulse_s=ps, receiver_depths=[zs],
                               receiver_ranges_m=[r], mode="D", **kw)
            series.append((r, run.pressure[0]))
    for r, p in series:
        ref = so.ray_series(run.t, pulse, [r / C_W], [0.5 / r])
        w = (r / C_W + pulse.t0 - 4 * pulse.sigma, r / C_W + pulse.t0 + 4 * pulse.sigma)
        m = so.compare(run.t, ref, p, w, fc=FC)
        m["range"] = r
        out.append(m)
    return out, run


def case_lloyd_mirror(h: float = 0.1, tmult: float = 0.9, alpha: float = ALPHA, beta: float = BETA):
    """A pressure-release surface (vacuum, z = 0) over deep water (a vacuum floor at 150 m, whose echo arrives >= 0.13 s
    after the window), source and receiver at 20 m, ranges 60 and 120 m. Against the direct pulse plus the surface
    image: delay sqrt(r^2 + 40^2) / c, coefficient -1 (the image method is exact here)."""
    pulse = so.GaussianPulse(FC)
    pt, ps = pulse.samples()
    ranges = np.array([60.0, 120.0])
    zs = 20.0
    run = so.run_sparc([so.Medium.uniform(0.0, 150.0, C_W, h=h)], pulse_t=pt, pulse_s=ps, freq=FC, c_low=1450.0,
                       c_high=1.0e9, rmax_km=0.5, source_depth=zs, fmax=pulse.fmax(), tmult=tmult, alpha=alpha,
                       beta=beta, times=_times(0.11),
                       receiver_depths=[zs], receiver_ranges_m=ranges, mode="R")
    out = []
    for i, r in enumerate(ranges):
        r_img = math.hypot(r, 2 * zs)
        w = (r / C_W, r_img / C_W + 2 * pulse.t0)
        both = so.ray_series(run.t, pulse, [r / C_W, r_img / C_W], [0.5 / r, -0.5 / r_img])
        whole = so.compare(run.t, both, run.pressure[i], w, fc=FC)
        # the image arrival alone: its own window, against the image term (sign included)
        wi = (r_img / C_W + pulse.t0 - 3 * pulse.sigma, r_img / C_W + pulse.t0 + 3 * pulse.sigma)
        direct_only = so.ray_series(run.t, pulse, [r / C_W], [0.5 / r])
        img = so.compare(run.t, so.ray_series(run.t, pulse, [r_img / C_W], [-0.5 / r_img]),
                         run.pressure[i] - direct_only, wi, fc=FC)
        out.append({"range": r, "whole": whole, "image": img})
    return out, run


def pekeris_bottom():
    """The fluid bottom of the waveguide cases (ours, illustrative sand-like): 1700 m/s, 1.8 g/cm^3, lossless."""
    return {"speed": 1700.0, "density": 1.8, "attenuation": 0.0}


def test_free_space_delay_spreading_and_shape():
    """Free space: SPARC's trace is the pulse, delayed r/c, at 1/(2r) times the mode's scale (PRESSURE_SCALE: mode 'R'
    sqrt(pi), mode 'D' 1; derived from sparc.f90 and measured here: mode 'D' at h = 0.04 equals mode 'R' to 1e-5 dB).
    Scheme: alpha = 0.5 (half lumped, half consistent mass) and beta = 1/12 (Fox-Goodwin), our choice: at h = 0.1 m
    (15 points a wavelength at fc, 8 at fmax) and tmult 0.9 the worst of 50/100/150 m was correlation 0.99952, delay
    -2.0e-5 s, level -0.005 dB, phase -5.7 deg (150 m; it grows with range: dispersion). Halving the step (h = 0.04,
    then tmult 0.45): phase -0.37 then +0.43 deg, delay -1.0e-6 then +1.2e-6 s: converged to single precision. The
    default explicit scheme (0, 0) at h = 0.04 was 45x worse (-67 deg at 150 m), the implicit (0, 0.25) at h = 0.1
    -103 deg (measured 2026-12-04; docs/handoff/TESTS.md). Bounds: correlation 0.999, delay 4e-5 s, level 0.05 dB."""
    _sparc_or_skip()
    res, run = case_free_space()
    _report("free_space", res)
    for m in res:
        assert m["corr"] > 0.999, m
        assert abs(m["delay"]) < 4.0e-5, m
        assert abs(m["amp_db"]) < 0.05, m


def layered_bottom():
    """A layered bottom (ours, illustrative): 1 m of soft mud-like fluid (1550 m/s, 1.5 g/cm^3) over pekeris_bottom's
    sand-like basement at 1800 m/s, 2.0 g/cm^3; lossless."""
    return {"speed": 1800.0, "density": 2.0, "attenuation": 0.0,
            "layers": [{"thickness_m": 1.0, "speed": 1550.0, "density": 1.5, "attenuation": 0.0}]}


def _bottom_media(bottom: dict, z0: float, h: float, thickness: float = 100.0):
    media, z = [], z0
    for lay in bottom.get("layers", []) or []:
        t = float(lay["thickness_m"])
        media.append(so.Medium.uniform(z, z + t, lay["speed"], rho=lay["density"], atten=lay.get("attenuation", 0.0),
                                       n_mesh=max(4, int(math.ceil(t / h)))))
        z += t
    media.append(so.Medium.uniform(z, z + thickness, bottom["speed"], rho=bottom["density"],
                                   atten=bottom.get("attenuation", 0.0), h=h))
    return media


def case_waveguide(h: float = 0.1, tmult: float = 0.9, ranges=(100.0, 200.0), t_win: float = 0.06,
                   alpha: float = ALPHA, beta: float = BETA, bottom: dict | None = None):
    """Isovelocity water 0-30 m (vacuum surface) over a fluid bottom (`bottom`, default pekeris_bottom; with `layers`
    those above it) whose basement is 100 m thick on a vacuum floor: the floor's echo comes >= 0.11 s after the direct
    pulse, so for `t_win` after it the basement acts as a half-space. Source 10 m, receiver 20 m. Against the
    image-source tier (`ImageSourceProvider`: the Rayleigh coefficient, or the layered one at fc, at each path's
    grazing angle; all orders that arrive in the window). The tier has no head wave: beyond the critical range SPARC's
    trace carries one, ahead of the direct arrival where the geometry allows; `head_db` is its peak envelope in its
    own window, dB re the direct arrival's (None where it does not come first)."""
    from gpusonar.sim.propagation import ImageSourceProvider
    pulse = so.GaussianPulse(FC)
    pt, ps = pulse.samples()
    zs, zr, depth = 10.0, 20.0, 30.0
    bot = dict(bottom or pekeris_bottom())
    ranges = np.asarray(ranges, dtype=float)
    t_end = float(np.max(ranges)) / C_W + t_win + 2 * pulse.t0 + 8 * pulse.sigma
    run = so.run_sparc([so.Medium.uniform(0.0, depth, C_W, h=h)] + _bottom_media(bot, depth, h),
                       pulse_t=pt, pulse_s=ps, freq=FC, c_low=1450.0, c_high=1.0e9,
                       rmax_km=max(0.5, 2.5 * float(np.max(ranges)) / 1000.0), source_depth=zs, fmax=pulse.fmax(),
                       tmult=tmult, alpha=alpha, beta=beta, times=_times(t_end), receiver_depths=[zr],
                       receiver_ranges_m=ranges, mode="R")
    prov = ImageSourceProvider(C_W, surface_z=0.0, bottom_z=depth, bottom=dict(bot), max_order=24,
                               frequency=FC if bot.get("layers") else None)
    es = prov.eigenrays([0.0, 0.0, zs], np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, zr)]))
    # The opt-in head wave of the tier (sonar-zbnm), for a fluid half-space without layers: its one extra ray.
    es_head = None
    if not bot.get("layers"):
        prov_h = ImageSourceProvider(C_W, surface_z=0.0, bottom_z=depth, bottom=dict(bot), max_order=24, frequency=FC,
                                     include_head_wave=True)
        es_head = prov_h.eigenrays([0.0, 0.0, zs], np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, zr)]))
        assert np.array_equal(es_head.delay[:, :-1], es.delay) and np.array_equal(es_head.amplitude[:, :-1], es.amplitude)
    c_head = float(bot["layers"][0]["speed"] if bot.get("layers") else bot["speed"])
    c_head = max(c_head, float(bot["speed"]))
    out = []
    for i, r in enumerate(ranges):
        # the window: pulse peaks (delay + t0) from the direct arrival's to t_win after it; the tier's arrivals up to
        # 8 sigma past its end are kept so that their leading tails are in the model too
        ok = es.valid[i] & (es.delay[i] < r / C_W + t_win + 8 * pulse.sigma)
        ray = so.ray_series(run.t, pulse, es.delay[i][ok], 0.5 * es.amplitude[i][ok])
        t_dir = math.hypot(r, zr - zs) / C_W
        w = (t_dir + pulse.t0 - 4 * pulse.sigma, r / C_W + t_win + pulse.t0)
        m = so.compare(run.t, ray, run.pressure[i], w, fc=FC)
        # the first bottom bounce alone (window +-3 sigma about it, the tier's other arrivals subtracted from SPARC)
        k_b = np.flatnonzero(ok & (es.n_bottom[i] == 1) & (es.n_surface[i] == 0))
        first_b = {}
        if len(k_b):
            kb = int(k_b[np.argmin(es.delay[i][k_b])])
            others = ok.copy()
            others[kb] = False
            rest = so.ray_series(run.t, pulse, es.delay[i][others], 0.5 * es.amplitude[i][others])
            tb = es.delay[i][kb]
            wb = (tb + pulse.t0 - 3 * pulse.sigma, tb + pulse.t0 + 3 * pulse.sigma)
            first_b = so.compare(run.t, so.ray_series(run.t, pulse, [tb], [0.5 * es.amplitude[i][kb]]),
                                 run.pressure[i] - rest, wb, fc=FC)
            first_b["grazing_deg"] = float(np.degrees(np.arctan((2 * depth - zs - zr) / r)))
        # the head wave along the bed at the basement's speed (through the layers when there are any: approximate)
        t_head = r / c_head + (2 * depth - zs - zr) * math.sqrt(1 / C_W ** 2 - 1 / c_head ** 2)
        wh = (t_head + pulse.t0 - 2.5 * pulse.sigma,
              min(t_head + pulse.t0 + 2.5 * pulse.sigma, t_dir + pulse.t0 - 4 * pulse.sigma))
        sel = (run.t >= wh[0]) & (run.t <= wh[1])
        env = np.abs(so.analytic_signal(run.pressure[i]))
        head_db = 20 * math.log10(env[sel].max() / (0.5 / math.hypot(r, zr - zs))) if sel.any() else None
        head_lag = float(run.t[sel][np.argmax(env[sel])] - (t_head + pulse.t0)) if sel.any() else None
        tier_early = int(np.sum(es.valid[i] & (es.delay[i] < t_dir - 1e-9)))
        head_tier = None
        if es_head is not None and sel.any() and bool(es_head.valid[i, -1]) and t_head < t_dir:
            # the tier's head-wave ray alone against SPARC in the head-wave window (no other tier arrival is there)
            hw = so.ray_series(run.t, pulse, [es_head.delay[i, -1]], [0.5 * es_head.amplitude[i, -1]])
            head_tier = so.compare(run.t, hw, run.pressure[i], wh, fc=FC)
            head_tier["tier_db"] = 20 * math.log10(abs(es_head.amplitude[i, -1]) * math.hypot(r, zr - zs))
            head_tier["tier_delay"] = float(es_head.delay[i, -1])
        out.append({"range": r, "window": m, "first_bottom": first_b, "head_db": head_db, "head_lag": head_lag,
                    "tier_before_direct": tier_early, "t_head": t_head, "head_tier": head_tier,
                    "t_direct": t_dir, "n_paths": int(ok.sum())})
    return out, run


def test_lloyd_mirror_image_delay_and_sign():
    """A pressure-release surface: the image arrival comes at sqrt(r^2 + (2 z)^2) / c with coefficient -1. Measured at
    h = 0.1 (the default scheme): whole window correlation 0.9998 / 0.9995 (60 / 120 m); the image alone 0.9995 /
    0.9993, level +0.04 / +0.01 dB, phase -2.9 / -4.8 deg (the scheme's dispersion, as in free space); halving h (0.05):
    1.0000, phase -0.24 / -0.32 deg. Bounds: correlation 0.998 (image 0.997), level 0.2 dB, phase 15 deg, delay 4e-5 s.
    A sign error would read 180 deg."""
    _sparc_or_skip()
    res, run = case_lloyd_mirror()
    _report("lloyd_mirror", res)
    for rec in res:
        assert rec["whole"]["corr"] > 0.998, rec
        img = rec["image"]
        assert img["corr"] > 0.997 and abs(img["amp_db"]) < 0.2 and abs(img["phase_deg"]) < 15.0, rec
        assert abs(img["delay"]) < 4.0e-5, rec


def test_isovelocity_waveguide_over_a_fluid_bottom_against_the_image_source_tier():
    """Water 30 m over a lossless fluid half-space (1700 m/s, 1.8; critical grazing 28.1 deg), source 10 m, receiver
    20 m, 1 kHz: SPARC against the image-source tier (plane-wave Rayleigh coefficient per path). Measured (h = 0.1,
    then h = 0.05 for convergence): the 60 ms window from the direct arrival, correlation 0.9970 / 0.9756 at 100 / 200 m,
    level -0.31 / -0.09 dB (h = 0.05 was run with a window 6 ms shorter: 0.9965 / 0.9845); the first bottom bounce alone
    at 16.7 deg grazing, phase -16.1 deg (-14.0 at h = 0.05), level -0.21 dB (-0.05), at 8.5 deg -2.3 deg (-1.1),
    -0.43 dB (-0.12): the plane-wave coefficient's error on a spherical wave, largest towards the critical angle. A head
    wave at 200 m, ahead of the direct arrival: -40.7 dB re the direct arrival (-40.9 at h = 0.05), its peak 0.03 ms
    from the head-wave time; the tier has none (no arrival before the direct one). Bounds: window correlation 0.99
    (100 m), 0.96 (200 m); first bounce correlation 0.995, level 1 dB, phase 25 deg; head wave -46 to -36 dB, peak
    within 1.5 ms of r / c_b + (2D - zs - zr) sqrt(1/c_w^2 - 1/c_b^2)."""
    res = _case("waveguide")
    by = {rec["range"]: rec for rec in res}
    assert by[100.0]["window"]["corr"] > 0.99 and by[200.0]["window"]["corr"] > 0.96, res
    for rec in res:
        fb = rec["first_bottom"]
        assert fb["corr"] > 0.995 and abs(fb["amp_db"]) < 1.0 and abs(fb["phase_deg"]) < 25.0, rec
        assert rec["tier_before_direct"] == 0
    head = by[200.0]
    assert -46.0 < head["head_db"] < -36.0 and abs(head["head_lag"]) < 1.5e-3, head


def test_head_wave_of_the_image_source_tier_against_sparc():
    """sonar-zbnm: the opt-in `include_head_wave` ray of the image-source tier (propagation.head_wave_eigenrays; its
    amplitude is ours, the branch-line asymptote, not read in Brekhovskikh) against SPARC's precursor at 200 m in the
    fluid-bottom waveguide above (1700 m/s, 1.8, lossless; source 10 m, receiver 20 m, 1 kHz Gaussian pulse of one
    cycle sigma). The tier's ray alone against SPARC in the head-wave window, measured 2026-12-08 (h = 0.1): correlation
    0.990, lag -0.012 ms, level +0.05 dB (the ray -41.23 dB re the direct path, SPARC's peak -40.71 dB), phase -4.8 deg
    (the -i of the suite's exp(+i omega t): a sign error would read 180 deg). Bounds: lag 0.2 ms and level 2.5 dB (the
    playbook's), correlation 0.97, phase 20 deg. The tier with the option off has no arrival before the direct one
    (the test above); with it, this one ray."""
    rec = {r["range"]: r for r in _case("waveguide")}[200.0]
    ht = rec["head_tier"]
    assert ht is not None, rec
    assert abs(ht["delay"]) < 2.0e-4 and abs(ht["amp_db"]) < 2.5, ht
    assert ht["corr"] > 0.97 and abs(ht["phase_deg"]) < 20.0, ht


def case_layered(h: float = 0.1, tmult: float = 0.9, alpha: float = ALPHA, beta: float = BETA):
    return case_waveguide(h=h, tmult=tmult, alpha=alpha, beta=beta, bottom=layered_bottom())


# --- 3. the comparisons: the `refracted` tier and the reflection models against SPARC ---------------------------------

def case_refracted(depth, speed, zs: float, zr: float, ranges, *, fc: float = FC, h: float = 0.06, tmult: float = 0.9,
                   max_order: int = 2, max_turns: int = 8, sediment: float = 30.0, t_window: float = 0.03,
                   engine: str = "numpy", alpha: float = ALPHA, beta: float = BETA):
    """Water with the piecewise-linear profile (depth, speed) over pekeris_bottom (`sediment` m thick on a vacuum
    floor; its echo is checked to come after the window), vacuum surface. SPARC's pulse at one receiver depth and
    several ranges, against the `refracted` tier's eigenrays (bounces up to `max_order`, turns up to `max_turns`) summed
    as ray_series. Per range: `window`, the whole window from the first arrival to `t_window` after it; and `arrivals`,
    the tier's arrivals in that window, fitted together to SPARC's trace (sparc_oracle.fit_arrivals): phase of SPARC
    against the tier (exp(+i omega t), SPARC ahead > 0) and level, with the tier's turns, bounces, its KMAH index
    (0/1) and whether its amplitude was clipped at a caustic."""
    from gpusonar.sim.refraction import RefractedProvider
    pulse = so.GaussianPulse(fc, n_sigma=6.0)
    pt, ps = pulse.samples()
    bot = pekeris_bottom()
    d_w = float(depth[-1])
    ranges = np.asarray(ranges, dtype=float)
    prov = RefractedProvider(float(np.interp(zs, depth, speed)), {"depth": list(depth), "speed": list(speed)},
                             bottom_z=d_w, bottom=dict(bot), max_order=max_order, max_turns=max_turns,
                             frequency=fc, engine=engine)
    pts = np.column_stack([ranges, np.zeros_like(ranges), np.full_like(ranges, zr)])
    es = prov.eigenrays([0.0, 0.0, zs], pts)
    sol = prov.last
    t_first = np.array([es.delay[i][es.valid[i]].min() for i in range(len(ranges))])
    t_end = float(t_first.max()) + t_window + 2 * pulse.t0 + 8 * pulse.sigma
    c_min, c_max = float(min(speed)), float(max(max(speed), bot["speed"]))
    run = so.run_sparc([so.Medium.profile(depth, speed, h=h),
                        so.Medium.uniform(d_w, d_w + sediment, bot["speed"], rho=bot["density"], h=h)],
                       pulse_t=pt, pulse_s=ps, freq=fc, c_low=0.97 * c_min, c_high=1.0e9,
                       rmax_km=max(0.5, 2.5 * float(ranges.max()) / 1000.0), source_depth=zs, fmax=pulse.fmax(),
                       tmult=tmult, alpha=alpha, beta=beta, times=_times(t_end), receiver_depths=[zr],
                       receiver_ranges_m=ranges, mode="R")
    out = []
    for i, r in enumerate(ranges):
        ok = es.valid[i] & (es.delay[i] <= t_first[i] + t_window + 8 * pulse.sigma)
        d, a = es.delay[i][ok], 0.5 * es.amplitude[i][ok]
        ray = so.ray_series(run.t, pulse, d, a)
        w = (t_first[i] + pulse.t0 - 4 * pulse.sigma, t_first[i] + t_window + pulse.t0)
        rec = {"range": r, "window": so.compare(run.t, ray, run.pressure[i], w, fc=fc), "arrivals": [],
               "floor_echo_after_window": bool(t_first[i] + 2 * sediment / bot["speed"] > w[1] - pulse.t0)}
        # every tier arrival in the window, fitted together (sparc_oracle.fit_arrivals): SPARC's complex amplitude
        # of each group of coincident paths against the tier's, as phase (deg, SPARC ahead > 0) and level (dB)
        # (arrivals whose pulse is not wholly inside the window are not fitted: the tier's own prediction of them is
        # taken off SPARC's trace first)
        peak = es.delay[i] + pulse.t0
        inside = ok & (peak - 3 * pulse.sigma >= w[0]) & (peak + 3 * pulse.sigma <= w[1])
        idx = np.flatnonzero(inside)
        edge = ok & ~inside
        target = run.pressure[i] - so.ray_series(run.t, pulse, es.delay[i][edge], 0.5 * es.amplitude[i][edge])
        groups, tau, cfit, cond, resid = so.fit_arrivals(run.t, target, pulse, es.delay[i][idx], w)
        rec["fit"] = {"cond": cond, "resid": resid}
        for g, tg, cg in zip(groups, tau, cfit):
            ks = idx[g]
            a_tier = complex(np.sum(0.5 * es.amplitude[i][ks]))
            js = [int(np.flatnonzero((sol["point"] == i)
                                     & np.isclose(sol["t"], es.delay[i][k], rtol=0.0, atol=1e-12))[0]) for k in ks]
            rec["arrivals"].append({
                "t": float(tg), "n": len(ks), "phase_deg": float(np.degrees(np.angle(cg / a_tier))) if a_tier else None,
                "amp_db": float(20 * math.log10(abs(cg) / abs(a_tier))) if a_tier else None,
                "turns": [int(sol["turns"][j]) for j in js], "kmah": [int(sol["kmah"][j]) for j in js],
                "n_caustic": [int(sol["n_caustic"][j]) for j in js],
                "n_surface": [int(sol["n_surface"][j]) for j in js], "n_bottom": [int(sol["n_bottom"][j]) for j in js],
                "clipped": [bool(sol["caustic"][j]) for j in js],
                "launch_deg": [float(np.degrees(sol["a"][j])) for j in js]})
        out.append(rec)
    return out, run


THERMO_Z = [0.0, 18.0, 25.0, 60.0]                  # the scenes' illustrative thermocline (test_refraction.py; ours)
THERMO_C = [1512.0, 1512.3, 1497.3, 1497.0]


def case_duct(h: float = 0.06, tmult: float = 0.9, alpha: float = ALPHA, beta: float = BETA):
    """A constant gradient, 1500 to 1530 m/s over 60 m (ten times test_refraction.py's duct, so that paths turn within
    500 m at 1 kHz; ours, illustrative): source and receiver 10 m, 200-500 m. No caustic in the water (circles from a point);
    the tier puts no KMAH phase on these paths (D-332)."""
    return case_refracted([0.0, 60.0], [1500.0, 1530.0], 10.0, 10.0, [200.0, 300.0, 400.0, 500.0], h=h, tmult=tmult,
                          alpha=alpha, beta=beta)


def case_thermocline(h: float = 0.04, tmult: float = 0.9, alpha: float = ALPHA, beta: float = BETA):
    """The scenes' thermocline, source and receiver at 24 m (its base), 50-150 m, scaled to fc = 1.5 kHz (the scenes run
    at 120 kHz and up; the ray solution does not depend on frequency, SPARC's cost does as fc^3). At the base of the
    thermocline the turning paths pass no caustic (the tier gives no +j; SPARC agrees, test_refracted_tier_through_the_
    thermocline)."""
    return case_refracted(THERMO_Z, THERMO_C, 24.0, 24.0, [50.0, 100.0, 150.0], fc=1500.0, h=h, tmult=tmult,
                          alpha=alpha, beta=beta, t_window=0.012)


def case_channel(h: float = 0.06, tmult: float = 0.9, alpha: float = ALPHA, beta: float = BETA):
    """A compact sound channel (ours, illustrative): 1620 m/s at 0 and 60 m, 1500 m/s on the axis at 30 m, linear
    between; source and receiver at 20 m, 500 and 600 m. The tier's paths with 2 turns carry +j, with 3 turns none
    (its 0/1 index); SPARC gives the true phase."""
    return case_refracted([0.0, 30.0, 60.0], [1620.0, 1500.0, 1620.0], 20.0, 20.0, [500.0, 600.0], h=h, tmult=tmult,
                          alpha=alpha, beta=beta)


# The slow comparisons (GPUSONAR_SLOW_ORACLES=1). Each SPARC run is made once per session and shared.
_RUNS: dict = {}


def _case(name: str):
    if name not in _RUNS:
        _sparc_or_skip()
        _RUNS[name] = globals()["case_" + name]()[0]
        _report(name, _RUNS[name])
    return _RUNS[name]


def _single_groups(rec):
    """Fitted arrival groups of one path each (a group of several coincident paths cannot be judged path by path)."""
    return [a for a in rec["arrivals"] if a["n"] == 1]


@slow
def test_layered_bottom_first_bounce_against_the_layered_reflection_model():
    """A 1 m soft layer (1550 m/s, 1.5) over a 1800 m/s, 2.0 basement under the waveguide of the fluid-bottom case: the
    image-source tier's layered coefficient is evaluated at fc only (`frequency`), SPARC's bottom is frequency by
    frequency. Measured (h = 0.1 / 0.05): the first bottom bounce alone, 16.7 deg grazing, correlation 0.993 / 0.994,
    phase +16.7 / +18.1 deg, level -0.01 / +0.04 dB; 8.5 deg: 0.9994 / 0.9987, +6.0 / +1.5 deg, -0.46 / -0.15 dB. The
    whole 60 ms window is poorer, 0.883 / 0.828 at 100 / 200 m (h = 0.05, with a window 6 ms shorter: 0.878 / 0.824):
    the higher-order bottom paths, steeper, are where a one-frequency layered coefficient is furthest off (not separated
    path by path here). A head wave at 200 m, -38.7 dB (-39.6 at h = 0.05), its peak 0.8 ms from the time along the
    basement (the layer delays it); the tier has none. Bounds: first bounce correlation 0.99, phase 30 deg, level 1 dB;
    window correlation 0.75."""
    for rec in _case("layered"):
        fb = rec["first_bottom"]
        assert fb["corr"] > 0.99 and abs(fb["phase_deg"]) < 30.0 and abs(fb["amp_db"]) < 1.0, rec
        assert rec["window"]["corr"] > 0.75, rec
        assert rec["tier_before_direct"] == 0


@slow
def test_refracted_tier_in_a_gradient_duct():
    """The constant-gradient duct (case_duct; no caustic in the water, the tier puts no KMAH phase): every fitted
    arrival of one path against SPARC. Measured at h = 0.06: phases within -21.5 to +13.4 deg (the largest a bottom
    bounce at 500 m), levels -1.99 to +0.89 dB. The whole window (30 ms) correlates 0.900 at 200 m and 0.57 to 0.87
    beyond: the tier is asked for two bounces only, and SPARC's later energy (higher orders) is not in the model (the
    fit leaves 17-34 % of the window's energy); at 500 m the tier's grouped near-grazing arrival is also too loud
    (test_refracted_tier_level_near_grazing_in_the_duct). Bounds: single-path phase 30 deg, level 3 dB; window at
    200 m 0.85."""
    res = _case("duct")
    assert res[0]["window"]["corr"] > 0.85, res[0]["window"]
    for rec in res:
        for a in _single_groups(rec):
            assert abs(a["phase_deg"]) < 30.0 and abs(a["amp_db"]) < 3.0, (rec["range"], a)


@slow
def test_refracted_tier_level_near_grazing_in_the_duct():
    """Every fitted group, single or coincident, within 3 dB of SPARC's level at that delay. Before D-366, at 500 m in
    the duct (9.7 m past the 1-surface-bounce A3 Pearcey cusp at R0 = 490.31 m) the coincident triplet (two
    surface-reflected 1-turn paths at +-0.93 deg launch and a 2-turn path at +0.09 deg with n_caustic = 1, coalescing
    within 0.42 us) was 15.93 dB louder than SPARC (a strict xfail, D-343). With finite-frequency catastrophe
    regularisation (`frequency=fc`, default `caustic_correction=True`), the 500 m cusp triplet is flagged `caustic=True`
    and matches SPARC within -1.48 dB (phase -12.2 deg; window correlation 0.568 -> 0.785, window level -17.00 ->
    -0.99 dB), and every group across 200-500 m lies within 1.99 dB (bound: 3.0 dB)."""
    for rec in _case("duct"):
        for a in rec["arrivals"]:
            assert abs(a["amp_db"]) < 3.0, (rec["range"], a)


@slow
def test_refracted_tier_through_the_thermocline():
    """The scenes' thermocline at 1.5 kHz (scaled; case_thermocline), source and receiver at its base (24 m), 50-150 m:
    the turning path (no caustic: the tier gives no +j and SPARC agrees) and the surface reflection. Measured at
    h = 0.04: turning path phase -2.1 / -9.2 / -16.3 deg and level +0.6 / +1.5 / -3.2 dB at 50 / 100 / 150 m (150 m is
    near the shadow boundary, 183 m, where ray amplitudes fail); surface reflection +0.9 / +0.7 deg, +0.01 / +0.02 dB;
    window correlation 0.999 / 0.988 / 0.968. Bounds: phase 30 deg, level 4.5 dB; window correlation 0.95."""
    for rec in _case("thermocline"):
        assert rec["window"]["corr"] > 0.95, rec["window"]
        for a in _single_groups(rec):
            if a["n_bottom"][0] == 0:
                assert abs(a["phase_deg"]) < 30.0 and abs(a["amp_db"]) < 4.5, (rec["range"], a)


@slow
def test_refracted_tier_one_caustic_passage_in_a_channel():
    """The compact channel (case_channel), 500 m: the pair of 2-turn paths (launch +-13.1 deg; one caustic passage, the
    tier's +j) against SPARC: measured phase -6.3 deg, level -0.33 dB (h = 0.06). Bounds: 30 deg, 3 dB."""
    rec = {r["range"]: r for r in _case("channel")}[500.0]
    pair = [a for a in rec["arrivals"] if a["turns"] == [2, 2]]
    assert len(pair) == 1 and pair[0]["kmah"] == [1, 1]
    assert abs(pair[0]["phase_deg"]) < 30.0 and abs(pair[0]["amp_db"]) < 3.0, pair


@slow
def test_refracted_tier_two_caustic_passages_in_a_channel():
    """The 3-turn path at 600 m (launch -10.7 deg) passes two caustics. Before sonar-1b94 the tier took the passages
    from the sign of the tube at the end only (0 or 1: `kmah`), gave it no phase, and SPARC's arrival was 178.9 deg
    from it (a strict xfail, D-343). The tier now counts the tube's sign changes along the path (`n_caustic`, 2: a
    factor -1). Bound: 30 deg (the one-passage bound)."""
    rec = {r["range"]: r for r in _case("channel")}[600.0]
    three = [a for a in rec["arrivals"] if a["turns"] == [3]]
    assert len(three) == 1 and three[0]["n_caustic"] == [2] and three[0]["kmah"] == [0]
    assert abs(three[0]["phase_deg"]) < 30.0, three
