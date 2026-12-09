"""Transmission loss from our own tracer (`own_rays.transmission_loss`, tools/own_rays_tl.py; opt-in, sonar-pygu).

Closed forms first (the Lloyd mirror over a matched bottom; the isovelocity waveguide's image sum), then Fortran
Bellhop's own TL runs ('C', 'I', 'S') as a separate program (skip without it; GPUSONAR_REQUIRE_ORACLES=1 turns the
skip into a failure), then KRAKEN's normal modes (GPUSONAR_KRAKEN_DIR). Every bound below was set after measuring
and says so; the measured number stands beside it. The coherent field node by node is compared with the closed
forms only (at a null any two codes differ by many dB), and with the programs range-averaged."""

from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from gpusonar.sim import bellhop as bh
from gpusonar.sim import own_rays as orr
from gpusonar.sim.propagation import rayleigh_reflection

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

needs_bellhop = pytest.mark.skipif(bh.find_bellhop() is None and os.environ.get("GPUSONAR_REQUIRE_ORACLES", "") in ("", "0"),
                                   reason="Bellhop not available (GPUSONAR_BELLHOP)")


def ravg(tl):
    """TL of the depth-averaged intensity at each range (the range-averaged form the parity gate uses)."""
    return -10.0 * np.log10(np.nanmean(10.0 ** (-tl / 10.0), axis=0))


def _iso(**kw):
    return bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8,
                               bottom_attenuation=0.5, **kw)


def _image_sum(rd, rr, zs, f, depth=100.0, c=1500.0, n_img=60):
    """Exact coherent pressure and incoherent intensity of the isovelocity waveguide over the Rayleigh half-space
    (the image method: each image's bounces from the unfolded path; JKPS ch. 2-3: via secondary)."""
    from test_own_rays import _counts
    k = 2.0 * np.pi * f / c
    p = np.zeros((len(rd), len(rr)), complex)
    inten = np.zeros((len(rd), len(rr)))
    for m in range(-n_img, n_img + 1):
        for zi in (2 * m * depth + zs, 2 * m * depth - zs):
            for iz, z in enumerate(rd):
                ns, nb = _counts(zi, z, depth)
                big_r = np.hypot(rr, z - zi)
                g = np.arctan2(abs(z - zi), rr)
                co = (-1.0) ** ns * np.asarray(rayleigh_reflection(g, c, 1700.0, 1.8, 0.5), complex) ** nb
                p[iz] += co / big_r * np.exp(-1j * k * big_r)
                inten[iz] += np.abs(co / big_r) ** 2
    return -20.0 * np.log10(np.abs(p)), -10.0 * np.log10(inten)


def test_a_zero_db_pattern_leaves_the_arrivals_bit_for_bit():
    """The new options are additive: a source pattern of 0 dB everywhere multiplies every amplitude by exactly 1.0, so
    the arrivals equal the default's bit for bit (the default path itself is held by tests/python/test_own_rays.py,
    unchanged)."""
    env = _iso()
    rd, rr = np.array([10.0, 50.0]), np.array([500.0, 1500.0])
    tr = orr.trace(env, 2000.0, 30.0, rr, n_rays=601)
    a = orr.arrivals(env, 2000.0, 30.0, rd, rr, traced=tr)
    b = orr.arrivals(env, 2000.0, 30.0, rd, rr, traced=tr, source_pattern=[[-90.0, 0.0], [90.0, 0.0]])
    for iz in range(len(rd)):
        for ir in range(len(rr)):
            assert np.array_equal(a.amplitude[iz][ir], b.amplitude[iz][ir])
            assert np.array_equal(a.delay[iz][ir], b.delay[iz][ir])


def test_waveguide_tl_against_the_image_sum():
    """Isovelocity 100 m over a fluid half-space, 1 kHz, source 30 m: coherent and incoherent TL on a 10 x 57 grid to
    3 km against the exact image sum. Measured (ours, sonar-pygu, 19 x 193 nodes to 5 km): coherent node by node
    median 0.000, p90 0.002, max 0.055 dB; range-averaged max 0.001 dB; incoherent max 0.001 dB. Bounds (set after
    measuring): coherent p90 0.05 dB and range-averaged max 0.05 dB; incoherent max 0.05 dB (this grid: 0.004, 0.002,
    0.002 dB)."""
    env = _iso()
    f, zs = 1000.0, 30.0
    rd, rr = np.arange(5.0, 100.0, 10.0), np.arange(200.0, 3001.0, 50.0)
    o = orr.transmission_loss(env, f, zs, rd, rr, modes=("coherent", "incoherent"))
    exc, exi = _image_sum(rd, rr, zs, f)
    d = np.abs(o["coherent"] - exc)
    print("coherent p90", np.percentile(d, 90), "ravg", np.abs(ravg(o["coherent"]) - ravg(exc)).max(),
          "incoherent", np.abs(o["incoherent"] - exi).max())
    assert np.percentile(d, 90) < 0.05 and np.abs(ravg(o["coherent"]) - ravg(exc)).max() < 0.05
    assert np.abs(o["incoherent"] - exi).max() < 0.05


def _matched():
    """Deep isovelocity water over a bottom matched to it (1500 m/s, density 1, no loss: R = 0 exactly): the field is
    the source and its image in the pressure-release surface, the Lloyd mirror, exactly (JKPS ch. 1-2: via secondary)."""
    return bh.OceanEnvironment(depth=1000.0, sound_speed=1500.0, bottom_speed=1500.0, bottom_density=1.0,
                               bottom_attenuation=0.0)


def test_lloyd_mirror_and_semicoherent_tl():
    """Source 20 m, 1 kHz, receivers 5 to 195 m, 200 m to 3 km. Coherent TL against the exact two-path field; incoherent
    against 1 / R1^2 + 1 / R2^2; semicoherent (each arrival's intensity times 2 sin^2(k z_s sin a)) against the coherent
    Lloyd mirror range-averaged over depth where the far-field form holds (range >= 1 km: the factor uses the launch
    angle, the exact field the two path lengths). Measured (ours, sonar-pygu): coherent p90 0.001 dB (worst 0.04 dB at
    a null); incoherent max 0.011 dB; semicoherent range-averaged max 0.32 dB. Bounds (set after measuring): coherent
    p90 0.05 dB, incoherent max 0.05 dB, semicoherent range-averaged max 0.5 dB."""
    env = _matched()
    f, zs = 1000.0, 20.0
    rd, rr = np.arange(5.0, 200.0, 10.0), np.arange(200.0, 3001.0, 50.0)
    o = orr.transmission_loss(env, f, zs, rd, rr, modes=orr.TL_MODES)
    k = 2 * np.pi * f / 1500.0
    r1, r2 = np.hypot(rr[None, :], rd[:, None] - zs), np.hypot(rr[None, :], rd[:, None] + zs)
    lloyd = -20 * np.log10(np.abs(np.exp(-1j * k * r1) / r1 - np.exp(-1j * k * r2) / r2))
    inc = -10 * np.log10(1 / r1 ** 2 + 1 / r2 ** 2)
    d = np.abs(o["coherent"] - lloyd)
    far = rr >= 1000.0
    s = np.abs(ravg(o["semicoherent"]) - ravg(lloyd))[far]
    print("coherent p90", np.percentile(d, 90), "max", d.max(), "incoherent", np.abs(o["incoherent"] - inc).max(),
          "semicoherent ravg", s.max())
    assert np.percentile(d, 90) < 0.05
    assert np.abs(o["incoherent"] - inc).max() < 0.05
    assert s.max() < 0.5


@needs_bellhop
@pytest.mark.parametrize("case", ["isovelocity", "two_layer"])
def test_tl_against_bellhop_coherent_incoherent_semicoherent(case):
    """Our TL against Fortran Bellhop's own TL runs ('C', 'I', 'S', geometric hat beams; a separate program, black
    box), 1 kHz, source 30 m, 10 x 57 nodes to 3 km. Compared range-averaged over depth (the parity gate's form) and,
    for the incoherent mode, node by node. Measured (ours, sonar-pygu), range-averaged median / p90: isovelocity C
    +0.000 / 0.17, I +0.000 / 0.07, S -0.009 / 0.06 dB; two-layer C -0.014 / 0.23, I -0.010 / 0.07, S -0.018 / 0.08
    dB; incoherent node by node p90 0.003 and 0.11 dB (coherent node by node p90 0.09 and 1.06 dB: interference
    nulls). Bounds (set after measuring): range-averaged median within 0.1
    dB and p90 within 0.5 dB in each mode; incoherent node by node p90 within 0.3 dB."""
    if case == "isovelocity":
        env = _iso()
    else:
        env = bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1510.0, 1505.0, 1490.0],
                                  bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5)
    f, zs = 1000.0, 30.0
    rd, rr = np.arange(5.0, 100.0, 10.0), np.arange(200.0, 3001.0, 50.0)
    o = orr.transmission_loss(env, f, zs, rd, rr, modes=orr.TL_MODES)
    for mode, letter in (("coherent", "C"), ("incoherent", "I"), ("semicoherent", "S")):
        b = bh.run_bellhop_tl(env, f, zs, rd, rr, letter)
        d = ravg(o[mode]) - ravg(b)
        print(case, mode, "ravg median", np.median(d), "p90", np.percentile(np.abs(d), 90),
              "node p90", np.percentile(np.abs(o[mode] - b), 90))
        assert abs(np.median(d)) < 0.1 and np.percentile(np.abs(d), 90) < 0.5, (case, mode)
        if mode == "incoherent":
            assert np.percentile(np.abs(o[mode] - b), 90) < 0.3, case


def _kraken():
    from kraken_oracle import find_kraken
    return find_kraken()


@pytest.mark.skipif(_kraken() is None, reason="KRAKEN not available (GPUSONAR_KRAKEN_DIR)")
def test_waveguide_tl_against_kraken():
    """The same isovelocity waveguide against KRAKEN's normal modes (a separate program; trapped modes only, so from
    2 km where the leaky part has decayed), coherent, range-averaged over depth. Measured (ours, sonar-pygu; from 1 km
    the median was -0.03 dB and the p90 1.14 dB, KRAKEN itself 1.14 dB off the exact image sum there, its trapped modes
    lacking the leaky field; range by range at 10 depths the interference of 1 kHz modes leaves +-1.5 dB, so the
    comparison is of 500 m windows). Measured: own - KRAKEN -0.08, -0.13, +0.13, -0.04, +0.34, -0.05 dB, exactly
    minus KRAKEN's own departure from the image sum (ours equals the image sum within 0.002 dB). Bound (set after
    measuring): every window within 0.5 dB."""
    from kraken_oracle import run_kraken
    f, zs = 1000.0, 30.0
    rd, rr = np.arange(5.0, 100.0, 10.0), np.arange(2000.0, 5001.0, 25.0)
    o = orr.transmission_loss(_iso(), f, zs, rd, rr, modes=("coherent",))
    kk = run_kraken(100.0, 1500.0, 1700.0, 1.8, 0.5, f, zs, rd, rr)
    exc, _ = _image_sum(rd, rr, zs, f)

    def windows(tl):
        lin = 10.0 ** (-tl / 10.0)
        return np.array([-10 * np.log10(np.mean(lin[:, (rr >= a) & (rr < a + 500.0)])) for a in np.arange(2000.0, 5000.0, 500.0)])
    d, dk = windows(o["coherent"]) - windows(kk), windows(kk) - windows(exc)
    print("own - KRAKEN per 500 m window", np.round(d, 3), "KRAKEN - exact image sum", np.round(dk, 3))
    assert np.abs(d).max() < 0.5


def test_tool_and_example_answer_help_and_the_tool_writes_a_figure(tmp_path):
    """tools/own_rays_tl.py (also under test_tools_help.py) and examples/own_tracer_walkthrough.py answer --help; the
    tool runs on a scenario on a coarse grid and writes its PNG and JSON."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), OMP_NUM_THREADS="1")
    for script in (ROOT / "tools" / "own_rays_tl.py", ROOT / "examples" / "own_tracer_walkthrough.py"):
        r = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, env=env, cwd=ROOT)
        assert r.returncode == 0 and "usage" in r.stdout.lower(), r.stderr
    png, js = tmp_path / "tl.png", tmp_path / "tl.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "own_rays_tl.py"), "--scenario", "flank_env_gravel_30m",
                        "--max-range", "1500", "--range-step", "50", "--depth-step", "2", "--rays", "601",
                        "--modes", "coherent,incoherent,semicoherent", "--out", str(png), "--json", str(js)],
                       capture_output=True, text=True, env=env, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert png.stat().st_size > 1000 and js.exists()
    import json
    rec = json.loads(js.read_text())
    assert set(rec["modes"]) == {"coherent", "incoherent", "semicoherent"}


def test_volume_absorption_is_alpha_times_the_path():
    """`absorption_db_per_m` (opt-in): over the matched bottom (two paths only), the incoherent TL with absorption minus
    without at a node equals alpha times the path, within the two paths' length difference: alpha times c_source times
    the delay (ours). Bound: within 1e-6 dB of alpha R1 where the image path is 30 dB down (deep receivers far out are
    not used); the two-path mean everywhere within alpha times the path difference."""
    env = _matched()
    f, zs, alpha = 1000.0, 20.0, 1.0e-3
    rd, rr = np.array([100.0, 400.0]), np.array([500.0, 2000.0, 8000.0])
    a = orr.transmission_loss(env, f, zs, rd, rr, modes=("incoherent",))
    b = orr.transmission_loss(env, f, zs, rd, rr, modes=("incoherent",), absorption_db_per_m=alpha)
    r1, r2 = np.hypot(rr[None, :], rd[:, None] - zs), np.hypot(rr[None, :], rd[:, None] + zs)
    d = b["incoherent"] - a["incoherent"]
    assert np.all(d >= alpha * r1 - 1e-6) and np.all(d <= alpha * r2 + 1e-6), (d, alpha * r1, alpha * r2)


@needs_bellhop
def test_volume_absorption_against_bellhop_thorp():
    """Bellhop's added volume attenuation 'T' (Thorp; `doc/EnvironmentalFile.htm` TOPOPT(4:4)) as a black box against our
    `absorption_db_per_m` with the suite's own two-term Thorp (`acoustics.absorption_thorp`, SST's form, dB/kyd), the
    isovelocity waveguide at 5 kHz to 12 km, incoherent, range-averaged: the difference (with minus without) of each
    code. Which Thorp form Bellhop uses is not documented; measured (ours, sonar-pygu) at 12 km ours 4.50 dB, Bellhop
    4.65 dB (ratio 0.966 at every range). Bound (set after measuring): the two absorption losses within 15 % of each other at every range
    beyond 2 km."""
    from gpusonar import acoustics
    env = _iso()
    f, zs = 5000.0, 30.0
    rd, rr = np.arange(5.0, 100.0, 10.0), np.arange(2000.0, 12001.0, 500.0)
    alpha = float(acoustics.absorption_thorp(f))
    a = orr.transmission_loss(env, f, zs, rd, rr, modes=("incoherent",))
    b = orr.transmission_loss(env, f, zs, rd, rr, modes=("incoherent",), absorption_db_per_m=alpha)
    ours = ravg(b["incoherent"]) - ravg(a["incoherent"])
    theirs = ravg(bh.run_bellhop_tl(env, f, zs, rd, rr, "I", volume_attenuation="T")) - ravg(bh.run_bellhop_tl(env, f, zs, rd, rr, "I"))
    print("absorption loss at 12 km: ours", ours[-1], "Bellhop 'T'", theirs[-1], "ratio", ours / theirs)
    assert np.all(np.abs(ours / theirs - 1.0) < 0.15)
