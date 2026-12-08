"""The sonar-z25q example scenes (configs/scenarios/flank_rain_25mmh, flank_rain_100mmh, flank_deep_chen_millero,
flank_bottom_chalk, flank_bottom_moraine) and examples/new_physics_comparisons.py: each runs, and the physics shows the
expected size and sign end to end: rain raises the noise in the band and the SNR falls by the same amount; the
Chen-Millero profile moves the echo by the travel time its speeds predict; the bottom echo follows the elastic
coefficient of each row."""

import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from gpusonar import envbuild as eb
from gpusonar.config import load_scenario_config
from gpusonar.sim import bottom
from gpusonar.sim.simulator import run_scenario

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "configs" / "scenarios"
sys.path.insert(0, str(ROOT / "examples"))
import new_physics_comparisons as npc  # noqa: E402

NEW = ("flank_rain_25mmh", "flank_rain_100mmh", "flank_deep_chen_millero", "flank_bottom_chalk", "flank_bottom_moraine")


def _run(name, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(str(SCENES / f"{name}.yaml"), **kw)


@pytest.mark.parametrize("name", NEW)
def test_each_scene_runs_and_says_what_it_shows(name):
    text = (SCENES / f"{name}.yaml").read_text()
    assert "sonar-z25q" in text and "What it shows" in text and "Limits" in text
    rec = _run(name).records[0]
    a = np.asarray(rec.samples.array)
    assert a.shape[0] == 32 and np.all(np.isfinite(a)) and np.any(a != 0)


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_rain_raises_the_noise_and_the_snr_falls_by_as_much(engine):
    """Noise rise across the 4-6 kHz pulse band (model; 12.41 dB at 25 mm/h, 23.18 dB at 100 mm/h, wind 5 m/s) against
    the drop of the target's matched-filter SNR in the record (measured 12.55 / 23.27 dB): equal within 1 dB, the spread
    of a single noise realisation at the 100 mm/h SNR of 12 dB (ours)."""
    from gpusonar.sim import engine as sim_engine
    if engine == "cpp" and not sim_engine.HAVE_CPP:
        pytest.skip("C++ simulator not built")
    rows = npc.rain_table(engine=engine)["rows"]
    assert [r["rain_mm_hr"] for r in rows] == [0.0, 25.0, 100.0]
    assert 0.0 < rows[1]["noise_rise_db"] < rows[2]["noise_rise_db"]
    for r in rows[1:]:
        assert r["snr_drop_db"] == pytest.approx(r["noise_rise_db"], abs=1.0), r
    lv = np.array([r["levels_db"] for r in rows])                       # 2, 5, 8, 15, 30 kHz: rain raises every one
    assert np.all(lv[1] > lv[0]) and np.all(lv[2][:4] > lv[1][:4])


def _fermat_direct(depth, c_ref, c_other, zs=30.0, zr=300.0, x=2000.0):
    """First-order travel-time change of the direct path (ours, written here): trace the ray from zs to (x, zr) through
    the piecewise-linear c_ref (Snell's invariant p, bisection on x(p) = int p c / sqrt(1 - p^2 c^2) dz) and integrate
    (1 / c_other - 1 / c_ref) ds along it (Fermat: the path's own change is second order). Returns (dt, t)."""
    z = np.linspace(zs, zr, 20001)
    c, co = np.interp(z, depth, c_ref), np.interp(z, depth, c_other)
    lo, hi = 0.0, (1.0 - 1e-12) / float(np.max(c))
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if np.trapezoid(m * c / np.sqrt(1.0 - (m * c) ** 2), z) < x else (lo, m)
    ds = 1.0 / np.sqrt(1.0 - (0.5 * (lo + hi) * c) ** 2)
    return float(np.trapezoid((1.0 / co - 1.0 / c) * ds, z)), float(np.trapezoid(ds / c, z))


def test_the_chen_millero_profile_is_the_casts_and_moves_the_echo_as_predicted():
    """The scene's profile is envbuild.from_temperature_salinity of the cast in its header (to the 3 printed decimals).
    With the same cast through Del Grosso or Mackenzie the speeds are 0.01-0.31 m/s lower (Chen and Millero 1977, p.
    1133: Del Grosso's are "systematically lower"), so every path is slower. Three checks, both signs positive:
    (a) the eigenray tier's (own_rays) direct-path delay changes by the Fermat integral along a ray traced here
        independently (measured: Del Grosso 50.3 us against own_rays' 50 us at its 1 us print); within 2 us;
        the direct travel time itself within 10 us of the traced ray's (1.342520 s; own_rays 1.342513 s);
    (b) the record's echo (matched-filter peak, 8x interpolation plus a parabola) moves by between twice the
        surface-path change and twice the direct-path change of own_rays (the direct and surface-reflected arrivals
        overlap within the pulse), within 8 us (a sixteenth of a sample at 8 kHz): measured 88.5 us (Del Grosso),
        79.1 us (Mackenzie);
    (c) all under Wong and Zhu's Table V bound 4000 m x 0.6 m/s / c^2 = 1.1 ms.
    A straight-line integral gives 126 us two-way for Del Grosso: the downward-refracted ray is the right path."""
    from gpusonar.sim.bellhop import OceanEnvironment
    from gpusonar.sim.own_rays import make_eigenray_provider
    cfg = load_scenario_config(str(SCENES / "flank_deep_chen_millero.yaml"), expand=False)
    prof = cfg["environment"]["profile"]
    want = eb.from_temperature_salinity(npc.CAST["depth_m"], npc.CAST["temperature_c"], npc.CAST["salinity_psu"], "chen_millero", lat_deg=30.0)["profile"]
    assert prof["depth_m"] == want["depth_m"]
    np.testing.assert_allclose(prof["speed_m_s"], want["speed_m_s"], atol=5e-4, rtol=0)

    def echo_time(speeds):
        res = _run("flank_deep_chen_millero", overrides={"environment": {"profile": {"depth_m": prof["depth_m"], "speed_m_s": list(speeds)}}})
        y, t0, fs = npc._compressed_sum(res.records[0])
        i = int(np.argmax(y))
        return t0 + (i + 0.5 * (y[i - 1] - y[i + 1]) / (y[i - 1] - 2.0 * y[i] + y[i + 1])) / fs

    def first_two(speeds):
        env = OceanEnvironment(depth=1000.0, ssp_depth=np.array(prof["depth_m"]), ssp_speed=np.array(speeds),
                               bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = make_eigenray_provider(env, {"paths": "own", "frequency": 5000.0, "max_range": 2500.0, "max_arrivals": 24}).eigenrays(
                np.array([0.0, 0.0, 30.0]), np.array([[0.0, 2000.0, 300.0]]))
        v, d = np.asarray(e.valid[0]), np.asarray(e.delay[0])
        nb, ns = np.asarray(e.n_bottom[0]), np.asarray(e.n_surface[0])
        return float(d[v & (nb == 0) & (ns == 0)][0]), float(d[v & (nb == 0) & (ns == 1)][0])

    t_cm = echo_time(prof["speed_m_s"])
    d_cm, s_cm = first_two(prof["speed_m_s"])
    dt_ray, t_ray = _fermat_direct(prof["depth_m"], prof["speed_m_s"], prof["speed_m_s"])
    assert abs(t_ray - d_cm) < 10e-6, (t_ray, d_cm)
    for eq in ("del_grosso", "mackenzie"):
        other = [round(v, 3) for v in eb.from_temperature_salinity(npc.CAST["depth_m"], npc.CAST["temperature_c"], npc.CAST["salinity_psu"], eq, lat_deg=30.0)["profile"]["speed_m_s"]]
        assert np.all(np.asarray(other) <= np.asarray(prof["speed_m_s"]) + 1e-9)
        fermat, _ = _fermat_direct(prof["depth_m"], prof["speed_m_s"], other)
        d_o, s_o = first_two(other)
        assert fermat > 0.0 and d_o - d_cm == pytest.approx(fermat, abs=2e-6), (eq, d_o - d_cm, fermat)
        measured = echo_time(other) - t_cm
        lo, hi = sorted((2.0 * (s_o - s_cm), 2.0 * (d_o - d_cm)))
        assert lo - 8e-6 <= measured <= hi + 8e-6, (eq, measured, lo, hi)
        assert 0.0 < measured < 4000.0 * 0.6 / 1480.0**2


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_bottom_echo_follows_each_rows_coefficient(engine):
    """Same geometry, four beds: the record's bottom-bottom minus direct-direct echo differs from bed to bed exactly as
    20 log10 (|R(g_tx)| |R(g_rx)|) does (within 0.3 dB; measured within 0.1 dB, ours): moraine reflects most, then medium
    sand, then limestone and chalk, whose shear (slower than the water) carries energy away at 39 deg."""
    from gpusonar.sim import engine as sim_engine
    if engine == "cpp" and not sim_engine.HAVE_CPP:
        pytest.skip("C++ simulator not built")
    rows = {r["row"]: r for r in npc.seabed_table(engine=engine)["rows"]}
    ref = rows["medium_sand"]
    for name, r in rows.items():
        assert r["bottom_minus_direct_db"] - ref["bottom_minus_direct_db"] == pytest.approx(r["two_bounce_db"] - ref["two_bounce_db"], abs=0.3), name
    order = sorted(rows, key=lambda n: -rows[n]["bottom_minus_direct_db"])
    assert order == ["jensen_2011_moraine", "medium_sand", "jensen_2011_limestone", "jensen_2011_chalk"]
    # the shear is what makes chalk weak here: as a fluid it would reflect almost totally below its critical angle
    g = math.radians(39.8)
    assert abs(bottom.reflection(np.array([g]), **bottom.sediment_reflection("jensen_2011_chalk", shear=False))[0]) > 0.99


def test_the_example_script_has_help_and_prints_its_tables():
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "new_physics_comparisons.py"), "--help"], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0 and "rain" in out.stdout.lower()
    ss = npc.sound_speed_table()
    t = {r["equation"]: r["travel_time_s"] for r in ss["rows"]}
    assert all(t[e] > t["chen_millero"] for e in ("del_grosso", "mackenzie", "teos10_poly"))
    assert max(t.values()) - min(t.values()) < 1000.0 * 0.6 / 1480.0**2
