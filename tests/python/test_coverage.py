"""The coverage picture (libs/live coverage.hpp, python/gpusonar/coverage.py, tools/coverage_map.py, chain.coverage):
its two-way factor against gpusonar.lloyd in isovelocity water (flat and rough surface, a bottom), against Bellhop in the
stage-2 study's refracting waters, its levels against buildspec.budget, its detection probability against the detector's
own helper, the summary against a direct evaluation of its grid, the refresh rule, "could I have seen it", the two chain
engines printing the same member with every other member unchanged, and the tool as a program."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import buildspec as bs
from gpusonar import coverage, live, lloyd
from gpusonar.live import LiveChain
from gpusonar.sim import make_pose, run_scenario
from gpusonar.sonar import SonarModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_multipath_depth as T  # noqa: E402

core = gs.core
ROOT = Path(__file__).resolve().parents[2]
SPEC = bs.load("popoto_face_1x32")
D = bs.derive(SPEC)
SONAR = {"f_centre": float(D["centre_hz"]), "bandwidth": float(D["band_hz"][1] - D["band_hz"][0]), "pulse": float(D["pulse_s"])}
CLASSES = coverage.classes_of(bs.target_classes_of(SPEC, range_m=12000.0))
CFG = {"classes": CLASSES, "budget": coverage.budget_of(D, 5.0)}
ISO = coverage.water([0.0, 5000.0], [1500.0, 1500.0])
RANGES = np.linspace(1000.0, 13000.0, 25)
SAND = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}


def test_factor_is_lloyds_in_isovelocity_water():
    """Direct path and surface image, straight rays: the two-way factor is gpusonar.lloyd's peak figure, nulls and lobes
    included, for a shallow and a deep sonar and targets from 4 to 300 m."""
    zt = np.array([4.0, 40.0, 150.0, 300.0])
    for own in (30.0, 225.0):
        f = coverage.field(ISO, None, own, zt, RANGES, CFG, SONAR)
        ref = lloyd.two_way(D["band_hz"][0], D["band_hz"][1], own, zt[:, None], RANGES[None, :])["peak_db"]
        assert np.max(np.abs(f["factor_db"] - ref)) < 0.3 and np.median(np.abs(f["factor_db"] - ref)) < 0.1
        assert f["direct"].all()
    # with the projector 4 m below the array the two legs differ (the face build's lever arm)
    f = coverage.field(ISO, None, 30.0, zt, RANGES, CFG, SONAR, projector_below_m=4.0)
    ref = lloyd.two_way(D["band_hz"][0], D["band_hz"][1], 30.0, zt[:, None], RANGES[None, :], projector_below_m=4.0)["peak_db"]
    assert np.max(np.abs(f["factor_db"] - ref)) < 0.6


def test_rough_surface_and_bubbles_lie_between_lloyds_coherent_peak_and_its_energy():
    """Sea state 5 with the apl_1994 bubble law evaluated from sim/surface.py: lloyd's peak leaves the scattered energy
    out and its energy figure counts all of it whenever it arrives; ours adds what is scattered as power under the peak."""
    surf = lloyd.Surface.from_config({"wind_speed": 9.8, "bubble_model": "apl_1994"})
    cfg = dict(CFG, surface={"rms_height_m": surf.height(), "bubble_model": "apl_1994", "wind_speed_m_s": 9.8, "frequency_hz": SONAR["f_centre"]})
    zt = np.array([4.0, 40.0, 150.0])
    f = coverage.field(ISO, None, 225.0, zt, RANGES, cfg, SONAR)["factor_db"]
    ref = lloyd.two_way(D["band_hz"][0], D["band_hz"][1], 225.0, zt[:, None], RANGES[None, :], surface=surf)
    assert np.all(f >= ref["peak_db"] - 0.3) and np.all(f <= np.maximum(ref["energy_db"], ref["peak_db"]) + 3.1)
    assert np.median(np.abs(f - ref["peak_db"])) < 1.0


def test_bottom_reflections_are_the_image_series_with_the_named_sediments_coefficient():
    """100 m of isovelocity water over sand: the one-way sum of powers over the paths with at most two boundary
    reflections is the image series' to the same order (Rayleigh coefficient at each image's grazing angle); the bottom
    by name resolves through configs/sediments.yaml as lloyd does."""
    w = coverage.water([0.0, 100.0], [1500.0, 1500.0])
    cfg = dict(CFG, bottom=SAND, rays={"max_bounces": 2, "max_arrivals": 12, "fan": 1440})
    zt, own = np.array([30.0, 70.0]), 50.0
    got = coverage.field(w, 100.0, own, zt, RANGES, cfg, SONAR)["incoherent_db"]
    _, s = lloyd.one_way([SONAR["f_centre"]], own, zt[:, None], RANGES[None, :], layer=lloyd.Layer(depth=100.0, bottom=SAND, max_order=2))
    h_parts = []
    from gpusonar.sim.propagation import rayleigh_reflection
    for img, ns, nb in lloyd._images(zt[:, None], 100.0, 2):
        r_d, r_j = np.hypot(RANGES[None, :], own - zt[:, None]), np.hypot(RANGES[None, :], own - img)
        grazing = np.arcsin(np.abs(own - img) / r_j)
        h_parts.append((r_d / r_j) ** 2 * np.abs(rayleigh_reflection(grazing, 1500.0, **SAND)) ** (2 * nb))
    assert np.max(np.abs(got - 10.0 * np.log10(sum(h_parts)))) < 0.3
    named = coverage.halfspace({"sediment": "medium_sand"}) if "medium_sand" in open(ROOT / "configs" / "sediments.yaml").read() else None
    if named is not None:
        assert named["speed"] > 1500.0 and coverage.cpp_options(dict(CFG, bottom={"sediment": "medium_sand"}))["bottom_speed"] == pytest.approx(named["speed"])


@pytest.mark.skipif(__import__("gpusonar.sim.bellhop", fromlist=["find_bellhop"]).find_bellhop() is None, reason="Bellhop not available (GPUSONAR_BELLHOP)")
def test_loss_and_shadows_against_bellhop_in_the_stage2_waters():
    """Bellhop (a separate program) as the oracle in refracting water: where it has a path that touches no boundary so
    have we, and the reverse, on nine in ten points of each water; the one-way sum of powers agrees within 3 dB on
    the median point and within 6 dB on four in five (geometric beams against Gaussian ones differ at caustics and
    shadow edges)."""
    from gpusonar.sim.bellhop import OceanEnvironment, run_bellhop
    from test_raytrace_cpp import PROFILES
    ranges = [1000.0, 2000.0, 3000.0, 4500.0, 6000.0, 9000.0, 12000.0]
    for name in ("isothermal", "strong thermocline", "weak thermocline", "no mixed layer"):
        d, c, water, own = PROFILES[name]
        zs = [20.0, 60.0, 120.0, 170.0]
        keep = [i for i, z in enumerate(d) if z < water]
        env = OceanEnvironment(depth=water, ssp_depth=[d[i] for i in keep] + [water], ssp_speed=[c[i] for i in keep] + [float(np.interp(water, d, c))],
                               bottom_speed=SAND["speed"], bottom_density=SAND["density"], bottom_attenuation=SAND["attenuation"])
        arr = run_bellhop(env, SONAR["f_centre"], own, zs, ranges, n_beams=6001, angles=(-45.0, 45.0))
        cfg = dict(CFG, bottom=SAND, rays={"max_bounces": 3, "max_arrivals": 40, "fan": 2880})
        f = coverage.field(coverage.water(d, c), water, own, zs, ranges, cfg, SONAR)
        diff, agree, total = [], 0, 0
        for i in range(len(zs)):
            for j, r in enumerate(ranges):
                a = np.abs(np.asarray(arr.amplitude[i][j]))
                ns, nb = np.asarray(arr.n_surface[i][j]), np.asarray(arr.n_bottom[i][j])
                few = (ns + nb) <= 3
                direct = bool(np.any((ns == 0) & (nb == 0) & (a > 0.0)))
                total += 1
                agree += direct == bool(f["direct"][i, j])
                if few.any() and np.isfinite(f["incoherent_db"][i, j]):
                    slant = np.hypot(r, zs[i] - own)
                    diff.append(f["incoherent_db"][i, j] - 10.0 * np.log10(np.sum(a[few] ** 2) * slant**2))
        diff = np.abs(np.array(diff))
        assert agree >= 0.9 * total, (name, agree, total)
        assert np.median(diff) < 3.0 and np.mean(diff < 6.0) >= 0.8, (name, np.median(diff), np.mean(diff < 6.0))


def record():
    return SonarModel.load("popoto_long_range").make_record(make_pose())


def test_levels_are_the_builds_budget_and_detection_is_the_detectors():
    eq, _ = bs.budget(D, 5.0)
    f = coverage.field(ISO, None, 225.0, [150.0], RANGES, CFG, SONAR)
    assert np.allclose(f["snr_0db_target_db"][0] - f["factor_db"][0], eq.snr(f["slant"][0]), atol=1e-6)      # one row: no rows' gain in either
    snr, pd = coverage.pd_table(record(), {})
    for s in (8.0, 14.0, 16.0, 20.0):
        assert np.interp(s, snr, pd) == pytest.approx(live.detection_probability(s, record(), {}), abs=1e-6)
    assert np.interp(0.5, pd, snr) == pytest.approx(live.budget_threshold_db(record(), {}, pd=0.5), abs=0.3)
    swerling = coverage.pd_table(record(), {"coverage": {"fluctuation": "swerling1"}})[1]
    assert np.interp(25.0, snr, swerling) < np.interp(25.0, snr, pd)


def test_summary_is_its_grid_and_could_have_seen_reads_it():
    """Isovelocity deep water, the face row at 225 m: each class's greatest range is where the worst of its depths
    crosses the stated probability on a direct evaluation of the same field, a shallow ship has its Lloyd nulls as blind
    bands, and the report's member answers "could I have seen it" at a range."""
    table = coverage.pd_table(record(), {})
    s = coverage.summary(ISO, None, 225.0, CFG, SONAR, table, D["window_m"], float(D["projector_m"][2]))
    assert s["profile"] == "supplied" and s["own_depth_m"] == 225 and s["water_depth_m"] is None and s["age_pings"] == 0
    assert len(json.dumps(s)) < 1500
    ranges = np.linspace(D["window_m"][0], D["window_m"][1], 48)
    for c, got in zip(CLASSES, s["classes"]):
        zs = np.linspace(c["depth_m"][0], c["depth_m"][1], 5)
        f = coverage.field(ISO, None, 225.0, zs, ranges, CFG, SONAR, float(D["projector_m"][2]))
        worst = np.interp(f["snr_0db_target_db"] + c["ts_db"], *table).min(axis=0)
        held = np.flatnonzero(worst >= 0.5)
        assert got["max_range_m"] == pytest.approx(ranges[held[-1]], abs=ranges[1] - ranges[0] + 1.0)
        assert got["direct_to_m"] == pytest.approx(ranges[-1], abs=1.0)
        seen = coverage.could_have_seen(s, 5000.0)[c["name"]]
        assert seen == pytest.approx(float(np.interp(5000.0, ranges, worst)), abs=0.25)
    xl = next(c for c in s["classes"] if c["name"] == "xl_auv")
    assert 3000.0 < xl["max_range_m"] < 9000.0 and coverage.could_have_seen(s, 11000.0)["xl_auv"] < 0.1 and coverage.could_have_seen(s, 2000.0)["xl_auv"] > 0.9
    assert coverage.could_have_seen(s, 20000.0)["ship"] is None                       # beyond the window
    # nothing invented: without the budget or the table the member says what is missing
    bare = core.Coverage(coverage.cpp_options({"classes": CLASSES}))
    assert "link budget" in bare.update_numbers(SONAR, 750.0, 12700.0, 225.0, 225.0, 0.0, ISO)
    no_table = core.Coverage(coverage.cpp_options(CFG))
    assert "detection-probability table" in no_table.update_numbers(SONAR, 750.0, 12700.0, 225.0, 225.0, 0.0, ISO)


def test_refreshed_when_something_changed_and_recommends_a_depth():
    """A shallow sonar under a strong thermocline (the stage-2 water): the summary is repeated while nothing moves, made
    again when the depth, the water depth or the profile does; the direct path ends inside the window, and a deeper own
    depth is recommended with what it gains."""
    from test_raytrace_cpp import PROFILES
    d, c, water, own = PROFILES["strong thermocline"]
    w = coverage.water(d, c, rung="built")
    cov = core.Coverage(coverage.cpp_options(dict(CFG, bottom=SAND, own_depth_limits_m=[5.0, 500.0])))
    cov.set_pd_table(*coverage.pd_table(record(), {}))
    first = json.loads("{" + cov.update_numbers(SONAR, 750.0, 12700.0, 20.0, 24.0, water, w) + "}")["coverage"]
    assert cov.refreshed() and first["age_pings"] == 0 and first["profile"] == "built" and first["water_depth_m"] == 200
    print(f"\ncoverage refresh, 3 classes, 10 own depths, 200 m of water with a bottom: {cov.seconds() * 1e3:.0f} ms")
    again = json.loads("{" + cov.update_numbers(SONAR, 750.0, 12700.0, 22.0, 26.0, water, w) + "}")["coverage"]
    assert not cov.refreshed() and again["age_pings"] == 1 and {k: v for k, v in again.items() if k != "age_pings"} == {k: v for k, v in first.items() if k != "age_pings"}
    cov.update_numbers(SONAR, 750.0, 12700.0, 27.0, 31.0, water, w)
    assert cov.refreshed()                                                           # 7 m deeper
    cov.update_numbers(SONAR, 750.0, 12700.0, 27.0, 31.0, water + 15.0, w)
    assert cov.refreshed()
    moved = coverage.water(d, [v + (1.0 if z > 100.0 else 0.0) for z, v in zip(d, c)], rung="built")
    cov.update_numbers(SONAR, 750.0, 12700.0, 27.0, 31.0, water + 15.0, moved)
    assert cov.refreshed()
    sub = next(k for k in first["classes"] if k["name"] == "large_submerged")
    assert sub["direct_to_m"] < 6000                                                 # the shadow of the thermocline
    assert first["recommend"]["own_depth_m"] <= 200.0 - 10.0 - 4.0 and first["recommend"]["gain_m"] >= 0
    assert cov.seen(0, 3000.0) == pytest.approx(coverage.could_have_seen(first, 3000.0)[first["classes"][0]["name"]], abs=0.3)


def strip(report):
    out = copy.deepcopy(report)
    out.pop("processing_seconds", None)
    out.pop("coverage", None)
    return out


def test_both_engines_print_the_same_member_and_nothing_else_changes():
    records = run_scenario(T.chain_scenario(6000.0, 15.0, pings=3)).records
    # Changed with the owner's decision that the water depth and the bottom are required inputs of `chain.coverage`: this
    # test gave neither (CFG), which a chain now refuses. The site here: 1000 m over sand; the records carry no water depth.
    SITED = dict(CFG, water_depth_m=1000.0, bottom=SAND)
    base = {"bearings_deg": [-60.0, 60.0, 0.5], "backend": "host"}
    got = {}
    for engine in ("cpp", "python"):
        with LiveChain(dict(base, engine=engine)) as chain:
            plain = chain.run([r.copy() for r in records])
        with pytest.raises(ValueError, match="coverage.water_depth_m and coverage.bottom"):
            LiveChain(dict(base, engine=engine, coverage=CFG))                       # a chain's coverage needs its site
        with LiveChain(dict(base, engine=engine, coverage=SITED)) as chain:
            got[engine] = chain.run([r.copy() for r in records])
        for a, b in zip(plain, got[engine]):
            assert "coverage" not in a and strip(a) == strip(b), engine              # detections and tracks bit for bit
        assert [r["coverage"]["age_pings"] for r in got[engine]] == [0, 1, 2]        # made once: nothing moved
        c = got[engine][0]["coverage"]
        assert c["water_depth_m"] == 1000.0 and c["water_depth_from"] == "site"       # the configured depth: the ping carried none
        assert c["own_depth_m"] == pytest.approx(225.0, abs=0.5) and c["profile"] == "none" and [k["name"] for k in c["classes"]] == [k["name"] for k in CLASSES]
        assert c["ranges_m"][0] >= 5500 and c["ranges_m"][-1] <= 6500                # the ping's own window
    assert [r["coverage"] for r in got["cpp"]] == [r["coverage"] for r in got["python"]]
    o = live.cpp_chain_options(dict(base, coverage=SITED))
    assert o["coverage"]["classes"].startswith("ship:25.0:2.0:6.0;") and "coverage" not in live.cpp_chain_options(base)
    with pytest.raises(ValueError):
        coverage.options({"threshold_db": 13.0})                                     # there is no typed threshold to give


def test_the_tool_runs_as_a_program(tmp_path):
    out = tmp_path / "coverage.json"
    fig = tmp_path / "coverage.png"
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "coverage_map.py"), "--build", "popoto_face_1x32", "--environment", "deep_no_bottom_return", "--own-depth", "225",
                        "--profile", "prior", "--ensemble=-0.05,0.017", "--extent", "100", "--json", str(out), "--figure", str(fig), "--chain-config"],
                       capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONPATH=str(ROOT / "python")))
    assert p.returncode == 0, p.stderr[-2000:]
    R = json.loads(out.read_text())
    assert R["profile_rung"] == "local" and R["ensemble_members"] >= 3 and fig.stat().st_size > 10000
    assert all("max_range_ensemble_m" in c for c in R["summary"]["classes"]) and '"coverage"' in p.stdout
    grid = R["grid"]
    assert np.array(grid["pd"]["ship"]).shape == (len(grid["target_depths_m"]), len(grid["ranges_m"]))


def test_volume_reverberation_in_cpp_coverage_matches_python_reference():
    """sonar-6jca (item 5): C++ `coverage_reverberation_db` and `Coverage` match Python `reverb_budget.level_db`,
    `coverage.volume_reverberation_db`, and `SonarEquation(volume_scattering_db_m3=...)` for both discrete SST volume
    layers (`{model: volume, layer: [top, bottom], sv_db}`) and uniform water-column scattering (`volume_scattering_db_m3`)."""
    from gpusonar import reverb_budget as rb
    from gpusonar.sim.propagation import ImageSourceProvider
    from gpusonar.sonar_equation import SonarEquation

    ranges = np.array([1000.0, 1500.0, 2200.0, 3000.0, 4000.0])
    delays = 2.0 * ranges / 1500.0
    psi, band, fc, alpha_km = 0.1, 2000.0, 5000.0, 0.32
    sonar_dict = {"f_centre": fc, "bandwidth": band, "pulse": 1.0}
    w100 = coverage.water([0.0, 100.0], [1500.0, 1500.0])

    # 1. Discrete SST volume layer in free-field (no boundary reflections) and over a SAND waveguide.
    layer_item = {"model": "volume", "layer": [20.0, 40.0], "sv_db": -72.0}
    done, law = rb.item_law(layer_item, fc, 1500.0)
    for order, surf_c, bot in ((1, 0.0, None), (2, -1.0, SAND)):
        cfg = {"reverberation": {"items": [layer_item], "frequency_hz": fc, "max_bounces": order},
               "surface": {"coefficient": surf_c}, "bottom": bot, "rays": {"fan": 1440},
               "budget": {"absorption_db_per_km": alpha_km}}
        cpp_lv = np.asarray(core.coverage_reverberation_db(w100, 100.0, 10.0, 10.0, list(delays), coverage.cpp_options(cfg), sonar_dict, psi))
        prov = ImageSourceProvider(1500.0, surface_z=0.0, bottom_z=100.0 if bot else None, bottom=bot, max_order=order, surface_coefficient=surf_c)
        py_lv = rb.level_db(prov, np.array([0.0, 0.0, 10.0]), [(done["boundary_z"], law)], delays, band, psi, alpha_km / 1000.0)
        assert np.max(np.abs(cpp_lv - py_lv)) < 0.3, (order, cpp_lv - py_lv)

    # 2. Uniform water-column volume scattering in deep water against `coverage.volume_reverberation_db` and `SonarEquation`.
    sv_db = -78.0
    deep_cfg = {"reverberation": {"volume_scattering_db_m3": sv_db, "max_bounces": 1},
                "surface": {"coefficient": 0.0}, "budget": {"absorption_db_per_km": 0.0}}
    r_near = np.array([200.0, 400.0])   # inside own_depth=500 m -> full sphere of solid angle 2 * psi
    cpp_deep = np.asarray(core.coverage_reverberation_db(ISO, 0.0, 500.0, 500.0, list(2.0 * r_near / 1500.0),
                                                         coverage.cpp_options(deep_cfg), sonar_dict, psi))
    py_deep = coverage.volume_reverberation_db(None, 500.0, 2.0 * r_near / 1500.0, sv_db, sonar_dict, psi,
                                               sound_speed=1500.0, surface_coefficient=0.0)
    assert np.max(np.abs(cpp_deep - py_deep)) < 0.15, cpp_deep - py_deep
    # Alias `volume_scattering_strength_db` produces bit-identical options and levels.
    alias_cfg = {"reverberation": {"volume_scattering_strength_db": sv_db, "max_bounces": 1},
                 "surface": {"coefficient": 0.0}, "budget": {"absorption_db_per_km": 0.0}}
    assert coverage.cpp_options(alias_cfg) == coverage.cpp_options(deep_cfg)
    # Match SonarEquation(volume_scattering_db_m3=sv_db) for 1 omnidirectional element (AG=0 dB -> psi=2*pi, solid angle 4*pi).
    eq = SonarEquation(200.0, fc, band, 1.0, 1, 45.0, absorption_model="none", array_gain_db=0.0, volume_scattering_db_m3=sv_db)
    c_eq = float(gs.acoustics.sound_speed(eq.temperature, eq.salinity, eq.depth))
    cpp_omni = np.asarray(core.coverage_reverberation_db(coverage.water([0.0, 5000.0], [c_eq, c_eq]), 0.0, 500.0, 500.0,
                                                         list(2.0 * r_near / c_eq), coverage.cpp_options(deep_cfg), sonar_dict, 2.0 * np.pi))
    assert np.max(np.abs((200.0 + cpp_omni) - eq.reverberation_level(r_near))) < 0.15

    # 3. Shallow waveguide uniform column (`water_depth=100 m`, free-field boundaries) and `Coverage.summary` end-to-end.
    wg_cfg = {"reverberation": {"volume_scattering_db_m3": -70.0, "max_bounces": 1, "beam_integral_deg": 10.0},
              "surface": {"coefficient": 0.0}, "classes": CLASSES, "budget": CFG["budget"]}
    cpp_wg = np.asarray(core.coverage_reverberation_db(w100, 100.0, 50.0, 50.0, list(delays), coverage.cpp_options(wg_cfg), sonar_dict, np.radians(10.0)))
    py_wg = coverage.volume_reverberation_db(100.0, 50.0, delays, -70.0, sonar_dict, np.radians(10.0),
                                             absorption_db_per_km=CFG["budget"]["absorption_db_per_km"], surface_coefficient=0.0)
    assert np.max(np.abs(cpp_wg - py_wg)) < 0.25, cpp_wg - py_wg
    table = coverage.pd_table(record(), {})
    s_vol = coverage.summary(w100, 100.0, 50.0, dict(wg_cfg, bottom=SAND), SONAR, table, D["window_m"])
    s_off = coverage.summary(w100, 100.0, 50.0, dict(CFG, bottom=SAND), SONAR, table, D["window_m"])
    assert s_vol["reverberation"] == "included"
    xl_vol = next(c for c in s_vol["classes"] if c["name"] == "xl_auv")
    xl_off = next(c for c in s_off["classes"] if c["name"] == "xl_auv")
    assert xl_vol["max_range_m"] < xl_off["max_range_m"] and xl_vol["limited_by"] == "reverberation"


def test_k_distribution_threshold_inflation_and_rayleigh_default():
    """sonar-6jca (item 4): opt-in `k_shape` inflates reverberation threshold by Abraham & Lyons (2002) eq. (7) / D-196
    (1.685 dB at shape 10, 2.694 dB at shape 5 at Pfa=1e-6), while default `None` / `inf` stays bit-identical."""
    from gpusonar.sonar_equation import SonarEquation, k_threshold_inflation_db

    assert k_threshold_inflation_db(None) == 0.0 and k_threshold_inflation_db(float("inf")) == 0.0
    assert k_threshold_inflation_db(10.0) == pytest.approx(1.685, abs=0.001)
    assert k_threshold_inflation_db(5.0) == pytest.approx(2.694, abs=0.001)
    assert k_threshold_inflation_db(1.0) > k_threshold_inflation_db(5.0) > k_threshold_inflation_db(50.0) > 0.0
    for bad in (0.0, -2.0, float("nan"), True):
        with pytest.raises(ValueError):
            k_threshold_inflation_db(bad)

    # SonarEquation: Rayleigh default bit-identical; reverberation-dominated SNR drops by exact K inflation; noise-only unchanged.
    ranges = np.array([1000.0, 3000.0])
    base = SonarEquation(200.0, 5000.0, 2000.0, 1.0, 32, -40.0, volume_scattering_db_m3=-70.0)
    k5 = SonarEquation(200.0, 5000.0, 2000.0, 1.0, 32, -40.0, volume_scattering_db_m3=-70.0, k_shape=5.0)
    kinf = SonarEquation(200.0, 5000.0, 2000.0, 1.0, 32, -40.0, volume_scattering_db_m3=-70.0, k_shape=float("inf"))
    assert np.array_equal(kinf.snr(ranges), base.snr(ranges))
    assert np.allclose(base.snr(ranges) - k5.snr(ranges), k_threshold_inflation_db(5.0), atol=1e-3)
    assert k5.detection_range(10.0) == pytest.approx(base.detection_range(10.0 + k_threshold_inflation_db(5.0)), rel=1e-4)
    noise_only_k = SonarEquation(200.0, 5000.0, 2000.0, 1.0, 32, 50.0, k_shape=5.0)
    noise_only_r = SonarEquation(200.0, 5000.0, 2000.0, 1.0, 32, 50.0)
    assert np.array_equal(noise_only_k.snr(ranges), noise_only_r.snr(ranges))

    # C++ Coverage & field: default leaves options & SNR bit-identical; k_shape=5 drops reverberation-dominated SNR by 2.694 dB.
    w100 = coverage.water([0.0, 100.0], [1500.0, 1500.0])
    quiet_budget = dict(CFG["budget"], noise_spectrum_db=-40.0)
    rev_base = dict(CFG, budget=quiet_budget, bottom=SAND,
                    reverberation={"items": [{"mu_db": -27.0}], "frequency_hz": SONAR["f_centre"], "beam_integral_deg": 5.0})
    rev_k5 = dict(rev_base, reverberation=dict(rev_base["reverberation"], k_shape=5.0))
    f_ray = coverage.field(w100, 100.0, 50.0, [50.0], [2000.0, 4000.0], rev_base, SONAR)
    f_k5 = coverage.field(w100, 100.0, 50.0, [50.0], [2000.0, 4000.0], rev_k5, SONAR)
    assert np.allclose(f_ray["snr_0db_target_db"] - f_k5["snr_0db_target_db"], k_threshold_inflation_db(5.0), atol=1e-3)
    table = coverage.pd_table(record(), {})
    s_ray = coverage.summary(w100, 100.0, 50.0, rev_base, SONAR, table, D["window_m"])
    s_k5 = coverage.summary(w100, 100.0, 50.0, rev_k5, SONAR, table, D["window_m"])
    assert "k_shape" not in s_ray and s_k5["k_shape"] == 5.0 and s_k5["k_threshold_inflation_db"] == pytest.approx(2.694, abs=0.002)
    xl_ray = next(c for c in s_ray["classes"] if c["name"] == "xl_auv")
    xl_k5 = next(c for c in s_k5["classes"] if c["name"] == "xl_auv")
    assert xl_k5["max_range_m"] < xl_ray["max_range_m"]


def test_parallel_candidate_own_depths_are_bit_identical_to_serial():
    """sonar-6jca (item 2): multi-threaded candidate own-depth and ensemble evaluation (`workers > 1`) in Python
    `coverage.evaluate_own_depths` and C++ `core.Coverage` matches `workers=1` bit for bit."""
    from test_raytrace_cpp import PROFILES

    d, c, water_d, _ = PROFILES["strong thermocline"]
    ens = [[v - 0.8 for v in c], [v + 0.8 for v in c]]
    w = coverage.water(d, c, rung="built", ensemble=ens)
    own_list = [15.0, 40.0, 90.0, 150.0]
    f1 = coverage.evaluate_own_depths(w, water_d, own_list, [20.0, 80.0], RANGES, dict(CFG, bottom=SAND), SONAR, workers=1)
    f4 = coverage.evaluate_own_depths(w, water_d, own_list, [20.0, 80.0], RANGES, dict(CFG, bottom=SAND), SONAR, workers=4)
    for a, b in zip(f1, f4):
        for key in a:
            assert np.array_equal(a[key], b[key]), key
    table = coverage.pd_table(record(), {})
    s1 = coverage.summary(w, water_d, 20.0, dict(CFG, bottom=SAND, workers=1), SONAR, table, D["window_m"], 4.0)
    s4 = coverage.summary(w, water_d, 20.0, dict(CFG, bottom=SAND, workers=4), SONAR, table, D["window_m"], 4.0)
    assert {k: v for k, v in s1.items() if k != "seconds"} == {k: v for k, v in s4.items() if k != "seconds"}
