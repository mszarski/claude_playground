"""Wind twins of the long-range eigenray scenes (sonar-h8wx; the owner, 2026-12-08: wind is additive).

The 24 shipped long-range `eigenray` scenes reflect their eigenrays from a flat, lossless surface by a stated override and
stay so, as controls. Seven of them have a `<base>_wind` twin that differs only by dropping that override, so its
surface bounces take the site's wind (D-351's default `time_spread.surface`). Held here, cheaply (no record is
synthesised: a full twin ping is about 30 times slower than its base on a CPU):
  - a twin is its base minus the override, nothing else;
  - the base keeps its flat surface (the control), the twin carries the site's wind on its paths and as time_spread;
  - on the scene's own provider, one way to the first scene point, the twin's coherent surface-path intensity is LOWER
    than the base's, the paths without a surface bounce are unchanged, and the total with the incoherent taps stays
    within 1 dB (the wind moves surface energy into the tail behind each arrival; measured 0.15 to 9.98 dB coherent,
    -0.63 to +0.30 dB total over the 24, docs/benchmarks/eigenray_wind_h8wx.json)."""

import copy
import importlib.util
import warnings
from pathlib import Path

import pytest

from gpusonar.config import list_configs, load_scenario_config

ROOT = Path(__file__).resolve().parents[2]
TWINS = ("flank_12km", "flank_env_deep_silt_1000m", "flank_env_gravel_30m", "flank_env_summer_mud_60m",
         "flank_env_winter_sand_200m", "flank_patrol", "flank_12km_ocean_front")


def _tool():
    spec = importlib.util.spec_from_file_location("eigenray_wind_paths", ROOT / "tools" / "eigenray_wind_paths.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_twins_are_shipped_and_only_these():
    names = set(list_configs("scenarios"))
    assert {f"{b}_wind" for b in TWINS} <= names
    assert {n for n in names if n.endswith("_wind")} == {f"{b}_wind" for b in TWINS}


@pytest.mark.parametrize("base", TWINS)
def test_a_twin_is_its_base_without_the_flat_surface_override(base):
    a = load_scenario_config(base, expand=False)
    b = load_scenario_config(f"{base}_wind", expand=False)
    assert a["propagation"]["wind_speed"] == 0.0 and "propagation.wind_speed" in a["environment_overrides"]   # the control
    assert "wind_speed" not in b["propagation"] and "propagation.wind_speed" not in (b.get("environment_overrides") or {})
    assert b["name"] == f"{base}_wind"
    assert dict(b, name=base) == _tool().windy(a)
    text = (ROOT / "configs" / "scenarios" / f"{base}_wind.yaml").read_text()
    assert text.startswith(f"# WIND TWIN of `{base}`") and "control" in text.split("name:")[0]


@pytest.mark.parametrize("base", TWINS)
def test_the_twin_carries_the_sites_wind_and_the_base_does_not(base):
    from gpusonar import environment
    for name, windy in ((base, False), (f"{base}_wind", True)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = environment.expand_scenario(copy.deepcopy(load_scenario_config(name, expand=False)))
        wind = float(environment.resolve(load_scenario_config(name, expand=False)["environment"])["wind_speed"])
        assert wind > 0.0, name
        if windy:
            assert cfg["propagation"]["wind_speed"] == wind and cfg["time_spread"]["surface"] == {"wind_speed": wind}, name
        else:
            assert not float(cfg["propagation"].get("wind_speed") or 0.0) and not (cfg.get("time_spread") or {}).get("surface"), name


@pytest.mark.parametrize("base", TWINS)
def test_the_wind_lowers_the_coherent_surface_paths_and_keeps_the_rest(base):
    pytest.importorskip("gpusonar._gpusonar")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _tool().compare(base)
    d = r["delta_db"]
    assert r["before"]["site_wind_on_paths_m_s"] == 0.0 and r["after"]["site_wind_on_paths_m_s"] > 0.0
    assert r["before"]["surface_arrivals"] > 0
    assert d["surface_coherent_db"] < -0.1, d             # right sign: the rough surface takes coherent energy away
    assert d["coherent_db"] <= 0.0, d
    assert abs(d["no_surface_db"]) < 1e-6, d               # paths that never meet the surface do not move
    assert abs(d["all_db"]) < 1.0, d                       # the rest arrives as the incoherent tail


# --- tools/flank_12km_study.py: the eigenray cases run without Bellhop, and --wind is opt-in --------------------------

def _study(monkeypatch):
    spec = importlib.util.spec_from_file_location("flank_12km_study_h8wx", ROOT / "tools" / "flank_12km_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "find_bellhop", lambda *a, **k: None)              # no Bellhop on this machine
    seen = []

    def fake_measure(cfg, rows, engine="cpp"):
        seen.append(copy.deepcopy(cfg))
        return {"rows": rows, "pings": 6, "pings_detected": 0, "median_snr_db": None, "track_confirmed_at_ping": None,
                "track_on_ship": [], "track_kinds": {}}
    monkeypatch.setattr(mod, "measure", fake_measure)
    return mod, seen


def test_the_12km_study_runs_its_eigenray_cases_without_bellhop(monkeypatch):
    # sonar-h8wx: the scenes run `paths: own` (D-361, D-379); the tool used to skip every eigenray case when Bellhop was
    # not found. Simulation is replaced by a stub: only which cases are built is checked.
    mod, seen = _study(monkeypatch)
    assert mod.main(["--rows", "1", "--no-write"]) == 0
    eig = [c for c in seen if c.get("fidelity") == "eigenray"]
    assert [c["name"] for c in eig][:12] == list(mod.REAL_SITES)                                             # the real sites lead
    assert [c["name"] for c in eig][12:] == ["flank_12km_summer_profile", "flank_12km_winter_profile",       # then illustrative profiles
                                       "flank_env_deep_silt_1000m", "flank_env_gravel_30m", "flank_env_summer_mud_60m",
                                       "flank_env_winter_sand_200m",                                         # no `_wind` twin among the sites
                                       "flank_12km"]                                                         # the constant-speed control
    assert all(c["propagation"]["wind_speed"] == 0.0 for c in eig)                  # the default: the shipped flat surface
    assert not mod.eigenray_runs({"propagation": {"paths": "bellhop"}})             # a case that asks for Bellhop still needs it
    assert mod.eigenray_runs({"propagation": {"paths": "own"}}) and mod.eigenray_runs({"propagation": {}})


def test_the_12km_study_puts_the_sites_wind_on_its_eigenray_cases_only_with_wind(monkeypatch):
    mod, seen = _study(monkeypatch)
    assert mod.main(["--rows", "1", "--no-write", "--wind"]) == 0
    eig = [c for c in seen if c.get("fidelity") == "eigenray"]
    assert len(eig) == 19
    for c in eig:
        assert "wind_speed" not in c["propagation"] and "propagation.wind_speed" not in (c.get("environment_overrides") or {}), c["name"]
    from gpusonar import environment
    for c in eig:                                                                    # as run_scenario reads it: the site's wind on
        again = environment.expand_scenario(copy.deepcopy(c))
        assert again["propagation"]["wind_speed"] > 0.0 and again["time_spread"]["surface"]["wind_speed"] > 0.0, c["name"]
    twin = load_scenario_config("flank_12km_wind")                                   # the 12 km case reads as the shipped twin
    again = environment.expand_scenario(copy.deepcopy(eig[-1]))
    assert (again["propagation"], again["time_spread"]) == (twin["propagation"], twin["time_spread"])


def test_the_12km_study_lists_varying_profiles_first_worst_first_and_the_control_after():
    spec = importlib.util.spec_from_file_location("flank_12km_study_order", ROOT / "tools" / "flank_12km_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = lambda n, snr: {"pings": 6, "pings_detected": n, "median_snr_db": snr}                        # noqa: E731
    cases = {mod.CONTROL_LABEL: {"1": res(6, 27.0)}, "flank_12km: 100 m isovelocity over sand, image-source paths": {"1": res(6, 20.0)},
             "flank_12km_summer_profile: 100 m over sand, depth-varying profile, own paths": {"1": res(2, 9.0)},
             "flank_12km_winter_profile: 100 m over sand, depth-varying profile, own paths": {"1": res(6, 30.0)},
             "flank_env_summer_mud_60m at 12 km, Bellhop": {"1": res(0, None)},
             "flank_12km_woa_boston_mass_bay_summer: WOA23 site, own paths": {"1": res(6, 31.0)}}
    rows = mod.worst_first(cases)
    assert [r["role"] for r in rows] == ["real site (WOA23)", "varying profile (illustrative)", "varying profile (illustrative)",
                                         "varying profile (shipped site scene)", "constant speed (control)", "image-source paths (straight rays; reference)"]
    assert [r["case"].split(" ")[0] for r in rows[1:3]] == ["flank_12km_summer_profile:", "flank_12km_winter_profile:"]   # worst first


def test_the_12km_study_runs_one_group_alone(monkeypatch):
    mod, seen = _study(monkeypatch)
    assert mod.main(["--rows", "1", "--no-write", "--group", "real_sites"]) == 0
    assert [c["name"] for c in seen] == list(mod.REAL_SITES)                       # no control, no image-source reference
