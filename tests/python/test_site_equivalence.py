"""Equivalence across families (sonar-kvjc; the owner, 2026-12-04: "Equivalence across families ... no thermocline for
FLS, no bottom type support in certain scenarios ... sea surface support for weather ... and even mesh support").

The rule held here: a site value (an `environment` key) or a scenario option is honoured at the scenario's tier, or it is
refused, or it is said loudly (gpusonar.environment.SiteNotSimulatedWarning, once per scenario and key, the key named);
it is never dropped without a word. A shipped scene's records do not move in this package: what would move them is
opt-in behind a named key (docs/SYSTEM_SUMMARY.md, D-351 as proposed).

Pure Python: apply_to_scenario needs no compiled module for these cases (no sonar is passed where none is needed)."""

import warnings

import pytest

from gpusonar import environment

PROFILE = {"depth_m": [0.0, 12.0, 18.0, 60.0], "speed_m_s": [1505.0, 1505.0, 1495.0, 1495.0]}


def _apply(cfg, env_in, sonar=None):
    env = environment.resolve(env_in, strict=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = environment.apply_to_scenario(cfg, env, sonar)
    said = [w for w in caught if issubclass(w.category, environment.SiteNotSimulatedWarning)]
    return out, said


def _site(**extra):
    return {"name": "t", "water_depth_m": 60.0, "bottom": "medium_sand", "reference_depth_m": 10.0, **extra}


# --- finding 1: a depth profile under a tier with one sound speed ---------------------------------------------------

@pytest.mark.parametrize("tier", ["free_field", "image_source", "sediment"])
def test_a_depth_profile_under_a_one_speed_tier_is_said(tier):
    out, said = _apply({"name": "s", "fidelity": tier}, _site(profile=PROFILE))
    assert [str(w.message) for w in said if "environment.profile" in str(w.message)], tier
    assert "environment.profile" in out["_environment_unused"]
    assert "fidelity: refracted" in str(said[0].message) or any("fidelity: refracted" in str(w.message) for w in said)


def test_a_depth_profile_under_the_refracted_tier_is_not_said():
    out, said = _apply({"name": "s", "fidelity": "refracted"}, _site(profile=PROFILE))
    assert not [w for w in said if "environment.profile" in str(w.message)]
    assert "environment.profile" not in out.get("_environment_unused", [])
    assert out["propagation"]["profile"]["speed"][0] == 1505.0


def test_an_isovelocity_profile_is_not_said():
    flat = {"depth_m": [0.0, 60.0], "speed_m_s": [1500.0, 1500.0]}
    _out, said = _apply({"name": "s", "fidelity": "image_source"}, _site(profile=flat))
    assert not [w for w in said if "environment.profile" in str(w.message)]


def test_a_stated_drop_is_not_said_and_is_listed_as_stated():
    cfg = {"name": "s", "fidelity": "image_source",
           "environment_overrides": {"environment.profile": "one speed on purpose: the comparison case of a refracted scene"}}
    out, said = _apply(cfg, _site(profile=PROFILE))
    assert not [w for w in said if "environment.profile" in str(w.message)]
    assert out["_environment_stated"] == ["environment.profile"] and "_environment_unused" not in out


# --- finding 3: free_field drops a site bed -------------------------------------------------------------------------

def test_free_field_with_a_site_bed_says_the_bed_is_not_in_its_paths():
    out, said = _apply({"name": "s", "fidelity": "free_field"}, _site())
    assert any("environment.water_depth_m" in str(w.message) and "fidelity: image_source" in str(w.message) for w in said)
    assert out["_environment_unused"] == ["environment.water_depth_m"]


def test_free_field_without_a_bed_is_not_said():
    out, said = _apply({"name": "s", "fidelity": "free_field"}, {"name": "t", "reference_depth_m": 10.0})
    assert not said and "_environment_unused" not in out


def test_image_source_with_the_bed_is_not_said_about_the_bed():
    out, said = _apply({"name": "s", "fidelity": "image_source"}, _site())
    assert not [w for w in said if "environment.water_depth_m" in str(w.message)]
    assert out["propagation"]["bottom_z"] == 60.0


# --- finding 6: the sediment tier with penetration constant ---------------------------------------------------------

def test_sediment_constant_penetration_says_the_site_bottom_is_not_used():
    cfg = {"name": "s", "fidelity": "sediment", "propagation": {"sediment_speed": 1700.0, "interface_z": 60.0}}
    out, said = _apply(cfg, _site())
    assert any("environment.bottom" in str(w.message) and "penetration" in str(w.message) for w in said)
    assert "environment.bottom" in out["_environment_unused"]


def test_sediment_fluid_penetration_takes_the_site_bottom_without_a_word():
    cfg = {"name": "s", "fidelity": "sediment", "propagation": {"sediment_speed": 1700.0, "interface_z": 60.0, "penetration": "fluid"}}
    out, said = _apply(cfg, _site())
    assert not [w for w in said if "environment.bottom" in str(w.message)]
    assert out["propagation"]["bottom"] == {"sediment": "medium_sand"}


# --- finding 2: wind and sea state on the image_source paths (opt-in `propagation.wind_speed`) ----------------------

def _engines():
    from gpusonar.sim import engine as sim_engine
    out = ["numpy"]
    try:
        sim_engine.resolve("cpp")
        out.append("cpp")
    except Exception:                                   # noqa: BLE001 (a module without the C++ simulator)
        pass
    return out


def _bounces(engine, **kw):
    import numpy as np
    from gpusonar.sim.propagation import ImageSourceProvider
    prov = ImageSourceProvider(1500.0, surface_z=0.0, bottom_z=40.0, bottom={"sediment": "medium_sand"}, max_order=3,
                               engine=engine, frequency=120.0e+3, **kw)
    pts = np.array([[150.0, 0.0, 25.0], [400.0, 30.0, 12.0], [60.0, -5.0, 35.0]])
    return prov.eigenrays(np.array([0.0, 0.0, 8.0]), pts)


@pytest.mark.parametrize("wind", [3.0, 7.0])
def test_image_source_wind_speed_takes_the_eigenray_tiers_coherent_loss_per_surface_bounce(wind):
    import numpy as np
    from gpusonar import acoustics
    for engine in _engines():
        flat, rough = _bounces(engine), _bounces(engine, wind_speed=wind)
        grazing = np.arcsin(np.clip(np.abs(flat.launch[..., 2]), 0.0, 1.0))
        want = flat.amplitude * acoustics.surface_coherent_reflection(grazing, wind, 120.0e+3, 1500.0) ** flat.n_surface
        np.testing.assert_allclose(rough.amplitude, want, rtol=1e-12, atol=0.0)
        assert np.array_equal(rough.delay, flat.delay) and np.array_equal(rough.n_surface, flat.n_surface)
        no_surface = flat.n_surface == 0
        assert np.array_equal(rough.amplitude[no_surface], flat.amplitude[no_surface])   # bottom-only paths: untouched
        assert np.all(np.abs(rough.amplitude[~no_surface]) < np.abs(flat.amplitude[~no_surface]))


def test_image_source_wind_speed_is_the_same_on_both_engines():
    import numpy as np
    engines = _engines()
    if "cpp" not in engines:
        pytest.skip("the C++ simulator is not in the loaded module")
    a, b = _bounces("numpy", wind_speed=6.0), _bounces("cpp", wind_speed=6.0)
    np.testing.assert_allclose(b.amplitude, a.amplitude, rtol=1e-12, atol=1e-18)


def test_image_source_wind_speed_zero_or_absent_is_the_flat_surface_bit_for_bit():
    import numpy as np
    for engine in _engines():
        assert np.array_equal(_bounces(engine, wind_speed=0.0).amplitude, _bounces(engine).amplitude)


def test_image_source_wind_speed_is_refused_where_it_cannot_be_applied():
    from gpusonar.sim.propagation import ImageSourceProvider
    with pytest.raises(ValueError, match="needs `frequency`"):
        ImageSourceProvider(1500.0, bottom_z=40.0, bottom={"sediment": "medium_sand"}, wind_speed=5.0)
    with pytest.raises(ValueError, match="bottom_slope"):
        ImageSourceProvider(1500.0, bottom_z=40.0, bottom={"sediment": "medium_sand"}, wind_speed=5.0, frequency=1.0e+4,
                            bottom_slope=[0.05, 0.0])
    with pytest.raises(ValueError, match="wind speed"):
        ImageSourceProvider(1500.0, wind_speed=-1.0, frequency=1.0e+4)


def test_time_spread_takes_over_the_image_source_coherent_loss_without_counting_it_twice():
    from gpusonar.sim import timespread
    from gpusonar.sim.propagation import ImageSourceProvider
    prov = ImageSourceProvider(1500.0, bottom_z=40.0, bottom={"sediment": "medium_sand"}, wind_speed=6.0, frequency=1.0e+4, max_order=1)
    wrapped = timespread.wrap(prov, {}, frequency=1.0e+4)
    assert prov.wind_speed == 0.0 and wrapped.surface is not None and wrapped.surface["rms_height"] > 0.0


def test_a_windy_site_puts_its_surface_on_the_image_source_paths_by_default():
    # On by default since the owner's decision of 2026-12-04; energy-aware since sonar-kvjc's step A: the site's wind goes
    # to time_spread.surface (coherent part on the ray, the rest spread after it), not the coherent-only factor.
    windy = _site(wind_speed_m_s=5.0)
    out, said = _apply({"name": "s", "fidelity": "image_source"}, windy)
    assert not said and "wind_speed" not in out["propagation"]
    assert out["time_spread"]["surface"] == {"wind_speed": 5.0} and "time_spread.surface" in out["_environment_filled"]
    # the coherent-only form of before step A, by key
    out, said = _apply({"name": "s", "fidelity": "image_source", "propagation": {"surface_loss": "coherent"}}, windy)
    assert not said and out["propagation"]["wind_speed"] == 5.0 and "time_spread" not in out
    assert "surface_loss" not in out["propagation"]                       # taken out: no provider takes it
    with pytest.raises(ValueError, match="surface_loss"):
        _apply({"name": "s", "fidelity": "image_source", "propagation": {"surface_loss": "lambert"}}, windy)
    out, said = _apply({"name": "s", "fidelity": "image_source", "propagation": {"wind_speed": "site"}}, windy)
    assert not said and out["propagation"]["wind_speed"] == 5.0
    # the opt-out: an explicit null is the flat surface of before, stated, not said
    out, said = _apply({"name": "s", "fidelity": "image_source", "propagation": {"wind_speed": None}}, windy)
    assert not said and out["propagation"]["wind_speed"] is None and "time_spread" not in out
    # a scene's own time_spread.surface is kept as it is
    out, said = _apply({"name": "s", "fidelity": "image_source", "time_spread": {"surface": True}}, windy)
    assert not said and "wind_speed" not in out["propagation"] and out["time_spread"]["surface"]["wind_speed"] == 5.0
    with pytest.raises(ValueError, match=r"propagation\.wind_speed"):              # a typed wind that is not the site's
        _apply({"name": "s", "fidelity": "image_source", "propagation": {"wind_speed": 9.0}}, windy)
    out, said = _apply({"name": "s", "fidelity": "image_source"}, _site(wind_speed_m_s=0.0))
    assert not said and "time_spread" not in out
    # tilted planes cannot take it (time spreading is refused with them): said
    out, said = _apply({"name": "s", "fidelity": "image_source", "propagation": {"bottom_slope": [0.05, 0.0]}}, windy)
    assert [w for w in said if "propagation.wind_speed" in str(w.message)] and "time_spread" not in out
    # applying twice changes nothing
    once, _ = _apply({"name": "s", "fidelity": "image_source"}, windy)
    twice, _ = _apply({k: v for k, v in once.items() if not k.startswith("_")}, windy)
    assert twice["time_spread"] == once["time_spread"] and twice["propagation"] == once["propagation"]


@pytest.mark.parametrize("tier", ["eigenray", "eigenray3d"])
def test_the_bellhop_tiers_take_the_same_energy_aware_surface(tier):
    windy = _site(wind_speed_m_s=5.0)
    out, _ = _apply({"name": "s", "fidelity": tier}, windy)
    assert out["time_spread"]["surface"] == {"wind_speed": 5.0} and out["propagation"]["wind_speed"] == 5.0
    out, _ = _apply({"name": "s", "fidelity": tier, "propagation": {"surface_loss": "coherent"}}, windy)
    assert "time_spread" not in out and out["propagation"]["wind_speed"] == 5.0          # Bellhop's own factor, as before
    stated = {"name": "s", "fidelity": tier, "propagation": {"wind_speed": 0.0},
              "environment_overrides": {"propagation.wind_speed": "flat eigenrays on purpose"}}
    out, _ = _apply(stated, windy)
    assert "time_spread" not in out and out["propagation"]["wind_speed"] == 0.0
    out, _ = _apply({"name": "s", "fidelity": tier, "propagation": {"wind_speed": None}}, windy)
    assert "time_spread" not in out and "wind_speed" not in out["propagation"]


def test_a_windy_site_on_the_refracted_tier_takes_the_time_spread_surface():
    out, said = _apply({"name": "s", "fidelity": "refracted"}, _site(wind_speed_m_s=5.0, profile=PROFILE))
    assert not said and out["time_spread"]["surface"] == {"wind_speed": 5.0}
    out, said = _apply({"name": "s", "fidelity": "refracted", "propagation": {"surface_loss": "coherent"}},
                       _site(wind_speed_m_s=5.0, profile=PROFILE))
    assert any("propagation.wind_speed" in str(w.message) for w in said) and "time_spread" not in out


# --- finding 4: environment.bubble_model ----------------------------------------------------------------------------

def test_a_site_bubble_law_is_taken_by_time_spread_and_said_without_it():
    bubbly = _site(wind_speed_m_s=8.0, bubble_model="apl_1994")
    out, said = _apply({"name": "s", "fidelity": "image_source", "propagation": {"wind_speed": "site"}}, bubbly)
    assert [str(w.message) for w in said if "environment.bubble_model" in str(w.message) and "time_spread.surface" in str(w.message)]
    assert out["_environment_unused"] == ["environment.bubble_model"]
    for typed in ({"wind_speed": 8.0}, {"bubble_loss_db": "site"}):
        out, said = _apply({"name": "s", "fidelity": "image_source", "time_spread": {"surface": typed}}, bubbly)
        assert not said and out["time_spread"]["surface"]["bubble_loss_db"] == {"model": "apl_1994"}, typed
        assert out["time_spread"]["surface"]["wind_speed"] == 8.0
    out, said = _apply({"name": "s", "fidelity": "image_source", "time_spread": {"surface": True}}, bubbly)
    assert not said and out["time_spread"]["surface"]["bubble_loss_db"] == {"model": "apl_1994"}
    # a scene that repeats the law by hand (flank_12km_deep_sea_state_5) is honoured and not said
    out, said = _apply({"name": "s", "fidelity": "image_source", "time_spread": {"surface": {"bubble_loss_db": {"model": "apl_1994"}}}}, bubbly)
    assert not said
    with pytest.raises(ValueError, match=r"bubble_loss_db"):                          # a typed loss that is not the site's law
        _apply({"name": "s", "fidelity": "image_source", "time_spread": {"surface": {"bubble_loss_db": 3.0}}}, bubbly)
    with pytest.raises(ValueError, match=r"needs environment\.bubble_model"):
        _apply({"name": "s", "fidelity": "image_source", "time_spread": {"surface": {"bubble_loss_db": "site"}}}, _site(wind_speed_m_s=8.0))
    # no surface in the paths: nothing to apply it to, nothing said
    out, said = _apply({"name": "s", "fidelity": "free_field"}, {"name": "t", "wind_speed_m_s": 8.0, "bubble_model": "apl_1994"})
    assert not said


def test_the_site_bubble_law_reaches_the_time_spread_wrapper():
    from gpusonar.sim import timespread
    out, _ = _apply({"name": "s", "fidelity": "image_source", "time_spread": {"surface": True}},
                    _site(wind_speed_m_s=8.0, bubble_model="apl_1994"))
    params = timespread.boundary_parameters(out["time_spread"]["surface"], surface=True, frequency=1.0e+4)
    assert "bubble_loss" in params and float(params["bubble_loss"][1].max()) > 0.0


# --- finding 5: an inline environment bottom's shear and layers under the Bellhop tiers --------------------------

ELASTIC = {"speed": 1800.0, "density": 2.0, "attenuation": 0.5, "shear_speed": 400.0, "shear_attenuation": 1.0}
LAYERED = {"speed": 1800.0, "density": 2.0, "attenuation": 0.5,
           "layers": [{"thickness_m": 2.0, "speed": 1550.0, "density": 1.6, "attenuation": 0.3}]}


@pytest.mark.parametrize("tier", ["eigenray", "eigenray3d"])
def test_an_inline_elastic_or_layered_bottom_reaches_the_bellhop_ocean(tier):
    from gpusonar.sim.bellhop import OceanEnvironment
    out, said = _apply({"name": "s", "fidelity": tier}, _site(bottom=ELASTIC))
    ocean = out["propagation"]["environment"]
    assert ocean["bottom_shear_speed"] == 400.0 and ocean["bottom_shear_attenuation"] == 1.0 and not said
    assert OceanEnvironment(**ocean).bottom_shear_speed == 400.0
    out, _ = _apply({"name": "s", "fidelity": tier}, _site(bottom=LAYERED))
    assert out["propagation"]["environment"]["layers"] == LAYERED["layers"]
    assert OceanEnvironment(**out["propagation"]["environment"]).layers == LAYERED["layers"]


def test_a_fluid_inline_bottom_gives_the_bellhop_ocean_exactly_what_it_did():
    out, _ = _apply({"name": "s", "fidelity": "eigenray"}, _site(bottom={"speed": 1650.0, "density": 1.9, "attenuation": 0.8}))
    assert {k for k in out["propagation"]["environment"] if k.startswith("bottom_") or k == "layers"} == {
        "bottom_speed", "bottom_density", "bottom_attenuation"}


# --- the whole catalogue: no site value is unused at a scene's tier without a word --------------------------------

def _summary_tool():
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    if "system_summary" not in sys.modules:
        spec = importlib.util.spec_from_file_location("system_summary", root / "tools" / "system_summary.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["system_summary"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["system_summary"]


def silent_drops(cfg) -> list:
    """The site values of an expanded scenario (`system_summary.expanded`) that its tier does not simulate and that
    nothing says: an independent reading of each tier's rule, not of apply_to_scenario's code."""
    import numpy as np
    env, tier = cfg["environment"], cfg.get("fidelity", "free_field")
    prop = cfg.get("propagation") or {}
    ocean = prop.get("environment") or {}
    ts_surf = (cfg.get("time_spread") or {}).get("surface")
    said = set(cfg.get("_environment_unused") or []) | set(cfg.get("_environment_stated") or [])
    overrides = set(cfg.get("environment_overrides") or {})
    depth = env.get("site_water_depth", env.get("water_depth"))
    wind = float(env.get("wind_speed") or 0.0)
    bottom = env.get("bottom")
    has_surface = tier in ("image_source", "refracted", "eigenray", "eigenray3d") and prop.get("surface_z", 0.0) is not None
    out = []
    prof = env.get("profile")
    if (prof is not None and env.get("profile_by_range") is None and tier in ("free_field", "image_source", "sediment")
            and np.ptp(prof["speed"]) > 0.0 and "environment.profile" not in said):
        out.append("environment.profile")
    if tier == "free_field" and depth is not None and "environment.water_depth_m" not in said:
        out.append("environment.water_depth_m")
    if (tier == "sediment" and bottom is not None and prop.get("penetration", "constant") == "constant"
            and "environment.bottom" not in said):
        out.append("environment.bottom")
    if wind > 0.0 and has_surface and not ts_surf:
        on_paths = float(prop.get("wind_speed") or 0.0) > 0.0
        opted_out = "wind_speed" in prop and prop["wind_speed"] is None           # the scene's own explicit null
        if not on_paths and not opted_out and "propagation.wind_speed" not in said | overrides:
            out.append("environment.wind_speed_m_s")
    if env.get("bubble_model") and has_surface and not (isinstance(ts_surf, dict) and ts_surf.get("bubble_loss_db") is not None):
        if "environment.bubble_model" not in said:
            out.append("environment.bubble_model")
    if tier in ("eigenray", "eigenray3d") and isinstance(bottom, dict) and "sediment" not in ocean:
        for key, target in (("shear_speed", "bottom_shear_speed"), ("layers", "layers")):
            if bottom.get(key) and ocean.get(target) is None:
                out.append(f"environment.bottom.{key}")
    return out


def test_no_shipped_scenario_leaves_a_site_value_unused_without_a_word():
    S = _summary_tool()
    with S.pure():
        names = S.config.list_configs("scenarios")
    bad = {}
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = S.expanded(name)
        drops = silent_drops(cfg)
        if drops:
            bad[name] = drops
    assert not bad, bad


# sonar-h8wx (the owner, 2026-12-08: "Add wind"): the 24 long-range eigenray scenes that reflected their eigenrays from a
# flat surface by a stated override (`propagation.wind_speed: 0.0` + `environment_overrides`) take the site's wind on
# their surface bounces as every other scene does (D-351's default: time_spread.surface at the site's wind).
WIND_SCENES = ("fjord_static_trial_2row", "fjord_static_trial_3row", "fjord_testauv_trial_1row", "flank_12km", "flank_12km_2row",
               "flank_12km_3row", "flank_12km_doppler", "flank_12km_large_submerged", "flank_12km_large_submerged_tone",
               "flank_12km_ocean_front", "flank_12km_two_ships", "flank_env_deep_silt_1000m", "flank_env_gravel_30m",
               "flank_env_summer_mud_60m", "flank_env_winter_sand_200m", "flank_far_mover", "flank_far_mover_doppler", "flank_patrol",
               "flank_patrol_doppler", "flank_patrol_doppler_tone", "flank_patrol_doppler_underway", "ssp_front_static_trial_2row",
               "ssp_front_testauv_trial_1row", "ssp_thermocline_static_trial_3row")


@pytest.mark.parametrize("name", WIND_SCENES)
def test_the_long_range_eigenray_scenes_take_the_sites_wind_on_their_surface_bounces(name):
    S = _summary_tool()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = S.expanded(name)
    wind = float(cfg["environment"]["wind_speed"])
    assert cfg["fidelity"] == "eigenray" and wind > 0.0, name
    assert "propagation.wind_speed" not in (cfg.get("environment_overrides") or {}), name     # no flat-surface override
    assert cfg["propagation"]["wind_speed"] == wind, name                                     # the site's wind on the paths
    assert cfg["time_spread"]["surface"] == {"wind_speed": wind}, name                         # split coherent / incoherent (D-351)


def test_no_shipped_eigenray_scene_keeps_a_flat_surface_against_its_sites_wind():
    S = _summary_tool()
    with S.pure():
        names = S.config.list_configs("scenarios")
    flat = []
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = S.expanded(name)
        if (cfg.get("fidelity") in ("eigenray", "eigenray3d") and float(cfg["environment"].get("wind_speed") or 0.0) > 0.0
                and not float((cfg.get("propagation") or {}).get("wind_speed") or 0.0) > 0.0):
            flat.append(name)
    assert flat == [], flat


def test_the_catalogue_rule_finds_each_silent_drop_it_names():
    # The rule above against hand-made expanded scenarios with the warning list taken away: each finding is caught.
    cases = [({"name": "s", "fidelity": "image_source"}, _site(profile=PROFILE), "environment.profile"),
             ({"name": "s", "fidelity": "free_field"}, _site(), "environment.water_depth_m"),
             ({"name": "s", "fidelity": "image_source", "propagation": {"bottom_slope": [0.05, 0.0]}}, _site(wind_speed_m_s=5.0),
              "environment.wind_speed_m_s"),
             ({"name": "s", "fidelity": "image_source", "propagation": {"surface_loss": "coherent"}},
              _site(wind_speed_m_s=5.0, bubble_model="apl_1994"), "environment.bubble_model")]
    for cfg, env_in, key in cases:
        out, _ = _apply(cfg, env_in)
        out["environment"] = environment.resolve(env_in, strict=True)
        assert silent_drops(out) == [], key                                       # said: not silent
        out.pop("_environment_unused", None)
        assert key in silent_drops(out), key                                      # unsaid: caught


def test_no_shipped_bellhop_scene_has_an_inline_elastic_or_layered_bottom():
    # Finding 5 passes them to Bellhop now; the claim that no shipped record moves rests on this.
    S = _summary_tool()
    with S.pure():
        names = S.config.list_configs("scenarios")
    found = []
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = S.expanded(name)
        b = cfg["environment"].get("bottom")
        if cfg.get("fidelity") in ("eigenray", "eigenray3d") and isinstance(b, dict) and (b.get("shear_speed") or b.get("layers")):
            found.append(name)
    assert found == [] or set(found) <= NEW_SCENES_ELASTIC, found


NEW_SCENES_ELASTIC = {"flank_elastic_layered_bottom"}   # new scenes of this package that use an inline elastic or layered bottom on purpose


# --- finding 9: Bellhop3D and a sea-surface shape ------------------------------------------------------------------

def test_eigenray3d_refuses_altimetry_that_it_would_drop():
    from gpusonar.sim.propagation import make_provider
    ocean = {"depth": 100.0, "sound_speed": 1500.0, "bottom_speed": 1650.0, "bottom_density": 1.9, "bottom_attenuation": 0.8,
             "altimetry": [[0.0, 0.5], [2000.0, 1.0]]}
    with pytest.raises(ValueError, match="altimetry"):
        make_provider("eigenray3d", 1500.0, {"environment": ocean, "frequency": 5.0e+3, "max_range": 1000.0})


# --- finding 11: a seabed-origin scene under a tier with a sea surface ---------------------------------------------

def test_a_platform_above_the_surface_is_refused_on_a_tier_with_a_surface():
    cfg = {"name": "s", "fidelity": "image_source", "platform": {"position": [0.0, 0.0, -20.0]}}
    with pytest.raises(ValueError, match="re-framed"):
        _apply(cfg, _site())
    cfg = {"name": "s", "fidelity": "image_source", "platform": {"position": [0.0, 0.0, 10.0]},
           "scene": [{"type": "point", "position": [50.0, 0.0, -3.0]}]}
    with pytest.raises(ValueError, match=r"scene\[0\]\.position"):
        _apply(cfg, _site())
    # no surface in the paths: the seabed-origin frame is what those scenes use, and it is accepted
    _apply({"name": "s", "fidelity": "free_field", "platform": {"position": [0.0, 0.0, -20.0]}}, {"name": "t"})
    # image_source without a surface (surface_z: null) accepts it too
    _apply({"name": "s", "fidelity": "image_source", "propagation": {"surface_z": None},
            "platform": {"position": [0.0, 0.0, -20.0]}}, {"name": "t"})


def test_no_shipped_scene_is_refused_for_being_above_the_surface():
    S = _summary_tool()
    with S.pure():
        names = S.config.list_configs("scenarios")
    refused = []
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                S.expanded(name)
            except ValueError as exc:
                refused.append((name, str(exc)[:200]))
    assert not refused, refused
