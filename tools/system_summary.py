#!/usr/bin/env python3
"""The generated parts of docs/SYSTEM_SUMMARY.md and docs/system_summary.json, read from the tree.

    tools/system_summary.py            # rewrite the generated blocks of docs/SYSTEM_SUMMARY.md and the JSON
    tools/system_summary.py --check    # exit 1 when either differs from what the tree gives (what the test does)

Nothing here simulates, and nothing needs the compiled module: the scenario, sonar and environment files are read
with the package's own pure-Python readers (gpusonar.config, gpusonar.environment, gpusonar.acoustics), loaded
without the package's __init__ (which imports the C++ extension). Every scenario column is derived from those files
and from the files on disk; every capability cell names its evidence as (file, pattern), and the line number printed
is where the pattern is found NOW (an "absent" evidence says the pattern is not in that file). A pattern that is no
longer found is an error, so the document cannot keep a claim the code has dropped
(tests/python/test_system_summary.py).

Written for sonar-fbv4 (2026-12-04). The capability cells are the package's reading of the code at c0b6473; they
are data in this file (CAPABILITIES, FINDINGS) and change only by editing it.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "SYSTEM_SUMMARY.md"
JSON_OUT = ROOT / "docs" / "system_summary.json"


_STUB = {}          # the package modules loaded without gpusonar/__init__.py, kept out of sys.modules between calls


def _load_pure_modules():
    """gpusonar.config, .environment and .acoustics. With the compiled module present: the package as it is. Without
    it: those pure-Python modules under a stand-in package (gpusonar/__init__.py imports the C++ extension), which is
    put into sys.modules only while this tool runs (`pure()`), so that a test process that imports the real package
    later is not handed the stand-in."""
    sys.path.insert(0, str(ROOT / "python"))
    try:
        import gpusonar  # noqa: F401
        from gpusonar import acoustics, config, environment
        return config, environment, acoustics
    except ImportError:
        pass
    before = set(sys.modules)
    for name, path in (("gpusonar", ROOT / "python" / "gpusonar"), ("gpusonar.sim", ROOT / "python" / "gpusonar" / "sim")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    from gpusonar import acoustics, config, environment  # noqa: E402
    for name in set(sys.modules) - before:
        if name == "gpusonar" or name.startswith("gpusonar."):
            _STUB[name] = sys.modules.pop(name)
    return config, environment, acoustics


@contextlib.contextmanager
def pure():
    """While the stand-in package is in use, its modules are in sys.modules (the lazy relative imports inside
    gpusonar.environment need them) and are taken out again afterwards."""
    if not _STUB:
        yield
        return
    saved = {k: v for k, v in sys.modules.items() if k == "gpusonar" or k.startswith("gpusonar.")}
    for k in saved:
        del sys.modules[k]
    before = set(sys.modules)
    sys.modules.update(_STUB)
    try:
        yield
    finally:
        for name in set(sys.modules) - before:
            if name == "gpusonar" or name.startswith("gpusonar."):
                _STUB[name] = sys.modules.pop(name)
        sys.modules.update(saved)


config, environment, acoustics = _load_pure_modules()

TIERS = ("free_field", "image_source", "sediment", "refracted", "eigenray", "eigenray3d")
PROGRAM = {"free_field": "ours", "image_source": "ours", "sediment": "ours", "refracted": "ours",
           "eigenray": "Bellhop (GPL-3, separate process)", "eigenray3d": "Bellhop3D (GPL-3, separate process)"}
FAMILY = {"fls": "FLS", "sas": "SAS", "flank": "long-range"}
VIEWS = (("geometry", "docs/scenarios/{n}.png"), ("2-D page", "docs/figures/scenes/{n}.png"),
         ("3-D", "docs/figures/scenes/{n}_3d.png"), ("HTML", "docs/figures/scenes/{n}.html"))
IN_PROGRESS = ("the long-range false-alarm default (sonar-cl0q)", "Mills cross 20/5 degree beams",
               "HFM JSON regeneration and fetchers")


# --- reading the tree -----------------------------------------------------------------------------------------------

def sonar_config(name: str, overrides: dict | None = None) -> dict:
    """A sonar file with its `base:` chain merged (gpusonar.config's rule) and the scenario's overrides on top."""
    with pure():
        cfg = config.load_yaml(config._resolve("sonars", name))
        base = cfg.pop("base", None)
        if base is not None:
            cfg = config.deep_merge(sonar_config(base), cfg)
        return config.deep_merge(cfg, overrides) if overrides else cfg


def _array(s: dict) -> dict:
    arr = dict(s.get("array") or {})
    if "layouts" in arr:                      # sonar.py SonarModel.from_config: keys beside `layouts` win
        top = {k: v for k, v in arr.items() if k not in ("layouts", "layout_choice")}
        arr = {**arr["layouts"][arr["layout_choice"]], **top}
    return arr


def sonar_type(s: dict) -> str:
    arr = _array(s)
    layout = arr.get("layout", "uniform_line")
    tx_line = (s.get("transmit") or {}).get("line")
    if layout == "stacked_lines":
        rows = arr.get("rows") or []
        n = rows[0].get("count", arr.get("count")) if rows else arr.get("count")
        if s.get("mode") == "fls":
            return f"2-D array ({len(rows)} rows x {n})"
        return f"{len(rows)} rows x {n}"
    n = arr.get("count") if layout == "uniform_line" else len(arr.get("positions") or [])
    kind = "sparse line" if layout == "line" else "line"
    if tx_line:
        return f"Mills cross (Tx line {tx_line.get('count')} x Rx line {n})"
    return f"{kind} ({n})"


def pulse(s: dict) -> str:
    wf = (s.get("transmit") or {}).get("waveform") or {}
    out = str(wf.get("type", "?")).upper()
    if wf.get("type") == "sampled":
        out = f"sampled ({wf.get('source', 'samples')})"
    if s.get("short_range"):
        out += " + short ping"
    return out


def _sediments() -> dict:
    with pure():
        return config.load_yaml(ROOT / "configs" / "sediments.yaml")


def _bottom_text(b, sediments) -> str:
    if b is None:
        return "none"
    if isinstance(b, str):
        b = {"sediment": b}
    parts = []
    if b.get("sediment"):
        row = sediments.get(b["sediment"]) or {}
        elastic = "shear_speed" in json.dumps(row) and float(b.get("shear_speed", 1.0)) > 0
        parts.append(f"{b['sediment']}" + (" (elastic)" if elastic else ""))
    elif b.get("speed") is not None:
        parts.append(f"fluid {float(b['speed']):g} m/s, {float(b.get('density', float('nan'))):g}")
        if float(b.get("shear_speed") or 0.0) > 0:
            parts.append("elastic")
    if b.get("layers"):
        parts.append(f"layered ({len(b['layers'])})")
    return ", ".join(parts) or "described"


def _gallery_runners() -> dict:
    text = (ROOT / "tools" / "gallery.py").read_text()
    block = text.split("RUNNERS = {", 1)[1].split("}", 1)[0]
    return dict(re.findall(r'"([a-z0-9_]+)":\s*(run_[a-z_]+)', block))


def scenario_row(name: str, sediments: dict, runners: dict) -> dict:
    raw = config.load_scenario_config(name, expand=False)
    raw = acoustics.resolve_sea_state(raw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        env = environment.resolve(raw.get("environment"), strict=True)
        cfg = environment.apply_to_scenario(raw, env, None)
    s = sonar_config(cfg["sonar"], cfg.get("sonar_overrides"))
    mode = s.get("mode")
    tier = cfg.get("fidelity", "free_field")
    prop = cfg.get("propagation") or {}
    ocean = prop.get("environment") or {}
    depth = env.get("site_water_depth", env.get("water_depth"))
    wind = float(env.get("wind_speed") or 0.0)
    notes = []
    unused = list(cfg.get("_environment_unused") or [])        # site keys the tier does not simulate, said (sonar-kvjc)
    stated = list(cfg.get("_environment_stated") or [])        # the same, stated under environment_overrides

    # sound speed
    ssp_speed = ocean.get("ssp_speed") if tier in ("eigenray", "eigenray3d") else None
    if env.get("profile_by_range") is not None or ocean.get("ssp_range") is not None:
        ssp = "range-dependent"
    elif env.get("profile") is not None or (ssp_speed is not None and len(set(map(float, ssp_speed))) > 1):
        ssp = "depth profile"
    else:
        ssp = f"isovelocity {float(env['sound_speed']):.1f}"
    if prop.get("front") or prop.get("internal_waves"):
        ssp += " + 3-D front/internal waves"
    if ssp.startswith("isovelocity"):
        ssp_acts = "n/a"
    elif tier == "eigenray" or (tier in ("eigenray3d", "refracted") and ssp == "depth profile"):
        ssp_acts = "yes"
    elif tier in ("eigenray3d", "refracted"):
        ssp_acts = "local profile only (warned)"
    else:
        said = ssp.startswith("range") or "environment.profile" in unused or "environment.profile" in stated
        ssp_acts = "NO: one speed" + (" (warned)" if said else " (silent)")

    # surface
    if tier in ("free_field", "sediment"):
        surface = "none in paths"
    elif tier in ("image_source", "refracted"):
        surface = "none" if prop.get("surface_z", 0.0) is None else f"flat, R = {prop.get('surface_coefficient', -1.0)}"
        w = float(prop.get("wind_speed") or 0.0) if tier == "image_source" else 0.0
        if w > 0:
            surface += f" + coherent loss ({w:g} m/s, propagation.wind_speed)"
        elif wind > 0 and not (cfg.get("time_spread") or {}).get("surface"):
            how = "said" if "propagation.wind_speed" in unused else ("stated" if "propagation.wind_speed" in stated else "silent")
            surface += f"; site wind {wind:g} m/s NOT in paths ({how})"
    else:
        w = float(prop.get("wind_speed") or 0.0)
        surface = f"flat + coherent loss ({w:g} m/s)" if w > 0 else "flat, pressure release"
        if wind > 0 and w == 0:
            surface += f"; site wind {wind:g} m/s off for paths (stated override)"
        if ocean.get("altimetry") is not None:
            surface += "; altimetry"
    ts = cfg.get("time_spread") or {}
    if ts.get("surface"):
        surface += " + time spread (wind / rms height: coherent loss and spread)"
        if isinstance(ts["surface"], dict) and ts["surface"].get("bubble_loss_db") is not None:
            surface += " + bubble loss (time_spread)"
    items = cfg.get("scene") or []
    if any(i.get("type") == "sea_surface" for i in items):
        surface += " + sea_surface facets"
    if env.get("bubble_model") and not (isinstance(ts.get("surface"), dict) and ts["surface"].get("bubble_loss_db") is not None):
        how = "said" if "environment.bubble_model" in unused else ("stated" if "environment.bubble_model" in stated else "silent")
        surface += f"; bubble_model {env['bubble_model']} NOT in sim ({how})" if tier not in ("free_field", "sediment") else ""
    elif env.get("bubble_model") and "time_spread.surface.bubble_loss_db" in cfg.get("_environment_filled", []):
        surface += f" (environment bubble_model {env['bubble_model']} taken)"
    elif env.get("bubble_model"):
        surface += f" (environment bubble_model {env['bubble_model']} repeated by hand)"

    # bottom and bathymetry
    bathy = "none"
    if tier == "free_field":
        bottom = "none in paths"
        if depth is not None:
            how = "said" if "environment.water_depth_m" in unused else ("stated" if "environment.water_depth_m" in stated else "silent")
            bottom += f" (site bed {float(depth):g} m, {how})"
            bathy = f"flat {float(depth):g} m (reverb/scene only)"
    elif tier == "sediment":
        pen = prop.get("penetration", "constant")
        btxt = _bottom_text(prop.get("bottom"), sediments) if pen != "constant" else f"sediment_speed {prop.get('sediment_speed')}"
        bottom = f"interface {prop.get('interface_z')} m, penetration {pen}: {btxt}; no reflection"
        bathy = f"flat interface {prop.get('interface_z')} m"
    elif tier in ("image_source", "refracted"):
        if prop.get("bottom_z") is None:
            bottom = "none"
        elif prop.get("bottom_coefficient") is not None and prop.get("bottom") is None:
            bottom = f"constant R = {prop['bottom_coefficient']}"
        else:
            bottom = _bottom_text(prop.get("bottom"), sediments)
        if prop.get("bottom_z") is not None:
            bathy = f"flat {float(prop['bottom_z']):g} m"
        if prop.get("bottom_slope") is not None:
            bathy = f"tilted plane {prop['bottom_slope']}"
        if prop.get("walls"):
            bathy += f" + {len(prop['walls'])} wall(s)"
        if cfg.get("bathymetry") is not None:
            bathy += " in paths; relief under reverberation/scene"          # a top-level `bathymetry` the tier's paths do not see
    else:
        b = {"sediment": ocean["sediment"]} if ocean.get("sediment") else (
            {"speed": ocean.get("bottom_speed"), "density": ocean.get("bottom_density")} if ocean.get("bottom_speed") is not None
            else ocean.get("bottom"))
        bottom = _bottom_text(b, sediments)
        if float(ocean.get("bottom_shear_speed") or 0.0) > 0 and "elastic" not in bottom:
            bottom += ", elastic"
        if ocean.get("layers") or ocean.get("brc"):
            bottom += ", layered (.brc)"
        if tier == "eigenray3d" and prop.get("bathymetry") is not None:
            bathy = "3-D grid"
        elif tier == "eigenray" and prop.get("bathymetry") is not None:
            bathy = "3-D relief, N x 2-D (one profile per bearing)"        # a top-level `bathymetry` (sonar-umqd twins)
        elif ocean.get("bathymetry") is not None:
            bathy = "range profile (same on every bearing)"
        elif ocean.get("depth") is not None:
            bathy = f"flat {float(ocean['depth']):g} m"
    floor_items = [i for i in items if i.get("type") == "seafloor"]
    if floor_items:
        bathy += " + scene seafloor points"
        for i in floor_items:
            fz = float(i.get("depth", 0.0))
            if depth is not None and i.get("bathymetry") is None and abs(fz - float(depth)) > 0.01:
                notes.append(f"scene seafloor at {fz:g} m, site bed at {float(depth):g} m")

    # reverberation
    rev = []
    for it in cfg.get("reverberation") or []:
        m = it.get("model", "lambert")
        rev.append(f"lambert {it['mu_db']:g} dB" if m == "lambert" and it.get("mu_db") is not None else m)
    if cfg.get("basin_reverberation"):
        rev.append("basin")
    if any(i.get("type") in ("seafloor", "rocks") for i in items):
        rev.append("seabed points (scene)")
    reverb = ", ".join(rev) or "none"

    # noise
    rx = cfg.get("receiver") or {}
    noise = []
    if float(rx.get("noise_rms") or 0.0) > 0:
        noise.append("white")
    amb = rx.get("ambient_noise")
    if isinstance(amb, dict) and amb:
        noise.append(str(amb.get("model", "wenz")) + (" by component" if amb.get("components") else ""))
    if rx.get("self_noise"):
        noise.append("receiver self-noise")
    noise_txt = ", ".join(noise) or "none"

    # targets
    kinds = {}
    for i in items:
        if i.get("type") in ("seafloor", "rocks", "sea_surface"):
            continue
        kinds[i["type"]] = kinds.get(i["type"], 0) + 1
    targets = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in sorted(kinds.items())) or "none"
    movers = sum(1 for i in items if any(float(v) != 0.0 for v in (i.get("velocity") or (0, 0, 0))))
    if movers:
        targets += f" ({movers} moving)"
    if cfg.get("sources"):
        targets += f" + {len(cfg['sources'])} radiating source(s)"

    # platform
    plat = cfg.get("platform") or {}
    if plat.get("legs"):
        motion = f"survey legs ({len(plat['legs'])})"
    elif plat.get("motion"):
        motion = "straight run + sway/heave"
    elif plat.get("raster"):
        motion = "raster, stop-and-go"
    else:
        v = plat.get("velocity") or [0, 0, 0]
        sp = sum(float(x) ** 2 for x in v) ** 0.5
        motion = f"moving {sp:g} m/s" if sp > 0 else "static"
        if plat.get("stop_and_go"):
            motion += ", stop-and-go"
    if plat.get("rates"):
        motion += " + attitude rates"
    pings = int((cfg.get("pings") or {}).get("count", 1))
    z_plat = min([float((plat.get("position") or [0, 0, 0])[2])] + [float(l["start"][2]) for l in plat.get("legs") or []])
    if z_plat < 0:
        notes.append(f"seabed-origin frame: platform at z = {z_plat:g} m (z = 0 is the bed, not the sea surface)")

    # engines and backends
    wf_type = ((s.get("transmit") or {}).get("waveform") or {}).get("type")
    own_paths = ((tier == "eigenray" and prop.get("paths", "own") == "own")
                 or (tier == "eigenray3d" and prop.get("paths") == "own3d"))       # sonar-0r95: our own 3-D tracer, opt-in
    if tier in ("eigenray", "eigenray3d") and not own_paths:
        engines = "paths: external program; pairing + reverb: NumPy or C++"
    else:
        engines = "NumPy or C++"
    engines += "; synthesis C++ kernel" if wf_type != "sampled" else "; synthesis C++ or NumPy"
    if "mesh" in kinds:
        engines += "; mesh facets C++20 or NumPy"
    backends = "host, CUDA, Metal (never compiled)"
    if tier in ("eigenray", "eigenray3d"):
        backends = "paths on CPU; " + backends

    # chain
    if mode == "fls":
        chain = "3-D FLS volume (fls3d)" if "rows" in sonar_type(s) else "FLS fan image + live chain (FLS deploy)"
    elif mode == "sas":
        chain = "volume, sediment interface (recon.image_volume)" if tier == "sediment" else "SAS backprojection (recon.sas_image)"
    else:
        chain = "long-range live chain (Python and C++)"
    if name in runners:
        chain += f"; gallery {runners[name]}"

    views = {k: (ROOT / p.format(n=name)).exists() for k, p in VIEWS}
    warned = sorted({str(w.message)[:160] for w in caught})
    paths_by = (("ours (paths: own3d)" if tier == "eigenray3d" else "ours (paths: own)") if own_paths else PROGRAM[tier])
    return {
        "name": name, "sonar": cfg["sonar"], "family": FAMILY.get(mode, mode), "sonar_type": sonar_type(s),
        "tier": tier, "tier_default": "fidelity" not in raw, "paths_by": paths_by, "ssp": ssp, "ssp_acts": ssp_acts,
        "surface": surface, "bottom": bottom, "bathymetry": bathy, "reverberation": reverb, "noise": noise_txt,
        "targets": targets, "mesh": "mesh" in kinds, "motion": motion, "pings": pings, "pulse": pulse(s),
        "engines": engines, "backends": backends, "chain": chain, "views": views, "notes": notes, "warnings": warned,
        "site_wind_m_s": wind, "site_depth_m": None if depth is None else float(depth),
        "site_bottom": env.get("bottom") if isinstance(env.get("bottom"), (str, type(None))) else "inline",
        "site_not_simulated": unused, "site_not_simulated_stated": stated,
    }


def scenarios() -> list:
    with pure():
        sediments, runners = _sediments(), _gallery_runners()
        return [scenario_row(n, sediments, runners) for n in config.list_configs("scenarios")]


def expanded(name: str) -> dict:
    """A scenario with its environment resolved and filled into its blocks (sonar not needed), the resolved
    environment under `environment` and the merged sonar file under `_sonar`."""
    with pure():
        raw = acoustics.resolve_sea_state(config.load_scenario_config(name, expand=False))
        env = environment.resolve(raw.get("environment"), strict=True)
        cfg = environment.apply_to_scenario(raw, env, None)
        cfg["environment"] = env
        cfg["_sonar"] = sonar_config(cfg["sonar"], cfg.get("sonar_overrides"))
        return cfg


# --- the capability data (the package's reading of the code; each cell's evidence is checked) ------------------------
# Cell words: yes = honoured; REFUSED = an error says so; IGNORED = silently not applied; WARNED = applied otherwise with
# a warning; approx = applied with a stated approximation; n/a = the tier has no such thing. A cell's evidence ids
# (E-numbers) index EVIDENCE.

EVIDENCE = {
    "E1": ("python/gpusonar/sim/propagation.py", r"return FreeFieldProvider\(sound_speed, engine=engine\)", "present"),
    "E2": ("python/gpusonar/sim/propagation.py", r"return _with_engine\(ImageSourceProvider\(sound_speed, \*\*options\), engine\)", "present"),
    "E3": ("python/gpusonar/environment.py", r'if env.get\("profile_by_range"\) is not None and tier != "eigenray":', "present"),
    "E4": ("python/gpusonar/environment.py", r"fidelity refracted needs a sound-speed profile", "present"),
    "E5": ("python/gpusonar/sim/bellhop3d.py", r"water that changes with range \(ssp_range\) is not supported", "present"),
    "E6": ("python/gpusonar/environment.py", r'elif tier == "sediment" and \(cfg.get\("propagation"\) or \{\}\).get\("penetration"\) in \("fluid", "rough"\):', "present"),
    "E7": ("python/gpusonar/environment.py", r'for key in \("speed", "density", "attenuation"\):', "present"),
    "E8": ("python/gpusonar/sim/propagation.py", r"free_field: propagation options specify shear_speed > 0", "present"),
    "E9": ("python/gpusonar/sim/refraction.py", r"walls and bottom_slope are not carried over to curved paths", "present"),
    "E10": ("python/gpusonar/environment.py", r'site.take\(prop, "wind_speed", wind, "propagation.wind_speed"', "present"),
    "E11": ("python/gpusonar/sim/bellhop.py", r"loss = acoustics.surface_coherent_reflection", "present"),
    "E12": ("python/gpusonar/sim/bellhop3d.py", r"surface_coherent_reflection\(grazing, self.wind_speed", "present"),
    "E13": ("python/gpusonar/sim/propagation.py", r"self.wind_speed = 0.0 if wind_speed is None else float\(wind_speed\)", "present"),
    "E14": ("python/gpusonar/sim/refraction.py", r"wind", "absent"),
    "E15": ("python/gpusonar/sim/simulator.py", r"bubble_model", "absent"),
    "E16": ("python/gpusonar/depthplan.py", r'"bubble_model": env.get\("bubble_model"\)', "present"),
    "E17": ("python/gpusonar/sim/bellhop.py", r"if self.altimetry is not None:", "present"),
    "E18": ("python/gpusonar/sim/bellhop3d.py", r"eigenray3d: a sea-surface shape \(propagation.environment.altimetry\) is not supported", "present"),
    "E19": ("python/gpusonar/sim/timespread.py", r"time_spread: not with an image_source provider that has bottom_slope", "present"),
    "E20": ("python/gpusonar/sim/simulator.py", r"points, amplitudes, velocities = scene.evaluate\(scenario_time, tx_position, rx_reference,", "present"),
    "E21": ("python/gpusonar/sim/simulator.py", r"seen = scene.visible\(tx_position, points\) & scene.visible\(rx_reference, points\)", "present"),
    "E22": ("python/gpusonar/sim/simulator.py", r"seen = \(scene.visible_along\(\*curved.earliest_paths", "present"),
    "E23": ("python/gpusonar/sim/mesh_targets.py", r"in NumPy for underwater", "present"),
    "E24": ("python/gpusonar/sim/simulator.py", r"reverberation on the bottom with propagation.bottom_slope", "present"),
    "E25": ("python/gpusonar/recon/fls.py", r"sound_speed_profile: dict \| None = None", "present"),
    "E26": ("python/gpusonar/recon/sas.py", r"sound_speed_profile: dict \| None = None", "present"),
    "E27": ("python/gpusonar/live.py", r'"imaging_profile": \{"mode": "auto"', "present"),
    "E28": ("python/gpusonar/fls3d.py", r"sound_speed_profile works with method='backproject' only", "present"),
    "E29": ("python/gpusonar/sim/engine.py", r"Echo synthesis for analytic pulses is C\+\+ only", "present"),
    "E30": ("python/gpusonar/viz/trace.py", r"closed form per layer \(NumPy and C\+\+, D-332\)", "present"),
    "E31": ("python/gpusonar/sim/propagation.py", r"`refracted` \(opt-in; NumPy and C\+\+ since D-332\)", "present"),
    "E32": ("python/gpusonar/sim/bellhop.py", r"# First-order delay correction from the grid node to the actual point.", "present"),
    "E33": ("tests/python/test_sparc_oracle.py", r"def test_refracted_tier_level_near_grazing_in_the_duct", "present"),
    "E34": ("tests/python/test_sparc_oracle.py", r"def test_refracted_tier_two_caustic_passages_in_a_channel", "present"),
    "E35": ("python/gpusonar/sim/scene.py", r'float\(item.get\("depth", 0.0\)\), rms, rng\)', "present"),
    "E36": ("python/gpusonar/sim/propagation.py", r"surface_coefficient: complex = -1.0", "present"),
    "E37": ("python/gpusonar/sim/propagation.py", r'_FLUID_BOTTOM_KEYS = \("speed", "density", "attenuation", "water_density", "sediment", "sediment_file",', "present"),
    "E38": ("python/gpusonar/sim/bellhop.py", r"Geometry is reduced to \(horizontal range, depth\)", "present"),
    "E39": ("python/gpusonar/sim/reverb.py", r"the boundary is flat and uniform", "present"),
    "E41": ("python/gpusonar/sim/scene.py", r'elif kind == "sea_surface":', "present"),
    "E42": ("python/gpusonar/environment.py", r'site.take\(noise, "wind_speed", wind, "receiver.ambient_noise.wind_speed"', "present"),
    "E43": ("python/gpusonar/environment.py", r'if model in SURFACE_REVERB_MODELS:', "present"),
    "E44": ("python/gpusonar/sim/timespread.py", r"time_spread.bottom with fidelity eigenray3d over relief", "present"),
    "E45": ("python/gpusonar/sim/bellhop.py", r"self.ocean_3d = RangeAzimuthOcean.from_config\(", "present"),
    "E46": ("python/gpusonar/sim/own_rays3d.py", r'raise ValueError\(f"propagation.\{key\}: unknown key for fidelity eigenray3d"', "present"),   # moved there by sonar-0r95
    "E47": ("python/gpusonar/recon/fls.py", r"image_depth", "present"),
    "E48": ("python/gpusonar/sim/refraction.py", r"apparent_sensor", "present"),
    "E49": ("python/gpusonar/sim/propagation.py", r"elastic_shear", "present"),
    "E50": ("python/gpusonar/sim/engine.py", r'- eigenrays: "cpp" \| "numpy" \(free_field, image_source, sediment, refracted\)', "present"),
    "E66": ("python/gpusonar/environment.py", r"must be re-framed to z = 0 at", "present"),
    "E51": ("python/gpusonar/metocean_feeds.py", r"def ", "present"),
    "E53": ("python/gpusonar/sim/propagation.py", r"rms_wave_height|rms_height", "absent"),
    "E55": ("python/gpusonar/sim/timespread.py", r'loss = cfg.get\("bubble_loss_db", 0.0\)', "present"),
    "E56": ("python/gpusonar/environment.py", r"the environment's depth profile \(thermocline\) is NOT simulated", "present"),
    "E57": ("python/gpusonar/environment.py", r"class SiteNotSimulatedWarning\(UserWarning\):", "present"),
    "E58": ("python/gpusonar/environment.py", r"is NOT on the image_source paths", "present"),
    "E68": ("python/gpusonar/sim/perpath.py", r"def pair_amplitudes\(", "present"),
    "E70": ("python/gpusonar/environment.py", r"def _spread_surface\(cfg: dict, wind, site\) -> None:", "present"),
    "E69": ("python/gpusonar/sim/perpath.py", r"def leg_visible\(", "present"),
    "E71": ("python/gpusonar/sim/simulator.py", r'get\("per_path_refracted", True\)', "present"),
    "E67": ("python/gpusonar/environment.py", r'prop\["wind_speed"\] = float\(wind\)', "present"),
    "E59": ("python/gpusonar/environment.py", r'surf\["bubble_loss_db"\] = \{"model": str\(env\["bubble_model"\]\)\}', "present"),
    "E60": ("python/gpusonar/environment.py", r"bubble law \(\{env\['bubble_model'\]!r\}\) is NOT simulated", "present"),
    "E61": ("python/gpusonar/environment.py", r'\("shear_speed", "bottom_shear_speed"\), \("shear_attenuation", "bottom_shear_attenuation"\),', "present"),
    "E62": ("python/gpusonar/environment.py", r"is NOT used by fidelity 'sediment' with penetration", "present"),
    "E63": ("python/gpusonar/environment.py", r"is NOT in the paths of fidelity 'free_field'", "present"),
    "E64": ("python/gpusonar/environment.py", r"is NOT on the refracted paths", "present"),
    "E65": ("python/gpusonar/sim/propagation.py", r"image_source: wind_speed \(the coherent surface loss\) is not taken with bottom_slope", "present"),
    "E54": ("python/gpusonar/environment.py", r'site.take\(surf, "rms_height", env.get\("rms_wave_height"\)', "present"),
}

# (group, feature, {tier: cell}, note). Simulation side: a tier is family-free, so one row serves FLS, SAS and
# long-range alike; which families have a scene that exercises the row is computed from the scenario rows.
CAPABILITIES = [
    ("water", "depth-only sound-speed profile (thermocline)",
     {"free_field": "WARNED E56", "image_source": "WARNED E56", "sediment": "WARNED E56", "refracted": "yes E4",
      "eigenray": "yes", "eigenray3d": "yes"},
     "free_field, image_source and sediment run at the one speed at the sonar; a depth profile there is said (E56, E57: once per "
     "scenario, the key named; environment_overrides states it instead) since sonar-kvjc; before, nothing was said"),
    ("water", "range-dependent profile (profiles_by_range)",
     {"free_field": "WARNED E3", "image_source": "WARNED E3", "sediment": "WARNED E3", "refracted": "WARNED E3",
      "eigenray": "yes", "eigenray3d": "REFUSED E5"},
     "warned tiers run one speed"),
    ("water", "3-D ocean front / internal waves",
     {"free_field": "n/a", "image_source": "n/a", "sediment": "n/a", "refracted": "n/a", "eigenray": "yes E45",
      "eigenray3d": "REFUSED E46"}, "eigenray: per-azimuth 2-D sections (Nx2-D), not 3-D rays"),
    ("bottom", "a bed in the paths (flat)",
     {"free_field": "WARNED E63", "image_source": "yes", "sediment": "approx (interface, no reflection)", "refracted": "yes",
      "eigenray": "yes", "eigenray3d": "yes"},
     "free_field: a site water depth and bottom are not in the paths, said on loading since sonar-kvjc (reverberation and scene seafloor still use them)"),
    ("bottom", "named sediment / fluid half-space",
     {"free_field": "WARNED E63", "image_source": "yes", "sediment": "WARNED unless penetration fluid|rough E6 E62",
      "refracted": "yes", "eigenray": "yes", "eigenray3d": "yes"}, ""),
    ("bottom", "elastic bottom (shear)",
     {"free_field": "WARNED E8", "image_source": "yes", "sediment": "opt-in elastic_shear E49", "refracted": "yes",
      "eigenray": "yes (named row; environment dict shear since sonar-kvjc E61)", "eigenray3d": "yes (named row; dict shear E61)"}, ""),
    ("bottom", "layered sediment",
     {"free_field": "WARNED E63", "image_source": "yes (bottom.layers)", "sediment": "REFUSED E37", "refracted": "yes",
      "eigenray": ".brc yes; environment dict layers since sonar-kvjc E61", "eigenray3d": ".brc yes; dict layers E61"}, ""),
    ("bottom", "tilted bed, walls",
     {"free_field": "n/a", "image_source": "yes", "sediment": "n/a", "refracted": "REFUSED E9",
      "eigenray": "range profile only E38", "eigenray3d": "yes (3-D grid)"}, ""),
    ("bottom", "3-D bathymetry",
     {"free_field": "n/a", "image_source": "n/a", "sediment": "n/a", "refracted": "n/a",
      "eigenray": "Nx2D per-bearing slices (D-355); radial fallback E38", "eigenray3d": "yes (incl. batched 3-D relief reverb, D-374)"}, ""),
    ("surface", "surface reflection in the paths",
     {"free_field": "n/a (none)", "image_source": "yes, flat R = -1 E36", "sediment": "n/a (none)", "refracted": "yes, flat R = -1",
      "eigenray": "yes (vacuum)", "eigenray3d": "yes (vacuum)"}, ""),
    ("surface", "wind speed / sea state: coherent surface loss on bounce paths",
     {"free_field": "n/a", "image_source": "yes by default as time_spread.surface E70; coherent-only by propagation.surface_loss: coherent E13 E67; flat by propagation.wind_speed: null; WARNED with tilted planes E58",
      "sediment": "n/a",
      "refracted": "yes by default as time_spread.surface E70 (no coherent-only form: WARNED E64; no wind in the tier itself E14)",
      "eigenray": "yes by default as time_spread.surface E70; Bellhop's coherent factor by surface_loss: coherent E11",
      "eigenray3d": "as eigenray E70 E12"},
     "sea_state becomes wind_speed everywhere (acoustics.resolve_sea_state); on by default since the owner's decision of 2026-12-04, "
     "energy-aware since sonar-kvjc step A: the coherent part on the ray, the incoherent rest spread after it (sim/timespread.py)"),
    ("surface", "surface roughness, time and Doppler spread (time_spread.surface)",
     {"free_field": "n/a (no bounce)", "image_source": "yes; REFUSED with tilted planes E19", "sediment": "n/a",
      "refracted": "yes", "eigenray": "yes", "eigenray3d": "yes; relief WARNED E44"},
     "opt-in (+ SPACE'08 slope_tail: two_scale, D-376, and C++20 sim_timespread_params, D-378); rms_wave_height_m reaches only this wrapper (E54), not the paths (E53)"),
    ("surface", "bubble layer loss (environment.bubble_model)",
     {"free_field": "n/a", "sediment": "n/a"} | {t: "yes with time_spread.surface (taken from the environment E59, applied E55); WARNED without it E60"
                                                 for t in ("image_source", "refracted", "eigenray", "eigenray3d")},
     "read by the planners (depthplan, coverage, multipath_depth: E16); the simulator applies it at each surface bounce of the "
     "time-spread paths (no reader in simulator.py, E15)"),
    ("surface", "altimetry (wave shape)",
     {"free_field": "n/a", "image_source": "n/a", "sediment": "n/a", "refracted": "n/a",
      "eigenray": "yes, opt-in via propagation.environment.altimetry E17", "eigenray3d": "REFUSED E18"},
     "a scene sea_surface item (E41) adds facets that scatter; it does not move the reflecting surface"),
    ("surface", "surface reverberation (chapman_harris, kraus_surface, bubble_layer_surface, dahl_1999_bistatic, bragg_capillary)",
     {t: "yes E43" for t in TIERS}, "scattering-function method through the tier's eigenrays (Python & C++20 acoustic_laws, D-376, D-378); flat boundary (E39)"),
    ("surface", "wind-driven ambient noise (Wenz)",
     {t: "yes E42" for t in TIERS}, "receiver stage, tier-free"),
    ("surface", "metocean wind and wave feeds (D-342)",
     {t: "opt-in, builds the environment" for t in TIERS},
     "Python only; NDBC & Open-Meteo run live in D-348"),
    ("targets", "mesh targets (Kirchhoff PO, SBR, material)",
     {"free_field": "yes", "image_source": "yes per first-order leg pair E68; higher orders: straight-line aspect",
      "sediment": "yes, the refracted leg's aspect E68", "refracted": "yes per first-order leg pair along each Snell-refracted arrival E68, default since sonar-rwcl E71; per_path_refracted: false: curved-path aspect at centroid E48",
      "eigenray": "yes per first-order leg pair E68 (classes by bounce counts)", "eigenray3d": "as eigenray E68"},
     "since sonar-kvjc (synthesis.per_path_targets, default on; false: one straight-line aspect on every pair, E20) a rigid "
     "target is evaluated per pair of first-order legs; C++20 OpenMP 196.6x default since D-367 (NumPy reference kept, E23)"),
    ("targets", "mesh / occluder shadows",
     {"free_field": "yes, straight line E21", "image_source": "yes, each leg's unfolded path E69; tilted planes: straight line",
      "sediment": "approx: straight line", "refracted": "yes, each ray's own curved polyline E69, default since sonar-rwcl E71; per_path_refracted: false: earliest curved path E22",
      "eigenray": "approx: each leg unfolded straight between z = 0 and the depth E69",
      "eigenray3d": "as eigenray over a level bed E69; relief: straight line"},
     "since sonar-kvjc (synthesis.per_path_shadows, default on; false: the straight line for every path, E21)"),
    ("targets", "boundary reverberation",
     {t: "yes" for t in TIERS} | {"image_source": "yes; tilted bed REFUSED E24"},
     "WorldTexture K-clutter (D-371), multi-bounce/bistatic 3-D relief + batched Bellhop3D (D-374), spectral_3d/book_1d (D-375), and C++20 acoustic_laws (D-378)"),
]

# Chain side, per family (reconstruction): (feature, {family: cell}, note)
CHAIN = [
    ("sound-speed profile in imaging",
     {"FLS fan": "opt-in sound_speed_profile, needs image_depth E25 E47",
      "FLS live chain": "yes: imaging_profile: {mode: scene} across all 9 FLS deploy files E27 (D-353, D-359, D-362, D-370)",
      "3-D FLS": "opt-in, backproject method only E28", "SAS": "opt-in E26",
      "long-range live chain": "yes: imaging_profile: {mode: scene} across all 14 Flank deploy files E27 (D-359, D-362, D-370; sweep_bank fusion open, LIVE-1); depth by the ray ladder"}, ""),
    ("bottom type in the chain",
     {"FLS fan": "not used", "FLS live chain": "not used", "3-D FLS": "not used", "SAS": "volume imaging: sediment speed only",
      "long-range live chain": "multipath depth uses surface/bottom geometry"}, ""),
    ("backends", {"FLS fan": "host, CUDA, Metal*", "FLS live chain": "host, CUDA, Metal*", "3-D FLS": "host, CUDA, Metal*",
                  "SAS": "host, CUDA, Metal*; motion delays CUDA opt-in", "long-range live chain": "host, CUDA, Metal*"},
     "* Metal: written, never compiled or run"),
]

# Findings, worst first: (title, evidence ids, what is ignored or wrong, proposed fix)
# Findings, worst first: (title, evidence ids, what is ignored or wrong, proposed fix, status). The status says what
# sonar-kvjc did about it ("open": nothing yet).
FINDINGS = [
    ("A depth profile (thermocline) is silently dropped by free_field, image_source and sediment",
     ["E1", "E2", "E3"],
     "an environment with `profile` under these tiers runs at the one speed at the sonar; only `profiles_by_range` warns",
     "warn (or refuse unless `environment_overrides` names it) when env.profile is set and the tier has one speed; point to `refracted`",
     "done (sonar-kvjc): WARNED, a SiteNotSimulatedWarning naming `environment.profile` (E56, E57); an isovelocity profile is not "
     "said; no shipped scene warns"),
    ("Wind / sea state does not reach the image_source and refracted paths",
     ["E10", "E13", "E14"],
     "site wind_speed (or sea_state) sets surface reverberation and noise but the bounce paths keep R = -1 unless the scene adds time_spread.surface; the Bellhop tiers apply the coherent loss (E11, E12)",
     "apply acoustics.surface_coherent_reflection per surface bounce in ImageSourceProvider / RefractedProvider (opt-in key), or warn that the paths are flat",
     "done (sonar-kvjc): on by default on every tier with a surface as time_spread.surface (E70; the shipped image_source scenes of "
     "section 2 moved, docs/RESULTS.md; no Bellhop scene moved: each windy one states a flat surface); coherent-only by "
     "`propagation.surface_loss: coherent`, flat by `propagation.wind_speed: null`; WARNED with tilted planes (E58)"),
    ("free_field drops a site bed without a word",
     ["E1"],
     "a scenario with water_depth_m and bottom under free_field has no bottom path; reverberation and scene seafloor items still use the bed",
     "warn when env has water_depth_m and the tier is free_field", "done (sonar-kvjc): WARNED (E63)"),
    ("environment.bubble_model is never read by the simulator",
     ["E15", "E16", "E55"],
     "the planners apply the bubble loss; the simulator applies one only when the scene repeats it by hand under time_spread.surface.bubble_loss_db (flank_12km_deep_sea_state_5 does; E55); a site with bubble_model and no such line simulates no bubble loss without a word",
     "fill time_spread.surface.bubble_loss_db from environment.bubble_model in apply_to_scenario when time_spread.surface is set, and warn when it is not",
     "done (sonar-kvjc): taken from the environment with time_spread.surface (E59), WARNED without it (E60); no shipped scene moves"),
    ("Environment dict bottoms lose shear and layers under eigenray / eigenray3d",
     ["E7"],
     "apply_to_scenario copies speed, density, attenuation only; `shear_speed`, `layers` of an inline environment bottom are dropped for Bellhop while image_source and refracted honour them",
     "pass the whole dict as propagation.environment.bottom (OceanEnvironment accepts shear and layers)",
     "done (sonar-kvjc): shear and layers passed (E61); no shipped scene has them inline, so none moves"),
    ("sediment tier (penetration: constant) ignores the environment's bottom",
     ["E6"],
     "only `sediment_speed` and a constant transmission are used; the site's sediment does not set the buried echo",
     "warn when env.bottom is set and penetration is constant", "done (sonar-kvjc): WARNED (E62)"),
    ("Mesh echoes take one aspect for every path pair",
     ["E20"],
     "Kirchhoff/SBR amplitudes are computed from the straight (refracted: earliest curved) geometry and reused on surface/bottom/Bellhop paths that arrive from other directions",
     "evaluate the facets per eigenray pair (launch/arrival directions), at least for the first bounce order",
     "done (sonar-kvjc): per pair of first-order legs (E68), default on, opt-out synthesis.per_path_targets: false; refracted: "
     "per pair along each leg's Snell-refracted arrival, default since sonar-rwcl (E71; synthesis.per_path_refracted: false "
     "for the earliest curved path); with exact_ray_doppler, target pose ticks and the cross-ping ghosts too since "
     "sonar-rwcl"),
    ("Shadows are tested on the straight line only (all tiers but refracted)",
     ["E21", "E22"],
     "a scatterer visible on the straight line keeps every bounce/Bellhop path; one hidden keeps none",
     "test occlusion along each path's legs (image points / Bellhop launch angles)",
     "done (sonar-kvjc): each leg's unfolded path (E69), default on, opt-out synthesis.per_path_shadows: false; sediment and "
     "tilted planes keep the straight line; refracted: each ray's own curved polyline, default since sonar-rwcl (E71)"),
    ("Bellhop3D silently ignores altimetry",
     ["E18", "E17"],
     "propagation.environment.altimetry is written for Bellhop (2-D) only; the 3-D writer has no such field",
     "refuse altimetry under eigenray3d", "done (sonar-kvjc): REFUSED (E18)"),
    ("The live chain (FLS deploy and long-range) has no sound-speed-profile imaging option",
     ["E27", "E25", "E26"],
     "FLS fan and SAS offer the opt-in correction; the live chain images with one speed per ping",
     "port recon/profile.py tables to the live chain's backprojection (both engines), opt-in",
     "done (D-353, D-359, D-362, D-370): chain.imaging_profile: {mode: scene} enabled across all 23 shipped backprojection deploy files "
     "on Host, CUDA (+ cuda_graph) and Metal* (< 5 ms flat fast path, 59.9 ms cold / 81.0 ms L4 12 km); sweep_bank fusion tracked in LIVE-1. D-420 adds range-dependent scene imaging from optional record 1.2.0 sections. GPU execution pending"),
    ("22 scenes put z = 0 at the seabed, not the sea surface",
     ["E1", "E35"],
     "every free_field SAS and mesh FLS scene and the sediment pair place the platform at negative z over a bed at z = 0 (no surface exists in those tiers, so nothing is wrong today); switching such a scene to image_source, refracted or a Bellhop tier would put the sea surface on the seabed, and nothing refuses it",
     "refuse a platform or scatterer at z < 0 when the tier has a surface (surface_z = 0), and state the frame in each scene's header",
     "done (sonar-kvjc): REFUSED (E66); no shipped scene is refused. Done (sonar-x1jp, D-352): the 22 scenes re-framed to "
     "z = 0 at the surface with a stated water depth (ours); their record data are unchanged to 2e-7 of the peak (float32 samples), the pose z "
     "moved by the depth (tests/python/test_surface_frame.py)"),
    ("Stale labels say the refracted tier is NumPy only",
     ["E30", "E31", "E50"],
     "both engines run it since D-332; the 2-D scene pages print 'NumPy only' and the engine docstring omits refracted",
     "change the three texts (the pages then need redrawing)", "done (sonar-kvjc): texts changed (E30, E31, E50)"),
]


def _evidence_line(eid: str) -> str:
    path, pattern, kind = EVIDENCE[eid]
    text = (ROOT / path).read_text(encoding="utf-8").splitlines()
    rx = re.compile(pattern)
    hits = [i + 1 for i, line in enumerate(text) if rx.search(line)]
    if kind == "present":
        if not hits:
            raise LookupError(f"{eid}: pattern {pattern!r} no longer in {path}")
        return f"`{path}:{hits[0]}`"
    if hits:
        raise LookupError(f"{eid}: pattern {pattern!r} is now in {path}:{hits[0]} (the claim says absent)")
    return f"`{path}` (no `{pattern}`)"


# --- rendering ------------------------------------------------------------------------------------------------------

def _md(rows, head) -> list:
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return out


def block_counts(rows) -> list:
    def count(key):
        c = {}
        for r in rows:
            c[r[key]] = c.get(r[key], 0) + 1
        return c
    L = [f"{len(rows)} scenario files in `configs/scenarios/`.", ""]
    fam = count("family")
    L += _md([[k, v] for k, v in sorted(fam.items())], ["family", "scenarios"]) + [""]
    tiers = count("tier")
    def _tier_paths_by(t):
        vals = sorted({r["paths_by"] for r in rows if r["tier"] == t})
        return "; ".join(vals) if vals else PROGRAM[t]
    L += _md([[t, tiers.get(t, 0), _tier_paths_by(t), sum(1 for r in rows if r["tier"] == t and r["tier_default"])] for t in TIERS],
             ["tier", "scenarios", "paths computed by", "of them by default (no `fidelity:` key)"]) + [""]
    cross = {}
    for r in rows:
        cross.setdefault(r["family"], {}).setdefault(r["tier"], 0)
        cross[r["family"]][r["tier"]] += 1
    L += _md([[f] + [cross[f].get(t, 0) for t in TIERS] for f in sorted(cross)], ["family"] + list(TIERS)) + [""]
    prof = [r for r in rows if not r["ssp"].startswith("isovelocity")]
    L.append(f"Scenarios whose water is not isovelocity: {len(prof)} "
             f"({', '.join(sorted({r['family'] for r in prof}))}); of them the profile acts in the paths in "
             f"{sum(1 for r in prof if r['ssp_acts'] == 'yes')}.")
    mesh = [r for r in rows if r["mesh"]]
    by_family = ", ".join(f"{f} {sum(1 for r in mesh if r['family'] == f)}" for f in sorted({r["family"] for r in mesh}))
    L.append(f"Scenarios with a mesh target: {len(mesh)} ({by_family}); "
             f"sonars with a mesh scene: {', '.join(sorted({r['sonar'] for r in mesh}))}.")
    no_mesh = sorted({r["sonar"] for r in rows} - {r["sonar"] for r in mesh})
    L.append(f"Sonars named by a scenario with no mesh scene: {', '.join(no_mesh)}.")
    return L


def block_attention(rows) -> list:
    """Scenario-level facts a reader should not miss (computed)."""
    L = []
    def names(pred):
        return [r["name"] for r in rows if pred(r)]
    groups = [
        ("profile present, tier runs one speed (silent)", names(lambda r: r["ssp_acts"].endswith("(silent)"))),
        ("profile present, tier runs one speed (warned)", names(lambda r: r["ssp_acts"].endswith("(warned)") and r["ssp_acts"].startswith("NO"))),
        ("site wind > 0 but the paths' surface is flat with no loss (image_source, refracted: silent)",
         names(lambda r: "NOT in paths (silent)" in r["surface"])),
        ("site wind > 0 but the paths' surface is flat with no loss (image_source, refracted: said on loading; "
         "`propagation.wind_speed: site` puts it on the paths)", names(lambda r: "NOT in paths (said)" in r["surface"])),
        ("image_source paths with the site's coherent surface loss (propagation.wind_speed)", names(lambda r: "propagation.wind_speed)" in r["surface"])),
        ("site wind > 0, Bellhop paths flat by a stated environment_overrides", names(lambda r: "stated override" in r["surface"])),
        ("free_field with a site bed (bed not in paths; said on loading)", names(lambda r: "site bed" in r["bottom"] and "said" in r["bottom"])),
        ("free_field with a site bed (bed not in paths; silent)", names(lambda r: "site bed" in r["bottom"] and "silent" in r["bottom"])),
        ("scene seafloor depth differs from the site bed", names(lambda r: any("scene seafloor" in n for n in r["notes"]))),
        ("seabed-origin frame (platform at z < 0: z = 0 is the bed, not the surface)",
         names(lambda r: any("seabed-origin" in n for n in r["notes"]))),
        ("no `fidelity:` key (free_field by default)", names(lambda r: r["tier_default"])),
        ("environment.bubble_model set but not simulated", names(lambda r: "NOT in sim" in r["surface"])),
        ("environment.bubble_model taken from the environment by time_spread.surface", names(lambda r: "bubble_model" in r["surface"] and "taken)" in r["surface"])),
        ("environment.bubble_model repeated by hand under time_spread.surface.bubble_loss_db", names(lambda r: "repeated by hand" in r["surface"])),
        ("loading the scenario warns", names(lambda r: r["warnings"])),
        ("a site value the tier does not simulate, said on loading (SiteNotSimulatedWarning, sonar-kvjc)",
         names(lambda r: r["site_not_simulated"])),
        ("a site value the tier does not simulate, stated under environment_overrides", names(lambda r: r["site_not_simulated_stated"])),
    ]
    for title, ns in groups:
        L.append(f"- **{title}: {len(ns)}**" + (f": {', '.join(f'`{n}`' for n in ns)}" if ns else ""))
    missing = [(r["name"], [k for k, ok in r["views"].items() if not ok]) for r in rows]
    missing = [(n, m) for n, m in missing if m]
    L.append(f"- **scenarios missing a committed view (geometry, 2-D page, 3-D, HTML): {len(missing)}**"
             + ("".join(f"; `{n}`: {', '.join(m)}" for n, m in missing)))
    return L


def block_scenarios_physics(rows) -> list:
    return _md([[f"`{r['name']}`", r["family"], r["sonar_type"], f"{r['tier']} ({r['paths_by'].split(' (')[0]})",
                 r["ssp"], r["ssp_acts"], r["surface"], r["bottom"], r["bathymetry"], r["reverberation"], r["noise"]]
                for r in rows],
               ["scenario", "family", "sonar type", "tier (paths by)", "sound speed", "profile acts", "surface", "bottom",
                "bathymetry", "reverberation", "noise"])


def block_scenarios_run(rows) -> list:
    tick = lambda b: "yes" if b else "**MISSING**"  # noqa: E731
    return _md([[f"`{r['name']}`", f"`{r['sonar']}`", r["targets"], r["motion"], r["pings"], r["pulse"], r["engines"],
                 r["backends"], r["chain"]] + [tick(r["views"][k]) for k, _ in VIEWS]
                for r in rows],
               ["scenario", "sonar", "targets", "platform", "pings", "pulse", "engines", "backends", "chain"]
               + [k for k, _ in VIEWS])


def _cell(text: str) -> str:
    return re.sub(r"\b(E\d+)\b", r"[\1]", text)


def block_capabilities(rows) -> list:
    fam_by_tier = {t: sorted({r["family"] for r in rows if r["tier"] == t}) for t in TIERS}
    head = ["group", "feature"] + [f"{t} ({', '.join(fam_by_tier[t]) or 'no scene'})" for t in TIERS] + ["note"]
    return _md([[g, f] + [_cell(c.get(t, "")) for t in TIERS] + [_cell(n)] for g, f, c, n in CAPABILITIES], head)


def block_chain() -> list:
    fams = ["FLS fan", "FLS live chain", "3-D FLS", "SAS", "long-range live chain"]
    return _md([[f] + [_cell(c[k]) for k in fams] + [_cell(n)] for f, c, n in CHAIN], ["feature"] + fams + ["note"])


def block_evidence() -> list:
    return [f"- [{k}] {_evidence_line(k)}" for k in sorted(EVIDENCE, key=lambda k: int(k[1:]))]


def block_findings() -> list:
    L = []
    for i, (title, ev, what, fix, status) in enumerate(FINDINGS, 1):
        L.append(f"{i}. **{title}.** {what}. Evidence: {', '.join(_evidence_line(e) for e in ev)}. Proposed fix: {fix}. "
                 f"**Status:** {status}.")
    return L


def block_backends() -> list:
    import importlib.util
    spec = importlib.util.spec_from_file_location("_arch", ROOT / "tools" / "architecture_diagrams.py")
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)
    rows = []
    for group, stage, host, cuda, how, _note in arch.STAGES:
        metal = arch.METAL_STAGES.get(stage)
        rows.append([group, stage, host, cuda or "-", f"{metal} (never compiled)" if metal else "-", f"`{how}`"])
    return _md(rows, ["group", "stage", "host", "CUDA", "Metal", "reached by"])


BLOCKS = {
    "counts": lambda rows: block_counts(rows),
    "attention": lambda rows: block_attention(rows),
    "capabilities": lambda rows: block_capabilities(rows),
    "chain": lambda rows: block_chain(),
    "findings": lambda rows: block_findings(),
    "evidence": lambda rows: block_evidence(),
    "backends": lambda rows: block_backends(),
    "scenarios_physics": lambda rows: block_scenarios_physics(rows),
    "scenarios_run": lambda rows: block_scenarios_run(rows),
}


def begin(name: str) -> str:
    return f"<!-- system_summary:{name} (generated by tools/system_summary.py: do not edit) -->"


def end(name: str) -> str:
    return f"<!-- /system_summary:{name} -->"


def render_blocks(rows) -> dict:
    return {k: "\n".join(fn(rows)) for k, fn in BLOCKS.items()}


def fill(text: str, blocks: dict) -> str:
    for k, body in blocks.items():
        b, e = begin(k), end(k)
        if b not in text or e not in text:
            raise ValueError(f"docs/SYSTEM_SUMMARY.md has no block {k!r}")
        head, rest = text.split(b, 1)
        _, tail = rest.split(e, 1)
        text = f"{head}{b}\n{body}\n{e}{tail}"
    return text


def build_json(rows) -> dict:
    return {"generated_by": "tools/system_summary.py", "scenarios": rows,
            "capabilities": [{"group": g, "feature": f, "tiers": c, "note": n} for g, f, c, n in CAPABILITIES],
            "chain": [{"feature": f, "families": c, "note": n} for f, c, n in CHAIN],
            "findings": [{"title": t, "evidence": e, "what": w, "fix": x, "status": st} for t, e, w, x, st in FINDINGS],
            "evidence": {k: {"file": p, "pattern": pat, "kind": kind} for k, (p, pat, kind) in EVIDENCE.items()},
            "in_progress_2026_12_04": list(IN_PROGRESS)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when the document or the JSON differs from the tree")
    args = ap.parse_args(argv)
    rows = scenarios()
    blocks = render_blocks(rows)
    doc = DOC.read_text(encoding="utf-8")
    new_doc = fill(doc, blocks)
    new_json = json.dumps(build_json(rows), indent=1, sort_keys=True) + "\n"
    if args.check:
        bad = [p for p, a, b in ((DOC, doc, new_doc), (JSON_OUT, JSON_OUT.read_text() if JSON_OUT.exists() else "", new_json)) if a != b]
        for p in bad:
            print(f"stale: {p.relative_to(ROOT)}")
        return 1 if bad else 0
    DOC.write_text(new_doc, encoding="utf-8")
    JSON_OUT.write_text(new_json, encoding="utf-8")
    print(f"wrote {DOC.relative_to(ROOT)} blocks and {JSON_OUT.relative_to(ROOT)} ({len(rows)} scenarios)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
