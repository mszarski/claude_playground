"""Save the 3-D view of a simulated scene from any run: a page and a file other viewers can read (sonar-0wl2).

Opt-in; nothing in the simulator imports this module. Three ways in:

    from gpusonar.viz import save_scene_view, run_scenario_with_view
    result = run_scenario_with_view("sst_echo_level", "out/sst_echo_level.html")      # simulate and save
    save_scene_view(result, "out/view.html", ping=0)                                   # a run you already have
    save_scene_view("sst_echo_level", "out/view.html", records=recs)                   # records read back from a file

and in a processing-chain file (`gpusonar.pipeline`): `source: {type: scenario, name: ..., scene_view: out/view.html}`
(or `scene_view: {path: ..., ping: 0, three: cdn}`), and `tools/scenario_view.py --record FILE --view PATH` for a
record container a run wrote.

What is written, per ping:

- PATH (one HTML page, `viz/page3d.py`'s, the same page as docs/figures/scenes/*.html): the sea surface and the bed,
  the projector and the hydrophones, the targets, the eigenrays of each leg coloured by path family (direct, surface
  bounces only, bottom bounces only, both) with their bounce points, the formed receive beams and the projector's
  pattern, the sound-speed profile, and a "what you are looking at" panel generated from the scene (the frame, the
  units, the tier and the program that made the rays, the families present with their colours and counts, the
  strongest arrival). A click on a ray lists its delay, level and bounces. `three="inline"` embeds three.js (MIT,
  vendored under third_party/three, docs/OPEN_SOURCE.md section 3.14): the page works without a network. With the
  package installed away from this repository the vendored copy is not there: the page then loads three.js from
  the pinned CDN and `info["three"]` says so. `three="cdn"`: a small page that needs the network.
- PATH with `.scene.json` in place of `.html` (the sidecar, `SCENE_VIEW_KIND`, `SCENE_VIEW_VERSION`): the scene trace
  (`viz/trace.py`, kind `gpusonar.scene_trace`: geometry, environment, every eigenray of each leg with its polyline
  and bounces, every two-way pair with its delay at each hydrophone, the models in force) plus the explanation, for
  any other viewer. `load_scene_view` reads it back and checks the kind and the version.

The rays are those of the run's own provider: `run_scenario_with_view` keeps the provider `make_provider` returned
for the run (the function is wrapped only to remember its result, as tools/scenario_view.py does) and the trace calls
it again for the ping's targets (its caches answer; Bellhop is not run with other settings). Records are not touched:
the view is made after the run, from copies of what it returned.
"""

from __future__ import annotations

import contextlib
import json
import os

import numpy as np

SCENE_VIEW_KIND = "gpusonar.scene_view"
SCENE_VIEW_VERSION = 1

# The page's path families and colours (viz/page3d_template.html `CLS`): kept equal by test_scene_view_api.py.
FAMILIES = {
    "direct": ("#2a78d6", "direct (no bounce)"),
    "surface": ("#1baf7a", "surface bounces only"),
    "bottom": ("#eb6834", "bottom bounces only"),
    "both": ("#8e5cc4", "surface and bottom"),
}
FRAME = ("x north, y east, z down (NED); z = 0 at the sea surface; positions in metres; times in seconds after the "
         "transmit; levels in dB re 1 m (spreading and reflection only: no absorption, no beam)")


def family(n_surface: int, n_bottom: int) -> str:
    """The path family of an eigenray by its bounce counts (the page's colour classes)."""
    if n_surface == 0 and n_bottom == 0:
        return "direct"
    if n_bottom == 0:
        return "surface"
    if n_surface == 0:
        return "bottom"
    return "both"


# --- the provider a run used ------------------------------------------------------------------------------------------

@contextlib.contextmanager
def keep_provider():
    """While open, every provider `simulator.make_provider` returns is appended to the yielded list (the function is
    wrapped to remember its result; nothing it does changes). The first is the run's."""
    from ..sim import simulator
    kept: list = []
    original = simulator.make_provider

    def remember(*args, **kwargs):
        p = original(*args, **kwargs)
        kept.append(p)
        return p
    simulator.make_provider = remember
    try:
        yield kept
    finally:
        simulator.make_provider = original


def run_scenario_with_view(name_or_config, scene_view, *, overrides: dict | None = None, output: str | None = None,
                           backend=None, engine: str | None = None, ping=0, three: str = "inline", rays: bool = True,
                           beams: bool = True, explain: bool = True, bellhop3d: bool = True):
    """`simulator.run_scenario` (the same arguments), then the 3-D view of ping `ping` (an index, a list of indices or
    "all") saved to `scene_view` (a path ending in .html), with the provider the run itself used. Returns the
    ScenarioResult unchanged; the facts of what was written are in `result.scene_view`."""
    from .. import _gpusonar as core
    from ..sim.simulator import run_scenario
    with keep_provider() as kept:
        result = run_scenario(name_or_config, overrides=overrides, output=output,
                              backend=core.Backend.Host if backend is None else backend, engine=engine)
    result.scene_view = save_scene_view(result, scene_view, ping=ping, three=three, rays=rays, beams=beams,
                                        explain=explain, engine=engine, provider=kept[0] if kept else None,
                                        bellhop3d=bellhop3d)
    return result


# --- a run from records read back -------------------------------------------------------------------------------------

def result_from_records(name_or_config, records, config_yaml: str | None = None):
    """A ScenarioResult for records a run wrote (`run_scenario(..., output=FILE)`): the scenario resolved as the run
    resolves it (the config stored in the file when `config_yaml` is given, else the scenario named), the scene
    rebuilt from its seed, the ping times from the records' time stamps (ping 0 at scenario time 0, as the run sets
    them), the platform positions from the records' poses. Nothing is simulated."""
    from .. import acoustics
    from .. import environment as site
    from ..config import load_scenario_config
    from ..sim.scene import build_scene
    from ..sim.simulator import ScenarioResult
    from ..sonar import SonarModel
    if config_yaml:
        import yaml
        from ..config import _Loader
        cfg = yaml.load(config_yaml, Loader=_Loader)  # noqa: S506 (a SafeLoader subclass; reads 38.0e3 as a number)
    elif isinstance(name_or_config, dict):
        cfg = name_or_config
    else:
        cfg = load_scenario_config(name_or_config, None, expand=False)
    cfg = acoustics.resolve_sea_state(cfg)
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = site.apply_to_scenario(cfg, env, sonar)
    scene = build_scene(cfg.get("scene", []), np.random.default_rng(int(cfg.get("seed", 0))))
    records = list(records)
    t_ns = np.asarray([int(r.transmit.time_ns) for r in records], dtype=np.int64)
    times = (t_ns - t_ns[0]) / 1e9 if len(t_ns) else np.zeros(0)
    pos = np.asarray([r.tx_position() for r in records], float)
    return ScenarioResult(records, scene, {**cfg, "environment": env}, pos, times=np.asarray(times, float))


def read_record_file(path: str):
    """(records, the config the run stored) of a record container (`run_scenario(..., output=path)`)."""
    from ..sources.container import ContainerSource
    with ContainerSource(path) as src:
        info = src.info
        return list(src), getattr(info, "config_yaml", None) or None


# --- the explanation ------------------------------------------------------------------------------------------------

def _fmt(v, nd=1):
    return "-" if v is None else f"{float(v):.{nd}f}"


def explain_trace(trace: dict) -> dict:
    """What a page of `trace` shows, in words generated from the scene: {frame, tier, rays_by, families [{key, colour,
    what, out, back, one_way, direct}], text [sentences]}. Every number is the trace's own."""
    s, e = trace["sonar"], trace.get("environment") or {}
    rb = trace.get("rays_by") or {}
    counts = {k: {"legs": 0, "one_way": 0, "direct": 0} for k in FAMILIES}
    drawn = 0
    for leg in trace.get("legs") or []:
        for which in ("out", "back"):
            for r in leg[which]:
                counts[family(r["n_surface"], r["n_bottom"])]["legs"] += 1
                drawn += r.get("polyline") is not None or bool(r.get("bellhop3d"))
    for o in trace.get("oneway") or []:
        for r in o["rays"]:
            counts[family(r["n_surface"], r["n_bottom"])]["one_way"] += 1
    if trace.get("direct"):
        for r in trace["direct"]["rays"]:
            counts[family(r["n_surface"], r["n_bottom"])]["direct"] += 1
    fams = [{"key": k, "colour": FAMILIES[k][0], "what": FAMILIES[k][1], **counts[k]} for k in FAMILIES]
    proj = s["projector"]
    hyd = np.asarray(s["hydrophones"], float)
    ref = hyd.mean(axis=0)
    text = []
    band = s.get("band_hz") or [s.get("center_frequency"), s.get("center_frequency")]
    mode = {"fls": "forward-looking (FLS)", "sas": "synthetic-aperture (SAS)", "flank": "flank-array"}.get(s.get("mode"), s.get("mode") or "")
    text.append(f"A {mode} sonar ({s.get('name')}, {float(band[0]) / 1e3:.1f} to {float(band[1]) / 1e3:.1f} kHz, "
                f"{len(hyd)} hydrophone{'s' if len(hyd) != 1 else ''}) with its projector at x {proj[0]:.1f}, y {proj[1]:.1f} m, "
                f"{proj[2]:.1f} m below the surface; the array's centre at {ref[2]:.1f} m depth.")
    bz = e.get("bottom_z") if e.get("bottom_z") is not None else e.get("bottom_z_site")
    water = (f"The water is {bz:.1f} m deep under the sonar" if bz is not None else "The water has no bed in the propagation")
    if e.get("ssp"):
        c = [float(v) for v in e["ssp"].get("c") or []]
        water += f"; the sound speed runs {min(c):.1f} to {max(c):.1f} m/s with depth (the panel's profile)" if c else ""
    else:
        water += f"; one sound speed, {_fmt(e.get('sound_speed'))} m/s"
    if e.get("bathymetry_note"):
        water += f"; {e['bathymetry_note']}"
    text.append(water + ".")
    tg = trace.get("targets") or []
    if tg:
        parts = []
        for t in tg[:6]:
            q = np.asarray(t["position"], float)
            d = q[:2] - np.asarray(proj[:2], float)
            brg = (np.degrees(np.arctan2(d[1], d[0])) + 360.0) % 360.0
            parts.append(f"{t['label']} at {np.linalg.norm(d):.1f} m range, bearing {brg:.0f} deg from north, {q[2]:.1f} m deep")
        text.append(f"{len(tg)} target{'s' if len(tg) != 1 else ''} (red dots): " + "; ".join(parts)
                    + (" and more" if len(tg) > 6 else "") + ".")
    elif trace.get("oneway"):
        text.append("No echo target: the sonar listens to "
                    + ", ".join(o["label"] for o in trace["oneway"]) + " (one-way sources, purple).")
    else:
        text.append("No target returns an echo at this ping.")
    text.append(f"Tier {trace.get('tier')}: the rays are made by {rb.get('text') or 'the tier provider'}"
                + (" (a direct ray is straight in one sound speed, curved where the profile bends it)." if e.get("ssp") else "."))
    present = [f for f in fams if f["legs"] + f["one_way"] + f["direct"]]
    if present:
        text.append("Eigenrays by path family: " + "; ".join(
            f"{f['what']} {f['legs'] + f['one_way'] + f['direct']}" for f in present)
            + f" ({drawn} of the targets' eigenrays have a path to draw; solid: projector to target, dashed: target "
              "back to the array).")
    pairs = trace.get("pairs") or []
    if pairs:
        best = max(pairs, key=lambda p: p["level_db"])
        text.append(f"{len(pairs)} two-way arrivals; the strongest at {best['delay_s']:.6f} s after the transmit "
                    f"({best['level_db']:.1f} dB re 1 m, {family(best['n_surface'], best['n_bottom'])} family).")
    b = trace.get("beams")
    if b:
        st = b.get("steered") or []
        text.append(f"The receive beams the processing forms (blue fans: {len(st)} drawn"
                    + (f", aperture {b['aperture_m']:.2f} m" if b.get("aperture_m") else "")
                    + ") and the projector's pattern" + (f": {b['projector_text']}" if b.get("projector_text") else "") + ".")
    v = trace.get("view") or {}
    if v.get("note"):
        text.append(f"Ping shown: {v['note']}.")
    return {"frame": FRAME, "tier": trace.get("tier"), "rays_by": rb, "families": fams, "text": text}


# --- saving -----------------------------------------------------------------------------------------------------------

def _sidecar_path(path: str) -> str:
    root, ext = os.path.splitext(path)
    return (root if ext.lower() in (".html", ".htm") else path) + ".scene.json"


def _ping_list(ping, n: int) -> list[int]:
    if isinstance(ping, str):
        if ping != "all":
            raise ValueError(f"ping: an index, a list of indices or 'all', not {ping!r}")
        return list(range(n))
    idx = [int(ping)] if np.isscalar(ping) else [int(p) for p in ping]
    for i in idx:
        if not 0 <= i < n:
            raise IndexError(f"ping {i}: the run has {n} ping(s)")
    return idx


def _three(three: str | None) -> tuple[str | None, str]:
    from . import page3d
    if three in (None, "inline", "embed"):
        if os.path.exists(page3d.VENDORED):
            return page3d.VENDORED, "inline (the vendored three.js, MIT; works offline)"
        if three == "embed":
            raise FileNotFoundError(f"no vendored three.js at {page3d.VENDORED}")
        return None, f"cdn: no vendored copy at {page3d.VENDORED} (the package is installed away from the repository); the page loads {page3d.THREE_CDN}"
    if three == "cdn":
        return None, f"cdn ({page3d.THREE_CDN}; needs the network)"
    return three, f"inline ({three})"


def save_scene_view(source, path: str, *, records=None, ping=0, rays: bool = True, beams: bool = True,
                    explain: bool = True, three: str | None = "inline", engine: str | None = None, provider=None,
                    overrides: dict | None = None, backend=None, bellhop3d: bool = True, sidecar: bool = True):
    """Write the 3-D view of one ping (or several) and its sidecar JSON; returns the facts of what was written.

    `source`: a ScenarioResult (a run you have: pass `provider`, the one its run used, for its caches; else the tier's
    provider is built again from the run's resolved config, the same settings), or a scenario name, path or config
    dict: with `records` (read back from a file, `read_record_file`) nothing is simulated; without, the scenario is
    run first (`run_scenario_with_view`, `overrides`, `backend`, `engine`). `ping`: an index, a list or "all"; with
    more than one, PATH gains `.ping<NNN>` before `.html`. `rays=False`: eigenrays without polylines (delays only);
    `beams=False`: no receive beams; `explain=False`: no explanation panel. `three`: "inline" (default; the vendored
    three.js embedded, offline), "cdn", or a path to a local copy of the three.js module."""
    from ..sim.simulator import ScenarioResult
    from . import page3d, scene3d
    from . import trace as tr
    if not isinstance(source, ScenarioResult):
        if records is None:
            res = run_scenario_with_view(source, path, overrides=overrides, backend=backend, engine=engine, ping=ping,
                                         three=three, rays=rays, beams=beams, explain=explain, bellhop3d=bellhop3d)
            return res.scene_view
        source = result_from_records(source, records)
    result = source
    lib, three_note = _three(three)
    idx = _ping_list(ping, len(result.records))
    out = []
    for i in idx:
        p = path
        if len(idx) > 1:
            root, ext = os.path.splitext(path)
            p = f"{root}.ping{i:03d}{ext or '.html'}"
        view = {"note": f"ping {i} of {len(result.records)} as the run simulated it", "ping": i,
                "n_pings": len(result.records), "track": result.true_positions}
        trace = tr.build_trace(result, ping=i, engine=engine, rays=rays, base_provider=provider, view=view)
        if not beams:
            trace["beams"] = None
            trace["missing"].append("receive beams: not drawn (beams=False)")
        cfg = result.config
        prov = provider if provider is not None else tr.provider_for(result, engine)
        scene3d.enrich(trace, parts=(cfg, prov, result.scene), bellhop3d=bellhop3d)
        if explain:
            trace["explain"] = explain_trace(trace)
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        info = page3d.write_page(trace, p, three=lib, png="", index=None)
        info.update(path=p, three=three_note, ping=i, tier=trace["tier"], rays_by=trace.get("rays_by"))
        if sidecar:
            sp = _sidecar_path(p)
            write_sidecar(trace, sp)
            info["sidecar"] = sp
            info["sidecar_bytes"] = os.path.getsize(sp)
        out.append(info)
    return out[0] if len(out) == 1 else out


def _json_safe(v):
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json_safe(v.tolist())
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return v if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, complex):
        return [v.real, v.imag]
    return v


def write_sidecar(trace: dict, path: str) -> None:
    """The sidecar: {kind: SCENE_VIEW_KIND, version, frame, trace (kind gpusonar.scene_trace), explain}."""
    doc = {"kind": SCENE_VIEW_KIND, "version": SCENE_VIEW_VERSION, "frame": FRAME,
           "trace": {k: v for k, v in trace.items() if k != "explain"}, "explain": trace.get("explain")}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(doc), f, separators=(",", ":"))


def load_scene_view(path: str) -> dict:
    """A sidecar read back; refuses another kind or a newer version."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("kind") != SCENE_VIEW_KIND:
        raise ValueError(f"{path}: not a scene view (kind {doc.get('kind')!r}, expected {SCENE_VIEW_KIND!r})")
    if int(doc.get("version", 0)) > SCENE_VIEW_VERSION:
        raise ValueError(f"{path}: scene view version {doc.get('version')} is newer than this reader's {SCENE_VIEW_VERSION}")
    return doc
