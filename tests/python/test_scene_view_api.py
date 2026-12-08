"""The 3-D scene view saved from a running simulation (python/gpusonar/viz/view.py; sonar-0wl2).

What is held: `run_scenario_with_view` / `save_scene_view` write one HTML page and a sidecar JSON that hold the expected
objects (the sea surface, the bed or the site depth, the projector and the hydrophones, at least one drawn ray of every
path family the tier gives the scene, the legend and the "what you are looking at" text, the frame, the program that
made the rays) on one scene per tier family: free-field FLS, image-source flank, SAS, the `refracted` tier (curved rays,
drawn since this package), the `eigenray` tier with the own tracer (`paths: own`, no Bellhop needed), and a passive
scene (one-way sources); the simulated records are bit for bit those of the same run without the view, and the
simulator's `make_provider` is restored; the sidecar reads back and refuses another kind or a newer version; the
pipeline's `scene_view` key and `tools/scenario_view.py --record` write the same view; the refracted tier's drawn rays
bounce where their counts say, on the boundaries, end on the target and take the provider's delay along their arcs.
All tiny pings (one ping, no reverberation, no noise): seconds each.
"""

import json
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest
from gpusonar.config import deep_merge, load_scenario_config
from gpusonar.sim import engine as sim_engine
from gpusonar.sim import simulator
from gpusonar.viz import catalogue
from gpusonar.viz import view as v

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
QUICK = {"reverberation": [], "receiver": {"ambient_noise": {"level_db": 0.0}}}


def _overrides(name):
    plan = catalogue.view_plan(load_scenario_config(name, None, expand=False), quick=True)
    return deep_merge(plan["overrides"], QUICK)


def _save(name, tmp_path, **kw):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return v.run_scenario_with_view(name, str(tmp_path / f"{name}.html"), overrides=_overrides(name),
                                            three=kw.pop("three", "cdn"), **kw)
    except sim_engine.EngineUnavailable as exc:
        pytest.skip(str(exc))


def _blob(path):
    text = open(path, encoding="utf-8").read()
    return text, json.loads(text.split('<script type="application/json" id="trace">', 1)[1].split("</script>", 1)[0]
                            .replace("<\\/", "</"))


# scene, tier, path families the page must draw for the echo legs (or the one-way rays), what made the rays
CASES = [
    ("fls_120k_cross_narrow_avoidance", "free_field", {"direct"}, "closed form"),
    ("sst_echo_level", "image_source", {"direct", "surface", "bottom"}, "closed form"),
    ("point_grid_sas_auv", "free_field", {"direct"}, "closed form"),
    ("sas_auv_thermocline", "refracted", {"direct", "surface", "bottom"}, "closed form"),
    ("flank_trial_100m", "eigenray", {"direct", "surface", "bottom", "both"}, "own tracer"),
    ("sst_asiaex", "image_source", {"direct", "surface", "bottom"}, "closed form"),             # passive: one way
]


@pytest.mark.parametrize("name, tier, families, maker", CASES, ids=[c[0] for c in CASES])
def test_saved_view_holds_the_scene(name, tier, families, maker, tmp_path):
    result = _save(name, tmp_path)
    info = result.scene_view
    assert info["tier"] == tier and info["rays_by"]["program"] == maker
    text, data = _blob(info["path"])
    # surface, bed (or the site's depth), projector and array
    e = data["environment"]
    assert e["surface_z"] == 0.0
    assert e.get("bottom_z") is not None or e.get("bottom_z_site") is not None or tier == "free_field"
    assert len(data["sonar"]["projector"]) == 3 and len(data["sonar"]["hydrophones"]) >= 1
    # rays: at least one drawn ray of every family the tier gives this scene
    rays = [r for leg in data["legs"] for w in ("out", "back") for r in leg[w]]
    if not rays:                                                   # a passive scene: the one-way rays
        rays = [r for o in data["oneway"] for r in o["rays"]]
        assert data["oneway"], "a scene without targets has its one-way sources"
    drawn = {v.family(r["ns"], r["nb"]) for r in rays if r["line"]}
    assert families <= drawn, (families, drawn)
    for r in rays:
        assert len(r["line"]) >= 2 and len(r["bounces"]) == r["ns"] + r["nb"]
    # the explanation, the frame, the legend and what made the rays
    x = data["explain"]
    assert x["frame"].startswith("x north, y east, z down") and "z = 0 at the sea surface" in x["frame"]
    assert any(f"Tier {tier}" in t for t in x["text"]) and data["rays_by"]["program"] == maker
    assert {f["key"] for f in x["families"] if f["legs"] + f["one_way"] + f["direct"]} >= families
    assert "what you are looking at" in text and "hover a ray" in text and "polarLobe" in text
    if tier == "eigenray":
        assert all("own tracer" in (r.get("path") or "") for r in rays)
    if tier == "refracted":
        assert e["ssp"] and len(e["ssp"]["z"]) >= 2 and e["bottom_z"] is not None


def test_records_are_unchanged_by_the_view_and_the_provider_is_restored(tmp_path):
    name = "sas_auv_thermocline"
    original = simulator.make_provider
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = simulator.run_scenario(name, overrides=_overrides(name))
    viewed = _save(name, tmp_path)
    assert simulator.make_provider is original
    assert len(plain.records) == len(viewed.records)
    for a, b in zip(plain.records, viewed.records):
        assert np.array_equal(np.asarray(a.samples.array), np.asarray(b.samples.array))      # bit for bit
        assert a.transmit.time_ns == b.transmit.time_ns
    assert os.path.exists(viewed.scene_view["path"]) and os.path.exists(viewed.scene_view["sidecar"])


def test_sidecar_round_trips_and_refuses_other_files(tmp_path):
    result = _save("sst_echo_level", tmp_path)
    info = result.scene_view
    assert info["sidecar"].endswith("sst_echo_level.scene.json")
    doc = v.load_scene_view(info["sidecar"])
    assert doc["kind"] == v.SCENE_VIEW_KIND and doc["version"] == v.SCENE_VIEW_VERSION
    tr = doc["trace"]
    assert tr["kind"] == "gpusonar.scene_trace" and tr["scenario"] == "sst_echo_level"
    again = tmp_path / "again.scene.json"
    v.write_sidecar(dict(tr, explain=doc["explain"]), str(again))
    assert v.load_scene_view(str(again)) == doc                                   # written, read, written: the same
    # every drawn ray of the page is in the sidecar with its full polyline
    _, data = _blob(info["path"])
    for leg, pleg in zip(tr["legs"], data["legs"]):
        for w in ("out", "back"):
            ks = {r["k"]: r for r in leg[w]}
            for r in pleg[w]:
                assert np.allclose(ks[r["k"]]["polyline"][-1], r["line"][-1], atol=0.006)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"kind": "other", "version": 1}))
    with pytest.raises(ValueError, match="not a scene view"):
        v.load_scene_view(str(bad))
    bad.write_text(json.dumps(dict(doc, version=v.SCENE_VIEW_VERSION + 1)))
    with pytest.raises(ValueError, match="newer"):
        v.load_scene_view(str(bad))


def test_several_pings_and_options(tmp_path):
    name = "point_grid_sas_auv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = simulator.run_scenario(name, overrides=deep_merge(QUICK, {"pings": {"count": 3}}))
    out = v.save_scene_view(result, str(tmp_path / "p.html"), ping="all", three="cdn", beams=False, explain=False)
    assert [o["ping"] for o in out] == [0, 1, 2]
    for o in out:
        assert o["path"].endswith(f".ping{o['ping']:03d}.html") and os.path.exists(o["sidecar"])
        _, data = _blob(o["path"])
        assert data["beams"] is None and data["explain"] is None
    with pytest.raises(IndexError):
        v.save_scene_view(result, str(tmp_path / "q.html"), ping=3)


def test_inline_three_is_embedded_when_vendored(tmp_path):
    from gpusonar.viz import page3d
    if not os.path.exists(page3d.VENDORED):
        pytest.skip("no vendored three.js (third_party/three)")
    result = _save("sst_echo_level", tmp_path, three="inline")
    text = open(result.scene_view["path"], encoding="utf-8").read()
    assert 'id="three-src"' in text and "cdn.jsdelivr.net" not in text.split('<script type="module">', 1)[1][:400]
    assert result.scene_view["three"].startswith("inline")


def test_pipeline_scene_view_key_writes_the_view(tmp_path):
    from gpusonar import pipeline
    name = "sst_echo_level"
    log = pipeline._Log(None)
    path = tmp_path / "pipe.html"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recs = pipeline._load_records({"type": "scenario", "name": name, "overrides": _overrides(name),
                                       "scene_view": {"path": str(path), "three": "cdn"}}, log)
        plain = simulator.run_scenario(name, overrides=_overrides(name))
    assert path.exists() and (tmp_path / "pipe.scene.json").exists()
    assert any(e["event"] == "scene_view" for e in log.entries)
    for a, b in zip(recs, plain.records):
        assert np.array_equal(np.asarray(a.samples.array), np.asarray(b.samples.array))


def test_record_file_view_equals_the_runs(tmp_path):
    name = "sst_echo_level"
    h5 = tmp_path / "run.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = simulator.run_scenario(name, overrides=_overrides(name), output=str(h5))
    direct = v.save_scene_view(result, str(tmp_path / "direct.html"), three="cdn")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    proc = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "scenario_view.py"), "--record", str(h5),
                           "--view", str(tmp_path / "from_file.html"), "--three", "cdn"],
                          capture_output=True, text=True, env=env, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    a = v.load_scene_view(direct["sidecar"])["trace"]
    b = v.load_scene_view(str(tmp_path / "from_file.scene.json"))["trace"]
    assert [p["delay_s"] for p in a["pairs"]] == pytest.approx([p["delay_s"] for p in b["pairs"]], abs=1e-12)
    assert np.allclose(a["sonar"]["hydrophones"], b["sonar"]["hydrophones"]) and a["tier"] == b["tier"]


def test_refracted_rays_bounce_where_their_counts_say_and_take_the_delay(tmp_path):
    from gpusonar.sim import refraction
    result = _save("fls_120k_thermocline", tmp_path)
    tr = v.load_scene_view(result.scene_view["sidecar"])["trace"]
    bottom = tr["environment"]["bottom_z"]
    prof = refraction.LayeredProfile(tr["environment"]["ssp"]["z"], tr["environment"]["ssp"]["c"], bottom)
    n = 0
    for leg in tr["legs"]:
        target = np.asarray(tr["targets"][leg["target"]]["position"])
        for w in ("out", "back"):
            for r in leg[w]:
                line = np.asarray(r["polyline"])
                assert np.allclose(line[-1], target, atol=1e-6)
                assert sum(b["boundary"] == "surface" for b in r["bounces"]) == r["n_surface"]
                assert sum(b["boundary"] == "bottom" for b in r["bounces"]) == r["n_bottom"]
                for b in r["bounces"]:
                    assert b["xyz"][2] == pytest.approx(0.0 if b["boundary"] == "surface" else bottom, abs=1e-9)
                    assert any(np.allclose(b["xyz"], q, atol=1e-9) for q in line)
                seg = np.diff(line, axis=0)
                ds = np.linalg.norm(seg, axis=1)
                zm = 0.5 * (line[1:, 2] + line[:-1, 2])
                t = float(np.sum(ds / prof.c(zm)))                            # chords: a little short of the arcs
                assert t == pytest.approx(r["delay_s"], rel=2e-4), (t, r["delay_s"])
                n += 1
    assert n >= 8


def test_page_families_are_the_templates_colours():
    tpl = open(os.path.join(ROOT, "python", "gpusonar", "viz", "page3d_template.html"), encoding="utf-8").read()
    for key, (colour, what) in v.FAMILIES.items():
        assert f"{key}:['{colour}','{what}']" in tpl, key


def test_saved_page_script_parses(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    result = _save("sas_auv_thermocline", tmp_path)
    html = open(result.scene_view["path"], encoding="utf-8").read()
    mjs = tmp_path / "m.mjs"
    mjs.write_text(html.split('<script type="module">', 1)[1].split("</script>", 1)[0], encoding="utf-8")
    chk = subprocess.run([node, "--check", str(mjs)], capture_output=True, text=True, timeout=30)
    assert chk.returncode == 0, chk.stderr


def test_models_name_the_program_that_made_the_paths(tmp_path):
    # The visual review (sonar-9b1v): every eigenray page said "Bellhop (GPL-3)" for scenes that run `paths: own`.
    tr = v.load_scene_view(_save("flank_trial_100m", tmp_path).scene_view["sidecar"])["trace"]
    prop = tr["models"][0]
    assert prop["area"] == "propagation" and prop["model"] == "eigenray" and "own 2-D eigenray tracer" in prop["what"] and "Bellhop (GPL-3" not in prop["source"]
    assert tr["rays_by"]["program"] == "own tracer"


def test_refracted_2d_page_has_the_profile_the_bed_and_the_rays(tmp_path):
    # The visual review: the refracted 2-D pages drew a straight profile, "the tier has no bottom" and no ray.
    from gpusonar.viz import page2d
    result = _save("fls_120k_thermocline", tmp_path)
    tr = v.load_scene_view(result.scene_view["sidecar"])["trace"]
    e = tr["environment"]
    assert e["bottom_z"] == pytest.approx(60.0) and max(e["ssp"]["c"]) - min(e["ssp"]["c"]) > 5.0
    assert all(r["polyline"] is not None for leg in tr["legs"] for w in ("out", "back") for r in leg[w])
    drawn = page2d.draw_page(tr, result.records[0], str(tmp_path / "p.png"))
    assert os.path.getsize(tmp_path / "p.png") > 5_000 and drawn.get("rays", 1) > 0
