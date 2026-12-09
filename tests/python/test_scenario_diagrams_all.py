"""Verification of the complete 108-scenario visual atlas and diagram tools.

Checks that every scenario in ``configs/scenarios/*.yaml`` has all four committed
visual artefacts on disk (2-D geometry diagram, static 3-D scene/multipath/beam
diagram, GPU-simulated 2-D ray/signal page, and interactive 3-D WebGL page),
that ``docs/figures/scenes/index.json`` and ``index.html`` cover all 108 without
errors or stray sidecars, that ``docs/SCENARIO_ATLAS.md`` and ``docs/SCENARIOS.md``
link all four views for every scenario, and that the diagram tools handle
site-resolved, one-way, short-range, mirror-wall and 3-D bathymetry scenes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCENARIO_DIR = os.path.join(ROOT, "configs", "scenarios")
SCENARIOS = sorted(f[:-5] for f in os.listdir(SCENARIO_DIR) if f.endswith(".yaml"))
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _load_tool(relpath: str, modname: str):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(ROOT, relpath))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_177_scenarios_have_four_visual_artefacts():
    assert len(SCENARIOS) == 177  # 172 before sonar-pygu 3, sonar-0r95 1, sonar-iiql 1; 141 before wave 10's 31 (sonar-h8wx 9, sonar-pavk 16, sonar-z25q 5, sonar-mrjd 1); 132 before sonar-umqd's nine realistic-environment twins; 128 before sonar-kvjc's four equivalence scenes; 122 before sonar-v3at's three line-array twins and three narrow-mode Mills-cross scenes; 120 before sonar-cto5's fls_330k_3d_thermocline and its twin
    diag_dir = os.path.join(ROOT, "docs", "scenarios")
    scenes_dir = os.path.join(ROOT, "docs", "figures", "scenes")
    for name in SCENARIOS:
        p_geom = os.path.join(diag_dir, f"{name}.png")
        p_2d = os.path.join(scenes_dir, f"{name}.png")
        p_3d = os.path.join(scenes_dir, f"{name}_3d.png")
        p_html = os.path.join(scenes_dir, f"{name}.html")
        for p in (p_geom, p_2d, p_3d):
            assert os.path.isfile(p), f"missing PNG: {p}"
            assert os.path.getsize(p) > 5_000, f"unexpectedly small PNG: {p}"
            with open(p, "rb") as fh:
                assert fh.read(8) == PNG_MAGIC, f"invalid PNG header: {p}"
        assert os.path.isfile(p_html), f"missing 3-D HTML: {p_html}"
        assert os.path.getsize(p_html) > 10_000, f"unexpectedly small HTML: {p_html}"
        with open(p_html, encoding="utf-8") as fh:
            text = fh.read()
        assert 'id="trace"' in text and "polarLobe" in text, f"missing 3-D beam script in {p_html}"


def test_scenes_index_covers_all_177_without_errors_or_stray_sidecars():
    scenes_dir = os.path.join(ROOT, "docs", "figures", "scenes")
    idx_json = os.path.join(scenes_dir, "index.json")
    idx_html = os.path.join(scenes_dir, "index.html")
    assert os.path.isfile(idx_json) and os.path.isfile(idx_html)

    rows = json.load(open(idx_json, encoding="utf-8"))
    assert [r["scenario"] for r in rows] == sorted(r["scenario"] for r in rows) or len(rows) == 177
    assert sorted(r["scenario"] for r in rows) == SCENARIOS
    for r in rows:
        assert "error" not in r, f"scene page error in {r['scenario']}: {r.get('error')}"
        assert "html_error" not in r, f"3-D HTML error in {r['scenario']}: {r.get('html_error')}"
        assert isinstance(r.get("html"), dict) and r["html"].get("bytes", 0) > 10_000

    html = open(idx_html, encoding="utf-8").read()
    for name in SCENARIOS:
        assert f"{name}.png" in html, f"{name}.png missing from scenes/index.html"
        assert f"{name}.html" in html, f"{name}.html missing from scenes/index.html"
    for href in re.findall(r"href=['\"]([^'\"#]+)['\"]", html):
        if "://" in href:
            continue
        assert os.path.exists(os.path.join(scenes_dir, href)), f"broken link in scenes/index.html: {href}"

    # Preserved audio/chain assets remain, and no stray trace/facts JSON or extra .audio dirs exist.
    assert os.path.isdir(os.path.join(scenes_dir, "flank_trial_100m.audio"))
    assert os.path.isdir(os.path.join(scenes_dir, "chain"))
    entries = os.listdir(scenes_dir)
    stray = [
        e for e in entries
        if e.endswith((".trace.json", ".facts.json"))
        or (e.endswith(".audio") and e != "flank_trial_100m.audio")
        or e == "thumbs"
    ]
    assert stray == [], f"stray files/dirs in docs/figures/scenes: {stray}"


def test_transmission_loss_json_is_finite():
    tl_path = os.path.join(ROOT, "docs", "scenarios", "transmission_loss.json")
    data = json.load(open(tl_path, encoding="utf-8"))
    assert len(data) >= 30
    for name, rec in data.items():
        assert name in SCENARIOS
        assert rec["target_range_m"] > 0.0
        assert isinstance(rec["one_way_loss_db"], (int, float))
        assert 0.0 <= float(rec["one_way_loss_db"]) < 200.0


def test_atlas_and_scenarios_doc_link_all_four_views_for_every_scenario():
    docs_dir = os.path.join(ROOT, "docs")
    atlas_path = os.path.join(docs_dir, "SCENARIO_ATLAS.md")
    scen_path = os.path.join(docs_dir, "SCENARIOS.md")
    assert os.path.isfile(atlas_path)
    atlas = open(atlas_path, encoding="utf-8").read()
    scen = open(scen_path, encoding="utf-8").read()

    for doc_name, text in (("SCENARIO_ATLAS.md", atlas), ("SCENARIOS.md", scen)):
        for name in SCENARIOS:
            for rel in (
                f"scenarios/{name}.png",
                f"figures/scenes/{name}_3d.png",
                f"figures/scenes/{name}.png",
                f"figures/scenes/{name}.html",
            ):
                assert f"]({rel})" in text, f"{doc_name} missing link {rel}"
        for m in re.finditer(r"\]\(([^)#\s]+)\)", text):
            target = m.group(1)
            if "://" in target or target.startswith("/"):
                continue
            assert os.path.exists(os.path.join(docs_dir, target)), f"broken link in {doc_name}: {target}"


def test_diagram_and_3d_beam_tools_handle_edge_scenarios(tmp_path):
    diag = _load_tool("tools/scenario_diagrams.py", "scenario_diagrams_mod")
    b3d = _load_tool("tools/scenario_beams_3d.py", "scenario_beams_3d_mod")

    for name in ("flank_12km_deep", "asiaex_dahl_2004", "flank_short_range_mode", "fls_120k_quay_multipath", "flank_seamount_3d"):
        out_g = tmp_path / f"{name}_geom.png"
        diag.draw(name, out_g)
        assert out_g.is_file() and out_g.stat().st_size > 5_000

        out_3d = tmp_path / f"{name}_3d.png"
        info = b3d.render_scenario_3d(name, str(out_3d))
        assert out_3d.is_file() and info["bytes"] > 5_000


def test_scenario_view_backend_flag_defaults_to_host():
    sview = _load_tool("tools/scenario_view.py", "scenario_view_mod")
    import gpusonar._gpusonar as core

    assert sview._backend("host") == core.Backend.Host
    expected_auto = core.Backend.Cuda if core.cuda_available() else core.Backend.Host
    assert sview._backend("auto") == expected_auto

    help_out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "scenario_view.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--backend {host,cuda,auto}" in help_out.stdout
