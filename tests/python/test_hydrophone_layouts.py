"""Hydrophone layouts, 2-D/3-D beam visualizations, interactive 3-D WebGL explorer, and docs/HYDROPHONE_LAYOUTS.md.

Verifies:
- Every base sonar and `*_clocks` variant in `configs/sonars/*.yaml` is covered and read programmatically via `SonarModel.load`.
- Element counts, 3-D body-NED positions, pitches, frequencies, and channel-board maps match `SonarModel` and `buildspec`.
- All 7 layout & 3-D beam PNGs plus `beams_3d_viewer.html` exist under `docs/layouts/` and are embedded/linked in `docs/HYDROPHONE_LAYOUTS.md`.
- All 14 `docs/design/build_*_{hardware,timing}.png` stage diagrams (including `face_3x32_ss5`) exist and are linked.
- Exact 3-D beam physics: `directivity.hpp` -3 dB FWHM, 6 kHz Popoto azimuth grating lobe (`sonar-68e`), and unequal 3-row Vernier elevation cancellation.
"""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from gpusonar import buildspec as bs
from gpusonar.sonar import SonarModel

pytest.importorskip("matplotlib")
ROOT = pathlib.Path(__file__).resolve().parents[2]

EXPECTED_LAYOUT_PNGS = [
    "overview_all_sonars.png",
    "fls_arrays.png",
    "sas_and_subbottom_arrays.png",
    "popoto_and_flank_arrays.png",
    "beam_patterns_and_grating_lobes.png",
    "formed_beams_3d.png",
    "beams_3d_gallery.png",
    "beams_3d_steered_and_vernier.png",
]


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def png_dimensions(path: pathlib.Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a valid PNG"
    assert data[12:16] == b"IHDR"
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def test_every_sonar_yaml_is_covered_and_matches_sonar_model():
    hld = load_tool("hydrophone_layout_diagrams")
    all_stems = sorted(p.stem for p in (ROOT / "configs" / "sonars").glob("*.yaml"))
    base_names, clock_names = hld.discover_sonars()
    assert sorted(base_names + clock_names) == all_stems
    assert len(base_names) == 39 and len(clock_names) >= 12      # 33 -> 39: the six Mills-cross FLS (sonar-v3at); 28 -> 33: the five 3 x 40 candidates (sonar-qr88)
    assert all(not s.endswith("_clocks") for s in base_names)
    assert all(s.endswith("_clocks") for s in clock_names)

    summaries = {name: hld.sonar_summary(name) for name in base_names}
    grouped = [it["name"] for _, items in hld.ordered_base_sonars(summaries) for it in items]
    assert sorted(grouped) == base_names  # every non-_clocks sonar appears in the overview grouping exactly once

    for name, meta in summaries.items():
        m = SonarModel.load(name)
        assert meta["n_channels"] == m.n_elements
        assert np.allclose(meta["positions_all"], m.positions, atol=1e-12)
        assert meta["fc_hz"] == pytest.approx(m.center_frequency)
        assert meta["bandwidth_hz"] == pytest.approx(m.bandwidth)
        assert meta["sample_rate_hz"] == pytest.approx(m.sample_rate)
        assert np.allclose(meta["boresight"], m.boresight, atol=1e-12)
        assert np.array_equal(meta["channel_board"], m.channel_board)

    # Specific architectural invariants from configs/sonars/*.yaml:
    assert summaries["popoto_4x7"]["n_channels"] == 32
    assert summaries["popoto_4x7"]["n_hydrophones"] == 28
    assert summaries["popoto_4x7"]["dedicated_ref_channels"] == [7, 15, 23, 31]
    assert summaries["l12_5d"]["mux_groups"] == [list(range(0, 64)), list(range(64, 128))]
    assert summaries["popoto_long_range_3row"]["row_heights_up_m"] == pytest.approx([-0.75, -0.20, 0.75])
    assert summaries["popoto_long_range_3row"]["row_z_ned_m"] == pytest.approx([0.75, 0.20, -0.75])


def test_markdown_reference_is_up_to_date_and_all_links_exist():
    hld = load_tool("hydrophone_layout_diagrams")
    bd = load_tool("build_diagrams")
    doc_path = ROOT / "docs" / "HYDROPHONE_LAYOUTS.md"
    assert doc_path.exists()
    text = doc_path.read_text(encoding="utf-8")
    assert text == hld.markdown_reference(), "docs/HYDROPHONE_LAYOUTS.md is out of date: run `python3 tools/hydrophone_layout_diagrams.py --doc-only`"

    base_names, clock_names = hld.discover_sonars()
    for name in base_names + clock_names:
        assert f"`{name}`" in text, f"{name} missing from docs/HYDROPHONE_LAYOUTS.md"

    # Every PNG and HTML under docs/layouts/ must be embedded/linked
    for fname in [*EXPECTED_LAYOUT_PNGS, "beams_3d_viewer.html"]:
        assert f"layouts/{fname}" in text, fname
        p = ROOT / "docs" / "layouts" / fname
        assert p.exists() and p.stat().st_size > 10_000, p

    # All 14 build_*_{hardware,timing}.png diagrams (including Stage 6b `face_3x32_ss5`) must exist and be linked
    assert any(stem == "face_3x32_ss5" for *_, stem in bd.STAGES)
    for _, _, _, stem in bd.STAGES:
        for kind in ("hardware", "timing"):
            rel = f"design/build_{stem}_{kind}.png"
            assert rel in text, rel
            p = ROOT / "docs" / rel
            assert p.exists() and p.stat().st_size > 20_000, p

    # Resolve every relative markdown link/image in docs/HYDROPHONE_LAYOUTS.md
    targets = re.findall(r"!?\[[^\]]*\]\(([^)#]+)\)", text)
    assert len(targets) >= 22
    for rel in targets:
        if rel.startswith(("http://", "https://")):
            continue
        resolved = (doc_path.parent / rel).resolve()
        assert resolved.exists(), f"Broken link in docs/HYDROPHONE_LAYOUTS.md: {rel} -> {resolved}"


def test_layout_png_dimensions_and_exact_3d_beam_physics():
    hld = load_tool("hydrophone_layout_diagrams")
    for fname in EXPECTED_LAYOUT_PNGS:
        p = ROOT / "docs" / "layouts" / fname
        w, h = png_dimensions(p)
        assert w >= 1800 and h >= 1200, (fname, w, h)

    # 1. Separable element directivity (`libs/core/include/sonar/core/directivity.hpp`): -3.01 dB at +-FWHM/2
    m_fls = hld.sonar_summary("fls_120k")
    b, az_ax, el_ax = hld.element_axes_ned(m_fls["boresight"])
    half_el = 0.5 * m_fls["rx_bw_el_rad"]
    dir_half_el = math.cos(half_el) * b + math.sin(half_el) * el_ax
    d_amp = float(hld.directivity_3d(m_fls["boresight"], m_fls["rx_bw_az_rad"], m_fls["rx_bw_el_rad"], dir_half_el[None, :], 1.0)[0])
    assert 20.0 * math.log10(d_amp) == pytest.approx(-3.0103, abs=0.05)

    # 2. Popoto 6 kHz azimuth grating lobe when steered past +-41.81 deg (`sonar-68e`)
    m_pop = hld.sonar_summary("popoto_long_range")
    assert m_pop["grating_free_deg"] == pytest.approx(math.degrees(math.asin(0.25 / 0.15 - 1.0)), abs=1e-4)
    az_scan = np.linspace(-90.0, 90.0, 3601)
    dirs_az = hld.unit_dirs_from_az_el(m_pop, np.radians(az_scan), np.zeros_like(az_scan))
    resp_6k = hld.beam_response_amplitude(m_pop, dirs_az, 6.0e3, steer_az_deg=55.0, window="uniform")
    expected_gl = math.degrees(math.asin(math.sin(math.radians(55.0)) - 0.25 / 0.15))
    idx_gl = int(np.argmin(np.abs(az_scan - expected_gl)))
    assert resp_6k[idx_gl] > 0.999  # full 0 dB grating alias in real space

    # 3. Unequal 3-row Vernier spacing breaks the +-23.58 deg 0 dB uniform-spacing elevation grating lobe
    m_3r = hld.sonar_summary("popoto_long_range_3row")
    pos_unif = m_3r["positions"].copy()
    pos_unif[32:64, 2] = 0.0
    el_gl = math.degrees(math.asin(0.30 / 0.75))  # 23.578 deg at 5 kHz (sin_el = 0.40)
    dir_gl = hld.unit_dirs_from_az_el(m_3r, np.array([0.0]), np.radians([el_gl]))
    amp_unif_gl = float(hld.beam_response_amplitude(m_3r, dir_gl, 5.0e3, positions_override=pos_unif)[0])
    amp_ship_gl = float(hld.beam_response_amplitude(m_3r, dir_gl, 5.0e3)[0])
    expected_vernier = abs(2.0 + np.exp(-1j * 2.0 * math.pi * (0.20 * 0.40) / 0.30)) / 3.0
    assert amp_unif_gl == pytest.approx(1.0, abs=1e-4)  # 0.00 dB alias when middle row is at 0.00 m
    assert amp_ship_gl == pytest.approx(expected_vernier, rel=1e-4)  # -2.93 dB with middle row at -0.20 m
    d_ship = bs.describe_shipped("popoto_long_range_3row", "popoto_vehicle_elevation")
    assert d_ship["elevation"]["highest_repeat_db"] == pytest.approx(-4.20, abs=0.05)


def test_interactive_3d_viewer_html_is_compact_offline_and_embeds_exact_coordinates():
    hld = load_tool("hydrophone_layout_diagrams")
    html_path = ROOT / "docs" / "layouts" / "beams_3d_viewer.html"
    assert html_path.exists()
    raw = html_path.read_bytes()
    assert 20_000 < len(raw) < 130_000, f"Expected compact offline viewer < 130 KB, got {len(raw)} bytes"
    text = raw.decode("utf-8")
    assert "http://" not in text and "https://" not in text  # 100% offline, zero external fetches

    m_json = re.search(r"const SONARS = (\{.*\});", text)
    assert m_json is not None
    payload = json.loads(m_json.group(1))
    base_names, _ = hld.discover_sonars()
    assert sorted(payload.keys()) == base_names

    for name in base_names:
        meta = hld.sonar_summary(name)
        entry = payload[name]
        assert entry["n_hyd"] == meta["n_hydrophones"]
        assert np.allclose(np.asarray(entry["pos"]), meta["positions"], atol=2e-5)
        assert np.allclose(np.asarray(entry["tx_pos"]), meta["tx_lever_arm_m"], atol=2e-4)

    node = shutil.which("node")
    if node:
        js = re.search(r"<script>([\s\S]*)</script>", text).group(1)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as f:
            f.write(js)
            f.flush()
            subprocess.run([node, "--check", f.name], check=True)


def test_fls_arrays_draws_each_mills_cross_transmit_line_and_no_panel_overlaps(tmp_path, monkeypatch):
    """`fls_arrays.png` (second documentation sweep, sonar-l9cf): each FLS receive line with a `<name>_cross` sonar shows
    that cross's vertical transmit line, element for element (`transmit.line.count` patches, the default beam's driven
    ones filled); and the `look: boresight` panel has its own cell (with nine FLS arrays it was drawn over `fls_120k`
    from D-304 until this sweep)."""
    hld = load_tool("hydrophone_layout_diagrams")
    base, _ = hld.discover_sonars()
    fls = ["l12_5d", "p4_2v", "fls_750k", "fls_400k", "fls_330k", "fls_330k_3d", "fls_300k", "fls_170k", "fls_120k"]
    names = [n for n in base if n in fls or n.removesuffix("_cross") in fls]
    summaries = {n: hld.sonar_summary(n) for n in names}
    kept = []
    monkeypatch.setattr(hld.plt, "close", lambda fig=None: kept.append(fig))
    hld.draw_fls_arrays(summaries, tmp_path / "fls_arrays.png")
    fig = kept[-1]
    axes = fig.get_axes()
    items = [n for n in fls if n in summaries]
    assert len(axes) == len(items) + 1
    boxes = [ax.get_position() for ax in axes]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            assert a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0, (i, j)
    crosses = [n for n in items if f"{n}_cross" in summaries]
    assert len(crosses) == 6
    for ax, name in zip(axes, items):
        orange = [p for p in ax.patches if isinstance(p, hld.Rectangle) and p.get_edgecolor()[:3] == hld.matplotlib.colors.to_rgb(hld.ORANGE)]
        if name in crosses:
            plan = SonarModel.load(f"{name}_cross").beam_plan
            beam = plan["beams"][plan["schedule"][0][0]]
            assert len(orange) == int(plan["line"]["count"]), name
            assert sum(p.get_fill() and p.get_facecolor()[3] > 0 for p in orange) == int(beam["count"]), name
        else:
            assert orange == [], name
