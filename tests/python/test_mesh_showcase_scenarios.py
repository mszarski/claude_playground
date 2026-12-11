"""Tests for the Wave 2 high-resolution 3-D triangle-mesh showcase scenarios, sonars, deployment
config, and showcase renderer (`sonar-rwst`):

  - Base sonars `sas_uhf_600k` (600 kHz, 100 kHz BW -> 0.75 cm range res, 1.0 cm along-track res)
    and `fls_400k` (400 kHz, 256 elements, 60 kHz BW -> 1.25 cm range res), including `unconfirmed`
    design flags and Nyquist / grating-suppression invariants.
  - Tuned deployment config `configs/deploy/fls_400k.yaml` across Python and C++ `LiveChain` engines
    with zero derivation warnings.
  - Six mesh scenarios (`sas_minsas_mesh_shipwreck`, `sas_uhf_mesh_shipwreck`,
    `fls_120k_mesh_shipwreck`, `fls_330k_mesh_shipwreck`, `fls_400k_mesh_shipwreck`,
    `fls_750k_mesh_harbour_hull`): proud NED coordinate convention (z = 0 at the sea surface since D-352: `z <= bed`
    above the seabed at the scene's water depth),
    Kirchhoff PO + multi-bounce SBR (`sbr_bounces >= 2`), and positive ray-traced LBVH seabed
    shadow fraction.
  - CLI & quick smoke execution of `tools/mesh_scenarios_showcase.py`, plus verification of all 8
    committed CUDA-rendered PNG figures in `docs/figures/mesh_showcase/`.
"""

from __future__ import annotations

import math
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.config import load_scenario_config, load_sonar_config, load_yaml
from gpusonar.live import LiveChain
from gpusonar.sim import run_scenario
from gpusonar.sim.scene import build_scene
from gpusonar.sonar import SonarModel

ROOT = pathlib.Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

MESH_SCENARIOS = (
    "sas_minsas_mesh_shipwreck",
    "sas_uhf_mesh_shipwreck",
    "fls_120k_mesh_shipwreck",
    "fls_330k_mesh_shipwreck",
    "fls_400k_mesh_shipwreck",
    "fls_750k_mesh_harbour_hull",
)

EXPECTED_SHOWCASE_PNGS = (
    "sas_shipwreck_comparison.png",
    "fls_multiband_mesh_comparison.png",
    "sas_minsas_mesh_shipwreck.png",
    "sas_uhf_mesh_shipwreck.png",
    "fls_120k_mesh_shipwreck.png",
    "fls_330k_mesh_shipwreck.png",
    "fls_400k_mesh_shipwreck.png",
    "fls_750k_mesh_harbour_hull.png",
)


def _png_dimensions(path: pathlib.Path) -> tuple[int, int]:
    raw = path.read_bytes()
    assert raw[:8] == PNG_MAGIC, f"invalid PNG signature in {path}"
    assert raw[12:16] == b"IHDR"
    return struct.unpack(">II", raw[16:24])


def test_new_base_sonars_resolution_and_unconfirmed_flags():
    uhf_cfg = load_sonar_config("sas_uhf_600k")
    assert set(uhf_cfg.get("unconfirmed", [])) >= {"array", "transmit", "receive"}
    uhf = SonarModel.load("sas_uhf_600k")
    assert uhf.config["mode"] == "sas"
    assert uhf.n_elements == 96
    assert uhf.center_frequency == pytest.approx(600.0e3)
    assert uhf.bandwidth == pytest.approx(100.0e3)
    # Slant-range resolution c / (2 B) = 1500 / 200e3 = 0.75 cm; along-track D_tx / 2 = 1.0 cm
    range_res_m = uhf.nominal_sound_speed / (2.0 * uhf.bandwidth)
    along_res_m = 0.5 * float(uhf.config["transmit"]["aperture_width"])
    assert range_res_m == pytest.approx(0.0075, rel=1e-6)
    assert along_res_m == pytest.approx(0.010, rel=1e-6)
    # 96 x 0.0113333 m = 1.088 m stave matches sas_minsas120's 1.088 m stave (0.544 m/ping half-array advance)
    minsas = SonarModel.load("sas_minsas120")
    stave_uhf = uhf.n_elements * float(uhf.config["array"]["pitch"])
    stave_minsas = minsas.n_elements * float(minsas.config["array"]["pitch"])
    assert stave_uhf == pytest.approx(stave_minsas, rel=1e-4)
    assert uhf.sample_rate > 2.0 * float(uhf.config["transmit"]["waveform"]["f_stop"])

    fls_cfg = load_sonar_config("fls_400k")
    assert set(fls_cfg.get("unconfirmed", [])) >= {"array", "transmit", "receive"}
    fls = SonarModel.load("fls_400k")
    assert fls.config["mode"] == "fls"
    assert fls.n_elements == 256
    assert fls.center_frequency == pytest.approx(400.0e3)
    assert fls.bandwidth == pytest.approx(60.0e3)
    assert fls.nominal_sound_speed / (2.0 * fls.bandwidth) == pytest.approx(0.0125, rel=1e-6)
    assert fls.sample_rate > 2.0 * float(fls.config["transmit"]["waveform"]["f_stop"])


def test_fls_400k_deploy_parity_and_zero_warnings():
    deploy = load_yaml(ROOT / "configs" / "deploy" / "fls_400k.yaml")
    assert "source" in deploy.get("unconfirmed", [])
    assert deploy["source"]["sonar"] == "fls_400k_cross"   # the Mills cross on fls_400k's receive line (sonar-v3at, D-344)
    assert deploy["chain"]["look"] == "boresight"

    cfg = load_scenario_config("fls_400k_mesh_shipwreck")
    # Thin seabed and simulate 2 pings for fast Python vs C++ LiveChain parity check
    thin_scene = []
    for item in cfg["scene"]:
        it = dict(item)
        if it.get("type") == "seafloor":
            it["density"] = 2.0
        elif it.get("type") == "mesh":
            it["max_edge_m"] = 1.10
            it["sbr_bounces"] = 2
        thin_scene.append(it)
    res = run_scenario(
        "fls_400k_mesh_shipwreck",
        overrides={"pings": {"count": 2}, "scene": thin_scene},
        backend=gs.core.Backend.Host,
    )

    from gpusonar import live

    assert live.cpp_chain_options(deploy["chain"])["look_boresight"] is True
    reports_by_engine = {}
    for eng in ("python", "cpp"):
        with LiveChain(dict(deploy["chain"], engine=eng, backend="host")) as lc:
            reps = [lc.process(r.copy()) for r in res.records]
            assert lc.resolved.get("warnings", []) == [], f"{eng} warnings: {lc.resolved.get('warnings')}"
            reports_by_engine[eng] = reps

    for rp, rc in zip(reports_by_engine["python"], reports_by_engine["cpp"]):
        assert len(rp["detections"]) == len(rc["detections"])
        assert len(rp["detections"]) > 0
        for dp, dc in zip(rp["detections"], rc["detections"]):
            assert dp["range_m"] == pytest.approx(dc["range_m"], abs=1e-3)
            assert dp["bearing_deg"] == pytest.approx(dc["bearing_deg"], abs=1e-3)
            assert dp["snr_db"] == pytest.approx(dc["snr_db"], abs=0.05)


@pytest.mark.parametrize("scenario_name", MESH_SCENARIOS)
def test_mesh_scenarios_proud_geometry_sbr_and_lbvh_shadows(scenario_name: str):
    cfg = load_scenario_config(scenario_name)
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    mesh_items = [it for it in cfg["scene"] if it.get("type") == "mesh"]
    assert len(mesh_items) >= 2
    assert any(it.get("shape") in ("ship_hull", "broken_wreck_hull") and int(it.get("sbr_bounces", 1)) >= 2 for it in mesh_items)
    assert all(bool(it.get("cast_shadow", False)) for it in mesh_items)

    # Build a thinned seabed copy so LBVH shadow & SBR evaluation run in < 1 s per scenario
    scene_items = []
    for it in cfg["scene"]:
        c = dict(it)
        if c.get("type") == "seafloor":
            c["density"] = min(float(c["density"]), 12.0)
        scene_items.append(c)

    sc = build_scene(scene_items, np.random.default_rng(int(cfg.get("seed", 1))))
    offsets = np.cumsum([0] + sc.counts)
    assert sc.labels[0] in ("seabed", "harbour_mud")
    bed_slice = slice(offsets[0], offsets[1])
    non_bed_pts = sc.positions[offsets[1] :]
    # The seabed is at the water depth (+z down in NED, z = 0 at the surface since D-352): every proud target
    # vertex/centroid must sit at z <= bed (above the seabed), and the hull rises clearly above it
    bed = float(cfg["environment"]["water_depth"])
    min_rise = 2.0 if any(it.get("shape") == "broken_wreck_hull" for it in mesh_items) else 4.5
    assert float(sc.positions[bed_slice][:, 2].max()) == pytest.approx(bed)
    assert float(non_bed_pts[:, 2].min()) < bed - min_rise
    assert float(non_bed_pts[:, 2].max()) <= bed + 1e-6

    plat = cfg["platform"]
    if "legs" in plat:
        leg0 = plat["legs"][0]
        step = float(plat["speed"]) * float(cfg["pings"]["interval"])
        mid_k = int(leg0["pings"]) // 2
        h = math.radians(float(leg0.get("heading_deg", 0.0)))
        tx = np.asarray(leg0["start"], dtype=float) + mid_k * step * np.array([math.cos(h), math.sin(h), 0.0])
    else:
        tx = np.asarray(plat["position"], dtype=float)

    pts, amps, _ = sc.evaluate(0.0, tx, tx, sonar.center_frequency, sonar.nominal_sound_speed)
    assert np.any(np.abs(amps[offsets[1] :]) > 0.0)

    vis = sc.visible(tx, pts)
    bed_vis = vis[bed_slice]
    shadow_frac = 1.0 - float(np.count_nonzero(bed_vis)) / max(len(bed_vis), 1)
    assert 0.03 < shadow_frac < 0.65, f"unexpected seabed shadow fraction {shadow_frac:.3f} in {scenario_name}"


def test_showcase_tool_cli_and_quick_render(tmp_path):
    tool = ROOT / "tools" / "mesh_scenarios_showcase.py"
    help_res = subprocess.run([sys.executable, str(tool), "--help"], capture_output=True, text=True, check=True)
    assert "--backend {auto,cuda,host}" in help_res.stdout
    assert "--quick" in help_res.stdout

    json_out = tmp_path / "metrics.json"
    run_res = subprocess.run(
        [
            sys.executable,
            str(tool),
            "--backend",
            "host",
            "--quick",
            "--only",
            "fls_120k_mesh_shipwreck",
            "--out-dir",
            str(tmp_path),
            "--json",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "wrote" in run_res.stdout
    png_out = tmp_path / "fls_120k_mesh_shipwreck.png"
    assert png_out.is_file() and png_out.stat().st_size > 50_000
    w, h = _png_dimensions(png_out)
    assert w >= 1800 and h >= 900
    assert json_out.is_file()


def test_committed_cuda_showcase_figures_exist_and_valid():
    showcase_dir = ROOT / "docs" / "figures" / "mesh_showcase"
    assert showcase_dir.is_dir()
    for fname in EXPECTED_SHOWCASE_PNGS:
        p = showcase_dir / fname
        assert p.is_file(), f"missing showcase figure: {p}"
        assert p.stat().st_size > 80_000, f"unexpectedly small showcase PNG: {p}"
        w, h = _png_dimensions(p)
        assert w >= 2000 and h >= 1000, f"unexpected dimensions {(w, h)} for {p}"
    # No stray JSON/sidecar files committed inside docs/figures/mesh_showcase/
    stray = [p.name for p in showcase_dir.iterdir() if p.suffix != ".png"]
    assert stray == [], f"unexpected non-PNG files in docs/figures/mesh_showcase: {stray}"
