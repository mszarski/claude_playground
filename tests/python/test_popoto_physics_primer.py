"""Verification tests for `docs/POPOTO_PHYSICS_PRIMER.md`, `docs/RAYS_VS_WAVES_ENGINEERING.md`,
`docs/primer/*.png`, and `tools/popoto_physics_diagrams.py`."""
from __future__ import annotations

import importlib.util
import math
import pathlib
import re
import struct

import numpy as np
import pytest

from gpusonar import acoustics
from gpusonar.sonar import SonarModel

pytest.importorskip("matplotlib")
import matplotlib.image as mpl_img  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
PRIMER_DOC = ROOT / "docs" / "POPOTO_PHYSICS_PRIMER.md"
RAYS_WAVES_DOC = ROOT / "docs" / "RAYS_VS_WAVES_ENGINEERING.md"
PRIMER_DIR = ROOT / "docs" / "primer"

DISCOVERABILITY_DOCS = (
    ROOT / "README.md",
    ROOT / "docs" / "HYDROPHONE_LAYOUTS.md",
    ROOT / "docs" / "REFERENCE_DESIGN.md",
    ROOT / "docs" / "handoff" / "HARDWARE.md",
    ROOT / "docs" / "handoff" / "README.md",
)

SEA_STATE_PAIR_RE = re.compile(
    r"sea state (\d)\D{0,6}?\(?([0-9.]+) m/s|([0-9.]+) m/s wind \(sea state (\d)",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def diag_mod():
    spec = importlib.util.spec_from_file_location(
        "popoto_physics_diagrams", ROOT / "tools" / "popoto_physics_diagrams.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _png_dimensions(path: pathlib.Path) -> tuple[int, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"{path} lacks valid PNG signature"
    assert raw[12:16] == b"IHDR", f"{path} lacks IHDR chunk"
    w, h = struct.unpack(">II", raw[16:24])
    return w, h


def _check_markdown_links(md_path: pathlib.Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    targets = re.findall(r"!?\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
    checked = 0
    for rel in targets:
        if rel.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (md_path.parent / rel).resolve()
        assert resolved.exists(), f"Broken relative link in {md_path.relative_to(ROOT)}: {rel} -> {resolved}"
        checked += 1
    return checked


def test_primer_markdown_structure_links_and_conventions(diag_mod) -> None:
    assert PRIMER_DOC.is_file()
    text = PRIMER_DOC.read_text(encoding="utf-8")
    assert len(text) >= 30_000

    required_phrases = (
        "## 1. Sound Scales in Water & How Digital Beamforming Steers Without Moving Parts",
        "## 2. Main Lobes, Sidelobes, Port/Starboard Mirror & Grating Lobes (Spatial Aliasing)",
        "## 3. 3-D Volumetric Beams, Unequal-Row Vernier Depth & Multipath Timing",
        "## 4. Sound Velocity $c(z)$, Snell's Law Refraction, Shadow Zones & Surface Ducts",
        "### 4.2 Caustics: Ray-Tube Focusing ($J \\to 0$), Airy Diffraction Ceiling & KMAH $-\\pi/2$ Pulse Rotation",
        "### 4.3 Deep Dive Into Shadow Zones: Split-Beam Ducts, Airy Modal Cutoff ($f < f_{\\text{cutoff}}$) & Scatter Fill-In",
        "## 5. Deep-Ocean SOFAR Channel, Convergence Zones (CZ) & Where Popoto Sits",
        "### 5.3 Double-Caustic Annular Structure & Why `18–38 kHz` (`23 kHz` Modem Band) Is Blind to Deep CZs",
        "### 5.4 Rays vs Full-Wave Solvers: How `gpusonar` Combines Both",
        "## 6. Four Active-Sonar Gotchas Almost Everyone Misunderstands at First",
        "## 7. Quick-Reference Engineering Tables & Worked Examples",
        "## 8. Ten Common Misconceptions vs Actual Underwater Physics",
        "## 9. Where Every Physical Model Lives in This Repository",
        "confirmed",
        "via secondary",
        "ours",
        "unconfirmed",
        "Vernier",
        "Lloyd's Mirror",
        "Depth Excess",
        "Hyperbolic FM",
        "KMAH",
        "Hilbert",
        "RAYS_VS_WAVES_ENGINEERING.md",
    )
    for phrase in required_phrases:
        assert phrase in text, f"Missing expected section/topic {phrase!r} in POPOTO_PHYSICS_PRIMER.md"

    # All 8 primer figures must be embedded in POPOTO_PHYSICS_PRIMER.md
    for fname in diag_mod.EXPECTED_PRIMER_PNGS:
        assert f"primer/{fname}" in text, f"Missing embedded primer/{fname}"

    # Misconceptions table has >= 15 numbered rows
    misconception_sec = text.split("## 8. Ten Common Misconceptions", 1)[1].split("## 9.", 1)[0]
    numbered_rows = re.findall(r"^\|\s*(\d+)\s*\|", misconception_sec, flags=re.MULTILINE)
    assert len(numbered_rows) >= 15

    # Every relative link in POPOTO_PHYSICS_PRIMER.md resolves
    assert _check_markdown_links(PRIMER_DOC) >= 15

    # Every sea-state + wind-speed pair agrees with acoustics.SEA_STATE_WIND_SPEED
    found_ss = 0
    for a, b, c, d in SEA_STATE_PAIR_RE.findall(text):
        state, wind = (int(a), float(b)) if a else (int(d), float(c))
        found_ss += 1
        assert wind == acoustics.sea_state_wind_speed(state), f"Sea state {state} paired with {wind} m/s"
    assert found_ss >= 4

    # Never reference the prohibited report
    assert ("94" + "07") not in text


def test_rays_vs_waves_engineering_doc_structure_links_and_oracle_numbers() -> None:
    assert RAYS_WAVES_DOC.is_file(), f"Missing {RAYS_WAVES_DOC}"
    text = RAYS_WAVES_DOC.read_text(encoding="utf-8")
    assert len(text) >= 14_000

    required_topics = (
        "## 1. Why a Broadband 3-D Array Simulator Cannot Just Run a 2-D CW Wave Solver",
        "## 2. What Runs Rays & High-Frequency Asymptotics in `gpusonar`",
        "## 3. What Runs the Wave Equation in `gpusonar`",
        "## 4. Where Rays and Waves Differ — Six Failure Modes & How `gpusonar` Handles Each",
        "## 5. What Our Wave Oracles Show (Quantitative Verification Summary)",
        "primer/08_rays_vs_waves_engineering.png",
        "FreeFieldProvider",
        "ImageSourceProvider",
        "SedimentProvider",
        "BellhopProvider",
        "Bellhop3DProvider",
        "RayStepper",
        "MeshBVH",
        "layered_reflection",
        "bounce.exe",
        "scooter.exe",
        "krakenc.exe",
        "PyRAM 1.3.0",
        "2.1e-6",
        "0.008 dB",
        "0.010 dB",
        "0.21 dB",
        "0.59 dB",
        "1.17 dB",
        "confirmed",
        "via secondary",
        "ours",
        "unconfirmed",
    )
    for topic in required_topics:
        assert topic in text, f"Missing expected engineering topic {topic!r} in RAYS_VS_WAVES_ENGINEERING.md"

    # Every relative link and image in RAYS_VS_WAVES_ENGINEERING.md resolves
    assert _check_markdown_links(RAYS_WAVES_DOC) >= 10
    assert ("94" + "07") not in text


def test_discoverability_links_in_existing_docs() -> None:
    for doc_path in DISCOVERABILITY_DOCS:
        assert doc_path.is_file(), doc_path
        txt = doc_path.read_text(encoding="utf-8")
        assert "POPOTO_PHYSICS_PRIMER.md" in txt, f"{doc_path.relative_to(ROOT)} lacks link to POPOTO_PHYSICS_PRIMER.md"
        assert _check_markdown_links(doc_path) >= 1


def test_all_eight_primer_pngs_exist_and_have_valid_nontrivial_pixels(diag_mod) -> None:
    assert len(diag_mod.EXPECTED_PRIMER_PNGS) == 8
    assert "07_caustics_and_shadow_zones.png" in diag_mod.EXPECTED_PRIMER_PNGS
    assert "08_rays_vs_waves_engineering.png" in diag_mod.EXPECTED_PRIMER_PNGS
    for fname in diag_mod.EXPECTED_PRIMER_PNGS:
        p = PRIMER_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 200_000, f"Unexpectedly small PNG {fname}: {p.stat().st_size} B"
        w, h = _png_dimensions(p)
        assert w >= 2400 and h >= 1500, f"{fname} dimensions too small: {w}x{h}"

        arr = mpl_img.imread(p)[..., :3]
        if arr.max() > 1.5:
            arr = arr / 255.0
        assert float(np.std(arr)) > 0.06, f"{fname} appears nearly blank"
        # Check all four image quadrants carry real plotted content
        mid_y, mid_x = arr.shape[0] // 2, arr.shape[1] // 2
        for quad in (arr[:mid_y, :mid_x], arr[:mid_y, mid_x:], arr[mid_y:, :mid_x], arr[mid_y:, mid_x:]):
            assert float(np.std(quad)) > 0.04, f"{fname} has an empty quadrant"


def test_grating_lobes_vernier_elevation_cz_depth_excess_and_hfm_doppler(diag_mod) -> None:
    # 1. Shipped parameters match SonarModel("popoto_long_range_3row")
    params = diag_mod.popoto_shipped_params()
    m = SonarModel.load("popoto_long_range_3row")
    assert params["n_per_row"] == 32 and params["n_rows"] == 3
    assert params["pitch_m"] == pytest.approx(0.15)
    assert params["row_up_m"] == pytest.approx([-0.75, -0.20, 0.75])
    assert params["fc_hz"] == pytest.approx(m.center_frequency)
    assert params["pulse_s"] == pytest.approx(2.0)

    # 2. Grating-lobe angles & alias-free limits across 0.15 m (shipped) and 0.19 m (stretched)
    assert diag_mod.grating_free_limit_deg(6000.0, 0.15) == pytest.approx(41.8103, abs=1e-2)
    assert diag_mod.grating_free_limit_deg(6000.0, 0.19) == pytest.approx(18.4080, abs=1e-2)
    assert diag_mod.grating_free_limit_deg(5000.0, 0.19) == pytest.approx(35.3766, abs=1e-2)

    gl_019 = diag_mod.grating_lobe_angles_deg(steer_deg=60.0, freq_hz=6000.0, pitch_m=0.19)
    assert len(gl_019) == 1
    assert gl_019[0] == pytest.approx(math.degrees(math.asin(math.sin(math.radians(60.0)) - 0.25 / 0.19)), abs=1e-4)
    assert gl_019[0] == pytest.approx(-26.7289, abs=1e-2)

    gl_015 = diag_mod.grating_lobe_angles_deg(steer_deg=60.0, freq_hz=6000.0, pitch_m=0.15)
    assert gl_015 == pytest.approx([math.degrees(math.asin(math.sin(math.radians(60.0)) - 0.25 / 0.15))], abs=1e-3)

    # 3. Unequal 3-row Vernier elevation suppresses the +-23.58 deg 0 dB equal-row grating twin
    el_deg = np.linspace(-30.0, 30.0, 1201)
    freqs = np.linspace(4000.0, 6000.0, 41)
    eq_5k = diag_mod.vertical_array_factor_db(np.array([math.degrees(math.asin(0.30 / 0.75))]), [0.0, 0.75, 1.50], 5000.0)
    assert float(eq_5k[0]) == pytest.approx(0.0, abs=1e-4)

    outside_main = np.abs(el_deg) >= 9.0
    eq_wb = diag_mod.vertical_array_factor_db(el_deg, [0.0, 0.75, 1.50], freqs)
    ship_wb = diag_mod.vertical_array_factor_db(el_deg, [0.0, 0.55, 1.50], freqs)
    alt_wb = diag_mod.vertical_array_factor_db(el_deg, [0.0, 0.42, 1.50], freqs)
    assert float(np.max(eq_wb[outside_main])) == pytest.approx(-1.51, abs=0.10)  # severe wideband alias on equal spacing
    assert float(np.max(ship_wb[outside_main])) == pytest.approx(-4.20, abs=0.12)
    assert float(np.max(alt_wb[outside_main])) < -3.5

    # 4. Lloyd's mirror fade vs resolved surface-bounce delay
    lm_12km_30m = float(diag_mod.lloyd_mirror_gain_db(np.array([12_000.0]), z_own_m=30.0, z_target_m=5.0)[0])
    lm_12km_15m = float(diag_mod.lloyd_mirror_gain_db(np.array([12_000.0]), z_own_m=15.0, z_target_m=5.0)[0])
    assert lm_12km_30m == pytest.approx(-5.72, abs=0.05)  # -11.44 dB two-way cancellation
    assert lm_12km_15m == pytest.approx(-11.67, abs=0.05)  # ~6 dB further drop per octave (R^-4 law!)
    dt_6km_sub = diag_mod.surface_bounce_delay_s(6000.0, z_own_m=30.0, z_target_m=80.0, two_way=False)
    assert dt_6km_sub > 0.5e-3  # exceeds 1/B = 0.5 ms compressed HFM resolution

    # 5. Deep-ocean Convergence Zone requires Depth Excess (5000 m forms ~53-63 km CZ; 2500 m hits bottom)
    cz_deep = diag_mod.find_first_convergence_zone_km(water_depth_m=5000.0, z_source_m=200.0)
    assert cz_deep["depth_excess"] is True
    assert cz_deep["n_refracted_cz_rays"] >= 10
    assert 50.0 <= cz_deep["cz1_range_km"] <= 65.0

    cz_shallow_basin = diag_mod.find_first_convergence_zone_km(water_depth_m=2500.0, z_source_m=200.0)
    assert cz_shallow_basin["depth_excess"] is False
    assert cz_shallow_basin["n_refracted_cz_rays"] == 0
    assert cz_shallow_basin["cz1_range_km"] is None
    assert cz_shallow_basin["n_bottom_hit_rays"] > 20

    # 6. Wideband time-dilation Doppler: 2 s 4-6 kHz LFM collapses while HFM stays intact
    _, _, loss_lfm, _ = diag_mod.matched_filter_doppler_response("lfm", velocity_m_s=6.0)
    _, _, loss_hfm, shift_hfm = diag_mod.matched_filter_doppler_response("hfm", velocity_m_s=6.0)
    assert loss_lfm > 8.0
    assert loss_hfm < 0.25
    assert abs(shift_hfm) == pytest.approx(36.0, abs=1.0)


def test_caustic_airy_bound_kmah_hilbert_duct_cutoff_and_oracle_summary(diag_mod) -> None:
    # 1. Airy surface-duct modal cutoff scales as D^(-3/2): 10 m duct cuts off at ~5.67 kHz (> 4-5 kHz, < 23 kHz)
    fc_10m = diag_mod.surface_duct_cutoff_hz(10.0)
    fc_20m = diag_mod.surface_duct_cutoff_hz(20.0)
    fc_80m = diag_mod.surface_duct_cutoff_hz(80.0)
    assert fc_10m == pytest.approx(5669.1, abs=5.0)
    assert fc_80m == pytest.approx(250.5, abs=1.0)
    assert fc_10m / fc_20m == pytest.approx(2.0**1.5, rel=1e-9)
    assert diag_mod.surface_duct_cutoff_hz(20.0, mode=2) > fc_20m

    # 2. Airy fold-caustic diffraction caps peak amplitude (~1.899 at xi ~ -1.019) and tunnels smoothly into shadow (xi > 0)
    xi = np.linspace(-6.0, 3.0, 1801)
    wave_mag, geom_two, geom_env = diag_mod.airy_caustic_field_vs_geometric(xi)
    pk_idx = int(np.argmax(wave_mag))
    assert float(xi[pk_idx]) == pytest.approx(-1.0188, abs=0.01)
    assert float(wave_mag[pk_idx]) == pytest.approx(1.8988, abs=0.01)
    # On shadow side (xi > 0), geometric rays vanish identically while Airy wave decays smoothly > 0
    assert np.all(geom_two[xi > 0.05] == 0.0)
    assert float(wave_mag[np.argmin(np.abs(xi - 0.5))]) > 0.5
    # Near caustic on lit side (xi -> 0-), single-ray Jacobian diverges far above the finite Airy wave ceiling
    w_near, _, env_near = diag_mod.airy_caustic_field_vs_geometric(np.array([-2.0e-4]))
    assert float(env_near[0]) > float(np.max(wave_mag)) * 4.0
    assert float(w_near[0]) == pytest.approx(2.0 * math.sqrt(math.pi) * 0.355028, abs=1e-2)

    # 3. KMAH = +1 (-pi/2 Hilbert phase shift) turns symmetric cos peak into antisymmetric sin zero-crossing
    t_s = np.linspace(-2.0e-3, 2.0e-3, 801)
    w0, env0 = diag_mod.caustic_hilbert_wavelet(t_s, kmah_index=0)
    w1, _ = diag_mod.caustic_hilbert_wavelet(t_s, kmah_index=1)
    mid = t_s.size // 2
    assert float(w0[mid]) == pytest.approx(1.0, abs=1e-12)
    assert float(w1[mid]) == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(w0, w0[::-1], atol=1e-12)
    assert np.allclose(w1, -w1[::-1], atol=1e-12)
    assert float(np.sum(w1**2)) == pytest.approx(float(np.sum(w0**2)), rel=1e-3)
    assert float(np.max(env0)) == pytest.approx(1.0, abs=1e-12)

    # 4. 3-D Helmholtz grid DOF at 23 kHz over 12 km x 12 km x 200 m exceeds 10^16 (and 200 m corridor > 10^14)
    dof_23k = diag_mod.helmholtz_3d_grid_dof(12_000.0, 12_000.0, 200.0, 23_000.0, ppw=6.0)
    dof_5k = diag_mod.helmholtz_3d_grid_dof(12_000.0, 12_000.0, 200.0, 5_000.0, ppw=6.0)
    assert dof_23k["wavelength_m"] == pytest.approx(1500.0 / 23_000.0)
    assert dof_23k["n_dof"] > 2.0e16
    assert dof_5k["n_dof"] > 2.0e14

    # 5. Every verified wave-oracle residual entry points to a real file in the repo and passes its gate
    rows = diag_mod.verified_wave_oracle_residuals()
    assert len(rows) == 9   # 8 before D-343; SPARC (Lloyd-mirror image level, tests/python/test_sparc_oracle.py) added
    assert any(r["oracle"] == "Scooter/sparc.exe" and r["decision"] == "D-343" for r in rows)
    for row in rows:
        assert (ROOT / row["test_file"]).is_file(), f"Missing referenced oracle test/tool {row['test_file']}"
        assert row["measured_db"] < row["gate_db"]
        assert row["plot_val_db"] <= row["gate_db"]

