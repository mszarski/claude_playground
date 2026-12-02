"""Verification tests for `docs/POPOTO_PHYSICS_PRIMER.md`, `docs/primer/*.png`, and `tools/popoto_physics_diagrams.py`."""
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
    assert len(text) >= 20_000

    required_phrases = (
        "## 1. Sound Scales in Water & How Digital Beamforming Steers Without Moving Parts",
        "## 2. Main Lobes, Sidelobes, Port/Starboard Mirror & Grating Lobes (Spatial Aliasing)",
        "## 3. 3-D Volumetric Beams, Unequal-Row Vernier Depth & Multipath Timing",
        "## 4. Sound Velocity $c(z)$, Snell's Law Refraction, Shadow Zones & Surface Ducts",
        "## 5. Deep-Ocean SOFAR Channel, Convergence Zones (CZ) & Where Popoto Sits",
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
    )
    for phrase in required_phrases:
        assert phrase in text, f"Missing expected section/topic {phrase!r} in POPOTO_PHYSICS_PRIMER.md"

    # All 6 primer figures must be embedded in POPOTO_PHYSICS_PRIMER.md
    for fname in diag_mod.EXPECTED_PRIMER_PNGS:
        assert f"primer/{fname}" in text, f"Missing embedded primer/{fname}"

    # Misconceptions table has >= 10 numbered rows
    misconception_sec = text.split("## 8. Ten Common Misconceptions", 1)[1].split("## 9.", 1)[0]
    numbered_rows = re.findall(r"^\|\s*(\d+)\s*\|", misconception_sec, flags=re.MULTILINE)
    assert len(numbered_rows) >= 10

    # Every relative link in POPOTO_PHYSICS_PRIMER.md resolves
    assert _check_markdown_links(PRIMER_DOC) >= 12

    # Every sea-state + wind-speed pair agrees with acoustics.SEA_STATE_WIND_SPEED
    found_ss = 0
    for a, b, c, d in SEA_STATE_PAIR_RE.findall(text):
        state, wind = (int(a), float(b)) if a else (int(d), float(c))
        found_ss += 1
        assert wind == acoustics.sea_state_wind_speed(state), f"Sea state {state} paired with {wind} m/s"
    assert found_ss >= 4

    # Never reference the prohibited report
    assert "9407" not in text


def test_discoverability_links_in_existing_docs() -> None:
    for doc_path in DISCOVERABILITY_DOCS:
        assert doc_path.is_file(), doc_path
        txt = doc_path.read_text(encoding="utf-8")
        assert "POPOTO_PHYSICS_PRIMER.md" in txt, f"{doc_path.relative_to(ROOT)} lacks link to POPOTO_PHYSICS_PRIMER.md"
        assert _check_markdown_links(doc_path) >= 1


def test_all_six_primer_pngs_exist_and_have_valid_nontrivial_pixels(diag_mod) -> None:
    assert len(diag_mod.EXPECTED_PRIMER_PNGS) == 6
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
