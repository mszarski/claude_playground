"""The owner's projector (2026-12-03, sonar-4yxg): "keep the current design and use that projector, lets do a one ring baseline
and a 2 ring option", the "neptune t170", a "ventral projector at the bottom of the 2m face"; later "lets do 4 ring stack 210db
5-8khz" for a new candidate build. These tests recompute the arithmetic the documents print (sheet as read, via secondary;
arithmetic ours), pin that the builds name the ring with one and two units while their source levels stay 197.0 and 203.0 dB,
and that nothing in the core reads the stack spacing.
"""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from gpusonar import buildspec as bs  # noqa: E402


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pc():
    return tool("projector_candidates")


@pytest.fixture(scope="module")
def t170(pc):
    return pc.t170_design(bs.derive(bs.load("popoto_face_3x32")), bs.derive(bs.load("popoto_face_3x32_ss5")))


def flat(rel):
    return " ".join((ROOT / rel).read_text().split())


def test_one_ring_two_rings_four_rings_by_twenty_log_n(t170):
    assert t170["one_ring_at_resonance_db"] == pytest.approx(140.0 + 20.0 * math.log10(750.0)) == pytest.approx(197.5, abs=0.01)
    assert t170["two_rings_at_resonance_db"] == pytest.approx(203.5, abs=0.03)
    assert t170["two_ring_gain_db"] == pytest.approx(6.02, abs=0.01)
    assert t170["four_rings_at_resonance_db"] == pytest.approx(209.5, abs=0.05)
    # the TVR curve as read (via secondary): 135 / 139 / 140 dB re 1 uPa/V at 1 m at 4 / 5 / 6 kHz
    assert t170["baseline"]["at_750v_db"] == pytest.approx([192.5, 196.5, 197.5], abs=0.01)
    assert t170["alternate"]["at_750v_db"] == pytest.approx([198.52, 202.52, 203.52], abs=0.01)


def test_duty_against_the_ten_percent_rating_and_the_constant_power_estimate(t170):
    b, a = t170["baseline"], t170["alternate"]
    assert b["duty"] == pytest.approx(2.0 / 18.9333, abs=1e-4) and b["over_rated_duty"]          # 10.6 %: just over 10 %
    assert a["duty"] == pytest.approx(4.0 / 20.9333, abs=1e-4) and a["over_rated_duty"]          # 19.1 %
    assert a["derated_volts"] == pytest.approx(750.0 * math.sqrt(0.10 / a["duty"])) == pytest.approx(542.6, abs=0.1)
    assert a["derated_db"] == pytest.approx([195.7, 199.7, 200.7], abs=0.02)
    assert b["derated_volts"] == pytest.approx(729.7, abs=0.1) and b["derated_db"][2] == pytest.approx(197.26, abs=0.01)


def test_two_ring_stack_elevation_table(pc, t170):
    want = {"4000": [0.0, -0.01, -0.05, -0.21, -0.83, -1.84], "5000": [0.0, -0.01, -0.08, -0.33, -1.32, -3.01],
            "6000": [0.0, -0.02, -0.12, -0.47, -1.95, -4.62]}
    for f, row in want.items():
        assert list(t170["stack_loss_db"][f].values()) == pytest.approx(row, abs=0.006), f
    # two rings: the same formula as the pair's cos x; uniform in bearing (no bearing argument at all)
    for f in (4.0e+3, 5.0e+3, 6.0e+3):
        for e in (2.0, 10.0, 30.0):
            assert pc.stack_array_factor_db(0.15, f, e) == pytest.approx(pc.pair_array_factor_db(0.15, f, e))
            assert pc.stack_array_factor_db(0.15, f, -e) == pytest.approx(pc.stack_array_factor_db(0.15, f, e))
    assert t170["stack_spacing_m"] == 0.15 and "unconfirmed" in t170["stack_spacing_status"]


def test_four_ring_stack_entry_and_table(pc, t170):
    (four,) = [s for s in pc.SOURCE_ARRAYS if s["model"] == "4 x Neptune T170 (vertical stack)"]
    assert four["units"] == 4 and four["status"] == "unconfirmed" and four["coherent_gain_db"] == pytest.approx(12.04, abs=0.01)
    assert four["owner_level_db"] == 210.0 and four["owner_band_hz"] == [5000.0, 8000.0]
    fr = t170["four_ring_stack"]
    assert fr["at_resonance_db"] == pytest.approx(209.54, abs=0.01) and fr["owner_minus_arithmetic_db"] == pytest.approx(0.46, abs=0.01)
    want = {"5000": [0.0, -0.07, -0.41, -1.69, -7.76], "6500": [0.0, -0.11, -0.70, -2.95, -17.55, -12.5],
            "8000": [0.0, -0.17, -1.07, -4.70, -20.31, -12.04]}
    for f, row in want.items():
        assert list(fr["stack_loss_db"][f].values())[:len(row)] == pytest.approx(row, abs=0.006), f
    assert fr["stack_loss_db"]["5000"]["30"] < -100.0                      # a null: 4 rings 0.15 m apart, sin 30 deg, 5 kHz
    x = math.pi * 0.15 * 8.0e+3 * math.sin(math.radians(10.0)) / 1500.0
    assert pc.stack_array_factor_db(0.15, 8.0e+3, 10.0, units=4) == pytest.approx(20 * math.log10(abs(math.sin(4 * x) / (4 * math.sin(x)))))
    for s in ("209.5 dB", "210 dB", "-1.7 / -3.0 / -4.7 dB at 10 deg"):
        assert s in four["note"], s


def test_two_ring_entry_and_superseded_pair(pc):
    (two,) = [s for s in pc.SOURCE_ARRAYS if s["model"] == "2 x Neptune T170 (vertical stack)"]
    assert two["units"] == 2 and two["status"] == "unconfirmed" and not two["superseded"] and two["spacing_m"] == 0.15
    for s in ("197.5 dB", "203.5 dB", "543 V", "-0.2 / -0.3 / -0.5 dB at 10 deg", "-1.8 / -3.0 / -4.6 dB at 30 deg", "unconfirmed"):
        assert s in two["note"], s
    (massa,) = [s for s in pc.SOURCE_ARRAYS if s["model"] == "2 x Massa TR-1075D"]
    assert massa["superseded"] and "SUPERSEDED" in massa["note"]
    t = next(c for c in pc.CANDIDATES if c["model"] == "Neptune T170")
    assert t["tvr"] == (135.0, 139.0, 140.0) and t["drive"] == [(750.0, 0.10), (250.0, 1.0)] and t["cav"][3] == 10.0


def test_builds_name_the_ring_and_keep_their_levels():
    for name, model, level in (("popoto_face_3x32", "Neptune T170", 197.0), ("popoto_face_2x32", "Neptune T170", 197.0),
                               ("popoto_face_1x32", "Neptune T170", 197.0), ("popoto_face_3x32_ss5", "2 x Neptune T170 (vertical stack)", 203.0)):
        spec = bs.load(name)
        assert spec["projector"]["model"] == model and spec["projector"]["source_level_db_rms"] == level, name
        assert "model" not in (spec["projector"].get("confirmed") or [])          # the part is named, nothing measured
        assert spec["projector"]["position_m"] == [0.0, 0.0, 1.0]                # the owner, 2026-12-03: "bottom centre of the face" (was [4.0, 0, 0])
        assert bs.derive(spec)["source_level_db"] == level
    for sonar, model in (("popoto_long_range_3row", "Neptune T170"), ("popoto_long_range_3row_ss5", "2 x Neptune T170 (vertical stack)")):
        cfg = yaml.safe_load((ROOT / "configs" / "sonars" / f"{sonar}.yaml").read_text())
        assert cfg["hardware"]["projector"]["model"] == model
        assert cfg["transmit"]["lever_arm"] == [0, 0, 1]                          # was [4, 0, 0]
    base = yaml.safe_load((ROOT / "configs" / "sonars" / "popoto_long_range.yaml").read_text())
    assert base["transmit"]["waveform"]["source_level_db_rms"] == 197.0 and base["transmit"]["lever_arm"] == [0, 0, 1.5]


def test_nothing_in_the_core_reads_the_stack():
    hits = []
    for p in list((ROOT / "python" / "gpusonar").rglob("*.py")) + list((ROOT / "libs").rglob("*.[ch]pp")):
        t = p.read_text(errors="ignore")
        if "SOURCE_ARRAYS" in t or "stack_array_factor" in t or "vertical stack" in t or "T170" in t:
            hits.append(str(p.relative_to(ROOT)))
    assert hits == []


def test_documents_state_the_stack_and_its_limits():
    for rel in ("docs/REFERENCE_DESIGN.md", "README.md", "docs/handoff/HARDWARE.md"):
        t = flat(rel)
        assert "Neptune T170" in t and "vertical stack" in t, rel
    rd = flat("docs/REFERENCE_DESIGN.md")
    for s in ("197.5 dB", "203.5 dB", "19.1 %", "543 V", "−1.8 / −3.0 / −4.6 dB", "does not apply to the vertical stack"):
        assert s in rd, s
    assert "superseded" in rd.lower()
    assert "T170 free-flooded ring projector" in flat("docs/REFERENCES.md")


def test_bottom_centre_of_the_face_resolves_to_its_bottom_edge():
    """The owner, 2026-12-03: "projector is at the bottom centre of the face". z is down from the array's centre; the face
    is `platform.height_m` high about that centre, so its bottom edge is z = +height / 2, below every row (rows at z = -up)."""
    import numpy as np
    for name in ("popoto_face_1x32", "popoto_face_2x32", "popoto_face_3x32", "popoto_face_3x32_ss5"):
        spec = bs.load(name)
        x, y, z = spec["projector"]["position_m"]
        assert (x, y) == (0.0, 0.0) and z == spec["platform"]["height_m"] / 2.0 == 1.0, name
        d = bs.derive(spec)
        assert np.asarray(d["positions"])[:, 2].max() < z                          # every hydrophone above it
        text = flat(f"configs/builds/{name}.yaml")
        for s in ("bottom centre of the face", "OVERSTATES", "not on record", "unconfirmed"):
            assert s in text, (name, s)
    # the direct sound the files give now (point source, equal in every direction): pinned, before -> after in the report
    d = bs.derive(bs.load("popoto_face_3x32"))["direct"]
    assert d["nearest_m"] == pytest.approx(0.261, abs=1e-3) and d["level_db"] == pytest.approx(208.67, abs=0.01)
    assert d["over_full_scale_db"] == pytest.approx(38.34, abs=0.01) and d["hydrophones_overloaded"] == 96
    d1 = bs.derive(bs.load("popoto_face_1x32"))["direct"]
    assert d1["nearest_m"] == pytest.approx(1.003, abs=1e-3) and d1["over_full_scale_db"] == pytest.approx(26.65, abs=0.01)
    d5 = bs.derive(bs.load("popoto_face_3x32_ss5"))["direct"]
    assert d5["level_db"] == pytest.approx(214.67, abs=0.01) and d5["over_full_scale_db"] == pytest.approx(44.34, abs=0.01)
    assert "preamp protection" in flat("docs/handoff/HARDWARE.md")
