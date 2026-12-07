"""The 3 x 40 face candidates (issue sonar-qr88; docs/tasks/FACE_3X40_STUDY.md): their specs load and validate, they generate
the shipped files, they leave the default build and every existing build as they were, and the engineering numbers the study
states (tools/face3x40_study.py; ours, arithmetic shown there) hold.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

bs = pytest.importorskip("gpusonar.buildspec")
import face3x40_study as S  # noqa: E402

CANDIDATES = {  # build: (sonar, deploy, band Hz, pulse s, rms level dB, projector model)
    "popoto_face_3x40": ("popoto_long_range_3x40", "popoto_vehicle_3x40", (4000.0, 6000.0), 2.0, 197.0, "Neptune T170"),
    "popoto_face_3x40_2ring": ("popoto_long_range_3x40_2ring", "popoto_vehicle_3x40_2ring", (4000.0, 6000.0), 2.0, 203.0, "2 x Neptune T170 (vertical stack)"),
    "popoto_face_3x40_4ring": ("popoto_long_range_3x40_4ring", "popoto_vehicle_3x40_4ring", (5000.0, 8000.0), 2.0, 210.0, "4 x Neptune T170 (vertical stack)"),
    "popoto_face_3x40_8k": ("popoto_long_range_3x40_8k", "popoto_vehicle_3x40_8k", (7000.0, 9000.0), 2.0, 197.0, "Neptune T170"),
    "popoto_face_3x40_ss5": ("popoto_long_range_3x40_ss5", "popoto_vehicle_3x40_ss5", (4000.0, 6000.0), 4.0, 203.0, "2 x Neptune T170 (vertical stack)"),
}


@pytest.mark.parametrize("name", sorted(CANDIDATES))
def test_a_candidate_loads_validates_and_states_what_the_owner_said(name):
    sonar, deploy, band, pulse, level, model = CANDIDATES[name]
    spec = bs.load(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        issues = bs.validate(spec)
    assert [i for i in issues if i.level == "error"] == []
    assert bs.names(spec) == {"sonar": sonar, "deploy": deploy}
    a = spec["array"]
    assert (a["module"], a["count"], a["pitch_m"], a["rows"]) == ("long_3p6m", 40, 0.09, 3)
    assert sorted(a["confirmed"]) == ["count", "pitch_m"]                       # the owner's stated count and pitch
    assert a["heights_m"] == bs.load("popoto_face_3x32")["array"]["heights_m"]  # "rows stay where they are"
    pj = spec["projector"]
    assert tuple(pj["band_hz"]) == band and pj["waveform"]["duration_s"] == pulse and pj["waveform"]["type"] == "hfm"
    assert pj["source_level_db_rms"] == level and pj["model"] == model
    assert "model" not in (pj.get("confirmed") or []) and "source_level_db_rms" not in (pj.get("confirmed") or [])
    text = (ROOT / "configs" / "builds" / f"{name}.yaml").read_text()
    assert "UNCONFIRMED" in text or name == "popoto_face_3x40"
    if name.endswith("_8k"):      # the level above 8 kHz is stated unconfirmed FIRST
        assert text.index("UNCONFIRMED, FIRST") < 400 and "8-9 kHz is OUTSIDE" in text[:700]
    if name.endswith("_4ring"):   # the owner's 210 dB against the sheet's arithmetic, first
        assert "140 + 20 log10(750) + 12.0 = 209.5 dB" in text.split("build:")[0]


def test_the_default_build_and_its_files_are_untouched():
    from gpusonar.sonar import SonarModel
    base = SonarModel.load("popoto_long_range").config
    assert (base["array"]["count"], base["array"]["pitch"]) == (32, 0.15)
    w = base["transmit"]["waveform"]
    assert (w["type"], w["f_start"], w["f_stop"], w["duration"], w["source_level_db_rms"]) == ("hfm", 4000.0, 6000.0, 2.0, 197.0)
    spec = bs.load("popoto_face_3x32")
    assert spec["array"]["module"] == "long_4p8m" and bs.names(spec)["sonar"] == "popoto_long_range_3row"
    import reference_plan
    assert reference_plan.REQUIREMENT_BUILD == "popoto_face_3x32"
    assert reference_plan.REQUIREMENT_DESIGNS["baseline"]["build"] == "popoto_face_3x32"
    # the scene the 12 km acceptance is judged on still names the default face's sonar
    from gpusonar.config import load_scenario_config
    assert load_scenario_config("popoto_12km_deep_sea_state_5", expand=False)["sonar"] == "popoto_long_range_3row"


def test_the_shipped_files_are_what_the_specs_generate():
    import build_from_spec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = build_from_spec.shipped_files()
    for sonar, deploy, *_ in CANDIDATES.values():
        for rel in (f"sonars/{sonar}.yaml", f"sonars/{sonar}_clocks.yaml", f"deploy/{deploy}.yaml"):
            assert rel in files and (ROOT / "configs" / rel).read_text() == files[rel], rel


def test_the_generated_sonar_carries_the_band_and_the_deploy_file_follows_it():
    """The wider bands need nothing pinned to 4-6 kHz: the sonar's centre frequency, the deployment's coverage budget and
    its absorption follow the waveform (buildspec.deploy_config)."""
    import yaml
    from gpusonar.sonar import SonarModel
    absorption = {}
    for name, (sonar, deploy, band, pulse, level, _) in CANDIDATES.items():
        m = SonarModel.load(sonar)
        assert (m.waveform_config["f_start"], m.waveform_config["f_stop"]) == band, name
        assert m.center_frequency == pytest.approx(0.5 * sum(band)) and len(m.positions) == 120, name
        assert m.waveform_config["source_level_db_rms"] == level and m.waveform_config["duration"] == pulse, name
        dep = yaml.safe_load((ROOT / "configs" / "deploy" / f"{deploy}.yaml").read_text())
        cov = dep["chain"]["coverage"]
        assert cov["budget"]["source_level_db"] == level and dep["source"]["sonar"] == f"{sonar}_clocks", name
        absorption[band] = cov["budget"]["absorption_db_per_km"]
        assert dep["chain"]["cfar"]["hull_span_m"] == 100.0, name            # D-293's long-range default, by the build system
    assert absorption[(4000.0, 6000.0)] < absorption[(5000.0, 8000.0)] < absorption[(7000.0, 9000.0)]   # at each band's own centre


@pytest.fixture(scope="module")
def numbers():
    return {n: S.build_numbers(n, sites=False) for n in ("popoto_face_3x32", "popoto_face_3x40", "popoto_face_3x40_4ring", "popoto_face_3x40_8k")}


def test_the_row_numbers(numbers):
    b = numbers["popoto_face_3x40"]
    assert b["row_length_m"] == pytest.approx(3.6) and b["row_extent_m"] == pytest.approx(3.51)
    assert (b["channels"], b["boards"], b["rows"]) == (120, 15, 3)
    assert b["rate_total_bit_s"] == pytest.approx(120 * 102400.0 * 24)                       # the boards' rate x word x channels
    pf = b["per_frequency"]
    # 0.886 lambda / L: 4.2 deg at 5 kHz, 2.6 deg at 8 kHz (the owner's "2.6deg beamwidth at 8khz"); the array factor agrees
    assert pf["5000"]["beamwidth_textbook_deg"] == pytest.approx(4.23, abs=0.01) and pf["5000"]["beamwidth_unshaded_deg"] == pytest.approx(4.23, abs=0.02)
    assert pf["8000"]["beamwidth_textbook_deg"] == pytest.approx(2.64, abs=0.01) and pf["8000"]["beamwidth_unshaded_deg"] == pytest.approx(2.64, abs=0.02)
    for f in ("4000", "5000", "6000", "7000", "8000", "9000"):
        assert pf[f]["beamwidth_hann_deg"] / pf[f]["beamwidth_unshaded_deg"] == pytest.approx(1.627, abs=0.01)   # Hann widens by 1.63
    assert [round(pf[f]["pitch_over_wavelength"], 2) for f in ("5000", "8000", "9000")] == [0.30, 0.48, 0.54]
    assert all(pf[f]["grating_free_steering_deg"] == 90.0 for f in ("4000", "5000", "6000", "6500", "7000", "8000"))
    assert pf["9000"]["grating_free_steering_deg"] == pytest.approx(np.degrees(np.arcsin(1500.0 / 9000.0 / 0.09 - 1.0))) == pytest.approx(58.4, abs=0.1)
    assert pf["9000"]["grating_lobe_in_deployed_sector"] and b["deployed_sector_deg"] == 60.0
    # the gain against isotropic noise follows the length, not 10 log10(40) = 16.0 dB
    assert pf["5000"]["gain_independent_noise_db"] == pytest.approx(16.02, abs=0.01)
    assert pf["5000"]["directivity_isotropic_db"] == pytest.approx(13.83, abs=0.02)
    assert pf["5000"]["directivity_long_line_db"] == pytest.approx(10 * np.log10(2 * 3.6 / 0.3), abs=1e-9)
    assert pf["5000"]["simulation_optimism_if_independent_db"] == pytest.approx(2.19, abs=0.02)
    assert pf["8000"]["directivity_isotropic_db"] == pytest.approx(15.85, abs=0.02)
    base = numbers["popoto_face_3x32"]["per_frequency"]["5000"]
    assert base["directivity_isotropic_db"] == pytest.approx(base["gain_independent_noise_db"], abs=0.01)   # 32 at half a wavelength
    # vertical repeat angles of the rows (unchanged heights): the whole face's 1.5 m
    assert b["repeat_angles_deg"]["5000"]["-0.75/+0.75 m (1.50 m)"] == pytest.approx(11.54, abs=0.01)
    assert b["repeat_angles_deg"]["8000"]["-0.75/+0.75 m (1.50 m)"] == pytest.approx(7.18, abs=0.01)


def test_the_band_numbers(numbers):
    four, eight = numbers["popoto_face_3x40_4ring"], numbers["popoto_face_3x40_8k"]
    assert four["range_resolution_m"] == pytest.approx(0.25) and four["time_bandwidth"] == pytest.approx(6000.0)
    assert numbers["popoto_face_3x40"]["range_resolution_m"] == pytest.approx(0.375)
    assert four["band"]["centre"]["frequency_hz"] == 6500.0 and all(four["band"][k]["grating_free_steering_deg"] == 90.0 for k in ("low", "centre", "high"))
    assert four["band"]["high"]["pitch_over_wavelength"] == pytest.approx(0.48)
    assert [round(four["per_frequency"][f]["beamwidth_unshaded_deg"], 2) for f in ("5000", "6500", "8000")] == [4.23, 3.25, 2.64]
    assert four["absorption"]["centre"]["db_per_km"] == pytest.approx(0.452, abs=0.002)
    assert numbers["popoto_face_3x40"]["absorption"]["centre"]["db_per_km"] == pytest.approx(0.314, abs=0.002)
    assert eight["absorption"]["centre"]["db_per_km"] == pytest.approx(0.623, abs=0.002)
    assert four["duty"] == pytest.approx(2.0 / (2 * 12700.0 / 1500.0 + 2.0)) == pytest.approx(0.106, abs=0.001)


def test_the_planner_free_field_margins(numbers):
    """The planner's free-field 12 km margins (buildspec.performance; ship-sized +25 dB target), ours, as the study states them."""
    m = {n: v["planner_free_field"]["margin_ship_12km_db"] for n, v in numbers.items()}
    # D-349 -> D-360 (`cal_s350e7` + `tail_span_m: 60.0`): 5.81 / 4.63 / 17.15 / 2.59 dB before D-349
    # -> 5.53 / 4.35 / 16.88 / 2.32 dB under D-349 -> 5.41 / 4.23 / 16.76 / 2.20 dB under D-360 (-0.12 dB vs D-349).
    assert m["popoto_face_3x32"] == pytest.approx(5.41, abs=0.02)
    assert m["popoto_face_3x40"] == pytest.approx(4.23, abs=0.02)          # worse by the row's 1.2 dB of gain against isotropic noise
    assert m["popoto_face_3x40_4ring"] == pytest.approx(16.76, abs=0.02)
    assert m["popoto_face_3x40_8k"] == pytest.approx(2.20, abs=0.02)


@pytest.mark.parametrize("sonar", ["popoto_long_range_3row", "popoto_long_range_3x40"])
def test_both_families_through_both_live_chain_engines_on_one_short_case(tmp_path, sonar):
    """One free-field ping of the 12 km deep scene on each array family (3 x 32 and 3 x 40) through the Python and the C++ live
    chain, as the deep12 runner calls them (rows added in power, `elevation={}`): the same detections, margins equal to 1e-4 dB."""
    import doppler_bank_eval
    out = tmp_path / "one.json"
    rc = doppler_bank_eval.main(["popoto_12km_deep_sea_state_5", "--pings", "1", "--background", "0", "--engines", "python", "cpp", "--off-only",
                                 "--truth-at", "reflection", "--gate-range-m", "250", "--chain-set", "elevation={}",
                                 "--set", "fidelity=free_field", "--set", "reverberation=[]", "--set", "time_spread={}",
                                 "--set", f"sonar={sonar}", "--set", "environment.sea_state=3", "--json", str(out)])
    assert rc in (0, None)
    import json
    import deep12_eval
    res = json.loads(out.read_text())
    assert res["channels"] == (96 if sonar.endswith("3row") else 120)
    m = deep12_eval.measured(res, False)
    assert sum(x["detected"] for x in m.values()) >= 2                       # something to compare: the free-field ping detects 2 to 5 of the five
    for label, x in m.items():
        assert x["engines_same_detections"], label
        assert x["engines_max_difference_db"] is None or x["engines_max_difference_db"] < 1e-4, label


def test_the_projector_sits_at_the_bottom_centre_of_the_face_and_its_direct_sound_is_stated():
    """The owner, 2026-12-03: "projector is at the bottom centre of the face": the 3 x 40 builds put the transmit lever arm 1.0 m below
    the face's centre on the along-face centre line (exact offset unconfirmed); 0.25 m under the lowest row, the nearest hydrophone
    0.254 m away. The direct sound there (buildspec.describe, a point source: it overstates it for a vertical-axis ring below the rows
    by an amount not recorded) and its excess over the inputs' full scale. The default 3 x 32 sits there too since D-321 (it was the
    placeholder [4, 0, 0] when the 12 km runs were made)."""
    want = {"popoto_face_3x40": (208.9, 38.6), "popoto_face_3x40_2ring": (214.9, 44.6), "popoto_face_3x40_4ring": (221.9, 51.6)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (level, over) in want.items():
            d = bs.derive(bs.load(name))
            assert d["projector_m"] == [0.0, 0.0, 1.0], name
            assert d["direct"]["nearest_m"] == pytest.approx(np.hypot(0.25, 0.045), abs=1e-3), name
            assert d["direct"]["level_db"] == pytest.approx(level, abs=0.05) and d["direct"]["over_full_scale_db"] == pytest.approx(over, abs=0.05), name
            assert d["direct"]["hydrophones_overloaded"] == 120, name
        assert bs.derive(bs.load("popoto_face_3x32"))["projector_m"] == [0.0, 0.0, 1.0]
