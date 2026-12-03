"""Numbers the engineering figures print, pinned through the pure functions their generators call (audit 2026-12-03).

No test here renders a figure: each calls the function the generator uses to compute a label, axis or region, so a
label cannot drift from the configs and JSON again. Sources: the configs under configs/, the JSON under docs/, and
"ours" (array factors, Snell, arithmetic) as each generator's docstring says.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_figlabels_{name}", TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def layouts():
    return _load("hydrophone_layout_diagrams")


@pytest.fixture(scope="module")
def primer():
    return _load("popoto_physics_diagrams")


# --- Item 1: projector label read from the build specs -------------------------------------------------------------

def test_projector_label_reads_build_specs_and_source_array(layouts):
    label = layouts.projector_label([4.0, 0.0, 0.0])
    for build, prefix in (("popoto_face_3x32", ""), ("popoto_face_3x32_ss5", "SS5 alt: ")):
        p = yaml.safe_load((ROOT / "configs" / "builds" / f"{build}.yaml").read_text(encoding="utf-8"))["projector"]
        level, dur = float(p["source_level_db_rms"]), float(p["waveform"]["duration_s"])
        model = f"{p['model']}, " if p.get("model") else ""
        assert f"{prefix}{model}{level:.0f} dB rms ({dur:g} s HFM)" in label
    # The SS5 alternate the audit names: 203 dB rms, 4 s HFM.
    assert "203 dB rms (4 s HFM)" in label.split("SS5 alt: ", 1)[1]
    # Spacing is whatever tools/projector_candidates.py holds (being changed elsewhere): read, never hard-coded.
    sa = layouts._source_array_for("popoto_face_3x32_ss5")
    assert sa is not None
    assert f"{int(sa['units'])} units {float(sa['spacing_m']):.2f} m apart" in label


# --- Item 2: build timing range axis --------------------------------------------------------------------------------

def test_timing_range_axis_reads_window_start_for_every_stage():
    bd = _load("build_diagrams")
    from gpusonar import buildspec

    seen = {}
    for _label, sonar, deploy, stem in bd.STAGES:
        d = buildspec.describe_shipped(sonar, deploy)
        fwd, inv = bd.range_axis_functions(d["sound_speed"])
        r0_km = float(fwd(d["window_s"][0]))
        assert r0_km * 1e3 == pytest.approx(d["window_m"][0], rel=1e-6), stem
        assert float(inv(fwd(3.7))) == pytest.approx(3.7)  # invertible, as secondary_xaxis needs
        t = np.linspace(0.0, 10.0, 11)
        assert np.all(np.diff(fwd(t)) > 0)  # monotonic
        seen[stem] = r0_km
    assert seen["face_3x32_ss5"] == pytest.approx(3.0, abs=0.01)
    assert seen["face_3x32"] == pytest.approx(1.5, abs=0.01)


# --- Item 3: the system diagram draws the default chain -------------------------------------------------------------

def test_system_diagram_default_chain_is_backprojection_with_mvdr_opt_in():
    dr = _load("design_report")
    st = dr.live_chain_stages("popoto_vehicle_elevation")
    default = " ".join(st["default"])
    assert "backprojection" in default
    assert "Elevation and depth" in default
    assert any("mvdr" in s for s in st["opt_in"])
    assert not any("mvdr" in s for s in st["default"])


# --- Item 4: 3-D scene RX -3 dB labels ------------------------------------------------------------------------------

def _line_beams(window="hann", f_hz=5000.0):
    return {"broadside": [1.0, 0.0, 0.0], "axis": [0.0, 1.0, 0.0], "wavelength": 1500.0 / f_hz,
            "chain": {"window": window}}


def test_rx_3db_line_array_has_no_elevation_width(primer):
    sb = _load("scenario_beams_3d")
    hyd = np.zeros((32, 3))
    hyd[:, 1] = (np.arange(32) - 15.5) * 0.15
    assert sb._is_line(hyd)
    assert not sb._is_line(np.vstack([hyd, [[0.0, 0.0, 0.55]]]))
    args = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    az0, el0 = sb.rx_3db_widths(hyd, np.zeros(3), _line_beams(), 0.0, *args)
    assert el0 is None
    # Broadside Hann width agrees with the primer's own 1x32 Hann number (5.0 deg at 5 kHz).
    assert az0 == pytest.approx(primer.primer03_numbers()["h_hann_deg"], abs=0.05)
    az45, el45 = sb.rx_3db_widths(hyd, np.zeros(3), _line_beams(), -45.0, *args)
    assert el45 is None
    assert az45 == pytest.approx(az0 / math.cos(math.radians(45.0)), rel=0.03)  # widens as 1/cos(steer)
    label = sb.rx_3db_label(az45, el45, True, "hann", 5000.0)
    assert "no el resolution (line array: conical beam)" in label
    assert f"{az45:.1f} deg az" in label
    assert sb.rx_3db_label(0.42, 3.0, False, None, 400e3).startswith("RX -3 dB (uniform, 400 kHz): 0.42 deg az")


# --- Coordinator addition 1: stacked-row elevation widths in HYDROPHONE_LAYOUTS ------------------------------------

def test_stacked_rows_elevation_width_and_narrowband_repeat(layouts):
    rows3, rows2 = (0.0, 0.55, 1.50), (0.0, 1.50)
    assert layouts.rows_fwhm_deg(rows3, 5000.0) == pytest.approx(7.0, abs=0.06)
    assert layouts.rows_fwhm_deg(rows2, 5000.0) == pytest.approx(5.7, abs=0.06)
    ang, db = layouts.rows_repeat(rows3, 5000.0)
    assert abs(ang) == pytest.approx(37.1, abs=0.3)
    assert db == pytest.approx(-0.4, abs=0.05)
    meta = {"bw_array_el_deg": layouts.rows_fwhm_deg(rows3, 5000.0), "row_heights_up_m": list(rows3),
            "fc_hz": 5000.0, "sound_speed": 1500.0}
    text = layouts.rows_elevation_text(meta)
    assert "7.0 deg" in text and "37 deg" in text and "0.4 dB" in text


# --- Item 9 and coordinator additions 2-5: primer numbers -----------------------------------------------------------

def test_primer03_vertical_width_and_wideband_only_twin(primer):
    n = primer.primer03_numbers()
    assert n["ship"]["fwhm_nb_deg"] == pytest.approx(7.0, abs=0.06)  # not 10.2 (0.886 lambda / L)
    assert n["ship"]["fwhm_wb_deg"] == pytest.approx(7.25, abs=0.1)
    # The unequal rows suppress the repeat only across the band: at 5 kHz alone it stands near 37 deg, 0.4 dB down.
    assert n["ship"]["repeat_nb_deg"] == pytest.approx(37.1, abs=0.3)
    assert n["ship"]["repeat_nb_db"] == pytest.approx(-0.38, abs=0.05)
    assert n["ship"]["repeat_wb_db"] < -3.0
    assert n["equal"]["repeat_nb_db"] == pytest.approx(0.0, abs=0.05)
    assert n["h_uniform_deg"] == pytest.approx(3.17, abs=0.03)
    assert n["h_hann_deg"] == pytest.approx(5.0, abs=0.05)


def test_primer04_duct_critical_angle_and_refracted_reach(primer):
    from gpusonar import raytrace

    # Panel C1: source at 25 m in the 80 m duct the figure draws: about 2.0 deg (2.4 deg is the surface value).
    assert primer.duct_critical_angle_deg(*primer.PRIMER04_DUCT_CRIT_ARGS) == pytest.approx(2.0, abs=0.06)
    z, c, wd = primer.PRIMER04_SUMMER_PROFILE
    assert primer.duct_critical_angle_deg(0.0, *primer.PRIMER04_DUCT_CRIT_ARGS[1:]) == pytest.approx(2.43, abs=0.03)
    # Panel B: direct and refracted paths into the upper 14.5 m stop near 1 km, not 2.5 km (coarse grid here).
    reach = primer.refracted_reach_m(raytrace.Profile(z, c, water_depth=wd), 10.0, 14.5, r_max_m=2500.0, step_m=50.0,
                                     angles_deg=np.linspace(-30.0, 30.0, 121))
    assert 0.8e3 <= reach <= 1.2e3


def test_doppler_loss_how_it_works_matches_primer06(primer):
    arch = _load("architecture_diagrams")
    l3 = arch.lfm_doppler_loss_db(3.0, 2000.0, 2.0)
    l6 = arch.lfm_doppler_loss_db(6.0, 2000.0, 2.0)
    # pi (4 v / c) B T u^2: -16.3 dB at 6 m/s (the old pi (2 v / c) phase gave the 3 m/s value, -13.3 dB, at 6 m/s).
    assert l6 == pytest.approx(-16.3, abs=0.2)
    assert l3 == pytest.approx(-13.3, abs=0.2)
    direct = -primer.matched_filter_doppler_response("lfm", 6.0)[2]
    assert l6 == pytest.approx(direct, abs=0.25)


def test_primer07_kmah_doublet_and_caustic_scaling(primer):
    t = np.linspace(-2.0e-3, 2.0e-3, 4001)
    w1, env = primer.caustic_hilbert_wavelet(t, kmah_index=1)
    fc = 5000.0
    # exp(+i omega t), D-272: +90 deg per caustic -> cos(w t + pi/2) = -sin(w t).
    assert np.allclose(w1, -env * np.sin(2.0 * np.pi * fc * t) * np.sign(np.sinc(2000.0 * t)), atol=1e-9)
    # A real-valued correlator loses only about 0.14 dB on the rotated pulse (not 2-3 dB).
    assert primer.real_correlator_peak_loss_db(1) == pytest.approx(0.14, abs=0.01)
    assert primer.real_correlator_peak_loss_db(0) == pytest.approx(0.0, abs=1e-6)
    # Airy cap: amplitude (kL)^(1/6) -> intensity f^(1/3): +3.3 dB per decade.
    assert primer.caustic_peak_db_per_decade() == pytest.approx(10.0 / 3.0, abs=1e-9)


def test_primer07_illustrative_floor_is_minus_19_db():
    src = (TOOLS / "popoto_physics_diagrams.py").read_text(encoding="utf-8")
    assert "iw_floor = 0.012" in src
    assert 10.0 * math.log10(0.012) == pytest.approx(-19.2, abs=0.05)
    assert "illustrative" in src.split("iw_floor = 0.012", 1)[1].splitlines()[0]


def test_primer08_scooter_and_pyram_residuals_are_against_free_field(primer):
    rows = {r["short_label"]: r for r in primer.verified_wave_oracle_residuals()}
    for key, val in (("SCOOTER vs 20 log r", 0.008), ("PyRAM vs 20 log r", 0.010)):
        assert "1/B gated direct arrival vs free-field 20 log r" in rows[key]["label"]
        assert rows[key]["measured_db"] == pytest.approx(val)


# --- Item 7: mesh SAS shadow metric region lies off the lit deck column --------------------------------------------

def test_mesh_shadow_box_is_beside_the_lit_deck_column():
    ms = _load("mesh_scenarios_showcase")
    for name in ("sas_minsas_mesh_shipwreck", "sas_uhf_mesh_shipwreck"):
        x0, x1, y0, y1 = ms.SAS_SPECS[name]["shadow_box"]
        wx0, wx1, wy0, wy1 = ms.SAS_SPECS[name]["wreck_box"]
        assert y0 >= wy1  # behind the hull, seen from the track
        assert x0 >= 23.5 or x1 <= 16.0  # not on the lit deck/hold column (x about 16-23.5 m)


# --- Item 8: calibration figure legends come from the committed JSON -----------------------------------------------

def test_oculus_legend_values_are_the_best_log_of_each_band():
    """The audit compared the figure's panel-B legend with the band means; it prints each band's best log, which the
    JSON holds (oculus_logs). Panel C bars are the means of parnum_xlsx_truth."""
    fls = _load("calibrate_open_fls")
    d = json.loads((ROOT / "docs" / "calibration" / "open_fls_multifreq_oculus_aris.json").read_text(encoding="utf-8"))
    best, xls = {}, {}
    for r in d["oculus_logs"]:
        b = fls._freq_band_label(r["frequency_hz"])
        if b not in best or r["calibrated_rms_db"] < best[b]["calibrated_rms_db"]:
            best[b] = r
        if r.get("parnum_xlsx_truth"):
            xls.setdefault(b, []).extend(r["parnum_xlsx_truth"]["short_10_5cm_center_m"])
    shown = {"750 kHz": (2.85, 7.75), "1.2 MHz": (5.25, 7.44), "2.1 MHz": (1.20, 5.39), "3.0 MHz": (2.61, 8.28)}
    for b, (cal, unc) in shown.items():
        assert round(best[b]["calibrated_rms_db"], 2) == cal
        assert round(best[b]["uncalibrated_rms_db"], 2) == unc
    bars = {"750 kHz": 0.152, "1.2 MHz": 0.132, "2.1 MHz": 0.133, "3.0 MHz": 0.113}
    for b, v in bars.items():
        assert float(np.mean(xls[b])) == pytest.approx(v, abs=0.0015)


def test_insas_acf_cell_and_calibration_cell_are_both_in_the_json():
    d = json.loads((ROOT / "docs" / "calibration" / "open_sas_insas_picmus.json").read_text(encoding="utf-8"))
    flat = d["part1_fkt231024_insas"]["rois"]["flat_sediment"]
    assert flat["acf_2d"]["cell_area_cm2"] == pytest.approx(56.5, abs=0.05)  # the figure's ACF cell
    assert flat["sas_calibration"]["cell_area_cm2"] == pytest.approx(54.9, abs=0.05)  # the text's calibration cell


def test_watermark_figure_redraws_from_json_with_one_way_axis():
    src = (TOOLS / "calibrate_open_4hydrophone.py").read_text(encoding="utf-8")
    assert "--plot-from-json" in src
    assert "replayed one-way channel" in src
    assert "Harbour bottom (20 m)" not in src


def test_open_array_labels_do_not_overstate():
    src = (TOOLS / "calibrate_open_arrays_32plus.py").read_text(encoding="utf-8")
    assert "27 N + 5 S, not contiguous" in src
    assert "not a resolved bearing" in src
    assert "Real 32-ch slice (" not in src
