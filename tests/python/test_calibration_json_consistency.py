"""The committed real-data calibration results hold together (sonar-6wai, item 6).

Before this file no test read `docs/calibration/*.json` (the D-313 runs on downloaded public data sets). Checked here,
from the files alone (no data set is needed or fetched):

1. each JSON parses, has its required top-level keys, and every number is finite, except a boundary's `offset_db`
   of -Infinity where that boundary's fitted `share` is 0 (10 log10 of a zero coefficient: the fit dropped it;
   `simcal.py`);
2. internal arithmetic: `rms_improvement_db = uncalibrated_rms_db - calibrated_rms_db` wherever the three appear, and
   each Oculus band summary is the mean of that band's logs;
3. each YAML beside a JSON parses and agrees with it (two are the same result in YAML form, one holds the fitted
   scenario overrides, one the calibrated scenario);
4. every "before -> after" figure quoted in the executed-calibration table of `docs/OPEN_DATASETS_FOR_CALIBRATION.md`
   equals the JSON to the precision printed there, and no such figure in that table is left unchecked.

Where the document and the JSON disagree today the single comparison is marked xfail(strict=False) with the reason;
the document is being reworded elsewhere, so it is not edited here.
"""

from __future__ import annotations

import json
import math
import pathlib
import re

import pytest

yaml = pytest.importorskip("yaml")

ROOT = pathlib.Path(__file__).resolve().parents[2]
CAL = ROOT / "docs" / "calibration"
DOC = ROOT / "docs" / "OPEN_DATASETS_FOR_CALIBRATION.md"

REQUIRED = {
    "open_4hydrophone_watermark_uacr": ("schema_version", "part1_ek80_monostatic_split_beam",
                                        "part2_active_hydrophone_soundings", "part3_passive_ocean_noise_4ch"),
    "open_fls_multifreq_oculus_aris": ("schema_version", "sources", "oculus_band_summary", "oculus_logs",
                                       "aris_3mhz_calibration"),
    "open_sas_insas_picmus": ("schema", "part1_fkt231024_insas", "part2_picmus_experimental"),
    "open_array_32plus_swellex96": ("dataset", "arrays", "gpusonar_32ch_calibrated_sim",
                                    "active_32ch_flank_beamspace_check"),
}


def _load(name):
    return json.loads((CAL / f"{name}.json").read_text(encoding="utf-8"))


def _leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, path + (i,))
    else:
        yield path, obj


def _get(obj, path):
    for k in path:
        obj = obj[k]
    return obj


def test_every_calibration_json_is_covered():
    assert sorted(p.stem for p in CAL.glob("*.json")) == sorted(REQUIRED)


@pytest.mark.parametrize("name", sorted(REQUIRED))
def test_required_keys_and_finite_values(name):
    data = _load(name)
    missing = [k for k in REQUIRED[name] if k not in data]
    assert not missing, f"{name}.json lacks {missing}"
    bad = []
    for path, v in _leaves(data):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isfinite(v):
            continue
        dropped = (path[-1] == "offset_db" and v == -math.inf
                   and _get(data, path[:-1]).get("share", None) == 0.0)
        if not dropped:
            bad.append(path)
    assert not bad, f"{name}.json: non-finite values {bad[:5]}"


@pytest.mark.parametrize("name", sorted(REQUIRED))
def test_improvement_is_before_minus_after(name):
    """Wherever a dict holds (mean_)uncalibrated_rms_db, (mean_)calibrated_rms_db and (mean_)rms_improvement_db."""
    data = _load(name)
    seen = 0
    for path, _ in _leaves(data):
        if path[-1] not in ("rms_improvement_db", "mean_rms_improvement_db"):
            continue
        d = _get(data, path[:-1])
        pre = "mean_" if path[-1].startswith("mean_") else ""
        if f"{pre}uncalibrated_rms_db" in d and f"{pre}calibrated_rms_db" in d:
            seen += 1
            assert d[path[-1]] == pytest.approx(d[f"{pre}uncalibrated_rms_db"] - d[f"{pre}calibrated_rms_db"], abs=1e-9), path
    if name in ("open_4hydrophone_watermark_uacr", "open_fls_multifreq_oculus_aris"):
        assert seen >= 4


def test_oculus_band_summary_is_the_mean_of_its_logs():
    data = _load("open_fls_multifreq_oculus_aris")
    logs = data["oculus_logs"]
    for band, s in data["oculus_band_summary"].items():
        mine = [lg for lg in logs if abs(lg["frequency_hz"] - s["mean_frequency_hz"]) < 1.0]
        assert len(mine) == s["n_logs"], band
        for key in ("uncalibrated_rms_db", "calibrated_rms_db"):
            assert s[f"mean_{key}"] == pytest.approx(sum(lg[key] for lg in mine) / len(mine), abs=1e-9), (band, key)


def _same(a, b, path=()):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(map(str, a)) == set(map(str, b)), path
        bk = {str(k): v for k, v in b.items()}
        for k, v in a.items():
            _same(v, bk[str(k)], path + (k,))
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, path + (i,))
    elif isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
        assert a == b or a == pytest.approx(b, rel=1e-12), path
    else:
        assert str(a) == str(b), path


@pytest.mark.parametrize("name", ["open_fls_multifreq_oculus_aris", "open_sas_insas_picmus"])
def test_yaml_twin_holds_the_same_data(name):
    """For these two the YAML is the same result in YAML form."""
    data = {k: v for k, v in _load(name).items() if not str(k).startswith("notes_")}   # dated notes on what the
    _same(data, yaml.safe_load((CAL / f"{name}.yaml").read_text(encoding="utf-8")))     # numbers show are JSON-only


def test_hydrophone_yaml_overrides_are_the_json_fits():
    """open_4hydrophone_watermark_uacr.yaml holds scenario overrides: each one's boundary offsets and noise level are
    the fitted values of the same run in the JSON."""
    data = _load("open_4hydrophone_watermark_uacr")
    over = yaml.safe_load((CAL / "open_4hydrophone_watermark_uacr.yaml").read_text(encoding="utf-8"))
    keys = [k for k in over if k.endswith("_overrides")]
    assert len(keys) == 5
    for k in keys:
        name = k[: -len("_overrides")]
        fit = data[P1].get(name) or data[P2][name]
        assert [r["offset_db"] for r in over[k]["reverberation"]] == [b["offset_db"] for b in fit["boundaries"]], name
        assert over[k]["receiver"]["ambient_noise"]["level_db"] == fit["fitted_noise_level_db"], name


def test_swellex_yaml_is_a_scenario_with_the_fitted_sensitivity():
    """open_array_32plus_swellex96.yaml is the calibrated scenario: it parses, names itself, its receive sensitivity is
    minus the JSON's sensor calibration, and its `calibration_metrics` are the JSON's numbers."""
    data = _load("open_array_32plus_swellex96")
    scen = yaml.safe_load((CAL / "open_array_32plus_swellex96.yaml").read_text(encoding="utf-8"))
    assert scen["name"] == "open_array_32plus_swellex96_calibrated"
    assert scen["sonar_overrides"]["receive"]["sensitivity_db"] == pytest.approx(-data["sensor_calibration_db"], abs=1e-9)
    m, north, sim = scen["calibration_metrics"], data["arrays"]["hla_north_27ch"], data["gpusonar_32ch_calibrated_sim"]
    assert m["hla_north_27ch_mvdr_bearing_deg"] == north["mvdr_bearing_deg"]
    assert m["gps_sproul_bearing_deg"] == data["gps_sproul"]["midpoint_from_hla_north"]["bearing_deg"]
    assert m["hla_north_port_starboard_margin_db"] == north["port_starboard_margin_db"]
    assert m["real_27ch_noise_1khz_db"] == north["spectral_level_db_1khz"]
    assert m["real_27ch_noise_slope_db_per_dec"] == north["spectral_slope_db_per_decade"]
    assert m["real_55ch_coherence_rms"] == data["arrays"]["combined_55ch"]["pairwise_coherence_rms_projected"]
    assert m["sim_32ch_noise_1khz_db"] == sim["spectral_level_db_1khz"]
    assert m["sim_32ch_coherence_rms"] == sim["pairwise_coherence_rms_projected"]


# --- the document's before -> after figures ---------------------------------------------------------------------------

H4 = ("open_4hydrophone_watermark_uacr",)
FLS = ("open_fls_multifreq_oculus_aris",)
SAS = ("open_sas_insas_picmus",)
P1, P2 = "part1_ek80_monostatic_split_beam", "part2_active_hydrophone_soundings"
BANDS = "oculus_band_summary"
MESH = ("aris_3mhz_calibration", "calibrated_mesh_bvh_sim")
KS = ("part1_fkt231024_insas", "sas_minsas120_comparison")

# (label, regex on the document with groups before, after; json, path before, path after)
FIGURES = [
    ("EK80 sphere", r"& bottom: \*\*`([\d.]+) -> ([\d.]+) dB`\*\*", H4,
     (P1, "ek80_cal_target", "uncalibrated_rms_db"), (P1, "ek80_cal_target", "calibrated_rms_db")),
    ("EK80 Polar Front bottom", r"\*\* & \*\*`([\d.]+) -> ([\d.]+) dB`\*\* RMS", H4,
     (P1, "ek80_polarfront", "uncalibrated_rms_db"), (P1, "ek80_polarfront", "calibrated_rms_db")),
    ("Watermark BCH1 4 ch", r"`BCH1` \(`4` ch\): \*\*`([\d.]+) -> ([\d.]+) dB`\*\*", H4,
     (P2, "watermark_bch1_4ch", "uncalibrated_rms_db"), (P2, "watermark_bch1_4ch", "calibrated_rms_db")),
    ("Watermark KAU1 4 ch", r"HFM\): \*\*`([\d.]+) -> ([\d.]+) dB`\*\* \(`4` ch\)", H4,
     (P2, "watermark_kau1_4ch", "uncalibrated_rms_db"), (P2, "watermark_kau1_4ch", "calibrated_rms_db")),
    ("Watermark KAU1 16 ch", r"\*\*`([\d.]+) -> ([\d.]+) dB`\*\* \(`16` ch\)", H4,
     (P2, "watermark_kau1_16ch", "uncalibrated_rms_db"), (P2, "watermark_kau1_16ch", "calibrated_rms_db")),
    ("UACR SPACE'08 4 ch", r"`SPACE'08` \(`4` ch\): \*\*`([\d.]+) -> ([\d.]+) dB`\*\*", H4,
     (P2, "uacr_space08_purple5_4ch", "uncalibrated_rms_db"), (P2, "uacr_space08_purple5_4ch", "calibrated_rms_db")),
] + [
    (f"Oculus {band}", rf"`{re.escape(band)}` \*\*`([\d.]+) -> ([\d.]+) dB`\*\*", FLS,
     (BANDS, band, "mean_uncalibrated_rms_db"), (BANDS, band, "mean_calibrated_rms_db"))
    for band in ("750 kHz", "1.2 MHz", "2.1 MHz", "3.0 MHz")
] + [
    ("ARIS MeshBVH highlight-to-shadow", r"highlight-to-shadow \*\*`([\d.]+) -> ([\d.]+) dB`\*\*", FLS,
     MESH + ("uncalibrated_hi_to_shadow_db",), MESH + ("calibrated_mean_hi_to_shadow_db",)),
    ("InSAS amplitude KS", r"amplitude KS \*\*`([\d.]+) -> ([\d.]+)`", SAS,
     KS + ("uncalibrated_sim", "amp_pdf_ks_vs_real_flat"), KS + ("calibrated_flat_sim", "amp_pdf_ks_vs_real_flat")),
]


def _executed_rows():
    """The rows of the executed-calibration table: those naming a committed docs/calibration/ result file."""
    return [ln for ln in DOC.read_text(encoding="utf-8").splitlines()
            if ln.startswith("|") and "docs/calibration/open_" in ln]


def _printed(value: float, as_printed: str) -> str:
    decimals = len(as_printed.split(".")[1]) if "." in as_printed else 0
    return f"{value:.{decimals}f}"


@pytest.mark.parametrize("label,pattern,json_name,before,after", FIGURES, ids=[f[0] for f in FIGURES])
def test_document_before_after_equals_json(label, pattern, json_name, before, after):
    text = "\n".join(_executed_rows())
    found = re.findall(pattern, text)
    assert len(found) == 1, f"{label}: pattern found {len(found)} times in the document"
    doc_before, doc_after = found[0]
    data = _load(json_name[0])
    assert _printed(_get(data, before), doc_before) == doc_before, f"{label}: before"
    assert _printed(_get(data, after), doc_after) == doc_after, f"{label}: after"


def test_no_before_after_figure_is_left_unchecked():
    text = "\n".join(_executed_rows())
    quoted = set(re.findall(r"`[\d.]+ -> [\d.]+(?: dB)?`", text))     # distinct: a figure may be repeated in a caveat
    assert len(quoted) == len(FIGURES), f"the table quotes {len(quoted)} before -> after figures, {len(FIGURES)} are checked"


@pytest.mark.xfail(strict=False, reason="document prints -55 %, the JSON gives -55.53 %, which is -56 % to that "
                                        "precision (the document's figure is from the rounded 0.310 and 0.138); "
                                        "the document is being reworded by another package, not edited here")
def test_document_ks_percent_equals_json():
    text = "\n".join(_executed_rows())
    m = re.search(r"amplitude KS \*\*`[\d.]+ -> [\d.]+` \(`(-?\d+) %`\)", text)
    assert m, "KS percentage not found"
    data = _load("open_sas_insas_picmus")
    b = _get(data, KS + ("uncalibrated_sim", "amp_pdf_ks_vs_real_flat"))
    a = _get(data, KS + ("calibrated_flat_sim", "amp_pdf_ks_vs_real_flat"))
    assert f"{100.0 * (a - b) / b:.0f}" == m.group(1)
