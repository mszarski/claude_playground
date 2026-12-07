"""The alternate design for sea state 5 (the owner, 2026-11-27, D-255; upgraded Q68 from D-260): the shipped full face with
only its transmit energy changed to 4.0 s HFM at 203.0 dB rms (209 dB re 1 uPa^2 s @ 1 m; configs/builds/popoto_face_3x32_ss5.yaml
and the files generated from it). The baseline (configs/builds/popoto_face_3x32.yaml) and every shipped file stay aligned."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from gpusonar import buildspec as bs  # noqa: E402
from gpusonar.config import load_sonar_config, load_yaml  # noqa: E402

ALT, BASE = "popoto_face_3x32_ss5", "popoto_face_3x32"
# The fields the alternate names (and nothing else): what it IS (energy), what it is called, and the simulated trial's range moved
# beyond the 4 s pulse's 3 km blind range. Both baseline and alternate now transmit analytic hyperbolic FM (`type: hfm`, D-256, Q68).
SPEC_CHANGES = {("build",), ("title",), ("stage",), ("names", "sonar"), ("names", "deploy"), ("projector", "source_level_db_rms"),
                ("projector", "waveform", "duration_s"), ("trial", "ranges_m"),
                ("projector", "model")}     # since 2026-12-03 (the owner): one Neptune T170 on the baseline, a stack of two here


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def differences(a, b, path=()):
    """Paths (tuples of keys) where two mappings differ, to the leaves."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = set()
        for k in set(a) | set(b):
            out |= differences(a.get(k), b.get(k), path + (k,))
        return out
    return set() if a == b else {path}


def test_the_alternate_build_changes_only_what_it_names():
    alt, base = load_yaml(ROOT / "configs" / "builds" / f"{ALT}.yaml"), load_yaml(ROOT / "configs" / "builds" / f"{BASE}.yaml")
    assert differences(alt, base) == SPEC_CHANGES
    assert alt["projector"]["source_level_db_rms"] == 203.0 and alt["projector"]["waveform"]["duration_s"] == 4.0
    assert alt["projector"]["waveform"]["type"] == "hfm" and base["projector"]["waveform"]["type"] == "hfm"
    assert alt["projector"]["model"] == "2 x Neptune T170 (vertical stack)" and base["projector"]["model"] == "Neptune T170"  # the owner, 2026-12-03
    assert not [i for i in bs.validate(bs.load(ALT)) if i.level == "error"]
    text = (ROOT / "configs" / "builds" / f"{ALT}.yaml").read_text()
    for said in ("D-255", "D-260", "Q68", "209 dB", "2 x Neptune T170 (vertical stack)", "203.5 dB", "543 V", "3.0 km", "19.1 %", "unconfirmed",
                 "superseded", "SUPERSEDED"):
        assert said in text, said


def test_the_alternate_sonar_and_deployment_differ_from_the_shipped_only_in_name_energy_and_window():
    alt, base = load_sonar_config("popoto_long_range_3row_ss5"), load_sonar_config("popoto_long_range_3row")
    got = differences(alt, base)
    assert got == {("name",), ("build",), ("transmit", "waveform", "duration"), ("transmit", "waveform", "source_level_db_rms"),
                   ("receive", "window", "range"), ("hardware", "projector", "model")}, got   # the model names: metadata, read by no chain
    assert alt["transmit"]["waveform"]["type"] == "hfm" and base["transmit"]["waveform"]["type"] == "hfm"
    assert "source" not in alt["transmit"]["waveform"] and "source" not in base["transmit"]["waveform"]
    assert alt["transmit"]["waveform"]["duration"] == 4.0 and alt["transmit"]["waveform"]["source_level_db_rms"] == 203.0
    assert alt["receive"]["window"]["range"] == [3000.0, 12700.0]           # opens at the blind range c T / 2
    assert "receive.window" in alt["unconfirmed"] and "transmit" in alt["unconfirmed"]
    a = load_yaml(ROOT / "configs" / "deploy" / "popoto_vehicle_elevation_ss5.yaml")
    b = load_yaml(ROOT / "configs" / "deploy" / "popoto_vehicle_elevation.yaml")
    assert differences(a, b) == {("source", "sonar"), ("source", "timeout"), ("chain", "coverage", "budget", "source_level_db")}
    # the shipped (baseline) files are what the shipped spec generates, and so is the alternate's
    gen = tool("build_from_spec")
    for rel, text in gen.shipped_files().items():
        assert (ROOT / "configs" / rel).read_text() == text, rel


def test_the_alternate_build_holds_the_trade_study_figure_at_sea_state_5():
    """The build spec's own plan at the deep site at sea state 5 with the bubble law equals the trade study's figure for 4 s at 203 dB
    (docs/design/popoto_trade_study.json, `--transmit`, run again on 2026-12-03 with Q67's `cfar.hull_span_m: 100.0` (+0.074 dB on the
    threshold) and D-321's projector, so no adjustment), both classes; and it holds both by > 4 dB (the reason it exists)."""
    T = tool("popoto_trade_study")
    from gpusonar import depthplan, environment
    spec = bs.load(ALT)
    d = bs.derive(spec)
    v = bs.derive(T.variant_spec(3, 32, "2k", 4.0, 203.0))          # the study's in-memory variant of the same option
    assert all(d[k] == v[k] for k in ("source_level_db", "pulse_s", "band_hz", "rows", "per_row", "window_m", "blind_range_m"))
    d_pre_q67 = copy.deepcopy(d)
    d_pre_q67["deploy"]["chain"]["cfar"] = dict(d_pre_q67["deploy"]["chain"]["cfar"], hull_span_m=0.0)   # decoupled hull_false_alarms_per_ping: 0.000 dB cost on point threshold
    delta_th = bs.detection(d)["threshold_db"] - bs.detection(d_pre_q67)["threshold_db"]
    assert delta_th == pytest.approx(0.0, abs=1e-12)
    grid = json.loads((ROOT / "docs" / "design" / "popoto_trade_study.json").read_text())["transmit"]["grid"]["results"]
    envs = T.tx_sites(environment.load_list("illustrative"))
    classes = bs.target_classes_of(spec, range_m=12000.0)
    for key in ("deep_no_bottom_return__ss5__apl_1994", "deep_no_bottom_return_sea_state_5__as_stated"):
        plan = depthplan.plan(d, envs[key], classes)
        for c in ("large_submerged", "ship"):
            got = plan["classes"][c]["recommended"]["margin_db"]
            assert got == pytest.approx(grid[key]["4 s 203 dB"][c]["margin_db"], abs=0.05), (key, c)
            assert got >= 4.0, (key, c)
    # the baseline at the same site does not hold either (why the alternate exists)
    base = depthplan.plan(bs.derive(bs.load(BASE)), envs["deep_no_bottom_return__ss5__apl_1994"], classes)
    assert all(base["classes"][c]["recommended"]["margin_db"] < 0.0 for c in ("large_submerged", "ship"))


def test_the_alternate_is_the_working_deep12_option_backed_by_two_projector_source_array():
    """Q68 (D-260): 4 s HFM at 203 dB rms (209 dB per ping) is the measured Sea State 5 option that holds every target in
    `docs/tasks/doppler_deep12_eval.json` (`candidate_ss5_hfm4p203`), backed in `tools/projector_candidates.py` by an
    `unconfirmed` 2 x Massa TR-1075D parallel/phased source array (197 dB rms per unit, ~18 m cavitation depth)."""
    import math
    deep12 = json.loads((ROOT / "docs" / "tasks" / "doppler_deep12_eval.json").read_text())["acceptance"]
    former_alt = deep12["alternate"]
    assert former_alt["case"] == "ss5_lfm4p200" and not former_alt["accepted"]
    working = deep12["candidate_ss5_hfm4p203"]
    assert working["accepted"] and all(v["verdict"] == "PASS" for v in working["targets"].values())
    # run again with the projector at the bottom centre (D-321; job 6b11d909eac0109646acabb5): oblique 0.561 -> 0.548 dB (4 -> 5 of 6
    # pings), closing 1.22 -> 1.04 dB (5 of 6)
    assert working["targets"]["oblique"]["margin_db"] == pytest.approx(0.548, abs=0.01)
    assert working["targets"]["closing"]["margin_db"] == pytest.approx(1.04, abs=0.02)

    pc = tool("projector_candidates")
    # 2026-12-03 (the owner): the source is a vertical stack of two Neptune T170; the Massa pair is kept as a superseded candidate.
    t170 = next(a for a in pc.SOURCE_ARRAYS if a["model"] == "2 x Neptune T170 (vertical stack)")
    assert t170["status"] == "unconfirmed" and t170["units"] == 2 and not t170["superseded"]
    arr = next(a for a in pc.SOURCE_ARRAYS if a["model"] == "2 x Massa TR-1075D")
    assert arr["status"] == "unconfirmed" and arr["units"] == 2 and arr["superseded"]
    by = {c["model"]: c for c in pc.CANDIDATES}
    d_alt = bs.derive(bs.load(ALT))
    assert d_alt["pulse_s"] / d_alt["ping_interval_s"] == pytest.approx(0.191, abs=1e-3)
    ev = pc.evaluate_source_array(arr, by, d_alt, 500.0, [10.0, 20.0, 30.0, 50.0, 100.0])
    assert ev["meets_level_across_band"] is True and ev["depth_ok"] is True
    assert ev["per_unit_level_db"] == pytest.approx(203.0 - 20.0 * math.log10(2), abs=0.01)
    assert ev["least_depth_for_level_maker_m"] == pytest.approx(17.66, abs=0.1)
    sel_doc = (ROOT / "docs" / "design" / "projector_selection.md").read_text()
    assert "2 x Massa TR-1075D" in sel_doc and "`unconfirmed`" in sel_doc
    assert "2 x Neptune T170 (vertical stack)" in sel_doc


