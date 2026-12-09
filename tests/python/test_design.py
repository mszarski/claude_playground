"""The design is traceable: every owner requirement is met by the config files, the design
report is generated from them and is up to date, and the configuration knobs it relies on
(field of view, array size, boards) do what they say."""

import importlib.util
import pathlib

import numpy as np
import pytest

from gpusonar.sim import make_pose
from gpusonar.sonar import SonarModel

pytest.importorskip("matplotlib", reason="the design report draws its diagrams with matplotlib")
ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("design_report", ROOT / "tools" / "design_report.py")
design_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(design_report)


@pytest.fixture(scope="module")
def built():
    return design_report.build(write=False)


def test_no_requirement_fails_and_only_flk3_is_partly_met(built):
    """Was `test_every_requirement_is_met` (D-360 to 2026-12-08). The owner's decision of 2026-12-09 makes FLK-3 `partly met`
    (range errors with real-site summer profiles), so the rule is now: no requirement fails outright (`met` false), and the
    one `partly met` is FLK-3 (`met` true with status `partly met`, the PART convention of D-329)."""
    _, reqs, _ = built
    assert len(reqs) >= 30
    assert {"FLK-3", "FLK-4", "FLS-X", "SAS-4"} <= {r["id"] for r in reqs}    # 12 km, environments, clutter, rocks
    assert [r["id"] for r in reqs if not r["met"]] == []
    # D-360 (`cal_s350e7` + `tail_span_m: 60.0`): FLK-3 false alarms are shown <= 1e-3 at 95 % across 20 000 pings.
    # The owner, 2026-12-09: FLK-3 reads "partly met" (range errors with real-site summer profiles; tools/design_report.py FLK3_PROFILE_PARTIAL).
    assert [r["id"] for r in design_report.check_failed(reqs)] == ["FLK-3"]
    assert [(r["id"], r["status"]) for r in reqs if r.get("status", "met") != "met"] == [("FLK-3", "partly met")]
    for r in reqs:
        assert (ROOT / r["set_in"].split(":")[0]).exists(), r["set_in"]       # the file each one points to exists


def test_design_document_is_up_to_date(built):
    _, _, text = built
    on_disk = (ROOT / "docs" / "DESIGN.md").read_text().split("<!-- measured -->")[0]
    assert on_disk.strip() == text.strip(), "run tools/design_report.py"


def test_derived_numbers_follow_from_the_configs(built):
    D, _, _ = built
    for name, f in (("fls_120k", 120e3), ("fls_170k", 170e3), ("fls_330k", 330e3)):
        d = D[name]
        assert d["wavelength_mm"] == pytest.approx(1500.0 / f * 1e3, rel=1e-6)
        assert d["array_length_m"] == pytest.approx(d["elements"] * d["pitch_mm"] / 1e3)
        assert d["grating_lobe_free_steering_deg"] >= 60.0                    # the whole 120 degree sector
        assert 0.7 < d["beamwidth_deg"] < 0.9
        assert d["min_ping_interval_s"] == pytest.approx(2 * d["max_range_m"] / 1500.0 + d["pulse_ms"] / 1e3)
        assert d["raw_data_rate_mbit_s"] == pytest.approx(d["elements"] * d["adc_rate_khz"] * 1e3 * d["adc_bits"] / 1e6)
    sas = D["sas_minsas120"]
    assert sas["along_track_resolution_cm"] == pytest.approx(2.1)
    assert sas["range_resolution_cm"] == pytest.approx(1.875)
    assert sas["max_advance_per_ping_m"] == pytest.approx(0.544, abs=1e-4)
    assert D["flank_array"]["array_gain_db"] == pytest.approx(10 * np.log10(32), abs=0.02)        # against isotropic noise: 10 log N within 0.02 dB at this pitch
    far = D["flank_long_range"]
    assert far["centre_frequency_khz"] == pytest.approx(5.0) and far["elements"] == 32
    assert far["pitch_in_wavelengths_at_top_of_band"] <= 0.61               # 0.15 m at 6 kHz
    # 12 km: one row's SNR against what the chain's own detector needs of it (no typed threshold); the 27.5 kHz array is nowhere near
    from gpusonar import buildspec as bs
    need = {n: bs.detection(bs.derive(bs.load(f"flank_face_{n}x32")))["threshold_db"] for n in (1, 3)}
    # D-256: the 2 s hyperbolic sweep carries 3 dB more energy than the former 1 s linear sweep, so ONE row now holds the
    # free-field point too (one row's SNR 17.9 dB here against 15.8 needed; at 1 s it was 14.9 dB, between the three rows' and one row's need)
    assert need[3] < need[1] < far["_eq"].snr(12000.0) and D["flank_array"]["_eq"].snr(12000.0) < 0.0
    assert far["array_gain_db"] == pytest.approx(bs.directivity_db(32, 0.15, 5000.0), abs=1e-9)        # from_sonar: the array's gain against isotropic noise


def test_twelve_km_study_matches_the_sonar_equation(built):
    """tools/flank_range_study.py and the link budget in DESIGN.md are separate code: they must agree."""
    spec = importlib.util.spec_from_file_location("study", ROOT / "tools" / "flank_range_study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    eq = built[0]["flank_long_range"]["_eq"]
    need = float(study.required_source_level(eq.center_frequency, 12000.0, 32, 25.0, eq.pulse_duration, 13.0))
    assert need == pytest.approx(eq.source_level_db - (eq.snr(12000.0) - 13.0), abs=0.6)
    # Lower frequency is better down to about 4 kHz, then noise and array length turn it round.
    sl = study.required_source_level(np.array([2e3, 4e3, 8e3, 16e3, 27.5e3]), 12000.0, 32, 25.0, 1.0, 13.0)
    assert sl[1] < sl[0] and sl[1] < sl[2] < sl[3] < sl[4] and sl[4] > 300.0
    assert study.acoustic_power_w(170.8) == pytest.approx(1.0) and study.acoustic_power_w(200.8) == pytest.approx(1000.0)


def test_fov_block_sets_beams_and_tilt():
    s = SonarModel.load("fls_330k")
    assert np.degrees(s.beamwidth_az) == pytest.approx(120.0) and np.degrees(s.beamwidth_el) == pytest.approx(5.0)
    assert np.degrees(np.arcsin(-s.boresight[2])) == pytest.approx(3.5)        # up is -z
    rec = s.make_record(make_pose())
    assert np.degrees(rec.geometry.tx.beamwidth_el) == pytest.approx(5.0)
    assert np.allclose(rec.geometry.tx.boresight, s.boresight)
    # The vertical field of view and the tilt are adjustable from an override.
    s2 = SonarModel.load("fls_330k", {"fov": {"vertical_deg": 12.0, "tilt_up_deg": -8.0}})
    assert np.degrees(s2.beamwidth_el) == pytest.approx(12.0)
    assert np.degrees(np.arcsin(-s2.boresight[2])) == pytest.approx(-8.0)
    # An explicit beamwidth wins over the block.
    s3 = SonarModel.load("fls_330k", {"array": {"beamwidth_el": 0.2}})
    assert s3.beamwidth_el == pytest.approx(0.2)
    with pytest.raises(ValueError, match="horizontal"):
        SonarModel.load("fls_330k", {"array": {"boresight": [1.0, 0.0, -0.2]}})


@pytest.mark.parametrize("name", ["fls_120k", "fls_170k", "fls_330k", "sas_minsas120"])
def test_element_count_and_pitch_are_configurable(name):
    base = SonarModel.load(name)
    wide = SonarModel.load(name, {"array": {"count": 2 * base.n_elements}})
    assert wide.n_elements == 2 * base.n_elements
    assert wide.aperture == pytest.approx(base.aperture * (2 * base.n_elements - 1) / (base.n_elements - 1))
    fine = SonarModel.load(name, {"array": {"pitch": 0.5 * float(base.config["array"]["pitch"])}})
    assert fine.aperture == pytest.approx(0.5 * base.aperture)
    rec = wide.make_record(make_pose())
    assert rec.samples.n_channels == 2 * base.n_elements


def test_flank_array_scales_by_one_number():
    for n, boards in ((8, 1), (16, 2), (32, 4), (64, 8), (44, 6)):
        s = SonarModel.load("flank_array", {"array": {"count": n}})
        assert s.n_elements == n and len(s.boards) == boards
        assert s.channel_board.tolist() == [i // 8 for i in range(n)]
        rec = s.make_record(make_pose())
        assert rec.samples.n_channels == n and len(rec.metadata.boards) == boards
    # Another band: the pitch follows by hand, the boards do not care.
    low = SonarModel.load("flank_array", {"array": {"count": 32, "pitch": 0.094},
                                           "transmit": {"waveform": {"f_start": 6e3, "f_stop": 10e3}}})
    assert low.aperture == pytest.approx(31 * 0.094)
    # With the defaults it is the stock eight-hydrophone board.
    assert np.allclose(SonarModel.load("flank_array").positions, SonarModel.load("flank_8").positions)


# --- FLK-3: whom the 12 km requirement is for (the owner, 2026-11-26; D-235) -----------------------------------------
# The owner: "Large submerged mostly but also Large Ship is what we care about". FLK-3 is checked for `large_submerged`
# first and `ship` second, at the free-field design point and at every illustrative site of the depth plan; the
# requirement row may not read as a bare pass while a listed site fails.

import json as _json
import re as _re
from gpusonar import depthplan

_PLAN = ROOT / "docs" / "design" / "flank_depth_planner.json"
_TRADE = ROOT / "docs" / "design" / "flank_trade_study.json"


def _flk3(reqs):
    return next(r for r in reqs if r["id"] == "FLK-3")


def _sites():
    """The trade study's illustrative sites (docs/design/flank_trade_study.json) and the shipped face's plans for them."""
    sites = [s["name"] for s in _json.loads(_TRADE.read_text())["sites"]]
    plans = _json.loads(_PLAN.read_text())["builds"]["flank_face_3x32"]["plans"]
    return sites, plans


def _section(text, title):
    return text.split(f"### {title}\n", 1)[1].split("\n### ", 1)[0]


def _hull_span_threshold_delta(build_name: str) -> float:
    import copy
    from gpusonar import buildspec as bs
    d = bs.derive(bs.load(build_name))
    d_pre = copy.deepcopy(d)
    # Since D-360 (`hull_false_alarms_per_ping: 2.0e-6` decoupled from `false_alarms_per_ping: 3.5e-5`), turning `hull_span_m`
    # off leaves the single-sample and cell-mean planning thresholds unchanged (0.000000 dB delta).
    d_pre["deploy"]["chain"]["cfar"] = dict(d_pre["deploy"]["chain"]["cfar"], hull_span_m=0.0)
    return bs.detection(d)["threshold_db"] - bs.detection(d_pre)["threshold_db"]


def test_flk3_names_both_classes_large_submerged_first(built):
    _, reqs, _ = built
    r = _flk3(reqs)
    assert r["classes"] == ["large_submerged", "ship"]
    words = r["requirement"]
    assert "Large submerged mostly but also Large Ship is what we care about" in words and "2026-11-26" in words
    assert words.index("`large_submerged`") < words.index("`ship`")
    assert r["value"].index("large_submerged") < r["value"].index("ship")
    # Accepted scope (Q51, Q52, Q55, Q62, Q67, Q68) plus remaining site data (`operating area`):
    for item in ("P_d >= 0.5", "false_alarms_per_ping <= 0.001", "6.9 m/s", "12.6 m/s", "operating area", "summer_60m_mud_profile"):
        assert item in r["value"], item
    assert "the worst sea state in which 12 km must hold" not in r["value"]


def test_flk3_cell_is_not_a_bare_pass_while_a_site_fails(built):
    _, reqs, text = built
    r = _flk3(reqs)
    sites, plans = _sites()
    failing = sorted({s for s in sites for c in ("large_submerged", "ship") if plans[s]["classes"][c]["recommended"]["margin_db"] < 0.0})
    assert failing, "the committed plan has failing illustrative sites: this test is written for that case"
    row = next(line for line in text.splitlines() if line.startswith("| FLK-3 |"))
    cell = row.rstrip(" |").rsplit(" | ", 1)[1]
    assert cell.strip() not in ("yes", "**yes**") and "not" in cell
    for s in failing:
        assert s in cell, s
    # Within the accepted non-shadow scope (baseline up to SS3, alternate up to SS5, thermocline shadow outside no-dive reach),
    # both baseline and alternate hold detection and false alarms <= 1e-3 at 95 % (D-360).
    # The owner, 2026-12-09: FLK-3 reads "partly met" (range errors with real-site summer profiles; tools/design_report.py FLK3_PROFILE_PARTIAL).
    assert r["status"] == "partly met" and r["met_text"].startswith(design_report.FLK3_PROFILE_PARTIAL)
    assert r["met"] is True


def test_design_point_table_per_site_equals_the_planner(built):
    _, _, text = built
    sec = _section(text, "The 12 km design point")
    sites, plans = _sites()
    tx = _json.loads(_TRADE.read_text())["transmit"]
    shipped = next(o["id"] for o in tx["options"] if o["shipped"])
    assert shipped == "2 s 197 dB"
    delta_th = _hull_span_threshold_delta("flank_face_3x32")
    assert delta_th == pytest.approx(0.0, abs=1e-12)
    # The section leads with the two named classes, the primary first, and keeps xl_auv as information only.
    head = sec.strip().split("\n\n", 1)[0]
    assert head.index("`large_submerged`") < head.index("`ship`")
    assert any("xl_auv" in line and "not the requirement" in line for line in sec.splitlines())
    rows = {}
    for line in sec.splitlines():
        m = _re.match(r"\| `(\w+)`[^|]*\| `(large_submerged|ship)` \| ([+-]\d+\.\d) dB \| (yes|no) \|.*\| (\d+\.\d) km[^|]*\| (\d+) m \| (\d+) m \(`(\w+)`[^|]*\|$", line)
        if m:
            rows[(m[1], m[2])] = (float(m[3]), m[4], float(m[5]), float(m[6]), len(rows), float(m[7]), m[8])
    for s in sites:
        for c in ("large_submerged", "ship"):
            assert (s, c) in rows, (s, c)
            margin, held, reach_km, depth, _, rec_depth, criterion = rows[(s, c)]
            # sonar-9c0x: the 12 km columns are at the best 12 km margin's own depth (`margin_planned`, which is `recommended`
            # wherever the class is held at 12 km); the last column is the planner's recommendation and its criterion.
            rec = depthplan.at_range_of_interest(plans[s]["classes"][c])
            assert rec_depth == plans[s]["classes"][c]["recommended"]["own_depth_m"] and criterion == plans[s]["classes"][c]["recommended"]["criterion"]
            assert margin == pytest.approx(rec["margin_db"], abs=0.051)                         # printed to 0.1 dB
            assert margin == pytest.approx(tx["grid"]["results"][f"{s}__as_stated"][shipped][c]["margin_db"], abs=0.051)
            assert held == ("yes" if rec["margin_db"] >= 0.0 else "no")
            assert reach_km == pytest.approx(rec["reach_m"] / 1e3, abs=0.051)
            assert depth == pytest.approx(rec["own_depth_m"], abs=0.5)
    # Worst first, by the primary class.
    order = sorted(sites, key=lambda s: rows[(s, "large_submerged")][4])
    lsm = [depthplan.at_range_of_interest(plans[s]["classes"]["large_submerged"])["margin_db"] for s in order]
    assert lsm == sorted(lsm)


def test_flk3_free_field_figures_equal_the_planners(built):
    """The design point's per-class free-field margin (buildspec.performance's ship-sized entry moved by each class's low
    target strength) equals the depth plan's own free-field margin at every site of the design point's 5 m/s wind."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import reference_plan as rp
    X = rp.twelve_km_by_site()
    sites, plans = _sites()
    calm = [s for s in sites if plans[s]["wind_speed_m_s"] == 5.0]
    assert len(calm) >= 4
    for c in rp.REQUIREMENT_CLASSES + ("xl_auv",):
        for s in calm:
            assert X["free"][c]["margin_db"] == pytest.approx(plans[s]["classes"][c]["free_field_margin_db"], abs=0.01), (c, s)


# --- FLK-3 by sea state: the baseline and the alternate (the owner, 2026-11-27; D-255, Q68) ------------------------------
# "Make it sea state 5 but have that as an alternate and the baseline is sea state 3 (i.e. for testing and prototyping, so
# the first design end to end can be ss3)." The baseline is the shipped face (2 s, 197 dB HFM), up to sea state 3; the
# alternate is configs/builds/flank_face_3x32_ss5.yaml (4 s, 203 dB HFM), at sea state 5. Every figure computed, none typed.

_D255 = "Make it sea state 5 but have that as an alternate and the baseline is sea state 3"


def _tx_grid():
    return _json.loads(_TRADE.read_text())["transmit"]["grid"]["results"]


def test_flk3_states_the_baseline_and_the_alternate_by_sea_state(built):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import reference_plan as rp
    _, reqs, _ = built
    r = _flk3(reqs)
    v = r["value"]
    assert _D255 in v and "2026-11-27" in v
    X = rp.twelve_km_by_site()
    D = X["designs"]
    assert (D["baseline"]["build"], D["baseline"]["sea_state"], D["alternate"]["build"], D["alternate"]["sea_state"]) == (
        "flank_face_3x32", 3, "flank_face_3x32_ss5", 5)
    grid = _tx_grid()
    # D-349 (2e-4 a ping): large_submerged +4.32 -> +4.04 dB, ship +6.22 -> +5.95 dB.
    # D-360 (`cal_s350e7` + `tail_span_m: 60.0`): large_submerged +4.04 -> +3.92 dB, ship +5.95 -> +5.83 dB.
    assert D["baseline"]["margins_db"]["large_submerged"] == pytest.approx(3.92, abs=0.05)
    assert D["baseline"]["margins_db"]["ship"] == pytest.approx(5.83, abs=0.05)
    for c in ("large_submerged", "ship"):
        b = grid["deep_no_bottom_return__ss3__apl_1994"]["2 s 197 dB"][c]["margin_db"]
        a = grid["deep_no_bottom_return__ss5__apl_1994"]["4 s 203 dB"][c]["margin_db"]
        assert D["baseline"]["margins_db"][c] == pytest.approx(b, abs=0.05) and b >= 0.0      # the build's own plan against the grid
        assert D["alternate"]["margins_db"][c] == pytest.approx(a, abs=0.05) and a >= 4.0
        assert f"{D['baseline']['margins_db'][c]:+.1f} dB" in v and f"{D['alternate']['margins_db'][c]:+.1f} dB" in v
    # The baseline stops at sea state 3: at sea state 4 not both classes are held (`large_submerged` < 0 dB).
    assert min(D["baseline"]["next_sea_state_margins_db"].values()) < 0.0
    by_ss = v.split("**By sea state", 1)[1]
    assert by_ss.index("the **baseline**") < by_ss.index("up to sea state 3") < by_ss.index("the **alternate** for sea state 5")
    assert "`flank_face_3x32_ss5`" in v and "4 s 203 dB" in v and "2 x Neptune T170 (vertical stack)" in v


def test_flk3_status_says_what_each_design_holds_and_does_not(built):
    """Under the accepted non-shadow FLK-3 scope, both baseline (SS3) and alternate (SS5) meet specification (`status == "met"`),
    while the status words still name per design what is and is not held, including `summer_60m_mud_profile` thermocline shadow."""
    _, reqs, text = built
    r = _flk3(reqs)
    # The owner, 2026-12-09: FLK-3 reads "partly met" (range errors with real-site summer profiles; tools/design_report.py FLK3_PROFILE_PARTIAL).
    assert r["met"] is True and r["status"] == "partly met"
    assert r["met_text"].startswith(design_report.FLK3_PROFILE_PARTIAL)
    m = r["met_text"][len(design_report.FLK3_PROFILE_PARTIAL):]
    assert m.startswith("yes (within accepted non-shadow scope): **Evidence behind \"met\"")
    assert "partly: detection yes" not in m
    assert "`flank_face_3x32`" in m and "`flank_face_3x32_ss5`" in m
    assert "baseline" in m and "alternate" in m
    alt_part = m.split("alternate", 1)[1]
    assert "`deep_no_bottom_return_sea_state_5`" in alt_part
    assert "`summer_60m_mud_profile`" in m and "thermocline shadow outside no-dive surface-layer reach" in m and "not held by either design" in m
    row = next(line for line in text.splitlines() if line.startswith("| FLK-3 |"))
    assert m in row


def test_the_design_point_table_has_the_alternates_column_at_the_sea_state_5_site(built):
    """Computed (the alternate build's own plan at the site as stated), not typed; the shipped columns as before."""
    from gpusonar import buildspec as bs, depthplan, environment
    _, _, text = built
    sec = _section(text, "The 12 km design point")
    head = next(line for line in sec.splitlines() if line.startswith("| Site | Class |"))
    assert "Alternate" in head and "4 s, 203 dB" in head
    spec = bs.load("flank_face_3x32_ss5")
    (site,) = [e for e in environment.load_list("illustrative") if e["name"] == "deep_no_bottom_return_sea_state_5"]
    plan = depthplan.plan(bs.derive(spec), site, bs.target_classes_of(spec, range_m=12000.0))
    for c in ("large_submerged", "ship"):
        line = next(line for line in sec.splitlines() if line.startswith("| `deep_no_bottom_return_sea_state_5`") and f"| `{c}` |" in line)
        cells = [x.strip() for x in line.split("|")]
        want = depthplan.at_range_of_interest(plan["classes"][c])
        assert cells[5] == f"{want['margin_db']:+.1f} dB, held, at {want['own_depth_m']:.0f} m", line
    other = next(line for line in sec.splitlines() if line.startswith("| `shelf_100m_sand`"))
    assert [x.strip() for x in other.split("|")][5] == "not planned"


# --- FLK-3 against the measurement at the deep site (docs/tasks/doppler_deep12_eval.json; sonar-rctz, Q67, Q68) ----------

def _deep12():
    return _json.loads((ROOT / "docs" / "tasks" / "doppler_deep12_eval.json").read_text())


def test_flk3_status_says_what_was_measured_for_each_design(built):
    _, reqs, text = built
    r = _flk3(reqs)
    assert r["met"] is True and r["status"] == "partly met"      # The owner, 2026-12-09: FLK-3 reads "partly met" (range errors with real-site summer profiles; tools/design_report.py FLK3_PROFILE_PARTIAL).
    m = r["met_text"]
    A = _deep12()["acceptance"]
    base = A["baseline"]
    assert base["accepted"] and all(v["verdict"] == "PASS" for v in base["targets"].values())
    part = m.split("baseline (`", 1)[1].split("; alternate (`", 1)[0]
    assert "measured holds every target" in part and "**fails**" not in part, part
    for lb in ("closing", "oblique"):
        assert f"{base['targets'][lb]['margin_db']:+.2f}" in part
    assert "sea state 4 (9.8 m/s wind): not held" in part

    former = A["former_baseline"]
    assert former["case"] == "ss3_lfm1" and not former["accepted"]
    former_alt = A["alternate"]
    assert former_alt["case"] == "ss5_lfm4p200" and not former_alt["accepted"]

    alt = A["candidate_ss5_hfm4p203"]
    assert alt["accepted"] and all(v["verdict"] == "PASS" for v in alt["targets"].values())
    alt_part = m.split("alternate (`", 1)[1].split("; thermocline shadow", 1)[0]
    assert "measured holds every target" in alt_part and "**fails**" not in alt_part, alt_part
    for lb in ("closing", "oblique"):
        assert f"{alt['targets'][lb]['margin_db']:+.2f}" in alt_part

    v = r["value"]
    assert "**Measured**" in v and "doppler_deep12_eval.json" in v
    # Run again with the projector at the bottom centre of the face (D-321; job 6b11d909eac0109646acabb5): +1.28 / +0.73 -> +1.20 / +0.53 dB
    # (baseline), +1.22 / +0.56 -> +1.04 / +0.55 dB (alternate); one seed
    assert "+1.20 / +0.53 dB" in v and "+1.04 / +0.55 dB" in v and "`cfar.hull_span_m: 100.0`" in v
    assert "`ss5_hfm4p203`" in v and "the former 4 s at 200 dB linear placeholder **fails**" in v
    sec = _section(text, "The 12 km design point")
    assert "**Measured**" in sec.strip().split("\n\n", 1)[0]


def test_design_point_table_shows_reach_limited_by_and_reference_design_lists_reverberation_rows_gain(built):
    """sonar-8fzu (D-236): `docs/REFERENCE_DESIGN.md` documents `operation.coverage.reverberation_rows_gain`,
    `docs/design/flank_depth_planner.json` carries `reach_limited_by`, and *The 12 km design point* table in
    `docs/DESIGN.md` shows `reach_limited_by` alongside `limited_by`."""
    ref_text = (ROOT / "docs" / "REFERENCE_DESIGN.md").read_text()
    assert "`operation.coverage.reverberation_rows_gain`" in ref_text

    _, _, text = built
    sec = _section(text, "The 12 km design point")
    head = next(line for line in sec.splitlines() if line.startswith("| Site | Class |"))
    assert "`limited_by`" in head and "`reach_limited_by`" in head

    sites, plans = _sites()
    for s in sites:
        for c in ("large_submerged", "ship"):
            rec = depthplan.at_range_of_interest(plans[s]["classes"][c])
            assert rec["reach_limited_by"] in ("noise", "reverberation"), (s, c)
            line = next(line for line in sec.splitlines() if line.startswith(f"| `{s}`:") and f"| `{c}` |" in line)
            cells = [x.strip() for x in line.split("|")]
            assert cells[6] == rec["limited_by"], (s, c, line)
            assert cells[7] == rec["reach_limited_by"], (s, c, line)
    # winter_200m_sand_profile ship: reverberation-limited at 12 km, noise-limited at 12.7 km reach.
    assert plans["winter_200m_sand_profile"]["classes"]["ship"]["recommended"]["limited_by"] == "reverberation"
    assert plans["winter_200m_sand_profile"]["classes"]["ship"]["recommended"]["reach_limited_by"] == "noise"

    # xl_auv information line states reach_limited_by per site (reverberation over shelf_100m_sand).
    xl_line = next(line for line in sec.splitlines() if line.startswith("For information, not the requirement: `xl_auv`"))
    for s in sites:
        rec = depthplan.at_range_of_interest(plans[s]["classes"]["xl_auv"])
        assert f"`{s}` {rec['margin_db']:+.1f} dB, reach {rec['reach_m'] / 1e3:.1f} km (`reach_limited_by` {rec['reach_limited_by']})" in xl_line


def test_design_report_check_exits_nonzero_on_partly_met_not_met_and_stale_doc(monkeypatch, built):
    """sonar-bh5c: `tools/design_report.py --check` exits 0 when all requirements are `met` and `docs/DESIGN.md` matches,
    and exits 1 on `partly met` (`PART`), `not met` (`FAIL`), or a stale `docs/DESIGN.md` without mutating files."""
    D, reqs, text = built
    # the tree as it stands: FLK-3 `partly met` (the owner, 2026-12-09), so `--check` exits 1; with every requirement `met`, 0
    monkeypatch.setattr(design_report, "build", lambda write=True: (D, reqs, text))
    assert design_report.main(["--check"]) == 1
    all_met = [dict(r, status="met") if r["id"] == "FLK-3" else dict(r) for r in reqs]
    monkeypatch.setattr(design_report, "build", lambda write=True: (D, all_met, text))
    assert design_report.main(["--check"]) == 0

    partly = [dict(r, status="partly met") if r["id"] == "FLK-3" else dict(r) for r in reqs]
    assert [r["id"] for r in design_report.check_failed(partly)] == ["FLK-3"]
    monkeypatch.setattr(design_report, "build", lambda write=True: (D, partly, text))
    assert design_report.main(["--check"]) == 1

    failed = [dict(r, met=False, status="not met") if r["id"] == "FLK-3" else dict(r) for r in reqs]
    assert [r["id"] for r in design_report.check_failed(failed)] == ["FLK-3"]
    monkeypatch.setattr(design_report, "build", lambda write=True: (D, failed, text))
    assert design_report.main(["--check"]) == 1

    monkeypatch.setattr(design_report, "build", lambda write=True: (D, reqs, text + "\n<!-- drift -->\n"))
    assert design_report.main(["--check"]) == 1


