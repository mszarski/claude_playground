"""The measurements behind FLK-3's headline claims (issue sonar-esy9, docs/tasks/AUDIT_MEASUREMENTS.md): the opt-in switches
of the tools that make them, in their quick host forms (they measure nothing), and that the document's numbers are the
committed JSON's.

- tools/detector_search_factor.py --at-default --scene SCENE --builds BUILD: a deployed build's false detections on a
  scene's target-free pings through the build's deployed chain;
- tools/doppler_bank_eval.py --chain-build BUILD: the build's deployed chain (its hull scale, bearings, elevation), the
  records given the vehicle's navigation, each target ping's depth and sigma;
- tools/doppler_gpu_runs.sh deep12 with GPUSONAR_DOPPLER_DEEP12_CHAIN=build and GPUSONAR_DOPPLER_DEEP12_ARMS.
Without the switches each tool does what it did (tests/python/test_doppler_gpu_job.py, test_detector.py)."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import doppler_bank_eval  # noqa: E402
import detector_search_factor  # noqa: E402

QUICK_SETS = ["fidelity=free_field", "reverberation=[]", "time_spread={}"]      # as the deep12 sub-run's quick form


def test_the_bank_eval_chain_build_is_the_deployment_files_chain():
    """--chain-build: the build's deployed chain (bearings -60 to 60, its elevation, the hull scale) less sync and coverage,
    engine and backend as asked; --chain-set lays over it (the hull scale off); a budget is merged into the build's cfar,
    not put in its place. Without it the chain is the defaults, as before."""
    old = (doppler_bank_eval.CHAIN_BUILD, list(doppler_bank_eval.CHAIN_SETS))
    try:
        doppler_bank_eval.CHAIN_BUILD, doppler_bank_eval.CHAIN_SETS = None, []
        assert doppler_bank_eval.chain_config("cpp", False, 3.0) == {"engine": "cpp", "backend": doppler_bank_eval.BACKEND}
        from gpusonar import buildspec as bs
        doppler_bank_eval.CHAIN_BUILD = "flank_face_3x32"
        cfg = doppler_bank_eval.chain_config("cpp", False, 3.0)
        assert cfg["cfar"] == bs.LONG_RANGE_CFAR
        assert cfg["bearings_deg"] == [-60.0, 60.0, 0.5]
        assert cfg["elevation"]["profile"]["supplied"]["source"] == "climatology" and cfg["engine"] == "cpp"
        assert "sync" not in cfg and "coverage" not in cfg
        assert doppler_bank_eval.chain_config("cpp", False, 3.0, 3.0)["cfar"] == dict(bs.LONG_RANGE_CFAR, false_alarms_per_ping=3.0)
        doppler_bank_eval.CHAIN_SETS = ["cfar.hull_span_m=0.0"]
        assert doppler_bank_eval.chain_config("cpp", False, 3.0)["cfar"]["hull_span_m"] == 0.0
        deployed = json.dumps(doppler_bank_eval.build_chain("flank_face_3x32_ss5"))
        assert '"hull_span_m": 100.0' in deployed
    finally:
        doppler_bank_eval.CHAIN_BUILD, doppler_bank_eval.CHAIN_SETS = old


def test_the_one_sided_poisson_bound():
    """None seen in N pings: the 95 % one-sided upper bound on the rate is -ln(0.05) / N, about 3 / N."""
    assert detector_search_factor.poisson_upper_one_sided(0) == pytest.approx(2.9957, abs=1e-4)
    assert detector_search_factor.poisson_upper_one_sided(1) == pytest.approx(4.7439, abs=1e-4)


def test_the_false_alarm_count_of_a_deployed_build_at_a_scene_in_its_quick_host_form(tmp_path):
    """--at-default --scene --builds, quick (free field, no boundary reverberation, 2 target-free pings in batches of one):
    the build's sonar and deployed chain, the batches' seeds and times, both counts (as deployed and with a 0 dB floor) with
    their intervals, the JSON written; with `attribute` the same pings without the hull scale. It measures nothing."""
    store = tmp_path / "fa.json"
    got = detector_search_factor.at_default_scene("flank_12km_deep_sea_state_5", ["flank_face_3x32"], 2, 30000, backend="host",
                                                  sets=QUICK_SETS + ["environment.sea_state=3"], batch=1, log=lambda *_: None,
                                                  store=store, attribute=True,
                                                  variants=[detector_search_factor.parse_variant("fix=cfar.noise_model=map"),
                                                            detector_search_factor.parse_variant("fix_nohull=cfar.noise_model=map;cfar.hull_span_m=0.0")]
                                                  )["flank_face_3x32"]
    assert json.loads(store.read_text())["flank_face_3x32"]["pings"] == 2
    assert got["sonar"] == "flank_long_range_3row" and got["channels"] == 96 and got["pings"] == 2 and got["batches"] == 2
    assert got["seeds"] == [30000, 30001] and got["chain"]["cfar"]["hull_span_m"] == 100.0
    # D-360: the deployed chain's nominal budget (3.5e-5 + 5.0e-6 + 2.0e-6 = 4.2e-5 a ping; 2e-4 under D-349), and the proof against it and FLK-3.
    assert got["chain"]["cfar"]["noise_model"] == "map" and got["budget"] == pytest.approx(4.2e-5) and got["requirement_per_ping"] == 1e-3
    pr = got["proof"]
    assert (pr["found"], pr["pings"], pr["requirement"]) == (got["found"], 2, 1e-3) and pr["budget"] == pytest.approx(4.2e-5)
    assert pr["rate_upper_95_one_sided"] == pytest.approx(got["rate_upper_95_one_sided"])
    assert not pr["shows_budget_95"] and not pr["shows_requirement_95"]          # two pings show nothing
    assert got["window_m"] == [11300.0, 12700.0]                    # the scene's receive window; the record runs a pulse further
    assert got["record_span_m"][0] == pytest.approx(11300.0, abs=5.0) and got["record_span_m"][1] > 12700.0
    assert got["found"] <= got["found_floor_0db"] and sum(got["pings_by_count"].values()) == 2
    assert got["rate_upper_95_one_sided"] >= got["per_ping"] and got["rate_95"][0] <= got["per_ping"] <= got["rate_95"][1]
    assert len(got["thresholds_db"]) == 2                       # the single sample's and the cell mean's (the hull test is not a scale)
    assert not got["stopped_early"]
    assert got["found_no_hull"] <= got["found_no_hull_floor_0db"]            # --attribute: the same pings without the hull scale
    assert got["chains_a_ping"] == 6 and got["simulate_seconds"] > 0.0 and got["chain_seconds"] > 0.0
    # --variant (opt-in, sonar-cl0q): the same pings through the deployed chain with keys set, counted at 0 dB and above
    # the chain's own floor; the measured looks of each ping with cfar.noise_model map; the floor counted as the chain does.
    assert got["floor_check"]["found"] == got["floor_check"]["floor_0db_above_floor"] == got["found"]
    fix, bare = got["variants"]["fix"], got["variants"]["fix_nohull"]
    assert fix["sets"] == ["cfar.noise_model=map"] and fix["min_snr_db"] == 9.0 and fix["found"] <= fix["found_floor_0db"]
    assert fix["noise_looks"]["pings"] == 2 and 3.0 < fix["noise_looks"]["mean"] < 6.0 and fix["noise_looks"]["dilation_mean"] >= 1.0
    assert fix["hull"]["threshold_db"] > 0.0 and bare["hull"] is None and len(fix["thresholds_db"]) == 2
    assert fix["proof"]["budget"] == pytest.approx(4.2e-5) and fix["proof"]["pings"] == 2
    with pytest.raises(ValueError):
        detector_search_factor.parse_variant("fix")


def test_the_proof_verdicts_and_pooling_parts_on_disjoint_seeds():
    """D-349's proof: the one-sided 95 % bound against the budget (2e-4) and FLK-3 (1e-3); parts of one build, scene and chain
    on disjoint seeds are summed; parts that differ or overlap are refused; a variant every part ran is pooled with its own
    budget (the detector before D-349: 1e-3)."""
    p = detector_search_factor.proof(0, 15000, 2.0e-4)                  # none in 15 000: bound 2.0e-4
    assert p["shows_budget_95"] and p["shows_requirement_95"] and not p["contradicts_budget_95"]
    p = detector_search_factor.proof(5, 10000, 2.0e-4)                  # 5e-4 a ping: bound 1.05e-3
    assert not p["shows_budget_95"] and not p["shows_requirement_95"] and not p["contradicts_requirement_95"]
    assert p["rate_upper_95_one_sided"] == pytest.approx(1.0513e-3, rel=1e-3)
    p = detector_search_factor.proof(3, 10000, 2.0e-4)
    assert p["shows_requirement_95"] and not p["shows_budget_95"] and p["contradicts_budget_95"] is False
    assert detector_search_factor.proof(40, 10000, 2.0e-4)["contradicts_requirement_95"]
    chain = {"cfar": {"hull_span_m": 100.0, "hull_highlights": 5, "noise_model": "map", "false_alarms_per_ping": 2.0e-4}}

    def part(seeds, pings, found, before):
        return {"b": {"scene": "s", "set": ["environment.sea_state=3"], "chain": chain, "budget": 2.0e-4, "seeds": seeds, "pings": pings,
                      "found": found, "found_floor_0db": found + 1, "stopped_early": False,
                      "variants": {"before": {"sets": ["cfar.noise_model=replica", "cfar.false_alarms_per_ping=1.0e-3"], "min_snr_db": 9.0,
                                              "found": before, "found_floor_0db": before}}}}
    got = detector_search_factor.pool([part([70000, 70199], 5000, 2, 30), part([71000, 71199], 5000, 1, 41)])["b"]
    assert (got["pings"], got["found"], got["found_floor_0db"]) == (10000, 3, 5)
    assert got["proof"]["shows_requirement_95"] and got["variants"]["before"]["proof"]["budget"] == pytest.approx(1e-3)
    assert got["variants"]["before"]["found"] == 71 and got["variants"]["before"]["proof"]["contradicts_requirement_95"]
    with pytest.raises(ValueError, match="overlap"):
        detector_search_factor.pool([part([70000, 70199], 5000, 2, 30), part([70100, 70299], 5000, 1, 41)])
    other = part([72000, 72199], 5000, 1, 41)
    other["b"]["set"] = ["environment.sea_state=5"]
    with pytest.raises(ValueError, match="differ"):
        detector_search_factor.pool([part([70000, 70199], 5000, 2, 30), other])


def test_the_deep12_sub_run_with_the_deployed_chain_and_arms_in_its_quick_host_form(tmp_path):
    """GPUSONAR_DOPPLER_DEEP12_CHAIN=build and GPUSONAR_DOPPLER_DEEP12_ARMS (opt-in, sonar-esy9): the build's deployed chain
    in place of `elevation={}`; each case once an arm with its arguments, its JSON under builds/<build>/<arm>/; two arms with
    the same --set list share the cached records; an arm <build>/<name> runs for that build only; each target ping carries its
    depth. It measures nothing."""
    out = tmp_path / "doppler"
    env = dict(os.environ, GPUSONAR_DOPPLER_RUNS="deep12", GPUSONAR_DOPPLER_QUICK="1", GPUSONAR_DOPPLER_BACKEND="host", OMP_NUM_THREADS="1",
               PYTHON=sys.executable, GPUSONAR_DOPPLER_DEEP12_CASES="ss3_baseline", GPUSONAR_DOPPLER_DEEP12_BUILDS="flank_face_3x32",
               GPUSONAR_DOPPLER_DEEP12_SEEDS="62", GPUSONAR_DOPPLER_DEEP12_CHAIN="build",
               GPUSONAR_DOPPLER_DEEP12_ARMS="hull|nohull:--chain-set cfar.hull_span_m=0.0 --engines cpp|flank_face_3x40/other:--engines cpp")
    env.pop("GPUSONAR_UPLOAD_REPO", None)
    got = subprocess.run(["bash", str(ROOT / "tools" / "doppler_gpu_runs.sh"), str(out)], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=1500)
    assert got.returncode == 0, got.stdout[-4000:] + got.stderr[-2000:]
    assert got.stdout.count("=== doppler deep12: exit 0") == 2 and "elevation={}" not in got.stdout
    folder = out / "builds" / "flank_face_3x32"
    on, off = (json.loads((folder / arm / "deep12_ss3_baseline_s62.json").read_text()) for arm in ("hull", "nohull"))
    for res in (on, off):
        assert res["chain_build"] == "flank_face_3x32" and "seed=62" in res["set"] and res["own_depth_m"] == 225.0
        ping = res["engines"]["cpp"]["off"]["targets"]["oblique"]["pings"][0]
        assert {"depth_m", "depth_sigma_m", "true_depth_m"} <= set(ping) and ping["true_depth_m"] == 50.0
    assert "chain_set" not in on and off["chain_set"] == ["cfar.hull_span_m=0.0"]
    assert set(on["engines"]) == {"python", "cpp"} and set(off["engines"]) == {"cpp"}
    assert len(list((out / "cache").glob("*.h5"))) == 2                 # scene and background, simulated once for both arms
    assert not (folder / "other").exists()                              # an arm named <build>/<name> runs for that build only


# --- the committed measurements (docs/tasks/audit_measurements.json) and the document ------------------------------------

import audit_measurements  # noqa: E402

@pytest.fixture(scope="module")
def AUDIT():
    return json.loads((ROOT / "docs" / "tasks" / "audit_measurements.json").read_text())


def test_the_documents_tables_are_the_jsons(AUDIT):
    """Every table of docs/tasks/AUDIT_MEASUREMENTS.md is what tools/audit_measurements.py writes from the committed JSON."""
    assert audit_measurements.check(AUDIT, (ROOT / "docs" / "tasks" / "AUDIT_MEASUREMENTS.md").read_text()) == []


def test_the_json_is_whole_and_consistent(AUDIT):
    """Five seeds a run, 6 pings a target, 4 target-free pings a run; nothing left unrun; the false-alarm counts and their
    bounds agree with each other; each build's sonar is the build's; the deployed chain carried the hull scale."""
    assert AUDIT["not_run"] == []
    for build, arms in AUDIT["deep12"]["runs"].items():
        for arm, a in arms.items():
            assert a["seeds"] == [61, 62, 63, 64, 65], (build, arm)
            assert all(t["pings"] == 30 for t in a["targets"].values()) and a["target_free_pings"] == 20, (build, arm)
            assert (a["chain_set"] == ["cfar.hull_span_m=0.0"]) == (arm == "nohull"), (build, arm)
    runs = AUDIT["false_alarm_runs"]
    for r in runs:
        assert r["chain_cfar"]["hull_span_m"] == 100.0 and r["budget"] == 1e-3 and r["window_m"] == [11300.0, 12700.0]
        assert sum(r["pings_by_count"].values()) == r["pings"] and r["found"] <= r["found_floor_0db"]
        assert r["per_ping"] == pytest.approx(r["found"] / r["pings"])
        assert r["rate_upper_95_one_sided"] == pytest.approx(detector_search_factor.poisson_upper_one_sided(r["found"]) / r["pings"])
        assert len(r["reported_detections"]) == r["found"]
    for build, r in AUDIT["false_alarm"].items():                      # pooled: the runs on the scene as it is, counts added
        mine = [x for x in runs if x["build"] == build and x["reverberation_kept"]]
        assert r["pings"] == sum(x["pings"] for x in mine) and r["found"] == sum(x["found"] for x in mine) and r["runs"] == len(mine)
        assert r["rate_upper_95_one_sided"] == pytest.approx(detector_search_factor.poisson_upper_one_sided(r["found"]) / r["pings"])
    plan = AUDIT["planner"]
    assert plan["flank_face_3x32"]["own_depth_m"] == {"large_submerged": 325.0, "ship": 225.0}
    assert plan["flank_face_3x32"]["together_own_depth_m"] == 225.0 and plan["flank_face_3x32_ss5"]["together_own_depth_m"] == 190.0
    assert {a: AUDIT["deep12"]["runs"]["flank_face_3x32_ss5"][a]["own_depth_m"] for a in ("z190", "z395")} == {"z190": 190.0, "z395": 395.0}
    assert AUDIT["deep12"]["runs"]["flank_face_3x32"]["z325"]["own_depth_m"] == 325.0


def test_the_noise_model_runs_are_whole_and_consistent(AUDIT):
    """sonar-cl0q (the false alarms at the deep site): every chain of a run counted on the same pings, the floor's count no
    more than the 0 dB count, the 9 dB count the 0 dB run's detections above 9 dB (floor_check), the one-sided bounds
    Poisson's; the measured looks only on the noise_model map chains; the deep12 arms on five seeds, and the `hull` arm
    (the deployed chain again) D-328's: the same hits, the margins to 1e-5 dB."""
    nm = AUDIT["noise_model"]
    assert len(nm["runs"]) == 8
    for r in nm["runs"]:
        assert r["window_m"] == [11300.0, 12700.0] and r["floor_check"]["found"] == r["floor_check"]["floor_0db_above_floor"]
        assert r["chains"]["deployed"]["at_floor"]["found"] == r["floor_check"]["found"]
        for name, c in r["chains"].items():
            a, z = c["at_floor"], c["at_0db"]
            assert a["pings"] == z["pings"] == r["pings"] and a["found"] <= z["found"], (r["background"], name)
            assert a["rate_upper_95_one_sided"] == pytest.approx(detector_search_factor.poisson_upper_one_sided(a["found"]) / r["pings"])
            assert ("noise_looks" in c) == ("cfar.noise_model=map" in c["sets"]), name
            if "noise_looks" in c:
                assert c["noise_looks"]["pings"] == r["pings"] and 4.0 < c["noise_looks"]["mean"] < 5.6
    runs = nm["deep12"]["runs"]
    for build, arms in runs.items():
        assert set(arms) == {"hull", "fix", "fix_b2e4", "fix_b1e4"}
        for arm, a in arms.items():
            assert a["seeds"] == [61, 62, 63, 64, 65] and all(a["accepted_by_seed"].values()), (build, arm)
        for t, mine in arms["hull"]["targets"].items():                 # A10G here, L4 there: the same hits, margins to 1e-5 dB
            theirs = AUDIT["deep12"]["runs"][build]["hull"]["targets"][t]
            assert mine["detected_by_seed"] == theirs["detected_by_seed"], (build, t)
            assert mine["margin_db_by_seed"] == pytest.approx(theirs["margin_db_by_seed"], abs=1e-5), (build, t)
    assert nm["deep12_not_run"] == []


# --- D-349's proof (docs/tasks/falsealarm_d349/): the committed parts, the pools, and the documents that state them ------

PROOF = ROOT / "docs" / "tasks" / "falsealarm_d349"


def test_the_d349_proof_pools_are_their_parts_and_the_documents_state_them():
    """The two pooled JSONs are what `detector_search_factor.pool` makes of the four committed parts (counts, proof and the
    `before` variant); the deployed chain is the long-range default (map, 2e-4); docs/tasks/AUDIT_MEASUREMENTS.md holds the
    generated proof table; FLK-3's text (tools/reference_plan.py, hence docs/DESIGN.md) states the pooled counts and that FLK-3
    is not shown, and docs/design/derived.json keeps FLK-3 partly met."""
    jobs = json.loads((PROOF / "jobs.json").read_text())["parts"]
    sys.path.insert(0, str(ROOT / "python"))
    from gpusonar import buildspec as bs
    for pool_file, names in (("pooled_base.json", ("base_a", "base_b")), ("pooled_alt.json", ("alt_a", "alt_b"))):
        parts = [json.loads((PROOF / f"{n}.json").read_text()) for n in names]
        build = jobs[names[0]]["build"]
        want = json.loads((PROOF / pool_file).read_text())[build]
        got = detector_search_factor.pool(parts)[build]
        for k in ("pings", "found", "found_floor_0db", "proof"):
            assert got[k] == want[k], (pool_file, k)
        assert got["variants"]["before"]["found"] == want["variants"]["before"]["found"]
        assert got["variants"]["before"]["proof"] == want["variants"]["before"]["proof"]
        d349_cfar = {"hull_span_m": 100.0, "hull_highlights": 5, "noise_model": "map", "false_alarms_per_ping": 2.0e-4}
        assert want["chain"]["cfar"] == d349_cfar and set(d349_cfar) <= set(bs.LONG_RANGE_CFAR) and want["pings"] == 10000
        assert want["set"] == [f"environment.sea_state={jobs[names[0]]['sea_state']}"]
        # what D-349's proof said, worst first: FLK-3 not shown at 2e-4, the budget contradicted
        assert not want["proof"]["shows_requirement_95"] and want["proof"]["contradicts_budget_95"]
    doc = (ROOT / "docs" / "tasks" / "AUDIT_MEASUREMENTS.md").read_text()
    table = audit_measurements.table_proof_d349()
    assert table and table in doc and "9 false detections in 10 000" in doc and "6 in 10 000" in doc
    import reference_plan
    text = reference_plan.d349_proof_text()
    assert "9 in 10000 (9.0e-04 a ping" in text and "6 in 10000 (6.0e-04 a ping" in text and "**FLK-3 is not shown**" in text
    assert "3.0 to 4.5 times the detector's own budget" in text and "82 in 10000 and 71 in 10000" in text
    assert text in (ROOT / "docs" / "DESIGN.md").read_text()
    flk3 = next(r for r in json.loads((ROOT / "docs" / "design" / "derived.json").read_text())["requirements"] if r["id"] == "FLK-3")
    # The owner, 2026-12-09: FLK-3 reads "partly met" (range errors with real-site summer profiles; tools/design_report.py FLK3_PROFILE_PARTIAL).
    assert flk3.get("status") == "partly met"
