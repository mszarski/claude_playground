"""The simulator's opt-in stage timers (sonar-0kor; python/gpusonar/sim/stage_timer.py, tools/sim_stage_timing.py).

Off (the default) they measure nothing and records are what they were; on, the record is the same bit for bit,
each ping's stages partition its wall time exactly, the nested detail lies inside its stage, and the ping's wall
agrees with a clock read outside simulate_ping within a stated slack (2 ms + 2 %: the call's own entry and exit)."""

import copy
import hashlib
import time

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.sim import run_scenario, stage_timer
from gpusonar.sim.bellhop import find_bellhop

from test_sampled_waveform import TIERS, _scenario

LFM = {"type": "lfm"}


def _digests(result):
    return [hashlib.sha256(np.ascontiguousarray(r.samples.array).tobytes()).hexdigest() for r in result.records]


def _cfg(label="image_source + reverberation", pings=2):
    cfg = _scenario(label.split(" ")[0], LFM, **copy.deepcopy(TIERS[label]))
    cfg["pings"] = {"count": pings, "interval": 0.5}
    cfg["receiver"] = {"adc": True, "ambient_noise": {"model": "wenz"}}
    return cfg


def test_hooks_do_nothing_when_off():
    assert not stage_timer.active()
    stage_timer.ping_begin()
    stage_timer.lap("x")
    stage_timer.add("y", 1.0)
    stage_timer.ping_end()
    assert stage_timer.start() is None
    stage_timer.stop("z", None)
    assert stage_timer.section("s") is stage_timer.section("t")         # one shared no-op
    n = 200_000
    t = time.perf_counter()
    for _ in range(n):
        stage_timer.lap("x")
    assert (time.perf_counter() - t) / n < 2e-6                          # well under a microsecond each here


def test_off_by_default_and_the_record_is_unchanged_with_the_timers_on(monkeypatch):
    monkeypatch.delenv(stage_timer.ENV, raising=False)
    off = run_scenario(_cfg())
    assert off.timings is None
    monkeypatch.setenv(stage_timer.ENV, "1")
    on = run_scenario(_cfg())
    assert _digests(on) == _digests(off)
    assert [r.metadata.extra_json for r in on.records] == [r.metadata.extra_json for r in off.records]
    t = on.timings
    assert len(t["pings"]) == 2
    for p in t["pings"]:
        assert abs(sum(p["stages"].values()) - p["wall_s"]) < 1e-5          # the laps partition the ping (rounded to 1 us)
        for stage in ("setup", "paths", "echo_synthesis", "reverberation_0_lambert", "reverberation_1_chapman_harris",
                      "noise", "adc", "record_assembly"):
            assert stage in p["stages"]
        # nested detail lies inside its stage
        assert p["detail"]["echo_synthesis.synthesize_into"] <= p["stages"]["echo_synthesis"] + 1e-6
        for item in ("reverberation_0_lambert", "reverberation_1_chapman_harris"):
            inner = sum(v for k, v in p["detail"].items() if k.startswith(item + "/") and k.count(".") == 0)
            assert inner <= p["stages"][item] + 1e-6
    run = t["run"]
    assert abs(run["wall_s"] - sum(v for k, v in run.items() if k != "wall_s")) < 1e-5
    assert abs(run["pings_s"] - sum(p["wall_s"] for p in t["pings"])) < 1e-5


def test_the_ping_wall_agrees_with_a_clock_outside_the_call():
    from gpusonar.sim import build_scene, make_pose, simulate_ping
    from gpusonar.sonar import SonarModel
    scene = build_scene([{"type": "points", "positions": [[5.0, 300.0, 50.0]], "target_strength_db": 10.0}], np.random.default_rng(0))
    sonar = SonarModel.load("flank_32", {"array": {"count": 4}, "receive": {"window": {"range": [250.0, 420.0]}}})
    rng = np.random.default_rng(1)
    with stage_timer.collect() as col:
        for i in range(3):
            t = time.perf_counter()
            simulate_ping(sonar, make_pose((0.0, 0.0, 30.0)), scene, rng=rng,
                          reverberation=[{"boundary_z": 100.0, "mu_db": -27.0}], noise_rms=1e-3)
            outside = time.perf_counter() - t
            inside = col.pings[-1]["wall_s"]
            assert inside <= outside
            assert outside - inside <= 2e-3 + 0.02 * outside
    assert not stage_timer.active()


def test_the_tool_prints_a_table_and_the_records_match_with_the_timers_off(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    out = tmp_path / "t.json"
    proc = subprocess.run([sys.executable, str(root / "tools" / "sim_stage_timing.py"), "--scene", "fls_120k_transit", "--pings", "1",
                           "--set", "sonar_overrides.receive.window.range=[20.0, 25.0]", "--check-off", "--json", str(out)],
                          capture_output=True, text=True, cwd=root, timeout=900)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "ping wall (sum of the stages)" in proc.stdout
    assert "CHECK_OFF records bit for bit: True" in proc.stdout
    data = json.loads(out.read_text())
    assert data["check_off"]["bit_for_bit"] and len(data["digests"]) == 1


@pytest.mark.skipif(find_bellhop() is None, reason="needs Bellhop (GPUSONAR_BELLHOP)")
def test_the_bellhop_run_and_the_arrivals_reader_are_split_out_in_the_first_ping(monkeypatch):
    monkeypatch.setenv(stage_timer.ENV, "1")
    cfg = _cfg("eigenray")
    cfg["propagation"]["paths"] = "bellhop"   # the default path maker is own_rays since D-361/D-379
    cfg["reverberation"] = [{"boundary_z": 100.0, "mu_db": -27.0}]
    res = run_scenario(cfg)
    first, later = res.timings["pings"]
    assert first["detail"]["bellhop.program"] > 0.0 and first["detail"]["bellhop.read_arrivals"] > 0.0
    assert first["detail"]["bellhop.program"] + first["detail"]["bellhop.read_arrivals"] <= first["stages"]["paths"] + 1e-6
    assert "bellhop.program" not in later["detail"]                       # the arrivals are cached for the next ping
    assert later["detail"]["bellhop.eigenray_lookup"] > 0.0
    assert "reverberation_0_lambert/bellhop.eigenray_lookup" in later["detail"]
    monkeypatch.delenv(stage_timer.ENV)
    assert _digests(run_scenario(cfg)) == _digests(res)


@pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
def test_on_cuda_the_stages_are_timed_and_the_record_is_the_one_without_timers(monkeypatch):
    cfg = _cfg()
    monkeypatch.delenv(stage_timer.ENV, raising=False)
    off = run_scenario(cfg, backend=core.Backend.Cuda)
    monkeypatch.setenv(stage_timer.ENV, "1")
    on = run_scenario(cfg, backend=core.Backend.Cuda)
    for a, b in zip(on.records, off.records):
        x, y = np.asarray(a.samples.array), np.asarray(b.samples.array)
        # the device sums with atomic adds, whose order is not fixed: equal to float rounding, not always bit for bit
        assert np.max(np.abs(x - y)) <= 1e-5 * np.max(np.abs(y))
    assert on.timings["pings"][0]["stages"]["echo_synthesis"] > 0.0


def test_set_indexes_a_list_by_an_integer_key():
    # sonar-lnnh: `--set scene.0.synthesis=convolution` switches a scene's seabed to the convolution bed.
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "tools" / "sim_stage_timing.py"
    spec = importlib.util.spec_from_file_location("sim_stage_timing_sets", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = {"scene": [{"type": "seafloor"}, {"type": "box"}], "synthesis": {"beam_floor_db": -40.0}}
    out = mod.apply_sets(cfg, ["scene.0.synthesis=convolution", "synthesis.beam_floor_db=-30.0", "scene.1={type: sphere}"])
    assert out["scene"][0] == {"type": "seafloor", "synthesis": "convolution"}
    assert out["scene"][1] == {"type": "sphere"} and out["synthesis"]["beam_floor_db"] == -30.0
