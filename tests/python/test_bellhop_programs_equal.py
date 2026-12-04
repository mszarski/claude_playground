"""Fortran Bellhop, bellhopcxx and bellhopcuda give the same arrivals (sonar-249n).

bellhopcxx and bellhopcuda are the CPU and CUDA builds of github.com/A-New-BellHope/bellhopcuda (GPL-3, run as separate
programs, never linked). They are optional programs of the `eigenray` and `eigenray3d` tiers: these tests say how far
their arrivals are from the Fortran program the tiers use by default (GPUSONAR_BELLHOP), on

(a) two small closed cases (shallow isovelocity water over sand; the Munk profile in deep water);
(b) the Bellhop runs the simulator makes for the shipped `eigenray` scenes, as `tools/bellhop_programs.py capture`
    kept them in GPUSONAR_BHC_CORPUS (inputs and Fortran's arrivals; GPUSONAR_JOB=bhprograms of tools/gpu_job.sh);
(c) the `eigenray3d` tier's level-bed case of test_bellhop3d_provider.py with each program as GPUSONAR_BELLHOP3D;
(d) bellhopcuda with no GPU visible: a clear error naming the program, no substitute.

The programs: GPUSONAR_BELLHOPCXX and GPUSONAR_BELLHOPCUDA (the generic programs `bellhopcxx`, `bellhopcuda`; built by
tools/build_oracles.sh --bhc). Without one its tests skip, naming the variable; those variables are not oracle
variables of oracle_gate.py, so GPUSONAR_REQUIRE_ORACLES alone does not make them fail (the full suite does not need
bellhopcuda). GPUSONAR_REQUIRE_BHC=1 (set by tools/gpu_job.sh GPUSONAR_BHC_ORACLES=1) turns their skips into failures.

Since sonar-vuey the simulator runs bellhopcxx as `-1 -mem=1GB` (one thread: it joins arrival pairs as Fortran does)
unless GPUSONAR_BHC_ARGS is set, so (a) and (b), which run the programs as the simulator does, now compare that way of
running bellhopcxx (before: multi-threaded, pairs joined by `compare_arrivals`); bellhopcuda is run as before. (e) holds
the default: equal to Fortran within the same bounds, and identical run to run.

The bounds are set from the measurement (job ids and numbers in docs/RESULTS.md, "Bellhop programs"), with the
margin stated at each; they were not tuned until the tests passed.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from gpusonar.sim import bellhop
from gpusonar.sim.bellhop import BellhopError, OceanEnvironment, bhc_program, munk_profile, read_arrivals, run_bellhop

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import bellhop_programs as bp  # noqa: E402

CORPUS = os.environ.get("GPUSONAR_BHC_CORPUS", "")


def _required() -> bool:
    return os.environ.get("GPUSONAR_REQUIRE_BHC", "").strip() not in ("", "0")


def _program(var: str) -> str:
    path = os.environ.get(var, "")
    if path and os.path.exists(path):
        return path
    reason = f"{var} does not name a program ({path or 'unset'}): tools/build_oracles.sh --bhc builds it"
    if _required():
        pytest.fail(f"GPUSONAR_REQUIRE_BHC is set but {reason}")
    pytest.skip(reason)


def _fortran() -> str:
    exe = os.environ.get("GPUSONAR_BELLHOP", "")
    if not exe or not os.path.exists(exe) or bhc_program(exe) is not None:
        pytest.skip("the Fortran Bellhop is needed as the reference: GPUSONAR_BELLHOP")
    return exe


PROGRAMS = {"cxx": "GPUSONAR_BELLHOPCXX", "cuda": "GPUSONAR_BELLHOPCUDA"}

# (a) The closed cases.
CLOSED = {
    "shallow_sand": dict(env=OceanEnvironment(depth=100.0, sound_speed=1500.0, sediment="medium_sand"), frequency=5000.0,
                         source=10.0, depths=np.arange(2.0, 100.0, 8.0), ranges=np.arange(500.0, 5001.0, 500.0)),
    "munk_deep": dict(env=OceanEnvironment(depth=5000.0, ssp_depth=munk_profile()[0], ssp_speed=munk_profile()[1],
                                           sediment="medium_sand"),
                      frequency=50.0, source=1000.0, depths=np.arange(500.0, 4600.0, 500.0),
                      ranges=np.arange(5000.0, 50001.0, 5000.0)),
}

# Bounds, from the measurement (job 6b120ff2eac0109646acf3af, 17 scenes, two runs each, and job 6b123aa39a452457e186ae6a,
# 24 scenes one run each, bellhopcxx and bellhopcuda; the two closed cases; popoto_12km_ocean_front apart, KNOWN below): the coherent pressure at the run's frequency, p99 over receivers, worst 1.26 dB
# (fjord_static_trial_2row) -> bound 2.0 dB; the incoherent energy after joining pairs, p99, worst 0.60 dB
# (flank_ridge_nx2d) -> bound 1.0 dB. Margins about 1.6 times. Eigenray-by-eigenray delays and amplitudes are printed,
# not bounded: about 1 % of eigenrays (steep, many-bounce, at beam edges) pair with a different eigenray or split
# differently (amplitude p99 up to 9 dB, delay max 21 ms on fjord_static_trial_2row), a real difference of the programs'
# boundary handling (their doc/accuracy.md), reported in docs/tasks/BELLHOP_PROGRAMS.md, not hidden by a loose bound.
BOUNDS = {"pressure_db_p99": 2.0, "joined_energy_db_p99": 1.0}


def _report(label, name, d):
    print(f"\n[bellhop programs] {label} {name}: arrivals {d['arrivals_ref']} -> {d['arrivals_other']}, joined into eigenrays "
          f"{d['eigenrays_ref']} -> {d['eigenrays_other']}; pressure dB p50 {d['pressure_db']['p50']:.4f} p99 {d['pressure_db']['p99']:.4f} "
          f"max {d['pressure_db']['max']:.4f}; joined energy dB p99 {d['joined_energy_db']['p99']:.4f} max {d['joined_energy_db']['max']:.4f} "
          f"(as written p99 {d['energy_db']['p99']:.3f}); eigenray delay p95 {d['delay_s']['p95']:.3e} p99 {d['delay_s']['p99']:.3e} max {d['delay_s']['max']:.3e} s, "
          f"amp dB p95 {d['amp_db']['p95']:.4f} p99 {d['amp_db']['p99']:.4f} max {d['amp_db']['max']:.4f}, launch p99 {d['launch_deg']['p99']:.4f} max {d['launch_deg']['max']:.4f} deg; "
          f"paired {d['paired']} unpaired {d['unpaired']} (largest unpaired share {d['unpaired_energy_db_max']} dB)")


def _check(d):
    assert d["pressure_db"]["p99"] <= BOUNDS["pressure_db_p99"]
    assert d["joined_energy_db"]["p99"] <= BOUNDS["joined_energy_db_p99"]


@pytest.mark.parametrize("name", list(PROGRAMS))
@pytest.mark.parametrize("case", list(CLOSED))
def test_closed_cases_equal_fortran(case, name):
    ref_exe = _fortran()
    exe = _program(PROGRAMS[name])
    c = CLOSED[case]
    ref = run_bellhop(c["env"], c["frequency"], c["source"], c["depths"], c["ranges"], executable=ref_exe)
    got = run_bellhop(c["env"], c["frequency"], c["source"], c["depths"], c["ranges"], executable=exe)
    d = bp.compare_arrivals(ref, got)
    _report(case, name, d)
    _check(d)


# (b) The shipped scenes' runs.
def _corpus_cases():
    if not CORPUS:
        return [pytest.param(None, id="no-corpus")]
    per_scene = int(os.environ.get("GPUSONAR_BHC_CORPUS_CASES", "1"))     # the first run(s) of each scene
    return [pytest.param(c, id=f"{Path(c).parent.name}/{Path(c).name}") for c in bp.select(CORPUS, per_scene)]


# Runs where the programs genuinely disagree (measured, explained in docs/RESULTS.md): xfail with the reason, not hidden.
_FRONT = ("range-dependent water (SSP 'Q', five runs): coherent pressure p99 3.45 dB, max 24.5 dB, eigenray delays p95 10 us "
          "from Fortran, both bellhopcxx and bellhopcuda (job 6b123aa39a452457e186ae6a); the only scene over the 2 dB bound. "
          "Not explained: the programs step to the range-dependent sound-speed cells' boundaries differently (their "
          "doc/accuracy.md) is the likely cause, not shown (sonar-249n follow-up)")
_DEEP = ("refracting water over a deep bottom: coherent pressure p99 5.86 dB (popoto_env_deep_silt_1000m) and 2.29 dB "
         "(popoto_env_winter_sand_200m) from Fortran with bellhopcxx, measured on this machine's CPU (bellhopcuda not run "
         "there; its arrivals equalled bellhopcxx's on every run compared on the device); joined energy within 0.12 dB, "
         "eigenray delays up to 155 us apart: the single-frequency field near caustics is sensitive to small ray "
         "differences. Not investigated further (sonar-249n follow-up)")
KNOWN = {("popoto_12km_ocean_front", "cxx"): _FRONT, ("popoto_12km_ocean_front", "cuda"): _FRONT,
         ("popoto_env_deep_silt_1000m", "cxx"): _DEEP, ("popoto_env_deep_silt_1000m", "cuda"): _DEEP,
         ("popoto_env_winter_sand_200m", "cxx"): _DEEP, ("popoto_env_winter_sand_200m", "cuda"): _DEEP}


@pytest.mark.parametrize("name", list(PROGRAMS))
@pytest.mark.parametrize("case", _corpus_cases())
def test_scene_runs_equal_fortran(case, name):
    if case is None:
        # Not an oracle skip (tests/python/oracle_gate.py): the opt-in programs are compared on an opt-in capture.
        pytest.skip("GPUSONAR_BHC_CORPUS names no capture (the capture command of the programs tool in tools/); "
                    "GPUSONAR_BELLHOPCXX/GPUSONAR_BELLHOPCUDA runs are compared there")
    exe = _program(PROGRAMS[name])
    ref = read_arrivals(os.path.join(case, "fortran.arr"))
    arr, seconds, tmp = bp.run_case(exe, case)
    try:
        d = bp.compare_arrivals(ref, read_arrivals(arr))
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    scene = Path(case).parent.name
    _report(f"{scene}/{Path(case).name} ({seconds:.2f} s)", name, d)
    reason = KNOWN.get((scene, name))
    if reason:
        pytest.xfail(reason)
    _check(d)


# (c) eigenray3d on the level bed.
@pytest.mark.parametrize("name", list(PROGRAMS))
def test_eigenray3d_level_bed_equals_bellhop3d(name, monkeypatch):
    from gpusonar.sim.bellhop3d import Bellhop3DProvider, find_bellhop3d
    exe = _program(PROGRAMS[name])
    ref_exe = os.environ.get("GPUSONAR_BELLHOP3D") or find_bellhop3d()
    if not ref_exe or bhc_program(ref_exe) is not None:
        pytest.skip("the Fortran Bellhop3D is needed as the reference: GPUSONAR_BELLHOP3D")
    ocean = dict(depth=200.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.9, bottom_attenuation=0.5)
    source = np.array([10.0, -20.0, 50.0])
    ranges = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
    b = np.radians(30.0)
    points = np.column_stack([source[0] + ranges * np.cos(b), source[1] + ranges * np.sin(b), np.full(5, 90.0)])
    out = {}
    for label, program in (("fortran", ref_exe), (name, exe)):
        monkeypatch.setenv("GPUSONAR_BELLHOP3D", program)
        p = Bellhop3DProvider(OceanEnvironment(**ocean), 8000.0, max_range=5500.0, range_step=100.0, depth_step=20.0,
                              n_beta=61, azimuth_span=20.0)
        es = p.eigenrays(source, points)
        assert p.program == program
        loss = -10.0 * np.log10(np.sum(np.where(es.valid, np.abs(es.amplitude) ** 2, 0.0), axis=1))
        direct = es.valid & (es.n_surface == 0) & (es.n_bottom == 0)
        out[label] = (loss, es.delay[direct], es.valid.sum(axis=1), sum(r["seconds"] for r in p.runs))
    dl = out[name][0] - out["fortran"][0]
    dt = out[name][1] - out["fortran"][1]
    print(f"\n[bellhop programs] eigenray3d level bed {name}: loss diff {np.round(dl, 4)} dB, direct delay diff "
          f"{np.abs(dt).max():.2e} s, eigenrays {out['fortran'][2]} -> {out[name][2]}, seconds {out['fortran'][3]:.2f} -> {out[name][3]:.2f}")
    assert np.abs(dl).max() < 0.1
    assert np.abs(dt).max() < 2e-6


# (e) bellhopcxx as the simulator runs it by default (sonar-vuey): -1 -mem=1GB.
@pytest.mark.parametrize("case", list(CLOSED))
def test_default_bellhopcxx_equals_fortran_and_repeats(case, monkeypatch):
    """With GPUSONAR_BHC_ARGS unset, bellhopcxx runs on one thread with 1 GB of arrival memory: its arrivals are within
    the bounds above of Fortran's (the same comparison as (a)) and identical run to run (every arrival's amplitude,
    delay, angles and bounce counts). For contrast the multi-threaded run (GPUSONAR_BHC_ARGS empty) is printed."""
    ref_exe = _fortran()
    exe = _program("GPUSONAR_BELLHOPCXX")
    monkeypatch.delenv("GPUSONAR_BHC_ARGS", raising=False)
    assert bellhop.program_args(exe) == ["-1", "-mem=1GB"]
    c = CLOSED[case]
    run = lambda program: run_bellhop(c["env"], c["frequency"], c["source"], c["depths"], c["ranges"],  # noqa: E731
                                      executable=program)
    ref, first, second = run(ref_exe), run(exe), run(exe)
    fields = ("amplitude", "delay", "launch_angle", "arrival_angle", "n_surface", "n_bottom")
    for name in fields:
        a, b = getattr(first, name), getattr(second, name)
        assert all(np.array_equal(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)), f"{name} differs run to run"
    d = bp.compare_arrivals(ref, first)
    _report(f"{case} default -1 -mem=1GB", "cxx", d)
    monkeypatch.setenv("GPUSONAR_BHC_ARGS", "")
    multi = bp.compare_arrivals(ref, run(exe))
    print(f"[bellhop programs] {case} multi-threaded cxx: arrivals {multi['arrivals_ref']} -> {multi['arrivals_other']}; "
          f"one thread: {d['arrivals_ref']} -> {d['arrivals_other']}")
    _check(d)


# (d) No GPU: a clear error.
def test_bellhopcuda_without_a_gpu_is_a_clear_error(monkeypatch):
    exe = _program("GPUSONAR_BELLHOPCUDA")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    c = CLOSED["shallow_sand"]
    with pytest.raises(BellhopError) as err:
        run_bellhop(c["env"], c["frequency"], c["source"], c["depths"], c["ranges"], executable=exe, timeout=300.0)
    print(f"\n[bellhop programs] bellhopcuda with CUDA_VISIBLE_DEVICES='': {str(err.value)[:600]}")
    assert "bellhopcuda" in str(err.value) and "GPU" in str(err.value)


def test_compare_arrivals_measures_what_it_says():
    """No program: two hand-made arrival sets one arrival apart in amplitude, delay and count."""
    a = bellhop.Arrivals(1000.0, np.array([10.0]), np.array([100.0]))
    for arr, amp, delay, n in ((a, [1.0, 0.5], [0.1, 0.2], 2),):
        arr.amplitude, arr.delay = [[np.array(amp, dtype=complex)]], [[np.array(delay)]]
        arr.launch_angle = [[np.zeros(n)]]
        arr.arrival_angle = [[np.zeros(n)]]
        arr.n_surface, arr.n_bottom = [[np.array([0, 1])]], [[np.array([0, 0])]]
    b = bellhop.Arrivals(1000.0, np.array([10.0]), np.array([100.0]))
    b.amplitude, b.delay = [[np.array([1.0 * 10 ** (0.5 / 20)], dtype=complex)]], [[np.array([0.1 + 2e-6])]]
    b.launch_angle, b.arrival_angle = [[np.zeros(1)]], [[np.zeros(1)]]
    b.n_surface, b.n_bottom = [[np.array([0])]], [[np.array([0])]]
    d = bp.compare_arrivals(a, b)
    assert d["arrivals_ref"] == 2 and d["arrivals_other"] == 1 and d["receivers_count_differs"] == 1
    assert d["paired"] == 1 and d["unpaired"] == 1
    assert abs(d["amp_db"]["max"] - 0.5) < 1e-9 and abs(d["delay_s"]["max"] - 2e-6) < 1e-12
    assert abs(d["unpaired_energy_db_max"] - 10 * np.log10(0.25 / 1.25)) < 1e-9
