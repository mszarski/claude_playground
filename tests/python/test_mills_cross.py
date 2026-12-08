"""The Mills-cross FLS sonars (sonar-v3at; docs/FLS_3D_DESIGN.md Sec. 7): a vertical transmit line with a list of
beams and a per-ping schedule (python/gpusonar/transmit_beams.py), the cross sonars `fls_*_cross`, the steered line's
cone pattern in synthesis (core/directivity.hpp `line_directivity`, both engines), narrow mode's elevation
(recon/mills_cross.py), and the default mode against the line-array sonars it replaces in the scenes.

Measured numbers are printed (run with -s).
"""

import copy
import hashlib
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import transmit_beams as tb
from gpusonar.config import load_scenario_config
from gpusonar.sim import Scene, make_pose, run_scenario, simulate_ping
from gpusonar.sonar import SonarModel

core = gs.core
REPO = Path(__file__).resolve().parents[2]
LINE_SONARS = ["fls_120k", "fls_170k", "fls_300k", "fls_330k", "fls_400k", "fls_750k"]
# The scenes that used a 2-D (line-array) FLS sonar before this package and use its cross now; the line-array twins
# kept for comparison name the old sonar (`*_line`).
MOVED = sorted(p.stem for p in (REPO / "configs/scenarios").glob("*.yaml")
               if re.search(r"^sonar: fls_\d+k_cross\b", p.read_text(), re.M) and "narrow" not in p.stem)
LINE_TWINS = ["fls_120k_transit_line", "fls_120k_cluttered_seabed_line", "fls_120k_thermocline_line"]


# --- helpers --------------------------------------------------------------------------------------------------------

def _dump(obj, depth=0):
    """A canonical, comparable form of a record (or any part of one): every attribute, floats bit for bit."""
    if isinstance(obj, (bool, int, str)) or obj is None:
        return obj
    if isinstance(obj, float):
        return float(obj).hex()
    if isinstance(obj, np.ndarray):
        return (obj.dtype.str, obj.shape, hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest())
    if isinstance(obj, (list, tuple)):
        return [_dump(x, depth + 1) for x in obj]
    if hasattr(obj, "name") and type(obj).__name__ in ("Mode", "SampleKind", "WaveformType", "TransmitKind"):
        return str(obj)
    out = {}
    for a in dir(obj):
        if a.startswith("_") or a in ("data_ptr", "storage", "copy"):
            continue
        v = getattr(obj, a)
        if callable(v) and not isinstance(v, np.ndarray):
            continue
        out[a] = _dump(v, depth + 1)
    return out if out else repr(obj)


def _record_dump(r, drop_array_id=True):
    d = _dump(r)
    if drop_array_id:
        d["metadata"].pop("array_id")
    return d


def _narrow(name="fls_120k_cross", schedule=(("n1",), ("n2",), ("n3",), ("n4",)), extra=None):
    over = {"transmit": {"schedule": [list(s) for s in schedule]}}
    if extra:
        over = gs.config.deep_merge(over, extra)
    return SonarModel.load(name, over)


# --- config: lines, beams, schedules --------------------------------------------------------------------------------

@pytest.mark.parametrize("name", LINE_SONARS)
def test_each_line_sonar_has_a_cross_whose_default_beam_is_unsteered(name):
    cross = SonarModel.load(name + "_cross")
    plan = cross.beam_plan
    assert plan is not None and cross.name == name + "_cross"
    beam, slot = tb.beam_for(plan, 0)
    assert slot == 0 and beam["steer_deg"] == 0.0 and beam["width"] == "transmit"
    assert len(plan["schedule"]) == 1 and beam["id"] == plan["default"] and tb.level_db(plan, beam) == 0.0
    # the receive line is the old sonar's
    old = SonarModel.load(name)
    assert np.array_equal(cross.positions, old.positions)
    assert plan["line"]["count"] == 24
    assert np.allclose(plan["line"]["axis"], tb.line_axis({"axis": [0, 0, 1]}, old.config["transmit"].get("boresight", old.boresight)))


def test_the_line_sonars_and_fls_330k_3d_are_unchanged():
    """The old files stay as they were (no transmit line); the 3-D sonar is not a cross."""
    for name in LINE_SONARS + ["fls_330k_3d"]:
        assert SonarModel.load(name).beam_plan is None, name


def _bad(over, match):
    with pytest.raises(ValueError, match=match):
        SonarModel.load("fls_120k_cross", over)


def test_bad_schedules_beams_and_lines_are_refused():
    _bad({"transmit": {"schedule": [["n9"]]}}, "no beam 'n9'")
    _bad({"transmit": {"schedule": [["n1", "n2"]]}}, "one beam per ping.*coded")
    _bad({"transmit": {"schedule": []}}, "non-empty")
    _bad({"transmit": {"beams": [{"id": "a"}, {"id": "a"}]}}, "given twice")
    _bad({"transmit": {"beams": [{"steer_deg": 1.0}]}}, "needs an `id`")
    _bad({"transmit": {"beams": [{"id": "a", "waveform": "chirp_up"}], "schedule": [["a"]]}}, "coded transmit")
    _bad({"transmit": {"beams": [{"id": "a", "elements": {"first": 20, "count": 6}}], "schedule": [["a"]]}}, "outside the line")
    _bad({"transmit": {"beams": [{"id": "a", "elements": {"first": 0, "count": 6}, "beamwidth_el_deg": 5.0}],
                       "schedule": [["a"]]}}, "more than 20 % apart")
    _bad({"transmit": {"beams": [{"id": "a", "bogus": 1}], "schedule": [["a"]]}}, "unknown keys")
    _bad({"transmit": {"line": {"count": 0}}}, "whole number")
    _bad({"transmit": {"line": {"axis": [0, 1, 0]}}}, "must be vertical")
    with pytest.raises(ValueError, match="without transmit.beams"):
        SonarModel.load("fls_120k", {"transmit": {"schedule": [["wide"]]}})
    with pytest.raises(ValueError, match="needs transmit.line"):
        SonarModel.load("fls_120k", {"transmit": {"beams": [{"id": "a"}]}})


def test_a_steer_beyond_the_grating_lobe_limit_of_the_pitch_is_refused():
    """pitch <= lambda_min / (1 + |sin steer|): 10 mm at 130 kHz (lambda_min 11.54 mm) steers to 8.85 deg at most."""
    line = {"line": {"pitch": 0.010, "count": 12}, "default_beam": "a"}
    SonarModel.load("fls_120k_cross", {"transmit": {**line, "beams": [{"id": "a", "steer_deg": 8.5}], "schedule": [["a"]]}})
    with pytest.raises(ValueError, match=r"grating lobe.*at most 8\.85"):
        SonarModel.load("fls_120k_cross", {"transmit": {**line, "beams": [{"id": "a", "steer_deg": 9.5}], "schedule": [["a"]]}})
    # the shipped lines are below half a wavelength at the top of their bands: any steer is free of grating lobes
    for name in LINE_SONARS:
        m = SonarModel.load(name + "_cross")
        lam_min = 1500.0 / max(m.waveform_config["f_start"], m.waveform_config["f_stop"])
        assert m.beam_plan["line"]["pitch"] / lam_min < 0.5, name


def test_yaml_numbers_of_the_cross_sonars_are_floats():
    import yaml
    for name in LINE_SONARS:
        cfg = yaml.safe_load((REPO / f"configs/sonars/{name}_cross.yaml").read_text())
        assert isinstance(cfg["transmit"]["line"]["pitch"], float), name


# --- the per-ping transmit element ----------------------------------------------------------------------------------

def test_narrow_schedule_steers_the_transmit_element_ping_by_ping():
    m = _narrow()
    lam = 1500.0 / m.center_frequency
    b0 = np.asarray(SonarModel.load("fls_120k").make_record(core.Pose()).geometry.tx.boresight)
    for seq, (bid, steer) in enumerate([("n1", -7.5), ("n2", -2.5), ("n3", 2.5), ("n4", 7.5), ("n1", -7.5)]):
        r = m.make_record(core.Pose(), sequence=seq, environment={"sound_speed": 1500.0})
        b = np.asarray(r.geometry.tx.boresight)
        up = np.degrees(np.arcsin(-b[2]))                      # z down: up is -z
        assert up == pytest.approx(steer, abs=1e-9)
        assert np.degrees(np.arccos(np.clip(b @ b0, -1, 1))) == pytest.approx(abs(steer), abs=1e-6)
        assert r.geometry.tx.beamwidth_el == pytest.approx(0.886 * lam / (24 * 5.288e-3), rel=1e-12)
        block = tb.beam_of(r)
        assert block["id"] == bid and block["slot"] == seq % 4 and block["slots"] == 4
        assert tb.transmit_line_of(r) == pytest.approx((0.0, 0.0, 1.0))
        # the rest of the record is the default mode's
        d0 = _record_dump(SonarModel.load("fls_120k_cross").make_record(core.Pose(), sequence=seq,
                                                                          environment={"sound_speed": 1500.0}))
        d1 = _record_dump(r)
        for part in ("samples", "environment", "calibration", "navigation"):
            assert d1[part] == d0[part]
        assert d1["geometry"]["rx"] == d0["geometry"]["rx"]
    # a tilted mount (fls_170k, 2 deg up): the line tilts with it; the steers are about the tilted boresight
    m = _narrow("fls_170k_cross")
    r = m.make_record(core.Pose(), sequence=3)
    assert np.degrees(np.arcsin(-r.geometry.tx.boresight[2])) == pytest.approx(2.0 + 7.5, abs=1e-9)


def test_the_default_beam_writes_nothing_new_into_the_record():
    for name in LINE_SONARS:
        r = SonarModel.load(name + "_cross").make_record(core.Pose(), sequence=5)
        assert r.metadata.extra_json in ("", "{}") and tb.beam_of(r) is None and tb.transmit_line_of(r) is None


# --- every cross offers a 20 and a 5 deg beam; each beam's level (sonar-z7v9) -------------------------------------
# The owner (2026-12-04): "each of 120/170/330/300/750 should have a 20 and a 5"; fls_400k_cross too, for consistency.
DEFAULTS = {"fls_120k": ("v20", 6), "fls_170k": ("v5", 24), "fls_300k": ("today", 9), "fls_330k": ("v5", 24),
            "fls_400k": ("v20", 6), "fls_750k": ("today", 12)}
ALIASES = {"fls_120k": {"wide": "v20"}, "fls_400k": {"wide": "v20"}, "fls_170k": {"wide": "v20", "full": "v5"},
           "fls_330k": {"wide": "v20", "full": "v5"}, "fls_300k": {}, "fls_750k": {}}


def _beam_record(name, bid, seq=0, c=1500.0):
    m = SonarModel.load(name, {"transmit": {"schedule": [[bid]]}})
    return m.make_record(core.Pose(), sequence=seq, environment={"sound_speed": c})


@pytest.mark.parametrize("name", LINE_SONARS)
def test_every_cross_offers_a_20_and_a_5_degree_beam_by_one_naming_convention(name):
    """`v20` (the centre 6 of 24 elements) and `v5` (all 24), unsteered, on all six crosses; their widths are the
    aperture formula's 0.886 lambda / (n pitch) at the band centre (the 20.0 stated on fls_170k_cross and
    fls_330k_cross's `wide` is within 0.005 deg of it). Printed: the true widths."""
    plan = SonarModel.load(name + "_cross").beam_plan
    lam = 1500.0 / SonarModel.load(name).center_frequency
    pitch = plan["line"]["pitch"]
    for bid, n, target in (("v20", 6, 20.0), ("v5", 24, 5.0)):
        b = plan["beams"][bid]
        assert b["steer_deg"] == 0.0 and b["count"] == n and b["first"] == (24 - n) // 2, (name, bid)
        formula = np.degrees(0.886 * lam / (n * pitch))
        w = np.degrees(_beam_record(name + "_cross", bid).geometry.tx.beamwidth_el)
        print(f"{name}_cross {bid}: {n} elements, {w:.4f} deg (formula {formula:.4f}), "
              f"{tb.level_db(plan, b):+.2f} dB re the default beam `{plan['default']}`")
        assert formula == pytest.approx(target, abs=0.01)
        assert w == pytest.approx(formula, abs=0.005)
    assert plan["default"] == DEFAULTS[name][0] and plan["beams"][plan["default"]]["count"] == DEFAULTS[name][1]


@pytest.mark.parametrize("name", LINE_SONARS)
def test_the_old_beam_ids_still_work_as_aliases(name):
    """`wide` and `full` (D-344's ids) name the same beam as `v20` and `v5`: the same record; the record's beam block
    names the canonical id."""
    for alias, bid in ALIASES[name].items():
        a, b = _beam_record(name + "_cross", alias), _beam_record(name + "_cross", bid)
        assert _record_dump(a) == _record_dump(b), (name, alias)
        block = tb.beam_of(a)
        assert block is None if bid == DEFAULTS[name][0] else block["id"] == bid
    for bid in ("today", "n1", "n2"):
        if bid in SonarModel.load(name + "_cross").beam_plan["beams"]:
            _beam_record(name + "_cross", bid)


@pytest.mark.parametrize("name", LINE_SONARS)
def test_each_beams_level_is_scaled_from_the_default_by_its_driven_elements(name):
    """The configured source level is the default beam's; another beam's is 20 log10(n / n_default) dB from it (equal
    per-element drive, ours), in the record's `source_level_db` (calibrated sonars) and `amplitude` (all)."""
    plan = SonarModel.load(name + "_cross").beam_plan
    n0 = DEFAULTS[name][1]
    r0 = _beam_record(name + "_cross", plan["default"])
    a0, sl0 = r0.transmit.waveform.amplitude, r0.transmit.waveform.source_level_db
    # the default beam's record carries the configured level, as the line-array sonar's does
    line = SonarModel.load(name).make_record(core.Pose(), environment={"sound_speed": 1500.0})
    assert a0 == line.transmit.waveform.amplitude
    assert (np.isnan(sl0) and np.isnan(line.transmit.waveform.source_level_db)) or sl0 == line.transmit.waveform.source_level_db
    for bid, b in plan["beams"].items():
        want = 20.0 * np.log10(b["count"] / n0)
        assert tb.level_db(plan, b) == pytest.approx(want, abs=1e-12), (name, bid)
        r = _beam_record(name + "_cross", bid)
        assert 20.0 * np.log10(r.transmit.waveform.amplitude / a0) == pytest.approx(want, abs=1e-5), (name, bid)
        if not np.isnan(sl0):
            assert r.transmit.waveform.source_level_db - sl0 == pytest.approx(want, abs=1e-9), (name, bid)
        if bid != plan["default"]:
            assert tb.beam_of(r)["level_re_default_db"] == pytest.approx(want, abs=1e-12)


def test_a_beam_can_state_its_level_and_bad_level_keys_are_refused():
    beams = [{"id": "q", "elements": {"first": 9, "count": 6}}, {"id": "f", "level_re_default_db": 3.0},
             {"id": "g"}]
    plan = SonarModel.load("fls_120k_cross", {"transmit": {"beams": beams, "default_beam": "q"}}).beam_plan
    assert tb.level_db(plan, plan["beams"]["f"]) == 3.0
    assert tb.level_db(plan, plan["beams"]["g"]) == pytest.approx(20.0 * np.log10(4.0))
    r = SonarModel.load("fls_120k_cross", {"transmit": {"beams": beams, "default_beam": "q", "schedule": [["f"]]}}
                        ).make_record(core.Pose())
    r0 = SonarModel.load("fls_120k_cross", {"transmit": {"beams": beams, "default_beam": "q"}}).make_record(core.Pose())
    assert r.transmit.waveform.source_level_db - r0.transmit.waveform.source_level_db == pytest.approx(3.0, abs=1e-9)
    _bad({"transmit": {"beams": [{"id": "a", "level_re_default_db": 2.0}], "default_beam": "a"}}, "default beam's level")
    _bad({"transmit": {"beams": [{"id": "a", "level_re_default_db": "loud"}], "default_beam": "a"}}, "dB, not")
    _bad({"transmit": {"beams": [{"id": "a"}], "default_beam": "zz"}}, "default_beam 'zz': no such beam")
    _bad({"transmit": {"beams": [{"id": "a"}]}}, "default_beam 'v20': no such beam")   # the file's default, list replaced
    _bad({"transmit": {"beams": [{"id": "a"}, {"id": "b", "aliases": ["a"]}], "default_beam": "a"}}, "given twice")
    _bad({"transmit": {"beams": [{"id": "a", "aliases": "b"}], "default_beam": "a"}}, "a list of ids")
    with pytest.raises(ValueError, match="without transmit.beams"):
        SonarModel.load("fls_120k", {"transmit": {"default_beam": "wide"}})


@pytest.mark.parametrize("engine", ["cpp", "numpy"])
def test_a_5_degree_beam_echoes_12_db_above_a_20_degree_quarter_line_beam(engine):
    """fls_120k_cross: `v5` (24 elements) against `v20` (6), a point on the transmit axis (both patterns 1 there): the
    record's source level and the synthesized echo's peak differ by 20 log10 4 = 12.04 dB (both engines)."""
    want = 20.0 * np.log10(24.0 / 6.0)
    peaks, sls = {}, {}
    for bid in ("v5", "v20"):
        over = {"transmit": {"schedule": [[bid]]},
                "array": {"count": 8, "beamwidth_el": float("nan"), "beamwidth_az": float("nan")},
                "receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [45.0, 55.0]}}}
        if engine == "numpy":
            over["transmit"]["waveform"] = {"type": "sampled", "source": "lfm", "duration": 2.0e-3, "window_alpha": 0.2}
        sonar = SonarModel.load("fls_120k_cross", over)
        tmpl = sonar.make_record(core.Pose())
        b = np.asarray(tmpl.geometry.tx.boresight, dtype=float)
        tx = np.asarray(tmpl.geometry.tx.lever_arm, dtype=float)
        z0 = 20.0
        pos = np.array([0.0, 0.0, z0]) + tx + 50.0 * b / np.linalg.norm(b)
        rec = simulate_ping(sonar, make_pose((0.0, 0.0, z0)), Scene().add_points(pos[None]), engine=engine,
                            environment={"sound_speed": 1500.0}, adc=False, absorption_model="none")
        peaks[bid] = float(np.abs(rec.samples.array).max())
        sls[bid] = float(rec.transmit.waveform.source_level_db)
    echo_db = 20.0 * np.log10(peaks["v5"] / peaks["v20"])
    print(f"{engine}: v5 - v20: source level {sls['v5'] - sls['v20']:+.4f} dB, echo peak {echo_db:+.4f} dB "
          f"(stated {want:+.4f})")
    assert sls["v5"] - sls["v20"] == pytest.approx(want, abs=1e-9)
    assert echo_db == pytest.approx(want, abs=1e-3)


# --- default mode: the cross sonars reproduce the line-array sonars ------------------------------------------------

def test_the_scenes_were_moved():
    assert len(MOVED) >= 24
    for name in LINE_TWINS:
        cfg = load_scenario_config(name, expand=False)
        assert cfg["sonar"] in LINE_SONARS


def _old_and_new(scene):
    cfg = load_scenario_config(scene, expand=False)
    over = copy.deepcopy(cfg.get("sonar_overrides") or {})
    new = SonarModel.load(cfg["sonar"], over)
    old_over = copy.deepcopy(over)
    for k in ("schedule", "beams", "line", "default_beam"):
        (old_over.get("transmit") or {}).pop(k, None)
    old = SonarModel.load(cfg["sonar"].removesuffix("_cross"), old_over)
    from gpusonar import environment as site
    c = site.resolve(cfg.get("environment"), strict=False)["sound_speed"]
    return cfg, old, new, c


@pytest.mark.parametrize("scene", MOVED)
def test_every_moved_scene_makes_the_old_record_template_bit_for_bit(scene):
    """The record each ping starts from (geometry, transmit, sampling, metadata) is the line-array sonar's in every
    field but metadata.array_id; the simulator reads the sonar only through it and its config, whose keys are the old
    ones plus transmit.line/beams/schedule (which only make_record reads)."""
    cfg, old, new, c = _old_and_new(scene)
    for seq in range(4):
        pose = make_pose(np.asarray((cfg.get("platform") or {}).get("position", [0, 0, 0]), dtype=float))
        a = old.make_record(pose, sequence=seq, environment={"sound_speed": c})
        b = new.make_record(pose, sequence=seq, environment={"sound_speed": c})
        assert _record_dump(a) == _record_dump(b), (scene, seq)
        assert b.metadata.array_id == new.name and a.metadata.array_id == old.name


def _short(scene, sonar):
    cfg = load_scenario_config(scene, expand=False)
    cfg["sonar"] = sonar
    cfg["pings"] = {**cfg.get("pings", {}), "count": 1}
    return cfg


@pytest.mark.parametrize("scene", ["point_grid_fls_300k", "harbour_fls_750k", "fls_glints_on_sediment"])
@pytest.mark.parametrize("engine", ["cpp", "numpy"])
def test_moved_scenes_simulate_bit_for_bit_in_both_engines(scene, engine):
    """Whole pings (one each, every stage of the scene) of the cross sonar against the line-array sonar: the samples
    bit for bit, and the records in every field but array_id."""
    cfg_new = load_scenario_config(scene, expand=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = run_scenario(_short(scene, cfg_new["sonar"].removesuffix("_cross")), engine=engine).records[0]
        b = run_scenario(_short(scene, cfg_new["sonar"]), engine=engine).records[0]
    assert np.abs(a.samples.array).max() > 0
    assert _record_dump(a) == _record_dump(b)


@pytest.mark.skipif(os.environ.get("GPUSONAR_MILLS_ALL") != "1",
                    reason="every moved scene, both engines (minutes a scene on a CPU): GPUSONAR_MILLS_ALL=1, run in the GPU job")
@pytest.mark.parametrize("engine", ["cpp", "numpy"])
@pytest.mark.parametrize("scene", MOVED)
def test_every_moved_scene_simulates_bit_for_bit(scene, engine):
    """Every moved scene, up to its first three pings, on the host: the cross sonar's records against the line-array
    sonar's, samples bit for bit and every field but array_id. (On CUDA two runs of one sonar are not bit for bit:
    the kernel's atomic adds sum paths in no fixed order; `test_moved_scenes_on_cuda_differ_by_rounding_only`.)"""
    backend = core.Backend.Host
    runs = []
    for sonar in (load_scenario_config(scene, expand=False)["sonar"].removesuffix("_cross"),
                  load_scenario_config(scene, expand=False)["sonar"]):
        cfg = load_scenario_config(scene, expand=False)
        cfg["sonar"] = sonar
        if sonar.endswith("_cross") is False:
            for k in ("schedule", "beams", "line", "default_beam"):
                ((cfg.get("sonar_overrides") or {}).get("transmit") or {}).pop(k, None)
        cfg["pings"] = {**cfg.get("pings", {}), "count": min(int(cfg.get("pings", {}).get("count", 1)), 3)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runs.append(run_scenario(cfg, backend=backend, engine=engine).records)
    assert len(runs[0]) == len(runs[1])
    for a, b in zip(*runs):
        assert _record_dump(a) == _record_dump(b), scene
    print(f"{scene} ({engine}, {backend}): {len(runs[0])} pings bit for bit")


@pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
@pytest.mark.parametrize("scene", ["fls_120k_transit", "harbour_fls_750k"])
def test_moved_scenes_on_cuda_differ_by_rounding_only(scene):
    """On CUDA: the line-array sonar run twice, and the cross against it. The repeat is not bit for bit (atomic adds in
    no fixed order); the cross differs from the line-array sonar by no more than that rounding (relative rms 1e-6)."""
    def run(sonar):
        cfg = load_scenario_config(scene, expand=False)
        cfg["sonar"] = sonar
        cfg["pings"] = {**cfg.get("pings", {}), "count": 1}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(run_scenario(cfg, backend=core.Backend.Cuda).records[0].samples.array)
    cross = load_scenario_config(scene, expand=False)["sonar"]
    a, b, c = run(cross.removesuffix("_cross")), run(cross.removesuffix("_cross")), run(cross)
    rel = lambda x, y: float(np.sqrt(np.mean(np.abs(x - y) ** 2) / np.mean(np.abs(y) ** 2)))   # noqa: E731
    print(f"{scene} on CUDA: line vs line repeat {rel(b, a):.2e}, cross vs line {rel(c, a):.2e} (relative rms)")
    assert rel(c, a) < 1e-6 and rel(b, a) < 1e-6


# --- the steered line's pattern: a cone, not a tilted plane --------------------------------------------------------

def plane_centre_deg(steer_deg, azimuth_deg):
    """Where a tilted element pattern's beam axis is at an azimuth: tan(el) = cos(az) tan(steer)."""
    return np.degrees(np.arctan(np.cos(np.radians(azimuth_deg)) * np.tan(np.radians(steer_deg))))


def test_the_error_of_a_tilted_element_pattern_for_a_steered_line():
    """Quantified (ours): a line steered by s keeps its beam on the cone el = s at every azimuth; a tilted element's
    beam lies on a plane through the boresight, at atan(cos(az) tan(s)). At 7.5 deg steer the plane is 1.0 deg off at
    30 deg azimuth, 2.2 deg at 45, 3.7 deg at 60 (the sector edge): 0.75 of a 5 deg beam. The line's width also grows
    as 1/cos(s) (1.5 % at 10 deg), which a tilted element pattern does not do. So the existing path is wrong at the
    sector's sides: synthesis uses the cone (line_directivity)."""
    errors = {az: 7.5 - plane_centre_deg(7.5, az) for az in (0, 30, 45, 60)}
    print("plane - cone axis error at 7.5 deg steer, by azimuth:", {k: round(v, 2) for k, v in errors.items()})
    assert errors[0] == pytest.approx(0.0, abs=1e-12)
    assert errors[30] == pytest.approx(1.00, abs=0.01)
    assert errors[45] == pytest.approx(2.18, abs=0.01)
    assert errors[60] == pytest.approx(3.73, abs=0.01)
    # the NumPy line pattern: the peak on the cone at any azimuth, width 1/cos(s) in angle
    bw = np.radians(5.0)
    s = np.radians(7.5)
    b = np.array([np.cos(s), 0.0, -np.sin(s)])
    for az in (0.0, 45.0, 60.0):
        els = np.radians(np.linspace(-15.0, 0.0, 30001))           # up is negative here (z down)
        d = np.stack([np.cos(els) * np.cos(np.radians(az)), np.cos(els) * np.sin(np.radians(az)), np.sin(els)], -1)
        g = tb.line_pattern(d, b, [0, 0, 1], float("nan"), bw)
        assert np.degrees(-els[np.argmax(g)]) == pytest.approx(7.5, abs=1e-3)
    els = np.radians(np.linspace(-20.0, 5.0, 250001))
    d = np.stack([np.cos(els), 0 * els, np.sin(els)], -1)
    g = tb.line_pattern(d, b, [0, 0, 1], float("nan"), bw) ** 2
    half = np.degrees(np.ptp(els[g >= 0.5]))
    print(f"steered 7.5 deg: FWHM {half:.4f} deg against 5 deg broadside (1/cos: {5.0 / np.cos(s):.4f})")
    assert half == pytest.approx(5.0 / np.cos(s), rel=2e-3)


def test_the_line_pattern_against_a_line_of_point_projectors():
    """Oracle written apart from the model: fls_120k_cross's 24 point projectors at their pitch, delayed for a 7.5 deg
    steer, summed at 120 kHz in the far field (a Dirichlet array factor) against `line_pattern` (the continuous line's
    sinc at 0.886 lambda / L): the beam axis on the cone within 0.01 deg at every azimuth, the -3 dB width within 2 %,
    the level within 0.2 dB over the main lobe. (The sidelobes differ: discrete elements against a continuous line.)"""
    m = SonarModel.load("fls_120k_cross")
    pitch, n = m.beam_plan["line"]["pitch"], m.beam_plan["line"]["count"]
    lam = 1500.0 / 120.0e3
    zs = (np.arange(n) - 0.5 * (n - 1)) * pitch                      # along the line (z, down)
    s = np.radians(7.5)
    b = np.array([np.cos(s), 0.0, -np.sin(s)])
    bw = 0.886 * lam / (n * pitch)
    for az in (0.0, 30.0, 60.0):
        els = np.radians(np.linspace(-20.0, 5.0, 25001))
        d = np.stack([np.cos(els) * np.cos(np.radians(az)), np.cos(els) * np.sin(np.radians(az)), np.sin(els)], -1)
        phase = 2.0 * np.pi / lam * zs[None, :] * (d[:, 2:3] - b[2])          # time-delay steering to b
        oracle = np.abs(np.exp(1j * phase).sum(axis=1)) / n
        model = np.abs(tb.line_pattern(d, b, [0, 0, 1], float("nan"), bw))
        assert np.degrees(-els[np.argmax(oracle)]) == pytest.approx(7.5, abs=0.01)
        assert np.degrees(-els[np.argmax(model)]) == pytest.approx(7.5, abs=0.01)
        w_o = np.ptp(els[oracle ** 2 >= 0.5])
        w_m = np.ptp(els[model ** 2 >= 0.5])
        assert w_m == pytest.approx(w_o, rel=0.02)
        main = oracle ** 2 >= 0.5
        assert np.max(np.abs(20 * np.log10(model[main] / oracle[main]))) < 0.2


def _point_sonar(beams, schedule, extra=None):
    over = {"transmit": {"beams": beams, "schedule": schedule, "default_beam": beams[0]["id"]},
            "array": {"count": 8, "beamwidth_el": float("nan"), "beamwidth_az": float("nan")},   # omni: only the transmit shapes it
            "receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [45.0, 55.0]}}}
    if extra:
        over = gs.config.deep_merge(over, extra)
    return SonarModel.load("fls_120k_cross", over)


def _peak_of(sonar, az_deg, up_deg, engine="cpp", seq=0):
    z0 = 20.0
    r = 50.0
    a, e = np.radians(az_deg), np.radians(up_deg)
    pos = np.array([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), z0 - r * np.sin(e)])
    rec = simulate_ping(sonar, make_pose((0.0, 0.0, z0)), Scene().add_points(pos[None]), engine=engine, sequence=seq,
                        environment={"sound_speed": 1500.0}, adc=False, absorption_model="none")
    return float(np.abs(rec.samples.array).max()), rec


def _dir(az_deg, up_deg):
    a, e = np.radians(az_deg), np.radians(up_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), -np.sin(e)])


def _tilted_element(d, b, bw_az, bw_el):
    """The element pattern the record's tilted transmit element alone gives (core/directivity.hpp `directivity`)."""
    el = np.array([0.0, 0.0, 1.0]) - b * b[2]
    el /= np.linalg.norm(el)
    az = np.cross(el, b)
    return np.sinc(0.886 * (d @ az) / bw_az) * np.sinc(0.886 * (d @ el) / bw_el)


@pytest.mark.parametrize("engine", ["cpp", "numpy"])
def test_synthesis_puts_a_steered_beam_on_its_cone(engine):
    """A point at 45 deg azimuth on the steered beam's cone (7.5 deg up), against a point at 0 deg elevation under an
    unsteered beam of the same line: the echo ratio is the cone model's (line_pattern) to 1e-3, and far from what the
    tilted element pattern gives (the path before this package: about 0.78, printed). Fails without line_directivity."""
    beams = [{"id": "s", "steer_deg": 7.5}, {"id": "f", "steer_deg": 0.0}]
    son_s, son_f = _point_sonar(beams, [["s"]]), _point_sonar(beams, [["f"]])
    steered, rec = _peak_of(son_s, 45.0, 7.5, engine)
    assert tb.transmit_line_of(rec) is not None
    flat, rec0 = _peak_of(son_f, 45.0, 0.0, engine)
    assert tb.transmit_line_of(rec0) is None
    tx_s, tx_f = rec.geometry.tx, rec0.geometry.tx
    b_s, b_f = np.asarray(tx_s.boresight), np.asarray(tx_f.boresight)
    cone = (tb.line_pattern(_dir(45.0, 7.5), b_s, [0, 0, 1], tx_s.beamwidth_az, tx_s.beamwidth_el)
            / tb.line_pattern(_dir(45.0, 0.0), b_f, [0, 0, 1], tx_f.beamwidth_az, tx_f.beamwidth_el))
    plane = (_tilted_element(_dir(45.0, 7.5), b_s, tx_s.beamwidth_az, tx_s.beamwidth_el)
             / _tilted_element(_dir(45.0, 0.0), b_f, tx_f.beamwidth_az, tx_f.beamwidth_el))
    print(f"{engine}: steered-on-cone / unsteered-on-axis = {steered / flat:.5f}; cone model {cone:.5f}, "
          f"tilted element {plane:.5f}")
    assert steered / flat == pytest.approx(cone, abs=1e-3)
    assert abs(plane - cone) > 0.1


@pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
def test_cuda_synthesis_of_a_steered_line_matches_the_host():
    from test_sampled_engine import assert_same
    sonar = _point_sonar([{"id": "s", "steer_deg": 7.5}], [["s"]])
    rng = np.random.default_rng(5)
    pts = np.column_stack([rng.uniform(46, 54, 8), rng.uniform(-40, 40, 8), 20.0 - rng.uniform(1, 9, 8)])
    recs = [simulate_ping(sonar, make_pose((0.0, 0.0, 20.0)), Scene().add_points(pts), backend=bk,
                          environment={"sound_speed": 1500.0}, adc=False) for bk in (core.Backend.Host, core.Backend.Cuda)]
    assert tb.transmit_line_of(recs[0]) is not None
    assert_same(recs[1].samples.array, recs[0].samples.array, "steered line, CUDA against host")


@pytest.mark.parametrize("kind", ["baseband", "real"])
def test_engines_agree_on_a_steered_line_with_a_sampled_pulse(kind):
    """The NumPy sampled synthesis (waveform.py, line_pattern) against the C++ kernel (line_directivity)."""
    from test_sampled_engine import assert_same
    wave = {"type": "sampled", "source": "lfm", "duration": 2.0e-3, "window_alpha": 0.2}
    sonar = _point_sonar([{"id": "s", "steer_deg": -7.5}], [["s"]],
                         {"transmit": {"waveform": wave}, "receive": {"kind": kind}, "array": {"beamwidth_el": None}})
    rng = np.random.default_rng(4)
    pts = np.column_stack([rng.uniform(46, 54, 6), rng.uniform(-30, 30, 6), 20.0 + rng.uniform(1, 8, 6)])
    recs = [simulate_ping(sonar, make_pose((0.0, 0.0, 20.0), velocity=(1.0, 0.0, 0.0)), Scene().add_points(pts),
                          engine=e, environment={"sound_speed": 1500.0}, adc=False) for e in ("cpp", "numpy")]
    assert tb.transmit_line_of(recs[0]) is not None
    assert_same(recs[0].samples.array, recs[1].samples.array, f"steered line, sampled LFM ({kind})")


# --- narrow mode: elevation from one steer cycle --------------------------------------------------------------------

def _cycle(up_deg, az_deg=10.0, noise_rms=0.0, velocity=(0.0, 0.0, 0.0), seed=3):
    """Four pings (n1..n4) of fls_120k_cross on one point 50 m from the TRANSMITTER (lever arm 0.1 m below the platform
    point), `up_deg` above it (positive up here): the elevation narrow mode measures is the transmitter's."""
    z0, r = 20.0, 50.0
    z_tx = z0 + 0.1
    a, e = np.radians(az_deg), np.radians(up_deg)
    pos = [r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), z_tx - r * np.sin(e)]
    cfg = {"name": "t", "sonar": "fls_120k_cross", "fidelity": "free_field", "seed": seed,
           "sonar_overrides": {"transmit": {"schedule": [["n1"], ["n2"], ["n3"], ["n4"]]},
                               "receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [44.0, 56.0]}}},
           "environment": {"sound_speed": 1500.0, "temperature": 12.0, "salinity": 35.0,
                           "overrides": {"sound_speed_m_s": "a nominal speed for the test geometry"}},
           "platform": {"position": [0.0, 0.0, z0], "velocity": [0.0, 0.0, 0.0]},
           "pings": {"count": 4, "interval": 0.5},
           "scene": [{"type": "points", "positions": [pos], "velocity": list(velocity), "target_strength_db": 10.0}],
           "receiver": {"adc": False, "noise_rms": noise_rms}, "absorption": "none"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg).records, r, az_deg


def _estimate(records, r, az, cell=0):
    from gpusonar.recon import mills_cross
    ranges = np.arange(r - 2.0, r + 2.0, 0.025)
    bearings = np.radians(np.arange(az - 4.0, az + 4.0, 0.1))
    imgs = mills_cross.cycle_images(records, ranges, bearings)
    est = mills_cross.narrow_elevation(imgs, records, cell=cell)
    both = mills_cross.combine_steers(imgs)
    i, j = np.unravel_index(np.argmax(both), both.shape)
    return float(np.degrees(est.elevation_rad[i, j])), est, (i, j)


@pytest.mark.parametrize("up_deg", [-6.0, -1.0, 3.0, 8.0])
def test_narrow_mode_measures_a_point_targets_elevation(up_deg):
    """Noise free: the elevation at the cycle's peak pixel within 0.1 deg of the truth (elevation positive down in the
    estimate). Measured (ours): printed."""
    records, r, az = _cycle(up_deg)
    el, est, (i, j) = _estimate(records, r, az)
    print(f"truth {up_deg:+.1f} deg up: estimate {-el:+.3f} deg up, residual {est.residual[i, j]:.2e}, "
          f"depth {est.depth_m[i, j]:.3f} m (truth {20.1 - 50.0 * np.sin(np.radians(up_deg)):.3f})")
    assert -el == pytest.approx(up_deg, abs=0.02)
    assert est.depth_m[i, j] == pytest.approx(20.1 - 50.0 * np.sin(np.radians(up_deg)), abs=0.05)


def test_narrow_mode_precision_with_noise():
    """With receiver noise at two levels: the spread of the estimate over seeds, and the per-ping SNR at the peak (the
    weakest ping's peak power over the image's median power). Printed; held to a quarter of the 5 deg beam."""
    from gpusonar.recon import mills_cross
    for noise in (2.0e-3, 2.0e-2):
        errs, snrs = [], []
        for seed in range(6):
            records, r, az = _cycle(3.0, noise_rms=noise, seed=seed)
            el, est, (i, j) = _estimate(records, r, az)
            errs.append(-el - 3.0)
            imgs = mills_cross.cycle_images(records, np.arange(r - 2.0, r + 2.0, 0.025),
                                            np.radians(np.arange(az - 4.0, az + 4.0, 0.1)))
            snrs.append(min(10 * np.log10(np.abs(im.image[i, j]) ** 2 / np.median(np.abs(im.image) ** 2)) for im in imgs))
        errs = np.asarray(errs)
        print(f"noisy ({noise:g}): weakest-ping peak over median {np.mean(snrs):.1f} dB; mean error {errs.mean():+.3f} deg, "
              f"rms {np.sqrt(np.mean(errs ** 2)):.3f} deg, worst {np.abs(errs).max():.3f} deg over {len(errs)} seeds")
        assert np.sqrt(np.mean(errs ** 2)) < 1.25


def test_a_target_moving_between_pings_smears_the_estimate():
    """A target closing at 0.5 m/s moves 0.25 m between pings (7 range resolutions): the pixel of the cycle's peak holds
    a different part of its response in each ping, and the estimate goes wrong; a per-ping maximum over a window wider
    than the 0.75 m shift over the cycle (`cell`, here +-1 m) gives it back. Measured (ours): printed."""
    records, r, az = _cycle(3.0, velocity=(-0.5, 0.0, 0.0))
    el0, _, _ = _estimate(records, r, az)
    el1, _, _ = _estimate(records, r, az, cell=(40, 3))
    print(f"moving 0.5 m/s: estimate {-el0:+.2f} deg up without a cell, {-el1:+.2f} with a +-1 m cell (truth +3.00)")
    assert abs(-el1 - 3.0) < 0.3
    assert abs(-el0 - 3.0) > abs(-el1 - 3.0)


def test_cycle_images_uses_a_hann_replica_window_by_default():
    """sonar-z7v9 (the owner's choice of D-344's recommendation a): `cycle_images` compresses with a Hann replica by
    default. `fls_120k_cross_narrow_avoidance` (three echoes 0.2 m apart in slant range at +7.5, 0, -7.5 deg up): with
    the rectangular replica ("none", the default before; still selectable) a neighbour's range sidelobes enter each
    pixel and the float reads 8.94 deg for 7.50 (D-344); with the default every one is within 0.15 deg. Measured (ours):
    printed."""
    from gpusonar.recon import fls, mills_cross
    cfg = load_scenario_config("fls_120k_cross_narrow_avoidance")
    ranges = np.arange(58.5, 61.5, 0.01)
    bearings = np.radians(np.arange(-2.0, 2.0, 0.1))
    errs = {}
    for how in ("default", "none"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            records = run_scenario(cfg).records
        kw = {} if how == "default" else {"replica_window": how}
        imgs = mills_cross.cycle_images(records, ranges, bearings, **kw)
        assert {fls._state(r).get("replica_window") for r in records} == ({"hann"} if how == "default" else {how})
        est = mills_cross.narrow_elevation(imgs, records)
        both = mills_cross.combine_steers(imgs)
        sonar = np.asarray(records[0].rx_positions()).mean(axis=0)
        e = []
        for item in cfg["scene"]:
            pos = np.asarray(item["positions"][0], dtype=float)
            r_true = float(np.linalg.norm(pos - sonar))
            i = int(np.argmin(np.abs(ranges - r_true)))
            sl = slice(max(i - 5, 0), i + 6)
            k, j = np.unravel_index(np.argmax(both[sl]), both[sl].shape)
            truth = np.degrees(np.arcsin((sonar[2] - pos[2]) / r_true))
            e.append(-np.degrees(est.elevation_rad[k + sl.start, j]) - truth)
        errs[how] = np.asarray(e)
        print(f"avoidance scene, replica window {how}: elevation errors {np.round(errs[how], 2)} deg")
    assert np.abs(errs["default"]).max() < 0.15
    assert np.abs(errs["none"]).max() > 1.0


# --- Metal (text only: no Metal compiler here; the shader is unrun on Apple hardware) ------------------------------

def test_metal_synthesis_carries_the_line_fields_in_both_struct_copies():
    from test_metal_backend import _strip_comments, _struct_fields
    metal = _strip_comments((REPO / "libs/sim/src/synth_metal.metal").read_text())
    mm = _strip_comments((REPO / "libs/sim/src/synth_metal.mm").read_text())
    f_metal, f_mm = _struct_fields(metal, "MetalSynthParams"), _struct_fields(mm, "MetalSynthParams")
    assert f_metal == f_mm
    # the four line fields, in order (no longer the struct's last: RTSIM-1 appended fields after them)
    names = [f[0] for f in f_metal]
    k = names.index("tx_line_x")
    assert names[k:k + 4] == ["tx_line_x", "tx_line_y", "tx_line_z", "tx_line_offset"]
    assert {f[1] for f in f_metal[k:k + 4]} == {"f32"}
    assert metal.count("synth_tx_directivity(params,") == 2
    assert "mp.tx_line_offset" in mm


# --- coded mode: several beams in one ping (SIM-2, sonar-j530) and the sub-aperture level law (sonar-dzz8, sonar-il2r) -

NARROW4 = ["n1", "n2", "n3", "n4"]
# Two 6-element beams (20 deg wide) steered +-6 deg: up_down_chirp's pair (ours; the 6 of n1..n4's 24 elements would
# leave a target at +-9 deg in the other beam's sidelobes).
PAIR = [{"id": "u", "steer_deg": 6.0, "elements": {"first": 9, "count": 6}},
        {"id": "d", "steer_deg": -6.0, "elements": {"first": 9, "count": 6}}]


def _coded(coding, beams=None, ids=None, extra=None, **sched):
    over = {"transmit": {"schedule": {"mode": "coded", "coding": coding, "beams": ids or NARROW4, **sched}}}
    if beams is not None:
        over["transmit"]["beams"] = beams
        over["transmit"]["default_beam"] = beams[0]["id"]
    if extra:
        over = gs.config.deep_merge(over, extra)
    return SonarModel.load("fls_120k_cross", over)


def test_coded_schedules_parse_and_bad_ones_are_refused():
    plan = _coded("subband").beam_plan
    assert plan["coded"] == {"coding": "subband", "beams": NARROW4, "guard_fraction": 0.1, "window_alpha": 0.25}
    assert plan["schedule"] == [NARROW4]
    plan = _coded("up_down_chirp", PAIR, ["u", "d"]).beam_plan
    assert plan["coded"]["coding"] == "up_down_chirp" and plan["coded"]["beams"] == ["u", "d"]
    sched = lambda **k: {"transmit": {"schedule": {"mode": "coded", "coding": "subband", "beams": NARROW4, **k}}}  # noqa: E731
    _bad(sched(coding="ofdm"), "coding 'ofdm'")
    _bad(sched(beams=["n1"]), "at least two")
    _bad(sched(beams=["n1", "n1"]), "a beam twice")
    _bad(sched(beams=["n1", "n9"]), "no beam 'n9'")
    _bad(sched(mode="cycle"), "a mapping is coded mode")
    _bad(sched(bogus=1), "unknown keys")
    _bad(sched(guard_fraction=1.0), "guard_fraction")
    _bad(sched(beams=["v20", "n1"]), "beamwidth_el_deg: transmit")
    _bad({"transmit": {"schedule": {"mode": "coded", "coding": "up_down_chirp", "beams": ["n1", "n2", "n3"]}}}, "exactly 2")
    _bad({"transmit": {"schedule": {"mode": "coded", "coding": "up_down_chirp", "beams": ["n1", "n2"],
                                    "window_alpha": 0.3}}}, "subband's")
    _bad(gs.config.deep_merge(sched(), {"transmit": {"waveform": {"type": "sampled", "source": "lfm"}}}), "analytic lfm")
    _bad({"transmit": {"schedule": [["n1", "n2"]]}}, "one beam per ping.*coded")      # a list entry stays one beam


def test_coded_waveforms_cut_the_band_and_the_record_carries_the_table():
    """subband: four disjoint sub-bands of 110-130 kHz, 4.5 kHz each after the 10 % guard, in sweep order, full duration;
    up_down_chirp: the band up and down. The record's own waveform stays the sonar's (the carrier), its beam block is the
    unsteered `coded` carrier's, and the table is in extra_json gpusonar.transmit_coded (no schema change)."""
    plan = _coded("subband").beam_plan
    w = tb.coded_waveforms(plan, 110e3, 130e3, 10e-3, 0.1)
    assert [(x["f_start"], x["f_stop"]) for x in w] == [(110250.0, 114750.0), (115250.0, 119750.0),
                                                        (120250.0, 124750.0), (125250.0, 129750.0)]
    assert all(x["duration"] == 10e-3 and x["window_alpha"] == 0.25 for x in w)
    w2 = tb.coded_waveforms(_coded("up_down_chirp", PAIR, ["u", "d"]).beam_plan, 110e3, 130e3, 10e-3, 0.1)
    assert [(x["f_start"], x["f_stop"], x["window_alpha"]) for x in w2] == [(110e3, 130e3, 0.1), (130e3, 110e3, 0.1)]
    son = _coded("subband", extra={"receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [45.0, 55.0]}}})
    rec = simulate_ping(son, make_pose((0.0, 0.0, 20.0)), Scene().add_points(np.array([[50.0, 0.0, 20.0]])),
                        environment={"sound_speed": 1500.0}, adc=False, absorption_model="none")
    table = tb.coded_of(rec)
    assert [e["id"] for e in table] == NARROW4 and [e["slot"] for e in table] == [0, 1, 2, 3]
    assert [e["steer_deg"] for e in table] == [-7.5, -2.5, 2.5, 7.5]
    assert rec.transmit.waveform.f_start == 110e3 and rec.transmit.waveform.f_stop == 130e3
    assert tb.beam_of(rec)["id"] == "coded" and tb.transmit_line_of(rec) is None
    lam = [1500.0 / (0.5 * (e["waveform"]["f_start"] + e["waveform"]["f_stop"])) for e in table]
    for e, l_ in zip(table, lam):
        assert e["beamwidth_el"] == pytest.approx(0.886 * l_ / (24 * 5.288e-3), rel=1e-12)
        assert np.degrees(np.arcsin(-e["boresight"][2])) == pytest.approx(e["steer_deg"], abs=1e-9)


def test_subaperture_level_mode_physical_takes_the_shading_gain():
    """`physical` (opt-in): 20 log10(n g / (n_d g_d)); a Hann-shaded whole line against the uniform 6-element default:
    +12.04 - 6.02 dB; a quarter line unshaded -12.04 dB re the whole line as before. `configured` (the default) keeps
    20 log10(n / n_d) whatever the shading; a Hann beam's width without a stated one is 1.44 lambda / L."""
    beams = [{"id": "q", "elements": {"first": 9, "count": 6}}, {"id": "h", "shading": "hann"}, {"id": "f"}]
    for mode, want_h in (("configured", 20 * np.log10(4.0)), ("physical", 20 * np.log10(4.0 * 0.5))):
        plan = SonarModel.load("fls_120k_cross", {"transmit": {"beams": beams, "default_beam": "q",
                                                               "subaperture_level_mode": mode}}).beam_plan
        assert tb.level_db(plan, plan["beams"]["h"]) == pytest.approx(want_h, abs=1e-12)
        assert tb.level_db(plan, plan["beams"]["f"]) == pytest.approx(20 * np.log10(4.0), abs=1e-12)
    assert tb.coherent_gain("hann", 24) == pytest.approx(0.5, abs=1e-15)
    assert 20 * np.log10(tb.coherent_gain("hann", 24)) == pytest.approx(-6.02, abs=0.005)
    plan = SonarModel.load("fls_120k_cross", {"transmit": {"beams": beams, "default_beam": "q",
                                                           "schedule": [["h"]]}}).beam_plan
    lam = 1500.0 / 120e3
    assert tb.beam_width_rad(plan["beams"]["h"], plan["line"], lam, 0.0) == pytest.approx(1.44 * lam / (24 * 5.288e-3))
    # the shipped crosses are `configured` and unshaded: their levels are the rule of before
    for name in LINE_SONARS:
        plan = SonarModel.load(name + "_cross").beam_plan
        assert "level_mode" not in plan and all("shading" not in b for b in plan["beams"].values())
    _bad({"transmit": {"subaperture_level_mode": "loud"}}, "subaperture_level_mode")
    _bad({"transmit": {"beams": [{"id": "a", "shading": "kaiser"}], "default_beam": "a"}}, "shading 'kaiser'")


AUV = {"z0": 10.0, "surge": 2.0, "yaw_deg_s": 5.0, "interval": 0.5}
# three targets 50 m from the transmitter at ping 0, at 2, 10 and 18 m depth (the playbook's acceptance), apart in bearing
TARGETS = [(-12.0, 2.0), (0.0, 10.0), (12.0, 18.0)]


def _auv_pose(k):
    t = k * AUV["interval"]
    yaw = np.radians(AUV["yaw_deg_s"]) * t
    # heading turns at 5 deg/s; the track integrates the surge along it
    if AUV["yaw_deg_s"]:
        w = np.radians(AUV["yaw_deg_s"])
        x, y = AUV["surge"] * np.sin(w * t) / w, AUV["surge"] * (1.0 - np.cos(w * t)) / w
    else:
        x, y = AUV["surge"] * t, 0.0
    vel = (AUV["surge"] * np.cos(yaw), AUV["surge"] * np.sin(yaw), 0.0)
    return make_pose((x, y, AUV["z0"]), (0.0, 0.0, yaw), vel, (0.0, 0.0, np.radians(AUV["yaw_deg_s"]))), t


def _auv_scene():
    z_tx = AUV["z0"] + 0.1
    pts = []
    for az, depth in TARGETS:
        dz = depth - z_tx
        h = np.sqrt(50.0 ** 2 - dz ** 2)
        pts.append([h * np.cos(np.radians(az)), h * np.sin(np.radians(az)), depth])
    return Scene().add_points(np.array(pts), target_strength_db=10.0), np.array(pts)


def _auv_sonar(schedule, beams=None):
    over = {"transmit": {"schedule": schedule},
            "receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [44.0, 56.0]}}}
    if beams is not None:
        over["transmit"]["beams"] = beams
        over["transmit"]["default_beam"] = beams[0]["id"]
    return SonarModel.load("fls_120k_cross", over)


def _auv_pings(sonar, n, engine=None):
    scene, _ = _auv_scene()
    out = []
    for k in range(n):
        pose, t = _auv_pose(k)
        out.append(simulate_ping(sonar, pose, scene, sequence=k, scenario_time=t, engine=engine,
                                 environment={"sound_speed": 1500.0}, adc=False, absorption_model="none"))
    return out


def _target_elevations(images, est, rec):
    """The estimate at each target's pixel (the strongest of the combined image near its true range and bearing in the
    record's own fan), and the truth: (estimated deg down, true deg down) per target."""
    _, pts = _auv_scene()
    both = combine_steers(images)
    fan = np.asarray(images[0].points, dtype=float)
    tx = np.asarray(rec.tx_position(0.0))
    rot = np.asarray(core.rotation_ned(*rec.geometry.tx_pose.rpy))
    across = rot @ np.array([0.0, 1.0, 0.0])                    # the receive line's axis (body y) in the world
    f_r = np.linalg.norm(fan - tx, axis=-1)
    f_c = ((fan - tx) / f_r[..., None]) @ across                # a pixel's cone coordinate about the receive line
    out = []
    for p in pts:
        r = float(np.linalg.norm(p - tx))
        # the pixel of the same slant range and cone angle (the fan fixes those, not the elevation)
        d = np.hypot((f_r - r) / 0.02, (f_c - ((p - tx) / r) @ across) / np.radians(0.25))
        i, j = np.unravel_index(np.argmin(d), d.shape)
        sl_i, sl_j = slice(max(i - 8, 0), i + 9), slice(max(j - 8, 0), j + 9)
        k, m = np.unravel_index(np.argmax(both[sl_i, sl_j]), both[sl_i, sl_j].shape)
        out.append((float(np.degrees(est.elevation_rad[k + sl_i.start, m + sl_j.start])),
                    float(np.degrees(np.arcsin((p[2] - tx[2]) / r)))))
    return out


def combine_steers(images):
    from gpusonar.recon import mills_cross
    return mills_cross.combine_steers(images)


RANGES = np.arange(45.0, 52.5, 0.02)
BEARINGS = np.radians(np.arange(-22.0, 22.0, 0.25))


@pytest.mark.parametrize("coding", ["subband", "up_down_chirp"])
def test_coded_single_ping_recovers_elevation_on_a_moving_turning_auv(coding):
    """The playbook's acceptance (SIM-2): an AUV at 2 m/s surge turning at 5 deg/s images three points at 2, 10 and 18 m
    depth 50 m away (-9.3, -0.1, +9.1 deg). One coded ping, on pings 0 and 3 of the run:
    - subband (M = 4, n1..n4): every target within 0.4 deg (0.35 m of depth at 50 m). Met: worst 0.35 deg (printed).
    - up_down_chirp (M = 2, two 20 deg beams at +-6 deg): the centre target within 0.4 deg; the two outer ones, 7.6 dB
      down in one beam, NOT within 0.4 deg: the other beam's chirp leaks through the matched filter about -24 dB re its
      own peak (-10 log10(B T) = -23 dB for B T = 200), 16 dB re the weak beam's level, and moves the level ratio by up to
      1.4 dB: measured 1.1 to 1.4 deg, held below 2 deg (ours). Up and down sweeps also shift apart in range under the
      platform's Doppler (LFM range-Doppler coupling, +-0.12 m at 2 m/s here): a per-beam maximum over +-0.3 m
      (`cell=(15, 1)`) is needed, or the pixel holds one beam's peak and the other's skirt (errors of 5 to 15 deg).
    The four-ping cycle n1..n4 imaged on each ping's own fan (no ownship compensation) puts each target in other pixels
    ping to ping (5 deg/s x 0.5 s = 2.5 deg of bearing a ping) and misses by far more. Measured (ours): printed."""
    from gpusonar.recon import fls, mills_cross
    if coding == "subband":
        son, cell = _auv_sonar({"mode": "coded", "coding": "subband", "beams": NARROW4}), 0
    else:
        son, cell = _auv_sonar({"mode": "coded", "coding": "up_down_chirp", "beams": ["u", "d"]}, PAIR), (15, 1)
    recs = _auv_pings(son, 4)
    errs = []
    for k in (0, 3):
        rec = recs[k]
        imgs = mills_cross.coded_images(rec, RANGES, BEARINGS)
        est = mills_cross.narrow_elevation(imgs, mills_cross.coded_records(rec), cell=cell)
        got = _target_elevations(imgs, est, rec)
        print(f"{coding}, ping {k}: (estimate, truth) deg down "
              + ", ".join(f"({a:+.3f}, {b:+.3f})" for a, b in got))
        errs.append([abs(a - b) for a, b in got])
    errs = np.asarray(errs)
    if coding == "subband":
        assert errs.max() < 0.4
    else:
        assert errs[:, 1].max() < 0.4 and errs.max() < 2.0
    # the cycle on each ping's own fan (uncompensated), on the same run's poses
    cyc = _auv_pings(_auv_sonar([[b] for b in NARROW4]), 4)
    imgs = [fls.fan_image([r], RANGES, BEARINGS, replica_window="hann") for r in cyc]
    est = mills_cross.narrow_elevation(imgs, cyc)
    got = _target_elevations(imgs, est, cyc[0])
    err = max(abs(a - b) if np.isfinite(a) else np.inf for a, b in got)
    print("4-ping cycle without ownship compensation: (estimate, truth) "
          + ", ".join(f"({a:+.3f}, {b:+.3f})" for a, b in got) + f"; worst {err:.2f} deg")
    assert err > 1.0


def test_coded_ping_is_the_same_on_both_engines_and_leaves_no_trace_in_the_record():
    """NumPy (eigenrays, pairing) against C++ on the coded ping, to rounding; the coded ping's samples are the sum of
    each beam's synthesis (zero scene: nothing); the record's transmit, geometry and beam block after synthesis are the
    carrier's, as make_record left them."""
    son = _auv_sonar({"mode": "coded", "coding": "subband", "beams": NARROW4})
    a, b = _auv_pings(son, 1, "cpp")[0], _auv_pings(son, 1, "numpy")[0]
    x, y = np.asarray(a.samples.array), np.asarray(b.samples.array)
    err = float(np.max(np.abs(x - y)) / np.max(np.abs(x)))
    print(f"coded subband ping: NumPy against C++ engine, max |diff| / max {err:.2e}")
    assert err < 1e-6
    tmpl = son.make_record(_auv_pose(0)[0], environment={"sound_speed": 1500.0})
    assert _dump(a.transmit) == _dump(tmpl.transmit) and _dump(a.geometry.tx) == _dump(tmpl.geometry.tx)
    assert tb.beam_of(a) == tb.beam_of(tmpl)


@pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
def test_coded_ping_on_cuda_matches_the_host():
    from test_sampled_engine import assert_same
    son = _auv_sonar({"mode": "coded", "coding": "up_down_chirp", "beams": ["u", "d"]}, PAIR)
    scene, _ = _auv_scene()
    pose, _ = _auv_pose(0)
    recs = [simulate_ping(son, pose, scene, backend=bk, environment={"sound_speed": 1500.0}, adc=False)
            for bk in (core.Backend.Host, core.Backend.Cuda)]
    assert_same(recs[1].samples.array, recs[0].samples.array, "coded up_down_chirp, CUDA against host")


def test_coded_mode_refuses_what_it_does_not_build():
    son = _auv_sonar({"mode": "coded", "coding": "subband", "beams": NARROW4})
    scene, _ = _auv_scene()
    with pytest.raises(ValueError, match="beam_floor_db is not built"):
        simulate_ping(son, _auv_pose(0)[0], scene, environment={"sound_speed": 1500.0}, beam_floor_db=-30.0)
