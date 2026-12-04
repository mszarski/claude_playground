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
    assert len(plan["schedule"]) == 1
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
    line = {"line": {"pitch": 0.010, "count": 12}}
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
    for k in ("schedule", "beams", "line"):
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
            for k in ("schedule", "beams", "line"):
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
    over = {"transmit": {"beams": beams, "schedule": schedule},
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


# --- Metal (text only: no Metal compiler here; the shader is unrun on Apple hardware) ------------------------------

def test_metal_synthesis_carries_the_line_fields_in_both_struct_copies():
    from test_metal_backend import _strip_comments, _struct_fields
    metal = _strip_comments((REPO / "libs/sim/src/synth_metal.metal").read_text())
    mm = _strip_comments((REPO / "libs/sim/src/synth_metal.mm").read_text())
    f_metal, f_mm = _struct_fields(metal, "MetalSynthParams"), _struct_fields(mm, "MetalSynthParams")
    assert f_metal == f_mm
    assert [f[0] for f in f_metal[-4:]] == ["tx_line_x", "tx_line_y", "tx_line_z", "tx_line_offset"]
    assert {f[1] for f in f_metal[-4:]} == {"f32"}
    assert metal.count("synth_tx_directivity(params,") == 2
    assert "mp.tx_line_offset" in mm
