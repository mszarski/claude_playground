"""D-256 (the owner, 2026-11-28): the 12 km long-range baseline transmits a hyperbolic sweep (HFM) of 2 s at the shipped
197 dB rms across 4-6 kHz, plain matched filter, every Doppler option off. Held here: the build spec's `hfm` waveform
type and what it derives (blind range c T / 2, ping interval, energy a ping, the detector's threshold); the shipped
baseline itself, so it cannot drift back; the builds and scenes that deliberately keep a linear sweep, each by
explicit statement; the alternate build's sea-state-5 placeholder status. Ours."""

import copy
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import buildspec as bs
from gpusonar.config import load_scenario_config, load_sonar_config, load_yaml
from gpusonar.sonar import SonarModel

core = gs.core
ROOT = pathlib.Path(__file__).resolve().parents[2]
C = 1500.0                                   # the builds' nominal sound speed (buildspec, acoustics.NOMINAL_SOUND_SPEED)
HFM_2S = {"type": "hfm", "f_start": 4000.0, "f_stop": 6000.0, "duration": 2.0, "window_alpha": 0.1,
          "source_level_db_rms": 197.0}
FACES = ("popoto_face_1x32", "popoto_face_2x32", "popoto_face_3x32")      # the stages of the 12 km face: the baseline
LINEAR_BUILDS = {"popoto_static_2x32": 0.1, "popoto_static_3x32": 0.1, "popoto_testauv_1x32": 0.1}
# Scenes on a long-range sonar that keep the former 1 s linear sweep by explicit statement, and why (their files say so too).
LINEAR_SCENES = {
    "popoto_12km_large_submerged": "the sweep bank's scene (D4, D-243, HFM.8): the bank takes a linear sweep only",
    "popoto_elevation_free": "row and elevation geometry at about 1 km: inside the 2 s pulse's 1.5 km blind range",
    "popoto_elevation_shallow": "row and elevation geometry at 1 km: inside the 2 s pulse's 1.5 km blind range",
    "popoto_elevation_rehearsal": "the elevation rehearsal at about 1 km: inside the 2 s pulse's 1.5 km blind range",
}


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _with_waveform(name, waveform):
    spec = copy.deepcopy(bs.load(name))
    spec["projector"]["waveform"] = dict(waveform)
    spec["operation"]["range_m"] = [None, spec["operation"]["range_m"][1]]
    return spec


# --- the build spec's `hfm` type ------------------------------------------------------------------------------------

def test_spec_hfm_type_writes_the_analytic_hyperbolic_sweep():
    spec = _with_waveform("popoto_face_3x32", {"type": "hfm", "duration_s": 2.0, "window_alpha": 0.1})
    assert not [i for i in bs.validate(spec) if i.level == "error"]
    w = bs.sonar_config(spec)["transmit"]["waveform"]
    assert {k: w[k] for k in HFM_2S} == HFM_2S and "source" not in w
    model = SonarModel.from_config(bs.sonar_config(spec))
    rec = model.make_record(core.Pose(), environment={"sound_speed": C})
    assert rec.transmit.waveform.type == core.WaveformType.Hfm and rec.transmit.waveform.duration == pytest.approx(2.0)
    assert len(rec.transmit.waveform.replica) == 0                                        # closed-form analytic HFM (schema 1.1.0)
    assert bs.window_range(spec)[0] == pytest.approx(0.5 * C * 2.0) == 1500.0             # the window opens at the blind range
    bad = _with_waveform("popoto_face_3x32", {"type": "chirp", "duration_s": 2.0})
    assert any(i.level == "error" and i.where == "projector.waveform" and "hfm" in i.message for i in bs.validate(bad))
    with pytest.raises(ValueError, match="lfm, hfm, cw"):
        bs.waveform_type_keys("chirp")


def test_what_the_pulse_derives_follows_the_two_second_hyperbolic_sweep():
    """Blind range c T / 2, ping interval 2 r_max / c + T, duty, energy a ping SL + 10 log10 T, the detector's threshold;
    against the former 1 s linear sweep of the same face."""
    hfm = bs.derive(_with_waveform("popoto_face_3x32", {"type": "hfm", "duration_s": 2.0, "window_alpha": 0.1}))
    lfm = bs.derive(_with_waveform("popoto_face_3x32", {"type": "lfm", "duration_s": 1.0, "window_alpha": 0.1}))
    assert hfm["pulse_s"] == 2.0 and hfm["blind_range_m"] == pytest.approx(1500.0) and lfm["blind_range_m"] == pytest.approx(750.0)
    assert hfm["window_m"] == [1500.0, 12700.0] and lfm["window_m"] == [750.0, 12700.0]
    assert hfm["ping_interval_s"] == pytest.approx(2.0 * 12700.0 / C + 2.0)                # 18.93 s
    assert hfm["pulse_s"] / hfm["ping_interval_s"] == pytest.approx(0.1056, abs=1e-4)       # duty 10.6 % (5.6 % at 1 s)
    eq_h, g_h = bs.budget(hfm)
    eq_l, g_l = bs.budget(lfm)
    # Energy a ping: +10 log10(2) = 3.01 dB of SNR at every range, the level unchanged (197 dB rms).
    assert float(eq_h.snr(12000.0) - eq_l.snr(12000.0)) == pytest.approx(10.0 * np.log10(2.0), abs=1e-9)
    # The detector: the shorter window (1.5 to 12.7 km) needs a little less; the shape of the sweep does not enter.
    assert -0.1 < g_h["threshold_db"] - g_l["threshold_db"] <= 0.0
    same = bs.derive(_with_waveform("popoto_face_3x32", {"type": "lfm", "duration_s": 2.0, "window_alpha": 0.1}))
    assert bs.detection(hfm)["threshold_db"] == pytest.approx(bs.detection(same)["threshold_db"], abs=1e-3)    # 1.3e-4 dB apart (the template's records)


def test_a_linear_sweep_over_the_hyperbolic_base_is_stated_whole():
    """The 0.1 s builds and the alternate extend popoto_long_range, whose waveform is analytic HFM: their generated files
    state `type: lfm`, so they resolve to an analytic linear sweep and nothing of the HFM."""
    for name, pulse in LINEAR_BUILDS.items():
        spec = bs.load(name)
        assert spec["projector"]["waveform"]["type"] == "lfm" and spec["projector"]["waveform"]["duration_s"] == pulse, name
        sonar = bs.names(spec)["sonar"]
        text = (ROOT / "configs" / "sonars" / f"{sonar}.yaml").read_text()
        assert "type: lfm" in text, sonar
        w = load_sonar_config(sonar)["transmit"]["waveform"]
        assert w["type"] == "lfm" and w.get("source") is None and w["duration"] == pulse, sonar
        rec = SonarModel.load(sonar).make_record(core.Pose())
        assert rec.transmit.waveform.type == core.WaveformType.Lfm, sonar


# --- the shipped baseline -------------------------------------------------------------------------------------------

def test_the_shipped_long_range_sonar_is_a_two_second_hyperbolic_sweep_at_197_db():
    """D-256 + sonar-o6tv: analytic 2 s HFM at 197 dB rms, plain matched filter, range_doppler full by default."""
    from gpusonar import live
    w = load_sonar_config("popoto_long_range")["transmit"]["waveform"]
    assert {k: w[k] for k in HFM_2S} == HFM_2S and "source" not in w
    for name in FACES:
        spec = bs.load(name)
        assert spec["projector"]["waveform"] == {"type": "hfm", "duration_s": 2.0, "window_alpha": 0.1}, name
        assert spec["projector"]["source_level_db_rms"] == 197.0 and spec["projector"]["band_hz"] == [4000.0, 6000.0], name
        sonar = bs.names(spec)["sonar"]
        for variant in (sonar, sonar + "_clocks"):
            got = load_sonar_config(variant)["transmit"]["waveform"]
            assert {k: got[k] for k in HFM_2S} == HFM_2S and "source" not in got, variant
            assert load_sonar_config(variant)["receive"]["window"]["range"][0] == 1500.0, variant
        rec = SonarModel.load(sonar).make_record(core.Pose())
        assert rec.transmit.waveform.type == core.WaveformType.Hfm and rec.transmit.waveform.duration == pytest.approx(2.0)
    chain = load_yaml(ROOT / "configs" / "deploy" / "popoto_vehicle_elevation.yaml")["chain"]
    assert "doppler" not in chain and live.chain_range_doppler(chain) == "full"


def test_scenes_that_keep_the_linear_sweep_state_it_and_say_why():
    for name, why in LINEAR_SCENES.items():
        text = (ROOT / "configs" / "scenarios" / f"{name}.yaml").read_text()
        cfg = load_scenario_config(name)
        stated = (cfg.get("sonar_overrides") or {}).get("transmit", {}).get("waveform", {})
        assert stated.get("type") == "lfm" and stated.get("duration") == 1.0 and "source" in stated and stated["source"] is None, name
        assert "D-256" in text, name                                                     # the file says why
        w = load_sonar_config(cfg["sonar"], cfg["sonar_overrides"])["transmit"]["waveform"]
        assert w["type"] == "lfm" and w["duration"] == 1.0 and w["source_level_db_rms"] == 197.0, name


def test_no_long_range_scene_puts_a_target_inside_its_pulse():
    """A target inside c T / 2 of the platform is in the blind range of the pulse the scene transmits: listed (with the
    pulse it would need) rather than lost. Every scene on a 4-6 kHz long-range sonar is checked."""
    from gpusonar.config import list_configs
    inside = []
    for name in list_configs("scenarios"):
        cfg = load_scenario_config(name)
        if not isinstance(cfg.get("sonar"), str) or not cfg["sonar"].startswith(("popoto_long_range", "popoto_face_1row")):
            continue
        sonar_cfg = load_sonar_config(cfg["sonar"], cfg.get("sonar_overrides"))
        w = sonar_cfg["transmit"]["waveform"]
        blind = 0.5 * C * float(w["duration"])
        if sonar_cfg.get("short_range"):
            # The short-range mode (docs/design/short_range_mode.md): its short pings see inside the long pulse's blind
            # range, so a target is lost only inside the short pulse's (tests/python/test_short_range_mode.py shows both).
            short = (sonar_cfg["short_range"].get("waveform") or {}).get("duration", w["duration"])
            blind = 0.5 * C * min(float(w["duration"]), float(short))
        p = np.asarray(cfg.get("platform", {}).get("position", [0.0, 0.0, 0.0]), dtype=float)
        for item in cfg.get("scene") or []:
            for q in item.get("positions") or ([item["position"]] if item.get("position") else []):
                if np.linalg.norm(np.asarray(q, dtype=float)[:2] - p[:2]) < blind:
                    inside.append((name, item.get("label")))
    assert inside == []


def test_the_alternate_transmits_four_second_hfm_at_203_db_with_unconfirmed_source_array():
    """Q68 (D-260): the sea-state-5 alternate upgrades from the former 4 s 200 dB LFM placeholder to 4.0 s analytic HFM at
    203.0 dB rms. Its source: until 2026-12-03 an `unconfirmed` `2 x Massa TR-1075D` pair (`projector.model` null); since then the
    owner's vertical stack of two Neptune T170 rings (`projector.model` names it; 203 dB at 19.1 % duty `unconfirmed`)."""
    spec = bs.load("popoto_face_3x32_ss5")
    assert spec["projector"]["waveform"] == {"type": "hfm", "duration_s": 4.0, "window_alpha": 0.1}
    assert spec["projector"]["source_level_db_rms"] == 203.0 and spec["projector"]["model"] == "2 x Neptune T170 (vertical stack)"
    text = (ROOT / "configs" / "builds" / "popoto_face_3x32_ss5.yaml").read_text()
    assert "2 x Neptune T170 (vertical stack)" in text and "unconfirmed" in text and "2 x Massa TR-1075D" in text
    assert "2 x Neptune T170 (vertical stack)" in (ROOT / "docs" / "DESIGN.md").read_text()


# --- the deep-site acceptance reads the baseline from its own config -------------------------------------------------

def test_deep12_baseline_case_is_the_shipped_sonar_and_the_former_baseline_a_named_comparison():
    d12 = tool("deep12_eval")
    k = d12.parse_case("ss3_baseline")
    assert k["wave"] == "hfm" and k["pulse_s"] == 2.0 and k["source_level_db"] == 197.0 and k["sets"] == [] and k["sea_state"] == 3
    assert d12.ACCEPTANCE["baseline"][0] == "ss3_baseline"
    assert d12.ACCEPTANCE["former_baseline"][0] == "ss3_lfm1"
    # A linear case now states its sweep whole (type and length), since the shipped sonar is no longer linear.
    assert d12.parse_case("ss3_lfm1")["sets"] == ["sonar_overrides.transmit.waveform.type=lfm", "sonar_overrides.transmit.waveform.source=null",
                                                  "sonar_overrides.transmit.waveform.duration=1.0"]


# --- the live chain on analytic HFM (default range_doppler full + off opt-out) and sampled Arbitrary -----------------

def _small_hfm_record():
    """An empty record of the shipped long-range sonar (the 2 s analytic hyperbolic sweep), at baseband over a short window."""
    sonar = SonarModel.load("popoto_long_range", {"receive": {"kind": "baseband", "sample_rate": 8.0e+3, "window": {"range": [11300.0, 11600.0]}}})
    rec = sonar.make_record(core.Pose())
    assert rec.transmit.waveform.type == core.WaveformType.Hfm
    return rec


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_both_engines_correct_analytic_hfm_range_doppler_by_default_and_honour_off_opt_out(engine):
    """sonar-o6tv: on WaveformType.Hfm, sweep_range_doppler_factor is f_stop T / B = 6.0 s; default LiveChain resolves
    range_doppler to 'full' (matching explicit 'full'), removes ownship + target closing bias on a 4-ping mover in both
    engines, and honours explicit range_doppler='off' to keep the raw lag."""
    from gpusonar import detect
    from gpusonar.live import LiveChain
    from gpusonar.sim import Scene, make_pose, simulate_ping
    sonar = SonarModel.load("popoto_long_range", {"receive": {"kind": "baseband", "sample_rate": 8.0e+3, "window": {"range": [1800.0, 2300.0]}}})
    b = np.radians(20.0)
    u_los = np.array([np.sin(b), np.cos(b), 0.0])
    v_own = np.array([1.5, 0.0, 0.0])
    v_tgt = -4.0 * u_los
    pings = []
    for i in range(4):
        t = i * 4.0
        pos_own = v_own * t
        pos_tgt = 2050.0 * u_los + v_tgt * t
        pings.append(simulate_ping(sonar, make_pose(position=tuple(pos_own), velocity=tuple(v_own)),
                                   Scene().add_points([list(pos_tgt)], velocity=list(v_tgt), target_strength_db=15.0),
                                   environment={"sound_speed": C}, sequence=i, time_ns=int(t * 1e9),
                                   noise_rms=1e-5, rng=np.random.default_rng(10 + i), adc=False, absorption_model="none"))
    assert pings[0].transmit.waveform.type == core.WaveformType.Hfm
    assert detect.sweep_range_doppler_factor(pings[0].transmit.waveform) == pytest.approx(6.0)
    runs = {}
    for mode in (None, "off", "ownship", "full"):
        cfg = {"engine": engine, "backend": "host", "tracker": {"confirm_hits": 3}}
        if mode is not None:
            cfg["range_doppler"] = mode
        with LiveChain(cfg) as ch:
            runs[mode] = ch.run([p.copy() for p in pings])
    strip = lambda r: {k: v for k, v in r.items() if k != "processing_seconds"}  # noqa: E731
    assert [strip(r) for r in runs[None]] == [strip(r) for r in runs["full"]]
    d_off, d_own = runs["off"][-1]["detections"][0], runs["ownship"][-1]["detections"][0]
    own_closing = 1.5 * float(np.sin(np.radians(d_off["bearing_deg"])))
    assert d_own["range_m"] - d_off["range_m"] == pytest.approx(6.0 * own_closing, abs=1e-6)
    t_last = 3 * 4.0
    true_end = float(np.linalg.norm((2050.0 * u_los + v_tgt * t_last)[:2] - (v_own * t_last)[:2]))
    tr_off, tr_full = runs["off"][-1]["tracks"][0], runs["full"][-1]["tracks"][0]
    assert abs(tr_off["range_m"] - true_end) > 20.0       # ~27 m raw HFM range-Doppler lag at ~4.5 m/s net closing
    assert abs(tr_full["range_m"] - true_end) < 2.5       # removed by default range_doppler="full"


@pytest.mark.parametrize("engine", ["python", "cpp"])
@pytest.mark.parametrize("mode", ["ownship", "full"])
def test_both_engines_refuse_explicit_range_doppler_on_a_sampled_pulse_and_auto_off_when_unset(engine, mode):
    """D-256 + sonar-o6tv: on a sampled pulse (WaveformType.Arbitrary), explicit range_doppler ownship/full is refused in
    both engines; unset range_doppler resolves to off so an Arbitrary record processes cleanly."""
    from gpusonar.live import LiveChain
    sampled_sonar = SonarModel.load("popoto_long_range",
                                    {"transmit": {"waveform": {"type": "sampled", "source": "hfm", "duration": 2.0}},
                                     "receive": {"kind": "baseband", "sample_rate": 8.0e+3, "window": {"range": [11300.0, 11600.0]}}})
    rec = sampled_sonar.make_record(core.Pose())
    assert rec.transmit.waveform.type == core.WaveformType.Arbitrary
    with LiveChain({"engine": engine, "range_doppler": mode}) as chain:
        with pytest.raises(ValueError, match=f"range_doppler {mode}: the record's pulse is a sampled waveform"):
            chain.process(rec.copy())
    with LiveChain({"engine": engine}) as chain:
        chain.process(rec.copy())
    with LiveChain({"engine": engine, "range_doppler": "off"}) as chain:
        chain.process(rec.copy())


@pytest.mark.skipif(__import__("gpusonar.sim", fromlist=["find_bellhop"]).find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")
def test_both_engines_compress_the_shipped_hyperbolic_record_alike():
    """popoto_12km with the shipped sonar (2 s analytic hyperbolic sweep), its eigenrays thinned to 16 arrivals and 2 pings:
    the two engines give the same detections and tracks, and the ship is detected on every ping."""
    import warnings
    from gpusonar.live import LiveChain
    from gpusonar.sim import run_scenario
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_scenario("popoto_12km", {"pings": {"count": 2}, "propagation": {"max_arrivals": 16}})
    assert res.records[0].transmit.waveform.type == core.WaveformType.Hfm and res.records[0].transmit.waveform.duration == pytest.approx(2.0)
    out = {}
    for engine in ("python", "cpp"):
        with LiveChain({"engine": engine}) as chain:
            out[engine] = chain.run([r.copy() for r in res.records])
    for a, b in zip(out["python"], out["cpp"]):
        assert len(a["detections"]) == len(b["detections"]) >= 1
        for x, y in zip(a["detections"], b["detections"]):
            assert x["range_m"] == pytest.approx(y["range_m"], abs=0.05) and x["bearing_deg"] == pytest.approx(y["bearing_deg"], abs=0.05)
            assert x["snr_db"] == pytest.approx(y["snr_db"], abs=0.01)
        assert [(t["id"], t["kind"]) for t in a["tracks"]] == [(t["id"], t["kind"]) for t in b["tracks"]]
        assert any(11950.0 < d["range_m"] < 12100.0 for d in b["detections"])
