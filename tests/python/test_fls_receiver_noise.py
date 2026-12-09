"""Every FLS scene has receiver noise (sonar-lhd7, the owner's approval of 2026-12-08).

Before this package 26 of the 40 FLS scenes (`docs/SYSTEM_SUMMARY.md` 11.1, family FLS) had no noise at all, so their
shadows imaged perfectly black (`docs/tasks/VISUAL_REVIEW.md` section 0 item 6). The levels, by scene:
- a calibrated sonar (source level and receive sensitivity in its file) at sea: `ambient_noise: {model: wenz}`, the
  four-term Wenz fit (`sim/noise.py`, via secondary) with the environment's wind and shipping, as the nine FLS scenes
  that had noise at sea (the transit, cluttered-seabed, rough-surface and quay scenes);
- an uncalibrated sea sonar (`fls_300k`, `fls_750k`: no source level, echoes in units of the 0 dB target at 1 m): white
  `noise_rms` at the in-band Wenz level of the calibrated FLS link budget, NL(f_c) at 5 m/s and shipping 0.5 over the
  record's band against the FLS design source level 210 dB re 1 uPa at 1 m (`configs/sonars/fls_120k.yaml`, ours);
- a pool probe (`l12_5d`, `p4_2v`, 12-bit ADC, uncalibrated): the white level its pool scene already had
  (`pool_fls_l12_5d` 3.0e-4, `pool_fls_p4_2v` 1.0e-3: a little over half an ADC step and about two, ours).
Two scenes kept the white 1.0e-5 V they had before (`fls_120k_cross_narrow_avoidance`, `fls_330k_3d_avoidance`).
One scene is left without noise, reported to the owner: `point_grid_p4_2v`. Its grid has the probe's bare gain (0 dB
target at 1 m = 1.0, the strongest echo about 30 ADC steps), so the pool's two-step noise put the image peak only
11.5 dB over its median (measured here, one ping): the far targets were lost. Its pool scene uses a 10000x front-end gain.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("system_summary", ROOT / "tools" / "system_summary.py")
S = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("system_summary", S)
_spec.loader.exec_module(S)

FLS_DESIGN_SOURCE_LEVEL_DB = 210.0          # configs/sonars/fls_120k.yaml (ours), the calibrated FLS sonars' value
POOL_LEVELS = {"l12_5d": 3.0e-4, "p4_2v": 1.0e-3}   # pool_fls_l12_5d, pool_fls_p4_2v
KEPT_WHITE = {"fls_120k_cross_narrow_avoidance": 1.0e-5, "fls_330k_3d_avoidance": 1.0e-5}
LEFT_SILENT = {"point_grid_p4_2v"}          # targets lost with the pool's noise at the grid's bare gain (see above)
# Every sea FLS scene takes its sonar's self-noise since the flat 36 dB level (owner's decision 2026-12-09); the six
# left out under the earlier F/eta figure are retried with it (sonar-lhd7).
# Still left without it at 36 dB (2026-12-09; causes in docs/tasks/VISUAL_REVIEW.md item 6): fls_120k_cluttered_seabed
# (+ _line: the anchored boat's track speed 1.34 m/s against a 1.2 limit), fls_170k_traffic (the closing boat at 400 m
# not classified on one of three seeds, test_fls_170k_false_movers_stay_rare_over_seeds), fls_330k_3d_avoidance (a
# 13.0 dB detection on a far sidelobe of the 76.5 dB target in the 1-row sub-aperture, test_fls3d.py).
NO_SELF_NOISE = {"fls_120k_cluttered_seabed", "fls_120k_cluttered_seabed_line", "fls_170k_traffic", "fls_170k_traffic_realenv",
                 "fls_330k_3d_avoidance"}   # the twins inherit their base's receiver by `base:` (sonar-umqd)


@pytest.fixture(scope="module")
def fls_rows():
    rows = [r for r in S.scenarios() if r["family"] == "FLS"]
    assert len(rows) == 43   # 40 at sonar-lhd7; + fls_120k_transit_realenv, fls_170k_traffic_realenv (sonar-umqd), fls_120k_thermocline_terrace (sonar-mrjd)
    return rows


def test_every_fls_scene_has_receiver_noise(fls_rows):
    silent = sorted(r["name"] for r in fls_rows if r["noise"] == "none")
    assert silent == sorted(LEFT_SILENT), f"FLS scenes without receiver noise: {silent}"


def _scene_and_sonar(name):
    from gpusonar.config import load_scenario_config
    from gpusonar.sonar import SonarModel
    cfg = load_scenario_config(name)
    return cfg, SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))


def link_budget_white_rms(sonar) -> float:
    """In-band Wenz noise of the calibrated FLS link budget in an uncalibrated chain's sample units (ours): the
    calibrated chain's noise over its 0 dB, 1 m peak echo sqrt(2) 10^((SL + sens) / 20), with SL the FLS design level,
    times this chain's peak echo; per real component of a baseband record (band = sample rate), per sample of a real one
    (band = half the sample rate). Equals the simulator's `ambient_noise: {model: wenz, coherence: independent,
    spectrum: flat}` on a calibrated sonar (checked on `fls_120k_cross`, sonar-lhd7)."""
    from gpusonar.sim.noise import wenz_spectrum_db
    nl = float(wenz_spectrum_db(np.array([sonar.center_frequency]), 5.0, 0.5)[0])
    band = sonar.sample_rate if sonar.config["receive"].get("kind") == "baseband" else 0.5 * sonar.sample_rate
    return sonar.amplitude_at_1m() * math.sqrt(10.0 ** (nl / 10.0) * band) / (math.sqrt(2.0) * 10.0 ** (FLS_DESIGN_SOURCE_LEVEL_DB / 20.0))


def test_each_fls_scene_has_the_noise_of_its_sonar_kind(fls_rows):
    for row in fls_rows:
        name = row["name"]
        cfg, sonar = _scene_and_sonar(name)
        rx = cfg["receiver"]
        calibrated = sonar.source_level_db_rms is not None and sonar.config["receive"].get("sensitivity_db") is not None
        base_sonar = cfg["sonar"].removesuffix("_cross")
        if base_sonar not in POOL_LEVELS and name not in NO_SELF_NOISE:   # every sea FLS scene: its sonar's self-noise
            assert rx.get("self_noise") is True and sonar.config["receive"].get("self_noise"), name
        if name in NO_SELF_NOISE:
            assert not rx.get("self_noise"), name
        if name in LEFT_SILENT:
            assert not rx.get("noise_rms") and not rx.get("ambient_noise"), name
        elif name in KEPT_WHITE:
            assert rx.get("noise_rms") == KEPT_WHITE[name] and not rx.get("ambient_noise"), name
        elif base_sonar in POOL_LEVELS:
            assert rx.get("noise_rms") == POOL_LEVELS[base_sonar], name
        elif calibrated:
            assert (rx.get("ambient_noise") or {}).get("model", "wenz") == "wenz" and not rx.get("noise_rms"), name
        else:
            want = link_budget_white_rms(sonar)
            assert rx.get("noise_rms") == pytest.approx(want, rel=0.06), (name, want)     # two figures in the YAML


def test_the_link_budget_level_is_the_simulators_flat_wenz_noise_on_a_calibrated_sonar():
    """The formula above against the simulator: fls_highlight_target_aspect (fls_120k_cross, real record) with flat,
    independent Wenz noise, one ping, the noise alone (after - before, same seed). Its source level is the FLS design
    level, so the formula holds in its volts too."""
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import run_scenario
    from gpusonar.sonar import SonarModel
    cfg = load_scenario_config("fls_highlight_target_aspect", {"pings": {"count": 1}})
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quiet = run_scenario({**cfg, "receiver": {"adc": False}}).records[0].samples.array
        noisy = run_scenario({**cfg, "receiver": {"adc": False, "ambient_noise": {
            "model": "wenz", "coherence": "independent", "spectrum": "flat"}}}).records[0].samples.array
    rms = float(np.sqrt(np.mean(np.abs(noisy - quiet) ** 2)))             # volts at the ADC (sonar's gain included)
    assert rms == pytest.approx(link_budget_white_rms(sonar), rel=0.02)    # measured 4.42e-5 V


def _images(name, receiver):
    from gpusonar import recon
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import run_scenario
    cfg = load_scenario_config(name, {"pings": {"count": 1}})
    out = []
    for rx in (receiver, None):
        c = cfg if rx is None else {**cfg, "receiver": rx}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec = run_scenario(c).records[0]
            out.append(np.asarray(recon.fan_image([rec], np.linspace(3.5, 10.0, 300), np.radians(np.linspace(-15.0, 15.0, 121)),
                                                  interp="linear", window="hann").image))
    return out


def test_seafloor_objects_has_noise_at_the_link_budget_level_under_its_seabed():
    """seafloor_objects_fls (one ping, 3.5 to 10 m, +-15 deg): the image of the noise alone (with noise - silent, same
    seed) against the silent image's median (the seabed). Before sonar-lhd7 the scene was silent: no noise at all.
    With the link-budget Wenz level only it was 37.8 dB under the seabed (shadows near -40 dB); with the receiver
    self-noise at F/eta = 13 dB it was 25.1 dB under it (darkest 2 %: -32.8 dB). Re-pinned for the flat 36 dB self-noise
    (owner's decision 2026-12-09): 34.2 dB under the seabed, darkest 2 % -38.1 dB (measured here); before the re-pin
    (-30, -20) and (-38, -28)."""
    silent, noisy = _images("seafloor_objects_fls", {"noise_rms": 0.0, "adc": False})
    seabed = float(np.median(np.abs(silent) ** 2))
    noise = float(np.mean(np.abs(noisy - silent) ** 2))
    level = 10.0 * np.log10(max(noise, 1e-300) / seabed)
    p2 = 10.0 * np.log10(np.percentile(np.abs(noisy) ** 2, 2) / seabed)
    print(f"seafloor_objects_fls noise re seabed median: {level:.1f} dB, darkest 2 %: {p2:.1f} dB")
    assert -40.0 < level < -30.0
    assert -44.0 < p2 < -34.0


def test_the_thermal_term_is_mellen_1952_eq_3():
    """Mellen (1952), J. Acoust. Soc. Am. 24, 478, Eq. (3) (confirmed, docs/references/thermal_noise_mellen_1952.md):
    L_n = -115 + 20 log f dB re 1 dyne/cm^2 in a one-cycle band, f in kc; +100 dB to re 1 uPa (ours). The tree's
    thermal term equals it; and Eq. (2) with the paper's T, k, rho c and c = 1500 m/s (ours: c is not printed) gives
    Eq. (3) within 0.3 dB."""
    from gpusonar.sim.noise import wenz_spectrum_db
    f_hz = np.array([1.0e+3, 1.2e+5, 3.0e+5, 7.5e+5, 2.72e+6])
    _, parts = wenz_spectrum_db(f_hz, 5.0, 0.5, components=True)
    mellen_re_uPa = -115.0 + 20.0 * np.log10(f_hz / 1.0e+3) + 100.0
    np.testing.assert_allclose(parts["thermal"], mellen_re_uPa, atol=1e-12)
    T, k, rho_c, c = 283.0, 1.37e-16, 1.54e+5, 1.5e+5                    # cgs, as printed; c ours
    eq2 = 10.0 * np.log10(4.0 * np.pi * 1.0e+6 * k * T * rho_c / c ** 2)   # f = 1 kc, dB re 1 (dyne/cm^2)^2 / Hz
    assert abs(eq2 - (-115.0)) < 0.3


# --- receiver self-noise (sonar-lhd7, owner 2026-12-08: "dont keep shadows dark") ---------------------------------

def _noise_only(name, self_noise, receiver=None):
    """One ping of `name`: (record with `receiver.self_noise`) - (record without), same seed; and the sonar."""
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import run_scenario
    from gpusonar.sonar import SonarModel
    cfg = load_scenario_config(name, {"pings": {"count": 1}})
    rx = dict(receiver if receiver is not None else cfg["receiver"])
    rx.pop("self_noise", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quiet = run_scenario({**cfg, "receiver": rx}).records[0].samples.array
        noisy = run_scenario({**cfg, "receiver": {**rx, "self_noise": self_noise}}).records[0].samples.array
    return noisy - quiet, quiet, SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))


def test_mellen_operating_noise_factor_as_printed():
    """Mellen (1952) p. 480: noise K T_a df [1 + (T/T_a)(F/eta - 1)]; the self part K T (F/eta - 1) is the thermal
    spectrum at T times (F/eta - 1). Checked against the printed Eq. (3) and the factor, at three frequencies."""
    from gpusonar.sim import noise
    f = np.array([1.0e+4, 3.0e+5, 7.5e+5])
    got = noise.self_noise_level_db({"noise_figure_db": 3.0, "efficiency": 0.1}, f)
    want = -15.0 + 20.0 * np.log10(f / 1e3) + 10.0 * np.log10(10.0 ** 0.3 / 0.1 - 1.0)
    np.testing.assert_allclose(got, want, atol=1e-12)
    warm = noise.self_noise_level_db({"noise_figure_db": 3.0, "efficiency": 0.1, "temperature_k": 293.0}, f)
    np.testing.assert_allclose(warm - got, 10.0 * np.log10(293.0 / 283.0), atol=1e-12)
    with pytest.raises(ValueError):
        noise.self_noise_level_db({"noise_figure_db": 0.0, "efficiency": 1.0}, f)     # F / eta = 1: no self-noise term


def test_self_noise_absent_or_false_is_todays_record_and_the_two_forms_agree():
    """Default: no self-noise, records unchanged bit for bit (false = absent). The factor form and the equivalent input
    noise density at the record's centre frequency give the same record, sample for sample."""
    from gpusonar.sim import noise
    off, quiet, sonar = _noise_only("fls_highlight_target_aspect", False)
    assert not np.any(off)
    factor = {"noise_figure_db": 3.0, "efficiency": 0.1}
    level = float(noise.self_noise_level_db(factor, sonar.center_frequency))
    a, _, _ = _noise_only("fls_highlight_target_aspect", factor)
    b, _, _ = _noise_only("fls_highlight_target_aspect", {"level_db": level})
    assert np.any(a) and np.array_equal(a, b)


@pytest.mark.parametrize("name", ["fls_highlight_target_aspect", "fls_120k_sea_state_mine", "seafloor_objects_fls",
                                  "point_grid_fls_750k"])
def test_self_noise_has_its_level_on_real_and_baseband_calibrated_and_uncalibrated_chains(name):
    """The noise added equals N0 = 10^((L + S) / 10), L the self-noise level at the centre frequency, S the sensitivity
    (calibrated: dB re 1 V/uPa with gain; uncalibrated: 20 log10(A / sqrt 2) - SL_ref): baseband E|x|^2 = 2 N0 fs, real
    E x^2 = N0 fs / 2, within 4 % in power (finite record). The ADC is switched off for the comparison; a sonar with a
    gain ramp is skipped (the ramp scales the noise after it is added)."""
    from gpusonar.sim import noise
    from gpusonar.config import load_scenario_config
    cfg = load_scenario_config(name)
    rx = {k: v for k, v in cfg["receiver"].items() if k != "self_noise"}
    if rx.get("adc"):
        rx["adc"] = False
    diff, quiet, sonar = _noise_only(name, True, rx)
    fig = sonar.config["receive"]["self_noise"]
    r = sonar.config["receive"]
    sens = (float(r["sensitivity_db"]) + float(r.get("gain_db", 0.0)) if r.get("sensitivity_db") is not None
            else 20.0 * np.log10(sonar.amplitude_at_1m() / np.sqrt(2.0)) - float(fig["reference_source_level_db"]))
    fc = sonar.center_frequency
    n0 = 10.0 ** ((float(noise.self_noise_level_db({k: v for k, v in fig.items() if k != "reference_source_level_db"}, fc)) + sens) / 10.0)
    fs = sonar.sample_rate
    want = 2.0 * n0 * fs if np.iscomplexobj(quiet) else n0 * fs / 2.0
    got = float(np.mean(np.abs(diff) ** 2))
    # the receiver's gain ramp (TVG) scales noise added before it: compare where no ramp applies only when there is none
    if r.get("tvg") or r.get("gain_ramp"):
        pytest.skip("a gain ramp scales the noise after it is added")
    assert got == pytest.approx(want, rel=0.04)


def test_self_noise_leaves_every_other_random_draw_of_the_run_alone():
    """The self-noise has its own generator (seeded from the scene's seed): with it on, the second ping of a scene with
    reverberation and Wenz noise differs from the run without it by the self-noise alone (white at N0 = 2 N0 fs per
    complex sample, within 4 %), not by a new reverberation realisation. Before (one shared generator) the second ping's
    difference held the reverberation too."""
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import noise, run_scenario
    from gpusonar.sonar import SonarModel
    cfg = load_scenario_config("fls_120k_sea_state_mine")
    cfg["reverberation"] = [{"mu_db": -27.0}]
    rx = {k: v for k, v in cfg["receiver"].items() if k != "self_noise"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = run_scenario({**cfg, "receiver": rx}).records[1].samples.array
        on = run_scenario({**cfg, "receiver": {**rx, "self_noise": True}}).records[1].samples.array
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    r = sonar.config["receive"]
    n0 = 10.0 ** ((float(noise.self_noise_level_db(r["self_noise"], sonar.center_frequency))
                   + float(r["sensitivity_db"]) + float(r.get("gain_db", 0.0))) / 10.0)
    assert float(np.mean(np.abs(on - off) ** 2)) == pytest.approx(2.0 * n0 * sonar.sample_rate, rel=0.04)
