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


@pytest.fixture(scope="module")
def fls_rows():
    rows = [r for r in S.scenarios() if r["family"] == "FLS"]
    assert len(rows) == 40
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
    Now the noise sits 37.8 dB under the seabed (measured here). Also what is still wrong: that is too low to fill its
    shadows (they stay near -40 dB, docs/tasks/VISUAL_REVIEW.md item 6); at 1 to 10 m against a 210 dB source the
    ambient noise is that far down, and multipath, volume and self-noise are not in this free-field scene."""
    silent, noisy = _images("seafloor_objects_fls", {"noise_rms": 0.0, "adc": False})
    noise = float(np.mean(np.abs(noisy - silent) ** 2))
    level = 10.0 * np.log10(max(noise, 1e-300) / float(np.median(np.abs(silent) ** 2)))
    print(f"seafloor_objects_fls noise re seabed median: {level:.1f} dB")
    assert -45.0 < level < -30.0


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
