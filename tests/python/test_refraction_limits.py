"""sonar-xp9i phase 2, phase 1's limit (c): the bistatic, relief and volume reverberation geometries with the
`refracted` tier. Phase 1 ran only the monostatic scattering-function method with it. Here each runs on a 120 kHz FLS
record: in isovelocity water the refracted tier gives the image-source tier's reverberation (power per sample to
1e-6 relative, measured below), and in the scenes' thermocline it runs, stays finite, and differs."""

import copy
import warnings

import numpy as np
import pytest

from gpusonar.config import load_scenario_config
from gpusonar.sim import bathymetry as bathy
from gpusonar.sim import refraction as rf
from gpusonar.sim.propagation import ImageSourceProvider
from gpusonar.sim.reverb import add_reverberation
from gpusonar.sim.simulator import run_scenario

THERMO = {"depth": [0.0, 18.0, 25.0, 60.0], "speed": [1512.0, 1512.3, 1497.3, 1497.0]}
C_SONAR = 1499.443
ISO = {"depth": [0.0, 60.0], "speed": [C_SONAR, C_SONAR]}
BOTTOM = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}


@pytest.fixture(scope="module")
def record():
    cfg = copy.deepcopy(load_scenario_config("fls_120k_thermocline_iso", None, expand=False))
    cfg["scene"] = [{"type": "points", "label": "p", "positions": [[150.0, 0.0, 30.0]], "target_strength_db": 0.0}]
    cfg["reverberation"] = []
    cfg["pings"] = {"count": 1, "interval": 0.5}
    cfg["sonar_overrides"]["receive"]["window"] = {"range": [20.0, 120.0]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg).records[0]


def _power(record, provider, **kw):
    rec = record.copy() if hasattr(record, "copy") else copy.deepcopy(record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(add_reverberation(rec, provider, kw.pop("boundary_z", 60.0), -27.0, np.random.default_rng(3),
                                            n_azimuth=64, **kw))


CASES = {
    "bistatic_bed": dict(geometry="bistatic", boundary_z=60.0),
    "bistatic_surface": dict(geometry="bistatic", boundary_z=0.0),
    "relief": dict(geometry="bistatic", bathymetry=bathy.ridge(60.0, 6.0, (70.0, 0.0), 90.0, 8.0)),
    "volume_sheet": dict(geometry="monostatic", boundary_z=40.0),
}


@pytest.mark.parametrize("case", list(CASES))
def test_isovelocity_equals_the_image_source_tier(record, case):
    """Measured worst relative difference per sample: 0 to 4e-9 (the eigenrays agree to 1e-12 s and 5e-6 in
    amplitude, test_refraction.py); held under 1e-6 of the peak."""
    kw = dict(bottom_z=60.0, bottom=BOTTOM, max_order=0)
    a = _power(record, ImageSourceProvider(C_SONAR, **kw), **dict(CASES[case]))
    b = _power(record, rf.RefractedProvider(C_SONAR, ISO, **kw), **dict(CASES[case]))
    assert a.shape == b.shape and np.max(a) > 0.0
    assert np.max(np.abs(a - b)) < 1e-6 * np.max(a), np.max(np.abs(a - b)) / np.max(a)


@pytest.mark.parametrize("case", list(CASES))
def test_thermocline_runs_and_differs(record, case):
    kw = dict(bottom_z=60.0, bottom=BOTTOM, max_order=0)
    iso = _power(record, rf.RefractedProvider(C_SONAR, ISO, **kw), **dict(CASES[case]))
    th = _power(record, rf.RefractedProvider(C_SONAR, THERMO, **kw), **dict(CASES[case]))
    assert np.all(np.isfinite(th)) and np.max(th) > 0.0
    assert not np.allclose(th, iso, rtol=1e-3, atol=0.0)


# --- phase 1's limit (d): the ship-wake curtain along the curved paths ----------------------------------------------

def _wake_setup():
    from gpusonar.sim.scene import build_scene
    cfg = load_scenario_config("fls_170k_ship_wake_curtain")
    scene = build_scene(cfg["scene"], np.random.default_rng(int(cfg.get("seed", 0))))
    sonar = np.array(cfg["platform"]["position"], dtype=float)
    targets = np.array([[185.0, -18.0, 2.5], [225.0, 65.0, 2.0], [150.0, -6.0, 6.0]])
    return scene, sonar, targets


def _curtain(scene, sonar, targets, provider):
    from gpusonar.sim.wakes import apply_wake_curtain
    amps = np.ones(len(targets), dtype=complex)
    straight = apply_wake_curtain(amps, sonar, sonar, targets, scene.wakes, 2.0, 170.0e3)
    if provider is None:
        return straight, None
    curved = apply_wake_curtain(amps, sonar, sonar, targets, scene.wakes, 2.0, 170.0e3,
                                tx_paths=provider.earliest_paths(sonar, targets),
                                rx_paths=provider.earliest_paths(sonar, targets))
    return straight, curved


def test_wake_curtain_isovelocity_paths_equal_the_straight_line():
    """fls_170k_ship_wake_curtain's wake (sim/wakes.py, D-308), the curtain's two-way loss to a target behind it, one
    beside it and one short of it: along the isovelocity tier's paths (16 chords each, the curtain's line integral
    summed over them) equal to the straight line's to 1e-3 dB (measured 5.6e-4 dB, 64.16 dB behind the wake: the
    curtain's Gauss-Legendre rule per segment integrates 16 chords a little differently from one line); behind the wake
    the loss is large (64 dB here at 2 s; D-308 gives 60.6 dB on that scene)."""
    scene, sonar, targets = _wake_setup()
    iso = rf.RefractedProvider(1500.0, {"depth": [0.0, 35.0], "speed": [1500.0, 1500.0]}, bottom_z=35.0, bottom=BOTTOM,
                               max_order=0)
    straight, curved = _curtain(scene, sonar, targets, iso)
    db_s, db_c = -20.0 * np.log10(np.abs(straight)), -20.0 * np.log10(np.abs(curved))
    assert db_s[0] > 10.0
    assert np.max(np.abs(db_c - db_s)) < 1e-3, (db_s, db_c)


def test_wake_curtain_follows_the_curved_path():
    """A surface layer whose speed rises with depth (1495 to 1505 m/s over the top 8 m, ours, illustrative) bends the
    paths from the sonar at 10 m to the shallow targets up towards the surface: the curtain's two-way loss along them
    differs from the straight line's (measured: 45.3 against 64.2 dB behind the wake, 9.5 against 13.2 dB beside it,
    42.6 against 48.1 dB short of it); held to differ by more than 0.1 dB behind the wake."""
    scene, sonar, targets = _wake_setup()
    grad = rf.RefractedProvider(1500.0, {"depth": [0.0, 8.0, 35.0], "speed": [1495.0, 1505.0, 1505.0]}, bottom_z=35.0,
                                bottom=BOTTOM, max_order=0)
    straight, curved = _curtain(scene, sonar, targets, grad)
    paths, have = grad.earliest_paths(sonar, targets)
    assert have[0]
    db_s, db_c = -20.0 * np.log10(np.abs(straight)), -20.0 * np.log10(np.abs(curved))
    assert np.all(np.isfinite(db_c))
    assert abs(db_c[0] - db_s[0]) > 0.1, (db_s, db_c)
