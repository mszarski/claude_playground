"""Reproductions of the faults found by the project audit of 2026-12 (docs/tasks/PROJECT_AUDIT_2026_12.md). A fault that
was fixed has a test that failed before the fix; one that was not fixed is a strict xfail with the measured numbers."""

import numpy as np
import pytest

from gpusonar.sim import Scene, make_pose, simulate_ping
from gpusonar.sonar import SonarModel


@pytest.fixture(scope="module")
def flank():
    return SonarModel.load("flank_32", {"receive": {"window": {"range": [100.0, 400.0]}}})


def _ping(sonar, scene, pose=None):
    return simulate_ping(sonar, pose or make_pose(position=(0.0, 0.0, 0.0)), scene, environment={"sound_speed": 1500.0},
                         noise_rms=0.0, rng=np.random.default_rng(1))


@pytest.mark.parametrize("bad", [[np.nan, 250.0, 0.0], [np.inf, 250.0, 0.0]])
def test_a_non_finite_scatterer_is_refused(flank, bad):
    """Audit item A1: before, a NaN or infinite scatterer position gave a record with a NaN in sample 0 of each of the
    32 channels (the kernel's sample window from ceil/floor of a NaN delay), without a word."""
    with pytest.raises(ValueError, match="finite"):
        Scene().add_points([bad], target_strength_db=10.0)
    with pytest.raises(ValueError, match="finite"):
        Scene().add_points([[0.0, 250.0, 0.0]], velocity=(np.nan, 0.0, 0.0))


def test_a_non_finite_pose_is_refused(flank):
    """Audit item A1: a NaN platform position gave 32 NaN samples the same way."""
    with pytest.raises(ValueError, match="finite"):
        _ping(flank, Scene().add_points([[0.0, 250.0, 0.0]], target_strength_db=10.0), make_pose(position=(np.nan, 0.0, 0.0)))


def test_a_finite_scene_still_runs_and_is_finite(flank):
    rec = _ping(flank, Scene().add_points([[0.0, 250.0, 0.0]], target_strength_db=10.0))
    a = np.asarray(rec.samples.array)
    assert np.isfinite(a).all() and np.abs(a).max() > 0.0


def _tiny_fls(**extra):
    from gpusonar.config import load_scenario_config
    cfg = load_scenario_config("fls_120k_transit", expand=False)
    cfg.update(fidelity="free_field", scene=[], pings={"count": 1, "interval": 0.5})
    cfg.pop("propagation")
    cfg["platform"] = dict(cfg["platform"], velocity=[0.0, 0.0, 0.0])
    cfg["sonar_overrides"] = {"receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [20.0, 60.0]}}}
    cfg.update(extra)
    return cfg


def test_a_scenario_refuses_keys_it_does_not_read():
    """Audit item B1 (fixed, sonar-6u7a): a scenario's reverberation items and top-level keys were not checked, so
    `texture_corr_m` (the key docs/CONFIGURATION.md named until the audit; the code reads correlation_length_m) and a
    misspelt `recevier` ran with the default, without a word. Now refused by name, with the path and the nearest known
    key (python/gpusonar/config_keys.py; tests/python/test_config_keys.py)."""
    from gpusonar.sim import run_scenario
    cfg = _tiny_fls()
    cfg["reverberation"] = [dict(cfg["reverberation"][0], k_shape=2.0, texture_corr_m=50.0)]
    with pytest.raises(ValueError, match=r"reverberation\[0\]\.texture_corr_m: unknown key; did you mean 'correlation_length_m'\?"):
        run_scenario(cfg)
    with pytest.raises(ValueError, match=r"scenario recevier: unknown key; did you mean 'receiver'\?"):
        run_scenario(_tiny_fls(recevier={"noise_rms": 1.0}))


def _plate_cfg(**synthesis):
    from gpusonar.config import load_scenario_config
    cfg = load_scenario_config("fls_120k_transit", expand=False)
    cfg.update(scene=[{"type": "mesh", "label": "plate", "primitive": "plate", "lx": 2.0, "ly": 2.0, "normal": [-1.0, 0.0, 0.3],
                       "origin": [80.0, 0.0, 30.0], "reflection": 1.0, "max_edge_m": 0.25, "cast_shadow": False}],
               pings={"count": 1, "interval": 0.5}, reverberation=[], synthesis=synthesis)
    cfg["platform"] = dict(cfg["platform"], velocity=[0.0, 0.0, 0.0])
    cfg["receiver"] = {"adc": False, "noise_rms": 0.0}
    cfg["sonar_overrides"] = {"receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [60.0, 120.0]}}}
    return cfg


def _energy_db(cfg):
    import warnings
    from gpusonar.sim import run_scenario
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a = np.asarray(run_scenario(cfg).records[0].samples.array).astype(np.complex128)
    assert not [w for w in caught if "per-path" in str(w.message)], [str(w.message) for w in caught]
    return 10.0 * np.log10(np.sum(np.abs(a) ** 2))


def test_exact_ray_doppler_keeps_the_per_path_aspect():
    """Audit item A2 (fixed in sonar-rwcl): `synthesis.exact_ray_doppler: true` on a static 2 m mesh plate in the
    image_source tier gave the record of per_path_targets: false and per_path_shadows: false to the bit (echo energy
    -60.55 dB against -41.22 dB with the default synthesis, measured at max_edge_m 0.1), from sonar-rwcl's audit to its
    fix with a warning. Now the per-path treatment runs with it: the record's energy is the default synthesis's
    (bound 0.001 dB, ours; nothing moves) and no per-path warning is given. Until sonar-rwcl this test checked the
    warning; it now checks the level (tests/python/test_per_path_targets.py holds the motion cases)."""
    exact = _energy_db(_plate_cfg(exact_ray_doppler=True))
    default = _energy_db(_plate_cfg())
    straight = _energy_db(_plate_cfg(per_path_targets=False, per_path_shadows=False))
    assert abs(exact - default) < 1.0e-3, (exact, default)
    assert default - straight > 6.0, (default, straight)


def test_a_directory_of_board_files_is_read_in_natural_order(tmp_path):
    """Audit item A3: `--daq <directory>` read the per-board .wav files in plain sorted order, so board10 to board12 came
    between board1 and board2 and their channels moved without a word."""
    from scipy.io import wavfile
    from gpusonar import trial_ingest
    for b in range(1, 13):
        wavfile.write(tmp_path / f"board{b}.wav", 1000, np.full((50, 2), b * 1000, dtype=np.int16))
    _rate, data, _bits = trial_ingest.read_daq(str(tmp_path))
    boards = np.round(data[::2, 0] * 32768.0 / 1000.0).astype(int)
    assert boards.tolist() == list(range(1, 13))


def test_both_live_engines_refuse_a_record_without_a_sample_rate_by_name(flank):
    """Audit item A5 (fixed, sonar-6u7a): a record whose sample rate is NaN was not refused by the chain's derive step;
    it wrote `"sample_rate": nan` into its JSON, which the Python engine then failed to parse (json.JSONDecodeError at
    char 669), while the C++ engine stopped with 'FFT size is too large'. Now both engines refuse it by name at their
    input with the same message (libs/live derive.hpp check_record), and derive's JSON writes a non-finite number null."""
    from gpusonar.live import LiveChain
    chain = {"bearings_deg": [-40.0, 40.0, 1.0], "range_cell_m": 1.0, "backend": "host", "min_snr_db": 12.0}
    rec = _ping(flank, Scene().add_points([[0.0, 250.0, 0.0]], target_strength_db=10.0))
    s = rec.samples
    s.sample_rate = float("nan")
    rec.samples = s
    for engine in ("python", "cpp"):
        with pytest.raises(ValueError, match="sample rate|sample_rate"):
            with LiveChain(dict(chain, engine=engine)) as ch:
                try:
                    ch.run([rec.copy()])
                except Exception as exc:          # any other kind of error is the fault this test records
                    if "sample" in str(exc) and isinstance(exc, ValueError) and "Expecting value" not in str(exc):
                        raise
                    raise AssertionError(f"{engine}: {type(exc).__name__}: {exc}") from exc
    messages = []
    for engine in ("python", "cpp"):
        with LiveChain(dict(chain, engine=engine)) as ch:
            with pytest.raises(ValueError) as err:
                ch.run([rec.copy()])
        messages.append(str(err.value))
    assert messages[0] == messages[1] and "samples.sample_rate" in messages[0], messages
