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
