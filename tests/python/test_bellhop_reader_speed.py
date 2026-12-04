"""The faster Bellhop arrivals reader and eigenray lookup (sonar-0kor). `read_arrivals` gives what the token-at-a-time
reader before it gave, bit for bit, on a file Bellhop writes for a 12 km grid like popoto_12km's and on hand-written
files with empty nodes, both phase conventions (the gain in time is small: docs/RESULTS.md, simulator stage timers); `BellhopProvider.eigenrays` (one step a grid node) gives what the loop
over points gave, bit for bit, on reverberation rings and on scattered points, with and without a rough surface and a
cap on the arrivals. The references are the code before, kept in bellhop_reference.py."""

import os
import tempfile
import time

import numpy as np
import pytest

from gpusonar.sim import bellhop
from gpusonar.sim.bellhop import BellhopProvider, OceanEnvironment, find_bellhop, write_env

import bellhop_reference as ref


def _same(a, b):
    assert a.frequency == b.frequency and a.source_depth == b.source_depth
    assert np.array_equal(a.depths, b.depths) and np.array_equal(a.ranges, b.ranges)
    for name in ("amplitude", "delay", "launch_angle", "arrival_angle", "n_surface", "n_bottom"):
        x, y = getattr(a, name), getattr(b, name)
        assert len(x) == len(y)
        for row_x, row_y in zip(x, y):
            assert len(row_x) == len(row_y)
            for u, v in zip(row_x, row_y):
                assert u.dtype == v.dtype and u.shape == v.shape
                assert u.tobytes() == v.tobytes(), name             # bit for bit


HAND = """'2D'
   8000.0000000000000
           1
   10.000000000000000
           2
   5.0000000000000000        55.000000000000000
           3
   1.0000000000000000        100.00000000000000        1000.5000000000000
           2
           2
  1.2345678901234567E-003   12.500000000000000       0.66670000000000000       0.0000000000000000       -5.2500000000000000        5.2500000000000000                1           0
  3.3000000000000001E-004  -170.12345678901234       0.67770000000000001       0.0000000000000000        11.000000000000000       -11.000000000000000                0           1
           0
           1
  9.9999999999999995E-008   0.0000000000000000        1.0000000000000000       0.0000000000000000        1.0000000000000000        2.0000000000000000                2           2
           0
           0
           1
  4.0000000000000001E-003   45.000000000000000       0.7      0.0      -1.0      1.0      0      0
"""


@pytest.mark.parametrize("phase", ["exp_plus_iwt", "legacy_d36"])
def test_a_hand_written_file_with_empty_nodes_reads_the_same(tmp_path, phase):
    path = tmp_path / "x.arr"
    path.write_text(HAND)
    _same(bellhop.read_arrivals(str(path), phase), ref.read_arrivals_tokenwise(str(path), phase))
    arr = bellhop.read_arrivals(str(path), phase)
    assert [len(a) for a in arr.amplitude[0]] == [2, 0, 1] and [len(a) for a in arr.amplitude[1]] == [0, 0, 1]


def test_a_file_that_is_not_2d_or_is_cut_short_is_refused_as_before(tmp_path):
    p = tmp_path / "x.arr"
    p.write_text(HAND.replace("'2D'", "'3D'"))
    with pytest.raises(bellhop.BellhopError):
        bellhop.read_arrivals(str(p))
    p.write_text(HAND[: HAND.rindex("4.0000")])
    for reader in (bellhop.read_arrivals, ref.read_arrivals_tokenwise):
        with pytest.raises((StopIteration, RuntimeError, ValueError)):
            reader(str(p))


@pytest.mark.skipif(find_bellhop() is None, reason="needs Bellhop (GPUSONAR_BELLHOP)")
def test_a_12_km_grid_from_bellhop_reads_the_same_bit_for_bit():
    # popoto_12km's grid (max_range 13200, range_step 40, depth_step 2 in 100 m of water), at its centre frequency
    env = OceanEnvironment(depth=100.0, sound_speed=1496.8, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    ranges = np.arange(1.0, 13200.0 + 40.0, 40.0)
    depths = np.arange(1.0, 100.0, 2.0)
    with tempfile.TemporaryDirectory(prefix="gpusonar_reader_") as tmp:
        write_env(os.path.join(tmp, "run.env"), env, 5000.0, 10.0, depths, ranges, "A", 0, (-80.0, 80.0))
        proc = bellhop._invoke_bellhop_2d(find_bellhop(), tmp, 900.0)
        assert proc.returncode == 0
        path = os.path.join(tmp, "run.arr")
        for phase in ("exp_plus_iwt", "legacy_d36"):
            t = time.perf_counter()
            new = bellhop.read_arrivals(path, phase)
            t_new = time.perf_counter() - t
            t = time.perf_counter()
            old = ref.read_arrivals_tokenwise(path, phase)
            t_old = time.perf_counter() - t
            _same(new, old)
        n = sum(len(a) for row in new.amplitude for a in row)
        print(f"arrivals {n}, nodes {len(depths) * len(ranges)}, file {os.path.getsize(path) / 1e6:.1f} MB: "
              f"token at a time {t_old:.2f} s, vectorised {t_new:.2f} s")
        assert n > 100_000
        # Speed is measured by the stage timers on the GPU job (docs/RESULTS.md); here only: not much slower on a shared CPU.
        assert t_new < 1.5 * t_old


def _same_set(a, b):
    for name in ("delay", "amplitude", "launch", "arrival", "n_surface", "n_bottom", "valid"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape, name
        assert x.tobytes() == y.tobytes(), name
    assert a.sound_speed == b.sound_speed


@pytest.mark.skipif(find_bellhop() is None, reason="needs Bellhop (GPUSONAR_BELLHOP)")
@pytest.mark.parametrize("wind, cap", [(0.0, None), (8.0, None), (0.0, 3)])
def test_the_eigenray_lookup_by_node_is_the_lookup_by_point_bit_for_bit(wind, cap):
    import copy
    env = OceanEnvironment(depth=100.0, sound_speed=1496.8, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    prov = BellhopProvider(env, 5000.0, 3000.0, range_step=40.0, depth_step=2.0, wind_speed=wind, max_arrivals=cap)
    source = np.array([0.0, 0.0, 10.0])
    rng = np.random.default_rng(4)
    rings = np.arange(0.375, 2900.0, 0.75)
    ring_pts = np.column_stack([rings, np.zeros_like(rings), np.full_like(rings, 100.0)])      # a reverberation call's points
    scattered = np.column_stack([rng.uniform(-2000, 2000, 300), rng.uniform(-2000, 2000, 300), rng.uniform(0.5, 99.5, 300)])
    for pts in (ring_pts, scattered, scattered[:1], np.zeros((0, 3))):
        a, b = copy.copy(prov), copy.copy(prov)          # the arrivals cache shared; the per-call state each its own
        new = a.eigenrays(source, pts)
        old = ref.eigenrays_pointwise(b, source, pts)
        _same_set(new, old)
        assert a.arrivals_used == b.arrivals_used and a.dropped_energy == b.dropped_energy and a.truncation == b.truncation
