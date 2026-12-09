"""The per-path pairing in one C++ call (sonar-7n1z) against the per-pair loop it replaces.

`perpath.per_path_two_way` paired the eigenray sets once per (outbound ray, return ray) pair from a Python loop (one
`pair_eigenrays` call each on sets reduced to those two rays: up to Ko x Kb calls a ping). On the C++ engine that loop
is now one call of paths.cpp `two_way_paths_by_pair`. It must give the loop's result to the bit (np.array_equal on q, p,
amplitude, both velocities and the row indices), whatever each pair's own choice of velocity was: none, the
scatterer's, or one per end (range rates on some ray columns only, exact ray Doppler). The NumPy engine keeps the loop;
the two engines agree to the pairing's own tolerance (tests/python/test_sim_cpp.py `test_two_way_paths_match`)."""

import numpy as np
import pytest

from gpusonar.sim import engine as sim_engine
from gpusonar.sim import perpath
from gpusonar.sim.propagation import ImageSourceProvider, pair_eigenrays
from gpusonar.sim.timespread import TimeSpreadProvider, boundary_parameters

pytestmark = pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="the module has no C++ simulator")

TX, RX = np.array([0.0, 0.0, 20.0]), np.array([0.0, 1.2, 20.5])


def _loop(out, back, amp3, velocities, lambert, normals, **kw):
    """The pre-sonar-7n1z loop of per_path_two_way on the C++ engine (its body, unchanged), with the rows."""
    s, ko, kb = amp3.shape
    valid_o = out.valid & (out.amplitude != 0.0)
    valid_b = back.valid & (back.amplitude != 0.0)
    b_cols = [perpath._only(back, jb) if valid_b[:, jb].any() else None for jb in range(kb)]
    pieces, rows = [], []
    for jo in range(ko):
        if not valid_o[:, jo].any():
            continue
        o = perpath._only(out, jo)
        for jb in range(kb):
            b = b_cols[jb]
            if b is None:
                continue
            a_pair = amp3[:, jo, jb]
            if not (valid_o[:, jo] & valid_b[:, jb] & (a_pair != 0.0)).any():
                continue
            pieces.append(pair_eigenrays(o, b, TX, RX, a_pair, velocities, lambert, normals, engine="cpp", **kw))
            pt = perpath.kept_pairs(o, b, a_pair, lambert, normals)[0]
            rows.append((pt, np.full(len(pt), jo), np.full(len(pt), jb)))
    q = np.concatenate([p[0] for p in pieces])
    p_ = np.concatenate([p[1] for p in pieces])
    a = np.concatenate([p[2] for p in pieces])

    def _cat(i):
        if all(p[i] is None for p in pieces):
            return None
        return np.concatenate([np.zeros((len(p[2]), 3)) if p[i] is None else p[i] for p in pieces])

    return q, p_, a, _cat(3), _cat(4), tuple(np.concatenate([r[i] for r in rows]) for i in range(3))


def _sets(order=3, taps=4, platform_speed=1.5, n=120, seed=7, doppler=True):
    inner = ImageSourceProvider(1500.0, surface_z=0.0, bottom_z=60.0, bottom_coefficient=0.6, max_order=order)
    prov = TimeSpreadProvider(inner, frequency=5000.0, surface=boundary_parameters({"wind_speed": 6.0}, surface=True),
                              surface_z=0.0, bottom_z=60.0, taps=taps, seed=11, doppler=doppler,
                              doppler_lines=2)
    prov.set_ping(2.5, platform_speed=platform_speed)
    rng = np.random.default_rng(seed)
    pts = np.column_stack([rng.uniform(-80.0, 80.0, n), rng.uniform(100.0, 400.0, n), rng.uniform(5.0, 55.0, n)])
    return prov, pts, rng


def _amp3(rng, out, back, zero_share=0.3):
    s, ko, kb = out.delay.shape[0], out.delay.shape[1], back.delay.shape[1]
    amp = rng.standard_normal((s, ko, kb)) + 1j * rng.standard_normal((s, ko, kb))
    amp[rng.random((s, ko, kb)) < zero_share] = 0.0           # pairs shadowed or returning nothing
    amp[:, 1, :] = 0.0                                          # a whole outbound ray that runs no pair
    return amp


def _same(got, want):
    for g, w in zip(got[:3], want[:3]):
        assert g.dtype == w.dtype and np.array_equal(g, w)
    for g, w in zip(got[3:5], want[3:5]):
        assert (g is None) == (w is None)
        if g is not None:
            assert np.array_equal(g, w)


@pytest.mark.parametrize("case", ["static", "moving", "lambert", "normals", "exact", "exact_c", "all"])
def test_one_call_is_the_per_pair_loop_to_the_bit(case):
    prov, pts, rng = _sets()
    out, back = prov.eigenrays(TX, pts), prov.eigenrays(RX, pts)
    assert out.range_rate is not None and not np.all(np.any(out.range_rate, axis=0))   # rates on some columns only
    amp3 = _amp3(rng, out, back)
    n = len(pts)
    vel = rng.standard_normal((n, 3)) if case in ("moving", "exact", "exact_c", "all") else None
    lam = nrm = None
    if case in ("lambert", "normals", "all"):
        lam = rng.random(n) < 0.6
    if case in ("normals", "all"):
        nrm = rng.standard_normal((n, 3))
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm[::4] = np.nan
    kw = {}
    if case in ("exact", "exact_c", "all"):
        kw["exact_ray_doppler"] = True
    if case in ("exact_c", "all"):
        kw["target_sound_speed"] = 1480.0 + 10.0 * rng.random(n)
    run = (out.valid & (out.amplitude != 0))[:, :, None] & (back.valid & (back.amplitude != 0))[:, None, :] & (amp3 != 0)
    got = perpath._pairs_by_pair_cpp(out, back, TX, RX, amp3, run.any(axis=0), vel, lam, nrm, True,
                                     exact_ray_doppler=bool(kw.get("exact_ray_doppler", False)),
                                     target_sound_speed=kw.get("target_sound_speed"))
    want = _loop(out, back, amp3, vel, lam, nrm, **kw)
    assert len(got[2]) > 1000
    _same(got, want)
    for g, w in zip(got[5], want[5]):
        assert np.array_equal(g, w)


def test_without_rates_or_motion_no_velocity_is_returned():
    prov, pts, rng = _sets(platform_speed=0.0)
    inner = prov.inner
    out, back = inner.eigenrays(TX, pts), inner.eigenrays(RX, pts)
    assert out.range_rate is None
    amp3 = _amp3(rng, out, back)
    run = ((out.valid & (out.amplitude != 0))[:, :, None] & (back.valid & (back.amplitude != 0))[:, None, :] & (amp3 != 0)).any(axis=0)
    got = perpath._pairs_by_pair_cpp(out, back, TX, RX, amp3, run, None, None, None, False, exact_ray_doppler=False,
                                     target_sound_speed=None)
    want = _loop(out, back, amp3, None, None, None)
    assert got[3] is None and got[4] is None
    _same(got, want)


def _scene():
    from gpusonar.sim.simulator import build_scene
    return build_scene([
        {"type": "sphere", "centre": [5.0, 160.0, 20.0], "radius": 8.0, "density": 0.4},
        {"type": "target", "model": "cylinder", "position": [10.0, 320.0, 25.0], "radius": 1.5, "length": 10.0,
         "rpy": [0.1, -0.05, 0.4]}], np.random.default_rng(11))


@pytest.mark.parametrize("with_rows", [False, True])
def test_per_path_two_way_takes_the_one_call_on_the_cpp_engine_and_keeps_numpy_close(with_rows, monkeypatch):
    prov, _pts, _rng = _sets(order=4, doppler=False)
    scene = _scene()
    pts, amps, vels = scene.evaluate(2.5, TX, RX, frequency=5000.0, sound_speed=1500.0)
    norms = scene.normals_at(2.5) if len(scene.normals) == len(scene) else None
    kw = dict(frequency=5000.0, sound_speed=1500.0, aspect=True, shadows=True, with_rows=with_rows)
    calls = []
    real = sim_engine.call

    def counting(name, *a, **k):
        calls.append(name)
        return real(name, *a, **k)

    monkeypatch.setattr(sim_engine, "call", counting)
    got = perpath.per_path_two_way(prov, scene, 2.5, TX, RX, pts, amps, vels, scene.lambert, norms, engine="cpp", **kw)
    assert calls.count("sim_two_way_paths_by_pair") == 1 and "sim_two_way_paths" not in calls
    monkeypatch.setattr(sim_engine, "call", real)
    out, back = prov.eigenrays(TX, pts), prov.eigenrays(RX, pts)
    amp3 = perpath.pair_amplitudes(scene, 2.5, TX, RX, pts, amps, out, back, frequency=5000.0, sound_speed=1500.0)
    bounds = perpath.boundaries(prov)
    vis = perpath.leg_visible(scene, out, TX, pts, bounds, prov)[:, :, None] & perpath.leg_visible(scene, back, RX, pts, bounds, prov)[:, None, :]
    want = _loop(out, back, np.where(vis, amp3, 0.0), vels, scene.lambert, norms)
    assert len(got[2]) > 1000
    _same(got, want)
    if with_rows:
        for g, w in zip(got[5], want[5]):
            assert np.array_equal(g, w)
    # The NumPy engine keeps its own loop; the engines agree as the pairing does (test_sim_cpp.py).
    ref = perpath.per_path_two_way(prov, scene, 2.5, TX, RX, pts, amps, vels, scene.lambert, norms, engine="numpy", **kw)
    assert len(ref[2]) == len(got[2])
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(got[2], ref[2], rtol=1e-12, atol=0.0)
