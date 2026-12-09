"""The Metal kernels' arithmetic run on the host against the double kernels it replaces (sonar-jc0k).

There is no Apple GPU here, so the Metal source of the passive and mesh kernels is written once in headers shared by
MSL and C++ (libs/sim/include/sonar/sim/passive_float.hpp, mesh_float.hpp) and the host runs that same source
(`metal_arithmetic=True` on the bindings; GPUSONAR_PASSIVE_BACKEND=metal_emulation in the simulator). What this holds:
the double-single / float arithmetic against the double host kernels. What it does not hold: that Apple's compiler
honours the error-free transformations (contract(off), MTLMathModeSafe), that its precise sin/cos/exp stay within their
4 ulp (MSL Specification 4.1 Table 8.1; the host's libm is closer), or anything about the GPU. Those wait for a Mac
(docs/METAL.md, "Mac builder checklist").

Stated bounds (ours), each with its reason:
  - passive tones and series: the float32 record within 2e-6 of its peak of the double kernels' (phases carried in
    ds_float to ~1e-13 cycles; the float sum over rays and tones and the float sin/cos leave a few 1e-7 of each term);
  - mesh PO and SBR: every facet's or tube's amplitude within 1e-4 of the largest except at most 1 % of them (ray tests
    that graze an edge, decided in float), the coherent sum within 1e-3 relative (it includes the tubes decided
    differently: one of 7316 on the ship hull moves the SBR sum by 1.1e-4), the scattering points within 1e-4 m
    (PO: the centroids, exact; SBR: the exit point carries the local frame's float spacing).
"""

import copy

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.sim import mesh_targets as mt

core = gs.core


def test_float32_alone_cannot_hold_a_tone_phase():
    """Why the passive kernel carries its phases in ds_float: a 5 kHz tone at an hour of scenario time is 1.8e7 cycles,
    where float32's spacing is 2 cycles; even 10 s of emission time at 6 kHz (6e4 cycles) is 0.004 cycles apart."""
    for f, t in ((5000.0, 3600.0 + 12.3456789), (6000.0, 10.0 + 1.234567e-4)):
        exact = (f * t) % 1.0
        f32 = float(np.float32(np.float32(f) * np.float32(t))) % 1.0
        err = abs(((f32 - exact) + 0.5) % 1.0 - 0.5)
        print(f"float32 phase of {f:g} Hz x {t:g} s: error {err:.3g} cycles")
        assert err > 1e-4


def _passive_record():
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.simulator import run_scenario
    cfg = copy.deepcopy(load_scenario_config("flank_passive_moving_ships", expand=False))
    cfg["pings"] = dict(cfg.get("pings") or {}, count=1)
    return run_scenario(cfg).records[0]


@pytest.fixture(scope="module")
def passive_record():
    return _passive_record()


def _rays(rec):
    """Six apparent sources 2 to 15 km away (delays of 1.3 to 10 s), moving at up to 8 m/s."""
    rng = np.random.default_rng(7)
    centre = np.asarray(rec.tx_position(), dtype=float) if hasattr(rec, "tx_position") else np.zeros(3)
    rngs = np.array([2000.0, 4500.0, 7000.0, 9000.0, 12000.0, 15000.0])
    az = rng.uniform(0.0, 2.0 * np.pi, rngs.size)
    p = centre + np.stack([rngs * np.cos(az), rngs * np.sin(az), rng.uniform(20.0, 80.0, rngs.size)], axis=1)
    v = rng.uniform(-8.0, 8.0, (rngs.size, 3))
    v[:, 2] = 0.0
    amp = rng.normal(size=rngs.size) + 1j * rng.normal(size=rngs.size)
    return p, amp, v


def _rel_err(a, b):
    a, b = np.asarray(a), np.asarray(b)
    peak = float(np.max(np.abs(b)))
    assert peak > 0.0
    return float(np.max(np.abs(a - b))) / peak


@pytest.mark.parametrize("time_zero", [0.0, 3600.0])
def test_passive_tones_metal_arithmetic_against_the_double_kernel(passive_record, time_zero):
    rec = passive_record
    p, amp, v = _rays(rec)
    fc = float(rec.samples.center_frequency)
    fs = float(rec.samples.sample_rate)
    tones = [(fc + df, 1.0, ph, 1e-4) for df, ph in ((-0.3 * fs, 0.4), (-0.11 * fs, 2.0), (0.07 * fs, -1.1), (0.2 * fs, 5.0))]
    kw = dict(time_zero=time_zero, analytic_tones=True)
    ref = core.synthesize_passive_tones(rec, p, amp, v, tones, **kw)
    emu = core.synthesize_passive_tones(rec, p, amp, v, tones, metal_arithmetic=True, **kw)
    err = _rel_err(emu, ref)
    print(f"PASSIVE tones T0 = {time_zero:g} s ({rec.samples.kind}): max |metal - double| / peak = {err:.3g}")
    assert err <= 2e-6


def test_passive_series_metal_arithmetic_against_the_double_kernel(passive_record):
    rec = passive_record
    p, amp, v = _rays(rec)
    fs = float(rec.samples.sample_rate)
    rng = np.random.default_rng(3)
    first = float(rec.samples.start_time) - 12.0
    n = int((float(rec.samples.n_samples) / fs + 14.0) * fs)
    series = rng.normal(size=n) + 1j * rng.normal(size=n)
    absorption = np.linspace(0.0, 2e-4, n)
    args = (rec, p, amp, v, series, fs, first, float(rec.samples.center_frequency))
    ref = core.synthesize_passive_stream(*args, absorption_db_per_m=absorption)
    emu = core.synthesize_passive_stream(*args, absorption_db_per_m=absorption, metal_arithmetic=True)
    err = _rel_err(emu, ref)
    print(f"PASSIVE series ({rec.samples.kind}, {n} samples): max |metal - double| / peak = {err:.3g}")
    assert err <= 2e-6


def test_passive_scene_record_with_the_metal_arithmetic(monkeypatch):
    """A whole shipped passive ping (flank_passive_moving_ships): the host kernels against the Metal arithmetic on the
    host (GPUSONAR_PASSIVE_BACKEND=metal_emulation), the float32 record."""
    monkeypatch.delenv("GPUSONAR_PASSIVE_BACKEND", raising=False)
    host = np.asarray(_passive_record().samples.array)
    monkeypatch.setenv("GPUSONAR_PASSIVE_BACKEND", "metal_emulation")
    emu = np.asarray(_passive_record().samples.array)
    err = _rel_err(emu, host)
    print(f"PASSIVE flank_passive_moving_ships: max |metal - host| / peak = {err:.3g}")
    assert err <= 2e-6


K120 = 2.0 * np.pi * 120e3 / 1500.0
K850 = 2.0 * np.pi * 850e3 / 1500.0
FAR = np.array([4000.0, -2500.0, 60.0])     # the same geometry 4.7 km from the world origin

MESH_CASES = [
    ("box_po", lambda: mt.MeshShape(mt.TriangleMesh.box(2.0, 1.0, 0.6), sbr_bounces=1),
     np.array([-6.0, 3.0, -2.0]), np.array([-5.8, 3.1, -2.0]), K120),
    ("dihedral_2bounce", lambda: mt.MeshShape(mt.TriangleMesh.dihedral(0.45, 0.35), sbr_bounces=2, sbr_max_edge_m=0.03),
     np.array([18.0, 3.2, -1.5]), np.array([18.0, 3.2, -1.5]), K120),
    ("trihedral_3bounce_bistatic", lambda: mt.MeshShape(mt.TriangleMesh.trihedral(0.40), sbr_bounces=3, sbr_subdivisions=3),
     np.array([22.0, 2.5, -3.0]), np.array([22.0, 2.1, -2.8]), K120),
    ("ship_hull_3bounce", lambda: mt.MeshShape(mt.TriangleMesh.ship_hull().subdivide(0.55), sbr_bounces=3),
     np.array([-4.5, -45.0, -14.0]), np.array([-3.8, -44.6, -13.9]), K120),
    ("dihedral_2bounce_850k", lambda: mt.MeshShape(mt.TriangleMesh.dihedral(0.45, 0.35), sbr_bounces=2, sbr_max_edge_m=0.03),
     np.array([18.0, 3.2, -1.5]), np.array([18.0, 3.2, -1.5]), K850),
]


def _shifted(shape, offset):
    """The shape's mesh moved by `offset` (so the BVH and every coordinate are thousands of metres from the origin)."""
    import dataclasses
    m = shape.mesh
    moved = mt.TriangleMesh(np.asarray(m.vertices) + offset, np.asarray(m.faces), reflection=m.reflection,
                            two_sided=m.two_sided)
    return dataclasses.replace(shape, mesh=moved)


def _mesh_close(host, emu, label):
    (p_h, a_h), (p_e, a_e) = (tuple(map(np.asarray, host)), tuple(map(np.asarray, emu)))
    assert p_h.shape == p_e.shape and a_h.shape == a_e.shape, label
    peak = float(np.max(np.abs(a_h)))
    if peak == 0.0:
        assert np.all(a_e == 0.0), label
        return 0.0, 0.0, 0.0
    diff = np.abs(a_e - a_h) / peak
    bad = diff > 1e-4
    good = ~bad
    worst_good = float(diff[good].max()) if good.any() else 0.0
    pt_err = float(np.max(np.abs(p_e[good] - p_h[good]))) if good.any() else 0.0
    coh = abs(a_e.sum() - a_h.sum()) / np.abs(a_h).sum()
    print(f"MESH {label}: worst amplitude {worst_good:.3g} of peak, {int(bad.sum())} of {len(bad)} edge decisions "
          f"differ, points {pt_err:.3g} m, coherent sum {coh:.3g}")
    assert bad.mean() <= 1e-2, f"{label}: {int(bad.sum())} of {len(bad)} amplitudes differ"
    assert pt_err <= 1e-4, label
    assert coh <= 1e-3, label
    return peak, worst_good, coh


@pytest.mark.parametrize("far", [False, True], ids=["near_origin", "far_from_origin"])
@pytest.mark.parametrize("label,shape_fn,tx,rx,k", MESH_CASES, ids=[c[0] for c in MESH_CASES])
def test_mesh_po_and_sbr_metal_arithmetic_against_the_host(label, shape_fn, tx, rx, k, far):
    shape = shape_fn()
    if far:
        tx, rx = tx + FAR, rx + FAR
        shape = _shifted(shape, FAR)
    bvh = shape.mesh.bvh._get_cpp_bvh()
    t3, r3 = tuple(map(float, tx)), tuple(map(float, rx))
    host = core.sim_mesh_po_evaluate(bvh, t3, r3, k, True)
    emu = core.sim_mesh_po_evaluate(bvh, t3, r3, k, True, metal_arithmetic=True)
    lit = _mesh_close(host, emu, label + (" far" if far else "") + " PO")[0]
    if shape.sbr_bounces >= 2:
        sm = shape.sbr_mesh
        args = (bvh, sm.v0, sm.v1, sm.v2, sm.normals, sm.centroids, sm.reflection, bool(sm.two_sided), t3, r3, k,
                int(shape.sbr_bounces), True)
        host = core.sim_mesh_sbr_evaluate(*args)
        emu = core.sim_mesh_sbr_evaluate(*args, metal_arithmetic=True)
        sbr = _mesh_close(host, emu, label + (" far" if far else "") + " SBR")[0]
        assert sbr > 0.0, f"{label}: no multi-bounce return on the host: the case does not exercise SBR"
        lit += sbr
    assert lit > 0.0


def test_metal_mesh_and_passive_are_refused_without_metal_not_run_on_the_host():
    if core.metal_available():
        pytest.skip("checks the refusal on a build or machine without Metal")
    shape = mt.MeshShape(mt.TriangleMesh.box(2.0, 1.0, 0.6), sbr_bounces=1)
    with pytest.raises(RuntimeError, match="without the Metal backend"):
        core.sim_mesh_po_evaluate(shape.mesh.bvh._get_cpp_bvh(), (-6.0, 3.0, -2.0), (-5.8, 3.1, -2.0), K120, True,
                                  backend=core.Backend.Metal)


def test_metal_pings_select_the_metal_kernels(monkeypatch):
    from gpusonar.sim import sources
    monkeypatch.delenv("GPUSONAR_MESH_BACKEND", raising=False)
    monkeypatch.delenv("GPUSONAR_PASSIVE_BACKEND", raising=False)
    assert mt.resolve_mesh_backend("auto", core.Backend.Metal) == core.Backend.Metal
    assert mt.resolve_mesh_backend("metal", core.Backend.Host) == core.Backend.Metal
    assert mt.resolve_mesh_backend(None, core.Backend.Metal) is None
    assert sources._device_kw(core.Backend.Metal) == {"backend": core.Backend.Metal}
    monkeypatch.setenv("GPUSONAR_PASSIVE_BACKEND", "host")
    assert sources._device_kw(core.Backend.Metal) == {}
    monkeypatch.setenv("GPUSONAR_PASSIVE_BACKEND", "metal_emulation")
    assert sources._device_kw(core.Backend.Host) == {"metal_arithmetic": True}
    monkeypatch.setenv("GPUSONAR_MESH_BACKEND", "metal_emulation")
    assert mt._device_kw() == {"metal_arithmetic": True}


# --- On a Mac (device-gated; never run: there is no Apple GPU here) --------------------------------------------------
# The same comparisons with the Metal device in place of the host emulation, at the same bounds. Run these first on
# the Mac builder (docs/METAL.md, "Mac builder checklist"); a failure here with the emulation tests above passing
# points at the compiler or the device (contraction, math library, atomics), not at the arithmetic.
metal_device = pytest.mark.skipif(not (core.metal_compiled() and core.metal_available()), reason="no Metal device")


@metal_device
@pytest.mark.parametrize("label,shape_fn,tx,rx,k", MESH_CASES, ids=[c[0] for c in MESH_CASES])
def test_mesh_po_and_sbr_on_metal_match_the_host(label, shape_fn, tx, rx, k):
    shape = shape_fn()
    bvh = shape.mesh.bvh._get_cpp_bvh()
    t3, r3 = tuple(map(float, tx)), tuple(map(float, rx))
    host = core.sim_mesh_po_evaluate(bvh, t3, r3, k, True)
    dev = core.sim_mesh_po_evaluate(bvh, t3, r3, k, True, backend=core.Backend.Metal)
    _mesh_close(host, dev, label + " PO on Metal")
    if shape.sbr_bounces >= 2:
        sm = shape.sbr_mesh
        args = (bvh, sm.v0, sm.v1, sm.v2, sm.normals, sm.centroids, sm.reflection, bool(sm.two_sided), t3, r3, k,
                int(shape.sbr_bounces), True)
        _mesh_close(core.sim_mesh_sbr_evaluate(*args), core.sim_mesh_sbr_evaluate(*args, backend=core.Backend.Metal),
                    label + " SBR on Metal")


@metal_device
def test_passive_tones_and_series_on_metal_match_the_host(passive_record):
    rec = passive_record
    p, amp, v = _rays(rec)
    fc, fs = float(rec.samples.center_frequency), float(rec.samples.sample_rate)
    tones = [(fc - 0.11 * fs, 1.0, 2.0, 1e-4), (fc + 0.07 * fs, 1.0, -1.1, 1e-4)]
    ref = core.synthesize_passive_tones(rec, p, amp, v, tones, time_zero=3600.0)
    dev = core.synthesize_passive_tones(rec, p, amp, v, tones, time_zero=3600.0, backend=core.Backend.Metal)
    err = _rel_err(dev, ref)
    print(f"PASSIVE tones on Metal: max |metal - host| / peak = {err:.3g}")
    assert err <= 2e-6
    n = int((float(rec.samples.n_samples) / fs + 14.0) * fs)
    series = np.random.default_rng(3).normal(size=n) + 0j
    args = (rec, p, amp, v, series, fs, float(rec.samples.start_time) - 12.0, fc)
    err = _rel_err(core.synthesize_passive_stream(*args, backend=core.Backend.Metal), core.synthesize_passive_stream(*args))
    print(f"PASSIVE series on Metal: max |metal - host| / peak = {err:.3g}")
    assert err <= 2e-6


@metal_device
def test_convolution_seabed_on_metal_matches_the_host():
    from gpusonar.sim import fast_seabed, simulator
    from gpusonar.sim.scene import build_scene
    from test_conv_seabed_device import _small_cfg
    cfg = _small_cfg()
    scene = build_scene(copy.deepcopy(cfg["scene"]), np.random.default_rng(0))
    records = simulator.run_scenario(copy.deepcopy(cfg), engine="cpp").records
    prov = simulator.make_provider("free_field", 1500.0)
    for rec in records:
        kw = dict(tx_position=np.array(rec.tx_position()), rx_reference=rec.rx_positions().mean(axis=0),
                  absorption=(300.0e+3, 360.0e+3, list(np.linspace(0.07, 0.11, 16))), beam_floor_db=None, engine="cpp")
        host = fast_seabed.add_fast_beds(rec, scene, prov, backend=core.Backend.Host, **kw)
        dev = fast_seabed.add_fast_beds(rec, scene, prov, backend=core.Backend.Metal, **kw)
        err = _rel_err(dev, host)
        print(f"CONVMETAL: max |metal - host| / peak = {err:.3g}")
        assert err <= 1e-4
