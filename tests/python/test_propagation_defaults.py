"""Two defaults that were silently wrong (audit S-1, S-3/M-2): a bottom now needs a description (no made-up reflection
coefficient), and the number of bounces or arrivals left to the provider follows an energy criterion with a cap that
is reported when it cuts (D-104, D-105)."""

import warnings

import numpy as np
import pytest

from gpusonar.sim.bellhop import Arrivals, BellhopProvider, OceanEnvironment
from gpusonar.sim.propagation import ImageSourceProvider, rayleigh_reflection
from gpusonar.sim.simulator import run_scenario

C = 1500.0
SRC = np.array([0.0, 0.0, 30.0])
PTS = np.array([[0.0, 1000.0, 50.0], [0.0, 3000.0, 20.0], [0.0, 300.0, 80.0]])
SAND = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}


def test_a_bottom_needs_a_description():
    with pytest.raises(ValueError, match="no description"):
        ImageSourceProvider(C, bottom_z=100.0, max_order=1)
    ImageSourceProvider(C, bottom_z=100.0, max_order=1, bottom_coefficient=0.5)          # an explicit constant still works
    ImageSourceProvider(C, bottom_z=100.0, max_order=1, bottom=SAND)
    ImageSourceProvider(C, max_order=1)                                                  # no bottom: nothing to describe
    with pytest.raises(ValueError, match="wall needs"):
        ImageSourceProvider(C, max_order=1, walls=[{"axis": 0, "position": 400.0}])
    base = {"name": "t", "sonar": "flank_32", "fidelity": "image_source", "sonar_overrides": {"receive": {"window": {"range": [950.0, 1050.0]}}},
            "platform": {"position": [0, 0, 30.0]}, "pings": {"count": 1},
            "scene": [{"type": "points", "positions": [[0.0, 1000.0, 50.0]], "target_strength_db": 10.0}], "receiver": {"adc": False}}
    with pytest.raises(ValueError, match="no description"):
        run_scenario({**base, "environment": {"water_depth_m": 100.0}, "propagation": {"max_order": 1}})


@pytest.mark.parametrize("engine", ["cpp", "numpy"])
def test_the_default_bottom_is_the_rayleigh_reflection_of_the_environments_sediment(engine):
    from gpusonar import environment
    from gpusonar.sim import bottom as bottom_model
    from gpusonar.sim.propagation import make_provider
    cfg = environment.apply_to_scenario({"fidelity": "image_source", "propagation": {"max_order": 1}},
                                        environment.resolve({"water_depth_m": 100.0, "bottom": "medium_sand", "sound_speed_m_s": C}, strict=True))
    assert cfg["propagation"] == {"max_order": 1, "bottom_z": 100.0, "bottom": {"sediment": "medium_sand"}}
    provider = make_provider("image_source", C, cfg["propagation"])
    provider.engine = engine
    rays = provider.eigenrays(SRC, PTS)
    half = bottom_model.fluid_halfspace("medium_sand", C)
    one_bottom = (rays.n_bottom == 1) & (rays.n_surface == 0)
    for i in range(len(PTS)):
        j = int(np.flatnonzero(one_bottom[i])[0])
        r = C * rays.delay[i, j]
        grazing = np.arcsin(abs(rays.launch[i, j, 2]))
        assert rays.amplitude[i, j] * r == pytest.approx(complex(rayleigh_reflection(grazing, C, **half)), rel=1e-6)
    assert abs(rays.amplitude[1, int(np.flatnonzero(one_bottom[1])[0])]) * C * rays.delay[1, int(np.flatnonzero(one_bottom[1])[0])] > 0.9      # below the critical angle


@pytest.mark.parametrize("engine", ["cpp", "numpy"])
def test_bounce_order_follows_the_energy_criterion(engine):
    # 14 dB a bottom bounce: orders are kept while an arrival within 20 dB of the strongest exists
    lossy = ImageSourceProvider(C, bottom_z=100.0, bottom_coefficient=0.2, engine=engine)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rays = lossy.eigenrays(SRC, PTS)
    assert lossy.truncation is None
    full = ImageSourceProvider(C, bottom_z=100.0, bottom_coefficient=0.2, max_order=9, engine="numpy").eigenrays(SRC, PTS)
    rel = np.abs(full.amplitude) / np.abs(full.amplitude).max(axis=1, keepdims=True)
    bounces = (full.n_surface + full.n_bottom)[0]
    want = max(int(n) for n in np.unique(bounces) if rel[:, bounces == n].max() >= 0.1)
    assert lossy.order_used == want and 2 <= want <= 4
    assert (rays.n_surface + rays.n_bottom).max() == want
    # everything left out is below the floor; everything kept is the same ray as in the long series
    left = np.abs(full.amplitude)[:, bounces > want] / np.abs(full.amplitude).max(axis=1, keepdims=True)
    assert left.max() < 0.1
    energy = lambda e: np.sum(np.abs(e.amplitude) ** 2, axis=1)                  # noqa: E731
    assert np.all(energy(rays) / energy(full) > 0.985)
    # a stated order is honoured, silently
    two = ImageSourceProvider(C, bottom_z=100.0, bottom_coefficient=0.2, max_order=1, engine=engine)
    assert (two.eigenrays(SRC, PTS).n_surface + two.eigenrays(SRC, PTS).n_bottom).max() == 1 and two.order_used == 1
    # a tighter floor keeps fewer, a looser one more
    orders = [ImageSourceProvider(C, bottom_z=100.0, bottom_coefficient=0.2, engine=engine, arrival_floor_db=f) for f in (6.0, 40.0)]
    for p in orders:
        p.eigenrays(SRC, PTS)
    assert orders[0].order_used < want < orders[1].order_used


def test_a_lossless_duct_hits_the_cap_and_says_so():
    duct = ImageSourceProvider(C, bottom_z=100.0, bottom_coefficient=1.0, max_order_cap=5)
    with pytest.warns(RuntimeWarning, match="cut at the cap of 5 bounces"):
        rays = duct.eigenrays(SRC, PTS)
    assert duct.order_used == 5 and (rays.n_surface + rays.n_bottom).max() == 5
    assert duct.truncation["order"] == 5 and -20.0 < duct.truncation["left_out_db"] < 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        duct.eigenrays(SRC, PTS)                                                 # once per provider
    both = [ImageSourceProvider(C, bottom_z=100.0, bottom=SAND, engine=e) for e in ("cpp", "numpy")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = (p.eigenrays(SRC, PTS) for p in both)
    assert both[0].order_used == both[1].order_used and a.delay.shape == b.delay.shape and np.allclose(a.amplitude, b.amplitude, rtol=1e-9, atol=1e-15)


def _fake(provider, amplitudes):
    """Arrivals of the given amplitudes at every grid node (no Bellhop needed)."""
    arr = Arrivals(provider.frequency, provider.depths, provider.ranges)
    n = len(amplitudes)
    cell = lambda v: [[np.array(v, dtype=float if not np.iscomplexobj(v) else complex) for _ in provider.ranges] for _ in provider.depths]     # noqa: E731
    arr.amplitude = cell(np.asarray(amplitudes, dtype=complex))
    arr.delay = cell(0.7 + 0.01 * np.arange(n))
    arr.launch_angle = cell(np.linspace(-0.2, 0.2, n))
    arr.arrival_angle = cell(np.linspace(-0.2, 0.2, n))
    arr.n_surface = [[np.arange(n) % 3 for _ in provider.ranges] for _ in provider.depths]
    arr.n_bottom = [[np.arange(n) % 2 for _ in provider.ranges] for _ in provider.depths]
    provider._cache[round(float(SRC[2]), 2)] = arr
    return provider


def test_arrivals_kept_follow_the_energy_criterion():
    ocean = OceanEnvironment(depth=100.0, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    amps = 1e-3 * 10.0 ** (-np.arange(30) * 2.0 / 20.0)                      # 2 dB apart: 11 lie within 20 dB of the strongest
    auto = _fake(BellhopProvider(ocean, 5000.0, 3200.0, range_step=100.0, depth_step=10.0), amps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rays = auto.eigenrays(SRC, PTS)
    assert auto.arrivals_used == 11 and rays.valid.sum(axis=1).tolist() == [11, 11, 11] and auto.truncation is None
    assert auto.dropped_energy == pytest.approx(np.sum(amps[11:] ** 2) / np.sum(amps ** 2)) and auto.dropped_energy < 0.01
    eight = _fake(BellhopProvider(ocean, 5000.0, 3200.0, range_step=100.0, depth_step=10.0, max_arrivals=8), amps)       # stated: honoured
    assert eight.eigenrays(SRC, PTS).valid.sum(axis=1).tolist() == [8, 8, 8] and eight.dropped_energy == pytest.approx(np.sum(amps[8:] ** 2) / np.sum(amps ** 2))
    capped = _fake(BellhopProvider(ocean, 5000.0, 3200.0, range_step=100.0, depth_step=10.0, max_arrivals_cap=6), amps)
    with pytest.warns(RuntimeWarning, match="cut at the cap of 6 per point"):
        rays = capped.eigenrays(SRC, PTS)
    assert rays.valid.sum(axis=1).tolist() == [6, 6, 6] and capped.truncation["dropped_energy"] == pytest.approx(np.sum(amps[6:] ** 2) / np.sum(amps ** 2))


def test_the_arrival_cap_default_is_64_on_every_eigenray_provider():
    """One constant for the arrival cap (sonar-emsw): the default of the Bellhop provider, our own tracer on both engines
    (the cap is applied in the shared Python lookup) and Bellhop3D. 64: 128 was measured and the owner kept 64
    (2026-12-09). A stated cap keeps its value."""
    import inspect
    from gpusonar.sim import bellhop, bellhop3d
    from gpusonar.sim.own_rays import make_eigenray_provider
    assert bellhop.DEFAULT_MAX_ARRIVALS_CAP == 64
    assert inspect.signature(BellhopProvider.__init__).parameters["max_arrivals_cap"].default is bellhop.DEFAULT_MAX_ARRIVALS_CAP
    assert inspect.signature(bellhop3d.Bellhop3DProvider.__init__).parameters["max_arrivals_cap"].default is bellhop.DEFAULT_MAX_ARRIVALS_CAP
    ocean = OceanEnvironment(depth=100.0, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    for engine in ("numpy", "cpp"):
        assert make_eigenray_provider(ocean, {"frequency": 5000.0, "max_range": 3200.0}, engine=engine).max_arrivals_cap == 64
        assert make_eigenray_provider(ocean, {"frequency": 5000.0, "max_range": 3200.0, "max_arrivals_cap": 128},
                                      engine=engine).max_arrivals_cap == 128      # a stated cap keeps its value


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_more_than_64_significant_arrivals_are_cut_by_the_default_and_kept_by_a_stated_cap(engine):
    """100 arrivals 0.15 dB apart all lie within 20 dB of the strongest: the default cap cuts them at 64 with a warning;
    a stated `max_arrivals_cap: 128` keeps them all, silently. Same on both engines' providers."""
    from gpusonar.sim.own_rays import make_eigenray_provider
    ocean = OceanEnvironment(depth=100.0, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    amps = 1e-3 * 10.0 ** (-np.arange(100) * 0.15 / 20.0)
    grid = {"frequency": 5000.0, "max_range": 3200.0, "range_step": 100.0, "depth_step": 10.0}
    default = _fake(make_eigenray_provider(ocean, grid, engine=engine), amps)
    with pytest.warns(RuntimeWarning, match="cut at the cap of 64 per point"):
        assert default.eigenrays(SRC, PTS).valid.sum(axis=1).tolist() == [64, 64, 64]
    wide = _fake(make_eigenray_provider(ocean, dict(grid, max_arrivals_cap=128), engine=engine), amps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rays = wide.eigenrays(SRC, PTS)
    assert wide.arrivals_used == 100 and rays.valid.sum(axis=1).tolist() == [100, 100, 100] and wide.truncation is None


def _gravel_target_rays(engine, cap=None):
    """flank_env_gravel_30m's eigenray provider (our tracer) from the array to its ship (hard bottom, 30 m: about 126
    arrivals within 20 dB at 3 km)."""
    from gpusonar import acoustics, environment as site
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.propagation import make_provider
    from gpusonar.sonar import SonarModel
    cfg = acoustics.resolve_sea_state(load_scenario_config("flank_env_gravel_30m", expand=False))
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = site.apply_to_scenario(cfg, env, SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")))
    opts = dict(cfg["propagation"], **({} if cap is None else {"max_arrivals_cap": cap}))
    prov = make_provider("eigenray", env["sound_speed"], opts, engine=engine)
    ship = np.array([p for item in cfg["scene"] for p in item.get("positions", [])], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return prov, prov.eigenrays(np.asarray(cfg["platform"]["position"], dtype=float), ship)


def test_a_hard_shallow_bottom_is_cut_at_64_and_a_stated_128_keeps_more_on_both_engines():
    """flank_env_gravel_30m reaches the default cap at its ship (64, with energy left out); a stated cap of 128 keeps
    more, and the two engines' tracers agree on what is kept at either cap (sonar-emsw: measured +0.74 dB one-way)."""
    prov, at64 = _gravel_target_rays("cpp")
    assert prov.max_arrivals_cap == 64 and prov.arrivals_used == 64 and prov.truncation["dropped_energy"] > 0.1
    out = {}
    for engine in ("cpp", "numpy"):
        prov, rays = _gravel_target_rays(engine, cap=128)
        assert prov.arrivals_used > 64
        out[engine] = (prov.arrivals_used, rays)
    (ka, a), (kb, b) = out["cpp"], out["numpy"]
    assert ka == kb and np.array_equal(a.valid, b.valid)
    ea, eb = (np.sum(np.abs(r.amplitude) ** 2, axis=1) for r in (a, b))
    assert np.allclose(ea, eb, rtol=1e-6)
    assert np.all(10.0 * np.log10(ea / np.sum(np.abs(at64.amplitude) ** 2, axis=1)) > 0.5)


# --- the selection ranks by what each arrival will carry (the owner 2026-12-09, sonar-emsw) -----------------------------

WIND, GRAZE = 15.0, 0.3            # m/s; the fake arrivals' launch angle (rad): grazing at the surface about 0.3 rad


def _surface_factor(f=5000.0, c=C):
    from gpusonar import acoustics
    return float(abs(acoustics.surface_coherent_reflection(np.array([GRAZE]), WIND, f, c)[0]))


def _windy(provider, amplitudes, n_surface):
    """_fake's arrivals with the given surface-bounce counts and every launch at GRAZE (an isovelocity ocean: the
    grazing angle at the surface is the launch angle)."""
    prov = _fake(provider, amplitudes)
    arr = prov._cache[round(float(SRC[2]), 2)]
    ns = np.asarray(n_surface, dtype=int)
    arr.n_surface = [[ns.copy() for _ in prov.ranges] for _ in prov.depths]
    arr.launch_angle = [[np.full(len(ns), GRAZE) for _ in prov.ranges] for _ in prov.depths]
    return prov


def _own(engine, **kw):
    from gpusonar.sim.own_rays import make_eigenray_provider
    ocean = OceanEnvironment(depth=100.0, sound_speed=C, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    return make_eigenray_provider(ocean, dict({"frequency": 5000.0, "max_range": 3200.0, "range_step": 100.0, "depth_step": 10.0}, **kw),
                                  engine=engine)


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_a_windy_scene_keeps_the_strongest_arrivals_after_the_wind_loss(engine):
    """80 arrivals of one flat-surface amplitude, 10 without a surface bounce and 70 with six: the wind takes the six-bounce
    ones more than 20 dB down, so the floor keeps the 10 that carry the energy, silently. Ranked by the flat amplitudes
    (before sonar-emsw) the stated cap of 64 was reached, with a warning, and 54 of the 64 kept were nearly empty."""
    r6 = _surface_factor() ** 6
    assert r6 < 0.05                                                                          # the premise: > 26 dB down
    ns = np.r_[np.zeros(10, dtype=int), np.full(70, 6)]
    prov = _windy(_own(engine, wind_speed=WIND, max_arrivals_cap=64), np.full(80, 1e-3), ns)
    prov.rank_after_loss = True                                            # opt-in while sonar-emsw is paused
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rays = prov.eigenrays(SRC, PTS)
    assert prov.arrivals_used == 10 and prov.truncation is None
    assert rays.valid.sum(axis=1).tolist() == [10, 10, 10] and not rays.n_surface[rays.valid].any()
    assert prov.dropped_energy == pytest.approx(70 * r6 ** 2 / (10 + 70 * r6 ** 2))


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_a_strong_arrival_the_wind_empties_no_longer_hides_the_rest(engine):
    """The flat-surface strongest arrival has six surface bounces; 30 arrivals 26 dB below it have none. By the flat
    amplitudes the floor kept the one; after the wind it is the weak one and the 30 are the field: they are all kept
    (and the emptied one too when it lies within 20 dB of them)."""
    ns = np.r_[[6], np.zeros(30, dtype=int)]
    field = 1e-3 * 10 ** (-26.0 / 20.0)
    amps = np.r_[[1e-3], np.full(30, field)]
    prov = _windy(_own(engine, wind_speed=WIND), amps, ns)
    prov.rank_after_loss = True
    rays = prov.eigenrays(SRC, PTS)
    want = 30 + int(1e-3 * _surface_factor() ** 6 >= 0.1 * field)
    assert prov.arrivals_used == want and rays.valid.sum(axis=1).tolist() == [want] * 3
    assert np.sum(rays.n_surface[0][rays.valid[0]] == 0) == 30
    assert abs(rays.amplitude[0, 0]) == pytest.approx(field)                                  # strongest first, after the loss


def test_the_selection_after_loss_is_off_by_default():
    """Opt-in while sonar-emsw is paused: by default the count follows the flat-surface amplitudes, as before."""
    ns = np.r_[np.zeros(10, dtype=int), np.full(70, 6)]
    prov = _windy(_own("numpy", wind_speed=WIND, max_arrivals_cap=64), np.full(80, 1e-3), ns)
    assert prov.rank_after_loss is False
    with pytest.warns(RuntimeWarning, match="cut at the cap of 64"):
        prov.eigenrays(SRC, PTS)
    assert prov.arrivals_used == 64


def test_without_wind_the_selection_is_unchanged():
    """No wind and no absorption: the floor, the cap and the order are those of the flat-surface amplitudes, as before."""
    amps = 1e-3 * 10.0 ** (-np.arange(100) * 0.3 / 20.0)
    ns = np.arange(100) % 4
    for engine in ("numpy", "cpp"):
        prov = _windy(_own(engine, max_arrivals_cap=40), amps, ns)
        with pytest.warns(RuntimeWarning, match="cut at the cap of 40"):
            rays = prov.eigenrays(SRC, PTS)
        assert prov.arrivals_used == 40 and np.array_equal(np.abs(rays.amplitude[0]), amps[:40])
        assert prov.truncation["dropped_energy"] == pytest.approx(np.sum(amps[40:] ** 2) / np.sum(amps ** 2))


def test_the_time_spread_bubble_absorption_ranks_the_arrivals_and_leaves_their_amplitudes():
    """A wrapper that absorbs at the surface bounces (the time-spread surface's bubble loss) tells the lookup, which
    ranks by it (sonar-emsw); the amplitudes it returns are still the lookup's own (the wrapper applies the loss)."""
    from gpusonar.sim.timespread import BubbleIntensity
    ns = np.r_[np.zeros(5, dtype=int), np.full(20, 2)]
    prov = _windy(_own("numpy"), np.full(25, 1e-3), ns)
    prov.selection_surface_intensity = BubbleIntensity([0.0, np.pi / 2], [15.0, 15.0])        # 15 dB a bounce: 30 dB for two
    prov.rank_after_loss = True
    rays = prov.eigenrays(SRC, PTS)
    assert prov.arrivals_used == 5 and not rays.n_surface[rays.valid].any()
    assert np.allclose(np.abs(rays.amplitude[rays.valid]), 1e-3)


def test_the_time_spread_wrapper_hands_its_bubble_absorption_to_the_lookup():
    from gpusonar.sim import timespread
    prov = _own("numpy")
    timespread.wrap(prov, {"surface": {"wind_speed": 10.0, "bubble_loss_db": 3.0}}, frequency=5000.0)
    assert prov.selection_surface_intensity is not None
    assert prov.selection_surface_intensity(np.array([0.2]))[0] == pytest.approx(10 ** -0.3)
    plain = _own("numpy")
    timespread.wrap(plain, {"surface": {"wind_speed": 10.0}}, frequency=5000.0)
    assert plain.selection_surface_intensity is None


def test_the_3d_provider_ranks_after_the_wind_loss_too(monkeypatch):
    """Bellhop3DProvider's copy of the rule: with wind, a node's arrivals emptied by the surface are not kept by the floor."""
    from gpusonar.sim import bellhop3d
    r6 = _surface_factor() ** 6
    assert r6 < 0.05

    def stand_in(self, key, it, iz, ir):
        cache = self._cache.setdefault(key, {})
        n = 40
        ns = np.r_[np.zeros(8, dtype=int), np.full(n - 8, 6)]
        for a, b, r_i in zip(it, iz, ir):
            cache[(int(a), int(b), int(r_i))] = bellhop3d.Merged(
                np.full(n, 1e-3, dtype=complex), 0.7 + 0.001 * np.arange(n), np.full(n, GRAZE), np.zeros(n),
                np.full(n, GRAZE), np.zeros(n), ns, np.zeros(n, dtype=int), np.ones(n, dtype=int))

    monkeypatch.setattr(bellhop3d.Bellhop3DProvider, "_trace", stand_in)
    ocean = OceanEnvironment(depth=100.0, sound_speed=C, bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)
    windy = bellhop3d.Bellhop3DProvider(ocean, 5000.0, 3200.0, wind_speed=WIND, range_step=100.0, depth_step=10.0)
    windy.rank_after_loss = True
    rays = windy.eigenrays(SRC, PTS)
    assert windy.arrivals_used == 8 and not rays.n_surface[rays.valid].any()
    calm = bellhop3d.Bellhop3DProvider(ocean, 5000.0, 3200.0, range_step=100.0, depth_step=10.0)
    assert calm.eigenrays(SRC, PTS).valid.sum(axis=1).tolist() == [40, 40, 40] and calm.arrivals_used == 40
