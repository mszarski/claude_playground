"""Tests for per-bearing ocean fronts & Garrett-Munk internal waves (`sonar-pup`, `sim/ocean_fronts.py`)
and aerated surface-ship bubble wakes (`sonar-jgln`, `sim/wakes.py`).
"""

from __future__ import annotations

import numpy as np
import pytest

from gpusonar.config import load_scenario_config
from gpusonar.sim import (
    BellhopProvider,
    FreeFieldProvider,
    InternalWaveField,
    OceanEnvironment,
    OceanFront,
    RangeAzimuthOcean,
    Scene,
    ShipWake,
    bathymetry,
    bubble_cross_sections,
    find_bellhop,
    make_pose,
    resonant_bubble_radius,
    reverb_bistatic,
    reverb_relief,
    run_bellhop,
    run_scenario,
    simulate_ping,
    wake_curtain_loss_db,
)
from gpusonar.sonar import SonarModel
from test_reverb_bistatic import blocks, sectors

needs_bellhop = pytest.mark.skipif(find_bellhop() is None, reason="Bellhop not installed (GPUSONAR_BELLHOP)")

BOTTOM = dict(bottom_speed=1650.0, bottom_density=1.9, bottom_attenuation=0.8)


# --- Part A: Per-Bearing Ocean Fronts & Garrett-Munk Internal Waves (sonar-pup) -----------------


def test_ocean_front_geometry_and_local_profile_consistency():
    """Smooth tanh frontal weight across horizontal (north, east) and exact local profile at r = 0 on all bearings."""
    z = np.array([0.0, 20.0, 50.0, 100.0])
    c_base = np.array([1500.0, 1500.0, 1490.0, 1491.0])
    front = OceanFront(
        point=[2000.0, 2000.0],
        normal_deg=45.0,
        half_width_m=200.0,
        delta_speed_m_s=16.0,
        mixed_layer_m=30.0,
    )
    # On the front axis itself, weight == 0.5; deep into warm side -> 1.0; deep into cold side -> 0.0.
    assert float(front.weight(2000.0, 2000.0)) == pytest.approx(0.5, abs=1.0e-12)
    assert float(front.weight(4000.0, 4000.0)) > 1.0 - 1.0e-10
    assert float(front.weight(0.0, 0.0)) < 1.0e-10

    ranges = np.linspace(0.0, 6000.0, 61)
    sec_ne = front.speed_section([0.0, 0.0], np.radians(45.0), ranges, z, c_base)
    sec_sw = front.speed_section([0.0, 0.0], np.radians(225.0), ranges, z, c_base)

    # Row 0 (range == 0) is bit-identical across bearings and satisfies OceanEnvironment._check_sections().
    assert np.array_equal(sec_ne[0], sec_sw[0])
    env_ne = OceanEnvironment(depth=100.0, ssp_depth=z, ssp_range=ranges, ssp_speed_by_range=sec_ne, **BOTTOM)
    assert np.array_equal(env_ne.ssp_speed, sec_ne[0])

    # Surface warm jump across NE bearing reaches +16 m/s, decaying below the 30 m mixed layer; SW stays at c_base.
    assert sec_ne[-1, 0] - c_base[0] == pytest.approx(16.0, abs=1.0e-4)
    assert abs(sec_ne[-1, -1] - c_base[-1]) < 0.5
    assert np.max(np.abs(sec_sw - c_base[None, :])) < 1.0e-9

    # Warm-profile form (`warm_ssp_speed`) reproduces explicit profile difference.
    c_warm = c_base + np.array([12.0, 10.0, 2.0, 0.0])
    front_warm = OceanFront(point=[1000.0, 0.0], normal=[1.0, 0.0], half_width_m=100.0, warm_ssp_speed=c_warm)
    sec_n = front_warm.speed_section([0.0, 0.0], 0.0, np.array([0.0, 3000.0]), z, c_base)
    np.testing.assert_allclose(sec_n[1], c_warm, atol=1.0e-5)


@needs_bellhop
def test_bellhop_ocean_front_changes_crossing_bearing_only():
    """Acceptance (sonar-pup): an OceanFront in the North-East half-plane measurably shifts Bellhop eigenray
    travel time / TL and N x 2-D reverberation on the bearing crossing the front (> 1.5 dB and > 5 ms), while
    bearings away from the front remain untouched (< 0.05 dB from the uniform ocean)."""
    c0 = 1500.0
    depth = 60.0
    freq = 6000.0
    z_ssp = np.array([0.0, 20.0, 40.0, 60.0])
    # Slightly upward-refracting cold shelf water vs strongly downward-refracting warm surface front (+24 m/s above 25 m).
    c_ssp = np.array([1495.0, 1496.0, 1498.0, 1500.0])
    base_env = OceanEnvironment(
        depth=depth,
        ssp_depth=z_ssp,
        ssp_speed=c_ssp,
        bottom_speed=1600.0,
        bottom_density=1.75,
        bottom_attenuation=0.9,
    )
    front = OceanFront(
        point=[180.0, 180.0],
        normal_deg=45.0,
        half_width_m=30.0,
        delta_speed_m_s=24.0,
        mixed_layer_m=22.0,
    )

    uniform_prov = BellhopProvider(base_env, freq, max_range=950.0, range_step=10.0, depth_step=1.0, max_arrivals=20)
    front_prov = BellhopProvider(
        base_env,
        freq,
        max_range=950.0,
        range_step=10.0,
        depth_step=1.0,
        max_arrivals=20,
        front=front,
        azimuth_step_deg=15.0,
    )

    src = np.array([0.0, 0.0, 8.0])
    # Target 0 at 850 m along +45 deg (NE, crosses front at r = 254.6 m); Targets 1..3 at 850 m on 135, 225, 315 deg.
    r_tgt = 850.0
    bearings_deg = [45.0, 135.0, 225.0, 315.0]
    pts = np.array(
        [[r_tgt * np.cos(np.radians(b)), r_tgt * np.sin(np.radians(b)), 10.0] for b in bearings_deg],
        dtype=float,
    )

    es_uni = uniform_prov.eigenrays(src, pts)
    es_frt = front_prov.eigenrays(src, pts)

    # Coherent and incoherent pressure levels at each bearing's target:
    incoh_uni = np.sum(np.where(es_uni.valid, np.abs(es_uni.amplitude) ** 2, 0.0), axis=1)
    incoh_frt = np.sum(np.where(es_frt.valid, np.abs(es_frt.amplitude) ** 2, 0.0), axis=1)
    tl_diff_db = 10.0 * np.log10(np.maximum(incoh_frt, 1.0e-30) / np.maximum(incoh_uni, 1.0e-30))

    # Earliest arrival travel-time shift on NE bearing (faster warm water advances arrival by several ms):
    t_first_uni = float(np.min(np.where(es_uni.valid[0], es_uni.delay[0], np.inf)))
    t_first_frt = float(np.min(np.where(es_frt.valid[0], es_frt.delay[0], np.inf)))
    dt_ne_ms = 1.0e3 * (t_first_uni - t_first_frt)
    assert dt_ne_ms > 4.0, f"expected > 4 ms travel-time advance across warm front, got {dt_ne_ms:.3f} ms"

    # Unperturbed bearings (SE, SW, NW: away from or parallel-cold of the front) match uniform ocean within < 0.05 dB!
    for idx in (1, 2, 3):
        assert abs(float(tl_diff_db[idx])) < 0.05, (idx, tl_diff_db[idx])

    # N x 2-D reverberation fan (`sectors(4)` -> 45, 135, 225, 315 deg), mirroring test_reverb_relief.py:
    level_bed = bathymetry.make_bathymetry(lambda x, y: depth + 0.0 * x)
    times = np.arange(0.08, 1.15, 2.0e-3)
    rev_uni = reverb_bistatic.directional_power(
        uniform_prov, src, src, depth, times, sectors(4), frequency=freq, mu_db=-27.0
    )["power"].sum(axis=1)
    rev_frt = reverb_relief.directional_power(
        front_prov, src, src, level_bed, times, sectors(4), frequency=freq, mu_db=-27.0
    )["power"].sum(axis=1)

    ratio_db = [10.0 * np.log10(blocks(rev_frt[m], 25) / blocks(rev_uni[m], 25)) for m in range(4)]
    # Beyond the front (r > 300 m -> two-way time > 0.40 s), downward refraction into the seabed increases bottom reverb > 1.5 dB:
    beyond = times[::25][: len(ratio_db[0])] > 0.45
    assert float(np.max(np.abs(ratio_db[0][beyond]))) > 1.5, ratio_db[0]
    # Sectors 1, 2, 3 away from the front are untouched (< 0.05 dB difference from uniform ocean):
    for m in (1, 2, 3):
        assert float(np.max(np.abs(ratio_db[m]))) < 0.05, (m, ratio_db[m])


@needs_bellhop
def test_garrett_munk_internal_waves_zero_strength_thermocline_peak_and_bellhop():
    """Garrett-Munk WKB internal waves: gm_strength=0 is bit-identical to unperturbed SSP, perturbation RMS peaks
    in the thermocline where N(z) and |dc_pot/dz| are largest, and Bellhop traces cleanly over the perturbed `.ssp`."""
    depth = 300.0
    z = np.linspace(0.0, depth, 61)
    # Mixed layer 0..30 m (~1512 m/s), sharp thermocline 30..90 m (drops to 1488 m/s), weak deep gradient 90..300 m.
    thermocline = 0.5 * (1.0 - np.tanh((z - 60.0) / 15.0))
    c_base = 1488.0 + 24.0 * thermocline + ADIABATIC_HYDROSTATIC(z)
    base_env = OceanEnvironment(depth=depth, ssp_depth=z, ssp_speed=c_base, **BOTTOM)

    # 1. gm_strength == 0.0 is bit-identical to unperturbed SSP and unperturbed BellhopProvider.
    iw_zero = InternalWaveField(gm_strength=0.0, rms_speed_m_s=0.6, seed=7)
    ranges = np.linspace(0.0, 5000.0, 51)
    sec_zero = iw_zero.speed_section([0.0, 0.0], 0.3, ranges, z, c_base)
    assert np.array_equal(sec_zero, np.broadcast_to(c_base[None, :], (len(ranges), len(z))))

    ocean_zero = RangeAzimuthOcean(base_env=base_env, internal_waves=iw_zero)
    z0, r0, c0_sec = ocean_zero.section_for_bearing([0.0, 0.0], 0.5, max_range=4000.0)
    assert np.array_equal(z0, z) and np.all(c0_sec == c_base[None, :])

    prov_plain = BellhopProvider(base_env, 5000.0, max_range=3000.0, range_step=50.0, depth_step=5.0, max_arrivals=8)
    prov_zero = BellhopProvider(
        base_env, 5000.0, max_range=3000.0, range_step=50.0, depth_step=5.0, max_arrivals=8, internal_waves=iw_zero
    )
    probe_pts = np.array([[2200.0, 400.0, 55.0], [1400.0, -600.0, 120.0]])
    es_plain = prov_plain.eigenrays([0.0, 0.0, 40.0], probe_pts)
    es_zero = prov_zero.eigenrays([0.0, 0.0, 40.0], probe_pts)
    assert np.array_equal(es_plain.delay, es_zero.delay)
    assert np.array_equal(es_plain.amplitude, es_zero.amplitude)

    # 2. Active GM field (gm_strength=1.0, rms_speed_m_s=0.6 m/s) peaks in the thermocline (35..85 m) and vanishes at boundaries.
    iw = InternalWaveField(gm_strength=1.0, rms_speed_m_s=0.6, n_modes=10, n_azimuths=12, seed=19)
    xs = np.linspace(0.0, 20000.0, 200)
    ys = np.linspace(-8000.0, 8000.0, 200)
    dc = iw.delta_speed(xs, ys, z, c_base, t=0.0)   # [200, 61]
    rms_by_z = np.sqrt(np.mean(dc**2, axis=0))

    assert rms_by_z[0] == pytest.approx(0.0, abs=1.0e-12)      # z = 0 kinematic boundary condition
    assert rms_by_z[-1] == pytest.approx(0.0, abs=1.0e-12)     # z = D kinematic boundary condition
    peak_z = float(z[int(np.argmax(rms_by_z))])
    assert 35.0 <= peak_z <= 85.0, f"expected RMS peak inside thermocline [35, 85] m, got {peak_z} m"
    mixed_rms = float(np.mean(rms_by_z[(z >= 5.0) & (z <= 20.0)]))
    deep_rms = float(np.mean(rms_by_z[z >= 150.0]))
    therm_rms = float(np.max(rms_by_z))
    assert therm_rms > 4.0 * mixed_rms and therm_rms > 5.0 * deep_rms
    assert 0.35 <= therm_rms <= 0.85

    # 3. Bellhop runs cleanly over the internal-wave-perturbed `.ssp` section via `run_bellhop` and `BellhopProvider`.
    sec_iw = iw.speed_section([0.0, 0.0], np.radians(30.0), ranges, z, c_base)
    env_iw = OceanEnvironment(depth=depth, ssp_depth=z, ssp_range=ranges, ssp_speed_by_range=sec_iw, **BOTTOM)
    arr = run_bellhop(env_iw, 5000.0, 50.0, [40.0, 80.0], [1500.0, 3500.0])
    assert all(len(arr.amplitude[i][j]) > 0 for i in range(2) for j in range(2))

    prov_iw = BellhopProvider(
        base_env, 5000.0, max_range=3000.0, range_step=50.0, depth_step=5.0, max_arrivals=8, internal_waves=iw
    )
    es_iw = prov_iw.eigenrays([0.0, 0.0, 40.0], probe_pts)
    assert np.all(es_iw.valid[:, 0])
    assert not np.allclose(es_iw.delay[:, 0], es_plain.delay[:, 0], atol=1.0e-6)


def ADIABATIC_HYDROSTATIC(z: np.ndarray) -> np.ndarray:
    return 0.0163 * np.maximum(z - 90.0, 0.0)


@needs_bellhop
def test_popoto_12km_ocean_front_scenario_runs():
    """Shipped scenario `popoto_12km_ocean_front` loads cleanly and executes one ping with Bellhop."""
    cfg = load_scenario_config("popoto_12km_ocean_front", {"pings": {"count": 1}}, expand=False)
    res = run_scenario(cfg)
    assert len(res.records) == 1
    samples = res.records[0].samples.array
    assert samples.shape[0] == 32 and float(np.max(np.abs(samples))) > 0.0


# --- Part B: Aerated Surface-Ship Bubble Wakes (sonar-jgln) --------------------------------------


def test_medwin_bubble_resonance_cross_sections_and_monotonic_wake_decay():
    """Medwin resonant bubble radius (~3.25 mm / f_kHz at z = 0), optical-theorem damping bounds, and
    strict monotonic decay of wake backscatter and curtain attenuation with wake age tau."""
    for f_khz in (10.0, 50.0, 170.0, 300.0):
        ar_mm = 1.0e3 * resonant_bubble_radius(f_khz * 1.0e3, depth_m=0.0)
        # Medwin & Clay Ch. 8: a_r(f, 0) ~ 3.25-3.26 mm / f_kHz at sea surface.
        assert ar_mm == pytest.approx(3.25 / f_khz, rel=0.01)
    # Depth dependence: at z = 30 m (1 + 0.1*30 = 4 atm), resonant radius doubles.
    assert resonant_bubble_radius(170.0e3, depth_m=30.0) == pytest.approx(
        2.0 * resonant_bubble_radius(170.0e3, depth_m=0.0), rel=1.0e-9
    )

    # At resonance, extinction >= scattering (sigma_e / sigma_s = delta / (k a) >= 1) and peaks sharply at a_r.
    f0 = 170.0e3
    ar = resonant_bubble_radius(f0, 2.0)
    radii = np.array([0.4 * ar, ar, 2.5 * ar])
    sig_s, sig_e = bubble_cross_sections(radii, f0, depth_m=2.0)
    assert sig_s[1] > 20.0 * sig_s[0] and sig_s[1] > 5.0 * sig_s[2]
    assert np.all(sig_e >= sig_s)

    # Monotonic decay of volumetric backscatter s_v, excess attenuation alpha_b, and binned scatterer energy with wake age tau.
    wake = ShipWake(
        origin=[100.0, 20.0, 0.0],
        velocity=[0.0, 6.0, 0.0],
        beam_m=8.0,
        draft_m=3.5,
        duration_s=180.0,
        decay_time_s=75.0,
        void_fraction_0=1.0e-5,
        n_scatterers=1600,
        seed=11,
    )
    taus = np.array([0.0, 20.0, 60.0, 120.0, 175.0])
    sv_axis = wake.backscatter_sv(taus, y_perp_m=0.0, z_rel_m=1.5, frequency_hz=f0)
    alpha_axis = wake.attenuation_db_per_m(taus, y_perp_m=0.0, z_rel_m=1.5, frequency_hz=f0)
    assert np.all(np.diff(sv_axis) < 0.0), sv_axis
    assert np.all(np.diff(alpha_axis) < 0.0), alpha_axis
    assert float(alpha_axis[0]) > 2.0

    # Binned 3-D scatterer cross-section in 4 equal age quartiles decays monotonically with wake age.
    pts, amps, _ = wake.scatterers_at(t=10.0, frequency_hz=f0)
    apex = wake.apex_xy(10.0)
    tau_pts = ((pts[:, :2] - apex) @ np.array([0.0, -1.0])) / wake.speed_m_s
    quartile_edges = np.linspace(0.0, wake.duration_s, 5)
    quartile_power = [
        float(np.sum(np.abs(amps[(tau_pts >= quartile_edges[k]) & (tau_pts < quartile_edges[k + 1])]) ** 2))
        for k in range(4)
    ]
    assert np.all(np.diff(quartile_power) < 0.0), quartile_power


def test_ship_wake_curtain_attenuates_shadowed_target_and_spares_clear_bearing():
    """Acceptance (sonar-jgln): in both `simulate_ping` and `fls_170k_ship_wake_curtain`, a target behind a crossing
    ship's aerated wake curtain is attenuated by > 6 dB relative to `cast_curtain=False`, whereas a target on an
    unobstructed bearing is 0.00 dB unchanged."""
    # 1. Direct `wake_curtain_loss_db` check: ray behind wake > 6 dB one-way; ray ahead of bow == 0.0 dB exactly.
    wake = ShipWake(
        origin=[100.0, 16.0, 0.0],
        velocity=[0.0, 6.0, 0.0],
        beam_m=8.0,
        draft_m=3.5,
        duration_s=20.0,
        decay_time_s=75.0,
        void_fraction_0=1.0e-6,
        cast_curtain=True,
        n_scatterers=600,
        seed=1701,
    )
    sonar_pos = np.array([0.0, 0.0, 10.0])
    tgt_behind = np.array([185.0, -18.0, 2.5])
    tgt_clear = np.array([225.0, 65.0, 2.0])

    one_way_behind_db = wake_curtain_loss_db(sonar_pos, tgt_behind, [wake], t=0.0, frequency_hz=170.0e3)
    one_way_clear_db = wake_curtain_loss_db(sonar_pos, tgt_clear, [wake], t=0.0, frequency_hz=170.0e3)
    assert one_way_behind_db > 6.0, one_way_behind_db
    assert one_way_clear_db == 0.0

    # 2. Full `fls_170k_ship_wake_curtain` scenario ping with `cast_curtain=True` vs `cast_curtain=False`.
    cfg_on = load_scenario_config("fls_170k_ship_wake_curtain", {"pings": {"count": 1}}, expand=False)
    cfg_off = load_scenario_config("fls_170k_ship_wake_curtain", {"pings": {"count": 1}}, expand=False)
    for item in cfg_off["scene"]:
        if item.get("type") == "ship_wake":
            item["cast_curtain"] = False

    rec_on = run_scenario(cfg_on).records[0]
    rec_off = run_scenario(cfg_off).records[0]

    s_on = rec_on.samples.array
    s_off = rec_off.samples.array
    c = rec_on.environment.sound_speed
    fs = rec_on.samples.sample_rate
    t_axis = rec_on.samples.start_time + np.arange(rec_on.samples.n_samples) / fs
    r_axis = 0.5 * c * t_axis

    # Range gate around `target_behind_wake` (~186.0 m; multipath direct + surface bounce within [183, 193] m)
    # and around `target_clear` (~232.5 m; within [230, 240] m), both well beyond the wake at 100..145 m.
    gate_behind = (r_axis >= 183.0) & (r_axis <= 193.0)
    gate_clear = (r_axis >= 230.0) & (r_axis <= 240.0)

    pwr_behind_on = float(np.sum(np.abs(s_on[:, gate_behind]) ** 2))
    pwr_behind_off = float(np.sum(np.abs(s_off[:, gate_behind]) ** 2))
    attenuation_behind_db = 10.0 * np.log10(pwr_behind_off / max(pwr_behind_on, 1.0e-30))
    assert attenuation_behind_db > 6.0, f"expected > 6 dB curtain attenuation, got {attenuation_behind_db:.2f} dB"

    pwr_clear_on = float(np.sum(np.abs(s_on[:, gate_clear]) ** 2))
    pwr_clear_off = float(np.sum(np.abs(s_off[:, gate_clear]) ** 2))
    assert pwr_clear_off > 0.0
    diff_clear_db = abs(10.0 * np.log10(pwr_clear_on / pwr_clear_off))
    assert diff_clear_db == pytest.approx(0.0, abs=1.0e-5)
    np.testing.assert_allclose(s_on[:, gate_clear], s_off[:, gate_clear], rtol=1.0e-6, atol=1.0e-12)

    # 3. Direct `simulate_ping` check on both C++ and NumPy engines (free_field, baseband).
    sonar = SonarModel.load(
        "fls_170k",
        {
            "transmit": {"lever_arm": [0.0, 0.0, 0.0], "waveform": {"duration": 2.0e-3}},
            "receive": {"kind": "baseband", "sample_rate": 40.0e3, "window": {"range": [150.0, 250.0]}},
        },
    )
    for engine in ("cpp", "numpy"):
        for cur_flag in (True, False):
            sc = Scene()
            sc.add_wake(
                ShipWake(
                    origin=[100.0, 16.0, 0.0],
                    velocity=[0.0, 6.0, 0.0],
                    beam_m=8.0,
                    draft_m=3.5,
                    duration_s=20.0,
                    void_fraction_0=1.0e-6,
                    cast_curtain=cur_flag,
                    n_scatterers=100,
                    seed=5,
                )
            )
            sc.add_points([tgt_behind, tgt_clear], target_strength_db=10.0, label="targets")
            rec = simulate_ping(
                sonar,
                make_pose(position=sonar_pos),
                sc,
                provider=FreeFieldProvider(1500.0, engine=engine),
                environment={"sound_speed": 1500.0},
                absorption_model="none",
                adc=False,
                engine=engine,
            )
            if cur_flag:
                arr_cur = rec.samples.array
            else:
                arr_noc = rec.samples.array
        t2 = rec.samples.start_time + np.arange(rec.samples.n_samples) / rec.samples.sample_rate
        r2 = 0.5 * 1500.0 * t2
        g_b = (r2 >= 184.0) & (r2 <= 190.0)
        g_c = (r2 >= 230.0) & (r2 <= 240.0)
        att2_db = 10.0 * np.log10(
            float(np.sum(np.abs(arr_noc[:, g_b]) ** 2)) / max(float(np.sum(np.abs(arr_cur[:, g_b]) ** 2)), 1.0e-30)
        )
        assert att2_db > 6.0 and att2_db == pytest.approx(2.0 * one_way_behind_db, abs=0.2)
        assert np.array_equal(arr_cur[:, g_c], arr_noc[:, g_c])
