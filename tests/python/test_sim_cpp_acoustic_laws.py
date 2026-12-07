"""C++20 vs Python parity gate for coarse seafloor, sea-surface, rough-surface time-spread acoustic laws,
and standalone `ReverbPower` table builder (`RTSIM-5` / `sonar-wn94`, `SIM-CPP-LAWS`).

Sweeps grazing angles `1..88 deg`, bistatic azimuths `0..pi`, frequencies `1 kHz..750 kHz`,
winds `1..15 m/s`, and named sediments across all C++ vs Python functions, asserting:
  - `< 1e-12` relative parity on all analytic seafloor, sea-surface, and time-spread laws,
  - `< 1e-6` relative parity (`< 1e-7` on `kirchhoff_integral`) on Kirchhoff rotated-contour spline laws,
  - `< 1e-12` relative parity on `build_reverb_power`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar import acoustics
from gpusonar.sim import bottom, propagation, reverb, surface, timespread

C = 1500.0
GRAZING_SWEEP = np.radians(np.array([1.0, 3.0, 8.0, 15.0, 25.0, 40.0, 60.0, 75.0, 88.0]))
AZIMUTH_SWEEP = np.linspace(0.0, np.pi, 7)
FREQ_SWEEP = np.array([1.0e3, 4.0e3, 12.0e3, 30.0e3, 68.0e3, 150.0e3, 400.0e3, 750.0e3])
WIND_SWEEP = np.array([1.0, 2.5, 5.0, 7.5, 10.0, 13.0, 15.0])


def _max_rel_err(cpp_vals, py_vals, floor: float = 1e-300) -> float:
    a = np.asarray(cpp_vals, dtype=np.float64)
    b = np.asarray(py_vals, dtype=np.float64)
    assert a.shape == b.shape
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    mask = (np.abs(a) > 0.0) | (np.abs(b) > 0.0)
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(a[mask] - b[mask]) / denom[mask]))


def test_kirchhoff_integral_and_wagner_shadowing_parity():
    b_grid = np.geomspace(1.0e-9, 1.0e6, 400)
    for gamma2 in (2.15, 2.5, 3.0, 3.25, 3.6, 3.9):
        a = 0.5 * gamma2 - 1.0
        cpp_f = core.sim_kirchhoff_integral(b_grid, a)
        py_f = bottom.kirchhoff_integral(b_grid, a)
        assert _max_rel_err(cpp_f, py_f) < 1.0e-7

    for sigma_s in (0.02, 0.08, 0.25):
        g = np.concatenate([[0.0], GRAZING_SWEEP, [0.5 * np.pi]])
        assert _max_rel_err(
            core.sim_wagner_backscatter_shadowing(g, sigma_s),
            bottom.wagner_backscatter_shadowing(g, sigma_s),
        ) < 1.0e-12
        assert _max_rel_err(
            core.sim_wagner_backscatter_shadowing(g, sigma_s, cutoff=2.0),
            bottom.wagner_backscatter_shadowing(g, sigma_s, cutoff=2.0),
        ) < 1.0e-12

        ti = GRAZING_SWEEP[:, None, None]
        ts = GRAZING_SWEEP[None, :, None]
        phi = AZIMUTH_SWEEP[None, None, :]
        assert _max_rel_err(
            core.sim_wagner_bistatic_shadowing(ti, ts, phi, sigma_s),
            bottom.wagner_bistatic_shadowing(ti, ts, phi, sigma_s),
        ) < 1.0e-12


@pytest.mark.parametrize("sediment_name", ["coarse_sand", "medium_sand", "fine_silt", "clay"])
def test_bottom_roughness_and_stockhausen_volume_parity(sediment_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        par = bottom.sediment(sediment_name)

    ti = GRAZING_SWEEP[:, None, None]
    ts = GRAZING_SWEEP[None, :, None]
    phi = AZIMUTH_SWEEP[None, None, :]

    for freq in FREQ_SWEEP:
        # Lambert law
        py_lam = (10.0 ** (-22.0 / 10.0)) * np.sin(ti) * np.sin(ts)
        cpp_lam = core.sim_bottom_strength(
            ti, ts, freq, C, phi=phi, mu_db=-22.0, roughness_model="lambert", volume_model="none"
        )
        assert _max_rel_err(cpp_lam, np.broadcast_to(py_lam, cpp_lam.shape)) < 1.0e-12

        # Analytic perturbation + stockhausen, plus composite (isotropic_2d & book_1d, wagner & none)
        for rmod, tol in (
            ("perturbation", 1.0e-12),
            ("kirchhoff", 1.0e-6),
            ("small_slope", 1.0e-6),
            ("williams_jackson_1998", 1.0e-6),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                py_s = bottom.strength(ti, ts, freq, C, azimuth=phi, roughness_model=rmod, **par)
            cpp_s = core.sim_bottom_strength(ti, ts, freq, C, phi=phi, roughness_model=rmod, **par)
            assert _max_rel_err(cpp_s, py_s) < tol

        # Pure Stockhausen volume (roughness_model="none")
        py_vol = np.broadcast_to(bottom.volume_strength(ti[:, :, 0], ts[:, :, 0], freq, C, **par)[..., None], (len(GRAZING_SWEEP), len(GRAZING_SWEEP), len(AZIMUTH_SWEEP)))
        cpp_vol = core.sim_bottom_strength(ti, ts, freq, C, phi=phi, roughness_model="none", volume_model="stockhausen", **par)
        assert _max_rel_err(cpp_vol, py_vol) < 1.0e-12

    # Composite and combined models across both slope quadratures and shadowing modes
    for freq in (12.0e3, 68.0e3, 300.0e3):
        for slope_avg in ("isotropic_2d", "book_1d"):
            for shad in ("wagner", "none"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    py_comp = bottom.strength(
                        ti, ts, freq, C, azimuth=phi, roughness_model="composite",
                        slope_average=slope_avg, shadowing=shad, **par,
                    )
                    py_comb = bottom.strength(
                        ti, ts, freq, C, azimuth=phi, roughness_model="combined",
                        slope_average=slope_avg, shadowing=shad, **par,
                    )
                cpp_comp = core.sim_bottom_strength(
                    ti, ts, freq, C, phi=phi, roughness_model="composite",
                    slope_average=slope_avg, shadowing=shad, **par,
                )
                cpp_comb = core.sim_bottom_strength(
                    ti, ts, freq, C, phi=phi, roughness_model="combined",
                    slope_average=slope_avg, shadowing=shad, **par,
                )
                assert _max_rel_err(cpp_comp, py_comp) < 1.0e-12
                assert _max_rel_err(cpp_comb, py_comb) < 1.0e-6


def test_bottom_layered_and_spectral_3d_volume_parity():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        par = bottom.sediment("williams_jackson_1998_panama_city")
        vspec = bottom.volume_spectral("williams_jackson_1998_panama_city")

    ti = GRAZING_SWEEP[:, None, None]
    ts = GRAZING_SWEEP[None, :, None]
    phi = AZIMUTH_SWEEP[None, None, :]

    # Williams & Jackson (1998) 3-D volume + roughness
    for freq in (10.0e3, 40.0e3, 100.0e3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            py_wj = bottom.strength(
                ti, ts, freq, C, azimuth=phi, roughness_model="williams_jackson_1998",
                volume_model="williams_jackson_1998", **par, **vspec,
            )
            py_wj_vol = bottom.williams_jackson_1998_volume(ti, ts, freq, C, azimuth=phi, **par, **vspec)
        cpp_wj = core.sim_bottom_strength(
            ti, ts, freq, C, phi=phi, roughness_model="williams_jackson_1998",
            volume_model="williams_jackson_1998", **par, **vspec,
        )
        cpp_wj_vol = core.sim_bottom_strength(
            ti, ts, freq, C, phi=phi, roughness_model="none",
            volume_model="williams_jackson_1998", **par, **vspec,
        )
        assert _max_rel_err(cpp_wj_vol, py_wj_vol) < 1.0e-12
        assert _max_rel_err(cpp_wj, py_wj) < 1.0e-6

    # Spectral 3-D volume across correlation, vertical anisotropy, outer-scale cutoff, and 1-D/2-D slope averaging
    for rho_rk, aniso, k0 in ((-1.0, 1.0, 0.0), (-0.4, 1.8, 3.5), (0.65, 0.7, 25.0)):
        for sa in (None, "book_1d", "isotropic_2d"):
            py_s3d = bottom.spectral_3d_volume(
                ti, ts, 40.0e3, C, azimuth=phi, rho_rk=rho_rk, anisotropy_z=aniso, cutoff_k0=k0,
                slope_average=sa, **par, **vspec,
            )
            cpp_s3d = core.sim_bottom_spectral_3d_volume(
                ti, ts, 40.0e3, C, phi=phi, rho=par["rho"], nu=par["nu"], delta=par["delta"],
                w2=par["w2"], gamma2=par["gamma2"], w3=vspec["w3"], gamma3=vspec["gamma3"], mu=vspec["mu"],
                rho_rk=rho_rk, anisotropy_z=aniso, cutoff_k0=k0, slope_average=sa,
            )
            assert _max_rel_err(cpp_s3d, py_s3d) < 1.0e-12

    # Stratified N-layer fluid sediment parity (roughness + App. M Stockhausen volume)
    layers = [
        {"thickness_m": 0.12, "rho": 1.35, "nu": 1.02, "delta": 0.006, "sigma2": 0.0015},
        {"thickness_m": 0.30, "rho": 1.65, "nu": 1.08, "delta": 0.011, "sigma2": 0.0025},
    ]
    for rmod, tol in (("perturbation", 1.0e-12), ("kirchhoff", 1.0e-6), ("small_slope", 1.0e-6)):
        py_lay = bottom.strength(ti, ts, 30.0e3, C, azimuth=phi, roughness_model=rmod, layers=layers, **par)
        cpp_lay = core.sim_bottom_strength(ti, ts, 30.0e3, C, phi=phi, roughness_model=rmod, layers=layers, **par)
        assert _max_rel_err(cpp_lay, py_lay) < tol


def test_surface_loss_and_scattering_laws_parity():
    ti = GRAZING_SWEEP[:, None, None]
    ts = GRAZING_SWEEP[None, :, None]
    phi = AZIMUTH_SWEEP[None, None, :]

    # Empirical dB laws & searay_bottom_db
    for freq in FREQ_SWEEP:
        for bt in ("mud", "sand", "gravel", "rock", 1.5, 3.25):
            assert _max_rel_err(
                core.sim_searay_bottom_db(GRAZING_SWEEP, freq, bt),
                surface.searay_bottom_db(GRAZING_SWEEP, freq, bt),
            ) < 1.0e-12
        for wind in WIND_SWEEP:
            assert _max_rel_err(
                core.sim_chapman_harris_db(GRAZING_SWEEP, wind, freq),
                acoustics.chapman_harris_db(GRAZING_SWEEP, wind, freq),
            ) < 1.0e-12
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                py_kr = surface.kraus_surface_db(GRAZING_SWEEP, wind, freq)
            assert _max_rel_err(core.sim_kraus_surface_db(GRAZING_SWEEP, wind, freq), py_kr) < 1.0e-12

    # Bistatic empirical surface strength (with & without bubble_saturation cap)
    for model in ("chapman_harris", "kraus_surface"):
        for rule in ("geometric_mean", "mean_angle"):
            for cap in (None, "bubble_saturation"):
                for wind in (3.0, 10.0, 15.0):
                    for freq in (4.0e3, 30.0e3, 300.0e3):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            fn = surface.empirical_surface_strength(model, wind, freq, cap=cap, bistatic_rule=rule)
                            py_val = fn(GRAZING_SWEEP[:, None], GRAZING_SWEEP[None, :])
                        cpp_val = core.sim_surface_strength(
                            GRAZING_SWEEP[:, None], GRAZING_SWEEP[None, :], wind, freq, C,
                            model=model, bistatic_rule=rule, cap=cap,
                        )
                        assert _max_rel_err(cpp_val, py_val) < 1.0e-12

    # Optical depth & two-way bubble loss models across wind and frequency sweeps
    for ext in ("dahl_1997", "apl_1994", "hall_novarini"):
        for wind in WIND_SWEEP:
            for freq in FREQ_SWEEP:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    py_od = surface.bubble_layer_optical_depth(wind, freq, C, ext)
                cpp_od = core.sim_bubble_layer_optical_depth(wind, freq, C, ext)
                assert _max_rel_err(cpp_od, py_od) < 1.0e-12

    for loss_mod in ("hall_novarini", "apl_1994", "hall_novarini_layer", "hall_novarini_screened"):
        freqs = (4.0e3, 30.0e3, 150.0e3) if "layer" in loss_mod or "screened" in loss_mod else FREQ_SWEEP
        for wind in (2.5, 8.0, 14.0):
            for freq in freqs:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    py_loss = surface.BUBBLE_LOSS_MODELS[loss_mod](GRAZING_SWEEP, wind, freq, C)
                cpp_loss = core.sim_bubble_loss_db(GRAZING_SWEEP, wind, freq, C, model=loss_mod)
                assert _max_rel_err(cpp_loss, py_loss) < 1.0e-12

    # bubble_layer_surface_strength, dahl_1999_bistatic_strength, and bragg_capillary_surface_strength (1..750 kHz)
    for ext in ("dahl_1997", "apl_1994", "hall_novarini"):
        for wind in (1.0, 6.0, 13.0):
            for freq in (1.0e3, 30.0e3, 150.0e3, 750.0e3):
                for fa in (True, False):
                    for rule in ("geometric_mean", "mean_angle"):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            fn = surface.bubble_layer_surface_strength(wind, freq, C, ext, fa, rule)
                            py_bls = fn(GRAZING_SWEEP[:, None], GRAZING_SWEEP[None, :])
                        cpp_bls = core.sim_surface_strength(
                            GRAZING_SWEEP[:, None], GRAZING_SWEEP[None, :], wind, freq, C,
                            model="bubble_layer_surface", extinction=ext, facet_attenuation=fa, bistatic_rule=rule,
                        )
                        assert _max_rel_err(cpp_bls, py_bls) < 1.0e-12

                for sub_coh in (False, True):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fn_d99 = surface.dahl_1999_bistatic_strength(wind, freq, C, ext, subtract_coherent=sub_coh)
                        py_d99 = fn_d99(ti, ts, phi)
                    cpp_d99 = core.sim_surface_strength(
                        ti, ts, wind, freq, C, phi=phi, model="dahl_1999_bistatic",
                        extinction=ext, subtract_coherent=sub_coh,
                    )
                    assert _max_rel_err(cpp_d99, py_d99) < 1.0e-12

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn_bc = surface.bragg_capillary_surface_strength(wind, freq, C, ext, whitecap_onset_m_s=3.5)
                    py_bc = fn_bc(ti, ts, phi)
                cpp_bc = core.sim_surface_strength(
                    ti, ts, wind, freq, C, phi=phi, model="bragg_capillary",
                    extinction=ext, whitecap_onset_m_s=3.5,
                )
                assert _max_rel_err(cpp_bc, py_bc) < 1.0e-12


def test_timespread_helpers_parity():
    t1 = np.linspace(0.05, 1.8, len(GRAZING_SWEEP))
    t2 = np.linspace(1.4, 0.15, len(GRAZING_SWEEP))
    for wind in WIND_SWEEP:
        for freq in FREQ_SWEEP:
            for slope_law in ("large_scale", "cox_munk_total"):
                for decay_model in ("facet", "rule_of_thumb"):
                    for use_two_scale in (False, True):
                        cpp = core.sim_timespread_params(
                            GRAZING_SWEEP, wind, freq, C, t1=t1, t2=t2,
                            source_depth=18.0, point_depth=65.0,
                            slope_law=slope_law, decay_model=decay_model, use_two_scale=use_two_scale,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            py_dahl_mss = acoustics.large_scale_mean_square_slope(wind, warn=False)
                            py_base_mss = timespread.surface_slope_from_wind(wind, slope_law)
                        py_cm_mss = acoustics.mean_square_slope(wind)
                        py_h = acoustics.rms_wave_height(wind)
                        py_vv = acoustics.rms_surface_vertical_speed(wind)
                        py_w2 = timespread.surface_two_scale_weight(GRAZING_SWEEP)
                        py_mss2 = py_base_mss * ((1.0 - py_w2) + 3.2 * py_w2)
                        py_coh_r = acoustics.rough_coherent_reflection(GRAZING_SWEEP, py_h, freq, C)
                        mss_eff = py_mss2 if use_two_scale else py_base_mss
                        t_harm = t1 * t2 / np.maximum(t1 + t2, 1.0e-12)
                        if decay_model == "facet":
                            py_decay = mss_eff * t_harm * (1.0 + np.maximum(np.sin(GRAZING_SWEEP), 1.0e-3) ** 2)
                        else:
                            py_decay = 2.0 * mss_eff * t_harm
                        py_lh, py_lv = timespread.dahl_coherence_lengths(
                            freq, C, GRAZING_SWEEP, py_base_mss, 18.0, 65.0
                        )

                        assert _max_rel_err(cpp["dahl_1996_mss"], py_dahl_mss) < 1.0e-12
                        assert _max_rel_err(cpp["cox_munk_mss"], py_cm_mss) < 1.0e-12
                        assert _max_rel_err(cpp["rms_height"], py_h) < 1.0e-12
                        assert _max_rel_err(cpp["rms_vertical_speed"], py_vv) < 1.0e-12
                        assert _max_rel_err(cpp["two_scale_weight"], py_w2) < 1.0e-12
                        assert _max_rel_err(cpp["two_scale_mss"], py_mss2) < 1.0e-12
                        assert _max_rel_err(cpp["coherent_reflection"], py_coh_r) < 1.0e-12
                        assert _max_rel_err(cpp["decay_time"], py_decay) < 1.0e-12
                        assert _max_rel_err(cpp["coherence_horiz"], py_lh) < 1.0e-12
                        assert _max_rel_err(cpp["coherence_vert"], py_lv) < 1.0e-12


def test_build_reverb_power_monostatic_and_3d_relief_parity():
    # 1) Exact parity against `reverb.reverberation_power` (monostatic waveguide with beam patterns & absorption).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sand = bottom.sediment("medium_sand")
    prov = propagation.ImageSourceProvider(
        sound_speed=C, surface_z=0.0, bottom_z=90.0, max_order=2,
        bottom=bottom.fluid_halfspace("medium_sand", C),
    )
    source = np.array([0.0, 0.0, 25.0])
    dt = 0.004
    n_bins = 220
    t_start = 0.02
    times = t_start + np.arange(n_bins) * dt
    r_max = 0.5 * C * (times[-1] + dt)
    dr = 0.25 * C * dt
    rings = np.arange(0.5 * dr, r_max, dr)
    dA = rings * dr
    pts = np.column_stack([source[0] + rings, np.full_like(rings, source[1]), np.full_like(rings, 90.0)])
    es = prov.eigenrays(source, pts)
    incident = es.valid & (es.arrival[:, :, 2] > 0.0)
    graze = np.arcsin(np.clip(np.abs(es.arrival[:, :, 2]), 0.0, 1.0))

    n_sectors = 24
    azimuths = (np.arange(n_sectors) + 0.5) * (2.0 * np.pi / n_sectors)
    tx_fn = lambda d: 0.5 + 0.5 * np.maximum(d[..., 0], 0.0) ** 2  # noqa: E731
    rx_fn = lambda d: 0.4 + 0.6 * np.maximum(d[..., 1], 0.0) ** 2  # noqa: E731

    ca, sa = np.cos(azimuths)[:, None, None], np.sin(azimuths)[:, None, None]
    lx, ly, lz = es.launch[None, :, :, 0], es.launch[None, :, :, 1], es.launch[None, :, :, 2]
    dirs = np.stack([lx * ca - ly * sa, lx * sa + ly * ca, np.broadcast_to(lz, (n_sectors,) + lz.shape[1:])], axis=-1)
    w_tx, w_rx = tx_fn(dirs), rx_fn(dirs)

    abs_db_m = 0.006
    alpha_np_m = abs_db_m * np.log(10.0) / 20.0
    freq = 30.0e3

    # Analytic perturbation + stockhausen bottom law -> < 1e-12 parity!
    strength_fn = lambda gi, go: bottom.strength(gi, go, freq, C, roughness_model="perturbation", **sand)  # noqa: E731
    py_power = reverb.reverberation_power(
        prov, source, 90.0, times, -29.0, absorption_db_per_m=abs_db_m,
        strength=strength_fn, pattern=(azimuths, tx_fn, rx_fn),
    )
    cpp_power = core.sim_build_reverb_power(
        rings, dA, es.delay, es.amplitude, graze, incident,
        es.delay, es.amplitude, graze, incident,
        phi=np.pi, law_kind="bottom",
        law_params={"frequency": freq, "sound_speed": C, "roughness_model": "perturbation", **sand},
        alpha_np_per_m=alpha_np_m, t_start=t_start, dt=dt, n_bins=n_bins,
        out_gain=w_tx, in_gain=w_rx, linear_binning=False,
    )
    assert np.max(py_power) > 0.0
    assert _max_rel_err(cpp_power, py_power) < 1.0e-12

    # 2) 3-D per-sector relief facet areas `dA [n_sectors, nr]` + bistatic `phi [n_sectors, nr]` + surface law
    rng = np.random.default_rng(42)
    nr = 60
    k_out, k_in = 3, 2
    r_3d = np.linspace(20.0, 600.0, nr)
    dA_3d = rng.uniform(40.0, 180.0, size=(n_sectors, nr))
    phi_3d = rng.uniform(0.1, np.pi, size=(n_sectors, nr))
    out_del = rng.uniform(0.02, 0.45, size=(n_sectors, nr, k_out))
    in_del = rng.uniform(0.02, 0.45, size=(n_sectors, nr, k_in))
    out_amp = (rng.normal(size=(n_sectors, nr, k_out)) + 1j * rng.normal(size=(n_sectors, nr, k_out))) * 1e-2
    in_amp = (rng.normal(size=(n_sectors, nr, k_in)) + 1j * rng.normal(size=(n_sectors, nr, k_in))) * 1e-2
    out_grz = rng.uniform(np.radians(3.0), np.radians(75.0), size=(n_sectors, nr, k_out))
    in_grz = rng.uniform(np.radians(3.0), np.radians(75.0), size=(n_sectors, nr, k_in))
    out_val = rng.random((n_sectors, nr, k_out)) > 0.15
    in_val = rng.random((n_sectors, nr, k_in)) > 0.15

    surf_fn = surface.dahl_1999_bistatic_strength(9.0, 35.0e3, C, "dahl_1997", subtract_coherent=True)
    py_3d = np.zeros((n_sectors, n_bins), dtype=np.float64)
    for i in range(k_out):
        for j in range(k_in):
            ok = out_val[:, :, i] & in_val[:, :, j]
            t_ij = out_del[:, :, i] + in_del[:, :, j]
            sig = surf_fn(out_grz[:, :, i], in_grz[:, :, j], phi_3d)
            p_ij = np.where(
                ok,
                (np.abs(out_amp[:, :, i]) ** 2) * (np.abs(in_amp[:, :, j]) ** 2) * sig * dA_3d
                * np.exp(-2.0 * alpha_np_m * C * t_ij),
                0.0,
            )
            pos = (t_ij - t_start) / dt
            i0 = np.floor(pos).astype(np.int64)
            frac = pos - i0
            for s in range(n_sectors):
                lo = (p_ij[s] > 0.0) & (i0[s] >= 0) & (i0[s] < n_bins)
                hi = (p_ij[s] > 0.0) & (i0[s] + 1 >= 0) & (i0[s] + 1 < n_bins)
                np.add.at(py_3d[s], i0[s, lo], p_ij[s, lo] * (1.0 - frac[s, lo]))
                np.add.at(py_3d[s], i0[s, hi] + 1, p_ij[s, hi] * frac[s, hi])

    cpp_3d_dict = core.sim_build_reverb_power(
        r_3d, dA_3d, out_del, out_amp, out_grz, out_val,
        in_del, in_amp, in_grz, in_val,
        phi=phi_3d, law_kind="surface",
        law_params={
            "model": "dahl_1999_bistatic", "wind_speed": 9.0, "frequency": 35.0e3,
            "sound_speed": C, "extinction": "dahl_1997", "subtract_coherent": True,
        },
        alpha_np_per_m=alpha_np_m, t_start=t_start, dt=dt, n_bins=n_bins,
        linear_binning=True, return_dict=True,
    )
    assert _max_rel_err(cpp_3d_dict["power"], py_3d) < 1.0e-12
    assert _max_rel_err(cpp_3d_dict["density"], py_3d / dt) < 1.0e-12
