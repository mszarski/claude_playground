"""Scenario runner: turns a scenario config into ping records plus ground truth."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import bellhop as _bellhop_kernel  # sonar-iiql: the per-ping kernel speed

from .. import _gpusonar as core
from .. import acoustics
from .. import environment as site
from ..config import dump_yaml, load_scenario_config
from ..sonar import (
    SonarModel,
    check_cross_ping,
    ping_schedule,
    resolve_environment,
    short_range_block,
    short_range_config,
    window_end_s,
)
from . import engine as _engine
from . import receiver
from . import overlap as _overlap
from . import reseed as _reseed
from . import stage_timer as _timer
from .propagation import EigenrayProvider, make_provider, two_way_paths
from .scene import Scene, build_scene


def make_pose(position=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0),
              rates=(0.0, 0.0, 0.0)) -> "core.Pose":
    """A core.Pose from plain sequences, in the record's frames and SI units (record.hpp):
    `position` NED, m (z down, from the frame origin); `rpy` roll, pitch, yaw, rad (ASASIN
    Eq. 2 conventions); `velocity` NED, m/s; `rates` d(roll, pitch, yaw)/dt, rad/s. Each is
    three numbers, converted to float; nothing else is checked."""
    pose = core.Pose()
    pose.position = tuple(float(x) for x in position)
    pose.rpy = tuple(float(x) for x in rpy)
    pose.velocity = tuple(float(x) for x in velocity)
    pose.rates = tuple(float(x) for x in rates)
    return pose


def absorption_table(sonar: SonarModel, env: dict, model: str):
    """(f_min, f_max, table) covering the transmit band, for the synthesis kernel."""
    w = sonar.waveform_config
    f0, f1 = float(w["f_start"]), float(w.get("f_stop", w["f_start"]))
    lo, hi = min(f0, f1), max(f0, f1)
    if hi <= lo:
        hi = lo * 1.0001
    f = np.linspace(lo, hi, core.ABSORPTION_TABLE_SIZE)
    table = acoustics.absorption(f, *site.water(env), model)
    return lo, hi, [float(x) for x in np.broadcast_to(table, f.shape)]


def reverberation_item_strength(item: dict, fc: float, env: dict, provider=None):
    """(item, strength, offset) of one `reverberation` item as the simulator uses it: the item with what its model
    fills in (a Lambert item's `mu_db`, a volume layer's `boundary_z`), the scattering strength as a function of the
    incident and scattered grazing angles (rad; linear, per unit area), or None for a Lambert item (then `mu_db` is
    the law; `offset_db` is not in it), and the item's `offset_db`. `env`: the scenario's environment (its
    `sound_speed`). `provider`: the eigenray provider, needed by `exclude_specular` only.
    The one place where an item becomes a law: the simulator below and the link budget's reverberation term
    (gpusonar/reverb_budget.py) both call it."""
    from . import reverb
    strength = None
    if item.get("model", "lambert") in ("chapman_harris", "kraus_surface"):
        # Empirical surface laws: {model: chapman_harris | kraus_surface, wind_speed[, cap:
        # bubble_saturation][, bistatic_rule: geometric_mean (default) | mean_angle]}; the rule for a
        # pair of grazing angles is the same key for searay_bottom and bubble_layer_surface
        # (sim/surface.py, A3). Without `cap` the law is unchanged and a warning is given once
        # where it lies above the bubble layer's saturation level (sim/surface.py, D-87).
        from . import surface as surface_model
        strength = surface_model.empirical_surface_strength(item["model"], float(item["wind_speed"]), fc, item.get("cap"),
                                                            item.get("bistatic_rule", "geometric_mean"))
    elif item.get("model") == "searay_bottom":
        # Empirical bottom law by type (sim/surface.py): {model: searay_bottom, bottom_type: mud|sand|gravel|rock}.
        from . import surface as surface_model
        strength = surface_model.searay_bottom_strength(fc, item["bottom_type"], item.get("bistatic_rule", "geometric_mean"))
    elif item.get("model") == "bubble_layer_surface":
        # {model: bubble_layer_surface, wind_speed, extinction: dahl_1997 (default) | apl_1994 | hall_novarini,
        # facet_attenuation: true (default) | false}: the bubble-layer and facet terms of the published
        # high-frequency surface model, the facets attenuated by the layer (sim/surface.py).
        from . import surface as surface_model
        strength = surface_model.bubble_layer_surface_strength(float(item["wind_speed"]), fc, env["sound_speed"],
                                                               item.get("extinction", "dahl_1997"),
                                                               bool(item.get("facet_attenuation", True)),
                                                               item.get("bistatic_rule", "geometric_mean"))
    elif item.get("model") in ("dahl_1999_bistatic", "bragg_capillary"):
        # Opt-in Dahl (1999) asymmetric bistatic bubble + SSA(2) surface law and ultrasonic (> 70 kHz)
        # Bragg-capillary + whitecap-onset surface law (sim/surface.py, SIM-5).
        from . import surface as surface_model
        strength = surface_model.surface_reverberation_strength(item, fc, env["sound_speed"])
    elif item.get("model") == "fluid_sediment":
        # {model: fluid_sediment, boundary_z, rho, nu, delta, w2, gamma2, sigma2}: interface
        # roughness and sediment volume scattering (sim/bottom.py) in place of Lambert's law.
        # Optional: sediment (a name in configs/sediments.yaml; the item's own values win),
        # roughness_model (small_slope, the default since D-86 | perturbation | kirchhoff |
        # composite | combined | williams_jackson_1998: the published bistatic model, opt-in | mourad_jackson_1989:
        # backscatter only, opt-in),
        # small_scale_kh, shadowing (wagner | none: composite and combined, default wagner),
        # slope_average (isotropic_2d, default | book_1d | mourad_jackson_1989),
        # volume_model (stockhausen, the default | mourad_jackson_1989: backscatter only | williams_jackson_1998 |
        # spectral_3d: spectral/anisotropic bistatic volume terms, opt-in, with w3, gamma3, mu from the item or
        # from the named sediment's `volume_spectral:` block; sigma2 is then not needed).
        from . import bottom as bottom_model
        keys = ("rho", "nu", "delta", "w2", "gamma2", "sigma2")
        if "sediment" in item:
            item = dict(bottom_model.sediment(item["sediment"], item.get("sediment_file"), supplied=item), **item)
        spectral = bottom_model.item_volume_spectral(item)
        if spectral:
            keys = tuple(k for k in keys if k != "sigma2" or k in item)
        missing = [k for k in keys if k not in item]
        if missing:
            raise ValueError(f"fluid_sediment reverberation needs {missing}")
        extra = {k: (item[k] if k in ("roughness_model", "shadowing", "volume_model", "slope_average") else float(item[k]))
                 for k in ("roughness_model", "small_scale_kh", "shadowing", "volume_model", "slope_average") if k in item}
        extra.update(spectral)
        if item.get("geometry", "monostatic") == "bistatic":
            # The model at the true bistatic azimuth of each cell (pi is backscatter).
            strength = lambda g_in, g_out, azimuth=np.pi, _p={**{k: float(item[k]) for k in keys}, **extra}: bottom_model.strength(  # noqa: E731
                g_in, g_out, fc, env["sound_speed"], azimuth=azimuth, **_p)
        else:
            strength = bottom_model.reverberation_strength(fc, env["sound_speed"], **{k: float(item[k]) for k in keys}, **extra)
    elif item.get("model") == "volume":
        # {model: volume, layer: [top, bottom], sv_db}: a layer of scatterers in the water
        # (fish, plankton, bubbles), as a sheet at its centre depth.
        top, bottom = (float(v) for v in item["layer"])
        strength = reverb.volume_layer_strength(float(item["sv_db"]), abs(bottom - top))
        item = dict(item, boundary_z=0.5 * (top + bottom))
    elif item.get("model", "lambert") != "lambert":
        raise ValueError(f"unknown reverberation model {item['model']!r}")
    elif "sediment" in item and "mu_db" not in item:
        # {boundary_z, sediment: rock | pebbles}: Lambert's law with the measured parameter
        # of a table entry that is not a fluid sediment (configs/sediments.yaml, D-88).
        from . import bottom as bottom_model
        item = dict(item, mu_db=bottom_model.named_lambert_mu_db(item["sediment"], item.get("sediment_file")))
    elif "mu_db" not in item:
        # A Lambert boundary with nothing said about its strength: -29 dB, the low-frequency
        # deep-water value (bottom.DEFAULT_LAMBERT_MU_DB, D-89; -27 dB before); warns once at
        # 10 kHz and above.
        from . import bottom as bottom_model
        item = dict(item, mu_db=bottom_model.default_lambert_mu_db(fc))
    strength = __import__("gpusonar.sim.laws_cpp", fromlist=["x"]).strength_on_engine(item, fc, env["sound_speed"], strength)   # sonar-7n1z: the C++ laws on the C++ engine
    # `offset_db` moves the boundary's strength up or down whatever its model: what
    # calibration against a real log adjusts (gpusonar/simcal.py).
    offset = float(item.get("offset_db", 0.0))
    if strength is not None and offset != 0.0:
        base, scale = strength, 10.0 ** (offset / 10.0)
        if reverb.reverb_bistatic.takes_azimuth(base):
            strength = lambda g_in, g_out, azimuth=np.pi, _b=base, _s=scale: _s * _b(g_in, g_out, azimuth)  # noqa: E731
        else:
            strength = lambda g_in, g_out, _b=base, _s=scale: _s * _b(g_in, g_out)  # noqa: E731
    # `exclude_specular: true` (or {mean_square_slope, rms_height, reflection}), bistatic items:
    # take out of the strength the near-specular part that time spreading already carries
    # as the tail of each bounce eigenray (sim/reverb_specular.py; TR 0702 Sec. 12.4).
    if item.get("exclude_specular"):
        from . import reverb_specular
        part = reverb_specular.boundary_part(item, provider, fc, env["sound_speed"])
        if part is not None:
            if strength is None:
                mu = 10.0 ** ((float(item["mu_db"]) + offset) / 10.0)        # a Lambert item: mu_db is set above
                strength = lambda g_in, g_out: mu * np.sin(g_in) * np.sin(g_out)   # noqa: E731
            strength = reverb_specular.exclude(strength, part)
    return item, strength, offset


# The echo kernel's HFM re-seed interval (sonar-td8u): sim/reseed.py. Its default is per backend (C++
# sim::hfm_reseed_default: 8 on host and CUDA, 4 on Metal); `synthesis.hfm_reseed_interval` and
# `simulate_ping(hfm_reseed_interval=)` override it. Kept here under their first names for callers of the first form.
HFM_RESEED_INTERVALS = _reseed.INTERVALS
check_hfm_reseed_interval = _reseed.check
_reseed_kw = _reseed.kw


def transmitter_has_pattern(sonar: SonarModel) -> bool:
    """Whether the sonar's transmitter has a directivity the simulator applies per path (a beamwidth or an aperture
    in `transmit`, or a transmit beam plan): sonar.py `_beamwidth` gives NaN, omnidirectional, otherwise."""
    tx = dict((sonar.config or {}).get("transmit") or {})
    return (any(tx.get(k) is not None for k in ("beamwidth_az", "beamwidth_el", "aperture_width", "aperture_height"))
            or getattr(sonar, "beam_plan", None) is not None)


def _curved(provider):
    """The refracted-tier provider under any wrappers (time spreading, a basin), or None: its curved paths then set
    the scene's incidence directions and shadows (Scene.evaluate `apparent_sensor`, Scene.visible_along)."""
    seen = 0
    while provider is not None and seen < 8:
        if getattr(provider, "tier", "") == "refracted" and hasattr(provider, "apparent_sensor"):
            return provider
        provider = getattr(provider, "inner", None) or getattr(provider, "reverberation_provider", None)
        seen += 1
    return None


def _tx_line_kwargs(record) -> dict:
    """`tx_line=` for core.synthesize_into when the record's ping is a steered transmit line (transmit_beams.py); {}
    otherwise, so a call for any other sonar is what it was."""
    from ..transmit_beams import transmit_line_of
    axis = transmit_line_of(record)
    return {} if axis is None else {"tx_line": axis}


def _coded_setup(sonar, record, *, direct_cfg, cross_ping, beam_floor_db, previous_pings) -> list | None:
    """Coded transmit (SIM-2, opt-in `transmit.schedule: {mode: coded, ...}`, transmit_beams.py): write the ping's beam
    table into record.metadata.extra_json (gpusonar.transmit_coded) and return it; None (nothing written) for every
    other sonar. What coded mode does not build is refused here."""
    from .. import transmit_beams as tb
    table = tb.coded_table(sonar.beam_plan, record) if sonar.beam_plan is not None else None
    if table is None:
        return None
    for what, on in (("the projector's direct path or a receiver overload model", direct_cfg is not None),
                     ("cross-ping ghosts", cross_ping is not None and bool(previous_pings)),
                     ("beam_floor_db", beam_floor_db is not None)):
        if on:
            raise ValueError(f"coded transmit (transmit.schedule mode coded): {what} is not built with it")
    extra = json.loads(record.metadata.extra_json or "{}")
    extra.setdefault("gpusonar", {})[tb.CODED_KEY] = table
    meta = record.metadata
    meta.extra_json = json.dumps(extra)
    record.metadata = meta
    return table


def _coded_beams(record, table, rng=None):
    """Yield once per transmit of the ping: once, untouched, without a coded table; else once per coded beam with the
    record made that beam's (waveform, level, transmit element, beam block: transmit_beams.apply_coded_beam), so a
    synthesis call inside the loop adds that beam's echoes into the same samples. The record's transmit, geometry and
    metadata are put back afterwards; `rng`'s state is reset to the same point before every beam, so the reverberation
    of every beam is drawn from one realisation of the scatterers (ours)."""
    if table is None:
        yield None
        return
    from .. import transmit_beams as tb
    snap = tb.beam_fields(record)
    state = rng.bit_generator.state if rng is not None else None
    try:
        for entry in table:
            if state is not None:
                rng.bit_generator.state = state
            tb.apply_coded_beam(record, entry)
            yield entry
            tb.restore_beam_fields(record, snap)
    finally:
        tb.restore_beam_fields(record, snap)


def _copy_beam_block(source, target) -> None:
    """A cross-ping ghost takes the earlier ping's transmit: its beam block (extra_json) goes with it."""
    from ..transmit_beams import EXTRA_KEY, beam_of
    block = beam_of(source)
    extra = json.loads(target.metadata.extra_json or "{}")
    if block is None and EXTRA_KEY not in extra.get("gpusonar", {}):
        return
    if block is None:
        extra["gpusonar"].pop(EXTRA_KEY)
    else:
        extra.setdefault("gpusonar", {})[EXTRA_KEY] = block
    meta = target.metadata
    meta.extra_json = json.dumps(extra)
    target.metadata = meta


def _target_sound_speed(provider, points: np.ndarray, c_default: float) -> np.ndarray | None:
    """Local sound speed at each scatterer depth [S] when the provider carries a depth profile, else None."""
    base = getattr(provider, "reverberation_provider", provider)
    base = getattr(base, "inner", base)
    env = getattr(base, "env", None)
    prof = getattr(env, "profile", None) if env is not None else getattr(base, "profile", None)
    if prof is None or len(points) == 0:
        return None
    if hasattr(prof, "c") and hasattr(prof, "speed"):
        # The refracted tier's LayeredProfile (sim/refraction.py): its own c(z). Before sonar-rwcl `exact_ray_doppler`
        # on that tier raised a TypeError here (np.asarray of the profile object).
        return np.asarray(prof.c(np.asarray(points, dtype=float)[:, 2]), dtype=float)
    arr = np.asarray(prof, dtype=float)
    if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] >= 2:
        return np.interp(points[:, 2], arr[:, 0], arr[:, 1])
    return None


def _resolve_target_pose_buffers(target_pose_buffers, n_points: int) -> dict[int, "core.PoseRingBuffer"]:
    if target_pose_buffers is None:
        return {}
    if isinstance(target_pose_buffers, dict):
        return {int(k): v for k, v in target_pose_buffers.items() if v is not None and 0 <= int(k) < n_points}
    out = {}
    for idx, buf in enumerate(target_pose_buffers):
        if idx < n_points and buf is not None:
            out[idx] = buf
    return out


def _retarded_shift(out_er, back_er, rows, q, p, vq, vp, point_accels, point_hit_ts, exact_ray_doppler: bool, c_tgt):
    """Carry each kept pair's point hit time t_s and acceleration (target pose buffers, D-377) onto the pair and
    Taylor-shift (q, p, vq, vp) from the retarded hit instant back to t_s = 0: q - vq t_s + a t_s^2 / 2, vq - a t_s.
    `rows`: (point, outbound ray, return ray) of each kept pair (perpath.kept_pairs, or per_path_two_way's rows). With
    `exact_ray_doppler` the acceleration is projected per leg as the velocity is (propagation.project_ray_target_velocity).
    Returns (q, p, vq, vp, aq, ap)."""
    from .propagation import project_ray_target_velocity
    pt, jo, jb = (np.asarray(r, dtype=np.intp) for r in rows)
    if len(pt) != len(q):
        raise RuntimeError(f"simulate_ping: target pose buffers: {len(q)} kept path pairs, but {len(pt)} pair indices "
                           "(the pairing kept other pairs than perpath.kept_pairs expects)")
    if exact_ray_doppler:
        a_out = project_ray_target_velocity(
            point_accels, out_er.launch, out_er.arrival, float(out_er.sound_speed), target_sound_speed=c_tgt,
            total_bounces=np.asarray(out_er.n_surface, dtype=np.int64) + np.asarray(out_er.n_bottom, dtype=np.int64))
        a_back = project_ray_target_velocity(
            point_accels, back_er.launch, back_er.arrival, float(back_er.sound_speed), target_sound_speed=c_tgt,
            total_bounces=np.asarray(back_er.n_surface, dtype=np.int64) + np.asarray(back_er.n_bottom, dtype=np.int64))
        aq, ap = a_out[pt, jo], a_back[pt, jb]
    else:
        aq = point_accels[pt]
        ap = aq.copy()
    ts = point_hit_ts[pt][:, None]
    if vq is None:
        vq = np.zeros_like(q)
        vp = np.zeros_like(p)
    q = q - vq * ts + 0.5 * aq * (ts ** 2)
    p = p - vp * ts + 0.5 * ap * (ts ** 2)
    vq = vq - aq * ts
    vp = vp - ap * ts
    return q, p, vq, vp, aq, ap


def _populate_record_environment_section(record: "core.PingRecord", provider, env: dict,
                                         sonar: SonarModel, scenario_time: float) -> None:
    """Populate `record.environment.section` (schema 1.2.0) when range-dependent data is available."""
    base_prov = getattr(provider, "reverberation_provider", provider)
    profile_known = env.get("profile_known", True) is not False
    water_depth_known = env.get("water_depth") is not None
    ocean_3d = getattr(base_prov, "ocean_3d", None) if profile_known else None
    has_o3d = ocean_3d is not None and ocean_3d.is_active
    pbr = env.get("profile_by_range") if profile_known else None
    prov_env = getattr(base_prov, "env", None)
    has_ssp_range = profile_known and (pbr is not None or (prov_env is not None and getattr(prov_env, "ssp_range", None) is not None))

    bed_3d = (getattr(base_prov, "bathymetry", None) or getattr(base_prov, "bed", None)) if water_depth_known else None
    bty_2d = getattr(prov_env, "bathymetry", None) if (water_depth_known and prov_env is not None) else None
    bottom_slope = getattr(base_prov, "bottom_slope", None) if water_depth_known else None
    has_slope = bottom_slope is not None and any(abs(float(v)) > 0.0 for v in bottom_slope)
    has_bed_3d = bed_3d is not None and getattr(bed_3d, "flat_depth", None) is None
    has_bty_2d = bty_2d is not None and len(bty_2d) >= 2
    has_nonflat_bed = has_bed_3d or has_bty_2d or has_slope
    geo_2d = getattr(prov_env, "geoacoustics_by_range", None) if (water_depth_known and prov_env is not None) else None
    has_geo = geo_2d is not None and len(geo_2d) > 0

    if not (has_o3d or has_ssp_range or has_nonflat_bed or has_geo):
        return

    c_rec = float(record.environment.sound_speed)
    r_end = max(float(window_end_s(sonar, c_rec)) * 0.5 * c_rec,
                float(getattr(base_prov, "max_range", 0.0) or 0.0), 100.0)
    rx_pos = np.asarray(record.rx_positions(), dtype=float).mean(axis=0)
    ox, oy = float(rx_pos[0]), float(rx_pos[1])

    bed_form = getattr(bed_3d, "form", None) if has_bed_3d else None
    bed_isotropic = (bed_form is not None and bed_form[0] == "polar" and len(bed_form) >= 2 and bed_form[1] is None)
    need_azimuths = has_o3d or has_slope or (has_bed_3d and not bed_isotropic)
    if need_azimuths:
        az_step_deg = float(getattr(ocean_3d, "azimuth_step_deg", getattr(base_prov, "azimuth_step_deg", 15.0)) or 15.0)
        n_sec = max(1, int(round(360.0 / az_step_deg)))
        azimuth = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    else:
        azimuth = np.zeros(0, dtype=float)
    b_count = max(1, len(azimuth))
    az_eval = azimuth if len(azimuth) > 0 else np.array([0.0], dtype=float)

    r_parts = [np.array([0.0, r_end], dtype=float)]
    if has_o3d:
        r_parts.append(np.asarray(ocean_3d._range_grid(r_end), dtype=float))
    if pbr is not None:
        r_parts.append(np.asarray(pbr["range"], dtype=float))
    elif prov_env is not None and getattr(prov_env, "ssp_range", None) is not None:
        r_parts.append(np.asarray(prov_env.ssp_range, dtype=float))
    if has_bty_2d:
        bty_arr = np.asarray(bty_2d, dtype=float)
        r_parts.append(np.clip(bty_arr[:, 0], 0.0, r_end))
    if has_bed_3d or has_slope:
        step = float(getattr(base_prov, "bathymetry_step", 25.0) or 25.0)
        step = min(step, max(r_end / 40.0, 2.0))
        r_parts.append(np.arange(0.0, r_end + 0.5 * step, step, dtype=float))
    r_grid = np.unique(np.round(np.clip(np.concatenate(r_parts), 0.0, max(r_end, 100.0)), 6))
    r_grid[0] = 0.0
    if len(r_grid) < 2:
        r_grid = np.array([0.0, r_end], dtype=float)

    bathy_out = None
    if water_depth_known and (has_nonflat_bed or has_geo):
        bathy_out = np.zeros((b_count, len(r_grid)), dtype=float)
        if has_bed_3d:
            for bi, az in enumerate(az_eval):
                bathy_out[bi] = np.asarray(bed_3d.depth(ox + r_grid * np.cos(az), oy + r_grid * np.sin(az)), dtype=float)
        elif has_slope:
            z_base = float(getattr(base_prov, "bottom_z", env.get("water_depth")))
            sx, sy = float(bottom_slope[0]), float(bottom_slope[1])
            for bi, az in enumerate(az_eval):
                bathy_out[bi] = z_base + sx * (ox + r_grid * np.cos(az)) + sy * (oy + r_grid * np.sin(az))
        elif bty_2d is not None:
            bty_arr = np.asarray(bty_2d, dtype=float)
            row_b = np.interp(r_grid, bty_arr[:, 0], bty_arr[:, 1])
            bathy_out[:] = row_b[None, :]
        else:
            bathy_out[:] = float(env["water_depth"])
        bathy_out = np.maximum(bathy_out, 0.5)

    deepest = max(float(env.get("water_depth") or 0.0),
                  float(np.nanmax(bathy_out)) if bathy_out is not None else 0.0,
                  float(rx_pos[2]) + 10.0, 1.0)

    if has_o3d:
        z_grid, _ = ocean_3d._depth_grid_and_base_speed(deepest)
        if z_grid[0] > 0.0:
            z_grid = np.r_[0.0, z_grid]
        speed_out = np.zeros((b_count, len(r_grid), len(z_grid)), dtype=float)
        for bi, az in enumerate(az_eval):
            z_s, r_s, c_s = ocean_3d.section_for_bearing((ox, oy), float(az), max_range=float(r_grid[-1]),
                                                         max_depth=float(z_grid[-1]), t=scenario_time)
            c_on_z = np.array([np.interp(z_grid, z_s, row) for row in c_s])
            speed_out[bi] = np.column_stack([np.interp(r_grid, r_s, c_on_z[:, iz]) for iz in range(len(z_grid))])
    elif profile_known and pbr is not None:
        prof = env["profile"]
        z_src = np.asarray(prof["depth"], dtype=float)
        r_src = np.asarray(pbr["range"], dtype=float)
        c_src = np.asarray(pbr["speed"], dtype=float)
        if z_src[0] > 0.0:
            z_src = np.r_[0.0, z_src]
            c_src = np.column_stack([c_src[:, 0], c_src])
        if z_src[-1] < deepest - 1e-9:
            g = (c_src[:, -1] - c_src[:, -2]) / (z_src[-1] - z_src[-2])
            c_src = np.column_stack([c_src, c_src[:, -1] + g * (deepest - z_src[-1])])
            z_src = np.r_[z_src, deepest]
        z_grid = z_src
        c_interp_r = np.column_stack([np.interp(r_grid, r_src, c_src[:, iz]) for iz in range(len(z_grid))])
        speed_out = np.broadcast_to(c_interp_r[None, :, :], (b_count, len(r_grid), len(z_grid))).copy()
    elif profile_known and prov_env is not None and getattr(prov_env, "ssp_range", None) is not None:
        r_src, z_src, c_src = prov_env.section()
        if z_src[-1] < deepest - 1e-9:
            g = (c_src[:, -1] - c_src[:, -2]) / (z_src[-1] - z_src[-2])
            c_src = np.column_stack([c_src, c_src[:, -1] + g * (deepest - z_src[-1])])
            z_src = np.r_[z_src, deepest]
        z_grid = z_src
        c_interp_r = np.column_stack([np.interp(r_grid, r_src, c_src[:, iz]) for iz in range(len(z_grid))])
        speed_out = np.broadcast_to(c_interp_r[None, :, :], (b_count, len(r_grid), len(z_grid))).copy()
    elif profile_known and env.get("profile") is not None:
        z_src = np.asarray(env["profile"]["depth"], dtype=float)
        c_src = np.asarray(env["profile"]["speed"], dtype=float)
        if z_src[0] > 0.0:
            z_src, c_src = np.r_[0.0, z_src], np.r_[c_src[0], c_src]
        if z_src[-1] < deepest - 1e-9:
            g = (c_src[-1] - c_src[-2]) / (z_src[-1] - z_src[-2])
            z_src, c_src = np.r_[z_src, deepest], np.r_[c_src, c_src[-1] + g * (deepest - z_src[-1])]
        z_grid = z_src
        speed_out = np.broadcast_to(c_src[None, None, :], (b_count, len(r_grid), len(z_grid))).copy()
    else:
        z_grid = np.array([0.0, deepest], dtype=float)
        speed_out = np.full((b_count, len(r_grid), 2), c_rec, dtype=float)

    sec = record.environment.section
    sec.azimuth = [float(v) for v in azimuth]
    sec.range = [float(v) for v in r_grid]
    sec.depth = [float(v) for v in z_grid]
    sec.speed = [float(v) for v in speed_out.ravel()]
    if bathy_out is not None:
        sec.bathymetry = [float(v) for v in bathy_out.ravel()]
    if has_geo and bty_2d is not None:
        bty_arr = np.asarray(bty_2d, dtype=float)
        br = bty_arr[:, 0]
        rule = getattr(prov_env, "geoacoustics_rule", "left")
        idx = np.clip(np.searchsorted(br, r_grid, side="right") - 1, 0, len(br) - 1)
        for key, field in (("speed", "bottom_speed"), ("density", "bottom_density"),
                           ("attenuation", "bottom_attenuation"), ("shear_speed", "bottom_shear_speed"),
                           ("shear_attenuation", "bottom_shear_attenuation")):
            vals = np.array([float(g[key]) for g in geo_2d], dtype=float)
            if rule == "linear":
                row_g = np.interp(r_grid, br, vals)
            else:
                row_g = vals[idx]
            arr_g = np.broadcast_to(row_g[None, :], (b_count, len(r_grid))).ravel()
            setattr(sec, field, [float(v) for v in arr_g])
    sec.bundle_id = "simulator"
    prov_parts = []
    if has_o3d:
        prov_parts.append("ocean_3d")
    if has_ssp_range:
        prov_parts.append("profiles_by_range")
    if has_nonflat_bed:
        prov_parts.append("bathymetry")
    if has_geo:
        prov_parts.append("geoacoustics_by_range")
    sec.provenance = json.dumps({"source": "simulator", "components": prov_parts})
    record.environment.section = sec


def simulate_ping(sonar: SonarModel, pose: "core.Pose | None", scene: Scene, *,
                  environment: dict | None = None, provider: EigenrayProvider | None = None,
                  sequence: int = 0, sub_sequence: int = 0, time_ns: int = 0,
                  scenario_time: float = 0.0, absorption_model: str = "francois_garrison",
                  noise_rms: float = 0.0, adc: bool = True, spreading: bool = True,
                  rng: np.random.Generator | None = None, tx_pose: "core.Pose | None" = None,
                  acceleration=(0.0, 0.0, 0.0), ins_rate: float = 0.0,
                  channel_errors: dict | None = None, clock_truth: dict | None = None,
                  noise_spectrum=None, noise_options: dict | None = None, reverberation: list | None = None,
                  beam_floor_db: float | None = None, noise_statistics: dict | None = None, fitted_noise: dict | None = None,
                  sources: list | None = None, transmit: bool = True,
                  backend=core.Backend.Host, engine: str | None = None,
                  front_end_truth=None, previous_pings: list | None = None,
                  cross_ping=None, cross_rng: np.random.Generator | None = None,
                  hfm_reseed_interval: int | None = None, per_path_targets: bool = True,
                  per_path_shadows: bool = True, exact_ray_doppler: bool = False,
                  per_path_refracted: bool = True,
                  ownship_pose_buffer: "core.PoseRingBuffer | None" = None,
                  target_pose_buffers=None, self_noise: dict | None = None,
                  self_noise_rng: np.random.Generator | None = None,
                  static_scatterers: str = "points",
                  record_environment_section: bool = True) -> "core.PingRecord":
    """Simulate one transmit and return its record.

    Set `record_environment_section=False` to omit the optional range section even when available.

    `ownship_pose_buffer` (core.PoseRingBuffer, optional; RTSIM-1): continuous maneuvering ownship trajectory buffer.
    When provided, interpolates C^1 Hermite ownship pose & acceleration at `scenario_time`, populates
    `record.navigation.ins` over `[scenario_time, scenario_time + window_end]` before synthesis so Stage A1
    `arrival_time` evaluates sub-ping C^1 Hermite element positions across Host, CUDA, and Metal.

    `target_pose_buffers` (dict[int, core.PoseRingBuffer] or sequence, optional; RTSIM-1): continuous maneuvering
    reflector buffers. Each buffered scatterer is evaluated at its retarded wave-intercept instant
    `t_hit = scenario_time + t_s` (`PoseRingBuffer.retarded_hit_delay`) with C^2 Taylor expansion (`q_accel`, `p_accel`)
    shifted back to `t_s = 0` so long-range outbound target travel lag is eliminated without double-counting motion.

    `exact_ray_doppler` (bool, default False; `synthesis.exact_ray_doppler`): map scatterer 3-D velocity through the
    exact Fermat ray-triad & mirror projector (`propagation.project_ray_target_velocity` / C++ `paths.cpp`).

    `per_path_refracted` (bool, default True since sonar-rwcl, the owner 2026-12-08; `synthesis.per_path_refracted`): on
    the `refracted` tier, take the per-path target aspect and shadows of sim/perpath.py (`per_path_targets`,
    `per_path_shadows`) for every eigenray pair: each leg's own Snell-refracted arrival for a rigid target, each leg's
    own curved polyline for an occluder (`perpath.refracted_ray_paths`). False: the tier's own treatment, the earliest
    curved path for every pair (the default before sonar-rwcl, to the bit). It changes nothing on the other tiers.

    The per-path treatment works with `exact_ray_doppler` and with `target_pose_buffers` (sonar-rwcl): each pair's legs
    carry their own exact ray-triad velocity, and a buffered scatterer's hit time and acceleration are carried onto each
    of its pairs. A rigid target's per-pair aspect is evaluated at the scene's own pose for the ping (a pose buffer moves
    its scatterers, not its aspect model).
    """
    hfm_reseed_interval = _reseed.check(hfm_reseed_interval, "simulate_ping: hfm_reseed_interval")
    # Every kernel call of this ping takes it, sim/sources.py's included (reset at the end; a ping that raises leaves
    # it until the next ping sets its own, as sim/engine.py's collection).
    _reseed_token = _reseed._ping.set(hfm_reseed_interval)
    _kernel_token = None
    try:
        __import__("gpusonar.sim.mesh_targets", fromlist=["x"]).set_device_for_ping(backend)   # sonar-7n1z: mesh PO/SBR on the ping's device
        _timer.ping_begin()                  # opt-in stage timers (sim/stage_timer.py); nothing when off
        ran = _engine.begin_ping()           # what each stage ran on, into extra_json at the end (sim/engine.py, a-engrec)
        if ownship_pose_buffer is not None:
            p_own = ownship_pose_buffer.at(float(scenario_time))
            pose = make_pose(p_own.position, p_own.rpy, p_own.velocity, p_own.rates)
            acceleration = p_own.acceleration
        elif pose is None:
            pose = make_pose()
        if not (np.isfinite(pose.position).all() and np.isfinite(pose.velocity).all() and np.isfinite(pose.rpy).all()):
            # Project audit 2026-12: a NaN pose gave a record with a NaN in sample 0 of every channel (the kernel's window).
            raise ValueError("simulate_ping: the platform pose (position, velocity, rpy) must be finite")
        env = resolve_environment(environment, depth=pose.position[2])
        record = sonar.make_record(pose, sequence=sequence, sub_sequence=sub_sequence,
                                   time_ns=time_ns, environment=env, tx_pose=tx_pose)
        if ownship_pose_buffer is not None and ownship_pose_buffer.size() >= 2:
            t0_abs = float(scenario_time)
            win_dur = float(record.samples.start_time) + float(record.samples.n_samples) / max(float(record.samples.sample_rate), 1.0)
            dt_ins = (1.0 / float(ins_rate)) if ins_rate > 0.0 else 0.0
            nav = record.navigation
            nav.ins = ownship_pose_buffer.slice_ins(t0_abs, t0_abs + max(win_dur, float(record.transmit.waveform.duration)), dt_ins, True)
            record.navigation = nav
        c = record.environment.sound_speed
        # sonar-iiql: every eigenray set of this ping builds its apparent positions at the record's speed, the speed the
        # synthesis kernel times them with (sim/bellhop.py _kernel_speed); with a profile that is the speed at the array.
        _kernel_token = _bellhop_kernel.KERNEL_SPEED.set(float(c))
        if provider is None:
            provider = make_provider("free_field", c, engine=engine)
        else:
            _engine.check_provider(provider, engine, "simulate_ping")
        if hasattr(provider, "set_ping"):
            # Time-spread bounce paths fade with time and with the sonar's own speed.
            v = pose.velocity
            provider.set_ping(scenario_time, float(np.hypot(v[0], v[1])))
        _base_prov = getattr(provider, "reverberation_provider", provider)
        if getattr(_base_prov, "ocean_3d", None) is not None:
            _base_prov.ocean_3d.scenario_time = float(scenario_time)
        if record_environment_section:
            _populate_record_environment_section(record, provider, env, sonar, scenario_time)
        # The true board clock errors drive synthesis, then are cleared: the record a
        # processor receives does not know them (the sync stage estimates them).
        clocks = _set_board_clocks(record, sonar, truth=True, rng=rng)
        if clock_truth is not None:
            clock_truth.update(clocks)
        direct_cfg = overload_cfg = None
        if sonar.config["transmit"].get("direct_path") or sonar.config["receive"].get("overload") is not None:
            from . import sources as source_models
            direct_cfg = source_models.direct_path_config(sonar) if transmit else None
            overload_cfg = receiver.overload_config(sonar)
            receiver.report_gain_switch(record, overload_cfg)
        el_errors = receiver.draw_element_errors(sonar.n_elements, sonar)
        effective_channel_errors = receiver.channel_element_errors(record, el_errors, channel_errors)
        if effective_channel_errors is not None and effective_channel_errors.get("position") is not None:
            # True element position errors drive synthesis; the processor is not told.
            cal = record.calibration
            cal.position_offset = [tuple(p) for p in np.asarray(effective_channel_errors["position"], dtype=float)]
            record.calibration = cal
        coded = _coded_setup(sonar, record, direct_cfg=direct_cfg, cross_ping=cross_ping, beam_floor_db=beam_floor_db,
                             previous_pings=previous_pings) if transmit else None
        _timer.lap("setup")
        if transmit and len(scene) > 0:
            tx_position = np.array(record.tx_position())
            rx_reference = record.rx_positions().mean(axis=0)
            # Positions, amplitudes and velocities for this ping: aspect-dependent targets, glints
            # and seabed scattering models (Scene.modifiers) are worked out from where the sonar is.
            curved = _curved(provider)
            points, amplitudes, velocities = scene.evaluate(scenario_time, tx_position, rx_reference,
                                                            frequency=sonar.center_frequency, sound_speed=c,
                                                            apparent_sensor=None if curved is None else curved.apparent_sensor)
            tbufs = _resolve_target_pose_buffers(target_pose_buffers, len(points))
            point_accels = None
            point_hit_ts = None
            if tbufs:
                points = np.array(points, dtype=float, copy=True)
                velocities = np.zeros_like(points) if velocities is None else np.array(velocities, dtype=float, copy=True)
                point_accels = np.zeros_like(points)
                point_hit_ts = np.zeros(len(points), dtype=float)
                half_T = 0.5 * float(record.transmit.waveform.duration)
                tx_vel = np.asarray(record.geometry.tx_pose.velocity, dtype=float)
                tx_pos_mid = tuple(float(x) for x in (tx_position + tx_vel * half_T))
                for idx_pt, buf in tbufs.items():
                    ts_hit = float(buf.retarded_hit_delay(float(scenario_time), tx_pos_mid, float(c), half_T, 4))
                    p_hit = buf.at(float(scenario_time) + ts_hit)
                    points[idx_pt] = np.asarray(p_hit.position, dtype=float)
                    velocities[idx_pt] = np.asarray(p_hit.velocity, dtype=float)
                    point_accels[idx_pt] = np.asarray(p_hit.acceleration, dtype=float)
                    point_hit_ts[idx_pt] = ts_hit
            from . import perpath
            # The refracted tier (curved is not None) takes the per-path treatment by default since sonar-rwcl (the owner,
            # 2026-12-08; `synthesis.per_path_refracted: false` gives the tier's own earliest-path treatment of before, to
            # the bit): each pair's legs then come from that tier's own eigenrays, the shadows along each ray's curved
            # polyline (perpath.leg_visible -> refracted_ray_paths).
            per_path_tier = curved is None or bool(per_path_refracted)
            # With `exact_ray_doppler` and target pose ticks too (sonar-rwcl): each pairing call takes the exact ray-triad
            # velocity, and the pose buffers' hit times and accelerations are carried onto each kept pair
            # (`_retarded_shift`). Before, both switched the per-path treatment off (project audit 2026-12, item A2).
            per_path = (per_path_tier and (per_path_targets or per_path_shadows)
                        and perpath.applies(provider, scene, refracted=bool(per_path_refracted)))
            straight_amplitudes = amplitudes
            if scene.occluders and per_path and per_path_shadows:
                pass                                       # every leg is tested in perpath.per_path_two_way
            elif scene.occluders and curved is not None:
                # Shadowing along the curved paths (the refracted tier): every chord of the earliest path must be clear.
                seen = (scene.visible_along(*curved.earliest_paths(tx_position, points), tx_position, points)
                        & scene.visible_along(*curved.earliest_paths(rx_reference, points), rx_reference, points))
                amplitudes = np.where(seen, amplitudes, 0.0)
            elif scene.occluders:
                # Shadowing: a scatterer hidden from the projector or from the array returns nothing.
                seen = scene.visible(tx_position, points) & scene.visible(rx_reference, points)
                amplitudes = np.where(seen, amplitudes, 0.0)
            if scene.wakes and any(w.cast_curtain for w in scene.wakes):
                from .wakes import apply_wake_curtain
                amplitudes = apply_wake_curtain(
                    amplitudes, tx_position, rx_reference, points, scene.wakes,
                    scenario_time, sonar.center_frequency, sound_speed=c,
                    exclude_slices=scene.wake_slices,
                    # the refracted tier: the curtain's loss along the curved paths (sonar-xp9i phase 2)
                    tx_paths=None if curved is None else curved.earliest_paths(tx_position, points),
                    rx_paths=None if curved is None else curved.earliest_paths(rx_reference, points),
                )
            _timer.lap("scene_evaluate")
            aq = ap = None
            normals_now = scene.normals_at(scenario_time) if len(scene.normals) == len(scene) else None
            if per_path:
                c_tgt = _target_sound_speed(provider, points, float(c)) if exact_ray_doppler else None
                res = perpath.per_path_two_way(
                    provider, scene, scenario_time, tx_position, rx_reference, points, amplitudes, velocities, scene.lambert,
                    normals_now, frequency=sonar.center_frequency, sound_speed=c, aspect=per_path_targets,
                    shadows=per_path_shadows, engine=engine, straight=straight_amplitudes,
                    exact_ray_doppler=exact_ray_doppler, target_sound_speed=c_tgt, with_rows=bool(tbufs))
                if tbufs:
                    q, p, amp, vq, vp, rows, out_er, back_er = res
                    q, p, vq, vp, aq, ap = _retarded_shift(out_er, back_er, rows, q, p, vq, vp, point_accels, point_hit_ts,
                                                           exact_ray_doppler, c_tgt)
                else:
                    q, p, amp, vq, vp = res
            elif tbufs:
                from .propagation import pair_eigenrays
                out_er = provider.eigenrays(tx_position, points)
                back_er = provider.eigenrays(rx_reference, points)
                c_tgt = _target_sound_speed(provider, points, float(c)) if exact_ray_doppler else None
                q, p, amp, vq, vp = pair_eigenrays(
                    out_er, back_er, tx_position, rx_reference, amplitudes, velocities, scene.lambert, normals_now,
                    engine=engine, exact_ray_doppler=exact_ray_doppler, target_sound_speed=c_tgt)
                rows = perpath.kept_pairs(out_er, back_er, amplitudes, scene.lambert, normals_now)
                q, p, vq, vp, aq, ap = _retarded_shift(out_er, back_er, rows, q, p, vq, vp, point_accels, point_hit_ts,
                                                       exact_ray_doppler, c_tgt)
            else:
                c_tgt = _target_sound_speed(provider, points, float(c)) if exact_ray_doppler else None
                q, p, amp, vq, vp = two_way_paths(provider, tx_position, rx_reference, points, amplitudes,
                                                  velocities, scene.lambert, normals_now,
                                                  engine=engine, exact_ray_doppler=exact_ray_doppler,
                                                  target_sound_speed=c_tgt)
            _timer.lap("paths")
            if beam_floor_db is not None and len(amp):
                # Skip paths that leave and return far down both beam patterns: with narrow
                # beams most scatterers contribute nothing measurable to most pings.
                from . import reverb
                keep = np.ones(len(amp), dtype=bool)
                tx_gain = reverb.tx_power_pattern(record, np.asarray(core.rotation_ned(*record.geometry.tx_pose.rpy)))
                rx_gain = reverb.element_power_pattern(record.geometry.rx[0],
                                                       np.asarray(core.rotation_ned(*record.geometry.rx_pose.rpy)))
                gain = np.ones(len(amp))
                for fn, origin, target in ((tx_gain, tx_position, q), (rx_gain, rx_reference, p)):
                    if fn is not None:
                        d = target - origin
                        gain = gain * fn(d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12))
                keep = gain >= 10.0 ** (beam_floor_db / 10.0)
                q, p, amp = q[keep], p[keep], amp[keep]
                if vq is not None:
                    vq, vp = vq[keep], vp[keep]
                if aq is not None:
                    aq, ap = aq[keep], ap[keep]
            _timer.lap("beam_floor")
            static_add = None
            if static_scatterers == "convolution" and len(amp):
                # Opt-in (sonar-lnnh, `synthesis.static_scatterers: convolution`): the still, monostatic kept paths go through
                # the convolution synthesizer (sim/fast_seabed.py); the rest stay on the point kernel.
                from . import fast_seabed
                why = fast_seabed.static_unsupported(record, provider, coded=coded, accelerations=aq is not None,
                                                     retarded=bool(tbufs))
                if why is not None:
                    fast_seabed.log_once(("static", why), "synthesis.static_scatterers: convolution does not take %s; "
                                         "every scatterer stays on the point kernel", why)
                else:
                    still = np.ones(len(amp), dtype=bool) if vq is None else (~np.any(vq != 0.0, axis=1) & ~np.any(vp != 0.0, axis=1))
                    # Monostatic: the outbound and return points within STATIC_SAME_POINT_M (the pairing can round them
                    # apart in the last bits, differently in another frame; a test asking for exact equality split the paths
                    # between the two synthesizers by frame).
                    still &= np.max(np.abs(q - p), axis=1) <= fast_seabed.STATIC_SAME_POINT_M
                    if not still.all():
                        moving = sorted({lab for lab, m in scene.label_masks().items()
                                         if np.any(velocities[m] != 0.0)}) if len(velocities) == len(scene) else []
                        fast_seabed.log_once(("static-moving", tuple(moving)), "synthesis.static_scatterers: %d moving or "
                                             "bistatic paths (items %s) stay on the point kernel", int((~still).sum()),
                                             ", ".join(moving) or "?")
                    if still.any():
                        static_add = fast_seabed.add_static_paths(
                            record, q[still], amp[still], absorption=absorption_table(sonar, env, absorption_model),
                            spreading=spreading, engine=engine, backend=backend)
                        q, p, amp = q[~still], p[~still], amp[~still]
                        if vq is not None:
                            vq, vp = vq[~still], vp[~still]
            accel_kw = {} if aq is None else {"q_accel": aq, "p_accel": ap}
            if record.transmit.waveform.type == core.WaveformType.Arbitrary:
                # A sampled pulse: the same kernel reading the envelope table of sim/waveform.py
                # (C++, host or CUDA), or the NumPy reference when that engine is selected.
                from . import waveform as sampled
                how = sampled.synthesize(record, sonar.sampled_waveform, q, p, amp, vq, vp,
                                         absorption=absorption_table(sonar, env, absorption_model),
                                         spreading=spreading,
                                         platform_acceleration=tuple(float(a) for a in acceleration),
                                         backend=backend, engine=engine)
                _engine.ran("synthesis", "numpy" if how == "numpy" else _engine.on_backend(backend))
            elif _overlap.enabled(backend, provider, transmit, reverberation) and aq is None and coded is None:
                # On a device: the kernel runs on a worker thread while the reverberation is worked out (sim/overlap.py).
                _overlap.start(core.synthesize_into, record, q, p, amp, vq, vp,
                               absorption=absorption_table(sonar, env, absorption_model), spreading=spreading,
                               backend=backend, platform_acceleration=tuple(float(a) for a in acceleration),
                               **_reseed_kw(hfm_reseed_interval), **_tx_line_kwargs(record))
                _engine.ran("synthesis", _engine.on_backend(backend))
            else:
                _t_synth = _timer.start()
                for _ in _coded_beams(record, coded):         # once, unless coded transmit (SIM-2): once a beam
                    core.synthesize_into(record, q, p, amp, vq, vp,
                                         absorption=absorption_table(sonar, env, absorption_model),
                                         spreading=spreading, backend=backend,
                                         platform_acceleration=tuple(float(a) for a in acceleration),
                                         **_reseed_kw(hfm_reseed_interval), **_tx_line_kwargs(record), **accel_kw)
                _timer.stop("echo_synthesis.synthesize_into", _t_synth)
                _engine.ran("synthesis", _engine.on_backend(backend))
            _timer.lap("echo_synthesis")
        if transmit and len(scene) > 0 and static_add is not None:
            pending = _overlap.prepared()                 # as the convolution seabed below (sonar-lnnh)
            if pending is not None:
                pending.append(lambda add=static_add: add)
            else:
                _overlap.add_series(record, static_add)
        if transmit and getattr(scene, "fast_beds", None):
            # `synthesis: convolution` seabeds (sim/fast_seabed.py, sonar-43ov): impulse trains and one convolution per element.
            from . import fast_seabed
            if coded is not None or (getattr(provider, "basin", None) is not None):
                raise ValueError("seafloor synthesis: convolution: coded transmit and basin reverberation are not supported")
            bed = fast_seabed.add_fast_beds(record, scene, provider, tx_position=np.array(record.tx_position()),
                                            rx_reference=record.rx_positions().mean(axis=0),
                                            absorption=absorption_table(sonar, env, absorption_model), spreading=spreading,
                                            beam_floor_db=beam_floor_db, engine=engine, backend=backend)
            if bed is not None:
                pending = _overlap.prepared()            # a device synthesis still writing the record: add after it
                if pending is not None:
                    pending.append(lambda bed=bed: bed)
                else:
                    _overlap.add_series(record, bed)
            _timer.lap("fast_seabed")
        from .. import taps
        taps.sim_tap(record, "echoes")
        if transmit and getattr(provider, "basin", None) is not None:      # `basin_reverberation` (sim/basin.py): the echoes' late tail
            provider.basin.after_echoes(record, sonar, provider, scenario_time, environment=env, absorption_model=absorption_model, backend=backend, engine=engine)
        _timer.lap("echo_taps_and_basin")
        items = list(reverberation or []) if transmit else []
        taps.sim_item_tap(record, "reverberation_start")           # opt-in per-item taps (taps.sim_capture per_item); read only
        for _ in _coded_beams(record, coded if items else None, rng):     # once a beam in coded transmit (SIM-2)
            _add_reverberation_items(record, sonar, items, env, provider, absorption_model, rng, backend, engine, tap_items=True,
                                     prepared=_overlap.prepared(), scenario_time=float(scenario_time))
        _overlap.finish(record)                                   # each item's series in order, the echoes in, then the series
        cross_cfg = check_cross_ping(cross_ping)
        cross_applied = 0
        if cross_cfg is not None and previous_pings:
            cross_applied = _synthesize_cross_ping_into(
                record, sonar, pose, scene, env, provider, absorption_model,
                spreading=spreading, acceleration=acceleration, beam_floor_db=beam_floor_db,
                reverberation_items=list(reverberation or []), scenario_time=scenario_time,
                previous_pings=previous_pings, cross_cfg=cross_cfg,
                rng=cross_rng or rng or np.random.default_rng(), backend=backend, engine=engine,
                hfm_reseed_interval=hfm_reseed_interval, per_path_targets=per_path_targets,
                per_path_shadows=per_path_shadows, per_path_refracted=per_path_refracted)
        _timer.lap("cross_ping")
        if sources:
            # One-way sound of radiating sources (sim/sources.py), with the true clocks and
            # element positions still in the record.
            from . import sources as source_models
            source_models.add_sources(record, sonar, sources, provider, environment=env, absorption_model=absorption_model,
                                      scenario_time=scenario_time, rng=rng, backend=backend, engine=engine,
                                      spreading=spreading, acceleration=acceleration)
        _timer.lap("sources")
        pre_window = None
        truth = None
        if front_end_truth is not None and (direct_cfg is not None or overload_cfg is not None):
            truth = front_end_truth if isinstance(front_end_truth, dict) else {}
            if truth is not front_end_truth:
                front_end_truth.append(truth)
        if direct_cfg is not None:
            # The projector heard directly: a one-way source at its own position, with the true
            # clocks and element positions still in the record.
            direct_kwargs = dict(environment=env, absorption_model=absorption_model, scenario_time=scenario_time,
                                 backend=backend, engine=engine, spreading=spreading, acceleration=acceleration)
            direct = source_models.direct_arrival(record, sonar, provider, direct_cfg, **direct_kwargs)
            s = record.samples
            if direct is not None:
                kind = s.kind
                s.array = s.array + direct.astype(s.array.dtype)
                s.kind = kind
                record.samples = s
                taps.sim_tap(record, "direct_arrival", direct)
            if truth is not None and truth.get("arrays"):
                truth["direct"] = direct
            n_pre = int(np.ceil(s.start_time * s.sample_rate - 1e-9))
            if overload_cfg is not None and n_pre > 0:
                # From the transmit to the opening of the window, on the same sample clock.
                pre_window = source_models.direct_arrival(record, sonar, provider, direct_cfg, **direct_kwargs,
                                                          window=(s.start_time - n_pre / s.sample_rate, n_pre))
                if pre_window is None:
                    pre_window = np.zeros((s.n_channels, n_pre))
                pre_window = receiver.apply_channel_factors(np.asarray(pre_window, dtype=float), effective_channel_errors)
                ref = sonar.config["receive"].get("reference")
                if ref and ref.get("dedicated"):
                    for channel in ref["channels"]:           # a reference input has no hydrophone on it
                        if channel in record.metadata.channel_element:
                            pre_window[record.metadata.channel_element.index(channel)] = 0.0
        _timer.lap("direct_arrival")
        taps.sim_tap(record, "reverberation")
        if transmit:
            receiver.add_reference_signal(record, sonar, clocks)
        _set_board_clocks(record, sonar, truth=False)
        if effective_channel_errors is not None:
            receiver.apply_channel_errors(record, effective_channel_errors)
        if ins_rate > 0.0 and ownship_pose_buffer is None:
            _add_true_ins(record, np.asarray(acceleration, dtype=float), ins_rate)
        taps.sim_tap(record, "reference_and_clocks")
        _timer.lap("reference_and_clocks")
        samples = record.samples.array
        if noise_rms > 0.0:
            samples = receiver.add_noise(samples, noise_rms, rng or np.random.default_rng())
        if noise_spectrum is not None:
            # Ambient noise with a spectrum (dB re 1 uPa^2/Hz against Hz) and the coherence of
            # an isotropic field across the array.
            from . import noise as noise_models
            rx_cfg = sonar.config["receive"]
            sens = float(rx_cfg.get("sensitivity_db") or 0.0) + float(rx_cfg.get("gain_db", 0.0))
            # `receiver.ambient_noise`: `coherence: isotropic` (default) | `surface` | `independent` between hydrophones,
            # `spectrum: shaped` (default: the configured spectrum across the record's band) | `flat` (its level at the
            # centre frequency). Real-passband and baseband records follow the same two choices (D-103).
            opts = noise_options or {}
            coherence = str(opts.get("coherence", noise_models.DEFAULT_COHERENCE))
            shape = str(opts.get("spectrum", "shaped"))
            if coherence not in noise_models.COHERENCE_MODELS or shape not in ("shaped", "flat"):
                raise ValueError(f"receiver.ambient_noise: coherence is one of {', '.join(noise_models.COHERENCE_MODELS)} and spectrum is shaped or flat "
                                 f"(got {coherence!r}, {shape!r})")
            stats = noise_models.noise_statistics(noise_statistics)
            # White, sample-by-sample statistics (alpha-stable; K with no correlation time) keep their own generator: a
            # colouring or mixing filter would change the distribution they are asked for.
            white_statistics = stats is not None and (stats["model"] == "alpha_stable" or not stats["correlation_time"] > 0.0)
            if np.iscomplexobj(samples) and not white_statistics and not (coherence == "independent" and shape == "flat"):
                # A baseband record covers a band `sample_rate` wide about the carrier: the configured spectrum across
                # that band, and between hydrophones the coherence the real-passband path gives (sim/noise.py
                # `baseband_gaussian_noise`). Closely spaced hydrophones then share noise, as they do at sea.
                fc_bb = record.samples.center_frequency
                spectrum = noise_models.flat_spectrum(noise_spectrum, fc_bb) if shape == "flat" else noise_spectrum
                g = rng or np.random.default_rng()
                ambient = noise_models.baseband_gaussian_noise(samples.shape[1], record.samples.sample_rate, fc_bb, spectrum, g,
                                                               positions=record.rx_positions(), sound_speed=c, sensitivity_db=sens, coherence=coherence)
                if stats is not None:                       # K with a correlation time: the texture on the Gaussian field
                    ambient = ambient * noise_models.gamma_texture(samples.shape[1], record.samples.sample_rate, stats["shape"], stats["correlation_time"],
                                                                   g, samples.shape[0], stats["common"]).astype(np.float32)
                samples = samples + ambient.astype(samples.dtype)
            elif np.iscomplexobj(samples):
                # `coherence: independent, spectrum: flat` (what every baseband record had before D-103), and the white
                # statistics: white noise at the spectrum level of the centre frequency, independent between channels
                # (true of an isotropic field at half-wavelength spacing only). The complex envelope carries twice
                # the power of the real signal in that band.
                fs_bb = record.samples.sample_rate
                level = float(np.asarray(noise_spectrum(np.array([record.samples.center_frequency])))[0])
                sigma = np.sqrt(2.0 * 10.0 ** (level / 10.0) * fs_bb) * 10.0 ** (sens / 20.0)
                g = rng or np.random.default_rng()
                ambient = (sigma / np.sqrt(2.0)) * (
                    g.standard_normal(samples.shape) + 1j * g.standard_normal(samples.shape)).astype(samples.dtype)
                if stats is not None and stats["model"] == "alpha_stable":
                    # Impulsive noise: independent symmetric alpha-stable real and imaginary parts
                    # with the scale of the Gaussian parts they replace (identical at alpha = 2).
                    ambient = (noise_models.alpha_stable(stats["alpha"], sigma / 2.0, samples.shape, g)
                               + 1j * noise_models.alpha_stable(stats["alpha"], sigma / 2.0, samples.shape, g)).astype(samples.dtype)
                elif stats is not None:
                    # K-distributed noise (`ambient_noise.statistics`, sim/noise.py): the gamma
                    # texture on the complex envelope; white here, so no filter follows it.
                    slow = stats["correlation_time"] > 0.0
                    ambient = ambient * noise_models.gamma_texture(
                        samples.shape[1], fs_bb, stats["shape"], stats["correlation_time"], g, samples.shape[0],
                        stats["common"] if slow else False).astype(np.float32)
                samples = samples + ambient
            else:
                spectrum = noise_models.flat_spectrum(noise_spectrum, sonar.center_frequency) if shape == "flat" else noise_spectrum
                samples = samples + noise_models.k_noise(
                    samples.shape[1], record.samples.sample_rate, spectrum, rng or np.random.default_rng(),
                    noise_statistics, positions=record.rx_positions(), sound_speed=c, sensitivity_db=sens, coherence=coherence)
        if self_noise:
            # `receiver.self_noise` (opt-in, sonar-lhd7): the receiver's own noise referred to the water, white at its level
            # at the record's centre frequency (Mellen 1952 takes F and eta constant over a band with f >> df), independent
            # between channels, added in power to whatever ambient noise the scene has. Units: the sonar's sensitivity, or
            # for an uncalibrated chain `reference_source_level_db` (the echo of a 0 dB target at 1 m is that source level).
            from . import noise as noise_models
            rx_cfg = sonar.config["receive"]
            if rx_cfg.get("sensitivity_db") is not None:
                sens_self = float(rx_cfg["sensitivity_db"]) + float(rx_cfg.get("gain_db", 0.0))
            elif self_noise.get("reference_source_level_db") is not None:
                sens_self = 20.0 * np.log10(sonar.amplitude_at_1m() / np.sqrt(2.0)) - float(self_noise["reference_source_level_db"])
            else:
                raise ValueError("receiver.self_noise on an uncalibrated sonar (no receive.sensitivity_db) needs reference_source_level_db")
            fc_self = record.samples.center_frequency if np.iscomplexobj(samples) else sonar.center_frequency
            n0 = 10.0 ** ((float(noise_models.self_noise_level_db(self_noise, fc_self)) + sens_self) / 10.0)
            # Its own generator (run_scenario: seeded from the scene's seed), so that switching it on leaves every other
            # random draw of the run (scene, reverberation, ambient noise) as it was.
            g = self_noise_rng or rng or np.random.default_rng()
            fs_self = record.samples.sample_rate
            if np.iscomplexobj(samples):
                sigma = np.sqrt(n0 * fs_self)                                # per real component: E|x|^2 = 2 N0 fs
                samples = samples + (sigma * (g.standard_normal(samples.shape) + 1j * g.standard_normal(samples.shape))).astype(samples.dtype)
            else:
                samples = samples + (np.sqrt(n0 * fs_self / 2.0) * g.standard_normal(samples.shape)).astype(samples.dtype)
        if fitted_noise:
            # `receiver.ambient_noise: {model: fitted, file: ...}`: noise with the spectrum, the
            # coherence between hydrophones and the tail of a recording (sim/noise_fit.py), in the
            # recording's sample units (`gain_db` rescales). Added after synthesis on either engine.
            from . import noise_fit
            fc_noise = record.samples.center_frequency if np.iscomplexobj(samples) else 0.0
            samples = samples + noise_fit.scenario_noise(
                fitted_noise, samples.shape[1], record.samples.sample_rate, rng or np.random.default_rng(),
                n_channels=samples.shape[0], center_frequency=fc_noise).astype(samples.dtype)
        taps.sim_tap(record, "noise", samples)
        _timer.lap("noise")
        analog_cfg = receiver.analog_filter_config(sonar)
        if analog_cfg is not None:
            samples = receiver.apply_analog_filter(record, samples, analog_cfg)
        if overload_cfg is not None:
            # The front end with limits (the record's gain ramp is applied inside it).
            samples = receiver.apply_front_end(record, samples, overload_cfg, pre=pre_window, truth=truth,
                                               arrays=bool(truth is not None and truth.get("arrays")))
        else:
            samples = receiver.apply_hardware_tvg(record, samples)
        impair_cfg = receiver.impairments_config(sonar)
        if impair_cfg is not None:
            samples = receiver.apply_impairments(record, samples, impair_cfg, rng=rng)
        taps.sim_tap(record, "hardware_gain", samples)
        _timer.lap("receiver_gain")
        if adc:
            samples = receiver.apply_adc(record, samples)
        taps.sim_tap(record, "adc", samples)
        _timer.lap("adc")
        s = record.samples
        kind = s.kind
        s.array = samples
        s.kind = kind
        record.samples = s
        _engine.end_ping(record, ran)
    finally:
        _reseed._ping.reset(_reseed_token)
        if _kernel_token is not None:
            _bellhop_kernel.KERNEL_SPEED.reset(_kernel_token)
    used = _reseed.used(hfm_reseed_interval, backend) if record.transmit.waveform.type == core.WaveformType.Hfm else None
    if used is not None and used != _reseed.LEGACY:
        extra = json.loads(record.metadata.extra_json or "{}")
        extra.setdefault("gpusonar", {})["hfm_reseed_interval"] = used
        meta = record.metadata
        meta.extra_json = json.dumps(extra)
        record.metadata = meta
    if cross_cfg is not None:
        extra = json.loads(record.metadata.extra_json or "{}")
        extra.setdefault("gpusonar", {})["cross_ping"] = {
            "lookback_pings": int(cross_cfg["lookback_pings"]),
            "applied_pings": int(cross_applied),
            "echoes": bool(cross_cfg["echoes"]),
            "reverberation": bool(cross_cfg["reverberation"]),
        }
        meta = record.metadata
        meta.extra_json = json.dumps(extra)
        record.metadata = meta
    _timer.lap("record_assembly")
    _timer.ping_end()
    return record


def _add_reverberation_items(record: "core.PingRecord", tx_sonar: SonarModel, items: list, env: dict,
                             provider, absorption_model: str, rng: np.random.Generator | None,
                             backend, engine: str | None, *, tap_items: bool = False, prepared: list | None = None,
                             scenario_time: float = 0.0) -> None:
    """Synthesise boundary reverberation items for `tx_sonar`'s band into `record`."""
    from .. import taps
    from . import reverb
    for item_index, item in enumerate(items):
        w = tx_sonar.waveform_config
        fc = 0.5 * (float(w["f_start"]) + float(w.get("f_stop", w["f_start"])))
        alpha = float(acoustics.absorption(fc, *site.water(env), absorption_model))
        side = site._reverb_boundary(item)
        item, strength, offset = reverberation_item_strength(item, fc, env, provider)
        extra = {"scenario_time": float(scenario_time)}
        if side is not None:
            extra["boundary"] = side
        if item.get("wind_speed") is not None or env.get("wind_speed") is not None:
            extra["wind_speed"] = float(item.get("wind_speed", env.get("wind_speed")))
        if item.get("geometry") is not None:
            extra["geometry"] = str(item["geometry"])
        if item.get("n_elevation") is not None:
            extra["n_elevation"] = int(item["n_elevation"])
        if item.get("max_doppler_bins") is not None:
            extra["max_doppler_bins"] = int(item["max_doppler_bins"])
        if item.get("azimuth_subsamples") is not None:
            extra["azimuth_subsamples"] = int(item["azimuth_subsamples"])
        if item.get("strength_map") is not None:
            m = item["strength_map"]
            extra["strength_map"] = m if callable(m) else reverb.reverb_bistatic.table_strength_map(
                m["range"], m["offset_db"], m.get("azimuth_deg"), m.get("origin", (0.0, 0.0)))
        if item.get("statistics") is not None:
            extra["statistics"] = dict(item["statistics"])
        if item.get("k_shape") is not None:
            extra["k_shape"] = float(item["k_shape"])
        if item.get("correlation_length_m") is not None:
            extra["correlation_length_m"] = item["correlation_length_m"]
        if item.get("decorrelation_time_s") is not None:
            extra["decorrelation_time_s"] = float(item["decorrelation_time_s"])
        if item.get("world_seed") is not None:
            extra["world_seed"] = int(item["world_seed"])
        if item.get("guard") is not None:
            extra["guard"] = float(item["guard"])
        if item.get("band_taper") is not None:
            extra["band_taper"] = bool(item["band_taper"])
        if item.get("bathymetry") is not None:
            extra["bathymetry"] = item["bathymetry"]
            item = dict(item, boundary_z=item.get("boundary_z", 0.0))
        if item.get("shadowing") is not None:
            extra["shadowing"] = bool(item["shadowing"])
        if item.get("bottom_bounces") is not None:
            extra["bottom_bounces"] = str(item["bottom_bounces"])
        elif item.get("relief_multi_bounce"):
            extra["bottom_bounces"] = "include"
        if item.get("scatterer_motion") is not None:
            extra["scatterer_motion"] = dict(item["scatterer_motion"])
        if item.get("doppler") is not None:
            extra["doppler"] = str(item["doppler"])
        rev_provider = getattr(provider, "reverberation_provider", provider)
        ocean_3d = getattr(rev_provider, "ocean_3d", None)
        if (ocean_3d is not None and ocean_3d.is_active and extra.get("bathymetry") is None
                and item.get("model", "lambert") != "volume" and float(item["boundary_z"]) > 0.0
                and extra.get("geometry") == "bistatic"):
            tx_xy = np.asarray(record.tx_position(), dtype=float)[:2]
            rx_xy = record.rx_positions().mean(axis=0)[:2]
            if float(np.hypot(*(tx_xy - rx_xy))) <= 1.0:
                extra["bathymetry"] = lambda x, y, _d=float(item["boundary_z"]): np.full(
                    np.broadcast(x, y).shape, _d, dtype=float
                )
        _timer.prefix(f"reverberation_{item_index}_{item.get('model', 'lambert')}" if tap_items else None)
        reverb.add_reverberation(record, rev_provider, float(item["boundary_z"]),
                                 float(item.get("mu_db", -29.0)) + offset,
                                 rng or np.random.default_rng(), n_azimuth=item.get("n_azimuth"),
                                 strength=strength,
                                 absorption_db_per_m=alpha, max_range=item.get("max_range"), backend=backend,
                                 engine=engine, prepared=prepared, **extra)
        _timer.prefix(None)
        if tap_items:
            taps.sim_item_tap(record, f"reverberation_item_{item_index}",
                              lambda i=item_index, it=item: {"index": i, "model": str(it.get("model", "lambert")),
                                                             "boundary": site._reverb_boundary(it), "boundary_z": it.get("boundary_z")})
            _timer.lap(f"reverberation_{item_index}_{item.get('model', 'lambert')}")


def _synthesize_cross_ping_into(
    record: "core.PingRecord", rx_sonar: SonarModel, rx_pose: "core.Pose", scene: Scene,
    env: dict, provider, absorption_model: str, *, spreading: bool, acceleration,
    beam_floor_db: float | None, reverberation_items: list, scenario_time: float,
    previous_pings: list, cross_cfg: dict, rng: np.random.Generator, backend, engine: str | None,
    hfm_reseed_interval: int | None = None, per_path_targets: bool = False, per_path_shadows: bool = False,
    per_path_refracted: bool = False,
) -> int:
    """Add late-arriving echoes and boundary reverberation from preceding transmissions into `record`
    (in pre-TVG, pre-ADC hydrophone units, coherent with `record`'s board clocks and baseband phase).

    `per_path_targets`, `per_path_shadows`, `per_path_refracted`: the ping's own synthesis keys (simulate_ping passes
    them on since sonar-rwcl): a ghost's rigid targets and shadows are then taken per eigenray pair as the ping's own
    echoes are (sim/perpath.py), from the earlier transmitter to the present array. Before, a ghost kept the straight
    line (the refracted tier: the earliest curved path); all three false gives that."""
    c = record.environment.sound_speed
    applied = 0
    for prev in previous_pings[-int(cross_cfg["lookback_pings"]):]:
        if not prev.get("transmit", True):
            continue
        prev_t = float(prev["scenario_time"])
        dt = float(scenario_time - prev_t)
        if dt <= 0.0:
            continue
        prev_sonar: SonarModel = prev["sonar"]
        tx_pose_j = prev.get("tx_pose") or prev["pose"]
        tx_template = prev_sonar.make_record(
            tx_pose_j, sequence=int(prev.get("sequence", 0)), sub_sequence=int(prev.get("sub_sequence", 0)),
            time_ns=int(prev.get("time_ns", 0)), environment=env, tx_pose=tx_pose_j)
        # Shift rx_pose back to prev_t so rx_pos(dt + tau_i) == rx_pose.position + rx_pose.velocity * tau_i.
        rx_pose_at_tj = make_pose(
            np.asarray(rx_pose.position, dtype=float) - np.asarray(rx_pose.velocity, dtype=float) * dt,
            np.asarray(rx_pose.rpy, dtype=float) - np.asarray(rx_pose.rates, dtype=float) * dt,
            rx_pose.velocity,
            rx_pose.rates,
        )
        ghost = rx_sonar.make_record(
            rx_pose_at_tj, sequence=int(record.metadata.sequence), sub_sequence=int(record.metadata.sub_sequence),
            time_ns=int(prev.get("time_ns", 0)), environment=env, tx_pose=tx_pose_j)
        ghost.transmit = tx_template.transmit
        _copy_beam_block(tx_template, ghost)
        g_geo = ghost.geometry
        g_geo.tx = tx_template.geometry.tx
        g_geo.tx_pose = tx_template.geometry.tx_pose
        ghost.geometry = g_geo
        gs = ghost.samples
        gs.start_time = float(record.samples.start_time + dt)
        ghost.samples = gs
        # Match element position offsets and board clock timeline at t = prev_t + dt + tau_i.
        ghost.calibration = record.calibration
        g_meta = ghost.metadata
        g_boards = g_meta.boards
        r_boards = record.metadata.boards
        for bi in range(min(len(g_boards), len(r_boards))):
            g_boards[bi].clock_offset = float(r_boards[bi].clock_offset - r_boards[bi].clock_drift_ppm * 1e-6 * dt)
            g_boards[bi].clock_drift_ppm = float(r_boards[bi].clock_drift_ppm)
        g_meta.boards = g_boards
        ghost.metadata = g_meta

        if cross_cfg["echoes"] and len(scene) > 0:
            if hasattr(provider, "set_ping"):
                provider.set_ping(prev_t, float(np.hypot(tx_pose_j.velocity[0], tx_pose_j.velocity[1])))
            tx_pos_j = np.array(ghost.tx_position(0.0))
            rx_ref_i = np.array(record.rx_positions(0.0)).mean(axis=0)
            curved = _curved(provider)
            points, amplitudes, velocities = scene.evaluate(
                prev_t, tx_pos_j, rx_ref_i, frequency=prev_sonar.center_frequency, sound_speed=c,
                apparent_sensor=None if curved is None else curved.apparent_sensor)
            from . import perpath
            ghost_per_path = ((curved is None or bool(per_path_refracted)) and (per_path_targets or per_path_shadows)
                              and perpath.applies(provider, scene, refracted=bool(per_path_refracted)))
            straight_amplitudes = amplitudes
            if scene.occluders and ghost_per_path and per_path_shadows:
                pass                                   # every leg is tested in perpath.per_path_two_way
            elif scene.occluders and curved is not None:
                seen = (scene.visible_along(*curved.earliest_paths(tx_pos_j, points), tx_pos_j, points)
                        & scene.visible_along(*curved.earliest_paths(rx_ref_i, points), rx_ref_i, points))
                amplitudes = np.where(seen, amplitudes, 0.0)
            elif scene.occluders:
                seen = scene.visible(tx_pos_j, points) & scene.visible(rx_ref_i, points)
                amplitudes = np.where(seen, amplitudes, 0.0)
            if scene.wakes and any(w.cast_curtain for w in scene.wakes):
                from .wakes import apply_wake_curtain
                amplitudes = apply_wake_curtain(
                    amplitudes, tx_pos_j, rx_ref_i, points, scene.wakes,
                    prev_t, prev_sonar.center_frequency, sound_speed=c,
                    exclude_slices=scene.wake_slices,
                    tx_paths=None if curved is None else curved.earliest_paths(tx_pos_j, points),
                    rx_paths=None if curved is None else curved.earliest_paths(rx_ref_i, points),
                )
            ghost_normals = scene.normals_at(prev_t) if len(scene.normals) == len(scene) else None
            if ghost_per_path:
                q, p, amp, vq, vp = perpath.per_path_two_way(
                    provider, scene, prev_t, tx_pos_j, rx_ref_i, points, amplitudes, velocities, scene.lambert,
                    ghost_normals, frequency=prev_sonar.center_frequency, sound_speed=c, aspect=per_path_targets,
                    shadows=per_path_shadows, engine=engine, straight=straight_amplitudes)
            else:
                q, p, amp, vq, vp = two_way_paths(
                    provider, tx_pos_j, rx_ref_i, points, amplitudes, velocities, scene.lambert, ghost_normals,
                    engine=engine)
            if beam_floor_db is not None and len(amp):
                from . import reverb
                tx_gain = reverb.tx_power_pattern(
                    ghost, np.asarray(core.rotation_ned(*ghost.geometry.tx_pose.rpy)))
                rx_gain = reverb.element_power_pattern(
                    record.geometry.rx[0], np.asarray(core.rotation_ned(*rx_pose.rpy)))
                gain = np.ones(len(amp))
                for fn, origin, target in ((tx_gain, tx_pos_j, q), (rx_gain, rx_ref_i, p)):
                    if fn is not None:
                        d = target - origin
                        gain = gain * fn(d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12))
                keep = gain >= 10.0 ** (beam_floor_db / 10.0)
                q, p, amp = q[keep], p[keep], amp[keep]
                if vq is not None:
                    vq, vp = vq[keep], vp[keep]
            if ghost.transmit.waveform.type == core.WaveformType.Arbitrary:
                from . import waveform as sampled
                how = sampled.synthesize(
                    ghost, prev_sonar.sampled_waveform, q, p, amp, vq, vp,
                    absorption=absorption_table(prev_sonar, env, absorption_model),
                    spreading=spreading, platform_acceleration=tuple(float(a) for a in acceleration),
                    backend=backend, engine=engine)
                _engine.ran("synthesis", "numpy" if how == "numpy" else _engine.on_backend(backend))
            else:
                core.synthesize_into(
                    ghost, q, p, amp, vq, vp,
                    absorption=absorption_table(prev_sonar, env, absorption_model),
                    spreading=spreading, backend=backend,
                    platform_acceleration=tuple(float(a) for a in acceleration),
                    **_reseed_kw(hfm_reseed_interval), **_tx_line_kwargs(ghost))
                _engine.ran("synthesis", _engine.on_backend(backend))
            if getattr(provider, "basin", None) is not None:
                provider.basin.after_echoes(
                    ghost, prev_sonar, provider, prev_t, environment=env,
                    absorption_model=absorption_model, backend=backend, engine=engine)

        if cross_cfg["reverberation"] and reverberation_items:
            if hasattr(provider, "set_ping"):
                provider.set_ping(prev_t, float(np.hypot(tx_pose_j.velocity[0], tx_pose_j.velocity[1])))
            g_geo = ghost.geometry
            g_geo.rx_pose = rx_pose
            ghost.geometry = g_geo
            _add_reverberation_items(
                ghost, prev_sonar, reverberation_items, env, provider,
                absorption_model, rng, backend, engine, tap_items=False, scenario_time=prev_t)

        if hasattr(provider, "set_ping"):
            provider.set_ping(scenario_time, float(np.hypot(rx_pose.velocity[0], rx_pose.velocity[1])))

        contrib = ghost.samples.array
        if record.samples.kind == core.SampleKind.ComplexBaseband:
            contrib = contrib * np.exp(2j * np.pi * record.samples.center_frequency * dt)
        s_rec = record.samples
        kind = s_rec.kind
        s_rec.array = s_rec.array + contrib.astype(s_rec.array.dtype)
        s_rec.kind = kind
        record.samples = s_rec
        applied += 1
    return applied



def _noise_spectrum(cfg):
    """Spectrum callable from a scenario's `receiver.ambient_noise` mapping:
    {level_db: 45} for a flat spectrum, or {wind_speed: 5, shipping: 0.5} for the Wenz fit. Opt-in (sonar-z25q):
    `rain_rate_mm_hr` (2-200; absent or 0: no rain, the spectrum below unchanged) adds Ma, Nystuen and Lien's (2005) rain
    noise at the mapping's `wind_speed`, summed in power (sim/noise.py `with_rain`; 1-50 kHz only)."""
    base = _base_noise_spectrum(cfg)
    rain = (cfg or {}).get("rain_rate_mm_hr")
    if rain and (cfg or {}).get("model") == "fitted":
        raise ValueError("receiver.ambient_noise: rain_rate_mm_hr does not combine with model: fitted (a recording's noise)")
    if base is None or not rain:
        return base
    from . import noise as noise_models
    return noise_models.with_rain(base, float(rain), float(cfg.get("wind_speed", site.DEFAULT_WIND_SPEED_M_S)))


def _base_noise_spectrum(cfg):
    if not cfg or cfg.get("model") == "fitted":
        return None
    from . import noise as noise_models
    if "level_db" in cfg:
        level = float(cfg["level_db"])
        return lambda f: np.full_like(np.asarray(f, dtype=float), level)
    if cfg.get("components") is not None or cfg.get("extra"):
        # Opt-in (sonar-z5oc): a subset of the Wenz terms and/or given spectra, summed in power (gpusonar/ambient.py).
        from .. import ambient
        return ambient.spectrum_from_config(cfg)
    return lambda f: noise_models.wenz_spectrum_db(f, float(cfg.get("wind_speed", site.DEFAULT_WIND_SPEED_M_S)),
                                                    float(cfg.get("shipping", site.DEFAULT_SHIPPING)))


def _self_noise(cfg, sonar):
    """`receiver.self_noise`: absent or false: none (today's records); true: the sonar's `receive.self_noise` figures;
    a mapping: those figures with the mapping's keys on top (or the mapping alone when the sonar has none)."""
    if cfg is None or cfg is False:
        return None
    figures = dict(sonar.config["receive"].get("self_noise") or {})
    if cfg is True:
        if not figures:
            raise ValueError(f"receiver.self_noise: true, but sonar {sonar.name!r} has no receive.self_noise")
        return figures
    if not isinstance(cfg, dict):
        raise ValueError("receiver.self_noise: true, false or a mapping")
    if "level_db" in cfg:                                     # one form or the other: the scenario's wins
        figures = {k: v for k, v in figures.items() if k not in ("noise_figure_db", "efficiency", "temperature_k")}
    elif "noise_figure_db" in cfg or "efficiency" in cfg:
        figures.pop("level_db", None)
    return {**figures, **cfg}


def _add_true_ins(record, accel: np.ndarray, rate: float) -> None:
    """Attach error-free INS samples covering the receive window (true trajectory)."""
    s = record.samples
    t_end = s.start_time + s.n_samples / s.sample_rate
    pose = record.geometry.rx_pose
    p0, v0 = np.array(pose.position), np.array(pose.velocity)
    out = []
    for t in np.arange(0.0, t_end + 1.5 / rate, 1.0 / rate):
        a = core.InsSample()
        a.t = float(t)
        a.position = tuple(p0 + v0 * t + 0.5 * accel * t * t)
        a.rpy = tuple(np.array(pose.rpy) + np.array(pose.rates) * t)
        a.velocity = tuple(v0 + accel * t)
        a.rates = pose.rates
        out.append(a)
    nav = record.navigation
    nav.ins = out
    record.navigation = nav


def _set_board_clocks(record, sonar: SonarModel, truth: bool, rng=None) -> dict:
    """Write the boards' true clock errors into the record (truth=True) or clear them.
    Returns the truth: {"offset": [...], "drift_ppm": [...]} per board. Each ping draws
    its own jitter on top of the configured offset."""
    meta = record.metadata
    boards = meta.boards
    offsets, drifts = [], []
    for board, cfg in zip(boards, sonar.boards):
        offset = float(cfg.get("clock_offset", 0.0))
        jitter = float(cfg.get("jitter_rms", 0.0))
        if truth and jitter > 0.0 and rng is not None:
            offset += jitter * float(rng.standard_normal())
        drift = float(cfg.get("clock_drift_ppm", 0.0))
        board.clock_offset = offset if truth else 0.0
        board.clock_drift_ppm = drift if truth else 0.0
        offsets.append(offset)
        drifts.append(drift)
    meta.boards = boards
    record.metadata = meta
    return {"offset": offsets, "drift_ppm": drifts}


@dataclass
class Collection:
    """A multi-ping run with a true trajectory and what navigation reported."""

    records: list            # poses as navigation reported them (what a processor gets)
    true_positions: np.ndarray   # [n + 1, 3] true platform position at each transmit (one extra node)
    nav_positions: np.ndarray    # [n, 3]
    times: np.ndarray            # [n] transmit times, s
    scene: Scene


def smooth_disturbance(n: int, rms: float, correlation_pings: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth zero-mean random sequence: white noise through a Gaussian filter, scaled to `rms`."""
    if rms <= 0.0:
        return np.zeros(n)
    pad = int(4 * correlation_pings) + 1
    white = rng.standard_normal(n + 2 * pad)
    k = np.arange(-pad, pad + 1)
    kernel = np.exp(-0.5 * (k / correlation_pings) ** 2)
    out = np.convolve(white, kernel / kernel.sum(), mode="same")[pad:pad + n]
    out -= out[0]                       # start on the nominal track
    return out * rms / max(out.std(), 1e-12)


def simulate_collection(sonar: SonarModel, scene: Scene, *, n_pings: int, interval: float,
                        start=(0.0, 0.0, -15.0), speed: float = 1.2, sway_rms: float = 0.0,
                        heave_rms: float = 0.0, correlation_pings: float = 8.0,
                        nav_knows_disturbance: bool = False, dvl_altitude_noise: float = 0.0,
                        environment: dict | None = None, rng: np.random.Generator | None = None,
                        seafloor_depth: float = 0.0, backend=core.Backend.Host,
                        stop_and_go: bool = False, attitude=None, **ping_kwargs) -> Collection:
    """Fly a straight line along +x with sway (y) and heave (z) disturbances.

    The true trajectory is piecewise linear: during ping i the platform moves at
    v_i = (p_{i+1} - p_i) / interval, the paper's first-order kinematic model. Echoes are
    synthesised from the truth. Each record then carries what navigation would report:
    the nominal straight track (unless `nav_knows_disturbance`), plus a DVL sample with
    the true altitude and surge speed. With `stop_and_go` (a rail) the platform stands
    still during each ping; the disturbances are then position errors of the rail.
    `attitude`, when given, is the true roll, pitch, yaw of each ping (shape (n_pings, 3),
    rad), held constant during the ping; navigation (the INS) reports it exactly. None:
    level. The DVL's velocity_body stays (speed, 0, 0) whatever the attitude.
    """
    rng = rng or np.random.default_rng(0)
    if attitude is None:
        att = np.zeros((n_pings, 3))
    else:
        att = np.asarray(attitude, dtype=float)
        if att.shape != (n_pings, 3):
            raise ValueError(f"simulate_collection: attitude must have shape ({n_pings}, 3), not {att.shape}")
    start = np.asarray(start, dtype=float)
    t = np.arange(n_pings + 1) * interval
    truth = np.tile(start, (n_pings + 1, 1))
    truth[:, 0] += speed * t
    truth[:, 1] += smooth_disturbance(n_pings + 1, sway_rms, correlation_pings, rng)
    truth[:, 2] += smooth_disturbance(n_pings + 1, heave_rms, correlation_pings, rng)
    nominal = np.tile(start, (n_pings, 1))
    nominal[:, 0] += speed * t[:-1]

    if any(_uses_world_k_texture(it) for it in (ping_kwargs.get("reverberation") or [])):
        col_seed_base = int(np.random.default_rng([int(rng.integers(0, 2**31 - 1)), 0x4B57]).integers(0, 2**62 - 1))
        ping_kwargs = {**ping_kwargs, "reverberation": _with_world_seeds(ping_kwargs["reverberation"], col_seed_base)}
    records = []
    for i in range(n_pings):
        v_true = np.zeros(3) if stop_and_go else (truth[i + 1] - truth[i]) / interval
        rec = simulate_ping(sonar, make_pose(truth[i], rpy=att[i], velocity=v_true), scene, environment=environment,
                            sequence=i, time_ns=1_700_000_000_000_000_000 + int(round(t[i] * 1e9)),
                            scenario_time=t[i], rng=rng, backend=backend, **ping_kwargs)
        nav_pos = truth[i] if nav_knows_disturbance else nominal[i]
        nav_vel = v_true if (nav_knows_disturbance or stop_and_go) else np.array([speed, 0.0, 0.0])
        geo = rec.geometry
        geo.rx_pose = make_pose(nav_pos, rpy=att[i], velocity=nav_vel)
        geo.tx_pose = geo.rx_pose
        rec.geometry = geo
        dvl = core.DvlSample()
        dvl.t = 0.0
        dvl.velocity_body = (speed, 0.0, 0.0)
        dvl.altitude = float(seafloor_depth - truth[i, 2] + dvl_altitude_noise * rng.standard_normal())
        nav = rec.navigation
        nav.dvl = [dvl]
        rec.navigation = nav
        records.append(rec)
    return Collection(records, truth, nominal if not nav_knows_disturbance else truth[:-1], t[:-1], scene)


def _uses_world_k_texture(item: dict) -> bool:
    if item.get("k_shape") is not None:
        return True
    st = item.get("statistics") or {}
    return any(st.get(k) is not None for k in ("k_shape", "correlation_length_m", "decorrelation_time_s", "world_seed"))


def _with_world_seeds(items: list | None, base_seed: int) -> list | None:
    """Attach a deterministic per-item `world_seed` derived from `base_seed` for world-frame K-texture items
    that do not specify their own, so all pings of one scenario or collection share the same seabed field."""
    if not items:
        return items
    out = []
    for idx, it in enumerate(items):
        if _uses_world_k_texture(it) and it.get("world_seed") is None and (it.get("statistics") or {}).get("world_seed") is None:
            w_rng = np.random.default_rng([int(base_seed) & 0xFFFFFFFF, 0x4B544558, int(idx)])
            out.append({**it, "world_seed": int(w_rng.integers(0, 2**63 - 1))})
        else:
            out.append(it)
    return out


@dataclass
class ScenarioResult:
    records: list
    scene: Scene
    config: dict
    true_positions: np.ndarray = None      # [n_pings, 3] platform position at each transmit
    front_end: list = None                 # per ping, what the overload model did (receive.overload / transmit.direct_path), or None
    legs: list = None                      # survey leg index of each record (platform.legs), or None
    times: np.ndarray = None               # [n_pings] scenario time of each transmit, s
    kinds: list = None                     # per record "long" or "short" (the sonar's short_range block), or None without one
    timings: dict = None                   # opt-in stage timers (GPUSONAR_SIM_TIMINGS=1; sim/stage_timer.py), else None


def run_scenario(name_or_config, overrides: dict | None = None, output: str | None = None,
                 backend=core.Backend.Host, engine: str | None = None) -> ScenarioResult:
    """Run a scenario (a name under configs/scenarios, a path, or a config dict).

    With `output`, records and ground truth are written to that container file.
    `engine` ("cpp" or "numpy"; default: sim/engine.py) chooses the implementation of the
    eigenray providers (it takes the place of `propagation.engine`), the path pairing,
    reverberation and echo synthesis of a sampled pulse: one engine for every stage of the run.
    """
    if not _timer.requested():
        return _run_scenario(name_or_config, overrides, output, backend, engine)
    with _timer.collect() as timed:                      # GPUSONAR_SIM_TIMINGS=1: the stage timers (sim/stage_timer.py)
        result = _run_scenario(name_or_config, overrides, output, backend, engine)
    result.timings = timed.as_dict()
    return result


def _run_scenario(name_or_config, overrides, output, backend, engine) -> ScenarioResult:
    _timer.run_begin()
    if isinstance(name_or_config, dict):
        cfg = name_or_config
    else:
        cfg = load_scenario_config(name_or_config, overrides, expand=False)
    typed = cfg                                  # what the scenario says: this is what a written file records
    cfg = acoustics.resolve_sea_state(cfg)     # `sea_state: 0..9` wherever `wind_speed` is accepted
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    # One environment per site (gpusonar/environment.py): inline, a name under configs/environments, or
    # {base: name, ...}. Propagation, time spreading, reverberation, ambient noise and absorption take their
    # site values from it; a typed value that contradicts it is an error unless `environment_overrides` names it.
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = site.apply_to_scenario(cfg, env, sonar)
    tier = cfg.get("fidelity", "free_field")
    provider = make_provider(tier, env["sound_speed"], cfg.get("propagation"), engine=engine)
    if getattr(provider, "source_pattern", None) is not None and transmitter_has_pattern(sonar):
        # sonar-pygu: the simulator applies the transmitter's directivity to every path by its launch direction
        # (sim/waveform.py `tx_pattern`); a source pattern on the eigenrays as well would apply a pattern twice
        raise ValueError("propagation.own_source_pattern: the sonar's transmitter has a beam pattern of its own (beamwidth, "
                         "aperture or a transmit beam plan), which the simulator applies to every path; a source pattern on "
                         "the eigenrays as well would apply one twice. Use it with an omnidirectional transmitter only")
    if any(getattr(provider, "bottom_slope", None) or ()):
        # The scattering-function reverberation lies on a flat boundary at its boundary_z; under a tilted bottom
        # it would be laid on the wrong plane. A sloping bed is put in the scene instead (a `seafloor` with `slope`).
        for item in cfg.get("reverberation") or []:
            if site._reverb_boundary(item) == "bottom" or (item.get("boundary_z") is not None and provider.bottom_z is not None
                                                            and abs(float(item["boundary_z"]) - float(provider.bottom_z)) < 1e-6):
                raise ValueError("reverberation on the bottom with propagation.bottom_slope: the reverberation model takes a flat "
                                 "bottom; give the sloping bed as a scene `seafloor` with the same `slope`")
    if cfg.get("time_spread"):
        from . import timespread
        spread = dict(cfg["time_spread"])
        spread.setdefault("seed", int(cfg.get("seed", 0)))
        provider = timespread.wrap(provider, spread, frequency=sonar.center_frequency)
    if cfg.get("basin_reverberation"):
        from . import basin
        provider = basin.attach(provider, cfg["basin_reverberation"], seed=int(cfg.get("seed", 0)))
    _timer.run_lap("config_and_provider")
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    # The SAS default seabed (sonar-lnnh): a SAS scenario's seafloor items without `synthesis` take the convolution bed
    # where it supports the scenario, the point bed otherwise (one log line why); every other mode is unchanged.
    from .fast_seabed import resolve_defaults as _seabed_defaults
    scene = build_scene(_seabed_defaults(cfg.get("scene", []), cfg, sonar, provider), rng)
    _timer.run_lap("scene_build")
    sources = None
    if cfg.get("sources"):
        # Radiating sources (one-way signals): their own generator, so that adding a source
        # does not change the scene or the noise drawn for the rest.
        from . import sources as source_models
        sources = source_models.build_sources(cfg["sources"], np.random.default_rng([int(cfg.get("seed", 0)), 0x50]))

    plat = cfg.get("platform", {})
    position = np.asarray(plat.get("position", [0.0, 0.0, 0.0]), dtype=float)
    velocity = np.asarray(plat.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    rpy = plat.get("rpy", [0.0, 0.0, 0.0])
    pings = cfg.get("pings", {})
    count = int(pings.get("count", 1))
    interval = float(pings.get("interval", 1.0))
    start_ns = int(pings.get("start_ns", 1_700_000_000_000_000_000))
    rx_cfg = cfg.get("receiver", {})

    records, truth_positions = [], []
    n_sub = len(sonar.mux_groups)
    # A rail moves between pings and stands still during each one.
    stop_and_go = bool(plat.get("stop_and_go", False))
    reverb_run_items = _with_world_seeds(cfg.get("reverberation"), int(cfg.get("seed", 0)))
    ping_kwargs = dict(
        provider=provider, absorption_model=cfg.get("absorption", site.DEFAULT_ABSORPTION),
        noise_rms=float(rx_cfg.get("noise_rms", 0.0)), adc=bool(rx_cfg.get("adc", True)),
        noise_spectrum=_noise_spectrum(rx_cfg.get("ambient_noise")),
        noise_statistics=(rx_cfg.get("ambient_noise") or {}).get("statistics"),
        noise_options={k: v for k, v in (rx_cfg.get("ambient_noise") or {}).items() if k in ("coherence", "spectrum")},
        fitted_noise=(rx_cfg.get("ambient_noise") if (rx_cfg.get("ambient_noise") or {}).get("model") == "fitted" else None),
        self_noise=_self_noise(rx_cfg.get("self_noise"), sonar),
        self_noise_rng=np.random.default_rng([int(cfg.get("seed", 0)), 0x534E]) if _self_noise(rx_cfg.get("self_noise"), sonar) else None,
        sources=sources, transmit=bool(pings.get("transmit", True)),
        reverberation=reverb_run_items,
        beam_floor_db=(cfg.get("synthesis") or {}).get("beam_floor_db"), engine=engine,
        per_path_targets=bool((cfg.get("synthesis") or {}).get("per_path_targets", True)),
        per_path_shadows=bool((cfg.get("synthesis") or {}).get("per_path_shadows", True)),
        exact_ray_doppler=bool((cfg.get("synthesis") or {}).get("exact_ray_doppler", False)),
        per_path_refracted=bool((cfg.get("synthesis") or {}).get("per_path_refracted", True)))
    if plat.get("tx_position") is not None:
        ping_kwargs["tx_pose"] = make_pose(
            plat["tx_position"],
            plat.get("tx_rpy", (0.0, 0.0, 0.0)),
            plat.get("tx_velocity", (0.0, 0.0, 0.0)),
        )
    if plat.get("ins_rate") is not None:
        ping_kwargs["ins_rate"] = float(plat["ins_rate"])
    if plat.get("pose_ticks"):
        own_buf = core.PoseRingBuffer(float(plat.get("pose_history_s", 120.0)))
        for tk in plat["pose_ticks"]:
            own_buf.push_state(
                float(tk["t"]),
                position=tuple(float(v) for v in tk.get("position", (0.0, 0.0, 0.0))),
                rpy=tuple(float(v) for v in tk.get("rpy", (0.0, 0.0, 0.0))),
                velocity=tuple(float(v) for v in tk.get("velocity", (0.0, 0.0, 0.0))),
                rates=tuple(float(v) for v in tk.get("rates", (0.0, 0.0, 0.0))),
            )
        ping_kwargs["ownship_pose_buffer"] = own_buf
    if cfg.get("target_pose_ticks"):
        tbufs_map = {}
        for k_idx, ticks in cfg["target_pose_ticks"].items():
            tb = core.PoseRingBuffer(float(cfg.get("target_pose_history_s", 120.0)))
            for tk in ticks:
                tb.push_state(
                    float(tk["t"]),
                    position=tuple(float(v) for v in tk.get("position", (0.0, 0.0, 0.0))),
                    rpy=tuple(float(v) for v in tk.get("rpy", (0.0, 0.0, 0.0))),
                    velocity=tuple(float(v) for v in tk.get("velocity", (0.0, 0.0, 0.0))),
                    rates=tuple(float(v) for v in tk.get("rates", (0.0, 0.0, 0.0))),
                )
            tbufs_map[int(k_idx)] = tb
        ping_kwargs["target_pose_buffers"] = tbufs_map
    from .fast_seabed import static_default as _static_default
    static_mode = _static_default(cfg, sonar)
    if static_mode not in ("points", "convolution"):
        raise ValueError(f"synthesis.static_scatterers: {static_mode!r}; one of points, convolution")
    if static_mode != "points":                      # absent outside SAS mode: the calls are the ones made before
        ping_kwargs["static_scatterers"] = static_mode
    reseed = check_hfm_reseed_interval((cfg.get("synthesis") or {}).get("hfm_reseed_interval"))
    if reseed is not None:                 # opt-in (sonar-td8u): absent, the calls are the ones made before the key existed
        ping_kwargs["hfm_reseed_interval"] = reseed
    record_cfg = cfg.get("record") or {}
    if "environment_section" in record_cfg:
        ping_kwargs["record_environment_section"] = bool(record_cfg["environment_section"])
    # The short-range mode (sonar.short_range, opt-in): a second kind of ping on a schedule. Its pings are made by a sonar model
    # of their own (the sweep cut short, its own window) and draw their noise from a generator of their own, so that the long
    # pings of a run with the mode are those of a run without it at the same transmit times.
    short_cfg = short_range_block(sonar.config)
    short_sonar = short_rng = schedule = None
    if short_cfg is not None:
        if any(plat.get(k) is not None for k in ("legs", "motion", "raster")):
            raise ValueError("sonar short_range: a straight run only (platform.legs, platform.motion and platform.raster are not scheduled)")
        short_sonar = SonarModel.from_config(short_range_config(sonar.config))
        short_rng = np.random.default_rng([int(cfg.get("seed", 0)), 0x5352])
        schedule = ping_schedule(count, interval, short_cfg)
        c_nominal = float(env.get("sound_speed") or sonar.nominal_sound_speed)
        long_end, short_end = window_end_s(sonar, c_nominal), window_end_s(short_sonar, c_nominal)
        if long_end > interval + 1e-9:
            raise ValueError(f"sonar short_range: the long ping's window closes {long_end:.3f} s after it is sent, after the short ping "
                             f"(pings.interval {interval:g} s): make the interval longer or the window shorter")
        if short_end > float(short_cfg["interval_s"]) + 1e-9:
            raise ValueError(f"sonar short_range: the short ping's window closes {short_end:.3f} s after it is sent, after the next long "
                             f"ping (short_range.interval_s {float(short_cfg['interval_s']):g} s)")
    raw_cross = pings.get("cross_ping")
    if raw_cross is None and short_cfg is not None:
        raw_cross = short_cfg.get("cross_ping")
    cross_cfg = check_cross_ping(raw_cross, "cross_ping")
    cross_rng = np.random.default_rng([int(cfg.get("seed", 0)), 0x4350]) if cross_cfg is not None else None
    front_end = None
    if sonar.config["transmit"].get("direct_path") or sonar.config["receive"].get("overload") is not None:
        front_end = []                     # the truth about overload: beside the records, never in them
        ping_kwargs["front_end_truth"] = front_end
    motion = plat.get("motion")
    raster = plat.get("raster")
    legs_cfg = plat.get("legs")
    leg_of_record, ping_times = None, None
    sent_pings: list[dict] = []
    if legs_cfg is not None:
        # Survey legs: straight runs, each with its own start, heading and length. The
        # platform's yaw follows the heading (0 = +x, 90 = +y), so a side-looking sonar
        # looks to starboard of each leg.
        speed = float(plat.get("speed", np.linalg.norm(velocity)))
        leg_of_record, ping_times, t = [], [], 0.0
        for leg_index, leg in enumerate(legs_cfg):
            heading = np.radians(float(leg["heading_deg"]))
            direction = np.array([np.cos(heading), np.sin(heading), 0.0])
            start = np.asarray(leg["start"], dtype=float)
            n_leg = int(leg["pings"]) if "pings" in leg else int(np.floor(float(leg["length"]) / (speed * interval))) + 1
            for i in range(n_leg):
                pos = start + direction * speed * (i * interval)
                pose = make_pose(pos, (0.0, 0.0, heading), (0.0, 0.0, 0.0) if stop_and_go else speed * direction)
                truth_positions.append(pos)
                seq = len(records)
                t_ns = start_ns + int(round(t * 1e9))
                records.append(simulate_ping(
                    sonar, pose, scene, environment=env, sequence=seq, sub_sequence=seq % n_sub,
                    time_ns=t_ns, scenario_time=t, rng=rng, backend=backend,
                    previous_pings=sent_pings if cross_cfg is not None else None,
                    cross_ping=cross_cfg, cross_rng=cross_rng,
                    **ping_kwargs))
                sent_pings.append({
                    "sonar": sonar, "pose": pose, "scenario_time": t,
                    "sequence": seq, "sub_sequence": seq % n_sub, "time_ns": t_ns,
                    "transmit": bool(pings.get("transmit", True)),
                })
                leg_of_record.append(leg_index)
                ping_times.append(t)
                t += interval
            t += float(leg.get("turn_time", 30.0))           # the turn to the next leg is not simulated
    elif motion is not None:
        # A straight run along +x with sway and heave the navigation does not know about
        # (unless nav_knows_disturbance): the input for motion estimation.
        if cross_cfg is not None:
            raise ValueError("cross_ping: not supported with platform.motion")
        if np.any(np.abs(velocity[1:]) > 0) or np.any(np.asarray(rpy, dtype=float) != 0):
            raise ValueError("platform.motion needs a level platform moving along +x")
        col = simulate_collection(
            sonar, scene, n_pings=count, interval=interval, start=position, speed=float(velocity[0]),
            sway_rms=float(motion.get("sway_rms", 0.0)), heave_rms=float(motion.get("heave_rms", 0.0)),
            correlation_pings=float(motion.get("correlation_pings", 8.0)),
            nav_knows_disturbance=bool(motion.get("nav_knows_disturbance", False)),
            dvl_altitude_noise=float(motion.get("dvl_altitude_noise", 0.0)), environment=env, rng=rng,
            seafloor_depth=float(motion.get("seafloor_depth", 0.0)), backend=backend,
            stop_and_go=stop_and_go, **ping_kwargs)
        records, truth_positions = col.records, list(col.true_positions[:count])
    else:
        if raster is not None:
            # A stop-and-go raster over x and y at the platform's z: {x: [start, stop, step], y: [...]}.
            xs = np.arange(*[float(v) for v in raster["x"]])
            ys = np.arange(*[float(v) for v in raster["y"]])
            positions = [np.array([px, py, position[2]]) for px in xs for py in ys]
            stop_and_go = True
        elif schedule is not None:
            ping_times = [t_ for _, t_ in schedule]
            positions = [position + velocity * t_ for t_ in ping_times]
        else:
            positions = [position + velocity * (i * interval) for i in range(count)]
        seen_kind = {"long": 0, "short": 0}
        for i, pos in enumerate(positions):
            t = i * interval if schedule is None else schedule[i][1]
            short = schedule is not None and schedule[i][0] == "short"
            kind_key = "short" if short else "long"
            sub_idx = seen_kind[kind_key] % n_sub
            seen_kind[kind_key] += 1
            # platform.rates (rad/s): the vehicle rolls, pitches and yaws during the ping, from `rpy` at each
            # transmit. The echoes are made with the turning array; the record handed to a processor then
            # holds what navigation would give it: the attitude at the transmit and samples of it over
            # the receive window (navigation.ins, platform.attitude_rate_hz a second), not the rates.
            rates = plat.get("rates")
            pose = make_pose(pos, rpy, (0.0, 0.0, 0.0) if stop_and_go else velocity, rates or (0.0, 0.0, 0.0))
            truth_positions.append(pos)
            cur_sonar = short_sonar if short else sonar
            t_ns = start_ns + int(round(t * 1e9))
            records.append(simulate_ping(
                cur_sonar, pose, scene, environment=env, sequence=i, sub_sequence=sub_idx,
                time_ns=t_ns, scenario_time=t, rng=short_rng if short else rng, backend=backend,
                previous_pings=sent_pings if cross_cfg is not None else None,
                cross_ping=cross_cfg, cross_rng=cross_rng,
                **ping_kwargs))
            sent_pings.append({
                "sonar": cur_sonar, "pose": pose, "scenario_time": t,
                "sequence": i, "sub_sequence": sub_idx, "time_ns": t_ns,
                "transmit": bool(pings.get("transmit", True)),
            })
            if rates and any(float(v) != 0.0 for v in rates):
                _add_true_ins(records[-1], np.zeros(3), float(plat.get("attitude_rate_hz", 10.0)))
                g = records[-1].geometry
                for name in ("tx_pose", "rx_pose"):
                    q = getattr(g, name)
                    q.rates = (0.0, 0.0, 0.0)
                    setattr(g, name, q)
                records[-1].geometry = g

    _timer.run_lap("between_pings")
    if output:
        opts = core.WriterOptions()
        opts.config_yaml = dump_yaml(typed)
        opts.compression_level = int(cfg.get("compression_level", 1))
        with core.RecordWriter(str(output), opts) as w:
            for r in records:
                w.write(r)
            w.write_truth("platform_position", np.asarray(truth_positions))
            if len(scene) > 0:
                w.write_truth("scatterer_position", scene.positions)
                w.write_truth("scatterer_velocity", scene.velocities)
                w.write_truth("scatterer_amplitude",
                              np.stack([scene.amplitudes.real, scene.amplitudes.imag], axis=1))
            w.write_truth_text("fidelity", tier)
            w.write_truth_text("labels", json.dumps(scene.labels))
    if ping_times is None:
        ping_times = [i * interval for i in range(len(records))]
    # The result's config: the scenario with its site values filled in and the environment resolved.
    cfg = {**cfg, "environment": env}
    _timer.run_lap("write_output")
    _timer.run_end()
    return ScenarioResult(records, scene, cfg, np.asarray(truth_positions, dtype=float), legs=leg_of_record,
                          times=np.asarray(ping_times, dtype=float), front_end=front_end,
                          kinds=None if schedule is None else [k for k, _ in schedule])
