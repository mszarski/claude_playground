"""Opt-in airborne stripmap SAR (`imSAR` class) and linear inverse SAR (`ISAR`) helpers.

The core `gpusonar` time-domain synthesis (`SynthKernel`), FFT matched filtering
(`core.pulse_compress`), and synthetic-aperture backprojection (`BpKernel` via
`recon.sas_image` / `core.backproject`) are wave-equation agnostic: two-way travel time
`tau = (r_tx + r_rx) / c` and carrier phase `cyc = f_center * tau - floor(f_center * tau)`
are evaluated in IEEE-754 `double` on CPU/CUDA (`libs/recon/include/sonar/recon/backproject_kernel.hpp`
lines 81-123) and 48-bit `ds_float` on Apple Silicon Metal (`docs/METAL.md`), holding
sub-millimetre microwave phase at X/Ku-band with zero C++ modifications.

This module bridges the physical parameter conventions between underwater SAS and airborne
single-polarization microwave stripmap SAR / linear translational ISAR:
  * Vacuum speed of light `C0_VACUUM_M_S = 299_792_458.0` (`confirmed`, 2019 SI exact
    definition of the metre) and tropospheric radio refractivity / propagation speed
    `tropospheric_light_speed` (`confirmed`, Recommendation ITU-R P.453-14 (08/2019),
    Annex 1, Eqs. 1-9, pp. 3-5).
  * In-memory X/Ku-band radar builder `make_imsar_sonar` using complex baseband range gating
    (`receive.window.range`, setting `samples.start_time = 2 * r_min / c`) so a `150 MHz`
    chirp across a `150 m` swath requires only `~500-600` complex samples per pulse at any
    standoff slant range (`ours`).
  * `simulate_sar_pulse` and `simulate_stripmap_sar` wrapping `gpusonar.sim.simulator.simulate_ping`
    with `absorption_model="none"` (preventing underwater Francois-Garrison `MgSO4`/viscous
    seawater absorption, which would evaluate to `~3.65e10 dB/km` at `9.6 GHz`) and optional
    clear-air gaseous attenuation (`~0.014 dB/km` at `10 GHz`, `confirmed` in Recommendation
    ITU-R P.676-12 (08/2019), Annex 1, Eqs. 1-10 & Fig. 1).
  * `isar_to_sar_records`: rigid-body coordinate inversion (`SE(3)` target-fixed frame, `ours`,
    held by analytical stripmap-duality tests; standard translational/rotational ISAR frame
    duality, e.g. Chen & Martorella 2014, `unconfirmed` primary text not opened) turning a
    stationary or moving radar observing a linearly translating target into standard
    synthetic-aperture `PingRecord`s for `recon.sas_image`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _gpusonar as core
from .recon.sas import StripmapGrid
from .sim.scene import Scene
from .sim.simulator import make_pose, simulate_ping
from .sonar import SonarModel

# Exact 2019 SI definition of the speed of light in vacuum (m/s; `confirmed`).
C0_VACUUM_M_S: float = 299_792_458.0


def saturation_vapor_pressure_hpa(temp_c: float = 15.0, pressure_hpa: float = 1013.25) -> float:
    """Saturation water-vapour pressure `e_s` (hPa) at temperature `temp_c` (deg C) and total
    atmospheric pressure `pressure_hpa` (hPa).

    Source (`confirmed`): Recommendation ITU-R P.453-14 (08/2019), Annex 1, Eq. (9), pp. 4-5:
    liquid-water coefficients (`a=6.1121, b=18.678, c=257.14, d=234.5`, `-40..+50 deg C`) for
    `temp_c >= 0` and ice coefficients (`a=6.1115, b=23.036, c=279.82, d=333.7`, `-80..0 deg C`)
    for `temp_c < 0`, with Buck pressure enhancement factor `EF`.
    """
    t = float(temp_c)
    p = float(pressure_hpa)
    if t >= 0.0:
        a, b, c, d = 6.1121, 18.678, 257.14, 234.5
        ef = 1.0 + 1.0e-4 * (7.2 + p * (0.0320 + 5.9e-6 * t * t))
    else:
        a, b, c, d = 6.1115, 23.036, 279.82, 333.7
        ef = 1.0 + 1.0e-4 * (2.2 + p * (0.0383 + 6.4e-6 * t * t))
    return float(ef * a * np.exp((b - t / d) * t / (t + c)))


def radio_refractivity_n_units(
    temp_c: float = 15.0,
    pressure_hpa: float = 1013.25,
    rel_humidity_pct: float = 50.0,
) -> float:
    """Tropospheric radio refractivity `N` (N-units, dimensionless ppm of `n - 1`).

    Source (`confirmed`): Recommendation ITU-R P.453-14 (08/2019), Annex 1, Eqs. (2)-(6) and
    Eq. (8), pp. 4-5 (stated accuracy `< 0.5%` up to `100 GHz`):
        N = 77.6 * P_d / T + 72 * e / T + 3.75e5 * e / T^2,   P_d = P - e,   T = t + 273.15 K.
    """
    t = float(temp_c)
    p = float(pressure_hpa)
    rh = float(rel_humidity_pct)
    if p < 0.0:
        raise ValueError(f"pressure_hpa must be >= 0 (got {p})")
    if not 0.0 <= rh <= 100.0:
        raise ValueError(f"rel_humidity_pct must lie in [0, 100] (got {rh})")
    t_kelvin = t + 273.15
    if t_kelvin <= 0.0:
        raise ValueError(f"temp_c must exceed -273.15 deg C (got {t})")
    e = (rh / 100.0) * saturation_vapor_pressure_hpa(t, p)
    p_dry = p - e
    return float(77.6 * p_dry / t_kelvin + 72.0 * e / t_kelvin + 3.75e5 * e / (t_kelvin * t_kelvin))


def tropospheric_light_speed(
    temp_c: float = 15.0,
    pressure_hpa: float = 1013.25,
    rel_humidity_pct: float = 50.0,
) -> float:
    """Electromagnetic propagation speed `c = c_0 / (1 + N * 1e-6)` (m/s) in clear tropospheric air.

    Source (`confirmed`): `C0_VACUUM_M_S` (2019 SI exact) divided by refractive index
    `n = 1 + N * 1e-6` from Recommendation ITU-R P.453-14 (08/2019), Annex 1, Eq. (1), p. 3.
    At standard sea-level atmosphere (`15 deg C`, `1013.25 hPa`, `50%` RH), `N = 311.4` N-units
    and `c = 299,699,128 m/s` (`~93.3 km/s` slower than vacuum, or `0.31 m` range delay per km).
    """
    n_units = radio_refractivity_n_units(temp_c=temp_c, pressure_hpa=pressure_hpa, rel_humidity_pct=rel_humidity_pct)
    return float(C0_VACUUM_M_S / (1.0 + 1.0e-6 * n_units))


def rcs_to_target_amplitude(rcs_m2=None, *, rcs_dbsm=None):
    """Convert monostatic radar cross section `sigma` (`m^2` or `dBsm`) to `Scene.add_points`
    1 m amplitude `sqrt(sigma / (4 * pi))` (`ours`, exact isotropic `4 * pi` spherical spreading
    equivalence matching `TS_dB = sigma_dBsm - 10 * log10(4 * pi)` and `sim/mesh_targets.py`).
    """
    if (rcs_m2 is None) == (rcs_dbsm is None):
        raise ValueError("give exactly one of rcs_m2 or rcs_dbsm")
    sigma = 10.0 ** (np.asarray(rcs_dbsm, dtype=float) / 10.0) if rcs_dbsm is not None else np.asarray(rcs_m2, dtype=float)
    if np.any(sigma < 0.0):
        raise ValueError("rcs_m2 must be non-negative")
    amp = np.sqrt(sigma / (4.0 * np.pi))
    return float(amp) if amp.ndim == 0 else amp


def make_imsar_sonar(
    *,
    f_center_hz: float = 9.6e9,
    bandwidth_hz: float = 150.0e6,
    pulse_duration_s: float = 2.0e-6,
    sample_rate_hz: float | None = None,
    swath_slant_range_m: tuple[float, float] = (300.0, 450.0),
    beamwidth_az_deg: float = 6.0,
    beamwidth_el_deg: float = 25.0,
    depression_deg: float = 30.0,
    look_side: str = "starboard",
    n_rx: int = 1,
    interferometric_baseline_m: float = 0.15,
    window_alpha: float = 0.0,
    light_speed_m_s: float | None = None,
    name: str = "airborne_xband_sar",
) -> SonarModel:
    """Build an in-memory `SonarModel` configured as an airborne X/Ku-band stripmap SAR or ISAR.

    Uses complex baseband sampling (`receive.kind = "baseband"`) and slant-range gating
    (`receive.window.range = [r_min, r_max]`, setting `samples.start_time = 2 * r_min / c`),
    so even a `150-300 MHz` chirp at multi-kilometre slant range stores only a few hundred
    complex samples per pulse.

    Parameters (`ours`, generic X-band small-UAV stripmap SAR geometry):
      * `look_side`: `"starboard"` (`+y` body axis) or `"port"` (`-y` body axis).
      * `depression_deg`: downward look angle from horizontal (`0 deg` horizontal, `+30 deg`
        tilted `30 deg` toward `+z` ground in `NED`).
      * `n_rx`: `1` for monostatic SAR/ISAR, or `>= 2` for single-pass cross-track
        interferometric SAR (`InSAR`) with elements spaced across `interferometric_baseline_m`
        along the elevation axis orthogonal to the depressed boresight.
    """
    fc = float(f_center_hz)
    bw = float(bandwidth_hz)
    dur = float(pulse_duration_s)
    if fc <= 0.0 or bw <= 0.0 or bw >= 2.0 * fc or dur <= 0.0:
        raise ValueError("require f_center_hz > 0, 0 < bandwidth_hz < 2 * f_center_hz, and pulse_duration_s > 0")
    fs = float(1.25 * bw if sample_rate_hz is None else sample_rate_hz)
    if fs < bw:
        raise ValueError(f"complex baseband sample_rate_hz ({fs:g} Hz) must be >= bandwidth_hz ({bw:g} Hz)")
    r_min, r_max = float(swath_slant_range_m[0]), float(swath_slant_range_m[1])
    if r_min < 0.0 or r_max <= r_min:
        raise ValueError(f"swath_slant_range_m must satisfy 0 <= r_min < r_max (got {swath_slant_range_m})")
    side = str(look_side).lower()
    if side not in ("starboard", "port"):
        raise ValueError(f"look_side must be 'starboard' or 'port' (got {look_side!r})")
    n_chan = int(n_rx)
    if n_chan < 1:
        raise ValueError(f"n_rx must be >= 1 (got {n_rx})")

    c = float(tropospheric_light_speed() if light_speed_m_s is None else light_speed_m_s)
    sign_y = 1.0 if side == "starboard" else -1.0
    dep = np.radians(float(depression_deg))
    boresight = [0.0, float(sign_y * np.cos(dep)), float(np.sin(dep))]
    # Cross-track elevation unit vector orthogonal to boresight in the (y, z) plane.
    el_axis = np.array([0.0, -sign_y * np.sin(dep), np.cos(dep)], dtype=float)
    if n_chan == 1:
        positions = [[0.0, 0.0, 0.0]]
    else:
        b = float(interferometric_baseline_m)
        offsets = np.linspace(-0.5 * b, 0.5 * b, n_chan)
        positions = [[float(v) for v in off * el_axis] for off in offsets]

    bw_az = float(np.radians(beamwidth_az_deg))
    bw_el = float(np.radians(beamwidth_el_deg))
    cfg = {
        "name": str(name),
        "mode": "sas",
        "nominal_sound_speed": c,
        "array": {
            "layout": "explicit",
            "positions": positions,
            "boresight": boresight,
            "beamwidth_az": bw_az,
            "beamwidth_el": bw_el,
        },
        "transmit": {
            "lever_arm": [0.0, 0.0, 0.0],
            "boresight": boresight,
            "beamwidth_az": bw_az,
            "beamwidth_el": bw_el,
            "waveform": {
                "type": "lfm",
                "f_start": fc - 0.5 * bw,
                "f_stop": fc + 0.5 * bw,
                "duration": dur,
                "window_alpha": float(window_alpha),
                "amplitude": 1.0,
            },
        },
        "receive": {
            "kind": "baseband",
            "sample_rate": fs,
            "window": {"range": [r_min, r_max]},
        },
    }
    return SonarModel.from_config(cfg)


def nyquist_prf_hz(
    speed_m_s: float,
    wavelength_m: float,
    beamwidth_az_rad: float,
    *,
    fov_factor: float = 1.13,
    oversample: float = 1.5,
) -> float:
    """Minimum Doppler/along-track Nyquist PRF times `oversample` (`ours`).

    `BpKernel::in_field_of_view` admits azimuth angles `|psi| <= 0.5 * fov_factor * beamwidth_az`,
    spanning two-way Doppler `[-2 v sin(psi_max) / lambda, +2 v sin(psi_max) / lambda]`, so
    the exact spatial/Doppler Nyquist rate is `4 |v| sin(psi_max) / lambda`.
    """
    v = abs(float(speed_m_s))
    lam = float(wavelength_m)
    if lam <= 0.0 or oversample <= 0.0:
        raise ValueError("wavelength_m and oversample must be > 0")
    half_cone = min(0.5 * float(fov_factor) * float(beamwidth_az_rad), 0.5 * np.pi)
    return float(oversample * (4.0 * v / lam) * np.sin(max(half_cone, 1e-6)))


def simulate_sar_pulse(
    sonar: SonarModel,
    pose: "core.Pose",
    scene: Scene,
    *,
    sequence: int = 0,
    ping_time_s: float = 0.0,
    light_speed_m_s: float | None = None,
    spreading: bool = True,
    clear_air_loss_db_per_km: float = 0.0,
    noise_rms: float = 0.0,
    rng: np.random.Generator | None = None,
    tx_pose: "core.Pose | None" = None,
    backend=core.Backend.Host,
    engine: str | None = None,
) -> "core.PingRecord":
    """Simulate one range-gated baseband SAR/ISAR pulse into a standard `PingRecord`.

    Forces `absorption_model="none"` inside `simulate_ping` so underwater seawater absorption
    (`Francois-Garrison` `MgSO4` + viscous water, `~3.65e10 dB/km` at `9.6 GHz`) is disabled,
    and optionally applies two-way atmospheric gaseous loss `clear_air_loss_db_per_km`
    (`~0.014 dB/km` one-way at `10 GHz` in standard sea-level air, `confirmed` in ITU-R P.676-12
    Fig. 1 / Annex 1 Eq. 10).
    """
    c = float(sonar.nominal_sound_speed if light_speed_m_s is None else light_speed_m_s)
    loss_db_km = float(clear_air_loss_db_per_km)
    if loss_db_km < 0.0:
        raise ValueError(f"clear_air_loss_db_per_km must be >= 0 (got {loss_db_km})")
    time_ns = int(round(float(ping_time_s) * 1.0e9))
    rec = simulate_ping(
        sonar,
        pose,
        scene,
        environment={"sound_speed": c},
        sequence=int(sequence),
        time_ns=time_ns,
        scenario_time=float(ping_time_s),
        absorption_model="none",
        noise_rms=float(noise_rms),
        adc=False,
        spreading=bool(spreading),
        rng=rng,
        tx_pose=tx_pose,
        backend=backend,
        engine=engine,
    )
    if loss_db_km > 0.0:
        s = rec.samples
        t_vec = s.start_time + np.arange(s.n_samples, dtype=np.float64) / s.sample_rate
        two_way_km = (c * t_vec) * 1.0e-3
        atten = (10.0 ** (-loss_db_km * two_way_km / 20.0)).astype(np.float32)
        kind = s.kind
        s.array = s.array * atten[None, :]
        s.kind = kind
        rec.samples = s
    return rec


def simulate_stripmap_sar(
    sonar: SonarModel,
    scene: Scene,
    *,
    track_length_m: float = 60.0,
    altitude_m: float = 200.0,
    speed_m_s: float = 40.0,
    prf_hz: float | None = None,
    heading_deg: float = 0.0,
    track_center_xy: Sequence[float] = (0.0, 0.0),
    fov_factor: float = 1.13,
    light_speed_m_s: float | None = None,
    spreading: bool = True,
    clear_air_loss_db_per_km: float = 0.0,
    noise_rms: float = 0.0,
    rng: np.random.Generator | None = None,
    backend=core.Backend.Host,
    engine: str | None = None,
) -> list["core.PingRecord"]:
    """Simulate a straight-line constant-velocity airborne stripmap SAR pass.

    In `NED` coordinates (`+x` North, `+y` East, `+z` Down), an aircraft at `altitude_m` above
    `z = 0` ground flies at `z = -altitude_m` along `heading_deg` (`0 deg` = due North `+x`).
    When `prf_hz` is `None`, selects `1.5x` the exact Doppler Nyquist PRF (`nyquist_prf_hz`).
    """
    length = float(track_length_m)
    speed = float(speed_m_s)
    alt = float(altitude_m)
    if length <= 0.0 or speed <= 0.0:
        raise ValueError("track_length_m and speed_m_s must be positive")
    c = float(sonar.nominal_sound_speed if light_speed_m_s is None else light_speed_m_s)
    lam = c / sonar.center_frequency
    prf = float(nyquist_prf_hz(speed, lam, sonar.beamwidth_az, fov_factor=fov_factor) if prf_hz is None else prf_hz)
    if prf <= 0.0:
        raise ValueError("prf_hz must be positive")

    duration_s = length / speed
    n_pulses = max(int(np.ceil(duration_s * prf)) + 1, 2)
    times = np.linspace(0.0, duration_s, n_pulses)
    s_along = (times - 0.5 * duration_s) * speed

    yaw = float(np.radians(heading_deg))
    heading = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=float)
    vel = tuple(float(v) for v in speed * heading)
    cx, cy = float(track_center_xy[0]), float(track_center_xy[1])
    rng_local = rng if (noise_rms <= 0.0 or rng is not None) else np.random.default_rng()

    records: list[core.PingRecord] = []
    for i, (t, s_pos) in enumerate(zip(times, s_along)):
        pos = (cx + float(s_pos * heading[0]), cy + float(s_pos * heading[1]), -alt)
        pose = make_pose(position=pos, rpy=(0.0, 0.0, yaw), velocity=vel)
        records.append(
            simulate_sar_pulse(
                sonar,
                pose,
                scene,
                sequence=i,
                ping_time_s=float(t),
                light_speed_m_s=c,
                spreading=spreading,
                clear_air_loss_db_per_km=clear_air_loss_db_per_km,
                noise_rms=noise_rms,
                rng=rng_local,
                backend=backend,
                engine=engine,
            )
        )
    return records


def airborne_stripmap_grid(
    records: Sequence["core.PingRecord"],
    ground_range_m: Sequence[float],
    pixel_m: float | Sequence[float],
    *,
    plane_z: float = 0.0,
    fov_factor: float = 1.13,
    full_support: bool = True,
) -> StripmapGrid:
    """Ground-plane `StripmapGrid` with 3-D slant-range full-aperture margin (`ours`).

    `recon.sas.stripmap_grid` computes its along-track margin from horizontal ground range
    `far * tan(beamwidth_az / 2)` (shallow-grazing SAS). For steep airborne depression angles,
    the beam footprint width on `z = plane_z` is governed by 3-D slant range
    `sqrt(far^2 + (plane_z - z_ant)^2) * tan(0.5 * fov_factor * beamwidth_az)`.
    """
    if len(records) < 2:
        raise ValueError("airborne_stripmap_grid requires at least 2 records")
    first, last = records[0], records[-1]
    p0 = first.rx_positions().mean(axis=0)
    p1 = last.rx_positions().mean(axis=0)
    track = p1 - p0
    length = float(np.linalg.norm(track[:2]))
    if length <= 0.0:
        raise ValueError("airborne_stripmap_grid needs a collection with non-zero horizontal track")
    along = np.array([track[0], track[1], 0.0], dtype=float) / length
    r_ned = np.asarray(core.rotation_ned(*first.geometry.rx_pose.rpy), dtype=float)
    look = r_ned @ np.asarray(first.geometry.rx[0].boresight, dtype=float)
    across = look - along * float(look @ along)
    across[2] = 0.0
    across /= np.linalg.norm(across)

    near, far = float(ground_range_m[0]), float(ground_range_m[1])
    z_plane = float(plane_z)
    bw_az = float(first.geometry.rx[0].beamwidth_az)
    dz = z_plane - float(p0[2])
    r_slant_far = float(np.hypot(far, dz))
    half_az = min(0.5 * float(fov_factor) * bw_az, 0.49 * np.pi) if np.isfinite(bw_az) else 0.0
    margin = r_slant_far * float(np.tan(half_az)) if (full_support and np.isfinite(bw_az)) else 0.0
    if 2.0 * margin >= length:
        raise ValueError(
            f"track is {length:.2f} m long but full slant-range aperture support at ground range "
            f"{far:.1f} m (slant {r_slant_far:.1f} m) needs > {2.0 * margin:.2f} m; "
            f"lengthen track_length_m or pass full_support=False"
        )
    dx, dy = (float(pixel_m), float(pixel_m)) if np.isscalar(pixel_m) else (float(pixel_m[0]), float(pixel_m[1]))
    s = np.arange(margin, length - margin + 0.5 * dx, dx)
    g = np.arange(near, far + 0.5 * dy, dy)
    origin = np.array([p0[0], p0[1], z_plane], dtype=float)
    pts = origin + s[:, None, None] * along + g[None, :, None] * across
    return StripmapGrid(s, g, z_plane, pts)


def target_body_grid(
    along_m: Sequence[float],
    cross_m: Sequence[float],
    pixel_m: float | Sequence[float],
    *,
    z_body: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Target-centered `(x_axis, y_axis, points [nx, ny, 3])` grid for `recon.sas_image`."""
    dx, dy = (float(pixel_m), float(pixel_m)) if np.isscalar(pixel_m) else (float(pixel_m[0]), float(pixel_m[1]))
    x = np.arange(float(along_m[0]), float(along_m[1]) + 0.5 * dx, dx)
    y = np.arange(float(cross_m[0]), float(cross_m[1]) + 0.5 * dy, dy)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([xx, yy, np.full_like(xx, float(z_body))], axis=-1)
    return x, y, pts


def rotation_matrix_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Extract `(roll, pitch, yaw)` (rad) from a body-to-NED rotation matrix `R = R_z(yaw) R_y(pitch) R_x(roll)`
    (`docs/PAPER_NOTES.md` Eq. 2 `confirmed`; full-precision `hypot`/`atan2` gimbal-lock safe inverse `ours`).
    """
    r = np.asarray(rot, dtype=float)
    cos_pitch = float(np.hypot(r[0, 0], r[1, 0]))
    pitch = float(np.arctan2(-r[2, 0], cos_pitch))
    if cos_pitch > 1.0e-15:
        roll = float(np.arctan2(r[2, 1], r[2, 2]))
        yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    else:
        roll = 0.0
        yaw = float(np.arctan2(-r[0, 1], r[1, 1]))
    return (roll, pitch, yaw)


def isar_to_sar_records(
    records: Sequence["core.PingRecord"],
    *,
    target_origin: Sequence[float] = (0.0, 0.0, 0.0),
    target_velocity: Sequence[float] = (0.0, 0.0, 0.0),
    target_rpy0: Sequence[float] = (0.0, 0.0, 0.0),
    target_rates: Sequence[float] = (0.0, 0.0, 0.0),
    ping_times_s: Sequence[float] | None = None,
    t_ref_s: float | None = None,
) -> list["core.PingRecord"]:
    """Invert linear translational (and optional constant-rate rotational) ISAR records into
    target-body-frame synthetic-aperture `PingRecord`s (`ours`, exact `SE(3)` rigid-body isometry).

    For a target moving as `p_tgt(t) = target_origin + target_velocity * (t - t_ref)` with
    body-to-NED attitude `R_tgt(t) = rotation_ned(target_rpy0 + target_rates * (t - t_ref))`,
    any scatterer fixed at `x_body` in the target frame has world position
    `x_world(t) = p_tgt(t) + R_tgt(t) @ x_body`, preserving Euclidean range to an antenna at
    `p_ant(t)`:
        ||x_world(t) - p_ant(t)|| == ||x_body - R_tgt(t)^T (p_ant(t) - p_tgt(t))||.
    """
    recs = list(records)
    if not recs:
        return []
    if ping_times_s is None:
        t0_ns = int(recs[0].transmit.time_ns)
        times = np.array([(int(r.transmit.time_ns) - t0_ns) * 1.0e-9 for r in recs], dtype=float)
        if len(recs) > 1 and np.allclose(times, times[0]):
            raise ValueError(
                "isar_to_sar_records: records carry identical transmit.time_ns; pass ping_times_s explicitly"
            )
    else:
        times = np.asarray(ping_times_s, dtype=float)
        if len(times) != len(recs):
            raise ValueError(f"ping_times_s length ({len(times)}) must match records ({len(recs)})")

    t_ref = 0.0 if t_ref_s is None else float(t_ref_s)
    p0 = np.asarray(target_origin, dtype=float).reshape(3)
    v_tgt = np.asarray(target_velocity, dtype=float).reshape(3)
    rpy0 = np.asarray(target_rpy0, dtype=float).reshape(3)
    w_tgt = np.asarray(target_rates, dtype=float).reshape(3)
    dt_fd = 1.0e-4

    def _transform_pose(pose: "core.Pose", t_abs: float) -> "core.Pose":
        p_ant0 = np.asarray(pose.position, dtype=float)
        v_ant = np.asarray(pose.velocity, dtype=float)
        rpy_ant0 = np.asarray(pose.rpy, dtype=float)
        rates_ant = np.asarray(pose.rates, dtype=float)

        def _state_at(tau: float) -> tuple[np.ndarray, tuple[float, float, float]]:
            dt_t = tau - t_ref
            dt_a = tau - t_abs
            p_tgt = p0 + v_tgt * dt_t
            r_tgt = np.asarray(core.rotation_ned(*(float(x) for x in (rpy0 + w_tgt * dt_t))), dtype=float)
            p_ant = p_ant0 + v_ant * dt_a
            r_ant = np.asarray(core.rotation_ned(*(float(x) for x in (rpy_ant0 + rates_ant * dt_a))), dtype=float)
            p_body = r_tgt.T @ (p_ant - p_tgt)
            rpy_body = rotation_matrix_to_rpy(r_tgt.T @ r_ant)
            return p_body, rpy_body

        p_mid, rpy_mid = _state_at(t_abs)
        p_minus, rpy_minus = _state_at(t_abs - dt_fd)
        p_plus, rpy_plus = _state_at(t_abs + dt_fd)
        v_body = (p_plus - p_minus) / (2.0 * dt_fd)
        drpy = np.angle(np.exp(1j * (np.asarray(rpy_plus) - np.asarray(rpy_minus)))) / (2.0 * dt_fd)
        return make_pose(position=p_mid, rpy=rpy_mid, velocity=v_body, rates=drpy)

    out: list[core.PingRecord] = []
    for rec, t_k in zip(recs, times):
        rc = rec.copy()
        geo = rc.geometry
        geo.rx_pose = _transform_pose(geo.rx_pose, float(t_k))
        geo.tx_pose = _transform_pose(geo.tx_pose, float(t_k))
        rc.geometry = geo
        out.append(rc)
    return out


__all__ = [
    "C0_VACUUM_M_S",
    "airborne_stripmap_grid",
    "isar_to_sar_records",
    "make_imsar_sonar",
    "nyquist_prf_hz",
    "radio_refractivity_n_units",
    "rcs_to_target_amplitude",
    "rotation_matrix_to_rpy",
    "saturation_vapor_pressure_hpa",
    "simulate_sar_pulse",
    "simulate_stripmap_sar",
    "target_body_grid",
    "tropospheric_light_speed",
]
