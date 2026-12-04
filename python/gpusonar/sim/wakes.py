"""Aerated surface-ship bubble wakes: 3-D decaying microbubble plumes, volumetric backscatter, and curtain attenuation.

Models the persistent aerated microbubble wake left astern of an underway surface vessel for forward-looking and imaging
sonars:

1. Time-evolving 3-D wake plume (`ShipWake`): as the vessel advances to `pos(t) = origin + velocity * t`, a turbulent
   bubble plume extends astern up to `length_m = speed_m_s * duration_s`, spreading in width as
   `W(tau) = W_0 * (1 + tau / tau_s)^0.28` (`W_0 = 1.5 * beam_m`), shoaling in depth as
   `H(tau) = H_0 * exp(-tau / (3 * tau_e))` (`H_0 = 2.0 * draft_m`), and decaying in air void fraction as
   `U(tau, y_perp, z) = U_0 * exp(-tau / tau_e) * exp(-2 * y_perp^2 / W(tau)^2) * exp(-z_rel / H(tau))`.
2. Volumetric wake backscatter (`ShipWake.scatterers_at` / `Scene` per-ping modifier): integrates the resonant and
   off-resonant scattering cross section `sigma_s(a, f, z)` over a `n(a) ~ a^-3.5` microbubble radius distribution
   normalized to local void fraction `U`, drawing importance-sampled 3-D volume scatterers inside the plume.
3. Acoustic wake curtain excess attenuation (`wake_curtain_loss_db` / `apply_wake_curtain`): integrates the excess
   bubble extinction `alpha_b(f, r) = 4.343 * int n(a, r) * sigma_e(a, f, z) da` (dB/m) along the 3-D ray segments
   `tx -> x` and `x -> rx` clipped to each wake's oriented bounding box, attenuating targets and seabed patches
   behind the aerated wake curtain (`cast_curtain=True`).

Sources and status:
- Hall, M. V. (1989), "A comprehensive model of wind-generated bubbles in the ocean and predictions of the effects on
  sound propagation at frequencies up to 40 kHz," *J. Acoust. Soc. Am.* 86(3), 1103-1117 (`via secondary`).
- Trevorrow, M. V., Vagle, S. & Farmer, D. M. (1994), "Acoustical measurements of microbubbles within ship wakes,"
  *J. Acoust. Soc. Am.* 95(4), 1922-1930 (`via secondary` - measured ship-wake persistence `5-10 min`, wake depth
  `3-10 m`, spreading width `W(x) ~ x^0.25`, `e`-folding decay time `tau_e ~ 60-150 s`).
- Medwin, H. & Clay, C. S. (1998), *Fundamentals of Acoustical Oceanography*, Academic Press, Ch. 8 (`via secondary` -
  resonant bubble radius `a_r(f, z) = sqrt(3 * gamma * P_0 * (1 + 0.1 * z) / rho_w) / (2 * pi * f)`, scattering cross
  section `sigma_s(a, f)`, extinction cross section `sigma_e(a, f)` with thermal/viscous/radiation damping `delta(f, a)`,
  and excess bubble attenuation `alpha_b = 4.343 * int n(a) * sigma_e(a, f) da` dB/m).
- Urick, R. J. (1983), *Principles of Underwater Sound*, 3rd ed., Ch. 8 Sec. 8.11 ("Wakes", `via secondary`).
"""

from __future__ import annotations

import difflib
from typing import Sequence

import numpy as np
from scipy.special import erf

from ..acoustics import NOMINAL_SOUND_SPEED

# Physical constants for seawater microbubble acoustics (Medwin & Clay 1998, Ch. 8, `via secondary`).
ATMOSPHERIC_PRESSURE_PA = 101325.0
WATER_DENSITY_KG_M3 = 1025.0
AIR_GAMMA = 1.4
WATER_VISCOSITY_PA_S = 1.0e-3
AIR_THERMAL_DIFFUSIVITY_M2_S = 1.85e-5
DB_PER_NEPER_INTENSITY = 10.0 / np.log(10.0)   # 4.342944819...

# Microbubble radius limits (m) and power-law slope n(a) ~ a^-3.5 (Medwin & Clay 1998; Trevorrow et al. 1994, `via secondary`).
BUBBLE_A_MIN_M = 2.0e-6     # 2 um (resonant above ~1.6 MHz)
BUBBLE_A_MAX_M = 1.5e-3     # 1.5 mm (resonant down to ~2.2 kHz)
BUBBLE_SLOPE = 3.5

# Precomputed 24-point Gauss-Legendre quadrature on [-1, 1] for smooth line integrals across clipped wake chords.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(24)

_WAKE_KEYS = (
    "type",
    "label",
    "origin",
    "velocity",
    "heading_deg",
    "speed_m_s",
    "beam_m",
    "draft_m",
    "vessel_length_m",
    "stern_offset_m",
    "surface_z",
    "duration_s",
    "decay_time_s",
    "spreading_time_s",
    "void_fraction_0",
    "cast_curtain",
    "n_scatterers",
    "coherent",
    "seed",
)


def resonant_bubble_radius(frequency_hz, depth_m=0.0):
    """Medwin resonant air-bubble radius `a_r(f, z)` (m) at `frequency_hz` (Hz) and `depth_m` (m below surface):

        a_r(f, z) = (1 / (2 * pi * f)) * sqrt(3 * gamma * P_0 * (1 + 0.1 * z) / rho_w)

    (Medwin & Clay 1998, Ch. 8, `via secondary`: ~3.25 mm / f_kHz at z = 0).
    """
    f = np.asarray(frequency_hz, dtype=float)
    z = np.maximum(np.asarray(depth_m, dtype=float), 0.0)
    if np.any(f <= 0.0):
        raise ValueError("resonant_bubble_radius: `frequency_hz` must be > 0")
    p_static = ATMOSPHERIC_PRESSURE_PA * (1.0 + 0.1 * z)
    ar = np.sqrt(3.0 * AIR_GAMMA * p_static / WATER_DENSITY_KG_M3) / (2.0 * np.pi * f)
    return float(ar) if np.ndim(frequency_hz) == 0 and np.ndim(depth_m) == 0 else ar


def bubble_damping(radius_m, frequency_hz: float, depth_m=0.0, sound_speed: float = NOMINAL_SOUND_SPEED):
    """Dimensionless total damping constant `delta(a, f, z) = delta_rad + delta_vis + delta_th`
    and resonance frequency `f_r(a, z)` (Hz) of a microbubble (Medwin & Clay 1998, Ch. 8, `via secondary`)."""
    a = np.asarray(radius_m, dtype=float)
    z = np.maximum(np.asarray(depth_m, dtype=float), 0.0)
    f = float(frequency_hz)
    omega = 2.0 * np.pi * f
    k = omega / float(sound_speed)

    p_factor = 1.0 + 0.1 * z
    p_static = ATMOSPHERIC_PRESSURE_PA * p_factor

    # Complex polytropic index Phi for thermal conduction in the gas (Devin 1959; Medwin & Clay 1998 Ch. 8, `via secondary`).
    d_th = AIR_THERMAL_DIFFUSIVITY_M2_S / p_factor
    x = d_th / np.maximum(omega * a * a, 1.0e-30)
    root = np.sqrt(1.0j / x)
    coth_root = np.where(np.real(root) > 30.0, 1.0 + 0.0j, 1.0 / np.tanh(root))
    phi = 3.0 * AIR_GAMMA / (1.0 - 3.0j * (AIR_GAMMA - 1.0) * x * (root * coth_root - 1.0))

    # Adiabatic Minnaert resonance f_r(a, z) matching resonant_bubble_radius(f, z).
    f_r = np.sqrt(3.0 * AIR_GAMMA * p_static / WATER_DENSITY_KG_M3) / (2.0 * np.pi * a)

    delta_rad = k * a
    delta_vis = 4.0 * WATER_VISCOSITY_PA_S / (WATER_DENSITY_KG_M3 * omega * a * a)
    delta_th = (np.imag(phi) / np.maximum(np.real(phi), 1.0)) * (f_r / f) ** 2
    return delta_rad + delta_vis + delta_th, f_r


def bubble_cross_sections(radius_m, frequency_hz: float, depth_m=0.0, sound_speed: float = NOMINAL_SOUND_SPEED):
    """Return `(sigma_s, sigma_e)` (m^2): omnidirectional scattering and total extinction cross sections
    of a bubble of `radius_m` at `frequency_hz` and `depth_m` (Medwin & Clay 1998, Ch. 8, `via secondary`)."""
    a = np.asarray(radius_m, dtype=float)
    f = float(frequency_hz)
    k = 2.0 * np.pi * f / float(sound_speed)
    delta, f_r = bubble_damping(a, f, depth_m, sound_speed)
    denom = ((f_r / f) ** 2 - 1.0) ** 2 + delta**2
    sigma_s = 4.0 * np.pi * a * a / np.maximum(denom, 1.0e-30)
    sigma_e = sigma_s * (delta / np.maximum(k * a, 1.0e-30))
    return sigma_s, sigma_e


def unit_void_bubble_spectrum(radius_m) -> np.ndarray:
    """Bubble number density `n_1(a)` (m^-4) for unit air void fraction `U = 1` with `n(a) ~ a^-3.5`
    over `[BUBBLE_A_MIN_M, BUBBLE_A_MAX_M]` so `int (4/3) pi a^3 n_1(a) da == 1` (`ours` after Medwin & Clay 1998)."""
    a = np.asarray(radius_m, dtype=float)
    norm = 3.0 / (8.0 * np.pi * (np.sqrt(BUBBLE_A_MAX_M) - np.sqrt(BUBBLE_A_MIN_M)))
    inside = (a >= BUBBLE_A_MIN_M) & (a <= BUBBLE_A_MAX_M)
    return np.where(inside, norm * np.power(np.maximum(a, BUBBLE_A_MIN_M), -BUBBLE_SLOPE), 0.0)


_UNIT_COEFF_CACHE: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _unit_void_depth_tables(frequency_hz: float, sound_speed: float = NOMINAL_SOUND_SPEED, max_depth_m: float = 60.0):
    """Cached `(z_grid, sv_per_unit_U [1/m], alpha_db_per_m_per_unit_U [dB/m])` at `(frequency_hz, sound_speed)`."""
    key = (round(float(frequency_hz), 2), round(float(sound_speed), 2))
    cached = _UNIT_COEFF_CACHE.get(key)
    if cached is not None and cached[0][-1] >= max_depth_m:
        return cached
    z_top = max(float(max_depth_m), 60.0)
    z_grid = np.linspace(0.0, z_top, 96)
    a_grid = np.geomspace(BUBBLE_A_MIN_M, BUBBLE_A_MAX_M, 600)
    n1 = unit_void_bubble_spectrum(a_grid)[None, :]                                # [1, A]
    sigma_s, sigma_e = bubble_cross_sections(a_grid[None, :], frequency_hz, z_grid[:, None], sound_speed)
    # Differential backscattering cross section for monopole bubbles (ka << 1) is sigma_s / (4 * pi).
    sv_1 = np.trapezoid(n1 * (sigma_s / (4.0 * np.pi)), a_grid, axis=1)           # [Z] 1/m per unit U
    alpha_1 = DB_PER_NEPER_INTENSITY * np.trapezoid(n1 * sigma_e, a_grid, axis=1)  # [Z] dB/m per unit U
    out = (z_grid, sv_1, alpha_1)
    _UNIT_COEFF_CACHE[key] = out
    return out


class ShipWake:
    """Time-evolving 3-D aerated microbubble wake trailing behind an underway surface ship.

    Can be evaluated directly (`void_fraction`, `backscatter_sv`, `attenuation_db_per_m`, `scatterers_at`)
    and attached to a `Scene` via `Scene.add_wake` (or `type: ship_wake` in `build_scene`) as both a per-ping
    volumetric backscatter modifier and an opt-in acoustic curtain attenuator (`cast_curtain=True`).
    """

    def __init__(
        self,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        velocity: Sequence[float] | None = None,
        *,
        heading_deg: float | None = None,
        speed_m_s: float | None = None,
        beam_m: float = 8.0,
        draft_m: float = 3.5,
        vessel_length_m: float = 0.0,
        stern_offset_m: float | None = None,
        surface_z: float | None = None,
        duration_s: float = 180.0,
        decay_time_s: float = 75.0,
        spreading_time_s: float | None = None,
        void_fraction_0: float = 1.0e-5,
        cast_curtain: bool = True,
        n_scatterers: int = 1200,
        coherent: bool = True,
        seed: int = 0,
    ):
        orig = np.asarray(origin, dtype=float)
        if orig.shape != (3,) or not np.all(np.isfinite(orig)):
            raise ValueError("ShipWake: `origin` must be finite [north_m, east_m, z_hull_m]")
        self.origin = orig

        if velocity is not None:
            if heading_deg is not None and speed_m_s is not None:
                raise ValueError("ShipWake: give `velocity` or (`heading_deg`, `speed_m_s`), not both")
            vel = np.asarray(velocity, dtype=float)
            if vel.shape != (3,) or not np.all(np.isfinite(vel)):
                raise ValueError("ShipWake: `velocity` must be finite [vn, ve, vz]")
            spd = float(np.hypot(vel[0], vel[1]))
            if spd <= 1.0e-6:
                raise ValueError("ShipWake: vessel horizontal speed must be > 0 to generate a wake")
            self.velocity = np.array([vel[0], vel[1], 0.0], dtype=float)
            self.speed_m_s = spd
            self.heading_deg = float(np.degrees(np.arctan2(vel[1], vel[0])))
        else:
            if speed_m_s is None or float(speed_m_s) <= 0.0 or not np.isfinite(float(speed_m_s)):
                raise ValueError("ShipWake: give non-zero `velocity` or `speed_m_s > 0`")
            hdg = 0.0 if heading_deg is None else float(heading_deg)
            if not np.isfinite(hdg):
                raise ValueError("ShipWake: `heading_deg` must be finite")
            rad = np.radians(hdg)
            self.speed_m_s = float(speed_m_s)
            self.heading_deg = hdg
            self.velocity = np.array([self.speed_m_s * np.cos(rad), self.speed_m_s * np.sin(rad), 0.0], dtype=float)

        if not (np.isfinite(beam_m) and float(beam_m) > 0.0 and np.isfinite(draft_m) and float(draft_m) > 0.0):
            raise ValueError("ShipWake: `beam_m` and `draft_m` must be finite and > 0")
        if not (np.isfinite(duration_s) and float(duration_s) > 0.0 and np.isfinite(decay_time_s) and float(decay_time_s) > 0.0):
            raise ValueError("ShipWake: `duration_s` and `decay_time_s` must be finite and > 0")
        if not (np.isfinite(void_fraction_0) and float(void_fraction_0) >= 0.0):
            raise ValueError("ShipWake: `void_fraction_0` must be finite and >= 0")
        if int(n_scatterers) < 1:
            raise ValueError("ShipWake: `n_scatterers` must be >= 1")

        self.beam_m = float(beam_m)
        self.draft_m = float(draft_m)
        self.vessel_length_m = float(vessel_length_m)
        self.stern_offset_m = (
            float(stern_offset_m) if stern_offset_m is not None else 0.5 * max(self.vessel_length_m, 0.0)
        )
        self.surface_z = float(orig[2] if surface_z is None else surface_z)
        self.duration_s = float(duration_s)
        self.decay_time_s = float(decay_time_s)
        self.spreading_time_s = (
            float(spreading_time_s) if spreading_time_s is not None else max(self.beam_m / self.speed_m_s, 1.0)
        )
        if not (np.isfinite(self.spreading_time_s) and self.spreading_time_s > 0.0):
            raise ValueError("ShipWake: `spreading_time_s` must be finite and > 0")
        self.void_fraction_0 = float(void_fraction_0)
        self.cast_curtain = bool(cast_curtain)
        self.n_scatterers = int(n_scatterers)
        self.coherent = bool(coherent)
        self.seed = int(seed)

        self.w0_m = 1.5 * self.beam_m
        self.h0_m = 2.0 * self.draft_m
        self.length_m = self.speed_m_s * self.duration_s

        # Unit heading (+ahead), astern (-ahead), and starboard (+perp) horizontal 2-vectors.
        self._ahead = self.velocity[:2] / self.speed_m_s
        self._astern = -self._ahead
        self._across = np.array([-self._ahead[1], self._ahead[0]], dtype=float)

        # Deterministic importance-sampled coordinates in normalized plume space for `scatterers_at`.
        rng = np.random.default_rng(self.seed)
        idx = np.arange(self.n_scatterers, dtype=float)
        self._u_tau = (idx + rng.uniform(0.05, 0.95, self.n_scatterers)) / self.n_scatterers
        # Truncated normal in [-3, 3] for y_perp = 0.5 * W(tau) * eta -> density proportional to exp(-2 * y^2 / W^2).
        u_y = rng.uniform(float(0.5 * (1.0 + erf(-3.0 / np.sqrt(2.0)))), float(0.5 * (1.0 + erf(3.0 / np.sqrt(2.0)))), self.n_scatterers)
        from scipy.special import erfinv
        self._eta_y = np.sqrt(2.0) * erfinv(2.0 * u_y - 1.0)
        self._trunc_y_mass = float(erf(3.0 / np.sqrt(2.0)))
        # Truncated exponential in [0, 6 * H(tau)] for z_rel = -H(tau) * ln(1 - u_z * (1 - exp(-6))).
        self._trunc_z_mass = float(1.0 - np.exp(-6.0))
        u_z = rng.uniform(1.0e-4, 1.0 - 1.0e-4, self.n_scatterers)
        self._xi_z = -np.log(1.0 - u_z * self._trunc_z_mass)
        self._complex_gauss = (rng.standard_normal(self.n_scatterers) + 1.0j * rng.standard_normal(self.n_scatterers)) / np.sqrt(2.0)

    @classmethod
    def from_config(cls, cfg: dict, rng: np.random.Generator | None = None) -> "ShipWake":
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise ValueError(f"ShipWake: expected mapping, got {type(cfg).__name__}")
        for key in cfg:
            if key not in _WAKE_KEYS:
                near = difflib.get_close_matches(str(key), _WAKE_KEYS, n=1)
                hint = f"; did you mean {near[0]!r}?" if near else f" (known: {', '.join(_WAKE_KEYS)})"
                raise ValueError(f"ship_wake.{key}: unknown key{hint}")
        kw = {k: v for k, v in cfg.items() if k not in ("type", "label")}
        if "seed" not in kw and rng is not None:
            kw["seed"] = int(rng.integers(0, 2**31 - 1))
        return cls(**kw)

    def apex_xy(self, t: float = 0.0) -> np.ndarray:
        """Horizontal `[north_m, east_m]` of the wake's stern apex at scenario time `t` (s)."""
        return self.origin[:2] + self.velocity[:2] * float(t) - self.stern_offset_m * self._ahead

    def width_m(self, tau_s):
        """Turbulent wake width `W(tau) = W_0 * (1 + tau / tau_s)^0.28` (m) at wake age `tau_s` >= 0."""
        tau = np.maximum(np.asarray(tau_s, dtype=float), 0.0)
        return self.w0_m * np.power(1.0 + tau / self.spreading_time_s, 0.28)

    def depth_scale_m(self, tau_s):
        """Wake vertical e-folding depth `H(tau) = H_0 * exp(-tau / (3 * tau_e))` (m) at wake age `tau_s` >= 0."""
        tau = np.maximum(np.asarray(tau_s, dtype=float), 0.0)
        return self.h0_m * np.exp(-tau / (3.0 * self.decay_time_s))

    def void_fraction_plume(self, tau_s, y_perp_m, z_rel_m):
        """Void fraction `U(tau, y_perp, z_rel)` in plume coordinates."""
        tau, yp, zr = np.broadcast_arrays(
            np.asarray(tau_s, dtype=float),
            np.asarray(y_perp_m, dtype=float),
            np.asarray(z_rel_m, dtype=float),
        )
        tau_c = np.clip(tau, 0.0, self.duration_s)
        w = self.width_m(tau_c)
        h = self.depth_scale_m(tau_c)
        inside = (
            (tau >= 0.0)
            & (tau <= self.duration_s)
            & (zr >= 0.0)
            & (zr <= 6.0 * h)
            & (np.abs(yp) <= 2.5 * w)
        )
        u = (
            self.void_fraction_0
            * np.exp(-tau_c / self.decay_time_s)
            * np.exp(-2.0 * (yp / w) ** 2)
            * np.exp(-np.maximum(zr, 0.0) / h)
        )
        return np.where(inside, u, 0.0)

    def void_fraction(self, points, t: float = 0.0) -> np.ndarray:
        """Local air void fraction `U(r, t)` at world NED coordinates `points` (`[3]` or `[N, 3]`)."""
        pts = np.asarray(points, dtype=float)
        scalar = pts.ndim == 1
        pts2 = np.atleast_2d(pts)
        rel_xy = pts2[:, :2] - self.apex_xy(t)
        x_astern = rel_xy @ self._astern
        y_perp = rel_xy @ self._across
        z_rel = pts2[:, 2] - self.surface_z
        u = self.void_fraction_plume(x_astern / self.speed_m_s, y_perp, z_rel)
        return float(u[0]) if scalar else u

    def backscatter_sv(
        self,
        tau_s,
        y_perp_m=0.0,
        z_rel_m=1.0,
        frequency_hz: float = 170.0e3,
        sound_speed: float = NOMINAL_SOUND_SPEED,
    ):
        """Volumetric backscattering coefficient `s_v` (1/m, linear) in plume coordinates `(tau_s, y_perp_m, z_rel_m)`."""
        u = self.void_fraction_plume(tau_s, y_perp_m, z_rel_m)
        zr = np.maximum(np.asarray(z_rel_m, dtype=float), 0.0)
        z_grid, sv_1, _ = _unit_void_depth_tables(frequency_hz, sound_speed, max_depth_m=float(np.max(zr)) + 1.0)
        sv = u * np.interp(zr, z_grid, sv_1)
        return float(sv) if np.ndim(tau_s) == 0 and np.ndim(y_perp_m) == 0 and np.ndim(z_rel_m) == 0 else sv

    def attenuation_db_per_m(
        self,
        tau_s,
        y_perp_m=0.0,
        z_rel_m=1.0,
        frequency_hz: float = 170.0e3,
        sound_speed: float = NOMINAL_SOUND_SPEED,
    ):
        """Excess microbubble attenuation `alpha_b` (dB/m) in plume coordinates `(tau_s, y_perp_m, z_rel_m)`."""
        u = self.void_fraction_plume(tau_s, y_perp_m, z_rel_m)
        zr = np.maximum(np.asarray(z_rel_m, dtype=float), 0.0)
        z_grid, _, alpha_1 = _unit_void_depth_tables(frequency_hz, sound_speed, max_depth_m=float(np.max(zr)) + 1.0)
        alpha = u * np.interp(zr, z_grid, alpha_1)
        return float(alpha) if np.ndim(tau_s) == 0 and np.ndim(y_perp_m) == 0 and np.ndim(z_rel_m) == 0 else alpha

    def scatterers_at(
        self,
        t: float,
        frequency_hz: float,
        sound_speed: float = NOMINAL_SOUND_SPEED,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(positions [N, 3], amplitudes [N], velocities [N, 3])` of the 3-D wake volume scatterers at time `t`.

        Scatterers are importance-sampled inside the wake plume `(tau, y_perp, z_rel)` with exact volume Jacobian
        `Delta_V_i = 1 / (N * p(r_i))` so the incoherent sum of `|amplitude_i|^2` over any wake-age interval
        equals the 3-D volume integral `int s_v(f, r) dV` (`Medwin & Clay` 1998, `via secondary`; `ours`).
        """
        tau = self._u_tau * self.duration_s
        x_astern = self.speed_m_s * tau
        w = self.width_m(tau)
        h = self.depth_scale_m(tau)
        y_perp = 0.5 * w * self._eta_y
        z_rel = h * self._xi_z

        apex = self.apex_xy(t)
        xy = apex[None, :] + x_astern[:, None] * self._astern[None, :] + y_perp[:, None] * self._across[None, :]
        positions = np.column_stack([xy, self.surface_z + z_rel])

        if self.void_fraction_0 <= 0.0:
            return positions, np.zeros(self.n_scatterers, dtype=complex), np.zeros((self.n_scatterers, 3), dtype=float)

        # Sampling PDF: p(x_astern, y_perp, z_rel) = (1 / length_m) * [sqrt(2/pi)/(W * erf_mass) * exp(-2 y^2 / W^2)]
        #                                            * [1/(H * z_mass) * exp(-z / H)].
        # Therefore U / p = U_0 * exp(-tau / tau_e) * length_m * (W * sqrt(pi / 2) * erf_mass) * (H * z_mass)!
        z_grid, sv_1, _ = _unit_void_depth_tables(frequency_hz, sound_speed, max_depth_m=float(np.max(z_rel)) + 1.0)
        u_over_pdf = (
            self.void_fraction_0
            * np.exp(-tau / self.decay_time_s)
            * self.length_m
            * (w * np.sqrt(0.5 * np.pi) * self._trunc_y_mass)
            * (h * self._trunc_z_mass)
        )
        sigma_bistatic_i = np.interp(z_rel, z_grid, sv_1) * (u_over_pdf / self.n_scatterers)
        rms = np.sqrt(np.maximum(sigma_bistatic_i, 0.0))

        if self.coherent:
            speckle = self._complex_gauss
        else:
            rng = np.random.default_rng([self.seed, int(round(float(t) * 1.0e6))])
            speckle = (rng.standard_normal(self.n_scatterers) + 1.0j * rng.standard_normal(self.n_scatterers)) / np.sqrt(2.0)
        amplitudes = rms * speckle
        velocities = np.zeros((self.n_scatterers, 3), dtype=float)
        return positions, amplitudes, velocities

    def nominal(self) -> tuple[np.ndarray, np.ndarray]:
        """Initial scatterers at `t = 0` at a nominal 170 kHz frequency for `Scene` registration."""
        pts, amp, _ = self.scatterers_at(0.0, 170.0e3)
        return pts, amp

    def evaluate(self, ctx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`Scene` per-ping modifier hook (`targets.PingContext` -> `(positions, amplitudes, velocities)`)."""
        freq = 170.0e3 if ctx.frequency is None else float(ctx.frequency)
        return self.scatterers_at(float(ctx.time), freq, float(ctx.sound_speed))

    def _segment_loss_db(
        self,
        a_pts: np.ndarray,
        b_pts: np.ndarray,
        t: float,
        frequency_hz: float,
        sound_speed: float = NOMINAL_SOUND_SPEED,
    ) -> np.ndarray:
        """Vectorized one-wake excess attenuation line integral `int_{a}^{b} alpha_b(f, r(s)) ds` (dB) for `N` segments."""
        n = len(a_pts)
        out = np.zeros(n, dtype=float)
        if self.void_fraction_0 <= 0.0 or n == 0:
            return out

        d_world = b_pts - a_pts
        seg_len = np.linalg.norm(d_world, axis=1)

        # Transform segment endpoints and direction into the wake's oriented bounding box (x_astern, y_perp, z_rel).
        apex = self.apex_xy(t)
        rel_a = a_pts[:, :2] - apex[None, :]
        ax = rel_a @ self._astern
        ay = rel_a @ self._across
        az = a_pts[:, 2] - self.surface_z

        dx = d_world[:, :2] @ self._astern
        dy = d_world[:, :2] @ self._across
        dz = d_world[:, 2]

        x_hi = self.length_m
        y_hi = 2.5 * float(self.width_m(self.duration_s))
        z_hi = 6.0 * self.h0_m

        lo = np.array([0.0, -y_hi, 0.0])
        hi = np.array([x_hi, y_hi, z_hi])
        a_obb = np.column_stack([ax, ay, az])
        d_obb = np.column_stack([dx, dy, dz])

        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (lo[None, :] - a_obb) / d_obb
            t1 = (hi[None, :] - a_obb) / d_obb
        parallel = np.abs(d_obb) <= 1.0e-12
        inside_slab = (a_obb >= lo[None, :]) & (a_obb <= hi[None, :])
        near = np.where(parallel, np.where(inside_slab, -np.inf, np.inf), np.minimum(t0, t1))
        far = np.where(parallel, np.where(inside_slab, np.inf, -np.inf), np.maximum(t0, t1))

        u_enter = np.maximum(near.max(axis=1), 0.0)
        u_leave = np.minimum(far.min(axis=1), 1.0)
        hit = (u_leave > u_enter) & (seg_len > 1.0e-9)
        if not np.any(hit):
            return out

        idx = np.flatnonzero(hit)
        ue = u_enter[idx, None]                                                 # [H, 1]
        ul = u_leave[idx, None]                                                 # [H, 1]
        half_du = 0.5 * (ul - ue)                                               # [H, 1]
        u_q = 0.5 * (ue + ul) + half_du * _GL_NODES[None, :]                    # [H, Q]

        xq = ax[idx, None] + u_q * dx[idx, None]
        yq = ay[idx, None] + u_q * dy[idx, None]
        zq = az[idx, None] + u_q * dz[idx, None]

        tau_q = xq / self.speed_m_s
        u_void = self.void_fraction_plume(tau_q, yq, zq)                        # [H, Q]
        if not np.any(u_void > 0.0):
            return out
        z_grid, _, alpha_1 = _unit_void_depth_tables(
            frequency_hz, sound_speed, max_depth_m=max(float(np.max(zq)), 1.0) + 1.0
        )
        alpha_q = u_void * np.interp(np.maximum(zq, 0.0), z_grid, alpha_1)      # [H, Q] dB/m
        ds = half_du * seg_len[idx, None] * _GL_WEIGHTS[None, :]                # [H, Q] m
        out[idx] = np.sum(alpha_q * ds, axis=1)
        return out


def wake_curtain_loss_db(
    p_a,
    p_b,
    wakes: ShipWake | Sequence[ShipWake],
    t: float,
    frequency_hz: float,
    *,
    sound_speed: float = NOMINAL_SOUND_SPEED,
):
    """One-way excess microbubble attenuation (dB, >= 0) along 3-D segment(s) `p_a -> p_b` through `wakes` at time `t`.

    `p_a` and `p_b` may each be `[3]` or `[N, 3]`. Returns a `float` when both inputs are 1-D `[3]`, else a 1-D
    `np.ndarray` of shape `[N]`.
    """
    a = np.asarray(p_a, dtype=float)
    b = np.asarray(p_b, dtype=float)
    scalar = a.ndim == 1 and b.ndim == 1
    a2 = np.atleast_2d(a)
    b2 = np.atleast_2d(b)
    if a2.shape[-1] != 3 or b2.shape[-1] != 3:
        raise ValueError("wake_curtain_loss_db: `p_a` and `p_b` must have last dimension 3")
    n = max(len(a2), len(b2))
    a_full = np.broadcast_to(a2, (n, 3))
    b_full = np.broadcast_to(b2, (n, 3))

    wake_list = [wakes] if isinstance(wakes, ShipWake) else list(wakes)
    total_db = np.zeros(n, dtype=float)
    for w in wake_list:
        total_db += w._segment_loss_db(a_full, b_full, float(t), float(frequency_hz), sound_speed=float(sound_speed))
    return float(total_db[0]) if scalar else total_db


def apply_wake_curtain(
    amplitudes: np.ndarray,
    tx_position,
    rx_position,
    points: np.ndarray,
    wakes: Sequence[ShipWake],
    t: float,
    frequency_hz: float,
    *,
    sound_speed: float = NOMINAL_SOUND_SPEED,
    exclude_slices: Sequence[slice | None] | None = None,
    tx_paths=None,
    rx_paths=None,
) -> np.ndarray:
    """Attenuate scatterer `amplitudes` by two-way wake curtain loss
    `10^(-TL_wake(tx -> x) / 20) * 10^(-TL_wake(x -> rx) / 20)` for all `wakes` with `cast_curtain=True`.

    `tx_paths`, `rx_paths` (opt-in; the `refracted` tier, sonar-xp9i phase 2): (paths [S, n + 1, 3], have [S]) from
    RefractedProvider.earliest_paths, sensor to scatterer. A scatterer with a path takes the line integral along its
    chords (the integral is additive over them), one without keeps the straight line."""
    if not wakes or len(amplitudes) == 0:
        return amplitudes
    total_loss_db = np.zeros(len(amplitudes), dtype=float)
    slices = list(exclude_slices) if exclude_slices is not None else [None] * len(wakes)
    tx_arr = np.broadcast_to(np.asarray(tx_position, dtype=float).reshape(1, 3), (len(points), 3))
    rx_arr = np.broadcast_to(np.asarray(rx_position, dtype=float).reshape(1, 3), (len(points), 3))
    def leg(w, sensor_arr, paths, forward):
        loss = (w._segment_loss_db(sensor_arr, points, float(t), float(frequency_hz), sound_speed=float(sound_speed))
                if forward else
                w._segment_loss_db(points, sensor_arr, float(t), float(frequency_hz), sound_speed=float(sound_speed)))
        if paths is None:
            return loss
        pth, have = paths
        rows = np.flatnonzero(have)
        if len(rows):
            n_seg = pth.shape[1] - 1
            a = pth[rows, :-1].reshape(-1, 3)
            b = pth[rows, 1:].reshape(-1, 3)
            per = w._segment_loss_db(a, b, float(t), float(frequency_hz), sound_speed=float(sound_speed))
            loss = loss.copy()
            loss[rows] = per.reshape(len(rows), n_seg).sum(axis=1)
        return loss

    for w, own_sl in zip(wakes, slices):
        if not w.cast_curtain:
            continue
        loss_two_way = leg(w, tx_arr, tx_paths, True)
        if np.allclose(tx_position, rx_position, atol=1.0e-6) and rx_paths is None:
            loss_two_way = 2.0 * loss_two_way
        else:
            loss_two_way = loss_two_way + leg(w, rx_arr, rx_paths, False)
        if own_sl is not None:
            loss_two_way[own_sl] = 0.0
        total_loss_db += loss_two_way
    if not np.any(total_loss_db > 0.0):
        return amplitudes
    return amplitudes * np.power(10.0, -total_loss_db / 20.0)
