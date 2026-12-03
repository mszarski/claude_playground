"""3-D horizontal ocean fronts and Garrett-Munk internal-wave sound-speed perturbations for N x 2-D ray tracing.

Two range- and azimuth-dependent water-column mechanisms are provided for the `eigenray` (Bellhop) tier and its N x 2-D
reverberation fan (`sim/reverb_relief.py`):

1. `OceanFront`: a 2.5-D horizontal water-mass front across the `(north, east)` map, transitioning smoothly over half-width
   `half_width_m` ($L_f > 0$) along horizontal unit normal $\\hat{\\mathbf{n}}$ from the background sound-speed profile to a
   perturbed/warm water mass (`delta_speed_m_s` or `warm_ssp_speed`). Along any radial bearing $\\psi$ from a source at
   `(x_s, y_s)`, `speed_section` extracts the range-dependent 2-D sound-speed section `ssp_speed_by_range[r, z]` for
   Bellhop's `'QVW'` quadrilateral `.ssp` reader.
2. `InternalWaveField`: deterministic WKB modal synthesis of stochastic internal-wave sound-speed perturbations
   $\\delta c(x, y, z, t)$ with Garrett-Munk modal weights $(j^2 + j_*^2)^{-1}$ ($j_* = 3$) and horizontal dispersion,
   scaled by WKB vertical displacement $\\propto \\sqrt{N(z)/N_0}$ and potential sound-speed gradient
   $(\\partial c / \\partial z)_{\\text{pot}} = \\partial c_0 / \\partial z - \\gamma_a$.

Sources and status:
- Jensen, F. B., Kuperman, W. A., Porter, M. B. & Schmidt, H. (2011), *Computational Ocean Acoustics*, 2nd ed.,
  Springer, Ch. 1 & 3 (range-dependent frontal sound-speed sections in N x 2-D ray tracing, `confirmed` / `via secondary`).
- Garrett, C. & Munk, W. (1972), *Geophys. Fluid Dyn.* 2, 225-264 and (1975), *J. Geophys. Res.* 80, 291-297;
  Munk, W. & Zachariasen, F. (1976), *J. Acoust. Soc. Am.* 59, 818-838; Colosi, J. A. & Brown, M. G. (1998),
  "Efficient numerical simulation of stochastic internal-wave-induced sound-speed perturbation fields,"
  *J. Acoust. Soc. Am.* 103(4), 2232-2235 (`via secondary`; compact WKB modal synthesis `ours`).
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from .bellhop import OceanEnvironment

# Adiabatic sound-speed gradient in seawater (pressure effect alone), s^-1 (Munk & Zachariasen 1976, `via secondary`).
ADIABATIC_GRADIENT_PER_S = 0.0163
# Earth rotation rate (rad/s) for inertial frequency f_i = 2 Omega |sin(lat)|.
EARTH_OMEGA_RAD_S = 7.292115e-5
# Approximate thermal buoyancy-to-sound-speed-gradient coupling g * alpha_T / (dc/dT) (m^-1 s^-1, `ours`).
THERMOCLINE_BUOYANCY_COUPLING = 4.9e-4
# Minimum positive sound speed floor (m/s) when superposing strong perturbations.
MIN_SOUND_SPEED_M_S = 1350.0

_FRONT_KEYS = (
    "point",
    "normal_deg",
    "normal",
    "half_width_m",
    "delta_speed_m_s",
    "delta_depth_m",
    "mixed_layer_m",
    "transition_m",
    "decay",
    "warm_ssp_speed",
    "warm_ssp_depth",
)

_IW_KEYS = (
    "rms_speed_m_s",
    "gm_strength",
    "n_modes",
    "n_azimuths",
    "j_star",
    "latitude_deg",
    "n0_cph",
    "buoyancy_scale_m",
    "buoyancy_cph",
    "buoyancy_depth_m",
    "seed",
)

_OCEAN_3D_KEYS = (
    "front",
    "fronts",
    "internal_waves",
    "azimuth_step_deg",
    "range_step_m",
    "n_depths",
    "scenario_time",
)


def _check_keys(cfg: dict, allowed: Sequence[str], prefix: str) -> None:
    for key in cfg:
        if key not in allowed:
            near = difflib.get_close_matches(str(key), allowed, n=1)
            hint = f"; did you mean {near[0]!r}?" if near else f" (known: {', '.join(allowed)})"
            raise ValueError(f"{prefix}{key}: unknown key{hint}")


class OceanFront:
    """A 2.5-D horizontal ocean front across the `(north, east)` map.

    The frontal transition weight at horizontal position `(x, y)` = `(north_m, east_m)` is
    `w(x, y) = 0.5 * (1 + tanh(((x - x0) * nx + (y - y0) * ny) / half_width_m))` in `[0, 1]`,
    where `point = [x0, y0]` lies on the front axis and unit normal `[nx, ny]` (`normal_deg` clockwise
    from North `+x` toward East `+y`, or explicit `normal`) points toward the warm/perturbed water mass
    (Jensen et al. 2011, Ch. 1 & 3, `via secondary`; analytical 2.5-D parametrization `ours`).
    """

    def __init__(
        self,
        point: Sequence[float] = (0.0, 0.0),
        *,
        normal_deg: float | None = None,
        normal: Sequence[float] | None = None,
        half_width_m: float = 500.0,
        delta_speed_m_s: float | Sequence[float] | None = None,
        delta_depth_m: Sequence[float] | None = None,
        mixed_layer_m: float | None = None,
        transition_m: float | None = None,
        decay: str = "tanh",
        warm_ssp_speed: Sequence[float] | None = None,
        warm_ssp_depth: Sequence[float] | None = None,
    ):
        pt = np.asarray(point, dtype=float)
        if pt.shape != (2,) or not np.all(np.isfinite(pt)):
            raise ValueError("OceanFront: `point` must be finite [north_m, east_m]")
        self.point = pt

        if normal is not None and normal_deg is not None:
            raise ValueError("OceanFront: give `normal_deg` or `normal`, not both")
        if normal is not None:
            nrm = np.asarray(normal, dtype=float)
            if nrm.shape != (2,) or not np.all(np.isfinite(nrm)) or np.linalg.norm(nrm) <= 1e-12:
                raise ValueError("OceanFront: `normal` must be a non-zero finite 2-vector [nx, ny]")
            self.normal = nrm / float(np.linalg.norm(nrm))
            self.normal_deg = float(np.degrees(np.arctan2(self.normal[1], self.normal[0])))
        else:
            deg = 0.0 if normal_deg is None else float(normal_deg)
            if not np.isfinite(deg):
                raise ValueError("OceanFront: `normal_deg` must be finite")
            rad = np.radians(deg)
            self.normal = np.array([np.cos(rad), np.sin(rad)], dtype=float)
            self.normal_deg = deg

        hw = float(half_width_m)
        if not (np.isfinite(hw) and hw > 0.0):
            raise ValueError("OceanFront: `half_width_m` must be finite and > 0")
        self.half_width_m = hw

        if (delta_speed_m_s is None) == (warm_ssp_speed is None):
            raise ValueError("OceanFront: give either `delta_speed_m_s` or `warm_ssp_speed` (not both)")

        if decay not in ("tanh", "exp"):
            raise ValueError(f"OceanFront: `decay` must be 'tanh' or 'exp', got {decay!r}")
        self.decay = decay

        self.mixed_layer_m = None if mixed_layer_m is None else float(mixed_layer_m)
        if self.mixed_layer_m is not None and not (np.isfinite(self.mixed_layer_m) and self.mixed_layer_m > 0.0):
            raise ValueError("OceanFront: `mixed_layer_m` must be finite and > 0")

        self.transition_m = None if transition_m is None else float(transition_m)
        if self.transition_m is not None and not (np.isfinite(self.transition_m) and self.transition_m > 0.0):
            raise ValueError("OceanFront: `transition_m` must be finite and > 0")

        self.warm_ssp_speed = None
        self.warm_ssp_depth = None
        self.delta_speed_scalar: float | None = None
        self.delta_speed_array: np.ndarray | None = None
        self.delta_depth_m: np.ndarray | None = None

        if warm_ssp_speed is not None:
            ws = np.asarray(warm_ssp_speed, dtype=float)
            if ws.ndim != 1 or len(ws) < 2 or not np.all(np.isfinite(ws)) or np.any(ws <= 0.0):
                raise ValueError("OceanFront: `warm_ssp_speed` must be a 1-D array of >= 2 positive speeds")
            self.warm_ssp_speed = ws
            if warm_ssp_depth is not None:
                wd = np.asarray(warm_ssp_depth, dtype=float)
                if wd.shape != ws.shape or wd[0] != 0.0 or np.any(np.diff(wd) <= 0.0):
                    raise ValueError("OceanFront: `warm_ssp_depth` must match `warm_ssp_speed`, start at 0, and increase")
                self.warm_ssp_depth = wd
        else:
            arr = np.asarray(delta_speed_m_s, dtype=float)
            if not np.all(np.isfinite(arr)):
                raise ValueError("OceanFront: `delta_speed_m_s` must be finite")
            if arr.ndim == 0:
                self.delta_speed_scalar = float(arr)
            elif arr.ndim == 1 and len(arr) >= 2:
                self.delta_speed_array = arr
                if delta_depth_m is not None:
                    dd = np.asarray(delta_depth_m, dtype=float)
                    if dd.shape != arr.shape or dd[0] != 0.0 or np.any(np.diff(dd) <= 0.0):
                        raise ValueError("OceanFront: `delta_depth_m` must match `delta_speed_m_s`, start at 0, and increase")
                    self.delta_depth_m = dd
            else:
                raise ValueError("OceanFront: `delta_speed_m_s` must be a scalar or 1-D array of length >= 2")

    @classmethod
    def from_config(cls, cfg) -> "OceanFront | None":
        if cfg is None or cfg is False:
            return None
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise ValueError(f"OceanFront: expected mapping, got {type(cfg).__name__}")
        _check_keys(cfg, _FRONT_KEYS, "front.")
        return cls(**cfg)

    def weight(self, x, y) -> np.ndarray:
        """Frontal transition weight `w(x, y)` in `[0, 1]` at horizontal `(north, east)` coordinates."""
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        signed_dist = (xa - self.point[0]) * self.normal[0] + (ya - self.point[1]) * self.normal[1]
        return 0.5 * (1.0 + np.tanh(signed_dist / self.half_width_m))

    def delta_profile(self, depths_m, base_speed) -> np.ndarray:
        """Depth profile `[n_depth]` of the full across-front sound-speed difference `c_warm(z) - c_base(z)`."""
        z = np.asarray(depths_m, dtype=float)
        c0 = np.asarray(base_speed, dtype=float)
        if self.warm_ssp_speed is not None:
            if self.warm_ssp_depth is not None:
                c_warm = np.interp(z, self.warm_ssp_depth, self.warm_ssp_speed)
            elif len(self.warm_ssp_speed) == len(z):
                c_warm = self.warm_ssp_speed
            else:
                z_src = np.linspace(0.0, float(z[-1]), len(self.warm_ssp_speed))
                c_warm = np.interp(z, z_src, self.warm_ssp_speed)
            return c_warm - c0
        if self.delta_speed_array is not None:
            if self.delta_depth_m is not None:
                return np.interp(z, self.delta_depth_m, self.delta_speed_array)
            if len(self.delta_speed_array) != len(z):
                raise ValueError(
                    f"OceanFront: `delta_speed_m_s` array has length {len(self.delta_speed_array)}, "
                    f"which does not match depth grid length {len(z)}; supply `delta_depth_m` to interpolate"
                )
            return self.delta_speed_array.copy()
        dc0 = float(self.delta_speed_scalar or 0.0)
        if self.mixed_layer_m is None:
            return np.full_like(z, dc0, dtype=float)
        z_ml = self.mixed_layer_m
        if self.decay == "exp":
            return dc0 * np.exp(-np.maximum(z, 0.0) / z_ml)
        lz = self.transition_m if self.transition_m is not None else 0.35 * z_ml
        shape = (1.0 + np.tanh((z_ml - z) / lz)) / (1.0 + np.tanh(z_ml / lz))
        return dc0 * shape

    def speed_at_xy(self, x, y, depths_m, base_speed) -> np.ndarray:
        """Sound-speed profile `[..., n_depth]` at horizontal `(x, y)`."""
        c0 = np.asarray(base_speed, dtype=float)
        dc = self.delta_profile(depths_m, c0)
        w = self.weight(x, y)
        return np.maximum(c0 + w[..., None] * dc, MIN_SOUND_SPEED_M_S)

    def speed_section(
        self,
        origin_xy: Sequence[float],
        bearing_rad: float,
        ranges_m: Sequence[float],
        depths_m: Sequence[float],
        base_speed: Sequence[float],
    ) -> np.ndarray:
        """Range-dependent sound-speed section `[n_range, n_depth]` along `bearing_rad` from `origin_xy`.

        When `ranges_m[0] == 0.0`, row 0 is evaluated directly at `origin_xy` so every bearing from the same
        source shares the exact local profile required by `OceanEnvironment._check_sections()`.
        """
        ox, oy = float(origin_xy[0]), float(origin_xy[1])
        r = np.asarray(ranges_m, dtype=float)
        x = ox + r * np.cos(float(bearing_rad))
        y = oy + r * np.sin(float(bearing_rad))
        sec = self.speed_at_xy(x, y, depths_m, base_speed)
        if len(r) > 0 and r[0] == 0.0:
            sec[0] = self.speed_at_xy(ox, oy, depths_m, base_speed)
        return sec


class InternalWaveField:
    """Deterministic WKB Garrett-Munk internal-wave sound-speed perturbation `delta_c(x, y, z, t)`.

    Superposes `n_modes * n_azimuths` internal-wave modes with vertical WKB eigenfunctions `sin(pi * j * z_hat(z))`,
    Garrett-Munk modal energy weights `(j^2 + j_*^2)^-1` (`j_* = 3`), and Garrett-Munk horizontal dispersion,
    weighted vertically by `sqrt(N(z) / N_0) * (dc/dz)_pot` (Garrett & Munk 1972, 1975; Munk & Zachariasen 1976;
    Colosi & Brown 1998, `via secondary`; compact WKB modal synthesis `ours`).

    When `gm_strength == 0.0` or `rms_speed_m_s == 0.0`, `delta_speed` is identically `0.0` everywhere.
    """

    def __init__(
        self,
        *,
        rms_speed_m_s: float = 0.5,
        gm_strength: float = 1.0,
        n_modes: int = 8,
        n_azimuths: int = 8,
        j_star: float = 3.0,
        latitude_deg: float = 30.0,
        n0_cph: float = 3.0,
        buoyancy_scale_m: float = 1000.0,
        buoyancy_cph: Sequence[float] | None = None,
        buoyancy_depth_m: Sequence[float] | None = None,
        seed: int = 0,
    ):
        rms = float(rms_speed_m_s)
        gm = float(gm_strength)
        if not (np.isfinite(rms) and rms >= 0.0):
            raise ValueError("InternalWaveField: `rms_speed_m_s` must be finite and >= 0")
        if not (np.isfinite(gm) and gm >= 0.0):
            raise ValueError("InternalWaveField: `gm_strength` must be finite and >= 0")
        if int(n_modes) < 1 or int(n_azimuths) < 1:
            raise ValueError("InternalWaveField: `n_modes` and `n_azimuths` must be >= 1")
        if not (np.isfinite(j_star) and float(j_star) > 0.0):
            raise ValueError("InternalWaveField: `j_star` must be finite and > 0")
        if not (np.isfinite(n0_cph) and float(n0_cph) > 0.0):
            raise ValueError("InternalWaveField: `n0_cph` must be finite and > 0")
        if not (np.isfinite(buoyancy_scale_m) and float(buoyancy_scale_m) > 0.0):
            raise ValueError("InternalWaveField: `buoyancy_scale_m` must be finite and > 0")

        self.rms_speed_m_s = rms
        self.gm_strength = gm
        self.n_modes = int(n_modes)
        self.n_azimuths = int(n_azimuths)
        self.j_star = float(j_star)
        self.latitude_deg = float(latitude_deg)
        self.n0_cph = float(n0_cph)
        self.n0_rad_s = self.n0_cph * (2.0 * np.pi / 3600.0)
        self.buoyancy_scale_m = float(buoyancy_scale_m)
        self.seed = int(seed)

        self.buoyancy_cph = None if buoyancy_cph is None else np.asarray(buoyancy_cph, dtype=float)
        self.buoyancy_depth_m = None if buoyancy_depth_m is None else np.asarray(buoyancy_depth_m, dtype=float)
        if self.buoyancy_cph is not None:
            if self.buoyancy_cph.ndim != 1 or len(self.buoyancy_cph) < 2 or np.any(self.buoyancy_cph <= 0.0):
                raise ValueError("InternalWaveField: `buoyancy_cph` must be a 1-D array of >= 2 positive values")
            if self.buoyancy_depth_m is not None and self.buoyancy_depth_m.shape != self.buoyancy_cph.shape:
                raise ValueError("InternalWaveField: `buoyancy_depth_m` must have the same length as `buoyancy_cph`")

        # Deterministic spectral draw (seed-reproducible).
        rng = np.random.default_rng(self.seed)
        j_idx = np.arange(1, self.n_modes + 1, dtype=float)
        h_j = 1.0 / (j_idx**2 + self.j_star**2)
        h_j /= h_j.sum()
        self._mode_j = np.repeat(j_idx, self.n_azimuths)                        # [M]
        self._amp_j = np.sqrt(2.0 * np.repeat(h_j, self.n_azimuths) / self.n_azimuths)  # [M]
        # Inverse-CDF quantiles for GM75 frequency spectrum B(omega) ~ f_i / (omega * sqrt(omega^2 - f_i^2)):
        # omega = f_i / cos(theta) with theta uniform in (theta_lo, theta_hi).
        u_omega = (np.arange(self.n_azimuths, dtype=float) + rng.uniform(0.15, 0.85, self.n_azimuths)) / self.n_azimuths
        self._u_omega = np.tile(u_omega, self.n_modes)                          # [M]
        # Stratified horizontal wavevector azimuths in [0, 2*pi) and random phases in [0, 2*pi).
        az_base = (np.arange(self.n_azimuths, dtype=float) + rng.uniform(0.0, 1.0, self.n_azimuths)) * (2.0 * np.pi / self.n_azimuths)
        az_all = np.concatenate([np.roll(az_base, m) + rng.uniform(-0.15, 0.15, self.n_azimuths) for m in range(self.n_modes)])
        self._dir_x = np.cos(az_all)
        self._dir_y = np.sin(az_all)
        self._phase = rng.uniform(0.0, 2.0 * np.pi, self.n_modes * self.n_azimuths)

    @classmethod
    def from_config(cls, cfg) -> "InternalWaveField | None":
        if cfg is None or cfg is False:
            return None
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise ValueError(f"InternalWaveField: expected mapping, got {type(cfg).__name__}")
        _check_keys(cfg, _IW_KEYS, "internal_waves.")
        return cls(**cfg)

    @property
    def is_active(self) -> bool:
        return self.gm_strength > 0.0 and self.rms_speed_m_s > 0.0

    def stratification(self, depths_m: Sequence[float], base_speed: Sequence[float]):
        """Return `(N_rad_s [Z], dc_pot_dz [Z], z_hat [Z])` on `depths_m`."""
        z = np.asarray(depths_m, dtype=float)
        c0 = np.asarray(base_speed, dtype=float)
        dc_dz = np.gradient(c0, z) if len(z) >= 2 else np.zeros_like(z)
        dc_pot_dz = dc_dz - ADIABATIC_GRADIENT_PER_S

        if self.buoyancy_cph is not None:
            if self.buoyancy_depth_m is not None:
                n_cph = np.interp(z, self.buoyancy_depth_m, self.buoyancy_cph)
            elif len(self.buoyancy_cph) == len(z):
                n_cph = self.buoyancy_cph
            else:
                n_cph = np.interp(z, np.linspace(0.0, float(z[-1]), len(self.buoyancy_cph)), self.buoyancy_cph)
            n_rad_s = n_cph * (2.0 * np.pi / 3600.0)
        else:
            n_bg = self.n0_rad_s * np.exp(-np.maximum(z, 0.0) / self.buoyancy_scale_m)
            n_therm_sq = THERMOCLINE_BUOYANCY_COUPLING * np.maximum(-dc_pot_dz, 0.0)
            n_rad_s = np.sqrt(n_bg**2 + n_therm_sq)

        cum = np.zeros_like(z)
        if len(z) >= 2:
            cum[1:] = np.cumsum(0.5 * (n_rad_s[:-1] + n_rad_s[1:]) * np.diff(z))
        total = float(cum[-1]) if len(cum) and cum[-1] > 0.0 else 1.0
        z_hat = np.clip(cum / total, 0.0, 1.0)
        return n_rad_s, dc_pot_dz, z_hat

    def delta_speed(
        self,
        x,
        y,
        depths_m: Sequence[float],
        base_speed: Sequence[float],
        t: float = 0.0,
    ) -> np.ndarray:
        """Perturbation `delta_c(x, y, z, t)` (m/s) with shape `(*broadcast(x, y).shape, len(depths_m))`."""
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        z = np.asarray(depths_m, dtype=float)
        out_shape = xa.shape + (len(z),)
        if not self.is_active:
            return np.zeros(out_shape, dtype=float)

        n_rad_s, dc_pot_dz, z_hat = self.stratification(z, base_speed)
        depth_span = max(float(z[-1] - z[0]), 1.0)
        n_bar = float(np.trapezoid(n_rad_s, z) / depth_span) if len(z) >= 2 else float(n_rad_s[0])
        n_max = max(float(np.max(n_rad_s)), 2.0 * EARTH_OMEGA_RAD_S)
        f_i = max(2.0 * EARTH_OMEGA_RAD_S * abs(np.sin(np.radians(self.latitude_deg))), 1.0e-5)
        f_i = min(f_i, 0.4 * n_max)

        theta_lo = 0.08
        theta_hi = max(float(np.arccos(np.clip(f_i / (0.85 * n_max), 0.02, 0.98))), theta_lo + 0.05)
        theta = theta_lo + self._u_omega * (theta_hi - theta_lo)
        omega = f_i / np.cos(theta)
        kh = (np.pi * self._mode_j / max(n_bar * depth_span, 1.0e-3)) * np.sqrt(
            np.maximum(omega**2 - f_i**2, 0.0) / np.maximum(1.0 - (omega / n_max) ** 2, 0.05)
        )
        kx = kh * self._dir_x
        ky = kh * self._dir_y

        # Vertical WKB modes [M, Z] and physical depth envelope [Z].
        sin_modes = np.sin(np.pi * self._mode_j[:, None] * z_hat[None, :])      # [M, Z]
        envelope = np.sqrt(n_rad_s / self.n0_rad_s) * dc_pot_dz                 # [Z]

        # Analytical horizontal variance across depth so peak RMS equals sqrt(gm_strength) * rms_speed_m_s.
        j_idx = np.arange(1, self.n_modes + 1, dtype=float)
        h_j = 1.0 / (j_idx**2 + self.j_star**2)
        h_j /= h_j.sum()
        modal_rms_z = np.sqrt(np.sum(h_j[:, None] * np.sin(np.pi * j_idx[:, None] * z_hat[None, :]) ** 2, axis=0))
        raw_rms_z = np.abs(envelope) * modal_rms_z
        peak_rms = float(np.max(raw_rms_z))
        if peak_rms <= 1.0e-15:
            return np.zeros(out_shape, dtype=float)
        scale = np.sqrt(self.gm_strength) * self.rms_speed_m_s / peak_rms

        # Evaluate horizontal phase [P, M] * vertical weights [M, Z] -> [P, Z].
        xf = xa.ravel()[:, None]
        yf = ya.ravel()[:, None]
        cos_phase = np.cos(xf * kx[None, :] + yf * ky[None, :] - omega[None, :] * float(t) + self._phase[None, :])
        weighted_modes = (self._amp_j[:, None] * sin_modes) * (scale * envelope)[None, :]
        dc = cos_phase @ weighted_modes
        return dc.reshape(out_shape)

    def speed_section(
        self,
        origin_xy: Sequence[float],
        bearing_rad: float,
        ranges_m: Sequence[float],
        depths_m: Sequence[float],
        base_speed: Sequence[float],
        t: float = 0.0,
    ) -> np.ndarray:
        """Range-dependent sound-speed section `[n_range, n_depth]` along `bearing_rad` from `origin_xy`."""
        r = np.asarray(ranges_m, dtype=float)
        z = np.asarray(depths_m, dtype=float)
        c0 = np.asarray(base_speed, dtype=float)
        if not self.is_active:
            return np.broadcast_to(c0[None, :], (len(r), len(z))).copy()
        ox, oy = float(origin_xy[0]), float(origin_xy[1])
        x = ox + r * np.cos(float(bearing_rad))
        y = oy + r * np.sin(float(bearing_rad))
        if len(r) > 0 and r[0] == 0.0:
            x[0], y[0] = ox, oy
        sec = np.maximum(c0[None, :] + self.delta_speed(x, y, z, c0, t=t), MIN_SOUND_SPEED_M_S)
        if len(r) > 0 and r[0] == 0.0:
            sec[0] = np.maximum(c0 + self.delta_speed(ox, oy, z, c0, t=t), MIN_SOUND_SPEED_M_S)
        return sec


@dataclass
class RangeAzimuthOcean:
    """Combines a base `OceanEnvironment` with optional `OceanFront`(s) and `InternalWaveField`
    to produce per-bearing `(ssp_depth, ssp_range, ssp_speed_by_range)` sections for N x 2-D Bellhop."""

    base_env: "OceanEnvironment"
    fronts: tuple[OceanFront, ...] = ()
    internal_waves: InternalWaveField | None = None
    azimuth_step_deg: float = 10.0
    range_step_m: float | None = None
    n_depths: int | None = None
    scenario_time: float = 0.0

    def __post_init__(self):
        step = float(self.azimuth_step_deg)
        if not (np.isfinite(step) and 0.0 < step <= 360.0):
            raise ValueError("RangeAzimuthOcean: `azimuth_step_deg` must be in (0, 360]")
        self.azimuth_step_deg = step
        if self.range_step_m is not None and not (np.isfinite(self.range_step_m) and float(self.range_step_m) > 0.0):
            raise ValueError("RangeAzimuthOcean: `range_step_m` must be finite and > 0")
        if self.n_depths is not None and int(self.n_depths) < 2:
            raise ValueError("RangeAzimuthOcean: `n_depths` must be >= 2")

    @classmethod
    def from_config(
        cls,
        base_env: "OceanEnvironment",
        *,
        ocean_3d=None,
        front=None,
        internal_waves=None,
        azimuth_step_deg: float = 10.0,
        range_step_m: float | None = None,
        n_depths: int | None = None,
        scenario_time: float = 0.0,
    ) -> "RangeAzimuthOcean | None":
        if isinstance(ocean_3d, cls):
            return ocean_3d
        cfg = {}
        if isinstance(ocean_3d, dict):
            _check_keys(ocean_3d, _OCEAN_3D_KEYS, "ocean_3d.")
            cfg = dict(ocean_3d)
        elif ocean_3d is not None and ocean_3d is not False:
            raise ValueError(f"ocean_3d: expected mapping or RangeAzimuthOcean, got {type(ocean_3d).__name__}")

        raw_front = front if front is not None else cfg.get("front", cfg.get("fronts"))
        raw_iw = internal_waves if internal_waves is not None else cfg.get("internal_waves")
        az_step = float(cfg.get("azimuth_step_deg", azimuth_step_deg))
        r_step = cfg.get("range_step_m", range_step_m)
        nz = cfg.get("n_depths", n_depths)
        t0 = float(cfg.get("scenario_time", scenario_time))

        fronts_list: list[OceanFront] = []
        if isinstance(raw_front, (list, tuple)):
            for item in raw_front:
                f_obj = OceanFront.from_config(item)
                if f_obj is not None:
                    fronts_list.append(f_obj)
        else:
            f_obj = OceanFront.from_config(raw_front)
            if f_obj is not None:
                fronts_list.append(f_obj)

        iw_obj = InternalWaveField.from_config(raw_iw)
        if not fronts_list and iw_obj is None:
            return None
        return cls(
            base_env=base_env,
            fronts=tuple(fronts_list),
            internal_waves=iw_obj,
            azimuth_step_deg=az_step,
            range_step_m=None if r_step is None else float(r_step),
            n_depths=None if nz is None else int(nz),
            scenario_time=t0,
        )

    @property
    def is_active(self) -> bool:
        return bool(self.fronts) or (self.internal_waves is not None and self.internal_waves.is_active)

    def quantize_bearing(self, bearing_rad: float) -> tuple[int, float]:
        """Quantize `bearing_rad` into uniform azimuth sectors of width `azimuth_step_deg`."""
        n_sec = max(1, int(round(360.0 / self.azimuth_step_deg)))
        step = 2.0 * np.pi / n_sec
        wrapped = float(bearing_rad) % (2.0 * np.pi)
        idx = int(np.floor(wrapped / step + 0.5)) % n_sec
        center = idx * step
        if center > np.pi:
            center -= 2.0 * np.pi
        return idx, center

    def _depth_grid_and_base_speed(self, max_depth: float) -> tuple[np.ndarray, np.ndarray]:
        base_z, base_c = self.base_env.profile()
        target_depth = max(float(self.base_env.depth), float(max_depth))
        if target_depth > base_z[-1] + 1e-9:
            base_z = np.r_[base_z, target_depth]
            base_c = np.r_[base_c, base_c[-1]]

        need_vertical_detail = (
            self.n_depths is not None
            or any(f.mixed_layer_m is not None or f.warm_ssp_depth is not None or f.delta_depth_m is not None for f in self.fronts)
            or (self.internal_waves is not None and self.internal_waves.is_active)
        )
        if not need_vertical_detail:
            return base_z, base_c

        n_target = int(self.n_depths or 41)
        if len(base_z) >= n_target:
            return base_z, base_c
        uniform_z = np.linspace(0.0, target_depth, n_target)
        # Union preserves every original knot of `base_z` so piecewise-linear profiles remain exact.
        merged_z = np.unique(np.round(np.concatenate([base_z, uniform_z]), 9))
        merged_z[0] = 0.0
        merged_z[-1] = target_depth
        merged_c = np.interp(merged_z, base_z, base_c)
        return merged_z, merged_c

    def _range_grid(self, max_range: float) -> np.ndarray:
        r_end = max(float(max_range), 10.0)
        if self.base_env.ssp_range is not None and not self.fronts and (self.internal_waves is None or not self.internal_waves.is_active):
            sr = np.asarray(self.base_env.ssp_range, dtype=float)
            return sr if sr[-1] >= r_end else np.r_[sr, r_end]
        if self.range_step_m is not None:
            dr = float(self.range_step_m)
        else:
            candidates = [max(r_end / 40.0, 25.0)]
            if self.fronts:
                candidates.append(max(0.5 * min(f.half_width_m for f in self.fronts), r_end / 64.0, 15.0))
            if self.internal_waves is not None and self.internal_waves.is_active:
                candidates.append(max(r_end / 48.0, 100.0))
            dr = min(candidates)
        n_steps = max(2, min(int(np.ceil(r_end / dr)) + 1, 81))
        r = np.linspace(0.0, r_end, n_steps)
        r[0] = 0.0
        return r

    def speed_at_xy(self, x, y, depths_m=None, *, t: float | None = None) -> np.ndarray:
        """Sound-speed profile `[..., n_depth]` at horizontal `(x, y)`."""
        t_use = self.scenario_time if t is None else float(t)
        if depths_m is None:
            z, c0 = self._depth_grid_and_base_speed(self.base_env.depth)
        else:
            z = np.asarray(depths_m, dtype=float)
            bz, bc = self.base_env.profile()
            c0 = np.interp(z, bz, bc)
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        out = np.broadcast_to(c0, xa.shape + (len(z),)).copy()
        for f in self.fronts:
            dc = f.delta_profile(z, c0)
            out = out + f.weight(xa, ya)[..., None] * dc
        if self.internal_waves is not None and self.internal_waves.is_active:
            out = out + self.internal_waves.delta_speed(xa, ya, z, c0, t=t_use)
        return np.maximum(out, MIN_SOUND_SPEED_M_S)

    def section_for_bearing(
        self,
        origin_xy: Sequence[float],
        bearing_rad: float,
        max_range: float | None = None,
        *,
        max_depth: float | None = None,
        t: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(ssp_depth [Z], ssp_range [R], ssp_speed_by_range [R, Z])` along `bearing_rad` from `origin_xy`."""
        t_use = self.scenario_time if t is None else float(t)
        deepest = max(float(self.base_env.depth), float(max_depth or 0.0))
        z, c0 = self._depth_grid_and_base_speed(deepest)
        r = self._range_grid(float(max_range if max_range is not None else 10000.0))

        # Base range-dependent water (if `base_env` itself already had `ssp_range`) or horizontally uniform `c0`.
        if self.base_env.ssp_range is not None:
            sr, sz, scm = self.base_env.section()
            if sz[-1] < deepest - 1e-9:
                sz = np.r_[sz, deepest]
                scm = np.column_stack([scm, scm[:, -1]])
            c_on_z = np.array([np.interp(z, sz, row) for row in scm])
            sec = np.column_stack([np.interp(r, sr, c_on_z[:, iz]) for iz in range(len(z))])
        else:
            sec = np.broadcast_to(c0[None, :], (len(r), len(z))).copy()

        if not self.fronts and (self.internal_waves is None or not self.internal_waves.is_active):
            return z, r, sec

        ox, oy = float(origin_xy[0]), float(origin_xy[1])
        x = ox + r * np.cos(float(bearing_rad))
        y = oy + r * np.sin(float(bearing_rad))
        x[0], y[0] = ox, oy

        # Local profile at `origin_xy` computed directly so row 0 is identical across every bearing.
        local_delta = np.zeros_like(z)
        for f in self.fronts:
            dc = f.delta_profile(z, c0)
            sec = sec + f.weight(x, y)[:, None] * dc[None, :]
            local_delta = local_delta + float(f.weight(ox, oy)) * dc
        if self.internal_waves is not None and self.internal_waves.is_active:
            sec = sec + self.internal_waves.delta_speed(x, y, z, c0, t=t_use)
            local_delta = local_delta + self.internal_waves.delta_speed(ox, oy, z, c0, t=t_use)

        sec = np.maximum(sec, MIN_SOUND_SPEED_M_S)
        sec[0] = np.maximum(sec[0] if self.base_env.ssp_range is not None else (c0 + local_delta), MIN_SOUND_SPEED_M_S)
        if self.base_env.ssp_range is not None:
            sec[0] = np.maximum(c_on_z[0] + local_delta, MIN_SOUND_SPEED_M_S)
        return z, r, sec
