"""Steerable-elevation 2-D planar forward-looking sonar (FLS), 3-D volumetric
`(range, azimuth, elevation)` backprojection, height-map disambiguation, and
slant-to-ground-range projection (`sonar-8n59`, `sonar-m1r`).

A single-row horizontal forward-looking sonar (`fls_120k..fls_750k`) resolves
range and horizontal cone bearing only: every echo within its vertical fan is
projected onto the 2-D `(range, bearing)` plane at its slant range `R`, leaving
target depth unknown, merging surface, mid-water, and seabed contacts at equal
`(R, bearing)`, and overstating horizontal ground range by `R - r_h ~ dz^2 / (2 R)`
(`D-169`, `sonar-m1r`).

This module provides three opt-in capabilities without altering any default
1-row FLS pipeline:

1. **Opt-in 1-row 2-D FLS slant-to-ground projection (`sonar-m1r`)**:
   `slant_to_ground_range` and `slant_range_bias` convert slant range `R` to
   horizontal ground range `r_h = sqrt(max(R^2 - (z_t - z_s)^2, 0))` when a
   target depth is known or assumed (e.g. surface craft at `z_t ~ 0.6 m` in
   `D-169`: `+0.471 m` bias at `R = 400 m, dz = 19.4 m`; `+2.020 m` at
   `R = 100 m, dz = 20.0 m`).
2. **Electronic vertical sub-aperture beamforming & variable VFOV**:
   `steer_vertical_subaperture` (alias `form_vertical_record`) detects the
   `rows x cols` rectangular planar grid from element body-frame `(y, z)` lever
   arms and coherently collapses each vertical column of `M` elements into one
   virtual horizontal stave (`1 x cols` `PingRecord`) steered electronically to
   `elevation_deg` (positive down) with selectable sub-aperture row count
   `active_rows` and shading (`"rect"`, `"hann"`, `"hamming"`, `"gaussian"`,
   `"dolph_chebyshev"`). Because the output is a standard `1 x cols`
   `PingRecord`, it feeds directly into `LiveChain` (`python` or `cpp`) and 2-D
   `recon.fls.fan_image`.
3. **Full 3-D `(el, az, range)` backprojection & height-map disambiguation**:
   `image_fls3d`, `disambiguate_fls3d`, and `extract_obstacles_3d` evaluate the
   shared `core.BackprojectSession` kernel across `Host`, `Cuda`, and `Metal`
   onto a 3-D spherical fan, refine elevation to sub-beam precision via 3-point
   log-parabolic interpolation, recover world depth `z = z_sonar + R sin(phi_down)`
   and true horizontal ground range `r_h = R cos(phi_down)` without assuming
   target depth, and classify 3-D obstacles into `"surface"`, `"midwater"`, and
   `"seabed"`.

Frames and sign conventions:
- World frame: North-East-Down (`NED`, `z` positive down from the sea surface).
- Body frame: Forward-Starboard-Down (`x` ahead, `y` starboard, `z` down).
- Elevation angle `phi_down` (`elevation_deg` / `elevation_rad`): **positive
  down** from the horizontal `(N, E)` plane toward `+z` (`elevation_deg < 0`
  steers upward toward the sea surface; `elevation_deg > 0` steers downward
  toward the seabed), so `z = z_sonar + R sin(phi_down)` and
  `r_h = R cos(phi_down)`.
- Horizontal bearing (`bearing_deg` / `bearing_rad`): azimuth in the horizontal
  plane from the array's forward heading, positive to starboard.

Sources and epistemic status (`docs/ASSUMPTIONS_AND_REFERENCES.md` Sec. 1.2):
- Mills, B. Y. & Little, A. G. (1953), "A high-resolution aerial system of a
  new type," *Aust. J. Phys.* 6(3), 272-278 (`via secondary`): separable 2-D
  planar / Mills-cross aperture factorisation into orthogonal vertical and
  horizontal beamforming stages.
- Urick, R. J. (1983), *Principles of Underwater Sound*, 3rd ed., McGraw-Hill,
  Ch. 3 (`via secondary`; `0.886` half-power constant `confirmed` in
  `libs/core/include/sonar/core/directivity.hpp`): planar array factor,
  half-power beamwidth `0.886 lambda / L`, shading tapers, Dolph-Chebyshev
  equiripple synthesis (Dolph 1946 `via secondary`), and grating-lobe limit
  `d < lambda / (1 + |sin theta_0|)`.
- Lurton, X. (2010), *An Introduction to Underwater Acoustics: Principles and
  Applications*, 2nd ed., Springer, Ch. 8 (`via secondary`): 3-D multibeam /
  forward-looking sonar `(range, azimuth, elevation)` geometry, sounding depth
  `z_s + R sin(phi_down)`, and horizontal ground range `R cos(phi_down)`.
- Internal `DECISIONS.md` `D-169` & issues `sonar-m1r`, `sonar-8n59` (`ours`):
  1-row FLS slant-range bias `R - sqrt(R^2 - dz^2) ~ dz^2 / (2 R)`, broadband
  FFT fractional-delay + carrier-phase vertical stave collapse, 3-point
  log-parabolic sub-beam elevation disambiguation, and 3-D CFAR obstacle
  classification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from scipy import ndimage
from scipy.fft import fft, fftfreq, ifft, irfft, next_fast_len, rfft, rfftfreq

from . import _gpusonar as core
from . import detect
from .recon import fls as _fls
from .sonar import SonarModel

VERTICAL_WINDOWS = ("rect", "hann", "hamming", "gaussian", "dolph_chebyshev", "chebyshev")
OBSTACLE_KINDS = ("surface", "midwater", "seabed")


# --- 1. Opt-in 1-row 2-D FLS slant-to-ground projection (sonar-m1r, D-169) -----------------------


def _as_float_or_array(val: np.ndarray, scalar_in: bool) -> float | np.ndarray:
    return float(val) if scalar_in else val


def slant_to_ground_range(slant_range_m, sonar_depth_m, target_depth_m) -> float | np.ndarray:
    """Convert one-way slant range `R` (m) to horizontal ground range `r_h` (m).

    Exact Euclidean projection in an isovelocity water column (Lurton 2010 Ch. 8,
    `via secondary`; `D-169` / `sonar-m1r`, `ours`):
        `r_h = sqrt(max(R^2 - (z_t - z_s)^2, 0))`
    where `z_s` (`sonar_depth_m`) and `z_t` (`target_depth_m`) are measured along
    the same vertical axis (NED `z` positive down). When `|z_t - z_s| >= R` (a
    contact directly above or below the sonar within measurement scatter), `r_h`
    clamps cleanly to `0.0`.
    """
    scalar = np.ndim(slant_range_m) == 0 and np.ndim(sonar_depth_m) == 0 and np.ndim(target_depth_m) == 0
    r = np.asarray(slant_range_m, dtype=np.float64)
    if np.any(np.isfinite(r) & (r < 0.0)):
        raise ValueError("slant_to_ground_range: slant_range_m must be >= 0")
    dz = np.asarray(target_depth_m, dtype=np.float64) - np.asarray(sonar_depth_m, dtype=np.float64)
    rh = np.sqrt(np.maximum(r * r - dz * dz, 0.0))
    return _as_float_or_array(rh, scalar)


def slant_range_bias(slant_range_m, delta_z_m) -> float | np.ndarray:
    """Positive range overstatement `R - r_h` (m) when slant range is read as ground range.

    Evaluated without catastrophic cancellation for `|delta_z_m| << slant_range_m`
    (`D-169`, `sonar-m1r`, `ours`):
        `R - sqrt(max(R^2 - dz^2, 0)) = dz^2 / (R + sqrt(max(R^2 - dz^2, 0))) ~ dz^2 / (2 R)`.
    At `R = 400 m, dz = 19.4 m` (`D-169`), bias is `+0.4707 m`; at `R = 100 m,
    dz = 20.0 m`, bias is `+2.0204 m`.
    """
    scalar = np.ndim(slant_range_m) == 0 and np.ndim(delta_z_m) == 0
    r = np.asarray(slant_range_m, dtype=np.float64)
    if np.any(np.isfinite(r) & (r < 0.0)):
        raise ValueError("slant_range_bias: slant_range_m must be >= 0")
    dz = np.asarray(delta_z_m, dtype=np.float64)
    rh = np.sqrt(np.maximum(r * r - dz * dz, 0.0))
    denom = r + rh
    bias = np.where(np.abs(dz) >= r, r, np.where(denom > 0.0, (dz * dz) / np.maximum(denom, 1.0e-300), 0.0))
    return _as_float_or_array(bias, scalar)


def project_detections_to_ground_range(detections: Sequence, sonar_depth_m: float, target_depth_m: float) -> list:
    """Opt-in helper projecting 1-row FLS detections from slant range to ground range (`sonar-m1r`).

    Accepts either `LiveChain` report detection dicts (`{"range_m": ..., "bearing_deg": ...}`)
    or `gpusonar.detect.Detection` instances (`d.range`). Returns new dicts or
    `Detection` copies without mutating the inputs:
    - For report dicts: adds `"slant_range_m"`, `"ground_range_m"`, and
      `"slant_range_bias_m"`, and updates `"range_m"` to `"ground_range_m"`.
    - For `Detection` dataclasses: returns a `Detection` with `range` set to the
      projected ground range and `depth` set to `target_depth_m`.
    """
    zs, zt = float(sonar_depth_m), float(target_depth_m)
    out = []
    for d in detections:
        if isinstance(d, dict):
            r_slant = float(d["range_m"])
            r_ground = float(slant_to_ground_range(r_slant, zs, zt))
            item = dict(d)
            item["slant_range_m"] = r_slant
            item["ground_range_m"] = r_ground
            item["slant_range_bias_m"] = float(slant_range_bias(r_slant, zt - zs))
            item["range_m"] = r_ground
            out.append(item)
        elif isinstance(d, detect.Detection):
            r_slant = float(d.range)
            r_ground = float(slant_to_ground_range(r_slant, zs, zt))
            first_r = float(slant_to_ground_range(d.first_range, zs, zt)) if np.isfinite(d.first_range) else d.first_range
            cent_r = float(slant_to_ground_range(d.centroid_range, zs, zt)) if np.isfinite(d.centroid_range) else d.centroid_range
            out.append(replace(d, range=r_ground, first_range=first_r, centroid_range=cent_r, depth=zt))
        else:
            raise TypeError(f"project_detections_to_ground_range: expected dict or Detection, got {type(d)!r}")
    return out


# --- 2. Planar 2-D array discovery & electronic vertical beamforming ------------------------------


def _unit(v) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not (n > 0.0):
        raise ValueError("zero-length direction vector")
    return arr / n


def _element_axes_body(boresight: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Body-frame `(boresight, az_axis, el_axis)` matching `sonar::element_axes`
    (`libs/core/include/sonar/core/directivity.hpp`, `confirmed`).

    For a forward-looking element (`boresight = [1, 0, 0]`), `az_axis = [0, 1, 0]`
    (starboard, `+y`) and `el_axis = [0, 0, 1]` (body down, `+z`), so positive
    projection on `el_axis` corresponds to positive downward elevation.
    """
    b = _unit(boresight)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    along = float(np.dot(ref, b))
    if abs(along) > 0.999:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        along = float(np.dot(ref, b))
        az = _unit(ref - along * b)
        el = _unit(np.cross(b, az))
        return b, az, el
    el = _unit(ref - along * b)
    az = _unit(np.cross(el, b))
    return b, az, el


def _cluster_1d(values: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Cluster 1-D coordinates within `tol` and return `(sorted_centres, bin_index_per_item)`."""
    order = np.argsort(values, kind="stable")
    sorted_vals = values[order]
    groups: list[list[int]] = [[int(order[0])]]
    anchor = float(sorted_vals[0])
    for idx, val in zip(order[1:], sorted_vals[1:]):
        if abs(float(val) - anchor) <= tol:
            groups[-1].append(int(idx))
        else:
            groups.append([int(idx)])
            anchor = float(val)
    centres = np.array([float(values[g].mean()) for g in groups], dtype=np.float64)
    labels = np.empty(len(values), dtype=np.int64)
    for k, g in enumerate(groups):
        labels[g] = k
    return centres, labels


@dataclass(frozen=True)
class PlanarGridLayout:
    """Detected `n_rows x n_cols` 2-D forward-looking array layout in the body frame."""

    n_rows: int                  # vertical rows, ordered top-to-bottom (increasing body z / el_axis)
    n_cols: int                  # horizontal staves, ordered port-to-starboard (increasing body y / az_axis)
    grid_indices: np.ndarray     # [n_rows, n_cols] int64 channel indices into the PingRecord / SonarModel
    row_z_m: np.ndarray          # [n_rows] vertical offsets along el_axis (m, positive down)
    col_y_m: np.ndarray          # [n_cols] horizontal offsets along az_axis (m, positive starboard)
    pitch_y_m: float             # median horizontal stave pitch (m)
    pitch_z_m: float             # median vertical row pitch (m; 0.0 when n_rows == 1)
    boresight: np.ndarray        # [3] body-frame unit boresight
    az_axis: np.ndarray          # [3] body-frame unit horizontal stave axis
    el_axis: np.ndarray          # [3] body-frame unit downward elevation axis


def _extract_levers_and_boresight(record_or_model) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Return `(levers [N, 3], boresight [3], bw_az, bw_el, c_0, f_c)` from a `PingRecord` or `SonarModel`."""
    if isinstance(record_or_model, SonarModel):
        m = record_or_model
        return (
            np.asarray(m.positions, dtype=np.float64),
            np.asarray(m.boresight, dtype=np.float64),
            float(m.beamwidth_az),
            float(m.beamwidth_el),
            float(m.nominal_sound_speed),
            float(m.center_frequency),
        )
    rx = record_or_model.geometry.rx
    if len(rx) == 0:
        raise ValueError("detect_planar_grid: record has no receive elements")
    levers = np.array([e.lever_arm for e in rx], dtype=np.float64).reshape(-1, 3)
    offsets = record_or_model.calibration.position_offset
    if len(offsets) == len(levers):
        levers = levers + np.asarray(offsets, dtype=np.float64).reshape(-1, 3)
    e0 = rx[0]
    w = record_or_model.transmit.waveform
    fc = 0.5 * (float(w.f_start) + float(w.f_stop)) if (w.f_start or w.f_stop) else float(record_or_model.samples.center_frequency)
    return (
        levers,
        np.asarray(e0.boresight, dtype=np.float64),
        float(e0.beamwidth_az),
        float(e0.beamwidth_el),
        float(record_or_model.environment.sound_speed),
        fc,
    )


def detect_planar_grid(record_or_model, *, tol_m: float = 1.0e-4) -> PlanarGridLayout:
    """Detect a rectangular `rows x cols` planar array from body-frame `(y, z)` lever arms.

    Rows are ordered top-to-bottom along `el_axis` (increasing body `z` in NED)
    and columns are ordered port-to-starboard along `az_axis` (increasing body `y`).
    Raises `ValueError` if the elements do not form a complete `n_rows x n_cols`
    cartesian grid within `tol_m`.
    """
    if tol_m <= 0.0:
        raise ValueError("detect_planar_grid: tol_m must be > 0")
    levers, b_raw, _, _, _, _ = _extract_levers_and_boresight(record_or_model)
    b0, az_axis, el_axis = _element_axes_body(b_raw)
    centre = levers.mean(axis=0)
    rel = levers - centre
    y_coords = rel @ az_axis
    z_coords = rel @ el_axis
    row_z, row_id = _cluster_1d(z_coords, float(tol_m))
    col_y, col_id = _cluster_1d(y_coords, float(tol_m))
    n_rows, n_cols = len(row_z), len(col_y)
    if n_rows * n_cols != len(levers):
        raise ValueError(
            f"detect_planar_grid: {len(levers)} elements do not form a rectangular grid "
            f"(found {n_rows} vertical rows x {n_cols} horizontal columns = {n_rows * n_cols})"
        )
    grid = np.full((n_rows, n_cols), -1, dtype=np.int64)
    for ch, (r_i, c_i) in enumerate(zip(row_id, col_id)):
        if grid[r_i, c_i] != -1:
            raise ValueError(
                f"detect_planar_grid: duplicate channels {grid[r_i, c_i]} and {ch} at row {r_i}, col {c_i}"
            )
        grid[r_i, c_i] = ch
    pitch_y = float(np.median(np.diff(col_y))) if n_cols > 1 else 0.0
    pitch_z = float(np.median(np.diff(row_z))) if n_rows > 1 else 0.0
    return PlanarGridLayout(
        n_rows=n_rows,
        n_cols=n_cols,
        grid_indices=grid,
        row_z_m=row_z,
        col_y_m=col_y,
        pitch_y_m=pitch_y,
        pitch_z_m=pitch_z,
        boresight=b0,
        az_axis=az_axis,
        el_axis=el_axis,
    )


def select_active_rows(n_rows: int, active_rows: int | Sequence[int] | None = None) -> np.ndarray:
    """Return sorted 0-based vertical row indices for a sub-aperture of `n_rows` rows.

    - `None`: all `n_rows` rows (`0 .. n_rows - 1`), giving the narrowest VFOV.
    - `int` (`1 <= k <= n_rows`): the centred contiguous sub-aperture of `k` rows,
      widening the vertical beamwidth proportionally to `n_rows / k` (Urick 1983 Ch. 3).
    - `Sequence[int]`: explicit unique row indices in `[0, n_rows)`.
    """
    if n_rows < 1:
        raise ValueError("select_active_rows: n_rows must be >= 1")
    if active_rows is None:
        return np.arange(n_rows, dtype=np.int64)
    if isinstance(active_rows, (int, np.integer)) and not isinstance(active_rows, bool):
        k = int(active_rows)
        if k < 1 or k > n_rows:
            raise ValueError(f"active_rows must be in [1, {n_rows}], got {k}")
        start = (n_rows - k) // 2
        return np.arange(start, start + k, dtype=np.int64)
    idx = np.asarray(list(active_rows), dtype=np.int64)
    if idx.ndim != 1 or len(idx) < 1:
        raise ValueError("active_rows sequence must be non-empty and 1-D")
    if np.any(idx < 0) or np.any(idx >= n_rows) or len(np.unique(idx)) != len(idx):
        raise ValueError(f"active_rows indices must be unique integers in [0, {n_rows})")
    return np.sort(idx)


def _chebyshev_poly(degree: int, x: np.ndarray) -> np.ndarray:
    """Chebyshev polynomial of the first kind `T_degree(x)` on real `x`."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    inside = np.abs(x) <= 1.0
    out[inside] = np.cos(degree * np.arccos(np.clip(x[inside], -1.0, 1.0)))
    pos = x > 1.0
    if np.any(pos):
        out[pos] = np.cosh(degree * np.arccosh(x[pos]))
    neg = x < -1.0
    if np.any(neg):
        sign = -1.0 if (degree % 2 == 1) else 1.0
        out[neg] = sign * np.cosh(degree * np.arccosh(-x[neg]))
    return out


def _dolph_chebyshev_weights(m: int, sidelobe_db: float) -> np.ndarray:
    """Clean-room Dolph-Chebyshev equiripple shading weights for `m` elements.

    Source: Dolph (1946) `via secondary` Urick (1983) Ch. 3 (`ours` discrete
    Fourier synthesis of `T_{m-1}(x_0 cos(pi k / m))`). Sidelobes sit uniformly
    at `-sidelobe_db` dB below the mainlobe peak.
    """
    if sidelobe_db <= 0.0:
        raise ValueError(f"Dolph-Chebyshev sidelobe_db must be > 0, got {sidelobe_db}")
    if m == 1:
        return np.ones(1, dtype=np.float64)
    r_lin = 10.0 ** (float(sidelobe_db) / 20.0)
    x0 = float(np.cosh(np.arccosh(r_lin) / (m - 1)))
    k = np.arange(m, dtype=np.float64)
    af = _chebyshev_poly(m - 1, x0 * np.cos(np.pi * k / m))
    n = np.arange(m, dtype=np.float64) - 0.5 * (m - 1)
    phase = -2.0 * np.pi * np.outer(n, k) / m
    w = (af[None, :] * np.cos(phase)).sum(axis=1) / m
    w = 0.5 * (w + w[::-1])
    return np.maximum(w, 0.0)


def vertical_shading_weights(
    n_active: int,
    window: str = "rect",
    *,
    window_param: float | None = None,
) -> np.ndarray:
    """Unit-sum (`sum(w) == 1`) shading weights across `n_active` vertical rows.

    Supported `window` names:
    - `"rect"`: uniform weights (narrowest mainlobe, `-13.3 dB` first sidelobe).
    - `"hann"`: endpoint-open `cos^2(pi x)` on `x in (-0.5, 0.5)` (`recon/fls.py`
      convention so small sub-apertures such as `n_active=2` keep all rows live).
    - `"hamming"`: `0.54 + 0.46 cos(2 pi x)` (`~ -42 dB` sidelobes).
    - `"gaussian"`: `exp(-0.5 * (x / sigma)^2)` with `sigma = window_param`
      (default `0.25`; smaller `sigma` smoothly widens VFOV).
    - `"dolph_chebyshev"` (or `"chebyshev"`): equiripple sidelobes at
      `-sidelobe_db` (`window_param`, default `25.0` dB; Urick 1983 Ch. 3).
    """
    if n_active < 1:
        raise ValueError("vertical_shading_weights: n_active must be >= 1")
    kind = str(window).lower()
    if kind not in VERTICAL_WINDOWS:
        raise ValueError(f"unknown vertical window {window!r}; expected one of {VERTICAL_WINDOWS}")
    if n_active == 1 or kind == "rect":
        w = np.ones(n_active, dtype=np.float64)
    else:
        x = (np.arange(n_active, dtype=np.float64) - 0.5 * (n_active - 1)) / n_active
        if kind == "hann":
            w = np.cos(np.pi * x) ** 2
        elif kind == "hamming":
            w = 0.54 + 0.46 * np.cos(2.0 * np.pi * x)
        elif kind == "gaussian":
            sigma = 0.25 if window_param is None else float(window_param)
            if not (np.isfinite(sigma) and sigma > 0.0):
                raise ValueError(f"gaussian window_param (sigma) must be > 0, got {window_param!r}")
            w = np.exp(-0.5 * (x / sigma) ** 2)
        else:
            sl_db = 25.0 if window_param is None else float(window_param)
            w = _dolph_chebyshev_weights(n_active, sl_db)
    total = float(w.sum())
    if not (total > 0.0):
        raise ValueError("vertical_shading_weights: weights summed to zero")
    return w / total


def vertical_beam_pattern_db(
    record_or_model,
    elevation_grid_deg,
    *,
    elevation_deg: float = 0.0,
    active_rows: int | Sequence[int] | None = None,
    window: str = "rect",
    window_param: float | None = None,
    include_element: bool = True,
    two_way: bool = False,
    layout: PlanarGridLayout | None = None,
) -> np.ndarray:
    """Vertical power beam pattern (dB re peak) across `elevation_grid_deg` (positive down).

    Evaluates the coherent vertical array factor of the selected rows at the
    centre frequency (Urick 1983 Ch. 3, `via secondary`) multiplied optionally
    by the individual element elevation pattern (`directivity.hpp`, `confirmed`)
    and, when `two_way=True`, the projector elevation pattern.
    """
    grid = layout if layout is not None else detect_planar_grid(record_or_model)
    _, _, _, bw_el, c0, fc = _extract_levers_and_boresight(record_or_model)
    rows = select_active_rows(grid.n_rows, active_rows)
    w = vertical_shading_weights(len(rows), window, window_param=window_param)
    z_rows = grid.row_z_m[rows]
    z_ref = float(np.dot(w, z_rows))
    dz = z_rows - z_ref

    el_rad = np.radians(np.asarray(elevation_grid_deg, dtype=np.float64))
    el0_rad = float(np.radians(elevation_deg))
    k0 = 2.0 * np.pi * fc / c0
    phase = k0 * dz[:, None] * (np.sin(el_rad)[None, :] - np.sin(el0_rad))
    resp = np.abs((w[:, None] * np.exp(1j * phase)).sum(axis=0))

    if include_element and np.isfinite(bw_el) and bw_el > 0.0:
        front = np.cos(el_rad) > 0.0
        elem = np.where(front, np.abs(np.sinc(0.886 * np.sin(el_rad) / bw_el)), 0.0)
        resp = resp * elem
        if two_way:
            tx_bw_el = bw_el
            if isinstance(record_or_model, SonarModel):
                tx_Rec = record_or_model.make_record(core.Pose())
                tx_bw_el = float(tx_Rec.geometry.tx.beamwidth_el)
            else:
                tx_bw_el = float(record_or_model.geometry.tx.beamwidth_el)
            if np.isfinite(tx_bw_el) and tx_bw_el > 0.0:
                tx_pat = np.where(front, np.abs(np.sinc(0.886 * np.sin(el_rad) / tx_bw_el)), 0.0)
                resp = resp * tx_pat

    peak = float(resp.max())
    if not (peak > 0.0):
        return np.full_like(el_rad, -300.0)
    return 20.0 * np.log10(np.maximum(resp / peak, 1.0e-15))


def effective_vfov_deg(
    record_or_model,
    *,
    elevation_deg: float = 0.0,
    active_rows: int | Sequence[int] | None = None,
    window: str = "rect",
    window_param: float | None = None,
    include_element: bool = True,
    two_way: bool = False,
    layout: PlanarGridLayout | None = None,
) -> float:
    """Half-power (`-3 dB`) vertical beamwidth (FWHM, degrees) of the steered sub-aperture."""
    scan = np.linspace(-89.0, 89.0, 7121)
    pat_db = vertical_beam_pattern_db(
        record_or_model,
        scan,
        elevation_deg=elevation_deg,
        active_rows=active_rows,
        window=window,
        window_param=window_param,
        include_element=include_element,
        two_way=two_way,
        layout=layout,
    )
    i_peak = int(np.argmax(pat_db))
    lo = i_peak
    while lo > 0 and pat_db[lo] >= -3.0:
        lo -= 1
    if lo < i_peak and pat_db[lo] < -3.0:
        t = (-3.0 - pat_db[lo]) / max(pat_db[lo + 1] - pat_db[lo], 1.0e-12)
        left_deg = float(scan[lo] + t * (scan[lo + 1] - scan[lo]))
    else:
        left_deg = float(scan[lo])

    hi = i_peak
    while hi < len(scan) - 1 and pat_db[hi] >= -3.0:
        hi += 1
    if hi > i_peak and pat_db[hi] < -3.0:
        t = (-3.0 - pat_db[hi - 1]) / min(pat_db[hi] - pat_db[hi - 1], -1.0e-12)
        right_deg = float(scan[hi - 1] + t * (scan[hi] - scan[hi - 1]))
    else:
        right_deg = float(scan[hi])
    return max(right_deg - left_deg, 0.0)


def steer_vertical_subaperture(
    record: "core.PingRecord",
    elevation_deg: float = 0.0,
    *,
    active_rows: int | Sequence[int] | None = None,
    window: str = "rect",
    window_param: float | None = None,
    layout: PlanarGridLayout | None = None,
) -> "core.PingRecord":
    """Collapse a `rows x cols` 2-D FLS `PingRecord` into a `1 x cols` virtual horizontal stave.

    Steers electronically to `elevation_deg` (**positive down**, NED `+z` down:
    negative values steer upward toward the sea surface, positive values steer
    downward toward the seabed; Mills & Little 1953 `via secondary`).

    Exact broadband delay-and-phase steering is applied in the fast-time Fourier
    domain across both real passband (`SampleKind.RealPassband`) and complex
    baseband (`SampleKind.ComplexBaseband`) records: for each active element at
    lever arm `L_r` relative to its column's weighted phase centre `L_virt`,
    `dtau_r = -(u(phi_down) . (L_r - L_virt)) / c_0` advances the sample stream
    as `s_r(t + dtau_r) * exp(+i 2 pi f_c dtau_r)` (`libs/recon/include/sonar/recon/backproject_kernel.hpp`).

    The returned `1 x cols` `PingRecord` validates under `core.validate` and
    plugs directly into `LiveChain` (`python` or `cpp`) or `recon.fls.fan_image`.
    """
    if abs(float(elevation_deg)) >= 89.5:
        raise ValueError(f"steer_vertical_subaperture: |elevation_deg| must be < 89.5 deg, got {elevation_deg}")
    grid = layout if layout is not None else detect_planar_grid(record)
    rows = select_active_rows(grid.n_rows, active_rows)
    w = vertical_shading_weights(len(rows), window, window_param=window_param)

    c0 = float(record.environment.sound_speed)
    if not (np.isfinite(c0) and c0 > 0.0):
        raise ValueError("steer_vertical_subaperture: record.environment.sound_speed must be finite and > 0")

    phi = float(np.radians(elevation_deg))
    steer_dir = float(np.cos(phi)) * grid.boresight + float(np.sin(phi)) * grid.el_axis
    steer_dir = _unit(steer_dir)

    rx_all = record.geometry.rx
    levers = np.array([e.lever_arm for e in rx_all], dtype=np.float64).reshape(-1, 3)
    cal = record.calibration
    if len(cal.position_offset) == len(levers):
        levers = levers + np.asarray(cal.position_offset, dtype=np.float64).reshape(-1, 3)
    has_cal_gain = len(cal.gain) == len(levers)
    has_cal_phase = len(cal.phase) == len(levers)
    has_cal_delay = len(cal.delay) == len(levers)

    active_idx = grid.grid_indices[rows, :]                       # [M_act, n_cols]
    active_levers = levers[active_idx]                            # [M_act, n_cols, 3]
    virt_levers = np.tensordot(w, active_levers, axes=([0], [0]))  # [n_cols, 3]
    d_levers = active_levers - virt_levers[None, :, :]            # [M_act, n_cols, 3]
    dtau = -np.tensordot(d_levers, steer_dir, axes=([2], [0])) / c0  # [M_act, n_cols]
    if has_cal_delay:
        dtau = dtau + np.asarray(cal.delay, dtype=np.float64)[active_idx]

    ch_weights = np.broadcast_to(w[:, None], active_idx.shape).astype(np.complex128).copy()
    if has_cal_gain:
        gains = np.asarray(cal.gain, dtype=np.float64)[active_idx]
        ch_weights /= np.where(gains != 0.0, gains, 1.0)
    if has_cal_phase:
        phases = np.asarray(cal.phase, dtype=np.float64)[active_idx]
        ch_weights *= np.exp(-1j * phases)

    s_in = record.samples
    x = np.asarray(s_in.array)[active_idx]  # [M_act, n_cols, n_samples]
    n_samples = int(s_in.n_samples)
    fs = float(s_in.sample_rate)
    pad = max(int(np.ceil(np.max(np.abs(dtau)) * fs)) + 8, 16)
    n_fft = next_fast_len(n_samples + pad)

    if s_in.is_complex():
        fc = float(s_in.center_frequency) if s_in.kind == core.SampleKind.ComplexBaseband else 0.0
        freqs = fftfreq(n_fft, d=1.0 / fs)                        # [n_fft]
        spec = fft(x.astype(np.complex64, copy=False), n=n_fft, axis=-1)
        steer_phasor = ch_weights[:, :, None] * np.exp(1j * 2.0 * np.pi * (fc + freqs[None, None, :]) * dtau[:, :, None])
        summed = (spec * steer_phasor).sum(axis=0)                # [n_cols, n_fft]
        y_out = ifft(summed, n=n_fft, axis=-1)[:, :n_samples].astype(np.complex64)
    else:
        freqs = rfftfreq(n_fft, d=1.0 / fs)                       # [n_rfft]
        spec = rfft(x.astype(np.float32, copy=False), n=n_fft, axis=-1)
        steer_phasor = ch_weights[:, :, None] * np.exp(1j * 2.0 * np.pi * freqs[None, None, :] * dtau[:, :, None])
        summed = (spec * steer_phasor).sum(axis=0)
        y_out = irfft(summed, n=n_fft, axis=-1)[:, :n_samples].astype(np.float32)

    vfov_deg = effective_vfov_deg(
        record,
        elevation_deg=elevation_deg,
        active_rows=rows,
        window=window,
        window_param=window_param,
        include_element=True,
        two_way=False,
        layout=grid,
    )
    vfov_rad = float(np.radians(vfov_deg)) if vfov_deg > 0.0 else float(rx_all[0].beamwidth_el)

    out = record.copy()
    s_out = out.samples
    kind = s_in.kind
    s_out.array = np.ascontiguousarray(y_out)
    s_out.kind = kind
    out.samples = s_out

    geo = out.geometry
    virt_elements = []
    bw_az = float(rx_all[0].beamwidth_az)
    b_tuple = tuple(float(v) for v in steer_dir)
    for col in range(grid.n_cols):
        el = core.Element()
        el.lever_arm = tuple(float(v) for v in virt_levers[col])
        el.boresight = b_tuple
        el.beamwidth_az = bw_az
        el.beamwidth_el = vfov_rad
        virt_elements.append(el)
    geo.rx = virt_elements
    out.geometry = geo

    out.set_default_channel_tables()
    meta = out.metadata
    meta.channel_element = list(range(grid.n_cols))
    meta.channel_board = [0] * grid.n_cols
    board = core.Board()
    board.synchronised = 1
    meta.boards = [board]
    extra = json.loads(meta.extra_json or "{}")
    extra["fls3d_vertical_steer"] = {
        "elevation_deg": float(elevation_deg),
        "active_rows": [int(r) for r in rows],
        "n_rows_total": int(grid.n_rows),
        "n_cols": int(grid.n_cols),
        "window": str(window).lower(),
        "window_param": None if window_param is None else float(window_param),
        "effective_vfov_deg": float(vfov_deg),
    }
    meta.extra_json = json.dumps(extra)
    out.metadata = meta
    return out


form_vertical_record = steer_vertical_subaperture


# --- 3. Full 3-D volumetric backprojection & obstacle height disambiguation -----------------------


def _parse_backend(backend) -> "core.Backend":
    if backend is None:
        return core.Backend.Host
    if isinstance(backend, core.Backend):
        return backend
    if isinstance(backend, str):
        s = backend.lower()
        if s == "host":
            return core.Backend.Host
        if s == "cuda":
            return core.Backend.Cuda
        if s == "metal":
            return core.Backend.Metal
        if s == "auto":
            if core.cuda_available():
                return core.Backend.Cuda
            if getattr(core, "metal_available", lambda: False)():
                return core.Backend.Metal
            return core.Backend.Host
    raise ValueError(f"backend must be core.Backend or 'host', 'cuda', 'metal', 'auto', got {backend!r}")


def _planar_aperture_weights(
    record: "core.PingRecord",
    window_az: str = "hann",
    window_el: str = "dolph_chebyshev",
    window_el_param: float | None = 22.0,
) -> list[float]:
    """Separable 2-D planar aperture weights `w_el[row] * w_az[col]` in channel order
    (Mills & Little 1953 `via secondary`; Urick 1983 Ch. 3 `via secondary`)."""
    try:
        grid = detect_planar_grid(record)
    except ValueError:
        return _fls.aperture_weights(record, window_az if window_az in ("rect", "hann", "hamming") else "hann").tolist()
    w_el = vertical_shading_weights(grid.n_rows, window_el, window_param=window_el_param) * grid.n_rows
    w_az = vertical_shading_weights(grid.n_cols, window_az) * grid.n_cols
    w_full = np.ones(record.samples.n_channels, dtype=np.float32)
    w_full[grid.grid_indices] = (w_el[:, None] * w_az[None, :]).astype(np.float32)
    return w_full.tolist()


def _sonar_origin_and_heading(record: "core.PingRecord") -> tuple[np.ndarray, float]:
    """World `(origin [3], horizontal_heading_rad)` of a forward-looking receive array."""
    pos = np.asarray(record.rx_positions(), dtype=np.float64)
    origin = pos.mean(axis=0)
    rot = np.asarray(core.rotation_ned(*record.geometry.rx_pose.rpy), dtype=np.float64)
    b_world = rot @ np.asarray(record.geometry.rx[0].boresight, dtype=np.float64)
    horiz = np.hypot(b_world[0], b_world[1])
    if horiz > 1.0e-9:
        heading = float(np.arctan2(b_world[1], b_world[0]))
    else:
        heading = float(record.geometry.rx_pose.rpy[2])
    return origin, heading


def spherical_fan_points(
    origin,
    heading_rad: float,
    ranges_m,
    bearings_rad,
    elevations_rad,
) -> np.ndarray:
    """Build world-frame NED points `[n_el, n_az, n_r, 3]` on a 3-D `(el, az, range)` fan.

    `elevations_rad` (`phi_down`) is measured positive down from the horizontal
    `(N, E)` plane toward `+z` (NED down), and `bearings_rad` (`az`) is measured
    in the horizontal plane from `heading_rad`, positive to starboard (Lurton
    2010 Ch. 8, `via secondary`):
        `p = origin + R * [cos(phi_down) cos(heading + az),
                           cos(phi_down) sin(heading + az),
                           sin(phi_down)]`.
    Consequently, `depth_m = origin[2] + R * sin(phi_down)` and
    `ground_range_m = R * cos(phi_down)` hold identically in world NED regardless
    of platform roll and pitch (which `core.backproject` accounts for on the
    body-mounted transducer elements).
    """
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    r = np.asarray(ranges_m, dtype=np.float64)
    az = np.asarray(bearings_rad, dtype=np.float64) + float(heading_rad)
    el = np.asarray(elevations_rad, dtype=np.float64)

    cos_el = np.cos(el)[:, None, None]
    sin_el = np.sin(el)[:, None, None]
    cos_az = np.cos(az)[None, :, None]
    sin_az = np.sin(az)[None, :, None]
    rr = r[None, None, :]

    north = o[0] + rr * cos_el * cos_az
    east = o[1] + rr * cos_el * sin_az
    down = o[2] + np.broadcast_to(rr * sin_el, north.shape)
    return np.stack([north, east, down], axis=-1)


@dataclass
class Fls3dVolume:
    """Coherent 3-D `(n_el, n_az, n_r)` backprojected forward-looking sonar volume."""

    volume: np.ndarray          # [n_el, n_az, n_r] complex64 coherent sum
    power: np.ndarray           # [n_el, n_az, n_r] float64 voxel power |volume|^2
    elevations_rad: np.ndarray  # [n_el] downward elevation angles phi_down (rad, positive down)
    bearings_rad: np.ndarray    # [n_az] horizontal bearings from heading_rad (rad, positive starboard)
    ranges_m: np.ndarray        # [n_r] one-way slant ranges from origin (m)
    points: np.ndarray          # [n_el, n_az, n_r, 3] world-frame (N, E, D) coordinates (m)
    origin: np.ndarray          # [3] world-frame array phase-centre position (N, E, D) (m)
    heading_rad: float          # horizontal forward heading in world NED (rad)
    water_depth_m: float        # record water depth (m), or NaN when unstated

    @property
    def elevations_deg(self) -> np.ndarray:
        return np.degrees(self.elevations_rad)

    @property
    def bearings_deg(self) -> np.ndarray:
        return np.degrees(self.bearings_rad)


@dataclass
class Fls3dDisambiguation:
    """2-D `(n_az, n_r)` plan-view height map and bias-free ground-range projection."""

    max_power: np.ndarray       # [n_az, n_r] maximum voxel power across elevation beams
    elevation_rad: np.ndarray   # [n_az, n_r] 3-point log-parabolic refined elevation (rad, positive down)
    depth_m: np.ndarray         # [n_az, n_r] world NED depth z = z_sonar + R sin(phi_down) (m)
    ground_range_m: np.ndarray  # [n_az, n_r] horizontal ground range r_h = R cos(phi_down) (m)
    bearings_rad: np.ndarray    # [n_az] horizontal bearings (rad)
    ranges_m: np.ndarray        # [n_r] one-way slant ranges (m)
    sonar_depth_m: float        # z_sonar = origin[2] in world NED (m)
    peak_el_index: np.ndarray   # [n_az, n_r] int64 discrete elevation index of max_power


@dataclass(frozen=True)
class Obstacle3D:
    """A 3-D forward-looking sonar obstacle extracted from `Fls3dVolume`."""

    kind: str                                  # "surface", "midwater", or "seabed"
    slant_range_m: float                       # one-way slant range R (m)
    ground_range_m: float                      # horizontal ground range R cos(phi_down) (m)
    slant_range_bias_m: float                  # R - ground_range_m (m)
    bearing_rad: float                         # horizontal bearing from array heading (rad, +starboard)
    elevation_rad: float                       # downward elevation phi_down (rad, +down)
    depth_m: float                             # world NED depth z_sonar + R sin(phi_down) (m)
    world_xyz: tuple[float, float, float]      # (north_m, east_m, depth_m) in world NED (m)
    snr_db: float                              # peak voxel SNR above range-CFAR background (dB)
    power: float                               # peak voxel power
    voxels: int                                # flagged voxels in the obstacle's neighbourhood

    @property
    def bearing_deg(self) -> float:
        return float(np.degrees(self.bearing_rad))

    @property
    def elevation_deg(self) -> float:
        return float(np.degrees(self.elevation_rad))


def image_fls3d(
    record_or_records,
    ranges_m,
    bearings_deg,
    elevations_deg,
    *,
    window_az: str = "hann",
    window_el: str = "dolph_chebyshev",
    window_el_param: float | None = 22.0,
    interp: str = "linear",
    stop_and_hop: bool = True,
    fov_factor: float = 0.0,
    directivity_weight: bool = False,
    spreading: int = 0,
    compress: bool = True,
    replica_window: str = "none",
    batch_elevations: bool = True,
    method: str = "backproject",
    origin=None,
    heading_rad: float | None = None,
    backend=core.Backend.Host,
    device: int = 0,
    sound_speed_profile: dict | None = None,
) -> Fls3dVolume:
    """Reconstruct a 3-D `(n_el, n_az, n_r)` complex volume ahead of a 2-D planar FLS.

    Parameters
    ----------
    record_or_records:
        A single `core.PingRecord` or sequence of `PingRecord`s. Defensive copies
        are made before in-place baseband conversion and pulse compression.
    ranges_m, bearings_deg, elevations_deg:
        1-D grids of one-way slant range (m), horizontal azimuth (deg, positive
        starboard), and vertical elevation (deg, **positive down**).
    method:
        - `"backproject"` (default): exact 3-D near-field time-domain
          backprojection using `core.BackprojectSession` on `Host`, `Cuda`, or
          `Metal` (evaluated slice-by-slice across elevation when
          `batch_elevations=True` to bound device/host scratch memory, or in a
          single 3-D point batch when `batch_elevations=False`).
        - `"separable"`: Mills-cross two-stage beamforming (Mills & Little 1953,
          `via secondary`): coherently steers each vertical column into a
          `1 x n_cols` virtual stave per elevation slice via
          `steer_vertical_subaperture` and backprojects the resulting horizontal
          stave onto each 2-D `(az, range)` slice.
    sound_speed_profile:
        Opt-in (sonar-cto5; absent: the volume is today's bit for bit): `{depth_m: [...], speed_m_s: [...],
        water_depth_m}` (or `depth` / `speed` / `water_depth`), a depth-only profile. The kernel then takes each
        leg's travel time through it (the earliest path without a surface or bottom contact; `recon/profile.py`,
        `docs/PHYSICS_NOTES.md` Sec. 47.9) in place of range over the record's one speed, and the receive leg's
        direction at the array is the curved one, so the planar array's element differentials steer to the arrival
        direction. Every voxel has its own depth here (the elevation is measured), so no assumed depth is needed
        (the line-array `recon.fan_image` needs `image_depth=`). Voxels stay on the straight spherical fan: a voxel
        is a place in the water, `depth_m` and elevations read in world coordinates as before. Only with
        `method="backproject"`: the separable method steers each elevation slice with one plane wave at that
        slice's geometric elevation, while through a profile the echo of a voxel arrives at the array at its curved
        angle, which differs by up to the tables' bend (`angle_margin`, about 0.1 rad in the thermocline scenes)
        and changes along the slice: refused there with a ValueError.
    """
    if isinstance(record_or_records, core.PingRecord):
        records = [record_or_records.copy()]
    else:
        records = [r.copy() for r in record_or_records]
    if not records:
        raise ValueError("image_fls3d: at least one PingRecord is required")

    ranges = np.asarray(ranges_m, dtype=np.float64)
    bearings = np.radians(np.asarray(bearings_deg, dtype=np.float64))
    elevations = np.radians(np.asarray(elevations_deg, dtype=np.float64))
    if ranges.ndim != 1 or bearings.ndim != 1 or elevations.ndim != 1:
        raise ValueError("image_fls3d: ranges_m, bearings_deg, and elevations_deg must be 1-D")
    if len(ranges) < 1 or len(bearings) < 1 or len(elevations) < 1:
        raise ValueError("image_fls3d: grid axes must be non-empty")

    b_enum = _parse_backend(backend)
    _fls.prepare(records, compress=compress, window=replica_window, backend=b_enum, device=device)

    def_origin, def_heading = _sonar_origin_and_heading(records[0])
    orig = np.asarray(def_origin if origin is None else origin, dtype=np.float64).reshape(3)
    hdg = float(def_heading if heading_rad is None else heading_rad)
    pts = spherical_fan_points(orig, hdg, ranges, bearings, elevations)  # [n_el, n_az, n_r, 3]
    n_el, n_az, n_r, _ = pts.shape

    mode = str(method).lower()
    extra = {}
    if sound_speed_profile is not None:
        if mode == "separable":
            raise ValueError("image_fls3d: sound_speed_profile works with method='backproject' only: the separable "
                             "method steers each elevation slice with one plane wave at its geometric elevation, but "
                             "through a profile each voxel's echo arrives at its own curved angle (docs/FLS_3D_DESIGN.md)")
        from .recon.profile import table_for
        extra["refraction"] = table_for(records, pts, sound_speed_profile)
    if mode == "backproject":
        weights = [_planar_aperture_weights(r, window_az=window_az, window_el=window_el, window_el_param=window_el_param) for r in records]
        session = core.BackprojectSession(records, weights=weights, backend=b_enum, device=device)
        if batch_elevations:
            slices = []
            for k in range(n_el):
                sl = session.backproject(
                    pts[k].reshape(-1, 3),
                    interp=interp,
                    stop_and_hop=stop_and_hop,
                    fov_factor=fov_factor,
                    directivity_weight=directivity_weight,
                    spreading=spreading,
                    backend=b_enum,
                    device=device,
                    **extra,
                )
                slices.append(np.asarray(sl, dtype=np.complex64).reshape(n_az, n_r))
            vol = np.stack(slices, axis=0)
        else:
            flat = session.backproject(
                pts.reshape(-1, 3),
                interp=interp,
                stop_and_hop=stop_and_hop,
                fov_factor=fov_factor,
                directivity_weight=directivity_weight,
                spreading=spreading,
                backend=b_enum,
                device=device,
                **extra,
            )
            vol = np.asarray(flat, dtype=np.complex64).reshape(n_el, n_az, n_r)
    elif mode == "separable":
        layouts = [detect_planar_grid(r) for r in records]
        el_deg_arr = np.degrees(elevations)
        slices = []
        for k, el_deg in enumerate(el_deg_arr):
            virt_recs = [
                steer_vertical_subaperture(r, float(el_deg), window=window_el, window_param=window_el_param, layout=lay)
                for r, lay in zip(records, layouts)
            ]
            w_az = [(vertical_shading_weights(lay.n_cols, window_az) * lay.n_cols).astype(np.float32).tolist() for lay in layouts]
            sl = core.backproject(
                virt_recs,
                pts[k].reshape(-1, 3),
                interp=interp,
                stop_and_hop=stop_and_hop,
                fov_factor=fov_factor,
                directivity_weight=directivity_weight,
                spreading=spreading,
                weights=w_az,
                backend=b_enum,
                device=device,
            )
            slices.append(np.asarray(sl, dtype=np.complex64).reshape(n_az, n_r))
        vol = np.stack(slices, axis=0)
    else:
        raise ValueError(f"image_fls3d: method must be 'backproject' or 'separable', got {method!r}")

    pwr = np.abs(vol).astype(np.float64) ** 2
    wd = float(records[0].environment.water_depth)
    return Fls3dVolume(
        volume=vol,
        power=pwr,
        elevations_rad=elevations,
        bearings_rad=bearings,
        ranges_m=ranges,
        points=pts,
        origin=orig,
        heading_rad=hdg,
        water_depth_m=wd,
    )


def _parabolic_interp_axis(axis_vals: np.ndarray, log_p_minus: np.ndarray, log_p_0: np.ndarray, log_p_plus: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Vectorised 3-point log-parabolic peak interpolation on a 1-D coordinate axis (`ours`)."""
    n = len(axis_vals)
    base = axis_vals[idx]
    if n < 3:
        return base.astype(np.float64, copy=True)
    interior = (idx > 0) & (idx < n - 1)
    denom = log_p_minus - 2.0 * log_p_0 + log_p_plus
    valid = interior & (denom < -1.0e-12)
    delta = np.zeros_like(base, dtype=np.float64)
    delta[valid] = np.clip(0.5 * (log_p_minus[valid] - log_p_plus[valid]) / denom[valid], -0.5, 0.5)
    idx_lo = np.clip(idx - 1, 0, n - 1)
    idx_hi = np.clip(idx + 1, 0, n - 1)
    step = np.where(delta >= 0.0, axis_vals[idx_hi] - base, base - axis_vals[idx_lo])
    return base + delta * step


def _parabolic_scalar(axis_vals: np.ndarray, log_col: np.ndarray, idx: int) -> float:
    """Scalar 3-point log-parabolic interpolation around `idx` (`0 <= idx < len(axis_vals)`)."""
    n = len(axis_vals)
    if n < 3 or idx <= 0 or idx >= n - 1:
        return float(axis_vals[idx])
    lm, l0, lp = float(log_col[idx - 1]), float(log_col[idx]), float(log_col[idx + 1])
    denom = lm - 2.0 * l0 + lp
    if not (denom < -1.0e-12):
        return float(axis_vals[idx])
    delta = float(np.clip(0.5 * (lm - lp) / denom, -0.5, 0.5))
    step = float(axis_vals[idx + 1] - axis_vals[idx]) if delta >= 0.0 else float(axis_vals[idx] - axis_vals[idx - 1])
    return float(axis_vals[idx]) + delta * step


def disambiguate_fls3d(vol: Fls3dVolume) -> Fls3dDisambiguation:
    """Collapse `Fls3dVolume` into a 2-D `[n_az, n_r]` height map & bias-free ground range.

    At every `(az, r)` cell:
    - `max_power [n_az, n_r]`: peak power across elevation beams (plan-view MIP).
    - `elevation_rad [n_az, n_r]`: sub-beam downward elevation `phi_down` via
      3-point log-parabolic interpolation across `vol.elevations_rad` (`ours`).
    - `depth_m [n_az, n_r]`: `z_sonar + R sin(phi_down)` in world NED (`z` down;
      Lurton 2010 Ch. 8, `via secondary`).
    - `ground_range_m [n_az, n_r]`: `R cos(phi_down)`, removing the `+dz^2 / (2 R)`
      slant-range bias (`D-169`, `sonar-m1r`) without assuming target depth.
    """
    pwr = np.asarray(vol.power, dtype=np.float64)  # [n_el, n_az, n_r]
    n_el, n_az, n_r = pwr.shape
    k_max = np.argmax(pwr, axis=0)                 # [n_az, n_r]
    az_grid, r_grid = np.ogrid[:n_az, :n_r]
    max_pwr = pwr[k_max, az_grid, r_grid]

    if n_el >= 3:
        log_pwr = np.log(np.maximum(pwr, 1.0e-300))
        k_lo = np.clip(k_max - 1, 0, n_el - 1)
        k_hi = np.clip(k_max + 1, 0, n_el - 1)
        el_refined = _parabolic_interp_axis(
            vol.elevations_rad,
            log_pwr[k_lo, az_grid, r_grid],
            log_pwr[k_max, az_grid, r_grid],
            log_pwr[k_hi, az_grid, r_grid],
            k_max,
        )
    else:
        el_refined = vol.elevations_rad[k_max].astype(np.float64, copy=True)

    z_sonar = float(vol.origin[2])
    rr = vol.ranges_m[None, :]
    depth_m = z_sonar + rr * np.sin(el_refined)
    ground_range_m = rr * np.cos(el_refined)
    return Fls3dDisambiguation(
        max_power=max_pwr,
        elevation_rad=el_refined,
        depth_m=depth_m,
        ground_range_m=ground_range_m,
        bearings_rad=vol.bearings_rad.copy(),
        ranges_m=vol.ranges_m.copy(),
        sonar_depth_m=z_sonar,
        peak_el_index=k_max,
    )


def classify_obstacle_depth(
    depth_m: float,
    *,
    surface_z_m: float = 0.0,
    water_depth_m: float | None = None,
    surface_margin_m: float = 2.0,
    seabed_margin_m: float = 2.0,
) -> str:
    """Classify a world NED depth `z` into `"surface"`, `"seabed"`, or `"midwater"`.

    - `"surface"`: `z <= surface_z_m + surface_margin_m` (includes mirror/splash
      estimates slightly above `surface_z_m`).
    - `"seabed"`: `water_depth_m` is finite and `> 0`, and
      `z >= (surface_z_m + water_depth_m) - seabed_margin_m`.
    - `"midwater"`: strictly inside the water column outside both boundary margins.
    """
    if surface_margin_m < 0.0 or seabed_margin_m < 0.0:
        raise ValueError("surface_margin_m and seabed_margin_m must be >= 0")
    z = float(depth_m)
    z_surf = float(surface_z_m)
    if abs(z - z_surf) <= surface_margin_m or z < z_surf:
        return "surface"
    if water_depth_m is not None and np.isfinite(water_depth_m) and float(water_depth_m) > 0.0:
        z_bed = z_surf + float(water_depth_m)
        if abs(z_bed - z) <= seabed_margin_m or z > z_bed:
            return "seabed"
    return "midwater"


def extract_obstacles_3d(
    vol: Fls3dVolume,
    *,
    pfa: float = 1.0e-5,
    guard_r_m: float = 0.6,
    train_r_m: float = 3.0,
    min_snr_db: float = 12.0,
    dynamic_range_db: float = 20.0,
    surface_z_m: float = 0.0,
    water_depth_m: float | None = None,
    surface_margin_m: float = 2.0,
    seabed_margin_m: float = 2.0,
    min_separation_m: float = 0.75,
) -> list[Obstacle3D]:
    """Detect, refine, and classify 3-D forward obstacles from `Fls3dVolume`.

    Operates directly on the 3-D `(n_el, n_az, n_r)` power volume so contacts
    sharing the exact same `(range, horizontal_bearing)` at different depths are
    resolved as separate 3-D obstacles rather than collapsing onto a single 2-D
    plan-view cell:
    1. Estimates local background power along each `(el, az)` range line via
       split-window CA-CFAR (`detect._window_mean`), falling back to a robust
       median Rayleigh noise floor (`median / ln 2`) when the range slab is
       shorter than the guard window.
    2. Flags voxels above the CA-CFAR threshold, `min_snr_db`, and
       `peak_power * 10^(-dynamic_range_db / 10)` (3-D sidelobe floor).
    3. Extracts 3-D local maxima in `(el, az, r)`, refines `(el, az, r)` via
       3-point log-parabolic interpolation, applies 3-D Euclidean non-maximum
       suppression (`min_separation_m`), projects `ground_range_m = R cos(phi_down)`
       and `depth_m = z_sonar + R sin(phi_down)`, and classifies each contact as
       `"surface"`, `"midwater"`, or `"seabed"`.
    """
    pwr = np.asarray(vol.power, dtype=np.float64)
    n_el, n_az, n_r = pwr.shape
    peak_global = float(pwr.max())
    if not (peak_global > 0.0):
        return []

    dr = float(np.median(np.diff(vol.ranges_m))) if n_r > 1 else 0.05
    guard = max(int(round(float(guard_r_m) / max(dr, 1.0e-6))), 1)
    train = max(int(round(float(train_r_m) / max(dr, 1.0e-6))), 4)

    bg_mean, raw_count = detect._window_mean(pwr, guard, train)
    med_bg = float(np.median(pwr)) / np.log(2.0)
    bg_floor = max(med_bg, peak_global * 1.0e-12, 1.0e-300)
    use_cfar = raw_count >= 4
    bg = np.where(use_cfar, np.maximum(bg_mean, bg_floor), bg_floor)
    n_eff = np.where(use_cfar, np.maximum(raw_count, 1), max(2 * train, 8))
    cfar_factor = n_eff * (float(pfa) ** (-1.0 / n_eff) - 1.0)

    snr_lin = pwr / bg
    min_snr_lin = 10.0 ** (float(min_snr_db) / 10.0)
    dyn_floor = peak_global * (10.0 ** (-float(dynamic_range_db) / 10.0))
    flagged = (pwr > cfar_factor * bg) & (snr_lin >= min_snr_lin) & (pwr >= dyn_floor)
    if not np.any(flagged):
        return []

    size_el = 3 if n_el >= 3 else 1
    size_az = 3 if n_az >= 3 else 1
    size_r = max(3, min(int(round(0.20 / max(dr, 1.0e-6))) | 1, 9)) if n_r >= 3 else 1
    local_max = pwr == ndimage.maximum_filter(pwr, size=(size_el, size_az, size_r), mode="nearest")
    cand_coords = np.argwhere(flagged & local_max)
    if len(cand_coords) == 0:
        return []

    cand_powers = pwr[cand_coords[:, 0], cand_coords[:, 1], cand_coords[:, 2]]
    order = np.argsort(-cand_powers, kind="stable")
    cand_coords = cand_coords[order]

    log_pwr = np.log(np.maximum(pwr, 1.0e-300))
    wd = vol.water_depth_m if water_depth_m is None else float(water_depth_m)
    z_sonar = float(vol.origin[2])

    kept: list[Obstacle3D] = []
    kept_xyz: list[np.ndarray] = []

    for ke, ia, jr in cand_coords:
        ke_i, ia_i, jr_i = int(ke), int(ia), int(jr)
        el_hat = _parabolic_scalar(vol.elevations_rad, log_pwr[:, ia_i, jr_i], ke_i)
        az_hat = _parabolic_scalar(vol.bearings_rad, log_pwr[ke_i, :, jr_i], ia_i)
        r_hat = _parabolic_scalar(vol.ranges_m, log_pwr[ke_i, ia_i, :], jr_i)

        cos_el, sin_el = float(np.cos(el_hat)), float(np.sin(el_hat))
        world_az = float(vol.heading_rad) + az_hat
        rh = r_hat * cos_el
        xyz = np.array(
            [
                float(vol.origin[0]) + rh * float(np.cos(world_az)),
                float(vol.origin[1]) + rh * float(np.sin(world_az)),
                z_sonar + r_hat * sin_el,
            ],
            dtype=np.float64,
        )
        if any(float(np.linalg.norm(xyz - prev)) < float(min_separation_m) for prev in kept_xyz):
            continue

        e0, e1 = max(ke_i - 1, 0), min(ke_i + 2, n_el)
        a0, a1 = max(ia_i - 1, 0), min(ia_i + 2, n_az)
        r0, r1 = max(jr_i - size_r // 2, 0), min(jr_i + size_r // 2 + 1, n_r)
        n_vox = int(flagged[e0:e1, a0:a1, r0:r1].sum())

        z_est = float(xyz[2])
        kind = classify_obstacle_depth(
            z_est,
            surface_z_m=surface_z_m,
            water_depth_m=wd,
            surface_margin_m=surface_margin_m,
            seabed_margin_m=seabed_margin_m,
        )
        snr_db = float(10.0 * np.log10(max(float(snr_lin[ke_i, ia_i, jr_i]), 1.0e-30)))
        kept_xyz.append(xyz)
        kept.append(
            Obstacle3D(
                kind=kind,
                slant_range_m=float(r_hat),
                ground_range_m=float(rh),
                slant_range_bias_m=float(r_hat - rh),
                bearing_rad=float(az_hat),
                elevation_rad=float(el_hat),
                depth_m=z_est,
                world_xyz=(float(xyz[0]), float(xyz[1]), z_est),
                snr_db=snr_db,
                power=float(pwr[ke_i, ia_i, jr_i]),
                voxels=max(n_vox, 1),
            )
        )
    return kept


__all__ = [
    "Fls3dDisambiguation",
    "Fls3dVolume",
    "OBSTACLE_KINDS",
    "Obstacle3D",
    "PlanarGridLayout",
    "VERTICAL_WINDOWS",
    "classify_obstacle_depth",
    "detect_planar_grid",
    "disambiguate_fls3d",
    "effective_vfov_deg",
    "extract_obstacles_3d",
    "form_vertical_record",
    "image_fls3d",
    "project_detections_to_ground_range",
    "select_active_rows",
    "slant_range_bias",
    "slant_to_ground_range",
    "spherical_fan_points",
    "steer_vertical_subaperture",
    "vertical_beam_pattern_db",
    "vertical_shading_weights",
]
