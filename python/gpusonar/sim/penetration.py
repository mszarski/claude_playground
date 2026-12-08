"""Penetration of a rough fluid seafloor: the first-order roughness-scattered field in the sediment (G-13).

Jackson and Richardson (2007), Ch. 15, as retyped in
docs/references/jackson_richardson_2007/03_wave_theories_reflection_penetration.md (cited [N3]) Sec. 2.7, with
the roughness spectrum of Appendix D ([N2] = 02_roughness_heterogeneity_statistics.md, Sec. 2.1). What is still
wrong or uncertain, first:

- **Single scattering, first order in the relief.** Second order improves agreement "noticeably" at 2.5 cm rms
  ripples (Lopes et al. 2005, [N3] Sec. 2.7); the flat-interface (zeroth-order) field is not reduced by the energy the
  roughness scatters (that is second order in the relief). Flat MEAN interface, fluid sediment, no layering, no
  volume scattering of the transmitted field.
- **(15.11) as retyped in [N3] lacks an obliquity factor that its own (15.3) implies.** Our cross section is the
  far field of (15.2)-(15.3) by stationary phase (ours):
  sigma_wp = k_w^2 k_p^2 |beta_p(K_s) / beta_w(K_s)|^2 |A_wp|^2 W(K_s - K_i), which is the retyped (15.11)
  (k_w^4 / nu_p^2) |A_wp|^2 W times |beta_p(K_s) / beta_w(K_s)|^2 (the two agree on the vertical and differ toward
  the interface). Fig. 15.8's reading (133-141 dB at 5-40 cm, [N3] Sec. 2.7) is reproduced with ours (141.6 to
  133.5 dB) and not with the retyped form (146.7 to 136.0 dB): `test_sediment_roughness.py`. The book's page was
  not reread to settle it.
- **(15.13) as retyped gives K_s = k_w (R_s - R) / |r_s - r|**; the plane wave that reaches a point in the sediment
  from a patch has the sediment's wavenumber, so we take K_s = k_p' (R_s - R) / |r_s - r|, k_p' = k_w / nu_p (ours;
  with k_w a sediment ray steeper than the critical angle would be evanescent).
- **(15.9) as retyped lacks the factor i of (15.3)**; `ripple_field` keeps (15.3)'s. It moves P_+- against P_0 by a
  quarter period along the ripple and changes no level range.
- **One frequency**: the cross section, the attenuation and the patch phases are taken at the band centre.
- **Isotropic spectrum** (power law or von Karman (D.7)); no ripple-specific (anisotropic) spectrum beyond the
  single sinusoid of `ripple_field`.
- **A realisation, not a mean** (`RoughPatches`): see its docstring for what that does to imaging.

Conventions ([N3] Sec. 2.1): exp(-i w t); grazing angles; horizontal wave vectors K in rad/m; beta_q(K) =
sqrt(1 - K^2 / k_q^2) with Im >= 0; a_p = nu / (1 + i delta) (8.25); a_rho the density ratio; the roughness
spectrum W(K) = w2 / (K^2 + K0^2)^(gamma2 / 2) (D.7) with w2 in m^(4 - gamma2) (Table 13.1's units are inferred,
[N4] Sec. 6; `configs/sediments.yaml` uses the same), K0 = 0 the pure power law (6.8). The perturbation amplitude
A_wp (15.4) equals the sediment-side amplitude of `bottom.py`'s first-order solution (B = i k_w A_wp / beta_w(K_s),
to 1e-15: `test_our_perturbation_sediment_amplitude_is_a_wp`).

Engines: `RoughPatches`, `quadtree_cells`, `patch_coefficients`, `_sediment_radius` and `sigma_wp` (obliquity=True)
have a C++ counterpart in libs/sim/src/penetration.cpp (sonar/sim/penetration.hpp) with the same operations in the
same order; `SedimentProvider` uses it with the C++ engine. The interface is the same on both for a seed: the cell
deviates come from an explicit SplitMix64 chain over (seed, level, i, j) and a polar Box-Muller step, no random
generator. The two differ only by the rounding of NumPy's vectorised exp, log, pow, hypot and complex product
(tests/python/test_sim_cpp.py measures it). Not ported (no caller in the simulator, tests only): `sigma_wp` with
one-dimensional wave numbers or obliquity=False, `ripple_*`, `mean_square_field`.

SIM-6 (sonar-zl0i): every `sim_rough_*` binding is reached through sim/engine.py `call` (`quadtree_cells`,
`patch_coefficients`, `_sediment_radius`, `sigma_wp` and `RoughPatches.point_rays` take `engine=`: "numpy", their
default and what they always were; "cpp"; None for GPUSONAR_SIM_ENGINE / the default), so a stale module fails with
StaleModuleError and the environment variable selects them as it selects the providers. Opt-in `roughness.centre:
entry` refines the quadtree about each ping's Snell entry point as well (`CENTRES`); the deviates stay hashed by world
cell (seed, level, i, j). Measured (ours, tests/python/test_sediment_penetration.py): the entry of a shallow
sub-critical point lies beyond the cells' reach (14.5 m against 2.3 m at 12 deg, SAX99, 20 kHz), where it changes
nothing; near the critical angle (28 deg) it adds cells and moves one realisation by about 2 dB, and the mean over 200
seeds by 0.1 dB against (15.14) (within the sampling error): it is not a correction of the mean level.
"""

from __future__ import annotations

import numpy as np

from . import bottom as bottom_model

ROUGHNESS_KEYS = ("sediment", "sediment_file", "w2", "gamma2", "K0", "seed", "patch", "refine", "floor_db", "bin", "max_pairs",
                  "centre")
# `roughness.centre` (SIM-6, sonar-zl0i; opt-in): where the quadtree refines. "point" (the default, as before, bit for bit):
# about the buried point's projection only. "entry": about that AND each ping's Snell entry point (the least-time crossing
# of the interface from the source, `propagation.snell_crossing`), so the cells there are the finest ones. Every cell keeps
# its world deviate (seed, level, i, j): which cells are used moves with the ping, the interface does not.
CENTRES = ("point", "entry")
# The cost cap (D-213's question, the owner's answer in D-229: a cap that raises, never truncates): the most ray pairs one
# echo of a sub-critical point may need, estimated as the square of the rays of its leg (`rough_cost_check`). Ours: 1000
# rays a leg, about 8.5 times the most any existing test needs (342 rays a leg, 116 964 pairs: test_sim_cpp.py's finest
# knobs; the 20 cases of test_rough_penetration_matches 127 to 145 rays a leg, measured 2026-11-26); no shipped scene
# uses `rough`. libs/sim penetration.hpp has the same number (kRoughMaxPairs).
DEFAULT_MAX_PAIRS = 1_000_000


def rough_cost_message(rays: int, point: int, max_pairs: int) -> str:
    """The refusal of `rough_cost_check`, word for word the C++ engine's (libs/sim/src/penetration.cpp)."""
    return (f"sediment: penetration: rough: sub-critical point {point} has {rays} rays a leg, about {rays * rays} ray pairs an echo, "
            f"more than roughness.max_pairs {max_pairs}. Nothing is truncated; either raise roughness.max_pairs (the synthesis "
            f"then takes that many pairs an echo), or give a coarser roughness.bin (fewer delay bins: fewer rays a leg)")


def rough_cost_check(counts, points, max_pairs: int) -> None:
    """Raise (ValueError) before any pairing or synthesis when a sub-critical point's echo would need more than
    `max_pairs` ray pairs (never truncate: D-229; `max_pairs` < 1 is refused too). `counts[k]` is the number of rays of one leg of point `points[k]` (the `fluid` ray and its
    delay bins); an echo pairs a transmit leg with a receive leg, each about as many rays when the two ends are near,
    so the estimate is counts[k]^2. The first point with the most rays is named."""
    if isinstance(max_pairs, bool) or int(max_pairs) != max_pairs or int(max_pairs) < 1:
        raise ValueError(f"sediment: roughness.max_pairs {max_pairs!r}: a whole number >= 1 (ray pairs an echo)")
    if len(counts) == 0:
        return
    k = int(np.argmax(counts))
    if int(counts[k]) ** 2 > int(max_pairs):
        raise ValueError(rough_cost_message(int(counts[k]), int(points[k]), int(max_pairs)))


def _use_cpp(engine: str | None) -> bool:
    """The helpers below are the NumPy engine by default (engine="numpy", what they always were); engine="cpp" runs the
    C++ twin through sim/engine.py `call` (a stale module fails with StaleModuleError, a module without the C++
    simulator with EngineUnavailable), and engine=None takes GPUSONAR_SIM_ENGINE / the default (`engine.resolve`)."""
    from . import engine as _engine
    return _engine.resolve(engine) == "cpp"


def _call(name: str, *args, **kwargs):
    from . import engine as _engine
    return _engine.call(name, *args, **kwargs)


def _branch(b):
    return np.where(b.imag < 0.0, -b, b)


def _betas(K, k_w, a_p):
    """beta_w(K), beta_p(K) (dimensionless vertical sines, Im >= 0) for horizontal wavenumbers |K| (rad/m)."""
    K = np.asarray(K, dtype=float)
    return (_branch(np.sqrt(1.0 - (K / k_w) ** 2 + 0j)), _branch(np.sqrt(1.0 - (a_p * K / k_w) ** 2 + 0j)))


def _a_p(nu: float, delta: float) -> complex:
    return nu / (1.0 + 1j * delta)                                      # (8.25)


def flat_reflection(K, k_w: float, a_rho: float, nu: float, delta: float):
    """V_ww(K) = (z_wp - 1) / (z_wp + 1), z_wp = a_rho a_p beta_w / beta_p ((8.49), (8.64))."""
    a_p = _a_p(nu, delta)
    bw, bp = _betas(K, k_w, a_p)
    z = a_rho * a_p * bw / bp
    return (z - 1.0) / (z + 1.0)


def a_wp(K_s, K_i, k_w: float, a_rho: float, nu: float, delta: float):
    """The first-order perturbation amplitude for scattering from the water into the sediment, (15.4):

        A_wp = (1/2) [1 + V(K_i)] [1 + V(K_s)] { (1 - 1/a_rho) [K_s.K_i / k_w^2 + beta_p(K_i) beta_w(K_s) / a_p]
               - 1 + 1 / (a_p^2 a_rho) }

    K_s, K_i: horizontal wave vectors, [..., 2] (or [...] scalars for propagation in one vertical plane), rad/m."""
    K_s, K_i = np.asarray(K_s, dtype=float), np.asarray(K_i, dtype=float)
    if K_s.ndim and K_s.shape[-1] == 2 and K_i.shape[-1:] == (2,):
        dot = (K_s * K_i).sum(axis=-1)
        ks, ki = np.linalg.norm(K_s, axis=-1), np.linalg.norm(K_i, axis=-1)
    else:
        dot, ks, ki = K_s * K_i, np.abs(K_s), np.abs(K_i)
    a_p = _a_p(nu, delta)
    bw_s = _betas(ks, k_w, a_p)[0]
    bp_i = _betas(ki, k_w, a_p)[1]
    v_i, v_s = flat_reflection(ki, k_w, a_rho, nu, delta), flat_reflection(ks, k_w, a_rho, nu, delta)
    g = (1.0 - 1.0 / a_rho) * (dot / k_w**2 + bp_i * bw_s / a_p) - 1.0 + 1.0 / (a_p**2 * a_rho)
    return 0.5 * (1.0 + v_i) * (1.0 + v_s) * g


def roughness_spectrum(Q, w2: float, gamma2: float, K0: float = 0.0):
    """W(Q) = w2 / (Q^2 + K0^2)^(gamma2 / 2): von Karman (D.7) ([N2] Sec. 2.1); K0 = 0 the power law (6.8)."""
    Q = np.asarray(Q, dtype=float)
    with np.errstate(divide="ignore"):
        return w2 / (Q**2 + K0**2) ** (gamma2 / 2.0)


def sigma_wp(K_s, K_i, k_w: float, a_rho: float, nu: float, delta: float, w2: float, gamma2: float, K0: float = 0.0,
             obliquity: bool = True, engine: str | None = "numpy"):
    """Cross section per unit area and solid angle for scattering from the water into the sediment.

    obliquity=True (used everywhere): the far field of (15.2)-(15.3) by stationary phase (ours),
    k_w^2 k_p'^2 |beta_p(K_s) / beta_w(K_s)|^2 |A_wp|^2 W(K_s - K_i), k_p' = k_w / nu.
    obliquity=False: (15.11) as retyped in [N3] Sec. 2.7, (k_w^4 / nu^2) |A_wp|^2 W (for comparison only).
    `engine` as `_use_cpp`; the C++ twin takes [n, 2] wave vectors and obliquity=True only."""
    K_s, K_i = np.asarray(K_s, dtype=float), np.asarray(K_i, dtype=float)
    if engine != "numpy" and _use_cpp(engine):
        if not obliquity or K_s.ndim != 2 or K_s.shape[-1] != 2:
            raise ValueError("sigma_wp: the C++ engine takes [n, 2] wave vectors with obliquity=True")
        return _call("sim_rough_sigma_wp", K_s, K_i, float(k_w), float(a_rho), float(nu), float(delta), float(w2),
                     float(gamma2), float(K0))
    two_d = K_s.ndim and K_s.shape[-1] == 2
    Q = np.linalg.norm(K_s - K_i, axis=-1) if two_d else np.abs(K_s - K_i)
    ks = np.linalg.norm(K_s, axis=-1) if two_d else np.abs(K_s)
    amp2 = np.abs(a_wp(K_s, K_i, k_w, a_rho, nu, delta)) ** 2
    base = k_w**4 / nu**2 * amp2 * roughness_spectrum(Q, w2, gamma2, K0)
    if not obliquity:
        return base
    bw, bp = _betas(ks, k_w, _a_p(nu, delta))
    return base * np.abs(bp) ** 2 / np.abs(bw) ** 2


# --- a sinusoidal ripple (Sect. 15.1.1) ------------------------------------------------------------------------

def ripple_diffraction_cos(grazing, nu: float, wavelength: float, ripple_wavelength: float):
    """cos(theta_ps) of the order diffracted at K_s = K_i - K0 (15.5), lossless, propagation normal to the crests:
    nu (cos theta_wi - lambda_w / lambda_0). A propagating order needs |cos| <= 1."""
    return nu * (np.cos(grazing) - wavelength / ripple_wavelength)


def ripple_cutoff_wavelength(grazing, nu: float, ripple_wavelength: float):
    """(15.6): the order of (15.5) propagates only for water wavelengths above lambda_0 (cos theta_wi - 1 / nu)
    (a high-frequency cutoff)."""
    return ripple_wavelength * (np.cos(grazing) - 1.0 / nu)


def ripple_field(x, depth, grazing: float, frequency: float, c_w: float, a_rho: float, nu: float, delta: float,
                 h0: float, ripple_wavelength: float, theta0: float = 0.0):
    """Pressure in the sediment under the relief f(x) = sqrt(2) h0 cos(K0 x + theta0) (15.7)-(15.8) for a unit plane
    wave at `grazing` travelling along +x (normal to the crests): P = P_0 + P_- + P_+ (15.10), P_0 the zeroth order
    (15.1), P_+- the orders at K_s = K_i +- K0 (15.9) with the factor i of (15.3). `x` (m) along the ripple, `depth`
    (m, > 0) under the mean interface; broadcast. h0 = 0 gives (15.1) exactly."""
    x, depth = np.asarray(x, dtype=float), np.asarray(depth, dtype=float)
    k_w = 2.0 * np.pi * frequency / c_w
    a_p = _a_p(nu, delta)
    k_p = k_w / a_p
    K_i = k_w * np.cos(grazing)
    K0 = 2.0 * np.pi / ripple_wavelength
    p = (1.0 + flat_reflection(K_i, k_w, a_rho, nu, delta)) * np.exp(1j * K_i * x + 1j * k_p * _betas(K_i, k_w, a_p)[1] * depth)
    if h0 == 0.0:
        return p
    for sign in (1.0, -1.0):
        K_s = K_i + sign * K0
        bw_s, bp_s = _betas(K_s, k_w, a_p)
        p = p + (1j * k_w * h0 / (np.sqrt(2.0) * bw_s) * a_wp(K_s, K_i, k_w, a_rho, nu, delta)
                 * np.exp(1j * sign * theta0 + 1j * K_s * x + 1j * k_p * bp_s * depth))
    return p


# --- the averaged field (Sect. 15.1.2) ---------------------------------------------------------------------------

def _patch_geometry(cx, cy, interface_z, point, k_w, nu, source=None, grazing=None):
    """Per interface patch centre: K_i (15.12), K_s (15.13 with k_p', see the module docstring), the water-side
    incident |P_i| for a unit source (1 / r_i) or a unit plane wave (1), the sediment path L and the delay (15.16)
    without the water leg's constant for a plane wave."""
    point = np.asarray(point, dtype=float)
    dxs, dys = point[0] - cx, point[1] - cy
    L = np.sqrt(dxs**2 + dys**2 + (point[2] - interface_z) ** 2)
    K_s = (k_w / nu) * np.stack([dxs, dys], axis=-1) / L[..., None]
    if source is not None:
        source = np.asarray(source, dtype=float)
        dx, dy = cx - source[0], cy - source[1]
        r_i = np.sqrt(dx**2 + dy**2 + (interface_z - source[2]) ** 2)
        K_i = k_w * np.stack([dx, dy], axis=-1) / r_i[..., None]
        return K_i, K_s, 1.0 / r_i, L, r_i
    K_i = np.broadcast_to(np.array([k_w * np.cos(grazing), 0.0]), K_s.shape)
    return K_i, K_s, np.ones_like(L), L, cx * np.cos(grazing)


def mean_square_field(point, frequency: float, c_w: float, interface_z: float, *, a_rho: float, nu: float,
                      delta: float, w2: float, gamma2: float, K0: float = 0.0, source=None, grazing=None,
                      radius: float = 3.0, n: int = 601, times=None, pulse_ts: float | None = None,
                      obliquity: bool = True):
    """<|P_s|^2> at `point` (NED, z down, under the interface at `interface_z`) by quadrature on an n x n grid of
    half-width `radius` about the point: (15.14) for a CW source, (15.15) for the pulse u(t) = exp(-t^2 / t_s^2)
    at `times` (s) with `pulse_ts`. Incident field: a point source at `source` (unit pressure at 1 m) or a unit
    plane wave at `grazing` (radians, travelling along +x). Sediment attenuation exp(-2 k_p'' L), k_p'' = k_w
    delta / nu ((8.18), (8.26)). Returns the CW value, or (CW, pulsed array)."""
    k_w = 2.0 * np.pi * frequency / c_w
    point = np.asarray(point, dtype=float)
    u = np.linspace(-radius, radius, n)
    cx, cy = np.meshgrid(point[0] + u, point[1] + u, indexing="ij")
    area = (u[1] - u[0]) ** 2
    K_i, K_s, p_i, L, water = _patch_geometry(cx, cy, interface_z, point, k_w, nu, source, grazing)
    sig = sigma_wp(K_s, K_i, k_w, a_rho, nu, delta, w2, gamma2, K0, obliquity)
    k_loss = k_w * delta / nu
    g = sig * p_i**2 * np.exp(-2.0 * k_loss * L) / L**2 * area
    cw = float(g.sum())
    if times is None:
        return cw
    t_d = (water + L / nu) / c_w                                              # (15.16)
    times = np.asarray(times, dtype=float)
    pulsed = np.array([float((g * np.exp(-2.0 * (t - t_d) ** 2 / pulse_ts**2)).sum()) for t in times.ravel()])
    return cw, pulsed.reshape(times.shape)


# --- a realisation for the eigenray simulator ---------------------------------------------------------------------

def _splitmix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def patch_coefficients(seed: int, level, i, j, engine: str | None = "numpy"):
    """Complex Gaussian deviates with <|c|^2> = 1, one per interface cell (level, i, j), the same wherever and
    whenever the cell is used (a frozen interface): a hash of (seed, level, i, j), engine independent.

    h = SplitMix64(seed mod 2^64), then h = SplitMix64(h xor part) for part = level, i, j (as 64-bit two's
    complement), h2 = SplitMix64(h); u1 = ((h >> 11) + 0.5) / 2^53 in (0, 1), u2 = (h2 >> 11) / 2^53 in [0, 1);
    c = sqrt(-ln u1) exp(2 pi i u2): |c|^2 is exponential with mean 1 and the phase uniform (Box-Muller in polar
    form). SplitMix64 with its usual published constants (unconfirmed: the source was not reread; the constants are
    the ones in the code, and both engines use these, so the realisation is fixed whatever their origin). The C++ copy: libs/sim/src/penetration.cpp `rough_patch_coefficient`
    (`engine` as `_use_cpp`)."""
    if engine != "numpy" and _use_cpp(engine):
        return _call("sim_rough_patch_coefficients", int(seed) & 0xFFFFFFFFFFFFFFFF,
                     np.atleast_1d(np.asarray(level, dtype=np.int64)), np.atleast_1d(np.asarray(i, dtype=np.int64)),
                     np.atleast_1d(np.asarray(j, dtype=np.int64)))
    with np.errstate(over="ignore"):
        key = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
        h = _splitmix(key)
        for part in (level, i, j):
            h = _splitmix(h ^ np.asarray(part, dtype=np.int64).astype(np.uint64))
        h2 = _splitmix(h)
    u1 = ((h >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
    u2 = (h2 >> np.uint64(11)).astype(np.float64) / 2.0**53
    return np.sqrt(-np.log(u1)) * np.exp(2j * np.pi * u2)


def quadtree_cells(px: float, py: float, radius: float, finest: float, refine: float, entry=None,
                   engine: str | None = "numpy"):
    """Interface cells about the point (px, py): squares of a global quadtree whose finest cells have side `finest`,
    split while the cell's centre is nearer than `refine` sides to the point, kept while any part is within
    `radius`. Returns (level, i, j, centre x, centre y, side) arrays; cell (level, i, j) covers
    [i s, (i + 1) s) x [j s, (j + 1) s), s = finest 2^level, the same square for every point that uses it.
    `entry` (x, y), SIM-6's `centre: entry`: split while nearer than `refine` sides to that point as well (the kept
    region stays `radius` about (px, py)). `engine` as `_use_cpp`."""
    if engine != "numpy" and _use_cpp(engine):
        return _call("sim_rough_quadtree_cells", float(px), float(py), float(radius), float(finest), float(refine),
                     entry=None if entry is None else (float(entry[0]), float(entry[1])))
    top = max(0, int(np.ceil(np.log2(max(radius, finest) / finest))))
    s = finest * 2.0**top
    i = np.arange(int(np.floor((px - radius) / s)), int(np.floor((px + radius) / s)) + 1)
    j = np.arange(int(np.floor((py - radius) / s)), int(np.floor((py + radius) / s)) + 1)
    I, J = (a.ravel() for a in np.meshgrid(i, j, indexing="ij"))
    level = top
    out = []
    while I.size:
        s = finest * 2.0**level
        cx, cy = (I + 0.5) * s, (J + 0.5) * s
        near = np.hypot(np.maximum(np.abs(px - cx) - s / 2, 0.0), np.maximum(np.abs(py - cy) - s / 2, 0.0))
        keep = near <= radius
        I, J, cx, cy = I[keep], J[keep], cx[keep], cy[keep]
        split = (np.hypot(px - cx, py - cy) < refine * s) if level > 0 else np.zeros(I.size, dtype=bool)
        if entry is not None and level > 0:
            split = split | (np.hypot(entry[0] - cx, entry[1] - cy) < refine * s)
        leaf = ~split
        out.append((np.full(int(leaf.sum()), level), I[leaf], J[leaf], cx[leaf], cy[leaf], np.full(int(leaf.sum()), s)))
        if level == 0 or not split.any():
            break
        I = np.concatenate([2 * I[split] + a for a in (0, 1) for _ in (0, 1)])
        J = np.concatenate([2 * J[split] + b for _ in (0, 1) for b in (0, 1)])
        level -= 1
    return tuple(np.concatenate([o[k] for o in out]) for k in range(6))


def _sediment_radius(depth: float, k_loss: float, floor_db: float, engine: str | None = "numpy") -> float:
    """Horizontal reach about a point at `depth`: where the sediment leg's spreading and attenuation,
    20 log10(L / depth) + (20 / ln 10) k_loss (L - depth), reach floor_db (ours). `engine` as `_use_cpp`."""
    if engine != "numpy" and _use_cpp(engine):
        return float(_call("sim_rough_sediment_radius", float(depth), float(k_loss), float(floor_db)))
    lo, hi = depth, depth * 10.0 ** (floor_db / 20.0) + 1e-9
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 20.0 * np.log10(mid / depth) + 20.0 / np.log(10.0) * k_loss * (mid - depth) < floor_db:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(max(hi**2 - depth**2, 0.0)))


class RoughPatches:
    """The roughness-scattered field in the sediment as eigenrays: ONE REALISATION of a frozen rough interface.

    The interface is cut into cells of a global quadtree (`quadtree_cells`: fine near the point's projection,
    coarser away from it), each carrying a complex Gaussian deviate c drawn from (seed, cell) (`patch_coefficients`),
    so every point, every leg and every ping sees the same interface. A cell of area A at R gives, per leg from a
    source at r_i to the point r:

        c sqrt(sigma_wp(K_s, K_i) A) exp(-k_p'' |r - R|) / (|R - r_i| |r - R|) / sqrt(a_rho)

    with sigma_wp of `sigma_wp` at the band centre, K_i from the source to the cell (15.12), K_s from the cell to the
    point (15.13, k_p'), 1 / sqrt(a_rho) the half of the reciprocity factor that the sediment tier gives every leg
    (docs/PHYSICS_NOTES.md section 31), and the delay (15.16): |R - r_i| / c_w + |r - R| / c_s. Averaged over seeds
    the CW intensity is (15.14) on the cell grid (`test_realisations_average_to_the_mean_square_field`). Cells are
    merged into one eigenray per delay bin of width `bin` (on a global grid of delays): the bin's ray sums its
    cells' amplitudes with their phases at the band centre, exp(-i w0 (t - t_b)), at the intensity-weighted mean
    delay t_b and direction; at the band centre this is exact, elsewhere in the band the phase error is at most
    pi |f - f0| bin.

    What it means for imaging: the realisation is coherent from ping to ping (a frozen interface), so a synthetic
    aperture or 3-D focuser sums the scattered paths of a buried point coherently. What is wrong in that: (a) a
    cell's deviate does not change with the geometry, whereas the relief component that scatters (the Bragg
    component at K_s - K_i) does when K_i turns by more than about one over the cell size: across a long aperture
    the realisation is too coherent and the focused target too sharp; (b) neighbouring points share cells only
    where their quadtrees coincide; (c) the delay bin and the band-centre cross section blur the arrival structure
    at the scale of `bin`. Expect a buried point below the critical angle to image as a speckled, displaced and
    smeared copy of itself at about the mean level; a single ping's level is one draw of an exponential
    intensity (Rayleigh amplitude) about the mean. Measured (SIM-6, ours): a 40-ping stripmap SAS (D = 0.3 m, 20 kHz,
    12 deg grazing, 0.3 m deep in SAX99 sand) focuses it to 0.118 m -3 dB along track, 0.79 D / 2 and 0.80 of an ideal
    point's 0.148 m through the same aperture: sharper, as (a) predicts; (a) is not fixed (sonar-zl0i).
    """

    def __init__(self, *, c_w: float, c_s: float, interface_z: float, a_rho: float, nu: float, delta: float,
                 frequency: float, w2: float, gamma2: float, K0: float, seed: int = 0, patch: float | None = None,
                 refine: float = 3.0, floor_db: float = 30.0, bin: float | None = None, max_pairs: int = DEFAULT_MAX_PAIRS,
                 shear_speed: float = 0.0, centre: str = "point", engine: str | None = "numpy"):
        if float(shear_speed) > 0.0:
            import warnings
            warnings.warn(
                "sediment: penetration='rough' (RoughPatches, J&R Ch. 15) models fluid perturbation scattering only; "
                f"shear_speed = {float(shear_speed):g} m/s is ignored on roughness-scattered bins",
                UserWarning,
                stacklevel=2,
            )
        self.c_w, self.c_s, self.interface_z = float(c_w), float(c_s), float(interface_z)
        self.a_rho, self.nu, self.delta = float(a_rho), float(nu), float(delta)
        self.frequency, self.w2, self.gamma2, self.K0 = float(frequency), float(w2), float(gamma2), float(K0)
        self.seed = int(seed)
        self.patch = float(patch) if patch is not None else c_w / (2.0 * frequency)     # half a water wavelength (ours)
        self.refine, self.floor_db = float(refine), float(floor_db)
        self.bin = float(bin) if bin is not None else 1.0 / (4.0 * frequency)           # a quarter period (ours)
        self.max_pairs = int(max_pairs)                                                  # the cost cap: rough_cost_check
        if centre not in CENTRES:
            raise ValueError(f"sediment: roughness.centre {centre!r}: one of {', '.join(CENTRES)}")
        self.centre = str(centre)                                                        # SIM-6 (opt-in "entry")
        # The engine of `point_rays` (the provider's NumPy path; the C++ provider runs `sim_sediment_eigenrays` with
        # `cpp_args` instead): "numpy" as before; "cpp" or None (GPUSONAR_SIM_ENGINE / the default) through engine.call.
        self.engine = engine
        self.k_w = 2.0 * np.pi * self.frequency / self.c_w
        self.k_loss = self.k_w * self.delta / self.nu

    def cpp_args(self) -> tuple:
        """(w2, gamma2, K0, seed, patch, refine, floor_db, bin, max_pairs) for the C++ engine's `sim_sediment_eigenrays`
        (libs/sim/src/penetration.cpp), every value stated; the seed as its 64-bit pattern, as the hash takes it. With
        `centre: entry` (SIM-6) a tenth value, True (refine_entry); the default's tuple is what it was."""
        out = (self.w2, self.gamma2, self.K0, self.seed & 0xFFFFFFFFFFFFFFFF, self.patch, self.refine, self.floor_db,
               self.bin, self.max_pairs)
        return out + (True,) if self.centre == "entry" else out

    def entry_point(self, source, point) -> tuple:
        """(x, y) of the ping's Snell entry point of `point` from `source`: the least-time crossing of the interface
        (`propagation.snell_crossing`, NumPy; the C++ twin `rough_entry_point` calls paths.cpp `snell_crossing`)."""
        from .propagation import snell_crossing
        _, cross = snell_crossing(np.asarray(source, dtype=float), np.asarray(point, dtype=float)[None], self.c_w,
                                  self.c_s, self.interface_z, engine="numpy")
        return float(cross[0, 0]), float(cross[0, 1])

    def point_rays(self, source, point, engine: str | None = "self"):
        """(delay [B], amplitude [B] complex, launch [B, 3], arrival [B, 3]) of the delay bins for one point. `engine`:
        the object's own (`self.engine`, "numpy" unless given) by default; "cpp" runs `sim_rough_point_rays` (C++,
        libs/sim/src/penetration.cpp `rough_point_rays`) through sim/engine.py `call`."""
        source, point = np.asarray(source, dtype=float), np.asarray(point, dtype=float)
        engine = self.engine if engine == "self" else engine
        if engine != "numpy" and _use_cpp(engine):
            att = self.delta * (40.0 * np.pi * np.log10(np.e))
            t, a, lau, arr = _call("sim_rough_point_rays", self.c_w, self.interface_z,
                                   (self.c_s, self.a_rho, att, 1.0), self.frequency, tuple(source), tuple(point),
                                   self.cpp_args())
            return np.asarray(t), np.asarray(a), np.asarray(lau), np.asarray(arr)
        depth = point[2] - self.interface_z
        radius = _sediment_radius(depth, self.k_loss, self.floor_db)
        entry = self.entry_point(source, point) if self.centre == "entry" else None
        level, i, j, cx, cy, side = quadtree_cells(point[0], point[1], radius, self.patch, self.refine, entry=entry)
        K_i, K_s, p_i, L, r_i = _patch_geometry(cx, cy, self.interface_z, point, self.k_w, self.nu, source=source)
        sig = sigma_wp(K_s, K_i, self.k_w, self.a_rho, self.nu, self.delta, self.w2, self.gamma2, self.K0)
        amp = (patch_coefficients(self.seed, level, i, j) * np.sqrt(sig * side**2) * np.exp(-self.k_loss * L)
               * p_i / L / np.sqrt(self.a_rho))
        t = r_i / self.c_w + L / self.c_s
        cell = np.stack([cx, cy, np.full_like(cx, self.interface_z)], axis=1)
        launch = (cell - source) / r_i[:, None]
        arrival = (point - cell) / L[:, None]
        key = np.floor(t / self.bin).astype(np.int64)
        bins, inv = np.unique(key, return_inverse=True)
        w = np.abs(amp) ** 2
        wsum = np.bincount(inv, weights=w, minlength=bins.size)
        wsafe = np.where(wsum > 0, wsum, 1.0)
        t_b = np.where(wsum > 0, np.bincount(inv, weights=w * t, minlength=bins.size) / wsafe,
                       np.bincount(inv, weights=t, minlength=bins.size) / np.bincount(inv, minlength=bins.size))
        # a bin of zero amplitude (w2 = 0) keeps the plain mean delay
        omega = 2.0 * np.pi * self.frequency
        ph = amp * np.exp(-1j * omega * (t - t_b[inv]))
        a_b = np.bincount(inv, weights=ph.real, minlength=bins.size) + 1j * np.bincount(inv, weights=ph.imag, minlength=bins.size)

        wt = np.where(wsum[inv] > 0, w, 1.0)          # a bin of zero amplitude (w2 = 0): plain means

        def mean_dir(v):
            m = np.stack([np.bincount(inv, weights=wt * v[:, c], minlength=bins.size) for c in range(3)], axis=1)
            return m / np.linalg.norm(m, axis=1)[:, None]
        return t_b, a_b, mean_dir(launch), mean_dir(arrival)


def roughness_from_config(roughness: dict) -> dict:
    """{w2, gamma2, K0, ...} of a `roughness:` block: w2 and gamma2 given, or from `sediment: name` of
    configs/sediments.yaml (w2 in m^(4 - gamma2)); K0 (1/m, the von Karman cutoff (D.7); 0 for the power law) must
    be stated: none is assumed."""
    import difflib
    for key in roughness:
        if key not in ROUGHNESS_KEYS:
            near = difflib.get_close_matches(str(key), ROUGHNESS_KEYS, n=1)
            raise ValueError(f"sediment: roughness.{key} unknown" + (f"; did you mean {near[0]!r}?" if near else
                                                                       f" (known: {', '.join(ROUGHNESS_KEYS)})"))
    out = {k: v for k, v in roughness.items() if k not in ("sediment", "sediment_file")}
    if "sediment" in roughness:
        par = bottom_model.sediment(roughness["sediment"], roughness.get("sediment_file"))
        for k in ("w2", "gamma2"):
            if k in out and float(out[k]) != float(par[k]):
                raise ValueError(f"sediment: roughness.{k} {out[k]!r} differs from sediment {roughness['sediment']!r}'s "
                                 f"{par[k]!r}; give one")
            out[k] = par[k]
    for k in ("w2", "gamma2", "K0"):
        if out.get(k) is None:
            raise ValueError(f"sediment: roughness.{k} is needed for penetration: rough"
                             + (" (1/m, the von Karman cutoff of (D.7); 0 for a pure power law)" if k == "K0" else
                                " (or roughness.sediment: a name in configs/sediments.yaml)") + "; there is no default")
    w2, gamma2, K0 = float(out["w2"]), float(out["gamma2"]), float(out["K0"])
    if not (w2 >= 0.0 and 2.0 < gamma2 < 4.0 and K0 >= 0.0):
        raise ValueError(f"sediment: roughness w2 {w2!r} (>= 0, m^(4 - gamma2)), gamma2 {gamma2!r} (2 < gamma2 < 4), "
                         f"K0 {K0!r} (>= 0, 1/m)")
    for k in ("patch", "refine", "bin"):
        if k in out and not float(out[k]) > 0.0:
            raise ValueError(f"sediment: roughness.{k} must be > 0")
    if "floor_db" in out and not float(out["floor_db"]) > 0.0:
        raise ValueError("sediment: roughness.floor_db must be > 0 dB")
    if "max_pairs" in out:
        m = out["max_pairs"]
        if isinstance(m, bool) or not isinstance(m, (int, float, np.integer, np.floating)) or not np.isfinite(float(m)) \
                or float(m) != int(m) or int(m) < 1:
            raise ValueError(f"sediment: roughness.max_pairs {m!r}: a whole number >= 1 (ray pairs an echo; default {DEFAULT_MAX_PAIRS})")
    res = {"w2": w2, "gamma2": gamma2, "K0": K0, "seed": int(out.get("seed", 0))}
    for k in ("patch", "refine", "floor_db", "bin"):
        if k in out:
            res[k] = float(out[k])
    if "max_pairs" in out:
        res["max_pairs"] = int(out["max_pairs"])
    if "centre" in out:
        if out["centre"] not in CENTRES:
            raise ValueError(f"sediment: roughness.centre {out['centre']!r}: one of {', '.join(CENTRES)} (where the quadtree "
                             f"refines: the point's projection, or that and each ping's Snell entry point)")
        res["centre"] = str(out["centre"])
    return res


# --- Elastic P/SV transmission across a flat water-elastic interface (sonar-hpzg) ----------------------------------

def _check_elastic_args(c_water: float, speed: float, density: float, attenuation: float, water_density: float,
                        shear_speed: float, shear_attenuation: float) -> float:
    vals = (c_water, speed, density, attenuation, water_density, shear_speed, shear_attenuation)
    if not all(np.isfinite(float(v)) for v in vals) or not (c_water > 0.0 and speed > 0.0 and density > 0.0 and water_density > 0.0):
        raise ValueError("elastic_transmission: c_water, speed, density and water_density must be finite and > 0")
    if not (attenuation >= 0.0 and shear_speed >= 0.0 and shear_attenuation >= 0.0):
        raise ValueError("elastic_transmission: attenuation, shear_speed and shear_attenuation must be >= 0")
    return float(density) / float(water_density)


def elastic_p_transmission(grazing, c_water: float, speed: float, density: float, attenuation: float = 0.0,
                           water_density: float = 1.0, shear_speed: float = 0.0, shear_attenuation: float = 0.0,
                           convention: str = "exp_plus_iwt"):
    """Compressional P-wave pressure/dilatation transmission coefficient W_pp(theta) = a_rho V_wp^pot(theta) across a
    flat water-elastic interface (Jackson & Richardson 2007, Eq. 9.41 `confirmed`, after Brekhovskikh & Godin 1990 `via
    secondary`; Brekhovskikh & Lysanov 2003, Sec. 4.2 `via secondary`; rationalised form `ours`):

        W_pp(theta) = -2 m sin(g) cos(2 theta_t) s / [m sin(g) (cos^2(2 theta_t) s + sin^2(2 theta_t) p) + p s],

    with m = density / water_density, p = sqrt((c_w / c_p)^2 - cos^2 g), s = sqrt((c_w / c_t)^2 - cos^2 g) on the
    decaying branch Im >= 0 in exp(-i omega t), and cos(2 theta_t) = 2 cos^2 g / (c_w / c_t)^2 - 1. Reduces
    identically to `propagation.fluid_transmission` (1 + R_fluid, J&R 8.47/8.55 `confirmed`) when `shear_speed == 0` or
    at normal incidence (g = pi/2), and lowers transmitted P-wave amplitude when shear conversion steals energy.
    Conjugated into exp(+i omega t) by default (`convention="exp_plus_iwt"`, D-272).
    C++ twin: `core.elastic_p_transmission`."""
    from .propagation import _check_reflection_phase
    _check_reflection_phase(convention, "elastic_p_transmission: convention")
    m = _check_elastic_args(c_water, speed, density, attenuation, water_density, shear_speed, shear_attenuation)
    g = np.asarray(grazing, dtype=float)
    cg, sg = np.cos(g), np.sin(g)
    db_fac = 40.0 * np.pi * np.log10(np.e)
    delta = float(attenuation) / db_fac
    c_b = float(speed) / (1.0 + 1j * delta)
    n = float(c_water) / c_b
    p = _branch(np.sqrt(n * n - cg * cg + 0j))
    ms = m * sg
    if float(shear_speed) == 0.0:
        w = 1.0 + (ms - p) / (ms + p)
        return w if convention == "legacy_d36" else np.conj(w)
    delta_t = float(shear_attenuation) / db_fac
    cw_f, cs_f = float(c_water), float(shear_speed)
    n_t = complex(cw_f / cs_f, (cw_f * delta_t) / cs_f)
    s = _branch(np.sqrt(n_t * n_t - cg * cg + 0j))
    cos2t = 2.0 * cg * cg / (n_t * n_t) - 1.0
    c2t_sq = cos2t * cos2t
    denom = ms * (c2t_sq * s + (1.0 - c2t_sq) * p) + p * s
    w = ((-2.0 * ms) * (cos2t * s)) / denom
    return w if convention == "legacy_d36" else np.conj(w)


def elastic_sv_transmission(grazing, c_water: float, speed: float, density: float, attenuation: float = 0.0,
                            water_density: float = 1.0, shear_speed: float = 0.0, shear_attenuation: float = 0.0,
                            convention: str = "exp_plus_iwt"):
    """Vertically polarised SV shear-wave scaled potential transmission coefficient W_ps(theta) = a_rho V_wt^pot(theta)
    across a flat water-elastic interface (Jackson & Richardson 2007, Eq. 9.42 `confirmed`; Brekhovskikh & Lysanov 2003,
    Sec. 4.2 `via secondary`; rationalised form `ours`). Zero when `shear_speed == 0`.
    C++ twin: `core.elastic_sv_transmission`."""
    from .propagation import _check_reflection_phase
    _check_reflection_phase(convention, "elastic_sv_transmission: convention")
    m = _check_elastic_args(c_water, speed, density, attenuation, water_density, shear_speed, shear_attenuation)
    g = np.asarray(grazing, dtype=float)
    if float(shear_speed) == 0.0:
        return np.zeros(g.shape, dtype=np.complex128)
    cg, sg = np.cos(g), np.sin(g)
    db_fac = 40.0 * np.pi * np.log10(np.e)
    delta = float(attenuation) / db_fac
    c_b = float(speed) / (1.0 + 1j * delta)
    n = float(c_water) / c_b
    p = _branch(np.sqrt(n * n - cg * cg + 0j))
    ms = m * sg
    delta_t = float(shear_attenuation) / db_fac
    cw_f, cs_f = float(c_water), float(shear_speed)
    n_t = complex(cw_f / cs_f, (cw_f * delta_t) / cs_f)
    s = _branch(np.sqrt(n_t * n_t - cg * cg + 0j))
    nt_sq = n_t * n_t
    cos2t = 2.0 * cg * cg / nt_sq - 1.0
    c2t_sq = cos2t * cos2t
    denom = ms * (c2t_sq * s + (1.0 - c2t_sq) * p) + p * s
    w = (((-4.0 * ms * cg) * (p * s)) / nt_sq) / denom
    return w if convention == "legacy_d36" else np.conj(w)


def elastic_transmitted_fluxes(grazing, c_water: float, speed: float, density: float, attenuation: float = 0.0,
                               water_density: float = 1.0, shear_speed: float = 0.0, shear_attenuation: float = 0.0):
    """(reflected_flux, p_flux, sv_flux) per unit incident water vertical energy flux across a flat water-elastic
    interface. In the lossless limit (`attenuation == 0`, `shear_attenuation == 0`), their sum equals 1 for all
    grazing angles in (0, pi/2]."""
    from .propagation import rayleigh_reflection
    m = _check_elastic_args(c_water, speed, density, attenuation, water_density, shear_speed, shear_attenuation)
    g = np.asarray(grazing, dtype=float)
    cg, sg = np.cos(g), np.sin(g)
    db_fac = 40.0 * np.pi * np.log10(np.e)
    delta = float(attenuation) / db_fac
    n = float(c_water) / (float(speed) / (1.0 + 1j * delta))
    p = _branch(np.sqrt(n * n - cg * cg + 0j))
    r = rayleigh_reflection(g, c_water, speed, density, attenuation, water_density, shear_speed, shear_attenuation,
                            convention="legacy_d36")
    w_pp = elastic_p_transmission(g, c_water, speed, density, attenuation, water_density, shear_speed,
                                  shear_attenuation, convention="legacy_d36")
    w_ps = elastic_sv_transmission(g, c_water, speed, density, attenuation, water_density, shear_speed,
                                   shear_attenuation, convention="legacy_d36")
    ms_safe = np.maximum(m * sg, 1e-300)
    f_p = np.where(sg > 0.0, (p.real / ms_safe) * np.abs(w_pp) ** 2, 0.0)
    if float(shear_speed) == 0.0:
        f_s = np.zeros_like(f_p)
    else:
        delta_t = float(shear_attenuation) / db_fac
        n_t = float(c_water) * (1.0 + 1j * delta_t) / float(shear_speed)
        s = _branch(np.sqrt(n_t * n_t - cg * cg + 0j))
        f_s = np.where(sg > 0.0, (s.real / ms_safe) * np.abs(w_ps) ** 2, 0.0)
    return np.abs(r) ** 2, f_p, f_s
