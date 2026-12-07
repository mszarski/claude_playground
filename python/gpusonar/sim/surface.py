"""Sea-surface models that depend on the wind: bubble loss per bounce and backscattering strength.

Substitutes, from the open literature, for what SST takes from the limited-distribution
APL-UW handbook (TR 9407), which was not read. Two things are here.

1. Bubble loss per surface bounce (`bubble_loss_db`), from the Hall-Novarini background
   bubble population and resonant-bubble extinction.

   Population (opened: Nennouche, Khalighi, Dowhuszko and Merad, arXiv:2603.23727v2, 2026,
   eqs. (20)-(23), who take it from Keiffer, Novarini and Norton, JASA 97, 227-234, 1995): bubbles per unit volume and unit radius

       n(r, z) = 1.6e10 G(r, z) (U10 / 13)^3 exp(-z / L(U10))                  [m^-4]
       L = 0.4 m for U10 <= 7.5 m/s, else 0.4 + 0.115 (U10 - 7.5) m
       G = (r_ref / r)^4 for r_min <= r <= r_ref,  (r_ref / r)^kappa for r_ref < r <= r_max
       kappa = 4.37 + (z / 2.55)^2,   r_ref = 54.4e-6 + 1.984e-6 z  m
       r_min = 10 micrometres, r_max = 1 mm

   with r and z in metres and U10 the wind at 10 m in m/s. (The source does not print the unit
   of n; m^-4 is the unit that makes its eqs. (19) and (24), a bubble count per m^3 from
   radii in metres, consistent.)

   Extinction (our derivation; the standard resonant-bubble approximation). A bubble of radius
   a much smaller than the wavelength is a damped oscillator with resonance at the Minnaert
   frequency, f_R = sqrt(3 g P / rho) / (2 pi a), g = 1.4 the ratio of specific heats of air
   and P = P_atm + rho g_0 z the static pressure. Its scattering cross section is
   4 pi a^2 / ((f_R^2 / f^2 - 1)^2 + d^2) and its extinction cross section is that times
   d / (k a), because of the total damping d only the part k a is re-radiation. If n varies
   little across the resonance, integrating over radius gives an extinction coefficient that
   does not depend on d:

       beta(z) = 2 pi^2 a_R^2 n(a_R, z) / k    [1/m, intensity],  a_R the resonant radius.

   A surface bounce at grazing angle t crosses the layer twice along a straight path:

       loss = (10 / ln 10) * 2 / sin(t) * integral_0^inf beta(z) dz    [dB].

   Not included: bubbles off resonance, refraction by the bubbly layer (it bends rays towards
   the normal, so the loss at small grazing angles is overstated; the angle is floored at
   `MIN_GRAZING`), plumes under breaking waves, multiple scattering. Valid range: resonant
   radius inside the population's 10 micrometres to 1 mm, i.e. about 3.3 to 330 kHz; outside
   it the loss is zero and a warning is raised. The source gives no wind-speed range; the law
   is a cubic in U10 and is used here up to `MAX_WIND` with a warning above.

   How far to trust it. Keiffer et al. built the population for "the low to moderate frequency
   range" (their title). `tools/boundary_models_study.py` compares the loss with the law that
   the BSD library arlpy implements (`arlpy.uwa.bubble_surface_loss`, "APL model (1994)"; its
   formula was not read or copied here, only called as an oracle): at 10 m/s and 10 degrees
   ours is about 2.3 times the oracle's dB at 10 kHz, 4.4 times at 30 kHz and 7.5 times at
   100 kHz. So this law grows too fast with frequency; a warning is raised above
   `TRUSTED_BUBBLE_FREQUENCY`. Use a measured table where one exists.

   The derivation was re-checked step by step (tests/python/test_bubble_layer.py; PHYSICS_NOTES
   Sec. 20) and is not where the gap comes from. The unit of n is m^-4 (the source's own count
   of 4.7e7 bubbles per m^3 at 13 m/s, its eq. 24 and Fig. 9, needs it); the population's air
   fraction at 2 m in a 10.5 m/s wind, 0.76e-7, agrees with an independent quote of 1e-7; the
   radii in play (33 to 330 micrometres for 100 to 10 kHz) are inside the 10 micrometre to
   1 mm range; and integrating the full damped response of every radius (`bubble_layer_medium`)
   gives 20 to 45 % MORE extinction than the resonant approximation, not less. What a pure
   extinction law leaves out is physical: refraction in the layer, and the sound the bubbles
   scatter back when the layer is opaque. Both are in the two further models below
   (`hall_novarini_layer`, `hall_novarini_screened`); the difference from the handbook law
   that remains (2 to 3 times its dB at 10 to 30 kHz) is a disagreement between this
   population with linear bubble acoustics and a law fitted to measurements at sea, most
   likely the patchiness of real bubble clouds, which no opened source lets us quantify.

2. Surface backscattering strength at high frequency (`kraus_surface_db`), an empirical
   formula in wind speed, frequency and grazing angle (opened: Morency and Stilwell,
   arXiv:2210.06535, 2022, Sec. II-F, quoting D. Kraus, "Fundamentals of ocean acoustics", lecture
   notes, Hochschule Bremen):

       SS = 10 log10( 10^-5.05 (1 + v)^2 (f + 0.1)^(v / 150) tan^b(t) )
       b  = 4 (v + 2) / (v + 1) + (2.5 (f + 0.1)^(-1/3) - 4) cos^(1/8)(t)

   v the wind speed in knots, f in kHz, t the grazing angle. The opened source states no
   range of validity; it uses the formula in a forward-looking sonar simulator.
   Treat it as an alternative to Chapman-Harris above about 10 kHz and check it against
   data for the site. A warning is raised below `KRAUS_MIN_FREQUENCY`, where Chapman-Harris
   is the fitted law. tan^b diverges at normal incidence, so above `KRAUS_MAX_GRAZING` the
   value at that angle is held (our guard, not part of the formula).

The same source gives an empirical bottom law by bottom type (`searay_bottom_db`), kept here
with the surface law it came with:

       SB = 10 log10( 3.03 b f^(3.2 - 0.8 bt) 10^(2.8 bt - 12) + 10^-4.42 )
       b  = g (sin t + 0.19)^(bt cos^16 t),   g = 1 + 125 exp(-2.64 (bt - 1.75)^2 - (50 / bt) cot^2 t)

   bt = 1 mud, 2 sand, 3 gravel, 4 rock; f in kHz.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from ..acoustics import NOMINAL_SOUND_SPEED

from ..acoustics import KNOTS_PER_MS

R_MIN, R_MAX = 10.0e-6, 1.0e-3          # m, radii covered by the Hall-Novarini population
MIN_GRAZING = np.radians(2.0)           # floor on the grazing angle in the slant-path factor
MAX_WIND = 20.0                         # m/s, warn above (no range is given in the opened source)
KRAUS_MIN_FREQUENCY = 10.0e3            # Hz, warn below
KRAUS_MAX_GRAZING = np.radians(60.0)    # the tan^b form diverges at normal incidence: held constant above (our guard)
TRUSTED_BUBBLE_FREQUENCY = 10.0e3       # Hz, warn above: see `bubble_loss_db`
ATMOSPHERE, WATER_DENSITY, GRAVITY, AIR_GAMMA = 101325.0, 1025.0, 9.81, 1.4
BOTTOM_TYPES = {"mud": 1.0, "sand": 2.0, "gravel": 3.0, "rock": 4.0}


def hall_novarini_density(radius, depth, wind_speed: float):
    """Bubbles per m^3 per metre of radius at `depth` (m) for a 10 m wind speed (m/s)."""
    r, z = np.broadcast_arrays(np.asarray(radius, dtype=float), np.asarray(depth, dtype=float))
    u = max(float(wind_speed), 0.0)
    scale = 0.4 if u <= 7.5 else 0.4 + 0.115 * (u - 7.5)
    r_ref = 54.4e-6 + 1.984e-6 * z
    kappa = 4.37 + (z / 2.55) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(r <= r_ref, (r_ref / r) ** 4, (r_ref / r) ** kappa)
    inside = (r >= R_MIN) & (r <= R_MAX) & (z >= 0.0)
    return np.where(inside, 1.6e10 * g * (u / 13.0) ** 3 * np.exp(-np.maximum(z, 0.0) / scale), 0.0)


def resonant_radius(frequency: float, depth=0.0):
    """Radius (m) of the air bubble resonant at `frequency` (Hz) at `depth` (m): Minnaert."""
    pressure = ATMOSPHERE + WATER_DENSITY * GRAVITY * np.asarray(depth, dtype=float)
    return np.sqrt(3.0 * AIR_GAMMA * pressure / WATER_DENSITY) / (2.0 * np.pi * float(frequency))


def bubble_extinction(frequency: float, depth, wind_speed: float, sound_speed: float = NOMINAL_SOUND_SPEED):
    """Extinction coefficient of the bubble layer, 1/m of intensity, at `depth`."""
    k = 2.0 * np.pi * float(frequency) / float(sound_speed)
    a = resonant_radius(frequency, depth)
    return 2.0 * np.pi**2 * a**2 * hall_novarini_density(a, depth, wind_speed) / k


def bubble_layer_depth_integral(frequency: float, wind_speed: float, sound_speed: float = NOMINAL_SOUND_SPEED) -> float:
    """Integral of the extinction coefficient over depth (one vertical crossing, nepers of intensity)."""
    u = max(float(wind_speed), 0.0)
    scale = 0.4 if u <= 7.5 else 0.4 + 0.115 * (u - 7.5)
    z = np.linspace(0.0, 30.0 * scale, 6001)
    return float(np.trapezoid(bubble_extinction(frequency, z, u, sound_speed), z))


def bubble_loss_db(grazing, wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED):
    """Energy lost to near-surface bubbles at one surface bounce, dB (positive), at grazing
    angles in radians. Hall-Novarini population with resonant extinction (module docstring)."""
    a0 = float(resonant_radius(frequency, 0.0))
    if not R_MIN <= a0 <= R_MAX:
        warnings.warn(f"bubble_loss_db: the bubble resonant at {frequency:.0f} Hz ({a0 * 1e6:.0f} um) is outside the "
                      f"Hall-Novarini population ({R_MIN * 1e6:.0f}-{R_MAX * 1e6:.0f} um); the loss is taken as zero", stacklevel=2)
    if float(wind_speed) > MAX_WIND:
        warnings.warn(f"bubble_loss_db: wind speed {wind_speed} m/s is above {MAX_WIND} m/s; the cubic wind law is "
                      "an extrapolation there", stacklevel=2)
    if float(frequency) > TRUSTED_BUBBLE_FREQUENCY and float(wind_speed) > 0.0:
        warnings.warn(f"bubble_loss_db: above {TRUSTED_BUBBLE_FREQUENCY / 1e3:.0f} kHz this law rests on the small-radius end of "
                      "a population fitted for low to moderate frequencies and is probably too high (several times "
                      "the dB of the handbook law that arlpy implements); treat it as an upper estimate", stacklevel=2)
    g = np.maximum(np.asarray(grazing, dtype=float), MIN_GRAZING)
    return (10.0 / math.log(10.0)) * 2.0 * bubble_layer_depth_integral(frequency, wind_speed, sound_speed) / np.sin(g)


# --- The bubble layer as an effective medium (models `hall_novarini_layer`, `hall_novarini_screened`).
#
# Opened: Beelen, Nijhof, de Jong, van Wijngaarden and Krug, "Bubble curtains for noise
# mitigation: one vs. two", arXiv:2410.14415v1 (2024), eqs. (6)-(9), who print the model of
# Commander and Prosperetti (JASA 85, 1989; not opened) with these constants:
#
#     c^2 / c_m^2 = 1 + 4 pi c^2 integral a n(a) / (w0^2 - w^2 + 2 i b w) da                  (6)
#     w0^2 = p0 / (rho a^2) (Re Phi - 2 s / (a p0))                                          (7)
#     b    = 2 mu / (rho a^2) + p0 / (2 rho a^2 w) Im Phi + w^2 a / (2 c)                    (8)
#     Phi  = 3 g / (1 - 3 i (g - 1) x (sqrt(i / x) coth sqrt(i / x) - 1))                    (9)
#
# p0 = p_inf + 2 s / a, s = 72.8 mN/m, mu = 1 mPa s, g = 1.4, thermal diffusivity of air
# D = 18.46e-6 m^2/s; the three terms of b are viscous, thermal and radiation damping. The
# source prints "x = D / (w a)"; x must be a pure number (it sits under a square root beside i),
# so x = D / (w a^2) is used: a misprint in the source, and the only reading with the right
# limits (Phi -> 3 g for large bubbles, adiabatic; Phi -> 3 for small ones, isothermal: tested).
WATER_VISCOSITY, SURFACE_TENSION, AIR_DIFFUSIVITY = 1.0e-3, 72.8e-3, 18.46e-6


def bubble_oscillator(radius, frequency: float, depth=0.0, sound_speed: float = NOMINAL_SOUND_SPEED):
    """(w0^2, b): squared natural angular frequency and damping coefficient (1/s) of an air
    bubble of `radius` (m) at `depth` (m) driven at `frequency` (Hz); eqs. (7)-(9) above."""
    a = np.asarray(radius, dtype=float)
    w = 2.0 * np.pi * float(frequency)
    p0 = ATMOSPHERE + WATER_DENSITY * GRAVITY * np.asarray(depth, dtype=float) + 2.0 * SURFACE_TENSION / a
    x = AIR_DIFFUSIVITY / (w * a * a)
    root = np.sqrt(1j / x)
    phi = 3.0 * AIR_GAMMA / (1.0 - 3.0j * (AIR_GAMMA - 1.0) * x * (root / np.tanh(root) - 1.0))
    w0_sq = p0 / (WATER_DENSITY * a * a) * (phi.real - 2.0 * SURFACE_TENSION / (a * p0))
    b = (2.0 * WATER_VISCOSITY / (WATER_DENSITY * a * a) + p0 / (2.0 * WATER_DENSITY * a * a * w) * phi.imag
         + w * w * a / (2.0 * sound_speed))
    return w0_sq, b


def bubble_layer_medium(frequency: float, depth, wind_speed: float, sound_speed: float = NOMINAL_SOUND_SPEED, n_radius: int = 1600):
    """The Hall-Novarini layer as an effective medium at `depth` (array, m): a dict with
    `extinction` and `scattering` (1/m of intensity) and `phase_speed` (m/s).

    Every bubble radius of the population is integrated with its full damped response, eq. (6);
    nothing is assumed about resonance. extinction = 2 |Im k_m|; scattering is the integral
    of 4 pi |f|^2 n with f = a w^2 / (w0^2 - w^2 + 2 i b w), the bubble's scattering amplitude
    in eq. (6) (the two are tied by the optical theorem: their ratio at one radius is the
    radiation part of b over b)."""
    z = np.atleast_1d(np.asarray(depth, dtype=float))
    w = 2.0 * np.pi * float(frequency)
    k = w / float(sound_speed)
    a = np.geomspace(R_MIN, R_MAX, int(n_radius))
    w0_sq, b = bubble_oscillator(a[None, :], frequency, z[:, None], sound_speed)
    n = hall_novarini_density(a[None, :], z[:, None], wind_speed)
    f = a[None, :] * w * w / (w0_sq - w * w + 2.0j * b * w)
    km = k * np.sqrt(1.0 + 4.0 * np.pi / (k * k) * np.trapezoid(f * n, a, axis=1))
    return {"extinction": 2.0 * np.abs(km.imag), "scattering": 4.0 * np.pi * np.trapezoid(np.abs(f) ** 2 * n, a, axis=1),
            "phase_speed": w / km.real}


def _layer_profile(frequency: float, wind_speed: float, sound_speed: float, n_depth: int = 240):
    u = max(float(wind_speed), 0.0)
    scale = 0.4 if u <= 7.5 else 0.4 + 0.115 * (u - 7.5)
    z = np.linspace(0.0, 14.0 * scale, n_depth)
    return z, bubble_layer_medium(frequency, z, u, sound_speed)


def bubble_layer_loss_db(grazing, wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED, screened: bool = False):
    """Loss in dB at one surface bounce through the Hall-Novarini layer treated as an
    effective medium (model `hall_novarini_layer`; with `screened`, `hall_novarini_screened`).

    Differences from `bubble_loss_db`, each from first principles:
      - extinction from the full damped response of every radius (`bubble_layer_medium`),
        not the resonant approximation, so the population's edges do not switch the loss off;
      - the ray is refracted in the layer: Snell's law with the layer's phase speed,
        cos t(z) = cos t0 c_m(z) / c, replaces the straight path and the 2 degree floor. Where
        bubbles below resonance dominate the layer is slow and the ray steepens (a shorter
        path); a ray that would turn below the surface (a fast layer, shallow angle) is
        integrated to its turning depth only;
      - `screened`: an optically thick layer is not a hole. Of the energy it removes from the
        path, the bubbles scatter back into the water the single-scattering albedo of a deep
        layer of isotropic scatterers, A = (w/2) (1 - m ln(1 + 1/m)), m = sin t0, w the
        layer's ratio of scattering to extinction (the single-scattering result of radiative
        transfer for a half-space, derived in PHYSICS_NOTES Sec. 20). The energy left is
        exp(-T) + A (1 - exp(-T)). This is an upper bound on what comes back near the
        specular path: A counts all directions.
    """
    z, medium = _layer_profile(frequency, wind_speed, sound_speed)
    g = np.asarray(grazing, dtype=float)
    cos0 = np.cos(g).reshape(-1, 1)
    arg = 1.0 - (cos0 * medium["phase_speed"][None, :] / float(sound_speed)) ** 2            # sin^2 of the local grazing angle
    # From below (the last depth) up to the surface, or to the first depth where the ray turns.
    alive = np.cumprod((arg > 0.0)[:, ::-1], axis=1)[:, ::-1].astype(bool)
    root = np.sqrt(np.where(alive, np.maximum(arg, 0.0), 0.0))
    beta = medium["extinction"]
    # A depth step with sin^2 linear across it: dz * 2 / (s1 + s2), finite at a turning point.
    denom = np.maximum(root[:, 1:] + root[:, :-1], 1e-12)
    steps = 0.5 * (beta[None, 1:] + beta[None, :-1]) * np.diff(z)[None, :] * 2.0 / denom
    tau = 2.0 * np.sum(np.where(alive[:, 1:], steps, 0.0), axis=1)
    kept = np.exp(-tau)
    if screened:
        total = float(np.trapezoid(beta, z))
        albedo = float(np.trapezoid(medium["scattering"], z)) / total if total > 0.0 else 0.0
        m = np.maximum(np.sin(g).ravel(), 1e-9)
        kept = kept + 0.5 * albedo * (1.0 - m * np.log1p(1.0 / m)) * (1.0 - kept)
    out = -10.0 * np.log10(np.maximum(kept, 1e-300))
    return out.reshape(g.shape) if g.ndim else float(out[0])


def bubble_screened_loss_db(grazing, wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED):
    """`bubble_layer_loss_db` with the scattered return of an opaque layer (model `hall_novarini_screened`)."""
    return bubble_layer_loss_db(grazing, wind_speed, frequency, sound_speed, screened=True)


def apl_1994_bubble_loss_db(grazing, wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED):
    """Surface bubble loss per bounce, dB, by the empirical law the owner adopted (model
    `apl_1994`, the recommended one):

        loss = 1.26e-3 / sin(t) * U^1.57 * f^0.85                       U >= 6 m/s
        loss = (the value at 6 m/s) * exp(1.2 (U - 6))                  U <  6 m/s

    t the grazing angle, U the wind speed at 10 m in m/s, f in kHz.

    Source: the formula was read in arlpy 1.9.3 (`arlpy.uwa.bubble_surface_loss`; BSD
    3-clause, Copyright (c) 2016-2020 Acoustic Research Laboratory), whose docstring says
    "computed based on APL model (1994)", and in the same authors' UnderwaterAcoustics.jl
    (`surface_reflection_coef`, MIT licence, commit 7b9c47e), which cites "APL-UW Technical
    Report 9407 II-21". TR 9407 itself was not read. This is our own code for that formula:
    arlpy takes the angle from the vertical and returns an amplitude factor; here the angle is
    grazing and the result is dB of energy. Neither source states a range of frequency, wind
    speed or angle, and neither caps the loss; 1 / sin(t) diverges at grazing incidence, so the
    angle is floored at `MIN_GRAZING` (our guard) and a warning is raised above `MAX_WIND`.
    `sound_speed` is not used.
    """
    u = max(float(wind_speed), 0.0)
    if u > MAX_WIND:
        warnings.warn(f"apl_1994 bubble loss: wind speed {wind_speed} m/s is above {MAX_WIND} m/s; the sources "
                      "state no range and the power law is an extrapolation there", stacklevel=2)
    f = float(frequency) / 1e3
    base = 1.26e-3 * max(u, 6.0) ** 1.57 * f**0.85
    if u < 6.0:
        base = 1.26e-3 * 6.0**1.57 * f**0.85 * math.exp(1.2 * (u - 6.0))
    return base / np.sin(np.maximum(np.asarray(grazing, dtype=float), MIN_GRAZING))


BUBBLE_LOSS_MODELS = {"hall_novarini": bubble_loss_db, "hall_novarini_layer": bubble_layer_loss_db,
                      "hall_novarini_screened": bubble_screened_loss_db, "apl_1994": apl_1994_bubble_loss_db}


def bubble_loss_table(model: str, wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED):
    """(grazing angles in radians, loss in dB) for a named wind-speed law, for interpolation."""
    try:
        fn = BUBBLE_LOSS_MODELS[model]
    except KeyError as e:
        raise ValueError(f"unknown bubble loss model {model!r}; one of {sorted(BUBBLE_LOSS_MODELS)}") from e
    grazing = np.radians(np.concatenate([[0.0], np.arange(2.0, 90.5, 1.0)]))
    return grazing, np.asarray(fn(grazing, wind_speed, frequency, sound_speed), dtype=float)


# --- Bistatic pairs (A3, docs/references/CONFORMANCE.md Sec. 1.1) ----------------------------------
#
# The laws below are backscattering laws: a strength at one grazing angle. The reverberation code
# asks for sigma(g_in, g_out), also for one transmitter and receiver, since a pair of paths (one
# direct, one bottom-bounced) meets the boundary at two angles. TR 0702 Sec. 6.4.2 (printed): a
# monostatic model is made bistatic by the geometric mean of the two backscattering strengths,
# sigma(g_in, g_out) = sqrt(sigma(g_in) sigma(g_out)): "geometric_mean", the default since A3.
# "mean_angle", sigma((g_in + g_out) / 2), is the rule before A3. The two agree, bit for bit, when
# g_in = g_out. Of the two the geometric mean is the closer to the one published bistatic surface
# term, Dahl (1999) eq. (13), by 0.3 to 5 dB (neither reproduces it;
# docs/references/surface_bistatic_dahl_1999_mcdaniel_1986.md Sec. 3.2); applied to the facet term's
# bubble attenuation it gives exactly Dahl (1999) eq. (12), exp(-(beta_I / sin t_i + beta_I / sin t_s)).
BISTATIC_RULES = ("geometric_mean", "mean_angle")


def bistatic_strength(monostatic_db, rule: str = "geometric_mean"):
    """The function of (grazing in, grazing out), radians, giving the linear strength of a
    backscattering law `monostatic_db` (a function of grazing returning dB) for a pair of angles,
    by `rule` (comment above): "geometric_mean" (default) or "mean_angle"."""
    if rule == "geometric_mean":
        return lambda g_in, g_out: 10.0 ** ((monostatic_db(np.asarray(g_in, dtype=float))
                                             + monostatic_db(np.asarray(g_out, dtype=float))) / 20.0)
    if rule == "mean_angle":
        return lambda g_in, g_out: 10.0 ** (monostatic_db(0.5 * (np.asarray(g_in, dtype=float)
                                                                 + np.asarray(g_out, dtype=float))) / 10.0)
    raise ValueError(f"unknown bistatic_rule {rule!r}; one of {', '.join(BISTATIC_RULES)}")


def kraus_surface_db(grazing, wind_speed: float, frequency: float):
    """Empirical sea-surface backscattering strength, dB, at grazing angles in radians, wind
    speed in m/s and frequency in Hz (module docstring, item 2)."""
    if float(frequency) < KRAUS_MIN_FREQUENCY:
        warnings.warn(f"kraus_surface_db: {frequency:.0f} Hz is below {KRAUS_MIN_FREQUENCY:.0f} Hz; no range of "
                      "validity is stated in the source, and Chapman-Harris is the fitted law there", stacklevel=2)
    t = np.clip(np.asarray(grazing, dtype=float), 1e-3, KRAUS_MAX_GRAZING)
    v = max(float(wind_speed), 0.0) * KNOTS_PER_MS
    f = float(frequency) / 1e3
    b = 4.0 * (v + 2.0) / (v + 1.0) + (2.5 * (f + 0.1) ** (-1.0 / 3.0) - 4.0) * np.cos(t) ** 0.125
    return 10.0 * (-5.05 + 2.0 * np.log10(1.0 + v) + (v / 150.0) * np.log10(f + 0.1) + b * np.log10(np.tan(t)))


def kraus_surface_strength(wind_speed: float, frequency: float, bistatic_rule: str = "geometric_mean"):
    """`kraus_surface_db` as the function of (grazing in, grazing out) the reverberation code
    takes. A backscattering fit: a pair of angles by `bistatic_rule` (`bistatic_strength`)."""
    return bistatic_strength(lambda g: kraus_surface_db(g, wind_speed, frequency), bistatic_rule)


def searay_bottom_db(grazing, frequency: float, bottom_type):
    """Empirical bottom backscattering strength, dB, by bottom type: "mud", "sand", "gravel",
    "rock" or the number 1 to 4 (module docstring). Frequency in Hz, grazing in radians."""
    bt = float(BOTTOM_TYPES.get(bottom_type, bottom_type)) if isinstance(bottom_type, str) else float(bottom_type)
    if not 1.0 <= bt <= 4.0:
        raise ValueError("bottom type must be mud, sand, gravel, rock or a number from 1 to 4")
    t = np.clip(np.asarray(grazing, dtype=float), 1e-3, 0.5 * np.pi - 1e-6)
    f = float(frequency) / 1e3
    g = 1.0 + 125.0 * np.exp(-2.64 * (bt - 1.75) ** 2 - (50.0 / bt) / np.tan(t) ** 2)
    b = g * (np.sin(t) + 0.19) ** (bt * np.cos(t) ** 16)
    return 10.0 * np.log10(3.03 * b * f ** (3.2 - 0.8 * bt) * 10.0 ** (2.8 * bt - 12.0) + 10.0**-4.42)


LAMBERT_BOUND_ANGLES = np.radians(np.arange(10.0, 45.5, 5.0))
"""Grazing angles at which a diffuse bottom law is compared with the Lambert energy bound
(below the specular lobe the type law has near normal incidence)."""
_warned_above_lambert_bound: set = set()


def searay_excess_over_lambert_bound_db(frequency: float, bottom_type) -> tuple[float, float]:
    """(largest excess in dB, the grazing angle in radians where it occurs) of the type law over
    the backscattering strength of the brightest Lambert surface energy conservation allows,
    10 log10(sin^2(t) / pi) (mu = 1 / pi, -4.97 dB: `bottom.LAMBERT_MAX_MU_DB`), over 10 to 45
    degrees of grazing. Positive: more than all the incident power scattered diffusely."""
    t = LAMBERT_BOUND_ANGLES
    excess = searay_bottom_db(t, frequency, bottom_type) - 10.0 * np.log10(np.sin(t) ** 2 / np.pi)
    k = int(np.argmax(excess))
    return float(excess[k]), float(t[k])


def searay_bottom_strength(frequency: float, bottom_type, bistatic_rule: str = "geometric_mean"):
    """`searay_bottom_db` as the function of (grazing in, grazing out) the reverberation code
    takes, a pair of angles by `bistatic_rule` (`bistatic_strength`). The law is unchanged; where
    it lies above the Lambert energy bound between 10 and 45 degrees (the `rock` type does at every frequency: -7.2 dB at 20 degrees against -14.3 dB)
    a warning says so, once per bottom type (D-88). For rock the measured Lambert value is in
    `configs/sediments.yaml` (`rock`: mu = -16 dB, range -23 to -10): the reverberation item
    `{boundary_z, sediment: rock}`."""
    if bistatic_rule not in BISTATIC_RULES:
        raise ValueError(f"unknown bistatic_rule {bistatic_rule!r}; one of {', '.join(BISTATIC_RULES)}")
    excess, angle = searay_excess_over_lambert_bound_db(frequency, bottom_type)
    if excess > 0.0 and str(bottom_type) not in _warned_above_lambert_bound:
        _warned_above_lambert_bound.add(str(bottom_type))
        rock = str(bottom_type) in ("rock", "4", "4.0")
        warnings.warn(
            f"searay_bottom type {bottom_type!r} at {float(frequency) / 1e3:g} kHz is {excess:.1f} dB above the largest Lambert "
            f"law energy conservation allows (mu = 1/pi, -5 dB) at {np.degrees(angle):.0f} degrees of grazing"
            + ("; measured rock is mu = -23 to -10 dB: use the reverberation item {boundary_z, sediment: rock} "
               "(mu = -16 dB from configs/sediments.yaml) or give mu_db" if rock else "; give mu_db or a sediment for the site")
            + ". The law is used as printed; this warning is given once per bottom type.", stacklevel=2)
    return bistatic_strength(lambda g: searay_bottom_db(g, frequency, bottom_type), bistatic_rule)


# --- Surface backscattering from the bubble layer and from wave facets (model `bubble_layer`) -----
#
# Opened: Gallaudet, "Shallow water acoustic backscatter and reverberation measurements using a
# 68-kHz cylindrical array", dissertation (2001), public release, https://hdl.handle.net/10945/11015,
# pp. 124-125, eqs. (7)-(12), which summarises the APL-UW surface model (the
# handbook, his ref. 59, was not read) and attributes the bubble term to Crowther (1980) and
# McDaniel and Gorman (1982) as modified by McDaniel (1993). Backscattering strength is
# 10 log10(sigma_r + sigma_b), roughness plus bubbles:
#
#   sigma_b = delta_r sin(t) / (8 pi delta) (1 + 8 b exp(-2 b) - exp(-4 b)),   b = beta_I / sin(t)   (10)
#       delta = 2.55e-2 f^(1/3) the total damping constant, delta_r = 0.0136 the re-radiation
#       damping constant at resonance, t the grazing angle, beta_I "the depth-integrated
#       extinction cross section per unit volume due to scattering and absorption";
#       saturation, b >> 1:  sigma_b = delta_r sin(t) / (8 pi delta)                              (11)
#       sparse layer, b << 1: sigma_b = 1.5 delta_r beta_I / (pi delta)                           (12)
#   sigma_f = sec^4(ti) / (4 pi s^2) exp(-tan^2(ti) / s^2),  ti = 90 deg - t                       (8)
#       near-specular scattering from wave facets (the high-frequency limit of the Kirchhoff
#       approximation for Gaussian, isotropic slopes of mean square s^2), for t above about 70 deg.
#
# The source says the model "agrees well with data collected during winds of 3-15 m/s and for
# frequencies of 12-70 kHz, with an estimated uncertainty of +-5 dB for wind speeds < 8 m/s".
#
# What the source does not print, and what is used here instead (ours, stated per item):
#   - the unit of f in delta. kHz is used: it gives delta = 0.08 at 30 kHz and 0.10 at 68 kHz,
#     the size of the damping of a resonant bubble (the damping of eqs. (7)-(9) above gives
#     0.07 to 0.12 for 10 to 100 kHz: tested), where Hz would give more than 0.5. Confirmed
#     since: Dahl et al., JASA 101, 2583-2595 (1997) [D97], p. 2587, print the same law as
#     2.55e-3 f^(1/3) with f in Hz (Devin 1959), which is ours with f in kHz.
#   - the empirical law for beta_I against wind speed and frequency. beta_I is the optical depth
#     of one vertical crossing of the layer, so a surface bounce loses 2 beta_I / sin(t) nepers
#     of intensity: exactly what the bubble loss laws of this module give. It is taken from one
#     of them (`extinction`): "apl_1994" (beta_I = loss in dB x sin(t) ln(10) / 20, which for
#     that law does not depend on t) or "hall_novarini" (`bubble_layer_depth_integral`); or, the
#     default since A1 (docs/references/CONFORMANCE.md Sec. 1.1; "apl_1994" before), from the
#     published fit of [D97] Table II, "dahl_1997" (`dahl_1997_optical_depth`): a printed fit wins
#     over a secondary's loss law, and [D99]'s independent beta_I <= 0.0012 (30 kHz, about 4 m/s)
#     lies 0.7 dB below it and 5.2 dB below "apl_1994" (surface_bistatic_dahl_1999_mcdaniel_1986.md
#     Sec. 3.2). Whether Table II is the handbook's law is not stated in [D97]; it is one site
#     (North Sea) and one angle (17 degrees).
#   - the small-scale roughness term sigma_sc = G(U10) tan^4(t) (their eq. (9); G is "an empirical
#     function" not printed) and the bubble extinction applied to the roughness terms. They are
#     left out. Below about 30 degrees bubbles dominate at these frequencies and winds, and above
#     about 70 degrees the facets do; between, where the source says sigma_sc is fitted, the
#     model lacks a positive term. That makes it a lower bound on the full published model, NOT
#     on the sea: at 2.6 to 6.4 m/s, 5 to 45 degrees, with `apl_1994` (the default before A1) it lies
#     6 to 12 dB ABOVE every open-ocean data set McDaniel (1993) shows, and 3.4 to 13 dB above
#     Gallaudet's 68 kHz, 3 m/s band means (with `dahl_1997`: -2.2 and +6.9 dB)
#     (docs/references/surface_papers_mcdaniel_dahl.md Sec. 3.3-3.5;
#     tests/python/test_gallaudet_boundaries.py). The omitted term computed from McDaniel's
#     spectrum is at most about 3 dB at 8 m/s and above, so "lower bound" holds at high wind only.
#   - delta_r = 0.0136 is k a at resonance for a bubble near the surface (2 pi f a_R / c with
#     Minnaert's a_R f = 3.26 m Hz gives 0.01366: tested), so it is not a free constant.
#
# Confirmed in print since (docs/references/surface_papers_mcdaniel_dahl.md; held by
# tests/python/test_surface_papers_1997.py): eq. (10) and its limits (11)-(12) are [D97] eqs.
# (17)-(19) and McDaniel, JASA 94, 1905-1922 (1993) [McD93] eqs. (9)-(12) (Crowther 1980);
# delta_r = 0.0136 in both; our saturation level at 17 degrees is within 0.1 dB of [D97] Table I
# (-26.82 / -27.74 / -28.22 dB against -26.9 / -27.8 / -28.3 at 26.5 / 50 / 70 kHz); the facet
# term eq. (8) equals [McD93] eq. (7) with the x-slope variance half our total mean-square
# slope; and beta_I as one vertical crossing is [D97] Sec. VI's convention (two-way loss
# 20 log10(e) beta_I / sin(t) dB).
#
# Where the published forms differ from this one (docs/references/surface_bistatic_dahl_1999_mcdaniel_1986.md;
# docs/references/CONFORMANCE.md):
#   - Dahl, JASA 100, 748-758 (1996), eq. (17), prints the bubble attenuation of a bounce as
#     exp(-2 (beta_I / sin t_i + beta_I / sin t_s)), twice the exponent used here. Dahl, JASA 105,
#     2155-2169 (1999), eq. (12), prints exp(-(beta_I / sin t_i + beta_I / sin t_s)) and says the 1996
#     equation was printed with an error; [D97] Sec. VI agrees. Ours is the single exponent.
#   - [D97] Sec. VI and [D99] eqs. (11)-(12) attenuate the roughness (facet) term by that factor;
#     `bubble_layer_surface_db` does too since A2 (docs/references/CONFORMANCE.md Sec. 1.1;
#     `facet_attenuation=False` is the model before: 0 dB at 45 degrees, -0.6 to -3.2 dB at 80-89
#     degrees, 8-15 m/s, 30-68 kHz with `apl_1994`'s beta_I; -2.2 to -9.2 dB at 80 degrees, 10-12 m/s
#     with the default `dahl_1997`'s, tests/python/test_literature_models.py).
#   - For a bistatic pair the strength functions here take the geometric mean of the two
#     backscattering strengths, TR 0702 Sec. 6.4.2's rule, since A3 (`bistatic_strength`; the
#     arithmetic mean grazing angle before, `bistatic_rule="mean_angle"`). [D99] eq. (13), a
#     published bistatic bubble term, is not implemented.
BUBBLE_RERADIATION_DAMPING = 0.0136


def bubble_damping_constant(frequency: float) -> float:
    """Total damping constant of a resonant bubble, 2.55e-2 f^(1/3) with f in kHz (comment above)."""
    return 2.55e-2 * (float(frequency) / 1e3) ** (1.0 / 3.0)


# [D97] Table II (p. 2591): log10 beta_I = a + b log10 U10, by frequency (Hz): (a, b). Fitted by
# inverting eq. (17) (their Newton-Raphson) on 1-minute averages at 17 degrees grazing, North Sea
# (SAXON-FPN, December 1991 and March 1992), data 0-13 m/s, the fit drawn dashed below 2.5 m/s
# "to emphasize the extrapolation". U10: sonic anemometers on the platform, corrected to 10 m,
# the same height as our `wind_speed`. The acoustic data were forced to the eq. (18) saturation
# levels (Table I; a calibration uncertainty), so the absolute low-wind level carries that forcing.
DAHL_1997_TABLE_II = {26.5e3: (-6.16, 5.50), 50e3: (-6.70, 6.40), 70e3: (-5.75, 5.35)}
DAHL_1997_WINDS = (2.5, 13.0)               # m/s: the fit's solid line and the extent of its data
DAHL_1997_FREQUENCY_EXPONENT = 0.8          # beta_I ~ f^0.8, [D97] p. 2592 (clearest 26.5-70 kHz)
EXTINCTION_LAWS = ("apl_1994", "dahl_1997", "hall_novarini")


def dahl_1997_optical_depth(wind_speed: float, frequency: float) -> float:
    """beta_I from [D97] Table II (comment above): exactly the printed fit at 26.5, 50 and 70 kHz;
    between them log10 beta_I linear in log10 f (ours); outside 26.5-70 kHz the nearest fit scaled
    as f^0.8 ([D97]'s stated trend, its use outside their band ours), with a warning. A warning
    below 2.5 m/s (their dashed extrapolation) and above 13 m/s (beyond their data); the value is
    the fit's in both. One site, one angle (17 degrees): whether it holds at other angles and sites
    is not tested in [D97] beyond one figure at 45 degrees. Nothing in [D97] is above 70 kHz."""
    u, f = max(float(wind_speed), 0.0), float(frequency)
    if not DAHL_1997_WINDS[0] <= u <= DAHL_1997_WINDS[1]:
        side = f"below {DAHL_1997_WINDS[0]:g} m/s, where the published fit is an extrapolation (drawn dashed)" \
            if u < DAHL_1997_WINDS[0] else f"above {DAHL_1997_WINDS[1]:g} m/s, beyond the data it was fitted to"
        warnings.warn(f"dahl_1997 extinction: wind speed {wind_speed:g} m/s is {side}", stacklevel=3)
    freqs = sorted(DAHL_1997_TABLE_II)
    if not freqs[0] <= f <= freqs[-1]:
        warnings.warn(f"dahl_1997 extinction: {f / 1e3:g} kHz is outside the fit's 26.5-70 kHz; the nearest fit is "
                      f"scaled as f^{DAHL_1997_FREQUENCY_EXPONENT:g} (an extrapolation)", stacklevel=3)
    if u <= 0.0:
        return 0.0
    log_u, log_f = math.log10(u), math.log10(f)
    logs = [DAHL_1997_TABLE_II[x][0] + DAHL_1997_TABLE_II[x][1] * log_u for x in freqs]
    log_freqs = [math.log10(x) for x in freqs]
    if f <= freqs[0]:
        level = logs[0] + DAHL_1997_FREQUENCY_EXPONENT * (log_f - log_freqs[0])
    elif f >= freqs[-1]:
        level = logs[-1] + DAHL_1997_FREQUENCY_EXPONENT * (log_f - log_freqs[-1])
    else:
        level = float(np.interp(log_f, log_freqs, logs))
    return 10.0 ** level


def bubble_layer_optical_depth(wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED,
                               extinction: str = "dahl_1997") -> float:
    """beta_I: nepers of intensity lost in one vertical crossing of the bubble layer, from the
    published fit of Dahl et al. (1997), "dahl_1997" (default since A1; `dahl_1997_optical_depth`),
    or from a bubble loss law of this module, "apl_1994" (the default before A1) or "hall_novarini"."""
    if extinction == "apl_1994":
        t = np.radians(30.0)                              # the law is exactly 1 / sin(t): any angle gives the same
        return float(apl_1994_bubble_loss_db(t, wind_speed, frequency)) * math.sin(t) * math.log(10.0) / 20.0
    if extinction == "hall_novarini":
        return bubble_layer_depth_integral(frequency, wind_speed, sound_speed)
    if extinction == "dahl_1997":
        return dahl_1997_optical_depth(wind_speed, frequency)
    raise ValueError(f"unknown extinction {extinction!r}; one of {', '.join(EXTINCTION_LAWS)}")


def bubble_backscatter(grazing, wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED,
                       extinction: str = "dahl_1997"):
    """Backscattering cross section per unit area and solid angle of the near-surface bubble
    layer, eq. (10) of the comment above, at grazing angles in radians."""
    t = np.maximum(np.asarray(grazing, dtype=float), MIN_GRAZING)
    b = bubble_layer_optical_depth(wind_speed, frequency, sound_speed, extinction) / np.sin(t)
    level = BUBBLE_RERADIATION_DAMPING * np.sin(t) / (8.0 * np.pi * bubble_damping_constant(frequency))
    # 1 + 8 b exp(-2 b) - exp(-4 b), written so that small b keeps its leading term 12 b.
    return level * (8.0 * b * np.exp(-2.0 * b) - np.expm1(-4.0 * b))


def facet_backscatter(grazing, wind_speed: float):
    """Near-specular backscattering cross section of the wave facets, eq. (8) of the comment
    above, with the Cox-Munk mean square slope of `acoustics.mean_square_slope`.

    No shadowing factor, on purpose: Wagner's backscatter shadow function R (J. Acoust. Soc. Am. 41,
    138-147, 1967, eqs. (49), (20)-(22); `bottom.wagner_backscatter_shadowing`) is 1 to 1e-6 dB wherever
    this term is within 30 dB of its peak (grazing above 47-70 deg for 3-20 m/s; at 10 deg it would be
    -0.02 to -0.35 dB, where the term is far below anything else; docs/references/shadowing_wagner_1967.md
    W3, C-W3; tests/python/test_bottom_models.py)."""
    from ..acoustics import mean_square_slope
    s2 = mean_square_slope(wind_speed)
    t = np.clip(np.asarray(grazing, dtype=float), 1e-6, 0.5 * np.pi)
    tan_i = 1.0 / np.tan(t)                               # tangent of the angle of incidence
    with np.errstate(over="ignore", under="ignore"):
        return (1.0 + tan_i**2) ** 2 / (4.0 * np.pi * s2) * np.exp(-(tan_i**2) / s2)


def bubble_layer_surface_db(grazing, wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED,
                            extinction: str = "dahl_1997", facet_attenuation: bool = True):
    """Sea-surface backscattering strength, dB, from the bubble layer plus the wave facets
    (model `bubble_layer`; comment above): the two terms of the published high-frequency model
    whose formulas could be read. Stated range of the published model: 12 to 70 kHz, 3 to
    15 m/s; a warning is raised outside it.

    The facet term is attenuated by the layer, exp(-2 beta_I / sin(t)) with the bubble term's
    beta_I ([D97] Sec. VI; [D99] eqs. (11)-(12): one crossing per leg; the default since A2,
    docs/references/CONFORMANCE.md Sec. 1.1). `facet_attenuation=False` gives the model before A2."""
    if not 12e3 <= float(frequency) <= 70e3 or not 3.0 <= float(wind_speed) <= 15.0:
        warnings.warn(f"bubble_layer_surface_db: {frequency / 1e3:g} kHz, {wind_speed:g} m/s is outside the range the "
                      "published model was compared with data in (12-70 kHz, 3-15 m/s)", stacklevel=2)
    facets = facet_backscatter(grazing, wind_speed)
    if facet_attenuation:
        t = np.maximum(np.asarray(grazing, dtype=float), MIN_GRAZING)
        beta_i = bubble_layer_optical_depth(wind_speed, frequency, sound_speed, extinction)
        facets = facets * np.exp(-2.0 * beta_i / np.sin(t))
    total = bubble_backscatter(grazing, wind_speed, frequency, sound_speed, extinction) + facets
    return 10.0 * np.log10(np.maximum(total, 1e-300))


def bubble_layer_surface_strength(wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED,
                                  extinction: str = "dahl_1997", facet_attenuation: bool = True,
                                  bistatic_rule: str = "geometric_mean"):
    """`bubble_layer_surface_db` as the function of (grazing in, grazing out) the reverberation
    code takes. A backscattering model: a pair of angles by `bistatic_rule` (`bistatic_strength`)."""
    return bistatic_strength(lambda g: bubble_layer_surface_db(g, wind_speed, frequency, sound_speed, extinction,
                                                               facet_attenuation), bistatic_rule)


# --- The empirical surface laws against the bubble layer's saturation level (D-87) ----------------
#
# `chapman_harris` (fitted at 0.4-6.4 kHz) and `kraus_surface` (no stated range) keep growing with
# wind speed and frequency. The bubble term above does not: once the layer is opaque it returns
# delta_r sin(t) / (8 pi delta) (eq. (11)), -27.9 / -29.3 / -30.4 dB at 10 degrees for 12 / 30 /
# 68 kHz. Where a law lies above that level it claims more than an opaque bubble layer gives.
# Lowest frequency, kHz, at which each law exceeds the level at 10 degrees of grazing
# (`saturation_crossing_frequency`; computed, tests/python/test_surface_models.py):
#     wind, m/s          3      5      6      8     10     15
#     chapman_harris   416    127     84     43     26     10
#     kraus_surface  never    511    223     74     36     12
# What this is and is not: the level is the limit of the bubble term for a thick layer, not the
# largest value of eq. (10) (the bracket peaks at 2.36, +3.7 dB, for an optical depth of 0.6 along
# the ray), and not a bound on the facet term near normal incidence; the published model was
# compared with data at 12 to 70 kHz only (+-5 dB). Above 70 kHz nothing that could be opened
# validates any of the three models.
SATURATION_REFERENCE_GRAZING = math.radians(10.0)
BUBBLE_LAYER_BAND = (12e3, 70e3)
"""Hz: the band in which the published bubble model was compared with data (3 to 15 m/s)."""
SURFACE_CAPS = ("bubble_saturation",)

_EMPIRICAL_SURFACE_LAWS = ("chapman_harris", "kraus_surface")
_warned_above_saturation: set = set()


def bubble_saturation_db(grazing, frequency: float):
    """The saturated level of the bubble term, 10 log10(delta_r sin(t) / (8 pi delta)), dB (eq. (11)
    of the comment further up: an opaque layer), at grazing angles in radians and frequency in Hz."""
    t = np.maximum(np.asarray(grazing, dtype=float), MIN_GRAZING)
    return 10.0 * np.log10(BUBBLE_RERADIATION_DAMPING * np.sin(t) / (8.0 * np.pi * bubble_damping_constant(frequency)))


def _empirical_surface_db(model: str, grazing, wind_speed: float, frequency: float):
    if model == "chapman_harris":
        from ..acoustics import chapman_harris_db
        return chapman_harris_db(grazing, wind_speed, frequency)
    if model == "kraus_surface":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")               # its own low-frequency warning is raised where the law is used
            return kraus_surface_db(grazing, wind_speed, frequency)
    raise ValueError(f"unknown empirical surface law {model!r}; one of {_EMPIRICAL_SURFACE_LAWS}")


def excess_over_saturation_db(model: str, wind_speed: float, frequency: float,
                              grazing: float = SATURATION_REFERENCE_GRAZING) -> float:
    """dB by which an empirical law ("chapman_harris" or "kraus_surface") lies above the bubble
    layer's saturation level at one grazing angle (10 degrees unless given)."""
    return float(_empirical_surface_db(model, grazing, wind_speed, frequency)) - float(bubble_saturation_db(grazing, frequency))


def saturation_crossing_frequency(model: str, wind_speed: float, grazing: float = SATURATION_REFERENCE_GRAZING,
                                  f_min: float = 1e3, f_max: float = 1e6) -> float | None:
    """The lowest frequency in [f_min, f_max], Hz, at which the empirical law exceeds the bubble
    layer's saturation level at `grazing` (None: it does not in that span). Both laws rise
    against the level with frequency, so above the returned frequency the law stays above it."""
    f = np.geomspace(f_min, f_max, 601)
    d = np.array([excess_over_saturation_db(model, wind_speed, v, grazing) for v in f])
    above = np.flatnonzero(d > 0.0)
    if len(above) == 0:
        return None
    k = int(above[0])
    if k == 0:
        return float(f[0])
    lo, hi = float(f[k - 1]), float(f[k])
    for _ in range(40):                                   # bisection in log frequency
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if excess_over_saturation_db(model, wind_speed, mid, grazing) > 0.0 else (mid, hi)
    return hi


def empirical_surface_strength(model: str, wind_speed: float, frequency: float, cap: str | None = None,
                               bistatic_rule: str = "geometric_mean"):
    """The strength function of a `chapman_harris` or `kraus_surface` reverberation item, a pair of
    angles by `bistatic_rule` (`bistatic_strength`; applied to the capped law when capped).

    Without `cap` it is the law, unchanged; if at `frequency` (12 kHz or above) the law lies above
    the bubble layer's saturation level at 10 degrees of grazing, a warning says so, once per law.
    `cap="bubble_saturation"` (opt-in) takes the smaller of the law and that level at every
    angle, and does not warn."""
    if model not in _EMPIRICAL_SURFACE_LAWS:
        raise ValueError(f"unknown empirical surface law {model!r}; one of {_EMPIRICAL_SURFACE_LAWS}")
    if cap not in (None, *SURFACE_CAPS):
        raise ValueError(f"unknown cap {cap!r} for a surface reverberation item; one of {SURFACE_CAPS}")
    if bistatic_rule not in BISTATIC_RULES:
        raise ValueError(f"unknown bistatic_rule {bistatic_rule!r}; one of {', '.join(BISTATIC_RULES)}")
    wind_speed, frequency = float(wind_speed), float(frequency)

    def law(g):
        if model == "chapman_harris":
            from ..acoustics import chapman_harris_db
            return chapman_harris_db(g, wind_speed, frequency)
        return kraus_surface_db(g, wind_speed, frequency)

    if cap is None:
        excess = excess_over_saturation_db(model, wind_speed, frequency) if frequency >= BUBBLE_LAYER_BAND[0] else 0.0
        if excess > 0.0 and model not in _warned_above_saturation:
            _warned_above_saturation.add(model)
            crossing = saturation_crossing_frequency(model, wind_speed)
            inside = frequency <= BUBBLE_LAYER_BAND[1]
            warnings.warn(
                f"surface reverberation `{model}` at {frequency / 1e3:g} kHz and {wind_speed:g} m/s is {excess:.1f} dB above the "
                f"level a saturated bubble layer returns at 10 degrees of grazing (it crosses that level at {crossing / 1e3:.0f} kHz "
                "for this wind). " + ("Here `bubble_layer_surface` is the model compared with data (12-70 kHz, 3-15 m/s)."
                                       if inside else "Above 70 kHz no model here is validated against anything we could open.")
                + " `cap: bubble_saturation` on the item limits the law to that level; this warning is given once per law.",
                stacklevel=2)
        return bistatic_strength(law, bistatic_rule)
    return bistatic_strength(lambda g: np.minimum(law(g), bubble_saturation_db(g, frequency)), bistatic_rule)


# --- Dahl (1999) asymmetric bistatic sea-surface model & ultrasonic Bragg-capillary model ----------


def dahl_1999_bubble_bistatic(grazing_in, grazing_out, wind_speed: float, frequency: float,
                              sound_speed: float = NOMINAL_SOUND_SPEED, extinction: str | None = "dahl_1997"):
    """Bistatic near-surface bubble-layer scattering cross section per unit area and solid angle,
    Dahl, J. Acoust. Soc. Am. 105(4), 2155-2169 (1999) [D99], eq. (13) (`confirmed`,
    `docs/references/surface_bistatic_dahl_1999_mcdaniel_1986.md` Sec. 2.3):

        sigma_b(t_i, t_s) = (beta_I / 4 pi) (delta_r / delta)
                            * [ (1 - exp(-2 (b_i + b_s))) / (b_i + b_s)
                              + (exp(-2 b_i) - exp(-2 b_s)) / (b_s - b_i) ],
        b_i = beta_I / sin(t_i),  b_s = beta_I / sin(t_s).

    Written in `(min(b_i, b_s), max(b_i, b_s))` with `expm1` so that `t_i == t_s` has no 0/0
    cancellation, large optical depths cannot overflow, and swapping `(grazing_in, grazing_out)`
    is bit-identical (0 ULP Helmholtz reciprocity)."""
    ti, ts = np.broadcast_arrays(
        np.maximum(np.asarray(grazing_in, dtype=float), MIN_GRAZING),
        np.maximum(np.asarray(grazing_out, dtype=float), MIN_GRAZING),
    )
    beta_i = 0.0 if extinction in (None, "none") else bubble_layer_optical_depth(wind_speed, frequency, sound_speed, extinction)
    if beta_i <= 0.0:
        return np.zeros_like(ti)
    sin_lo = np.minimum(np.sin(ti), np.sin(ts))
    sin_hi = np.maximum(np.sin(ti), np.sin(ts))
    # Larger sin -> smaller slant optical depth b.
    b_lo = beta_i / sin_hi
    b_hi = beta_i / sin_lo
    b_sum = b_lo + b_hi
    delta = b_hi - b_lo
    term1 = np.where(b_sum > 0.0, -np.expm1(-2.0 * b_sum) / np.where(b_sum > 0.0, b_sum, 1.0), 2.0)
    term2 = np.exp(-2.0 * b_lo) * np.where(
        delta > 0.0, -np.expm1(-2.0 * delta) / np.where(delta > 0.0, delta, 1.0), 2.0
    )
    prefactor = (beta_i / (4.0 * np.pi)) * (BUBBLE_RERADIATION_DAMPING / bubble_damping_constant(frequency))
    return prefactor * (term1 + term2)


def _bistatic_cox_munk_facets(ti, ts, az, s2: float):
    """3-D bistatic Kirchhoff geometric-optics (Cox-Munk) facet cross section (`azimuth = pi`
    backscatter, `azimuth = 0` forward specular). Written symmetrically in `(ti, ts)` so swapping
    incident and scattered grazing angles is 0 ULP reciprocal, and `az = pi, ti = ts` reduces to
    `facet_backscatter`."""
    c_lo, c_hi = np.minimum(np.cos(ti), np.cos(ts)), np.maximum(np.cos(ti), np.cos(ts))
    s_lo, s_hi = np.minimum(np.sin(ti), np.sin(ts)), np.maximum(np.sin(ti), np.sin(ts))
    qh2 = (c_hi - c_lo) ** 2 + 2.0 * c_lo * c_hi * (1.0 - np.cos(az))
    qz = np.maximum(s_lo + s_hi, 1e-12)
    tan_tilt_sq = qh2 / (qz * qz)
    with np.errstate(over="ignore", under="ignore"):
        return (1.0 + tan_tilt_sq) ** 2 / (4.0 * np.pi * s2) * np.exp(-tan_tilt_sq / s2)


def _wagner_lambda(grazing, s2: float):
    """Wagner (1967) JASA 41, 138-147, eq. (22) slope-shadowing parameter `Lambda(v)` (`v = tan(t) / sqrt(s2)`)."""
    from scipy.special import erfc

    v = np.maximum(np.tan(np.clip(grazing, 1e-6, 0.5 * np.pi - 1e-6)) / math.sqrt(max(s2, 1e-12)), 1e-9)
    with np.errstate(under="ignore"):
        lam = 0.5 * (np.exp(-(v * v)) / (math.sqrt(math.pi) * v) - erfc(v))
    return np.maximum(lam, 0.0)


def dahl_1999_bistatic_strength(wind_speed: float, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED,
                                extinction: str | None = "dahl_1997", subtract_coherent: bool = False):
    """Callable `strength(grazing_in, grazing_out, azimuth=np.pi)` implementing the Dahl (1999)
    asymmetric bistatic sea-surface scattering law (`[D99]` JASA 105(4), 2155-2169, eqs. 11-13,
    `confirmed`; Cox-Munk bistatic rough-interface facet stand-in `ours`, since [D99]'s blended
    buoy spectrum is not printed):

        sigma(t_i, t_s, phi) = alpha_b(t_i, t_s) * sigma_r(t_i, t_s, phi) + sigma_b(t_i, t_s),
        alpha_b(t_i, t_s)    = exp(-beta_I * (1 / sin t_i + 1 / sin t_s))                 (12)

    with `phi = pi` backscatter and `phi = 0` in-plane forward scatter (`reverb_bistatic.takes_azimuth`
    sees 3 positional arguments). When `subtract_coherent=True`, applies reciprocal Wagner (1967)
    bistatic facet shadowing `1 / (1 + Lambda(t_i) + Lambda(t_s))` and scales by the incoherent
    energy budget `1 - max(|R_coh(t_i)|^2, |R_coh(t_s)|^2)` so hemisphere-integrated scattered
    energy plus coherent reflection `|R_coh|^2` never exceeds passive surface energy balance `<= 1.0`."""
    from ..acoustics import mean_square_slope, rms_wave_height

    u = max(float(wind_speed), 0.0)
    f = float(frequency)
    c = float(sound_speed)
    s2 = mean_square_slope(u)
    beta_i = 0.0 if extinction in (None, "none") else bubble_layer_optical_depth(u, f, c, extinction)
    k = 2.0 * np.pi * f / c
    h = rms_wave_height(u)
    a_ratio = BUBBLE_RERADIATION_DAMPING / max(bubble_damping_constant(f), 1e-12)
    # Only active below ~1.22 kHz (where a_ratio > 0.5): keeps hemisphere integral <= 1 - |R_coh|^2.
    energy_guard = (a_ratio + 0.25 / a_ratio) if a_ratio > 0.5 else 1.0

    def strength(grazing_in, grazing_out, azimuth=np.pi):
        gi = np.asarray(grazing_in, dtype=float)
        gs = np.asarray(grazing_out, dtype=float)
        ti_f, ts_f, az = np.broadcast_arrays(
            np.clip(gi, 1e-6, 0.5 * np.pi),
            np.clip(gs, 1e-6, 0.5 * np.pi),
            np.asarray(azimuth, dtype=float),
        )
        sigma_r = _bistatic_cox_munk_facets(ti_f, ts_f, az, s2)
        if subtract_coherent:
            t_lo, t_hi = np.minimum(ti_f, ts_f), np.maximum(ti_f, ts_f)
            sigma_r = sigma_r / (1.0 + _wagner_lambda(t_lo, s2) + _wagner_lambda(t_hi, s2))
        if beta_i > 0.0:
            ti_b = np.maximum(np.broadcast_to(gi, ti_f.shape), MIN_GRAZING)
            ts_b = np.maximum(np.broadcast_to(gs, ti_f.shape), MIN_GRAZING)
            sin_lo = np.minimum(np.sin(ti_b), np.sin(ts_b))
            sin_hi = np.maximum(np.sin(ti_b), np.sin(ts_b))
            alpha_b = np.exp(-beta_i * (1.0 / sin_lo + 1.0 / sin_hi))
            sigma_b = dahl_1999_bubble_bistatic(ti_b, ts_b, u, f, c, extinction=extinction)
        else:
            alpha_b = 1.0
            sigma_b = 0.0
        total = alpha_b * sigma_r + sigma_b
        if subtract_coherent:
            s_hi = np.maximum(np.sin(ti_f), np.sin(ts_f))
            s_lo = np.minimum(np.sin(ti_f), np.sin(ts_f))
            r2_max = np.maximum(np.exp(-((2.0 * k * h * s_lo) ** 2)), np.exp(-((2.0 * k * h * s_hi) ** 2)))
            total = (1.0 - r2_max) * total / energy_guard
        return total

    return strength


def _mcdaniel_1993_omnidirectional_spectrum(wavenumber, wind_speed: float):
    """Omnidirectional sea-surface elevation spectrum `W~(K)` [m^3] (`sigma^2 = int W~(K) dK`)
    from McDaniel, J. Acoust. Soc. Am. 94(4), 1905-1922 (1993) [McD93] eqs. (22)-(25) (`confirmed`
    `<= 60 kHz` in `docs/references/surface_papers_mcdaniel_dahl.md` Sec. 2.5; neutral-drag
    `u*(U_10)` relation and `> 70 kHz` capillary/viscous use `ours`)."""
    k_m = np.maximum(np.asarray(wavenumber, dtype=float), 1e-4)
    u = max(float(wind_speed), 0.0)
    if u <= 1e-6:
        return np.zeros_like(k_m)
    # Open-ocean neutral Charnock/Wu drag law (`ours`: [McD93] does not print u*(U_10)).
    cd10 = (0.8 + 0.065 * min(u, 30.0)) * 1.0e-3
    u_star_cms = max(math.sqrt(cd10) * u * 100.0, 0.2)
    # Pierson (1976) capillary-gravity + Cox viscous cutoff, [McD93] eq. (24) in cgs (cm^-1, cm^3).
    g_cgs = GRAVITY * 100.0
    tau_cgs = (SURFACE_TENSION * 1.0e3) / (g_cgs * (WATER_DENSITY * 1.0e-3))  # ~0.0724 cm^2
    p_exp = min(max(5.0 - math.log10(u_star_cms), 1.5), 5.5)

    def _capillary_m3(k_rad_m):
        k_cm = np.asarray(k_rad_m, dtype=float) * 1.0e-2
        num = 0.875 * (2.0 * np.pi) ** (p_exp - 1.0) * (1.0 + 3.0 * (k_cm**2) * tau_cgs)
        den = (g_cgs ** (0.5 * (p_exp - 1.0))) * np.maximum(k_cm + (k_cm**3) * tau_cgs, 1e-30) ** (0.5 * (p_exp + 1.0))
        w_pierson_cm3 = num / den
        with np.errstate(over="ignore", divide="ignore"):
            w_visc_cm3 = 7.04e-3 * (u_star_cms**3) / np.maximum(k_cm, 1e-6) ** 9
        return np.minimum(w_pierson_cm3, w_visc_cm3) * 1.0e-6

    # Fully developed Donelan et al. (1985) gravity range, [McD93] eq. (23) (U_10 / C_p = 0.8).
    uc = 0.8
    kp = GRAVITY / (1.2 * u * u)
    alpha_d = 0.006 * (uc**0.55)
    gamma_d = 1.7
    s_d = 0.08 * (1.0 + 4.0 / (uc**3))

    def _donelan_m3(k_rad_m):
        kr = np.maximum(np.asarray(k_rad_m, dtype=float), 1e-6)
        gamma_exp = np.exp(-((np.sqrt(kr / kp) - 1.0) ** 2) / (2.0 * s_d * s_d))
        return alpha_d * np.exp(-((kp / kr) ** 2)) * (gamma_d**gamma_exp) / ((kr**2.5) * math.sqrt(kp))

    k_join = 94.2  # 0.942 cm^-1 in rad/m, [McD93] eqs. (24)-(25)
    k_10kp = 10.0 * kp
    w_cap = _capillary_m3(k_m)
    if k_10kp >= k_join:
        return w_cap * np.exp(-((kp / k_m) ** 2))
    w_d = _donelan_m3(k_m)
    w_at_10kp = float(_donelan_m3(k_10kp))
    w_at_join = float(_capillary_m3(k_join))
    q_slope = math.log(max(w_at_10kp, 1e-300) / max(w_at_join, 1e-300)) / math.log(k_10kp / k_join)
    w_mid = w_at_join * (k_m / k_join) ** q_slope
    return np.where(k_m <= k_10kp, w_d, np.where(k_m >= k_join, w_cap, w_mid))


def _ultrasonic_bubble_optical_depth(wind_speed: float, frequency: float, sound_speed: float,
                                     extinction: str | None) -> float:
    """Bubble-layer vertical optical depth `beta_I` extended cleanly into the ultrasonic FLS band
    (`> 70 kHz`, `100-850 kHz`, `ours`). Inside `hall_novarini`'s `10 um-1 mm` population (`<= 326 kHz`)
    this is `bubble_layer_depth_integral`; above `326 kHz` (`a_R < 10 um`), continues the sub-`r_ref`
    microbubble tail smoothly with surface-tension dissolution roll-off `exp(-(R_MIN / a_R - 1))`
    so `326-850 kHz` stays continuous and non-zero."""
    if extinction in (None, "none"):
        return 0.0
    u = max(float(wind_speed), 0.0)
    if u <= 0.0:
        return 0.0
    f = float(frequency)
    if extinction == "hall_novarini":
        a0 = float(resonant_radius(f, 0.0))
        if a0 >= R_MIN:
            return bubble_layer_depth_integral(f, u, sound_speed)
        scale = 0.4 if u <= 7.5 else 0.4 + 0.115 * (u - 7.5)
        z = np.linspace(0.0, 30.0 * scale, 2001)
        k = 2.0 * np.pi * f / float(sound_speed)
        a = resonant_radius(f, z)
        r_ref = 54.4e-6 + 1.984e-6 * z
        taper = np.exp(-np.maximum(R_MIN / np.maximum(a, 1e-7) - 1.0, 0.0))
        n_ext = 1.6e10 * ((r_ref / a) ** 4) * taper * ((u / 13.0) ** 3) * np.exp(-z / scale)
        beta = 2.0 * (np.pi**2) * (a**2) * n_ext / k
        return float(np.trapezoid(beta, z))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bubble_layer_optical_depth(u, f, sound_speed, extinction)


def bragg_capillary_surface_strength(wind_speed: float, frequency: float,
                                     sound_speed: float = NOMINAL_SOUND_SPEED,
                                     extinction: str | None = "hall_novarini",
                                     whitecap_onset_m_s: float = 3.5):
    """Opt-in diagnostic two-scale Bragg-capillary + whitecap-gated microbubble sea-surface
    scattering strength `strength(grazing_in, grazing_out, azimuth=np.pi)` for high-frequency and
    ultrasonic FLS studies (`100-850 kHz`).

    Provenance (`ours` / diagnostic composite):
    - McDaniel 1993 eqs. 4, 8, 22-25 confirmed <= 60 kHz, > 70 kHz extrapolated ours
      (`docs/references/surface_papers_mcdaniel_dahl.md` Secs. 2.2, 2.5);
    - 3-D bistatic two-scale tilt & two-leg bubble extinction from Dahl 1999 eqs. 7, 10, 12-13
      (`confirmed` at 30 kHz; ultrasonic use `ours`);
    - Smooth whitecap-onset factor `1 / (1 + (whitecap_onset_m_s / max(u, 1e-6))**4)` (`ours`)
      applied to the bubble-plume optical depth `beta_I`, suppressing low-wind (`U_10 <= 3.5 m/s`)
      microbubble overprediction where wave breaking has not set in."""
    from ..acoustics import large_scale_mean_square_slope, mean_square_slope

    u = max(float(wind_speed), 0.0)
    f = float(frequency)
    c = float(sound_speed)
    k = 2.0 * np.pi * f / c
    s2_total = mean_square_slope(u)
    s2_large = large_scale_mean_square_slope(u, warn=False) if u > 0.0 else 0.0
    onset = float(whitecap_onset_m_s)
    if u <= 0.0:
        w_whitecap = 0.0
    elif onset <= 0.0:
        w_whitecap = 1.0
    else:
        w_whitecap = 1.0 / (1.0 + (onset / max(u, 1.0e-6)) ** 4)
    beta_raw = _ultrasonic_bubble_optical_depth(u, f, c, extinction)
    beta_eff = w_whitecap * beta_raw

    def strength(grazing_in, grazing_out, azimuth=np.pi):
        gi = np.asarray(grazing_in, dtype=float)
        gs = np.asarray(grazing_out, dtype=float)
        ti_f, ts_f, az = np.broadcast_arrays(
            np.clip(gi, 1e-6, 0.5 * np.pi),
            np.clip(gs, 1e-6, 0.5 * np.pi),
            np.asarray(azimuth, dtype=float),
        )
        # Symmetric 3-D horizontal Bragg wavenumber K_B = q_h (backscatter: 2 k cos theta).
        c_lo, c_hi = np.minimum(np.cos(ti_f), np.cos(ts_f)), np.maximum(np.cos(ti_f), np.cos(ts_f))
        s_lo, s_hi = np.minimum(np.sin(ti_f), np.sin(ts_f)), np.maximum(np.sin(ti_f), np.sin(ts_f))
        qh = k * np.sqrt((c_hi - c_lo) ** 2 + 2.0 * c_lo * c_hi * (1.0 - np.cos(az)))
        k_bragg = np.maximum(qh, 1.0e-3)
        w_omni = _mcdaniel_1993_omnidirectional_spectrum(k_bragg, u)
        psi_2d = w_omni / (2.0 * np.pi * k_bragg)
        # Two-scale tilt expectation <sin^2(t_i + d_i) sin^2(t_s - d_s)> ([D99] eqs. 7, 10; [McD93] eq. 8).
        sin2_lo, sin2_hi = s_lo * s_lo, s_hi * s_hi
        cos2_lo, cos2_hi = c_lo * c_lo, c_hi * c_hi
        sc_lo = np.minimum(np.sin(ti_f) * np.cos(ti_f), np.sin(ts_f) * np.cos(ts_f))
        sc_hi = np.maximum(np.sin(ti_f) * np.cos(ti_f), np.sin(ts_f) * np.cos(ts_f))
        t1 = s2_large * (
            0.5 * (sin2_lo * cos2_hi + sin2_hi * cos2_lo)
            - 2.0 * sc_lo * sc_hi * np.cos(az)
            - sin2_lo * sin2_hi
        )
        tilt_factor = np.maximum(sin2_lo * sin2_hi + t1 + 0.375 * (s2_large**2) * cos2_lo * cos2_hi, 0.0)
        sigma_bragg = 4.0 * (k**4) * tilt_factor * psi_2d
        sigma_facet = _bistatic_cox_munk_facets(ti_f, ts_f, az, s2_total)

        if beta_eff > 0.0:
            ti_b = np.maximum(np.broadcast_to(gi, ti_f.shape), MIN_GRAZING)
            ts_b = np.maximum(np.broadcast_to(gs, ti_f.shape), MIN_GRAZING)
            sin_b_lo = np.minimum(np.sin(ti_b), np.sin(ts_b))
            sin_b_hi = np.maximum(np.sin(ti_b), np.sin(ts_b))
            alpha_b = np.exp(-beta_eff * (1.0 / sin_b_lo + 1.0 / sin_b_hi))
            b_lo = beta_eff / sin_b_hi
            b_hi = beta_eff / sin_b_lo
            b_sum = b_lo + b_hi
            delta = b_hi - b_lo
            term1 = np.where(b_sum > 0.0, -np.expm1(-2.0 * b_sum) / np.where(b_sum > 0.0, b_sum, 1.0), 2.0)
            term2 = np.exp(-2.0 * b_lo) * np.where(
                delta > 0.0, -np.expm1(-2.0 * delta) / np.where(delta > 0.0, delta, 1.0), 2.0
            )
            pref = (beta_eff / (4.0 * np.pi)) * (BUBBLE_RERADIATION_DAMPING / bubble_damping_constant(f))
            sigma_b = pref * (term1 + term2)
        else:
            alpha_b = 1.0
            sigma_b = 0.0
        return alpha_b * (sigma_facet + sigma_bragg) + sigma_b

    return strength


SURFACE_REVERB_MODELS = (
    "chapman_harris",
    "kraus_surface",
    "bubble_layer_surface",
    "dahl_1999_bistatic",
    "bragg_capillary",
)


def surface_reverberation_strength(item: dict, frequency: float, sound_speed: float = NOMINAL_SOUND_SPEED):
    """Resolve a sea-surface reverberation configuration `item` (`model` in `SURFACE_REVERB_MODELS`)
    to its linear scattering-strength callable."""
    model = item.get("model")
    u = float(item["wind_speed"])
    if model in _EMPIRICAL_SURFACE_LAWS:
        return empirical_surface_strength(model, u, frequency, item.get("cap"), item.get("bistatic_rule", "geometric_mean"))
    if model == "bubble_layer_surface":
        return bubble_layer_surface_strength(
            u,
            frequency,
            sound_speed,
            item.get("extinction", "dahl_1997"),
            bool(item.get("facet_attenuation", True)),
            item.get("bistatic_rule", "geometric_mean"),
        )
    if model == "dahl_1999_bistatic":
        return dahl_1999_bistatic_strength(
            u,
            frequency,
            sound_speed,
            item.get("extinction", "dahl_1997"),
            bool(item.get("subtract_coherent", False)),
        )
    if model == "bragg_capillary":
        return bragg_capillary_surface_strength(
            u,
            frequency,
            sound_speed,
            item.get("extinction", "hall_novarini"),
            float(item.get("whitecap_onset_m_s", 3.5)),
        )
    raise ValueError(f"unknown surface reverberation model {model!r}; one of {', '.join(SURFACE_REVERB_MODELS)}")

