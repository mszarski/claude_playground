"""Ambient noise by component, band levels, and ship source spectra (opt-in; sonar-z5oc).

Nothing here changes a default. The simulator's ambient noise (`receiver.ambient_noise: {wind_speed, shipping}`) and
every tool that calls `sim.noise.wenz_spectrum_db` are untouched; `ambient_spectrum_db` with every component and no
extra term IS that function's value, bit for bit (tests/python/test_ambient.py). What is added:

- `components_db`: the four terms of the tree's Wenz fit separately (turbulence, shipping, wind, thermal: Coates 1990
  via three open copies, `sim/noise.py`'s docstring), and `ambient_spectrum_db(..., include=[...], extra=[...])`: any
  subset of them, plus measured or modelled spectra the caller supplies (`table_spectrum`; a site's rain noise, a
  measured shipping spectrum, the field of nearby ships `ship_noise_at_receiver`), summed in power.
  `receiver.ambient_noise: {components: [...], extra: [{frequency_hz: [...], level_db: [...]}]}` is the scenario's
  opt-in form (`spectrum_from_config`, read by `sim.simulator._noise_spectrum` only when one of the two keys is given).
  NOT here: a rain-noise law (no open source with its coefficients was read: do not invent one; give a measured
  spectrum as `extra`), a Knudsen sea-state form (the tree's wind term is Coates' form of Wenz). Ma, Nystuen and Lien
  (2005) was looked for again on 2026-12-08 (sonar-zbnm): neither the paper nor a copy that prints its coefficients
  could be opened from this machine (the hosts were outside its network), so `rain_rate_mm_hr` is not added.
- `decidecade_bands`, `band_level_db`, `band_spectrum_level_db`: band levels of any spectrum (dB re 1 uPa^2 in the
  band) and the mean spectrum level of a band, the number `sonar_equation.SonarEquation(noise_spectrum_db=...)` takes.
  The bands are base-10 decidecades: centres 10^(n/10) Hz, edges at 10^(+-1/20) of the centre (ours: this is the
  base-10 one-third-octave definition as the tree states it; IEC 61260-1 and ISO 18405, which define the bands, were
  not read: unconfirmed that their text matches word for word).
- Ship source spectra: `merchant_ship_spectrum_db` (Wales and Heitmeyer 2002, the tree's `sim.sources`
  function: via secondary) and `monopole_source_level_db`: the monopole source level of a ship from a radiated-noise
  level measured in deep water, by removing the surface-image (Lloyd-mirror) interference at the measurement
  geometry with the tree's own image model (`lloyd.one_way`; docs/PHYSICS_NOTES.md, "Environment construction ..." Sec. 50.5). The ISO 17208-2 annex
  formulae themselves were NOT read (the standard is paywalled; two open papers that state them were outside this
  session's network): its nominal source depth, hydrophone geometry and averaging rule are inputs here, not built in.
"""

from __future__ import annotations

import numpy as np

from .acoustics import NOMINAL_SOUND_SPEED
from .sim import noise as _noise

COMPONENTS = ("turbulence", "shipping", "wind", "thermal")


def _power_sum_db(levels) -> np.ndarray:
    return 10.0 * np.log10(np.sum([10.0 ** (np.asarray(v, dtype=float) / 10.0) for v in levels], axis=0))


def components_db(frequency, wind_speed: float = 5.0, shipping: float = 0.5) -> dict:
    """{turbulence, shipping, wind, thermal}: each term of the Wenz fit (dB re 1 uPa^2/Hz) at `frequency` (Hz),
    exactly as `sim.noise.wenz_spectrum_db(..., components=True)` returns them."""
    return dict(_noise.wenz_spectrum_db(frequency, wind_speed, shipping, components=True)[1])


def table_spectrum(frequency_hz, level_db):
    """f -> level (dB re 1 uPa^2/Hz) interpolated linearly in log10 frequency between the given points, held at the
    end levels outside them (a measured or modelled spectrum handed in as numbers)."""
    lf = np.log10(np.asarray(frequency_hz, dtype=float))
    lv = np.asarray(level_db, dtype=float)
    if lf.shape != lv.shape or lf.size < 2 or np.any(np.diff(lf) <= 0):
        raise ValueError("table_spectrum: give two or more increasing positive frequencies and one level each")
    return lambda f: np.interp(np.log10(np.maximum(np.asarray(f, dtype=float), 1e-9)), lf, lv)


def ambient_spectrum_db(frequency, wind_speed: float = 5.0, shipping: float = 0.5, include=None, extra=()):
    """Spectrum level (dB re 1 uPa^2/Hz) of the selected Wenz components (`include`, default all four) plus `extra`
    spectra (callables f -> dB), summed in power. include=None and no extra: `sim.noise.wenz_spectrum_db` itself."""
    if include is None and not extra:
        return _noise.wenz_spectrum_db(frequency, wind_speed, shipping)
    names = COMPONENTS if include is None else tuple(include)
    unknown = sorted(set(names) - set(COMPONENTS))
    if unknown:
        raise ValueError(f"ambient components {unknown}: the tree's Wenz fit has {', '.join(COMPONENTS)}; give anything else as `extra`")
    parts = components_db(frequency, wind_speed, shipping)
    levels = [parts[n] for n in names] + [np.asarray(fn(np.maximum(np.asarray(frequency, dtype=float), 1.0)), dtype=float) for fn in extra]
    if not levels:
        raise ValueError("ambient_spectrum_db: nothing selected")
    return _power_sum_db(levels)


def spectrum_from_config(cfg: dict):
    """f -> dB for a scenario's `receiver.ambient_noise` mapping with the opt-in keys `components` (a subset of
    COMPONENTS) and/or `extra` ([{frequency_hz: [...], level_db: [...]}, ...]), at its `wind_speed` and `shipping`."""
    from .environment import DEFAULT_SHIPPING, DEFAULT_WIND_SPEED_M_S
    include = cfg.get("components")
    extra = [table_spectrum(e["frequency_hz"], e["level_db"]) for e in (cfg.get("extra") or [])]
    wind, ship = float(cfg.get("wind_speed", DEFAULT_WIND_SPEED_M_S)), float(cfg.get("shipping", DEFAULT_SHIPPING))
    ambient_spectrum_db(np.array([1.0e3]), wind, ship, include, extra)          # refuse a bad selection when the scenario is read
    return lambda f: ambient_spectrum_db(f, wind, ship, include, extra)


# --- bands -----------------------------------------------------------------------------------------------------

DECIDECADE_HALF = 10.0 ** 0.05


def decidecade_bands(f_lo: float, f_hi: float):
    """(centres, lower edges, upper edges) in Hz of the base-10 decidecade bands whose centres 10^(n/10) lie in
    [f_lo, f_hi]. Bandwidth = centre x (10^0.05 - 10^-0.05) = 0.2308 x centre."""
    n = np.arange(np.ceil(10.0 * np.log10(f_lo) - 1e-9), np.floor(10.0 * np.log10(f_hi) + 1e-9) + 1)
    fc = 10.0 ** (n / 10.0)
    return fc, fc / DECIDECADE_HALF, fc * DECIDECADE_HALF


def band_level_db(spectrum_db, f_lo: float, f_hi: float, n: int = 257) -> float:
    """Level in the band (dB re 1 uPa^2): 10 log10 of the integral of 10^(L(f)/10) from f_lo to f_hi (trapezoids on a
    logarithmic grid of `n` points)."""
    f = np.geomspace(float(f_lo), float(f_hi), int(n))
    return float(10.0 * np.log10(np.trapezoid(10.0 ** (np.asarray(spectrum_db(f), dtype=float) / 10.0), f)))


def band_spectrum_level_db(spectrum_db, f_lo: float, f_hi: float, n: int = 257) -> float:
    """Mean spectrum level of the band (dB re 1 uPa^2/Hz): band level minus 10 log10(bandwidth). This is what a sonar
    equation's `noise_spectrum_db` stands for over a receiver band."""
    return band_level_db(spectrum_db, f_lo, f_hi, n) - 10.0 * np.log10(float(f_hi) - float(f_lo))


def decidecade_levels_db(spectrum_db, f_lo: float, f_hi: float):
    """(centres, band levels dB re 1 uPa^2) of the decidecades in [f_lo, f_hi]."""
    fc, lo, hi = decidecade_bands(f_lo, f_hi)
    return fc, np.array([band_level_db(spectrum_db, a, b, 65) for a, b in zip(lo, hi)])


# --- ships -----------------------------------------------------------------------------------------------------

def merchant_ship_spectrum_db(frequency, offset_db: float = 0.0):
    """Ensemble mean merchant-ship source spectrum (dB re 1 uPa^2/Hz at 1 m): Wales and Heitmeyer (2002), the tree's
    `sim.sources.wales_heitmeyer_spectrum_db` (via secondary; its docstring has the formula and its limits), plus
    `offset_db` (e.g. `sim.sources.ross_cavitation_offset_db` for another speed and length)."""
    from .sim.sources import wales_heitmeyer_spectrum_db
    return wales_heitmeyer_spectrum_db(frequency) + float(offset_db)


def surface_image_gain_db(frequency, source_depth_m: float, hydrophone_depths_m, range_m: float,
                          sound_speed: float = NOMINAL_SOUND_SPEED, surface=None, n_per_band: int = 1, band_fraction: float = 0.0):
    """10 log10 of the mean of (|H|^2 + S) over the hydrophones (and, with `band_fraction` > 0, over `n_per_band`
    frequencies spread across f (1 +- band_fraction / 2)) at each `frequency`: how much the field of a source under a
    sea surface exceeds the direct path's alone at the measurement geometry (`lloyd.one_way`: the direct path and the
    surface image, coherent with the surface's roughness and bubble loss, the scattered power kept). `range_m` is
    horizontal. Flat surface: |H|^2 = 1 + m^2 - 2 m cos(k (R_s - R_d)), m = R_d / R_s."""
    from . import lloyd
    import dataclasses
    surf = dataclasses.replace(surface) if surface is not None else lloyd.Surface()     # a copy: the caller's is not changed
    surf._c = float(sound_speed)
    layer = lloyd.Layer(sound_speed=float(sound_speed))
    out = []
    for fc in np.atleast_1d(np.asarray(frequency, dtype=float)):
        f = np.array([fc]) if band_fraction <= 0.0 or n_per_band <= 1 else np.linspace(fc * (1 - band_fraction / 2), fc * (1 + band_fraction / 2), int(n_per_band))
        vals = []
        for zh in np.atleast_1d(np.asarray(hydrophone_depths_m, dtype=float)):
            h, s = lloyd.one_way(f, float(zh), float(source_depth_m), float(range_m), surf, layer)
            vals.append(np.abs(h) ** 2 + s)
        out.append(10.0 * np.log10(np.mean(vals)))
    out = np.asarray(out)
    return float(out[0]) if np.ndim(frequency) == 0 else out


def monopole_source_level_db(radiated_noise_level_db, frequency, source_depth_m: float, hydrophone_depths_m, range_m: float,
                             sound_speed: float = NOMINAL_SOUND_SPEED, surface=None, n_per_band: int = 1, band_fraction: float = 0.0):
    """Monopole source level (dB re 1 uPa^2 m^2, or per Hz for a spectrum) of a ship from its radiated-noise level
    (the received level plus 20 log10 of the direct slant range: spherical spreading only), measured in deep water at
    `hydrophone_depths_m`, horizontal `range_m`, from a nominal source depth `source_depth_m`:

        SL = RNL - 10 log10 mean(|H|^2 + S)        (`surface_image_gain_db`)

    Limits (tests/python/test_ambient.py): many wavelengths of path difference averaged across a band -> 1 + (R_d/R_s)^2
    (SL = RNL - 3 dB when R >> depths); k z_s z_h / R << 1 -> |H|^2 = (2 k z_s z_h / R_d)^2 (a dipole: SL far above RNL).
    The physics is the tree's (lloyd.py, ours on the textbook image model). Which source depth, hydrophone depths and
    averaging ISO 17208-2 prescribes was NOT read: they are inputs, and the averaging here (power over hydrophones,
    then over the band) is ours."""
    gain = surface_image_gain_db(frequency, source_depth_m, hydrophone_depths_m, range_m, sound_speed, surface, n_per_band, band_fraction)
    return np.asarray(radiated_noise_level_db, dtype=float) - gain


def ship_noise_at_receiver(frequency, ships, absorption_db_per_m=None):
    """Spectrum level (dB re 1 uPa^2/Hz) at a receiver from ships, summed in power: each ship {range_m, source
    spectrum `spectrum_db` (callable; default `merchant_ship_spectrum_db`), `offset_db`, `transmission_loss_db`
    (callable f -> dB; default spherical 20 log10 r plus `absorption_db_per_m(f)` r)}. Usable as an `extra` term."""
    f = np.asarray(frequency, dtype=float)
    levels = []
    for ship in ships:
        r = float(ship["range_m"])
        src = ship.get("spectrum_db") or merchant_ship_spectrum_db
        tl = ship.get("transmission_loss_db")
        loss = (np.asarray(tl(f), dtype=float) if tl is not None else
                20.0 * np.log10(r) + (np.asarray(absorption_db_per_m(f), dtype=float) * r if absorption_db_per_m is not None else 0.0))
        levels.append(np.asarray(src(f), dtype=float) + float(ship.get("offset_db", 0.0)) - loss)
    return _power_sum_db(levels)
