"""The reverberation scattering laws on the C++ engine (sonar-7n1z; the D-378 C++20 laws, libs/sim/src/acoustic_laws.cpp).

`simulator.reverberation_item_strength` turns a `reverberation` item into its law (the Python functions of
sim/surface.py and sim/bottom.py). On the C++ engine that law is evaluated by `core.sim_surface_strength` /
`core.sim_bottom_strength` instead, with the same parameters; the Python constructor still runs first, so its checks
and warnings are given as before. The two agree to rounding: D-378 measured relative differences up to 7e-14 on these
laws (tests/python/test_sim_cpp_acoustic_laws.py), and tests/python/test_laws_cpp.py holds the item-level closures
here to 1e-10 (1.09e-11 measured at worst, the small-slope sediment law near 0.5 deg grazing). The NumPy engine (`GPUSONAR_SIM_ENGINE=numpy`) keeps the Python laws, the reference. Not wired: `volume`
layers and Lambert items (a constant or sin x sin law, nothing to port), and anything without a C++ twin (the law is
then returned unchanged). `GPUSONAR_SIM_LAWS=python` keeps the Python laws on the C++ engine (for before/after).
"""

from __future__ import annotations

import numpy as np

from . import engine as _engine

SURFACE_MODELS = ("chapman_harris", "kraus_surface", "searay_bottom", "bubble_layer_surface", "dahl_1999_bistatic",
                  "bragg_capillary")
_SEDIMENT_KEYS = ("rho", "nu", "delta", "w2", "gamma2", "sigma2")
_SEDIMENT_OPTIONS = ("roughness_model", "small_scale_kh", "shadowing", "volume_model", "slope_average")


def _surface_kw(item: dict) -> dict | None:
    m = item.get("model")
    rule = item.get("bistatic_rule", "geometric_mean")
    if m in ("chapman_harris", "kraus_surface"):
        return dict(wind_speed=float(item["wind_speed"]), model=m, cap=item.get("cap"), bistatic_rule=rule)
    if m == "searay_bottom":
        return dict(wind_speed=0.0, model=m, bottom_type=item["bottom_type"], bistatic_rule=rule)
    if m == "bubble_layer_surface":
        return dict(wind_speed=float(item["wind_speed"]), model=m, extinction=item.get("extinction", "dahl_1997"),
                    facet_attenuation=bool(item.get("facet_attenuation", True)), bistatic_rule=rule)
    if m == "dahl_1999_bistatic":
        return dict(wind_speed=float(item["wind_speed"]), model=m, extinction=item.get("extinction", "dahl_1997"),
                    subtract_coherent=bool(item.get("subtract_coherent", False)))
    if m == "bragg_capillary":
        return dict(wind_speed=float(item["wind_speed"]), model=m, extinction=item.get("extinction", "hall_novarini"),
                    whitecap_onset_m_s=float(item.get("whitecap_onset_m_s", 3.5)))
    return None


# The option values libs/sim/src/acoustic_laws.cpp knows (D-378): an item naming another (the Python-only Mourad and
# Jackson 1989 roughness or volume term, opt-in) keeps its Python law on the C++ engine instead of failing there.
_CPP_BOTTOM_OPTIONS = {
    "roughness_model": ("none", "lambert", "perturbation", "kirchhoff", "small_slope", "composite", "combined",
                        "williams_jackson_1998"),
    "volume_model": ("none", "stockhausen", "williams_jackson_1998", "spectral_3d"),
    "slope_average": ("isotropic_2d", "book_1d"),
    "shadowing": ("wagner", "none"),
}


def _bottom_kw(item: dict) -> dict | None:
    if item.get("model") != "fluid_sediment":
        return None
    if any(item.get(k) is not None and item[k] not in known for k, known in _CPP_BOTTOM_OPTIONS.items()):
        return None
    from . import bottom as bottom_model
    spectral = bottom_model.item_volume_spectral(item)
    keys = tuple(k for k in _SEDIMENT_KEYS if k != "sigma2" or not spectral or k in item)
    kw = {k: float(item[k]) for k in keys}
    kw.update({k: (item[k] if k != "small_scale_kh" else float(item[k])) for k in _SEDIMENT_OPTIONS if k in item})
    kw.update(spectral)
    return kw


# Grazing angles at which the Python law is evaluated once before its C++ twin replaces it (rad).
_CHECK_GRAZING = np.radians(np.linspace(0.5, 89.5, 90))


def _python_checks(strength, bistatic: bool) -> None:
    """Evaluate the Python law once, on a grid of grazing angles (and the monostatic azimuth for a bistatic law), and
    discard the values: the Python laws are lazy, so their checks and range warnings (dahl_1997's 26.5-70 kHz fit,
    `bubble_layer_surface_db`'s stated range, ...) are raised only when a law is evaluated, which on the C++ engine it
    never was (wave-10 integration). The numbers the C++ closure returns are not touched."""
    g = _CHECK_GRAZING
    if bistatic:
        strength(g, g, np.pi)
    else:
        strength(g, g)


def strength_on_engine(item: dict, frequency: float, sound_speed: float, strength):
    """`strength` (the Python law of `item`) as the C++ engine evaluates it: a closure over the C++ law with the same
    parameters and the same signature (with `azimuth` when the Python one takes it), or `strength` itself on the NumPy
    engine, for an item without a C++ twin, or when the module lacks the bindings."""
    import os
    if strength is None or _engine.resolve(None) != "cpp" or os.environ.get("GPUSONAR_SIM_LAWS", "").lower() == "python":
        return strength
    core = _engine.core
    from .reverb_bistatic import takes_azimuth
    bistatic = takes_azimuth(strength)
    if (_surface_kw(item) is not None and hasattr(core, "sim_surface_strength")) or \
            (_bottom_kw(item) is not None and hasattr(core, "sim_bottom_strength")):
        _python_checks(strength, bistatic)
    surface_kw = _surface_kw(item)
    if surface_kw is not None and hasattr(core, "sim_surface_strength"):
        if bistatic:
            return lambda g_in, g_out, azimuth=np.pi, *, _k=surface_kw: _engine.call(  # noqa: E731
                "sim_surface_strength", g_in, g_out, frequency=float(frequency), sound_speed=float(sound_speed),
                phi=azimuth, **_k)
        return lambda g_in, g_out, *, _k=surface_kw: _engine.call(  # noqa: E731
            "sim_surface_strength", g_in, g_out, frequency=float(frequency), sound_speed=float(sound_speed), **_k)
    bottom_kw = _bottom_kw(item)
    if bottom_kw is not None and hasattr(core, "sim_bottom_strength"):
        if bistatic:
            return lambda g_in, g_out, azimuth=np.pi, *, _k=bottom_kw: _engine.call(  # noqa: E731
                "sim_bottom_strength", g_in, g_out, float(frequency), float(sound_speed), phi=azimuth, **_k)
        return lambda g_in, g_out, *, _k=bottom_kw: _engine.call(  # noqa: E731
            "sim_bottom_strength", g_in, g_out, float(frequency), float(sound_speed), **_k)
    return strength
