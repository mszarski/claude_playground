"""The keys a scenario file, and a sonar file, may carry: one declared table, checked where they are read (sonar-6u7a).

A key the table does not know is REFUSED by name, with its path and the nearest known key: before this, a misspelt key
(`recevier:`, or the `texture_corr_m` that docs/CONFIGURATION.md once named) ran at its default without a word.

Where the check runs: `config.load_scenario_config` and `config.load_sonar_config` (every named or file config, after
`base:` inheritance and overrides) and `environment.apply_to_scenario`, which every reader of a scenario dict goes
through (`run_scenario`, the link budget, the scene views, simcal). The live chain's keys are not here: `live.check_keys`
and libs/live (`core.LiveChainCpp`, options.cpp) refuse them already, the same in both engines (sonar-6hf).

ADDING A KEY is one line: put its name in the tuple of its section below (`REVERBERATION_ITEM`, `SCENE_ITEM`, ...), or,
for a new sub-mapping, add `name=keys(...)` to the section's call. Then document it in docs/CONFIGURATION.md;
tests/python/test_config_keys.py checks that every key named here is read somewhere in python/gpusonar and that every
scenario key the document's tables name is here.

How a section is declared:
- `keys("a", "b", c=<schema>)`: a mapping with exactly these keys; a plain name's value is not descended.
- `Each(schema)`: a list whose mappings are each checked with `schema`.
- `MapOf(schema)`: a mapping of free names (a layout name, a target index) whose values are checked with `schema`.
- `FREE`: a free-form section (the escape for annotations): `truth` (what a test or document expects to find).
- `Delegated(where)`: the section's own reader refuses an unknown key by name already (`environment`, its fields, in
  environment.py), so it is not walked twice here.
- `Open(why)`: not enumerated yet; any key passes. `OPEN` lists them, and the test holds that list, so it only
  shrinks on purpose.

Everywhere: a key that starts with `_` is the package's own marker (`_environment_filled`, written by
`environment.expand_scenario`) and passes; `sea_state` is accepted in every mapping that accepts `wind_speed`
(`acoustics.resolve_sea_state` turns one into the other). Only mappings are checked: a section given as a name
(`environment: coastal_12c`) or a number (`bubble_loss_db: 3.0`) is its reader's business.
"""

from __future__ import annotations

import difflib
import functools


class Each:
    def __init__(self, schema):
        self.schema = schema


class MapOf:
    def __init__(self, schema):
        self.schema = schema


class Delegated:
    def __init__(self, where: str):
        self.where = where


class Open:
    def __init__(self, why: str):
        self.why = why


class _Free:
    def __repr__(self):
        return "FREE"


FREE = _Free()


def keys(*names, **sub) -> dict:
    """A mapping section: `names` are plain keys (values not descended), `sub` keys with a schema of their own."""
    out = {str(n): None for n in names}
    out.update(sub)
    return out


# --- scenario sections (literal tuples: add a key here) ------------------------------------------------------------

SCENARIO_TOP = ("base", "name", "title", "note", "sonar", "fidelity", "seed", "absorption", "compression_level",
                "unconfirmed", "confirmed", "target_pose_history_s")
PLATFORM = ("position", "velocity", "rpy", "rates", "speed", "stop_and_go", "tx_position", "tx_rpy", "tx_velocity",
            "ins_rate", "pose_history_s", "attitude_rate_hz")
PLATFORM_LEG = ("start", "heading_deg", "pings", "length")
PLATFORM_MOTION = ("sway_rms", "heave_rms", "correlation_pings", "nav_knows_disturbance", "dvl_altitude_noise",
                   "seafloor_depth")
POSE_TICK = ("t", "position", "rpy", "velocity", "rates")
PINGS = ("count", "interval", "start_ns", "transmit")
RECEIVER = ("noise_rms", "adc")
AMBIENT_NOISE = ("model", "level_db", "wind_speed", "shipping", "spectrum", "coherence", "components", "extra",
                 # model: fitted (sim/noise_fit.py)
                 "file", "gain_db", "channels", "include_tones", "allow_uncovered",
                 "rain_rate_mm_hr")   # sonar-z25q: rain noise, Ma, Nystuen and Lien (2005)
AMBIENT_STATISTICS = ("model", "shape", "alpha", "common", "correlation_time")
SYNTHESIS = ("beam_floor_db", "per_path_targets", "per_path_shadows", "exact_ray_doppler", "per_path_refracted",
             "hfm_reseed_interval", "static_scatterers")
TIME_SPREAD = ("taps", "min_spacing", "max_spacing", "max_taps", "coherence_length", "seed", "incoherent",
               "angle_spread", "decay_time", "doppler", "doppler_spectrum", "doppler_lines", "multi_bounce", "tap_shape",
               "texture_rate", "tail_quantile", "slope_tail", "frequency")
TIME_SPREAD_BOUNDARY = ("wind_speed", "rms_height", "mean_square_slope", "rms_vertical_speed", "height_scale",
                        "slope_law", "slope_tail")
BUBBLE_LOSS = ("model", "wind_speed", "frequency")
REVERBERATION_ITEM = (
    "model", "boundary", "boundary_z", "mu_db", "offset_db", "geometry", "n_azimuth", "n_elevation", "max_doppler_bins",
    "azimuth_subsamples", "guard", "band_taper", "shadowing", "bottom_bounces", "relief_multi_bounce", "doppler",
    "exclude_specular", "max_range", "wind_speed",
    # K texture (sim/reverb.py WorldTexture)
    "k_shape", "correlation_length_m", "decorrelation_time_s", "world_seed",
    # empirical and bubble-layer surface laws, searay bottom (sim/surface.py)
    "cap", "bistatic_rule", "bottom_type", "extinction", "facet_attenuation", "subtract_coherent", "whitecap_onset_m_s",
    # fluid_sediment (sim/bottom.py)
    "sediment", "sediment_file", "rho", "nu", "delta", "w2", "gamma2", "sigma2", "roughness_model", "small_scale_kh",
    "slope_average", "volume_model", "w3", "gamma3", "mu", "rho_rk", "anisotropy_z", "cutoff_k0",
    # volume layer
    "layer", "sv_db")
STRENGTH_MAP = ("range", "offset_db", "azimuth_deg", "origin")
BATHYMETRY = ("x", "y", "depth", "step", "range", "azimuth_deg", "origin")
SCENE_ITEM = (                       # one union over the item types (sim/scene.py build_scene and the readers it calls)
    "type", "label", "velocity", "amplitude", "target_strength_db", "occlude", "cast_shadow", "origin", "heading_deg",
    "pitch_deg", "roll_deg", "turn_rate_deg", "seed",
    # points, polar_grid, wire, volume, box, pool
    "positions", "forward", "across", "ranges", "bearings_deg", "depth_offset", "start", "end", "spacing", "min", "max",
    "count", "rms_amplitude", "z_range",
    # Lambert surfaces: plate, sphere, cylinder, cable, hull, rocks, debris, seafloor, sea_surface
    "density", "mu_db", "edge_u", "edge_v", "centre", "radius", "caps", "waypoints", "length", "beam", "depth", "keel_down",
    "x_range", "y_range", "radius_range", "size_range", "lambert_mu_db", "model", "slope", "isotropic_db", "coherent",
    "waves", "frozen", "offset_db", "sediment", "sediment_file", "rho", "nu", "delta", "w2", "gamma2", "sigma2",
    "synthesis",                     # seafloor: points (default) | convolution (sim/fast_seabed.py, sonar-43ov)
    # boat
    "draft", "keel_depth", "keel_density", "propeller_points", "propeller_ts_db",
    # target (sim/targets.py HighlightTarget)
    "common_center", "random_position")
MESH = (                             # a mesh item or a target's mesh shape (sim/targets.py, sim/mesh_targets.py mesh_from_config)
    "self_shadow", "sbr_bounces", "sbr_max_edge_m", "sbr_subdivisions", "reflection", "two_sided", "scale", "mesh_object",
    "obj", "file", "obj_text", "vertices", "faces", "primitive", "shape", "geometry", "mesh_kind", "lx", "ly", "lz", "width",
    "normal", "size", "leg_m", "leg", "height_m", "height", "angle_deg", "edge_m", "edge", "boresight", "apex", "radius_m",
    "n_azimuth", "axis", "radius_bottom_m", "radius_top_m", "length_m", "beam_m", "depth_m", "deckhouse", "cargo_hold",
    "mast", "n_stations", "n_waterlines", "reference", "max_edge_m", "centre", "length", "radius", "caps", "cast_shadow",
    "material", "max_sagitta_m", "roughness_rms_m", "deckhouse_position",   # sonar-r6hk
    "edge_diffraction", "edge_element_m", "edge_min_dihedral_deg",           # opt-in edge diffraction (sonar-r6hk)
    "roughness", "roughness_bounces",  # named hull roughness (Schultz 2007 Table I); first | all bounces (sonar-h5es)
    # small_craft_hull / displacement_hull (sim/hull_forms.py, sonar-ba7d)
    "form", "keel", "rudder", "shaft", "propeller", "cabin", "waterline_cut", "draft_m", "n_girth")
HULL_FORM = Delegated("sim/hull_forms.py hull_form: FORM_KEYS (configs/meshes/hull_forms.yaml)")
SCENE_DIFFUSE = ("density", "lift_m", "mu_db", "max_down_cos")
SCENE_BOAT_WAKE = ("count", "length", "spread", "depth", "strength_db_per_m")
SCENE_RIPPLES = ("amplitude", "wavelength", "direction_deg")
SCENE_WAVE = ("amplitude", "wavelength", "direction_deg", "phase")
SCENE_SPECTRUM = ("significant_height", "wind_speed", "direction_deg", "spread_deg", "components")
TARGET_SHAPE = ("shape", "start", "end", "radius", "caps", "spacing", "resolved", "centre", "edge_u", "edge_v", "normal",
                "origin", "reflection", "two_sided", "cast_shadow", "self_shadow", "sbr_bounces", "sbr_max_edge_m",
                "sbr_subdivisions")
ASPECT_TABLE = ("aspect_deg", "elevation_deg", "ts_db")
HIGHLIGHT_RESPONSE = ("frequency", "magnitude_db", "phase_deg")
SOURCE_ITEM = ("label", "origin", "position", "velocity", "heading_deg", "turn_rate_deg", "trajectory", "signal")

# --- sonar sections -------------------------------------------------------------------------------------------------

SONAR_TOP = ("base", "name", "mode", "build", "nominal_sound_speed", "unconfirmed", "confirmed")
SONAR_PLATFORM = ("depth_m", "height_m", "kind", "max_depth_m", "mounting", "name", "row_baseline_m", "span_m", "static",
                  "usable_span_m")
ARRAY = ("layout", "count", "pitch", "axis", "boresight", "origin", "positions", "interleave", "look", "element_width",
         "element_height", "beamwidth_az", "beamwidth_el")
ARRAY_ROW = ("up", "out", "along", "count", "pitch", "positions")
FOV = ("horizontal_deg", "vertical_deg", "tilt_up_deg", "applied")
TRANSMIT = ("kind", "boresight", "beamwidth_az", "beamwidth_el", "aperture_width", "aperture_height", "lever_arm",
            "default_beam", "monitor_channel", "ringdown_s", "subaperture_level_mode")
TRANSMIT_LINE = ("axis", "count", "pitch", "length", "width")
WAVEFORM = ("type", "f_start", "f_stop", "duration", "window_alpha", "amplitude", "source_level_db_rms",
            "source_level_db", "source_energy_db", "source", "samples", "file", "sample_rate", "dataset", "carrier",
            "oversample", "interp_taps", "interp_window", "interp_beta", "gain_knots", "table_factor",
            "replica_sample_rate", "normalise", "tone_halfwidth_hz", "code", "degree", "rolloff", "taps", "steps",
            "echo_synthesis")
WAVEFORM_SEGMENT = ("kind", "frequency", "frequencies", "f_start", "f_stop", "duration", "window_alpha", "energy_share",
                    "source_energy_db", "comb_phase")
RECEIVE = ("kind", "sample_rate", "adc_bits", "adc_full_scale", "board_size", "gain_db", "sensitivity_db",
           # refused by sonar.py with where the model is (NOT_SIMULATED_RECEIVE_KEYS): known here so that its message shows
           "highpass_corner_hz", "bandpass_hz")
SELF_NOISE = ("noise_figure_db", "efficiency", "temperature_k", "level_db", "reference_source_level_db")   # sonar-lhd7
RECEIVE_WINDOW = ("range", "start", "samples")   # start/samples: sonar.py SonarModel.window, when `range` is absent
RECEIVE_TVG = ("time", "gain_db")
RECEIVE_GAIN_RAMP = ("model", "ramp_us", "start_db", "start_us")
RECEIVE_BOARD = ("first", "count", "clock_drift_ppm", "clock_offset", "jitter_rms", "reference_channel")
RECEIVE_REFERENCE = ("channels", "dedicated", "duration", "f_start", "f_stop", "lead", "level", "mode", "tail")
RAIL = ("step",)


def _union(*groups) -> tuple:
    out = []
    for g in groups:
        out += [str(k) for k in g if str(k) not in out]
    return tuple(out)


@functools.lru_cache(maxsize=None)
def sonar_schema() -> dict:
    """The sonar file's table. Sub-sections whose keys a reader already declares take them from there."""
    from .sonar import SHORT_RANGE_KEYS
    from .sim.waveform import _TRAIN_KEYS
    waveform = keys(*_union(WAVEFORM, _TRAIN_KEYS), segments=Each(keys(*WAVEFORM_SEGMENT)))
    array_base = keys(*ARRAY, rows=Each(keys(*ARRAY_ROW)))
    window = keys(*RECEIVE_WINDOW)
    return keys(
        *SONAR_TOP,
        array=dict(array_base, layout_choice=None, layouts=MapOf(array_base)),
        fov=keys(*FOV),
        transmit=keys(*TRANSMIT, waveform=waveform, line=keys(*TRANSMIT_LINE),
                      beams=Delegated("transmit_beams.py validate: a beam's unknown keys are refused"),
                      schedule=Delegated("transmit_beams.py _coded_schedule: CODED_KEYS"),
                      direct_path=Delegated("sim/sources.py direct_path_config: unknown keys are refused")),
        receive=keys(*RECEIVE, self_noise=keys(*SELF_NOISE), window=window, tvg=keys(*RECEIVE_TVG), gain_ramp=keys(*RECEIVE_GAIN_RAMP),
                     boards=Each(keys(*RECEIVE_BOARD)), mux=keys(groups=Each(keys("first", "count"))),
                     reference=keys(*RECEIVE_REFERENCE),
                     overload=Delegated("sim/receiver.py overload_config: OVERLOAD_KEYS, STAGE_KEYS, gain_switch"),
                     analog_filter=Delegated("sim/receiver.py: ANALOG_FILTER_KEYS"),
                     impairments=Delegated("sim/receiver.py: IMPAIRMENTS_KEYS"),
                     element_errors=Delegated("sim/receiver.py: ELEMENT_ERRORS_KEYS")),
        short_range=keys(*SHORT_RANGE_KEYS, waveform=waveform, window=window,
                         cross_ping=Delegated("sonar.py check_cross_ping: CROSS_PING_KEYS")),
        platform=keys(*SONAR_PLATFORM),
        rail=keys(*RAIL),
        hardware=FREE,
    )


def _propagation_keys() -> tuple:
    """Every tier's `propagation` keys: the keyword arguments of the providers `propagation.make_provider` builds (an
    unknown one already fails there for most tiers, as a TypeError; the free_field tier ignored them)."""
    import inspect
    from .sim import propagation as prop
    from .sim.bellhop import BellhopProvider
    from .sim.bellhop3d import Bellhop3DProvider
    from .sim.own_rays import OwnRaysProvider
    from .sim.refraction import RefractedProvider
    # surface_loss: taken out of the block by environment.py _surface_loss_mode before a provider is built
    names = ["environment", "paths", "engine", "surface_loss", "kernel_speed"]   # kernel_speed: propagation.py _kernel_speed_option
    for cls in (prop.ImageSourceProvider, prop.SedimentProvider, RefractedProvider, BellhopProvider, OwnRaysProvider,
                Bellhop3DProvider):
        for p in inspect.signature(cls.__init__).parameters.values():
            if p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL) or p.name in ("self", "env", "sound_speed") or p.name in names:
                continue
            names.append(p.name)
    names += [k for k in prop._SEDIMENT_KEYS if k not in names]
    return tuple(names)


def _ocean_environment_keys() -> tuple:
    import inspect
    from .sim.bellhop import OceanEnvironment
    return tuple(p.name for p in inspect.signature(OceanEnvironment.__init__).parameters.values()
                 if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL))


@functools.lru_cache(maxsize=None)
def scenario_schema() -> dict:
    """The scenario file's table."""
    import dataclasses
    from .sim import wakes
    from .sim.targets import Highlight
    bathymetry = keys(*BATHYMETRY, plane=keys("depth", "slope", "point"),
                      seamount=keys("depth", "height", "center", "sigma"),
                      ridge=keys("depth", "height", "point", "azimuth_deg", "sigma"))
    tick = Each(keys(*POSE_TICK))
    boundary = keys(*TIME_SPREAD_BOUNDARY, bubble_loss_db=keys(*BUBBLE_LOSS))
    ship_wake = keys(*wakes._WAKE_KEYS)
    highlight = keys(*(f.name for f in dataclasses.fields(Highlight)),
                     response=keys(*HIGHLIGHT_RESPONSE),
                     aspect_table=keys(*ASPECT_TABLE))
    return keys(
        *SCENARIO_TOP,
        sonar_overrides=sonar_schema(),
        environment=Delegated("environment.py normalise (strict): its FIELDS and their older spellings"),
        environment_overrides=Delegated("environment.py: {dotted key: reason}; a name that no longer differs warns"),
        bathymetry=bathymetry,
        propagation=keys(*_propagation_keys(), environment=keys(*_ocean_environment_keys(), bathymetry=bathymetry),
                         bathymetry=bathymetry),
        time_spread=keys(*TIME_SPREAD, surface=boundary, bottom=boundary,
                         coherent_phase=Delegated("sim/timespread.py CoherentPhase._KEYS")),
        basin_reverberation=Delegated("sim/basin.py: _KNOWN"),
        reverberation=Each(keys(*REVERBERATION_ITEM, statistics=Delegated("sim/reverb.py check_statistics: STATISTICS_KEYS"),
                                strength_map=keys(*STRENGTH_MAP),
                                scatterer_motion=Delegated("sim/reverb.py add_reverberation: velocity, rms_speed, rms_vertical_speed, wind_speed"),
                                bathymetry=bathymetry)),
        scene=Each(keys(*_union(SCENE_ITEM, MESH, wakes._WAKE_KEYS), diffuse=keys(*SCENE_DIFFUSE), wake=keys(*SCENE_BOAT_WAKE),
                        hull_form=HULL_FORM,
                        hull_mesh=keys(*MESH, "label", "material", hull_form=HULL_FORM, diffuse=keys(*SCENE_DIFFUSE)),
                        ship_wake=ship_wake, ripples=keys(*SCENE_RIPPLES), waves=Each(keys(*SCENE_WAVE)),
                        spectrum=keys(*SCENE_SPECTRUM), bathymetry=bathymetry, highlights=Each(highlight),
                        shapes=Each(keys(*_union(TARGET_SHAPE, MESH), hull_form=HULL_FORM)), aspect_table=keys(*ASPECT_TABLE))),
        sources=Each(keys(*SOURCE_ITEM, stream=Delegated("sim/sources.py build_sources: knot_interval, oversample"),
                          signal=Open("sources[].signal: ship_signature's keys are refused by sim/sources.py "
                                      "(SHIP_SIGNATURE_KEYS); noise, tonals, waveform and file are not enumerated"))),
        platform=keys(*PLATFORM, legs=Each(keys(*PLATFORM_LEG)), motion=keys(*PLATFORM_MOTION),
                      raster=keys("x", "y"), pose_ticks=tick),
        target_pose_ticks=MapOf(tick),
        pings=keys(*PINGS, cross_ping=Delegated("sonar.py check_cross_ping: CROSS_PING_KEYS")),
        record=keys("environment_section"),
        receiver=keys(*RECEIVER, self_noise=keys(*SELF_NOISE), ambient_noise=keys(*AMBIENT_NOISE, statistics=keys(*AMBIENT_STATISTICS))),
        synthesis=keys(*SYNTHESIS),
        truth=FREE,
    )


# The sections not walked to the bottom: an unknown key there still runs at its default without a word (or is refused by
# the section's reader). tests/python/test_config_keys.py holds this list.
def open_sections() -> dict:
    out = {}

    def walk(schema, path):
        if isinstance(schema, Open):
            out[path] = schema.why
        elif isinstance(schema, (Each, MapOf)):
            walk(schema.schema, path + ("[]" if isinstance(schema, Each) else ".*"))
        elif isinstance(schema, dict):
            for k, v in schema.items():
                walk(v, f"{path}.{k}" if path else k)
    walk(scenario_schema(), "")
    walk(sonar_schema(), "sonar")
    return out


def nearest(key: str, known) -> str:
    """The known key nearest to `key`: difflib's ratio, plus a share for each of `key`'s words that begins a word of the
    candidate (`texture_corr_m` is nearest `correlation_length_m`, not `scatterer_motion`)."""
    words = [w for w in key.lower().split("_") if w]

    def score(cand: str) -> float:
        theirs = [w for w in cand.lower().split("_") if w]
        hits = sum(1 for w in words if any(t.startswith(w) or w.startswith(t) for t in theirs))
        return difflib.SequenceMatcher(None, key, cand).ratio() + 0.5 * hits / max(len(words), 1)
    return max((str(k) for k in known), key=score)


def _check(value, schema, path: str, what: str) -> None:
    if schema is None or schema is FREE or isinstance(schema, (Delegated, Open)):
        return
    if isinstance(schema, Each):
        if isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                _check(v, schema.schema, f"{path}[{i}]", what)
        return
    if isinstance(schema, MapOf):
        if isinstance(value, dict):
            for k, v in value.items():
                _check(v, schema.schema, f"{path}.{k}", what)
        return
    if not isinstance(value, dict):
        return
    for key, v in value.items():
        k = str(key)
        if k.startswith("_"):
            continue
        if k not in schema and not (k == "sea_state" and "wind_speed" in schema):
            where = f"{path}.{k}" if path else k
            raise ValueError(f"{what} {where}: unknown key; did you mean {nearest(k, schema)!r}? (nothing reads it, so it "
                             f"would run at its default; the keys are declared in python/gpusonar/config_keys.py and "
                             f"described in docs/CONFIGURATION.md)")
        _check(v, schema.get(k), f"{path}.{k}" if path else k, what)


def check_scenario(cfg: dict) -> dict:
    """Refuse a scenario mapping's unknown keys at any level (ValueError naming the key, its path and the nearest known
    key). Returns `cfg` unchanged."""
    _check(cfg, scenario_schema(), "", "scenario")
    return cfg


def check_sonar(cfg: dict, where: str = "sonar") -> dict:
    """The same for a sonar file (or the `sonar_overrides` of a scenario: `where`)."""
    _check(cfg, sonar_schema(), "", where)
    return cfg
