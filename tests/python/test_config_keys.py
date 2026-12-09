"""The scenario and sonar key table (python/gpusonar/config_keys.py, sonar-6u7a): every shipped file passes, an unknown
key at any level is refused by name with its path and the nearest known key, every declared key is read somewhere,
and every scenario key that docs/CONFIGURATION.md's tables name is declared."""

import inspect
import re
import warnings
from pathlib import Path

import pytest

from gpusonar import config, config_keys as ck, environment

ROOT = Path(__file__).resolve().parents[2]


def _names(schema, out=None) -> set:
    out = set() if out is None else out
    if isinstance(schema, (ck.Each, ck.MapOf)):
        _names(schema.schema, out)
    elif isinstance(schema, dict):
        for k, v in schema.items():
            out.add(k)
            _names(v, out)
    return out


@pytest.mark.parametrize("name", config.list_configs("scenarios"))
def test_every_shipped_scenario_passes(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ck.check_scenario(config.load_scenario_config(name, expand=False))
        ck.check_scenario(config.load_scenario_config(name))          # what the environment expansion writes in, too


def test_every_shipped_sonar_and_environment_and_deployment_chain_passes():
    for name in config.list_configs("sonars"):
        config.load_sonar_config(name)                                  # checked in the loader
    for name in config.list_configs("environments"):                   # delegated: environment.py's strict reader
        environment.load(name)
    from gpusonar import live
    for path in sorted((ROOT / "configs" / "deploy").glob("*.yaml")):  # delegated: the chain's own check (both engines)
        chain = config.load_yaml(path).get("chain") or {}
        live.check_keys(chain)


@pytest.mark.parametrize("cfg, path, near", [
    ({"recevier": {"noise_rms": 1.0}}, "recevier", "receiver"),
    ({"reverberation": [{"mu_db": -27.0, "texture_corr_m": 12.0}]}, r"reverberation\[0\]\.texture_corr_m", "correlation_length_m"),
    ({"reverberation": [{"mu_db": -27.0, "texture_tau_s": 4.0}]}, r"reverberation\[0\]\.texture_tau_s", "decorrelation_time_s"),
    ({"platform": {"motion": {"sway_rsm": 0.1}}}, r"platform\.motion\.sway_rsm", "sway_rms"),
    ({"scene": [{"type": "mesh", "primitive": "plate", "lx": 1.0, "reflecton": 1.0}]}, r"scene\[0\]\.reflecton", "reflection"),
    ({"sonar_overrides": {"receive": {"sample_rat": 1.0}}}, r"sonar_overrides\.receive\.sample_rat", "sample_rate"),
    ({"time_spread": {"surface": {"rms_hieght": 0.1}}}, r"time_spread\.surface\.rms_hieght", "rms_height"),
    ({"propagation": {"max_ordr": 2}}, r"propagation\.max_ordr", "max_order"),
    ({"synthesis": {"per_path_target": False}}, r"synthesis\.per_path_target", "per_path_targets"),
    ({"pings": {"cout": 3}}, r"pings\.cout", "count"),
])
def test_an_unknown_key_is_refused_with_its_path_and_the_nearest_known_key(cfg, path, near):
    with pytest.raises(ValueError, match=rf"scenario {path}: unknown key; did you mean '{near}'\?"):
        ck.check_scenario(cfg)


def test_the_escapes_pass():
    ck.check_scenario({"truth": {"anything": {"at": [1, 2]}},          # free-form
                       "_environment_filled": ["x"],                    # the package's own markers
                       "receiver": {"ambient_noise": {"sea_state": 3}}, "time_spread": {"surface": {"sea_state": 4}},
                       "environment": "coastal_12c"})                  # a section given by name: its reader's business
    with pytest.raises(ValueError, match="sea_state"):                  # only where wind_speed is accepted
        ck.check_scenario({"pings": {"sea_state": 3}})


def test_the_loaders_refuse_an_unknown_key():
    with pytest.raises(ValueError, match=r"scenario recevier: unknown key; did you mean 'receiver'\?"):
        config.load_scenario_config("fls_120k_transit", {"recevier": {"noise_rms": 1.0}})
    with pytest.raises(ValueError, match=r"sonar receive\.windw: unknown key; did you mean 'window'\?"):
        config.load_sonar_config("flank_32", {"receive": {"windw": {"range": [1.0, 2.0]}}})
    with pytest.raises(ValueError, match=r"scenario reverberation\[0\]\.texture_corr_m: unknown key"):
        environment.apply_to_scenario({"reverberation": [{"mu_db": -27.0, "texture_corr_m": 12.0}]}, {"sound_speed": 1500.0})


def test_every_declared_key_is_read_somewhere():
    """A key in the table that no code reads would be accepted and then do nothing: the fault the table is there to
    stop. Keys taken from the providers' signatures and dataclass fields are read by construction."""
    from gpusonar.sim.targets import Highlight
    import dataclasses
    by_signature = set(ck._propagation_keys()) | set(ck._ocean_environment_keys()) | {f.name for f in dataclasses.fields(Highlight)}
    text = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "python" / "gpusonar").rglob("*.py") if p.name != "config_keys.py")
    unread = sorted(n for n in _names(ck.scenario_schema()) | _names(ck.sonar_schema())
                    if n not in by_signature and f'"{n}"' not in text and f"'{n}'" not in text)
    assert unread == []


def test_the_sections_left_open_are_these():
    """Sections not walked to the bottom (any key passes there). Only shrink this list on purpose."""
    assert set(ck.open_sections()) == {"sources[].signal"}


# Words in the first column of docs/CONFIGURATION.md's scenario tables that are values, not keys: tiers, item types,
# model names, a module name.
VALUE_WORDS = {"free_field", "image_source", "sediment", "refracted", "eigenray", "eigenray3d",
               "points", "polar_grid", "target", "mesh", "seafloor", "wire", "plate", "sphere", "cylinder", "hull", "cable",
               "sea_surface", "boat", "ship_wake", "debris", "volume", "box", "pool", "rocks",
               "lambert", "chapman_harris", "kraus_surface", "searay_bottom", "bubble_layer_surface", "fluid_sediment",
               "dahl_1999_bistatic", "bragg_capillary", "pebbles", "rock", "reverb_specular", "fitted", "k", "bistatic",
               "ship_signature", "apl_1994", "hall_novarini", "bubble_saturation", "true", "false", "seconds"}


def _documented_problems(lines) -> set:
    """Scenario keys named in the first column of the tables between "## Scenario files" and "## Units and
    conventions" that the table does not declare: a dotted path rooted at a top-level key must resolve; any other
    key-like word must be declared somewhere (or be a section reader's own key, or a value word)."""
    schema = ck.scenario_schema()
    names = _names(schema) | set(environment.FIELDS) | set(environment.ALIASES) | {"sea_state"}
    from gpusonar.sim import basin, reverb, sources, timespread
    from gpusonar.sonar import CROSS_PING_KEYS
    names |= set(basin._KNOWN) | set(reverb.STATISTICS_KEYS) | set(sources.SHIP_SIGNATURE_KEYS) | set(CROSS_PING_KEYS)
    names |= set(timespread.CoherentPhase._KEYS) | {"knot_interval", "oversample", "rms_speed", "rms_vertical_speed"}

    def resolves(path):
        s = schema
        for part in path.split("."):
            if isinstance(s, (ck.Each, ck.MapOf)):
                s = s.schema
            if not isinstance(s, dict):
                return True
            if part.replace("[]", "") not in s:
                return False
            s = s[part.replace("[]", "")]
        return True
    bad = set()
    for line in lines:
        if not line.startswith("|") or line.startswith("| ---"):
            continue
        for tok in re.findall(r"`([^`]+)`", line.split("|")[1]):
            if "(" in tok or "/" in tok:
                continue
            m = re.match(r"^([a-z_][a-z0-9_]*(?:\[\])?(?:\.[a-z_][a-z0-9_]*(?:\[\])?)+)", tok)
            rest = tok
            if m and m.group(1).split(".")[0].replace("[]", "") in schema:
                if not resolves(m.group(1)):
                    bad.add(m.group(1))
                rest = tok[m.end():]
            for k in re.findall(r"(?:^|[{,]\s*)([a-z_][a-z0-9_]*)(?=\s*(?:[:,}]|$))", rest.strip()):
                if len(k) > 1 and k not in names and k not in VALUE_WORDS:
                    bad.add(k)
    return bad


def test_every_scenario_key_the_configuration_document_names_is_declared():
    lines = (ROOT / "docs" / "CONFIGURATION.md").read_text(encoding="utf-8").splitlines()
    a = lines.index("## Scenario files")
    b = next(i for i, line in enumerate(lines) if line.startswith("## Units and conventions"))
    assert _documented_problems(lines[a:b]) == set()
    # The check sees the fault of the audit (D-387 B1): the document named keys that no code reads.
    assert _documented_problems(["| `texture_corr_m`, `texture_tau_s` | texture |",
                                 "| `reverberation[].texture_corr_m` | x |"]) == {"texture_corr_m", "texture_tau_s",
                                                                                 "reverberation[].texture_corr_m"}


def test_adding_a_key_is_one_line():
    """The tuples are plain literals in config_keys.py (one name a line away from the next)."""
    src = inspect.getsource(ck)
    for name in ("SCENARIO_TOP", "REVERBERATION_ITEM", "SCENE_ITEM", "SYNTHESIS", "PLATFORM", "RECEIVE", "WAVEFORM"):
        assert re.search(rf"^{name} = \(", src, re.M), name
