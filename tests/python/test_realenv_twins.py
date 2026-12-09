"""Realistic-environment twins (sonar-umqd; the owner, 2026-12-08: "add new twins, change nothing").

Each `<base>_realenv.yaml` is a new scenario beside a shipped one that differs from it only in its environment (a
depth-varying sound-speed profile, bed relief where the scene has something for relief to act on) and in the tier that
can carry that environment (`refracted` or `eigenray`). These checks need no simulation: they hold the files to that
promise. The record-level differences, base against twin, are in docs/tasks/REALENV_TWINS.md (measured once, ours).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gpusonar.config import load_scenario_config, load_yaml

ROOT = Path(__file__).resolve().parents[2]
SCEN = ROOT / "configs" / "scenarios"
TWINS = sorted(p.stem for p in SCEN.glob("*_realenv.yaml"))

# What a twin may change against its base: the water and the bed, the tier that carries them and that tier's own
# propagation keys, the form of the bottom reverberation that takes relief (`geometry: bistatic`), the seabed item's
# level `slope` (a bed with `bathymetry` takes none), the base's flat-bed truth table, and its own name and notes.
ALLOWED = {"name", "environment", "fidelity", "bathymetry", "propagation", "reverberation", "scene", "truth",
           "unconfirmed", "base"}


def _base_of(twin: str) -> str:
    return twin[: -len("_realenv")]


def test_the_set_is_representative_and_small():
    # The owner: about 2-3 each for FLS, SAS, long-range active and passive, 8-12 in all.
    assert 8 <= len(TWINS) <= 12, TWINS
    passive = [t for t in TWINS if load_yaml(SCEN / f"{_base_of(t)}.yaml").get("pings", {}).get("transmit", True) is False]
    fls = [t for t in TWINS if t.startswith("fls_")]
    sas = [t for t in TWINS if t.startswith("sas_")]
    active_lr = [t for t in TWINS if t not in passive + fls + sas]
    assert len(fls) >= 2 and len(sas) >= 2 and len(active_lr) >= 2 and len(passive) >= 2, (fls, sas, active_lr, passive)


@pytest.mark.parametrize("twin", TWINS)
def test_a_twin_differs_from_its_base_only_in_its_environment(twin):
    base = _base_of(twin)
    assert (SCEN / f"{base}.yaml").is_file(), base
    b = load_scenario_config(base, expand=False)
    t = load_scenario_config(twin, expand=False)
    changed = {k for k in set(b) | set(t) if b.get(k) != t.get(k)}
    assert changed <= ALLOWED, sorted(changed - ALLOWED)
    for key in ("sonar", "sonar_overrides", "platform", "pings", "sources", "receiver", "seed", "time_spread"):
        assert b.get(key) == t.get(key), key
    # the scene: the same items, at most the seabed's level `slope: [0, 0]` dropped
    strip = lambda items: [{k: v for k, v in i.items() if not (k == "slope" and list(v) == [0.0, 0.0])} for i in items or []]  # noqa: E731
    assert strip(b.get("scene")) == strip(t.get("scene"))
    # the reverberation: the same laws, at most `geometry: bistatic` added (the form that lies on relief)
    drop = lambda items: [{k: v for k, v in i.items() if k != "geometry"} for i in items or []]  # noqa: E731
    assert drop(b.get("reverberation")) == drop(t.get("reverberation"))


@pytest.mark.parametrize("twin", TWINS)
def test_a_twin_has_a_depth_varying_profile_on_a_tier_that_uses_it(twin):
    cfg = load_scenario_config(twin)
    assert cfg["fidelity"] in ("refracted", "eigenray"), cfg["fidelity"]
    env = cfg["environment"]
    speed = np.asarray(env["profile"]["speed"], dtype=float)
    assert np.ptp(speed) > 0.3, "isovelocity: not a twin of the water"
    typed = load_scenario_config(twin, expand=False)["environment"]
    assert typed.get("illustrative") is True and "sonar-umqd" in str(typed.get("note", "")), "say what it is modelled on"
    # the speed the record carries is the profile's at the sonar
    assert speed.min() - 1e-6 <= env["sound_speed"] <= speed.max() + 1e-6
    base = load_scenario_config(_base_of(twin))
    assert abs(env["sound_speed"] - base["environment"]["sound_speed"]) > 0.1


@pytest.mark.parametrize("twin", TWINS)
def test_relief_reaches_what_shows_it(twin):
    # A twin with `bathymetry` puts it where the record can show it: the bottom reverberation (bistatic, the form
    # that takes relief), the scatterer seabed, or the eigenray paths (N x 2-D). A twin without it says why.
    raw = load_yaml(SCEN / f"{twin}.yaml")
    cfg = load_scenario_config(twin)
    if raw.get("bathymetry") is None:
        assert "no relief" in (SCEN / f"{twin}.yaml").read_text().lower(), "a flat bed must be explained in the header"
        return
    users = [i for i in cfg.get("reverberation") or [] if i.get("bathymetry") is not None]
    users += [i for i in cfg.get("scene") or [] if i.get("bathymetry") is not None]
    if cfg["fidelity"] in ("eigenray", "refracted"):         # refracted: the paths over the bed since sonar-mrjd
        assert cfg["propagation"].get("bathymetry") == raw["bathymetry"]
        users.append("paths")
    assert users, "relief written in that nothing reads"
    assert all(i.get("geometry") == "bistatic" for i in cfg.get("reverberation") or [] if isinstance(i, dict) and i.get("bathymetry"))


def test_no_base_scenario_names_its_twin():
    # "change nothing": the bases are not edited; the twin points at the base, never the other way.
    for twin in TWINS:
        assert twin not in (SCEN / f"{_base_of(twin)}.yaml").read_text()


def test_the_geometry_diagram_draws_a_twins_relief(tmp_path, monkeypatch):
    # tools/scenario_diagrams.py draws a scenario-wide `bathymetry` (plan contours, the bed along the boresight) on the
    # refracted and eigenray tiers too, not only on eigenray3d (sonar-umqd; before, these twins showed a level bed).
    import importlib.util
    spec = importlib.util.spec_from_file_location("scenario_diagrams_rt", ROOT / "tools" / "scenario_diagrams.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    kept = []
    monkeypatch.setattr(tool.plt, "close", lambda fig=None: kept.append(fig))
    out = tmp_path / "g.png"
    tool.draw("fls_170k_traffic_realenv", out)
    assert out.is_file() and out.stat().st_size > 5_000
    texts = [t.get_text() for f in kept if f is not None for ax in f.axes for t in ax.texts]
    assert any("relief along the boresight" in t for t in texts), texts
    for f in kept:
        if f is not None:
            tool.plt.figure(f.number)
    monkeypatch.undo()
    tool.plt.close("all")

# --- opt-in: base against twin, measured (GPUSONAR_REALENV_MEASURE=1; the GPU job, a few minutes on an L4) ----------

@pytest.mark.skipif(__import__("os").environ.get("GPUSONAR_REALENV_MEASURE") != "1",
                    reason="opt-in measurement (GPUSONAR_REALENV_MEASURE=1): every base and twin, printed, not asserted")
@pytest.mark.parametrize("twin", TWINS)
def test_measure_base_against_twin(twin, capsys):
    import importlib.util
    import json
    import os
    spec = importlib.util.spec_from_file_location("realenv_compare", ROOT / "tools" / "realenv_compare.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    pings = int(os.environ.get("GPUSONAR_REALENV_PINGS", "0")) or None
    rows = [tool.measure(n, pings, "auto") for n in (_base_of(twin), twin)]
    with capsys.disabled():
        for r in rows:
            print("\nREALENV " + json.dumps(r))
    assert rows[1]["c_record"] != rows[0]["c_record"]
