"""New-physics twins of shipped `eigenray` scenes (sonar-pygu): each is the base scene with exactly ONE new opt-in option
of our own tracer on. Each must build and run its eigenrays to the scene's target, differ from its base, and move in the
direction expected. Measured at the target (ours, sonar-pygu; incoherent one-way level over the five target points, all
on one grid node; twin minus base, the engine the module offers):

  flank_12km_gaussbeam               own_construction: gaussian        -0.16 dB (all five points)
  flank_12km_txpattern               own_source_pattern (illustrative)  -1.22 dB
  flank_env_summer_mud_60m_spline    environment.ssp_interpolation: S  -11.63 dB (-11.82 dB before sonar-nye6 traced the
                                                                         cubic itself; the spline's 1526 m/s overshoot at 6 m
                                                                         and 1470.5 m/s dip at 47 m bend the paths to the
                                                                         4 m target away)

Bounds (set after measuring): Gaussian within 0.5 dB of hat and not equal; the pattern lowers every point by at least
0.3 dB (no level above 0 dB in its table, so it can never raise one); the spline lowers it by at least 3 dB."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

TWINS = {"flank_12km_gaussbeam": "flank_12km", "flank_12km_txpattern": "flank_12km",
         "flank_env_summer_mud_60m_spline": "flank_env_summer_mud_60m"}


def _levels(name):
    from own_rays_vs_bellhop import build
    prov, src, _, cfg = build(name, "own")
    item = next(i for i in cfg["scene"] if i.get("positions"))
    pts = np.asarray(item["positions"], dtype=float)
    es = prov.eigenrays(src, pts)
    return prov, np.array([10.0 * np.log10(np.sum(np.abs(es.amplitude[k][es.valid[k]]) ** 2)) for k in range(len(pts))])


@pytest.mark.parametrize("twin", sorted(TWINS))
def test_twin_differs_from_its_base_in_the_expected_direction(twin):
    base_name = TWINS[twin]
    from gpusonar.config import load_scenario_config
    a, b = load_scenario_config(twin, None, expand=False), load_scenario_config(base_name, None, expand=False)
    # exactly one new option: the twin's propagation block is the base's plus one key
    pa, pb = dict(a["propagation"]), dict(b["propagation"])
    extra = set(pa) - set(pb)
    assert len(extra) == 1 and all(pa[k] == pb[k] for k in pb), (extra, pa, pb)
    rest = {k: v for k, v in a.items() if k not in ("name", "propagation")}
    assert rest == {k: v for k, v in b.items() if k not in ("name", "propagation")}
    prov, lt = _levels(twin)
    _, lb = _levels(base_name)
    d = lt - lb
    print(twin, "twin - base (dB):", np.round(d, 3))
    if twin.endswith("_gaussbeam"):
        assert prov.own_construction == "gaussian"
        assert np.all(np.abs(d) < 0.5) and np.any(d != 0.0)
    elif twin.endswith("_txpattern"):
        assert prov.source_pattern is not None
        assert np.all(d <= -0.3)
    else:
        assert prov.env.ssp_interpolation == "S"
        assert np.all(d <= -3.0)
