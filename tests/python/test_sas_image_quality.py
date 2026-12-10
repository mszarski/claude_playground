"""SAS image quality (sonar-6w61, docs/tasks/SAS_IMAGE_QUALITY.md): the opt-in diffuse
(rough-surface) term of a mesh target, and the seabed density it is paired with.

Without `diffuse:` a mesh is Kirchhoff facets only: a facet many wavelengths across returns
only near its specular direction, so a deck or a mine's top seen at 15 to 30 degrees grazing
is dark in the image. `diffuse: {mu_db, density}` adds Lambert points on the facets, the same
point-scatterer model as the seabed (scene.add_surface), hidden by the mesh when it casts
shadows. Off by default: shipped scenes and records do not move.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.config import load_scenario_config
from gpusonar.sim import run_scenario
from gpusonar.sim.mesh_targets import TriangleMesh, mesh_surface_points
from gpusonar.sim.scene import build_scene

HOST = gs.core.Backend.Host

MINE = {"type": "mesh", "label": "mine", "shape": "manta_mine", "origin": [0.0, 0.0, 40.0],
        "radius_bottom_m": 0.5, "radius_top_m": 0.32, "height_m": 0.48, "n_azimuth": 28,
        "max_edge_m": 0.18, "cast_shadow": True}


def test_mesh_surface_points_are_on_the_facets_at_the_density():
    mesh = TriangleMesh.plate(2.0, 1.0, normal=(0.0, 0.0, -1.0), centre=(0.0, 0.0, 10.0))
    pts, nrm = mesh_surface_points(mesh, 4000.0, np.random.default_rng(3), lift_m=1.0e-3)
    assert len(pts) == 8000                                        # 2 m^2 x 4000 / m^2
    assert np.allclose(nrm, [0.0, 0.0, -1.0])
    assert np.allclose(pts[:, 2], 10.0 - 1.0e-3)                   # lifted along the normal (up is -z)
    assert np.abs(pts[:, 0]).max() <= 1.0 and np.abs(pts[:, 1]).max() <= 0.5
    # uniform over the plate: each half holds half the points
    assert abs((pts[:, 0] > 0).mean() - 0.5) < 0.03


def test_mesh_without_diffuse_is_unchanged_and_diffuse_adds_lambert_points():
    plain = build_scene([MINE], np.random.default_rng(1))
    again = build_scene([dict(MINE)], np.random.default_rng(1))
    assert len(plain) == len(again) and np.array_equal(plain.positions, again.positions)
    rough = build_scene([dict(MINE, diffuse={"mu_db": -15.0, "density": 2000.0})], np.random.default_rng(1))
    extra = len(rough) - len(plain)
    world = plain.positions[: len(plain)]
    assert np.array_equal(rough.positions[: len(plain)], world)     # the Kirchhoff facets come first, as before
    from gpusonar.sim.mesh_targets import mesh_from_config
    area = mesh_from_config(MINE).total_area
    assert extra == pytest.approx(area * 2000.0, abs=1.0)
    assert rough.lambert[len(plain):].all() and not rough.lambert[: len(plain)].any()
    assert np.isfinite(rough.normals[len(plain):]).all()
    assert rough.label_masks()["mine"].sum() == len(rough)          # one label: the object's pixels include them
    assert len(rough.occluders) == 1                                # the mesh still casts its shadow


def test_turning_mesh_refuses_diffuse():
    # Only a mesh that does not move or only translates gets a diffuse layer (sonar-ba7d, D-409/D-414):
    # a turn rate (or a trajectory) would need the points rotated at every ping.
    with pytest.raises(ValueError, match="for meshes that do not move or only translate"):
        build_scene([dict(MINE, turn_rate_deg=2.0, cast_shadow=False, diffuse={"mu_db": -15.0})],
                    np.random.default_rng(1))


def test_translating_mesh_diffuse_points_move_with_the_mesh():
    v = np.array([0.1, 0.05, 0.0])
    still = build_scene([dict(MINE, cast_shadow=False, diffuse={"mu_db": -15.0, "density": 2000.0})],
                        np.random.default_rng(1))
    moving = build_scene([dict(MINE, velocity=list(v), cast_shadow=False, diffuse={"mu_db": -15.0, "density": 2000.0})],
                         np.random.default_rng(1))
    assert len(moving) == len(still)
    n_diffuse = int(moving.lambert.sum())
    assert n_diffuse > 0                                            # the diffuse layer was built, not refused
    assert np.allclose(moving.velocities[moving.lambert], v)         # the diffuse points carry the mesh's velocity
    t = 10.0
    shift = moving.at_time(t) - still.at_time(t)
    assert np.allclose(shift[moving.lambert], v * t)                # they have moved with the mesh


@pytest.mark.parametrize("scenario", ["sas_minsas_mesh_shipwreck", "fls_400k_mesh_shipwreck"])
def test_flat_deck_off_specular_returns_only_with_the_diffuse_term(scenario):
    # A 1 m x 1 m horizontal plate (a deck) facing up, seen at 15 to 25 degrees grazing: its specular
    # direction is straight up, so the Kirchhoff facets return almost nothing; a rough plate at
    # mu = -15 dB returns far more. One ping, SAS and FLS geometry (no noise, no ADC).
    cfg = load_scenario_config(scenario)
    bed = 40.0 if scenario.startswith("sas") else 30.0               # each scene's seabed (z down from the surface)
    if scenario.startswith("sas"):
        cfg["platform"]["legs"] = [{"start": [20.0, 0.0, 24.0], "heading_deg": 0.0, "pings": 1}]
        centre = [20.0, 45.0, bed - 0.5]
    else:
        cfg["pings"]["count"] = 1
        pos = cfg["platform"]["position"]
        centre = [pos[0] + 40.0, pos[1], bed - 0.5]
    plate = {"type": "mesh", "label": "deck", "shape": "plate", "lx": 1.0, "ly": 1.0, "normal": [0.0, 0.0, -1.0],
             "origin": centre, "max_edge_m": 0.5, "cast_shadow": True}
    energy = {}
    for key, item in (("po", plate), ("rough", dict(plate, diffuse={"mu_db": -15.0, "density": 4000.0}))):
        cfg["scene"] = [item]
        cfg["receiver"] = {"noise_rms": 0.0, "adc": False}     # no noise: the scenes' Wenz noise off (sonar-2djs, sonar-lhd7)
        cfg.pop("reverberation", None)
        cfg.pop("noise", None)
        rec = run_scenario(cfg, backend=HOST).records[0]
        energy[key] = float(np.sum(np.abs(np.asarray(rec.samples.array)) ** 2))
    assert energy["rough"] > 0.0
    gain_db = 10.0 * np.log10(energy["rough"] / max(energy["po"], 1e-300))
    print(scenario, "diffuse over Kirchhoff-only echo energy", round(gain_db, 1), "dB")
    assert gain_db > 15.0                       # measured 2026-12-08: see docs/tasks/SAS_IMAGE_QUALITY.md
