"""The SAS scenes' seabed density, receiver noise and figure scaling (sonar-2djs, docs/tasks/SAS_IMAGE_QUALITY.md
section 7). The owner approved the default moves on 2026-12-08: at least 5000 seabed scatterers per square metre in the
MINSAS scenes, several per resolution cell elsewhere where a GPU can afford it, receiver noise in all 22 SAS scenes,
and SAS figures scaled to the seabed mean. The full scenes are GPU work (`GPUSONAR_JOB=gallery`); the image test here
runs a reduced strip of `sas_minsas_survey` on the CPU."""

import importlib.util
import pathlib
import warnings

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import recon
from gpusonar.config import list_configs, load_scenario_config
from gpusonar.sim import run_scenario
from gpusonar.sonar import SonarModel
from gpusonar.viz import catalogue

ROOT = pathlib.Path(__file__).resolve().parents[2]
HOST = gs.core.Backend.Host


def _gallery():
    spec = importlib.util.spec_from_file_location("gallery", ROOT / "tools" / "gallery.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sas_scenes():
    out = []
    for name in list_configs("scenarios"):
        cfg = load_scenario_config(name, None, expand=False)
        if "sonar" in cfg and SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")).config.get("mode") == "sas":
            out.append(name)
    return sorted(out)


def _seabeds(cfg):
    return [item for item in cfg.get("scene") or [] if item.get("type") == "seafloor"]


def test_there_are_22_sas_scenes_and_every_one_has_receiver_noise():
    names = _sas_scenes()
    assert len(names) == 22, names
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rx = load_scenario_config(name).get("receiver") or {}
        assert float(rx.get("noise_rms", 0.0)) > 0.0 or rx.get("ambient_noise"), name


# The densities chosen per scene (per square metre), against the resolution cell of each sonar (ours: along-track D/2 by
# c / 2B / cos(grazing) on the ground): sas_minsas120 and sas_auv 4.0 cm^2 (2 per cell at 5000), sas_uhf_600k 0.8 cm^2
# (1 per cell at 12,500), the rail about 0.65 mm^2 (2 per cell at 3.0e+6), the subbottom raster about 13 cm^2 (2 at 1500).
DENSE = {
    "sas_minsas_survey": 5000.0, "sas_minsas_boulder_field": 5000.0, "sas_minsas_rocky_ripples": 5000.0,
    "sas_minsas_speckle": 5000.0, "sas_minsas_mesh_shipwreck": 5000.0, "sas_uhf_mesh_shipwreck": 12500.0,
    "wreck_sas": 5000.0, "minefield_sas": 5000.0, "rail_objects": 3.0e+6, "buried_objects": 1500.0,
}
# Left sparse on purpose (their point targets and multipath or refraction copies are what they show, on tiers whose cost
# grows with the scatterer count times the paths): sas_auv_multipath (and its free-field twin), the thermocline pair.
SPARSE = {"sas_auv_multipath": 4.0, "sas_auv_multipath_free": 4.0, "sas_auv_thermocline": 1.0, "sas_auv_thermocline_iso": 1.0}


@pytest.mark.parametrize("name", sorted(DENSE))
def test_sas_seabeds_carry_several_scatterers_per_resolution_cell(name):
    beds = _seabeds(load_scenario_config(name, None, expand=False))
    assert beds and all(float(b["density"]) >= DENSE[name] for b in beds), name


def test_every_minsas_seabed_is_at_least_the_owners_5000_per_square_metre():
    for name in _sas_scenes():
        cfg = load_scenario_config(name, None, expand=False)
        if cfg["sonar"] == "sas_minsas120":
            assert all(float(b["density"]) >= 5000.0 for b in _seabeds(cfg)), name


def test_the_sas_scenes_without_a_dense_seabed_are_the_named_ones():
    for name in _sas_scenes():
        beds = _seabeds(load_scenario_config(name, None, expand=False))
        if name in DENSE or not beds:
            continue
        assert name in SPARSE and all(float(b["density"]) == SPARSE[name] for b in beds), name


def test_quick_runs_keep_the_thin_seabeds_a_cpu_can_synthesise():
    """tools/gallery.py --quick and the quick scene pages cap the seabed at what they thinned it to before."""
    gallery = _gallery()
    old_quick = {"wreck_sas": 7.5, "minefield_sas": 9.0, "rail_objects": 4000.0, "sas_minsas_survey": 4.0,
                 "sas_minsas_boulder_field": 9.0, "sas_minsas_rocky_ripples": 9.0, "sas_minsas_speckle": 100.0}
    for name, cap in old_quick.items():
        cfg = load_scenario_config(name)
        gallery.QUICK[name](cfg)
        assert max(float(b["density"]) for b in _seabeds(cfg)) == pytest.approx(cap), name
        page = catalogue.view_plan(load_scenario_config(name, None, expand=False), quick=True)
        assert max(float(b["density"]) for b in _seabeds(page["overrides"])) <= cap + 1e-9, name


def test_seabed_mean_is_the_mean_of_developed_speckle_without_the_bright_objects():
    gallery = _gallery()
    rng = np.random.default_rng(3)
    bed = rng.exponential(2.0, size=(400, 300))                    # developed speckle, mean 2
    img = bed.copy()
    img[100:110, 50:60] = 5.0e+4                                   # a glint, 1e-3 of the pixels
    img[300:, :] = 0.0                                             # pixels the beams did not reach
    ref = gallery.seabed_mean(img)
    assert ref == pytest.approx(bed[:300].mean(), rel=0.01)
    # Rayleigh: the mean is 10 log10(1 / ln 2) = 1.6 dB over the median.
    assert 10 * np.log10(ref / np.median(img[img > 0])) == pytest.approx(1.59, abs=0.1)
