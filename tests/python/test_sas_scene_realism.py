"""The SAS scenes' seabed density, receiver noise and figure scaling (sonar-2djs, docs/tasks/SAS_IMAGE_QUALITY.md
section 8). The owner approved the default moves on 2026-12-08: at least 5000 seabed scatterers per square metre in the
MINSAS scenes, several per resolution cell elsewhere where a GPU can afford it, receiver noise in all 22 SAS scenes (24 since sonar-umqd's two `_realenv` SAS twins, which inherit it),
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


def test_there_are_24_sas_scenes_and_every_one_has_receiver_noise():
    names = _sas_scenes()
    assert len(names) == 24, names   # 22 at sonar-2djs; + sas_auv_multipath_realenv, sas_auv_mesh_multipath_realenv (sonar-umqd)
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
# grows with the scatterer count times the paths): sas_auv_multipath (and its free-field and realistic-environment
# twins, which inherit its bed by `base:`), the thermocline pair.
SPARSE = {"sas_auv_multipath": 4.0, "sas_auv_multipath_free": 4.0, "sas_auv_multipath_realenv": 4.0, "sas_auv_thermocline": 1.0, "sas_auv_thermocline_iso": 1.0}


@pytest.mark.parametrize("name", sorted(DENSE))
def test_sas_seabeds_carry_several_scatterers_per_resolution_cell(name):
    beds = _seabeds(load_scenario_config(name, None, expand=False))
    assert beds and all(float(b["density"]) >= DENSE[name] for b in beds), name


def test_every_minsas_seabed_is_at_least_the_owners_5000_per_square_metre():
    for name in _sas_scenes():
        cfg = load_scenario_config(name, None, expand=False)
        if cfg["sonar"] == "sas_minsas120" and name not in SPARSE:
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


def test_an_extended_object_has_an_along_track_copy_far_stronger_than_a_points():
    """The ghosts of the survey figures (docs/tasks/VISUAL_REVIEW.md item 5) are the receive array's along-track grating
    lobe: elements 2.27 cm apart (5 wavelengths at 330 kHz) put it at asin(lambda / pitch) = 11.6 degrees, R tan of that
    up the track. A point's copy there is -54.5 dB (tests/python/test_minsas_resolution.py) because it is defocused; an
    object larger than the resolution sums the copies of all its parts, so its copy stands at its integrated level:
    -33 to -38 dB under the object's peak for 2 m x 0.7 m clouds of 200 to 400 points; the copy's energy is about -30 dB of
    the object's for a point and a cloud alike (measured 2026-12-08, sonar-2djs, ours). A bright
    object 17 dB over a developed bed therefore leaves a copy a few dB over the bed (+2.8 dB measured on a 2 m box),
    which a dense seabed and noise do not hide."""
    x0, y0 = 20.0, 50.65
    cfg = load_scenario_config("sas_minsas_survey")
    cfg["platform"]["legs"] = [{"start": [x0 - 0.544 * 28, 0.0, 28.0], "heading_deg": 0.0, "pings": 56}]
    cfg["sonar_overrides"]["receive"]["window"] = {"range": [50.5, 54.5]}
    rng = np.random.default_rng(1)
    cloud = np.column_stack([x0 + rng.uniform(-1.0, 1.0, 200), rng.uniform(50.3, 51.0, 200), np.full(200, 40.0)])
    cfg["scene"] = [{"type": "points", "positions": cloud.tolist(), "target_strength_db": -20.0}]
    cfg["receiver"] = {"adc": False, "noise_rms": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        records = run_scenario(cfg, backend=HOST).records
    recon.prepare(records, window="hamming", backend=HOST)
    x, y = np.arange(x0 - 2.0, x0 + 13.0, 0.02), np.arange(50.0, 51.4, 0.02)
    X, Y = np.meshgrid(x, y, indexing="ij")
    # Without the ambiguity weight (sonar-v6rn): this test holds the array's physics; test_sas_ambiguity.py the cure.
    P = np.abs(recon.sas_image(records, np.stack([X, Y, np.full_like(X, 40.0)], axis=-1), interp="linear", fov_factor=1.6,
                               directivity_weight=True, replica_window="hamming", backend=HOST,
                               ambiguity_suppression="none")) ** 2
    far = np.where(X - x0 > 3.0, P, 0.0)
    i = np.unravel_index(far.argmax(), far.shape)
    sonar = SonarModel.load("sas_minsas120")
    wavelength = float(records[0].environment.sound_speed) / sonar.center_frequency
    slant = np.hypot(y0, 12.0)
    expected = slant * np.tan(np.arcsin(wavelength / sonar.config["array"]["pitch"]))
    peak_db = 10 * np.log10(far.max() / P[np.abs(X - x0) < 1.2].max())
    energy_db = 10 * np.log10(P[np.abs(X - x0 - expected) < 2.5].sum() / P[np.abs(X - x0) < 1.2].sum())
    print("copy at", round(float(x[i[0]] - x0), 2), "m (grating lobe", round(float(expected), 2), "m): peak", round(float(peak_db), 1),
          "dB, energy", round(float(energy_db), 1), "dB")
    assert x[i[0]] - x0 == pytest.approx(expected, abs=0.6)
    # The copy's energy against the object's: a point's is -29.6 dB though its peak is -54.3 dB (ours, 2026-12-08); an
    # extended object's copy keeps that energy and is no longer much wider than the point's, so its peak rises to it.
    assert -36.0 < energy_db < -24.0
    assert peak_db > -45.0                               # against -54.5 dB for one point


# --- receiver self-noise (sonar-2djs, owner 2026-12-08: shadows are not to stay dark; the option is sonar-lhd7's) ------

SELF_NOISE_OFF = {"buried_cylinder", "buried_objects"}     # subbottom at 20 kHz: +0.1 dB over the Wenz floor, no effect


def test_every_sas_scene_but_the_subbottom_pair_has_self_noise():
    for name in _sas_scenes():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rx = load_scenario_config(name).get("receiver") or {}
        assert bool(rx.get("self_noise")) == (name not in SELF_NOISE_OFF), name


def _self_noise_only(name, self_noise):
    """One ping of `name` with its scene replaced by one point (the noise does not depend on the scene) and the ADC
    off: (record with `receiver.self_noise`) - (record without), same seed; and the record and the sonar."""
    cfg = load_scenario_config(name)
    if "legs" in cfg["platform"]:
        cfg["platform"]["legs"] = [dict(cfg["platform"]["legs"][0], pings=1)]
    elif "raster" not in cfg["platform"]:
        cfg["pings"] = dict(cfg["pings"], count=1)
    cfg["scene"] = [{"type": "points", "positions": [[0.0, 45.0, 40.0]], "target_strength_db": 0.0}]
    rx = {k: v for k, v in cfg["receiver"].items() if k != "self_noise"}
    rx["adc"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quiet = run_scenario({**cfg, "receiver": rx}, backend=HOST).records[0].samples.array
        noisy = run_scenario({**cfg, "receiver": {**rx, "self_noise": self_noise}}, backend=HOST).records[0].samples.array
    return np.asarray(noisy) - np.asarray(quiet), quiet, SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))


def test_sas_self_noise_false_is_todays_record():
    off, _, _ = _self_noise_only("sas_minsas_survey", False)
    assert not np.any(off)


@pytest.mark.parametrize("name", ["sas_minsas_survey", "sas_uhf_mesh_shipwreck", "wreck_sas", "stripmap_points", "rail_objects"])
def test_sas_self_noise_has_its_level(name):
    """N0 = 10^((L + S) / 10), L the sonar file's self-noise level at the centre frequency (the flat 36 dB since 2026-12-09),
    S the sensitivity with gain (calibrated) or 20 log10(A / sqrt 2) - reference_source_level_db (uncalibrated):
    baseband E|x|^2 = 2 N0 fs, real E x^2 = N0 fs / 2, within 4 % (the FLS test's pattern, tests/python/test_fls_receiver_noise.py)."""
    from gpusonar.sim import noise
    diff, quiet, sonar = _self_noise_only(name, True)
    r = sonar.config["receive"]
    fig = r["self_noise"]
    sens = (float(r["sensitivity_db"]) + float(r.get("gain_db", 0.0)) if r.get("sensitivity_db") is not None
            else 20.0 * np.log10(sonar.amplitude_at_1m() / np.sqrt(2.0)) - float(fig["reference_source_level_db"]))
    level = float(noise.self_noise_level_db({k: v for k, v in fig.items() if k != "reference_source_level_db"}, sonar.center_frequency))
    # Re-pinned (sonar-lhd7, owner's decision 2026-12-09): the sonar files' self-noise is the flat 36 dB re 1 uPa^2/Hz input
    # noise density (Butler 2018's 20 nV/sqrt(Hz) over -190 dB; ours), no longer 12.78 dB over the thermal floor (F/eta 19.95).
    assert level == pytest.approx(36.0, abs=1e-9)
    n0 = 10.0 ** ((level + sens) / 10.0)
    fs = sonar.sample_rate
    want = 2.0 * n0 * fs if np.iscomplexobj(quiet) else n0 * fs / 2.0
    assert float(np.mean(np.abs(diff) ** 2)) == pytest.approx(want, rel=0.04)
