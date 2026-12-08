"""WOA23 site profiles: the site table, the fetcher ("crawler") with the network mocked, the written environment and
scene, the refusals, and the committed derived files (sonar-pavk; committed by the owner's ruling of 2026-12-08). Every
value the mocked service serves is MADE UP; one opt-in live test (GPUSONAR_WOA_LIVE=1) reads one real cell from
www.ncei.noaa.gov into a temporary cache."""
import gzip
import io
import os
import pathlib
import subprocess
import sys
import urllib.error

import numpy as np
import pytest

from gpusonar import environment, woa_profiles as w
from gpusonar.config import add_config_dir, load_scenario_config, remove_config_dir

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEPTHS = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0, 125.0, 150.0]


def _column(season: str, n: int):
    """Made-up T, S: summer a warm 15 m layer over a thermocline, winter mixed (slightly warmer below)."""
    z = np.asarray(DEPTHS[:n])
    if season == "summer":
        t = np.where(z <= 15.0, 18.0, np.maximum(18.0 - 0.4 * (z - 15.0), 8.0))
    else:
        t = 6.0 + 0.002 * z
    return [round(float(v), 3) for v in t], [35.0] * n


def _csv(var: str, season: str, grid_step: float = 1.0) -> bytes:
    """A small WOA23-layout CSV: the cell nearest to (10.2, 20.3) is land (absent); (9.5, 20.5) is too shallow; the
    others are ocean to 150 m."""
    head = ["#WOA23 made-up test field", "#COMMA SEPARATED LATITUDE, LONGITUDE, AND VALUES AT DEPTHS (M):" + ",".join(f"{d:g}" for d in DEPTHS)]
    rows = []
    for lat in (8.5, 9.5, 10.5, 11.5, 12.5):
        for lon in (18.5, 19.5, 20.5, 21.5, 22.5):
            if (lat, lon) == (10.5, 20.5):
                continue
            n = 3 if (lat, lon) == (9.5, 20.5) else len(DEPTHS)
            t, s = _column(season, n)
            vals = t if var == "t" else s
            rows.append(f"{lat:.3f},{lon:.3f}," + ",".join(f"{v:.3f}" for v in vals))
    return gzip.compress(("\n".join(head + rows) + "\n").encode())


class _Resp(io.BytesIO):
    headers = {"Last-Modified": "Mon, 01 Jan 2024 00:00:00 GMT"}


class FakeNCEI:
    """Serves the CSV files; OPeNDAP is down (as it was on 2026-12-08). Counts requests."""

    def __init__(self, opendap_down=True):
        self.urls = []
        self.opendap_down = opendap_down

    def __call__(self, req, timeout=None):
        url = req.full_url
        assert req.get_header("User-agent") == w.CLIENT_NAME            # a generic client name and nothing else
        self.urls.append(url)
        if "/dodsC/" in url:
            raise urllib.error.URLError("timed out")
        name = url.rsplit("/", 1)[-1]                                   # woa23_decav_t13an01.csv.gz
        var, tt = name.split("_")[2][0], int(name.split("_")[2][1:3])
        season = "summer" if tt == 15 else "winter"
        return _Resp(_csv(var, season))


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(w, "_PAUSE_S", 0.0)
    monkeypatch.setattr(w.time, "sleep", lambda s: None)
    w._OPENDAP_FAILED.clear()
    yield
    w._OPENDAP_FAILED.clear()


def _profile(tmp_path, season, opener, **kw):
    return w.site_profile(10.2, 20.3, water_depth_m=100.0, season=season, grid="1.00", cache=tmp_path / "cache",
                          allow_network=True, opener=opener, radius_cells=2, **kw)


# --- the site table --------------------------------------------------------------------------------------------------

def test_site_table_has_the_owners_regions_and_the_analogues():
    t = w.load_sites()
    sites = t["sites"]
    names = set(sites)
    assert any(n.startswith("boston") for n in names) and any(n.startswith("sydney") for n in names)
    assert len([n for n in names if n.startswith("giuk_")]) >= 2           # Greenland-Iceland and Iceland-Faroe/UK sides
    assert len([n for n in names if n.startswith("med_")]) >= 2            # western and eastern basins
    for n in names:
        s = sites[n]
        if n.startswith(("boston", "giuk_", "med_")) or n == "sydney_shelf":
            assert s.get("scene") and set(w.site_labels(s)) >= {"summer", "winter"}, n
        assert s["bottom"] in t["bottoms"]
    analogues = {s.get("analogue_of") for s in sites.values()}
    assert {"flank_env_winter_sand_200m", "flank_env_summer_mud_60m", "flank_env_deep_silt_1000m", "flank_env_gravel_30m", "flank_12km"} <= analogues
    for b in t["bottoms"].values():                                          # the shipped scenes' beds
        assert set(b["bottom"]) == {"speed", "density", "attenuation"} and b["mu_db"] < 0


COMMITTED_ENVS = sorted((ROOT / "configs" / "environments").glob("woa_*.yaml"))
REGION_SCENES = sorted((ROOT / "configs" / "scenarios").glob("flank_12km_woa_*.yaml"))
TWINS = sorted((ROOT / "configs" / "scenarios").glob("flank_env_*_woa.yaml"))


def test_committed_woa_files_carry_their_source_and_only_the_derived_table():
    """The owner ruled (2026-12-08) that WOA23 is public domain and the derived profiles may be committed with the
    acknowledgment. Every committed file names its source and carries nothing beyond the derived profile table."""
    sites = w.load_sites()["sites"]
    assert len(COMMITTED_ENVS) == sum(len(w.site_labels(s)) for s in sites.values())
    for path in COMMITTED_ENVS:
        text = path.read_text(encoding="utf-8")
        for needed in ("SOURCE (status: confirmed", "World Ocean Atlas 2023", "cell centre", "access csv on", "Citation: Reagan",
                       "NCEI Accession 0270533", "Acknowledgment: " + w.ACKNOWLEDGMENT, "OWNER'S RULING of 2026-12-08", "Sound speed: "):
            assert needed in text, (path.name, needed)
        env = environment.load_named(path.stem)
        assert environment.problems([env]) == []
        table = [ln for ln in text.splitlines() if ln.startswith("#   ") and len(ln.split()) == 5 and ln.split()[1][0].isdigit()]
        assert len(table) == len(env["profile"]["depth_m"]), path.name          # one T/S row per profile knot, no more
        assert len(text) < 8000, path.name                                       # small derived file, no raw field
        assert all(1440.0 < c < 1560.0 for c in env["profile"]["speed_m_s"])


def test_the_committed_scenes_load():
    regions = [n for n, s in w.load_sites()["sites"].items() if s.get("scene")]
    assert len(REGION_SCENES) == 2 * len(regions) == 12
    assert {p.stem for p in TWINS} == {"flank_env_winter_sand_200m_woa", "flank_env_summer_mud_60m_woa",
                                       "flank_env_deep_silt_1000m_woa", "flank_env_gravel_30m_woa"}
    ref = load_scenario_config("flank_12km", expand=False)
    for path in REGION_SCENES:
        cfg = load_scenario_config(path.stem)
        assert cfg["propagation"]["paths"] == "own" and cfg["environment"]["profile"] is not None
        mine = load_scenario_config(path.stem, expand=False)
        for key in ("sonar", "fidelity", "sonar_overrides", "platform", "pings", "scene", "seed", "receiver"):
            assert mine[key] == ref[key], (path.stem, key)
    for path in TWINS:
        shipped = load_scenario_config(path.stem[:-4], expand=False)
        mine = load_scenario_config(path.stem, expand=False)
        assert {k for k in mine if mine[k] != shipped.get(k)} == {"name", "environment"}, path.stem   # the water only
        assert load_scenario_config(path.stem)["environment"]["profile"] is not None


def test_committed_profiles_match_what_the_tool_regenerates_from_the_cache():
    cache = w.cache_dir()
    if not (cache / "woa23").is_dir():
        pytest.skip(f"no WOA cache at {cache} (fill it with tools/woa_site_profile.py --all --live)")
    sites = w.load_sites()["sites"]
    for path in COMMITTED_ENVS:
        env = environment.load_named(path.stem)
        site_name, label = path.stem[len("woa_"):].rsplit("_", 1)
        s = sites[site_name]
        try:
            prof = w.site_profile(float(s["lat"]), float(s["lon"]), water_depth_m=float(s["water_depth_m"]),
                                  season=None if label == "annual" else label, allow_network=False)
        except w.WoaUnavailable as exc:
            pytest.skip(str(exc))
        assert env["profile"]["depth_m"] == pytest.approx(prof["depth_m"])
        assert env["profile"]["speed_m_s"] == pytest.approx(prof["speed_m_s"], abs=0.006)


# --- grid and seasons ------------------------------------------------------------------------------------------------

def test_local_season_follows_the_hemisphere():
    assert w.woa_time_index("summer", None, 42.0) == 15 and w.woa_time_index("winter", None, 42.0) == 13
    assert w.woa_time_index("summer", None, -33.9) == 13 and w.woa_time_index("winter", None, -33.9) == 15
    assert w.woa_time_index(None, 8, -33.9) == 8 and w.woa_time_index("annual", None, 0.0) == 0
    with pytest.raises(w.WoaError):
        w.woa_time_index("summer", 8, 0.0)


@pytest.mark.parametrize("grid", ["1.00", "0.25"])
def test_cell_centres(grid):
    step = w.GRIDS[grid][1]
    for lat, lon in ((42.35, -70.45), (-33.85, 151.45), (66.1, -27.1), (0.01, 179.99)):
        clat, clon = w.cell_centre(*w.cell_index(lat, lon, grid), grid)
        assert abs(clat - lat) <= step / 2 + 1e-9 and abs(clon - lon) <= step / 2 + 1e-9
    assert w.candidate_cells(42.35, -70.45, grid)[0] == w.cell_index(42.35, -70.45, grid)


# --- fetch (mocked), profile, fallback, cache --------------------------------------------------------------------------

def test_profile_falls_back_from_land_and_shallow_cells_and_is_sane(tmp_path):
    fake = FakeNCEI()
    prof = _profile(tmp_path, "summer", fake)
    assert prof["fallback"] is not None and "land" in prof["fallback"]["reason"]
    assert (prof["cell"]["lat"], prof["cell"]["lon"]) not in ((10.5, 20.5), (9.5, 20.5))   # land, then too shallow
    z, c = prof["depth_m"], prof["speed_m_s"]
    assert z[0] == 0.0 and z[-1] == 100.0 and all(b > a for a, b in zip(z, z[1:]))
    assert all(1400.0 < v < 1560.0 for v in c)
    assert prof["source"]["status"] == "confirmed" and prof["source"]["access"] == "csv"
    assert prof["equation"] == "teos10_poly"
    # the OPeNDAP subset was tried once, then each needed CSV streamed once
    assert sum("/dodsC/" in u for u in fake.urls) == 1 and sum(u.endswith(".csv.gz") for u in fake.urls) == 2


def test_summer_thermocline_against_winter(tmp_path):
    summer = w.summary(_profile(tmp_path, "summer", FakeNCEI()))
    winter = w.summary(_profile(tmp_path, "winter", FakeNCEI()))
    assert summer["surface_m_s"] > winter["surface_m_s"] + 20.0
    assert summer["bottom_m_s"] < summer["surface_m_s"]                     # downward-refracting
    assert winter["bottom_m_s"] > winter["surface_m_s"]                     # mixed: pressure makes it rise
    assert summer["mixed_layer_m"] < 25.0 and winter["mixed_layer_m"] == 100.0
    assert winter["gradient_at_hull_per_s"] > 0.0


def test_equations_differ_little(tmp_path):
    teos = _profile(tmp_path, "winter", FakeNCEI())
    mack = _profile(tmp_path, "winter", FakeNCEI(), equation="mackenzie")
    assert mack["equation"] == "mackenzie"
    assert np.max(np.abs(np.subtract(teos["speed_m_s"], mack["speed_m_s"]))) < 1.0


def test_offline_reads_the_cache_and_refuses_politely_without_it(tmp_path):
    _profile(tmp_path, "winter", FakeNCEI())
    def no_net(req, timeout=None):
        raise AssertionError("no request may be made offline")
    again = w.site_profile(10.2, 20.3, water_depth_m=100.0, season="winter", grid="1.00", cache=tmp_path / "cache",
                           allow_network=False, opener=no_net, radius_cells=2)
    assert again["cell"] == _profile(tmp_path, "winter", no_net)["cell"]
    with pytest.raises(w.WoaUnavailable, match="--live"):
        w.site_profile(10.2, 20.3, water_depth_m=100.0, season="summer", grid="1.00", cache=tmp_path / "empty",
                       allow_network=False, radius_cells=2)


def test_unreachable_host_is_a_clear_refusal_after_retries(tmp_path):
    calls = []
    def down(req, timeout=None):
        calls.append(req.full_url)
        raise urllib.error.URLError("Name or service not known")
    with pytest.raises(w.WoaUnavailable, match="could not be reached"):
        _profile(tmp_path, "winter", down)
    assert len([u for u in calls if u.endswith(".csv.gz")]) == 3            # three tries with backoff, then stop


def test_no_valid_cell_is_an_error(tmp_path):
    with pytest.raises(w.WoaError, match="no ocean cell"):              # only the land cell is searched
        w.site_profile(10.2, 20.3, water_depth_m=100.0, season="winter", grid="1.00", cache=tmp_path / "c",
                       allow_network=True, opener=FakeNCEI(), radius_cells=0)
    with pytest.raises(w.WoaError, match="deeper than the field"):      # below the field's deepest level
        w.site_profile(10.2, 20.3, water_depth_m=1000.0, season="winter", grid="1.00", cache=tmp_path / "c",
                       allow_network=True, opener=FakeNCEI(), radius_cells=2)


def test_cache_and_output_refuse_the_repository(tmp_path):
    with pytest.raises(w.WoaError, match="inside the repository"):
        w.cache_dir(ROOT / "woa_cache")
    with pytest.raises(w.WoaError, match="--into-repo"):
        w.output_root(ROOT / "configs")
    assert w.output_root(ROOT / "configs", into_repo=True) == ROOT / "configs"
    assert w.output_root(tmp_path / "o") == tmp_path / "o"


def test_dap2_ascii_reply_is_read_strictly():
    text = ("Dataset {\n} x;\n---------------------------------------------\n"
            "t_an.t_an[1][2][1][2]\n[0][0][0], 3.5, 9.96921E36\n[0][1][0], 3.25, 9.96921E36\n\n"
            "t_an.time[1]\n372.5\n\nt_an.depth[2]\n0, 5\n\nt_an.lat[1]\n42.375\n\nt_an.lon[2]\n-70.375, -70.125\n")
    got = w.parse_dap2_ascii(text, "t")
    assert got["values"].shape == (2, 1, 2) and got["values"][1, 0, 0] == 3.25 and np.isnan(got["values"][0, 0, 1])
    assert got["depth"] == [0.0, 5.0] and got["lon"] == [-70.375, -70.125]
    with pytest.raises(w.WoaError):
        w.parse_dap2_ascii("t_an.t_an[1][1][1][2]\n[0][0][0], 1.0\n", "t")


# --- what is written loads as an environment and a scene ------------------------------------------------------------------

def test_written_environment_and_scene_load(tmp_path):
    t = w.load_sites()
    site = dict(t["sites"]["boston_mass_bay"], lat=10.2, lon=20.3, water_depth_m=100.0)
    out = tmp_path / "overlay"
    for label in ("summer", "winter"):
        prof = _profile(tmp_path, label, FakeNCEI())
        env = w.env_name("testsite", label)
        (out / "environments").mkdir(parents=True, exist_ok=True)
        text = w.environment_text(env, prof, site=site, bottoms=t["bottoms"], label=label)
        assert "status: confirmed" in text and "cell centre" in text and "FALLBACK" in text and w.CSV_URL in text
        assert w.ACKNOWLEDGMENT in text
        (out / "environments" / f"{env}.yaml").write_text(text)
        (out / "scenarios").mkdir(parents=True, exist_ok=True)
        scene = w.scene_name("testsite", label)
        (out / "scenarios" / f"{scene}.yaml").write_text(w.scene_text(scene, env, site, t["bottoms"], label))
    add_config_dir(out)
    try:
        for label in ("summer", "winter"):
            e = environment.load_named(w.env_name("testsite", label))
            assert environment.problems([e]) == []
            cfg = load_scenario_config(w.scene_name("testsite", label))
            assert cfg["propagation"]["paths"] == "own" and cfg["environment"]["profile"] is not None
            ref = load_scenario_config("flank_12km", expand=False)
            mine = load_scenario_config(w.scene_name("testsite", label), expand=False)
            for key in ("sonar", "fidelity", "sonar_overrides", "platform", "pings", "scene", "seed", "receiver"):
                assert mine[key] == ref[key], key                            # flank_12km's geometry
    finally:
        remove_config_dir(out)


def test_tool_runs_offline_from_the_cache_and_refuses_without_it(tmp_path):
    cache = tmp_path / "cache"
    for season in ("summer", "winter"):
        w.site_profile(42.35, -70.5, water_depth_m=80.0, season=season, grid="1.00", cache=cache, allow_network=True,
                       opener=_RealGrid(), radius_cells=2)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), OMP_NUM_THREADS="1")
    cmd = [sys.executable, str(ROOT / "tools" / "woa_site_profile.py"), "--site", "boston_mass_bay", "--grid", "1.00",
           "--cache", str(cache), "--out", str(tmp_path / "o")]
    ok = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    assert ok.returncode == 0, ok.stderr
    assert (tmp_path / "o" / "environments" / "woa_boston_mass_bay_winter.yaml").is_file()
    assert (tmp_path / "o" / "scenarios" / "flank_12km_woa_boston_mass_bay_summer.yaml").is_file()
    cmd[cmd.index(str(cache))] = str(tmp_path / "empty")
    no = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    assert no.returncode == 3 and "sorry, nothing written" in no.stderr and "--live" in no.stderr


class _RealGrid(FakeNCEI):
    """Made-up columns on the 1-degree cells around Massachusetts Bay."""

    def __call__(self, req, timeout=None):
        url = req.full_url
        if "/dodsC/" in url:
            raise urllib.error.URLError("timed out")
        name = url.rsplit("/", 1)[-1]
        var, tt = name.split("_")[2][0], int(name.split("_")[2][1:3])
        t, s = _column("summer" if tt == 15 else "winter", len(DEPTHS))
        head = ["#made up", "#COMMA SEPARATED LATITUDE, LONGITUDE, AND VALUES AT DEPTHS (M):" + ",".join(f"{d:g}" for d in DEPTHS)]
        rows = [f"{la:.3f},{lo:.3f}," + ",".join(f"{v:.3f}" for v in (t if var == "t" else s))
                for la in (41.5, 42.5, 43.5) for lo in (-71.5, -70.5, -69.5, -68.5)]
        return _Resp(gzip.compress(("\n".join(head + rows) + "\n").encode()))


@pytest.mark.skipif(os.environ.get("GPUSONAR_WOA_LIVE") != "1", reason="live NCEI fetch: set GPUSONAR_WOA_LIVE=1 (network, about 12 MB streamed)")
def test_live_one_site(tmp_path):
    prof = w.site_profile(42.35, -70.5, water_depth_m=80.0, season="winter", grid="1.00", cache=tmp_path / "cache", allow_network=True)
    assert prof["source"]["access"] in ("csv", "opendap") and 1400.0 < prof["speed_m_s"][0] < 1560.0
    assert prof["depth_m"][-1] == 80.0
