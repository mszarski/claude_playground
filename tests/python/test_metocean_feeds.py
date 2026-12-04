"""Wind and wave feeds read offline from synthetic files in the served formats (gpusonar/metocean_feeds.py; sonar-z5oc).

The files below are written here (made-up numbers in the NDBC realtime2 and Open-Meteo hourly JSON layouts); no
downloaded data is in the tree and no test touches the network.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

from gpusonar import envbuild as eb
from gpusonar import metocean_feeds as mf

NDBC = """#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS PTDY  TIDE
#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi  hPa    ft
2026 11 30 12 00 290  8.0 10.0   2.4  11.0   7.1 300 1015.2  12.1  13.0   9.0   MM  MM    MM
2026 11 30 11 00 285  6.0  8.0    MM    MM    MM  MM 1015.0  12.0  13.0   9.0   MM  MM    MM
2026 11 30 10 00 280  7.0  9.0   2.0  10.0   6.9 295 1014.8  11.9  13.0   9.0   MM  MM    MM
"""

OPEN_METEO = {"latitude": 36.6, "longitude": -122.1, "hourly_units": {"time": "iso8601", "wave_height": "m", "wave_peak_period": "s"},
              "hourly": {"time": ["2026-11-30T00:00", "2026-11-30T01:00", "2026-11-30T02:00"],
                         "wave_height": [1.0, 1.2, None], "wave_peak_period": [9.0, 9.5, 10.0]}}
OPEN_METEO_WIND = {"hourly_units": {"time": "iso8601", "wind_speed_10m": "m/s"},
                   "hourly": {"time": ["2026-11-30T00:00", "2026-11-30T01:00"], "wind_speed_10m": [4.0, 6.0]}}


def test_ndbc_reader_columns_by_name_missing_values_oldest_first():
    s = mf.parse_ndbc_stdmet(NDBC)
    assert [t.hour for t in s["time"]] == [10, 11, 12]
    assert list(s["wind_speed_m_s"]) == [7.0, 6.0, 8.0]
    assert np.isnan(s["significant_wave_height_m"][1]) and s["dominant_period_s"][2] == 11.0
    c = mf.conditions(s)
    assert c["wind_speed_m_s"] == 7.0 and c["significant_wave_height_m"] == pytest.approx(2.2) and c["n_significant_wave_height_m"] == 2
    assert "anemometer" in c["wind_height_note"]
    with pytest.raises(ValueError):
        mf.parse_ndbc_stdmet("not a buoy file")


def test_open_meteo_reader_and_unit_check():
    s = mf.parse_open_meteo(json.dumps(OPEN_METEO))
    assert s["significant_wave_height_m"][2] != s["significant_wave_height_m"][2]          # null -> NaN
    w = mf.parse_open_meteo(OPEN_METEO_WIND)
    assert list(w["wind_speed_m_s"]) == [4.0, 6.0]
    bad = json.loads(json.dumps(OPEN_METEO_WIND))
    bad["hourly_units"]["wind_speed_10m"] = "km/h"
    with pytest.raises(ValueError, match="km/h"):
        mf.parse_open_meteo(bad)
    c = mf.conditions(s, start=dt.datetime(2026, 11, 30, 0, 30, tzinfo=dt.timezone.utc))
    assert c["n_times"] == 2 and c["significant_wave_height_m"] == 1.2 and c["peak_period_s"] == 9.75


def test_fields_map_onto_the_environment():
    fields = mf.build_environment_fields(mf.conditions(mf.parse_ndbc_stdmet(NDBC)))
    assert fields["wind_speed_m_s"] == 7.0 and fields["rms_wave_height_m"] == pytest.approx(2.2 / 4.0)
    env = eb.build("buoy_site", **fields)                       # accepted by the environment checks
    assert env["rms_wave_height_m"] == pytest.approx(0.55)
    assert mf.fully_developed_wind_m_s(2 * np.pi / (0.877 * 9.81 / 10.0)) == pytest.approx(10.0)   # inverse of the PM peak
    only_wind = mf.build_environment_fields(mf.conditions(mf.parse_open_meteo(OPEN_METEO_WIND)))
    assert "rms_wave_height_m" not in only_wind                  # nothing measured is never defaulted


def test_fetch_is_offline_by_default_host_checked_and_cached(tmp_path):
    url = mf.ndbc_url("46026")
    assert url == "https://www.ndbc.noaa.gov/data/realtime2/46026.txt"
    with pytest.raises(PermissionError, match="off by default"):
        mf.fetch_text(url)
    with pytest.raises(PermissionError, match="not one of"):
        mf.fetch_text("https://example.org/x.txt", allow_network=True)
    import hashlib
    (tmp_path / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".txt")).write_text(NDBC)
    assert mf.fetch_text(url, cache_dir=tmp_path) == NDBC              # a cached response is read without the network
    p = tmp_path / "f.txt"
    p.write_text(NDBC)
    assert mf.fetch_text(str(p)) == NDBC
    for u in (mf.open_meteo_wind_url(36.6, -122.1, "2026-11-01", "2026-11-02", archive=True), mf.open_meteo_waves_url(36.6, -122.1)):
        assert u.split("/")[2] in mf.HOSTS and "key" not in u
    with pytest.raises(ValueError):
        mf.ndbc_url("../etc")
