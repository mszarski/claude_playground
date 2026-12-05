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


# --- found by the first live run (2026-12-04, sonar-7gmg): one NDBC buoy, Open-Meteo refused with HTTP 429 --------------
# Every fixture below is written by hand in the served layout with made-up values; nothing fetched is in the tree.

def test_text_is_decoded_with_the_charset_the_server_declares():
    body = "#YY MM DD hh mm WDIR WSPD\n#yr mo dy hr mn degT m/s\n2026 01 02 03 04 90 5.0 \xb0\n".encode("iso-8859-1")
    assert mf.decode_body(body, "ISO-8859-1").endswith("\xb0\n")                 # NDBC serves text/plain; charset=ISO-8859-1
    assert mf.decode_body("é".encode("utf-8"), None) == "é"                       # no charset: UTF-8
    assert mf.decode_body(b"\xb0", None) == "\xb0"                                # not UTF-8 either: Latin-1, never an exception


class _Resp:
    def __init__(self, body, charset):
        self._b, self.headers = body, type("H", (), {"get_content_charset": staticmethod(lambda: charset)})()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(url, code, body):
    import io
    import urllib.error
    return urllib.error.HTTPError(url, code, "made-up", {}, io.BytesIO(body))


def test_a_refused_fetch_says_why_in_one_line(monkeypatch, tmp_path):
    url = mf.ndbc_url("99999")
    monkeypatch.setattr(mf.urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(_http_error(url, 404, b"<html>gone</html>")))
    with pytest.raises(mf.FeedError, match=r"HTTP 404.*no realtime2 standard meteorological file"):
        mf.fetch_text(url, allow_network=True, cache_dir=tmp_path)
    om = mf.open_meteo_waves_url(10.0, -20.0)
    body = json.dumps({"reason": "A made-up limit message.", "error": True}).encode()
    monkeypatch.setattr(mf.urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(_http_error(om, 429, body)))
    with pytest.raises(mf.FeedError, match=r"HTTP 429.*A made-up limit message"):
        mf.fetch_text(om, allow_network=True, cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())                                           # a refusal is never cached


def test_a_live_fetch_sends_only_the_generic_client_name_and_caches(monkeypatch, tmp_path):
    seen = {}

    def fake(req, timeout):
        seen.update(req.header_items())
        return _Resp(NDBC.encode("iso-8859-1"), "ISO-8859-1")
    monkeypatch.setattr(mf.urllib.request, "urlopen", fake)
    url = mf.ndbc_url("99999")
    assert mf.fetch_text(url, allow_network=True, cache_dir=tmp_path) == NDBC
    assert seen == {"User-agent": mf.CLIENT_NAME}
    assert mf.fetch_text(url, cache_dir=tmp_path) == NDBC                          # then from the cache, no network


def test_an_open_meteo_error_body_is_refused_with_its_reason():
    with pytest.raises(ValueError, match="A made-up reason"):
        mf.parse_open_meteo({"reason": "A made-up reason", "error": True})


def test_the_open_meteo_terms_warning_is_given_once(monkeypatch):
    import warnings
    monkeypatch.setattr(mf, "_open_meteo_terms_warned", False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mf.parse_open_meteo(OPEN_METEO_WIND)
        mf.open_meteo_waves_url(10.0, -20.0)
        mf.parse_open_meteo(OPEN_METEO)
    said = [str(x.message) for x in w if issubclass(x.category, mf.OpenMeteoTermsWarning)]
    assert len(said) == 1 and "non-commercial" in said[0] and "paid" in said[0]
    with warnings.catch_warnings(record=True) as w:                               # NDBC is never warned about
        warnings.simplefilter("always")
        monkeypatch.setattr(mf, "_open_meteo_terms_warned", False)
        mf.parse_ndbc_stdmet(NDBC)
    assert not [x for x in w if issubclass(x.category, mf.OpenMeteoTermsWarning)]


def test_conditions_state_the_window_they_are_medians_of():
    c = mf.conditions(mf.parse_ndbc_stdmet(NDBC))
    assert c["first_time"] == "2026-11-30T10:00:00+00:00" and c["last_time"] == "2026-11-30T12:00:00+00:00"
    note = mf.build_environment_fields(c)["note"]
    assert "2026-11-30T10:00Z to 2026-11-30T12:00Z" in note


def _tool(*args, cwd=None):
    import pathlib
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parents[2]
    # the compiled module made unimportable: the fetcher is pure Python and must not need the C++ build
    code = ("import sys, runpy; sys.modules['gpusonar._gpusonar'] = None; "
            f"sys.argv = ['fetch_metocean.py'] + {list(args)!r}; runpy.run_path({str(root / 'tools' / 'fetch_metocean.py')!r}, run_name='__main__')")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=cwd, timeout=120)


def test_the_tool_runs_without_the_compiled_module_and_warns_once_on_open_meteo(tmp_path):
    (tmp_path / "b.txt").write_text(NDBC)
    r = _tool("--file", str(tmp_path / "b.txt"))
    assert r.returncode == 0, r.stderr
    assert "wind_speed_m_s: 7.0" in r.stdout and "non-commercial" not in r.stderr
    (tmp_path / "w.json").write_text(json.dumps(OPEN_METEO_WIND))
    (tmp_path / "v.json").write_text(json.dumps(OPEN_METEO))
    r = _tool("--file", str(tmp_path / "w.json"), str(tmp_path / "v.json"))
    assert r.returncode == 0, r.stderr
    assert r.stderr.count("non-commercial") == 1 and "paid" in r.stderr


def test_the_tool_help_states_both_licences():
    r = _tool("--help")
    assert r.returncode == 0
    text = " ".join(r.stdout.split()).lower()
    assert "public domain" in text and "non-commercial" in text and "paid" in text and "opt-in" in text


def test_an_open_meteo_variable_that_is_all_null_is_absent_not_a_unit_error():
    """The marine API answers a variable its model does not carry with nulls and the unit 'undefined' (seen on a live
    fetch 2026-12-05, wave_peak_period); the reader raised on the unit. The values here are written by hand."""
    body = {"hourly_units": {"time": "iso8601", "wave_height": "m", "wave_peak_period": "undefined"},
            "hourly": {"time": ["2026-01-01T00:00", "2026-01-01T01:00"], "wave_height": [2.0, 2.4],
                       "wave_peak_period": [None, None]}}
    series = mf.parse_open_meteo(body)
    assert "peak_period_s" not in series and list(series["significant_wave_height_m"]) == [2.0, 2.4]
    body["hourly"]["wave_peak_period"] = [9.0, None]                  # a real value in an unknown unit is still refused
    with pytest.raises(ValueError, match="undefined"):
        mf.parse_open_meteo(body)
