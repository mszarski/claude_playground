# World Ocean Atlas site profiles: the site table and its fetcher (sonar-pavk)

The owner asked (2026-12-08), with `www.ncei.noaa.gov` newly allowed: "Pull the profiles for our sites at least, make
sure there are sites near Boston, Sydney, the GIUK gap, and the Mediterranean", and "include a crawler in this so we
can add new sites later". This page says what the fetcher reads, what is committed and what is not, and how to add a
site.

## What is not done or not cleared (first)

- **Committed by the owner's ruling, not by an NCEI statement.** The NCEI pages read on 2026-12-08 say the data "are
  openly available to the public" and ask that their use be acknowledged (the files' `license` attribute; the WOA23
  metadata record gives `accessLevel: public`, a citation as its use constraint and two liability disclaimers). None of
  them says "public domain" or speaks of commercial redistribution; NOAA's general disclaimer page (`www.noaa.gov`) was
  not reachable. The owner ruled the same day: "yes commit the WOA profiles, its public domain" (a US-government work;
  `docs/OPEN_SOURCE.md` Sec. 3.15). The derived files are committed with the acknowledgment
  (`woa_profiles.ACKNOWLEDGMENT`); the `acknowledgment` attribute the licence line points to was not found in the file
  header read, so the WOA page's citation stands in for it. The cache and raw NCEI files are never committed.
- **No scene was simulated at full size on this machine** (one core); the 12 km study on these scenes is a GPU job.
- **The OPeNDAP subset path is `unconfirmed`.** NCEI's ocean THREDDS server (`/thredds-ocean/`) did not answer from this
  machine on 2026-12-08 (the WOA page notes a move of NCEI's data to the cloud with access portals unavailable). The
  fetcher tries it once a process (`--access auto`) with a 20 s limit and then reads the season's CSV: one whole global
  file per field (about 5-7 MB gzipped at 1 degree, 70-113 MB at 0.25 degree), STREAMED once for all sites that need it,
  keeping only the candidate cells' rows; the file itself is never stored. The DAP2 reader is tested only against a
  hand-written reply.
- **Positions, water depths and bottoms are ours** (`configs/sites.yaml`): chosen from general knowledge of the seabed,
  no chart or survey read. WOA gives temperature and salinity only: the bottom of every site is one of the shipped
  scenes' textbook beds (sand, mud, silt, gravel), illustrative.
- The mixed-layer depth reported is |T(z) - T(10 m)| > 0.2 deg C (the criterion as remembered from de Boyer Montegut et
  al. 2004, `unconfirmed`; the choice is ours). The gradient at the hull-array depth is the mean dc/dz over 5-15 m (ours).
- Several sites' nearest 0.25-degree cell is land or too shallow (the shelf cells near a coast): the fetcher takes the
  next nearest valid cell and says so in the file's header (`FALLBACK`). Where the cell's data stop above the site's
  water depth (a shallower WOA cell), the last knot holds the deepest level's T and S (said in the header, ours).
- The new scenes were loaded and checked (`load_scenario_config`) but not simulated: no scene result exists.

## What the fetcher reads

`tools/woa_site_profile.py` (library: `python/gpusonar/woa_profiles.py`, beside `environment_feeds.py`).

| Item | Value | Status |
| --- | --- | --- |
| Product | World Ocean Atlas 2023 (WOA23), NOAA NCEI, NCEI Accession 0270533 | confirmed (product page and metadata record, read 2026-12-08) |
| Fields | `t_an` (objectively analysed mean in situ temperature, deg C), `s_an` (practical salinity) | confirmed (file variables and CSV titles) |
| Grid | 0.25 degree (default) or 1.00 degree | confirmed (`geospatial_lat_resolution`, folder names) |
| Averaging period | `decav` (all decades averaged; default), `decav91C0` (1991-2020 climate normals), ... | confirmed (folder names; the WOA page on the 1991-2020 normals) |
| Time index | 00 annual, 01-12 months, 13 Jan-Mar, 14 Apr-Jun, 15 Jul-Sep, 16 Oct-Dec (WOA's northern-hemisphere season names) | confirmed (file titles: "WINTER", "Winter (Jan-Mar)") |
| Depths | 102 standard levels 0-5500 m (annual and seasonal); monthly fields to 1500 m | confirmed (CSV header) / monthly `unconfirmed` |
| CSV URL | `https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/{var}/csv/{period}/{grid}/woa23_{period}_{v}{tt}an{gg}.csv.gz` (`gg` 01 or 04) | confirmed (linked from the WOA23 access page) |
| OPeNDAP URL | `https://www.ncei.noaa.gov/thredds-ocean/dodsC/woa23/DATA/{var}/netcdf/{period}/{grid}/woa23_{period}_{v}{tt}_{gg}.nc.ascii?...` | unconfirmed (server not answering) |
| Terms | "These data are openly available to the public. Please acknowledge the use of these data with the text given in the acknowledgment attribute." | confirmed (file attribute `license`) |

A site's season is LOCAL: south of the equator the fetcher maps summer to WOA's Jan-Mar field and winter to Jul-Sep
(ours). The nearest cell must be ocean (a row in the CSV) and have values at every standard level down to the site's
water depth (or `--max-depth`); otherwise the next nearest of the cells within 4 (0.25 degree) or 2 (1 degree) cells is
taken. Sound speed: the tree's formulas through `envbuild.sound_speed`: `teos10_poly` (default), `mackenzie`, `medwin`,
`del_grosso`.

Each written environment (`environments/woa_<site>_<season>.yaml`) carries `profile` (depth, speed), `water_depth_m`,
the site's illustrative `bottom` and `bottom_scattering`, `temperature_c` / `salinity_psu` at 10 m (absorption only),
and a header naming the product, grid, period, time index, cell centre and its distance from the asked point, any
fallback, the access path, the date, the URL of the field, the citation, the terms, the sound-speed equation and the
full depth / temperature / salinity / speed table (the schema has no field for T and S). Sites with `scene: true` also
get `scenarios/flank_12km_woa_<site>_<season>.yaml`: `flank_12km`'s array, platform, ship, window, pings, noise and seed
at the site's depth and bottom, `paths: own`.

Politeness: one request at a time with a pause between, the client name `woa-profile-fetch/1.0` and nothing else in the
request, three tries with backoff on a timeout or a 429/5xx, and then a refusal that names the host ("sorry, nothing
written", exit 3). Without `--live` only the cache is read.

## Cache and overlay

- Cache: `GPUSONAR_WOA_CACHE` or `--cache`, default `~/.cache/gpusonar-woa`; a directory inside the repository is
  refused. It holds one small JSON file per field (the candidate cells' columns, the depth list, the file title, URL,
  access date): about 0.7 MB for every site of the table.
- Output: `--out`, default `<cache>/overlay`, with `environments/` and `scenarios/`. Use it with
  `GPUSONAR_CONFIG_PATH=<out>`; writing the repository's `configs/` needs `--into-repo`, for after the owner clears the
  terms.

## How to add a site

1. Add one line to `configs/sites.yaml` (name, title, lat, lon, water_depth_m, bottom, seasons; `scene: true` for a
   12 km scene; `compare_with` the illustrative environment it would replace).
2. `python3 tools/woa_site_profile.py --site <name> --live --into-repo` (or `--out <dir>` for an overlay outside the
   repository); commit only the written `woa_*` environment and scene files.
3. Read the header's `FALLBACK` line, if any, and the printed summary. A point not worth a table line:
   `--lat <deg> --lon <deg> --water-depth <m> --name <name> [--month 8]`.

## The sites

Regions the owner named, summer and winter, each with a scene: `boston_mass_bay`, `sydney_shelf`,
`giuk_denmark_strait` (Greenland-Iceland side), `giuk_iceland_faroe` (Iceland-Faroe/UK side), `med_west_gulf_of_lion`,
`med_east_levantine`. Analogues of the shipped site scenes' stated settings (the choice is ours):
`celtic_sea_outer_shelf` (winter 200 m sand, `flank_env_winter_sand_200m`), `new_england_mud_patch` (summer mud,
`flank_env_summer_mud_60m`; 75 m there), `sydney_slope` (1000 m silt slope, `flank_env_deep_silt_1000m`),
`dover_strait` (30 m gravel, `flank_env_gravel_30m`), `northern_north_sea` (100 m sand shelf, `flank_12km`).

Tests: `tests/python/test_woa_site_profile.py` (made-up values served by a mocked NCEI; `GPUSONAR_WOA_LIVE=1` runs one
live fetch of one cell).

## What is committed (2026-12-08)

- 20 environments `configs/environments/woa_<site>_<season>.yaml` (all sites of the table, their seasons).
- 12 scenes `configs/scenarios/flank_12km_woa_<site>_<season>.yaml` (the six region sites, summer and winter).
- 4 twins of the shipped site scenes with the analogue's WOA water (`twin_season` in the table; the analogue choice is
  ours; every line but `name` and `environment` is the shipped scene's): `configs/scenarios/flank_env_winter_sand_200m_woa.yaml`
  (Celtic Sea, winter), `configs/scenarios/flank_env_summer_mud_60m_woa.yaml` (New England Mud Patch, summer; 75 m of water
  there), `configs/scenarios/flank_env_deep_silt_1000m_woa.yaml` (Sydney slope, summer),
  `configs/scenarios/flank_env_gravel_30m_woa.yaml` (Dover Strait, winter). The shipped scenes are unchanged.
- `test_woa_site_profile.py` holds that every committed `woa_*` file carries its source header and acknowledgment and only
  the derived table, that the 16 scenes load, and (with a filled cache, `GPUSONAR_WOA_CACHE`) that each committed profile
  is what the tool regenerates.
