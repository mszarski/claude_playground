# Environment construction, ambient noise and figures: what the suite has against a public feature list (sonar-z5oc)

The owner asked (2026-12-04) whether the environment construction, ambient noise and visualisation of the `ErVuL/uacpy`
package could be brought in, and whether the physics of bottom type, sea surface/wind and bathymetry is already here.
uacpy is GPL-3.0-or-later and rejected for linking, vendoring or porting (`docs/OPEN_SOURCE.md`, its row and Sec. 3.15
item 3). This is therefore clean-room work: **only the public feature list was used** (the orchestrating session took it
from the repository's README-level description; nobody in this package opened uacpy's code, documentation pages or
examples). Names below are ours. The owner later added ship source level from a measured radiated-noise level and wind
and wave data fetchers.

## What is not done, approximate or unconfirmed (first)

- **Since done (opt-in):** Del Grosso, vacuum and rigid bottoms (D-382); rain noise (Ma, Nystuen and Lien 2005), the
  Chen-Millero / UNESCO sound speed (Wong and Zhu 1995) and the moraine, chalk and limestone rows (Jensen et al. 2011
  Table 1.3), all read in the owner's copies (sonar-z25q; `docs/references/`).
- **Not done:** layered columns that change with range, a coastline map, mode
  plots, a KRAKEN runner outside the tests, GMRT/EMODnet/sea-ice fetchers, marine-mammal weighting and exposure
  thresholds (proposed out of scope, below). Each has its reason in the table.
- **Open-Meteo never parsed live; its free API is non-commercial** (sonar-7gmg, 2026-12-04): the four hosts were allowed
  for one test. The NDBC fetcher read a live realtime2 file of a public buoy end to end (columns, units line, "MM",
  UTC, newest first: as written; confirmed also in NDBC's measurement descriptions page). Every Open-Meteo request was
  refused with HTTP 429 ("Daily API request limit exceeded", the free tier's limit for the shared outgoing address), so
  its variable names stay `unconfirmed`. Fixed from the live run: the server's declared charset (ISO-8859-1) is used,
  a refusal is one line with the host's reason (`FeedError`; a 404 names a station with no realtime2 file), an
  Open-Meteo error body is refused with its reason, the medians state their window, and the tool no longer needs the
  compiled module. **Licences:** NDBC is US government data (public domain `unconfirmed`: the statement is on a host
  not reachable here); Open-Meteo's free API is for non-commercial use, so a commercial user needs their paid plan or
  another source (`unconfirmed`: open-meteo.com not reachable); the source is opt-in and warned about once a process.
  Nothing fetched is committed.
- **ISO 17208-2 not read** (paywalled; two open papers that state its correction were outside the network:
  `eprints.soton.ac.uk`, `escholarship.org`). The ship source level from a radiated-noise level uses the tree's own
  image model (`lloyd.py`); the standard's nominal source depth, hydrophone depression angles and averaging are inputs,
  not built in, and the averaging used (power over hydrophones, then over the band) is ours.
- **Decidecade bands:** the base-10 definition (centres 10^(n/10) Hz, edges at 10^(+-1/20)) is ours as stated; IEC
  61260-1 and ISO 18405 were not read: `unconfirmed` that they match word for word.
- **"granite" = CRUST1.0 continental upper crust:** the row is CRUST1.0's continental upper crystalline crust
  (V_p 6000 m/s, V_s 3500 m/s, 2720 kg/m^3); calling it granite is ours. Jackson and Richardson (2007) Sect. 5.6 give
  granite 2660 kg/m^3 (confirmed there) and no point speed.
- **Image-source TL in a profile:** the image-source tier has one sound speed (the environment's at the reference
  depth); its TL map over a profile is the isovelocity field. Bellhop draws the refracted one.

## Gap table

Status words for "had": **had** (in the tree before this package), **partly**, **missing**, **added** (this package),
**not ours** (proposed out of scope).

### Environment construction

| Feature (theirs, as listed) | Status | Where (and the decision that added it) |
|---|---|---|
| One environment object | had | `gpusonar/environment.py` `FIELDS`, `load`, `resolve`, `apply_to_scenario` (D-100, D-212); YAML only until now. **Added** a Python builder over the same mapping: `gpusonar/envbuild.py` `build` (equal field for field to the YAML path: `test_envbuild.py`) |
| Bathymetry: flat scalar | had | `water_depth_m` |
| Bathymetry: range-depth pairs | had (Bellhop) | `sim/bellhop.py` `OceanEnvironment.bathymetry` (`.bty`); 3-D beds `sim/bathymetry.py` (`grid`, `polar`, `seamount`, `ridge`) for reverberation, scenes and `eigenray3d` (D-197). Not an environment FIELD: passed with `envbuild.ocean(env, bathymetry=...)` |
| Sound-speed profile | had | `profile` (`depth_m`, `speed_m_s`), families `munk`, `linear`; `profiles_by_range` (D-110) |
| Sea-surface shape (range-height pairs) | **added** (Bellhop) | `OceanEnvironment.altimetry` writes `.ati`, TOPOPT(5:5) `~` (Acoustics Toolbox `ATI_BTY_File.htm`, read). Before: flat surface only in Bellhop; moving wave trains for scenes (`sim/scene.py` `sea_surface`) |
| Rough surface from wind (Pierson-Moskowitz) | had / **added** a line cut | `sim/scene.py` `wave_components` (PM spectrum, `sea_surface` scene item); `acoustics.rms_wave_height`, `rms_surface_vertical_speed`; **added** `envbuild.rough_surface(wind, ranges)` (frozen, along one line, for `altimetry`) |
| Sea state | had | `sea_state` -> median wind (`acoustics.SEA_STATE_WIND_SPEED`, UnderwaterAcoustics.jl, via secondary; D-132) |
| Surface roughness and bubbles | had | `rms_wave_height_m`, `bubble_model` (`sim/surface.py`, D-123, D-209); coherent loss `acoustics.rough_coherent_reflection`; time spreading `sim/timespread.py`; scattering Chapman-Harris, Kraus, bubble layer |
| Bottom: speed, density, attenuation | had | `bottom: <row>` or `{speed, density, attenuation}`; `sim/bottom.py` `halfspace`, `fluid_halfspace` |
| Bottom: shear speed and attenuation | had | elastic rows (`rock`, CRUST1.0 rows: D-208 to D-210, D-299); `OceanEnvironment.bottom_shear_*`; the environment's numeric `bottom` mapping does NOT carry shear to Bellhop (`apply_to_scenario` copies speed, density, attenuation): **partly** |
| Bottom roughness | had | roughness and volume scattering (`sim/bottom.py`: perturbation, Kirchhoff, small slope, composite; Mourad-Jackson; Williams-Jackson), Lambert; `boundary_scattering` (D-227) |
| Bottom types vacuum / rigid / half-space | partly | half-space only (D-104 refuses a bottom without a description). Vacuum and rigid are Bellhop BOTOPT `V`, `R` (read in `EnvironmentalFile.htm`): **missing**, follow-up |
| Range-dependent bottom (half-spaces by range) | **added** (Bellhop) | `OceanEnvironment.geoacoustics_by_range`: long-format `.bty` `'LL'`, one half-space per bathymetry point (`ATI_BTY_File.htm`, read) |
| Layered bottom columns | had (one column) | `OceanEnvironment.layers` / `.brc` (D-300, sonar-3k1); layered columns that change with range: **missing** |
| Surface boundary | had | pressure release (Bellhop `V`); `lloyd.Surface` for budgets |
| Volume absorption: Thorp, Francois-Garrison, constant | had | `absorption: francois_garrison | ainslie_mccolm | thorp | none` (`acoustics.py`); a constant dB/m: **missing** (give `none` and a loss elsewhere) |
| Water density | had | `acoustics.water_density` (EOS-80 one atmosphere, confirmed in J&R App. B) |
| Name, location, date metadata | partly | `name`, `title`, `note`, `frame_origin_lla`; no date field (the feeds carry their epoch in `note`) |
| SSP: isovelocity | had / **added** factory | `sound_speed_m_s`; `envbuild.isovelocity` |
| SSP: depth-speed pairs | had / **added** factory | `envbuild.pairs` |
| SSP: canonical Munk | had | family `munk` (`sim/bellhop.py` `munk_profile`, D-217); `envbuild.munk` |
| SSP from T and S with a formula choice | partly -> **added** | Mackenzie (`acoustics.sound_speed`) and TEOS-10 75-term (`environment_feeds.seawater_sound_speed`, D-299, D-315); **added** Medwin (J&R eq. (4.26), via secondary) and `envbuild.from_temperature_salinity(..., formula)`. **Added later (D-382):** Del Grosso, `formula="del_grosso"` (19 terms of J&R (B.5), via secondary), with `del_grosso_pressure="gauge"` the default. Note on the reference (owner's decision 2026-12-08, sonar-umqd): the book (Jensen et al. 2011, App. B.5) prints "absolute" pressure; gauge (sea) pressure is kept because it agrees with the tree's TEOS-10 75-term polynomial, which takes sea pressure (via secondary; the TEOS-10 manual was not read). Chen-Millero added in sonar-z25q (`chen_millero`, Wong and Zhu 1995 Table I, ITS-90; `chen_millero_ipts68`, the 1977 coefficients) |
| SSP 2-D (matrix over depth and range) | had / **added** factory | `profiles_by_range`; `envbuild.by_range` |
| Stacked casts at different ranges | **added** | `envbuild.stacked_casts` (one depth grid, nothing extended) |
| Interpolation: linear, n2-linear, PCHIP, spline | **added** | `envbuild.sample_profile`; Bellhop `OceanEnvironment.ssp_interpolation` C/N/P/S (TOPOPT(1:1), read). Default `C`: the `.env` is byte for byte as before |
| Seabed catalogue (clay, silt, sand, gravel, moraine, chalk, limestone, basalt, granite) | partly -> **added** mapping | 23 APL grain-size rows, `rock`, `pebbles`, CRUST1.0 basement rows in `configs/sediments.yaml`; **added** `envbuild.SEABED_CATALOGUE`, `seabed`, `seabed_parameters` (each value the row's own, with its source and status). Moraine, chalk, limestone added in sonar-z25q (Jensen et al. 2011 Table 1.3 rows `jensen_2011_*`; refused by name before). `chalk` in `test_wave_oracles.py` is a test case, not a sourced row |
| Real data: bathymetry GEBCO | had | `environment_feeds.load_gebco_bathymetry`, `tools/fetch_environment.py` (D-299) |
| Real data: bathymetry GMRT, EMODnet | partly / missing | EMODnet: the GEBCO reader takes the same NetCDF/ASCII grids (licence recorded); a fetcher: missing. GMRT: missing (GMRT GridServer, `www.gmrt.org`, public; CC BY 4.0 as remembered, unconfirmed) |
| Real data: water Argo, WOA | had | `load_woa23_profile`, `load_ctd_cast`, `resolve_ssp_ladder` (D-299 to D-303) |
| Real data: water Copernicus | not usable here | needs an account (Copernicus Marine) |
| Real data: sediment maps, CRUST1 | had | `lookup_seabed_and_crust`, `parse_crust1_tile` (D-299) |
| Real data: wind | **added** | `gpusonar/metocean_feeds.py` (NDBC `www.ndbc.noaa.gov`; Open-Meteo `api.open-meteo.com`, `archive-api.open-meteo.com`), `tools/fetch_metocean.py`. NDBC run live once (sonar-7gmg); Open-Meteo refused (HTTP 429), opt-in, non-commercial free API |
| Real data: waves | **added** | same module (NDBC WVHT/DPD; Open-Meteo `marine-api.open-meteo.com`): H_s / 4 -> `rms_wave_height_m` |
| Real data: sea ice | missing | would need NSIDC sea-ice concentration (`noaadata.apps.nsidc.org`, public; the suite has no ice boundary to feed) |
| Sources and receivers as depth/range/frequency grids | partly | `run_bellhop(env, f, source_depth, receiver_depths, receiver_ranges)`; `viz.environment.transmission_loss_grid` on a range x depth grid; one frequency a call |

### Ambient noise

| Feature | Status | Where |
|---|---|---|
| Wenz components: turbulence, wind, shipping, thermal | had (summed) -> **added** selection | `sim/noise.py` `wenz_spectrum_db(components=True)` (Coates 1990 via three open copies); **added** `ambient.components_db`, `ambient_spectrum_db(include=...)`, scenario key `receiver.ambient_noise.components` |
| Rain | **added** (sonar-z25q) | Ma, Nystuen and Lien (2005), `receiver.ambient_noise.rain_rate_mm_hr` (`sim/noise.py`); a measured spectrum can still be given as `extra` |
| Spectral level against frequency | had / **added** figure | `viz.environment.noise_spectrum` |
| Merchant-ship mean source spectrum (Wales and Heitmeyer 2002) | had | `sim/sources.py` `wales_heitmeyer_spectrum_db`, `ship_signature` (D-305); `ambient.merchant_ship_spectrum_db` |
| Ship monopole source level from a measured RNL (ISO 17208) | **added** (physics ours; the standard not read) | `ambient.monopole_source_level_db`, `surface_image_gain_db` (lloyd.py's image model); `ship_signature.source_spectrum_db` (opt-in table) |
| Decidecade bands | **added** | `ambient.decidecade_bands`, `band_level_db`, `band_spectrum_level_db`, `decidecade_levels_db` |
| Marine-mammal auditory weighting and exposure thresholds (Southall et al. 2019) | not ours (proposed) | the suite simulates and processes sonar; environmental-impact assessment is another product with its own review. If the owner wants it, the weighting functions are published open access (Aquatic Mammals 45(2), 2019) and would be a small module over `decidecade_levels_db` |

### Figures

| Feature | Status | Where |
|---|---|---|
| TL field with the environment drawn on it | partly -> **added** | the scenario atlas draws TL per scenario (`tools/scenario_diagrams.py`, D-289); **added** `viz.environment.transmission_loss_grid` (image-source tier or Bellhop) and `tl_field` |
| Three-panel overview (map, TL, environment) | **added** | `viz.environment.overview` (map only with coordinates; no coastline data in the tree) |
| Comparison: 1-D cuts, 2-D maps side by side | **added** | `compare_cuts`, `compare_maps` (one colour scale) |
| H(f) and h(t) at a receiver | **added** | `transfer_function`, `impulse_response`, `plot_transfer`, `plot_impulse` (from Bellhop arrivals or any eigenray set) |
| Bathymetry map with coastline | missing | `tools/fetch_environment.py --out-bathy` writes the grid; a map with a coastline needs coastline data (Natural Earth, public domain: follow-up) |
| Mode excitation | missing | the tree runs KRAKEN only inside `tests/python/test_wave_oracles.py`; a mode reader and plot is a follow-up |
| The environment (surface, profile, bathymetry, bottom) | **added** | `environment_section`, `profile` |
| Rays and arrivals | partly -> **added** arrivals | scene traces draw eigenrays (`viz/trace.py`, `page2d.py`); **added** `arrivals_stick`, `arrivals_angles`. A ray fan plot (Bellhop run type `R`): missing |

## The owner's belief: "all the physics for bottom type, sea surface/wind, bathymetry" is in

Item by item:

- **Bottom type: yes.** Named sediments with sources (23 grain-size classes, rock, pebbles, CRUST1.0 basement, measured
  sites), fluid and elastic half-spaces, layered sediment over a half-space for Bellhop, roughness and volume
  scattering by several published models, penetration. Gaps (then): the common names moraine, chalk and limestone had no
  sourced row (added in sonar-z25q); vacuum and rigid bottoms were not offered (added in D-382); a bottom that changes with range existed only as 3-D bathymetry
  until `geoacoustics_by_range` (added, Bellhop only).
- **Sea surface and wind: yes, with one gap closed here.** Wind and sea state drive the Wenz noise, the bubble loss law,
  the surface scattering laws, the rough-surface coherent loss, time and Doppler spreading, and moving wave trains in
  scenes. The gap was a rough surface SHAPE in Bellhop (flat only): `altimetry` is added, opt-in.
- **Bathymetry: yes for the simulator, partly for Bellhop.** One 3-D bed description serves reverberation, scene
  seafloors and Bellhop3D; Bellhop takes range-depth pairs. It is not an environment field: a scenario gives it beside
  the environment.
- **KRAKEN and Bellhop as references: yes.** Bellhop is the `eigenray` tier's program; KRAKEN, Scooter and BOUNCE are
  test oracles (`test_wave_oracles.py`). KRAKEN is not callable from the package.

## Real-world data helpers not added (what each would need)

| Feed | Host(s) | Account | Licence | Would feed |
|---|---|---|---|---|
| GMRT bathymetry | `www.gmrt.org` (GridServer) | no | CC BY 4.0 (unconfirmed) | `load_gebco_bathymetry`-style grid |
| EMODnet bathymetry | `ows.emodnet-bathymetry.eu` | no | CC BY 4.0 (recorded in OPEN_SOURCE.md) | the same reader |
| Sea ice | `noaadata.apps.nsidc.org` | no (some products need Earthdata login: not usable) | NSIDC terms | nothing yet: no ice boundary in the suite |
| Copernicus Marine, ERA5 | — | yes | — | not usable (an account is needed) |

Licensed or downloaded data are never committed; only derived tables and figures.

**World Ocean Atlas site profiles (2026-12-08, sonar-pavk):** `www.ncei.noaa.gov` is now allowed. The site table
`configs/sites.yaml` and its fetcher `tools/woa_site_profile.py` read WOA23 temperature and salinity for named places
(Boston, Sydney, both sides of the GIUK gap, the western and eastern Mediterranean, and analogues of the shipped site
scenes) and write environments and flank_12km-style scenes. NCEI's pages say "openly available to the public" with
acknowledgment; by the owner's ruling of 2026-12-08 (public domain, a US-government work) the derived profiles and scenes
are committed with that acknowledgment (`docs/tasks/WOA_SITE_PROFILES.md`).
