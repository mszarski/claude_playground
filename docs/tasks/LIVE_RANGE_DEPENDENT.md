# Live-chain range-dependent sound speed, bathymetry, and seabed (`pkg/w11-liverange`)

Design note for upgrading the live processing chain (both Python `gpusonar.live` and C++ `libs/live`, plus CUDA and Metal backprojection in `libs/recon` and `libs/live`) from 1-D depth-only per-ping environment handling to range-dependent sound speed, bathymetry, and seabed geoacoustics, alongside record schema `1.1.0 -> 1.2.0` (owner-approved 2026-12-10).

---

## 1. Problem statement

Today the live chain is 1-D depth-only per ping:

1. `libs/core/include/sonar/core/record.hpp` (`Environment`, schema `1.1.0`) carries only scalar `sound_speed`, `temperature`, `salinity`, `water_depth`, and 1-D `profile_depth` / `profile_speed`.
2. `ImagingProfile` (`libs/live/imaging_profile.hpp`), `RangeMapper` (`libs/live/range_map.hpp`), `SoundSpeedLadder` (`libs/live/environment.hpp`), `Coverage` (`libs/live/coverage.hpp`), and `ray_depth` / `profile_depth_sigma` all trace through one depth-only profile over a flat bottom.
3. `SoundSpeedLadder` and `Coverage` read site profile/bottom parameters from configuration at startup rather than refreshing from per-ping range-dependent environment data.
4. On scenarios with an ocean front or internal waves between vehicle and target (`ssp_front_*`, `flank_12km_ocean_front*`), or a sloping/terraced seabed (`fls_120k_thermocline_terrace`, `fls_120k_transit_realenv`, `flank_target_5km_realenv`, `flank_trial_1000m_realenv`, `flank_bank_3d`), the 1-D chain assumes range-0 water and a flat bed everywhere, biasing range, depth, imaging, and coverage predictions.

Meanwhile, the simulator already supports `profiles_by_range`, `Bathymetry` (`sim/bathymetry.py`), `geoacoustics_by_range`, `ocean_3d` (`N x 2-D` sectors in `sim/ocean_fronts.py`), and `environment_feeds` (WOA23/Argo/GEBCO/CRUST1.0). We reuse their conventions: NED world frame, depth $z$ positive down from the sea surface, horizontal range $r$ with $r_0 = 0.0\text{ m}$, shared depth grid across range knots, and world NED azimuths (radians, $0$ = north, $+\pi/2$ = east).

---

## 2. Record schema `1.2.0` (`docs/RECORD_FORMAT.md`)

- **Version**: `kSchemaMajor = 1`, `kSchemaMinor = 2`, `kSchemaPatch = 0`.
- **Backward compatibility**:
  - `RecordReader` checks only `schema_version_major == 1`, so `1.2.0` readers open `1.0.0`, `1.1.0`, and `1.2.0` containers unchanged.
  - The new HDF5 subgroup `/pings/<idx>/environment/section/` is **optional** and **written only when `!rec.environment.section.empty()`**.
  - Records without `environment/section` (all `1.0.0`/`1.1.0` records and `1.2.0` records without range data) decode with an empty `EnvironmentSection` and execute the **exact current 1-D code path** (bit-for-bit / `<= 1e-12`).

### `sonar::EnvironmentSection` fields and HDF5 layout

| Dataset / Attr | Shape / Type | Meaning |
| --- | --- | --- |
| `azimuth` | `[B]` float64 (optional) | World NED azimuths in rad ($0$ = N, $+\pi/2$ = E), strictly increasing, span $\le 2\pi$. Absent/empty means $B = 1$ (azimuth-independent / isotropic 2-D section). |
| `range` | `[R]` float64 | Horizontal distance from array/origin in m, strictly increasing, `range[0] == 0.0`. |
| `depth` | `[Z]` float64 | Depth below sea surface in m, positive down, strictly increasing. |
| `speed` | `[B, R, Z]` float64 | Sound speed in m/s ($> 0$, finite), row-major `[b][r][z]`. |
| `sigma` | `[B, R, Z]` float64 (optional) | 1-sigma sound-speed uncertainty in m/s ($\ge 0$, finite); absent if unknown. |
| `bathymetry` | `[B, R]` float64 (optional) | Seabed depth below sea surface in m, positive down (`NaN` at individual node falls back to `water_depth`); absent if flat/unknown. |
| `bottom_speed` | `[B, R]` float64 (optional) | Seabed compressional speed in m/s ($> 0$); absent if uniform/unknown. |
| `bottom_density` | `[B, R]` float64 (optional) | Seabed density relative to water ($> 0$); absent if uniform/unknown. |
| `bottom_attenuation` | `[B, R]` float64 (optional) | Compressional attenuation in dB/wavelength ($\ge 0$); absent if uniform/unknown. |
| `bottom_shear_speed` | `[B, R]` float64 (optional) | Shear speed in m/s ($\ge 0$; 0 or absent = fluid); absent if uniform/unknown. |
| `bottom_shear_attenuation` | `[B, R]` float64 (optional) | Shear attenuation in dB/wavelength ($\ge 0$); absent if uniform/unknown. |
| `bundle_id` | string attr | Provenance / feed bundle identifier (e.g. `"woa23:..."`, `"simulator"`, `""`). |
| `provenance` | string attr | JSON or text metadata describing source feeds, anchoring, and generation. |

### Validator rules (`libs/io/src/validate.cpp`)

- If `section` is empty (`range`, `depth`, `speed` all empty), emit zero new issues.
- If non-empty:
  - Errors: non-finite or non-strictly-increasing `range` / `depth` / `azimuth`; `range[0] != 0.0`; `azimuth` span $> 2\pi + 10^{-9}$; `speed.size() != B * R * Z`; non-positive or non-finite `speed`; mismatched sizes or invalid values (non-finite, negative where disallowed) in `sigma`, `bathymetry` (finite $> 0$ or `NaN`), or `bottom_*`.
  - Warnings: `depth[0] < 0.0`, `speed` outside `1300-1700` m/s, `speed(b=0, r=0, z=rx_z)` differing from `environment.sound_speed` by $> 2.0$ m/s.

---

## 3. Simulator emission

The simulator records available range sections by default. Use `record: {environment_section: false}` or `simulate_ping(..., record_environment_section=False)` to omit them. A local profile alone produces no section. `SonarModel.make_record(..., environment=env)` accepts optional `env["section"]`.

When recording is enabled and the scenario has any range-dependent structure (`profiles_by_range`, `ocean_3d` / `front` / `internal_waves`, non-flat `bathymetry`, or `geoacoustics_by_range`):

- If `ocean_3d` or non-isotropic 3-D `bathymetry` is active, sample $B$ azimuth sectors covering $[0, 2\pi)$ around the ping's receive reference $(x, y)$; otherwise emit $B = 1$ (`azimuth = []`).
- Sample `speed` on `[B, R, Z]` at `scenario_time`.
- If `water_depth_known` is not `false`, emit `bathymetry` `[B, R]` when non-flat bathymetry is present, and `bottom_*` `[B, R]` when `geoacoustics_by_range` is present.
- Respect `profile_known: false` (do not emit `speed` / `sigma` section if profile is withheld; bathymetry-only sections are omitted when `water_depth_known: false`).
- Set `bundle_id = "simulator"` and `provenance` JSON summarizing active sources.

---

## 4. Configuration path (`chain.environment.*`) and consistency guard

`ChainOptions::environment` (`libs/live/include/sonar/live/chain.hpp`, `options.cpp`) and `DEFAULTS["environment"]` (`python/gpusonar/live.py`) provide:

- `mode`: `"auto"` (single easy-to-flip switch `kDefaultEnvironmentMode`) or `"off"`.
  - `"auto"`: if `record.environment.section` is non-empty, use it; else if `chain.environment.file` or `chain.environment.section` is set, load/slice it; else **exact current 1-D behaviour**.
  - `"off"`: ignore both record and config range sections (exact 1-D behaviour).
- `file` (str or null): path to a YAML, JSON, HDF5, or NPZ bundle containing either a polar `EnvironmentSection` (`azimuth_deg`/`azimuth`, `range_m`, `depth_m`, `speed_m_s`, `sigma_m_s`, `bathymetry_m`, `bottom_*`, `bundle_id`, `provenance`) or a world-fixed NED grid (`north_m`, `east_m`, `depth_m`, `speed_m_s`, optional `sigma_m_s`, `bathymetry_m`, `bottom_*`).
- `section` (mapping or null): inline section/NED-grid dict in config (same schema as `file`).
- `azimuth_step_deg` (`15.0`): sector spacing used when slicing a world-fixed NED grid from each ping's `(x, y)` origin out to the receive window's max range.
- **Consistency guard** (mirroring `svs_check` in `SoundSpeedLadder`):
  - `svs_check` (`true`), `svs_flag_sigmas` (`3.0`), `svs_fallback_sigmas` (`6.0`), `svs_sigma_m_s` (`1.0`, fallback when section carries no `sigma`), `svs_sample_sigma_m_s` (`0.05`).
  - Compare section speed at `(b_broadside, r=0, z=own_depth)` against `record.environment.sound_speed` (and `profile_depth`/`profile_speed` at `own_depth` when present), with $\sigma_{\text{misfit}} = \sqrt{\sigma_{\text{sec}}^2 + \sigma_{\text{sample}}^2}$.
  - Misfit $> 3\sigma_{\text{misfit}}$: flag `"widened"` and raise section `sigma` floor to `max(sigma, |misfit|)`.
  - Misfit $> 6\sigma_{\text{misfit}}$: flag `"fallback"` and fall back to the 1-D chain for that ping so stale/corrupt service data cannot degrade results.

---

## 5. Live-chain components and GPU backprojection

### 5.1 Shared 2-D range-dependent ray tracer (`libs/live/raytrace.{hpp,cpp}`, `python/gpusonar/raytrace.py`)

- When a slice has $R = 1$ and flat bed, delegate directly to the existing exact closed-form `RayStepper` / `RayFan`.
- For range-dependent $(r, z, c(r, z), D(r))$:
  - Piecewise-bilinear $c(r, z)$ on $[r_m, r_{m+1}] \times [z_k, z_{k+1}]$ (constant beyond $r_{\text{last}}$, last gradient extrapolated in $z$ down to $D(r)$).
  - Piecewise-linear seabed $D(r) = D_m + s_{b,m}(r - r_m)$ with local bed slope angle $\alpha_m = \arctan(s_{b,m})$.
  - Integrate $(z, \theta, t)$ in range $r$ using the 2-D eikonal equations:
    $$\frac{dz}{dr} = \tan\theta, \quad \frac{d\theta}{dr} = \frac{1}{c}\left(\tan\theta\frac{\partial c}{\partial r} - \frac{\partial c}{\partial z}\right), \quad \frac{dt}{dr} = \frac{1}{c\cos\theta}$$
    with RK2 / midpoint sub-stepping bounded at range and depth knots, exact surface reflection ($z = 0 \Rightarrow \theta' = -\theta$), and exact sloping-bed reflection ($z = D(r) \Rightarrow \theta' = 2\alpha_m - \theta$, grazing angle $\theta - \alpha_m$).
  - `SectionRayFan` traces a launch-angle fan across range grid points and performs wavefront-sheet Hermite interpolation at query depths, tracking `n_surface`, `n_bottom`, per-bounce bottom ranges (for range-dependent Rayleigh reflection loss in `RangeMapper` and `Coverage`), and amplitude spreading.

### 5.2 Per-bearing slicing and component integration

For a ping's `EnvironmentSection` (after guard evaluation) and any world NED bearing $\phi$:
- If $B = 1$, every bearing shares slice `0` (only one 2-D table built per ping).
- If $B > 1$, interpolate linearly in wrapped world azimuth $\phi$ between neighbouring sectors in `section.azimuth` (or build per-sector tables indexed by sector azimuth).

Component behaviour (identical in C++ `libs/live` and Python `gpusonar.live`, covering both Flank and FLS including `look: boresight` and `fls_330k_3d`):

1. **`RangeMapper` (`range_map.hpp`, `range_map.cpp`, `live.py`)**:
   - `prepare` checks active section + resolved bed (`range_mapping.water_depth_m` override, else `section.bathymetry`, else `record.environment.water_depth`).
   - Builds/caches `RangeMapTable` per distinct sector using `SectionRayFan` over `(speed(r,z), bathy(r), bottom(r))` whenever either `speed` varies or `bathymetry` is non-flat.
   - `map(r_flat, margin_db, world_bearing)` selects the bearing's sector table and adds section `sigma` (including guard widening) in quadrature with depth/arrival spread.
2. **`ImagingProfile` + GPU (`imaging_profile.{hpp,cpp}`, `backproject.hpp`, `backproject_kernel.hpp`, `backproject_cuda.cu`, `beamform_cuda.cu`, `ds_float.hpp`, `backproject_metal.{mm,metal}`, `live_metal.{mm,metal}`)**:
   - `BpProfileTable` and `DsProfileHeader` gain optional azimuth-sector fields (`n_az = 1` default, `az0`, `daz`, `az_periodic`). When `n_az == 1`, memory layout `[n_zs, nz, nr]` and kernel execution are **unchanged bit-for-bit**.
   - When `B == 1` (isotropic range section, e.g. `profiles_by_range` or axisymmetric `bathymetry`), `ImagingProfile` builds a single `n_az == 1` `[n_zs, nz, nr]` table by tracing boundary-free 2-D rays through `(speed(r,z), bathy(r))`.
   - When `B > 1`, `ImagingProfile` builds `[n_az, n_zs, nz, nr]` covering the active fan's world azimuths (with adaptive `dr` cap so memory stays bounded on long-range GPU runs) and uploads the contiguous buffer to CUDA / Metal, where `profile_time` / `ds_profile_time_core` interpolates linearly across `ia` in addition to `(is, iz, ir)`.
   - `ImagingProfile::sample_range` and `fallback_count_for_grid` follow the same azimuth lookup.
   - Works seamlessly for FLS (`look: boresight`, `imaging_profile: scene`, Host and CUDA/Metal).
3. **`ray_depth` / `ray_depth_arcs` / `profile_depth_sigma` / `SoundSpeedLadder` (`environment.{hpp,cpp}`, `elevation.py`, `chain.cpp`, `live.py`)**:
   - Per-ping refresh: when `section` is active, `SoundSpeedLadder` / `chain` evaluates the bearing's 2-D section `(r, z, speed(r, z), sigma(r, z), bathy(r))` per ping (carrying guard-widened `sigma` into `ladder` / `profile_depth_sigma`).
   - `ray_depth` / `ray_depth_arcs` traces back along the 2-D section along each detection's world bearing.
   - `profile_depth_sigma` tilts the 2-D section by `sigma(r, z)` (capped by `gradient_sigma |z - own_depth|` / prior) and measures sensitivity through `SectionRayStepper` in both C++ and Python (`elevation.py`).
4. **`Coverage` (`coverage.{hpp,cpp}`, `coverage.py`, `chain.cpp`, `live.py`)**:
   - Per-ping refresh: `Coverage::update` tracks changes in section `bundle_id`, `speed(r,z)`, `bathymetry(r)`, and `bottom_*(r)` beyond `refresh_*` thresholds.
   - `coverage_field` and `coverage_reverberation_db` trace `SectionRayFan` through `(speed(r,z), bathy(r))` along the look/broadside sector (or worst-sector evaluation when multi-sector) and evaluate Rayleigh bottom loss at each bottom bounce's range `r` using `bottom_*(r)` when provided.

---

## 6. Verification plan

1. **Schema & backward compatibility**: C++ (`test_record_io.cpp`) and Python (`test_record.py`, `test_range_map.py`) tests for `1.2.0` round-trip, validator checks, and unchanged reading of `1.0.0` / `1.1.0` files.
2. **Bit-for-bit / `1e-12` no-range-data invariant**: test on shipped Flank (`flank_vehicle.yaml`) and FLS (`fls_120k.yaml`, `fls_330k_3d.yaml`) deploy configs confirming identical output when records have no `environment/section` and `chain.environment` is unset.
3. **Engine & GPU parity**: `Python == C++` (`~1e-9`) and `Host == CUDA` parity tests for both Flank (front + sloping bed) and FLS (sloping/terraced bed + thermocline, including `fls_330k_3d`), plus `ds_float` Metal emulation & `.metal`/`.mm` checks.
4. **Consistency guard tests**: verify `3-sigma` widening and `6-sigma` 1-D fallback when section at `(r=0, z=own)` disagrees with `record.environment.sound_speed`.
5. **Before $\to$ after scenario & shipped-scene table**:
   - Front scenario (`ssp_front_static_trial_2row` / `flank_12km_ocean_front`) + FLS sloping/terraced scenario (`fls_120k_thermocline_terrace` / `fls_120k_transit_realenv`).
   - Full shipped-scene before $\to$ after comparison table (worst first) for all range-dependent scenes, plus full 6-shard HF L4 GPU suite pass (`0 failed`).
