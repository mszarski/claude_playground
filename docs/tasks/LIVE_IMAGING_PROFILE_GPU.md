# Task: LiveChain `imaging_profile` Resident CUDA, CUDA Graph, and Metal Fast Path (`sonar-cqy6`, `D-362`)

In `sonar-cqy6`, the resident GPU fast path was added while keeping `imaging_profile` `auto` by default; **in `D-362`, per owner direction, `imaging_profile: {mode: scene}` is enabled uniformly across shipped backprojection deployment files** (`configs/deploy/{fls_*,l12_5d,p4_2v,popoto_*}.yaml`). On isovelocity scenes without a cast, `mode: scene` stays on the one-speed chain (`0 ULP` bit-identical to `mode: off`); when a cast is supplied (`imaging_profile.ssp`, `elevation.ssp`, `tools/sonar_live.py --scenario`, or per-ping `record.environment.profile_depth` / `profile_speed`), both Python and C++ chains image through the profile (including 12 km builds, where `< 8.85 km` uses refracted delays and `> 8.85 km` in the direct-ray shadow falls back to one-speed delay with `imaging_fallback_pixels` counted), and flat / isovelocity profiles (`max(speed) - min(speed) == 0.0`) build tables directly in `< 1 ms` (`any_fallback: false`) without tracing a ray fan. The record schema is unchanged (`1.1.0`), no test bound was loosened, and no external dependency was added. All timings and parity checks below are `ours`, measured on Hugging Face `l4x1` (NVIDIA L4, driver `620.73.04`, 8 container CPU cores) in job `6b151928dccc34da9457d237` (`253/253` C++ GoogleTest cases in `50.61 s`, `605 passed, 0 failed` in pytest in `633.50 s`) and on the shared 4-core Linux CPU VM (`OMP_NUM_THREADS=1`). Machine-readable rows: [`docs/benchmarks/live_imaging_profile_gpu.json`](../benchmarks/live_imaging_profile_gpu.json).

## 0. What failed, got worse, or remains open (read first)

- **Nothing regressed in the verification suite (`253/253` C++ tests and `605/605` Python tests passed on `l4x1` job `6b151928dccc34da9457d237`, including `test_doppler_device.py::test_no_kernel_template_is_instantiated_for_the_device_in_two_cuda_files`).**
- **Metal (`libs/live/src/live_metal.{metal,mm}`) still has not been compiled by `xcrun metal` or executed on physical Apple Silicon hardware.** `live_bp_row_power_kernel`, `live_bp_cell_reduce_kernel`, `MetalLiveBpRowParams`, `MetalLiveBpCellParams`, and the 16-entry Unified Memory profile table LRU (`cached_metal_profile`) are verified on Linux by host C++14 `-fsyntax-only` compilation, 55-struct field-for-field parity, explicit MSL address-space checks, and `constant`-buffer dynamic-offset checks (`tests/cpp/test_metal.cpp`, `tests/python/test_metal_backend.py`; [`docs/METAL.md`](../METAL.md)).
- **`imaging_profile: {mode: scene}` is enabled uniformly across shipped backprojection deployment files (`D-362`).** Unconfigured `LiveChain()` defaults remain `mode: auto` (inactive without `imaging_profile.ssp`); shipped FLS, pool, rehearsal, and 12 km Popoto deployment files set `mode: scene`, imaging through any configured, scenario, or per-ping record cast (`< 8.85 km` refracted and `> 8.85 km` one-speed fallback on 12 km builds, `< 1 ms` direct fill on flat profiles, and `0 ULP` one-speed when no cast is present).
- **Multi-hypothesis Doppler `sweep_bank` (`doppler.mode: sweep_bank`) does not fuse `BpProfileTable` into `sweep_bank_cuda` or `sweep_bank_metal`.** As in `D-353`, `imaging_profile` is active with `beamformer: backprojection` and `doppler.mode` off (`mode: scene` disables cleanly without error when `sweep_bank` or a far-field beamformer is selected).

---

## 1. Cause in `D-353` and Architecture of `sonar-cqy6`

In `D-353` (`sonar-87rm`), `libs/live/src/chain.cpp` gated the device-resident and CUDA Graph map path on `!imaging_`, and `python/gpusonar/live.py` gated `BackprojectSession` and resident GPU detection on `self._imaging is None`. Turning `imaging_profile` on therefore incurred four host round-trips per ping (`4,043,016` backprojected pixels across 3 rows on `popoto_12km_deep`):
1. Allocating and filling `std::vector<Vec3d> points` on the host CPU and copying `Vec3d` points H2D per row, instead of generating `d_points` directly on the GPU from `241` `dirs` and `5,592` `fine_ranges`.
2. Scanning millions of `Vec3d` points on a single host CPU thread for `(max_r, z_min, z_max)` table bounds and `ImagingProfile::fallback_count`.
3. Downloading `std::complex<float>` pixels D2H, computing `std::norm` on the CPU, and re-uploading `fine_` H2D into the multiscale hull detector.
4. Skipping `cuda_graph: true` capture and replay whenever `imaging_profile` was active.

### Built (`sonar-cqy6`)
1. **`O(n_b)` Grid Bounds and Block-Culled Fallback Counting (`libs/live/include/sonar/live/imaging_profile.hpp`, `libs/live/src/imaging_profile.cpp`):**
   - Added `imaging_table_spec_for_grid`, `ImagingProfile::table_for_grid`, and `ImagingProfile::fallback_count_for_grid` operating directly on `(origin, dirs, fine_ranges)` without allocating `std::vector<Vec3d> points`.
   - Because `p(b, r) = origin + dirs[b] * r` is affine in `r >= 0`, `z_min`/`z_max` occur at `r_min`/`r_max` (`2 * n_b` endpoints), and horizontal reach from both `tx` and `rx(t)` is convex in `r` so its maximum over `[r_min, r_max]` lies at `r_min` or `r_max` (`O(n_b)` exact match to `imaging_table_spec(record, points)` across rolled, pitched, heaving, and bistatic geometries).
   - `ImagingTable` precomputes `any_fallback` and a 1-byte-per-64-`ir`-cells summary `cell_block_summary` (`has_good | has_bad`), culling whole bearings and 64-sample range chunks whose outer `(iz, ir)` intervals lie strictly inside pure non-fallback or pure fallback table regions and evaluating exact `origin + dir * r` + `std::hypot` only on boundary/mixed chunks (`100%` integer `==` parity with `ImagingProfile::fallback_count`).
2. **Flattened Multi-Core Table Solver (`libs/sim/include/sonar/sim/refraction.hpp`, `libs/sim/src/refraction.cpp`, `libs/live/src/imaging_profile.cpp`):**
   - Added `sim::first_arrival_tables` solving all `n_zs * nz` `(izs, iz)` rows in one flat `parallel_for_host` pass (and parallelizing launch-fan construction across `n_zs * n_fan`), while parallelizing `drop_jumps_slice` and float32/fallback conversion in `ImagingProfile::build_table` with bit-for-bit (`0 ULP` / identical SHA-256) determinism across thread counts.
3. **Resident CUDA + CUDA Graph Fast Path in Both Engines (`libs/live/src/beamform_cuda.cu`, `libs/live/src/chain.cpp`, `python/bindings/bind_live.cpp`, `python/gpusonar/live.py`):**
   - Extended `backprojection_power_cuda_resident` and `backprojection_power_cuda_graph` with optional `row_profiles` and `row_table_ids`, caching uploaded float32 `excess` and `dsin` device buffers in `PlainCudaGraphCache` (`kProfileCacheCap = 16`, keyed by monotonic `ImagingTable::id`), reusing persistent `res_slab`/`slab` device workspaces, and keying CUDA Graph capture/replay on `bp_profile_key` + `table_id` + device pointers while launching `recon::BpKernel` solely through `recon::launch_on_device` / `recon::launch_on_device_stream` (single-TU instantiation in `backproject_cuda.cu`).
   - Bound `core.LiveGpuMapRunner` so `LiveChain(..., engine="python")` on `backend="cuda"` and `backend="metal"` uses the exact same resident GPU beamformer, `multiscale_device` detector handoff, `fine_power_dlpack()` (`kDLCUDA` / `kDLMetal`), and `cuda_graph_launches` counter as `engine="cpp"` (falling back automatically to `download_fine()` if `detect.multiscale` is monkeypatched).
4. **Metal Unified Memory Resident Fast Path (`libs/live/include/sonar/live/live_metal.hpp`, `libs/live/src/live_metal.metal`, `libs/live/src/live_metal.mm`):**
   - Added `live_bp_row_power_kernel` (`DsProfileHeader` at `constant` `buffer(10)` offset `0`, `prof_excess` at `buffer(11)`, `prof_dsin` at `buffer(12)`, calling `ds_reference_delay_profile_core`) and `live_bp_cell_reduce_kernel`, backed by a 16-entry `SharedMetalBuffer` LRU (`cached_metal_profile`) in Unified Memory, plus zero-copy `fine_ptr_metal` and `device_maps_fine_dlpack_metal` (`kDLMetal`).

---

## 2. Measured `l4x1` GPU Latency and Parity (`ours`, job `6b151928dccc34da9457d237`)

### 2.1 Steady-State Per-Ping Latency (`median_ms` across steady-state pings after ping 0)

| Case (pixels/ping) | Engine | `profile_off` (ms) | `D-353` non-resident (ms) | Resident CUDA (ms) | Resident `cuda_graph: true` (ms) | Speedup vs `D-353` (`resident` / `graph`) | Parity Verified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_12km_deep` (`[11300, 12700]` m, 3 rows, `4,043,016` px, full `popoto_vehicle_elevation` chain) | `cpp` | `68.08` | `241.23` | **`81.58`** | **`80.99`** | **`2.96x` / `2.98x`** | `0 ULP` map & exact 5 dets, `4,043,016` fallbacks |
| `popoto_12km_deep` (full chain) | `python` | `418.37` | `640.05` | **`140.61`** | **`139.77`** | **`4.55x` / `4.58x`** | `0 ULP` cell map vs C++ (`max_rel = 0.0`), 5 dets |
| `popoto_12km_deep_map_and_detector_only` (`4,043,016` px, 3 rows, GPU map + multiscale CFAR without host elevation rays) | `cpp` | `51.79` | `223.72` | **`64.49`** | **`64.40`** | **`3.47x` / `3.47x`** | `0 ULP` map vs `D-353` & C++ == Python (`0 ULP`) |
| `popoto_12km_deep_map_and_detector_only` (`4,043,016` px) | `python` | `382.10` | `597.65` | **`84.20`** | **`83.76`** | **`7.10x` / `7.13x`** | `0 ULP` cell map vs C++ (`max_rel = 0.0`) |
| `popoto_12km_wide_12M_map_and_detector_only` (`[8500, 12700]` m, 3 rows, `12,140,616` px) | `cpp` | `276.98` | `924.20` | **`345.60`** | **`330.28`** | **`2.67x` / `2.80x`** | `0 ULP` map vs `D-353`, `11,478,081` fallbacks |
| `popoto_12km_wide_12M_map_and_detector_only` (`12,140,616` px) | `python` | `3456.69` | `4379.07` | **`573.38`** | **`572.82`** | **`7.64x` / `7.64x`** | `0 ULP` cell map vs C++ (`max_rel = 0.0`) |
| `fls_120k_live_thermocline` (`301` bearings, `250,432` px, partial shadow `187,222` fallbacks) | `cpp` | `15.59` | `77.83` | **`20.78`** | **`20.79`** | **`3.75x` / `3.74x`** | `0 ULP` map & exact 7 dets vs `D-353` |
| `fls_120k_live_thermocline` | `python` | `51.93` | `122.46` | **`33.74`** | **`33.49`** | **`3.63x` / `3.66x`** | `max_rel = 2.72e-12` vs C++, 7 dets |
| `fls_120k_rolled_heaving` (`rpy=(0.5, -0.35, 8.0)` deg, `vz=0.05` m/s, `allow_exact=False`, `105,515` fallbacks) | `cpp` | `15.57` | `81.96` | **`26.66`** | **`21.13`** | **`3.07x` / `3.88x`** | `0 ULP` map & exact 8 dets vs `D-353` |
| `fls_120k_rolled_heaving` | `python` | `50.10` | `130.27` | **`34.71`** | **`35.07`** | **`3.75x` / `3.72x`** | `max_rel = 8.93e-17` vs C++, 8 dets |
| `popoto_live_thermocline_rolled` (3 rows, `rpy=(0.12, -0.08, 10.0)` deg, `0` fallbacks, active `-0.5 /s` refraction + elevation) | `cpp` | `34.51` | `135.84` | **`40.04`** | **`40.06`** | **`3.39x` / `3.39x`** | `0 ULP` map & exact dets/tracks vs `D-353` |
| `popoto_live_thermocline_rolled` | `python` | `145.23` | `269.68` | **`56.19`** | **`55.77`** | **`4.80x` / `4.84x`** | `0 ULP` cell map vs C++ (`max_rel = 0.0`) |

On `popoto_12km_deep` (`4,043,016` pixels across 3 rows), the extra GPU cost of `imaging_profile: on` over `imaging_profile: off` in C++ dropped from **`+173.15 ms/ping`** (`241.23 - 68.08 ms`) to **`+12.91 ms/ping`** (`80.99 - 68.08 ms`, a **`13.4x` reduction in profile-imaging overhead**), while keeping `fine_power_dlpack()` resident on `kDLCUDA` (`[2, 0]`) and replaying steady-state CUDA Graphs on every ping after the first (`cuda_graph_launches == n_steady`).

### 2.2 Host Grid-Bounds + Fallback Counting Microbenchmark (`l4x1`)

| Grid Geometry | `D-353` `points` + `table` + `fallbacks` (ms) | `table_for_grid` + `fallbacks_for_grid` (ms) | Speedup | Verified Fallback Count |
| --- | --- | --- | --- | --- |
| `popoto_12km_deep` (`[11300, 12700]` m, 3 rows, `4,043,016` total pixels) | `294.59 ms` | **`1.45 ms`** | **`203.6x`** | `4,043,016 == 4,043,016` |
| Wide operational window (`[1500, 12684]` m, `4,043,016` pixels/row, `12,129,048` across 3 rows, shadow boundary at `8.85 km`) | `1177.43 ms` (`392.48 ms`/row) | **`7.55 ms`** (`2.52 ms`/row) | **`156.0x`** | `1,432,745 == 1,432,745` per row |

### 2.3 Multi-Core Initial Table Build (`l4x1`, 8 container CPU cores)

| Table Case | Floats per Array (`excess` / `dsin`) | `OMP_NUM_THREADS=1` (ms) | `OMP_NUM_THREADS=8` (ms) | Speedup | Bit-Identical SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `fls_tilted` (`250 m`, `[20, 28]` m, 2 sensor depths) | `324,648` | `4758.92 ms` | **`947.78 ms`** | **`5.02x`** | `373274e37ca8adfea90d00e1c378408897f56cf746a83271b9486b27be003dfe` |
| `popoto_12km_3row` (`12.7 km`, `[224.20, 224.80]` m, 3 row depths) | `2,286,090` | `28948.58 ms` | **`5837.56 ms`** | **`4.96x`** | `0042dc52ac3b963ca226bb2a5df46e6d5d1dfdd0459fa594a5eecb03cce35ebd` |
