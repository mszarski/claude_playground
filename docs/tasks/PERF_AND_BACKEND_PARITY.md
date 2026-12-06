# Task: Host Simulation Speed, Container OpenMP Oversubscription, and Metal Shader Audit (`sonar-95wk`, `sonar-99lx`, `sonar-8t4c`)

No default result moved (`0 ULP` bit-for-bit on `Backend::Host` simulation records; deterministic frequency-ordered initial reduction in SBL DOA), the record schema is unchanged (`1.1.0`), no test bound was loosened, and no external dependency was added. All numbers below are `ours`, measured in the named Hugging Face GPU jobs (`l4x1` `6b14ca55dccc34da945681bd`, `a10g-large` `6b14ca545f905d98005e2f6c`, against baselines `6b13385c5f905d9800576046`, `6b1358d6dccc34da94500f5d`, `6b1358d65f905d980057f27b`, `6b147bcf5f905d98005cb5e5`, and `6b147bd0dccc34da9454faaa`) and on the shared 4-core Linux CPU VM (`OMP_NUM_THREADS=1`). Machine-readable rows: [`docs/benchmarks/perf_95wk_99lx.json`](../benchmarks/perf_95wk_99lx.json).

## 0. What failed, got worse, or remains open (read first)

- **Nothing regressed and both GPU verification jobs exited `0` (`253/253` C++ tests passed, `414 passed, 0 skipped, 1 xfailed` in pytest on both `l4x1` and `a10g-large`).**
- **Host simulation of `popoto_static_trial_2row` under `D-351`'s rough surface is 2.6x faster than post-`D-351` (`1080.99 s -> 413.45 s` in `test_elevation.py`, `2174.90 s -> 823.08 s` in `test_decimate.py` on `l4x1`), not back to the pre-`D-351` flat-surface `31–52 s`.** Under `D-351` (`wind_speed: 5.0 m/s`), the 16-bounce `image_source` series plus 4 incoherent time-spread taps per rough bounce produces `26,569` two-way paths per ping (`~17x` the flat-surface path count), synthesized across `64` real-passband channels at `102.4 kHz` (`0.35 s` LFM, `8` pings) on `Backend::Host` (`run_scenario`'s default). Dropping or merging weak taps would move the record, and switching `run_scenario`'s default backend would move float rounding. Keeping `Backend::Host` bit-for-bit identical (`0 ULP`) cuts ~40 minutes of wall time across `test_elevation.py` and `test_decimate.py` on `l4x1` (`2404 s` saved across the three `popoto_static_trial_2row` tests), while remaining proportional to the true `26,569`-path workload.
- **Metal (`sonar-8t4c`) still has not been compiled by `xcrun metal` or executed on physical Apple Silicon hardware.** Four MSL compilation / buffer-alignment defects found on Linux were fixed and locked down with static + host C++14 syntax/const tests, so `sonar-8t4c` remains open for the physical macOS hardware bring-up (`docs/METAL.md`, "What to run first on a Mac").

---

## 1. Container OpenMP Oversubscription and SBL DOA (`sonar-99lx`)

### Cause
On containerised cloud instances such as Hugging Face `a10g-large`, `omp_get_max_threads()` sees the underlying host machine's logical CPU count (48–96 vCPUs) while the Linux cgroup CPU quota (`/sys/fs/cgroup/cpu.max`) caps the container at `12` CPUs. When `OMP_NUM_THREADS` was unset, `parallel_for_host` spawned `omp_get_max_threads()` threads across three separate OpenMP barriers per SBL iteration (`SblCovKernel`, `SblFactorKernel`, `SblUpdateKernel` — up to `240` barriers per gate). Threads throttled mid-barrier by the Linux CFS quota stalled every subsequent barrier, inflating a single 32-channel, 321-bearing SBL gate on `a10g-large` to `4.58–4.90 s` (failing `test_doa.py`'s `< 2.0 s` gate bound in `6b13385c5f905d9800576046` and `6b1358d6dccc34da94500f5d`, `631.14 s` whole file).

### Changes (`9c2d79a3`)
1. **Linux affinity + cgroup CPU cap (`libs/core/include/sonar/core/parallel.hpp`):** When `OMP_NUM_THREADS` is unset, `detail::host_thread_limit()` caps `parallel_for_host` at `min(omp_get_max_threads(), sched_getaffinity_count, cgroup_quota_cpus)` reading `/sys/fs/cgroup/cpu.max` (cgroup v2) with `/sys/fs/cgroup/cpu/cpu.cfs_quota_us` + `cpu.cfs_period_us` fallback (cgroup v1). Explicit `OMP_NUM_THREADS` overrides as before.
2. **Fused per-frequency SBL step (`libs/live/src/doa.cpp`):** Fused `SblCovKernel` (evaluating only $j \le i$ by Hermitian symmetry), `SblFactorKernel`, and `SblUpdateKernel` into a single `parallel_for_host(nf, ...)` loop — reducing host OpenMP barriers from 3 per iteration to 1 and keeping each frequency's $N \times N$ covariance matrix hot in L1 cache. Parallelized initial conventional beam power across frequencies (summed afterwards in deterministic frequency order), parallelized noise-floor QR projection across frequencies while skipping redundant QR solves when `find_peaks` returns unchanged peak bearings, and reused per-iteration `act32` / `kept` vectors.
3. **Frame-level passive parallelism (`libs/live/src/chain.cpp`):** Parallelized `passive_bearings` across frames when `o.sbl.backend == Backend::Host` (`omp_in_parallel() != 0` inside `parallel_for_host` runs each frame's inner frequency loop sequentially without nested oversubscription).

### Measured Before -> After (`ours`)

| Metric / Test | `a10g-large` before (`6b1358d6dccc` / `6b13385c5f90`) | `a10g-large` after (`6b14ca545f90`) | `l4x1` before (`6b1358d65f90` / `6b147bd0dccc`) | `l4x1` after (`6b14ca55dccc`) | Local CPU (`OMP=1`) |
| --- | --- | --- | --- | --- | --- |
| `sbl` 1 gate (`32` ch, `321` bearings, Host) | `4900 ms` (`4.58–4.90 s`, **FAIL** `< 2.0 s`) | **`10 ms`** (`490x`) | `< 2000 ms` (pass) | **`11 ms`** | `104 ms` |
| `sbl` 1 gate incl. ping setup (`Backend::Cuda`) | — | `90 ms` | — | `76 ms` | — |
| `test_doa.py` whole file / sum of tests >= 0.5 s | `631.14 s` (1 failed, 13 passed) | **`8.94 s`** (sum >= 0.5 s; 14 passed) | `22.08 s` (`20.93 s` >= 0.5 s) | **`14.62 s`** (sum >= 0.5 s; 14 passed) | — |
| `test_doa.py::test_passive_source_below_the_element_noise_is_still_found` | `150.19 s` (`132.76 s` shard 3) | **`2.35 s`** (`64x`) | `6.60 s` (`5.49 s` shard 3) | **`4.78 s`** | — |
| `test_doa.py::test_passive_frames_of_noise_alone_are_empty` | `150.00 s` (`133.09 s` shard 3) | **`2.21 s`** (`68x`) | `6.64 s` (`6.25 s` shard 3) | **`4.75 s`** | — |
| `test_doa.py::test_passive_bearing_time_record_separates_two_noise_sources` | `146.91 s` (`130.75 s` shard 3) | **`0.85 s`** (`173x`) | `2.27 s` | **`1.39 s`** | — |
| `test_doa.py::test_kernel_path_gives_the_eigen_paths_answer` | `66.07 s` (`63.62 s` shard 3) | **`1.05 s`** (`63x`) | `2.71 s` | **`1.26 s`** | — |
| `test_doa.py::test_cuda_sbl_gives_the_host_kernels_answer` | `44.13 s` (`42.38 s` shard 3) | **`2.48 s`** (`18x`) | `2.71 s` | **`2.44 s`** | — |
| `test_elevation.py::test_passive_elevation_of_sources_at_depth_numpy_and_cpp` | `107.83 s` (shard 3) | **`2.30 s`** (`47x`) | `4.07 s` | **`3.15 s`** | — |
| `test_elevation.py::test_static_array_hears_the_elevation_of_noise_sources` | `101.71 s` (shard 3) | **`2.21 s`** (`46x`) | `3.73 s` | **`2.93 s`** | — |
| `test_elevation.py::test_the_elevation_is_searched_about_the_centroid_whatever_range_is_reported[sbl]` | `98.21 s` (shard 3) | **`3.37 s`** (`29x`) | `5.27 s` | **`4.53 s`** | — |

---

## 2. Bit-Exact Host Synthesis & Per-Path Vectorization (`sonar-95wk`)

### Cause
Under `D-351`'s default wind-roughened surface, `popoto_static_trial_2row` (`64` real-passband channels across `8` boards with board clock offsets/drifts, `102.4 kHz`, `0.35 s` LFM, `8` pings, `16`-bounce `image_source` + `4` time-spread taps per rough bounce) evaluates `26,569` two-way paths per ping on `Backend::Host`. Scalar channel-major `SynthKernel::pair` recomputed path-invariant frequency/absorption knots `64` times per path and stepped scalar `double` phasors one channel at a time, while `sim/perpath.py` iterated in Python over degenerate polyline segments (`_end_on_points`) and all `(jo, jb)` ray-leg pairs (`per_path_two_way`), and `sim/timespread.py` recomputed boundary `arccos` grazing angles inside every bounce-slot iteration.

### Changes (`9c2d79a3`)
1. **4-channel AVX2 `double` Host synthesis (`libs/sim/src/synth.cpp`):** Added `synth_4channels_avx2` on x86-64 (`__attribute__((target("avx2")))`, `#pragma clang fp contract(off)`), grouping 4 receive channels per outer task, hoisting waveform knot frequency ratios and absorption factors once per call, skipping zero-knot paths (`!any_knot`), skipping `std::cos` inside the flat interior `[u_flat_lo, u_flat_hi]` of Tukey envelopes (also in scalar/CUDA `libs/sim/include/sonar/sim/synth_kernel.hpp`), running fast scalar inner sample blocks when all 4 channels share an identical non-empty `[n0, n1]` window, and matching scalar `SynthKernel::pair` IEEE-754 `float32` output **bit-for-bit (`0 ULP`)**.
2. **Vectorized `perpath.py` and hoisted `timespread.py` grazing angles:** Vectorized `_end_on_points` degenerate-segment compaction via stable `np.argsort` + `np.take_along_axis`, skipped zero-amplitude `(jo, jb)` pairs while caching `_only(back, jb)` in `per_path_two_way`, and hoisted per-boundary `arccos` grazing angles out of the bounce-slot loop in `TimeSpreadProvider`.
3. **Bit-exact regression tests (`tests/python/test_timespread.py`):**
   - `test_popoto_static_trial_2row_and_perpath_bit_exact_regression`: pins SHA-256 `7f4e08e859e80a0f2d7022aea12f1f7b837ce3f0a709d4f819b0f0e095c91094` of `popoto_static_trial_2row` (`64 x 45,143`, `T = 0.04 s`, `70.80 s` at `OMP_NUM_THREADS=1` on the shared CPU VM) and verifies `np.array_equal` against the pre-`sonar-95wk` reference loops on a multi-bounce `ImageSource + TimeSpread + SphereOccluder + CylinderGlint` scene.
   - `test_avx2_4channel_synthesis_equals_scalar_channel_by_channel_bit_for_bit`: verifies `np.array_equal` (`0 ULP`) between 9-channel AVX2+tail synthesis and 1-channel-at-a-time scalar synthesis across `CW`, `LFM`, `Gaussian`, and `HFM` (`reseed` `4`, `8`, `16`), real passband and complex baseband, steered line TX directivity, board clock drifts/offsets, zero-amplitude paths, and frequency-dependent absorption.

### Measured Before -> After (`ours`)

| Test | `l4x1` before (`6b147bcf5f90` / `6b147bd0dccc`) | `l4x1` after (`6b14ca55dccc`) | Speedup (`l4x1`) | `a10g-large` after (`6b14ca545f90`) |
| --- | --- | --- | --- | --- |
| `test_decimate.py::test_chain_results_through_the_stage_equal_the_full_rate_path[popoto_static_trial_2row-popoto_static_2row-8]` | `2174.90 s` (`36.2 min`) | **`823.08 s`** (`13.7 min`) | **`2.64x`** | **`681.23 s`** (`11.4 min`) |
| `test_elevation.py::test_every_stage_runs_from_its_files_through_both_engines[popoto_static_trial_2row-popoto_static_2row-2-None]` | `1080.99 s` (`1079 s` in `D-351`) | **`413.45 s`** (`6.9 min`) | **`2.61x`** | **`342.96 s`** (`5.7 min`) |
| `test_elevation.py::test_two_rows_on_the_face_candidates_reach_the_track_and_the_water_depth_decides` | `832.09 s` (`13.9 min`) | **`448.55 s`** (`7.5 min`) | **`1.86x`** | **`347.25 s`** (`5.8 min`) |
| `test_decimate.py::test_chain_results_through_the_stage_equal_the_full_rate_path[popoto_testauv_trial_1row-popoto_testauv_1row-4]` | `127.83 s` | **`28.96 s`** | **`4.41x`** | **`23.79 s`** |
| `test_elevation.py::test_every_stage_runs_from_its_files_through_both_engines[popoto_testauv_trial_1row-popoto_testauv_1row-1-None]` | `63.70 s` | **`13.95 s`** | **`4.57x`** | **`11.82 s`** |
| `test_decimate.py::test_chain_results_through_the_stage_equal_the_full_rate_path[popoto_static_trial_3row-popoto_static_3row-12]` | `57.03 s` | **`25.22 s`** | **`2.26x`** | **`15.46 s`** |
| `test_elevation.py::test_every_stage_runs_from_its_files_through_both_engines[popoto_static_trial_3row-popoto_static_3row-3-18.0]` | `30.08 s` | **`13.44 s`** | **`2.24x`** | **`8.70 s`** |

---

## 3. Metal Shader Audit & CUDA Single-Instantiation Verification (`sonar-8t4c`)

Details and macOS bring-up commands are in [`docs/METAL.md`](../METAL.md) ("Address-space, `const`, and buffer-offset audit"):
1. Split `SONAR_DS_ADDRESS_CONST` (`constant` on Metal, kept solely on `DsProfileHeader&` at buffer 10, offset `0`) from `SONAR_DS_ADDRESS_THREAD_CONST` (`thread const` on Metal for `DsBpGroup&`), and passed `ds_mat3` by value in `ds_mat3_mul_vec` / `ds_mat3_transpose_mul_vec`.
2. Added `SONAR_DS_ADDRESS_THREAD` (`thread` on Metal) to all 13 mutable reference output parameters in `libs/core/include/sonar/core/ds_float.hpp`.
3. Added `SONAR_DS_ADDRESS_DEVICE_IN` (`device const` on Metal, `const` on C++) for `DsTrajEntry*` trajectory table inputs and removed accidental `const` from `SONAR_DS_ADDRESS_DEVICE` on host C++.
4. Changed `bank_bp_row_kernel` buffer 1 in `libs/live/src/live_metal.metal` from `constant MetalLiveBpGroup&` to `device const MetalLiveBpGroup*` because `live_metal.mm` binds dynamic byte offset `row * sizeof(MetalLiveBpGroup)` (`408` bytes, `408 % 16 == 8`, which violates Metal's 16-byte `constant` address-space offset alignment for `row >= 1`).
5. Updated `python/bindings/bind_live.cpp` `doa_gate` to report `"metal"` (instead of `"host"`) when `method == "sbl" && !r.fallback && backend == Backend::Metal`.
6. Verified on both `l4x1` (`6b14ca55dccc34da945681bd`) and `a10g-large` (`6b14ca545f905d98005e2f6c`): `253/253` C++ GoogleTest cases (`MetalShaders.AddressSpacesAndConstantBufferOffsets`), `test_metal_backend.py` (53 struct pairs, >= 290 pointer/reference parameters, >= 270 `setBuffer` bindings, host `-std=c++14 -fsyntax-only` compilation of `ds_float.hpp` + all 6 `.metal` files), and `test_doppler_device.py::test_each_cuda_kernel_template_is_instantiated_in_one_object`.
