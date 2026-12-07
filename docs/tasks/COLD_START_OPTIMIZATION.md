# Task: `LiveChain` Ping-1 Cold-Start Optimization (`D-370`, `sonar-vu4c`)

## Summary & Scope

When `LiveChain` images through a curved depth-dependent sound-speed profile (`chain.imaging_profile: {mode: scene}`,
enabled across all 23 shipped backprojection deployment files since `D-362`) and/or evaluates its 11-depth
boundary-reverberation coverage picture (`chain.coverage`), **Ping 1** previously paid two large host CPU cold-start
costs regardless of whether the imaging kernel ran on `Backend::Host`, `Backend::Cuda`, or `Backend::Metal`:

1. **`ImagingProfile::build_table` (`libs/live/src/imaging_profile.cpp` & `python/gpusonar/recon/profile.py`)**:
   - **Before (`D-362` baseline)**: `28.95 s` on 1 core (`5.84 s` on 8 cores, `D-362` / `sonar-cqy6`) on the 3-row
     `12.7 km` curved `temperate_climatology` profile (`4,043,016` map pixels across 3 rows; `50,802` range bins at
     `dr = 0.25 m`), and `16.91 s` on 1 core on the tilted FLS `fls_120k_live_thermocline` table (`(2, 162, 1002)`).
   - **Root cause (`confirmed` in source)**: solving `x(a) = r_k` independently via 12–60 Illinois iterations per
     `0.25 m` range step across `50,802` range steps and all 6 turning families (`m = 0, 1, 2`, `d0 = -1, +1`) —
     including surface- and bottom-reflected rays that were solved to `tol = 1e-11` and then discarded at
     `n_surface == 0 && n_bottom == 0` — invoked over `4e9` transcendental layer evaluations (`sin`, `cos`, `sqrt`,
     `log1p`, `atan2`), followed by `2 * std::asin` on every table cell during the `angle_margin` scan.
2. **`Coverage` 11-depth own-depth sweep (`libs/live/src/coverage.cpp`, `libs/live/src/raytrace.cpp`, `python/gpusonar/coverage.py`)**:
   - **Before**: `~20.6 s` on 1 core on server hardware (`37.51 s` on 1 core of the 2-vCPU development VM) across
     the present own-depth plus `n_own = 10` candidate own-depths (`11` depths total) over a `100 m` sand waveguide
     out to `12.7 km` with `reverb_rings = 600` and converged `50`-bounce boundary reverberation, running serially by
     default (`workers = 1`).
   - **Root cause (`confirmed` in source)**: at each of `600` reverberation rings, `RayFan::refine` bisected every
     adjacent launch-angle reflection transition 26 levels deep (`~3.12e6` `RayStepper` traces from `r = 0` per own
     depth, `~3.4e7` across 11 depths), re-constructing `RayStepper` (`sin`, `cos`, `upper_bound`, and knot `atanh`)
     from `r = 0` at every ring even for dyadic midpoints shared across rings and even after single-bounce sub-sheets
     had already passed strictly beyond the queried target/boundary depths.

## What Was Built (`ours`)

### 1. Certified Analytical Prefix-Table + Wavefront Hermite Solver (`libs/live/src/imaging_profile.cpp`, `python/gpusonar/recon/profile.py`)

- **Cumulative knot prefix tables $X_k(a_j), T_k(a_j)$ (`ours`)**: For each sensor depth $z_s$ and launch angle $a_j$ in
  `refracted_angle_grid()` (`2,965` angles), `SensorFan` precomputes cumulative horizontal range $X_k(a_j)$ and travel
  time $T_k(a_j)$ across the $K \le 64$ piecewise-linear profile knots in one $O(N_{\text{fan}} K)$ pass, using the
  singularity-free layer closed forms (`fast_layer_xt`, omitting the unused `atan2` arc-length integral). Any target
  depth $z$ then evaluates both $(x(a_j), t(a_j))$ in $O(1)$ via prefix lookup plus a single partial-layer term,
  reusing the row evaluation across all $m \ge 1$ turning families.
- **Exact early rejection of boundary-contact & degenerate brackets (`ours`)**: Because upper and lower turning masks
  (`top_turn`, `bot_turn`) and channel extents (`ch.top`, `ch.bot`) are monotonic in launch angle $a$, fan brackets
  whose endpoints both fail `top_turn` (when `ct.n_top > 0`), both fail `bot_turn` (when `ct.n_bot > 0`), or remain
  within the `1e-6 m` source-grazing degeneracy tolerance at the steeper endpoint are skipped prior to root solving
  with zero loss of boundary-free arrivals.
- **Certified adaptive subdivision + exact-slope wavefront Hermite evaluation (`confirmed` ray identity $\partial t / \partial x = p = \cos a / c(z_s)$, Jensen et al. 2011 Ch. 3; certification test `ours`)**:
  On interior knot-free brackets spanning $\ge 4$ range bins, the solver evaluates the midpoint $a_M$ and quarter
  points $a_{Q1}, a_{Q3}$, verifies strict monotonicity of $x(a)$, directly checks the cubic Hermite travel-time
  prediction residual $|t(a_M) - H_3(x_M)| \le 5 \times 10^{-12}\text{ s}$ (yielding $\le 3 \times 10^{-13}\text{ s}$
  on each half-interval) and quadratic launch-sine residual $\le 2 \times 10^{-9}$ ($\le 0.03\text{ ULP}$ of
  `float32`), and evaluates all straddled range bins via arithmetic polynomial evaluation without per-bin
  transcendentals. Brackets near caustics, shadow edges, or knot kinks subdivide or fall back to single-pass
  zero-`log1p`/zero-`atan2` Illinois root polishing (`tol = 1e-11`).
- **Mean-Value-Theorem `angle_margin` filter (`ours`)**: Uses $|\arcsin(s_1) - \arcsin(s_0)|^2 (1 - \max(s_0^2, s_1^2)) \le (s_1 - s_0)^2$
  to skip `> 99%` of `std::asin` calls while keeping `angle_margin` `0-ULP` identical.
- **Process-wide content-addressed LRU caches (`ours`)**: Thread-safe process-wide LRU caches for both raw
  `profile_table` payloads (`24` entries) and finalized `ImagingTable` instances (`32` entries, preserving
  per-`ImagingProfile` `builds()` counts and monotonic `ImagingTable::id` device keys) make repeated `LiveChain` /
  `recon.profile.profile_table` instantiations `< 1 ms`. Setting `GPUSONAR_PROFILE_TABLE_CACHE=0` clears and bypasses
  both caches for uncached cold-start verification.
- **Python offline imaging (`python/gpusonar/recon/profile.py`)**: Routes `profile_table` (and `table_for`) through
  `core.live_profile_table` for profiles with $\le 64$ knots without modifying `sim/refraction.py` or
  `libs/sim/src/refraction.cpp`.

### 2. Incremental Dyadic `RayFan`, Boundary-Tail Pruning & Default Parallel `Coverage` (`libs/live/src/raytrace.cpp`, `libs/live/src/coverage.cpp`, `python/gpusonar/coverage.py`)

- **Bounded incremental dyadic `RayStepper` tree across range rings (`ours`)**: `RayFan::shoot` refines reflection
  transitions per adjacent launch pair `u` across increasing `ranges_[k]`, maintaining up to 9 levels (`<= 511` nodes,
  `~560 KB` per active worker thread) of stateful `RayStepper` instances that step incrementally from `ranges_[k_prev]`
  to `ranges_[k]` in `0–1` layer steps while reusing cached knot slowness and `atanh` values, assembling `edges_[k]`
  in deterministic `u = 0 .. n - 2` order.
- **Mathematically exact query-depth pruning & lazy `atanh` (`ours`)**: When `RayFan` is given the exact set of
  queried depths (`depths` in `coverage_field`; `{z_bottom, z_surface, z_volume...}` in `coverage_reverberation_db`),
  single-bounce surface and bottom bisection tails are pruned as soon as the bracket lies strictly between the
  boundary and `[z_query_min, z_query_max]` inside a non-turning boundary layer, deep bisection steps (`level >= 10`)
  run `RayStepper::to_geom` without `std::atanh`, and only segments straddling at least one queried depth compute
  `.time` and enter `edges_[k]`.
- **Default host parallelism (`workers = 0` auto `parallel_for_host`, `ours`)**: `CoverageOptions::workers` and
  `coverage.DEFAULTS["workers"]` now default to `0` (auto `parallel_for_host` / `OMP_NUM_THREADS` / cgroup CPU cap;
  `workers = 1` forces strict single-thread execution; `workers > 1` runs an explicit thread pool; default
  `coverage.cpp_options` still omits `"workers"` so deployment CLI serialization does not move).

### 3. Host, CUDA, and Metal Backend Compatibility

- `ImagingTable` and `recon::BpProfileTable` keep their exact struct layout, `float32` pointers, and unique monotonic
  `ImagingTable::id`.
- **`Backend::Host`** (`recon::backproject`), **`Backend::Cuda`** (`PlainCudaGraphCache::resolve_profile` in
  `libs/live/src/beamform_cuda.cu`, both eager resident and `cuda_graph: true`), and **`Backend::Metal`**
  (`cached_metal_profile` / `DsProfileHeader` in `libs/live/src/live_metal.mm`) all consume `ImagingProfile` and
  `Coverage` on Ping 1 without any kernel signature changes, so all three backends and both `LiveChain` engines
  (`python` and `cpp`) inherit the cold-start speedup by default.

## Measured Results (`ours`, verified by `examples/live_cold_start_benchmark.py` and `tests/python/test_cold_start_perf.py`)

- **Worse or moved, first**:
  - None on detections, tracks, fallback pixel counts, or coverage recommendations (`0` moved detections, tracks,
    `imaging_fallback_pixels`, or recommended own-depths).
  - Travel-time excess values on curved profiles agree with `core.sim_refracted_first_arrival_table` to `< 5e-9 s`
    (within `0–1 ULP` of `float32`, `< 0.008 mm` one-way range, `> 4x` inside `D-06`'s `2.3e-8 s` phase budget at
    `120 kHz`).
  - `CoverageOptions::workers` and `coverage.DEFAULTS["workers"]` move from `1` to `0` (auto host threads), producing
    bit-identical JSON summaries and `CoverageField` arrays to `workers=1` and `workers=4`.

| Workload | Before (`1` thread) | Before (`8` threads, `D-362`) | After Cold (`2`-vCPU VM, `GPUSONAR_PROFILE_TABLE_CACHE=0`) | After Warm Cache (`GPUSONAR_PROFILE_TABLE_CACHE=1`) | Parity vs Baseline |
| --- | --- | --- | --- | --- | --- |
| `12.7 km` 3-row curved `temperate_climatology` table (`4,043,016` map pixels) | `28,950 ms` | `5,840 ms` | `59.9 ms` (`LiveImagingProfile`, `97.5x` vs 8-core) / `110.3 ms` (with Python copy) | `2.82 ms` (`LiveImagingProfile`) | `< 5e-9 s` delay, `< 1e-6` `dsin`, `0` moved fallbacks/detections |
| Tilted FLS `fls_120k_live_thermocline` table (`(2, 162, 1002)`) | `16,910 ms` | `950 ms` (`4,760 ms` `D-359`) | `437.6 ms` (`38.6x` vs 1-core; Ping 1 `2,039.6 ms` vs Ping 2 `2,085.6 ms`) | `< 2.0 ms` | `< 5e-9 s` delay, `< 1e-6` `dsin`, `0` moved detections |
| 11-depth `12.7 km` shallow-water boundary-reverberation `Coverage` sweep | `37,513 ms` (dev VM) / `~20,600 ms` (L4 host) | — | `1,908.2 ms` (`workers=1`, `19.7x`) / `1,736.8 ms` (`workers=0` on 2 vCPUs, `21.6x`) | `< 0.05 ms` (steady-state `age_pings` reuse) | Bit-identical JSON & `recommend={'own_depth_m': 5, 'gain_m': 539}` |
