# `D-367` (`sonar-c0gl`): Two-Stage Zero-Atomic Sample-Tiled GPU Echo Synthesis & C++20/OpenMP Triangle-Mesh Scattering

## 1. Limitations, Unrun Hardware Targets, and Caveats First

- **Apple Silicon Metal (`libs/sim/src/synth_metal.{metal,mm}`):** written, statically verified on Linux (`test_metal` balanced delimiters, zero `double` tokens, zero `atomic_float` / `atomic_fetch_add_explicit` tokens, explicit address-space qualifiers, `offset:0` constant-buffer bindings, field-for-field struct parity across all 5 shared structs, and `-std=c++14 -fsyntax-only -Wall` host compilation against the `<metal_stdlib>` stub in `test_metal_backend.py`), not yet compiled by Apple's `xcrun metal` or timed on native macOS hardware (`ours`).
- **NVIDIA CUDA (`libs/sim/src/synth_cuda.cu`):** statically type-checked under C++20 (`-Wall -Wextra`) on this CPU worktree VM and numerically verified to `< 1e-7` relative error on CPU via the shared `SONAR_HD` Stage A + Stage B implementation (`libs/sim/include/sonar/sim/synth_tiled.hpp`, `Synth.TiledTwoStagePipelineMatchesHostAcrossAllWaveformsAndBatches` in `tests/cpp/test_sim_synth.cpp`); hardware device execution and wall-clock GPU timing run on the `l4x1` GPU job before merge (`Synth.CudaTiledPipelineIsDeterministicAndMatchesHost`, `Synth.CudaHonoursTheHfmReseedInterval`, `Synth.CudaAndHostAgreeOnASampledPulse`).
- **GPU scratch memory per batch (`synth_cuda.cu`, `synth_metal.mm`):** pre-evaluated `PreparedSynthPair` (`352` bytes in FP64 on CUDA) and `MetalPreparedPair` (`224` bytes in 48-bit `ds_float` on Metal) use temporary device scratch capped at `kSynthMaxPairsPerBatch = 262,144` `(channel, path)` pairs per pass (`~92 MB` max on CUDA, `~59 MB` max on Metal), chunking larger path lists across sequential passes in deterministic path order (`ours`).
- **Near-threshold planar-triangle integral conditioning (`triangle_phase_integral`):** for vertex phase spreads right above the Taylor crossover (`|dphi| = 1.0e-2 .. 1.5e-2` rad, where `w1 * w2 ~ 1.6e-4`), `(cos(dphi) cos(delta / 2) - 1) / (w1 * w2)` amplifies the 1-ULP difference between scalar `libm` `std::cos`/`std::exp` and NumPy's SIMD SVML `np.exp` to `~2.6e-12` relative (`ours`, measured on a 7,291-facet hull at `|q| = 0.04` rad/m). At physical sonar wavevectors (`k = 2 pi f / c >= 25` rad/m) and across all tested `MeshShape.evaluate` geometries (`plate`, `dihedral`, `trihedral`, `manta_mine`, `ship_hull` with 1..3 bounces), C++ and NumPy agree within `4.4e-16 .. 5.4e-15` relative (`< 1e-12`, `ours`).

---

## 2. Two-Stage Zero-Atomic Sample-Tiled GPU Echo Synthesis (`CUDA` & `Metal`)

### Bottleneck Addressed (`D-330`)
Previously, `libs/sim/src/synth_cuda.cu` (`PairFunctor`) and `libs/sim/src/synth_metal.metal` (`synth_pairs_kernel`) launched one thread per `(channel, path)` pair (`ic = gid / n_paths, ip = gid % n_paths`):
1. **32-way atomic serialization & non-determinism:** when `n_paths >= 32`, all 32 lanes in a CUDA warp or Apple SIMD-group shared one channel `ic` and issued `atomicAdd` / `atomic_fetch_add_explicit` to overlapping sample addresses, serializing memory updates and making GPU records non-reproducible run-to-run (`up to 6.9e-7` of peak in `D-330`, `ours`).
2. **Low GPU occupancy on long pulses with moderate path counts:** on long-range flank sweeps (`2 s` pulse -> `16,000..204,800` samples per channel) with `1..50` eigenray paths, `< 5,000` threads crawled serially over hundreds of thousands of samples, leaving SMs / GPU cores under-occupied (`echo_synthesis` was `93 %` of a 12 km CUDA ping in `D-330`, `ours`).

### Architecture (`synth_tiled.hpp`, `synth_cuda.cu`, `synth_metal.{metal,mm}`)
Both GPU backends now execute an on-by-default, record-preserving two-stage pipeline:

1. **Stage A1 — Pair Preparation & Early Culling (`synth_prepare_pairs_kernel`):**
   - `1` thread per `(channel, path)` pair in the current path batch (`batch_chans * batch_paths <= 262,144`).
   - Evaluates the three retarded arrival endpoints `(t0, tm, t1)` (FP64 `arrival_time` on CUDA; 48-bit `ds_arrival_time_core` on Metal), Lagrange quadratic coefficients `(ua, ub)`, drifted channel clock `(start, inv_fs)`, clamped sample window `[n_first, n_last]`, mid-pulse spreading, transmitter/receiver directivity (including steered transmit lines), and the frequency-dependent absorption knot table (`17` knots for swept analytic pulses, up to `33` bands for sampled type-3 pulses).
   - Culls zero-amplitude paths (`amp_re == 0 && amp_im == 0`), out-of-window arrivals (`n_last < n_first`), and zero-directivity paths (`all knots == 0`), marking `active_flag[i] = 0` or `1`.
2. **Stage A2 — Deterministic Per-Channel Compaction (`synth_compact_pairs_kernel`):**
   - `1` threadblock (`256` threads on CUDA, `128` threads on Metal) per channel performs an in-shared-memory prefix scan over `active_flag` to emit strictly increasing `active_idx[0 .. active_count[ic] - 1]`, eliminating all culled pairs while preserving exact `0 .. n_paths - 1` order (`ours`).
3. **Stage B — Zero-Atomic Sample-Tiled Accumulation (`synth_accumulate_tiles_kernel`):**
   - 2-D grid over `(sample_tile, channel)` with `kSynthTileSamples = 512` samples per tile (`64` threads/block on CUDA, `128` threads/threadgroup on Metal).
   - Channels with `active_count[ic] == 0` exit immediately.
   - Stages the tile's initial output slice into `__shared__` / `threadgroup` memory (`s_tile[1024]`, `4 KiB`) with 100 % coalesced loads.
   - Streams active `PreparedSynthPair` / `MetalPreparedPair` descriptors into shared memory in small batches (`8` on CUDA, `16` on Metal). Non-overlapping paths (`p.n_last < tile_n0 || p.n_first > tile_n1`) skip across the entire block in a single uniform branch.
   - For each overlapping path, threads partition the path's disjoint phase-recurrence blocks (`block = hfm_reseed_interval` for HFM, `16` for CW/LFM/Gaussian/Sampled) seeded at `n0 = p.n_first + k * block` — matching `SynthKernel::pair` / `pair_sampled` seeding and stepping identically — and update disjoint entries of `s_tile` with **zero atomics** in strict path order, flushing `s_tile` back to global memory once in a single coalesced burst (`ours`).

### Verified Parity & Determinism (`ours`)
- `Synth.TiledTwoStagePipelineMatchesHostAcrossAllWaveformsAndBatches` (`tests/cpp/test_sim_synth.cpp`): verifies the shared Stage A + Stage B implementation across CW (`0`), LFM (`1`), Gaussian (`2`), multi-band Arbitrary Sampled (`3`), and HFM (`4`), in both complex baseband and real passband, with clock offset/drift, platform acceleration, directional culling, non-zero initial output buffers, and forced 6-pass path batching to **`< 1e-7` relative error** against `Backend::Host`.
- `Synth.CudaTiledPipelineIsDeterministicAndMatchesHost` (`tests/cpp/test_sim_synth.cpp`): verifies bit-for-bit (`0 ULP`) run-to-run CUDA reproducibility and `< 1e-7` parity against `Backend::Host`.

---

## 3. C++20 + OpenMP Triangle-Mesh Kirchhoff `PO`, Multi-Bounce `SBR`, and `MeshBVH` (`[E23]`)

### Bottleneck Addressed
In `python/gpusonar/sim/mesh_targets.py`, `MeshBVH` previously traversed its 30-bit Morton LBVH via level-by-level NumPy wavefront array concatenations (`np.concatenate` across all `depth` tree levels without per-ray early exit on `occluded` or dynamic `best_t` pruning on `first_hit`), and `MeshShape._sbr_evaluate` allocated and sliced ~12 intermediate NumPy arrays per bounce (`ours`).

### Architecture (`mesh_targets.hpp`, `mesh_targets.cpp`, `bind_simcpp.cpp`, `mesh_targets.py`)
- **`sonar::sim::triangle_phase_integral`:** closed-form permutation-symmetric planar-triangle Kirchhoff phase integral (Gordon 1975 `via secondary`; barycentric `sinc` + 4th-order Taylor reduction `ours`, feeding Lavia et al. 2018 arXiv:1805.06945v2 Eq. 1 `confirmed`), parallelized in 256-facet blocks via `sonar::parallel_for_host`.
- **`sonar::sim::MeshBvh`:** builds the identical 30-bit Morton-sorted complete binary AABB heap (Lauterbach et al. 2009 ordering `via secondary`; heap layout `ours`) and traverses each ray on a register/L1 stack (`int64_t stack[64]`, zero heap allocations per ray) using Möller–Trumbore intersection (Möller and Trumbore 1997 `via secondary`):
  - `occluded_one` / `occluded_batch`: nearer-child-first traversal with immediate exit on first hit and zero-copy endpoint broadcasting (`[1, 3]` sensor to `[N, 3]` seabed scatterers).
  - `first_hit_one` / `first_hit_batch`: nearer-child-first traversal with dynamic `best_t` slab pruning.
  - `po_evaluate`: fused OpenMP 1-bounce Kirchhoff `PO` (normal lighting, self-shadow occlusion with monostatic `tx ~= rx` reuse, obliquity, and `triangle_phase_integral`).
  - `sbr_evaluate`: fused OpenMP multi-bounce `SBR` ray-tube tracing (Ling, Chou and Lee 1989 `via secondary`; scalar acoustic collimated ray-tube projection, exit-facet Kirchhoff integral, and 4-step bisector virtual image placement `ours`), caching the exit lookahead `first_hit_one` result for `bounce + 1` when `sbr_bounces >= 3`.
- Compiled with `-ffp-contract=off` (`libs/sim/CMakeLists.txt`) and dispatched automatically by default in `python/gpusonar/sim/mesh_targets.py` when `_gpusonar.sim_mesh_bvh_build` is present, honouring `engine="numpy"` / `GPUSONAR_SIM_ENGINE=numpy` and falling back cleanly to NumPy if the extension lacks the binding (`ours`).

### Measured Benchmark & Parity (`examples/fast_mesh_and_gpu_synth.py`, Linux x86_64 4-core VM, `ours`)
Shipwreck mesh (`TriangleMesh.ship_hull().subdivide(0.95)`: `3,099` `PO` facets, `4,239` 2-bounce `SBR` ray tubes, `50,000` seabed shadow rays at `120 kHz`, best of 3 steady-state runs):

| Stage | NumPy (`ms`) | C++20 1-thread (`ms`) | C++20 4-thread OpenMP (`ms`) | 4-thread Speedup | Parity vs NumPy |
| --- | ---: | ---: | ---: | ---: | --- |
| `triangle_phase_integral` (`3,099` facets) | `1.71` | `0.89` | `0.83` | **`2.0x`** | `4.36e-16` rel |
| Kirchhoff `PO` + 2-bounce `SBR` (`MeshShape.evaluate`) | `1,630.66` | `37.27` (`32.1x`) | `6.46` | **`252.3x`** | `2.71e-15` rel |
| `MeshBVH.occluded` seabed shadow (`50,000` rays) | `5,866.75` | `74.87` (`100.5x`) | `30.84` | **`190.2x`** | **`0 / 50,000`** mismatches |
| **Combined shipwreck mesh pipeline** | **`7,499.11`** | **`113.03` (`77.2x`)** | **`38.14`** | **`196.6x`** | **`<= 2.71e-15` rel, `0` ray mismatches** |
