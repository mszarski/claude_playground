# Agent Execution Playbook: All Remaining Open Software, Real-Time Sim, Calibration, Physics, Compute & Platform Work

This playbook is the master execution manual for autonomous coding agents picking up `gpusonar` on branch `claude/gpu-sonar-suite-u289p5` (after `D-372`). It covers **all 25 remaining open non-wet-end packages** across six tracks:

1. **Track 1 (`RTSIM-1`–`RTSIM-4`) — Real-Time Tick-Driven External Simulation Host & Non-Stop-and-Hop Maneuvering Kinematics:** full architectural & mathematical specification in [`docs/tasks/REALTIME_TICK_SIMULATION_HOST.md`](REALTIME_TICK_SIMULATION_HOST.md).
2. **Track 2 (`CAL-1`–`CAL-3`) — Turnkey Remote-Box Real-Data Calibration & Validation Suite:** full repository tooling spec + remote-box operator/agent runbook in [`docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md`](REMOTE_BOX_CALIBRATION_SUITE.md).
3. **Track 3 (`SIM-1`–`SIM-7`) — Simulation Realism & Modality Gaps** (detailed below).
4. **Track 4 (`LIVE-1`–`LIVE-4`) — `LiveChain` Detection, Tracking & SAS Autofocus** (detailed below).
5. **Track 5 (`COMP-1`–`COMP-4`) — Compute, Tooling, CUDA Atlas Re-renders & Hygiene** (detailed below).
6. **Track 6 (`PLAT-1`–`PLAT-3`) — Non-Wet-End Compute Host Bring-Up** (Apple Silicon macOS Metal 3, bare-metal Linux Sensor Bridge/RoCE & Jetson/DGX Spark `aarch64`, and Nix daemon `flake.lock` / `nix flake check`).

**Explicit Scope Exclusion (Owner Instruction):** Wet-end Flank capture boards, Neptune T170 projector/amplifier/preamp overload bench hardware, vehicle board/navigation wire ICDs (`docs/tasks/VEHICLE_ADAPTERS.md`), and owner sea-trial data (`docs/tasks/REAL_DATA.md`) wait on physical wet-end hardware and vendor/owner answers — do **not** write speculative wet-end or vehicle-adapter code.

---

### Active Wave Takeover & Resume Checkpoint (`RTSIM-1` + `SIM-1` + `SIM-4` + `SIM-5`)

If an incoming agent or different model takes over mid-wave, inspect git worktrees and branches first:

```bash
git branch -v
git worktree list
```

1. **Four conflict-free package branches & worktrees (branched from `claude/gpu-sonar-suite-u289p5` after `D-373`):**
   - **`.claude/worktrees/pkg-sim4` (`pkg/sim4`) — `SIM-4` (`sonar-cct8`, `sonar-uc2c`):** Pure Python (`python/gpusonar/sim/bottom.py`, `tools/fit_sediment.py`, `tests/python/test_bottom_models.py`, `docs/tasks/SEDIMENT_DEFAULTS_DECISION.md`). Implements `J&R (13.78)` `composite`/`combined` validity `UserWarning`, `slope_average="book_1d"`, Wagner `pi^(-1/2)` regression pin, and `volume_model="spectral_3d"` (`rho_rk in [-1, 1]`, `anisotropy_z >= 1.0`, `cutoff_k0`).
   - **`.claude/worktrees/pkg-sim5` (`pkg/sim5`) — `SIM-5` (`sonar-xtqu`, `sonar-9le`, `sonar-64sm`):** Pure Python (`python/gpusonar/sim/surface.py`, `python/gpusonar/sim/timespread.py`, `tests/python/test_surface_models.py`). Implements opt-in `dahl_1999_bistatic` (`Dahl 1999` eqs. `11–13` directional bubble extinction + `SSA(2)` + coherent subtraction), `slope_tail="two_scale"` in `timespread.py` (`SPACE'08` `> 12 deg` `1.89x` decay tail), and opt-in `ultrasonic_capillary_bubble` / diagnostic Bragg `> 70 kHz` FLS surface law.
   - **`.claude/worktrees/pkg-sim1` (`pkg/sim1`) — `SIM-1` (`sonar-3rnh`, `sonar-7iy`):** Pure Python (`python/gpusonar/sim/reverb_relief.py`, `python/gpusonar/sim/bellhop3d.py`, `tests/python/test_reverb_relief.py`, `tests/python/test_3d_scenarios.py`). Implements opt-in `include_multi_bounce=True` (`relief_multi_bounce: true`, restoring `5–6 dB` beyond `5 H`), separated bistatic TX/RX radial fans when `|tx[:2] - rx[:2]| > 1.0 m`, batched irregular-facet `Bellhop3DProvider.facet_eigenrays` (`< 40 MB` `.arr` chunks) so `eigenray3d` supports 3-D relief reverberation, and `audit_canyon_tl_scaling()` (`RunType 'I'` vs `'C'`).
   - **`.claude/worktrees/pkg-rtsim1` (`pkg/rtsim1`) — `RTSIM-1` (`sonar-jd3h`):** C++20/CUDA/Metal/Python (`libs/sim/include/sonar/sim/pose_buffer.hpp`, `synth_kernel.hpp`, `synth_tiled.hpp`, `libs/sim/src/{synth.cpp,synth_cuda.cu,synth_metal.metal,paths.cpp}`, `python/gpusonar/_core.cpp`, `python/gpusonar/sim/{propagation.py,simulator.py}`, `tests/cpp/test_pose_buffer.cpp`, `tests/python/test_realtime_kinematics.py`). Full mathematical spec in [`docs/tasks/REALTIME_TICK_SIMULATION_HOST.md`](REALTIME_TICK_SIMULATION_HOST.md) (`RTSIM-1`).
2. **Prebuilt environment on the devbox (no oracle rebuild needed):**
   - Acoustics Toolbox binaries (`bellhop.exe`, `bellhop3d.exe`, `Kraken/bounce.exe`, `Kraken/kraken.exe`, `Krakenc`, `Scooter/scooter.exe`, `Scooter/sparc.exe`) live under `$HOME/at/` (`export GPUSONAR_BELLHOP=$HOME/at/Bellhop/bellhop.exe GPUSONAR_BELLHOP3D=$HOME/at/Bellhop/bellhop3d.exe GPUSONAR_KRAKEN_DIR=$HOME/at/Kraken` — **never** read `.f90` GPL source!).
   - Base CMake Ninja build lives in `/tmp/build-base` (configured against `$HOME/venv/bin/python` with `-DSONAR_CERES_DIR=/opt/ceres-nosuitesparse -DSONAR_ALLOW_SUITESPARSE=OFF`). For `pkg-rtsim1`, build in `/tmp/build-rtsim1` with `-j2`.
3. **Finishing & merging checklist once all 4 branches have passing local commits:**
   - Merge `pkg/sim4`, `pkg/sim5`, `pkg/sim1`, and `pkg/rtsim1` onto staging branch `pkg/d374-d377-staging` (they touch disjoint files).
   - Rebuild `/tmp/build-staging` (`-j2`), run `ctest --test-dir /tmp/build-staging -E pytest --output-on-failure`, plus `test_metal_backend.py`, `test_doppler_device.py`, `test_bottom_models.py`, `test_surface_models.py`, `test_reverb_relief.py`, `test_3d_scenarios.py`, and `test_realtime_kinematics.py`.
   - Launch the 3-shard full CUDA gate (`GPUSONAR_SHARD=1/3`, `2/3`, `3/3` via `tools/gpu_job.sh` per `docs/HANDOFF.md` Sec. 4).
   - Append `D-374`–`D-377` to `docs/DECISIONS.md`, update `docs/STATUS.md`, `docs/FUTURE_WORK.md` (marking `sonar-cct8`, `sonar-uc2c`, `sonar-xtqu`, `sonar-9le`, `sonar-3rnh`, `sonar-7iy`, and `RTSIM-1` done), sync all 5 `SINCE_DOCS` (`README.md`, `docs/ARCHITECTURE.md`, `docs/FUTURE_WORK.md`, `docs/HANDOFF.md`, `docs/handoff/README.md`) to `D-377`, verify `test_state_documents.py` + `test_overview_docs.py` + `test_yaml_numbers.py` pass `0` failures, close the completed `bd` issues (restoring `.beads/issues.jsonl`), and fast-forward `claude/gpu-sonar-suite-u289p5`.

---

## 0. Mandatory Ground Rules, Worktree Recipe & Conflict-Free Parallel Dispatch

Every agent **must** follow these binding rules (`CLAUDE.md`, `AGENTS.md`, `docs/HANDOFF.md` sections 2, 3, 4, and 11):

### 0.1 Non-Negotiable Repository Rules
1. **Check decision history before touching any file or config key:**
   ```bash
   rg -n "<filename_or_config_key>" docs/DECISIONS.md
   ```
   `docs/DECISIONS.md` is **append-only**: never rewrite an earlier `D-xxx` entry; only the orchestrating session appends a new `D-xxx` entry and runs `bd`.
2. **Failing-before / passing-after tests in both engines:** Every behaviour change requires a test that fails before and passes after. Never weaken a test bound without stating so plainly in your report and decision entry.
3. **Dual live-chain engine equality:** Any change in `python/gpusonar/{live,detect,classify,doppler,elevation,coverage}.py` **must** be implemented identically in C++ (`libs/live/`) in the same package and verified with `tests/python/test_live_cpp.py`.
4. **Tri-backend parity (`Host`, `CUDA`, `Metal`) & single-TU CUDA rule:**
   - Any kernel or option added to `Backend::Cuda` (`*.cu`) **must** also be implemented in `Backend::Metal` (`*.metal` + `*.mm`, preserving 48-bit `ds_float` Dekker/Knuth delay/phase arithmetic and explicit `SONAR_DS_ADDRESS_*` address-space qualifiers in `libs/core/include/sonar/core/ds_float.hpp`) or explicitly fall back / refuse as documented in `docs/METAL.md`.
   - Always run `tests/python/test_metal_backend.py` (which compiles all 6 `.metal` shaders under `-std=c++14 -fsyntax-only -Wall` against the `<metal_stdlib>` stub and checks field-for-field struct layouts and `offset:0` `constant` bindings) and `tests/python/test_doppler_device.py` (which uses `nm` to verify `recon::BpKernel` is instantiated **only** in `backproject_cuda.cu`, `DetectorGivenCellKernel` **only** in `detector_cuda.cu`, and `Bank*Kernel` **only** in `doppler_cuda.cu`).
5. **Opt-in vs. default rules:** New behaviour is **opt-in by default** unless it preserves or strictly improves outputs with zero regressions. **Stop and ask the owner** (with worst-first before -> after numbers on representative scenes) before moving any shipped default output, changing the `PingRecord` HDF5 schema (`1.1.0`, `docs/RECORD_FORMAT.md`), or adding any large/copyleft dependency.
6. **Clean-room & licensing firewall:**
   - **Never** fetch or read the distribution-limited report `APL-UW TR 9407` from anywhere.
   - **Never** read GPL-3 source code (`Bellhop`, `Bellhop3D`, `KRAKEN`, `SCOOTER`, `SPARC`, `bellhopcxx`, `bellhopcuda`) while writing core code; invoke GPL oracles strictly as separate processes (`find_bellhop()`, `tests/python/sparc_oracle.py`).
7. **Provenance & naming hygiene:** Lead reports and `DECISIONS.md` entries with **what failed, regressed, or traded off first**. Tag every equation, constant, and number with `confirmed` (read directly in primary source), `via secondary`, `ours`, or `unconfirmed`. Use `flank` and `FLK-1..4` everywhere (zero legacy vendor array names).
8. **YAML & path hygiene:** Write scientific notation in YAML with a decimal point and explicit sign (`38.0e+3`, `1.0e-4`, never `38.0e3` — enforced by `tests/python/test_yaml_numbers.py`). Never write machine-local scratch or user home-directory paths in tracked docs (`tests/python/test_state_documents.py`). Never stage `.beads/`.

### 0.2 Worktree Build & Local CPU Test Recipe
Always work in an isolated worktree under `.claude/worktrees/<pkg>` with the build directory in `/tmp/build-<pkg>` (`-j2` max on the shared CPU VM):

```bash
git worktree add -b pkg/<pkg> .claude/worktrees/<pkg> claude/gpu-sonar-suite-u289p5

cmake -S .claude/worktrees/<pkg> -B /tmp/build-<pkg> -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON \
  -DSONAR_ENABLE_CUDA=OFF -DSONAR_BUILD_HOLOSCAN=OFF \
  -DSONAR_CERES_DIR=/opt/ceres-nosuitesparse -DSONAR_ALLOW_SUITESPARSE=OFF
cmake --build /tmp/build-<pkg> -j2

# C++ GoogleTest suites
ctest --test-dir /tmp/build-<pkg> -E pytest --output-on-failure

# Python pytest (temporary `build` symlink ONLY when running sonar_live CLI binary tests, then remove!)
ln -s /tmp/build-<pkg> .claude/worktrees/<pkg>/build
PYTHONPATH=.claude/worktrees/<pkg>/python OMP_NUM_THREADS=1 \
  python3 -m pytest .claude/worktrees/<pkg>/tests/python/<test_file>.py -q -p no:cacheprovider
rm .claude/worktrees/<pkg>/build
```

### 0.3 Pre-Merge Documentation & 3-Shard CUDA Gate
1. Run documentation & static shader gates locally:
   ```bash
   PYTHONPATH=<worktree>/python python3 -m pytest \
     tests/python/test_state_documents.py \
     tests/python/test_overview_docs.py \
     tests/python/test_yaml_numbers.py \
     tests/python/test_metal_backend.py -q -p no:cacheprovider
   ```
   - Keep `CLAUDE.md` lines `4..end` mirrored verbatim in `AGENTS.md` (before the Codex block).
   - Keep the single-line `- **Since 2026-12-04 (D-323 to D-<last>)...` summary identical across all 5 `SINCE_DOCS` (`README.md`, `docs/ARCHITECTURE.md`, `docs/FUTURE_WORK.md`, `docs/HANDOFF.md`, `docs/handoff/README.md`) matching the highest `### D-<last>` in `docs/DECISIONS.md`.
   - Keep `docs/FUTURE_WORK.md` Section 4 (`3.1`–`3.13`) open/closed labels matched with `.beads/issues.jsonl`.
2. Run all 3 CUDA shards on Hugging Face Jobs (`tools/gpu_job.sh`, `GPUSONAR_SHARD=1/3..3/3`) on **one single commit**:
   - Shard 1 on `l4x1` (required for `test_hsb.py`'s strict `< 5.0 ms` loopback jitter gate); Shards 2 & 3 on `l4x1` or `a10g-large`, with `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 GPUSONAR_HOLOSCAN_CPP=1 GPUSONAR_HSB=1 GPUSONAR_REQUIRE_ORACLES=1`.
   - Delete temporary tarballs from the HF CI dataset immediately after completion, and remove `.claude/worktrees/<pkg>` and `/tmp/build-<pkg>` after fast-forward merge.

### 0.4 Conflict-Free Parallel Dispatch Matrix (25 Packages Across Waves A–E + Platform)

| Wave | Concurrent Worktrees (Zero File Overlap) | Isolated Subtrees Touched |
| --- | --- | --- |
| **Wave A** | `RTSIM-1` (non-stop-and-hop maneuvering kinematics), `CAL-1` (offline bundle & sidecar/coherence validator), `SIM-1` (3-D relief reverb), `LIVE-1` (`sweep_bank` profile table), `LIVE-4` (SAS surge autofocus) | `synth_*/paths.cpp` \| `validate_real_sidecar/simcal` \| `bellhop3d/reverb_relief` \| `doppler_*/live_metal` \| `motion.py/libs/motion` |
| **Wave B** | `RTSIM-2` (`RealtimeSimHost` mutable entity session), `CAL-2` (`trial_ingest` + sub-ping nav/CTD + TX replica), `SIM-3` (FLS refocus + `refracted` mesh aspect), `SIM-4` (3-D spectral sediment volume), `LIVE-2` (12 km multipath + SNR fit) | `realtime_host/wakes` \| `trial_ingest/nav_adapter` \| `recon/fls,perpath` \| `sim/bottom` \| `classify/chain/tracker` |
| **Wave C** | `RTSIM-3` (async `own_rays` cache + `TiledWorldTexture` + passive chunks), `CAL-3` (`k_clutter_fit` + 5-stage box orchestrator), `SIM-2` (Mills coded TX), `SIM-5` (Dahl 1999 surface), `SIM-6` (rough penetration) | `own_rays_cache/reverb` \| `k_clutter_fit/run_box_calibration` \| `transmit_beams/mills_cross` \| `sim/surface,timespread` \| `sim/penetration` |
| **Wave D** | `RTSIM-4` (geodetic tick transport & imagery publisher), `SIM-7` (rain/Del Grosso/Chen–Millero/head wave), `LIVE-3` (FLS gallery `echo_position` & merge), `COMP-1` (GPU live `serve`), `COMP-2` (offline GPU parity harness) | `sim/transport,sonar_sim_host` \| `ambient/envbuild` \| `tools/gallery,deploy/fls_*` \| `sonar_live_hsb/apps` \| `verify_local,test_gpu_parity_any` |
| **Wave E** | `COMP-3` (`find_bellhop` + `bellhopcxx -1` + 24 CUDA atlas pages), `COMP-4` (`system_summary.py` sync + duplicate cleanup + `bd` reconciliation) | `figures/scenes,study tools` \| `tools/system_summary,docs` |
| **Platform** | `PLAT-1` (Apple Silicon macOS Metal 3), `PLAT-2` (Bare-metal HSB/RoCE & Jetson/DGX Spark), `PLAT-3` (Nix daemon `flake.lock` & `nix flake check`) | Executed directly on the target macOS, bare-metal Linux/`aarch64`, or Nix-enabled host |

---

## 1. Track 1: Real-Time Tick-Driven External Simulation Host (`RTSIM-1` – `RTSIM-4`)

**Full specification, equations, C++/CUDA/Metal/Python structs, and 4 acceptance test suites:** [`docs/tasks/REALTIME_TICK_SIMULATION_HOST.md`](REALTIME_TICK_SIMULATION_HOST.md).

- **`RTSIM-1` — Non-stop-and-hop maneuvering kinematics (ownship & reflector):**
  - Build `PoseRingBuffer` (`libs/sim/include/sonar/sim/pose_buffer.hpp` + `core.PoseRingBuffer`, $C^1$ cubic Hermite position/velocity/acceleration + unwrapped/quaternion `rpy` interpolation).
  - Fix 3-D diving/climbing & curved-ray reflector Doppler in `libs/sim/src/paths.cpp` (`L726–L736`) and `python/gpusonar/sim/propagation.py` (`pair_eigenrays`, `L1402–L1419`) via Fermat ray-tangent projection $\mathbf{v}_{q,\text{eff}} = \frac{c_0}{c_{\text{tgt}}}(\mathbf{v}_{\text{tgt}}\cdot\hat{\mathbf{u}}_{\text{arr,out}})\hat{\mathbf{u}}_{\text{launch,out}} + \mathbf{R}_{\text{arr}\to\text{launch}}\mathbf{v}_{\perp,\text{out}}$ (and symmetrically for `back` -> $\mathbf{v}_{p,\text{eff}}$).
  - Evaluate dynamic reflectors at their retarded hit time $t_{\text{hit}} = t_{\text{tx}} + t_s$ (`3`-step fixed-point lookup on `PoseRingBuffer`, optional `q_accel`/`p_accel`), and sample ownship's `PingRecord.navigation.ins` (`10–100 Hz` `InsSample` table, `record.hpp` `L147`) directly inside Stage A1 `arrival_time` (`synth_tiled.hpp`, `synth_cuda.cu`, `synth_metal.metal`) at $u \in \{0, T/2, T\}$.
- **`RTSIM-2` — Stateful mutable world & entity session (`python/gpusonar/sim/realtime_host.py`):**
  - `RealtimeSimHost` with `upsert_asset(AssetSpec)`, `remove_asset(asset_id)`, `on_tick(sim_time_s, ownship, assets)` updating dynamic target slices, rolling `ShipWake` ribbons (`wakes.py`), occluders, and passive `sources` without rebuilding static seafloor/environment state.
- **`RTSIM-3` — Real-time wall-clock caches & causal sub-window / passive streaming:**
  - Thread-safe async quantized-depth `(z_own_bin, bathy_sector, ssp_hash)` `OwnRaysProvider` cache (`own_rays_cache.py`), unbounded spatial-hashed `TiledWorldTexture` K-clutter (`sim/reverb.py`), causal end-of-window active ping scheduler, and phase-continuous `0.5 s` passive `--listen` / `GSFB` frame chunking.
- **`RTSIM-4` — External tick bus adapter, WGS-84 geodesy & imagery publisher (`sim/transport.py`, `tools/sonar_sim_host.py`):**
  - `WGS-84 (lat, lon, depth_m) <-> re-anchored tangent-plane NED` (preserving `LiveChain` track IDs across `25 km` origin re-anchors), zero-dependency UDP/stdio JSONL+binary (and optional `pyzmq`) `TransportAdapter`, georeferenced track/BTR + FLS/SAS image frame publishing, and `reset`/`pause`/`time_scale` sim-clock controls.

---

## 2. Track 2: Turnkey Remote-Box Real-Data Calibration Suite (`CAL-1` – `CAL-3`)

**Full specification, CLI contracts, privacy rules, and remote-box operator runbook:** [`docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md`](REMOTE_BOX_CALIBRATION_SUITE.md).

- **`CAL-1` — Air-gapped offline bundle packer & pre-flight sidecar/coherence validator:**
  - `tools/pack_calibration_bundle.sh` (bundles repo + optional pinned Acoustics Toolbox source for offline `-DSONAR_BELLHOP_SOURCE_DIR=` CMake builds) and `tools/validate_real_sidecar.py` (verifies `.wav`/`.oculus`/`.aris`/`.raw` headers against `sidecar.yaml`, measures ADC clipping & post-TX overload recovery `blanking_after_s`, checks $r_{\text{surf}} + r_{\text{bot}} \approx H$, and audits all $\binom{M}{2}$ pairwise diffuse-noise $\operatorname{sinc}(2fd_{ij}/c)$ zero crossings to detect dead or swapped ADC cables).
- **`CAL-2` — Universal trial log + `10–100 Hz` sub-ping INS/DVL/CTD ingest & TX monitor replica extraction:**
  - `python/gpusonar/trial_ingest.py` and `tools/ingest_trial_log.py` converting multi-channel/per-board `.wav`, raw 16/24/32-bit PCM, `.oculus`, `.aris`, `EK80` `.raw`, or `.sio` + vehicle nav logs (`tools/nav_adapter.py`) + CTD casts (`TEOS-10` + `cast_anchor_local`) into non-stop-and-hop `PingRecord` `.h5` containers (`record.navigation.ins` & `record.environment.profile_*` populated), plus `monitor_channel` TX replica extraction (`WaveformType::Arbitrary`).
- **`CAL-3` — Empirical K-clutter estimator & 5-stage box calibration orchestrator:**
  - `python/gpusonar/k_clutter_fit.py` (estimates de-trended reverberation `k_shape` $\hat{\nu}$, `texture_corr_m`, and `texture_tau_s` with KS goodness-of-fit) and `tools/run_box_calibration.py` (element trim -> `fit_noise` `.h5` -> NNLS boundary + sediment + K-clutter fit on GPU/CPU -> Python == C++ `LiveChain` replay & `FLK-3` false-alarm audit -> sanitized `--export-safe` YAML/JSON output guaranteed free of raw samples, file paths, or lat/lon coordinates).

---

## 3. Track 3: Simulation Realism & Modality Gaps (`SIM-1` – `SIM-7`)

### `SIM-1` (`sonar-3rnh`, `sonar-7iy`): 3-D Relief Reverberation (`eigenray3d`) & Multi-Bounce / Bistatic `reverb_relief.py`

- **Existing files & exact lines:**
  - `python/gpusonar/sim/bellhop3d.py`: `write_env3d` (`L153`), `merge_arrivals` (`L329`), `Bellhop3DProvider` (`L428`).
  - `python/gpusonar/sim/reverb_relief.py`: `_gridded_eigenrays` (`L143`), `_leg` (`L153`), `directional_power` (`L189`).
  - Task context: `docs/tasks/PROPAGATION_3D.md` Package 3.
- **Step-by-step implementation:**
  1. **Retain pre-facet bottom-bounce legs in `reverb_relief._leg` (`L153`, `sonar-7iy`):**
     - Currently `_leg` filters `es.n_bottom == 0`, losing **`5–6 dB` beyond `5 H`** over reflective sand/rock beds. Add `include_multi_bounce: bool = False` (opt-in key under `reverberation[*].relief_multi_bounce: true`).
     - When enabled, retain all valid eigenrays (`es.valid`) with `es.n_bottom >= 0`. Compute local grazing at each 3-D bathymetry facet $\mathbf{x}_j$ with inward water unit normal $\hat{\mathbf{n}}_j$ from the terminal arrival unit vector `es.arrival` ($\hat{\mathbf{u}}_{\text{arr}}$): $\sin\theta_{\text{grazing}} = \max(0.0,\; -\hat{\mathbf{u}}_{\text{arr}} \cdot \hat{\mathbf{n}}_j)$. Apply `Horizon` line-of-sight terrain shadowing (`L109`) strictly to `n_surface == 0 & n_bottom == 0` direct legs (multi-bounce waveguide legs step over near-field ridges via surface reflections).
  2. **Separated bistatic TX / RX ground points (`reverb_relief.directional_power`, `L189`, `sonar-7iy`):**
     - Currently `directional_power` rejects or aliases `np.linalg.norm(tx[:2] - rx[:2]) > 1.0` under Bellhop/`own_rays`. When `|tx[:2] - rx[:2]| > 1.0`, instantiate/query two radial caches — one centred at `(tx[0], tx[1], tx[2])` and one at `(rx[0], rx[1], rx[2])` — computing each facet's `(r_tx, az_tx)` and `(r_rx, az_rx)` independently before pairing outbound and inbound legs and computing true 3-D bistatic azimuth $\phi_{\text{bi}}$ between $-\hat{\mathbf{u}}_{\text{arr,tx}}$ and $+\hat{\mathbf{u}}_{\text{arr,rx}}$ projected onto the facet tangent plane.
  3. **Batched irregular scattering-ring `Bellhop3D` reverberation & canyon scaling audit (`bellhop3d.py`, `sonar-3rnh`):**
     - Add `Bellhop3DProvider.facet_eigenrays(source, facet_xyz, *, chunk_facets=1024, cache_dir=None)`: chunk `facet_xyz` into azimuth/range tiles so each `bellhop3d.exe` `.arr` file stays `< 40 MB` (well below `max_file_mb = 300 MB`), caching merged `(delay, amplitude, launch, arrival, n_surface, n_bottom)` arrays by SHA-256 of `(env3d_bytes, bty3d_bytes, chunk_xyz_f64)`.
     - Audit the `10.4 dB` arrival-to-coherent-TL scaling factor on `flank_canyon_3d`: compare incoherent TL (`RunType = 'I'`) vs. coherent TL (`'C'`) vs. raw `merge_arrivals` (`L329`) sum in a diagnostic function `audit_canyon_tl_scaling()`, and cap/use incoherent `'I'` scaling for diffuse reverberation facets so coherent mode interference nulls do not inject artificial `+10 dB` spikes into adjacent scattering rings.
- **Acceptance tests:**
  - `tests/python/test_reverb_relief.py`: (a) flat-bed `reverb_relief` with `relief_multi_bounce=True` matches `ImageSourceProvider` waveguide reverberation within `1.0 dB` from `1 H` to `10 H`; (b) bistatic `|tx - rx| = 25 m` is reciprocal (`tx <-> rx` to `< 1e-12`) and converges smoothly to monostatic as `|tx - rx| -> 0`.
  - `tests/python/test_3d_scenarios.py` (gated by `find_bellhop3d()`): opt-in `eigenray3d` bottom reverberation over flat bathy matches 2-D `own_rays` within `1.5 dB`, and `flank_seamount_3d` exhibits `> 4 dB` upslope illumination excess over downslope acoustic shadow.

---

### `SIM-2` (`sonar-j530`, `sonar-dzz8`, `sonar-il2r`): Mills-Cross FLS Single-Ping Orthogonal Coded Transmit & Sub-Aperture Source-Level Budgeting

- **Existing files & exact lines:**
  - `python/gpusonar/transmit_beams.py`: `validate` (`L89`, currently raises on `mode == "coded"`), `beam_width_rad` (`L239`), `level_db` (`L248`), `line_pattern` (`L284`).
  - `python/gpusonar/recon/mills_cross.py`: `cycle_images` (`L73`), `narrow_elevation` (`L113`).
  - `python/gpusonar/sim/simulator.py` & `configs/sonars/fls_*_cross.yaml`.
- **Step-by-step implementation:**
  1. **Enable `transmit.schedule: {mode: coded, coding: subband | up_down_chirp}` (`transmit_beams.py` `L89`):**
     - `coding: "subband"`: partition the sonar's `[f_start, f_stop]` sweep bandwidth $B$ into $M$ disjoint sub-bands (`guard_fraction: 0.1`, Tukey `window_alpha: 0.25`), assigning sub-band $m \in \{0, \dots, M-1\}$ to elevation beam $m$ in `transmit.beams`. Cross-beam isolation exceeds `35 dB` at the cost of $M\times$ coarser range resolution $c / (2 B_{\text{sub}})$.
     - `coding: "up_down_chirp"` ($M = 2$ beams): beam 0 transmits `[f_start -> f_stop]` (up-chirp) and beam 1 simultaneously transmits `[f_stop -> f_start]` (down-chirp) over full bandwidth $B$ and duration $T$ (full range resolution preserved; cross-beam correlation floor $-10\log_{10}(BT)\text{ dB}$, e.g. `-20 to -27 dB` for $BT = 100..500$).
  2. **Multi-beam single-ping superposition in `simulate_ping` (`simulator.py`):**
     - When `parsed_schedule["mode"] == "coded"`, loop over all $M$ active coded beams in a single ping: set each beam's steered `line_axis` / `line_offset` and per-beam `WaveformParams`, calling `core.synthesize_into` (and `ReverbBatched`) accumulating directly into the same `record.samples` buffer (`D-367`'s tiled CUDA and Metal kernels already stage `s_tile` from initial `out` and accumulate deterministically at `0 ULP`!). Record the coded beam table in `record.metadata.extra_json` under `"gpusonar": {"transmit_coded": [...]}` (no `1.1.0` HDF5 schema change).
  3. **Single-ping multi-elevation decoding (`recon/mills_cross.py`):**
     - Add `coded_images(record, ranges, bearings_rad, *, backend=core.Backend.Host, **bp_kw) -> list[np.ndarray]`: for each coded beam $m$ in `extra_json`, clone/re-compress `record` with beam $m$'s replica (`dsp.pulse_compress`), backproject onto `(ranges, bearings_rad)`, and pass the $M$ single-ping images into `narrow_elevation` (`L113`) to estimate per-pixel 3-D `(range, bearing, elevation, z)` from **one ping** with zero inter-ping AUV motion blur!
  4. **Sub-aperture source-level law & Hann narrow-beam table (`sonar-dzz8`, `sonar-il2r`):**
     - Add opt-in `transmit.subaperture_level_mode: "physical"` (`default: "configured"` so zero shipped scenes move): computes $\text{SL}_m = \text{SL}_{\text{full}} + 20\log_{10}\!\bigl(\frac{L_m}{L_{\text{full}}}\frac{1}{N}\sum_n w_n\bigr)$ (`-6.02 dB` coherent amplitude shading loss for Hann `confirmed` Harris 1978 Proc. IEEE 66(1); `-12.04 dB` for a quarter-length unshaded sub-line).
     - Refresh `docs/FLS_3D_DESIGN.md` with Hann narrow-beam metrics, per-beam `SonarEquation` link budget, and single-ping `coded` vs. multi-ping `cycle` accuracy on a moving AUV.
- **Acceptance tests (`tests/python/test_mills_cross.py`):**
  - Moving AUV (`2.0 m/s` surge + `5 deg/s` yaw) imaging 3 targets at distinct depths (`2 m`, `10 m`, `18 m`): assert single-ping `coded` (`subband` $M=4$ and `up_down_chirp` $M=2$) recovers elevation within `< 0.4 deg` (`< 0.35 m` depth at `50 m`), whereas 4-ping uncompensated `cycle` smears across bearings, and verify NumPy == C++ (`Host`/`CUDA`).

---

### `SIM-3` (`docs/tasks/FLS_REFRACTION.md`, `D-332`, `D-351`): Above-Thermocline FLS Refocusing & `refracted`-Tier Per-Path Mesh Aspect

- **Existing files & exact lines:**
  - `python/gpusonar/recon/fls.py` (`fan_image`, `L147`), `python/gpusonar/recon/profile.py`, `libs/recon/include/sonar/recon/backproject_kernel.hpp`.
  - `python/gpusonar/sim/perpath.py` (`applies` `L49`, `pair_amplitudes` `L154`), `python/gpusonar/sim/refraction.py`, `libs/sim/src/refraction.cpp`.
- **Step-by-step implementation:**
  1. **Fix above-thermocline FLS azimuthal/radial defocusing (`area x1.85 -> <= 1.10x`, `-6.9 dB -> >= -0.5 dB`):**
     - Run `python3 tools/fls_refraction_measure.py` to inspect the above-thermocline target on `fls_120k_thermocline`: check where `cone_points` (`recon/fls.py` `L53`) or `BpProfileTable` (`d_dsin` cone-angle shift vs. element horizontal offset $y_m$) leaves residual quadratic phase across the horizontal receive line when the target depth `image_depth` sits above a strong gradient layer.
     - Ensure `BpProfileTable` lookup in `backproject_kernel.hpp` (shared across `Host`, `CUDA`, and `Metal` via `ds_float.hpp`!) evaluates exact per-element horizontal range $r_m = \sqrt{(x_{\text{px}} - x_m)^2 + (y_{\text{px}} - y_m)^2}$ into the `(sensor_z, target_z, r_m)` travel-time excess table rather than applying an array-centre range shift + planar `dsin` approximation when $r_m$ varies across wide-aperture FLS channels.
  2. **Enable per-path mesh Kirchhoff `PO`/`SBR` aspect & shadows on `RefractedProvider` (`perpath.py` `L49`):**
     - Extend `perpath.applies(provider, scene)` (`L49`) and `perpath.per_path_two_way` (`L202`) to accept `RefractedProvider` (when `synthesis.per_path_targets` / `per_path_shadows` is true):
       - Read per-ray `out.arrival[s, ko, :]` and `back.arrival[s, kb, :]` unit vectors at the target (`D-366` C++ and Python `RefractedProvider` already populate exact Snell-refracted 3-D `launch` and `arrival` unit vectors!).
       - Place virtual sensor positions at $\mathbf{x}_{\text{tx,virt}} = \mathbf{x}_{\text{tgt}} - r_{\text{out}}\,\hat{\mathbf{u}}_{\text{arr,out}}$ and $\mathbf{x}_{\text{rx,virt}} = \mathbf{x}_{\text{tgt}} - r_{\text{back}}\,\hat{\mathbf{u}}_{\text{arr,back}}$ when calling `MeshShape.evaluate` (`C++` `MeshBvh::po_evaluate` / `sbr_evaluate`), and test curved polyline chord visibility per bounce family `(ko, kb)` rather than only on `earliest_paths`.
       - Measure before -> after on all 13 shipped `refracted` scenes (`fls_120k_thermocline`, `sas_auv_thermocline`, finned cylinder `+0.40 m` shift); if any shipped default moves noticeably, report worst-first numbers to the owner before flipping the default on `refracted`.
- **Acceptance tests:**
  - `tests/python/test_recon_profile.py`: above-thermocline point target `-3 dB` focal area within `1.10x` and peak power within `0.5 dB` of its isovelocity twin on `Host` and `CUDA` (and Metal shader check passes).
  - `tests/python/test_refraction_rays.py`: 3-D mesh plate/cylinder behind a thermocline evaluates specular glint at the Snell-refracted local grazing angle (matching analytic rotated free-field Kirchhoff `PO` to `< 0.1 dB`).

---

### `SIM-4` (`sonar-cct8`, `sonar-uc2c`): 3-D Spectral/Bistatic Sediment Volume Scattering & Composite-Roughness Validity Guards

- **Existing files & exact lines:**
  - `python/gpusonar/sim/bottom.py` (`L572+`, `item_volume_spectral`, `composite`/`combined` models), `python/gpusonar/sim/reverb.py`, `tools/fit_sediment.py`.
  - References (`confirmed` reading notes in repo — **never** read `APL-UW TR 9407`): `docs/references/jackson_richardson_2007/04_scattering_models.md`, `docs/references/bottom_bistatic_williams_jackson_1998.md`, `docs/ASSUMPTIONS_AND_REFERENCES.md` Sec. 7 (`3.4`, `3.5`).
- **Step-by-step implementation:**
  1. **J&R `(13.78)` validity warnings & `book_1d` slope averaging (`sonar-uc2c`, `bottom.py`):**
     - Emit a one-shot `UserWarning` when `roughness_model in ("composite", "combined")` is called with large-scale RMS slope $\sigma_{sL} \ge 0.1$, grazing $\min(\theta_i, \theta_s) < 20^\circ$, or partition wavenumber $K_c$ exceeding Bragg $2 k_0 \cos\theta$.
     - Add `slope_average="book_1d"` implementing J&R `(13.82)` 1-D Gaussian slope quadrature alongside the default 2-D quadrature, and add a unit check pinning Wagner (1967) shadowing $\pi^{-1/2}$ normalization.
  2. **General 3-D power-law sediment volume kernel (`sonar-cct8`, `bottom.py`, `reverb.py`, `tools/fit_sediment.py`):**
     - Extend `williams_jackson_1998` / add `volume_model="spectral_3d"` (`default="stockhausen"` unchanged) supporting general density-compressibility cross-correlation $\rho_{rk} \in [-1.0, 1.0]$ (currently fixed to `-1`) and vertical anisotropy ratio $\Lambda_z \ge 1.0$ in the 3-D refracted Bragg spectrum:
       $$\Phi_{\gamma\gamma}(\Delta\mathbf{k}) = \frac{w_3}{\bigl(\Delta k_x^2 + \Delta k_y^2 + \Lambda_z^2 |\operatorname{Re}\Delta k_{2z}|^2 + K_{0v}^2\bigr)^{\gamma_3 / 2}}$$
       where $\Delta\mathbf{k}_2$ uses complex Snell-refracted sediment vertical wavenumbers $k_{2z}(\theta_i), k_{2z}(\theta_s)$ (`_vertical`, `L375`).
     - Add `--volume-model` to `tools/fit_sediment.py`, and generate the before -> after comparison table for `small_slope` vs. `williams_jackson_1998` bistatic join (`6–7 dB` at `20–45 deg` on sand) in `docs/tasks/SEDIMENT_DEFAULTS_DECISION.md` for owner review.
- **Acceptance tests (`tests/python/test_bottom_models.py`):**
  - Exact bistatic reciprocity $\sigma_v(\theta_i, \theta_s, \phi) = \sigma_v(\theta_s, \theta_i, \phi)$ to `< 1e-13`; isotropic limit ($\gamma_3 = 0$) reduces to Stockhausen within `< 1e-10`; forward-vs-backscatter shift matches `4–10.6 dB` for $\gamma_3 \in [3.0, 4.0]$; out-of-bounds `composite` emits `UserWarning`.

---

### `SIM-5` (`sonar-xtqu`): Dahl (1999) Asymmetric Bistatic Sea-Surface Law & SPACE'08 Steep Forward-Scatter Tails

- **Existing files & exact lines:**
  - `python/gpusonar/sim/surface.py` (`bubble_loss_db` `L144`, `bistatic_strength` `L331`), `python/gpusonar/sim/timespread.py`, `python/gpusonar/sim/reverb.py`.
  - References (`confirmed` reading notes in repo): `docs/references/surface_bistatic_dahl_1999_mcdaniel_1986.md`, `docs/references/surface_forward_scatter_dahl_1996_2004.md`.
- **Step-by-step implementation:**
  1. **Opt-in `model: "dahl_1999_bistatic"` (`surface.py`, `simulator.py` `L68`):**
     - Implement Dahl (1999) JASA 105(4) Eq. 13 total bistatic surface cross-section $\sigma_{\text{tot}}(\theta_i, \theta_s, \phi) = \sigma_{\text{rough}}^{\text{SSA2}}(\theta_i, \theta_s, \phi)\,\exp\!\bigl(-\beta_I (\csc\theta_i + \csc\theta_s)\bigr) + \sigma_{\text{bubble}}(\theta_i, \theta_s)$, replacing the symmetric geometric-mean grazing heuristic (`+1.8 to +8.2 dB` error on asymmetric shallow-in / steep-out legs).
  2. **Coherent-reflection subtraction & steep-angle (`> 12 deg`) tail model (`timespread.py`):**
     - Subtract coherent specular reflection $|R_{\text{coh}}|^2$ near the specular cone so integrated scattered + coherent energy never exceeds `1.0`.
     - Add opt-in `slope_tail: "two_scale"` (compound Gaussian / exponential-wing facet slope PDF) in `timespread.py` reproducing SPACE'08's `1.89x` decay-time broadening at steep grazing `> 12 deg` (`D-218`) without degrading ASIAEX `< 12 deg` benchmarks (`D-217`).
- **Acceptance tests (`tests/python/test_surface_models.py`, `tests/python/test_asiaex_dahl_2004.py`):**
  - Helmholtz reciprocity under $(\theta_i \leftrightarrow \theta_s)$ to `< 1e-13`; asymmetric $(\theta_i = 5^\circ, \theta_s = 35^\circ)$ reproduces Dahl (1999) bubble-extinction asymmetry; energy balance $|R_{\text{coh}}|^2 + P_{\text{scat}} \le 1.001$; default ASIAEX tests unchanged.

---

### `SIM-6` (`sonar-zl0i`): Along-Track Spatial Patch Coherence for Sub-Critical Rough Sediment Penetration

- **Existing files & exact lines:**
  - `python/gpusonar/sim/penetration.py` (`rough_cost_check` `L67`, `patch_coefficients` `L241`, `quadtree_cells` `L261`, `RoughPatches` `L303`), `libs/sim/src/penetration.cpp`, `python/gpusonar/sim/engine.py`.
- **Step-by-step implementation:**
  1. Route all `sim_rough_*` C++ bindings through `sim/engine.py` (`_engine.call`) so `GPUSONAR_SIM_ENGINE=numpy|cpp` controls rough penetration uniformly without direct `_gpusonar` bypasses.
  2. Verify/update `RoughPatches` (`penetration.py` and `penetration.cpp`) so quadtree refinement (`quadtree_cells`, `L261`) centres dynamically on each ping's sub-critical Snell entry patch $(x_{\text{entry}}(t), y_{\text{entry}}(t))$ between the moving SAS platform and buried target while hashing complex ripple amplitudes strictly by integer world cell `(seed, level, ix_world, iy_world)` (`patch_coefficients`, `L241`). That guarantees overlapping SAS pings see coherent world ripples while pings separated by $> \lambda_{\text{Bragg}}$ decorrelate physically (`0.00e+00` NumPy == C++ parity).
  3. Re-verify J&R Eqs. `(15.9)`, `(15.11)`, `(15.13)` signs and prefactors against `docs/references/jackson_richardson_2007/03_wave_theories_reflection_penetration.md`, ensure `rough_cost_check` always raises `ValueError` on `max_pairs` overflow (never silently truncates), and benchmark 40-ping SAS focusing (`PSLR`, `-3 dB` along-track resolution) on a buried cylinder.
- **Acceptance tests (`tests/python/test_sediment_penetration.py`):**
  - World-translation statistical invariance; NumPy == C++ to `< 1e-12`; `pytest.raises(ValueError)` when `max_pairs` is exceeded; 40-ping buried-target SAS image focuses within `1.25x` of theoretical `D/2` along-track resolution.

---

### `SIM-7` (`D-342`, `D-343` Follow-ups): Rain Noise, Del Grosso & Chen–Millero Sound Speed, Missing Sediment Rows & Lateral Head Wave

- **Existing files & exact lines:**
  - `python/gpusonar/ambient.py` (`components_db` `L42`, `ambient_spectrum_db` `L58`).
  - `python/gpusonar/envbuild.py` (`sound_speed` `L84`, `seabed_parameters` `L178`), `configs/sediments.yaml`.
  - `python/gpusonar/sim/propagation.py` (`ImageSourceProvider` `L148`), `libs/sim/src/paths.cpp`.
- **Step-by-step implementation:**
  1. **Rain noise (`ambient.py` `L42`):** Add optional `rain_rate_mm_hr: float = 0.0` (`0.0` omitted by default -> `0 ULP` change to `ambient_spectrum_db`) implementing Ma, Nystuen & Lien (2005) JASA 117(6) `1–50 kHz` rain spectrum with its `14.5 kHz` microbubble-ringing peak and wind-damping factor (`confirmed` primary paper equations).
  2. **Sound-speed formulas (`envbuild.py` `L84`):** Add `formula="del_grosso"` (Del Grosso 1974 JASA 56(4), 19-term `NRL II` polynomial) and `formula="chen_millero"` (Chen & Millero 1977 JASA 62(5), UNESCO EOS-80 polynomial, converting depth `m` -> pressure `bar` via Saunders 1981 already in `environment_feeds.py`).
  3. **Boundary & sediment rows (`configs/sediments.yaml`, `bottom.py`):** Add `vacuum` ($R = -1$ exact), `rigid` ($R = +1$ exact), and literature-cited `chalk`, `limestone`, and `moraine` reflection entries (Jensen et al. 2011 Table 1.3 / Hamilton 1980, tagged `confirmed` or `via secondary` with explicit `shear_speed`).
  4. **Opt-in Brekhovskikh lateral head wave (`ImageSourceProvider`, `propagation.py` & `paths.cpp`):** When `include_head_wave: bool = False` is opted in over a fast fluid bottom ($c_b > c_w$, $\sin\theta_c = c_w / c_b$) and horizontal range $r > r_{\text{crit}} = (2H - z_s - z_r)\tan\theta_c$, emit the lateral head-wave ray (`delay = r / c_b + (2H - z_s - z_r) * cos(theta_c) / c_w`, $1/\omega$ integrated causal pulse amplitude $\frac{i\,c_w}{\omega_0\,\rho_r\,(1 - n^2)\,\sqrt{r}\,L_{\text{lat}}^{3/2}}$; `confirmed` Brekhovskikh & Lysanov 2003 Ch. 4) in both NumPy and C++.
- **Acceptance tests:**
  - `tests/python/test_envbuild.py`: Del Grosso and Chen–Millero agree with `TEOS-10` within `< 0.06 m/s` at `T = 10 C, S = 35 PSU, z = 0..1000 m`; `vacuum`/`rigid` give `R = -1.0` / `+1.0` exact; rain at `10 mm/hr` peaks near `14–15 kHz`.
  - `tests/python/test_sparc_oracle.py`: `include_head_wave=True` reproduces `SPARC`'s `-40.7 dB` precursor arrival at `200 m` within `< 0.2 ms` arrival time and `< 2.5 dB` amplitude.

---

## 4. Track 4: `LiveChain` Detection, Tracking & SAS Autofocus (`LIVE-1` – `LIVE-4`)

### `LIVE-1` (`sonar-6gz2`, `D-359`): Fuse Refracted `ImagingProfile` Fermat Table into Multi-Hypothesis `sweep_bank` (`Host`, `CUDA`, `Metal`)

- **Existing files & exact symbols:**
  - `libs/live/include/sonar/live/doppler_batched.hpp` (`L78+`), `libs/live/src/doppler_batched.cpp` (`BankBpRowKernel` on `HostExec`), `libs/live/src/doppler_cuda.cu` (`BankBpRowKernel` on `CudaExec`), `libs/live/src/live_metal.metal` (`bank_bp_row_kernel`), `libs/live/src/live_metal.mm` (`sweep_bank_metal`), `libs/live/src/chain.cpp`, `python/gpusonar/live.py`.
- **Step-by-step implementation:**
  1. **Extend row descriptor with optional `BpProfileTable` pointers:**
     - Pass `const recon::BpProfileTable*` per stacked row (already built in `< 31 ms` cold / `0 ms` cached by `ImagingProfile::table_for_grid` in `D-370`, and uploaded/cached on CUDA via `PlainCudaGraphCache` and on Metal via `cached_metal_profile` in `D-359`!) into `sweep_bank_host`, `sweep_bank_cuda`, and `sweep_bank_metal`.
     - In `BankBpRowKernel` (`doppler_batched.hpp` / `doppler_cuda.cu`) and `bank_bp_row_kernel` (`live_metal.metal`): evaluate Fermat travel-time excess `(dt_tx + dt_rx)` and `dsin` cone steering **once per `(pixel, channel)` outside the `kTile = 8` Doppler hypothesis inner loop**, adding `dt_tx + dt_rx` to the base two-way delay $\tau_0$ before multiplying by each hypothesis's time-dilation factor $(1 + 2\dot{r}_h / c)$ in registers!
  2. **Enable `imaging_profile: {mode: scene | on}` with `sweep_bank` in both engines (`chain.cpp` & `live.py`):**
     - Remove the `doppler.mode == SweepBank` bypass in `chain.cpp` and `live.py`, populate `imaging_fallback_pixels`, and ensure `ImagingProfile::sample_range` (`D-362`) maps refracted `r_map` -> acoustic delay range when `D-369`'s winning-hypothesis `elevation` and `SBL` stages extract their complex pulse-compressed gates!
     - **Guardrails:** Keep `count_lookup = false` on intra-ping winning-hypothesis filter lookups (`test_doppler_bank_batch.py`), keep `Bank*Kernel` instantiated **only** in `doppler_cuda.cu` (`test_doppler_device.py`), and keep `SONAR_DS_ADDRESS_CONST` strictly at `offset: 0` on Metal (`test_metal_backend.py`, remembering `MetalLiveBpGroup` uses `device const` at dynamic offset `row * sizeof(MetalLiveBpGroup)` per `D-356`!).
- **Acceptance tests:**
  - `tests/python/test_doppler_bank_batch.py`, `tests/python/test_live_cpp.py`, `tests/cpp/test_doppler.cpp`: 3-row thermocline `-7 m/s` fast mover at `5 km` with `sweep_bank` + `imaging_profile: {mode: scene}` cuts range bias from `~3.9 m -> < 0.15 m`, recovers 3-D depth within `< 1.5 m`, and agrees `< 1e-5` across Python/C++ and `Host`/`CUDA`/`Metal` struct checks.

---

### `LIVE-2` (`sonar-tlc`, `sonar-i28`, `sonar-7q0`, `sonar-36z`): Dense 12 km Multipath Association & Opt-in SNR-Weighted Track Line Fit

- **Existing files & exact symbols:**
  - `python/gpusonar/classify.py`: `_fit` (`L180`), `fit_velocity` (`L246`), `classify_tracks` (`L383`), `group_echoes` (`L575`).
  - `libs/live/src/classify.cpp`, `libs/live/src/tracker.cpp`, `libs/live/src/options.cpp`, `libs/live/include/sonar/live/chain.hpp`, `docs/CONFIGURATION.md`.
- **Step-by-step implementation (Python and C++ `libs/live` strictly equal!):**
  1. **Opt-in `classify.snr_weighted_fit: bool = False` (`sonar-7q0`):**
     - Weight each track history observation $k$ by $w_k = \operatorname{clip}(10^{(\text{snr\_db}_k - \text{snr}_{\min})/10},\; 1.0,\; 100.0)$ in weighted least-squares `(x(t), y(t))` regression (`_fit` `L180` and C++ equivalent), using reliability weights $V_1 = \sum w_k, V_2 = \sum w_k^2$, effective degrees of freedom $\nu_{\text{eff}} = (V_1^2 / V_2) - 2$ in `t_two_sided` (`L68`) so a single `+20 dB` glint never collapses outlier rejection!
  2. **Opt-in `classify.echo_group_sigma_gate: bool = False` (`sonar-36z`):**
     - In `group_echoes` (`L575`), scale the velocity-difference threshold between candidate primary and multipath bounce tracks by $\max\!\bigl(v_{\text{gate,min}},\; k_\sigma \sqrt{\sigma_{v,a}^2 + \sigma_{v,b}^2}\bigr)$ so one noisy point does not split an echo group into a false second mover.
  3. **Opt-in `tracker.prefer_leading_arrival_m: float = 0.0` (`sonar-i28`, `sonar-tlc`):**
     - When `> 0` (e.g. `75.0 m`), if a tentative or newly confirmed track is anchored on a later multipath arrival while an unassociated detection sits `8 m .. prefer_leading_arrival_m` **earlier in range** along the same beam (`|d_bearing| <= 1.5 * beam_step`) within `6 dB` of the gated detection, promote/re-anchor onto the leading arrival.
     - Benchmark across seeds `51..65` of `flank_12km`, `flank_12km_two_ships` (`k1`, `k7`), and `flank_12km_deep`; present worst-first table to the owner before changing any shipped default.
- **Acceptance tests (`tests/python/test_classify.py`, `tests/python/test_live_cpp.py`, `tests/cpp/test_live.cpp`):**
  - Exact Python == C++ report parity (`< 1e-6`), `test_state_documents.py` (`docs/CONFIGURATION.md` lists all 3 new keys), and `flank_12km_two_ships` ship B leading-arrival lock test.

---

### `LIVE-3` (`sonar-a2s`, `sonar-mib`, `sonar-s0l`, `sonar-w3fq`): FLS World-Frame Retarded `echo_position` & Adaptive Pre-Track Merge

- **Existing files & exact symbols:**
  - `tools/gallery.py` (FLS world-frame runner vs. flank runner `echo_position`), `python/gpusonar/detect.py`, `libs/live/src/detector.cpp`, `configs/deploy/fls_{120,170,330}k.yaml`.
- **Step-by-step implementation:**
  1. Apply retarded round-trip midpoint pose placement (`echo_position` at $t_{\text{tx}} + R / c$, `D-172`) to the FLS world-frame runner in `tools/gallery.py` (`sonar-a2s`), eliminating the `<= 0.6 m` transmit-time pose lag on moving AUVs.
  2. Add opt-in clutter-density-aware cross-beam detection merge (`cfar.cross_beam_merge_m: float = 0.0` in both `detect.py` and `libs/live/src/detector.cpp`: merges adjacent-beam highlights within `cross_beam_merge_m` **only** when the local `5 x 5` range-bearing neighborhood detection occupancy is `< 0.15`, preserving `boat_at_anchor` without merging distributed seabed clutter on `fls_120k_cluttered_seabed`, `sonar-mib`).
  3. Measure across all FLS scenes (`--quick` and full CUDA gallery, checking `fls_120k_transit` quick `boat_under_way` class `sonar-s0l`); stop and present worst-first before -> after numbers to the owner before altering default gallery outputs.
- **Acceptance tests (`tests/python/test_gallery_echo_position.py`, `tests/python/test_fls_deploy.py`, `tests/python/test_live_cpp.py`):**
  - Moving-FLS stationary buoy world coordinates invariant to AUV surge speed to `< 0.05 m`; Python == C++ `cross_beam_merge_m` equality.

---

### `LIVE-4` (`sonar-7k2`, `sonar-0bc`, `sonar-oii`, `sonar-dix`): SAS Along-Track Surge Autofocus, `< 0.05 %` Window-Delay Fix & DVL Reference Decoupling

- **Existing files & exact lines:**
  - `python/gpusonar/motion.py`: `MotionOptions` (`L40`), `phase_centre_shift` (`L129`), `correlate_window` (`L144`), `measure_delays` (`L260`), `_refer_dvl` (`L369`), `estimate_motion` (`L379`).
  - `libs/motion/include/sonar/motion/{delay_estimation.hpp,delay_kernel.hpp,dpc_solver.hpp}` and `libs/motion/src/*.cpp`.
- **Step-by-step implementation:**
  1. **Eliminate the `0.2–0.9 %` window delay underestimation (`sonar-oii`, `correlate_window` / `delay_kernel.hpp`):**
     - Check three sources of bias in `measure_delays`: (a) 3-point parabolic peak fit on $|C(\tau)|$ vs. log-parabolic / 8-tap sinc fractional lag peak refinement (3-point parabola on a `sinc` envelope has systematic inward curvature bias up to `0.05` samples!), (b) window-centre slant range $R_c$ vs. energy-weighted harmonic range $\langle 1/R \rangle$ in the slant-to-horizontal projection $\Delta\tau = -\frac{2 \Delta y_{\perp}}{c} \cos\psi_{\text{grazing}}$, and (c) Tukey window tapering across range gradients. Bring synthetic known-sway delay error from `0.2–0.9 %` down to **`< 0.05 %`** (opt-in `lag_interp: "sinc"` first if any pinned motion benchmark moves; report before -> after).
  2. **Decouple `MotionOptions.bathymetry` from DVL seafloor reference (`sonar-dix`, `_refer_dvl` `L369`):**
     - `_refer_dvl` should evaluate seabed depth under the **DVL beam nadir** `(x_own, y_own)` when `dvl_altitude` is converted to `z_own`, whereas acoustic DPCA grazing angles evaluate `bathymetry` at the **side-looking swath range window centre** `(x_win, y_win)` — never shifting DVL altitude by off-nadir swath slope!
  3. **Opt-in RPC along-track surge estimation (`sonar-7k2`, `MotionOptions.estimate_surge: bool = False`, `dpc_solver.hpp`):**
     - Generalize discrete integer `phase_centre_shift` (`L129`) to continuous fractional along-track displacement $\hat{\Delta x}_p$ by fitting the 2-D cross-channel-by-ping correlation surface $C(\Delta m, \Delta\tau)$ across overlapping displaced phase centres $(\Delta m \in \{s-1, s, s+1\})$ per ping pair (`confirmed` Bellettini & Pinto 2002 IEEE JOE 27(4) / ASASIN `[9]`).
     - Feed $(\hat{\Delta x}_p, \sigma_{\Delta x})$ into a new Ceres residual block in `dpc_solver.hpp` alongside DVL `vx` and `lambda2` smoothness regularization (evaluating `lambda2` across all shipped SAS scenes, `sonar-0bc`).
- **Acceptance tests (`tests/python/test_motion.py`, C++ `Motion.*` GoogleTest):**
  - Known constant sway `10.0 mm` measured within `< 0.005 mm` (`< 0.05 %`); sloping cross-track seabed leaves DVL vertical reference exact; `estimate_surge=True` recovers `±20 mm/s` unmeasured along-track surge drift and improves `sas_minsas_survey` point-target `-3 dB` along-track width & PSLR by `> 6 dB`.

---

## 5. Track 5: Compute, Tooling, CUDA Atlas Re-renders & Hygiene (`COMP-1` – `COMP-4`)

### `COMP-1` (`sonar-l6j`): GPU-Accelerated Live Scenario Emulation (`serve --backend cuda`, `sonar_live --emulate`)

- **Existing files:** `tools/sonar_live_hsb.py` (`serve_records`, `L109`), `tools/sonar_live.py`, `apps/sonar_live.cpp`.
- **Implementation:**
  1. Add `--backend {host,cuda,metal,auto}` to `tools/sonar_live_hsb.py serve`, `tools/sonar_live.py` (`--scenario` / `--emulate`), and `apps/sonar_live.cpp` (`--emulate`), defaulting to `"host"` when unset so existing bit-pinned CPU tests stay unchanged, while allowing `--backend cuda` (or `auto`) to run `D-367`'s `0 ULP` deterministic GPU synthesis (`12–16x` faster 12 km ping startup).
  2. Test in `tests/python/test_emulate.py` and `tests/python/test_tools_help.py` (`--backend cuda` skips cleanly when `not core.has_cuda()`, and matches `--backend host` detections/tracks on CUDA).

### `COMP-2` (`sonar-4n6i`): Backend-Neutral Offline / Non-Cloud-GPU Verification Harness

- **New files to create:** `tests/python/test_gpu_parity_any.py`, `tools/verify_local.py` (register in `tests/python/test_tools_help.py`).
- **Implementation:**
  1. `test_gpu_parity_any.py`: fixture `gpu_backend` selects `Backend::Cuda` if `core.has_cuda()`, else `Backend::Metal` if `core.has_metal()`, else `pytest.skip("no local GPU backend")`. Runs Host-vs-GPU numerical parity (`< 1e-5`) across all 6 GPU subsystems: (1) `D-367` tiled `synthesize_into` across all 5 waveforms (`Cw`, `Lfm`, `Gaussian`, `Arbitrary`, `Hfm`), (2) `ReverbBatched`, (3) `PulseCompressor` & decimation, (4) `BackprojectSession` with `BpProfileTable`, (5) `multiscale_cells` CFAR + `hull_span_m` top-$K$, and (6) `LiveChain` (`plain`, `imaging_profile: {mode: scene}`, `sweep_bank` + `D-369` 3-D `elevation`/`SBL`, and `doppler.tone`).
  2. `tools/verify_local.py [--quick] [--json out.json]`: detects CPU threads, built-in `find_bellhop()`, and active GPU backends; runs `ctest -E pytest`, `test_gpu_parity_any.py`, `test_live_cpp.py`, and doc gates; writes a reproducible hardware/parity summary JSON.

### `COMP-3` (`sonar-qeoa`, `sonar-n3qc`, `sonar-a9zp`): `find_bellhop` Study Wiring, `bellhopcxx -1` Chain Run & 24 CUDA Atlas Pages

- **Existing files & exact lines:**
  - `tools/refraction_depth_study.py` (`L572`, `L603`), `tools/fls_refraction_measure.py` (`L312`), `tools/environment_overview.py` (`L53`), `tools/doppler_gpu_runs.sh` (`L114`).
  - `tools/bellhop_programs.py`, `docs/tasks/BELLHOP_PROGRAMS.md`, `tools/scenario_view.py`, `docs/figures/scenes/fls_*`.
- **Implementation:**
  1. Replace raw `os.environ.get("GPUSONAR_BELLHOP")` checks with `from gpusonar.sim.bellhop import find_bellhop` (and shell `python3 -c "from gpusonar.sim.bellhop import find_bellhop; ..."` in `doppler_gpu_runs.sh`) so CMake's built-in `python/gpusonar/_bin/bellhop.exe` (`D-333`) is found automatically (`sonar-qeoa`; guard in `tests/python/test_bellhop_builtin.py`).
  2. Run `GPUSONAR_BHC_ORACLES=1 GPUSONAR_JOB=bhprograms` on Hugging Face GPU job to record measured single-threaded `bellhopcxx -1 -mem=1GB` and `bellhopcuda` chain comparisons in `docs/tasks/BELLHOP_PROGRAMS.md` (`sonar-n3qc`).
  3. On a CUDA GPU job, re-render the 24 Mills-cross/narrow-beam scene pages via `python3 tools/scenario_view.py --backend cuda` and commit the refreshed `docs/figures/scenes/*.{png,html}` and `index.json` (`sonar-a9zp`).

### `COMP-4` (`sonar-67uq`, `sonar-hcna`, `sonar-ocxz`): `SYSTEM_SUMMARY.md` Generator Sync, Duplicate Helper Cleanup & Tracker Reconciliation

- **Existing files & exact lines:**
  - `tools/system_summary.py` (`block_attention` `L700`, Finding 10), `docs/SYSTEM_SUMMARY.md`, `docs/system_summary.json`.
  - `tests/python/test_metal_backend.py` (duplicate `def _struct_fields`), `tools/flank_trade_study.py` (`sonar-ocxz`), `docs/RESULTS.md`, `docs/tasks/SST_GAPS_JACKSON.md` (`sonar-hcna`).
- **Implementation:**
  1. Update static prose strings in `tools/system_summary.py`: (a) `D-366` resolved both `SPARC` `refracted` faults (both `test_sparc_oracle.py` `xfail`s removed, `95.9 %` multi-turn Bellhop phase agreement), (b) `D-355`/`D-361` completed `35/35` `own_rays` parity and switched all 35 2-D `eigenray` scenes to `paths: own`, and (c) Finding 10 is **done** (`D-353`, `D-359`, `D-362`, `D-370`: `imaging_profile: {mode: scene}` enabled across all 23 backprojection deploy files on `Host`/`CUDA`/`cuda_graph`/`Metal`; `sweep_bank` fusion tracked in `LIVE-1`). Regenerate via `python3 tools/system_summary.py --write` and verify `tests/python/test_system_summary.py`.
  2. Merge the duplicate `_struct_fields` helper in `tests/python/test_metal_backend.py` (retaining the union of both assertions!), remove duplicate definitions in `tools/flank_trade_study.py` (`sonar-ocxz`), refresh stale buried-object/link-budget attribution prose in `docs/RESULTS.md` and `docs/tasks/SST_GAPS_JACKSON.md` (`sonar-hcna`), and reconcile legacy closed issues in `bd` (`sonar-67uq`, keeping `docs/FUTURE_WORK.md` Sec. 4 matched with `.beads/issues.jsonl`).

---

## 6. Track 6: Non-Wet-End Compute Host Bring-Up (`PLAT-1` – `PLAT-3`)

Run these packages when logged directly onto the target compute machine (zero physical sonar wet-end or vehicle hardware required).

### `PLAT-1` (`sonar-8t4c`, `D-296`, `D-356`, `D-367`–`D-370`): Native Apple Silicon macOS (`M1–M4`) Metal 3 Bring-Up
1. Install Xcode Command Line Tools (`xcrun -sdk macosx metal --version`) + `brew install cmake ninja libomp gfortran`.
2. Build with `-fno-fast-math` (mandatory for 48-bit `ds_float` Dekker/Knuth two-sum accuracy):
   ```bash
   cmake -S . -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSONAR_ENABLE_METAL=ON -DSONAR_ENABLE_CUDA=OFF \
     -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON
   cmake --build build-metal -j4
   ```
   *(If `xcrun metal` flags any helper passing a thread-local struct to a `constant` reference in `libs/core/include/sonar/core/ds_float.hpp`, use `SONAR_DS_ADDRESS_THREAD_CONST` (`thread const`) on helper parameters while keeping `SONAR_DS_ADDRESS_CONST` (`constant`) strictly on `[[buffer(idx)]]` kernel arguments at `offset: 0`, as documented in `docs/METAL.md`.)*
3. Run `ctest --test-dir build-metal -E pytest --output-on-failure` and `PYTHONPATH=python OMP_NUM_THREADS=4 python3 -m pytest tests/python/test_metal_backend.py tests/python/test_live_cpp.py tests/python/test_recon_profile.py tests/python/test_doppler_elevation_sbl.py tests/python/test_cold_start_perf.py -q`.
4. Benchmark `examples/fast_mesh_and_gpu_synth.py`, `examples/live_cold_start_benchmark.py`, `tools/benchmark.py --backend metal`, and `tools/hfm_reseed_study.py` (`hfm_reseed_interval: 8` on Metal, `D-338`); record M1–M4 Unified-Memory timings in `docs/METAL.md`, `docs/RESULTS.md`, and `docs/STATUS.md` (upgrading native Metal status from `unconfirmed` to `confirmed`).

### `PLAT-2` (`sonar-02c`, `sonar-1yq4`, `sonar-3wd`, `sonar-e2u`, `sonar-3s7`): Bare-Metal Linux Sensor Bridge / RoCE Host & Jetson Orin/Thor / DGX Spark Profiling
1. **Bare-metal Sensor Bridge & RoCE emulator loopback (`docs/DEPLOYMENT.md`):**
   - Run `python3 tools/hsb_host_check.py --build flank_face_3x32` (`net.core.rmem_max >= 31326208`, `performance` governor, isolated core).
   - Run `GPUSONAR_HSB_STUDY=1 GPUSONAR_HSB_TIMING=1 PYTHONPATH=python python3 -m pytest tests/python/test_hsb.py -q` across `4 / 8 / 12` emulated boards at `102.4 kHz` (verifying `0` start-up drops, `< 5.0 ms` tail delay without container cgroup throttling `sonar-1yq4`, clean idle stop `sonar-3wd`, pace table `sonar-e2u`, and stock `RoceReceiverOp` over ConnectX loopback `sonar-02c`).
2. **Jetson AGX Orin / Thor & DGX Spark (`aarch64` CUDA, `docs/JETSON.md`):**
   - Build C++20/CUDA core, Ceres (`-DSUITESPARSE=OFF`), Holoscan C++ operators, and Fortran oracles (`tools/build_oracles.sh`); run `ctest` + `pytest` and verify numerical parity against x86_64 L4.
   - Profile `tools/gpu_benchmark_all.py` and `tools/live_chain_timing.py` across `15W / 30W / 50W / MAXN` power modes and capture Nsight Compute (`ncu`) DRAM/L2 roof-line counters for `BackprojectKernel`, `BankBpRowKernel`, `DetectorHullKernel`, and `synth_accumulate_tiles_kernel`.

### `PLAT-3` (`sonar-mmsw`, `D-334`, `D-340`, `docs/NIX.md`): Nix Daemon `flake.lock`, Default Package Build & `nix flake check`
1. On any `x86_64-linux`, `aarch64-linux`, or `aarch64-darwin` host with `nix-daemon` (`Nix >= 2.18`, `experimental-features = nix-command flakes`):
   ```bash
   nix flake lock
   nix build .#gpusonar-core -L
   nix build .#acoustics-toolbox -L
   nix build .#default -L
   nix flake check -L
   ```
2. Commit `flake.lock` and record build timings/derivations in `docs/NIX.md`, `docs/STATUS.md` item `0-0a`, and `docs/DECISIONS.md` (closing `sonar-mmsw`).
