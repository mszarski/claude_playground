# Agent Execution Playbook: Remaining Open Software, Physics, Compute & Platform Tasks

This playbook gives step-by-step, self-contained instructions for autonomous coding agents to complete all remaining open **software, acoustic/physics, live-chain, compute/tooling, and compute-platform bring-up** work on branch `claude/gpu-sonar-suite-u289p5` (after `D-371`).

**Explicit Scope Exclusion (Owner Instruction):** Wet-end Flank capture boards, Neptune T170 projector/amplifier/preamp overload hardware bench tests, vehicle navigation/board wire ICDs (`docs/tasks/VEHICLE_ADAPTERS.md`), and owner sea-trial data (`docs/tasks/REAL_DATA.md`) are **out of scope** here. Do **not** write speculative wet-end or vehicle-adapter code.

---

## 0. Mandatory Ground Rules, Worktree Workflow & Verification Gates

Every agent executing a package below **must** follow these binding rules (`CLAUDE.md`, `AGENTS.md`, `docs/HANDOFF.md` sections 2, 3, 4, and 11):

### 0.1 Non-Negotiable Repository Rules
1. **Check decision history before touching any file or config key:**
   ```bash
   rg -n "<filename_or_config_key>" docs/DECISIONS.md
   ```
   `docs/DECISIONS.md` is **append-only**: never rewrite an earlier `D-xxx` entry; only the orchestrating session appends a new `D-xxx` entry at merge time.
2. **Tests first (or alongside) in both engines:** Every behaviour change requires a test that **fails before** and **passes after**. Never weaken an existing test tolerance without stating so plainly in your report and decision entry.
3. **Dual live-chain engine equality:** Any behaviour or option change in `python/gpusonar/live.py`, `detect.py`, `tracker.py`, `classify.py`, `doppler.py`, `elevation.py`, or `coverage.py` **must** be implemented identically in C++ (`libs/live/`) in the same package and verified with `tests/python/test_live_cpp.py`.
4. **Tri-backend parity (`Host`, `CUDA`, `Metal`):** Any kernel or option added to `Backend::Cuda` (`*.cu`) **must** either be implemented in `Backend::Metal` (`*.metal` + `*.mm`, keeping 48-bit `ds_float` delay/phase accuracy and `SONAR_DS_ADDRESS_*` address-space qualifiers) or explicitly fall back / refuse cleanly as documented in `docs/METAL.md`, passing `tests/python/test_metal_backend.py` (which runs `-std=c++14 -fsyntax-only -Wall` against the `<metal_stdlib>` stub on Linux) and `tests/python/test_doppler_device.py` (which enforces single-TU CUDA kernel instantiation via `nm`).
5. **Opt-in vs. default rules:** New behaviour is **opt-in by default** unless it preserves or strictly improves results with zero regressions. **Stop and ask the owner** (bringing worst-first before -> after numbers on representative scenarios) before moving any shipped default output, changing the `PingRecord` HDF5 schema (`1.1.0`, `docs/RECORD_FORMAT.md`), or adding any large/copyleft dependency.
6. **Clean-room & licensing firewall:**
   - **Never** fetch or read the distribution-limited report `APL-UW TR 9407` from anywhere.
   - **Never** read GPL-3 source code (`Bellhop`, `Bellhop3D`, `KRAKEN`, `SCOOTER`, `SPARC`, `bellhopcxx`, `bellhopcuda`) when writing core (`libs/` or `python/gpusonar/`) algorithms; invoke GPL programs strictly as separate external processes (`find_bellhop()`, `sparc_oracle.py`).
7. **Provenance & writing style:** Lead every report and `DECISIONS.md` entry with **what failed, regressed, or traded off first**. Tag every equation, constant, and measurement with `confirmed` (read directly in primary source), `via secondary`, `ours`, or `unconfirmed`. Never use legacy vendor array names — use `flank` and `FLK-1..4` everywhere.
8. **YAML & path hygiene:** Write scientific notation in YAML with an explicit sign and decimal (`38.0e+3`, `1.0e-4`, never `38.0e3` — enforced by `tests/python/test_yaml_numbers.py`). Never commit machine-local paths (`/tmp/claude-*`, `/home/...`) in docs (`tests/python/test_state_documents.py`). Never stage `.beads/`.

### 0.2 Worktree Build & Local CPU Test Recipe
The development VM is small (no local GPU, limited cores and disk). Always work in an isolated worktree and put the build directory in `/tmp`:

```bash
# 1. Create isolated worktree off claude/gpu-sonar-suite-u289p5
git worktree add -b pkg/<short-name> .claude/worktrees/<short-name> claude/gpu-sonar-suite-u289p5

# 2. Configure & build C++20 core + pybind11 extension (-j1 or -j2 max)
cmake -S .claude/worktrees/<short-name> -B /tmp/build-<short-name> -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON \
  -DSONAR_ENABLE_CUDA=OFF -DSONAR_BUILD_HOLOSCAN=OFF \
  -DSONAR_CERES_DIR=/opt/ceres-nosuitesparse -DSONAR_ALLOW_SUITESPARSE=OFF
cmake --build /tmp/build-<short-name> -j2

# 3. Run targeted C++ GoogleTest suites
ctest --test-dir /tmp/build-<short-name> -E pytest --output-on-failure

# 4. Run targeted Python tests (create temporary build symlink ONLY while running CLI binary tests, then remove it)
ln -s /tmp/build-<short-name> .claude/worktrees/<short-name>/build
PYTHONPATH=.claude/worktrees/<short-name>/python OMP_NUM_THREADS=1 \
  python3 -m pytest .claude/worktrees/<short-name>/tests/python/<test_file>.py -q -p no:cacheprovider
rm .claude/worktrees/<short-name>/build
```

### 0.3 Pre-Merge Documentation & 3-Shard CUDA Gate
Before merging any branch onto `claude/gpu-sonar-suite-u289p5`:
1. Run the documentation & hygiene gates:
   ```bash
   PYTHONPATH=<worktree>/python python3 -m pytest \
     tests/python/test_state_documents.py \
     tests/python/test_overview_docs.py \
     tests/python/test_yaml_numbers.py \
     tests/python/test_metal_backend.py -q -p no:cacheprovider
   ```
   - If `CLAUDE.md` is edited, mirror lines `4..end` into `AGENTS.md` (before the Codex block).
   - If a new `### D-xxx` decision is appended to `docs/DECISIONS.md`, update the single-line `- **Since 2026-12-04 (D-323 to D-xxx)...` summary **identically** across all 5 `SINCE_DOCS` (`README.md`, `docs/ARCHITECTURE.md`, `docs/FUTURE_WORK.md`, `docs/HANDOFF.md`, `docs/handoff/README.md`).
2. Run all 3 CUDA shards on Hugging Face Jobs (`docs/HANDOFF.md` section 4, `tools/gpu_job.sh`) on **one single commit**:
   - Shard 1 (`GPUSONAR_SHARD=1/3`) on `l4x1` (required for strict `5.0 ms` Sensor Bridge loopback bound in `test_hsb.py`).
   - Shard 2 (`GPUSONAR_SHARD=2/3`) and Shard 3 (`GPUSONAR_SHARD=3/3`) on `l4x1` or `a10g-large`, with `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 GPUSONAR_HOLOSCAN_CPP=1 GPUSONAR_HSB=1 GPUSONAR_REQUIRE_ORACLES=1`.
   - Delete temporary staging tarballs from the HF CI dataset immediately after the jobs complete, and remove `.claude/worktrees/<short-name>` and `/tmp/build-<short-name>` after fast-forward merge.

### 0.4 Conflict-Free Parallelization Matrix
An orchestrator can dispatch packages in parallel waves without merge conflicts by grouping non-overlapping file trees:

| Wave | Concurrent Worktrees (Zero File Overlap) | Touched Subtrees |
| --- | --- | --- |
| **Wave A** | `SIM-1` (3-D relief reverb), `SIM-2` (Mills coded TX), `LIVE-1` (`sweep_bank` profile), `LIVE-4` (SAS surge motion), `COMP-1` (GPU live `serve`) | `bellhop3d/reverb_relief` \| `transmit_beams/mills_cross/synth_*` \| `doppler_*/live_metal` \| `motion.py/libs/motion` \| `sonar_live_hsb/apps` |
| **Wave B** | `SIM-3` (FLS/mesh refraction), `SIM-4` (3-D sediment volume), `SIM-5` (Dahl 1999 surface), `SIM-6` (rough penetration), `LIVE-2` (12 km multipath/SNR fit) | `recon/fls,perpath` \| `sim/bottom` \| `sim/surface,timespread` \| `sim/penetration` \| `classify/tracker` |
| **Wave C** | `SIM-7` (rain/sound-speed/head-wave), `LIVE-3` (FLS gallery/merge), `COMP-2` (offline GPU harness), `COMP-3` (CUDA atlas + `find_bellhop`), `COMP-4` (`system_summary` + tracker) | `ambient/envbuild` \| `tools/gallery,deploy/fls_*` \| `tools/first_run,test_gpu_parity_any` \| `figures/scenes,study tools` \| `tools/system_summary,docs` |
| **Platform** | `PLAT-1` (Apple Silicon macOS), `PLAT-2` (Bare-metal HSB/RoCE & Jetson/Spark), `PLAT-3` (Nix daemon host) | Run when logged into the respective target machine (`macOS`, bare-metal Linux/`aarch64`, or Nix host) |

---

## 1. Simulation Realism & Modality Gaps (`SIM-1` – `SIM-7`)

### `SIM-1` (`sonar-3rnh`, `sonar-7iy`): 3-D Relief Reverberation (`eigenray3d`) & Multi-Bounce / Bistatic `reverb_relief.py`

- **Problem & Current Code:**
  1. In `python/gpusonar/sim/bellhop3d.py` (`Bellhop3DProvider`, L428) and `python/gpusonar/sim/reverb_relief.py` (`directional_power`, L189), `eigenray3d` scenarios (`flank_seamount_3d*`, `flank_canyon_3d*`) synthesise target echoes in noise only because requesting a dense 3-D `(r, z, azimuth)` `.arr` grid exceeds `max_file_mb = 300 MB`, and `Bellhop3DProvider`'s hat-beam arrival-to-coherent-TL scaling reaches `10.4 dB` inside steep canyon channelling (`docs/tasks/PROPAGATION_3D.md` pkg 3).
  2. In `python/gpusonar/sim/reverb_relief.py` (`_leg`, L153), `bottom_bounces == 0` drops all eigenrays that touch the seabed before reaching the scattering facet (**`5–6 dB` low reverberation beyond `5 H`** over reflective sand/rock beds), and `directional_power` (L189) refuses or aliases bistatic geometries with `|x_TX - x_RX|_xy > 1.0 m` under 2-D `eigenray`.
- **Implementation Steps:**
  1. **Multi-bounce & bistatic 2-D/N×2-D relief legs (`sonar-7iy`, `reverb_relief.py`):**
     - Add opt-in `max_pre_bounces: int | None = None` (defaulting to retaining `n_bottom >= 1` up to `provider.max_bounces` when `include_multi_bounce: bool = False` is opted in; measure before -> after on shipped relief scenes first before proposing default flip). For `n_bottom >= 1` arrivals, compute local grazing at the facet from the terminal arrival ray vector $\hat{\mathbf{k}}_{\text{arr}}$ against the 3-D bathymetry facet normal $\hat{\mathbf{n}}(\mathbf{x}_j)$ (`sin_grazing = max(0.0, -dot(k_arr, n_facet))`), applying `Horizon` terrain shadowing only to the final segment if `n_bottom > 0`.
     - When `np.linalg.norm(tx[:2] - rx[:2]) > 1.0`, build separate radial `EigenrayProvider` caches centred on `tx` and `rx` (`_leg(provider_tx, tx, ...)` and `_leg(provider_rx, rx, ...)`), interpolating each facet `(x_j, y_j, z_b)` in its respective sensor's `(range, bearing)` polar frame.
  2. **Batched irregular scattering-ring `Bellhop3D` reverberation (`sonar-3rnh`, `bellhop3d.py`, `reverb_relief.py`):**
     - Add a batched irregular-receiver mode to `Bellhop3DProvider` (using Bellhop3D irregular/ring receiver runs chunked by azimuth/range bands so each `.arr` output stays `< 50 MB`, with SHA-256 disk caching keyed on `(env3d, bty3d, chunk_id)` under `GPUSONAR_B3D_CACHE` / temp dir).
     - Audit the `10.4 dB` arrival-vs-TL ratio on `flank_canyon_3d`: compare incoherent vs. coherent `'C'`/`'I'` TL runs against unscaled `merge_arrivals` (`L329`) energy and document whether the `10.4 dB` comes from caustic cross-fan focussing or duplicate bounce-cluster merging.
- **Verification & Tests:**
  - Add failing-before / passing-after tests in `tests/python/test_reverb_relief.py` (1: flat-bathymetry `reverb_relief` with `include_multi_bounce=True` matches `image_source` waveguide reverberation within `1.0 dB` out to `10 H`; 2: separated `|tx - rx| = 20 m` matches analytic monostatic limit as `|tx - rx| -> 0` and stays symmetric under `tx <-> rx` swap) and `tests/python/test_3d_scenarios.py` (opt-in `eigenray3d` reverberation over flat bathy matches `own_rays` within `1.5 dB`, and `flank_seamount_3d` shows higher upslope backscatter than downslope shadow).

---

### `SIM-2` (`sonar-j530`, `sonar-dzz8`, `sonar-il2r`): Mills-Cross FLS Single-Ping Orthogonal Coded Transmit & Per-Beam Source Level

- **Problem & Current Code:**
  - `python/gpusonar/transmit_beams.py` (`validate`, L89) currently refuses `transmit.schedule.mode: "coded"`. Sequential `cycle` (`D-344`, `D-347`) requires $M$ pings to scan $M$ narrow elevation beams (`5 deg`), causing motion blur across pings. Also, `level_db` (`L248`) radiates the full configured `source_level_db` on every beam unless overridden (`ours`: a quarter-length sub-aperture physically radiates `~12 dB` less at equal per-element drive, `sonar-dzz8`), and narrow-beam Hann metrics/figures need re-measurement (`sonar-il2r`).
- **Implementation Steps:**
  1. **Orthogonal coded transmit schema (`transmit_beams.py`, `simulator.py`, `synth_kernel.hpp`, `synth_tiled.hpp`, `synth_metal.metal`):**
     - Allow `transmit.schedule: {mode: coded, codes: subband | up_down_chirp | phase_code}` on `fls_*_cross` sonars (opt-in).
     - For `subband` (disjoint frequency slices of bandwidth $B/M$ across the sonar band, zero cross-talk outside transition skirts) and `up_down_chirp` ($M=2$ simultaneous opposite-slope LFM chirps, cross-correlation floor $-10\log_{10}(BT)\text{ dB}$): in `simulator.py`, synthesise and sum the $M$ simultaneous transmit-beam passes per ping (each weighted by its steered `line_directivity` cone and per-beam waveform/carrier offset) using existing C++/CUDA/Metal `synthesize_into` accumulation (`initial_out` non-zero accumulation is already supported and `0 ULP` deterministic since `D-367`!).
     - Store the active coded schedule metadata in `record.extra_json` (`"transmit_coded"` — **do not** modify the `1.1.0` HDF5 `PingRecord` schema).
  2. **Single-ping multi-elevation decoding (`python/gpusonar/recon/mills_cross.py`):**
     - Add `coded_images(record, ranges, bearings_rad, ...)` (and dispatch from `cycle_images` when `record` carries `"transmit_coded"`): run $M$ matched-filter / subband-filter `BackprojectSession` passes on the single `PingRecord` and feed the resulting $M$ complex/power images directly into `narrow_elevation` (`L113`) to recover 3-D target `(range, bearing, z)` in **1 ping**.
  3. **Sub-aperture source-level rule & Hann narrow-beam table (`sonar-dzz8`, `sonar-il2r`):**
     - Add opt-in `transmit.subaperture_level_scaling: "active_length"` (`default: "fixed"` so zero shipped scenes move): scales $\text{SL}_{\text{beam}} = \text{SL}_{\text{full}} + 20\log_{10}(L_{\text{active}} / L_{\text{line}}) + 20\log_{10}(\bar{w})$ (accounting for Hann shading coherent loss `-6.02 dB` amplitude / `-4.26 dB` power; state the exact formula and provenance `confirmed` Harris 1978 Proc. IEEE 66(1)).
     - Update `docs/FLS_3D_DESIGN.md` with single-ping `coded` vs. multi-ping `cycle` elevation RMSE and cross-beam isolation dB.
- **Verification & Tests:**
  - In `tests/python/test_mills_cross.py`, test `mode: "coded"` (`subband` with 4 elevation beams and `up_down_chirp` with 2 beams) on a 3-target 3-D scene (surface float, midwater mine, seabed rock) on a moving AUV: assert single-ping `coded` recovers all 3 target depths within `< 0.35 m` where sequential `cycle` suffers inter-ping motion shift, and verify C++ == NumPy simulator parity (`< 1e-6`).

---

### `SIM-3` (`docs/tasks/FLS_REFRACTION.md`, `D-332`, `D-351`): Above-Thermocline FLS Refocusing & `refracted`-Tier Per-Path Mesh Aspect

- **Problem & Current Code:**
  1. In `python/gpusonar/recon/fls.py` (`fan_image`, L147) and `python/gpusonar/recon/profile.py`, `sound_speed_profile=` shifts above-thermocline FLS echoes back to the right range (`0.30 -> 0.02 m` below thermocline) but leaves above-thermocline point targets azimutally/radially broadened (`area x1.85`, `-6.9 dB` in `D-332`), and `fls3d.image_fls3d(..., method="separable")` refuses `sound_speed_profile`.
  2. In `python/gpusonar/sim/perpath.py` (`applies`, L49), per-path target aspect (`D-351` finding 7) handles `ImageSourceProvider` and `EigenrayProvider`, while `RefractedProvider` evaluates `MeshShape` facets at a single aspect and does not put mesh targets back (`finned cylinder +0.40 m`).
- **Implementation Steps:**
  1. **Diagnose & fix above-thermocline FLS defocusing (`recon/fls.py`, `recon/profile.py`, `libs/recon`):**
     - Run `tools/fls_refraction_measure.py` on the above-thermocline point target in `fls_120k_thermocline` vs. its isovelocity twin: inspect per-channel delay residuals $\tau_m(\mathbf{x}) - \tau_{\text{table}}(\|\mathbf{x} - \mathbf{r}_m\|, z)$ when `image_depth` differs from array depth or when `dsin` launch-angle bending across the receive aperture is omitted/clamped. Ensure `BpKernel` evaluates exact per-element $(r_{m,\text{horiz}}, z_m) \to (r_{\text{px}}, z_{\text{px}})$ table lookup for every RX element `m` and TX origin, restoring `-3 dB` area within `<= 1.10x` and peak within `<= 0.5 dB` of the isovelocity twin.
  2. **Extend `perpath.py` to `RefractedProvider`:**
     - Using `EigenraySet` launch (`launch_grazing` / `direction`) and target-incidence angles already populated by `python/gpusonar/sim/refraction.py` and `libs/sim/src/refraction.cpp` (`D-366`), construct per-ray incoming/outgoing unit wavevectors $(\hat{\mathbf{k}}_{\text{in}}, \hat{\mathbf{k}}_{\text{out}})$ at the target in `perpath.pair_amplitudes` (`L154`) so `MeshShape.evaluate` (C++ `MeshBvh` Kirchhoff `PO` + `SBR`) and `MeshBVH.occluded` run per refracted bounce family (`opt-in` flag `refracted_per_path_mesh: bool` first; measure shift on the 13 shipped `refracted` scenes and report before flipping default).
- **Verification & Tests:**
  - Add regression cases in `tests/python/test_recon_profile.py` (above-thermocline FLS focus area `<= 1.10x` and peak within `0.5 dB` of twin across `Host`, `CUDA`, and `Metal` struct check) and `tests/python/test_refraction_rays.py` (curved-ray dihedral/cylinder mesh aspect matches tilted straight-ray truth at the local refracted incidence angle).

---

### `SIM-4` (`sonar-cct8`, `sonar-uc2c`): 3-D Spectral/Bistatic Sediment Volume Scattering & Composite-Roughness Validity Guards

- **Problem & Current Code:**
  - `python/gpusonar/sim/bottom.py` (`L572+`, `docs/ASSUMPTIONS_AND_REFERENCES.md` Sec. 7 items `3.4` and `3.5`) models sediment volume scattering via an isotropic constant $\sigma_v$ ($\mu_v$), omitting 3-D power-law heterogeneity spectra $\Phi_\gamma(|\Delta\mathbf{k}|)$ (`4–10.6 dB` bistatic/forward shift, `confirmed` Jackson & Richardson 2007 Ch. 14; Mourad & Jackson 1993). Also, opt-in `composite` / `combined` (`D-223`) emits no warning outside J&R `(13.78)` validity bounds ($\sigma_{sL} \ge 0.1$, grazing $< 20^\circ$, or cutoff $K_c$ crossing Bragg $2 k_0 \cos\theta$).
- **Implementation Steps (**NEVER read `APL-UW TR 9407`** — use only `docs/references/jackson_richardson_2007/` and `docs/references/bottom_bistatic_williams_jackson_1998.md`):**
  1. **Validity warnings & `book_1d` slope average (`sonar-uc2c`, `bottom.py`):**
     - Add one-shot `warnings.warn(..., UserWarning)` when `composite` or `combined` is evaluated with $\sigma_{sL} \ge 0.1$, $\min(\theta_i, \theta_s) < 20^\circ$, or $K_c \ge 2 k_0 \cos\theta$.
     - Add `slope_average="book_1d"` option implementing J&R `(13.82)` 1-D Gaussian slope quadrature alongside the existing 2-D average, and pin a regression check on Wagner (1967) shadowing $\Lambda(\eta)$ $\pi^{-1/2}$ normalization.
  2. **Opt-in 3-D spectral volume scattering (`sonar-cct8`, `bottom.py`, `reverb.py`):**
     - Implement opt-in `volume_model="spectral_3d"` (`default="isotropic"` unchanged) using the Snell-refracted sediment Bragg wavevector $\Delta\mathbf{k} = k_0 (\cos\theta_s\cos\phi - \cos\theta_i,\; \cos\theta_s\sin\phi,\; -\sqrt{\nu^2 - \cos^2\theta_s} - \sqrt{\nu^2 - \cos^2\theta_i})$ inside the power-law compressibility/density spectrum $\Phi_{\gamma}(\Delta k) = w_3 (\Delta k_x^2 + \Delta k_y^2 + \Lambda_z^2 |\Delta k_z|^2 + K_{0v}^2)^{-\gamma_3/2}$ (`confirmed` J&R Ch. 14 / Williams & Jackson 1998 `[WJ]`), supporting general $\rho_{rk} \in [-1, 1]$ (not just `-1`).
     - Expose `volume_model` in `tools/fit_sediment.py` and prepare a worst-first comparison table of `small_slope` vs. `[WJ]` Sec. 5.4 bistatic join on medium sand (`20–45 deg`) in `docs/tasks/SEDIMENT_DEFAULTS_DECISION.md` for owner review (do **not** flip the default roughness model).
- **Verification & Tests:**
  - Add unit & physics tests in `tests/python/test_bottom_models.py`: verify reciprocity $\sigma(\theta_i, \theta_s, \phi) = \sigma(\theta_s, \theta_i, \phi)$ to `< 1e-13`, verify monostatic reduction matches isotropic $\sigma_v$ when $\gamma_3 = 0$, verify `4–10.6 dB` forward-vs-backscatter shift at $\gamma_3 = 3.5$, and verify `UserWarning` triggers on out-of-range `composite` inputs.

---

### `SIM-5` (`sonar-xtqu`): Dahl (1999) Asymmetric Bistatic Sea-Surface Law & SPACE'08 Steep Forward-Scatter Tails

- **Problem & Current Code:**
  - `python/gpusonar/sim/surface.py` (`bistatic_strength`, L331) maps monostatic surface backscatter to bistatic paths via `rule="geometric_mean"`, differing by **`+1.8 to +8.2 dB`** on asymmetric paths from Dahl (1999) JASA 105(4) Eq. 13 (`confirmed` in `docs/references/surface_bistatic_dahl_1999_mcdaniel_1986.md`). On steep (`> 12 deg`) forward-scatter paths (`SPACE'08`), measured intensity decay tails exceed Dahl (1996) filtered-slope geometric optics by `1.89x` (`D-218`).
- **Implementation Steps:**
  1. In `python/gpusonar/sim/surface.py` and `reverb.py`, add opt-in `surface_scattering: {model: "dahl_1999_bistatic"}` combining second-order small-slope `SSA(2)` rough-interface bistatic cross-section with directional bubble-layer attenuation $\exp(-\beta_I (\csc\theta_i + \csc\theta_s))$ and isotropic plume scatter (`confirmed` Dahl 1999 Eqs. 8–16).
  2. In `python/gpusonar/sim/timespread.py`, add near-specular coherent-energy subtraction (`|R_coh|^2` energy conservation check so total scattered + coherent power never exceeds `1.0`) and an opt-in two-scale curvature / non-Gaussian slope tail option (`slope_distribution: "compound"` or `"two_scale"`) calibrated against the `SPACE'08` `> 12 deg` decay-time ratio (`docs/references/surface_forward_scatter_dahl_1996_2004.md`).
- **Verification & Tests:**
  - Add tests in `tests/python/test_surface_models.py` and `tests/python/test_asiaex_dahl_2004.py`: verify Helmholtz reciprocity under $(\theta_i \leftrightarrow \theta_s)$, monostatic agreement with Dahl (1999) Fig. 3/4 curves, energy conservation $|R_{\text{coh}}|^2 + \iint \sigma\,d\Omega \le 1 + 10^{-3}$, and preserved ASIAEX (`D-217`) benchmarks when default options are active.

---

### `SIM-6` (`sonar-zl0i`): Along-Track Spatial Patch Coherence for Sub-Critical Rough Sediment Penetration

- **Problem & Current Code:**
  - `python/gpusonar/sim/penetration.py` (`RoughPatches`, L303) and `libs/sim/src/penetration.cpp` (`D-213`) synthesise one frozen world-grid quadtree realisation, but long-aperture SAS scenes (`sas_minsas_*`) need verification that Bragg-scale sub-critical evanescent coupling $\exp(-z\,\text{Im}\,k_{2z}(\mathbf{K}))$ advances/tiles smoothly across long tracks without boundary-box truncation, routes cleanly through `sim/engine.py` (`engine.call`), and enforces strict cost caps (`rough_cost_check`, L67).
- **Implementation Steps:**
  1. Route `sim_rough_*` and `roughness=` consistently through `python/gpusonar/sim/engine.py` (`engine.call`) so `GPUSONAR_SIM_ENGINE=numpy` vs `cpp` selection works without ad-hoc imports.
  2. In `RoughPatches` (`penetration.py` and `penetration.cpp`), ensure quadtree patch centres move with each ping's target-to-sensor Bragg footprint while hashing Fourier coefficients `(seed, level, i, j)` strictly in world coordinates (`patch_coefficients`, L241) so overlapping SAS pings share coherent world ripples and separated pings decorrelate physically over $\sim \lambda_{\text{Bragg}}$ footprint shifts (`0.00e+00` NumPy == C++ parity).
  3. Recheck J&R Eqs. `(15.9)`, `(15.11)`, `(15.13)` against `docs/references/jackson_richardson_2007/03_wave_theories_reflection_penetration.md`, ensure exceeding `max_pairs` always raises `ValueError` (never silently truncates), and measure SAS `-3 dB` resolution & PSLR on a buried sub-critical target across a 40-ping synthetic aperture.
- **Verification & Tests:**
  - Extend `tests/python/test_penetration.py` (or `test_buried_objects.py`) with C++ == NumPy parity (`< 1e-12`), shift-invariance under world-origin translation, `ValueError` on `max_pairs` overflow, and SAS buried-target focusing sharpness check.

---

### `SIM-7` (`D-342`, `D-343` Follow-ups): Rain Noise, Del Grosso & Chen–Millero Sound Speed, Missing Sediment Rows & Lateral Head-Wave Option

- **Problem & Current Code:**
  - `D-342` (`docs/STATUS.md` item `0-00g`) left open: rain ambient noise in `python/gpusonar/ambient.py`, Del Grosso (1974) and Chen–Millero (1977) sound-speed equations in `python/gpusonar/envbuild.py` (`sound_speed`, L84), `moraine` / `chalk` / `limestone` + `vacuum` / `rigid` rows in `configs/sediments.yaml`, and the `-40.7 dB` lateral head wave seen in `SPARC` at `200 m` (`D-343`, `tests/python/test_sparc_oracle.py`).
- **Implementation Steps:**
  1. **`ambient.py` (`components_db`, L42):** Add opt-in `rain_rate_mm_hr: float = 0.0` (`0.0` -> `-inf dB`, zero change to default `ambient_spectrum_db`) implementing the published `14.5 kHz` microbubble-ringing rain dipole spectrum (`confirmed` Nystuen 1986 JASA 79(4) / Ma, Nystuen & Lien 2005 JASA 117(6); cite exact equations read).
  2. **`envbuild.py` (`sound_speed`, L84):** Add `formula="del_grosso"` (Del Grosso 1974 JASA 56(4), `0–950 bar`, pure/open-ocean water) and `formula="chen_millero"` (Chen & Millero 1977 JASA 62(5), UNESCO EOS-80 standard) alongside `"mackenzie"`, `"medwin"`, and `environment_feeds.teos10_sound_speed`.
  3. **`configs/sediments.yaml` & `bottom.py`:** Add `vacuum` ($R = -1$ exact), `rigid` ($R = +1$ exact), and literature-backed `chalk`, `limestone`, and `moraine` reflection entries (marking each constant `confirmed` or `via secondary` from Jensen et al. 2011 Table 1.3 / Hamilton 1980, never inventing numbers).
  4. **Opt-in lateral head wave in `ImageSourceProvider` (`sim/propagation.py`):** When `include_head_wave: bool = False` is set on a fluid half-space with $c_b > c_w$ and horizontal range $r > (2H - z_s - z_r)\tan\theta_c$ ($\sin\theta_c = c_w / c_b$), emit the asymptotic Brekhovskikh lateral head-wave arrival ($t_{\text{head}} = r / c_b + d_\perp \cos\theta_c / c_w$, amplitude $\frac{i\,c_w}{\omega\,\rho_r\,(1 - n^2)\,\sqrt{r}\,L_{\text{lat}}^{3/2}}$; `confirmed` Brekhovskikh & Lysanov 2003 Ch. 4) in both NumPy and C++ and cross-check waveform timing/level against `sparc.exe` in `tests/python/test_sparc_oracle.py`!
- **Verification & Tests:**
  - Add tests in `tests/python/test_envbuild.py` (Del Grosso & Chen–Millero within `< 0.05 m/s` of `TEOS-10` at standard ocean conditions; `vacuum`/`rigid` $|R| = 1$ exact) and `tests/python/test_sparc_oracle.py` (`include_head_wave=True` matches `SPARC` precursor arrival time within `< 0.2 ms` and level within `2.5 dB` at `200 m`).

---

## 2. `LiveChain` Detection, Tracking & SAS Autofocus (`LIVE-1` – `LIVE-4`)

### `LIVE-1` (`sonar-6gz2`, `D-359`): Fuse Refracted `ImagingProfile` Fermat Table into Multi-Hypothesis `sweep_bank` (`Host`, `CUDA`, `Metal`)

- **Problem & Current Code:**
  - Since `D-362`, all 23 shipped backprojection deploy configs run `imaging_profile: {mode: scene}`. However, `LiveChain` currently disables `imaging_profile` whenever `doppler.mode == "sweep_bank"` (`D-359` / `D-362`), because `BankBpRowKernel` (`libs/live/src/doppler_cuda.cu`), `bank_bp_row_kernel` (`libs/live/src/live_metal.metal`), and host `sweep_bank_host` (`libs/live/src/doppler_batched.cpp`) compute straight-line `dist / c` delays instead of adding the Fermat profile table's `(excess, dsin)`.
- **Implementation Steps:**
  1. In `libs/live/include/sonar/live/doppler_batched.hpp`, `doppler_batched.cpp`, `doppler_cuda.cu`, `live_metal.metal`, and `live_metal.mm`:
     - Pass optional `const recon::BpProfileTable*` (one per stacked row, already cached on CUDA via `PlainCudaGraphCache` and on Metal via `cached_metal_profile` in `D-359`) into `sweep_bank_host`, `sweep_bank_cuda`, and `sweep_bank_metal`.
     - **Crucial GPU optimization:** Inside `BankBpRowKernel` (`doppler_cuda.cu`) and `bank_bp_row_kernel` (`live_metal.metal`), `BpProfileTable` depends **only** on pixel `(r, z)` and element geometry — **not** on Doppler hypothesis `h`! Evaluate the TX + RX refracted travel-time excess and `dsin` cone angle **once per `(pixel, channel)` outside the `kTile = 8` hypothesis loop**, then apply each hypothesis's time-dilation factor $(1 + 2 \dot{r}_h / c)$ across registers at near-zero extra FLOP/memory cost.
  2. Wire `imaging_profile` into `sweep_bank` identically in `libs/live/src/chain.cpp` and `python/gpusonar/live.py` (preserving `sample_range` mapping for `D-369`'s winning-hypothesis `elevation` and `SBL` demodulation!).
  3. Verify `nm` single-TU CUDA instantiation (`tests/python/test_doppler_device.py`) and Metal `-std=c++14 -fsyntax-only` + `SONAR_DS_ADDRESS_*` rules (`tests/python/test_metal_backend.py`).
- **Verification & Tests:**
  - Add tests in `tests/python/test_doppler_bank_batch.py`, `tests/python/test_live_cpp.py`, and `tests/cpp/test_doppler.cpp`: on a thermocline `-6 m/s` fast mover at `5 km`, assert `sweep_bank` + `imaging_profile: {mode: scene}` reduces range bias from `~3.9 m -> < 0.15 m` and agrees `< 1e-5` across Python/C++ and `Host`/`CUDA`/`Metal` emulation.

---

### `LIVE-2` (`sonar-tlc`, `sonar-i28`, `sonar-7q0`, `sonar-36z`): Dense 12 km Multipath Association & Opt-in SNR-Weighted Track Line Fit

- **Problem & Current Code:**
  - In `python/gpusonar/classify.py` (`_fit`, L180; `group_echoes`, L575) and `libs/live/src/classify.cpp`:
    1. Track velocity/position line fitting weights all `N` detections equally regardless of SNR (`sonar-7q0`: offline SNR weighting improved 12 km worst cross-range error `-94.7 -> -68.1 m` and `2–6 m` across flank scenes, `D-176`).
    2. `group_echoes` (`L575`) uses a fixed velocity-difference gate sensitive to a single noisy detection (`sonar-36z`).
    3. On `flank_12km_two_ships` seeds `k1` and `k7` (`sonar-i28`) and seed 60 (`sonar-tlc`), a later bounce establishes a track `38–65 m` behind the earliest arrival when ping 1 misses the direct path.
- **Implementation Steps:**
  1. **Both engines (`classify.py` & `libs/live/src/classify.cpp`, `options.cpp`, `docs/CONFIGURATION.md`):**
     - Add opt-in `classify.snr_weighted_fit: bool = False` (cap linear weight ratio at `w_max = 100.0` = `20 dB` so a single specular glint cannot zero out the remaining degrees of freedom in `t_two_sided` outlier Student-$t$ tests).
     - Add opt-in `classify.echo_group_sigma_gate: bool = False` scaling the `group_echoes` velocity consistency check by $\sqrt{\sigma_{v,a}^2 + \sigma_{v,b}^2}$ (`sonar-36z`).
  2. **Leading-arrival re-anchoring study (`tracker.py` & `libs/live/src/tracker.cpp`, `sonar-i28`, `sonar-tlc`):**
     - Add opt-in `tracker.prefer_leading_arrival_m: float = 0.0` (when `> 0`, if a confirmed/tentative track associates with a cluster that also has an unassociated earlier detection `8..prefer_leading_arrival_m` up-range on the same bearing within `6 dB`, step/branch a candidate onto the leading edge).
     - Measure across all 5+ seeds of `flank_12km`, `flank_12km_two_ships`, `flank_12km_deep`, and the 26-scene gallery; keep opt-in (or present worst-first table to the owner if strictly better everywhere).
- **Verification & Tests:**
  - Add Python == C++ parity tests in `tests/python/test_classify.py` and `tests/python/test_live_cpp.py`, plus `tests/cpp/test_live.cpp`.

---

### `LIVE-3` (`sonar-a2s`, `sonar-mib`, `sonar-s0l`, `sonar-w3fq`): FLS World-Frame Retarded `echo_position` & Pre-Track Merge Tuning

- **Problem & Current Code:**
  - In `tools/gallery.py`, `D-172` applied retarded echo-midpoint placement (`echo_position`) to long-range flank runners, while FLS world-frame runners still place detections using transmit-time pose (`<= 0.6 m` bias at AUV transit speed, `sonar-a2s`). Also, quick gallery mode classes `fls_120k_transit`'s `boat_under_way` as `uncertain` (`sonar-s0l`), and naive pre-track detection merging helps `boat_at_anchor` while hurting cluttered/rough-surface scenes (`sonar-mib`).
- **Implementation Steps:**
  1. Apply `echo_position` consistently to the FLS world-frame runner in `tools/gallery.py` (`sonar-a2s`) and measure before -> after centroid errors across all FLS gallery scenes (`fls_120k_transit`, `fls_170k_transit`, `fls_170k_traffic`, `fls_330k_transit`, `fls_120k_cluttered_seabed`, `harbour_fls_750k`).
  2. Evaluate range-cell / cross-range adaptive cluster merging (gated by local reverberation density so cluttered seabeds are not over-merged) in `detect.py` & `libs/live/src/detector.cpp` (opt-in key `cfar.cross_beam_merge_m`). Do **not** change `tools/gallery.py` defaults or `configs/deploy/fls_*.yaml` without presenting the full 26-scene gallery before -> after table to the owner.
- **Verification & Tests:**
  - Add tests in `tests/python/test_gallery_echo_position.py` and `tests/python/test_fls_deploy.py`.

---

### `LIVE-4` (`sonar-7k2`, `sonar-0bc`, `sonar-oii`, `sonar-dix`): SAS Along-Track Surge Autofocus, Delay-Bias Fix & DVL Reference Decoupling

- **Problem & Current Code:**
  - In `python/gpusonar/motion.py` and `libs/motion/`:
    1. `measure_delays` (`L260`) / `correlate_window` (`L144`) exhibits a `0.2–0.9 %` sub-percent underestimation against the kinematic delay model in every range window (`sonar-oii`).
    2. `_refer_dvl` (`L369`) uses `MotionOptions.bathymetry` in a way that shifts the DVL seabed reference (`sonar-dix`).
    3. `estimate_motion` (`L379`, Ceres solver in `libs/motion`) estimates cross-track sway/heave/yaw from DPCA range-delay lags, while along-track surge $\delta x_p$ (`sonar-7k2`, Bellettini & Pinto / ASASIN `[9]`) relies purely on DVL/INS prior without DPCA coherence/shear lag measurement, and `lambda2` smoothness regularization (`sonar-0bc`) was tuned on a narrow set.
- **Implementation Steps:**
  1. **Trace & fix the `0.2–0.9 %` window delay bias (`sonar-oii`):** Check parabolic peak interpolation vs. sinc/FFT fractional-sample lag and slant-range vs. ground-range Jacobian projection $\partial \tau / \partial y = -y / (c\,R_{\text{mid}})$ at finite window half-width `half` (`window_sizes`, L185). Write a synthetic constant-sway test where true delay is known analytically and bring bias `< 0.05 %`.
  2. **Decouple `MotionOptions.bathymetry` from DVL altitude (`sonar-dix`):** Ensure DVL velocity integration references the DVL's own measured altitude/beam footprint rather than applying the acoustic swath bathymetry offset twice.
  3. **Opt-in along-track surge estimation (`sonar-7k2`):** Add opt-in `MotionOptions.estimate_surge: bool = False` using Redundant Phase Centre (RPC) along-track correlation peak / channel-shift fractional offset $\hat{\Delta u}_p$ (`phase_centre_shift`, L129, generalized to continuous fractional element lag via cross-channel 2-D interpolation) as a residual block in `libs/motion` Ceres solve.
- **Verification & Tests:**
  - Add tests in `tests/python/test_motion.py` and `tests/cpp/` motion tests: verify `< 0.05 %` window delay accuracy, verify `estimate_surge=True` recovers `+-15 mm/s` sinusoidal along-track surge corruption (`PSLR` / sharpness recovery on `sas_minsas_survey`), and verify default `estimate_surge=False` leaves existing gallery SAS benchmarks within tolerance.

---

## 3. Compute, Tooling, CUDA Atlas Re-renders & Hygiene (`COMP-1` – `COMP-4`)

### `COMP-1` (`sonar-l6j`): GPU-Accelerated Live Scenario Emulation (`serve --backend cuda`, `sonar_live --emulate`)

- **Problem & Current Code:**
  - `tools/sonar_live_hsb.py` (`serve_records`, L109), `tools/sonar_live.py`, and `apps/sonar_live.cpp` (`--emulate`) currently simulate scenario records on `Backend::Host`, causing multi-minute startup delays on 12 km / 96-channel scenarios (forcing `--find-timeout` workarounds in Sensor Bridge streaming).
- **Implementation Steps:**
  1. Add `--backend {auto,host,cuda,metal}` (default `"host"` if record preservation is required by existing tests, or `"auto"` where `serve` is interactive — check `tests/python/test_hsb.py` and `tests/python/test_emulate.py` first!) to `tools/sonar_live_hsb.py serve`, `tools/sonar_live.py`, and `apps/sonar_live.cpp`.
  2. Plumb `backend` into `run_scenario(..., backend=...)` / C++ emulator record synthesis so `--backend cuda` uses `D-367`'s `0 ULP` deterministic tiled CUDA echo & reverberation kernels.
- **Verification & Tests:**
  - Add tests in `tests/python/test_emulate.py` and `tests/python/test_tools_help.py` verifying `--backend host` and `--backend cuda` (skipping cleanly when CUDA is not compiled) produce matching live-chain detections and tracks.

---

### `COMP-2` (`sonar-4n6i`): Backend-Neutral Offline / Non-Cloud-GPU Verification Harness

- **Problem & Current Code:**
  - Most GPU comparison tests in `tests/python/` check `core.has_cuda()` explicitly, so a developer on an Apple Silicon Mac (`Backend::Metal`) or an offline workstation without Hugging Face cloud GPUs lacks a single command that runs a baseline CPU verification + backend-neutral GPU-vs-Host parity check.
- **Implementation Steps:**
  1. Create `tests/python/test_gpu_parity_any.py` containing a parametrized `active_gpu_backend` fixture (`Backend::Cuda` if `core.has_cuda()`, `Backend::Metal` if `core.has_metal()`, else `pytest.skip("no local GPU backend")`) testing Host-vs-GPU numerical parity (`< 1e-5`) end to end across all 6 GPU subsystems:
     - Simulator tiled echo synthesis (`D-367`, all 5 waveform types including `Hfm`) & batched reverberation (`ReverbBatched`).
     - DSP matched filter (`PulseCompressor`) & Bluestein / FFT decimation.
     - Offline `BackprojectSession` (isovelocity + `BpProfileTable` refracted table).
     - Multiscale CFAR + `hull_span_m` top-$K$ detector (`multiscale_cells`).
     - `LiveChain` (`plain`, `imaging_profile: {mode: scene}`, `sweep_bank` + `D-369` 3-D `elevation`/`SBL`, and `doppler.tone`).
  2. Create `tools/verify_local.py` (covered in `tests/python/test_tools_help.py`!) that detects available CPU cores, oracles (`find_bellhop()`), and GPU backends (`Host` / `CUDA` / `Metal`), runs C++ `ctest -E pytest` + `test_gpu_parity_any.py` + `test_live_cpp.py` + state-doc gates, and writes a machine- stamped JSON report (`--json <out.json>`).
- **Verification & Tests:**
  - Run `tools/verify_local.py --quick` on CPU VM and on CUDA in Shard 1/2/3; add `tools/verify_local.py` to `tests/python/test_tools_help.py`.

---

### `COMP-3` (`sonar-qeoa`, `sonar-n3qc`, `sonar-a9zp`): `find_bellhop` Study Wiring, `bellhopcxx -1` Chain Measurement & 24 CUDA Atlas Pages

- **Problem & Current Code:**
  1. `sonar-qeoa`: `tools/refraction_depth_study.py` (`L572`, `L603`), `tools/fls_refraction_measure.py` (`L312`), and `tools/environment_overview.py` (`L53`) still gate on `os.environ.get("GPUSONAR_BELLHOP")` instead of `gpusonar.sim.bellhop.find_bellhop()`, missing the CMake-built `python/gpusonar/_bin/bellhop.exe` (`D-333`).
  2. `sonar-n3qc`: `D-333` set single-threaded `-1 -mem=1GB` as the default for opt-in `bellhopcxx`, but its chain-level comparison numbers in `docs/tasks/BELLHOP_PROGRAMS.md` were inferred from `D-331` rather than re-measured end-to-end.
  3. `sonar-a9zp`: The 24 Mills-cross / narrow-beam scene pages (`docs/figures/scenes/fls_*`) listed in `D-345`/`D-348` were rendered on Host NumPy rather than CUDA.
- **Implementation Steps:**
  1. Replace raw `os.environ.get("GPUSONAR_BELLHOP")` checks in `tools/refraction_depth_study.py`, `tools/fls_refraction_measure.py`, `tools/environment_overview.py`, and `tools/doppler_gpu_runs.sh` with `find_bellhop()` (`sonar-qeoa`), adding a regression check in `tests/python/test_bellhop_builtin.py`.
  2. Launch a Hugging Face GPU job (`GPUSONAR_BHC_ORACLES=1 GPUSONAR_JOB=bhprograms`) to measure `bellhopcxx` (`-1 -mem=1GB`) and `bellhopcuda` against Fortran Bellhop through the chain, updating `docs/tasks/BELLHOP_PROGRAMS.md` (`sonar-n3qc`).
  3. On a CUDA GPU job, run `python3 tools/scenario_view.py --backend cuda` across the 24 Mills-cross scenes (`sonar-a9zp`) and commit the updated `docs/figures/scenes/*.{png,html}` and `index.json`.

---

### `COMP-4` (`sonar-67uq`, `sonar-hcna`, `sonar-ocxz`): `SYSTEM_SUMMARY.md` Generator Sync, Duplicate Helper Cleanup & Tracker Reconciliation

- **Problem & Current Code:**
  1. `tools/system_summary.py` (`block_attention`, L700, and Finding 10) still prints pre-`D-366` / pre-`D-362` static strings claiming `SPARC` two-caustic sign / `15.9 dB` duct bugs are unfixed, `own_rays` parity (`sonar-1b94`) is "in progress", and Finding 10 (`LiveChain` `sound_speed_profile` imaging) is `"open"`.
  2. `tools/flank_trade_study.py` contains duplicate helper definitions noted in `D-345` (`sonar-ocxz`).
  3. `docs/RESULTS.md` and `docs/tasks/SST_GAPS_JACKSON.md` have minor stale buried-object / link-budget attribution prose (`sonar-hcna`), and `tests/python/test_metal_backend.py` defines `_struct_fields` twice (`sonar-67uq`).
- **Implementation Steps:**
  1. Update the static status strings in `tools/system_summary.py` so the generated `docs/SYSTEM_SUMMARY.md` and `docs/system_summary.json` accurately state: `D-366` resolved both `SPARC` `refracted` faults (both `test_sparc_oracle.py` `xfail`s removed, `95.9 %` multi-turn Bellhop phase agreement; lateral `-40.9 dB` head wave on `image_source` remains unmodelled), `D-355`/`D-361` completed `35/35` `own_rays` parity and switched all 35 2-D `eigenray` scenes to `paths: own`, and Finding 10 is **done** (`D-353`, `D-359`, `D-362`, `D-370`: `imaging_profile: {mode: scene}` enabled across all 23 backprojection deploy files on `Host`/`CUDA`/`cuda_graph`/`Metal`, leaving only `sweep_bank` table fusion `LIVE-1` open). Re-run `python3 tools/system_summary.py --write` and `pytest tests/python/test_system_summary.py`.
  2. Remove the duplicate `_struct_fields` definition in `tests/python/test_metal_backend.py` (merging assertions of both copies so no check is lost!), deduplicate `tools/flank_trade_study.py` (`sonar-ocxz`), and refresh the stale prose lines in `docs/RESULTS.md` and `docs/tasks/SST_GAPS_JACKSON.md` (`sonar-hcna`).
  3. Reconcile the ~25 `bd` issues already completed in `DECISIONS.md` (`sonar-67uq`, orchestrating session only; keep `docs/FUTURE_WORK.md` Section 4 open/closed badges matched with `.beads/issues.jsonl` so `test_overview_docs.py::test_future_work_section_4_marks_no_closed_issue_open` passes!).

---

## 4. Non-Wet-End Platform & Compute Host Bring-Up (`PLAT-1` – `PLAT-3`)

Execute these packages when an agent is running directly on the respective compute host (no wet-end sonar hardware or vehicle connection is required).

### `PLAT-1` (`sonar-8t4c`, `D-296`, `D-356`, `D-367`–`D-370`): Native Apple Silicon macOS (`M1 / M2 / M3 / M4`) Metal 3 Bring-Up

1. **Prerequisites on macOS (`aarch64-darwin`):** Xcode Command Line Tools with Metal 3 toolchain (`xcrun -sdk macosx metal --version`), `cmake`, `ninja`, `libomp` (`brew install cmake ninja libomp gfortran`), and Python 3.11+.
2. **Configure & compile all 6 `.metal` shaders (`-fno-fast-math` required for 48-bit `ds_float` Dekker/Knuth algebra):**
   ```bash
   cmake -S . -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSONAR_ENABLE_METAL=ON -DSONAR_ENABLE_CUDA=OFF \
     -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON
   cmake --build build-metal -j4
   ```
   - **Contingency already documented in `docs/METAL.md`:** If Apple's `xcrun metal` rejects passing a `thread` struct to any remaining `SONAR_DS_ADDRESS_CONST` (`constant`) helper parameter in `libs/core/include/sonar/core/ds_float.hpp`, verify `SONAR_DS_ADDRESS_THREAD_CONST` (`thread const`, split in `D-356`) is used on all non-buffer-binding struct parameters while keeping `constant` strictly on `[[buffer(idx)]]` kernel entry-point arguments at `offset: 0`.
3. **Run full C++ & Python Metal parity suites:**
   ```bash
   ctest --test-dir build-metal -E pytest --output-on-failure
   PYTHONPATH=python OMP_NUM_THREADS=4 python3 -m pytest \
     tests/python/test_metal_backend.py \
     tests/python/test_live_cpp.py \
     tests/python/test_recon_profile.py \
     tests/python/test_doppler_elevation_sbl.py \
     tests/python/test_cold_start_perf.py -q
   ```
4. **Measure Unified-Memory benchmarks & `hfm_reseed_interval: 8` (`D-338`):**
   - Run `examples/fast_mesh_and_gpu_synth.py`, `examples/live_cold_start_benchmark.py`, `tools/benchmark.py --backend metal`, and `tools/hfm_reseed_study.py` on Metal; verify `< 1e-5` parity vs. `Backend::Host` and record real M1–M4 wall-clock numbers in `docs/METAL.md`, `docs/RESULTS.md`, and `docs/STATUS.md` (upgrading native Metal execution from `unconfirmed` to `confirmed`).

---

### `PLAT-2` (`sonar-02c`, `sonar-1yq4`, `sonar-3wd`, `sonar-e2u`, `sonar-3s7`): Bare-Metal Linux Sensor Bridge / RoCE Host & Jetson Orin/Thor / DGX Spark Profiling

1. **Bare-metal Sensor Bridge socket & RoCE loopback (`docs/DEPLOYMENT.md`, `tools/hsb_host_check.py` — software emulator loopback, zero physical capture boards needed):**
   - Check host tuning: `python3 tools/hsb_host_check.py --build flank_face_3x32` (`net.core.rmem_max >= 31326208`, `performance` CPU governor, isolated receiver core).
   - Run full-rate `32 / 64 / 96`-channel (`4 / 8 / 12` emulated boards at `102.4 kHz`) loopback & timing studies:
     ```bash
     GPUSONAR_HSB_STUDY=1 GPUSONAR_HSB_TIMING=1 PYTHONPATH=python \
       python3 -m pytest tests/python/test_hsb.py -q
     ```
     Verify `0` start-up frame drops with `31 MB` socket buffers (`D-291`'s `pages <= 4096` clamp active), characterise tail receive latency (`< 5.0 ms` without container cgroup jitter, closing `sonar-1yq4` and `sonar-e2u`), verify clean idle stop (`sonar-3wd`), and test stock `RoceReceiverOp` over a ConnectX loopback (`sonar-02c`).
2. **Jetson AGX Orin / Thor & DGX Spark (`aarch64` CUDA, `docs/JETSON.md`, `sonar-3s7`):**
   - Build C++20/CUDA core, Ceres (`-DSUITESPARSE=OFF`), Holoscan C++ operators, and Fortran oracles (`tools/build_oracles.sh`) on `aarch64`; run `ctest` + `pytest` and compare numerical outputs against x86_64 L4.
   - Run `tools/gpu_benchmark_all.py`, `tools/live_chain_timing.py` (with `--doppler` and `cuda_graph`), and `examples/live_cold_start_benchmark.py` across `15W / 30W / 50W / MAXN` power modes, and capture Nsight Compute (`ncu`) DRAM/L2 roof-line counters for `BackprojectKernel`, `BankBpRowKernel`, `DetectorHullKernel`, and `synth_accumulate_tiles_kernel`.

---

### `PLAT-3` (`sonar-mmsw`, `D-334`, `D-340`, `docs/NIX.md`): Nix Daemon `flake.lock`, Default Package Build & `nix flake check`

1. **Prerequisites:** Any Linux (`x86_64-linux`, `aarch64-linux`) or macOS (`aarch64-darwin`) machine with a running `nix-daemon` (`Nix >= 2.18` with `experimental-features = nix-command flakes`) and outbound HTTPS access to `github:NixOS/nixpkgs`.
2. **Generate `flake.lock` and verify all flake outputs:**
   ```bash
   nix flake lock
   nix build .#gpusonar-core -L
   nix build .#acoustics-toolbox -L
   nix build .#default -L
   nix flake check -L
   ```
   *(If `x86_64-linux` CUDA hardware is present, also verify `nix build .#gpusonar-cuda -L`.)*
3. **Commit & document:** Stage `flake.lock` plus updated build timings/hashes in `docs/NIX.md`, `docs/STATUS.md` item `0-0a`, and `docs/DECISIONS.md` (closing `sonar-mmsw`).
