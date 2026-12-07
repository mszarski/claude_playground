# Task Specification: Real-Time Tick-Driven External Simulation Host & Non-Stop-and-Hop Maneuvering Kinematics (`RTSIM-1` – `RTSIM-4`)

This document specifies how an autonomous coding agent should build and verify the **real-time tick-driven external simulation host** for `gpusonar`, enabling an external world/digital-twin/wargame engine to push live ownship and target asset states on a `10–100 Hz` tick and receive causal, non-stop-and-hop acoustic records, `LiveChain` detections/tracks/classifications/depths, passive BTR/DEMON reports, and FLS/SAS imagery tiles.

Read [`docs/tasks/AGENT_EXECUTION_PLAYBOOK.md`](AGENT_EXECUTION_PLAYBOOK.md) Section 0 and [`docs/HANDOFF.md`](../HANDOFF.md) Sections 2, 3, and 11 first. **Schema rule:** Keep `PingRecord` at HDF5 schema `1.1.0` (`libs/core/include/sonar/core/record.hpp` already contains `Navigation::ins` (`std::vector<InsSample>`), `Geometry::frame_origin_lla`, and `Metadata::extra_json` — **zero** schema bump is needed).

---

## 1. Architecture Overview & What Already Exists vs. What Must Be Built

### What Already Exists Today (Do Not Duplicate)
- **Single-ping synthesis (`python/gpusonar/sim/simulator.py::simulate_ping`, L206):** Accepts `sonar`, `pose`, `tx_pose`, `acceleration`, `scene`, `provider`, `sources`, `previous_pings`, and `backend` (`Host`, `Cuda`, `Metal`), executing `D-367`'s `0 ULP` deterministic 2-stage zero-atomic tiled echo synthesis (`libs/sim/include/sonar/sim/synth_tiled.hpp`, `synth_cuda.cu`, `synth_metal.metal`) and batched reverberation (`ReverbBatched<Exec>`).
- **Non-stop-and-hop constant-velocity + ownship-acceleration retarded-time solve (`libs/sim/include/sonar/sim/synth_kernel.hpp::arrival_time`, L13–L32):** Solves two-leg retarded-time fixed-point equations at pulse emission times $u \in \{0, T/2, T\}$ with per-element linear + angular lever-arm velocity $\mathbf{v}_{\text{rx},m} = \mathbf{v}_{\text{own}} + \boldsymbol{\omega}_{\text{own}} \times \mathbf{r}_m$ (`synth.cpp::make_element`, L25–L37) and reflector velocity (`SynthPath::q_velocity`, `p_velocity`), fitting the Lagrange quadratic $u(t)$ for wideband time-dilation Doppler.
- **GPU `LiveChain` & UDP report sink:** Processes a completed 96-ch `12 km` ping in **`~81 ms`** (`14–21 ms` on FLS) on L4 CUDA (`D-359`, `D-370`) and emits JSONL reports (`apps/sonar_live.cpp`, `apps/sonar_live_holoscan.cpp` `--report-udp`).

### Four Packages to Build (`RTSIM-1` – `RTSIM-4`)
| Package | Scope | Primary Target Files |
| --- | --- | --- |
| **`RTSIM-1`** | Exact non-stop-and-hop maneuvering kinematics for **both** ownship (`Navigation::ins` sub-ping tick table in `arrival_time`) and reflectors (retarded hit-time $t_{\text{hit}}$ pose/aspect lookup, target turn acceleration `q_accel`/`p_accel`, and 3-D Fermat ray-tangent bounce/refraction Doppler projection) | `libs/sim/include/sonar/sim/{pose_buffer.hpp,synth.hpp,synth_kernel.hpp,synth_tiled.hpp}`, `libs/sim/src/{synth.cpp,synth_cuda.cu,synth_metal.metal,synth_metal.mm,paths.cpp}`, `python/gpusonar/sim/{propagation.py,simulator.py}` |
| **`RTSIM-2`** | Stateful tick-driven `RealtimeSimHost` / `WorldSession`: dynamic asset upsert/despawn without rebuilding static seafloor, `30 s` Hermite pose ring buffer, incremental `ShipWake` ribbon growth, and phase-continuous passive `ship_signature` radiators | `python/gpusonar/sim/realtime_host.py`, `python/gpusonar/sim/{scene.py,wakes.py,ship_signature.py}` |
| **`RTSIM-3`** | Real-time wall-clock caches & causal sub-window streaming: async quantized `(z_own_bin, sector)` `OwnRaysProvider` worker cache, unbounded spatial-hashed `TiledWorldTexture` K-clutter (`D-371` extension), causal active ping scheduler + sliding-chunk `GSFB` / passive `--listen` synthesis | `python/gpusonar/sim/{own_rays_cache.py,reverb.py,realtime_host.py}`, `python/gpusonar/sources/flank_stream.py` |
| **`RTSIM-4`** | Pluggable external tick transport & publisher: `WGS-84 (lat, lon, depth_m) <-> re-anchored NED` geodesy, UDP/ZeroMQ JSONL+msgpack tick listener & georeferenced track/BTR/FLS-fan/SAS-tile publisher, sim-clock `pause`/`reset`/`time_scale` controls, and CLI runner `tools/sonar_sim_host.py` | `python/gpusonar/sim/transport.py`, `tools/sonar_sim_host.py`, `examples/realtime_tick_simulation.py` |

---

## 2. Step-by-Step Package Instructions

### Package `RTSIM-1`: Exact Non-Stop-and-Hop Maneuvering Kinematics (Ownship & Reflector)

#### Step 1.1 — Cubic Hermite Pose Ring Buffer (`pose_buffer.hpp` & Python binding)
1. Create `libs/sim/include/sonar/sim/pose_buffer.hpp` (header-only or `libs/sim/src/pose_buffer.cpp` + pybind11 `core.PoseRingBuffer`):
   - Stores timestamped `TickPose { double t_s; Pose pose; }` samples in a monotonic circular buffer (capacity configurable, default `4096` ticks = `40.96 s` at `100 Hz`), where `Pose` (`record.hpp` L114) holds NED `position` ($\text{m}$), `rpy` ($\text{rad}$), NED `velocity` ($\text{m/s}$), and body/Euler `rates` ($\text{rad/s}$).
   - **Position & velocity interpolation at arbitrary time $t \in [t_k, t_{k+1}]$ (`dt = t_{k+1} - t_k`):** Use $C^1$ cubic Hermite spline on `position` with analytical endpoint tangents $\mathbf{v}_k, \mathbf{v}_{k+1}$:
     $$\mathbf{x}(s) = h_{00}(s)\mathbf{x}_k + h_{10}(s)\,\Delta t\,\mathbf{v}_k + h_{01}(s)\mathbf{x}_{k+1} + h_{11}(s)\,\Delta t\,\mathbf{v}_{k+1}, \quad s = \frac{t - t_k}{\Delta t}$$
     with analytical derivative $\mathbf{v}(t) = \mathbf{x}'(s)/\Delta t$ and analytical acceleration $\mathbf{a}(t) = \mathbf{x}''(s)/\Delta t^2$ (`ours`, exact for constant velocity and constant acceleration!).
   - **Attitude (`rpy`) interpolation:** Unwrap roll, pitch, yaw angles across $2\pi$ discontinuities (or convert to unit quaternions `slerp` + angular velocity finite difference) so yaw crossings through $\pm\pi$ never spin the array `360 deg` in one tick!
   - For $t$ slightly beyond the latest received tick (up to `max_extrapolation_s = 0.25 s`), extrapolate with second-order dead-reckoning; beyond `max_extrapolation_s`, throw `std::out_of_range` rather than inventing stale positions.

#### Step 1.2 — Exact 3-D Fermat Ray-Tangent Reflector Velocity Projection (`paths.cpp` & `propagation.py`)
- **Current limitation (`libs/sim/src/paths.cpp` L726–L736, `python/gpusonar/sim/propagation.py` L1402–L1409):**
  Currently `two_way_paths` copies raw 3-D scatterer `velocities[i]` directly onto virtual image endpoints `q_velocity` and `p_velocity` (`propagation.py` L1404 notes vertical bounce inversion was omitted on bounced rays, and curved `eigenray`/`refracted` rays bend between launch direction $\hat{\mathbf{u}}_{\text{launch}}$ and target arrival direction $\hat{\mathbf{u}}_{\text{arr}}$).
- **Exact Fermat derivation (`confirmed` ray kinematics, Jensen et al. 2011 Ch. 3; virtual-point mapping `ours`):**
  - Both `out = provider.eigenrays(tx_position, points)` and `back = provider.eigenrays(rx_reference, points)` trace from the sensor (`tx_position` or `rx_reference`) **to** `points`:
    - `set.launch` ($\hat{\mathbf{u}}_{\text{launch}}$) is the unit ray vector leaving the sensor; virtual point is $\mathbf{q}_0 = \mathbf{x}_{\text{sensor}} + (c_0 \tau)\,\hat{\mathbf{u}}_{\text{launch}}$.
    - `set.arrival` ($\hat{\mathbf{u}}_{\text{arr}}$) is the unit ray travel vector **at the target** pointing along propagation (from sensor toward target, including all surface/bottom mirror flips and Snell refraction!).
  - When the target moves at 3-D velocity $\mathbf{v}_{\text{tgt}}$ in local water speed $c_{\text{tgt}}$ (`c_0` for constant-speed tiers; `c(z_tgt)` for stratified tiers), the physical travel time $\tau$ changes at rate:
    $$\frac{d\tau}{dt} = \frac{\mathbf{v}_{\text{tgt}} \cdot \hat{\mathbf{u}}_{\text{arr}}}{c_{\text{tgt}}}$$
  - In `SynthKernel::arrival_time`, virtual point $\mathbf{q}(t) = \mathbf{q}_0 + \mathbf{v}_{q,\text{eff}}\,t$ sits at distance $r = c_0 \tau$ along $\hat{\mathbf{u}}_{\text{launch}}$, so $\frac{d}{dt}(\|\mathbf{q}(t) - \mathbf{x}_{\text{sensor}}\| / c_0) = \frac{\mathbf{v}_{q,\text{eff}} \cdot \hat{\mathbf{u}}_{\text{launch}}}{c_0}$:
    - decompose $\mathbf{v}_{\text{tgt}}$ at the target into longitudinal ray component $v_\parallel = \mathbf{v}_{\text{tgt}} \cdot \hat{\mathbf{u}}_{\text{arr}}$ and transverse component $\mathbf{v}_\perp = \mathbf{v}_{\text{tgt}} - v_\parallel \hat{\mathbf{u}}_{\text{arr}}$;
    - rotate $(\hat{\mathbf{u}}_{\text{arr}} \mapsto \hat{\mathbf{u}}_{\text{launch}})$ (applying vertical mirror sign $(-1)^{n_{\text{surf}} + n_{\text{bot}}}$ to the vertical transverse component so multi-element RX array parallax rate also mirrors properly):
      $$\mathbf{v}_{q,\text{eff}} = \frac{c_0}{c_{\text{tgt}}}\bigl(\mathbf{v}_{\text{tgt}} \cdot \hat{\mathbf{u}}_{\text{arr,out}}\bigr)\hat{\mathbf{u}}_{\text{launch,out}} + \mathbf{R}_{\text{arr}\to\text{launch}}\mathbf{v}_{\perp,\text{out}}$$
      and identically for $\mathbf{v}_{p,\text{eff}}$ using `back.arrival` and `back.launch`!
  - **Sanity check:** On `free_field` ($c_{\text{tgt}} = c_0$, $\hat{\mathbf{u}}_{\text{arr}} \equiv \hat{\mathbf{u}}_{\text{launch}}$, $\mathbf{R} = \mathbf{I}$), $\mathbf{v}_{q,\text{eff}} \equiv \mathbf{v}_{\text{tgt}}$ to `0 ULP` (zero change to any free-field scene!). On a 1-bounce flat surface image, $\hat{\mathbf{u}}_{\text{arr}} = (\cos\theta\cos\psi, \cos\theta\sin\psi, +\sin\theta)$ while $\hat{\mathbf{u}}_{\text{launch}} = (\cos\theta\cos\psi, \cos\theta\sin\psi, -\sin\theta)$, so a diving target $\mathbf{v}_{\text{tgt}} = (0, 0, +v_z)$ automatically yields $\mathbf{v}_{q,\text{eff}} = (0, 0, -v_z)$ — the exact moving mirror image velocity!
  - Gate behind `projection_mode` or check before -> after on all shipped Doppler scenes (`flank_12km_doppler`, `flank_far_mover_doppler`): horizontal ships have $v_z = 0$ and shallow grazing $< 8^\circ$, moving by `< 0.5 %` of speed; present worst-first table to owner if any default scene moves, else keep opt-in `synthesis.exact_ray_doppler: true` (and **on by default** inside `RealtimeSimHost`).

#### Step 1.3 — Retarded Hit-Time Target Evaluation & Sub-Ping Ownship Tick Trajectory in `arrival_time`
1. **Retarded target intercept lookup (`RealtimeSimHost` / `simulate_ping`):**
   - For each dynamic reflector $k$ with pose buffer $\mathcal{B}_k$, solve the 3-step scalar fixed point for outbound hit time relative to `t_tx`:
     $$t_{s,k}^{(0)} = \frac{\|\mathcal{B}_k(t_{\text{tx}}).\mathbf{x} - \mathbf{x}_{\text{tx}}\|}{c_0}, \qquad t_{s,k}^{(m+1)} = \frac{\|\mathcal{B}_k(t_{\text{tx}} + t_{s,k}^{(m)}).\mathbf{x} - \mathbf{x}_{\text{tx}}(T/2)\|}{c_0} + \frac{T}{2}$$
   - Evaluate the reflector's pose $(\mathbf{x}_k(t_{\text{hit}}), \text{rpy}_k(t_{\text{hit}}), \mathbf{v}_k(t_{\text{hit}}), \mathbf{a}_k(t_{\text{hit}}))$ at $t_{\text{hit}} = t_{\text{tx}} + t_{s,k}^{(3)}$:
     - Compute hull aspect, `HighlightTarget` scatterer offsets, `MeshShape` Kirchhoff `PO`/`SBR` facet normals, and occluder positions at **$t_{\text{hit}}$** (not $t_{\text{tx}}$!).
     - Shift the linearized `t = 0` origin passed to `SynthPath` to $\mathbf{q}_0 = \mathbf{x}_k(t_{\text{hit}}) - \mathbf{v}_k(t_{\text{hit}})\,t_{s,k}^{(3)}$ so $\mathbf{q}_0 + \mathbf{v}_k\,t_s$ passes through $\mathbf{x}_k(t_{\text{hit}})$ with **zero** accumulated maneuver drift over the `8 s` flight!
     - Add optional `Vec3d q_accel, p_accel` (default `{0, 0, 0}`) to `SynthPath` / `PreparedSynthPair` / `MetalPreparedPair` (`0.5 * q_accel * (ts - ts_ref)^2`) so even intra-pulse target acceleration over `2–4 s` pulses is captured to `< 0.1 mm`.
2. **Sub-ping ownship `Navigation::ins` trajectory inside `SynthKernel` / `synth_tiled.hpp`:**
   - Populate `record.navigation.ins` from ownship's `PoseRingBuffer` over $[t_{\text{tx}} - 0.1\text{ s},\; t_{\text{tx}} + T_{\text{win}} + 0.1\text{ s}]$.
   - When `record.navigation.ins.size() >= 2` and `SynthParams::use_trajectory_table` is true:
     - Upload a compact `SynthTrajSample` table (`t, pos, rot_mat3, vel, omega`) to `Host`, `CUDA`, and `Metal` (`ds_float` split positions matching `DsTrajEntry` in `libs/core/include/sonar/core/ds_float.hpp`!).
     - In Stage A1 (`synth_prepare_pairs_kernel` in `synth_tiled.hpp` and `synth_metal.metal`), replace linear-plus-constant-accel `rx.position + rx.velocity * t + 0.5 * accel * t^2` inside the 3 evaluations `(t0, tm, t1)` with Hermite table lookup `eval_element_world_pos(traj, n_traj, e.lever_arm, t)`! Because `arrival_time` runs only **3 times per `(channel, path)` pair in Stage A1** (and **never** inside the per-sample Stage B loop!), reading the `100 Hz` INS table adds **`< 0.5 %` GPU runtime** while making S-turns, yaw-rate reversals, and wave heave/pitch/roll `100 %` non-stop-and-hop consistent with `BpKernel`!

---

### Package `RTSIM-2`: Stateful Mutable World & Entity Lifecycle (`RealtimeSimHost`)

Create `python/gpusonar/sim/realtime_host.py`:
1. **Core data structures:**
   - `AssetSpec`: `{asset_id: str, kind: "point" | "highlights" | "sphere" | "cylinder" | "mesh" | "passive_source", target_strength_db: float | None, shape_config: dict | None, radiated_noise: dict | None, cast_shadow: bool, wake_config: dict | None}`.
   - `TickState`: `{t_s: float, position_ned: tuple[float, float, float], rpy_rad: tuple[float, float, float], velocity_ned: tuple[float, float, float], rates_rad_s: tuple[float, float, float]}`.
2. **`RealtimeSimHost` methods:**
   - `__init__(self, sonar_cfg, environment_cfg, deploy_cfg=None, *, backend="auto", seed=0, history_s=45.0)`: builds `SonarModel`, `LiveChain` (C++ or Python engine), static seafloor/walls/environment, and initializes deterministic per-subsystem `np.random.Generator` streams.
   - `upsert_asset(self, spec: AssetSpec) -> None` and `remove_asset(self, asset_id: str) -> None`: registers/updates or removes dynamic entities at any tick without rebuilding static seafloor scatterers or propagation tables.
   - `on_tick(self, sim_time_s: float, ownship: TickState, assets: dict[str, TickState], *, env_update: dict | None = None) -> list[PublishedEvent]`:
     - Appends `ownship` and each `asset` to their `PoseRingBuffer`s.
     - Appends surface-ship positions (`z < 10 m`, `speed > 1.0 m/s`) to their rolling `ShipWake` ribbon deque (`wakes.py`, pruning wake segments older than `wake.max_age_s`).
     - Checks if an active ping transmit is scheduled or requested (`trigger_ping(waveform_override=None)`), and when `sim_time_s >= active_ping.t_tx + active_ping.window_end_s`, synthesises the completed `PingRecord` from the ring buffers, runs `LiveChain.process(record)` (or FLS/SAS recon), and returns structured `PublishedEvent` payloads!

---

### Package `RTSIM-3`: Real-Time GPU Wall-Clock Caches & Sub-Window / Passive Streaming

1. **Async Quantized `OwnRaysProvider` Cache (`python/gpusonar/sim/own_rays_cache.py`):**
   - Wrap `OwnRaysProvider` (`sim/own_rays.py` / `libs/sim/src/own_rays.cpp`) in a thread-safe LRU cache keyed by `(round(z_own / dz_quantum), bathy_sector_key, ssp_hash)` with `dz_quantum = 0.5 m` (configurable).
   - For small heave/depth changes `< dz_quantum`, keep the cached eigenray grid and adjust direct/surface launch phases smoothly via local vertical slowness $\pm \delta z\,\sin\theta_{\text{launch}} / c(z_{\text{own}})$ (`0.0 ms` stall!).
   - When ownship is diving/climbing (`|vz_own| > 0.05 m/s`), pre-warm the next `z_own_bin` asynchronously on a background `ThreadPoolExecutor(max_workers=1)` so the tick loop never blocks on a `1.4 s` ray-grid build.
2. **Unbounded Spatial-Hashed K-Clutter Texture (`TiledWorldTexture` in `python/gpusonar/sim/reverb.py`):**
   - Extend `D-371`'s `WorldTexture` with a chunked `(tile_ix, tile_iy)` spatial hash (`tile_size_m = max(256.0, 16 * corr_m)`, blended with raised-cosine overlap skirts across tile edges and seeded deterministically via `splitmix64(base_seed, tile_ix, tile_iy)`) + LRU eviction of tiles `> 2 * max_range` behind ownship. This preserves `KS < 0.03` K-distribution tails and `> 0.85` ping-to-ping patch correlation over infinite multi-hour AUV missions with bounded memory!
3. **Sub-Window `GSFB` Packet Streaming & Continuous Passive `--listen` Chunks:**
   - Add `stream_mode: "ping_complete" | "gsfb_frames" | "passive_chunks"`:
     - In `"passive_chunks"` (`chunk_duration_s = 0.5`), maintain phase-continuous oscillator accumulators on `ship_signature` (`DEMON` shaft modulation phase + machinery line phases + AR(1)/FFT `Wales–Heitmeyer` overlap-add state) and ambient noise overlap-add buffers so adjacent `0.5 s` chunks stitch with **zero** click/phase discontinuity at boundaries!
     - In `"gsfb_frames"`, slice causal sample blocks into `GSFB` 128-byte-header frames (`flank_stream.py`) for direct consumption by `sonar_live --udp` or Holoscan `UdpSourceOp` / `FrameStream`.

---

### Package `RTSIM-4`: External Tick Bus Adapter, WGS-84 Geodesy, Imagery Publisher & Sim-Clock Controls

1. **Geodetic Coordinate Framing (`python/gpusonar/sim/transport.py`):**
   - Support both local `NED (x_m, y_m, z_down_m)` and global `WGS-84 (lat_deg, lon_deg, depth_m)` on incoming ticks and outgoing published tracks/contacts.
   - Use WGS-84 ellipsoidal tangent-plane conversion (`environment_feeds.py`), writing `frame_origin_lla` into `PingRecord.geometry.frame_origin_lla` (`record.hpp` L143) and supporting clean origin re-anchoring when ownship travels `> 25 km` (transforming `LiveChain` tracker state covariance & positions into the new tangent frame without dropping track IDs!).
2. **Transport & Publisher Schemas (`python/gpusonar/sim/transport.py`, `tools/sonar_sim_host.py`):**
   - Built-in zero-dependency transports: **UDP JSONL / length-prefixed binary** and **stdio JSONL pipe**, plus optional **ZeroMQ (`pyzmq`)** (`PUB/SUB` or `ROUTER/DEALER`) if installed (never add heavy mandatory copyleft dependencies). Define a clean `TransportAdapter` ABC (`poll_ticks()`, `publish_report()`, `publish_image()`) so users can plug in gRPC, DDS, ROS 2, or HLA/DIS in `< 50` lines.
   - Outgoing `publish_report` payload: `{schema: "gpusonar.sim_event.v1", sim_time_s, ping_sequence, ownship_lla, ownship_ned, detections: [...], tracks: [...with world_ned & world_lla...], passive_bearings: [...], timing_ms: {...}}`.
   - Outgoing `publish_image` payload (for FLS & SAS): `{schema: "gpusonar.image_frame.v1", mode: "fls" | "sas", sim_time_s, grid_meta, power_f32_bytes_or_shm_dlpack}` supporting local shared-memory / `DLPack` zero-copy or compressed `.npz`/PNG binary frames.
   - Sim-clock lifecycle commands on the control channel: `{"cmd": "reset", "seed": 42}`, `{"cmd": "trigger_ping"}`, `{"cmd": "set_environment", ...}`.

---

## 3. Mandatory Verification & Acceptance Tests

Create `tests/cpp/test_pose_buffer.cpp`, `tests/python/test_realtime_kinematics.py`, and `tests/python/test_realtime_sim_host.py`:

1. **Non-stop-and-hop S-turn & maneuvering reflector Doppler/phase test (`test_realtime_kinematics.py`):**
   - Simulate an ownship executing a `0.8 deg/s` S-turn (yaw-rate reversal mid-window) while pinging a `10 m/s` target executing a `0.15 m/s^2` turn at `6 km` (`8 s` two-way flight).
   - Compare `RTSIM-1` against an analytical per-sample (`fs = 48 kHz`) exact ray-integration reference: assert arrival time error `< 0.5 us`, matched-filter peak SNR loss `< 0.1 dB`, and Doppler range-rate error `< 0.02 m/s` (whereas static-$t_{\text{tx}}$ linear extrapolation fails by `> 4.5 m` in position and defocuses!).
2. **3-D diving/climbing target bounce Doppler test (`test_realtime_kinematics.py`):**
   - On a 2-path (`direct` + `surface_bounce`) scenario with a vertically diving submarine ($\mathbf{v}_{\text{tgt}} = (0, 0, +4.0)\text{ m/s}$), assert direct and surface-reflected paths exhibit opposite-sign vertical Doppler shifts matching $\mp f_0 \frac{2 v_z \sin\theta}{c}$ within `< 0.01 Hz` in both C++ and NumPy engines.
3. **Phase-continuous passive chunk stitching test (`test_realtime_sim_host.py`):**
   - Synthesise `10 x 0.5 s` passive chunks of a moving ship (`Wales–Heitmeyer` + `4`-blade `DEMON` + `120 Hz` tonal) and compare STFT / `TonalAnalyzer` SNR and DEMON blade rate against a single monolithic `5.0 s` record: assert zero boundary spectral splatter (`tonal SNR` within `0.2 dB`, bearing `< 0.05 deg`).
4. **End-to-end closed-loop tick host test (`test_realtime_sim_host.py` + `examples/realtime_tick_simulation.py`):**
   - Stream `50 Hz` ticks for ownship + 2 maneuvering ships (one spawning mid-run at `t = 15 s`, one despawning at `t = 65 s`) over local UDP loopback into `tools/sonar_sim_host.py`; verify causal emission timestamps (`t_publish >= t_tx + T_win`), `2` confirmed `mover` tracks matching ground-truth WGS-84 & NED trajectories within `< 5 m`, and wall-clock execution faster than real time on GPU (`CUDA` / `Metal`).
