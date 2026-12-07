# Hardware handoff: arrays, capture path, navigation, compute

For a hardware engineer, and for a coding model with no history of this project, who has to continue the
hardware side: the long-range flank array on "Popoto" capture boards, the forward-looking sonar (FLS) and
synthetic aperture sonar (SAS) configurations, the capture path (boards, host, Holoscan / Sensor Bridge, GPU),
navigation and the compute platform.

**Nothing described here is built, and nothing has run on hardware.** No Popoto board, hydrophone, projector,
navigation unit, Jetson, DGX Spark or Sensor Bridge device has been connected to this software
(`docs/STATUS.md`, top). Every value below is a design value, a figure quoted from the owner's plan
(`docs/plan/GPU-FLS-Phased-Plan.pdf`), a statement by the owner, or arithmetic on those. The repository holds
no FPGA or firmware source (section 3, rows L2 and L3).

How to read this file:

- Status words are those of `docs/REFERENCES.md`: **confirmed** (read in the source itself, or stated by the
  owner), **via secondary** (read in an opened document that attributes it; here mostly the owner's plan quoting
  the board maker's interface document, which nobody on this project has opened), **ours** (our derivation or
  choice), **unconfirmed** (a value is in a file and nobody vouches for it).
- A build spec's `confirmed: [...]` list means "measured, from a datasheet in hand, or stated by the owner"
  (`docs/REFERENCE_DESIGN.md`, step 1). Where a spec lists a board figure as `confirmed` because the plan quotes
  it, this file says **via secondary**.
- Per-build numbers come from `docs/handoff/hardware_builds.json`, written by `tools/handoff_hardware.py` from
  the build specs, the generated sonar and deployment files and `python/gpusonar/buildspec.py`. Run the tool
  again after any change to a spec. The same numbers appear in `docs/DESIGN.md` (generated, held by
  `tests/python/test_design.py`).
- Owner questions are cited as **S-n** (`docs/STATUS.md`, "Open questions for the project owner"), **VA-n**
  (`docs/tasks/VEHICLE_ADAPTERS.md`, section 3), **RD-n** (`docs/tasks/REAL_DATA.md`, section 3) and **HN-n**
  (`docs/HOLOSCAN_NOTES.md`, section 10).
- Companion files of this set: `docs/handoff/README.md` (entry point), [`docs/POPOTO_PHYSICS_PRIMER.md`](../POPOTO_PHYSICS_PRIMER.md) (`docs/primer/*.png`), [`docs/HYDROPHONE_LAYOUTS.md`](../HYDROPHONE_LAYOUTS.md) (`docs/layouts/*.png`, `docs/layouts/beams_3d_viewer.html`), [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md), [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md), `docs/handoff/SOFTWARE.md`,
  `docs/handoff/TESTS.md`, `docs/handoff/OUTPUTS.md`, and `docs/HANDOFF.md`.

## 1. What is unknown or at risk

Each row is a hardware fact the software rests on that is **not confirmed**. The register in section 3 gives the
value, the file and key, the code that reads it, and how to confirm it.

| # | Unknown or at risk | What rests on it | Owner question |
| --- | --- | --- | --- |
| 1 | The converter: 102.4 kHz, 24 bits, all eight inputs of a board sampled on one instant. None is in the plan; all three are typed assumptions | every sample count, window, data rate, recording size, the decimation plan, the place of the synchronisation reference in the spectrum | S-3, VA-2 |
| 2 | The band & analog front-end dispersion: the inputs are used at 4 to 6 kHz; the plan says the `PMM6081` board is specified for 10 to 100 kHz (`100 Hz` AC-coupling high-pass `via secondary`) and asks its maker only about 6 to 10 kHz. Since D-301 (D-301), opt-in `receive.analog_filter` (`butterworth`, `chebyshev1`, `bessel`) and `receiver.popoto_hfm_filter_sensitivity` (`python/gpusonar/sim/receiver.py`, [`docs/PHYSICS_NOTES.md`](../PHYSICS_NOTES.md) Sec. 40) quantify `4 kHz` sweep-start droop, matched-filter range shift, and 3-row Vernier elevation phase bias from `±5 %` board-to-board RC tolerances while `hardware.boards.highpass_hz` remains `unconfirmed` | the whole long-range design & 3-row Vernier phase matching | S-2 |
| 3 | Whether the boards can stream raw samples over Ethernet at all. The plan documents recording to `.wav` files. The UDP block format (`GSFB`, including `FLAG_TEMPLATE = 0x01` + `uint8 template_id` at byte 46 for mixed-window `short_range` pings since D-291) is ours; since D-184 one stream per board is enough (the receivers merge them), but the board forwarder that would turn a board's output into its stream is not written | the live path (`flank_udp`), Sensor Bridge, real time | VA-1, VA-8, VA-9, S-13 |
| 4 | Batching 4, 8 or 12 boards (15 on the 3 x 40 alternate face, D-322), each on its own clock, and aligning them to 8.3 µs within a row and 0.87 µs between rows. Reached in simulation only (0.40 to 0.49 µs). The plan advises the custom 32-channel board beyond two boards | beams (within a row), elevation and depth (between rows) | S-3, VA-6 |
| 5 | The synchronisation hardware: a reference generator, equal-delay lines and a circuit that sums the burst into the first hydrophone input of every board. Not designed. The plan's own scheme gives the reference an input to itself (7 hydrophones a board) | item 4; the 32-per-row harness on 4 boards | VA-6 |
| 6 | The projector: named by the owner 2026-12-03 ("keep the current design and use that projector, lets do a one ring baseline and a 2 ring option"): one Neptune T170 free-flooded ring on the baseline face builds, a vertical stack of two in phase (`2 x Neptune T170 (vertical stack)`) on the sea-state-5 alternate, "ventral", at the bottom of the 2 m face; placed by the owner 2026-12-03 ("projector is at the bottom centre of the face"): `position_m: [0, 0, 1.0]` in the face builds (exact offset unconfirmed). No amplifier chosen; nothing measured. Uncertain first, by the sheet as read (via secondary): one ring 140 + 20 log10(750) = 197.5 dB at 6 kHz at its 10 % duty rating, 192.5 / 196.5 dB at 4 / 5 kHz (197 dB not reached there); the baseline's 10.6 % duty is just over the rating; the pair 203.5 dB at 6 kHz, but at the alternate's 19.1 % duty (nearly twice the rating; nothing stated between 10 % and 100 %) 203 dB is unconfirmed (constant power estimate, ours: 543 V, 195.7 / 199.7 / 200.7 dB); minimum depth 10 m at 750 V. 197 dB re 1 µPa at 1 m rms over 4 to 6 kHz for 2 s (baseline `popoto_face_3x32`, hyperbolic sweep since D-262) and 203 dB rms for 4 s (sea-state-5 alternate `popoto_face_3x32_ss5`, D-293) stay the link budget's requirements, not measured hardware. Before 2026-12-03, by the sheets as read (via secondary): a single TR-1075D gives 197 dB at 10.6 % duty, the TR-1075A with 0.1 dB to spare at 6 kHz, the T335 not; the alternate's candidate was a side-by-side `2 x Massa TR-1075D` pair (superseded); no sheet states the longest pulse at that drive, one amplifier's rating names a 1 s burst only, and `2 s` / `0.25 s` ping-to-ping switching (`short_range`) is unconfirmed. **Two and four rings (open):** the two-ring builds (`popoto_face_3x32_ss5`, 4 s every 20.9 s, 19.1 % duty; `popoto_face_3x40_2ring`, 2 s every 18.9 s, 10.6 %) and the four-ring `popoto_face_3x40_4ring` (210 dB, 5-8 kHz, 2 s every 18.9 s, 10.6 %; the owner's "lets do 4 ring stack 210db 5-8khz") have no amplifier, no power figure and no drive voltage on record; four rings give 209.5 dB at resonance by 20 log10 N (ours), 0.5 dB under the owner's 210 dB, and no T170 level above 6 kHz is on record (`docs/tasks/FACE_3X40_STUDY.md`, D-320, D-322). **Cavitation at 210 dB and the stack's minimum depth are not checked** (the sheet's 10 m is for one ring at 750 V); the stack spacing (0.15 m, ours) and mutual coupling are unconfirmed. Position: the face builds since D-321 at the bottom centre of the face, `[0, 0, 1.0]` m (the owner's statement, the exact offset unconfirmed); the static frame and test AUV positions are placeholders | reach, the 12 km design point, the direct sound, the blind range | S-4, S-61, S-66, S-68, S-73 |
| 7 | The projector's direct sound: with the projector at the bottom centre of the face (the owner, 2026-12-03) the files give 38.3 dB over the inputs' full scale at the nearest hydrophone (0.26 m, 208.7 dB re 1 µPa) on the 2- and 3-row faces, 26.7 dB on one row, 44.3 dB on the sea-state-5 alternate, every hydrophone overloaded (22.1 / 22.2 / 28.1 dB at the former placeholder [4, 0, 0]). Those figures take a point source equal in every direction: a free-flooded ring with a vertical axis radiates least along its axis and the rows sit above it near that axis, so they overstate what the rows will see by an amount not on record (unconfirmed; no vertical pattern of a single ring read). **Open hardware questions: how fast the inputs recover from overload, and what preamp protection (clamp, gain switching) holds them during the transmit.** Damage threshold, clamp, gain switching and recovery time are unknown (`projector.blanking_after_s: 0.05` on face builds since D-293 is an `unconfirmed` placeholder). On the 3 x 40 alternate (`docs/tasks/face3x40_study.json`, Table 5 of `docs/tasks/FACE_3X40_STUDY.md`): 208.9 / 214.9 / 221.9 dB re 1 µPa at the nearest hydrophone (0.254 m) for one / two / four rings, +38.6 / +44.6 / +51.6 dB over full scale, all 120 inputs overloaded (point source) | survival of the inputs; the first usable range; the first synchronisation burst (3.1 ms after the direct sound ends on the 2- and 3-row faces, 3.3 ms on one row; 0.8 ms at the former position) | S-4, S-74, VA-7 |
| 8 | The hydrophones: none chosen. −208 dB re 1 V/µPa is the plan's figure for its calibration hydrophone, used here for every array hydrophone. Self-noise, band, depth rating and vertical pattern are unknown | full-scale pressure, overload, noise floor, link budget | no numbered question (parts list, "Array hydrophones"); issue `sonar-mu3` |
| 9 | The transmit trigger: who fires the projector, and how the transmit instant reaches the sample stream to the sample | cutting pings (`PingAssembler` needs `tx_sample`), range zero, every time stamp | VA-5, RD-5 |
| 10 | One clock: board capture time and navigation time are assumed to be the same time base. The transmit time is capture start plus sample index over the nominal rate, so a 25 ppm board clock moves it 90 ms an hour against true time (section 6.4; tested since D-185: 0.18 m of pose at 2 m/s). Configured `clock_ppm` and `clock` (`ClockEstimator`) take out timestamp drift, and since D-291 (`sonar-9a2` closed) opt-in `source.boards.align_by_tx_mark` aligns skewed/restarted boards by transmit mark while opt-in `source.clock_scale_range` rescales sample spacing so echo range bias stays `< 0.03 m` at 6 km under `+200 ppm` drift; physical board clock rates are not measured | the pose, attitude and range taken for each ping; tracks that drift with ownship | VA-4, VA-11 |
| 11 | The navigation unit: named by the owner (SPRINT-Nav); no datasheet or interface document seen. Message, rate, time base, latency and accuracy are unknown. The mapping is a template (`configs/nav/sprintnav_template.yaml`). The test AUV's unit is not named | pose, roll in every elevation, water depth, local sound speed | S-6, VA-10 to VA-13, VA-15 |
| 12 | The lever arm and mounting rotation from the navigation unit to the array are zero (`[0, 0, 0]`) in generated deploy configs until surveyed (D-167, D-293 `sonar-vjq` closed). Since D-291 (`sonar-0ca` closed), both engines apply rotational lever-arm velocity `(R * omega_body) x (R * lever_arm_m)` from explicit body rates or opt-in `estimate_rates: true` SO(3) finite differences | array position and rotational velocity until surveyed | VA-14 |
| 13 | Rows on the face: with the 2 s baseline (`cfar.hull_span_m: 100.0` default since D-293) one row has +1.8 dB at 12 km (detection probability 0.93 on one ping), a point echo in noise; two rows cannot tell elevations 11.5° apart. **At 12 km, depth depends on the sound-speed profile:** shallow-water 1 to 2 km depth is honest (`0.9 +- 39.3 m` on a 4 m ship at 1.7 km, D-268/D-280), while since D-293 `popoto_face_3x32` and `_ss5` ship with `sound_speed: {rung: pre_mission, profile_file: temperate_climatology.yaml, anchor_local: true}` (`unconfirmed` operational feed, `sonar-971n`), cutting 12 km median `\|dz\|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m` (a best case: true launch angle and travel time given, profile built from the truth's own base, D-315, D-316; on branch `auditfix-batch` the profile states `source: climatology` with a climatological spread and the own-ship sound speed is checked, `docs/tasks/DEPTH_RANGE.md` DR.10) (`9/24` submerged separated at 12 km vs `0/24` on `rung: local`, with `environment_feeds.py` / `tools/fetch_environment.py` `WOA23`/`Argo`/`GEBCO` + `cast_anchor_local` live CTD blending ready since D-299/`sonar-mhu8` closed, and unmeasured deep eddies still bounding worst `\|dz\|` to `564 m`) | how many boards and hydrophones are bought; operational SSP feed | S-1, S-71, S-72 |
| 14 | Row pitch 0.15 m is 0.60 wavelengths at 6 kHz: no grating lobe only within ±42° of broadside, while every deployment file steers to ±60° (a validator warning on five of six builds) | false bearings beyond ±42° at the top of the band | S-31; issue `sonar-68e` |
| 15 | The static frame: size, hanging depth, tilt sensor or not, projector on the frame or apart, cabling, where the compute sits | builds 2 and 3 | S-5 |
| 16 | Sound speed and water depth sensing: which sensors, where they sit, their accuracy. The sound-speed sensor is taken to sit at the navigation unit | beamforming, depth, the elevation search sector | S-6, S-9 |
| 17 | The computer and the recording volume: not chosen. Timings exist for rented NVIDIA x86_64 GPUs (L4, A10G; now with zero-copy `DLPack` v1.0 and opt-in `cuda_graph`, D-302) and a shared 4-thread CPU only. Nothing is measured on a Jetson, DGX Spark (`docs/JETSON.md`), or native Apple Silicon Mac (`Backend::Metal`, `docs/METAL.md`, D-296) | real time for two and three rows; 45 to 138 GB an hour raw (158 GB on the 120-channel 3 x 40 alternate, `hardware_builds.json`) | S-10 |
| 18 | Receive windows (2, 3 and 12.7 km) and where the boards sit (cable lengths assume the array's centre) are choices made here | ping interval, storage, cable harness | S-11 |
| 19 | Target strengths, waters and the coverage site are placeholders | every margin and reach in section 5 | S-7, S-8, S-12 |
| 20 | Sensor Bridge: run only as software loopback with Sensor Bridge's own emulator, version 2.7.0. At the 32-channel 64 kHz test stream it loses nothing; **at the Popoto builds' 32, 64 and 96 channels and 102.4 kHz it lost frames at start-up** (the 3 x 40 alternate's 120 channels on 15 boards were not run through it) in containers with `212,992 B` socket buffers (D-186–D-188: first 12 to 20 ms while receiver allocates its queue). Since D-291 (`sonar-sjvq`, `sonar-4zx`, `sonar-6rs` closed): the Python `HsbLiveApp` (`python/gpusonar/sources/hsb.py`; there is no C++ `HsbSourceOp`) clamps `LinuxReceiverOp(..., pages=min(self._queue, 4096))` so 8- and 12-board per-board Popoto streams run alongside 4-board (`0.089 ms` median delay, D-285), pre-connect `warm_chain` warms the chain before opening the socket, and opt-in `source.min_lead_s` warns/counts pings inside the lead window. A deployed host still needs `rmem_max >= 31,326,208` and an isolated receiver core (`tools/hsb_host_check.py`, D-189), untested on bare metal; a physical board speaking Sensor Bridge does not exist | the Holoscan capture path | HN-12, S-25 |
| 21 | FLS and SAS front ends: no array, projector or converter is chosen for any FLS or SAS sonar config (including `fls_400k` and `sas_uhf_600k`, D-303, and `fls_330k_3d`, D-304). Whether the ultrasound reference's front end works at sonar frequencies is not determinable from its source | every `fls_*` and `sas_*` file | HN-5, HN-2 |
| 22 | Power, depth rating (500 m stated by the owner), connectors, mounting and fairing: no figure exists | the mechanical and electrical design | no numbered question (parts list, "Power", "Mounting") |
| 23 | The FLS transmit line of the Mills-cross sonars (`fls_*_cross`, `sonar-v3at`): 24 elements per line, pitch, the driven sub-apertures, the steers and the source level of each beam are design values; no projector line, transmitter or per-element delay hardware is chosen | every FLS scene (default beam: the records are the line-array sonar's, so nothing rests on the line there); narrow mode's elevation and depth (opt-in) | none yet (section 4.7) |

## 2. System block diagram

What to look at: the colour of each box. Green is software that exists and is tested on simulated input. Blue
is emulation: software standing in for hardware. Grey is hardware that is specified but not chosen, or chosen
but never connected. Red dashed is something that does not exist at all, neither as hardware nor as software.

```mermaid
flowchart LR
  subgraph WET["Wet end: no part chosen"]
    HYD["Hydrophone rows<br/>1 to 3 rows of 32"]:::hw
    PROJ["Projector and amplifier<br/>197 dB rms, 4 to 6 kHz"]:::hw
    REFH["2 reference hydrophones<br/>for calibration"]:::hw
  end
  subgraph CAP["Capture"]
    BRD["Capture boards, 8 inputs each<br/>4, 8 or 12, own clocks<br/>chosen, never connected"]:::hw
    SYNC["Sync reference generator,<br/>equal lines, summing circuit"]:::missing
    TRIG["Ping trigger and its<br/>mark in the sample stream"]:::missing
    FWD["Board forwarder:<br/>board output to GSFB blocks"]:::missing
    HSBB["Board speaking the<br/>Sensor Bridge protocol"]:::missing
  end
  subgraph PLAT["Platform"]
    NAVU["Navigation unit<br/>inertial + Doppler log"]:::hw
    SENS["Sound speed, depth,<br/>altitude sensors"]:::hw
    VC["Vehicle computer"]:::hw
  end
  subgraph EMU["Emulation used so far"]
    E1["FlankBoardEmulator<br/>simulated pings as GSFB over UDP"]:::emu
    E2["Sensor Bridge emulator<br/>sonar_live_hsb.py serve"]:::emu
    E3["Simulator<br/>sonar_live.py --scenario"]:::emu
  end
  subgraph HOST["Host computer: not chosen"]
    WAV["wav_watch source<br/>WAV + YAML sidecar"]:::sw
    UDP["flank_udp source<br/>PingAssembler"]:::sw
    HSBR["Sensor Bridge LinuxReceiverOp<br/>+ frames to pings"]:::sw
    NAVA["nav_adapter.py<br/>unit mapping: template only"]:::sw
    REC["Recording: raw ping records<br/>HDF5, before processing"]:::sw
    CHAIN["Live chain: synchronise, compress,<br/>beamform, detect, track, classify"]:::sw
    GPU["GPU, CUDA backend<br/>measured on an NVIDIA L4 only"]:::sw
  end
  HYD --> BRD
  SYNC -.-> BRD
  TRIG -.-> PROJ
  TRIG -.-> BRD
  BRD -->|"WAV files, as the plan documents"| WAV
  BRD -.-> FWD
  FWD -.->|"UDP 5700"| UDP
  BRD -.-> HSBB
  HSBB -.-> HSBR
  E1 --> UDP
  E2 --> HSBR
  E3 --> REC
  WAV --> REC
  UDP --> REC
  HSBR --> REC
  REC --> CHAIN
  CHAIN --- GPU
  NAVU --> NAVA
  SENS --> NAVA
  NAVA -->|"UDP 5702, JSON"| CHAIN
  CHAIN -->|"UDP 5701, one JSON line a ping"| VC
  classDef sw fill:#1baf7a,stroke:#0b0b0b,color:#ffffff
  classDef emu fill:#2a78d6,stroke:#0b0b0b,color:#ffffff
  classDef hw fill:#d9d8d2,stroke:#52514e,color:#0b0b0b
  classDef missing fill:#ffffff,stroke:#c0392b,color:#c0392b,stroke-dasharray: 5 5
```

| Part | Exists as | Where |
| --- | --- | --- |
| Hydrophones, projector, amplifier, reference hydrophones | requirement only; no part chosen | `docs/design/popoto_parts.md`, `docs/design/projector_selection.md` |
| Capture boards (Popoto PMM6081) | chosen in the plan; none in hand; behaviour assumed in config | `configs/sonars/popoto_8.yaml`, `configs/builds/*.yaml` `boards:` |
| Synchronisation reference | simulated signal and tested estimator; no generator, lines or summing circuit | `python/gpusonar/sim/receiver.py` `add_reference_signal`, `python/gpusonar/sync.py`, `libs/live/include/sonar/live/sync.hpp` |
| Ping trigger | a field of the block header (`tx_sample`) and of the WAV sidecar (`pings.times`); no hardware | `python/gpusonar/sources/flank_stream.py`, `docs/RECORD_FORMAT.md` "WAV sidecar" |
| Board to host, files | software, tested on synthetic WAV | `python/gpusonar/sources/wav.py`, `wav_watch.py`; `tests/python/test_sources.py`, `test_wav_watch.py` |
| Board to host, UDP | receiver in both engines, tested against the emulator; **the sender on the boards does not exist** | `flank_stream.py` (`FlankUdpSource`, `PingAssembler`, `FlankBoardEmulator`), `libs/live/src/udp_source.cpp`; `tests/python/test_flank_stream.py`, `test_hsb_receive.py`, `test_live_cpp.py` |
| Board to host, Sensor Bridge | receive side as a Holoscan application of Sensor Bridge's `LinuxReceiverOp`; the board side is Sensor Bridge's emulator | `python/gpusonar/sources/hsb.py`, `tools/sonar_live_hsb.py`, `tools/build_hsb.sh`; `tests/python/test_hsb.py` |
| Navigation | the chain's datagram and a generic adapter, tested; the unit's mapping is a template | `python/gpusonar/live.py` `NavListener`, `libs/live/include/sonar/live/udp_source.hpp` `Navigation`, `python/gpusonar/navadapter.py`, `configs/nav/` |
| Recording, chain, report | software, both engines, tested on simulated pings | `python/gpusonar/live.py`, `libs/live`, `apps/sonar_live.cpp` |
| GPU | CUDA backend, run on rented x86_64 machines (T4, L4, A10G, A100); no embedded GPU | `docs/STATUS.md` "Where the code has run" |
| FLS and SAS capture (ultrasound reference rig) | a source driving the reference's native runtime with its simulated hardware; no rig run | `python/gpusonar/sources/nvus_scanner.py`, `nvus.py`; `tests/python/test_nvus_scanner.py`, `test_nvus_adapter.py`; `docs/HOLOSCAN_NOTES.md` section 9.1 |

The repository's two existing pictures of the same path:

![Deployment of the long-range chain](../architecture/deployment.png)

What to look at: the two routes from the boards to the host (files, or blocks over UDP) and the grey boxes,
which are the interfaces not confirmed. It shows the four-board, one-row case.

![System block diagram](../design/system.png)

What to look at: one record format between every source and every stage, for all three sonar modes
(`tools/design_report.py` draws it).

## 3. The assumptions register

Every hardware assumption the software makes. "If wrong" says what changes; "confirm by" is a measurement or a
document. Keys are given as `file: key`; the six builds inherit the Popoto values from
`configs/sonars/popoto_8.yaml` through `base:` unless their spec says otherwise, and `unconfirmed` flags add up
through `base:` (D-127). Build spec fields are in `configs/builds/<build>.yaml`; the generated sonar file is
`configs/sonars/<name>.yaml` (names in section 4).

### A. Array geometry

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 32 hydrophones a row | confirmed (the owner: "Keep at 32") | `configs/builds/modules/long_4p8m.yaml`, `testauv_short.yaml`: `array.count` (in `confirmed`) | `sonar.SonarModel` element positions; `make_record` `geometry/rx_lever_arm`; `buildspec.board_table` | every steering vector, the channel count of the stream | the array drawing |
| A2 | Long row: pitch 0.15 m, 31 gaps = 4.65 m between end hydrophones; half a wavelength at 5 kHz, 0.60 at 6 kHz | ours (`tools/popoto_range_study.py`); flagged `unconfirmed: array.pitch` | `modules/long_4p8m.yaml: array.pitch_m`; `configs/sonars/popoto_long_range.yaml: array.pitch` | beamforming (`libs/live` backprojection map), `buildspec.describe` (beam 3.2°, grating-lobe-free steering ±42°) | bearing scales with the pitch error; beyond ±42° at 6 kHz a grating lobe is in view (section 1, item 14) | survey of the built row; in-water calibration `calibrate.estimate_channel_errors` (writes `calibration/position_offset`) |
| A3 | Short row (test AUV): pitch 0.09 m, 2.79 m | ours; exists only because of that vehicle's span (the owner: "probably like 2-3 span"; 3 m taken); `platform.span_m`, `platform.height_m` unconfirmed | `modules/testauv_short.yaml: array.pitch_m`; `configs/builds/popoto_testauv_1x32.yaml: platform` | as A2; beam 5.3°; row gain against sea noise 12.9 dB, not 15.1 | reach and beam of build 1 | the vehicle's drawing |
| A4 | Row heights: two rows at −0.75, +0.75 m; three at −0.75, −0.20, +0.75 m (outer rows 1.5 m apart), all in one plane (`out: 0`) | ours, from the owner's working value ("the vertical spacing is maybe a 1.5"); flagged `unconfirmed` (`array.layouts.*.rows`, `platform.row_baseline_m`) | build spec `array.heights_m`, `array.out_m`; sonar file `array.layouts.<two_rows or three_rows>.rows` | `python/gpusonar/elevation.py`, `libs/live/include/sonar/live/elevation.hpp` | elevation scales with 1/baseline; repeats move; 1 mm of one row out of plane is 0.038° (`buildspec.describe` `deg_per_mm_out`) | survey; row-offset calibration with sources at known depths, `estimate_channel_errors(..., planar=False)` (`tests/python/test_elevation.py::test_calibration_finds_a_row_mounted_out_of_place_and_removes_the_elevation_bias`) |
| A5 | The face is 9 m × 2 m, flat and vertical; rows stay inside 7 m of it | 9 × 2 m confirmed (the owner); 7 m a working value, unconfirmed (`platform.usable_span_m`) | `configs/builds/popoto_face_*.yaml: platform` | the validator and the diagrams only; no processing reads it | margins, projector room | the owner; the general arrangement drawing |
| A6 | Static frame 5.4 m × 1.6 m, hung at 10 m | ours, placeholders ("NOT given by the owner") | `configs/builds/popoto_static_*.yaml: platform`, `navigation.static_pose` | the typed-in pose (`nav.static`) | the pose of every record of builds 2 and 3 | S-5 |
| A7 | Channel order: channel 0 is the aft-most hydrophone of the lowest row; channels run forward along a row, rows lowest first; the array looks to starboard | ours | sonar file `array.axis`, `array.boresight`; build spec `array.look`, `array.wiring: row_by_row`; deployment `chain.look` | `SonarModel` positions; `metadata/channel_element`; the bearing sign in the report | bearings mirrored about broadside (`chain.look`), or beams that do not form (order) | a tone into one input at a time; a known target (section 7, steps 4 and 14) |
| A8 | Hydrophones are omnidirectional, no element pattern | ours | no `element_width` or `fov` in the Popoto files | simulator, link budget | vertical and horizontal response, row gain | the hydrophone's datasheet pattern |
| A9 | FLS and SAS arrays (section 4.7): element counts, pitches and element sizes | ours, design values; every file lists `array` under `unconfirmed` | `configs/sonars/fls_*.yaml`, `sas_*.yaml`: `array` | the same code paths; `docs/design/derived.json` | resolution, field of view, grating lobes | an array design that does not exist yet |

### B. Band and waveform

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | Band 4 to 6 kHz, centre 5 kHz | ours (D-49; `docs/DESIGN.md` Sec. 5: absorption above, noise and array length below). The board is specified for 10 to 100 kHz per the plan (via secondary): **unconfirmed that the inputs work here** (audit G-5) | `configs/sonars/popoto_long_range.yaml: transmit.waveform.f_start, f_stop`; build spec `projector.band_hz` | simulator, pulse compression, the decimation plan (`libs/live/include/sonar/live/decimate.hpp`: factor 17, 6023.5 Hz), `sync.alignment_tolerance`, the noise level of the budget | another band changes the pitch, the projector, the reference's place in the spectrum; the software follows the file | the board maker's statement on gain and noise at 4 to 6 kHz; a tone sweep into an input |
| B2 | The face: a hyperbolic sweep of 2 s (`type: hfm`, `WaveformType::Hfm = 4` in schema `1.1.0` since D-283; `{type: sampled, source: hfm}` in D-262; build spec `projector.waveform.type: hfm`; the owner's decision D-256; a 1 s linear sweep before). Linear FM sweep, Tukey taper `window_alpha: 0.1`, 0.1 s on the test AUV and the static frame; 4 s linear on the sea-state-5 placeholder | ours; `transmit.waveform.duration` is flagged unconfirmed | sonar file `transmit.waveform.type, duration, window_alpha`; build spec `projector.waveform` | analytic pulse synthesis and replica (`WaveformType::Hfm`, empty `replica` dataset); blind range c T / 2 = 1500 m (face) or 75 m; processing gain 10 log BT; raw range-Doppler coupling `f_stop T / B = 6 m` per m/s on the face, corrected from ownship nav + fitted track velocity by default (`range_doppler: full`, D-283; no single-ping range rate) | 3 dB of budget per factor of two in length; the blind range | what the amplifier and projector can sustain (longest pulse at full drive); the projector's response across 4-6 kHz |
| B3 | Earlier stage files: `popoto_8` 20 to 35 kHz, 0.5 s, 190 dB; `popoto_8_low` 6 to 10 kHz, 175 dB; `flank_32` 6 to 10 kHz, 1 s, 200 dB | the 20 to 35 kHz, 190 dB transmit: via secondary (the plan quoting the board's specification with its PMT-28 transducer); the rest ours, flagged | those files' `transmit.waveform` | tests and older scenarios use them as fixtures | nothing in the six builds | not needed unless those stages are built |

### C. Converter and front end

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | Sample rate 102.4 kHz per channel | **unconfirmed** ("ADC sample rate" is one of the plan's questions for the maker) | `configs/sonars/popoto_8.yaml: receive.sample_rate`; build spec `boards.sample_rate_hz` | record `sample_rate`; `PingAssembler` window length; `transmit.time_ns` (section 6.4); the decimation plan; data rates and storage (`buildspec.describe`) | every count and rate. Below about 100 kHz the 38 to 48 kHz reference no longer fits under Nyquist and must move | a tone of known frequency into every input; the recording's header (`docs/REFERENCE_DESIGN.md` step 7) |
| C2 | 24-bit signed samples; 3 bytes a sample on the wire, little-endian | **unconfirmed** | `popoto_8.yaml: receive.adc_bits`; deployment `source.sample_bytes` (default 3; `stream_sample_bytes` for `build/bin/sonar_live`). The word length is not in the block header (S-13) | `flank_stream.decode_block`, `full_scale_counts`; `sim/receiver.py` `quantise`; recordings store int32 | the stream decodes to garbage if the two ends disagree; dynamic range | the interface document; a capture of a known tone |
| C3 | All eight inputs of a board are sampled on the same instant | **unconfirmed**; a flag only (`receive.simultaneous_sampling` in the `unconfirmed` list): no code reads a per-channel skew | `popoto_8.yaml: unconfirmed`; build spec `boards.simultaneous` | the simulator and the chain assume zero skew inside a board | a multiplexed converter adds a fixed delay per input: a phase ramp across each board's eight hydrophones | one tone into all eight inputs; the phase between channels. A fixed skew can go into `calibration/delay` |
| C4 | Full scale: 37 mV peak to peak at the input, read as 18.5 mV peak at the connector, × 43 dB = 2.61 V at the ADC | 37 mVpp via secondary (the plan quoting the PMM6081 interface document); that it is referred to the connector is ours | `popoto_8.yaml: receive.adc_full_scale`; build spec `boards.input_full_scale_vpp`, `adc_full_scale_v` | `sim/receiver.py` `apply_adc`; record `metadata/adc_full_scale`; the validator's clipping warning; `sync` clip level; every overload figure. Full-scale pressure 173.3 dB re 1 µPa with C7 | all overload figures and the clipping checks move dB for dB | a calibrated voltage at an input |
| C5 | Input gain 43 dB, fixed | via secondary (the plan quoting the interface document) | `popoto_8.yaml: receive.gain_db`; build spec `boards.gain_db` | simulated levels; record `metadata/hardware_gain_db` | absolute levels; the noise budget | as C4 |
| C6 | AC coupling corner 100 Hz (10 Hz has also been quoted) | via secondary; unconfirmed which | build spec `boards.highpass_hz`; sonar file `hardware.boards.highpass_hz` (description only, not simulated) | only the overload model when asked (`receive.overload.highpass_corner_hz`) | how long a clipped burst holds an input off (D-125) | the interface document; step response of an input |
| C7 | Hydrophone sensitivity −208 dB re 1 V/µPa | **unconfirmed** (the plan's figure for its calibration hydrophone, used for all) | `popoto_8.yaml: receive.sensitivity_db`; `modules/*.yaml: hydrophone.sensitivity_db` | simulated volts; `sonar_equation.noise_rms_volts`; full-scale pressure; overload | a hydrophone 10 dB less sensitive overloads 10 dB less and needs 10 dB quieter inputs | the chosen hydrophone's calibration; a comparison against the reference hydrophone in water |
| C8 | The hydrophone's and the input's own noise is below the sea's: 51 dB re 1 µPa²/Hz at 5 kHz in 5 m/s of wind, which is 15 nV/√Hz at the board input with C7 (4.0 nV/√Hz in a calm sea) | ours (`docs/design/popoto_parts.md`, "Array hydrophones"); no value in any file (`hydrophone.noise_db` is null) | none | the link budget is noise-limited by the sea (`buildspec.budget`, `sim/noise.py`) | every margin falls by the excess | a quiet recording's spectrum (`tools/fit_noise.py`), inputs terminated and then wet |
| C9 | No gain switching or time-varying gain on the Popoto inputs | unknown (`boards.gain_switchable` unset; the plan lists gain options among its questions) | build spec `boards.gain_switchable`; record `metadata/tvg_time`, `tvg_gain_db` carry a ramp if one exists | conditioning divides out a reported ramp | with a switch, 22 dB less gain during the transmit removes the face's overload | the interface document |
| C10 | The inputs survive the direct sound and recover in a known time | **unknown**: `projector.blanking_after_s: 0.05` on the four face builds (`popoto_face_{1,2,3}x32`, `_ss5`) is an `unconfirmed` placeholder (Q74, D-293); `null` on the static and test-AUV builds; `boards.overload_damage_vpp` unset | build spec; deployment `chain.blanking: {recovery_s, taper_s, mode}` | `python/gpusonar/live.py` (`blanking_options`; `core.live_blank_interval` in `libs/live`); minimum range c (pulse + recovery + taper) / 2 | 0.75 m of blind range per millisecond; a clipped first reference burst flags the board (`sync.flagged`) | bench: recovery against overload level (0, +10, +20, +30 dB, a burst as long as the pulse); the maker's absolute maximum ratings |
| C11 | FLS and SAS converters: 0.5 to 3 MHz, 12 or 16 bits, 1.0 V full scale, −190 dB re 1 V/µPa, 20 dB gain, analogue gain ramps of 80 to 90 dB on `fls_300k` and `fls_750k` | ours, placeholders; `receive` under `unconfirmed` in every file | `configs/sonars/fls_*.yaml`, `sas_*.yaml`: `receive` | simulator; `docs/design/derived.json` (1.0 to 3.1 Gbit/s raw) | everything about those front ends | a front-end design |
| C12 | Ultrasound reference rig: 64 receive channels, 12-bit, 50 MSPS, 128 elements taken as two halves of 64 | confirmed in the reference's source (`docs/HOLOSCAN_NOTES.md` section 1, "Confirmed as briefed") | `configs/sonars/l12_5d.yaml`, `p4_2v.yaml` (`adc_full_scale: 1.0` is a unit, not a voltage) | `sources/nvus.py`, `nvus_scanner.py` | the frame decoder | a rig run; none has been made |

### D. Projector and transmit

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | One projector, separate from the array, a point source with no beam pattern | ours; the projector is named (the owner, 2026-12-03): one Neptune T170 ring (`projector.model: Neptune T170` on `popoto_face_{1,2,3}x32`; `null` on the static and test-AUV builds), and on the sea-state-5 alternate a vertical stack of two (`2 x Neptune T170 (vertical stack)`, replacing the superseded `Massa TR-1075D` pair; `unconfirmed`); on the 3 x 40 alternate one ring (`popoto_face_3x40`, `_8k`), two (`_2ring`, `_ss5`) or four (`4 x Neptune T170 (vertical stack)`, `_4ring`; four rings lose 0.4-1.1 dB at 5 deg and 1.7-4.7 dB at 10 deg of elevation over 5-8 kHz, D-320, not modelled), simulated as this one point source at its stated level in every direction (the stack's elevation loss, under 0.1 dB within 5 deg of horizontal, is not modelled) | sonar file `transmit` (a point at `transmit.lever_arm`); build spec `projector` | simulator; direct sound (an omnidirectional source is the pessimistic case, D-125) | a directional source lowers the electrical power and may lower the direct sound | `docs/design/projector_selection.md`; the chosen part's beam pattern |
| D2 | Source level 197 dB re 1 µPa at 1 m, rms | ours: a requirement from the 12 km budget (D-49), stated as rms (D-102). Since D-247 the transmitter is specified by energy and chosen for the sea state: by the model, for a point target, the 1 s 197 dB shipped until D-262 held 12 km at the illustrative deep site only up to sea state 3 (measured, it did not hold the resolved hull or the moving ship there, D-260); the 2 s hyperbolic sweep at 197 dB in the files since D-262 (D-256) holds every target there at sea state 3 measured, thinly (+1.28 / +0.73 dB on the resolved hulls, one seed), not at sea state 4; 203, 206 and 212 dB re 1 uPa^2 s at 1 m a ping for sea states 4, 5 and 6 with the bubble law, with the projectors that give each option (or none) in `docs/design/popoto_trade_study.md` section 0 (via secondary: the sheets as read in `projector_selection.md`). A hyperbolic sweep's 1 / f^2 spectrum needs the projector's response across 4-6 kHz, not known (`STATUS.md` question 61) | `popoto_long_range.yaml: transmit.waveform.source_level_db_rms`; build spec `projector.source_level_db_rms`; a typed copy in each face deployment file, `chain.coverage.budget.source_level_db` | `sonar.peak_pressure_at_1m` (the only place the √2 is applied); `buildspec.budget`; the coverage picture. A record stores the peak level, 200.01 (`docs/RECORD_FORMAT.md`) | margin moves dB for dB; 417 W acoustic if omnidirectional | the reference hydrophone at a measured distance |
| D3 | Projector position, body frame [along, starboard, down] from the array's centre: face builds (3 x 32 and 3 x 40) [0, 0, 1.0] m, the bottom centre of the face, 0.25 m below the lowest row (D-321; [4.0, 0, 0] before); static frame [0, 0, 1.0]; test AUV [0, 0, 0.3]; the base file [0, 0, 1.5] | face: the owner's statement ("projector is at the bottom centre of the face"), the exact offset unconfirmed; the others ours, placeholders | sonar file `transmit.lever_arm`; build spec `projector.position_m` | record `geometry/tx_lever_arm`; the backprojection and the elevation search hold the true path projector to target to hydrophone | range and elevation biased by the position error; the direct-sound level; the multipath bias on depth (`docs/DESIGN.md`, "Position and the multipath depth bias") | a tape; the direct arrival's delay per hydrophone (section 7, step 9) |
| D4 | Amplifier, matching, energy storage, duty (2 s every 18.9 s, 10.6 %, since D-262, on the one-, two- and four-ring 2 s builds; 4 s every 20.9 s, 19.1 %, on the two-ring sea-state-5 builds; 1 s every 17.9 s, 5.6 %, before). The T170's rating is 10 % duty (via secondary): 10.6 % is just over it, 19.1 % nearly twice it | not chosen for one, two or four rings; duty is arithmetic on the files | build spec `projector.amplifier: null` | nothing in software | power design | the projector's efficiency and impedance |
| D5 | FLS and SAS source levels 210 and 215 dB | ours, design values | `configs/sonars/fls_120k.yaml`, `fls_170k.yaml`, `fls_330k.yaml`, `sas_minsas120.yaml`: `transmit.waveform.source_level_db_rms` | `docs/DESIGN.md` Sec. 5 | the range at which the SNR holds | a projector design |

### E. Ping timing and receive windows

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | Receive window: 75 to 2000 m (test AUV), 75 to 3000 m (static), 1500 to 12700 m (face, since D-262; 750 m with the 1 s pulse); it opens at the pulse's blind range | ours ("a choice made here, not the owner's"); flagged `unconfirmed: receive.window` | sonar file `receive.window.range`; build spec `operation.range_m` | `PingAssembler` (window start and length in samples), the detector's false-alarm budget, storage | ping interval, samples a ping, recording size | S-11 |
| E2 | Shortest ping interval 2 R / c + T: 2.77 s, 4.10 s, 18.93 s (17.93 s with the 1 s pulse). Nothing in the software schedules pings | arithmetic (`buildspec.describe` `ping_interval_s`) | derived; deployment `source.timeout` follows from it | idle timeout; the tracker takes time from the records | overlapping pings give the earlier one up (`PingAssembler`) | the trigger's design (VA-5) |
| E3 | Nominal sound speed 1500 m/s | ours | sonar file `nominal_sound_speed`; build spec `sound_speed.nominal_m_s` | window in samples, range scale when no measured value arrives | ranges scale with the error | the platform's sensor |
| E4 | Blanking after the pulse: none configured in the shipped deployment files | open: follows C10 | `chain.blanking` (absent) | the same code as C10; the report's `blanking.min_range_m` | the first usable range | C10 |

### F. Boards, synchronisation, clocks

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| F1 | Board: Popoto PMM6081, 8 single-ended inputs | via secondary (the plan quoting the interface document); `model`, `inputs` listed `confirmed` in the specs | build spec `boards.model, inputs`; `configs/sonars/popoto_array.yaml: receive.board_size` | `buildspec.board_table`; record `metadata/boards`, `channel_board` | board count and harness | the board in hand |
| F2 | Board count 4, 8, 12 (one, two, three rows), wired row by row: board b carries channels 8b to 8b+7; boards 0 to 3 the lowest row | ours (the owner: "Probably row by row"). The plan advises against more than two batched boards | build spec `array.wiring`; `_clocks` sonar file `receive.boards[].first, count` | `sync.py` works per board; a dead board takes 8 of one row's 32 | with interleaved wiring (`array.interleave`) rows share a board's clock and the between-row clock term goes | the wiring list; how the host tells boards apart (VA-3) |
| F3 | Every board runs on its own free-running sample clock: within ±25 ppm, started within 0.3 ms of the others, 20 ns rms jitter. Per-board streams (D-184) are aligned by their capture starts, so those must agree with true time to about 0.8 ms; their rates go in `source.boards.clock_ppm` (D-185, default 0, unconfirmed) | "own sample clock" via secondary (the plan); the three numbers are ours, placeholders for the simulated boards | build spec `boards.clock_tolerance_ppm`, `clock_offset_max_s`, `jitter_rms_s`, `clocks`; `configs/sonars/*_clocks.yaml: receive.boards[]` (the simulator's truth) | the simulator; the estimator's search (`sync.SEARCH_TIME` 2 ms either side of the expected burst) | a start offset beyond the search loses the burst; a larger drift is still estimated from the two bursts | the report's `sync.offsets_us`, `drift_ppm` over an hour; the run's `clock` estimate (`source.clock`) |
| F4 | Synchronisation as built in the six builds (`popoto_4x8` scheme): one electrical chirp burst, 38 to 48 kHz, 4 ms, 2 mV peak at the ADC (14 µV at the input), wired to every board and **summed into its first hydrophone input**, sent 5 ms after the window opens and 10 ms before it closes | ours (D-32); flagged `unconfirmed` (`receive.reference`, `chain.sync`). The hardware is not designed | `configs/sonars/popoto_4x8.yaml`, `*_clocks.yaml: receive.reference`; deployment `chain.sync.reference` | `sync.estimate_clocks_reference`, `resample_boards`; C++ `libs/live` sync; with decimation the bursts are kept raw (D-129) | no summing circuit means the plan's scheme (F5) and 5 boards a row; unequal line delays read as clock offsets | section 7, step 8 |
| F5 | The plan's wiring (`popoto_4x7`): the reference on a dedicated input of every board (channels 7, 15, 23, 31), 22 to 32 kHz, 0.5 V, leaving 28 hydrophones on four boards | the scheme via secondary (the plan); the burst's parameters ours | `configs/sonars/popoto_4x7.yaml: receive.reference` (`dedicated: true`), `receive.boards[].reference_channel` | `sync.drop_reference_channels`; `tests/python/test_calibration_sync.py::test_dedicated_reference_inputs_leave_28_hydrophones` | not used by the six builds; kept as the fallback | VA-6 |
| F6 | Agreement needed: 8.33 µs within a row (a twentieth of a period at 6 kHz); 0.87 µs between rows for 0.05° of elevation (0.057° per µs at 1.5 m) | ours (`sync.alignment_tolerance`; `buildspec.describe` `clock_us_for_error = baseline × sin(0.05°) / c`) | `sync.reference.tolerance_us` overrides the first; build spec `sync.elevation_error_deg` sets the second | the report's `sync.ok`; the self-test's 1 µs limit | 8.3 µs between rows would be 0.48° (100 m of depth at 12 km) | section 7, step 8 |
| F7 | Other timing sources exist as code: a 1PPS edge per board, and the projector's direct arrival | 1PPS input via secondary (the plan: "1PPS input, battery-backed clock"); both estimators ours, tested | `sync.estimate_clocks_pps`, `estimate_clocks_direct_path`; record `metadata/boards` column 3 (sample index of the 1PPS edge) | `sync.synchronise(method=...)` | fallbacks if the reference cannot be wired | whether the boards record the 1PPS edge to the sample |
| F8 | The transmit instant is in the sample stream: each block names the sample index of the latest transmit and its ping index | ours (the block format); **no hardware provides it** | `flank_stream.py` header fields `tx_sample`, `ping index`; sidecar `pings.times` | `PingAssembler` opens a window at each transmit | without it the stream cannot be cut into pings | VA-5; a trigger line recorded on an input is the simplest check |
| F9 | Capture start is a UTC time in nanoseconds ("PTP time when the board has it"), on the clock navigation uses | ours, assumed (`docs/DEPLOYMENT.md`, "Clock") | block header offset 36; sidecar `recording_start_ns` | `transmit.time_ns` = capture start + `tx_sample` / (sample rate × (1 + `clock_ppm` × 1e-6)), in both engines (`flank_stream.PingAssembler._record`, `libs/live/src/udp_source.cpp`); `clock_ppm` 0 by default (D-185) | section 6.4 | VA-4, VA-11 |

### G. Navigation

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| G1 | The vehicle's unit is a SPRINT-Nav (inertial navigation with a Doppler velocity log); the test AUV's unit is not named; the static frame has none | the unit: confirmed (stated by the owner); its figures: none seen | build spec `navigation.unit` (in `confirmed` on the face builds) | names only | nothing until its format is known | S-6 |
| G2 | The chain receives one JSON datagram per fix on UDP 5702 (section 6.5); the unit's own message is converted by `tools/nav_adapter.py` | the datagram ours; the unit's format **unknown** (`configs/nav/sprintnav_template.yaml`: every entry `FILL_IN`, all `unconfirmed`) | deployment `nav.port`; `configs/nav/<unit>.yaml` | `live.NavListener`, C++ `Navigation` | no pose: pings are processed where the record says and counted in `pings_without_nav` | the interface document; a short real log (VA-10) |
| G3 | Attitude at 5 to 10 Hz is enough; fixes are kept 120 s | ours: linear interpolation of a roll of amplitude A, frequency f, sampled every dt is wrong by at most A (2π f dt)² / 8 (`docs/design/popoto_stage2.json`, `navigation.attitude_interpolation_error_deg`: ±5°, 8 s period: 0.39° at 1 Hz, 0.015° at 5 Hz) | mapping `output.rate_hz`; `nav.keep_s` | `attitude_time: arrival` uses the samples around each echo's arrival (up to 17 s after the ping) | elevation error of the size above | the unit's output rate |
| G4 | Frames: position north, east, down in metres; attitude roll, pitch, yaw in radians, rotation z-y-x from NED to the body's forward, starboard, down axes (ASASIN Eq. 2); velocity over ground, NED | ours (`docs/RECORD_FORMAT.md`, "Conventions") | the adapter mapping: `position.frame`, `attitude.order, signs, world, body`, `velocity.frame` | `navadapter.Mapping.convert` | a sign or axis error shows as tracks that move with ownship, or mirrored bearings | `tests/python/test_nav_adapter.py` on a fixture in the unit's exact format; a turn and a roll on the bench |
| G5 | Roll accuracy 0.2° (vehicle), 1.0° (frame without a tilt sensor) | ours, placeholders; flagged `unconfirmed` | deployment `chain.elevation.roll_sigma_deg`; build spec `navigation.roll_sigma_deg` | every elevation and depth sigma | roll is elevation error one for one: 0.2° is 3.5 m of depth at 1 km, 42 m at 12 km (`docs/DESIGN.md`) | the unit's datasheet; a source at known depth, level and rolled |
| G6 | Attitude drifts 0.5°/s when no sample covers an echo's arrival | ours, placeholder | `chain.elevation.attitude_rate_sigma_deg_s` | the sigma added per second beyond the attitude samples | the stated sigma | logged attitude rates |
| G7 | The navigation unit sits at the array's reference point, in the array's axes: lever arm [0, 0, 0] m, mounting rotation [0, 0, 0]° | **unconfirmed, zero until surveyed** (D-167) | `nav.lever_arm_m: [0.0, 0.0, 0.0]` and `nav.mount_rpy_deg: [0.0, 0.0, 0.0]` in `configs/deploy/popoto_vehicle.yaml` and, since D-293 (`sonar-vjq`), in every generated Popoto deployment file, each listing both keys under `unconfirmed`; `nav_lever_arm_m`, `nav_mount_rpy_deg` for `build/bin/sonar_live` | `live.nav_to_array`, C++ `Navigation::push`: position + R · lever arm, attitude composed with the mounting rotation; since D-291 the velocity takes ω × lever arm when attitude rates are given (`sonar-0ca`; `live._lever_velocity_ned`, `libs/live/src/udp_source.cpp` `lever_velocity_ned`) | the whole lever arm in the array's position; the whole misalignment in every bearing and elevation. In the test without the offset, ownship is about 2.5 m off and a depth reads 28.5 m for 48.0 m | the survey (VA-14); `tests/python/test_nav_lever_arm.py` |
| G8 | Time stamps of the fixes are accurate against the boards' time | **unknown** (`navigation.timestamp_sigma_s` unset in every spec) | build spec; mapping `time.offset_s` (epoch and known latency) | the pose interpolated to `transmit.time_ns` | at a roll rate of 2°/s a 0.1 s error is 0.2° (arithmetic) | the unit's interface document; section 7, step 10 |

### H. Sound speed and water depth

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | The platform measures the local sound speed and sends it in the navigation datagram; the sensor sits at the navigation unit | the owner states the vehicle measures it; the sensor, its place and accuracy unknown (`sonar-vjq`). No default accuracy exists (D-129) | datagram `sound_speed`; else `chain.sound_speed`; record `environment/sound_speed` (the local value, D-111) | beamforming and the angle at the array; the profile ladder | bearing and range scale; the `built` rung refuses to work without an accuracy | the sensor's datasheet; a cast |
| H2 | No sound-speed profile along the path: a mean gradient 0.017 /s (isothermal) known to ±0.05 /s | ours, placeholders, flagged; the owner: no long-range profile | deployment `chain.elevation.gradient_per_s`, `gradient_sigma_per_s`; build spec `sound_speed.rung: gradient_prior` | the depth sigma: range² × sigma / 2c (48 m at 1.7 km, 2400 m at 12 km): measured (D-266), with it the rows tell no target of the class from the surface beyond about 2 km | depth in metres beyond a few hundred metres; whether depth tells a submerged target from a ship beyond 2 km | S-9 (a source that needs no dive: `docs/STATUS.md` question 72); an optional dive or cast |
| H3 | Water depth: from the Doppler log's altitude plus depth on the vehicle, typed on the frame; known to 5 m | ours (the owner: "some idea of water depth"); flagged | datagram `altitude`, `bottom_lock`, `water_depth`; `nav.water_depth: {source: altitude}`; `chain.elevation.water_depth`, `water_depth_sigma_m` | the elevation search sector, folding of bottom bounces; two rows need it to choose among their candidates | two rows stay ambiguous; bottom-bounce depths | the echo sounder or chart |

### I. Data link

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| I1 | Samples reach the host as `GSFB` version 1 blocks over UDP (layout in section 6.2), one whole-array stream or one stream per board (D-184) | **ours and provisional**; designed for a flank capture board that does not exist; a contract once boards use it | `python/gpusonar/sources/flank_stream.py` (top of file); `libs/live/src/udp_source.cpp` | `FlankUdpSource`, `PingAssembler` in both engines | path A (files) or C (a native decoder) of `docs/tasks/VEHICLE_ADAPTERS.md` instead | VA-1, VA-9 |
| I2 | The assembler takes one block of **every channel of the array** on one sample counter (a block of another channel count is refused). Boards send one stream each: a per-board block names its board (flag bit 1, id at offset 44) and carries that board's channels on its own counter and capture start; `source.boards` (`stream_boards=1`; every receiver, sonar-bwu) merges them into the whole-array stream by the board → channel map, the capture starts and the configured rates (D-184, D-185) | ours, provisional; the header field waits on the owner | block header `flags` bit 1, offset 44; `source.boards` | `BoardMerger` (both engines) in front of the unchanged `PingAssembler` | the board map is wrong: beams do not form (A7); capture starts off by more than about 0.8 ms: boards not synchronised (`sync: reference burst not found`) | VA-3, VA-4, VA-8 |
| I3 | Block size and rates per build | arithmetic (`flank_stream.block_samples_for`; `docs/handoff/hardware_builds.json` `stream`) | see the table under this one | socket buffer sizing | datagrams over 65,507 bytes are refused by the emulator's sender | a packet capture |
| I4 | Receive socket buffer: the larger of 8 MiB and 0.5 s of the stream; the kernel must allow it | ours | deployment `source.buffer_bytes`; `net.core.rmem_max` on the host | `flank_stream.stream_buffer_bytes`; `libs/live/src/derive.cpp`. The granted size is printed, with a warning when it is less | lost blocks while the chain is busy; a lost block discards its ping | `sysctl net.core.rmem_max`; the run's `dropped_blocks` |
| I5 | No loss is tolerated inside a ping; blocks may arrive out of order by up to 2. With per-board streams a board may lag the others by `source.boards.wait_s` (0.05 s); a span a board did not deliver is dropped (default) or zero-filled (`missing`), counted per board | ours (D-161) | `REORDER_BLOCKS`, `MAX_OPEN_PINGS`, `MAX_HELD_BYTES` in `flank_stream.py`; `kReorderBlocks` in `udp_source.hpp` (not exposed as options: `sonar-thu`) | `PingAssembler` | pings dropped and counted (`dropped_pings`, `lost_samples`) | the counters after a bench run |
| I6 | Ports: samples UDP 5700, navigation UDP 5702, report UDP 5701 to 127.0.0.1 | ours, placeholders | deployment `source.port`, `nav.port`, `output.report_udp`; build spec `network` | the three sockets | nothing but configuration | the vehicle's network plan |
| I7 | The file route: one `.wav` per recording (or per channel) with a YAML sidecar carrying the array, the pings and the board map (section 6.3) | the plan documents "recordstart writes .wav files" (via secondary); the sidecar is ours | `docs/RECORD_FORMAT.md`, "WAV sidecar"; deployment `source: {type: wav_watch, directory}` | `sources/wav.py`, `wav_watch.py` | whether all eight inputs land sample-aligned in one file is a plan question for the maker | a first bench recording (RD-1, RD-2) |
| I8 | Through Sensor Bridge a frame is one `GSFB` block of fixed size, a multiple of 128 bytes; 400 samples by default (38,528 bytes for 32 channels) | ours (`sources/hsb.py` `FRAME_SAMPLES`, `frame_bytes`) | `tools/sonar_live_hsb.py --frame-samples` (the same on both sides) | `hsb.FrameReceiver` | a frame size the data plane cannot carry is refused | run at each build's channel count and rate (D-186): 400-sample frames are 38,528, 76,928 and 115,328 B at 256 a second; frames lost at all three in the container (section 1, item 20); 200-sample frames lost more |

Stream rates per build (bytes per second; `docs/handoff/hardware_builds.json`, `stream`; 3 bytes a sample at 102.4 kHz):

| Build | Channels | Samples only | Block: samples, bytes | Blocks a second | With 128-byte headers | Socket buffer asked |
| --- | --- | --- | --- | --- | --- | --- |
| `popoto_testauv_1x32` | 32 | 9,830,400 | 128, 12,416 | 800 | 9,932,800 | 8,388,608 |
| `popoto_static_2x32` | 64 | 19,660,800 | 64, 12,416 | 1600 | 19,865,600 | 9,830,400 |
| `popoto_static_3x32` | 96 | 29,491,200 | 42, 12,224 | 2438.1 | 29,803,276 | 14,745,600 |
| `popoto_face_1x32` | 32 | 9,830,400 | 128, 12,416 | 800 | 9,932,800 | 8,388,608 |
| `popoto_face_2x32` | 64 | 19,660,800 | 64, 12,416 | 1600 | 19,865,600 | 9,830,400 |
| `popoto_face_3x32` | 96 | 29,491,200 | 42, 12,224 | 2438.1 | 29,803,276 | 14,745,600 |
| `popoto_face_3x32_ss5` (alternate, a placeholder) | 96 | 29,491,200 | 42, 12,224 | 2438.1 | 29,803,276 | 14,745,600 |

### J. Recording

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| J1 | Every raw ping is written before processing, 4 bytes a sample (int32 counts in HDF5): 35 to 666 MB a ping, 45 to 138 GB an hour (section 4) | recording raw is the owner's decision (D-126); sizes are arithmetic (`buildspec.describe`) | build spec `storage.record: raw`; deployment `output.recording` | `libs/io` `RecordWriter`; step 2 of the chain | `decimated` (factor 17) is 5 to 16 GB an hour, and the reference and everything outside the band are gone for good | S-10 |
| J2 | A volume of that size and write rate exists at `/data/sonar` | **unknown** (`storage.capacity_gb` unset); the path is a placeholder | build spec `storage`; deployment `output` | the recorder | the run stops or drops when the volume fills | the computer's specification; a timed write of one ping |

### K. Compute

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| K1 | One row may run on a CPU with the decimate-first stage; two or three rows need a GPU | the owner's decision on measured timings (below) | build spec `compute.option` (`decimate_first_cpu` for one row, `gpu` for stacked rows); the validator warns when a CPU option is slower than the ping interval | deployment `chain.decimate`, `chain.backend` | pings fall behind real time | the table below, repeated on the chosen computer |
| K2 | The computer is "any Linux computer with Python 3 and the built library; a GPU is optional" | ours; **no unit chosen** (`compute.unit: null`) | build spec `compute.unit` | — | — | S-10 |

What is measured, and where (seconds per ping for one, two, three rows of 32):

| Case | Machine | 1 / 2 / 3 rows | File |
| --- | --- | --- | --- |
| Scenario-size pings (15,483 complex samples a channel at baseband, 241 bearings), C++ chain, CUDA, **ideal clocks: no board synchronisation** | NVIDIA L4 on an AMD EPYC 7R13 host, 8 threads, 2026-11-19 | 0.0155 / 0.0282 / 0.0395 | `docs/benchmarks/gpu_benchmark_all_l4.json`, group `live`, "engine cpp, doa map, backprojection" (the benchmark leaves `sync` out; D-190 to D-195 changed only that stage and the receive path, so the file was not re-measured) |
| The Popoto trials' pings with board synchronisation (boards on their own clocks; one row decimates first, as its deployment file does), C++ chain / Python chain, after the first ping, median | NVIDIA L4, 4 OpenMP threads, 2026-11-25 | C++ 0.048 / 0.054 / 0.065; Python 0.084 / 0.18 / 0.25 | D-195 (one row, job 6b076cffb6a90bbe997ea8e8), D-192 (two and three rows, job 6b076087b6a90bbe997e9449); `tools/live_chain_timing.py`. Before D-191 the C++ chain took 1.05 to 1.83 s at two and three rows |
| The same on that host's CPU | 8 threads | 0.151 / 0.306 / 0.455 | the same file, `host_s` |
| The scenes' pings with the Doppler bank (not a rows comparison: `flank_patrol` / `popoto_far_mover` / `popoto_12km`), C++ chain, CUDA, bank off -> `max` -> `cfar`, after the first ping, median | NVIDIA L4, 2026-11-27 | after D-242: 0.115 -> 0.393 -> 0.418 / 0.062 -> 0.349 -> 0.374 / 0.019 -> 0.097 -> 0.108; before it: 0.112 -> 3.558 -> 3.935 / 0.062 -> 2.410 -> 2.766 / 0.019 -> 0.372 -> 0.532 | D-242 (job 6b090cd56c5d61fff1888217), D-241 (job 6b08c9d954072e8b71685cd6); `tools/live_chain_timing.py`; the bank is off by default |
| One full-length raw ping, 0.5 to 13 km at 102.4 kHz, C++ chain, CUDA (ideal clocks: no board synchronisation) | NVIDIA L4, machine loaded (load average 13 to 16) | 0.48 / 1.03 / 1.49 | `docs/design/popoto_stage2.json`, `decimation.timing.cuda.*.chain_full_rate.seconds` |
| The same with the decimate-first stage, CUDA | the same | 0.78 / 1.31 / 1.78 | the same, `chain_decimate_first.seconds` |
| One full-length raw ping, C++ chain, CPU | 4 shared threads, loaded | 13.3 / 25.2 / 53.8 | the same, `decimation.timing.host.*.chain_full_rate.seconds` |
| The same with the decimate-first stage, CPU | the same | 13.1 / 22.9 / 44.2 | the same, `chain_decimate_first.seconds` |
| Jetson (Orin, Thor), DGX Spark, any aarch64 machine | — | **not measured; never built there** | `docs/JETSON.md` ("Untested") |

The ping interval on the face is 18.9 s with the 2 s baseline (17.9 s with the 1 s pulse, when these were timed), so one L4 has a margin of more than ten on a full-length ping. That
figure is one run on a loaded rented machine and says nothing about an embedded GPU: Jetson GPUs run float64
much more slowly than float32 and the kernel does part of its work in float64 (`docs/JETSON.md`, "What to
expect").

### L. Sensor Bridge, Holoscan, FPGA

| # | Assumption, value | Status, source | File and key | Consumed by | If wrong | Confirm by |
| --- | --- | --- | --- | --- | --- | --- |
| L1 | Versions: Holoscan SDK 4.6.0; Sensor Bridge 2.7.0 built against it (emulator, socket receiver, Python bindings). The ultrasound reference pins Sensor Bridge 2.7.0 with Holoscan 4.4.0 and six local patches to the SDK; that build has not been made. Sensor Bridge 3.0.0 needs Holoscan SDK 5 and is not used | versions run: `docs/STATUS.md` "Where the code has run"; the pins: confirmed in the reference's source (`docs/HOLOSCAN_NOTES.md` sections 0, 1) | `tools/build_hsb.sh`; `tools/gpu_job.sh` (`GPUSONAR_HSB=1`, `GPUSONAR_HOLOSCAN_CPP=1`) | `libs/holoscan_ops`, `apps/sonar_live_holoscan.cpp`, `sources/hsb.py` | operator construction and parameters differ between 2.7.0 and 3.0 (`docs/HOLOSCAN_NOTES.md` section 7.2) | which SDK line the target computer supports (HN-1) |
| L2 | **No FPGA code is changed, and none is in this repository.** Any FPGA or board-firmware change needs the owner's approval first | the owner's rule (`docs/HANDOFF.md` section 2); checked: no FPGA source file is tracked; the ultrasound reference's FPGA image is used unchanged (`docs/HOLOSCAN_NOTES.md` section 9) | — | — | — | ask the owner before any such change |
| L3 | The two patches to third-party code are host software only | confirmed (the patch files) | `third_party/patches/holoscan-ultrasound-imaging-24d405e-long-window.patch` (receive window limit in the reference's host C++, D-45); `third_party/patches/hsb-2.7.0-emulator-udp-socket.patch` (the emulator sends through an ordinary UDP socket where raw sockets are refused, opt-in twice, D-79) | `tools/build_nvus_reference.sh`, `tools/build_hsb.sh` | — | — |
| L4 | Receivers by platform: RoCE on ConnectX hosts (DGX Spark, IGX) only; Jetson AGX Orin receives over Linux sockets only; AGX Thor is built without RoCE | confirmed in Sensor Bridge's source and setup guide (`docs/HOLOSCAN_NOTES.md` section 7.3) | — | the flank stream (9.8 to 29.5 MB/s) fits the socket receiver; the 38.4 Gbit/s ultrasound-style capture does not | the choice of computer for FLS and SAS capture | S-25; a run on the hardware |
| L5 | A real board on the Sensor Bridge path must speak its protocol: BOOTP enumeration, the control plane's register reads and writes, RoCE v2 framed data packets, 128-byte end-of-frame metadata, PTP time | confirmed in Sensor Bridge's source (`docs/HOLOSCAN_NOTES.md` section 8, "What a custom capture board would have to supply") | — | `LinuxReceiverOp` | no such board exists; an FPGA with the Sensor Bridge IP or a microcontroller on the emulator's HAL are the two routes named there (HN-12) | a board design; the owner's approval (L2) |
| L6 | Host settings for the socket receiver: `net.core.rmem_max = 31326208`, an isolated receiver core, and the chain's OpenMP threads below the core count | the first two: Sensor Bridge 2.7.0's setup guide (confirmed there); the third ours, measured on L4 and A10G containers (D-162, D-173) | `tools/sonar_live_hsb.py receive --socket-buffer, --receiver-core, --chain-omp-threads` | `hsb.run_receiver` | frames refused by a full socket buffer while the chain runs on a ping; at the Popoto builds' rates, with only the third setting possible in the containers, frames were lost in nearly every run (D-186), at the start of the run (D-187) | the receive statistics (`frames_lost` 0) on the deployed host, at the build's channel count and rate |

## 4. The builds

Twelve build specs under `configs/builds/`: the six stages and the sea-state-5 alternate, 6a, on the **default** 3 x 32 face, and five on the **alternate** 3 x 40 face (section 4.6b, D-322); one software path. Each spec generates its sonar file, a `_clocks`
variant (every board on its own clock, for rehearsals), a deployment file and simulated trials
(`tools/build_from_spec.py`; a test fails if a committed file is not what its spec generates:
`tests/python/test_buildspec.py::test_shipped_specs_are_valid_and_the_committed_files_are_what_they_generate`).
`docs/REFERENCE_DESIGN.md` is the guide to the spec's fields.

**Not committed, generate when needed:** a build's `BUILD.md` (its bring-up checklist with its own tolerances),
`COMMANDS.txt`, `chain.options`, `listen.options`, `parts.md` and `performance.json`:
`tools/build_from_spec.py configs/builds/<build>.yaml --out DIR`, and `--self-test` to run its simulated trials
through both engines. The self-tests are not part of the test suite; all six stage builds passed them, 42 of 42 on
both engines, at D-142 and D-143 with the 1 s sweep (`docs/STATUS.md`, milestone 14). **With the 2 s baseline
(D-262) two failed at D-267 and now pass again out of the box (42 of 42 across all six builds, both engines; D-268, D-280):**
(i) the three-row rehearsal's depth honesty at 1.7 km (28 m, 35 m and none for 60 m true at D-267; D-266 found it the
deployed depth's dishonesty in shallow water, F1, `sonar-4e2h`, **fixed in D-268** `c0ae437c`: `popoto_face_3x32 --self-test`
passes all 7 of 7 trials on both engines, HF jobs `6b0cf93a6c5d61fff19087ee` and `6b0d4ade54072e8b71724a3d`)
and (ii) the one- and two-row "free" range check, which missed its 3 m limit at -3.06 m and -3.31 m with `range_edge_correction: off`
(D-264: the offset depends on the echo's SNR, not on the pulse length) and **now passes by default under D-280**
(`cfar.range_edge_correction: pulse` on `LiveChain`, `sonar-ittr` / `sonar-82nx`: within 0.056 m and 0.059 m of the
Doppler-displaced truth on `popoto_face_1x32` and `popoto_face_2x32`, HF job `6b0d4ade54072e8b71724a3d`); all three face builds' "free" range
checks compare with the truth displaced by the predicted HFM range-Doppler bias. The trials' near target moved from 1000 m to
1700 m, outside the 1.5 km blind range (4000 m outside the 3.0 km blind range of `popoto_face_3x32_ss5`), and
`hardware_builds.json` evaluates `at_range` at that near trial range whenever 1000 m lies inside `blind_range_m`.

Common to the seven staged builds (section 3 has the status of each; the 3 x 40 builds differ as section 4.6b says): Popoto PMM6081 boards of 8 inputs at 102.4 kHz and
24 bits, 43 dB gain, 2.61 V full scale at the ADC; hydrophones at −208 dB re 1 V/µPa; one projector at 197 dB
rms over 4 to 6 kHz (203 dB rms for 4 s on the alternate 6a); the shared synchronisation reference summed into the first input of every board;
recording raw; ports 5700, 5702, 5701. **No hydrophone, projector, amplifier, computer or storage volume is
chosen for any build.**

| Build | Stage | Row module | Sonar file | Deployment file | Platform | Navigation | Compute option |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_testauv_1x32` | 1 | `testauv_short` | `popoto_testauv_1row` | `popoto_testauv_1row` | test AUV hull, 3 m × 0.4 m (placeholders) | unit not named | `decimate_first_cpu` |
| `popoto_static_2x32` | 2 | `long_4p8m` | `popoto_static_2row` | `popoto_static_2row` | frame 5.4 m × 1.6 m at 10 m (placeholders) | typed pose, plumb to 1° assumed | `gpu` |
| `popoto_static_3x32` | 3 | `long_4p8m` | `popoto_static_3row` | `popoto_static_3row` | the same frame | the same | `gpu` |
| `popoto_face_1x32` | 4 | `long_4p8m` | `popoto_face_1row` | `popoto_face_1row` | face 9 m × 2 m (the owner), rows inside 7 m | SPRINT-Nav (the owner) | `decimate_first_cpu` |
| `popoto_face_2x32` | 5 | `long_4p8m` | `popoto_long_range_2row` | `popoto_face_2row` | the same face | the same | `gpu` |
| `popoto_face_3x32` | 6, recommended | `long_4p8m` | `popoto_long_range_3row` | `popoto_vehicle_elevation` | the same face | the same | `gpu` |
| `popoto_face_3x32_ss5` | 6a, the sea-state-5 alternate (D-255); 4 s at 203 dB hyperbolic since D-293 (Q68), its source (two stacked T170 rings since D-320) `unconfirmed` | `long_4p8m` | `popoto_long_range_3row_ss5` | `popoto_vehicle_elevation_ss5` | the same face | the same | `gpu` |
| `popoto_face_3x40` | 6c, the alternate face (D-322), one ring, 197 dB | `long_3p6m` | `popoto_long_range_3x40` | `popoto_vehicle_3x40` | the same face | the same | `gpu` |
| `popoto_face_3x40_2ring` | 6d, alternate, two rings, 203 dB | `long_3p6m` | `popoto_long_range_3x40_2ring` | `popoto_vehicle_3x40_2ring` | the same face | the same | `gpu` |
| `popoto_face_3x40_ss5` | 6e, alternate, two rings, 4 s sea-state-5 waveform | `long_3p6m` | `popoto_long_range_3x40_ss5` | `popoto_vehicle_3x40_ss5` | the same face | the same | `gpu` |
| `popoto_face_3x40_8k` | 6f, alternate, 7-9 kHz, one ring (opt-in) | `long_3p6m` | `popoto_long_range_3x40_8k` | `popoto_vehicle_3x40_8k` | the same face | the same | `gpu` |
| `popoto_face_3x40_4ring` | 6g, alternate, four rings, 210 dB, 5-8 kHz | `long_3p6m` | `popoto_long_range_3x40_4ring` | `popoto_vehicle_3x40_4ring` | the same face | the same | `gpu` |

The alternate (`configs/builds/popoto_face_3x32_ss5.yaml`, opt-in; `hardware_builds.json`) is the full face with only its
transmit energy changed: since D-293 (owner approval Q68), 4.0 s at 203.0 dB re 1 µPa at 1 m rms, hyperbolic sweep (209 dB re
1 µPa² s at 1 m a ping), blind range 3.0 km (the receive window 3.0 to 12.7 km), ping interval 20.9 s (`hardware_builds.json`:
20.933 s), transmit duty 19.1 %. **The source is `unconfirmed`:** the build's comment names a candidate pair of `Massa TR-1075D`
driven in phase (superseded 2026-12-03). Since 2026-12-03 (the owner) it names a vertical stack of two Neptune T170 rings in
phase (`projector.model: 2 x Neptune T170 (vertical stack)`): 203.5 dB at 6 kHz at the 10 % duty rating by the sheet as read
(via secondary), 19.1 % needed, so 203 dB is unconfirmed (constant-power estimate, ours: 195.7 / 199.7 / 200.7 dB at 4 / 5 /
6 kHz); uniform in bearing, down in elevation only (-1.8 / -3.0 / -4.6 dB at 30 deg, 0.15 m spacing unconfirmed); mutual
coupling and a 4 s pulse unconfirmed. The simulator models it as one point source (D1).
**Measured at the deep site at sea state 5** (D-260 `candidate_ss5_hfm4p203`, the same transmission; one seed, 6 pings;
`docs/tasks/doppler_deep12_eval.json`): `closing` 5 of 6 (+1.22 dB), `oblique` 4 of 6 (+0.56 dB), `crossing` 6 of 6
(+4.71 dB), `ship` 6 of 6 (+4.18 dB), `point` 6 of 6 (+5.07 dB): the two resolved hulls thin. **Over five seeds it is thinner**
(D-322, `docs/tasks/face3x40_deep12_eval.json` `3x32_ss5_4s_203`, seeds 61 to 65, projector at the former placeholder [4, 0, 0] in that run): `closing` 21 of 30
(+0.97 dB), `oblique` 19 of 30 (+0.71 dB), and the acceptance (every target on half its pings) fails at seed 62 (oblique 2 of 6).
D-293's "met" was not reworded; the five-seed result is printed beside it (the owner, D-325). **On the deployed chain** (projector at the bottom centre, `cfar.hull_span_m: 100.0`; D-328, `docs/tasks/AUDIT_MEASUREMENTS.md`) the alternate holds every target on every seed 61 to 65 (`closing` 30/30, `oblique` 30/30; without the hull scale 21/30 and 22/30), but gives 45 false detections in 6000 target-free pings (7.5e-3 a ping, over the 1e-3 requirement), so POP-3 reads "partly met" since D-329. Before D-293 the alternate
was 4 s at 200 dB, linear (206 dB a ping), and held neither the closing nor the oblique hull nor the ship (0 of 6 each, D-260).

Two hand-written deployment files also exist: `configs/deploy/popoto_vehicle.yaml` (one row on
`popoto_long_range`, the example the documents use; it carries the commented-out lever-arm keys) and
`popoto_elevation_rehearsal.yaml`.

In every table below: "detector needs" is one row's SNR after the matched filter and an unweighted row
beamformer that the build's own detector needs, its rows added (`buildspec.detection`, D-117); margins and
detection probabilities are for a steady point echo in sea noise at 5 m/s of wind with spherical spreading and
absorption, no reverberation, no surface image. The "design range" is the far end of the build's receive
window. Ship means the +25 dB reference target and small the +5 dB one: both are placeholders
(`configs/builds/targets/reference_classes.yaml`). All numbers: `docs/handoff/hardware_builds.json`.

The parts lines are from `docs/design/popoto_parts.md` (generated by `tools/parts_list.py`), which also quotes
the plan's own words for each part and lists where the plan and the files disagree.

### 4.1 `popoto_testauv_1x32` (stage 1: test AUV, 1 x 32)

**At risk:** The short row is the one exception to the row design. Its span (3 m) and height (0.4 m) are placeholders; the vehicle's navigation unit is not named; the projector sits 0.30 m from the nearest hydrophone: +37 dB over the inputs' full scale.

**For:** The chain on real boards and under way: capture, synchronisation of four boards, the stream, recording, bearing, range, tracks with ownship's motion taken out. No elevation: there is no room for a second row.

Files: `configs/builds/popoto_testauv_1x32.yaml` (spec), `configs/sonars/popoto_testauv_1row.yaml`, `configs/sonars/popoto_testauv_1row_clocks.yaml`, `configs/deploy/popoto_testauv_1row.yaml`; row module `configs/builds/modules/testauv_short.yaml`.

![Hardware diagram of popoto_testauv_1x32](../design/build_testauv_1x32_hardware.png)

What to look at: the face or frame to scale with the rows coloured by capture board and the projector's
placeholder position (unchanged by D-321); below it, the grey boxes, which are parts or interfaces not confirmed; the orange text,
the direct sound against the inputs' full scale.

![Timing diagram of popoto_testauv_1x32](../design/build_testauv_1x32_timing.png)

What to look at: the blind stretch during the pulse, the two synchronisation bursts at the ends of the
receive window (the first one sits right after the direct sound ends), and the data rates on the right.

Both are drawn by `tools/build_diagrams.py` from the sonar and deployment files.

**Parts** (none chosen except the board model): 32 array hydrophones, 2 reference hydrophones, 4 boards, 1 projector and amplifier, 1 reference generator with 4 lines, 32 hydrophone cables (0.5 to 1.9 m, 39 m in all, boards assumed at the array's centre), a network of 4 board ports + 1, 1 computer, 1 storage volume, 1 navigation unit.

**Derived numbers** (`docs/handoff/hardware_builds.json`):

| Quantity | Value |
| --- | --- |
| Hydrophones | 1 x 32 = 32, pitch 0.09 m (0.36 wavelengths at the top of the band), row 2.79 m |
| Boards | 4 of 8 inputs; reference summed into inputs [0, 8, 16, 24] |
| Transmit | 4-6 kHz, 0.1 s, 197 dB re 1 uPa at 1 m rms; projector at [0.0, 0.0, 0.3] m |
| Receive window, ping interval | 75-2000 m; 2.77 s at the shortest; 273,067 samples a channel |
| Beam, range cell | 5.3 deg at broadside; 0.375 m before windowing |
| Ambiguity | no grating lobe within +/-90 deg (the deployment file steers [-60.0, 60.0, 0.5]) |
| Elevation | none (one row) |
| Clock agreement | 8.33 us within a row |
| Data rate | 19.7 Mbit/s a board, 78.6 Mbit/s in all = 9,830,400 bytes/s of samples |
| UDP stream | blocks of 128 samples, 12,416 bytes, 800 a second: 9,932,800 bytes/s with headers; socket buffer asked 8,388,608 bytes |
| Recording | 35 MB a ping; 45.5 GB an hour raw, 5.4 decimated (shipped: raw) |
| Direct sound | 207 dB re 1 uPa at the nearest hydrophone (0.30 m): +37 dB against full scale, +24 dB at the farthest; ends 0.101 s; first usable range 76 m |
| Detector needs (one row's SNR) | 15.3 dB for a detection probability of 0.5 on one ping, 17.0 dB for 0.9 |
| Noise-limited reach | 6.9 km (ship, +25 dB) / 2.6 km (small, +5 dB) |
| At its design range, 2 km | ship: margin +24.8 dB, Pd 1.00; small: margin +4.8 dB, Pd 1.00 |

**Simulated trials:** `popoto_testauv_trial_1row` (raw 102.4 kHz, four boards on their own clocks, the vehicle rolling 2°/s, 30 m of water): boards synchronised to 0.47 µs, the target at 500 m found within 10.2 m and 0.28° (`docs/DESIGN.md`, stage 1).

**Tests that exercise it** (under `tests/python/` unless a path is given): `test_buildspec.py` (spec, generated files, row modules, derived numbers, diagrams), `test_deployment_defaults.py`, `test_decimate.py`, `test_direct_overload.py` and `test_blanking.py` (the `popoto_testauv_direct_overload*` scenarios), `test_elevation.py` (stage layouts), `test_sim.py`, `test_source_level.py`, `test_multipath_depth.py`, `test_basin.py`, `test_baseband_noise.py`, `test_hardcoded.py`. Its self-tests: `tools/build_from_spec.py configs/builds/popoto_testauv_1x32.yaml --out DIR --self-test`.

### 4.2 `popoto_static_2x32` (stage 2: static array, 2 x 32)

**At risk:** Two rows 1.5 m apart cannot tell elevations 11.5° apart; in 100 m of water at 2.6 to 3 km they read the surface or the bed, not the target, and say so with a wide sigma (`docs/STATUS.md`, open item 6). Frame size, hanging depth and tilt are placeholders; with no tilt sensor the frame is assumed plumb to 1°.

**For:** The long row and stacked rows in the water for the first time, off the vehicle: the row module the face will carry, eight boards synchronised between rows, elevation as a list of possible angles and one angle where water depth rules the others out.

Files: `configs/builds/popoto_static_2x32.yaml` (spec), `configs/sonars/popoto_static_2row.yaml`, `configs/sonars/popoto_static_2row_clocks.yaml`, `configs/deploy/popoto_static_2row.yaml`; row module `configs/builds/modules/long_4p8m.yaml`.

![Hardware diagram of popoto_static_2x32](../design/build_static_2x32_hardware.png)

What to look at: the face or frame to scale with the rows coloured by capture board and the projector's
placeholder position (unchanged by D-321); below it, the grey boxes, which are parts or interfaces not confirmed; the orange text,
the direct sound against the inputs' full scale.

![Timing diagram of popoto_static_2x32](../design/build_static_2x32_timing.png)

What to look at: the blind stretch during the pulse, the two synchronisation bursts at the ends of the
receive window (the first one sits right after the direct sound ends), and the data rates on the right.

Both are drawn by `tools/build_diagrams.py` from the sonar and deployment files.

**Parts** (none chosen except the board model): 64 array hydrophones, 2 reference hydrophones, 8 boards, 1 projector and amplifier, 1 reference generator with 8 lines, 64 cables (1.3 to 3.6 m, 157 m in all), 8 board ports + 1, 1 computer, 1 storage volume, a tilt and compass sensor or none.

**Derived numbers** (`docs/handoff/hardware_builds.json`):

| Quantity | Value |
| --- | --- |
| Hydrophones | 2 x 32 = 64, pitch 0.15 m (0.60 wavelengths at the top of the band), row 4.65 m, rows at -0.75, +0.75 m |
| Boards | 8 of 8 inputs; reference summed into inputs [0, 8, 16, 24, 32, 40, 48, 56] |
| Transmit | 4-6 kHz, 0.1 s, 197 dB re 1 uPa at 1 m rms; projector at [0.0, 0.0, 1.0] m |
| Receive window, ping interval | 75-3000 m; 4.10 s at the shortest; 409,600 samples a channel |
| Beam, range cell | 3.2 deg at broadside; 0.375 m before windowing |
| Ambiguity | no grating lobe within +/-42 deg (the deployment file steers [-60.0, 60.0, 0.5]); elevation repeats every 11.5 deg, highest -0.6 dB |
| Elevation | 0.18 deg at 20 dB a row; 0.057 deg per us between rows; 0.038 deg per mm a row stands out |
| Clock agreement | 8.33 us within a row; 0.87 us between rows |
| Data rate | 19.7 Mbit/s a board, 157.3 Mbit/s in all = 19,660,800 bytes/s of samples |
| UDP stream | blocks of 64 samples, 12,416 bytes, 1600 a second: 19,865,600 bytes/s with headers; socket buffer asked 9,830,400 bytes |
| Recording | 105 MB a ping; 92.1 GB an hour raw, 10.8 decimated (shipped: raw) |
| Direct sound | 209 dB re 1 uPa at the nearest hydrophone (0.26 m): +38 dB against full scale, +17 dB at the farthest; ends 0.102 s; first usable range 76 m |
| Detector needs (one row's SNR) | 13.0 dB for a detection probability of 0.5 on one ping, 14.6 dB for 0.9 |
| Noise-limited reach | 8.5 km (ship, +25 dB) / 3.3 km (small, +5 dB) |
| At its design range, 3 km | ship: margin +21.6 dB, Pd 1.00; small: margin +1.6 dB, Pd 0.89 |

**Simulated trials:** `popoto_static_trial_2row` (8 boards on their own clocks, tilted 2°, 100 m of water, target 2.6 km off at 60 m): boards synchronised to 0.49 µs; depth read 14, 13, 17, 17 m, one answer with the water-depth bound: the bias of a shallow channel on two rows (`docs/DESIGN.md`, stages 2 and 3).

**Tests that exercise it** (under `tests/python/` unless a path is given): `test_elevation.py` (the static trials, two rows offering candidates), `test_decimate.py`, `test_deployment_defaults.py`, `test_sim.py`, `test_hardcoded.py`; `test_buildspec.py` for the spec and its generated files. Its self-tests: `tools/build_from_spec.py configs/builds/popoto_static_2x32.yaml --out DIR --self-test`.

### 4.3 `popoto_static_3x32` (stage 3: static array, 3 x 32)

**At risk:** Twelve boards on their own clocks must agree to 0.87 µs between rows; frame and tilt as for build 2. The middle row's height (−0.20 m) is chosen for the lowest repeat (−4.2 dB) at this baseline only.

**For:** The recommended row arrangement, still off the vehicle: one elevation and a depth, a passing target tracked with its depth, listening with elevations.

Files: `configs/builds/popoto_static_3x32.yaml` (spec), `configs/sonars/popoto_static_3row.yaml`, `configs/sonars/popoto_static_3row_clocks.yaml`, `configs/deploy/popoto_static_3row.yaml`; row module `configs/builds/modules/long_4p8m.yaml`.

![Hardware diagram of popoto_static_3x32](../design/build_static_3x32_hardware.png)

What to look at: the face or frame to scale with the rows coloured by capture board and the projector's
placeholder position (unchanged by D-321); below it, the grey boxes, which are parts or interfaces not confirmed; the orange text,
the direct sound against the inputs' full scale.

![Timing diagram of popoto_static_3x32](../design/build_static_3x32_timing.png)

What to look at: the blind stretch during the pulse, the two synchronisation bursts at the ends of the
receive window (the first one sits right after the direct sound ends), and the data rates on the right.

Both are drawn by `tools/build_diagrams.py` from the sonar and deployment files.

**Parts** (none chosen except the board model): 96 array hydrophones, 2 reference hydrophones, 12 boards, 1 projector and amplifier, 1 reference generator with 12 lines, 96 cables (0.8 to 3.6 m, 218 m in all), 12 board ports + 1, 1 computer, 1 storage volume, a tilt and compass sensor or none.

**Derived numbers** (`docs/handoff/hardware_builds.json`):

| Quantity | Value |
| --- | --- |
| Hydrophones | 3 x 32 = 96, pitch 0.15 m (0.60 wavelengths at the top of the band), row 4.65 m, rows at -0.75, -0.20, +0.75 m |
| Boards | 12 of 8 inputs; reference summed into inputs [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88] |
| Transmit | 4-6 kHz, 0.1 s, 197 dB re 1 uPa at 1 m rms; projector at [0.0, 0.0, 1.0] m |
| Receive window, ping interval | 75-3000 m; 4.10 s at the shortest; 409,600 samples a channel |
| Beam, range cell | 3.2 deg at broadside; 0.375 m before windowing |
| Ambiguity | no grating lobe within +/-42 deg (the deployment file steers [-60.0, 60.0, 0.5]); elevation repeats every 11.5 deg, highest -4.2 dB |
| Elevation | 0.18 deg at 20 dB a row; 0.057 deg per us between rows; 0.038 deg per mm a row stands out |
| Clock agreement | 8.33 us within a row; 0.87 us between rows |
| Data rate | 19.7 Mbit/s a board, 235.9 Mbit/s in all = 29,491,200 bytes/s of samples |
| UDP stream | blocks of 42 samples, 12,224 bytes, 2438.1 a second: 29,803,276 bytes/s with headers; socket buffer asked 14,745,600 bytes |
| Recording | 157 MB a ping; 138.1 GB an hour raw, 16.2 decimated (shipped: raw) |
| Direct sound | 209 dB re 1 uPa at the nearest hydrophone (0.26 m): +38 dB against full scale, +17 dB at the farthest; ends 0.102 s; first usable range 76 m |
| Detector needs (one row's SNR) | 11.5 dB for a detection probability of 0.5 on one ping, 13.1 dB for 0.9 |
| Noise-limited reach | 9.0 km (ship, +25 dB) / 3.5 km (small, +5 dB) |
| At its design range, 3 km | ship: margin +23.0 dB, Pd 1.00; small: margin +3.0 dB, Pd 0.99 |

**Simulated trials:** `popoto_static_trial_3row` (12 boards, tilted 2°, 30 m of water, target 150 m off at 18 m): 0.40 µs; depth 17.1 m on four pings. `popoto_static_free`: track depth errors of 0.0 m at 10, 40 and 90 m. `popoto_static_passing`: one mover at 3.0 m/s (`docs/DESIGN.md`).

**Tests that exercise it** (under `tests/python/` unless a path is given): `test_elevation.py` (`test_static_array_reports_depths_in_free_field_and_tracks_a_passing_target`, `test_static_array_hears_the_elevation_of_noise_sources`), `test_decimate.py`, `test_deployment_defaults.py`, `test_refraction_rays.py`, `test_basin.py`, `test_dict_keys.py`, `test_sim.py`, `test_hardcoded.py`, `test_buildspec.py`. Its self-tests: `tools/build_from_spec.py configs/builds/popoto_static_3x32.yaml --out DIR --self-test`.

### 4.4 `popoto_face_1x32` (stage 4: full face, 1 x 32)

**At risk:** Blind inside 1.5 km with the 2 s baseline (D-262; analytic `WaveformType::Hfm = 4` in schema `1.1.0` since D-283). At 12 km one row has +1.4 dB of margin: a detection probability of 0.86 on one ping against the deployed detector (`cal_s350e7` + `tail_span_m: 60.0`, D-360; +1.5 dB, 0.89 under D-349; +1.8 dB, 0.93 before D-349; −1.1 dB, 0.22, with the 1 s sweep); at the far end of its own 12.7 km window −0.1 dB (0.47; +0.1 dB, 0.52 under D-349). **Its self-tests pass 7 of 7 (including `stream`) on both engines directly against true range** (`predicted_range_bias_m: None`, `-0.0156 m` on `free`, L4 job `6b0e04e354072e8b7173bdea`, under D-280 `cfar.range_edge_correction: pulse` default and D-283 `range_doppler: full` default; `sonar-82nx` and `sonar-o6tv` closed). No elevation.

**For:** The face to start with: one long row on the vehicle with the vehicle's navigation and the projector in its place (what the direct sound does); the 12 km detection.

Files: `configs/builds/popoto_face_1x32.yaml` (spec), `configs/sonars/popoto_face_1row.yaml`, `configs/sonars/popoto_face_1row_clocks.yaml`, `configs/deploy/popoto_face_1row.yaml`; row module `configs/builds/modules/long_4p8m.yaml`.

![Hardware diagram of popoto_face_1x32](../design/build_face_1x32_hardware.png)

What to look at: the face or frame to scale with the rows coloured by capture board and the projector's
position (at the bottom centre of the face, [0, 0, 1.0] m, D-321; redrawn 2026-12-03, before which the figure showed the
former placeholder [4, 0, 0]); below it, the grey boxes, which are parts or interfaces not confirmed; the orange text,
the direct sound against the inputs' full scale.

![Timing diagram of popoto_face_1x32](../design/build_face_1x32_timing.png)

What to look at: the blind stretch during the pulse, the two synchronisation bursts at the ends of the
receive window (the first one sits right after the direct sound ends), and the data rates on the right.

Both are drawn by `tools/build_diagrams.py` from the sonar and deployment files.

**Parts** (none chosen except the board model): 32 array hydrophones, 2 reference hydrophones, 4 boards, 1 projector and amplifier, 1 reference generator with 4 lines, 32 cables (0.6 to 2.8 m, 54 m in all), 4 board ports + 1, 1 computer, 1 storage volume, the vehicle's navigation unit.

**Derived numbers** (`docs/handoff/hardware_builds.json`):

| Quantity | Value |
| --- | --- |
| Hydrophones | 1 x 32 = 32, pitch 0.15 m (0.60 wavelengths at the top of the band), row 4.65 m |
| Boards | 4 of 8 inputs; reference summed into inputs [0, 8, 16, 24] |
| Transmit | 4-6 kHz, 2 s, 197 dB re 1 uPa at 1 m rms; projector at [0.0, 0.0, 1.0] m |
| Receive window, ping interval | 1500-12700 m; 18.93 s at the shortest; 1,733,974 samples a channel |
| Beam, range cell | 3.2 deg at broadside; 0.375 m before windowing |
| Ambiguity | no grating lobe within +/-42 deg (the deployment file steers [-60.0, 60.0, 0.5]) |
| Elevation | none (one row) |
| Clock agreement | 8.33 us within a row |
| Data rate | 19.7 Mbit/s a board, 78.6 Mbit/s in all = 9,830,400 bytes/s of samples |
| UDP stream | blocks of 128 samples, 12,416 bytes, 800 a second: 9,932,800 bytes/s with headers; socket buffer asked 8,388,608 bytes |
| Recording | 222 MB a ping; 42.2 GB an hour raw, 5.0 decimated (shipped: raw) |
| Direct sound | 197 dB re 1 uPa at the nearest hydrophone (1.00 m): +27 dB against full scale, +19 dB at the farthest; ends 2.002 s; first usable range 1501 m |
| Detector needs (one row's SNR) | 16.3 dB for a detection probability of 0.5 on one ping, 17.9 dB for 0.9 |
| Noise-limited reach | 12.7 km (ship, +25 dB) / 5.3 km (small, +5 dB) |
| At its design range, 12.7 km | ship: margin -0.1 dB, Pd 0.47; small: margin -20.1 dB, Pd 0.00 |
| At 12 km | ship: one row's SNR 17.6 dB, margin +1.4 dB, Pd 0.86; small: margin -18.6 dB, Pd 0.00 |

**Simulated trials:** `popoto_12km` (the same row as `popoto_long_range`): the ship at 12 km detected on 6 of 6 pings and tracked from ping 3 in 100 m over sand, as a mover at 6.2 m/s (image-source paths) (`docs/design/popoto_12km.json`; regenerated on an L4 under D-251, D-260, D-273 and D-349 (job `6b13f316dccc34da94529b2d`, the deployment file's detector at 2e-4 a ping): the same detections and track ping).

**Tests that exercise it** (under `tests/python/` unless a path is given): `test_buildspec.py`, `test_deployment_defaults.py` (the coverage picture and its site), `test_source_level.py`, `test_sim.py`, `test_hardcoded.py`; the `popoto_12km` scenario in `test_live_cpp.py`, `test_detect.py`, `test_detector.py`, `test_classify.py`, `test_realistic_scenes.py`, `tests/cpp/test_live.cpp`. Its self-tests: `tools/build_from_spec.py configs/builds/popoto_face_1x32.yaml --out DIR --self-test`.

### 4.5 `popoto_face_2x32` (stage 5: full face, 2 x 32)

**At risk:** Two rows are ambiguous in deep water at short range (a list of angles, not a depth). Blind inside 1.5 km with the 2 s baseline (D-262; analytic `WaveformType::Hfm = 4` since D-283). At 12 km the margin is +3.9 dB against the deployed detector (`cal_s350e7` + `tail_span_m: 60.0` + `background: smallest_of`, D-360; +4.1 dB under D-349; +4.4 dB before D-349; +1.4 dB with the 1 s sweep); at the far end of the window +2.5 dB (+2.6 dB under D-349; +2.9 dB before D-349; zero with the 1 s sweep). **Its self-tests pass 7 of 7 (including `stream`) on both engines directly against true range** (`predicted_range_bias_m: None`, `-0.0166 m` on `free`, L4 job `6b0e04e354072e8b7173bdea`, under D-280 `cfar.range_edge_correction: pulse` default and D-283 `range_doppler: full` default; `sonar-82nx` and `sonar-o6tv` closed).

**For:** Elevation on the vehicle where water is shallow against the range: attitude at each echo's arrival, the list of possible elevation angles and the water-depth bound that reduces it to one, under way.

Files: `configs/builds/popoto_face_2x32.yaml` (spec), `configs/sonars/popoto_long_range_2row.yaml`, `configs/sonars/popoto_long_range_2row_clocks.yaml`, `configs/deploy/popoto_face_2row.yaml`; row module `configs/builds/modules/long_4p8m.yaml`.

![Hardware diagram of popoto_face_2x32](../design/build_face_2x32_hardware.png)

What to look at: the face or frame to scale with the rows coloured by capture board and the projector's
position (at the bottom centre of the face, [0, 0, 1.0] m, D-321; redrawn 2026-12-03, before which the figure showed the
former placeholder [4, 0, 0]); below it, the grey boxes, which are parts or interfaces not confirmed; the orange text,
the direct sound against the inputs' full scale.

![Timing diagram of popoto_face_2x32](../design/build_face_2x32_timing.png)

What to look at: the blind stretch during the pulse, the two synchronisation bursts at the ends of the
receive window (the first one sits right after the direct sound ends), and the data rates on the right.

Both are drawn by `tools/build_diagrams.py` from the sonar and deployment files.

**Parts** (none chosen except the board model): 64 array hydrophones, 2 reference hydrophones, 8 boards, 1 projector and amplifier, 1 reference generator with 8 lines, 64 cables (1.3 to 3.6 m, 157 m in all), 8 board ports + 1, 1 computer (GPU), 1 storage volume, the vehicle's navigation unit.

**Derived numbers** (`docs/handoff/hardware_builds.json`):

| Quantity | Value |
| --- | --- |
| Hydrophones | 2 x 32 = 64, pitch 0.15 m (0.60 wavelengths at the top of the band), row 4.65 m, rows at -0.75, +0.75 m |
| Boards | 8 of 8 inputs; reference summed into inputs [0, 8, 16, 24, 32, 40, 48, 56] |
| Transmit | 4-6 kHz, 2 s, 197 dB re 1 uPa at 1 m rms; projector at [0.0, 0.0, 1.0] m |
| Receive window, ping interval | 1500-12700 m; 18.93 s at the shortest; 1,733,974 samples a channel |
| Beam, range cell | 3.2 deg at broadside; 0.375 m before windowing |
| Ambiguity | no grating lobe within +/-42 deg (the deployment file steers [-60.0, 60.0, 0.5]); elevation repeats every 11.5 deg, highest -0.6 dB |
| Elevation | 0.18 deg at 20 dB a row; 0.057 deg per us between rows; 0.038 deg per mm a row stands out |
| Clock agreement | 8.33 us within a row; 0.87 us between rows |
| Data rate | 19.7 Mbit/s a board, 157.3 Mbit/s in all = 19,660,800 bytes/s of samples |
| UDP stream | blocks of 64 samples, 12,416 bytes, 1600 a second: 19,865,600 bytes/s with headers; socket buffer asked 9,830,400 bytes |
| Recording | 444 MB a ping; 84.4 GB an hour raw, 9.9 decimated (shipped: raw) |
| Direct sound | 209 dB re 1 uPa at the nearest hydrophone (0.26 m): +38 dB against full scale, +17 dB at the farthest; ends 2.002 s; first usable range 1501 m |
| Detector needs (one row's SNR) | 13.7 dB for a detection probability of 0.5 on one ping, 15.3 dB for 0.9 |
| Noise-limited reach | 14.0 km (ship, +25 dB) / 6.0 km (small, +5 dB) |
| At its design range, 12.7 km | ship: margin +2.5 dB, Pd 0.98; small: margin -17.5 dB, Pd 0.00 |
| At 12 km | ship: one row's SNR 17.6 dB, margin +3.9 dB, Pd 1.00; small: margin -16.1 dB, Pd 0.00 |

**Simulated trials:** `popoto_face_2row_shallow` (target at 60 m, 3 km): read 33, 33, 33, 33 m with the water-depth bound, two candidates without it. `popoto_12km_2row`: the ship detected on 6 of 6 pings (`docs/DESIGN.md`).

**Tests that exercise it** (under `tests/python/` unless a path is given): `test_elevation.py` (`test_two_rows_on_the_face_offer_candidates_and_three_rows_or_a_bounded_sector_decide`), `test_buildspec.py::test_twelve_km_point_with_stacked_rows_detects_and_tracks_the_ship_on_both_engines`, `test_deployment_defaults.py`, `test_detector_device.py`, `test_oneway_sources.py`, `test_tonal.py`, `test_sim.py`, `test_hardcoded.py`. Its self-tests: `tools/build_from_spec.py configs/builds/popoto_face_2x32.yaml --out DIR --self-test`.

### 4.6 `popoto_face_3x32` (stage 6: full face, 3 x 32)

**At risk:** **Shallow-water depth resolution and long-range gradient uncertainty** (D-266, **dishonesty fixed in D-268** `c0ae437c` and **deep-water timing fixed in D-280** `3c32d61`, `docs/tasks/DEPTH_RANGE.md`): before D-268, in 100 m of water from own depth 30 m the deployed depth was dishonest on 22 of 28 depths at 1 to 2 km (`sonar-4e2h`; a ship 4 m deep at 1.7 km read `95.7 +- 27.4 m`, called submerged 4/4). Since D-268/D-280 it is honest (`0.9 +- 39.3 m`, 0 wrong calls; 60 m at 1 to 2 km honest `submerged`), widening `depth_unresolved_sigma_m` (`~29–39 m`) where boundary echoes overlap so 100 m water at `>= 1.7 km` still cannot cleanly separate surface and submerged targets by elevation alone. **As deployed (`gradient_prior`), depth cannot tell a submerged target from a ship at 12 km**: ±2400 m from the gradient prior alone (48 m at 1.7 km; `buildspec.py` `sound_speed.rung: "pre_mission"` defaults `anchor_local: true` in D-281 building on D-276, cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, while shipped `popoto_face_3x32.yaml` stays on `rung: local` awaiting `sonar-971n`); roll accuracy (0.2° assumed) is 42 m of depth there; the 1.5 m aperture separates the direct and surface paths only for a target deeper than a tenth of the range. With the water known, from own depth 225 m in deep water, the rows tell 30 m from the surface to 2 km, 60 m to 5 km, 150 m to 8 km, 300 m to 12 km, and opt-in `multipath_depth` has `0/60` deep-water dishonest cases (`D-280`). **Its self-tests pass 7 of 7 (including `stream`) on both engines directly against true range** (`+0.0057 m` on `free`, L4 job `6b0e04e354072e8b7173bdea`, `D-283`). Blind inside 1.5 km (the opt-in short-range mode of D-265/D-269/D-271/D-281 sees inside it at 82 % of the long update rate at `every: 1` or 93 % at `every: 3`, with `+0.077 dB` max diffuse carryover on 100 m sand; the projector's and receiver's part unconfirmed, `sonar-ybfw`). The 12-board synchronisation, the projector and the direct sound are as in section 1.

**For:** The recommended end state: everything, at range. One elevation angle instead of a list, and 1.5 dB of detection over two rows. Depth from the rows is shown at about 1 km (the trials below) and, with the water known, from a deep own depth out to the ranges above; a case for three rows from depth at 12 km is not shown (D-266).

Files: `configs/builds/popoto_face_3x32.yaml` (spec), `configs/sonars/popoto_long_range_3row.yaml`, `configs/sonars/popoto_long_range_3row_clocks.yaml`, `configs/deploy/popoto_vehicle_elevation.yaml`; row module `configs/builds/modules/long_4p8m.yaml` (the sea-state-5 placeholder `configs/builds/popoto_face_3x32_ss5.yaml` has its own diagrams `docs/design/build_face_3x32_ss5_hardware.png` and `docs/design/build_face_3x32_ss5_timing.png`).

![Hardware diagram of popoto_face_3x32](../design/build_face_3x32_hardware.png)

What to look at: the face or frame to scale with the rows coloured by capture board and the projector's
position (at the bottom centre of the face, [0, 0, 1.0] m, D-321; redrawn 2026-12-03, before which the figure showed the
former placeholder [4, 0, 0]); below it, the grey boxes, which are parts or interfaces not confirmed; the orange text,
the direct sound against the inputs' full scale.

![Timing diagram of popoto_face_3x32](../design/build_face_3x32_timing.png)

What to look at: the blind stretch during the pulse, the two synchronisation bursts at the ends of the
receive window (the first one sits right after the direct sound ends), and the data rates on the right.

Both are drawn by `tools/build_diagrams.py` from the sonar and deployment files.

**Parts** (none chosen except the board model): 96 array hydrophones, 2 reference hydrophones, 12 boards, 1 projector and amplifier, 1 reference generator with 12 lines, 96 cables (0.8 to 3.6 m, 218 m in all), 12 board ports + 1, 1 computer (GPU), 1 storage volume, the vehicle's navigation unit.

**Derived numbers** (`docs/handoff/hardware_builds.json`):

| Quantity | Value |
| --- | --- |
| Hydrophones | 3 x 32 = 96, pitch 0.15 m (0.60 wavelengths at the top of the band), row 4.65 m, rows at -0.75, -0.20, +0.75 m |
| Boards | 12 of 8 inputs; reference summed into inputs [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88] |
| Transmit | 4-6 kHz, 2 s, 197 dB re 1 uPa at 1 m rms; projector at [0.0, 0.0, 1.0] m |
| Receive window, ping interval | 1500-12700 m; 18.93 s at the shortest; 1,733,974 samples a channel |
| Beam, range cell | 3.2 deg at broadside; 0.375 m before windowing |
| Ambiguity | no grating lobe within +/-42 deg (the deployment file steers [-60.0, 60.0, 0.5]); elevation repeats every 11.5 deg, highest -4.2 dB |
| Elevation | 0.18 deg at 20 dB a row; 0.057 deg per us between rows; 0.038 deg per mm a row stands out |
| Clock agreement | 8.33 us within a row; 0.87 us between rows |
| Data rate | 19.7 Mbit/s a board, 235.9 Mbit/s in all = 29,491,200 bytes/s of samples |
| UDP stream | blocks of 42 samples, 12,224 bytes, 2438.1 a second: 29,803,276 bytes/s with headers; socket buffer asked 14,745,600 bytes |
| Recording | 666 MB a ping; 126.6 GB an hour raw, 14.9 decimated (shipped: raw) |
| Direct sound | 209 dB re 1 uPa at the nearest hydrophone (0.26 m): +38 dB against full scale, +17 dB at the farthest; ends 2.002 s; first usable range 1501 m |
| Detector needs (one row's SNR) | 12.2 dB for a detection probability of 0.5 on one ping, 13.8 dB for 0.9 |
| Noise-limited reach | 14.8 km (ship, +25 dB) / 6.4 km (small, +5 dB) |
| At its design range, 12.7 km | ship: margin +4.0 dB, Pd 1.00; small: margin -16.0 dB, Pd 0.00 |
| At 12 km | ship: one row's SNR 17.6 dB, margin +5.4 dB, Pd 1.00; small: margin -14.6 dB, Pd 0.00 |

**Simulated trials:** `popoto_elevation_free` (rolled 3°, three targets near 1 km at 10, 60, 160 m): track depth errors 0.0, −0.0, −0.1 m. `popoto_elevation_rehearsal` (raw 102.4 kHz, 12 boards on their own clocks, rolling 1.5°/s): boards synchronised to 0.49 µs, depth 60, 60, 61 m for 60 m. `popoto_12km_3row`: the ship detected on 6 of 6 pings (`docs/DESIGN.md`).

**Tests that exercise it** (under `tests/python/` unless a path is given): `test_elevation.py`, `test_buildspec.py` (the 12 km point on both engines; the budget's threshold is the deployed detector's), `test_deployment_defaults.py`, `test_detector.py`, `test_detector_device.py`, `test_direct_overload.py::test_overload_figures_of_the_three_row_face_match_the_sonar_equation`, `test_nav_adapter.py`, `test_nav_lever_arm.py`, `test_profile_ladder.py`, `test_tonal.py`, `test_sim.py`, `test_hardcoded.py`. Its self-tests: `tools/build_from_spec.py configs/builds/popoto_face_3x32.yaml --out DIR --self-test`.

### 4.6b The 3 x 40 alternate face: `popoto_face_3x40` and four variants (D-322; not the default)

**At risk:** At the baseline's source (one T170 ring, 197 dB, 4-6 kHz) it does **not** hold the two resolved hulls at 12 km at sea state 3 (closing 19 of 30, oblique 20 of 30 pings over five seeds; the acceptance fails at seed 61); at equal source it is about 1 dB below the 3 x 32 (row gain against isotropic noise 13.83 against 15.05 dB at 5 kHz). The 7-9 kHz mode at 197 dB fails; the 4 s 203 dB sea-state-5 waveform fails at sea state 5 on every seed. All five rest on the owner's source levels, flat across each sweep, which the T170 sheet as read does not back at 4 kHz nor above 6 kHz (`docs/tasks/FACE_3X40_STUDY.md`, `docs/tasks/face3x40_deep12_eval.json`, ours). 120 channels need 15 boards; the synchronisation of 15 boards and Sensor Bridge at 120 channels are not run. No hardware or timing diagram is drawn for these builds.

**For:** A face 1.2 m shorter (3.6 m rows) with no grating lobe up to 8 kHz anywhere in the sector (the 3 x 32's 0.15 m pitch is 0.80 of a wavelength at 8 kHz). With two rings (203 dB, 4-6 kHz) every target on every seed is held (hulls +5.17 / +4.93 dB); with four rings (210 dB, 5-8 kHz) too, with the largest margins measured (hulls +10.43 / +10.76 dB). No false detection on any target-free ping (0 in 20 a variant).

Files: `configs/builds/popoto_face_3x40{,_2ring,_4ring,_8k,_ss5}.yaml` (specs), the generated `configs/sonars/popoto_long_range_3x40*.yaml` (with `_clocks`) and `configs/deploy/popoto_vehicle_3x40*.yaml`; row module `configs/builds/modules/long_3p6m.yaml` (40 at 0.09 m, the owner's stated count and pitch). Rows at the 3 x 32's heights (-0.75, -0.20, +0.75 m); projector at the bottom centre of the face, [0, 0, 1.0] m. Their `sound_speed` still carries the cast sigma 2.0 / 2.5 / 1.5 / 0.8 / 0.5 m/s with no `source` (the profile labelling of `sonar-gjtk`, on the branch, was given to the 3 x 32 face builds only; an open question).

| Build | Channels, boards | Data rate, all channels | Recording, raw | Transmit | Duty | Direct sound at the nearest hydrophone | 12 km, ship (+25 dB), free field |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` (default, for comparison) | 96, 12 | 235.9 Mbit/s | 126.6 GB an hour | 4-6 kHz, 2 s, 197 dB rms | 10.6 % | 208.7 dB re 1 µPa (0.261 m), +38.3 dB over full scale | margin +5.4 dB |
| `popoto_face_3x40` | 120, 15 | 294.9 Mbit/s | 158.3 GB an hour | 4-6 kHz, 2 s, 197 dB rms | 10.6 % | 208.9 dB re 1 µPa (0.254 m), +38.6 dB over full scale | margin +4.2 dB |
| `popoto_face_3x40_2ring` | 120, 15 | 294.9 Mbit/s | 158.3 GB an hour | 4-6 kHz, 2 s, 203 dB rms | 10.6 % | 214.9 dB re 1 µPa (0.254 m), +44.6 dB over full scale | margin +10.2 dB |
| `popoto_face_3x40_4ring` | 120, 15 | 294.9 Mbit/s | 158.3 GB an hour | 5-8 kHz, 2 s, 210 dB rms | 10.6 % | 221.9 dB re 1 µPa (0.254 m), +51.6 dB over full scale | margin +16.8 dB |
| `popoto_face_3x40_8k` | 120, 15 | 294.9 Mbit/s | 158.3 GB an hour | 7-9 kHz, 2 s, 197 dB rms | 10.6 % | 208.9 dB re 1 µPa (0.254 m), +38.6 dB over full scale | margin +2.2 dB |
| `popoto_face_3x40_ss5` | 120, 15 | 294.9 Mbit/s | 143.1 GB an hour | 4-6 kHz, 4 s, 203 dB rms | 19.1 % | 214.9 dB re 1 µPa (0.254 m), +44.6 dB over full scale | margin +13.3 dB |

All numbers in the table: `docs/handoff/hardware_builds.json` (`tools/handoff_hardware.py`, ours); the 12 km margins are the free-field budget for a point echo, not the measured hulls, against the deployed detector (`cal_s350e7` + `tail_span_m: 60.0` since D-360; 0.12 dB lower than D-349's 2e-4, ~0.4 dB lower than before D-349). **Derived numbers** of the one-ring build (`docs/handoff/hardware_builds.json`; the other four differ in transmit, direct sound and margins as above):

| Quantity | Value |
| --- | --- |
| Hydrophones | 3 x 40 = 120, pitch 0.09 m (0.36 wavelengths at the top of the band), row 3.51 m, rows at -0.75, -0.20, +0.75 m |
| Boards | 15 of 8 inputs; reference summed into inputs [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112] |
| Transmit | 4-6 kHz, 2 s, 197 dB re 1 uPa at 1 m rms; projector at [0.0, 0.0, 1.0] m |
| Receive window, ping interval | 1500-12700 m; 18.93 s at the shortest; 1,733,974 samples a channel |
| Beam, range cell | 4.2 deg at broadside; 0.375 m before windowing |
| Ambiguity | no grating lobe within +/-90 deg (the deployment file steers [-60.0, 60.0, 0.5]); elevation repeats every 11.5 deg, highest -4.2 dB |
| Elevation | 0.18 deg at 20 dB a row; 0.057 deg per us between rows; 0.038 deg per mm a row stands out |
| Clock agreement | 8.33 us within a row; 0.87 us between rows |
| Data rate | 19.7 Mbit/s a board, 294.9 Mbit/s in all = 36,864,000 bytes/s of samples |
| UDP stream | blocks of 34 samples, 12,368 bytes, 3011.8 a second: 37,249,506 bytes/s with headers; socket buffer asked 18,432,000 bytes |
| Recording | 832 MB a ping; 158.3 GB an hour raw, 18.6 decimated (shipped: raw) |
| Direct sound | 209 dB re 1 uPa at the nearest hydrophone (0.25 m): +39 dB against full scale, +19 dB at the farthest; ends 2.002 s; first usable range 1501 m |
| Detector needs (one row's SNR) | 12.2 dB for a detection probability of 0.5 on one ping, 13.7 dB for 0.9 |
| Noise-limited reach | 14.1 km (ship, +25 dB) / 6.1 km (small, +5 dB) |
| At its design range, 12.7 km | ship: margin +2.8 dB, Pd 0.99; small: margin -17.2 dB, Pd 0.00 |
| At 12 km | ship: one row's SNR 16.4 dB, margin +4.2 dB, Pd 1.00; small: margin -15.8 dB, Pd 0.00 |

**Tests that exercise them:** `tests/python/test_face3x40.py`, `test_face3x40_study_doc.py`, `test_buildspec.py` (the committed files are what the specs generate), `test_doppler_gpu_job.py` (the `deep12` builds option), `test_both_options_docs.py` (the documents quote the committed numbers).

### 4.7 Sonar files that are not builds: FLS, SAS, the earlier flank stages, the ultrasound rig

**None of these has a part chosen. Every file lists its array, transmit and receive sections under
`unconfirmed`.** They exist so the simulator, the imaging chain and the design report have a complete sonar to
work on. Numbers: the files themselves and `docs/design/derived.json` (written by `tools/design_report.py`,
held by `tests/python/test_design.py`).

| File | What it stands for | Array | Band, pulse | Converter in the file | Window | Raw rate while receiving | Status of the figures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fls_120k` | the owner's 120 kHz FLS, 300 m, 120° × 20° | 128 at 6.0 mm, 0.77 m | 110 to 130 kHz, 10 ms, 210 dB | 500 kHz, 16 bit | 5 to 300 m | 1024 Mbit/s | centre frequency, range and field of view: the owner's requirement; the rest ours |
| `fls_170k` | the owner's 170 kHz FLS, 450 m, 120° × 5° | 128 at 4.2 mm, 0.54 m | 160 to 180 kHz, 20 ms, 210 dB | 750 kHz, 16 bit | 5 to 450 m | 1536 Mbit/s | as above |
| `fls_330k` | the owner's 330 kHz FLS, 300 m, 120° × 5° | 128 at 2.2 mm, 0.28 m | 315 to 345 kHz, 10 ms, 210 dB | 1.5 MHz, 16 bit | 5 to 300 m | 3072 Mbit/s | as above |
| `sas_minsas120` | SAS modelled on a published 1.09 m, 40 kHz bandwidth system at the owner's 330 kHz | 48 at 22.67 mm, 1.09 m | 310 to 350 kHz, 5 ms, 215 dB | 1.5 MHz, 16 bit | 10 to 200 m | 1152 Mbit/s | the array length and bandwidth from the maker's published sheets (via secondary, the file's header); element count, pitch, pulse, level, sampling ours (D-50) |
| `fls_300k` | the plan's custom 128-element FLS | 128 at 2.5 mm | 270 to 330 kHz, 1 ms, uncalibrated | 1.25 MHz, 16 bit, analogue gain ramp 0 to 90 dB | 1 to 300 m | not in `derived.json` | ours, placeholders |
| `fls_750k` | the plan's mid-range step, 0.5 to 1 MHz, 64 elements, 20 to 50 m | 64 at 1.0 mm | 650 to 850 kHz, 0.5 ms | 3 MHz, 12 bit, gain ramp 0 to 80 dB | 1 to 50 m | not in `derived.json` | band, count and range from the plan (via secondary); the rest ours |
| `sas_auv` | the plan's SAS on an AUV | 16 at 40 mm | 180 to 220 kHz, 2 ms | 1 MHz, 16 bit | 10 to 150 m | not in `derived.json` | ours |
| `sas_rail` | a probe looking sideways from a motorised rail, 0.5 mm steps | the `p4_2v` probe | as `p4_2v` | as `p4_2v` | 1 to 5 m | — | mounting and step ours |
| `l12_5d`, `p4_2v` | ultrasound probes on the ultrasound reference's front end, in a pool | 128 at 0.3 mm; 64 at 0.3 mm | 5 MHz; 2.72 MHz | 50 MSPS, 12 bit, 64 channels at a time | 0.75 to 2.95 m; 5 to 10 m | 38.4 Gbit/s on the wire (`docs/HOLOSCAN_NOTES.md`) | converter confirmed in the reference's source; probe bandwidths and element sizes unconfirmed |
| `flank_32` | the plan's later flank array with its own capture board | 32 at 0.094 m, 3.0 m | 6 to 10 kHz, 1 s, 200 dB | 64 kHz, 24 bit, 2.5 V, 28 dB gain | 100 m to 10 km | 49.2 Mbit/s | ours; "a flank array nobody has designed" (audit G-10). Many tests use it as a fixture |
| `popoto_8`, `popoto_8_low`, `popoto_4x7`, `popoto_4x8`, `popoto_array` | the first Popoto stages: one board of 8, the low band, four boards batched two ways, any count | 8 at 27 mm or sparse over 3 m; 28 or 32 over 3 m | 20 to 35 kHz or 6 to 10 kHz | section 3, group C | 50 to 2000 m | 19.7 Mbit/s a board | section 3 |
| `subbottom` | a downward-looking near-field example | 4 at 50 mm | 10 to 30 kHz | 100 kHz | 1 to 3 m | — | ours; not one of the plan's stages |

**The FLS scenes run a classic Mills cross since `sonar-v3at` (2026-12-04, the owner: "make all the fls scenes use
a mills cross").** Each 2-D FLS file above has a twin `fls_*_cross` (`configs/sonars/fls_<f>_cross.yaml`, `base:` the
line-array file): the same horizontal receive line, crossed by a **vertical transmit line** that sends one of a list of
transmit beams a ping (`transmit.line`, `transmit.beams`, `transmit.schedule`; `docs/FLS_3D_DESIGN.md` Sec. 7,
`docs/CONFIGURATION.md`). Every value of the lines is ours and `unconfirmed`; nothing of the projector line is
chosen, and nothing of it is on any board (no FPGA or board change: the boards capture the receive line; the transmit
line needs a multi-channel transmitter with per-element delays, which no part of this tree drives).

| Cross | Transmit line (vertical) | Default beam (as the line-array sonar) | Opt-in beams (level re the default, `sonar-z7v9`) | Note |
| --- | --- | --- | --- | --- |
| `fls_120k_cross` | 24 at 5.288 mm = 126.9 mm | `v20` (alias `wide`): 6 middle elements, 20° (the file's `fov.vertical_deg`) | `v5`: whole line, 5.00° (+12.04 dB); `n1`–`n4`: whole line, steered −7.5, −2.5, +2.5, +7.5° (+12.04 dB) | |
| `fls_170k_cross` | 24 at 3.733 mm = 89.6 mm | `v5` (alias `full`): whole line, 5° (the file's field, tilted 2° up) | `v20` (alias `wide`; 6 elements, 20°, −12.04 dB), `n1`–`n4` (0 dB) | default NOT widened |
| `fls_300k_cross` | 24 at 2.115 mm = 50.8 mm | `today`: 9 elements, 12.7° (the file's `aperture_height: 0.02`) | `v20` (6, 20.00°, −3.52 dB), `v5` (24, 5.00°, +8.52 dB), `n1`–`n3`: −5, 0, +5° (+8.52 dB) | no `fov` block in the file; uncalibrated (the level scales `amplitude`) |
| `fls_330k_cross` | 24 at 1.923 mm = 46.2 mm | `v5` (alias `full`): whole line, 5° (tilted 3.5° up) | `v20` (alias `wide`; 20°, −12.04 dB), `n1`–`n4` (0 dB) | default NOT widened |
| `fls_400k_cross` | 24 at 1.586 mm = 38.1 mm | `v20` (alias `wide`): 6 elements, 20° | `v5` (5.00°, +12.04 dB), `n1`–`n4` (+12.04 dB) | |
| `fls_750k_cross` | 24 at 0.8461 mm = 20.3 mm | `today`: 12 elements, 10.2° (`aperture_height: 0.01`) | `v20` (6, 20.00°, −6.02 dB), `v5` (24, 5.00°, +6.02 dB), `n1`, `n2`: −2.5, +2.5° (+6.02 dB) | no `fov` block; uncalibrated |

Line lengths: `0.886 lambda / L = 5°` at the band centre, `lambda = 1500 / f_c` (ours, Sec. 7.2); pitch below half a
wavelength at the top of each band, so no grating lobe at any steer (the config refuses a steer whose grating lobe
would enter real angles). **What this rests on and nobody has checked:** (1) the configured source level (210 dB re
1 µPa at 1 m rms on the 120/170/330 kHz files) is the default beam's; since `sonar-z7v9` every other beam is
`20 log10(n / n_default)` dB from it at equal per-element drive (ours; `transmit.default_beam`, a beam's
`level_re_default_db` overrides), so `v5` is 12.04 dB above `v20` on every cross; whether a real line can be driven
that way (drive limit per element, efficiency, mutual impedance) is unknown (`docs/DESIGN.md` Sec. 5 notes it); (2) the steering is by time delay
(the steer does not move across the band); (3) a real line's pattern (element patterns, mutual coupling, shading) is
unknown: the simulator uses a continuous line's sinc on a cone about the axis.

What the FLS and SAS front ends would need that the Popoto path does not: a transmit chain at sonar
frequencies (the ultrasound reference transmits 5, 6.25 or 8.33 MHz only: `docs/STATUS.md`, "Discrepancies
between the brief and the references"), a capture rate of 1 to 3 Gbit/s that only the RoCE receivers on
ConnectX hosts carry (section 3, L4), and per-ping time stamps that the reference drops (HN-8). The ultrasound
rig's first hardware-run checklist is `docs/HOLOSCAN_NOTES.md` section 11.

## 5. Link budget and the 12 km design point

**What is at risk first: the face's baseline since D-262 (analytic `WaveformType::Hfm = 4` in schema `1.1.0` and `range_doppler: full` default since D-283), a 2 s hyperbolic sweep at 197 dB with the plain filter,
holds the resolved hull at 12 km at the deep site only thinly by default, and is blind inside 1.5 km** (D-262; simulator and
both chain engines on an L4, `popoto_12km_deep_sea_state_5` at sea state 3 with the `apl_1994` bubble law, one seed,
6 pings; illustrative site, assumed class values). Worse with it: nothing inside 1.5 km (c T / 2; 0.75 km at 1 s);
depth at 12 km measured since (D-266, D-280): as deployed (`gradient_prior`) it cannot tell a submerged target from a ship there, while D-268/D-280
repaired the shallow-water 1 to 2 km dishonesty and deep-water timing (`0/60` deep-water dishonest cases); all 6 Popoto builds (`42/42` trials) pass `--self-test` directly against true range (section 4, D-280, D-283); single-ping detections carry no range rate while `range_doppler: full` removes ownship and fitted-track closing range bias (`6 m` per m/s) at `6 s` tracker velocity-scatter amplification; the projector (via secondary): no sheet states the longest
pulse at that drive, the TR-1075A has 0.1 dB to spare at 6 kHz, the T335 drops out; its 1 / f² spectrum on a
projector whose response across 4-6 kHz is not known (`docs/STATUS.md` question 61). Measured from its own
configuration (`ss3_baseline` in `docs/tasks/doppler_deep12_eval.json`, D-275): every target 6 of 6 at sea state 3 (closing hull +1.28 dB, crossing +5.13, point +6.12, ship +6.26,
the oblique hull +0.73 dB: thin by default; **with `cfar.hull_span_m: 100.0` (opt-in in D-288; set in the long-range Popoto deployment files since D-293, Q67), `a10g-large` job `6b0ea55a6c5d61fff19305f5`, `sonar-2bjq`, 5-highlight 100 m hulls gain `+3.43 / +3.41 dB` at 4.8 km, and on `popoto_12km_deep` `oblique` rises `+6.85 -> +9.48 dB`, split detections collapse `[9..9] -> [5..5]`, and `closing` fixes from `multipath -> mover` at `-0.09 dB` point-target budget-split cost**); sea state 4 the two hulls 0 of 6; sea state 5 nothing
held by the baseline; since D-293 the alternate `popoto_face_3x32_ss5` (4 s at 203 dB, `unconfirmed` source pair) holds it as measured (section 4, build 6a). Every margin in this section is the budget's or the planner's for
a steady point echo: the class's hull, five highlights that resolve in range against a detector testing 0.375 m
and 2 m cells, came 3.8 to 6.0 dB under the point in the same case (D-260). The 1 s linear sweep it replaced held
neither the closing nor the oblique hull nor the ship there (0 of 6, D-260). On the reverberation-limited shelf the
baseline gives 9.84 / 10.0 / 12.61 dB (closing / oblique / crossing), all tracked as movers (D-262; 7.98 to 11.41
dB with the 1 s sweep, D-243).

With the 2 s baseline one long row at 197 dB has +1.5 dB at 12 km: a detection probability of 0.89 on one ping.
Two rows have +4.1 dB (1.00), three +5.5 dB (1.00), against the deployed detector at 2e-4 false alarms a ping since D-349
(before it +1.8 dB (0.93), +4.4 dB, +5.8 dB at 1e-3; `docs/handoff/hardware_builds.json`). With the 1 s sweep these were -1.1 dB (0.22), +1.4 dB (0.87)
and +2.9 dB (0.99). The budget is still about 0.45 dB kind
against the chain (three small terms stated and not added, D-117). These are figures for a steady point echo
in noise with a placeholder target strength; a fluctuating or extended echo and reverberation are not in them
(`docs/STATUS.md`, "The 12 km design point"). **The free-field budget below
is noise-only; the depth plan and the coverage picture at the builds' site now have the boundaries'
reverberation** (issue `sonar-w2w3`; the illustrative 100 m shelf states a Lambert −27 dB bottom, the surface is
Chapman-Harris at its 5 m/s wind). What got worse: the +5 dB class over the shelf reaches 1.2 to 1.4 km in the
coverage picture (one to three rows, from 10 to 50 m, at the sector's 60° edge) where it said 6.4 to 8.1 km before,
and 2.6 km in the depth plan (at broadside, from 65 m) where it said 8.0 to 9.6 km (both farthest ranges held, a single lobe; since D-336 the depth plan's reach is continuous coverage: 1.80 km at 33 m for the +5 dB class over the shelf on the shipped 3 x 32, `docs/handoff/EXAMPLES.md` section 13); the +25 dB classes stay
noise-limited at 12 km (their planned margins 0.6 to 1.4 dB lower). Example: `flank_patrol`'s −3 dB small vehicle at 2.2 km, 34.3 dB of peak
over background by the noise-only budget, 10.3 dB with the term, 6.9 dB in the simulated data; it is not detected. **Water decides more than the design does**: in simulation the
ship is detected at 12 km on 6 of 6 pings in 100 m over sand and in the gravel and winter-sand waters, and on
0 of 6 in the deep-silt and summer-mud waters, with three rows as with one (`docs/design/popoto_12km.json`,
`tools/popoto_12km_study.py`; regenerated for D-349 on L4 job `6b13f316dccc34da94529b2d` on tree `e1a452f`, the 2 s hyperbolic baseline and the deployment files' detector at 2e-4 a ping; before it D-273's job `6b0c0bef6c5d61fff18f23ba`). Worse since then: in the gravel water two and three rows give 45 and 120 detections off the ship in 6 pings (25 and 69 before; `docs/handoff/OUTPUTS.md` section 2.1).

The budget, as `python/gpusonar/buildspec.py` (`budget`, `performance`, `detection`) computes it for the face:

| Term | Value | Where it is set | Status |
| --- | --- | --- | --- |
| Source level | 197 dB re 1 µPa at 1 m, rms | `configs/sonars/popoto_long_range.yaml: transmit.waveform.source_level_db_rms` | ours; no projector chosen (D-49, D-102) |
| Target strength | +25 dB (ship), +5 dB (small) | `configs/builds/targets/reference_classes.yaml` | placeholders ("assumed") |
| Spreading | spherical, 20 log₁₀ R each way | `buildspec.performance` | ours: the cautious case |
| Absorption | 0.32 dB/km (Ainslie-McColm, 12 °C, 50 m) | `buildspec.budget`; typed copy in `chain.coverage.budget.absorption_db_per_km` | ours |
| Noise spectrum level | 51.5 dB re 1 µPa²/Hz at 5 kHz, 5 m/s of wind | `gpusonar.sim.noise` ambient-noise fit; `chain.coverage.budget.noise_spectrum_db` | ours; the platform's own noise is not in it |
| One row's gain against sea noise | 15.05 dB (long row); 12.9 dB (short row) | `sonar_equation.isotropic_noise_gain_db` | ours, a closed form (`tests/python/test_buildspec.py::test_array_gain_against_isotropic_noise_closed_forms`) |
| Pulse | 2 s hyperbolic sweep since D-262 (the matched filter's gain; 1 s before, 3 dB less; 0.1 s on builds 1 to 3 is 13 dB less) | `transmit.waveform.duration` | ours |
| **One row's SNR at 12 km, ship** | **17.6 dB** (14.6 dB with the 1 s pulse; the small target 20 dB lower) | `hardware_builds.json`, `at_range.12000` | arithmetic on the above |
| Detector needs, 1 / 2 / 3 rows | 16.1 / 13.6 / 12.1 dB for a detection probability of 0.5 on one ping; 17.7 / 15.1 / 13.7 dB for 0.9 | `buildspec.detection`, from the chain's own detector with the deployment file's settings: 2e-4 false alarms a ping with the measured noise model since D-349 (0.001 before it: 15.8 / 13.3 / 11.8 dB; D-117, recounted at D-134) | ours, computed, not typed |
| **Margin at 12 km, ship, 1 / 2 / 3 rows** | **+1.5 / +4.1 / +5.5 dB; detection probability 0.89 / 1.00 / 1.00** (D-349; before it +1.8 / +4.4 / +5.8 dB, 0.93 / 1.00 / 1.00) (with the 1 s pulse −1.1 / +1.4 / +2.9 dB, 0.22 / 0.87 / 0.99) | `hardware_builds.json`; `docs/DESIGN.md`, "The 12 km design point" | arithmetic |
| Noise-limited reach, ship / small | 12.7 / 5.3 km, 14.0 / 6.0 km, 14.8 / 6.4 km (D-349; before it 12.9 / 5.4, 14.2 / 6.1, 15.0 / 6.5 km; with the 1 s pulse 11.5 / 4.7, 12.7 / 5.3, 13.4 / 5.7 km) | the same | arithmetic |

![Link budgets of the shipped sonars](../design/link_budgets.png)

What to look at: where each curve crosses the 13 dB reference line; that line is not a detector's threshold
(`docs/DESIGN.md` Sec. 5).

![Source level needed for 12 km against frequency](../design/popoto_range_study.png)

What to look at: the minimum between 4 and 6 kHz, which is why the band came down from the board's 20 to
35 kHz (`tools/popoto_range_study.py`, `docs/design/popoto_range_study.json`).

Decisions behind the numbers: D-49 (the sizing: 197 dB was 13 dB plus 2 dB against a typed threshold), D-102
(source levels are rms), D-117 (the threshold is the chain's detector's), D-126 (the surface image and own
depth), D-134 (the detector's recount; thresholds moved 0.11 to 0.15 dB), D-127 (builds and row modules).

What would change them:

| Change | Effect | Source |
| --- | --- | --- |
| Projector delivers less or more than 197 dB rms | dB for dB on every margin; with the 2 s pulse one row of 32 hydrophones has +1.5 dB at 197 dB (D-349) (with the 1 s pulse it needed 198 dB for a margin of zero, about 515 W acoustic, omnidirectional) | `docs/DESIGN.md` Sec. 3, "Row modules" table |
| Pulse length | 3 dB per doubling; the blind range doubles with it (1500 m at 2 s, 750 m at 1 s); a hyperbolic sweep's range bias on a mover grows with it (f_stop T / B) | the same |
| Rows | +2.5 dB (two), +4.0 dB (three) at the detector over one row | `buildspec.performance` `rows_detection_gain_db` |
| Hydrophone or input noise above the sea's (C8) | margin falls by the excess | `docs/design/popoto_parts.md` |
| Hydrophone sensitivity other than −208 dB | no change to SNR while sea noise dominates; the overload figures and C8's limit move | `docs/DESIGN.md`, "The projector's direct sound" |
| Sea state | the noise term; sea state 5 ends 12 km detection in non-ducting water in the budget | `docs/STATUS.md`, "The 12 km design point", item 4 |
| The surface-reflected path, which the table above leaves out | against a ship 4 m deep at 12 km in non-ducting water the two-way factor is −34 dB with the array at 10 m and +12 dB at 225 m | `python/gpusonar/lloyd.py`, `tools/popoto_depth_planner.py`, `docs/design/surface_image_validation.json` (D-126) |
| Ducting water | Bellhop for 100 m of isovelocity water over sand: 14 dB less loss each way at 4 kHz; reverberation then decides | `docs/design/popoto_range_study.json` |
| Target strength | dB for dB; every figure in the repository is a placeholder (S-7) | `reference_classes.yaml` |
| A grating lobe beyond ±42° at 6 kHz (section 1, item 14) | not in the budget: a false bearing, not a loss | `buildspec.validate` warning |

The projector document (`docs/design/projector_selection.md`: requirements from the build files, candidates
from manufacturers' data sheets, a decision table) recommends on margins that have since moved; its Sec. 0,
Sec. 1.1 and item 3 of "How to choose" need re-reading by the owner (`docs/STATUS.md`, "The 12 km design
point", item 3). No projector is chosen.

## 6. Interfaces the hardware must meet

**Unconfirmed first:** the two formats hardware would have to produce (the UDP block and the navigation
datagram) are ours. Neither has met a real device. The record schema is at 1.1.0 (since D-283) and the block layout
is treated as a contract: changing either needs the owner (`docs/RECORD_FORMAT.md`; `docs/tasks/VEHICLE_ADAPTERS.md`
section 5).

### 6.1 What one ping record holds, and who supplies it

Exact definition: `docs/RECORD_FORMAT.md` (HDF5 layout) and `libs/core/include/sonar/core/record.hpp`
(`sonar::PingRecord`). Most of a record comes from the sonar file through a template record
(`tools/sonar_live.py CONFIG --export-template template.h5`); the hardware supplies the rest every ping.

| Part of the record | Supplied by | Per ping from hardware? |
| --- | --- | --- |
| `samples` [channels, samples]: real passband, int32 counts × `storage_scale`; `sample_rate`; `start_time` of sample 0 after the transmit | the boards, through the source | **yes**: the samples of the receive window, every channel, no gap |
| `transmit/time_ns`: the transmit instant, ns since the Unix epoch, UTC | capture start + transmit sample index / sample rate | **yes**: the capture start time and the transmit's sample index |
| `transmit/` waveform (`f_start`, `f_stop`, `duration`, `window_alpha`), `source_level_db` (peak: the configured rms level + 3.01 dB) | the sonar file | no, unless the pulse changes; a sampled pulse can be carried (`replica`, D-74) |
| `geometry/tx_pose`, `rx_pose`: position, attitude, velocity, attitude rates at the transmit | navigation, moved to the array (G7) | **yes**: a fix either side of the transmit time |
| `geometry/tx_lever_arm`, `rx_lever_arm` [channels, 3], boresights, beamwidths | the sonar file (A2 to A4, D3) | no; surveyed once |
| `navigation/ins`, `depth`, `dvl`: samples through the ping's interval | navigation | **yes**, for `attitude_time: arrival` and for water depth from altitude |
| `calibration/gain`, `phase`, `delay`, `position_offset` per channel | the in-water calibration (`calibrate.store_calibration`) | no; identity until calibrated |
| `environment/sound_speed` (the local value), `temperature`, `salinity`, `water_depth` | navigation datagram or typed | sound speed and water depth when the platform sends them; temperature and salinity may be NaN (then no absorption in the gain step, with a warning) |
| `metadata/sequence` | the ping index from the block header | **yes** |
| `metadata/channel_element`, `channel_board`, `boards` [boards, 5] (clock offset, drift, 1PPS sample index, reference channel, synchronised flag) | the sonar file; the sync stage fills offset, drift and the flag | the 1PPS index only if that method is used |
| `metadata/hardware_gain_db`, `tvg_time`, `tvg_gain_db`, `adc_bits`, `adc_full_scale` | the sonar file; a gain code travels in the block header into `extra_json` | a gain switch or ramp, if the boards have one (C9) |

### 6.2 The UDP block (`GSFB` version 1)

Exact definition: the docstring at the top of `python/gpusonar/sources/flank_stream.py` (`_HEADER =
struct.Struct("<4sHHIQqIHHQ")`); the C++ reader is `libs/live/src/udp_source.cpp`. Little-endian, a 128-byte
header, then samples.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 4 bytes | magic `GSFB` |
| 4 | u16 | version (1) |
| 6 | u16 | channels in the block (must equal the sonar file's channel count) |
| 8 | u32 | samples in this block |
| 12 | u64 | index of the block's first sample since capture start |
| 20 | i64 | sample index at which the most recent transmit started (−1: none yet) |
| 28 | u32 | ping index of that transmit |
| 32 | u16 | gain code (carried into the record's metadata) |
| 34 | u16 | flags (bit 0: ADC overflow in this block; bit 1: a per-board block, D-184) |
| 36 | u64 | capture start, ns since the Unix epoch |
| 44 | u16 | board id, with flag bit 1 only (else reserved, zero) |
| 46 | — | reserved, zero, to byte 128 |
| 128 | samples × channels × `sample_bytes` | signed samples, sample by sample (all channels of sample 0, then sample 1, ...) |

- `sample_bytes` (3 by default; 2 or 4 allowed) is **not in the header**: it is `source.sample_bytes` on the
  receiver and must match the sender (S-13). Full scale is 2^(8 × sample_bytes − 1) counts.
- A block must fit one UDP datagram (65,507 bytes); the tools size blocks at 12,288 bytes of samples (section
  3, I3). Through Sensor Bridge a frame is one block of fixed size, a multiple of 128 bytes.
- Blocks are placed by their sample counter. A block that never arrives discards the ping it falls in; the
  rules for reordering, restarts and counting are in `PingAssembler`'s docstring and `docs/DEPLOYMENT.md`,
  "Through Holoscan Sensor Bridge's receiver" (D-161).
- The emulator of this format is `FlankBoardEmulator` (same file); `tools/sonar_live.py CONFIG --emulate
  SCENARIO` uses it. `BoardStreamEmulator` (`sources/board_merge.py`) sends one stream per board, each with its own
  capture start, blocks, restarts and clock rate (`--emulate SCENARIO --per-board`).
- **Per-board blocks (D-184).** A board's block sets flag bit 1 and its id at offset 44 and carries only that board's
  channels (its count from the board map in `source.boards.channels`, refused by name otherwise) on its own counter
  and capture start. A whole-array block leaves both zero, so existing streams are the same bytes. This is a compatible
  change of the format, ours; the owner has not ruled on it. Alternatives not taken: telling boards apart by source
  address (fragile behind one forwarder host), a new version (every peer would have to change).

### 6.3 WAV with a YAML sidecar

Exact definition: `docs/RECORD_FORMAT.md`, "WAV sidecar"; reader `python/gpusonar/sources/wav.py`
(`WavSource`), directory watcher `wav_watch.py`. What a recording must come with:

- one multichannel `.wav`, or one file per channel of equal rate and length; 24-bit PCM is supported;
- `elements` (every channel's position in the body frame, or a uniform line) and `boresight`: the sidecar
  carries the array itself, the reader does not open `configs/sonars/`;
- `transmit` (lever arm and waveform) and `pings.times` (transmit times in seconds from the start of the file,
  or a regular train) with `pings.window`;
- `recording_start_ns` (UTC of the first sample): without it transmit times count from zero and cannot be
  matched to navigation;
- `boards` with `channels` and `reference_channel` for recordings of several boards;
- `scale`, `adc_bits`, `hardware_gain_db`; `pose` (one static pose) and `environment`.

A moving vehicle's recording with a separate navigation log has no offline path yet
(`docs/tasks/REAL_DATA.md` section 2.2, RD-11).

### 6.4 Timing accuracy needed, and where each figure is derived

| Quantity | Needed | Derivation |
| --- | --- | --- |
| Boards of one row against each other | 8.33 µs at 6 kHz | a twentieth of a period at the top of the band: `python/gpusonar/sync.py` `alignment_tolerance`; `buildspec.describe` `alignment_tolerance_us` |
| Boards of different rows | 0.87 µs for 0.05° of elevation; 0.057° per µs at a 1.5 m baseline | `buildspec.describe`: `clock_us_for_error = baseline × sin(error) / c`; `docs/DESIGN.md` Sec. 3, "What the vehicle and the mounting must provide"; `sensitivity.clock_us_for_deg` of `docs/design/popoto_elevation_study.json` |
| What the reference scheme reaches | 0.40 to 0.49 µs, **in simulation only** (25 ppm, 0.3 ms offsets, 20 ns jitter) | `docs/DESIGN.md` simulated trials; `tests/python/test_calibration_sync.py` |
| Reference line delays | equal to a fraction of the tolerance above | `docs/design/popoto_parts.md`, "Synchronisation reference generator and distribution"; no number is derived |
| Transmit instant against the samples | to the sample (9.8 µs at 102.4 kHz): it is an integer sample index | the block header, section 6.2; no tolerance study exists. One sample is 7 mm of range |
| First reference burst after the direct sound | after pulse end + the inputs' recovery; on the face it is 0.8 ms after the direct sound ends at the farthest hydrophone | `buildspec.validate` warning `sync.reference`; `reference_times_s` in `hardware_builds.json` |
| Attitude sampling | 5 to 10 Hz: linear interpolation error at most A (2π f dt)² / 8 | `docs/DEPLOYMENT.md`, "Navigation from an inertial unit with a Doppler log"; `docs/design/popoto_stage2.json` `navigation.attitude_interpolation_error_deg` |
| Navigation time against board time | not derived anywhere; `navigation.timestamp_sigma_s` is unset. Arithmetic: the attitude error is roll rate × time error, so at the rehearsal's 2°/s, 0.1 s is 0.2°, the whole assumed roll accuracy | ours, here; not tested |
| Drift of `transmit.time_ns` | the stamp is capture start + sample index / nominal rate unless `clock_ppm` is set: a board clock off by 25 ppm moves it 90 ms in an hour against true time (0.18 m of pose at 2 m/s) | tested in both engines and the program (`tests/python/test_board_clock.py`, D-185); `clock_ppm` takes a configured rate out to half a sample; the arrival-time estimate is a diagnostic, its use opt-in (`clock.discipline`) |
| Capture starts of per-board streams | to about 0.8 ms of true time: the synchronisation search (2 ms) less 0.3 ms of board offsets and 0.9 ms of drift between two boards 50 ppm apart over a 17.9 s window | ours, arithmetic on `sync.SEARCH_TIME` and F3 (D-184) |
| Relative rates of free-running boards | the merge holds boards within the 2 ms search only while (ppm_b − ppm_ref) × time since capture start stays inside it: 40 s at 50 ppm apart uncorrected, 5.6 h with rates known to 0.1 ppm | ours, arithmetic (D-185) |
| Range from a wrong sample rate | ranges read e × R long: 25 ppm is 5 cm at 2 km, 0.32 m at 12.7 km; not corrected | ours, arithmetic (D-185) |
| Position of a row out of the face's plane | 1 mm is 0.038° | `buildspec.describe` `deg_per_mm_out`; `sensitivity.out_offset_error_deg` of the elevation study |
| Projector position | "a few centimetres" | `docs/design/popoto_parts.md`, "Projector"; no number is derived |

### 6.5 The navigation datagram

Exact definition: `NavListener`'s docstring in `python/gpusonar/live.py`; C++ `Navigation` in
`libs/live/include/sonar/live/udp_source.hpp`; `docs/DEPLOYMENT.md`, "What the vehicle has to provide"; the
field list with what each is used for: `docs/design/popoto_stage2.json`, `navigation`.

One JSON object per fix, one UDP datagram, any rate:

    {"time_ns": ..., "x": north m, "y": east m, "z": down m, "roll": rad, "pitch": rad, "yaw": rad,
     "vx": ..., "vy": ..., "vz": ...}

- Required: `time_ns` (time of validity, ns since the Unix epoch, on the boards' time base), position,
  attitude (rotation z-y-x from north-east-down to the body's forward, starboard, down axes).
- Not optional for a moving vehicle: `vx`, `vy`, `vz` over ground. A fix without them is taken at rest and
  its pings are counted in `pings_without_velocity` (D-158): the backprojection then does not follow the
  array's own motion over the round trip (24 m at 12 km in the case that led to the counter,
  `docs/DEPLOYMENT.md`, "The report line").
- Optional: `sound_speed`, `altitude`, `bottom_lock`, `water_depth`, and one-sigma fields (`roll_sigma`,
  `depth_sigma`, `altitude_sigma` and others).
- The pose is the **unit's**; the chain moves it to the array by `nav.lever_arm_m` and `nav.mount_rpy_deg`.
- `tools/nav_adapter.py MAPPING --in-udp PORT --out-udp 127.0.0.1:5702` converts a vendor stream by a YAML
  mapping (`configs/nav/generic_csv.yaml` is a worked example; `configs/nav/sprintnav_template.yaml` the
  template to fill).

The report the chain sends back (one JSON line a ping, fields, units and frames) is defined in
`docs/DEPLOYMENT.md`, "The report line".

## 7. Bring-up and verification plan for real hardware

**Before anything: the owner's answers.** Steps 3 onward cannot be planned in detail until the questions of
`docs/tasks/VEHICLE_ADAPTERS.md` section 3 are answered (what the boards output, the transmit trigger, the
clock, the navigation message). The agent tasks are written up in
[`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md) (adapters for board samples and navigation,
issue `sonar-o7m`) and [`docs/tasks/REAL_DATA.md`](../tasks/REAL_DATA.md) (first real data through the live
chain and the simulator calibration, issue `sonar-sul`).

Where "pass" has no number, none is defined in the repository: record what is measured and put it in the
build spec. A build's own tolerances are in its generated `BUILD.md` (section 4). Every step ends the same
way: the measured value replaces its assumption in the spec and moves to `confirmed`
(`docs/REFERENCE_DESIGN.md`, step 7).

| # | Step | Tool or command | Existing test of the software side | Pass means |
| --- | --- | --- | --- | --- |
| 0 | Ashore: the build's simulated trials | `tools/build_from_spec.py configs/builds/<build>.yaml --out DIR --self-test` | `tests/python/test_buildspec.py` (the generator; the self-tests themselves are not in the suite) | every self-test passes on both engines; read `DIR/self_test.json` for the errors, not only pass or fail |
| 1 | Ashore: the rehearsal sent as board blocks over UDP | command 2 of `DIR/COMMANDS.txt`: `tools/sonar_live.py DEPLOY --emulate <build>_rehearsal --port 0 --out run/` | `test_flank_stream.py::test_emulated_board_over_udp`; `test_live_cpp.py::test_program_takes_blocks_over_udp_with_navigation` | the report equals the `--scenario` run's (command 1) |
| 2 | Host network: socket buffer and port | `sysctl net.core.rmem_max`; deployment `source.buffer_bytes` | `test_flank_stream.py`; `test_hsb.py::test_the_data_socket_watch_finds_the_receivers_socket_and_counts_its_drops` | the granted buffer is at least what was asked (no warning printed): 8.4 to 14.7 MB by build |
| 3 | Bench, one board, no water: capture a known tone on every input | record to WAV; write a sidecar by hand; `tools/inspect_tap.py recording.h5 --plot ping.png` or on the sidecar through `source: {type: wav}` | `test_sources.py` (multichannel and 24-bit WAV, sidecar contradictions); `test_taps.py::test_wav_export_and_stats` | the tone reads at its frequency (confirms the sample rate), word length and full scale as configured, no clipping, every channel alive. Confirms C1, C2, C4, C5 |
| 4 | Channel order and polarity | a tone or pulse into one input at a time; `tools/inspect_tap.py recording.h5 --channel N --plot channel.png` | none for polarity; the calibration reports a per-channel phase (`test_calibration_sync.py::test_calibration_recovers_injected_gain_phase_and_position`) | the signal appears on the expected channel only (the channel-to-board map of `buildspec.board_table`); the same sign on every channel |
| 5 | Simultaneous sampling | one tone into all eight inputs of a board; the phase between channels (`inspect_tap.py --npy`, then the phase at the tone) | none | no delay between inputs, or a fixed one small against 8.3 µs that is then written to `calibration/delay`. Confirms C3 |
| 6 | Noise floor against the model | inputs terminated, then hydrophones in quiet water, no transmit: `tools/fit_noise.py RECORDING --out model.h5 --check` | `tests/python/test_noise_fit.py` | input-referred noise below the sea's: 15 nV/√Hz at the board input for 5 m/s of wind (C8); the wet spectrum near 51 dB re 1 µPa²/Hz at 5 kHz in that wind. Confirms C7 with the reference hydrophone |
| 7 | Several boards: the synchronisation reference, the merge, the clocks | first ashore: `tools/sonar_live.py DEPLOY --emulate <build>_rehearsal --per-board --port 0` (`test_board_streams.py`). Then the reference wired to every board, each board sending its own stream (`source.boards` with the wiring's map); `tools/sonar_live.py` on the streams or on a `wav_watch` directory with `nav: {static: ...}`; read `sync` in the report, the boards' statistics at the end, and with `source.clock: {}` each board's rate estimate | `test_calibration_sync.py::test_sync_recovers_injected_clock_offsets_and_drifts`, `test_synchronised_boards_are_within_tolerance`, `test_reference_bursts_are_present_only_on_the_reference_inputs`; the `rehearsal` self-test | `sync.ok` true; `worst_residual_us` under 8.3 µs for one row and under 0.87 µs between rows; swapping two reference lines does not change the residual; offsets and drifts over an hour inside the assumed 25 ppm; every board's `missing_samples` 0; the capture starts within 0.8 ms of each other's true time (offsets in the first ping); each board's rate (from `sync.drift_ppm` relative to the first, and the reference's from the estimate or a 1PPS) written to `source.boards.clock_ppm`. Confirms F3, F4, F6, I2 |
| 8 | The trigger: transmit instant in the stream | fire the projector's trigger with the amplifier off; check each block's transmit sample index against a trigger line recorded on a spare input | `test_flank_stream.py::test_assembler_recovers_the_pings`; `test_hsb_receive.py::test_a_transmit_beyond_the_block_is_refused` | the index is the trigger's sample, every ping; the ping index counts up by one. Confirms F8 |
| 9 | Projector on, in water, lowest level first: direct-blast timing, clipping, recovery | one ping; `tools/inspect_tap.py recording.h5 --channel NEAREST --plot nearest.png`; then full level. Simulate what was measured: scenarios `popoto_testauv_direct_overload*`, `tools/direct_sound_study.py` | `tests/python/test_direct_overload.py`, `test_blanking.py`; `test_calibration_sync.py::test_direct_path_method_gives_offsets` | the direct arrival sits at distance / c after the transmit sample on each hydrophone (0.17 ms at the face's nearest, 0.26 m, with the projector at the bottom centre since D-321; 1.1 ms at 1.69 m before): confirms D3 and the trigger. The time each input stays disturbed after the pulse goes into `projector.blanking_after_s` and `chain.blanking.recovery_s`; the first reference burst is moved after it (`sync.reference.lead_s`). Nothing is damaged. Confirms C10 |
| 10 | Navigation: mapping, time base, latency | fill a mapping from the unit's interface document; `tools/nav_adapter.py MAPPING --replay LOG --out-file fixes.jsonl`; then live with `--in-udp` | `tests/python/test_nav_adapter.py` (conventions, time offset and rate, both receivers, chain through the adapter equals chain fed directly) | a turn and a roll on the bench come out with our signs; `pings_without_nav` stays 0 and `pings_without_velocity` never appears in the report; the unit's latency is in `time.offset_s`. In water: a source at known depth with the platform level and rolled; an elevation error that follows the roll is the attitude source or its time stamp (`BUILD.md` step 9). Confirms G2 to G5, G8 |
| 11 | Lever arm and mounting rotation | survey; `nav.lever_arm_m`, `nav.mount_rpy_deg` in the deployment file | `tests/python/test_nav_lever_arm.py`; `test_live_cpp.py::test_program_moves_navigation_to_the_array_by_the_lever_arm` | the values are surveyed ones, with their accuracy noted. Confirms G7 |
| 12 | If the Sensor Bridge path is chosen: loopback on the target computer | `tools/build_hsb.sh /opt/hsb`; `tools/sonar_live_hsb.py serve --scenario flank_target_1km --ip 127.0.0.1` (that scenario needs Bellhop); `tools/sonar_live_hsb.py receive DEPLOY --hololink 127.0.0.1 --report out.jsonl` with `--chain-omp-threads`, `--socket-buffer` | `test_hsb.py::test_loopback_through_sensor_bridge_gives_the_direct_chains_reports`, `test_loopback_of_a_scenario_the_board_simulates_gives_the_direct_chains_reports` (need `GPUSONAR_HSB=1`) | `receive` exits 0; `frames_lost` 0; reports equal the direct chain's (largest difference 0.0); then the same at the build's channel count and rate: `test_hsb.py::test_loopback_at_a_popoto_builds_channel_count_and_rate_gives_the_direct_chains_reports` (each build's shortest trial and deployment file, `--queue` 4 s of stream). In the containers it lost frames at every Popoto row count (D-186), at the start of the run only (D-187, D-188), so on the target computer first run `tools/hsb_host_check.py` and set what it reports (Sensor Bridge's `rmem_max`, `--socket-buffer`, an isolated receiver core; `docs/DEPLOYMENT.md`, "Checking a host and making the measurement"), make the opt-in study it prints, and expect the test to pass with no loss after the first 0.25 s of stream. A real board must start streaming at least 0.25 s before the first transmit that matters |
| 13 | Compute on the chosen computer | `SONAR_CMAKE_ARGS="-DSONAR_ENABLE_CUDA=ON" tools/test.sh`; `python3 tools/benchmark.py --backend cuda --scale 1 --out FILE.json`; `PYTHONPATH=python python3 tools/popoto_elevation_bench.py --full-rate --backend cuda` | the whole suite; `docs/JETSON.md` | the suite passes on the machine; a full-length ping takes less than the ping interval (17.9 s on the face, 2.8 s on the test AUV) with margin; `processing_seconds` in the report stays under it in a rehearsal. Confirms K1 |
| 14 | In water, static: a known target at a surveyed range and bearing | `tools/sonar_live.py DEPLOY` with `nav: {static: ...}`; keep the recording | `test_live.py`, `test_live_cpp.py` (the chain on simulated pings) | range and bearing as surveyed; a bearing mirrored about broadside means `chain.look` is wrong; SNR against the build's budget at that range (`hardware_builds.json`): a shortfall of more than a few dB is sensitivity, source level or noise |
| 15 | Channel calibration | the target or a source at three bearings; `calibrate.estimate_channel_errors`, `calibrate.store_calibration` (`python/gpusonar/calibrate.py`) | `test_calibration_sync.py::test_calibration_recovers_injected_gain_phase_and_position`, `test_applying_the_calibration_restores_the_beam` | per-channel gain, phase and position stored with the sonar; the beam after calibration is the designed one |
| 16 | Stacked rows: each row alone, row offsets, elevation | `chain.dead_channels` naming the other rows; a source at three known depths: `estimate_channel_errors(..., planar=False)`; then `depth_m` against truth, level and rolled 5° | `tests/python/test_elevation.py` (rows found from positions, a row out of place, dead hydrophone, board and row) | the same detections from every row; row offsets recovered; depth within the stated sigma |
| 17 | First calibration against the simulator | a passive recording into `tools/fit_noise.py`, its model into a scenario (`receiver: {ambient_noise: {model: fitted, file: model.h5}}`); a scenario set to the trial's geometry through `tools/sonar_live.py DEPLOY --scenario NAME --out DIR`; for FLS logs and SAS images `tools/calibrate_sim.py` | `tests/python/test_noise_fit.py`, `test_simcal.py`; `docs/SIM_CALIBRATION.md` | the simulated run's range, bearing and SNR of the known target against the real run's, with the differences recorded (`docs/tasks/REAL_DATA.md` sections 5 and 6 say what to do when they disagree) |
| 18 | Feed back | edit the spec's values and `confirmed` lists; `tools/build_from_spec.py --write-shipped`, then `--check-shipped`; step 0 again; `tools/handoff_hardware.py`, `tools/build_diagrams.py`, `tools/parts_list.py` | `test_buildspec.py::test_shipped_specs_are_valid_and_the_committed_files_are_what_they_generate`, `test_status_of_a_field_flows_into_unconfirmed` | the generated files, diagrams and this file's tables show measured values and shorter `unconfirmed` lists |

Under way, after these: keep every recording; each replays through the same chain with other settings
(`tools/sonar_live.py DEPLOY --replay FILE.h5`). An optional dive through the water column before a search
improves only the depth in metres at range (`BUILD.md` step 11).

## 8. Open hardware work and decisions

Issue ids are from `.beads/issues.jsonl` as exported on 2026-11-26 (the tree of D-201); "none" means no issue exists for the
item. Decisions wait on the owner; work items wait on a decision or on hardware.

**Decisions for the owner**

| Decision | Blocks | Question | Issue |
| --- | --- | --- | --- |
| What the boards output and which of the three sample paths to build (files, a forwarder to `GSFB`, a native decoder) | the live path on real boards | VA-1, VA-9 | `sonar-o7m` (open, P1) |
| Converter facts from the maker: sample rate, word length, simultaneous sampling, behaviour at 4 to 6 kHz, gain options, absolute maximum input | items 1, 2 and 7 of section 1 | S-2, S-3, VA-2, VA-7 | `sonar-o7m` covers recording the answers; no issue for asking the maker |
| Batched Popoto boards (4, 8, 12; 15 on the 3 x 40) or the plan's custom 32-channel board with one clock | the synchronisation hardware, the harness | S-3 | none |
| Reference wiring: summed into a hydrophone input (the builds) or a dedicated input (the plan, `popoto_4x7`) | 32 or 28 hydrophones on four boards; the summing circuit | VA-6 | none |
| Two rows or three on the face; one row first | boards and hydrophones bought | S-1 | `sonar-k29` (in progress: the stacked-rows work) |
| The projector: named (Neptune T170, D-320) and placed (bottom centre of the face, D-321); open: the ring's level at 4-6 kHz and above 6 kHz, its duty at 10.6 % and 19.1 % against the 10 % rating, the vertical pattern of a ring and of a stack (and so the true direct sound), stack spacing and mutual coupling, cavitation at 210 dB and the stack's minimum depth, the amplifier for one, two and four rings; protection of the inputs and their overload recovery | reach; blind range; survival of the inputs | S-4, the T170 supplier questions in `docs/STATUS.md` | none |
| Which face: the default 3 x 32 (96 channels, 12 boards) or the alternate 3 x 40 (120 channels, 15 boards; holds the 12 km hulls only with two or four rings) | boards, hydrophones, the harness, the projector stack | D-322; `docs/tasks/FACE_3X40_STUDY.md` | none |
| The hydrophone | C7, C8, depth rating | none numbered | `sonar-mu3` (open, P2) |
| The transmit trigger and the clock that stamps samples and navigation | every time stamp | VA-4, VA-5, VA-11 | `sonar-o7m` |
| The navigation unit's documents; the test AUV's unit; a tilt sensor on the frame | pose and attitude | S-5, S-6, VA-10 to VA-15 | `sonar-o7m` |
| The computer and the storage volume; raw or decimated recording | real time, 45 to 138 GB an hour (158 GB on the 3 x 40) | S-10 | `sonar-3s7` (in progress: performance model and Jetson) |
| A header field for the sample word length (a format change) | the block format before boards use it | S-13 | none |
| Answered 2026-11-25 (D-184): the per-board block's board id (flag bit 1, u16 at offset 44) is kept, and a board's missing part drops the ping by default (`zero` on request) | the forwarders; how a dead board costs pings | VA-3, VA-8 | none |
| How the boards' capture starts are stamped (PTP, 1PPS, NTP) and whether their sample clocks are disciplined | per-board streams need starts within about 0.8 ms; free-running clocks drift apart (D-185) | VA-4, VA-11, S-30 | `sonar-9a2` (open, P2) |
| The grating lobe beyond ±42° at 6 kHz: limit the steering sector, change the pitch, or accept | false bearings at the top of the band on five of six builds | S-31 | `sonar-68e` (open, P2) |
| Receive windows, where the boards sit, the 7 m zone | harness lengths, ping interval | S-11 | none |
| May confirmed hardware facts and real captures' derived numbers be committed | where confirmed values live | VA-16, VA-17, RD-8, RD-9 | `sonar-o7m`, `sonar-sul` |

**Work, once decided or once hardware exists**

| Work | State | Issue |
| --- | --- | --- |
| Board adapter (sidecar writer, forwarder or native source) and the navigation mapping for the vehicle's unit | not started; blocked on the answers above | `sonar-o7m` (open, P1) |
| First real data: a Popoto recording through the live chain; an FLS log or SAS image through the simulator calibration | not started; no data in hand | `sonar-sul` (open, P1) |
| Lever-arm correction of the array's velocity (ω × lever arm); needs attitude rates in the datagram or an estimate from successive fixes | open | `sonar-0ca` (open, P3) |
| The generated deployment files do not carry `nav.lever_arm_m` and `nav.mount_rpy_deg`; the sound-speed sensor is assumed at the navigation unit | open | `sonar-vjq` (open, P4) |
| Should deployments whose source has no time stamps set `tracker.ping_interval_s` | open | `sonar-y7k` (open, P4) |
| Receive: `reorder_blocks` and `max_held_bytes` are not options; the passive assembler does not reorder; the frame-number width of Sensor Bridge's receiver is an assumption | open | `sonar-thu` (open, P3) |
| Sensor Bridge: the idle stop is exercised only by contrived runs on a GPU; a clean shutdown when the board has gone | open | `sonar-3wd` (open, P3) |
| Sensor Bridge: repeat the pace table on an L4 | open | `sonar-e2u` (open, P4) |
| Sensor Bridge: the OpenMP thread cap assumes Holoscan's single-thread scheduler | open | `sonar-vmm` (open, P4) |
| Sensor Bridge: `serve --backend cuda` (the emulated board simulates on the host; `flank_patrol` takes more than 25 minutes) | open | `sonar-l6j` (open, P3) |
| Holoscan integration: the reference's SDK build (Sensor Bridge 2.7.0, Holoscan 4.4.0, six patches), a rig run, the RoCE receiver | not done | `sonar-l59` (in progress) |
| Performance on a DGX Spark or a Jetson; `docs/JETSON.md` is untested | not done | `sonar-3s7` (in progress) |
| Keep the live chain's fine map on the device from beamformer to detector (2.8 to 3.6 ms a ping on an L4) | open | `sonar-1m4` (open, P3) |
| Design of the synchronisation reference generator, its lines and the summing circuit | not started | `sonar-mu3` (open, P2) |
| Input protection and the bench measurement of recovery against overload level | not started | `sonar-mu3` (open, P2) |
| Mechanical design: face or frame, fairing, mounting tolerance (1 mm out of plane is 0.038°), connectors, penetrators, 500 m rating | not started | `sonar-mu3` (open, P2) |
| Power budget: boards, reference generator, amplifier, computer, network | no figure exists | `sonar-mu3` (open, P2) |
| A Sensor Bridge loopback at a Popoto build's channel count and rate (32 to 96 channels at 102.4 kHz) without loss: run (D-186); the loss is at the start of the run (D-187, D-188) and the test passes on that; the run on a host with Sensor Bridge's socket setup, and the RoCE receiver, wait on a real host (`tools/hsb_host_check.py`, D-189); nothing enforces the 0.25 s lead | start-up loss located and accepted; the host measurement not made | `sonar-02c` (open, P2), `sonar-a75` (open, P3); `sonar-x8v` closed |
| Per-board frames through Sensor Bridge at a Popoto build's rate; the Holoscan listen path against the program's `--listen`; the clock-rate keys on a whole-array stream | done in D-285 (`sonar-pnyv` closed): whole-array `clock_ppm` and `clock` honoured across Holoscan and `receive` (refused with `boards` and `--listen`), Holoscan `--listen` matches `sonar_live --listen` (`decimate`, `blanking`, `tonal`), 4-board Popoto loopback measured on L4 (`1024 frames/s`, `4/4` pings, `0.089 ms` median delay; `8` and `12` boards hit `LinuxReceiverOp` `pages <= 4096` cap when `queue_frames` is `8192` / `12288`) | `sonar-sjvq` (open, P3); `sonar-pnyv` closed |
| A board that speaks the Sensor Bridge protocol (FPGA with its IP, or a microcontroller on the emulator's HAL): needs the owner's approval before any FPGA or firmware work | not designed | `sonar-57w` (open, P3) |
| Disciplining or correcting `transmit.time_ns` against a board clock's drift (section 6.4) | done in software for a configured rate (`clock_ppm`, D-185); the arrival-time estimate is opt-in and untested on a real network; the boards' rates are not measured | none |
| Aligning per-board streams by each board's own transmit mark instead of capture starts and rates (needs the trigger on every board); correcting ranges for a board clock's rate | not done; proposed by D-184, D-185 | `sonar-9a2` (open, P2) |
| The Holoscan source operator (`libs/holoscan_ops` `UdpSourceOp`), `sonar_live_hsb.py receive` and `build/bin/sonar_live --listen` took a whole-array stream only | done (sonar-bwu): each merges `stream_boards` / `source.boards` in-process; through Sensor Bridge every frame is one board's block on one data channel (`DEPLOYMENT.md`, "Several boards: one stream each"). Open: how per-board streams reach a Sensor Bridge host (one data channel for all boards or one per board); one per board needs a setting that does not exist | none |
| The FLS and SAS front ends: arrays, projectors, converters, a transmit chain at sonar frequencies | not started | `sonar-mu3` (open, P2; the reading notes' questions HN-1 to HN-13) |

Follow-ups proposed by this file when it was written were filed on 2026-11-24 and 25: `sonar-mu3` (the
synchronisation reference generator, input protection, power, mechanical and depth rating, FLS and SAS front
ends, the hydrophone), `sonar-68e` (the grating lobe; owner question S-31), `sonar-9a2` (board timing; S-30),
`sonar-57w` (a board on the Sensor Bridge path). The rows still marked "none" have no issue of their own.
