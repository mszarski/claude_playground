# Open Datasets for Calibrating and Validating `gpusonar` (`FLS` / `SAS` / `Popoto`)

Status: first-hand audit and format/physics mapping on 2026-12-03 (`sonar-jqzq`), extending
`docs/tasks/REAL_DATA.md` and `docs/OPEN_SOURCE.md`. Source tags follow `docs/REFERENCES.md`:
`confirmed` (read first-hand in the primary paper, metadata card, or repository),
`via secondary` (read in an open survey or citing article), `ours` (our derivation or tool),
and `unconfirmed`.

**Binding rules (`AGENTS.md`, `docs/tasks/REAL_DATA.md` §7):**
- **Never commit or redistribute downloaded dataset files** in git. Keep downloaded archives
  outside the worktree and inspect them locally with `tools/open_data_inspect.py` (`ours`,
  offline by default).
- **Never guess gains or geometry**: when front-end gains, source level, or hydrophone
  sensitivity are unknown or normalized out, calibrate in **relative** mode
  (`tools/calibrate_sim.py fls --levels relative --anchor ...`, or `calibrate_sas_image`).
- **Copyleft separation**: companion readers under GPL/LGPL (for example `tblanford/airsas`,
  `GPL-3.0`) are reference reading or separate-process tools only — never copied or linked into
  `libs/` or `python/gpusonar/`.

---

## Honest Summary Up Front: What Public Open Data Covers vs What It Misses

1. **What can be tested end-to-end right now on open data:**
   - **Full SAS raw-element-to-image-to-calibration chain (`AirSAS` + `PICMUS`; `PICMUS` is medical ultrasound, not sonar):** Penn State's
     in-air `AirSAS` HDF5 benchmark (`10–30 kHz`, $c \approx 343\text{ m/s}$, $\lambda \approx
     1.72\text{ cm}$) ships raw 4-microphone waveforms, micrometer actuator/laser ground truth,
     passive `noise*.h5` scans, and 3-D CAD targets, exercising `core.to_baseband`,
     `core.pulse_compress`, `motion.estimate_motion`, `recon.sas_image`,
     `simcal.calibrate_sas_image`, `sim/mesh_targets.py` (`PO+SBR`), and `tools/fit_noise.py`
     without modification once `sound_speed = 343.0` is set (`ours`, verified in
     `tests/python/test_open_data_calibration.py`).
   - **SAS seabed speckle & shadow-floor calibration (`SASSED`):** NSWC PCD's 129 single-look
     complex (`1001 × 1001`) high-frequency SAS tiles exercise `simcal.calibrate_sas_image`
     across sand, mud, sea grass, rock, and ripple textures without 8-bit display clipping.
   - **FLS polar range-profile & tank/turntable target-shadow calibration (`SOVIS`, `SubPipe`,
     `Marine Debris FLS`, `UATD`, `.oculus` / `.aris`):** polar `[range, beam]` logs feed
     `simcal.observe_frames` (`tools/calibrate_sim.py fls --frames`), while controlled tank and
     turntable sequences validate `MeshBVH` highlight-to-shadow geometry.
   - **Popoto `10–38 kHz` active multipath + `1–4` hydrophone passive noise & ship signatures
     (`Watermark BCH1/NOF1/NCS1` + `MBARI MARS` / `ShipsEar` / `DCLDE` + `SWellEx-96`):**
     convolving a Popoto LFM/HFM pulse with `Watermark BCH1` (`4` hydrophones at `32.5–37.5 kHz`,
     `800 m` range, `20 m` water depth) yields a real-ocean 4-channel active multipath/fading
     ping stream; `MBARI MARS` (`256 kHz`), `ShipsEar` (`52.7 kHz`), and `DCLDE` (`96–500 kHz`,
     including 4-hydrophone tetrahedral arrays) cover Popoto's `18–38 kHz` band for
     `tools/fit_noise.py` and `ship_signature`; `SWellEx-96` (`64`-el VLA, `27`-el HLAs, CTDs,
     GPS ship tracks) validates shallow-water `KRAKEN`/`SCOOTER`/`PyRAM` waveguides and
     multi-channel passive tracking below `1.5 kHz`.
2. **What public open data does NOT have (see §4 for details):**
   - No public open archive distributes raw `32–96`-channel `18–38 kHz` *active* AUV flank-array
     element `.h5` recordings over `5–12 km` with multi-board clock drift and synchronized INS/DVL.
   - Most FLS computer-vision benchmarks distribute 8-bit log-compressed Cartesian PNGs with
     unlogged firmware TVG rather than linear raw element voltages.
   - Most academic sonar/channel datasets omit absolute electroacoustic calibration (`SL`,
     receive sensitivity), restricting `simcal` to `--levels relative` unless calibration tables
     are explicitly supplied (`AirSAS`, `Smart Ocean`).

---

## Master Comparison Table

| Dataset | Institution / Citation | Licence & Status | Modality & Band | Channels / Geometry | File Format | What It Calibrates in `gpusonar` | Direct Compatibility / Caveats |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **SOVIS (`Oculus M750d`)** | NTNU Trondheimfjord (Blueye X3 + Oculus M750d, 2026) | `CC BY-SA 4.0` data; `MIT` decoder (`via secondary`) | FLS, `750 kHz` / `1.2 MHz` | `256–512` polar beams, `130° × 20°` FOV (matches `fls_750k`) | Raw Oculus messages / polar tables + RGB pairs | `calibrate_fls` (`--frames`, relative), range-profile & fish/clutter SNR | Beamformed polar magnitudes (not raw 64-element RF); use `--levels relative` |
| **SubPipe** | OceanScan-MST / Aarhus Univ. (Álvarez-Tuñón et al., OCEANS 2024; `zenodo.12666132`) | Custom academic attribution notice on Zenodo (`confirmed`) | SSS + FLS (`Oculus M750d` on LAUV) + RGB/INS | Pipeline inspection AUV transects | Rendered PNGs + COCO/YOLO + nav logs (`~80 GB` full, `12/16 GB` mini) | `calibrate_fls` (`from_display_db` relative), `cable`/`cylinder` scene & shadow geometry | Public subsets emphasize rendered waterfall/fan images; undo display dB scale first |
| **Marine Debris FLS (Watertank, Turntable, Quarry)** | Heriot-Watt / DFKI (Valdenegro-Toro & Singh et al., `arXiv:2108.06800`, `arXiv:2503.22880`; `zenodo.15101686`) | Public Zenodo open release (`confirmed` DOI; verify Zenodo licence tag) | FLS (`ARIS Explorer 3000`), `3.0 MHz` | `128` lens beams, `3×2×4 m` tank, `360°` turntable, flooded quarry | Polar/fan PNGs + masks (`1,868` tank, `2,150+` turntable, `~7,000` quarry); captured as `.aris` | `sim/mesh_targets.py` (`PO+SBR` aspect glints over `360°`), `MeshBVH` shadow length, tank multipath (`pool`) | Public download ships projected PNGs rather than raw `.aris`; firmware gain baked in |
| **SoundMetrics ARIS / DIDSON Fishery & UXO Logs** | NOAA / IFREMER / UXO-2024 (Handegard 2008; Lagarde et al. `PMC9956004`; `uxo-dataset2024`) | US Gov Public Domain (NOAA) / `CC BY 4.0` (`confirmed` / `via secondary`) | Acoustic-lens FLS, `700 kHz`, `1.1 / 1.8 / 3.0 MHz` | `48`, `96`, or `128` lens beams over `28°–29°`; `512–2048` range samples | Binary `.aris` (`0x00534c46`) & `.ddf` polar `[range, beam]` frames | `simcal.observe_frames` (`fls --frames`), stationary background vs moving targets | Physical lens forms beams in hardware (no raw element phase); `open_data_inspect.py` reads `.aris` header |
| **UATD & SeabedObjects-KLSG** | Pengcheng Lab (`Sci. Data` 9:739, 2022) / KLSG (`Oculus M1200d`) | `UATD`: `CC BY 4.0` (`confirmed`); `KLSG`: academic use (`via secondary`) | FLS, `720 kHz / 1.2 MHz` (Gemini & Oculus `M1200d`) | Multibeam FLS (`3–40 m` range; cubes, spheres, cylinders, tyres, wrecks) | Raw polar + Cartesian BMP/PNG (`7,600` in UATD; `447` in KLSG) | Canonical target shapes (`sphere`, `cylinder`, `box`) highlight/shadow contrast | Check per-frame range window; use relative levels |
| **Penn State `AirSAS`** | Penn State ARL (Blanford, Brown et al., *Sci. Data* 11:1203, 2024; `PMC11538465`; Figshare `26961892`) | Paper `CC BY-NC-ND 4.0` (`confirmed`); MATLAB repo `GPL-3.0` (`confirmed`, not copied); check Figshare data licence | In-air SAS, `10–30 kHz` LFM ($f_c = 20\text{ kHz}$, $\lambda \approx 1.72\text{ cm}$ at $c \approx 343\text{ m/s}$) | `1` speaker (`1.91 cm`) + `4` mics (`3` vertical interferometric + `1` bistatic at `45 cm`) on precision rail | `.h5` (`scenes/*.h5` + passive `noise*.h5`): raw waveforms, rail/laser pose, $T$/RH, SLC | **Full SAS chain**: `to_baseband` $\to$ `pulse_compress` $\to$ `estimate_motion` $\to$ `sas_image` $\to$ `calibrate_sas_image` + `MeshBVH` + `fit_noise.py` | Set `sound_speed = 343.0`; non-commercial restriction on article (`CC BY-NC-ND 4.0`) — verify Figshare terms |
| **NSWC `SASSED` & CMRE `MUSCLE` Tiles** | NSWC PCD (Cobb & Zare 2014, Mendeley `s5j5gzr2vc`) / NATO CMRE (`MUSCLE` `300 kHz`) | `SASSED`: Approved for Public Release / Mendeley CC (`confirmed`); `MUSCLE`: restricted raw, open paper tiles | High-frequency underwater SAS (`100–300 kHz`) | Post-beamformed `1001 × 1001` single-look complex (`SLC`) snippets | Complex `.mat` / `.npy` / `.tif` + texture masks (`129` snippets) | `simcal.calibrate_sas_image`: `scintillation_index`, `cell_area_m2`, `density_per_m2`, `shadow_below_seabed_db` | Post-beamformed imagery only (no raw element pings); uncalibrated overall gain (handled natively) |
| **PICMUS** | CREATIS / IEEE IUS 2016 (Liebgott et al.; HF `zeahub/picmus`) | `picmus-free-use` with citation (`confirmed` in `OPEN_SOURCE.md` §3.4) | Plane-wave RF/IQ ultrasound, `5.2 MHz` ($c = 1540\text{ m/s}$) | `128`-element linear array (`L11-4v`), `75` steering angles | `zea` HDF5 (`.hdf5`) | `PicmusSource` (`sources/picmus.py`) $\to$ `BpKernel` element-level DAS, point FWHM, cyst CNR | Already wired in `gpusonar`; medical mm-scale geometry rather than seabed multipath |
| **FFI `Watermark` (`BCH1`, `NOF1`, `NCS1`, `KAU1/2`)** | FFI Norway (van Walree et al., IEEE J-OE 2017; Socheleau et al. `hal-01404491`) | Free public download (`770 MB` zip); no licence file inside (`confirmed` in `OPEN_SOURCE.md` §3.13) | Measured ocean $h(t,\tau)$: `BCH1` `32.5–37.5 kHz`; `NOF1/NCS1` `10–18 kHz`; `KAU1/2` `4–8 kHz` | `BCH1`: **`4` hydrophones** (`3,4,5,6 m` depth, `800 m` range, `20 m` water); `NOF1/NCS1`: `1` rx; `KAU1/2`: `16` rx | MATLAB v5 `.mat` (`h`, `fs_t`, `fs_tau`, `fc`, `V0`) | Active Popoto LFM/HFM convolution (`synthesize_watermark_ping_records`), `timespread.py`, multipath/Doppler fading | Correlative soundings without wind/SSP/sediment logs; Doppler wraps above $\pm f_{s,t}/2$ |
| **UACR v1.0 & SFI Smart Ocean** | `uwa-channels` (`zenodo.21287414`) & FFI Smart Ocean (`doi:10.21227/3aa6-4k33`) | Both `CC BY 4.0` (`confirmed`; Smart Ocean requires IEEE DataPort login) | `UACR`: `12.5 kHz` (`SPACE'08` + 5 sites); `Smart Ocean`: `4–8`, `9–14`, `24–32 kHz` | `UACR`: up to `12` rx + noise `.mat`; `Smart Ocean`: `2` rx (`274 m`, `1020 m`) + CTD + chart | `.mat` (`h_hat`) / raw `.wav` + `CTD.csv` | `channel_replay.py`, `sim/basin.py` fjord reverberation, `fit_noise.py` heavy-tailed `K` noise | Smart Ocean `24–32 kHz` band overlaps Popoto directly, but download is login-gated (`fetch_channels.py --from-hf`) |
| **SWellEx-96** | MPL / Scripps (Booth et al. 2000, `swellex96.ucsd.edu`) | Public academic archive (`via secondary`) | Shallow-water passive & multi-tone (`49–400 Hz` combs + surface ship), $f_s = 1.5\text{ / }3.28\text{ kHz}$ | `64`-el VLA (`1.875 m` pitch), `64`-el `45°` TLA, two `27`-el HLAs (`HLA N/S`), 50+ CTDs | Multi-channel binary `sio` / `.wav` conversions + ASCII CTD & GPS logs | `4`-ch subarray `fit_noise.py`, passive `ship_signature` (`DEMON` + tonals), `LiveChain` bearing tracks, `KRAKEN`/`PyRAM` TL | $f_s \le 3276.8\text{ Hz}$: **cannot** test `23 kHz` $\text{MgSO}_4$ absorption or Popoto active chirps |
| **HF Passive Archives (`MBARI MARS`, `ShipsEar`, `SanctSound`, `ONC`, `DCLDE`)** | MBARI (`AWS`), Univ. Vigo (Santos-Domínguez 2016), NOAA NCEI, ONC, Scripps/NOAA DCLDE | `MBARI`: `CC BY 4.0`; `NOAA`/`DCLDE`: Public Domain (`CC0`); `ShipsEar`: academic (`via secondary`) | Broadband passive ocean & vessel noise: `ShipsEar` `52.7 kHz`; `SanctSound` `48–384 kHz`; `MBARI` **`256 kHz`**; `DCLDE` `96–500 kHz` | `1`-ch (`MBARI`, `ShipsEar`, `SanctSound`) & **`4`-hydrophone tetrahedral / towed arrays** (`DCLDE`, `ONC`) | `.wav` / `.flac` + AIS / wind metadata | `tools/fit_noise.py` at Popoto `18–38 kHz` (`23 kHz` band!), `ship_signature` cavitation slopes, 4-ch noise coherence & `K`/`SαS` click tails | Note: `DeepShip` is $f_s = 32\text{ kHz}$ (Nyquist `16 kHz`, below Popoto); pick `fs >= 48 kHz` (`ShipsEar` / `MBARI` / `DCLDE`) |

---

## 1. Forward-Looking Sonar (`FLS` — `120 kHz` to `3.0 MHz`)

### 1.1 Blueprint Subsea Oculus Logs (`M750d` / `M1200d` — `SOVIS`, `SubPipe`, `SeabedObjects-KLSG`, `UW-Oculus`)

- **Hardware correspondence to `gpusonar`:** The Blueprint Subsea `Oculus M750d` operates at
  `750 kHz` (`130°` horizontal sector × `20°` vertical beamwidth, `256` or `512` beams, range up to
  `40 m` in `750 kHz` mode and `1.2 MHz` in dual-frequency mode, `via secondary`), matching the
  centre frequency, sector width, and range window of `configs/sonars/fls_750k.yaml` (`650–850 kHz`,
  `120°` sector, `1–50 m` range, `confirmed` in repo).
- **Raw `.oculus` polar logs vs 8-bit Cartesian PNGs (critical distinction):**
  - Native `.oculus` files and ROS `marine_acoustic_msgs/ProjectedSonarImage` bags (`OPEN_SOURCE.md`
    row 109, `BSD-3-Clause`, `confirmed`) begin each ping packet with `OculusMessageHeader` magic
    `0x4f53` (`uint16` little-endian `'S','O'`) followed by `SimplePingResult` (`msgId = 0x0023`),
    which preserves linear polar `[n_ranges, n_beams]` 8/16-bit amplitudes, exact per-beam bearing
    look-up tables, sound speed, and range resolution (`tools/open_data_inspect.py` inspects this
    header offline). Note from `OPEN_SOURCE.md` row 110 (`confirmed`): UW APL's `liboculus` parses
    live network packets rather than Viewpoint-wrapped `.oculus` disk logs, whereas MIT-licensed
    Python decoders in **SOVIS** (`69,481` camera-sonar pairs and `106,059` raw `M750d` pings across
    17 Trondheimfjord dives, `CC BY-SA 4.0`, `via secondary`) unpack raw Oculus ping tables directly.
  - By contrast, **SubPipe** (`doi:10.5281/zenodo.12666132`, Álvarez-Tuñón et al., OCEANS 2024,
    `confirmed`) and **SeabedObjects-KLSG** (`Oculus M1200d` ship/aircraft targets, `via secondary`)
    distribute rendered 8-bit grayscale images in which firmware time-varying gain (TVG) and log
    display compression are already baked in. Passing 8-bit display PNGs straight into linear power
    calibration biases scattering offsets; undo known linear-in-dB display mappings with
    `simcal.from_display_db(grey, db_min, db_max)` and always run `calibrate_fls` with
    `levels="relative"`.
- **Calibration recipe (`tools/calibrate_sim.py fls --frames`):**
  1. Inspect the `.oculus` file or exported `.npz` locally:
     `PYTHONPATH=python python3 tools/open_data_inspect.py /path/to/dive.oculus`
  2. Export linear polar beam intensity `intensity = amplitude.astype(float) ** 2` (`[frame, range,
     bearing]`), `ranges` (m), and `bearings_deg` into `/tmp/oculus_frames.npz` (outside git).
  3. Copy `configs/scenarios/fls_120k_transit.yaml` to a private scenario override with
     `sonar: fls_750k`, dive `water_depth_m`, sonar depth/pitch, and `reverberation` boundaries,
     then fit relative boundary-to-noise offsets:
     ```bash
     PYTHONPATH=python python3 tools/calibrate_sim.py fls \
       --frames /tmp/oculus_frames.npz --scenario /tmp/my_m750d_dive.yaml \
       --anchor boundary:0 --out /tmp/m750d_cal.yaml --plot /tmp/m750d_fit.png
     ```

### 1.2 SoundMetrics `ARIS` / `DIDSON` Fishery, Dam & UXO Logs (`.aris` / `.ddf`)

- **Instrument physics & header layout:** SoundMetrics `DIDSON` (`1.1 / 1.8 MHz`, `48` or `96`
  beams over `29°`, `.ddf`, `confirmed` via Bothmann 2016 & NOAA reports) and `ARIS Explorer 1800 /
  3000` (`0.7 / 1.1 / 1.8 / 3.0 MHz`, `48–128` beams over `28°`, `.aris` magic `0x00534c46` =
  `"FLS\0"`, `confirmed` via Lagarde et al. `PMC9956004` & `arXiv:2108.06800`) focus sound through a
  physical multi-element polymethylpentene acoustic lens before detection. Consequently, **no raw
  element phase exists on disk** — the "raw" file is a sequence of calibrated-geometry polar
  `[samples_per_channel, num_raw_beams]` intensity/amplitude frames with `windowStart` (m),
  `windowLength` (m), `sampleRate` (Hz), and `receiverGain` (dB) stored in the 1024-byte file header.
- **Public datasets:** NOAA Fisheries Bering Sea / California steelhead `.ddf` archives (US Gov
  Public Domain, `confirmed`), Mauzac & Port-La-Nouvelle `ARIS Explorer 1800` river monitoring
  (`PMC9956004`, `CC BY 4.0`, `confirmed`), and `uxo-dataset2024` (`ARIS 3000`, `>74,000` frames of
  three UXO targets with camera trajectories, `via secondary`).
- **What it calibrates in `gpusonar`:** Range-profile reverberation slope (`simcal.observe_frames`
  in `relative` mode) and multi-frame background subtraction / tracker false-alarm statistics in
  cluttered river and harbour bottoms.

### 1.3 Controlled Tank & Turntable Datasets (`Marine Debris FLS` & `UATD`)

- **Datasets:**
  - **Marine Debris FLS** (Valdenegro-Toro, Singh et al., Heriot-Watt Ocean Systems Lab & DFKI,
    `arXiv:2108.06800`, `arXiv:2503.22880`, Zenodo `doi:10.5281/zenodo.15101686`, `confirmed`):
    `ARIS Explorer 3000` (`3.0 MHz`) in a **`3 × 2 × 4 m` laboratory watertank** (`1,868` pixel-labeled
    frames across 11 debris/distractor classes: cans, bottles, tyres, chains, valves, propellers,
    plus tank walls), a **controlled `360°` yaw turntable** (`2,150–2,471` frames of 12 rotating
    objects at fixed range and depression angle), and a **flooded quarry** (`~7,000` frames).
  - **UATD** (Xie et al., *Scientific Data* 9:739, 2022, `doi:10.1038/s41597-022-01854-w`,
    `CC BY 4.0`, `confirmed`): `7,600` multibeam FLS frames (`Tritech Gemini 720ik / 1200ik`, `3–40 m`
    range) including canonical calibration primitives (**cube, sphere, cylinder**) alongside tyres,
    cages, and ROVs in tank and lake trials.
- **What they validate in `gpusonar`:** Controlled tank dimensions (`scene: [{type: pool, ...}]`)
  and known target range/altitude/aspect allow direct geometric validation of:
  1. `MeshBVH` shadow length $\Delta r_{\text{shadow}} = h_{\text{target}} \cdot r / z_{\text{sonar}}$
     and shadow edge sharpness (`sim/mesh_targets.py`, `PHYSICS_NOTES.md` §38), and
  2. Planar-triangle Kirchhoff (`PO`) + 2/3-bounce ray-tube `SBR` specular glint flashes versus
     turntable yaw angle (`0°–360°`).

---

## 2. Synthetic Aperture Sonar (`SAS` — `20–450 kHz` & Scaled Ultrasonic `AirSAS`)

### 2.1 Penn State `AirSAS` — Best End-to-End Open Dataset for the Full `gpusonar` SAS Chain

- **Source & contents (`confirmed` via Blanford et al., *Scientific Data* 11:1203, 2024,
  `doi:10.1038/s41597-024-04050-0`, `PMC11538465`; Figshare `doi:10.6084/m9.figshare.26961892`):**
  Collected by Penn State ARL on a precision Parker linear actuator inside an indoor auditorium:
  - **Waveform & array:** `20 kHz` LFM sweep (`10–30 kHz`, $B = 20\text{ kHz}$) from a `1.91 cm`
    aperture loudspeaker ($\pm 25^\circ$ elevation tilt) into **4 simultaneously digitized
    microphones** (`GRAS` factory-calibrated: 3 vertically stacked beside the projector for
    interferometry + 1 bistatic receiver `45 cm` away for near-field bistatic SAS).
  - **Ground truth & `.h5` layout:** Per-ping actuator encoder + laser-rangefinder transducer
    coordinates, Thorlabs temperature & relative-humidity logs ($c \approx 343\text{ m/s}$),
    dedicated zero-drive **`noise*.h5`** ambient/electronic noise scans, reconstructed complex SAS
    images, and 4 target classes (**solid polyurethane spheres, hollow aluminum spherical shell,
    3-D block letters `O` and `Q`**) across 4 incremental environments (**free-field, proud on
    planar floor, proud on rough interface, partially buried in rough interface**).
- **Exact wave-physics equivalence to underwater SAS (`ours`):**
  At $c_{\text{air}} = 343.0\text{ m/s}$ and $f_c = 20\text{ kHz}$ ($B = 20\text{ kHz}$):
  $$\lambda = \frac{c_{\text{air}}}{f_c} = 1.715\text{ cm}, \qquad \Delta r = \frac{c_{\text{air}}}{2 B} = 0.858\text{ cm}, \qquad \Delta x \approx \frac{D_{\text{tx}}}{2} \approx 0.95\text{ cm}.$$
  In underwater acoustics ($c_{\text{water}} = 1500\text{ m/s}$), $\lambda = 1.715\text{ cm}$ and
  $\Delta r = 0.86\text{ cm}$ correspond to an **`87.5 kHz` centre-frequency, `87.5 kHz` bandwidth
  low/mid-frequency SAS** (or `~0.8×` the wavelength of `sas_minsas120` in resolution-cell units),
  with identical dimensionless Helmholtz number $k a$ on centimetre-scale targets!
- **Why `AirSAS` uniquely tests every stage of `gpusonar`:**
  1. **Raw element conditioning & matched filtering:** `core.to_baseband` $\to$
     `core.pulse_compress` on real `4`-channel microphone voltages with factory sensitivity.
  2. **DPC micronavigation (`motion.estimate_motion`):** add synthetic sway/heave perturbations to
     the known actuator poses, run `motion.estimate_motion` + `motion.apply_motion`, and score the
     recovered trajectory directly against micrometer encoder truth.
  3. **Bistatic 2-D / 3-D GPU backprojection (`recon.sas_image` / `recon.volume`):** includes both
     the `3`-element vertical interferometric bank and the `45 cm` bistatic channel (where stop-and-hop
     and far-field approximations break if mishandled).
  4. **Speckle & shadow calibration (`simcal.calibrate_sas_image`):** compare planar vs rough
     interface scenes directly through `calibrate_sas_image`.
  5. **3-D `MeshBVH` `PO+SBR` target validation & `noise_fit`:** compare block-letter `O` vs `Q`
     internal corner multi-bounce `SBR` returns against CAD meshes, and fit `noise*.h5` with
     `tools/fit_noise.py`.
- **Implementation note on `sound_speed = 343.0` in `gpusonar` (`confirmed` in code):**
  - `PingRecord`, `core.to_baseband`, `core.pulse_compress`, `motion.estimate_motion`, and
    `recon.sas_image` all consume `record.environment.sound_speed = 343.0` natively (`core.validate`
    emits a non-fatal warning `"sound speed outside 1300-1700 m/s"`, zero errors).
  - When running synthetic twin scenarios in `gpusonar.sim.run_scenario`, note that
    `gpusonar.environment.resolve(..., strict=True)` guards ocean YAML configs against non-water
    speeds (`1300–1700 m/s`); construct the in-air environment with
    `gpusonar.environment.resolve({"sound_speed": 343.0}, strict=False)` (tested in
    `tests/python/test_open_data_calibration.py`).
- **Licence hygiene:** The *Scientific Data* article (`PMC11538465`) is `CC BY-NC-ND 4.0`
  (`confirmed`), and `github.com/tblanford/airsas` is `GPL-3.0` (`confirmed` in `OPEN_SOURCE.md`
  row 96). Never copy code from `tblanford/airsas` — read the `.h5` datasets directly with `h5py` —
  and verify the Figshare data record's licence before any commercial publication.

### 2.2 `SASSED` & CMRE `MUSCLE` Post-Beamformed SAS Seabed Benchmarks

- **`SASSED` (`Synthetic Aperture Sonar Seabed Environment Dataset`, Cobb & Zare 2014, NSWC Panama
  City Division, Mendeley Data `s5j5gzr2vc`, `confirmed`):** `129` single-look complex (`SLC`),
  `1001 × 1001` pixel high-frequency SAS snippets approved for public release, spanning hardpack
  sand, mud, sea grass, rock, and sand ripples with superpixel/texture masks.
- **CMRE `MUSCLE` (`300 kHz`, `60 kHz` bandwidth, `~1.5 × 2.5 cm` resolution, `via secondary`):**
  raw `MUSCLE` element staves require NATO CMRE data-sharing agreements, whereas published Zenodo /
  Mendeley benchmark tiles provide post-beamformed complex or log-magnitude imagery. (Recall also
  `OPEN_SOURCE.md` §3.7: `ApertureLab Synthetic SAS v1.1` on Hugging Face carries the custom
  `ALSD-1.0` Excluded Party licence and contains DRC images only — do not use without owner legal
  sign-off.)
- **Calibration recipe (`tools/calibrate_sim.py sas`):**
  Convert a complex `SASSED` snippet `slc` to linear power `np.save("/tmp/sassed_tile.npy",
  np.abs(slc) ** 2)` and run:
  ```bash
  PYTHONPATH=python python3 tools/calibrate_sim.py sas \
    --image /tmp/sassed_tile.npy --pixel 0.025 --block 48
  ```
  This extracts `scintillation_index`, `cell_area_m2`, `scatterers_per_cell`, `density_per_m2`
  (capped at `5000 m^-2` in `overrides()`), and `shadow_below_seabed_db` with zero display-scale
  clipping distortion.

### 2.3 `PICMUS` (`IEEE IUS 2016` 128-Element Ultrasound RF/IQ Benchmark)

- Already supported natively via `gpusonar.sources.PicmusSource` (`python/gpusonar/sources/picmus.py`,
  `OPEN_SOURCE.md` §3.4, `confirmed`), mapping `zeahub/picmus` (`128` elements, `75` plane-wave
  angles, $c = 1540\text{ m/s}$) into `PingRecord`s for `BpKernel` delay-and-sum, wire-target FWHM,
  and anechoic-cyst contrast verification.

---

## 3. Sparse (`1–4` Hydrophones) & Multi-Channel Array Datasets (`Popoto` `18–38 kHz` & Passive)

### 3.1 FFI `Watermark` Benchmark (`van Walree et al. 2017`) — Real-Ocean `14–37.5 kHz` `1–4` Hydrophone Channels

- **Source & channels (`confirmed` in `tools/channel_watermark.py`, `tools/fetch_channels.py
  --watermark`, `hal-01630274`, and `hal-01404491`):**
  Public `770 MB` zip (`WatermarkV1.zip`) of correlative (unfiltered matched-filter) ocean impulse
  responses $h(t, \tau)$:
  - **`BCH1` (Brest Harbour, France — exact Popoto upper band & 4-hydrophone array!):**
    `32.5–37.5 kHz` ($f_c = 35\text{ kHz}$, $B = 5\text{ kHz}$), **`4` vertical hydrophones** at
    depths `3, 4, 5, 6 m` (`1 m` spacing), projector at `2 m` depth, **`800 m` horizontal range in
    `20 m` water depth**, `59.4 s` duration at snapshot rate $f_{s,t} = 9.8\text{ Hz}$ (`confirmed`
    in `hal-01404491`).
  - **`NOF1` (Oslofjord, Norway):** `10–18 kHz` ($f_c = 14\text{ kHz}$, $B = 8\text{ kHz}$), `750 m`
    range in `10 m` water depth, bottom-mounted TX/RX, `60` soundings of `32.9 s` ($f_{s,t} =
    7.8\text{ Hz}$).
  - **`NCS1` (Norwegian Continental Shelf):** `10–18 kHz` ($f_c = 14\text{ kHz}$, $B = 8\text{ kHz}$),
    `540 m` range in `80 m` water depth, bottom-mounted TX/RX, `60` soundings of `32.6 s` ($f_{s,t} =
    31.4\text{ Hz}$).
  - **`KAU1` & `KAU2` (Kauai `KAM'11`):** `4–8 kHz`, towed source into a **`16`-hydrophone** vertical
    array (moving-source Doppler + multipath).
  - *(Companion archives already wired in `tools/fetch_channels.py`: **UACR v1.0** on Zenodo
    `10.5281/zenodo.21287414`, `CC BY 4.0`, with 12-hydrophone `12.5 kHz` `SPACE'08` + noise `.mat`
    files; and **SFI Smart Ocean** `doi:10.21227/3aa6-4k33`, `CC BY 4.0` behind IEEE DataPort login,
    covering `4–8`, `9–14`, and **`24–32 kHz`** on 2 hydrophones with CTD casts.)*
- **Active 4-hydrophone Popoto calibration recipe (`synthesize_watermark_ping_records`):**
  Convolving a Popoto LFM chirp (for example `33–37 kHz` inside `BCH1`'s `32.5–37.5 kHz` band, or
  `11–17 kHz` inside `NOF1`/`NCS1`) with the measured 4-hydrophone $h(t, \tau)$ matrix plus fitted
  or Wenz ambient noise synthesizes valid `4`-channel `gpusonar` `PingRecord`s carrying real harbour
  multipath, surface-wave Doppler fading, and inter-hydrophone arrival delays:
  ```python
  from tools.open_data_inspect import synthesize_watermark_ping_records
  from gpusonar import recon

  records = synthesize_watermark_ping_records(
      "/tmp/Watermark/Watermark/input/channels/BCH1/mat",
      n_channels=4,
      f_start_hz=33.0e+3,
      f_stop_hz=37.0e+3,
      pulse_duration_s=0.05,
      ping_times_s=[0.5, 5.5, 10.5],
      noise_rms=1.0e-4,
  )
  recon.prepare(records)  # complex baseband + matched filter on all 4 hydrophones
  ```

### 3.2 `SWellEx-96` (`MPL / Scripps`, `swellex96.ucsd.edu`) — Multi-Array Waveguide, Noise & Passive Tracking

- **Arrays & ground truth (`confirmed` via Scripps / Booth et al. literature):** Conducted in May
  1996 `12 km` off Point Loma, CA (`~100–216 m` water depth), Event `S5` / `S59` provides:
  - **`64`-element VLA** (`1.875 m` spacing, `118.1 m` aperture, $f_s = 1500\text{ Hz}$),
  - **`64`-element `45°` Tilted Line Array (`TLA`)** ($f_s = 1500\text{ Hz}$, often decimated to a
    `21`/`22`-element subarray),
  - **Two `27`-element seabed Horizontal Line Arrays (`HLA North` & `HLA South`)** (`~240–255 m`
    aperture, $f_s = 3276.8\text{ Hz}$),
  - **50+ CTD casts, high-resolution bathymetry, GPS ship tracks**, and simultaneous shallow (`9 m`)
    + deep (`54 m`) towed multi-tone sources (`49–400 Hz` combs) plus loud surface interferers.
- **What `SWellEx-96` calibrates vs what it cannot (`ours`):**
  - **Frequency caveat:** Because $f_s \le 3276.8\text{ Hz}$ (Nyquist $\le 1.64\text{ kHz}$),
    `SWellEx-96` **cannot** test `23 kHz` $\text{MgSO}_4$ chemical relaxation absorption or active
    `20–35 kHz` Popoto pulse compression.
  - **Four high-value Popoto / `LiveChain` calibrations on any `4`-hydrophone (or `8–27` element)
    `HLA North` / `VLA` slice:**
    1. **`tools/fit_noise.py`:** multi-channel ocean cross-spectral density matrix $S(f)$ + automatic
       narrowband tonal line separation (`tone_threshold_db`) and regeneration round-trip (`--check`).
    2. **Passive `ship_signature` (`PHYSICS_NOTES.md` §43, `D-305`):** surface-vessel `DEMON`
       propeller shaft/blade-rate envelope modulation (`tonal.py`) and low-frequency harmonic combs.
    3. **Passive bearing & `JPDA` tracking (`live.py` / `libs/live`):** `GCC-PHAT` / narrowband
       beamforming and `JPDA` track continuity (`PHYSICS_NOTES.md` §44) against GPS ground truth.
    4. **Shallow-water waveguide calibration (`KRAKEN` / `SCOOTER` / `PyRAM`):** cross-checking
       modal interference striation slopes and transmission loss using the measured Point Loma CTD
       casts and two-layer sediment model (`test_wave_oracles.py`).

### 3.3 High-Frequency Open Passive Hydrophone Archives Covering Popoto's `18–38 kHz` Band

To calibrate `receiver.ambient_noise` at Popoto's `23 kHz` centre frequency (`18–38 kHz` band) and
high-frequency merchant-ship cavitation slopes (`-6 dB/octave` above `1 kHz`), the recording's
sample rate must satisfy **$f_s > 46\text{ kHz}$** (for `23 kHz`) and **$f_s \ge 76\text{ kHz}$**
(for the full `38 kHz` upper edge). `tools/open_data_inspect.py` checks these Nyquist thresholds
automatically on any `.wav` file:

| Archive | Sample Rate $f_s$ (Nyquist) | Hydrophones | Popoto `23 kHz` / `38 kHz` Coverage | Licence & Calibration Utility |
| --- | --- | --- | --- | --- |
| **MBARI MARS (`Pacific Sound`, AWS Open Data)** | **`256 kHz`** (`128 kHz`) | `1` cabled `icListen HF` (`891 m` depth, Monterey Bay) | **Yes (`23 kHz`) / Yes (`38 kHz`)** | `CC BY 4.0` (`confirmed`); calibrated sensitivity, AIS ship ranges, ERA5 wind $\to$ `fit_noise.py` + `23 kHz` wind/shipping noise curve |
| **DCLDE Multi-Hydrophone Benchmarks (`2015–2024`, `data.gov` / NCEI)** | **`96–500 kHz`** (`48–250 kHz`; odontocete sets `200 kHz`) | **`4`-hydrophone tetrahedral HARPs** & towed arrays | **Yes (`23 kHz`) / Yes (`38 kHz`)** | US Gov Public Domain (`confirmed` `200 kHz` on `data.gov`); **4-channel spatial coherence** + impulsive click/shrimp `K` & `SαS` tails in `fit_noise.py` |
| **Ocean Networks Canada (`ONC` Oceans 3.0)** | **`64–512 kHz`** (`32–256 kHz`) | `1`-ch & **`4`-hydrophone** seabed arrays (Strait of Georgia) | **Yes (`23 kHz`) / Yes (`>=96 kHz` sets)** | Open attribution (`via secondary`); dense ferry/cargo shipping lanes $\to$ high-frequency cavitation + `DEMON` calibration |
| **ShipsEar** (Santos-Domínguez et al. 2016) | **`52,734 Hz`** (`26.37 kHz`) | `1` calibrated coastal hydrophone (Vigo estuary, `90` clips, 11 vessel classes) | **Yes (`23 kHz`) / Partial (`<=26.4 kHz`)** | Academic open access (`via secondary`); vessel-class cavitation spectra & `DEMON` envelopes across `18–26 kHz` |
| **NOAA NCEI `SanctSound`** | `48 kHz` (`24 kHz`) standard; `96–384 kHz` HF subsets | `1` `SoundTrap` across 8 US sanctuaries | **Yes (`23 kHz`) / HF subsets (`38 kHz`)** | US Gov Public Domain (`confirmed`); wind, rain, echosounder & vessel soundscape separation |
| **DeepShip** (Irfan et al. 2021) & **Watkins Marine Mammal DB** | `DeepShip`: `32 kHz` (`16 kHz`); `Watkins`: `2–192 kHz` | `1` ch (`DeepShip`: `265` ships) | **No (`16 kHz` < `18 kHz`!)** for `DeepShip` | Use `DeepShip` only for `<15 kHz` `DEMON`/tonals, **never** for `23 kHz` Popoto ambient noise (`allow_uncovered` would properly refuse it in `noise_fit.py`) |

**4-channel passive `.wav` calibration recipe (`tools/open_data_inspect.py` + `tools/fit_noise.py`):**
```bash
# 1. Verify Nyquist >= 23 kHz / 38 kHz and emit a clean 4-hydrophone YAML sidecar stub:
PYTHONPATH=python python3 tools/open_data_inspect.py /tmp/dclde_4ch_96k.wav \
  --sidecar-out /tmp/dclde_4ch_96k.yaml

# 2. Fit cross-spectral matrix, spatial coherence, tonal lines, and heavy-tail family (Gaussian/K/SaS):
PYTHONPATH=python python3 tools/fit_noise.py /tmp/dclde_4ch_96k.yaml \
  --out /tmp/dclde_noise_model.h5 --check
```

---

## 4. Honest Gaps in Public Open Data (and How Our 3-Way Recipe Bridges Them)

1. **No open `32–96`-channel `23 kHz` active flank-array `.h5` recordings at `5–12 km`:**
   Long-range active flank-array sea trials with synchronized multi-board ADCs, hull vibration,
   own-ship propeller masking, and GPS-tracked surface targets at `5–12 km` are defense- or
   proprietary-held across the literature. Until vehicle recordings arrive (`sonar-sul` /
   `sonar-o7m`), combining **(a) `Watermark BCH1/NOF1/NCS1`** (`4`-channel `14–37.5 kHz` active
   multipath/Doppler impulse responses), **(b) `MBARI MARS` / `DCLDE` / `ShipsEar`** (`52.7–256 kHz`
   vessel cavitation & 4-channel heavy-tailed ambient noise), and **(c) `SWellEx-96`** (`27–64`
   element waveguide tracking with CTD casts) exercises every physical model in `libs/live` and
   `python/gpusonar/` except actual PMM6081 board clock drift and hull-baffle scattering.
2. **Scarcity of raw underwater multi-element FLS/SAS voltage logs:**
   Commercial imaging sonars (`ARIS`, `DIDSON`, `Oculus`) beamform in hardware or firmware before
   logging. Only `AirSAS` (in air, 4 channels, `.h5`) and `PICMUS` (ultrasound, 128 channels,
   `.hdf5`) openly provide raw per-element time series with sub-millimetre geometry truth.
3. **Missing environmental side-data in acoustic benchmarks:**
   Even gold-standard channel sets omit key inputs (`Watermark` states neither wind speed, SSP, nor
   seabed grain size, `confirmed` in `PHYSICS_NOTES.md` §21.5; `SASSED` omits sediment cores).
   Whenever a site parameter is unmeasured, keep it marked `unconfirmed` in the scenario YAML and
   verify which terms `simcal` reports as `not constrained` rather than tuning constants to hide a
   residual (`docs/tasks/REAL_DATA.md` §6).


---

## 5. Executed End-to-End Real Open-Data Calibration Benchmarks (`D-313`)

All four repeatable scripts below pull real public open datasets into `/tmp/open_data_cal/...`, run calibration end-to-end against `gpusonar`, emit derived JSON/YAML/PNG artefacts under `docs/calibration/` and `docs/figures/calibration/`, and delete the temporary downloads (`--cleanup`) so no raw dataset files enter git:

| Modality & Repeatable Script | Real Open Datasets Pulled (`HTTP 200`) | Measured Uncalibrated $\to$ Calibrated Results | Committed Derived Artefacts |
| --- | --- | --- | --- |
| **`27`-ch (`HLA North`) and `28`-ch (`HLA South`) Horizontal Line Arrays (`SWellEx-96`); a `32`-ch set of `27` North + `5` South elements about `2.97 km` apart (not a contiguous array); the `55` together**<br>`python3 tools/calibrate_open_arrays_32plus.py --fetch-and-run --cleanup` | `HLA North` (`27` ch), `HLA South` (`28` ch $\Rightarrow$ **`55` ch**, `1,485` baselines, `fs = 3276.8 Hz`), real CTD `ctds/i9605.prn`, Event S5 R/V *Sproul* GPS | Bearings, each beside the GPS bearing of R/V *Sproul* from that array: `HLA North` `MVDR` `+174.0°` vs GPS `+178.88°` (`+5.03 dB` port/stbd margin from the `13 m` bow); `HLA South` plane-wave `MVDR` `-27°` and range-focused (`500 m`) `-137°` vs GPS `-93.47°` (neither agrees; `-137°` is not a resolved bearing); `55`-ch `MVDR` `-179°` vs GPS `-173.6°` from the `55` centroid; every array is inside its near field (`2L²/λ` about `23 km` for a `240 m` aperture at about `300 Hz`; the source is `0.43` to `2.9 km` away). Noise: real `70.90 dB @ 1 kHz` vs calibrated `32`-ch sim `69.88 dB` agree **because the simulation's Wenz wind (`12 m/s`) and shipping (`0.9`) were chosen to match that level** (`tools/calibrate_open_arrays_32plus.py`, the matched simulation); the slope does not agree (real `-19.52` vs simulated `-6.28 dB/decade`) nor the level at the band centre (real `87.43` vs simulated `75.19 dB`). Active `32`-ch `calibrate_flank_beamspace` `+3.84 dB` vs `+4.00 dB` (`0.91 dB` RMS) is a **synthetic** check (a `+4 dB` bottom offset injected into a simulated `flank_32` scene), not real data | `docs/calibration/open_array_32plus_swellex96.{json,yaml}`, `docs/figures/calibration/open_array_32plus_swellex96.png` |
| **Monostatic `3/4`-Sector `EK80` + `4/16`-ch `Watermark` & `UACR`**<br>`python3 tools/calibrate_open_4hydrophone.py --fetch-and-run --cleanup` | `Zenodo 14617117` & `7463348` (`CC0` Simrad `EK80` `185–255 kHz` split-beam `.raw`), FFI `Watermark BCH1` (`4` ch `35 kHz`) & `KAU1` (`16` ch `4–8 kHz`), `UACR SPACE'08` & `*_noise.mat` (`CC BY 4.0`) | Monostatic `EK80` sphere (`8.47 m`, `55.9 dB` SNR, `0.99` coherence) & bottom: **`23.82 -> 5.89 dB`** & **`8.26 -> 4.17 dB`** RMS; **the `23.82 -> 5.89 dB` fit misses the sphere's peak** (observed `-89.5 dB` at `8.59 m`, fitted `-118.9 dB` there: the fit is of the bottom and the noise floor only). `BCH1` (`4` ch): **`6.59 -> 2.53 dB`**; `KAU1` (`4.2–6.0 kHz` HFM): **`4.43 -> 3.13 dB`** (`4` ch) & **`3.25 -> 1.91 dB`** (`16` ch); `SPACE'08` (`4` ch): **`3.90 -> 1.91 dB`**: **Watermark (`BCH1`, `KAU1`) and `UACR` `SPACE'08` are one-way channel soundings** (a transmitter to the hydrophones), not sonar echoes; the pings are our chirps convolved with the measured impulse responses, and the fit calibrates the reverberation model's decay to the channel's multipath delay spread; the "Range (m)" axis is a delay mapped to range. `UACR` passive `0.28 dB` / `1.21 dB` RMS | `docs/calibration/open_4hydrophone_watermark_uacr.{json,yaml}`, `docs/figures/calibration/open_4hydrophone_watermark_uacr.png` |
| **Multi-Frequency (`750 kHz – 3.0 MHz`) Panned `Oculus` & `ARIS` `FLS`**<br>`python3 tools/calibrate_open_fls.py --fetch-and-run --cleanup` | Curtin Pool `Zenodo 10830407` (`CC0`, `8` raw `.oculus` logs across `750 kHz, 1.2, 2.1, 3.0 MHz` + `10.5/19.5/100.5 cm` targets + ROV pan), Heriot-Watt `Zenodo 15101686` (`ARIS 3.0 MHz` tank & `360°` turntable) | Range-profile RMS: `750 kHz` **`8.05 -> 2.89 dB`**, `1.2 MHz` **`7.48 -> 5.31 dB`**, `2.1 MHz` **`5.62 -> 1.43 dB`**, `3.0 MHz` **`7.79 -> 2.87 dB`**. Target width: **the simulation does not reproduce the real widths**: real (band means of the tool's measurement) `0.521 / 0.189 / 0.119 / 0.032 m` against simulated `0.191 / 0.171 / 0.134 / 0.091 m` for the `10.5 cm` target at `750 kHz / 1.2 / 2.1 / 3.0 MHz` (`0.233 m @ 36°` pan, simulated); the real `0.032 m` at `3.0 MHz` is below the `10.5 cm` target length and is unexplained. `ARIS`: the run used `96 x 96` crops of display images (`watertank_96x96.hdf5`, `turntable_96x96.hdf5`; dB from normalised pixels times an assumed `60 dB` display span); real `36.6 dB` (tank) / `37.0 dB` (turntable) against the `MeshBVH` simulation's highlight-to-shadow **`15.9 -> 27.8 dB`** (uncalibrated -> calibrated): not matched | `docs/calibration/open_fls_multifreq_oculus_aris.{json,yaml}`, `docs/figures/calibration/open_fls_multifreq_oculus_aris.png` |
| **Real `3 cm` `InSAS` + `25 cm` DEM & Experimental `128`-ch `PICMUS`**<br>`python3 tools/calibrate_open_sas.py --fetch-and-run --cleanup` | Schmidt Ocean `FKt231024` `Zenodo 17393662` (`CC BY 4.0`, `3 cm` InSAS + `25 cm` ROV *SuBastian* bathymetry), `zeahub/picmus` (`128`-ch experimental water phantom IQ) | `FKt231024` flat: real scintillation index `1.13` against `2.69` in the calibrated `sas_minsas120` simulation; real cell `54.9 cm^2` (block statistic) or `56.5 cm^2` (2-D autocorrelation) against `39.2 cm^2` simulated; ridge shadow `-23.54 dB`; calibrated `sas_minsas120` over real `25 cm` DEM cuts amplitude KS **`0.310 -> 0.138` (`-55 %`)** (`shadow = -19.49 dB`, `KS = 0.028`). `PICMUS` is **medical ultrasound** (`5.2 MHz`, `128`-element probe, water phantom), filed here beside SAS because it exercises the same backprojection: `BpKernel` `CNR = 6.85 dB`, `SI = 1.149`, wire `-6 dB = 0.570 x 0.516 mm` | `docs/calibration/open_sas_insas_picmus.{json,yaml}`, `docs/figures/calibration/open_sas_insas_picmus.png` |

**What these runs show and what they do not (added 2026-12-03, from the JSONs under `docs/calibration/`; the numbers are the
measured ones, the sentences around them were corrected).** The data are real and the numbers above are as measured. What
is *calibrated* is narrower than the table's first version said: the array noise level at 1 kHz agrees because it was set to
agree, and its slope and band-centre level do not; no array's bearing is a resolved far-field bearing (all are near-field,
and the `HLA South` bearings disagree with the GPS by about 44 to 66 degrees); the hydrophone fits calibrate a reverberation
decay to one-way multipath delay spread, not to sonar echoes, and the `EK80` fit leaves out the sphere; the FLS fits match
range profiles but not target widths; the ARIS contrast is of display crops with an assumed dB span and is not matched; the
InSAS texture statistics of the calibrated simulation differ from the real ones (scintillation index `2.69` against `1.13`).
`PICMUS` is ultrasound, not sonar.
