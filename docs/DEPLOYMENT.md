# Deploying the long-range array on a vehicle

For the Popoto-board array (`popoto_long_range`, or any `popoto_*` / `flank_*` sonar).
Nothing here has run on a vehicle or against real boards. What is tested is the software
path, end to end, on simulated data, on recordings and on an emulated board over UDP.

![Deployment](architecture/deployment.png)

## What runs

One YAML file, and either of two programs that read the same settings:

```bash
tools/sonar_live.py configs/deploy/popoto_vehicle.yaml            # Python: taps, simulator, rehearsal
tools/sonar_live.py configs/deploy/popoto_vehicle.yaml --export-template template.h5
build/bin/sonar_live --udp 5700 --template template.h5 --nav-port 5702 ...   # C++: no Python on the vehicle
```

`--export-template` writes one empty ping record of the configured sonar (array geometry,
waveform, receive window, ADC scale), which is all the C++ program needs to know about the
array, and prints the complete `build/bin/sonar_live` command for the file's `chain`,
`nav` and `output` sections. The C++ program takes the same options as `key=value`
arguments or from `--options FILE` (the list is at the top of `apps/sonar_live.cpp`); it
also replays a recording (`--replay`) and listens passively (`--passive`, below). It
depends on the suite's C++ libraries, HDF5 and, for a GPU, CUDA.

`tools/sonar_live.py --engine cpp` runs the C++ chain behind the Python program, for
taps and rehearsal with exactly the code that will be deployed.

| Part of the file | What it sets |
| --- | --- |
| `source` | where pings come from: `flank_udp` (blocks from the boards), `wav_watch` (a directory the boards write recordings into), `container` (a recording) |
| `nav` | where the vehicle's pose comes from: JSON datagrams on a UDP port, or a fixed pose |
| `chain` | the processing: board synchronisation, bearings, range cell, CFAR, tracker, classifier, CPU or GPU |
| `output` | the raw recording, the report file, the report's UDP destination, taps |

Per ping, in order (`libs/live/src/chain.cpp`; `python/gpusonar/live.py` is the same in Python):

1. Stamp the pose from navigation into the record.
2. **Write the raw ping to the recording.** This happens before any processing, so a
   processing fault cannot lose data.
3. Synchronise the capture boards on the shared reference and drop or blank it (`sync.py`).
4. Baseband conversion and pulse compression.
5. Beamform to range × bearing with the backprojection kernel.
6. CFAR and clustering: detections with range, bearing and SNR. With `doa: sbl`, the
   bearings at each detected range are then solved for by sparse Bayesian learning, which
   separates arrivals inside one beam.
7. Track in a world-fixed frame, so ownship's motion is not put on the targets.
8. Classify each track: mover, static, multipath of another track, uncertain.
9. Emit one JSON object: detections, tracks (position, velocity, kind), sync state,
   processing time. To a file, and to the vehicle computer by UDP.

## Rehearsing it ashore with the same program

```bash
tools/sonar_live.py CONFIG --scenario popoto_12km --out run1/     # the simulator feeds the chain
tools/sonar_live.py CONFIG --replay run1/recording.h5 --out run2/ # the recording gives the same reports
tools/sonar_live.py CONFIG --emulate flank_target_1km --port 0    # simulated pings sent as board blocks over UDP
tools/inspect_tap.py run1/taps/ping0000 --stage prepare --plot p.png
```

Measured on the simulated 6 km scenario (`popoto_far_mover`, 32 hydrophones, 50,000
complex samples a ping, four CPU cores): 0.55 s of processing per ping against a 12 s ping
interval. From ping 4 on the report holds one mover (the ship, −5.8 m/s against a true
−6) and four tracks marked as its multipath.

## What the vehicle has to provide

| Interface | Form | State |
| --- | --- | --- |
| Samples from the boards | **either** WAV files with a YAML sidecar per recording, dropped into a directory (`wav_watch`), **or** blocks over UDP in the format of `sources/flank_stream.py` | The file path needs only what the boards already do. The UDP path takes one stream per board: each board's blocks carry its own channels, sample counter and capture start and name the board (flag bit 1, the id at offset 44), and the receiver merges them (`source.boards`, "Several boards: one stream each" below). What turns a board's native output into its stream (a forwarder on or beside each board) is **not written**: the boards' output is not known. The block format was designed here and is unconfirmed for Popoto boards. |
| Ping timing | the sidecar's `pings.times`, or the block headers | The transmit trigger's timing relative to the boards' clocks is unconfirmed. |
| Board synchronisation | a reference signal wired to every board (`configs/sonars/popoto_4x7.yaml`: a dedicated input per board, the plan's scheme; `popoto_4x8`: summed into a hydrophone input) | Tested in simulation with 300 µs offsets and 25 ppm drifts. The reference generator and its wiring are hardware to build. |
| Navigation | UDP JSON: `{"time_ns", "x", "y", "z", "roll", "pitch", "yaw", "vx", "vy", "vz"}`, north-east-down metres and radians, any rate; optionally `sound_speed`, `altitude`, `bottom_lock`, `water_depth` and one-sigma fields (Stage 2 below); interpolated to each ping's transmit time | `tools/nav_adapter.py` converts a vendor stream by a mapping in YAML (a generic CSV / JSON example is shipped). The mapping for the vehicle's own unit is **a template only**: its interface document and datasheet have not been seen. Without navigation, pings are processed where the record says they are and counted in `pings_without_nav`. A fix without `vx`, `vy` and `vz` (or with one not finite) is taken at rest in what it lacks and its pings are counted in `pings_without_velocity`: the velocity is not optional for a moving vehicle. |
| Navigation unit to array | the surveyed lever arm (m, the unit's body axes) and mounting rotation (degrees, roll, pitch, yaw) from the navigation unit to the array's reference point: `nav.lever_arm_m`, `nav.mount_rpy_deg` (`nav_lever_arm_m`, `nav_mount_rpy_deg` for `build/bin/sonar_live`) | **Not surveyed: left at zero (commented out, marked unconfirmed) in `configs/deploy/popoto_vehicle.yaml`.** Both engines move every fix to the array as it arrives (position and attitude; not the velocity, which needs attitude rates the datagram does not carry). With zero the array is taken to sit at the unit, in its axes: an error of the whole lever arm in the array's position and of the whole misalignment in every bearing and elevation. |
| Clock | transmit times and navigation times on one clock | Assumed. A difference shows up as tracks that move with ownship. A board's sample clock off its nominal rate moves `transmit.time_ns` by the rate error times the time since capture start (25 ppm: 90 ms an hour, 0.18 m of pose at 2 m/s): `source.clock_ppm` / `source.boards.clock_ppm` take a measured rate out (default 0, unconfirmed); `source.clock` estimates it from arrival times. Below. |
| Results | UDP JSON, one datagram per ping, and a `.jsonl` file | Fields, units and frames: "The report line" below. A report too long for one datagram goes out as several complete lines, each with `"part": [k, n]` (an open wire-format question for the owner, `STATUS.md`). |
| Compute | any Linux computer with Python 3 and the built library; a GPU is optional | Not measured on a Jetson. At the boards' full 102.4 kHz real sampling the conditioning step is heavier than in the simulated runs, which start at baseband. |

## The report line

One JSON object per ping, the same fields from both engines (`libs/live/src/chain.cpp`
`Report::json_part`; `python/gpusonar/live.py` `LiveChain.process`). Frame: the records' world
frame, north-east-down, metres (`RECORD_FORMAT.md`, "Conventions"). The base fields, present on
every line:

| Field | Unit, frame, sign | What it is |
| --- | --- | --- |
| `ping` | count from 0 | pings this chain has processed before this one (C++ `pings_++`; Python `self.pings`) |
| `sequence` | integer | the record's `metadata.sequence`: the ping counter from the source, as received |
| `time_ns` | ns since the Unix epoch, UTC | the record's transmit instant (`transmit.time_ns`), on the clock navigation is also on |
| `ownship_xyz` | m, world NED: [north, east, down] | the array's reference point at this ping: the mean of the receive elements' world positions from the record's receive pose (with stacked rows, the mean over the rows' elements, `elevation_frame`) |
| `pings_without_nav` | count | pings since start that had no navigation fix and were processed where the record says they are; cumulative. Both engines (the C++ program's line carries it too) |
| `pings_without_velocity` | count; **only on a line once it is above 0** | pings since start whose navigation fix (the two fixes the pose is interpolated between, or the one it is held from) did not send `vx`, `vy` and `vz` as finite numbers; cumulative. Those pings are processed with the missing components 0: the backprojection then does not follow the array's own motion over the round trip (the sonar-2hz diagnosis: -24 m at 12 km without it). A warning is written once (Python `RuntimeWarning`; the C++ program on stderr, with the count in its end-of-run summary; the Holoscan `UdpSourceOp` in its stop line). Both engines (`NavListener.at_with_velocity`, `Navigation::velocity_given`, `NavCounts`; sonar-8is) |
| `pings_without_time` | count; **only on a line once it is above 0** | pings since start whose transmit time did not increase over the previous ping's (a source without timestamps); cumulative. Without `tracker.ping_interval_s` the tracker has no time between them and a mover is reported static at speed 0 (D-165). A warning is written once. Both engines (D-175) |
| `sync` | object or `null` | `null` when the boards are not synchronised (one board, or no `chain.sync`). Otherwise `ok` (bool: every board's residual is within `tolerance_us` and no board is flagged), `worst_residual_us` (µs: the largest misalignment measured again after resampling, over the boards), `offsets_us` (µs per board, relative to the first board: a board's samples start this much later, `t = start_time + offset + n / (fs (1 + drift))`, `sync.py`), `drift_ppm` (per board, relative to the first), and, only when a burst was not used, `flagged` (board b timed from one burst: `b`; from none: `-b - 1`) |
| `detections` | list | one object per detection, below |
| `tracks` | list | one object per confirmed track, below |
| `processing_seconds` | s, wall clock | from the start of this ping's processing to the line (Python: includes stamping the pose and writing the recording; C++ program: `LiveChain::process` alone) |

Each detection:

| Field | Unit, frame, sign | What it is |
| --- | --- | --- |
| `range_m` | m, slant | c τ / 2 from the array's reference point, τ the two-way delay, c the record's sound speed (or `chain.sound_speed`). `cell_statistic: multiscale` (default): the detection's leading edge, its nearest sample above the single-sample threshold (`chain.cfar.range_estimate: first`, the default since D-160); with stacked rows a detection the elevation places (`elevation.correct_bearing`, not ambiguous) reports the elevation's own range instead, the one it is placed and timed at (D-160). With `range_estimate: centroid`: the energy-weighted mean of its samples (the default until D-160; at 12 km on `popoto_12km` behind the target by about 50 m of multipath spread, D-157). `mean`, `peak`: the energy-weighted mean of the centres of its range cells. With `chain.range_doppler: ownship` or `full` (opt-in, default `off`, D-181) the LFM range-Doppler term is added: factor × the ownship's closing speed along the detection's line of sight, factor f0·T/(f_stop − f_start), 0 for a waveform that is not an LFM; `first_range_m` stays the detector's uncorrected value (`CONFIGURATION.md`) |
| `bearing_deg` | degrees from broadside, in the horizontal plane | 0 is broadside on the `chain.look` side; positive towards the last receive element along the array (the axis from the first element to the last). Broadside is that axis turned 90° clockwise seen from above for `look: starboard` (north to east), anticlockwise for `port`. `look: boresight` (opt-in, sonar-tpex) takes, on every ping, whichever of the two the record's elements face ("A forward-looking sonar" below). With stacked rows and `elevation.correct_bearing`: the horizontal bearing after the elevation correction, and `cone_bearing_deg` is the line's own |
| `snr_db` | dB | the detector's signal-to-noise ratio: "What `snr_db` is" below (the C++ line writes `null` for a value that is not finite) |
| `extent_m`, `first_range_m` | m | multiscale detector only: the cluster's extent in range and where it starts (it covers `[first_range_m - cell / 2, first_range_m + extent_m]`) |
| `arrivals` | list of [range m, SNR dB] | multiscale detector, two or more arrivals along range only |

Each track (classified by `classify.py` / `classify_tracks`, which fits a straight line through the
track's detections in time; opt-in, at most one of them left out when a test finds it an outlier: `classify.outlier_alpha`,
sonar-ljh, off by default; the fit limit grows with range, `classify.max_fit_rms_bearing_deg`, sonar-4jm: the live
chain's outputs from before it, 688271f, need `max_fit_rms_bearing_deg: 0`). Each detection is given to the tracker at the time it shows its target,
the ping's transmit time + `range_m` / c (c the record's sound speed), not at the transmit time
(D-156); the report's `x`, `y` are the fitted line's position at the report's `time_ns`:

| Field | Unit, frame, sign | What it is |
| --- | --- | --- |
| `id` | integer from 1 | in order of birth; kept for the track's life |
| `kind` | text | `mover`, `static`, `line`, `multipath` or `uncertain` |
| `parent` | integer or `null` | for `kind: multipath`, the `id` of the track it echoes; otherwise `null` |
| `x`, `y` | m, world: x north, y east | the fitted line's position at the report's `time_ns`, the ping's transmit time (absolute world coordinates, not relative to ownship), the line through the positions the track measured (D-157); a track with fewer than three measured points: its last position moved to `time_ns` by its tracker velocity |
| `vx`, `vy` | m/s, north and east | the fitted line's velocity over ground |
| `speed_m_s` | m/s | `hypot(vx, vy)` |
| `range_m` | m, horizontal | from `ownship_xyz` to (`x`, `y`) |
| `mean_snr_db` | dB | the mean of the `snr_db` values (dB, averaged as numbers) of the detections the track took |
| `seen` | fraction 0 to 1 | pings with a detection over pings since the track's birth |

Present only when something happened or was switched on: `blanking` (`{min_range_m, mode}`),
`rows` (stacked rows: the number of rows, and the elevation and depth fields of "The staged
build" below on detections and tracks), `profile` (the sound-speed ladder's rung), `sbl_fallback`,
`part` (a line split over datagrams), the members of `multipath_depth` and `coverage`
(`CONFIGURATION.md`). A reader should ignore fields it does not know.

## First time on the real hardware

1. Bench, boards only: record a few pings to WAV with a known signal on every input.
   `tools/inspect_tap.py` on the result: check sample rate, channel order, clipping, the
   reference bursts on the inputs that should carry them.
2. Run `sonar_live.py` on that directory (`wav_watch`) with `nav: {static: ...}`. Check
   `sync.ok` and the offsets and drifts in the report against what the bench predicts.
3. In water, static: a known target at a known range and bearing. Check its detection's
   range and bearing; a bearing mirrored about broadside means `chain.look` is wrong.
4. Calibrate the array's channel gains, phases and positions from that target at three
   bearings (`calibrate.py`), and store the result with the sonar.
5. Under way: keep every recording. Each replays through the same chain with different
   settings (`--replay`), and its background can be used to calibrate the simulator
   (`SIM_CALIBRATION.md`) so later rehearsals match the site.

## The staged build: one row, then stacked rows (elevation and depth)

The array is built in stages, each run by the same programs from its own files. What each stage is for,
its numbers, and the choice between two rows and three: `DESIGN.md`, Sec. 3.

| Stage | Sonar file | Deployment file | Rehearsal ashore |
| --- | --- | --- | --- |
| 1: test AUV, one row of 32 over 3 m (no room for a second row) | `popoto_testauv_1row` | `configs/deploy/popoto_testauv_1row.yaml` | `--scenario popoto_testauv_trial_1row` |
| 2: static drop-in array, two rows of 32, 1.5 m apart | `popoto_static_2row` | `configs/deploy/popoto_static_2row.yaml` | `--scenario popoto_static_trial_2row` |
| 3: static drop-in array, three rows | `popoto_static_3row` | `configs/deploy/popoto_static_3row.yaml` | `--scenario popoto_static_trial_3row`; `popoto_static_free`, `popoto_static_passing` (baseband pings: see the tests) |
| 4: 2 m × 9 m face, two rows 1.5 m apart within 7 m of its length | `popoto_long_range_2row` | `configs/deploy/popoto_face_2row.yaml` | `popoto_face_2row_shallow` (baseband pings: see the tests) |
| 5: the face, three rows (recommended; shallow-water depth honesty fixed in D-268, and beyond about 2 km uninformative as deployed without a profile, D-266) | `popoto_long_range_3row` | `configs/deploy/popoto_vehicle_elevation.yaml` | `configs/deploy/popoto_elevation_rehearsal.yaml --scenario popoto_elevation_rehearsal` |

```bash
tools/sonar_live.py configs/deploy/popoto_testauv_1row.yaml                          # the boards, over UDP
tools/sonar_live.py configs/deploy/popoto_static_3row.yaml --scenario popoto_static_trial_3row --out run/
tools/sonar_live.py configs/deploy/popoto_elevation_rehearsal.yaml --scenario popoto_elevation_rehearsal --out run/ --engine cpp
tools/sonar_live.py configs/deploy/popoto_vehicle_elevation.yaml --export-template template.h5   # prints the C++ command
build/bin/sonar_live --udp 5700 --template template.h5 --nav-port 5702 ... elevation=1 elevation_attitude_arrival=1
```

The `*_clocks` sonar files (which the deployment files name) describe every board on its own clock with
the shared synchronisation reference; the rehearsal scenarios are raw 102.4 kHz samples with clock offsets
to 0.3 ms and drifts to 25 ppm, the vehicle rolled and rolling during the ping (the static frame: tilted and
still). For a 2 m span on the test AUV: `sonar_overrides: {array: {pitch: 0.0625}}`; for another row
separation or another frame: the `rows` of the sonar file.

**The static drop-in array** (stages 2 and 3) is the same programs with three differences, all in its
deployment file. Its pose is typed in: `nav: {static: {x, y, z, roll, pitch, yaw}}` (north, east, down in
metres, radians; `z` the depth it hangs at, `yaw` where its length points), or `nav: {port: ...}` when a tilt
and compass sensor on the frame sends the same datagrams a vehicle would. Without a sensor the frame is
taken as plumb: `elevation.roll_sigma_deg` says how plumb (1° shipped, a placeholder), `attitude_time` is
`transmit`. Sound speed and water depth are measured once at deployment and typed in (`chain.sound_speed`,
`elevation.water_depth`). Nothing in the software needs to know the array is not moving. Its dimensions,
depth, projector and site are not given by the owner: parameters, flagged `unconfirmed`.

A deployment file with rows differs from a one-row file in `source.sonar` and in having `chain.elevation`
(`CONFIGURATION.md` lists its keys). The rows are found from the hydrophone positions in each record;
nothing else says how many there are, and a one-row array is processed exactly as before. Per ping, with rows:

- each row is beamformed over range × bearing on its own and the rows' maps are added;
- at each detection (the strongest 32) the whole array is steered over elevation at that range and bearing,
  and the first arrival of the detection is taken: the direct path;
- the detection's line in the report gains

| Field | Meaning |
| --- | --- |
| `elevation_deg`, `elevation_sigma_deg` | elevation above the horizontal, with the vehicle's roll, pitch and yaw **as they were when the echo arrived** (`attitude_time: arrival`), and its one-sigma: the bound at the measured SNR, `roll_sigma_deg`, and the attitude's timing. `null`: none found |
| `elevation_quality` | 1 for one clean arrival; lower when several arrivals share the range cell. Below `min_quality` no elevation is reported |
| `elevation_ambiguous`, `elevation_alternatives_deg` | rows several wavelengths apart repeat their response every few degrees. When another lobe is within 1 dB of the best, or the noise could swap them, the detection is flagged and the other candidates are listed. Two rows on the face: always, unless `sector_from_depth` bounds the search; three rows: at low SNR only |
| `bearing_deg`, `cone_bearing_deg` | the horizontal bearing, corrected for the elevation, and what the line alone reported |
| `depth_m` | depth: own depth + range × sin(elevation), folded into the water column; along the ray through `gradient_per_s` (or `ssp`) when given |
| `depth_sigma_m`, `depth_refraction_sigma_m` | one sigma of the depth, and the part of it that is the unknown sound-speed gradient (range² × `gradient_sigma_per_s` / 2c) |
| `image_depth_m`, `path` | the straight-line depth before folding, and what it says of the path: `direct`, `surface` (the image is above the surface), `bottom`, `multiple` |

- each track gains `depth_m`, `depth_sigma_m` and `path`. A track takes its depth from unambiguous detections;
  once it has one it picks, from an ambiguous detection, the candidate that fits. A track whose straight-line
  depth stays outside the water column by more than two sigma is classified `multipath`.

Each use can be switched off on its own (`correct_bearing`, `depth`, `fold`, `classify`). Passive listening takes
`elevation=1` too: every bearing in a frame then has an entry in `elevations_deg` and `elevation_quality`.

What the vehicle must provide in addition to the list above:

| | Why | State |
| --- | --- | --- |
| Roll and pitch in the navigation datagrams at a few a second, accurate to 0.1–0.2° | depth error = range × roll error: 0.2° is 3.5 m at 1 km and 42 m at 12 km (`DESIGN.md` tabulates 0.02° to 1°); with rows 1.5 m apart roll is the first limit of the angle | The owner: configurable; the vehicle has a SPRINT-Nav ("good in general"), whose figures are not known here. `elevation.roll_sigma_deg` is the accuracy; `attitude_time: arrival` uses the samples around each echo's arrival (an echo from 12 km arrives 16 s after the ping), `transmit` the ping's. The sensor's accuracy and rate are unconfirmed. |
| Own depth (`z`), and where the surface is in that frame (`elevation.surface_z`) | reported depth is own depth plus the measured difference | as for one row |
| Sound speed at the vehicle: `"sound_speed"` in the navigation datagrams, or `chain.sound_speed` | it sets the beamforming and the angle at the array | The owner: the AUV measures it. Without either, the sonar file's nominal 1500 m/s is used |
| Water depth: `"water_depth"` in the datagrams, or `elevation.water_depth`, and how well it is known (`water_depth_sigma_m`) | folding bottom bounces, recognising them, and bounding the search for two rows | The owner: "some idea of water depth". 5 m assumed |
| A sound-speed profile | none will exist. The chain assumes a mean gradient (`gradient_per_s`, isothermal water by default in the vehicle's file) and carries its uncertainty (`gradient_sigma_per_s`) into every depth sigma: 17 m at 1 km, 600 m at 6 km for 0.05 /s | depth beyond a few kilometres is limited by this, not by the array. `elevation.ssp` takes a measured profile if there ever is one |
| Boards of different rows synchronised to about 1 µs | 1 µs is 0.06° with rows 1.5 m apart (0.87 µs for 0.05°; `DESIGN.md` has the curve against separation) | 0.5 µs in simulation with the shared reference; real boards unconfirmed, and the question is open |
| An in-water calibration with sources at several depths | a row 1 mm further out from the face than drawn is 0.04° | `calibrate.estimate_channel_errors(..., planar=False)` |
| A failed hydrophone or board named in `chain.dead_channels` | so that it is left out, not summed | the chain does not detect dead channels by itself |

First time in water with rows (the static array first, then the face), after step 4 above:

1. Per row: with `chain.dead_channels` naming every channel of the other rows, each row alone must give the
   same detections (range, bearing) as the others. A row that differs is miswired or misplaced.
2. Row offsets: lower a source (or use the support boat's echo sounder) to three known depths at two or three
   bearings; run the calibration with `planar=False`; store it with the sonar.
3. Elevation: the same source again. `depth_m` against its depth with the vehicle level, and again rolled 5°.
   A depth error that changes sign with the side the source is on is a row offset; one that follows the roll is
   the attitude sensor or its time stamp (try `attitude_time: transmit` against `arrival`).
4. Two rows 1.5 m apart (frame or face): check `elevation_alternatives_deg` on that source (candidates 11.5° apart) and that
   `sector_from_depth` with the site's water depth leaves the right one.

## From a build spec: generated deployment files, diagrams, parts and checklists

The stage sonar and deployment files are generated from build specs (`configs/builds/<build>.yaml`) by
`tools/build_from_spec.py`; a test fails if a committed file is not what its spec generates, so change the
spec, then `tools/build_from_spec.py --write-shipped`. `REFERENCE_DESIGN.md` is the guide for a new build.

| Build | Row module | Sonar file | Deployment file | Hardware and timing diagrams |
| --- | --- | --- | --- | --- |
| `popoto_testauv_1x32` | `testauv_short` (the one exception) | `popoto_testauv_1row` | `popoto_testauv_1row` | `design/build_testauv_1x32_*.png` |
| `popoto_static_2x32`, `popoto_static_3x32` | `long_4p8m` | `popoto_static_2row`, `_3row` | `popoto_static_2row`, `_3row` | `design/build_static_2x32_*.png`, `_3x32_` |
| `popoto_face_1x32` | `long_4p8m` | `popoto_face_1row` | `popoto_face_1row` | `design/build_face_1x32_*.png` |
| `popoto_face_2x32` | `long_4p8m` | `popoto_long_range_2row` | `popoto_face_2row` | `design/build_face_2x32_*.png` |
| `popoto_face_3x32` | `long_4p8m` | `popoto_long_range_3row` | `popoto_vehicle_elevation` | `design/build_face_3x32_*.png` |

- **One row design.** The owner: "Yes treat auv special case and have static array the longer row." The static
  array and the face carry the same row module (32 hydrophones over 4.8 m, four boards); the test AUV's
  short row exists only because of that vehicle's span. The face starts with one row, then two, then three.
- **Each sonar file states its receive window** (`receive.window`): from the pulse's blind range to 2 km on
  the test AUV, 3 km on the static array, 12.7 km on the face. Before, every stage silently inherited the
  eight-hydrophone board's 50 m to 2 km. A full-window ping on the face is 1.7 million samples a channel
  (666 MB recorded with three rows): for a bench run give `source.sonar_overrides: {receive: {window: {range: [...]}}}`.
- **For a build, per stage:** `tools/build_from_spec.py <build> --out DIR` writes `BUILD.md` (the bring-up
  checklist with that build's tolerances), `COMMANDS.txt` (simulate, emulate, run, the C++ program with
  `chain.options`, listening with `listen.options`), the diagrams and `parts.md`; `--self-test` runs the
  simulated trials through both engines against their truth.
- **What the generated deployment files switch on** (the owner's decisions; `buildspec.chain_config`, tests in
  `tests/python/test_deployment_defaults.py`):
  - every build of two or more rows: `elevation.sector_from_rays: {}` (the elevation search is limited to where a ray
    with two bounces or fewer can arrive from). The hand-written `popoto_elevation_rehearsal` has it too;
  - every build of two or more rows: `elevation.multipath_sigma: {}` (the depth's sigma grows, and
    `depth_multipath_limited` says so, where direct, surface and bottom echoes share the range cell and the rows read a
    boundary instead of the target). The hand-written `popoto_elevation_rehearsal` has it too;
  - a build that switches depth from multipath timing on (`operation.chain.multipath_depth`): `rays: true` and
    `withhold_flagged: true`. No shipped build has it on (it is off on all six);
  - a build whose spec names a site (`operation.coverage: {environment: ...}`): `chain.coverage`, with that site's water
    depth and bottom, the spec's target classes and `buildspec.budget`'s levels at the site's wind. The three face builds
    have it, and the hand-written `popoto_vehicle` and `popoto_elevation_rehearsal`; the static builds and the test AUV do
    not. **Water depth, bottom and wind are required of the site and have no default**: the generator stops on a site
    that lacks one, and a chain given `coverage` without `water_depth_m` or `bottom` does not start. No site is chosen:
    the shipped files carry the illustrative `shelf_100m_sand` (100 m over sand, 5 m/s), flagged `unconfirmed`. **Put the
    real site in before a deployment** (the spec's `operation.coverage.environment`, then `--write-shipped`).
- **Parts:** `design/popoto_parts.md` (generated; quantities per stage, what the design asks of each part,
  what fixes it, the plan's own words, where the plan and the files disagree).

### The projector's direct sound and the first usable range

At every position stated the projector overloads the nearest inputs (on the face, with the projector at the bottom centre since
D-321: +26.7 dB with one row, +38.3 dB with two or three, +44.3 dB on the sea-state-5 alternate, up to +51.6 dB on the 3 x 40
four-ring alternate; point-source figures, ours, which overstate a vertical-axis ring; 21 to 22 dB at the former placeholder;
37 to 38 dB on the test AUV and the static frame, with the source level as an rms level, D-102;
`docs/handoff/hardware_builds.json`, `direct_sound.over_full_scale_db`; `DESIGN.md` Sec. 3 has the table and the
options). Until
the inputs' recovery time is measured: record one ping at the lowest source level and look at the raw samples
of the nearest hydrophone (`tools/inspect_tap.py`), then at full level; put the recovery in the spec
(`projector.blanking_after_s`), and move the first synchronisation burst after it (`sync.reference.lead_s`;
the validator warns while it is not). The chain ignores everything before the receive window, which opens at
the blind range; it does not protect an input.

### The 12 km design point

`DESIGN.md`, *The 12 km design point*. To run it: `popoto_12km` (one row), `popoto_12km_2row` with
`configs/deploy/popoto_face_2row.yaml`, `popoto_12km_3row` with `configs/deploy/popoto_vehicle_elevation.yaml`
(leave the `sync` section out: these pings are at baseband; set `chain.elevation.water_depth: 100`).
`tools/popoto_12km_study.py` runs all three row counts in each shipped environment and writes
`design/popoto_12km.json`. Bellhop is needed for the ducted cases; image-source paths run anywhere.

## Stage 2: navigation unit, sound-speed ladder, compute, blanking

Everything in this section is off unless its key is in the deployment file
(`CONFIGURATION.md` lists the keys). Numbers come from `docs/design/popoto_stage2.json`
(`tools/popoto_stage2_study.py`, `tools/popoto_elevation_bench.py --full-rate`).

### Navigation from an inertial unit with a Doppler log

The vehicle carries a SPRINT-Nav (the owner: "sprintnav IMU and dvl"). **We hold neither its
datasheet nor its interface document**: nothing here states its message format, rates or
accuracies, and every such figure is a field marked unconfirmed.

    unit -> tools/nav_adapter.py MAPPING ... -> UDP JSON datagrams -> tools/sonar_live.py (nav.port)
                                                                   -> build/bin/sonar_live (--nav-port)

- **The adapter** (`python/gpusonar/navadapter.py`, `tools/nav_adapter.py`) turns one vendor
  record into one datagram. The vendor's side is a mapping in YAML: field names or columns,
  units, signs, frames (north-east-down or east-north-up; body forward-right-down or
  forward-left-up), Euler order or quaternion, velocity in world or body axes, time unit and
  offset, the Doppler log's lock flag and "no value" codes, output rate.
  `configs/nav/generic_csv.yaml` is a worked example on a line-oriented CSV stream (JSON
  lines work the same way); `--replay FILE [--speed 1]` replays a logged file, `--in-udp` and
  `--stdin` run live. `configs/nav/sprintnav_template.yaml` is the template to fill in; if
  the unit's output is binary, a small reader that yields one dict per record replaces the
  line parser and the mapping stays.
- **What a real SPRINT-Nav adapter must supply**, each fix: time of validity on the boards'
  time base; roll, pitch and heading; position (north, east) and depth; and, for what this
  stage adds, velocity over ground, the Doppler log's altitude with its bottom-lock state, and
  the sound speed at the vehicle if the unit or a separate sensor reports it. Its own
  accuracy estimates (roll, depth, altitude) are used when sent.
- **To read from its datasheet into the build spec** (all unconfirmed, listed with empty
  values under `navigation.from_the_datasheet_into_the_build_spec` in the JSON): attitude
  output rate; roll, pitch and heading accuracy; time-stamp accuracy, output latency and time
  base; message format; velocity, altitude and depth accuracy and the altitude range;
  whether and how well it gives sound speed; and the alignment between the unit and the
  array, which has to be surveyed, not read.
- **The unit is not the array.** A fix is the pose of the unit's reference point in the
  unit's axes; the record's pose is the array's (the sonar file's body origin and axes).
  `nav: {lever_arm_m: [x, y, z], mount_rpy_deg: [roll, pitch, yaw]}` (`CONFIGURATION.md`) moves
  each fix as it arrives, in both engines: position + R(attitude) · lever arm, attitude
  composed with the mounting rotation (ASASIN Eq. 2 order). Both are zero and **unconfirmed**
  until surveyed. What is not corrected: the velocity (v_array = v_unit + ω × R · lever arm
  needs the attitude rate ω, which the datagram does not carry), wrong by ω |lever arm|:
  0.05 m/s for a 3 °/s turn and 1 m of lever arm, which over the 16 s round trip at 12 km
  moves the backprojected array by 0.8 m (against the -24 m without any velocity, sonar-2hz).
  A recording holds the array's pose, and a replay applies no navigation, so the offset is
  applied once.
- **Attitude rate.** `attitude_time: arrival` interpolates linearly between attitude samples:
  a roll of amplitude A at frequency f sampled every dt is wrong by at most A (2 pi f dt)^2 / 8.
  For a roll of +-5 degrees with an 8 s period that is 0.39 degrees at 1 Hz, 0.015 at 5 Hz and
  0.004 at 10 Hz, against 0.2 degrees of roll accuracy assumed so far: 5 to 10 Hz is enough,
  and `output: {rate_hz}` in the mapping thins a faster stream. Fixes are now kept by time
  (`nav.keep_s`, 120 s), not by count: the earlier 600-fix buffer held six seconds of a 100 Hz
  stream, less than one ping's receive window.
- **Water depth from the Doppler log**: `nav: {water_depth: {source: altitude}}`. Water
  depth = vehicle depth + altitude (+ the log's offset), sigma from both. When bottom lock is
  lost the last value is held with a sigma that grows with time and distance travelled, then
  dropped (`hold_s`). It feeds every consumer of the water depth: the search sector from
  depth, folding, the bottom test, the bottom-bounce sigma. It is the depth under the
  vehicle, not under a target kilometres away: `elevation.water_depth_sigma_m` still has to
  cover the bottom's relief over the ranges of interest.
- **In the record** (no schema change): attitude, depth and Doppler-log samples around the
  ping in `navigation.ins`, `.depth`, `.dvl`; what navigation said about its own numbers, and
  the (depth, sound speed) samples since the last ping, in `metadata.extra_json` under `nav`.
  A replayed recording therefore gives the same water depth, sigmas and profile.

### The sound-speed ladder

The owner: no long-range profile, but the vehicle measures sound speed where it is, the
water depth is roughly known, and the water will not always be isothermal. `elevation.profile`
turns that into a ladder. Each ping the best available rung is used and named with every
depth (`depth_profile_source`):

| Rung | What is known | Depth by | Sigma from |
| --- | --- | --- | --- |
| `supplied` | a profile in the file (`elevation.ssp`: lists, a table, or a CSV file) | ray through it | its `sigma_m_s`, else the prior |
| `built` | the profile the vehicle built from its own (depth, sound speed) samples as it changed depth; a static array: a cast at deployment (`built.cast`) | ray through it | sensor accuracy, age and distance of each depth bin; widening outside the sampled depths |
| `family` | an assumed shape (isothermal; mixed layer over a linear thermocline) through the local sound speed | ray through it | its `sigma_m_s`, else the prior |
| `local` | the sound speed at the vehicle | straight line (or `gradient_per_s`) | the gradient prior: range^2 x `gradient_sigma_per_s` / 2c |
| `prior` | nothing measured | the same | the same |

What knowing the profile buys: depth error from refraction alone (angle and travel time
exact), median / worst in metres over four **illustrative** profiles (defined by parameters
in the study tool, not data: isothermal; mixed layers of 30 and 50 m over thermoclines of
-0.15 and -0.05 /s; a -0.05 /s gradient from the surface) in 200 m of water, vehicle at 50 m,
targets at 20 and 120 m:

| Rung | 1 km | 3 km | 6 km | 12 km |
| --- | --- | --- | --- | --- |
| prior / local: straight line | 10.4 / 25 | 50.9 / 122 | 80.4 / 156 | 71.6 / 163 |
| family: isothermal assumed | 8.9 / 30 | 31.4 / 115 | 43.0 / 95 | 45.7 / 145 |
| family: mixed layer, layer 25% too deep | 3.2 / 18 | 8.5 / 105 | 45.8 / 88 | 20.3 / 119 |
| family: mixed layer, right parameters | 0.0 / 0 | 0.1 / 0 | 0.1 / 0 | 0.4 / 1 |
| built: only 10 m about the vehicle's depth sampled | 12.6 / 16 | 46.7 / 115 | 51.9 / 167 | 71.0 / 167 |
| built: the whole column sampled | 0.0 / 1 | 0.3 / 5 | 0.3 / 19 | 2.1 / 16 |
| supplied: the true profile | 0.0 / 0 | 0.1 / 0 | 0.1 / 0 | 0.4 / 1 |

- A profile that covers the water between vehicle and target brings the median depth error
  to a metre or two at every range tested (the worst case of the built profile, binned at
  2 m, is 19 m, at 6 km). Anything less leaves tens of metres from 3 km on, in 200 m of
  water: little better than not knowing the depth at all.
- A dive through the water column is therefore worth more than any assumption. A vehicle that
  stays at one depth has the `local` rung and should treat depths beyond a few kilometres as
  indications.
- An assumption is only as good as its parameters: a mixed layer assumed 25% too deep still
  leaves tens of metres from 6 km on, and assuming isothermal water over a thermocline does
  little better than the straight line.
- Beyond 3 km in this water the first arrival has usually touched a boundary: the ray code
  mirrors at the surface and at the bottom, and the answer then also hangs on the water depth
  along the path.
- The sigma reported is honest only as far as the prior is: outside what was sampled it grows
  at `gradient_sigma_per_s` (0.05 /s), and a thermocline of -0.15 /s is three times that. In the
  study the error stayed within two reported sigmas in all cases with the true or the fully
  built profile, and in 5 of 8 at 3 km for the rungs that extrapolate.

### Where the profile came from, and the own-ship check (sonar-gjtk)

**What got worse first:** the face deployment files (`popoto_vehicle_elevation.yaml`, `_ss5`) now state wider depth sigmas
and more "undecided" depths: their climatology carries its climatological spread (6 / 7 / 7 / 7 / 4 m/s, ours, unconfirmed)
instead of a cast's accuracy (2.0 / 2.5 / 1.5 / 0.8 / 0.5 m/s), and the sigma takes the profile's own steepness and the
full tilt (`docs/PHYSICS_NOTES.md` Sec. 46; numbers in `docs/tasks/DEPTH_RANGE.md` DR.10). Before, in water the climatology
did not describe, they stated confidently wrong depths (a ship 4 m deep as 88 to 259 m, "submerged").

A build says where its profile came from (`sound_speed.source`, into `chain.elevation.profile.supplied.source`):

| `source` | What it is | Its sigma |
| --- | --- | --- |
| `measured` | a cast by this vehicle on this mission (`cast_position_m`, `cast_time_s` optional; else where the vehicle was when the chain started) | as given at the cast, growing toward `climatology_sigma_m_s` with distance from it (`decorrelation_m`, 10 km, ours) |
| `climatology` | a forecast, an atlas, a climatology (the shipped `temperate_climatology.yaml`) | its spread; refused under `min_climatology_sigma_m_s` (3 m/s, ours) |
| `none` | no profile | the gradient prior (as `rung: gradient_prior`) |

The vehicle measures the sound speed where it is (its sound-velocity sensor, sent by navigation) and can dive where it is to
measure a profile; it cannot measure the water 12 km away. So the shipped files also check the profile against the sensor
(`svs_check`): a misfit beyond 3 of its sigma is flagged in the report line (`profile.svs_check: widened`) and widens the
profile's sigma; beyond 6 the profile is dropped for that ping (`fallback`, the gradient prior). A dive where the vehicle is
gives a `measured` profile there (set `source: measured` with the cast); its depths far away are then stated with the
climatology's spread, not the cast's.

### Compute at the boards' full rate: two options

Measured here on 4 CPU threads of a shared machine with a load average of 9 to 17 while it
ran: runs of one configuration differed by up to 30%, each figure is the shorter of two, and
the ratios mean more than the seconds. One full-length ping, 0.5 to 13 km at 102.4 kHz, ideal
clocks, C++ chain (`tools/popoto_elevation_bench.py --full-rate`). The ping interval was 17.9 s with the 1 s
pulse when this was measured; since D-262 the face transmits a 2 s hyperbolic sweep, the window opens at 1.5 km and
the shortest interval is 18.93 s (`docs/handoff/hardware_builds.json`); the table was not re-measured.
(On the idle machine the chain as it is took 15.5 / 23.5 / 37.7 s with the earlier geometry.)

| | 1 row (32) | 2 rows (64) | 3 rows (96) |
| --- | --- | --- | --- |
| Chain as it is (converts to baseband itself), s per ping | 13.3 | 25.2 | 53.8 |
| **Option (i)** decimate first, factor 17 (6.0 kHz), s per ping | 13.1 | 22.9 | 44.2 |
| ... of which the stage itself | 0.6 | 1.0 | 2.9 |
| ... chain on records a decimating receiver hands it | 6.6 | 15.9 | 53.9 |
| Conditioning alone (baseband and pulse compression): raw -> decimate first, s | 4.7 -> 1.3 | not run | 11.9 -> 3.1 |
| decimate first, factor 25 (4.1 kHz), s per ping | 7.2 | 19.1 | 47.8 |
| Streaming stage in the receiver, s of one core per s of stream | 0.03 | 0.08 | 0.12 |
| Recording per ping, raw -> decimated, MB | 232 -> 27 | 463 -> 55 | 695 -> 82 |
| Recording per hour at 17.9 s a ping, raw -> decimated, GB | 44 -> 5.2 | 93 -> 11.0 | 140 -> 16.4 |

**Option (i), decimate first** (`chain.decimate` or `source.decimate`; `decimate=1` for
`sonar_live`). One streaming FIR mixes the band to its centre, low-passes and keeps one sample
in 17 (171 taps; 0.1 dB ripple over the kept 3 kHz, 80 dB rejection of what would alias; band
and rate follow the sonar file, nothing is fixed to 102.4 kHz or 4 to 6 kHz). It is the same
conversion the chain did per ping by FFT, done once, early.

- *Order of operations.* The synchronisation reference (38 to 48 kHz) is above the band, so
  the filter removes it: boards cannot be synchronised after decimation. Both bursts are
  needed for offset and drift, and the second closes the window, so they cannot be corrected
  before it either without holding the whole ping at the full rate. The reference is
  therefore **carried through**: the raw samples around the two bursts are kept aside (a few
  milliseconds per board), the clocks are estimated from them exactly as before, and the
  correction is applied to the baseband samples (a resampling plus a turn of the carrier
  phase). The estimates equal the full-rate ones to 0.1 ns; the corrected baseband equals
  "synchronise, then decimate" to a part in a thousand.
- *Results.* On the one-, two- and three-row stage scenarios with board clocks (4, 8 and 12
  boards), detections above 25 dB through the stage against the full-rate path: range within
  0.5 m, bearing 0.05 degrees, level 0.3 dB, elevation 0.05 degrees, depth 0.3 m, tracks within
  0.06 degrees, clock estimates within 0.02 us; listening gives the same bearings. Weak
  detections near threshold (sidelobes of a strong echo) can differ. At a 25th of the board
  rate (4.1 kHz) the same detections come out with bearings up to 0.2 degrees off: the
  default stays at 17.
- *What it saves, and what it does not.* Samples, memory and storage by 8.5 (a raw sample is
  4 bytes in the container, a complex one 8, and one in 17 is kept): 695 -> 82 MB a ping and
  140 -> 16 GB an hour for three rows; the stream from the receiver 236 -> 37 Mbit/s.
  Conditioning (baseband conversion and pulse compression) is 3.7 times faster, and board
  synchronisation works on a seventeenth of the samples. **The range x bearing map does
  not shrink**: it costs per range cell, bearing and hydrophone whatever the sample rate, and
  on the full 0.5 to 13 km window it is most of the ping's time. The whole ping is therefore
  only 1.0 to 1.2 times faster, which for three rows is inside the scatter of these runs, and
  the stage alone does not make two or three rows real time on this CPU.
- *Latency added*: half the filter, 0.83 ms. The streaming stage's share of one core is in
  the table.
- *Recording.* `chain.decimate`: the recording holds the raw ping (everything can be redone;
  140 GB an hour for three rows) and the chain decimates. `source.decimate` (or
  `decimate_streaming=1`): the receiver decimates as blocks arrive, the full-rate ping is
  never held, and the recording holds the decimated pings (16 GB an hour): the band of
  interest is all there, the reference and everything outside the band are gone for good.

**Option (ii), a GPU.** No new code. Measured on an NVIDIA L4
(`docs/benchmarks/gpu_benchmark_all_l4.md`, tree `e10b17f`): the C++ chain with the backprojection map takes
0.0155 / 0.0282 / 0.0395 s per ping for 1 / 2 / 3 rows, 10 to 12 times faster than that host
(0.15 / 0.31 / 0.46 s on 8 threads), on scenario-size pings (15,483 complex samples at 8 kHz,
241 bearings, a 1.4 km window). The first run (tree `15f1121`, before the multiscale detector and the 1.5 m row
geometry; kept as `gpu_benchmark_all_l4_15f1121.md`) gave 0.010 / 0.021 / 0.031 s; with the multiscale statistic on
the device (D-150) the chain as deployed takes 12.73 / 25.92 / 37.52 ms
(`docs/benchmarks/live_chain_ablation_l4_b2a918e.json`). **These pings have ideal clocks**: the
benchmark and the ablation leave the board synchronisation stage out, and so does the full-rate
measurement below. With board synchronisation, on the Popoto trials' pings (boards on their own
clocks; L4, 4 OpenMP threads, after the first ping, median), the C++ chain takes 0.048 / 0.054 /
0.065 s at 32 / 64 / 96 channels and the Python chain 0.084 / 0.18 / 0.25 s (D-192, D-195;
`tools/live_chain_timing.py`); before D-191 resampled a board's rows together, the C++ chain took
1.05 to 1.83 s at 64 and 96 channels there. D-190 to D-195 changed only board synchronisation, the
decimate-first correction and the receive path, every output to the bit, so the benchmark files
were not re-measured.

- What a GPU gives: the map, which is the part option (i) cannot shrink, and the elevation
  search (the same kernel).
- **A full-length ping at the boards' rate on a GPU is measured, on a loaded machine, with ideal clocks**: one ping of
  0.5 to 13 km at 102.4 kHz through the C++ chain took 0.479 / 1.028 / 1.495 s for 1 / 2 / 3 rows on an
  L4 against the 17.9 s ping interval, and 0.783 / 1.308 / 1.777 s when decimating first
  (`docs/design/popoto_stage2.json`, `decimation.timing.cuda`; load average 11 to 16 on 8 threads while
  timed, so upper figures). The L4 table above is on decimated, scenario-size data: about a ninth of the
  range cells of that window.
- **Not measured**: the same on an idle machine; a Jetson or any embedded GPU. (MVDR and far-field
  beamformers have a CUDA path and rows in that table since D-122.)
- The command for the full-rate measurement, in a GPU job with a CUDA build:
  `PYTHONPATH=python python3 tools/popoto_elevation_bench.py --full-rate --backend cuda`
  (add `--clocks` for boards on their own clocks). It writes
  `decimation.timing.cuda` into `docs/design/popoto_stage2.json`.

| | Option (i): decimate first, CPU | Option (ii): GPU |
| --- | --- | --- |
| New hardware | none | a GPU module, its power and cooling |
| Makes the map faster | no | yes (10 to 12x on an L4, scenario size) |
| Shrinks storage and the stream | 8.5x | no (unless (i) is used too) |
| Three rows, full window, in real time | not on this 4-thread CPU | yes on an L4: 1.5 s a ping against 17.9 s (loaded machine) |
| State | built, tested, measured here | built; full-rate figure measured on an L4, not on a Jetson |

The two are not alternatives in the end: (i) is what makes the stream and the recording
small and is worth having in any case; (ii), or a shorter window, coarser cells or fewer
bearings, is what the map needs.

### Blanking the projector's own sound

The projector is on the face, a metre or two from the hydrophones: its direct sound is far
above the inputs' full scale for the whole pulse, and the inputs then need time to recover.
`chain.blanking: {recovery_s, taper_s, mode}`:

- Samples from the transmit until pulse length + `recovery_s` are zeroed before baseband
  conversion and pulse compression (inside the decimate-first stage when that runs: after
  the reference is read, before the filter), with a raised-cosine return over `taper_s`. Not
  blanked, a clipped pulse correlates with the replica: in the test it is "detected" 113 dB
  above the noise where it sits, and the matched filter carries it to the far end of the
  window at 41 dB. Blanked, the target's level and the noise floor are what they are without
  the overload.
- The detector does not report nearer than c (pulse + recovery + taper) / 2, the map starts
  there, and the report line says so (`blanking.min_range_m`). With a 5 ms taper:

| Recovery, s | 0 | 0.005 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 s pulse: minimum range, m | 79 | 83 | 94 | 116 | 154 | 229 | 454 |
| 1 s pulse: minimum range, m | 754 | 757 | 769 | 791 | 829 | 904 | 1129 |

- `recovery_s` is a property of the inputs that nobody has measured: unconfirmed until the
  boards are on the bench with the projector.
- **Board synchronisation.** With the window opening during the pulse, the first reference
  burst sits in clipped samples. Unchecked, the search for it either fails (the ping is lost)
  or could lock onto a harmonic of the clipped pulse. With `sync: {..., min_quality: 0.5}` a
  burst that correlates badly or sits in railed samples is not used: the board is timed from
  its other burst alone, without a drift, flagged in the report (`sync.flagged`), and the ping
  is marked not ok (in the test the offsets are then right at one end of the window and up to
  17 us off at the other, against a tolerance of 8 us). The remedy is timing, not software:
  send the first burst after the blanked stretch (the reference's `lead`); then both bursts
  are clean and synchronisation is as usual (tested).
- **Listening on a platform that also pings** (`sonar_live --listen` with `blanking=1`): the
  same window is zeroed after every transmit the blocks mark.

## Refraction in operation

What the vehicle should do about the water it is in, and how far to trust each depth it reports. Built so far: the
second depth estimate (`chain.multipath_depth`) and the ray code under it (`python/gpusonar/raytrace.py`). Not built
yet: the coverage summary on the report line and the profile ensemble (see "What is not there yet").

**Measure sound speed continuously, and dive when it can.** Everything below turns on the profile between the vehicle
and the target. The ladder (`elevation.profile`) climbs as the vehicle samples depths; a rung that only knows the water
at the vehicle's own depth leaves the gradient prior in every depth, and at 12 km that is the whole water column.

**Where depth comes from.**

| Estimate | Needs | Its own error (isovelocity or a known profile) | What an unknown gradient σ_g adds |
| --- | --- | --- | --- |
| elevation (`depth_m`) | two or more rows; with two, several candidates | r σ_θ: 0.41° at 13 dB, 0.18° at 20 dB is 7 / 3 m at 1 km and 85 / 38 m at 12 km (`docs/design/popoto_elevation_study.json`) | r² σ_g / 2c: 17 m at 1 km, 2400 m at 12 km for 0.05 /s |
| multipath timing (`depth_multipath_m`) | one row; a surface echo; a target deeper than 3 r c / (4 B z_own) | 0.02 to 0.7 m rms at 1 to 6 km, 0.1 to 2.8 m rms at 12 km (worst 9 m near the threshold: one delay cell), strongest arrival at 17 or 26 dB; a track of 6 pings 0.25 to 1.25 m (`docs/design/multipath_depth_study.json`) | z_t r² σ_g / (2 c (z_own + z_t)): 7 m at 1 km, 960 m at 12 km for 225 m and 150 m |

So the multipath depth is not free of the profile: the same gradient that bends the ray under the elevation estimate
stretches the surface echo's delay, by the smaller factor z_t / (z_own + z_t). What it is free of is the angle: no rows,
no roll, no elevation ambiguity. With the profile known (a dive, a cast) it is the far finer of the two; with only the
prior, both are indications at long range and the report's sigma says so.

**How to set it.** `multipath_depth: {}` switches it on. Give `surface.rms_height_m` (and `surface.loss_db` at a high sea
state), the vehicle's `own_depth_sigma_m`, and in shallow water `bottom` and the water depth. Give `gradient_per_s` when a
mean gradient is known (0.017 for isothermal water) and `gradient_sigma_per_s` for what is not known of it. Read
`depth_multipath_sigma_m`, `multipath_ambiguous`, `multipath_note` with every depth.

**When it gives nothing**, and what that means: `merged` (the sonar is too shallow: at 10 m no depth is resolvable at
12 km; at 225 m targets above 30 m are not), `no_surface_path` (bubbles or roughness), `single_arrival` (no surface echo
found: a target above the resolvable depth, a surface path the water does not carry, or too little SNR; a track adds
pings up), `window` (edge of the record), `unresolvable` (through rays, shallow water: the depths at which the surface
echo separates are a sliver above the sea bed, thinner than the depth step the delay can tell apart; `multipath_searched_m`
gives it. The test AUV 10 m deep in 30 m of water at 500 m: 29.3 to 29.9 m; a target at 15 m cannot be measured there by
timing, with or without the bottom in the pattern). Through a thermocline the surface path or the direct path may not exist at
all (`tools/multipath_depth_study.py`: no direct path beyond 1 to 3 km from 50 m under the stage-2 thermoclines); the
flat pattern then matches whatever does arrive, or nothing.

**With two rows** the multipath depth picks among the rows' candidate elevations (`elevation_selected`): at 6 km the
candidates are 12° apart, kilometres in depth, and the multipath depth is known to under a metre in the same water.

**Cost.** 20 to 45 ms per examined detection at 6 to 12 km, 80 ms at 3 km, 0.2 s at 1 km with the search to 500 m (one
core); 0.50 against 0.54 s per ping on the 12 km test window with one detection.

### The map through the profile (`chain.imaging_profile`, `sonar-87rm`, `sonar-cqy6`)

**Off in every shipped file.** `auto` acts only on `imaging_profile.ssp`; the face files carry `elevation.ssp` alone, so
their chains are the one-speed chain to the bit (tested in both engines). Switching it on for them is the owner's
call; `imaging_profile: {mode: on}` does it with their `elevation.ssp`.

**What switching it on did, measured (ours, simulated; off -> on, worst first):**

| Case | Off | On |
| --- | --- | --- |
| `popoto_12km_deep`, `popoto_vehicle_elevation.yaml`, 3 pings, both engines alike | 5 detections a ping, 5 tracks | the same 5 and 5; detection ranges -0.82 to +0.91 m (the map's leading edge reported in place of the elevation's range), bearings within 0.01 deg, depths unchanged, track positions moved up to 6.2 m (along range); every map point held at the one-speed delay (4,043,016 a ping: no boundary-free path from 225 m beyond 8.85 km in the files' climatology) |
| `popoto_live_thermocline` (test data), the same chain with its elevation stage, against the isovelocity twin | range -2.38 m, bearing +0.17 deg | range +0.01 m, bearing +0.20 deg (no second cone correction; against the geometric 30 deg, -0.50 -> -0.47 deg); depth 57.9 -> 58.0 m (truth 60 m) |
| `popoto_elevation_shallow`, `popoto_vehicle_elevation.yaml`, 4 pings (water 1496.8 m/s, the climatology 1509 m/s at 30 m) | 1000.19 m, depth 54.4 m, track depth 54.5 m | 1000.18 to 1000.19 m, 54.4 m, 54.5 m (anchored; not anchored the first build gave 1007.12 m and 41.7 m) |

What it does: the backprojection kernel takes each leg's travel time through the profile (the offline imaging
correction of D-332, `recon/profile.py`), so an echo at the array's own depth is placed where it is, in range and, off
broadside, in bearing (its curved arrival angle is not read as a cone angle). Against each test scene's isovelocity
twin (`tests/python/data/scenes`): the 120 kHz forward-looking line array at 24 m in a strong thermocline, a sphere at
150 m, range -0.39 -> -0.11 to -0.15 m and bearing -0.09 -> -0.01 degrees; the three-row face at 60 m in a -0.5 /s
gradient without its elevation stage, a point at 800 m and 30 degrees, range -3.94 -> -0.02 m and bearing -0.62 ->
+0.16 degrees. On CUDA (`sonar-cqy6`, NVIDIA L4, job `6b151928dccc34da9457d237`, `ours`), both engines keep the profile-corrected fine power and cell maps device-resident (including `cuda_graph: true` replay and `kDLCUDA` `fine_power_dlpack()`, matching `D-353` to `0 ULP` on C++ maps): steady-state per-ping time on `popoto_12km_deep` (`3` rows, `4,043,016` pixels) is `81.0 ms` in C++ (`241.2 ms` in `D-353`, `68.1 ms` with profile off) and `139.8 ms` in Python (`640.1 ms` in `D-353`), and on `fls_120k_live_thermocline` is `20.8 ms` in C++ (`77.8 ms` in `D-353`, `15.6 ms` off) and `33.5 ms` in Python (`122.5 ms` in `D-353`). Metal has a matching Unified Memory resident path (`live_metal.{metal,mm}`, host-checked on Linux, never compiled or run on Apple hardware). A table set builds in parallel across `(izs, iz)` rows (`0.95 s` on 8 cores vs `4.76 s` on 1 core for the tilted FLS window, bit-identical) and is reused while the vehicle keeps its depth, speed and measured sound speed. Details and JSON: `docs/tasks/LIVE_IMAGING_PROFILE_GPU.md`, `docs/benchmarks/live_imaging_profile_gpu.json`; limits and keys: `CONFIGURATION.md`.

### Rays through the profile the vehicle holds (`multipath_depth.rays`, `elevation.ray_method: arcs`)

Both depths can come from one ray calculation through whatever the sound-speed ladder holds this ping. The stacked
rows' depth does so by default (`elevation.ray_method: arcs`; `steps` is the stepped ray of before); the multipath
depth with `rays: true`. Switch it on with the ladder:

```yaml
chain:
  elevation:
    ray_method: arcs                 # the default, stated here for the reader
    profile:
      built: {sample_sigma_m_s: <the sound-speed sensor's accuracy>}
      ensemble: {gradients_per_s: [<the gradients the unsampled water may have>], extent_m: [<how far they may run>]}
  multipath_depth: {rays: true, withhold_flagged: true, surface: {rms_height_m: <rms wave height>}}
  coverage: {water_depth_m: <the site's>, bottom: {...}, classes: [...], budget: {...}}     # REQUIRED: water_depth_m, bottom. Generated from the spec's site (operation.coverage)
```

**Where each depth comes from and how far to trust it** (numbers: `tools/refraction_depth_study.py`, illustrative
waters, the measurement itself taken as exact; `docs/design/refraction_depth_study.json`):

| What the vehicle knows (rung) | One row, `depth_multipath_m` | Stacked rows, `depth_m` |
| --- | --- | --- |
| a cast, or its own profile from a dive through the water between it and the target (`supplied`, `built` over the column) | the true depth; sigma under 1 m at 1 km, a few metres at 3 to 6 km | the true depth; sigma 1 m at 1 km, 10 to 20 m at 3 to 12 km |
| its own sound speed only (`local`, `prior`), or a profile from a few metres about its depth | median error 3 m at 1 km, 18 m at 3 km, 30 to 50 m at 6 km, with a sigma that says so (6, 60, 300 m) | median error 6 to 9 m at 1 km, 40 to 50 m at 3 km, 160 m at 6 km, 800 m at 12 km (sigma 15, 130 to 150, 400, 1500 m) |
| an assumed family | as good as the assumption: exact when it is the water's, tens of metres off when it is not | the same |

- A depth beyond a kilometre or two is a measurement only with a profile that covers the water between vehicle and
  target. **Dive through the column before a search** (or load a cast); without it treat long-range depths as indications
  and read the sigma, the ensemble's span and the rung (`depth_profile_source`, `multipath_profile_source`).
- `multipath_reason: no_direct_path` / `no_surface_path`: the profile says no such path reaches that range from the
  vehicle's depth, so there is no multipath depth to give. In the study's waters with the vehicle at 50 m in 200 m, or at
  225 m in 1000 m, a direct path existed in 10 of 10 cases at 1 km, 5 of 10 at 3 km, 3 of 10 at 6 km and 2 of 10 at 12 km,
  and a direct with a surface path in none at 12 km. The flat pattern used to fit whatever arrived there.
- `multipath_note: shadow` with `multipath_shadow_m`: the depth fits, but part of the column is not reached by the
  direct path at that range; a target there could give the same echo by other paths. Treat the depth as one explanation.
- `depth_ensemble_m`, `depth_multipath_ensemble_m`: where the depth would lie if the unsampled water were any of the
  ensemble's profiles. Much wider than the sigma means the sigma's single tilt does not describe what is not known.
  The span is only as wide as the configured gradients and extents make it; it is not a bound.

- **Stacked rows: `elevation.sector_from_rays: {}` is on in every shipped stacked-row deployment file** (two and three
  rows, generated and hand-written). The reason is the rows with unequal spacing: their far lobes are only a few dB down
  (4 dB for the three-row static array); where several arrivals share a range cell one can win outright, unflagged, and its
  bearing correction moves the detection by a degree (`ssp_thermocline_static_trial_3row`: -31 degrees on every ping, no
  track). The key limits the search to elevations a ray with two bounces or fewer can arrive from.
- **Stacked rows: read `depth_multipath_limited` before a depth.** With `elevation.multipath_sigma: {}` (on in every
  shipped stacked-row file) a detection's and a track's depth carry `depth_unresolved_sigma_m` inside `depth_sigma_m`.
  Where the flag is true the rows are reading the surface or the sea bed, not the target: in 100 m of water at 3 km from
  30 m the two-row face reads 0 to 11 m or 93 to 99 m for a target anywhere between 10 and 95 m, and states 19 to 48 m
  of sigma for it (the generator's `rehearsal` self-test, and the sweep in `PHYSICS_NOTES.md` Sec. 29). At 1 km with
  three rows the same target is resolved and the term is under 2 m. **Measured against range (D-266, fixed in D-268
  `c0ae437c`; `docs/tasks/DEPTH_RANGE.md`):** before D-268, a 24 m `lead` truncation in `elevation.cpp` / `elevation.py`
  dropped the direct arrival on steep shallow-water clusters and made 22 of 28 depths dishonest at 1 to 2 km (`sonar-4e2h`,
  e.g. a 4 m ship at 1.7 km read `95.7 +- 27.4 m`). Since D-268, `lead` tracks the detection's extent, a leading-edge
  shoulder candidate is tried when boundary interference pushes the peak cell below `min_quality`, and `multipath_sigma`
  falls back to the uniform water-column spread `H / sqrt(12)` when no 2-bounce ray explains the reading (ship at 1.7 km:
  `0.62–0.77 +- 39.5 m`, 0 wrong calls; 60 m at 1 to 2 km: honest `submerged`). Even with D-268, in 100 m of water at
  `>= 1.7 km` unresolved boundary interference widens `depth_unresolved_sigma_m` (`~29–39 m`) so stacked rows cannot
  confidently separate near-surface and submerged targets on `depth_m` alone, and with the deployment files' gradient
  prior (`gradient_sigma_per_s` 0.05) the depth sigma is 48 m at 1.7 km and 2400 m at 12 km: beyond about 2 km the rows'
  depth does not tell a submerged target from a ship without a profile. `depth_unresolved_span_m` gives the depths that
  could have given the reading. Without a water depth the chain has no bottom in this picture and says so in
  `depth_unresolved_assumed`: give it one (`elevation.water_depth`, or navigation) wherever the bottom is within reach.
- **Shallow water without `multipath_depth.bottom`: `withhold_flagged: true`** (what the generator writes, with
  `rays: true`, for a build that switches `multipath_depth` on), or read `multipath_note` before the depth. A flagged depth's sigma is the fit's and is small even when the fit is to the bottom's echoes.

### The coverage picture (`chain.coverage`)

One member of the report line says what the sonar can see from where it is (keys: docs/CONFIGURATION.md):

```
"coverage": {"own_depth_m": 225, "water_depth_m": 1000, "profile": "built", "pd": 0.5, "age_pings": 3,
  "ranges_m": [750, 1767, ..., 12700],
  "classes": [{"name": "xl_auv", "max_range_m": 4893, "pd": [1, 1, 1, 1, 0.4, 0, ...], "direct_to_m": 11683,
               "blind_m": [[2530, 3040, 20, 65]], "max_range_ensemble_m": [3643, 4922], "recommended_max_range_m": 6142}, ...],
  "recommend": {"own_depth_m": 60, "gain_m": 1249}}
```

- **An empty sector or a blind one?** `pd` at the range in question (`gpusonar.coverage.could_have_seen(report["coverage"], range_m)`):
  near 1, a target of that class there would have been reported, so the sector is empty; near 0, the sonar could not
  have seen it from this depth, whatever the bearing.
- `max_range_m` is for the worst of the class's depths; `blind_m` lists what is not seen nearer than that (range band,
  depth band); `direct_to_m` is where the direct path stops reaching every depth of the class.
- `recommend`: change depth when `gain_m` is worth the transit. It looks at detection range only, within
  `own_depth_limits_m` and the bottom clearance.
- `profile` is the rung all of it rests on, and `max_range_ensemble_m` how far the range moves over the profiles the water
  may also be. On `prior`, `local` or `none` the picture is that of isovelocity water (or the assumed gradient).
- **The water depth and the bottom are required** (`coverage.water_depth_m`, `coverage.bottom`): a chain given
  `coverage` without either does not start, and says which is missing. They have no default because without them the
  picture is the deep-water one: on the popoto_12km scenario (sonar at 10 m, 100 m of water over sand, ship at 12 km
  detected at 20 to 23 dB, the record without a water depth) it said the ship could not be seen; with them, probability 1.
  `water_depth_m` is the site's depth and is used on a ping that carries none (`"water_depth_from": "site"` in the member);
  navigation's altitude or `elevation.water_depth` comes first when it is there.
- It is on in the shipped face and vehicle deployment files, for an ILLUSTRATIVE site (100 m over sand): replace the site
  before a deployment (see "From a build spec").
- Before a mission: `tools/coverage_map.py --build <build> --environment <name> --own-depth <m> [--profile built:LO-HI]
  [--figure out.png]` draws the same numbers against range and target depth.
- **Reverberation is in it where the site's scattering is known** (`coverage.reverberation`; every shipped face and vehicle
  deployment file has the shelf's: a Lambert −27 dB bottom, Chapman-Harris at 5 m/s, the beam's integral at the sector's
  60° edge, the rows gaining nothing against it). Each class then also says `max_range_noise_only_m` and `limited_by`.
  What it costs the shelf's classes from 50 m with one row: the +5 dB `xl_auv` reaches about 1.4 km where noise alone
  would allow about 6.5 km; the +25 dB classes stay noise-limited to the end of the window. A site whose scattering
  does not follow from what it states says `"reverberation": "not included: <reason>"` (the rehearsal file: its scene
  simulates none).
- It costs time only when it is refreshed: 0.03 s in deep water without a bottom, 0.3 to 0.8 s with a bottom or an
  ensemble (one core, ten own depths tried); with reverberation 5 to 8 s the first time and about 0.5 s after a change
  of own depth (the other own depths are kept while the water holds).

## A trial in a fjord or a harbour: what to expect and how to configure

From the rehearsal in fjord-type water (`tools/fjord_rehearsal.py`, `docs/figures/fjord_rehearsal.md`,
`PHYSICS_NOTES.md` Sec. 26, `RESULTS.md`). The rehearsal's profile, seabed section and seabed are illustrative, its
late reverberation is fitted to one fjord on one night at 4 to 8 kHz, and it is four pings and one seed per case: read
the numbers as what kind of thing to expect, not as predictions for another site. Enclosed water differs from the
open-water rehearsal in one main way: sound keeps arriving for about a second after every strong arrival (27 to 30 dB
of decay per second in the measured fjord).

1. **Range.** The reported range is that of the strongest arrival, which can be a bottom bounce 20 to 40 m behind the
   target, with 2 to 6 more detections following on its bearing. Check range against a transponder or a surveyed
   target, not against the first ping.
2. **SNR.** A strong echo reads 22 to 30 dB, not the 40 to 70 dB of open water: the echo's own reverberation fills the
   detector's background window and caps the reading. That is the water, not a fault of the array.
3. **Clutter.** With the tail there were 20 to 47 detections per ping at other bearings and 16 to 32 false tracks at
   short range with the 0.1 s pulse; none above 15 dB. Use `chain.min_snr_db: 15` (the deployed value is 9): it left
   0.5 detections per ping and no false track, with the target's SNR unchanged. **This is what a build spec's
   `operation.site_kind: enclosed` writes into its deployment file** (`buildspec.ENCLOSED_WATER_CHAIN`; `open`, the
   default, writes nothing, and no shipped build is enclosed). Chosen over the short window of item 4 on the present
   table: on the fjord scenarios as shipped both keep the target on four pings of four with one, two and three rows;
   `min_snr_db: 15` leaves 1.5, 1.5 and 0.2 other detections per ping and no track off the target, the short window
   6.0, 0.5 and 1.8 and two such tracks with one row. With three rows the track on the target is confirmed one ping
   later (ping 4).
4. **A long pulse or a weak target.** Use a short CFAR window instead, `chain.cfar: {guard_m: 30, train_m: 100}`. It
   costs 3 to 6 dB of reported SNR, but at 2.6 km with the 1 s pulse it kept all four pings (12.4 dB) where
   `min_snr_db: 15` lost two. It is not what `site_kind: enclosed` writes: set it in the spec's `operation.chain`
   (`cfar: {guard_m: 30, train_m: 100}`, and `min_snr_db: 9` to take the floor back) when the target is weak against
   the ping's own reverberation. In the what-if of the present table it found a 10 dB target that `min_snr_db: 15`
   did not: three rows at 150 m (4 of 4 pings, 10.6 dB) and one row at 1 km (3 of 4, 13.7 dB).
5. **Measure the ping's own reverberation first, and set the blanking from it.** Nothing in the repository measures
   it. Ping with no target and plot level against time; expect a fall of 27 to 30 dB per second if the water is like
   the measured fjord. Set `chain.blanking` to the time at which it has fallen below the expected echo, and plan the
   first targets beyond it. In the rehearsal's what-if a 10 dB target was undetectable out to 1 km with one row
   whatever the chain settings, and unaffected at 2 km.
6. **Depth from stacked rows needs a profile.** Cast one and give it as `chain.elevation.ssp` (in a build spec:
   `sound_speed.rung: profile` with `sound_speed.profile`; a spec with `site_kind: enclosed`, stacked rows and no
   profile validates with a warning that says so. The profile is the site's: nothing is generated for it). Without it the
   three-row depth at 150 m was 3 to 4 m off (21.3 to 21.8 m for a target at 18.0 m, with a stated sigma of 2.6 m);
   with it, 18.0 to 18.6 m. With two rows at kilometres there is no usable depth in either case.
7. **Hanging depth.** Hang the array above the shallowest ground between it and the target (a 53 m sill removed the
   direct path to a target at 60 m in the rehearsal), and on or above the sound-speed maximum rather than far below
   it. Own depth is otherwise worth at most 3 to 4 dB at these ranges (`tools/fjord_depth_plan.py`).
8. **Noise near infrastructure.** Record a minute of it and fit it (`tools/fit_noise.py`, then
   `receiver.ambient_noise: {model: fitted, file: ...}` in the rehearsal scenario) rather than use the wind curve. The
   measured site read 63 against 44 dB re 1 µPa²/Hz at its two hydrophones, and the quieter one had heavy-tailed
   clicks. Under the louder noise the tail's clutter is hidden and the target kept 24 dB.

Rehearse with `configs/scenarios/fjord_*_trial_*.yaml`, replacing the profile, the section and the tail's three
numbers by the site's as soon as a cast, a chart and one sounding of a pinger exist
(`tools/basin_reverberation_fit.py` shows the fit). `tools/fjord_rehearsal.py` runs on every variant and its committed table is from the
present detector (`STATUS.md`, open item 18).

## Listening without transmitting

The array is for active pings; the same backend also gives passive bearings from any
stretch of recorded samples:

```bash
build/bin/sonar_live --passive recording.h5 --band 4000 6000 n_fft=256 hop=128 n_average=12
```

One JSON line per frame: time, the bearings of the sources found, their powers and the
noise level, in the units of the samples squared. Options: `passive_method=conventional`
for the plain beamformer's bearing-time record, `sbl_min_snr_db`, `sbl_max_sources`, the
bearing grid.

From the boards, without transmitting:

```bash
build/bin/sonar_live --udp 5700 --template template.h5 --listen --band 4000 6000 \
    --recording listen.h5 --report listen.jsonl n_fft=4096 hop=2048 n_average=12
```

The stream is cut into stretches of one frame each (`n_fft + (n_average − 1) × hop`
samples), recorded, and solved as they complete; a lost block discards its stretch.

## As a Holoscan application

```bash
cmake -S . -B build -DSONAR_ENABLE_CUDA=ON -DSONAR_BUILD_HOLOSCAN=ON     # needs the Holoscan C++ package, CMake >= 3.30
build/bin/sonar_live_holoscan --udp 5700 --template template.h5 --nav-port 5702 --report out.jsonl backend=cuda
```

Same flags, options and reports as `build/bin/sonar_live`. The operators are in
`libs/holoscan_ops` (UDP or replay source → recorder → chain or passive bearings → report
sink); `tools/gpu_job.sh` with `GPUSONAR_HOLOSCAN_CPP=1` shows the install on a clean
Ubuntu 24.04 CUDA image. Run and compared with the standalone program on an L4
(`RESULTS.md`). Since D-147 both programs start from backend auto, CUDA when a device is
present. The Holoscan app and its operators had still started from the host backend until
commit 78153dc. That difference shows only on a GPU, where
`tests/python/test_holoscan_cpp.py` compares the two programs' reports (it failed in job
`6b010e824fdc5ab3c55c549d`).

## Several boards: one stream each

4 to 12 capture boards each run their own sample counter from their own capture start, so none of them can send the
whole-array stream (every channel on one counter) that the assembler takes. Each board sends its own stream instead:
`GSFB` version 1 blocks with flag bit 1 set and the board's id (u16) at header offset 44, holding that board's channels.
Whole-array blocks leave both zero and are read as before; a whole-array receiver refuses a per-board block. **This use
of two reserved header fields is ours; the owner accepted it (D-184).** It is a wire format: a contract once boards
use it.

```bash
tools/sonar_live.py DEPLOY                         # with source.boards: {} (or a map): the Python source merges
build/bin/sonar_live --udp 5700 --template t.h5 stream_boards=1 ...      # the C++ program merges (--export-template prints it);
                                                                         # with --listen too
build/bin/sonar_live_holoscan --udp 5700 --template t.h5 stream_boards=1 ...   # the Holoscan source operator merges
tools/sonar_live_hsb.py receive DEPLOY                                   # with source.boards: every Sensor Bridge frame one board's block
tools/board_merge.py SONAR --port 5710 --to 127.0.0.1:5700               # a relay, for a receiver elsewhere that takes one stream
tools/sonar_live.py DEPLOY --emulate SCENARIO --per-board --port 0       # rehearsal: one emulated stream per board
```

The merge (`python/gpusonar/sources/board_merge.py`, `libs/live` `board_merge.hpp`, the same rules and parity-tested,
D-184) sits in front of the unchanged assembler, so the rules for order, holes, lost pings and restarts of the
whole-array stream (D-161, D-177) hold as they were. Its own rules, all ours:

- **Map.** `source.boards.channels` (`stream_board_channels`): board id → first channel and count; default the sonar
  file's `receive.boards` in order. Every channel is on exactly one board. Unconfirmed until the wiring is known.
- **Time base.** The merged stream is the `reference` board's (default the first): its counter, capture start,
  transmit marks, ping index and gain code. Other boards' transmit fields are not used.
- **Coarse alignment** by the capture starts: board b's sample i is the reference's sample i + off_b,
  off_b = −floor((start_ref − start_b) × fs × 1e-9 + 0.5), with the boards' rates when configured (below). Everything
  finer (offsets below a sample, drift within a ping, the time stamps' own error) is the synchronisation stage's, which
  looks for each reference burst within `sync.search_time` (2 ms) of where it is expected. **So the boards' capture
  starts must agree with true time to well inside 2 ms**: less the boards' simulated offsets (up to 0.3 ms) and the drift
  between two boards over a window (50 ppm apart over the face's 17.9 s window: 0.9 ms), about 0.8 ms. PTP time does
  that; NTP time on each board may not.
- **Free-running clocks drift apart**: by (ppm_b − ppm_ref) × time since capture start, 50 ppm apart is 2 ms in 40 s.
  Without a correction a capture must restart, or the clocks be disciplined, more often than that.
  `source.boards.clock_ppm` gives each board's rate: a rate known to 0.1 ppm keeps two boards within 2 ms for 5.6 hours.
- **Waiting and missing.** A board's part of a span is given up `wait_s` (0.05 s) after the reference, or that board,
  has passed it. `missing: drop` (default; the owner's choice, D-184) leaves the span out and the ping it falls in is dropped;
  `zero` keeps it with zeros in that board's channels.
- **Restarts.** A board's new capture start re-aligns it; a capture left is never returned to. A restart of the
  reference is a restart of the merged stream. A board must stamp its capture start: one whose counter goes back under
  the same start is not re-aligned.

Statistics, per board (`FlankUdpSource.board_stats()`; `sonar_live: boards {...}` at the end of a run; the relay prints
them too): `blocks`, `used_blocks`, `late_blocks` (arrived after their span was decided), `repeated_blocks`, `restarts`,
`missing_samples` (samples of decided spans the board did not deliver), `bad_blocks`, `start_ns`; for the merge
`merged_blocks`, `dropped_blocks`, `zero_filled_blocks`, `bad_blocks` (every refused block: no board id, a board not in
the map, another channel count), `pending`.

Every receiver merges in-process (sonar-bwu): `tools/sonar_live.py` (`flank_udp`), `build/bin/sonar_live` for pings and
with `--listen`, the Holoscan application's source operator (`UdpSourceOp`, `UdpSourceOp: boards {...}` when it stops) and
`sonar_live_hsb.py receive`. Each gives what `tools/board_merge.py` in front of it gives: the same merged stream, so the
same pings or passive frames, and the same statistics per board (`tests/python/test_board_streams.py`,
`test_holoscan_cpp.py`). What differs, all ours:
- The merged stream is stamped at the reference board's `clock_ppm` wherever pings are made (`flank_udp`, the program,
  the Holoscan operator, `receive`); behind the relay, any of the four given that rate on the whole-array stream
  (`source.clock_ppm` / `stream_clock_ppm`) or disciplining from arrival times (`source.clock` / `stream_clock_estimate=1`,
  sonar-pnyv) stamps the same way, and refuses `clock_ppm` alongside `boards`. No listening path (`--listen`) corrects a
  stamp (`stream_clock_ppm` and `stream_clock_estimate` are refused with `--listen`).
- When the run stops, spans still waiting for a board are decided and whatever they complete is counted, not processed
  (`... pings discarded at stop`; with `--listen`, `sonar_live: N frames completed by the merge at stop, not processed`).
  The relay would send them on to a receiver still running.
- **Through Sensor Bridge** (`receive` with `source.boards`): every frame is one board's block, all boards' frames on the
  one data channel, numbered by its one sender (`serve --per-board` sends such a stream). So every board must carry the
  same number of channels (frames are one size; refused by name otherwise), there are as many frames a second as boards
  times the frame rate (the receiver's queue default is 4 s of all of them), and the frame numbers only count: a number
  skipped is lost unless it arrives, a frame the merge has already decided past is too late and lost, and the merge
  decides what each frame is (used, a repeat, a board's restart). `receive`'s statistics add `boards` (the merge's).
  How per-board streams reach a Sensor Bridge host (one data channel for every board, as here, or one per board) is not
  known; one per board would need a receiver per channel and a setting naming each board's channel, which does not exist.
  Measured on this development container's CPU, not on an L4 (`tools/hsb_frame_timing.py`, the 96-channel trial, 3
  repeats): with 400-sample frames the frame path costs 0.039 to 0.040 ms a frame on average at 3072 frames a second,
  0.36 to 0.37 s of every 3 s ping interval, against 0.057 to 0.060 ms and 0.043 to 0.046 s for the whole-array stream's
  256 frames a second (eight times the time); with 1600-sample frames (768 a second, 38,528 bytes) 0.16 to 0.18 s.
  Sensor Bridge's own cost a frame (the receiver operator, the copy from GPU memory, the metadata) is not in it and is
  paid twelve times as often with 400-sample frames.

### The boards' clocks and `transmit.time_ns`

`transmit.time_ns` is the capture start plus the transmit's sample index over the nominal rate. A board clock fast by e
(it counts fs (1 + e) samples a true second) stamps every ping e × (time since capture start) late: 25 ppm is 90.0 ms
after an hour, and navigation, interpolated at that time, gives the pose of 90 ms later: 0.18 m at 2 m/s, 0.18° of roll
at 2°/s (both engines, `tests/python/test_board_clock.py`). With several boards each drifts by its own rate; the
merged stream is stamped at the reference board's.

- `source.clock_ppm` (`stream_clock_ppm`) for a whole-array stream, `source.boards.clock_ppm` (`stream_board_ppm`) per
  board: the stamp becomes capture start + tx / (fs (1 + ppm 1e-6)), true to half a sample. Default 0: the stamp as
  before. Unconfirmed until measured: the report's `sync.drift_ppm` gives each board against the first board; the
  first board's own rate needs a reference time (1PPS, or the estimate below).
- `source.clock: {}` (`stream_clock_estimate=1`) estimates each board's rate against the host clock from its blocks'
  arrival times: per second of stream the earliest arrival, a least-squares line over the last 600 s. Reported at the
  end of a run (`clock`, with `ppm`, `sigma_ppm`, `span_s`, `bins`). On synthetic one-sided delays shaped like those
  measured on L4 loopback (D-162; worst 1-2 ms with the chain capped, stalls of 5-15 ms in 1 % of blocks) it was within
  0.013 ppm after 10 minutes and 0.4 ppm after 1 minute; with delays of 2 ms mean and 10 % stalls of 10-30 ms within
  0.07 ppm after 10 minutes. It takes the host clock's own steering and any drift of the latency whole: a latency
  wandering by 1 ms over 300 s biased it by 1.6 ppm (10 minutes) to 16 ppm (1 minute) without raising its sigma. Never
  measured on a real network.
- `source.clock.discipline: true` (opt-in) stamps with the estimate once it spans `min_span_s` (300 s) with a sigma at
  most `max_sigma_ppm` (0.5). Use it only with a disciplined host clock and a quiet network; otherwise configure the
  measured rate.
- **The receive window and ranges** are laid out in samples. A board fast by e opens and closes its window e × (window
  length) early in true time and reads every range e × R long: 25 ppm is 5 cm at 2 km and 0.32 m at 12.7 km, against a
  range resolution of 0.375 m at 2 kHz of band and 8.5 m for 1 m/s of sound-speed error at 12.7 km. Not corrected (the
  record's sample rate stays the nominal one). The window's timing in true time moves by e × 17.9 s = 0.45 ms at most on
  the face, inside the synchronisation search.

## Through Holoscan Sensor Bridge's receiver

```bash
tools/build_hsb.sh /opt/hsb          # Sensor Bridge 2.7.0: emulator, socket receiver, Python bindings, against Holoscan 4.6.0
tools/sonar_live_hsb.py serve --scenario flank_target_1km --ip 127.0.0.1             # the simulator behind Sensor Bridge's emulator
tools/sonar_live_hsb.py receive configs/deploy/popoto_vehicle.yaml --hololink 127.0.0.1 --report out.jsonl
```

`serve --scenario` simulates all its pings before the board appears (17.7 s for
`flank_target_1km` on one CPU thread; `flank_patrol` more than 25 min): start `receive` once `serve`
prints that it is waiting for a receiver, or give `receive --find-timeout S` (default 30 s).

`serve` cuts the board stream into fixed-size frames (one block of the UDP format each)
and sends them with Sensor Bridge's own emulator; `receive` is a Holoscan application of
Sensor Bridge's `LinuxReceiverOp`, an operator that turns frames back into pings
(`python/gpusonar/sources/hsb.py`), and the chain. On a real board only `receive` runs.
With `source.boards` in the deployment file every frame is one board's block and `receive` merges the boards' streams
before the assembler (`serve --per-board` sends such frames; "Several boards: one stream each" above says what is
counted then).

What `receive` counts (`FrameReceiver.stats()`, printed as `hsb: {...}` when the run ends,
after `finish()` has given up whatever was still awaited). Frames are placed by the sample
counter in their header, so frames out of order still make their ping; the sender's frame
number is used only to count `frames_lost`, which stays 0 without frame numbers
(`lost_samples` then says what was lost). `frames_lost` are frame numbers skipped and never
received by the time their place was given up: their ping emitted or dropped, or, between
pings, 2 frames later (`reorder_blocks`). `frames_late` are frames that arrived behind a later
one; those in time are used and their ping kept; `frames_too_late` (part of `frames_late`,
each frame once) are frames counted lost that came after all, not used. `frames_repeated` are
duplicates, and frames that did not fit the stream and were not confirmed as a restart.
`trouble_frames` lists the first 16 frame numbers at which a loss (entered when it is given
up; a gap filled by late frames is not listed) or a damaged frame was noticed.
`damaged_frames` lists the frame numbers of the first 16 frames counted in `frames_damaged`
(arrived with packets missing, not used); a damaged frame without a frame number is counted
but not listed.
`pings_discarded_at_stop` are complete pings still waiting (for an earlier one to be
decided) when the run stopped; pings + `dropped_pings` + these = pings heard.

`dropped_pings` includes pings none of whose frames arrived, counted from a jump of d in the
frame header's ping index as d - 1 only when the transmits are d ping intervals apart: the
interval is the median of the last 5 between consecutive indices, the gap must be within half
an interval of d intervals and exceed d - 1 of the longest of those 5 by half an interval,
and samples between the two transmits must have been lost (the frames of a ping lost whole
name it, so the sample counter has a gap there; a sender that skipped an index leaves none;
sonar-2ht). Otherwise the jump is a renumbering and counts nothing, and so does any jump
before two consecutive pings have been heard. How this fails: a sender that skips indices
across a gap near d intervals and also loses samples in that gap is counted as d - 1 pings
lost; a real loss with jitter beyond half an interval is not counted.

How `receive` stops (issue sonar-dkb). It stops once `--pings` pings are accounted for,
whether reported by the chain or counted as dropped. It also stops when no frame has arrived for
`--idle` seconds (default 15), whatever was lost. A stream that never starts stops the same way.
Then it gives up what is still awaited (`finish()`), prints its statistics with
`"stopped": "pings"` or `"idle"` and `"reports"`, and exits.
If it reported fewer than `--pings` pings, it also writes
`receive: stopped short (<reason>): <n> of <N> pings reported; dropped ..., discarded at
stop ..., frames lost ...` to standard error and exits with status 3. A test or a supervisor
then fails on the loss, with its numbers.

Before this, a stream that ended before all its pings were reported left `receive` running
for ever, without statistics. In the loopback test that happened at a quarter of the socket
buffer: 5 of 8 runs on L4 (job `6b0386c9130a00b5aa8190e2`). The cause:
by default Sensor Bridge's receiver operator waits on an asynchronous condition that only a new
frame sets, and Holoscan's greedy scheduler looks at that operator again only then. So once
frames stopped, switching the receiver off from the idle watch's thread was never seen.
`receive` now builds the receiver operator with `use_frame_ready_condition=False`. Its
compute then waits at most 1 s for a frame and returns, and Sensor Bridge logs
`Ingress frame timeout; ignoring.` once when the stream ends. The stop rule
(`hsb.ReceiveStop`) runs on the scheduler's own thread, four times a second
(`HsbStopOp`, a periodic condition).

When `receive` stops on its idle timeout because the board has gone, Sensor Bridge's receiver
cannot switch the data channel off: that is done over the control plane, and nobody answers
(`TimeoutError: read_uint32 ...`). `receive` then keeps that error in the statistics as
`"shutdown_error"`, prints the statistics, and ends the process at once with status 3 or 0.
It cannot wait for Sensor Bridge's receiver thread, because that thread can no longer be joined.
`serve --hold S` keeps the emulated board up, quiet, for S seconds after its linger, as a real
board that stops streaming stays on the network. `run_loopback` in the tests passes 30.

Measured on L4 at a quarter of the socket buffer (`--socket-buffer 26624`, losses on purpose):
- Before, at commit 111b7c0 (before this session's receive changes), 2 of 7 runs hung, having
  reported 5 and 4 pings (job `6b039cea130a00b5aa81c058`).
- With the fix, 12 of 12 runs ended in 16 s and printed their statistics (jobs
  `6b039cea130a00b5aa81c058`, `6b03a7ae130a00b5aa81da2e`). The 8 that reported fewer than 6
  pings exited with status 3; the rest exited 0.
- With 7 pings asked of a 6-ping stream, 4 of 4 stopped on the idle timeout 53 s in, with status 3
  and their statistics: cleanly with `--hold 30`, and with a `shutdown_error` without it.

Pings come out in transmit order; one waits only while an earlier one is undecided, at most
2 frames, and at most 2 pings are open at once. A ping transmitted before the previous
window has closed (overlapping pings) gives the previous ping up at once, as before. Until
2026-11 a frame was lost the moment a later number arrived, a late frame was counted as a
repeat and its ping dropped, and without frame numbers a repeated frame dropped a complete
ping.

State (`RESULTS.md`, "Sensor Bridge loopback"): Sensor Bridge 2.7.0 builds natively
against Holoscan 4.6.0, and our operators, run inside Holoscan behind a stand-in that emits
what the receiver emits, give the direct chain's reports exactly; a withheld frame drops
exactly its ping.

The emulator opens a raw socket, which Hugging Face containers refuse. With
`HSB_UDP_PATCH=1 tools/build_hsb.sh /opt/hsb` and `HSB_EMULATOR_UDP_SOCKET=1` in the
emulator's environment it sends through an ordinary UDP socket instead
(`third_party/patches/hsb-2.7.0-emulator-udp-socket.patch`, `DECISIONS.md` D-79);
`tools/gpu_job.sh` sets both when `GPUSONAR_HSB=1` and raw sockets are refused. Without the
variable the patched emulator behaves as stock.

With the patch the loopback ran on T4 and L4 jobs. What is still thin: at real time the margin
is the receiver's socket buffer, and in a Hugging Face container that buffer cannot be raised.
The loopback test (`tests/python/test_hsb.py`) runs at real time since D-153 (`serve --pace 1.0`,
`GPUSONAR_HSB_PACE` overrides). Before that it ran at half real time and passed there on an L4,
with reports equal to the direct chain's (jobs `6b010e824fdc5ab3c55c549d`,
`6b0115de4fdc5ab3c55c5951` and `6b011b26efaf5e14f4b4597c`).

Why real time lost a burst of datagrams, measured on an L4 with 8 vCPUs
(`test_loopback_loss_study`, `GPUSONAR_HSB_STUDY=1`):

- Every lost datagram was refused by the receiver's full socket buffer. In every lossy run
  the kernel's drop count for the data socket equals `RcvbufErrors` and the gaps in the
  packet numbers (19 to 115 datagrams per run).
- That buffer is the system default, 212,992 bytes, which is also `net.core.rmem_max` in
  those containers. On loopback it holds 92 datagrams of 2,304 bytes of kernel accounting
  each: about 3 frames, or 20 ms of the stream at real time. Sensor Bridge raises the buffer
  only when it is smaller than one frame.
- The losses fell while the receiving process ran the chain on a ping (90-470 ms of
  multi-threaded work on all 8 cores). That delays Sensor Bridge's receiver thread and also
  the sending process: the sender ran up to 9-29 ms late. Sensor Bridge 2.7.0's documentation
  says its receiver thread is pinned to core 2 by default, but when `receive` gives no
  `--receiver-core`, the thread (named `linux_receiver`) ran on every core in all monitored
  runs: no thread of the process had a single-core affinity (issue sonar-ihd).
- Until now the emulated board then sent the frames it owed back to back. `serve
  --catch-up spread`, now the default, never sends two frames less than half a frame period
  apart; `--catch-up burst` is the old behaviour. At real time burst lost frames in 3 of 14
  runs, spread in 0 of 20 (jobs `6b010e824fdc5ab3c55c549d`, `6b0112934fdc5ab3c55c5713`,
  `6b0115de4fdc5ab3c55c5951`, `6b011b26efaf5e14f4b4597c`). One spread run and one burst run
  still showed 19 kernel drops outside the frames the receiver counted (before its first frame
  or after the last report). With the chain on one thread the sender was hardly ever late, and
  nothing was lost in 6 runs.
- A halved buffer (`receive --socket-buffer 53248`; the kernel doubles it to 106,496) still
  lost frames with spread. So the receiver falls more than about 10 ms behind while the chain
  runs: the margin at the default buffer is less than two to one.
- What holds the receiver back (issue sonar-ihd, L4 jobs `6b035abc130a00b5aa812baf`,
  `6b036716130a00b5aa814864`, `6b036c958d268c0fbd22dbc6`, `6b0370bd130a00b5aa815f4a`; the host
  has 8 vCPUs, 4 cores with 2 threads each): the chain's `flank.backprojection_map`, which runs
  one OpenMP thread per vCPU. While it runs, the receiver thread is ready to run but waits 5-13 ms
  for a CPU, and the socket fills. The GIL is not involved (the receiver thread never takes it,
  and a probe thread got the GIL throughout that stage); the C++ engine loses frames the same way;
  the hypervisor took no time (`/proc/stat` steal 0). With the chain's OpenMP on 4 threads
  (`receive --chain-omp-threads 4`) the worst delay from the board's send to the receiver
  thread's receipt of a frame fell from 10-13 ms to 1-2 ms (3.1 ms in one run of 16). Frames
  were lost under the halved buffer in 0 of 10 runs, against 9 of 15 without the option. Under the
  default buffer, 0 of 6 runs lost frames, against 1 of 18. The cost is about 10 % on the chain's
  time per ping (about 100 to 110 ms). Two threads also lost nothing (4 runs) at about +55 %;
  7 threads still lost frames (4 of 6 halved-buffer runs).
  Not enough on their own: pinning the receiver alone on a vCPU, a niceness of 10 for the
  chain's threads. A real-time priority for the receiver could not be tried in these containers.
  These measurements are ours.

On a deployed host, follow Sensor Bridge's own setup guide (2.7.0
`docs/user_guide/setup.mdx`). It raises the socket buffer limit with
`net.core.rmem_max = 31326208` (lines 784-793, "for all configurations"). It also isolates
the receiver's core with `isolcpus=2`, or moves the receiver with `HOLOLINK_AFFINITY`
(lines 262-296, the Jetson section); `receive --receiver-core` does the same here. Neither
was possible in the containers used. Two settings work without privilege, and we advise both:

- Cap the chain's OpenMP threads below the core count with `receive --chain-omp-threads N`,
  for example half the cores. It is applied with `omp_set_num_threads` on the thread that
  runs the chain, before the first ping, and so applies to the chain's parallel stages only.
  Without it, OpenMP keeps its default (one thread per core, or `OMP_NUM_THREADS`). The
  loopback test runs with half the CPUs available to it. In a container with a CPU quota
  (cgroup `cpu.max`) that means half the quota, not half the CPUs the process's affinity lists:
  OpenMP's default ignores the quota, and on a 3-CPU quota its 16 threads kept the receiver
  waiting 80-170 ms and lost frames in 12 of 20 real-time runs (D-173).
- Ask for at least `net.core.rmem_max` with `receive --socket-buffer` (in bytes). The kernel
  doubles what it grants, up to twice `rmem_max`. In those containers that is 425,984 bytes,
  about 40 ms of the stream, against the 212,992 bytes Sensor Bridge leaves.
  This adds margin but does not remove the stall.

**At a Popoto build's channel count and rate the loopback loses frames (D-186, issue sonar-x8v).**
Everything above is `flank_32`: 32 channels at 64 kHz, 49 Mbit/s. The Popoto builds stream 32, 64
or 96 channels at 102.4 kHz: 78.6, 157.3 and 235.9 Mbit/s of samples
(`docs/handoff/hardware_builds.json`), 256 frames a second of 38,528, 76,928 or 115,328 bytes with
400-sample frames. On loopback the 212,992-byte socket buffer holds 92 datagrams of 2,304 bytes of
kernel accounting: about 3.3 frames (12.8 ms) at 32 channels, 1.7 (6.5 ms) at 64 and 1.1 (4.4 ms) at
96, and one 96-channel frame arrives as a burst of 82 datagrams. Measured with each build's shortest
trial and deployment file, real time, the chain's OpenMP at half the usable CPUs, the receiver's queue
at 4 s of stream (`--queue 1024` then; since D-187 the default is 4 s of whatever stream, before it 256 frames, 1.0 s here), on
Hugging Face **a10g-large** jobs (12-CPU quota, 48 CPUs listed; no L4 was available), 210 runs
(jobs `6b063a21d0582cfbbefd60a3`, `6b0641ce1460ffe1d5e98956`; `RESULTS.md`, "Sensor Bridge at Popoto
rates"):

- C++ engine, default buffer: frames lost or damaged in 12 of 20 runs at 32 channels, 20 of 20 at 64
  and 20 of 20 at 96 (at most 8, 57 and 66 frames a run; median 1, 11 and 11.5); a ping dropped in 2, 1
  and 3 runs. The Python engine lost alike (6, 10 and 10 of 10), and at 96 channels it is not real time on this host: its receiver
  queue overflowed as well (368 frames lost in the median run, at most 721; `RESULTS.md`). The application runs every
  operator on one thread (Holoscan's greedy scheduler), so the receiver's queue holds the stream while the chain works
  on a ping. Since D-190 (sonar-h1f) the frame path decodes only the rows a
  window takes and the Python engine resamples a board's rows together, every output the same to the bit. On an L4
  (job `6b06cd69b6a90bbe997d1b7a`, 4 runs each way) the Python engine at 96 channels went from 2.06-2.20 s a ping after
  the first to 0.42-0.47 s and lost only its first 2 to 4 frames both ways; the case is in the suite since. It was not
  re-measured on a10g-large (`tools/hsb_frame_timing.py` gives the frame path's cost on any host).
- Not cured by: the socket buffer doubled to 425,984 bytes (`--socket-buffer 212992`, as much as the
  container's `rmem_max` allows: 5, 10 and 10 of 10 runs lost frames), 200-sample frames with that
  buffer (10 of 10 at every row count, and more frames lost), the chain's OpenMP on 2 threads instead
  of 6 (8, 10 and 10 of 10, with either buffer).
- Every datagram lost was refused by the receiver's full socket buffer: the socket's kernel drop count
  equals `RcvbufErrors` in all 210 runs. The chain keeps up (C++: 0.13, 1.4 and 2.2 s a ping after the
  first, against the trials' 3 s interval; on a10g-large before D-191. On an L4 since D-192 through
  Sensor Bridge: C++ 0.06 to 0.07 s at 64 channels and 0.08 to 0.11 s at 96, Python 0.18 to 0.22 s and
  0.28 to 0.32 s). The worst receive delay over the frames that arrived
  was 1.2 to 99 ms (3.6 to 7.9 ms in the 21 runs that lost nothing, all at 32 channels) against 0.8
  to 3.5 ms for `flank_32` on the same machines, and the emulated board itself ran 10 to 34 ms late in
  every run (its Python sender at 256 frames a second, then catching up at twice the rate).
- The reports of the pings that did come through equal the direct chain's on the same pings (largest
  difference 0.0), and every ping is accounted for (reported, or dropped and counted).
- (Wrong, as the next item shows: it divided a run's loss by its pings.) The loss is regular: about 3
  frames a ping at 64 and 96 channels (9 to 13 frames in 16 of 20 C++ runs; exactly 12 in each of the
  last job's three 96-channel runs). Something the receiving side does once a ping is the lead; it was
  not located.
- **Located since (D-187): the loss is at the start of the run, not once a ping.** In 52 located runs
  (L4 and a10g-large) every frame that never arrived was among the first frames after the receiver
  connected: frames 1 to 5 on an L4 (12 to 20 ms of stream), 1 to 13 on a10g-large (51 ms), with the
  queue at 4 s; all four pings were reported in every run and after the start the worst receive delay
  was 1.2 to 3.4 ms. The start-up loss grows with `--queue`: none with 64 or 256 frames, 2 to 5 frames
  with 1024 (4 s), 14 to 22 with 3072 (12 s) on an L4. The likely cause (read in Sensor Bridge's
  source, not proven by a trace): the receiver thread allocates its whole queue as pinned memory
  (`cuMemHostAlloc`, 131,072 B a frame here: 134 MB for 1024 frames) before its first `recv`, while
  the socket already takes datagrams into a buffer of 1.1 to 3.3 frames. **So start the board's stream
  at least 0.25 s before the first transmit that matters** (the tests lead by 1 s). A queue shorter
  than the chain's time on a ping loses far more, later and silently between windows: with the old
  default of 256 frames (1.0 s) an L4 lost 73 to 81 frames a run at 64 channels and 588 to 618 at 96
  (chain 1.1 and 1.7 s a ping then, before D-191); they fell outside these trials' short windows, so no ping was lost,
  but a long window would have lost them. The default is now 4 s of stream.

`test_hsb.py::test_loopback_at_a_popoto_builds_channel_count_and_rate_gives_the_direct_chains_reports`
asserts what holds (losses only as counted socket refusals, the chain in real time, equal reports on
the pings that came through) and ends as an expected failure with the numbers when frames were lost
or the worst receive delay reached `flank_32`'s 5 ms bound.
**What a host needs before a Popoto build goes through Sensor Bridge's socket receiver:** Sensor
Bridge's own setup (`net.core.rmem_max = 31326208`, then `--socket-buffer` of that order: 31 MB, which the
kernel doubles, is about 1.3 s of the 96-channel stream in loopback accounting; and an isolated core for the receiver with `isolcpus` and
`--receiver-core` or `HOLOLINK_AFFINITY`), the chain's OpenMP below the core count, and the board
pacing its own stream (the emulator's Python sender fell behind here). None of these could be set in
the containers used, so whether they are enough at 236 Mbit/s is not measured. A RoCE receiver
(ConnectX hosts) takes the socket out of the path; it is untested. A full 12.7 km window (17 s a
ping, 1.7 M samples a channel) does not change the stream's rate; it adds chain time and memory per
ping and so the receiver queue's length in seconds that `--queue` must cover.

On a machine or container with CAP_NET_RAW (plain Docker grants it) the stock emulator
should run unpatched; that is untested. So is the RoCE receiver, which needs real network
cards.

### Checking a host and making the measurement

**Not measured yet (issue sonar-02c):** whether Sensor Bridge's own setup (`rmem_max` 31,326,208, an
isolated receiver core) keeps a Popoto build's stream lossless through the socket receiver. It needs a
real host; the containers used cannot set either. `tools/hsb_host_check.py` checks a host for that
measurement and prints the commands that make it. The check reads the host and changes nothing. It
does not measure the receiver.

On the host, from the repository root, as the user who will run the study (root, or with the
patched emulator: see the raw socket line), with the suite built and Sensor Bridge's environment
loaded (`eval "$(tools/build_hsb.sh /opt/hsb | tail -1)"`):

```bash
python3 tools/hsb_host_check.py --receiver-core 2 --json-out hsb_host_check.json
```

Leave out `--receiver-core` to take the first isolated CPU. `--socket-buffer` sets the buffer to try
(default 31,326,208, the guide's `rmem_max`). Exit status 0: ready to measure. 1: not ready. 2: a usage
error. Each line of the table is one item, with its verdict (`ok`, `not as asked`, `unknown`, or `info`
for items that do not decide readiness), what was found and what is wanted:

- `net.core.rmem_max`: against 31,326,208 (Sensor Bridge 2.7.0 `setup.mdx:784-793`, as
  `HOLOSCAN_NOTES.md` section 7.5 cites it). When it is lower, the fix printed is the guide's two lines
  (`/etc/sysctl.d/52-hololink-rmem_max.conf`, then `sysctl -p`).
- `socket buffer granted`: what the kernel gave a throwaway UDP socket that asked for `--socket-buffer`
  bytes. The kernel doubles the request, up to twice `rmem_max`; both numbers are shown. The notes
  give what the buffer holds of each Popoto stream (32, 64, 96 channels at 102.4 kHz in 400-sample
  frames, from `docs/handoff/hardware_builds.json` and `sources/hsb.py`). That figure counts payload
  bytes only. The kernel charges each datagram more (2,304 B for a 1,408-B datagram on loopback), so
  the real figure is lower.
- `isolated CPUs` and `receiver core`: `/sys/devices/system/cpu/isolated`, and whether the core is
  isolated, online and allowed by the cgroup's cpuset. An isolated core is normally outside a process's
  default affinity; `receive --receiver-core` moves the receiver thread onto it. The fix printed is
  `isolcpus=K` on the kernel command line, which the guide shows for a Jetson's
  `/boot/extlinux/extlinux.conf` (`setup.mdx:262-296`).
- `CPUs for the chain` (info): the affinity capped by a cgroup CPU quota (D-173). The study runs the
  chain's OpenMP on half of that.
- `real-time priority` (info): read from `RLIMIT_RTPRIO` and `CAP_SYS_NICE`. The check does not try to
  set a priority. The guide does not ask for one, and `receive` has no option for it.
- `raw socket (emulator)`: the stock emulator's data socket needs CAP_NET_RAW. Without it, use
  `HSB_UDP_PATCH=1` for the build and `HSB_EMULATOR_UDP_SOCKET=1` (D-79). Only the loopback's
  emulated board needs this, not the receiver.
- `Sensor Bridge (hololink)`, `Holoscan`, `gpusonar`, `CUDA device`: these are what the loopback needs.
  The imports run in a child process.
- `RDMA devices (RoCE)` (info): `/sys/class/infiniband`, and whether `RoceReceiverOp` imports.

When the host is ready, the tool prints the measurement: the opt-in study
`test_hsb.py::test_popoto_rate_loopback_study` (`GPUSONAR_HSB_STUDY=1`). It makes 10 real-time runs of
each Popoto build's trial with the C++ engine, once with Sensor Bridge's default buffer and once with
`--socket-buffer` 31,326,208 (`GPUSONAR_HSB_STUDY_CONFIGS="400:def:4 400:31326208:4"`), with the
receiver on the checked core (`GPUSONAR_HSB_STUDY_RECEIVER_CORE`, new). It then prints the suite's own
Popoto-rate test as it runs by default. Send back:

- `hsb_host_check.json`;
- the study's lines that start with `cpus:` (affinity, usable CPUs, `rmem`, isolated CPUs, the receiver
  core), `POPOTO_STUDY` (one per run: frames lost and damaged, the socket's buffer and drops, receive
  delays, the chain's time a ping) and `POPOTO_LOSS` (where the missing frames fell);
- the last lines of the default test's output (passed, or the expected failure with its numbers).

Losses only in the first 0.25 s of stream are the start-up loss of D-187 and D-188. Loss later on would
show that the guide's setup is not enough at that rate.

**The RoCE receiver is untested and none of this covers it.** It needs a ConnectX network card (x86 with
ConnectX, DGX Spark or IGX Thor with CX7; not Jetson AGX Orin or Thor: `HOLOSCAN_NOTES.md` section 7.3).
It also needs a Sensor Bridge build with RoCE (`tools/build_hsb.sh` builds without it,
`-DHOLOLINK_BUILD_ROCE=OFF`) and `RoceReceiverOp` in place of `LinuxReceiverOp`. `sources/hsb.py` uses only
`LinuxReceiverOp`, so that receiver would be new code. Sensor Bridge's documentation says its
accelerated receivers need a physical link and network isolation even for a loopback: a cable between
two ports (`HOLOSCAN_NOTES.md` section 7.4). The check only lists the RDMA devices.

## What `snr_db` is, and how it relates to the link budget

A detection's `snr_db` is 10 log10 of **its strongest sample over the detector's background there**, on the beamformed,
pulse-compressed range × bearing map (the rows' maps added in power when `elevation` stacks rows). The background is the
mean power of the cells `cfar.train_m` either side of it along range, beyond `cfar.guard_m`. A track's `mean_snr_db` is
the mean of that over the detections it took. This is the default detector, `cell_statistic: multiscale`
(`libs/live` `detector.hpp`); `mean` is the detector until now, for which `snr_db` is the strongest range cell's **mean**
power over the same background, and `peak` its strongest sample over the mean of the cells' largest samples.

A link budget (`gpusonar.sonar_equation`, `buildspec.performance`, `tools/popoto_range_study.py`) states something
else: the **peak signal power over the mean noise power at the output of an unweighted beamformer of one row**. For a
point echo the chain reads lower, by `gpusonar.live.snr_loss_db(record, range_cell_m, window, cell_statistic)`
(measured in `tests/python/test_detector.py` and `test_hardcoded.py`, a free-field point target against the beam output
computed separately):

| Part | `multiscale` | `mean` (until now) | Why |
| --- | --- | --- | --- |
| aperture window | 1.76 dB | 1.76 dB | Hann weighting against noise that is uncorrelated between hydrophones: N Σw² / (Σw)². It buys −31 dB bearing sidelobes where an unweighted row has −13 dB |
| range cell | 0.5 dB | 7.7 dB | the map is computed every 0.25 m for a 0.375 m resolution (4–6 kHz). `multiscale` reads the sample nearest the echo's peak; `mean` averaged it with the other seven samples of a 2 m cell |
| total | 2.3 dB (measured 2.4) | 9.4 dB (measured 9.4) | |

**The table above is noise-only; the coverage picture now has the site's reverberation.** `snr_db` is measured
against the detector's background, which reverberation sets wherever it is above the noise; this budget compares an
echo with noise only, so where reverberation dominates it is optimistic and `snr_db` can sit tens of dB below it.
The reverberation term (issue `sonar-w2w3`; `gpusonar.reverb_budget`, `SonarEquation(reverberation_db=...)`,
`coverage.reverberation`) is in the coverage picture of every shipped face deployment file: their site, the
illustrative 100 m shelf, states a Lambert −27 dB bottom and a 5 m/s wind, and the one rule
(`gpusonar.environment.boundary_scattering`) makes Chapman-Harris of the wind. Example (D-198): `flank_patrol`'s
−3 dB small vehicle at 2.2 km over a −27 dB Lambert seabed has 34.3 dB of peak over background on its beam by the
noise-only budget, 10.3 dB with the term and 6.9 dB in the simulated data (10.2 dB with the vehicle stopped: its 2 m/s
costs its 1 s LFM 3.4 dB); the vehicle's 4 m cell stands 3.8 to 5.1 dB over its background in the gallery, and the
live chain's defaults miss it by 0.8 dB.

### The detector

**What was wrong.** The cell-averaging threshold for 10⁻⁵ (10.7 dB) is the threshold for ONE exponentially distributed
sample. It was applied to the mean of the 8 correlated samples of a cell (5.8 independent looks), which exceeds 10.7 dB
in noise about once in 10²¹ cells: the false-alarm probability typed was never the one obtained, the threshold was 4.8 dB
higher than that mean needs for 10⁻⁵, and a point echo had lost 7.7 dB in the same mean. Rows added in power changed
nothing: the threshold on the mean stayed where it was, so two or three rows detected no further than one.

**What it is now** (both engines; `LiveChain.detector` and the program's `detector {...}` line print it):

- Every range cell is tested on its **strongest sample** and on its **mean**, each against the threshold of its own
  statistic (`libs/detect` `statistic.hpp`: Erlang for a sample of the added rows, a weighted sum of exponentials for a
  mean of correlated samples; exact or saddlepoint, held to Monte Carlo). Longer means (`cfar.integrate_cells: [1, 4, 16]`)
  can be added for echoes tens of metres long; see below for why they are not on by default.
- The false-alarm budget is stated **per ping** (`cfar.false_alarms_per_ping`, 10⁻³: one false detection in a thousand
  pings of noise, the whole map and both tests together; 2 × 10⁻⁴ with `cfar.noise_model: map` on the long-range deployment
  files since D-349, which raises every threshold below) and the thresholds follow from the map's size: 13.1 dB for a
  sample and 7.4 dB for a cell's mean on one row of the 1.4 km window at 12 km; 10.7 dB for a sample with two rows
  added, 9.5 dB (and 4.9 dB for the mean) with three. How many independent tests the map holds is counted with measured
  constants and grows with the threshold and the rows (`PHYSICS_NOTES.md` Sec. 29.3). `cfar.pfa` belongs to `mean` and
  `peak` only.
- **One echo, one detection.** A flagged cell that a stronger cell's sidelobes explain is dropped: the compressed pulse's
  along range (1/(π x)² for a swept pulse), the aperture window's along bearing (the pattern of the hydrophones the
  record has, over the band: a dead board's gap raises it; not below `cfar.sidelobe_floor_db`, −40 dB), with a margin
  of `cfar.sidelobe_margin_db` (10 dB). A cell inside a stronger echo's own core (its half-power beam, the next range
  cell) is never dropped. Flagged cells are then
  grouped when they are no further apart in range than `cfar.merge_m` (default: the tracker's range sigma, 15 m) and no
  further apart in bearing than half the beam's half-power width (2.6° for a 32-hydrophone row at 5 kHz); touching cells
  always are. So a target's highlights and the arrivals of one multipath group are one detection. It reports its
  strongest sample as `snr_db`; its range, its leading edge (the nearest sample above the single-sample threshold;
  `cfar.range_estimate: first`, the default since D-160) or with `range_estimate: centroid` the energy-weighted mean of
  its samples. Whichever it reports, the chain keeps the centroid too: the elevation of stacked rows, SBL's range gates,
  `multipath_depth`, blanking and the reference-burst filter go by it, as before D-160 (from the leading edge the
  elevation's search stopped short of the echo's peak; the two filters' limits were set for the centroid, and the
  detector does not see blanked cells, so blanking differs at most by a cell); its bearing, the mean of its beams
  weighted by their energy above half the strongest one's (within 0.06° of truth on `popoto_elevation_free`, as before;
  from ping to ping it scatters by 0.02° where the old centroid scattered by 0.01°); and `extent_m`, the range it spans.
- **What a detection holds of its echo.** `first_range_m` and `extent_m` (it covers the range cells from the one centred
  on `first_range_m` over `extent_m`), and, when there are two or more, `arrivals`: `[range_m, snr_db]` of each local
  peak along range inside it that stands above the single-sample threshold (the strongest sample over its bearings;
  at most the 8 strongest, nearest first). A submerged target's direct echo and its echoes by the surface are ONE
  detection and one track, with those arrivals inside it (`tests/python/test_detector.py`: a target at 150 m seen from
  225 m at 6 and 12 km, arrivals 2.8 to 11 m apart). The merge window: flagged cells up to 16 m apart in range (21 ms of
  two-way delay) are joined, so arrivals up to 16 m apart are always in one detection and arrivals more than 20 m apart
  never. The complex samples behind them, at any range sampling over the detection's window at its bearing:
  `beam_samples` (`libs/live` `chain.hpp`; `core.live_beam_samples` in Python), one row at a time.
- **What is resolved.** Two echoes are two detections when they are more than 20 m apart in range (the merge distance
  and a cell either side), or more than one and a half half-power beamwidths apart in bearing (7.9°). A weaker echo
  less than 10 dB above a stronger one's sidelobe envelope at its place is not told apart from those sidelobes: on
  the same bearing that is an echo more than 14 dB below the stronger one 4 m away, 34 dB below it at 20 m, 44 dB at
  60 m. `doa: sbl` resolves bearings inside a beam.
- **The background at the ends of the map.** Near either end the training window has cells on one side only, and
  reverberation falls with range: the plain mean of cells that all lie beyond the cell under test reads low (1.7 dB at
  the near end of `flank_patrol`). With 6 dB of unintended threshold that went unnoticed; with a matched threshold it is
  a row of false alarms. The mean is therefore moved along the background's slope there (the slope between the medians
  of the first, or last, two training lengths of the same bearing).

**Probability of detection**, point echo, steady, one ping, 12 km window (`live.detection_probability`; measured through
the C++ chain on 50 simulated pings per level for one row and 20 for three, `tests/python/test_detector.py` repeats one
level):

| Budget SNR of one row | 11 dB | 12.5 | 14 | 15.5 | 17 | 18.5 | 20 | 21.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one row, `multiscale`: measured (closed form) | 0.00 (0.01) | 0.08 (0.05) | 0.32 (0.22) | 0.56 (0.58) | 0.98 (0.92) | 1.00 | 1.00 | 1.00 |
| one row, `mean`: measured (closed form) | 0 | 0 | 0 | 0 | 0.00 (0.002) | 0.24 (0.08) | 0.58 (0.62) | 0.92 (0.95) |
| three rows, `multiscale` | 0.45 (0.44) | 0.95 (0.83) | 0.95 (0.99) | 1.00 | 1.00 | | | |
| three rows, `mean` | 0 | 0 | 0 | 0 | 0 | | | |

The budget SNR for a probability of one half (`live.budget_threshold_db(record, chain, pd=..., rows=...)`), and for 0.9:

| Rows added | `multiscale` Pd 0.5 / 0.9 | `mean` Pd 0.5 / 0.9 | Gain at 0.5 |
| --- | --- | --- | --- |
| 1 | 15.2 / 16.9 dB | 19.7 / 21.0 dB | 4.5 dB |
| 2 | 12.8 / 14.4 dB | 19.7 / 20.7 dB | 6.9 dB |
| 3 | 11.3 / 13.0 dB | 19.7 / 20.6 dB | 8.4 dB |

Against the best this architecture can do for a point echo at the same false-alarm budget (an unweighted row, the echo
on a sample, one test: 12.5 dB for one row), the detector is 2.7 dB short: 1.76 dB is the Hann window (kept: an
unweighted row gave 15 to 52 detections a ping), 0.5 dB the echo falling between samples, 0.4 dB the second test and the
search over an oversampled map (0.1 dB of it since the tests are counted as measured: `PHYSICS_NOTES.md` Sec. 29.3). Of the 7.7 dB the cell's mean cost, `snr_db` has 7.2 dB back. The detection threshold
has 4.5 dB of it back for one row, because the honest threshold for a sample (13.1 dB at one false detection in a
thousand pings) is 2.3 dB above the 10.7 dB that was typed for a statistic it did not fit.

**Echoes that are not points.** Total echo energy needed for Pd 0.5 when it is spread evenly over an extent in range
(one row, Monte Carlo of the statistic alone, the energy stated as the peak SNR the same echo would have as a point):

| Extent | `mean` (until now) | sample + cell (default) | + 8 m | + 8 m + 32 m |
| --- | --- | --- | --- | --- |
| point | 18.0 dB | 13.0 | 13.1 | 13.2 |
| 5 m | 20.8 | 16.3 | 15.0 | 15.1 |
| 20 m | 25.0 | 20.2 | 17.9 | 16.9 |
| 100 m | 30.5 | 25.4 | 23.0 | 20.6 |

Integration over range IS right for an extended echo: 1.3 dB at 5 m, 3.3 dB at 20 m, 4.8 dB at 100 m. The longer means
are nevertheless an option (`cfar.integrate_cells: [1, 4, 16]`), not the default: their thresholds are 4.0 and 2.1 dB
over the background, which a strong, long echo's bearing sidelobes (measured −28 dB on `flank_patrol`) and any error of
the background reach. On `flank_patrol` they give 3 to 6 detections a ping and a fourth, `uncertain` track against
3 targets (9 to 14 a ping before the background's slope was handled). Use them in noise that is known to be flat.

**Measured on the shipped scenarios** (both engines give the same lines; before → after; detections per ping, strongest
`snr_db`, tracks at the last ping):

| Scenario | True targets | `mean` (until now) | `multiscale` (default) |
| --- | --- | --- | --- |
| `popoto_testauv_trial_1row` | 1 | 1 a ping, 48.7 dB, 1 static | 1 a ping, 52.7 dB, 1 static |
| `popoto_static_trial_2row` | 1 | 1, 32.7 dB, 1 static | 1, 37.0 dB, 1 static |
| `popoto_static_trial_3row` | 1 | 2 to 3, 68.7 dB, 2 static | 1, 73.8 dB, 1 static |
| `popoto_elevation_free` | 3 | 3, 38.5 dB, 3 static | 3, 44.7 dB, 3 static |
| `popoto_12km` (image-source stand-in) | 1 | on 3 of 6 pings, 13.7 dB, `uncertain` from ping 5 | every ping, 17.5 dB, `mover` from ping 3 |
| `popoto_12km_2row` (stand-in) | 1 | never | every ping, 14.7 dB, `mover` from ping 3 |
| `popoto_12km_3row` (stand-in) | 1 | on 1 of 6 pings, 11.9 dB, no track | every ping, 15.9 dB, `mover` from ping 3 |
| `popoto_elevation_shallow` (multipath) | 1 | 1, 43.4 dB, 1 static | 1, 49.3 dB, 1 static |
| `popoto_face_2row_shallow` (multipath) | 1 | 1, 34.5 dB, 1 static | 1, 37.7 dB, 1 static |
| `flank_target_1km` (Bellhop, one ping) | 1 | 4 detections, 18.5 dB | 1 detection, 27.0 dB |
| `flank_patrol` (Bellhop, 0.2 s pulse, 8 arrivals) | 3 | 3 to 5, 30.9 dB; mover, static, `multipath`, `uncertain` | 3 every ping, 36.5 dB; mover, mover, static |

On noise alone (the 12 km window, 220 pings of one row): no detection from either detector. At budgets large enough to
count, the detector keeps its budget with one, two and three rows alike: 0.96, 0.92 and 0.89 of budgets of 3, 1 and 0.3
false detections a ping with one row, 0.91, 0.93, 0.90 with two, 0.87, 0.86, 0.79 with three (300 noise-only pings for
each, 0.8 km window; statistical error 0.03, 0.06, 0.10; `tools/detector_search_factor.py --verify`). Until the tests
were counted as measured (one flat `cfar.search_factor` of 2.5; `PHYSICS_NOTES.md` Sec. 29.3) three rows ran 1.2 to 1.6
times their budget and every row count ran further over as the budget tightened (three rows: 3.8, 1.7, 0.47, 0.22, 0.05
and 0.033 a ping at budgets of 3, 1, 0.3, 0.1, 0.03 and 0.01, on 30 and 60 pings). Nothing is measured at the default
budget of one in a thousand pings: the thresholds there rest on the growth law of Sec. 29.3 beyond the budgets counted.

**For a range prediction.** Use `live.detection_probability(snr_of_one_row, record, chain, rows=...)`, or
`live.budget_threshold_db(record, chain, pd=0.5, rows=...)` as the threshold on the SNR of ONE row, without a separate
gain for the rows (it is in the threshold). For the shipped builds, with their own receive windows (a longer window is
more cells to search: 0.5 dB between 1.4 km and 12 km of window):

| Build | Rows | Window | One-row budget SNR for Pd 0.5 / 0.9 | What the rows are worth at the detector (one row's threshold less theirs) |
| --- | --- | --- | --- | --- |
| `popoto_face_1x32` | 1 | 0.75–12.7 km | 15.8 / 17.4 dB | — |
| `popoto_face_2x32` | 2 | 0.75–12.7 km | 13.2 / 14.8 dB | 2.5 dB |
| `popoto_face_3x32` | 3 | 0.75–12.7 km | 11.8 / 13.4 dB | 4.0 dB |
| `popoto_static_2x32` | 2 | 75–3000 m | 13.0 / 14.6 dB | 2.5 dB |
| `popoto_static_3x32` | 3 | 75–3000 m | 11.5 / 13.1 dB | 4.0 dB |
| `popoto_testauv_1x32` | 1 | 75–2000 m | 15.3 / 17.0 dB | — |

**The link budgets use exactly these figures.** `buildspec.detection(d)` computes them from the build's own template
record and the chain settings of its deployment file, for the detection probability the spec names
(`operation.detection_probability`, 0.5 unless given); `buildspec.performance`, `surface_term`, the depth planner
(`gpusonar.depthplan`, `tools/popoto_depth_planner.py`), `tools/reference_plan.py`, `tools/popoto_range_study.py`,
`tools/popoto_elevation_study.py` and `tools/projector_requirements.py` take their threshold from it. The budget's SNR
is ONE row's and no row gain is added to it: the rows are in the threshold. The typed 13 dB they used before, with a
closed-form row gain on top (2.4 and 3.7 dB), stood for 15.5 dB at a probability of one half (17 dB for nine in ten);
with the detector until now it was 19.7 dB of one row's SNR whatever the number of rows. The reference ship (+25 dB,
free field, `buildspec.budget`) at 12 km on the face builds, margin at Pd 0.5 and the probability of detection on one
ping:

| Rows | The margin as it was quoted (13 dB) | `mean`: margin, Pd | `multiscale`, and the budget now: margin, Pd | Pd at 10 / 12 / 14 km, before → after |
| --- | --- | --- | --- | --- |
| 1 | +1.6 dB | −5.1 dB, 0.00 | −1.0 dB, 0.24 | 0.24 → 1.00 / 0.00 → 0.24 / 0.00 → 0.00 |
| 2 | +4.0 dB | −5.0 dB, 0.00 | +1.6 dB, 0.89 | 0.17 → 1.00 / 0.00 → 0.89 / 0.00 → 0.05 |
| 3 | +5.3 dB | −5.0 dB, 0.00 | +3.0 dB, 0.99 | 0.14 → 1.00 / 0.00 → 0.99 / 0.00 → 0.24 |

The source level is RMS in the budget and in the simulator alike (D-102), so no convention stands between them. What
is left between the budget and the chain for a point echo in free field at 12 km, measured term by term
(`tools/surface_image_validation.py --only-chain`, `through_chain.accounting` in
`docs/design/surface_image_validation.json`): the aperture window and the echo's place between the map's samples,
both inside the threshold above, and about half a decibel the budget leaves out (the sweep's taper with the
absorption's slope across the band, the noise spectrum's slope across the band, the row's gain across the band).

`cell_statistic: mean` (with `range_cell_m` and `cfar` as before) is the detector until now, line for line:
`tests/python/test_detector.py` recomputes its detections from the map with the cell-averaging detector alone.

Not done, and why: a weighted replica. Measured with the library's pulse compression (`recon.prepare(window=...)`) at
time-bandwidth products of 200 and 2000: Hamming costs 1.1 dB and widens the compressed pulse 1.41 times for −36 dB
range sidelobes, Hann 1.5 dB and 1.53 times for −31 dB (unweighted: −13.3 dB); at a product of 20 the sidelobes are
only −28 and −27 dB, so a rule that picks the window would weight nothing below a product of about 100. The chain
does not weight: the sidelobe envelope removes a strong echo's range sidelobes at no loss, at the price of the
masking stated above, and a weighted replica would need its own sample correlation and envelope in the detector's
plan; a Taylor aperture window (computed for 32 hydrophones: 0.69 dB of loss at −30 dB sidelobes against the Hann
window's 1.76 dB at −31.5 dB, so 1.1 dB back; it needs the window in `flank.py` and in the elevation estimate); training cells that leave out other detections (a second echo
100 to 400 m from a strong one is still desensitised by it, as before).

Related report fields: with stacked rows a detection whose elevation is ambiguous carries `"bearing_corrected": false`:
its `bearing_deg` and `range_m` are the row's own (cone angle and slant range), not corrected by an elevation that is
one of several candidates. A track never waits for a depth, a sound-speed profile or an unambiguous elevation: those
add `depth_m` to a track that exists without them. A track is called `multipath` only of a track that is itself
classed `mover`, `static` or `line`.

## A forward-looking sonar (`configs/deploy/fls_*.yaml`, `l12_5d.yaml`, `p4_2v.yaml`)

The owner (D-255): the forward-looking sonar gets its own deployment settings. Nothing here has run on an FLS's
hardware either: no front end is chosen for the 120, 170 and 330 kHz sonars, so their files replay recordings
(`source: {type: container, path, sonar}`); the pool sonars' files name the reference rig (`nvus_scanner`). Both are
marked `unconfirmed: [source]`.

**What was wrong.** The chain's defaults are a flank array's. `look` is not "port or starboard of the vehicle": it is the
side of the array's own axis (first element to last) its broadside is on, the axis turned 90° clockwise seen from above
for `starboard`, anticlockwise for `port` (the report line's `bearing_deg`, above). A flank array numbered aft to fore
has its starboard broadside to starboard. A forward-looking array lies across the bow, numbered port to starboard
(`array.axis: [0, 1, 0]`), so its starboard broadside points astern: with the default every echo was placed behind
the sonar, mirrored fore and aft (D-253: tracks 150 to 230 m astern; on the quick `fls_120k_transit` 20 to 265 m, each object's nearest track 219 to 471 m from it).
`look: port` happened to give ahead for that numbering, and the viewer used it. `look: boresight` (opt-in, both engines:
`live.look_side`, `libs/live` `look_starboard`) takes the side the record's elements face: their boresights (body
frame, `rx_boresight` of the record) turned into the world by the receive pose and summed, against the starboard
broadside. Ahead for an FLS however its elements are numbered, starboard for a flank array (the same report, byte for
byte, as `starboard`); a boresight along the array or straight up or down gives no side and the chain stops on that
ping. `starboard` and `port` are as before: report lines of `flank_patrol` (defaults; `popoto_vehicle`) and
`popoto_elevation_free` (defaults; `popoto_vehicle_elevation` without its `sync`) hash the same before and after, in
both engines (8 of 8).

**Also wrong in kind, and set by the files.** The standing sizes the chain derives from (2 m cells, 100 m guard and
300 m training, 15 m and 1° tracker sigmas, 60 m fit limit; `libs/live` `derive.hpp`) were set for kilometres of
range. A pool's window (2.2 m, 5 m) is shorter than three 2 m cells, and the chain refused the pool records. Echo
grouping (`classify.multipath`, 800 m of excess range) is longer than any FLS window: every farther track on a bearing
would be a bounce of a nearer one. Each file switches grouping off.

| File | Values, and where they come from |
| --- | --- |
| `fls_120k`, `fls_170k`, `fls_330k` | the settings `tools/gallery.py` ran its transit scenes with, now read from these files by the gallery (`fls_settings`; its results do not move, `tests/python/test_fls_deploy.py`): bearings −60 to 60° by 0.4° (`fov.horizontal_deg` 120; 0.43 of the 0.93° beam), cells of 0.48 m (13 or 19 range resolutions, the scale of a boat's or a buoy's highlights), `cell_statistic: mean` with `cfar.pfa` 1e-7, guard 6 m, training 30 m, `min_snr_db` 13; tracker range sigma 1.5 m, bearing sigma 0.4°, 3 hits to confirm, 2 misses, initial speed sigma 6 m/s, process noise 0.3; classifier `min_speed` and `static_speed` 0.5 m/s, `max_fit_rms` 2.5 m. Ours (the gallery's choices), not measured on hardware |
| `fls_300k` | the stages 3–4 300 kHz array (`configs/sonars/fls_300k.yaml`, 300 m window, 60 kHz band, `c / 2B` = 12.5 mm): bearings −45.6 to 45.6° by 0.4° (`transmit.beamwidth_az` 1.6 rad, 0.45 of the 0.90° beam), target-sized 0.48 m cells (38.4 resolutions), guard 6 m, training 30 m, tracker and classifier as `fls_330k`, with the chain's default `cell_statistic: multiscale`. Ours, not measured on hardware |
| `fls_750k` | the Phase 3 mid-range 750 kHz array (`configs/sonars/fls_750k.yaml`, 1–50 m window, 200 kHz band, `c / 2B` = 3.75 mm): bearings −60 to 60° by 0.8° (0.45 of the 1.79° beam), target-sized 0.15 m cells (40 resolutions, the scale of a harbour piling's radius or a small rock: 71 detections on the quick `harbour_fls_750k` against 3591 at one resolution a cell), guard 1.5 m, training 6 m, tracker range sigma 0.6 m, bearing sigma 0.8°, initial speed sigma 3 m/s, fit limit 1.0 m, with `cell_statistic: multiscale`. Ours, not measured on hardware |
| `l12_5d`, `p4_2v` | the floors `derive.hpp` already derives from the sonar, written out because the standing values exceed them: a cell of one range resolution (0.30 mm, 0.37 mm), guard four resolutions, training twelve, tracker range sigma one resolution and bearing sigma a sixteenth of the beam (0.055°, 0.10°), fit limit four resolutions; the fan is the transmit's insonified sector to whole steps of about 0.43 of a beam. The detector's statistic, false-alarm budget and SNR floor and the tracker's counts and speeds keep the chain's defaults: no scene has tuned anything for these sonars |

Since D-344 (`sonar-v3at`) the six AUV-design files (`fls_120k`, `fls_170k`, `fls_300k`, `fls_330k`, `fls_400k`,
`fls_750k`) name the Mills cross of their receive line (`sonar: fls_*_cross`); a cross shares its line's file, and its
default beam makes the line-array records (all but `metadata.array_id`), so the values above and their results stand.

**What the files give, measured** (CPU, host backend, simulated, ours). The quick `fls_120k_transit` (4 pings): every
track ahead, each of its four objects with a track within 0.36 to 1.85 m (both engines alike; the pinnacle also
carries extra tracks 5 to 10 m off); with the defaults every track lay astern, 219 to 471 m from the object nearest it.
`point_grid_fls_300k` and `point_grid_fls_750k` find all 20 grid targets ahead; the quick `harbour_fls_750k` finds all
six pilings, the mooring block and the quay wall in 71 detections (both engines alike). The pool scenes run with their
files: `pool_fls_l12_5d` 9 and 8 detections on its two pings, `pool_fls_p4_2v` 127 on its one quick ping (its walls at
one range resolution a cell; not tuned); neither confirms a track (fewer pings than the tracker's three). With the
defaults both engines refuse the pool records alike ("the receive window is shorter than three range cells").

**Not done.** Without a deployment file naming a sonar, the viewer runs the chain with `look: boresight` and says so on
the page. The FLS tracker and classifier are the gallery's, tuned on simulated transits; tuning them for the live chain
would move results and waits on the owner.

## Keys a new sonar must review

Bringing up another array, band, board or platform is a matter of files: a sonar file (`configs/sonars`), a deployment
file (`configs/deploy`) and, for the C++ program, the options `tools/sonar_live.py CONFIG --export-template` prints.
Nothing below is fixed in code any more. Run one ping first and read the line the programs print once,
`chain settings {...}`: it lists what the chain derived from the sonar, which values the file gave (`given`), which the
sonar's floor decided instead of the standing value (`scaled`), and `warnings`.

**From the sonar file, nothing to type.** Channel count, rows, pitch, band, pulse, sample rate, receive window, ADC
scale and the boards come from the sonar file through the record. The chain derives from them: range cell, CFAR guard
and training, tracker sigmas, the multipath bearing gate, the classifier's fit limit, the row tolerance and the passive
block length (`CONFIGURATION.md`, "Sizes the chain derives"). For an array like the ones shipped (kilometres of range,
2 kHz of band or more, a beam under 16°) these are the numbers used so far. Check them when the line says `scaled`.

**Review for every new sonar** (deployment file → `sonar_live` option):

| Key | Why |
| --- | --- |
| `source.sonar`, `source.port`, `nav.port`, `output.report_udp` | required or site-specific; there is no default sonar and no default port in code |
| `source.sample_bytes` → `stream_sample_bytes` | the boards' sample word (3 bytes). The block header does not say it; a wrong value is a counted bad block, never wrong samples |
| `source.sound_speed` → the template | leave it out unless the boards' timing (where the window opens and closes, where the synchronisation bursts sit) was set up with a speed other than the sonar file's nominal one; then state that speed, the same for sender and receiver. The measured speed goes in `chain.sound_speed` or the navigation datagrams, not here |
| `source.buffer_bytes` → `stream_buffer_bytes` | derived from the data rate; read the granted size at start-up and raise `net.core.rmem_max` if a warning says it is smaller |
| `source.queue_mb` → `stream_queue_mb` | 1024 MB of waiting blocks: seconds of stream = this / (channels × rate × bytes). A chain slower than real time fills it; the summary then counts dropped blocks |
| `source.timeout` → `idle_seconds` | longer than the longest silence of the stream (a board that sends only inside its receive window is silent for the rest of the ping interval); 0 for a service that must never end by itself |
| `source.host` → `bind` | the sonar network's interface, when the computer has several |
| `chain.bearings_deg` | the sector is a requirement; the step should be at most half a beamwidth (a warning says when it is not) |
| `chain.look` | `starboard` for a flank array numbered aft to fore; `boresight` for an array across the bow (a forward-looking sonar): see "A forward-looking sonar" |
| `chain.cfar.guard_m`, `train_m` | the standing 100 m and 300 m are for echoes spread by a waveguide at kilometres; a warning says when the receive window is shorter than both sides of them. A short-range sonar should set them |
| `chain.classify.multipath.max_excess_range` (800 m), `velocity` | the site: the longest extra path a bounce can have at the water depth and range worked; since D-155 also the range window on either side within which tracks are grouped, transitively, so too large a value merges separate objects at one bearing and velocity |
| `chain.classify.min_speed`, `static_speed`, `chain.tracker.process_noise`, `initial_speed_sigma`, `confirm_hits`, `max_misses` | the targets and the ping interval, not the sonar |
| `chain.tracker.association` | how detections are shared out among tracks: `likelihood` (default, D-141) or `in_order` (the rule before it) |
| `chain.cfar.false_alarms_per_ping`, `chain.min_snr_db` | the false-alarm rate wanted: expected false detections per ping in noise (10⁻³ in the chain; **2 × 10⁻⁴ on every long-range build's deployment file since D-349**, with `cfar.noise_model: map`, next rows), and a floor on `snr_db` (9 dB). `chain.cfar.pfa` is for `cell_statistic: mean` and `peak` only |
| `chain.cfar.range_estimate` | `first` (default with `multiscale`, D-160): a detection's range is its leading edge, or with stacked rows the elevation's own range where the elevation places it; `centroid` puts it at the energy-weighted mean of its samples, behind the target by the multipath spread (on `popoto_12km`, chain `popoto_vehicle`: +49.5 m against +0.9 m with `first`, D-157). A strong point echo reads a metre or two short with `first` where no elevation places it; the shortfall grows with the echo's SNR, not with the pulse length (D-264). Leave it out unless output from before D-160 is wanted for comparison |
| `chain.cfar.range_edge_correction` | `None` (default since D-280: `pulse` on modulated pings with `range_estimate: first` and `doppler.mode != sweep_bank`, else `off`), `pulse` or `off` (explicit opt-out): the leading edge referenced to the compressed pulse's own skirt, so a point echo reads at its peak (within 2 mm on average) and a nearer real arrival is kept; worse with it, two tracks 0.006 and 0.019 m further from the truth, and a weak highlight within 3 dB of a stronger arrival's skirt is read as that skirt |
| `chain.range_doppler` | `None` (default since D-283: `full` on LFM and HFM sweeps when neither `doppler.mode: sweep_bank` nor `doppler.tone: bank` is on, else `off`), `off` (opt-out), `ownship` or `full` (D-181, D-283): the sweep range-Doppler coupling, an echo closing at v reading `f0·v·T/B` nearer on `Lfm` and `f_stop·v·T/B` nearer on `Hfm` (`6 m` per `m/s` on the 2 s 4–6 kHz HFM). `ownship` corrects each detection's range, placement and time by the ownship's closing speed from navigation's velocity; `full` also moves each reported track along its line of sight by its own fitted closing speed (multiplying tracker radial-velocity scatter by the factor). Nothing on the report line says which setting made it. Keys: `CONFIGURATION.md` |
| `chain.cfar.merge_m`, `sidelobe_floor_db` | what is one detection: echoes of one bearing within the tracker's range sigma (15 m) are merged; the bearing sidelobe floor (−40 dB) is an assumption about the array's gain and phase errors until it is measured |
| `chain.cfar.hull_span_m`, `hull_highlights` | `0.0` (off) in the chain; **`100.0` and `5` on every long-range build's deployment file** (receive window closing at 5 km or more: `buildspec.LONG_RANGE_CFAR`; detector D-288, the default since D-293, owner approval Q67). A sparse multi-highlight scale over `hull_span_m` m (the `5` strongest `2` m sub-block peaks, background outside the hull span) plus hull merging and a `0.5 * hull_span_m` radial tracker gate. **What the default rests on:** its false alarms were measured as 0 in 4 target-free pings (D-288's `popoto_12km_deep` run, job `6b0ea55a6c5d61fff19305f5`); the deployed budget is `false_alarms_per_ping` 10⁻³, and with none seen the 95 % upper bound on the rate is about 3 / N a ping, so showing 10⁻³ needs on the order of 3000 target-free pings. It was **not run on the sea state 3 and 5 acceptance cases** (`ss3_baseline`, `ss5_hfm4p203` in `docs/tasks/doppler_deep12_eval.json` used the plain 2-scale detector). **What it costs:** two contacts on one beam within 100 m are merged into one; the tracker's radial measurement sigma widens from 15 to 52.2 m (`hypot(15, 0.5 * 100)`); point-echo thresholds rise by +0.073 to +0.082 dB (D-293). Gains: +2.1 to +3.4 dB on resolved 100 m hulls (D-293; +3.4 dB at 4.8 km over 5 seeds, D-288) |
| `chain.cfar.noise_model` | `replica` in the chain; **`map`, with `false_alarms_per_ping: 2.0e-4`, on every long-range build's deployment file since D-349** (the owner, 2026-12-04; `buildspec.LONG_RANGE_CFAR`; the cause and the fix: D-339, `PHYSICS_NOTES.md` Sec. 49, `docs/tasks/AUDIT_MEASUREMENTS.md`). Each ping's map measures its cell-mean looks and the cell mean and hull are planned on them, the hull counting every sample as a draw. **What it rests on:** at the deep 12 km site, on the same target-free pings, the three-row face (sea state 3) 44 -> 4 false detections in 6000 pings (7.3e-3 -> 6.7e-4 a ping), the sea-state-5 face 37 -> 4 in 3000 and 26 -> 5 in 3500 (D-339); those counts cannot tell 5e-4 from 1.5e-3, and the 10 000-ping proof against POP-3's 1e-3 (`GPUSONAR_JOB=falsealarm`, `tools/detector_search_factor.py --at-default --scene`, `proof` in its JSON) has not run. **What it costs:** every threshold rises; the sea-state-5 face's `oblique` hull 30 -> 28 of 30 pings, margins 0.15 to 0.3 dB lower (D-339). Not measured: the shallower sites, the 3 x 40 faces, the one-row and two-row files, recorded noise. The detector before D-349: `cfar: {noise_model: replica, false_alarms_per_ping: 1.0e-3}` (`buildspec.REPLICA_NOISE_CFAR`) |
| `chain.sync.reference`, `search_time`, `tolerance_us`, `min_quality` | several boards: the reference burst above the band, how far apart the boards can start (2 ms), how well they must agree (a twentieth of a period; tighter for rows) |
| `chain.elevation.*` (sector, `min_row_elements`, `water_depth`, sigmas, gradient) | stacked rows only; the row tolerance is derived |
| `chain.doa: sbl` on a row of more than 64 hydrophones | runs on the host reference (about half the speed); every report line then says `"sbl_fallback": true` |
| `chain.blanking.recovery_s`, `chain.decimate.*` | hardware recovery time (to be measured); the decimation follows the band and rate by itself |
| passive `f_low`, `f_high`, bearing sector, `n_average` | what is listened for; `n_fft` and `hop` are derived |
| `output.report_udp_max_bytes` | 65000: lower it if the receiving side's buffer is smaller |

**Wire formats are contracts.** The block stream (`sources/flank_stream.py`: `GSFB`, version 1, 128-byte header) and the
report line are unchanged for every existing peer. Per-board blocks (D-184) use flag bit 1 and the reserved u16 at offset
44 for the board id; a whole-array block leaves both zero, so it is the same bytes as before. That is a change to the
format, made compatibly and waiting on the owner. Two things were added in ways an existing peer does not notice: the sample word length is a
parameter set alike on both ends (the header has no field for it; adding one is a format change that has not been
made), and a report line too long for one datagram is sent as several complete lines with `"part": [k, n]` (a reader
that parses each datagram as JSON sees reports of the same ping with fewer detections; one that knows the field joins
them). The Holoscan report sink sees text, not lists: it groups whole lines into datagrams and refuses, counts and
reports a single line that is too long, where `build/bin/sonar_live` splits it.

## What is not there yet

- **Refraction in operation: what is still missing.** The coverage picture, the profile ensemble and rays through the
  ladder's profile are built (sections above). Not there: rays through water that changes with range; reverberation as
  a limit in the coverage picture and the link budget (D-198, `sonar-w2w3`); a useful depth from two rows among unresolved boundary echoes (the sigma now owns up to them and all six
  builds pass their self-tests, 42 of 42 on both engines, D-142 and D-143: the `popoto_face_2x32` rehearsal failed
  on the judge, not the chain; the depths are honest, not useful, `STATUS.md` open item 38); a multipath depth for the test AUV in 30 m of water (the ray
  mode answers `window`). `STATUS.md`, "Open and known wrong", has the list.
- The board forwarder: whatever turns a board's native output into its per-board `GSFB` stream (the merge of the
  boards' streams exists, D-184). The navigation adapter exists (`tools/nav_adapter.py`), but the mapping for the
  vehicle's own unit is a template: its interface document has not been seen.
- The surveyed lever arm and mounting rotation between the navigation unit and the array: the keys exist
  (`nav.lever_arm_m`, `nav.mount_rpy_deg`), the values are zero and unconfirmed. The array's velocity is not
  corrected for the lever arm (no attitude rates in the datagram).
- A service wrapper beyond the example unit `configs/deploy/sonar_live.service` (paths and
  user are placeholders; the vehicle's operating system is not known).
- Range correction for paths that arrive by the bottom (in deep water the simulated ship
  shows 300 m long in range, `SCENARIOS.md`).
- Telling a moored object from a rock, or a ship from a whale: the classifier uses the
  track only.
- Any run at the 12 km range on real water. The design's link budget and five simulated
  oceans are in `DESIGN.md` and `SCENARIOS.md`; the ocean changes the answer by tens of dB.
