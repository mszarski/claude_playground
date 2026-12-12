# Record format

One ping record is the unit every source produces and every stage consumes. This file
documents the on-disk container. The in-memory struct is `sonar::PingRecord` in
`libs/core/include/sonar/core/record.hpp`; the two have the same fields.

- Container: HDF5 (why: `DECISIONS.md` A-01).
- Schema: `gpusonar.record`, version **1.2.0** (`1.1.0` before `pkg/w11-liverange`, which added optional `environment/section/`; `1.0.0` before `sonar-o6tv`, which added analytic `waveform_type = 4`, HFM).
- Code: `libs/io` (`RecordWriter`, `RecordReader`, `validate`, `validate_file`).
- The files are plain HDF5. `h5py` reads them with no gpusonar code
  (`tests/python/test_record.py::test_file_is_readable_with_plain_h5py`).

**Changing this schema needs the project owner's sign-off.**

The sound-speed profile of the imaging correction (`sonar-xp9i` phase 2, 2026-12-04) is not in the record: it is carried
in the reconstruction options (`BpOptions::profile`, as the sediment interface of D-23 is) and given by the caller or the
chain step. That change kept schema 1.1.0. Since D-420, a reader may also derive imaging tables from the optional 1.2.0 section. The tables themselves are never stored.

**The sound-speed profile in the record (`sonar-iiql`, the owner 2026-12-08: "use the record and have a default that is
flat", then "flat only when no profile is present, otherwise use it").** The optional datasets
`environment/profile_depth` and `environment/profile_speed` have been in the schema since 1.0.0; until `sonar-iiql` the
simulator never wrote them. Now a simulated record carries the scenario's local profile unless the scenario says
`environment: {profile_known: false}` (the vehicle did not measure one), and the live chain maps echo time to horizontal
range through it by default (`chain.range_mapping`, `docs/tasks/PROFILE_RANGE.md`); a record without one is processed
with its one speed as before, bit for bit. **No field was added, so by the rules below the schema stays 1.1.0**: a 1.1.0
reader of any build reads these records, and every older record reads as "no profile". The validator gained the checks
listed under "Validator" (a validator change; no version step, as for `sonar-6u7a`).

## Conventions

- SI units: metres, seconds, radians, hertz. Angles in the sidecar and in configs are
  radians too.
- Frame: north-east-down. Body axes: x forward, y starboard, z down. Attitude is roll,
  pitch, yaw with the ASASIN Eq. 2 conventions.
- Times inside a ping are seconds relative to that ping's transmit instant. Fields ending
  `_ns` are integer nanoseconds since the Unix epoch, UTC.
- "Unknown" for an optional float is NaN. An absent dataset means an empty table.
- A NaN is never "unknown" for `samples/sample_rate`, `start_time`, `center_frequency` or the waveform's `f_start`,
  `f_stop` and `duration`: the live chain (both engines) refuses such a record by name at its input (libs/live
  `check_record`, sonar-6u7a). The schema is unchanged (1.1.0); the record validator flags the same fields.

## Conventions whose wording changed in 1.0.0, and the 1.1.0 addition

Version **1.1.0** (`sonar-o6tv`, owner-approved) adds `waveform_type = 4` (`WaveformType::Hfm`, analytic hyperbolic FM sweep, instantaneous period linear in time from `1 / f_start` to `1 / f_stop` over `duration` with Tukey taper `window_alpha`). No dataset or attribute was added or removed; a `1.1.0` reader reads all `1.0.0` files unchanged. A `1.0.0` binary does **not** reject a `1.1.0` file: its reader (`libs/io/src/record_file.cpp`, `RecordReader`) checks only the major version and casts `waveform_type` to the enum without validating it, so it opens the file and carries `waveform_type = 4` as a value it has no case for; what its simulator or matched filter then does with such a record is undefined (corrected 2026-12-03; D-283 said it rejects the value). The notes below record what existing fields hold. They were checked against `libs/core/include/sonar/core/record.hpp`.

- **`transmit/source_level_db` and `transmit/amplitude` are peak values.** The header says
  so: they describe the amplitude of the sinusoid, not its rms. **Configurations state
  source levels as RMS** (`transmit.waveform.source_level_db_rms`; the older key
  `source_level_db` is accepted with a `FutureWarning` and read as RMS; `DECISIONS.md`
  D-102). When a record is made from a configuration, the stored `source_level_db` is the
  configured RMS level plus 3.01 dB (`make_record` in `python/gpusonar/sonar.py`), and
  `sonar.record_source_level_db_rms(record)` converts back. So a record made from a
  197 dB RMS configuration carries 200.01. A reader that takes the stored number for an
  RMS level in a sonar equation is 3 dB optimistic. Records written before D-102 hold the
  configured number unchanged, which the simulator then treated as a peak level.
- **`environment/sound_speed` is the sound speed at the sonar.** Where the simulated water
  has a profile, or a profile that changes with range (D-110, D-111), the record carries
  the local profile's value at the sonar's depth, which is what a vehicle would measure.
  Since `sonar-iiql` (the owner, 2026-12-09) the simulator takes that depth from each ping's
  receive pose (the array's reference point, z down from the sea surface; a towed or
  several-row array: its reference point, not each row); before, it wrote the profile at the
  environment's `reference_depth_m` (the surface by default), which on 25 site scenes was up to
  6.9 m/s off the array's. No field changed (still 1.1.0).
  It is not a mean over the path. `profile_depth` and `profile_speed`, when present, are
  the local profile too; the record has no field for water that changes with range.
- **`environment/profile_depth` and `profile_speed` (`sonar-iiql`).** Depth in metres below the sea surface, positive
  down; speed in m/s; depths strictly increasing; both the same length; at least two samples to mean anything (one
  sample, or speeds all equal, is one sound speed and the chain treats the record as flat). The profile is what the
  vehicle measured or was given (a CTD or SVP cast, a climatology): the local one; water that changes with range has no
  field. Its value at the array's depth should agree with `sound_speed` (the validator warns beyond 2 m/s, ours).
  `water_depth` beside it gives the bed the chain's time-to-range table reflects from; when it is NaN the chain takes
  `range_mapping.water_depth_m`, `elevation.water_depth` or `coverage.water_depth_m` from its configuration.
- **`environment/temperature` and `salinity` may be NaN.** The gain step's default since
  D-91 derives absorption from them; a record without them gets no absorption and a
  warning, and `absorption: record` raises.
- **`environment/water_depth` may be NaN although the simulation had a bottom.** 21
  shipped scenarios simulate a bottom the record does not mention (D-101); the chain reads
  the record's depth for elevation, so those were kept as they were.
- **`metadata/extra_json` carries more than before**, still as a free-form JSON object:
  under `nav`, the navigation unit's one-sigma figures and its (depth, sound speed)
  samples, so that a replay reproduces the live run's sound-speed ladder (D-129). A
  simulated record also says, under `gpusonar` → `engine`, what each simulator stage with
  an engine choice ran on, e.g. `{"gpusonar": {"engine": {"eigenrays": "cpp", "pairing":
  "cpp", "synthesis": "cpp_host", "reverberation": "cpp_host"}}}` (a-engrec; the values
  and their meaning: `python/gpusonar/sim/engine.py` and `CONFIGURATION.md`). Readers
  ignore it. Since D-335 a simulated HFM echo made with a re-seed interval other than 4
  says so as `{"gpusonar": {"hfm_reseed_interval": 8}}`; since D-338 that is every default host or CUDA
  HFM record (the default there is 8; a Metal default record, at 4, carries none). Since D-344 a
  Mills-cross ping of a steered beam, or of a schedule of more than one beam, carries its beam as
  `{"gpusonar": {"transmit_beam": {...}}}` (`python/gpusonar/transmit_beams.py`); the default beam
  writes nothing, and its record differs from the line-array sonar's only in `metadata.array_id`. The record does not say which Bellhop program
  (Fortran, bellhopcxx, bellhopcuda) made its arrivals (D-331; the provider's `program` and `program_args` do).
  Checked 2026-12-04 (`sonar-ho7w`, `sonar-l9cf`): no decision from D-314 to D-344 changed the schema (`kSchemaMinor = 1`).
- **`metadata/tvg_time` and `tvg_gain_db`** also hold a reported gain switch during
  transmit when the simulator's overload model is asked to report one (D-125). The
  simulator's truth about overload is never written into the record.
- A sampled transmit pulse is carried in the existing replica fields, as described under
  the transmit table below (D-74).

## Versioning

- Root attributes `schema_version_major`, `_minor`, `_patch`.
- Major: a reader refuses a file whose major version differs from its own.
- Minor: fields or enum values were added (`1.1.0`: `waveform_type = 4`, HFM). `1.x` readers read earlier `1.y` files (`y <= x`).
- Patch: documentation or validator changes only.

## File layout

Where the record sits between the sources (simulator, recordings, boards) and the chains (from
`tools/architecture_diagrams.py`; how the simulator fills it: [`SIMULATION_SETUP.md`](SIMULATION_SETUP.md) section 7):

![Data flow through the one record](architecture/dataflow.png)

```
/                                   attributes: schema_name, schema_version_{major,minor,patch},
                                                created_by, config_yaml
/pings/00000000/                    one group per ping, zero-padded index, in write order
/pings/00000001/
...
/truth/                             optional; simulator ground truth (free-form float64 arrays
                                    and string attributes)
```

`config_yaml` holds the resolved config that produced the file, verbatim.

### One ping group

Scalars are attributes; tables are datasets. `C` = channels, `N` = samples.

**Samples** (attributes on the ping group, plus one dataset)

| Name | Type | Meaning |
| --- | --- | --- |
| `samples` | dataset `[C, N]` | float32, int16 or int32 for real data; a compound `{r, i}` of the same base type for complex data (h5py shows float32 pairs as complex64) |
| `n_channels`, `n_samples` | int64 | shape, repeated so a header-only read needs no dataset access |
| `sample_kind` | int64 | 0 real passband, 1 complex baseband, 2 complex analytic (carrier present) |
| `sample_rate` | float64 | Hz |
| `center_frequency` | float64 | Hz; the removed carrier for baseband data |
| `start_time` | float64 | time of sample 0 relative to transmit, s; may be negative |
| `storage_type` | int64 | 0 float32, 1 int16, 2 int32 |
| `storage_scale` | float64 | physical value = stored integer × scale (integer storage only) |

Integer storage keeps raw ADC counts compact: 12-bit ultrasound samples as int16,
24-bit hydrophone samples as int32. In memory, samples are always float32.

**`transmit/`**

| Name | Type | Meaning |
| --- | --- | --- |
| `time_ns` | int64 attr | transmit instant |
| `kind` | int64 attr | 0 point source (real or virtual), 1 plane wave |
| `direction` | `[3]` | body-frame unit vector of travel, plane wave only |
| `waveform_type` | int64 attr | 0 CW, 1 LFM, 2 Gaussian, 3 arbitrary, 4 HFM (hyperbolic FM, since 1.1.0) |
| `f_start`, `f_stop` | float64 attr | Hz; equal for CW; a Gaussian pulse is centred on their mean and `f_stop − f_start` is its −6 dB bandwidth; LFM sweeps frequency linearly and HFM sweeps period `1/f` linearly from `f_start` to `f_stop` |
| `duration` | float64 attr | s |
| `window_alpha` | float64 attr | Tukey taper fraction of the envelope, 0 = rectangular |
| `source_level_db` | float64 attr | dB re 1 µPa at 1 m, **peak** (the level of the pulse's peak pressure; 3.01 dB above the RMS level a configuration states), NaN if unknown |
| `amplitude` | float64 attr | peak amplitude at 1 m in the sample units |
| `replica_sample_rate` | float64 attr | Hz, arbitrary waveform only; must exceed twice the top of the band |
| `replica` | `[M]` | arbitrary waveform only: real passband samples of the transmitted pulse divided by `amplitude`, sample 0 at emission time 0, carrier `(f_start + f_stop) / 2` |

For an arbitrary (sampled) waveform, type 3, the existing fields mean the following (`DECISIONS.md` D-74):

- `replica` is the real passband pulse `Re{b(u) · exp(2πi·F·u)}`, that is, the
  transmitted pressure at 1 m divided by `amplitude`, with `b` the complex envelope of
  unit peak. Sample 0 is at emission time 0 and sample k at `k / replica_sample_rate`.
- `f_start` and `f_stop` are the occupied band; their mean is the carrier `F`. `duration`
  is the pulse length.
- `replica_sample_rate` must exceed twice the top of the band. The simulator writes
  4 × the top of the band unless `transmit.waveform.replica_sample_rate` says otherwise.
- Processing rebuilds the envelope from the replica (analytic signal, mixed down by `F`),
  so a record read back from a file pulse-compresses as the one in memory did.
- The replica is stored with every ping as float64: a 1 s pulse at 6–10 kHz is 40,001
  samples.
- A record the simulator makes from a sampled pulse carries
  `{"gpusonar": {"echo_synthesis": "numpy_sampled"}}` in `metadata/extra_json` when its
  echoes were synthesised by the NumPy engine. Since D-81 the C++ kernel is the default
  and writes no such note; NumPy runs when it is asked for, with `table_factor: 0`, or
  with more than 32 `gain_knots`.

**`geometry/`**

| Name | Shape | Meaning |
| --- | --- | --- |
| `tx_pose`, `rx_pose` | `[4, 3]` | rows: position (NED, m), roll/pitch/yaw (rad), velocity (NED, m/s), attitude rates (rad/s), all at the transmit instant. Two poses because the projector can be on a different body from the array. |
| `tx_lever_arm`, `tx_boresight`, `tx_beamwidth` | `[3]`, `[3]`, `[2]` | transmitter in the body frame; beamwidth is (azimuth, elevation) FWHM, NaN = omnidirectional |
| `rx_lever_arm`, `rx_boresight`, `rx_beamwidth` | `[C, 3]`, `[C, 3]`, `[C, 2]` | one row per channel |
| `frame_origin_lla` | `[3]` | latitude (deg), longitude (deg), altitude (m) of the NED origin; NaN if not georeferenced |

Position of a body point at time `t` after transmit:
`position + velocity·t + R(rpy + rates·t) · lever_arm`. This first-order model is the
paper's kinematic model and is what the backprojection kernel evaluates.

**`navigation/`** (rows are samples inside this ping's interval; `t` relative to transmit)

| Name | Columns |
| --- | --- |
| `ins` `[K, 13]` | t, position (3), roll/pitch/yaw (3), velocity NED (3), attitude rates (3) |
| `dvl` `[K, 5]` | t, body velocity (3), altitude above the seafloor (NaN without bottom lock) |
| `gps` `[K, 5]` | t, latitude, longitude, altitude, horizontal accuracy |
| `depth` `[K, 2]` | t, depth (positive down) |

**`calibration/`** (one entry per channel)

| Name | Meaning |
| --- | --- |
| `gain` `[C]` | linear amplitude gain of the channel; conditioning divides by it |
| `phase` `[C]` | rad at `center_frequency`; conditioning removes it |
| `delay` `[C]` | s; conditioning advances the channel by it |
| `position_offset` `[C, 3]` | body-frame correction added to the nominal lever arm |

**`environment/`**

| Name | Meaning |
| --- | --- |
| `sound_speed` | m/s at the sonar (the local value; see "Conventions whose wording changed") |
| `temperature`, `salinity`, `water_depth` | °C, PSU, m; NaN if unknown |
| `profile_depth`, `profile_speed` | optional sound-speed profile: depth (m below the surface, positive down) strictly increasing, speed (m/s); the local one the vehicle measured. Written by the simulator since `sonar-iiql` (unless `profile_known: false`); read by the live chain's range mapping and its `imaging_profile: scene` |
| `section/` | optional range-dependent ocean, bathymetry, and seabed subgroup (**since 1.2.0**, `pkg/w11-liverange`; absent in `1.0.0`/`1.1.0` records and whenever no range-dependent data is present). Subgroup datasets/attributes: `azimuth [B]` (optional, world NED rad, strictly increasing; absent/empty means $B=1$ isotropic), `range [R]` (m, strictly increasing, `range[0] == 0.0`), `depth [Z]` (m below surface, positive down, strictly increasing), `speed [B, R, Z]` (m/s), optional `sigma [B, R, Z]` (1-sigma m/s), optional `bathymetry [B, R]` (m below surface, NaN at individual nodes allowed), optional `bottom_speed [B, R]`, `bottom_density [B, R]`, `bottom_attenuation [B, R]`, `bottom_shear_speed [B, R]`, `bottom_shear_attenuation [B, R]`, and string attributes `bundle_id`, `provenance`. |

**`metadata/`**

| Name | Meaning |
| --- | --- |
| `array_id` | name of the sonar config that describes the array |
| `mode` | 0 unknown, 1 FLS, 2 SAS, 3 flank |
| `sequence` | ping counter from the source |
| `sub_sequence` | index within a multi-transmit scan: mux phase, compounding angle |
| `channel_element` `[C]` | index of each channel's element in the full array. This is how the two halves of a 64-of-128 mux capture are told apart. |
| `channel_board` `[C]` | index into `boards` |
| `boards` `[B, 5]` | per capture board: clock offset (s), clock drift (ppm), sample index of the 1PPS edge (NaN if none), reference channel (−1 if none), synchronised flag |
| `hardware_gain_db` | fixed analogue gain |
| `tvg_time`, `tvg_gain_db` | knots of the hardware gain ramp, time since transmit and dB above the fixed gain |
| `adc_bits`, `adc_full_scale` | converter resolution, and the sample value at full scale (for clipping checks) |
| `extra_json` | source-specific settings as a JSON object |

## Validator

`validate(record)` and `validate_file(path)` return a list of issues, each with a
severity, a dotted field path and a message. They never throw on bad data.

Errors (the record is unusable):

- shapes: sample buffer size, one geometry element and one calibration entry per channel,
  channel maps sized to the channels, table pairs of equal length;
- values: non-finite samples or poses, non-positive sample rate, sound speed, gain or
  pulse duration, non-unit boresight or direction vectors;
- band: the transmit band does not fit in a complex baseband sample rate;
- order: navigation times, profile depths or gain-ramp times not increasing; transmit
  times going backwards in a file;
- profile (`sonar-iiql`): a profile speed that is not positive and finite, a profile depth that is not finite;
- section (`1.2.0`): when `environment/section` has data, non-finite or non-increasing `range` / `depth` / `azimuth`, `range[0] != 0.0`, `azimuth` span exceeding $2\pi$, mismatched shapes or non-positive `speed` / `bottom_speed` / `bottom_density` / `bathymetry`, negative `sigma` or attenuation;
- file: wrong schema name, unsupported major version.

Warnings (usable, but look):

- real sampling below Nyquist for the band (legitimate for deliberate bandpass sampling);
- samples at ADC full scale, with the count;
- sound speed outside 1300–1700 m/s;
- profile (`sonar-iiql`): a first depth above the surface (negative), a single sample, a first depth below `water_depth`,
  and the profile at the receive pose's depth (clamped to its ends) more than 2 m/s from `sound_speed`;
- section (`1.2.0`): `depth[0] < 0.0`, speeds outside 1300–1700 m/s, or `speed(b=0, r=0, z=rx_z)` more than 2 m/s from `sound_speed`;
- empty array ID, unknown mode, pitch within 1° of gimbal lock, sequence going backwards.

## WAV sidecar

A `.wav` file cannot carry geometry or ping timing, so a YAML sidecar supplies them.
`gpusonar.sources.WavSource(sidecar_path)` reads Flank recordings and generic
multichannel `.wav` this way and yields ordinary ping records.

```yaml
array_id: flank_8
mode: flank                       # fls | sas | flank | unknown

# One multichannel file, or one file per channel (same rate and length).
file: trial_2026_11_03.wav
# files: [ch0.wav, ch1.wav, ...]

sample_rate: 96000                # optional; must agree with the audio if given
scale: 1.0                        # sample value of a full-scale input (default: ±1.0)
adc_bits: 24                      # optional; default taken from the file
hardware_gain_db: 0.0

# Element lever arms in the body frame: an explicit list of [x, y, z] ...
elements: [[-0.0945, 0, 0], [-0.0675, 0, 0], ...]
# ... or a uniform line, centred on `origin`:
# elements: {count: 8, pitch: 0.027, axis: [1, 0, 0], origin: [0, 0, 0]}
boresight: [0, 1, 0]
beamwidth: {az: 3.14, el: 3.14}   # optional, rad

transmit:
  lever_arm: [0, 0, 0.5]
  waveform: {type: lfm, f_start: 20000, f_stop: 35000, duration: 0.01,
             window_alpha: 0.1, source_level_db: 190}

pings:
  times: [0.10, 2.10, 4.10]       # transmit times in seconds from the start of the file
  # times: {first: 0.10, interval: 2.0, count: 50}   # or a regular train
  window: [0.0, 1.5]              # start after transmit, and duration, s

recording_start_ns: 1700000000000000000   # UTC of the first sample, optional
pose: {position: [0, 0, 5], rpy: [0, 0, 0], velocity: [0, 0, 0]}
environment: {sound_speed: 1480, temperature: 18, salinity: 0, water_depth: 6}
frame_origin_lla: [-31.95, 115.86, 0]

# Several boards with their own clocks (for the sync stage):
boards:
  - {channels: [0, 1, 2, 3, 4, 5, 6, 7], reference_channel: 7}
  - {channels: [8, 9, 10, 11, 12, 13, 14, 15], reference_channel: 15}
```

Behaviour worth knowing:

- Ping windows are snapped to whole samples. `samples.start_time` reports where the
  window really starts, so the snap costs no timing accuracy.
- A ping whose window runs off the recording is dropped and counted in
  `WavSource.dropped_pings`.
- Contradictions are errors, not guesses: element count against channel count, sidecar
  sample rate against the audio, per-channel files of different lengths or rates.
- 24-bit PCM is supported (it arrives left-justified in 32 bits and is scaled to ±1).
