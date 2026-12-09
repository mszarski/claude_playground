# Echo time to range through the record's sound-speed profile (`sonar-iiql`)

The owner, 2026-12-08: "go ahead, use the record and have a default that is flat", then "flat only when no profile is
present, otherwise use it". Code: `libs/live/include/sonar/live/range_map.hpp` (one class, both engines; bound as
`core.LiveRangeMapper`), the chain option `range_mapping` (`docs/CONFIGURATION.md`), the record's existing optional
`environment/profile_depth` / `profile_speed` (`docs/RECORD_FORMAT.md`), the simulator's `profile_known` opt-out.
Tests: `tests/python/test_range_map.py`.

## What was wrong (found 2026-12-08 on an L4, ours)

`flank_12km_summer_profile` (sonar-h8wx: 100 m of water, 1522 m/s above 15 m, 1490 m/s at the bed, the array at 10 m)
detects the ship on every ping and places it about 200 m too far: the chain turns echo time into range with the record's
one speed (1522 m/s at the array) while every path to the ship is bottom-bounced and covers horizontal range at an
effective ~1497 m/s (own rays: first arrival at 12 km after 8.018 s one way). `imaging_profile` (D-362) did not help: it
falls back to one speed beyond the direct-ray shadow (8.85 km here), and simulated records carried no profile.

## Method (ours)

- The record carries the profile the vehicle measured (`environment/profile_depth`, `profile_speed`; in the schema since
  1.0.0, written by the simulator since `sonar-iiql` unless the scenario says `profile_known: false`).
- Once per (profile, bed, receive depth to 0.5 m, record speed, window), a fan of rays from the array's depth
  (`libs/live/include/sonar/live/raytrace.hpp` `RayFan`, the chain's own layered-profile ray calculation: 2001 rays within
  +-30 deg, up to 400 boundary reflections, surface and bed mirrored) is read on a range grid (10 m, or coarser so that
  the window needs no more than about 400 points) at three depths: the nominal target depth (default: the array's own)
  and the two ends of an interval (default: the surface to the bed). At each range every arrival is kept with its level, and the timed one (the first, or with `arrival: leading_edge` the first within the detection margin: below) one-way time is
  kept (the chain times detections on their leading edge, D-158), made non-decreasing along range and inverted linearly.
- A detection at the one-speed range `r_flat` (time `t = r_flat / c_rec`) moves by `R(t) - sqrt((c_rec t)^2 - dz^2)`: the
  profile's part only. A profile equal to the record's speed everywhere gives no correction; the chain's other conventions
  (a slant range taken as horizontal) are as they were.
- `range_mapping_sigma_m`: half the correction's spread over the interval's ends and the nominal depth.
- Where no ray reaches the nominal depth at that time (a true shadow; no bed under a downward-refracting profile) the
  detection keeps `r_flat` and says `range_mapping: flat_shadow`.
- Where `imaging_profile` imaged the map through the profile, the detection's travel time is the one its curved path
  stands for (`sample_range`); the table maps that time, so the range does not depend on the path the map assumed (a
  boundary-free path in deep water with no bed given, where the echo came by the bottom).
- The bed: `range_mapping.water_depth_m` (an explicit override), else the record's `water_depth`; with neither, no table
  (`flat_no_bed`): a table on a guessed bed was worse than none (the diagnosis below).
- The arrival (`arrival: leading_edge`, default): at each range the first arrival within the detection's SNR over
  `min_snr_db` of the strongest there (what the leading edge can see above the chain's reporting floor; ours, an
  approximation of the single-sample threshold). Levels: the fan's spreading, and the bed's Rayleigh loss per bottom
  contact when `range_mapping.bottom` is given (no default: the record carries no bed type). `arrival: first` keeps the
  first-arrival map.
- `imaging_profile: scene` no longer images through a record's cast without a bed (the one-speed map instead).

## Limits (stated, not hidden)

- The transmitter's depth is taken as the array's (monostatic); water that changes with range is not carried (the record
  holds one profile); no bottom penetration; the bed is flat.
- The nominal depth matters little at long range over a bottom-bounce field (12 km summer: 2, 4, 6 m within 0.1 m) and
  more at short range; the sigma says how much.
- Not covered: the map's own delays (`imaging_profile`, D-362), the elevation stage's arrival search, the multipath-depth
  stage's and SBL's gates: they stay as they were.
- If the detector times the strongest family rather than the first, the mapping is late by that family's delay
  (`test_timing_the_strongest_family_instead_of_the_first`; numbers below).

## Numbers

Table level (`tests/python/test_range_map.py`; the first arrival from the simulator's own tracer `sim/own_rays.py`, NumPy,
independent of the chain's `RayFan`; flank_12km_summer_profile's water over the shelf's sand, the array at 10 m, the ship
at 12 km; ours, measured 2026-12-09):

| case | range error |
| --- | --- |
| the record's one speed (1522 m/s), flat | +203 m |
| through the record's true profile (`auto`) | -0.6 m (sigma over the whole column 5.5 m) |
| through the winter profile as recorded (1480-1481.7 m/s; a climatology 42 m/s off at the array) | **-131 m** |
| through the winter profile anchored to the record's 1522 m/s at the array | +206 m (no better than flat) |
| timing the strongest family instead of the first (ship at 4 m) | +0.33 m on top (0.216 ms later) |

**A wrong profile can be worse than none.** The winter climatology recorded for summer water moves the ship 131 m short;
anchored to the measured speed at the array it does nothing for a bottom-bounce field whose effective speed is set by
the slow water below the thermocline. The chain says where the range came from (`range_mapping_source: record`) and how
uncertain it is (`range_mapping_sigma_m`, the depth spread; with `profile_sigma_m_s` the profile's own error, r x sigma
/ c, added in quadrature): a deployment whose profile is a climatology should state its spread there.

On the test scene `flank_live_thermocline` (800 m, the target at the array's 60 m depth; imaging off) both engines map
alike and the mapped range is nearer the truth than the one-speed range (`test_both_engines_map_alike_and_the_map_moves_toward_the_truth`).

Scene level (before: `--range-mapping flat`, records without a profile and the chain at one speed; after: the default).
BEFORE, from the L4/A10G study logs of 2026-12-08/09 (`tools/flank_12km_study.py`, one row, on-bearing range error at
10 km unless said; GPU): illustrative summer profile +64 / +88 / +122 / +155 m at 4 / 6 / 8 / 10 km, ~+200 m at 12 km;
WOA23 summer sites at 10 km: Boston +196 m, Denmark Strait +116 m, Iceland-Faroe +122 m, Levantine +89 m, Sydney shelf
+54 m; slope over silt +300 to +375 m. The winter (well-mixed) twins sit within 7 m. First AFTER run (A10G, head `d57d733`, 8 km, one row, on-bearing range error before -> after): illustrative summer +122 ->
-6.5 m; Boston summer +162.5 -> -76.4 m; Iceland-Faroe summer +120.4 -> -53.9 m; Levantine summer +67.8 -> +43.3 m;
Sydney shelf summer +28.8 -> +10.5 m; **Denmark Strait summer +83.2 -> +87.3 m (worse by 4 m)**; `flank_env_deep_silt_1000m`
+323.7 -> +312.9 m; the winter twins within 7 m before and after. Diagnosis (table level, `own_rays` first arrival from 10
m to the ship at 4 m at 8 km against the mapper; ours, 2026-12-09):

| scene | site bed | flat | mapped, site bed | mapped, 100 m bed (what the run used) | strongest family after the first |
| --- | --- | --- | --- | --- | --- |
| illustrative summer | 100 m | +128.4 | +0.0 | +0.0 | 0 |
| Boston summer | 80 m | +209.2 | +0.0 | -29.2 | 0.5 ms |
| Iceland-Faroe summer | 450 m | +127.0 | +0.0 | +113.4 | 0 |
| Denmark Strait summer | 600 m | +81.6 | +0.0 | +78.3 | 2.9 ms |
| Sydney shelf summer | 120 m | +24.2 | +0.0 | +6.0 | 31.9 ms |
| Levantine summer | 120 m | +31.1 | -0.8 | +6.6 | 41.8 ms (first arrival 30.8 dB under it) |
| deep silt | 1000 m | +343.2 | +0.0 | +333.7 | 0 |

Three faults, none in the table itself: (1) the run's chain had no bed but the deployment file's `coverage.water_depth_m`
(100 m, the illustrative shelf's): every deep site was mapped over the wrong bed (Denmark Strait, deep silt: no change).
The study now gives the chain the site's depth (`range_mapping.water_depth_m`, as it gives `elevation.water_depth`).
(2) The records now carry the cast, so `imaging_profile: scene` (all flank files) imaged the map through it with no bed:
a boundary-free path where the echo came by the bed, and the mapping then kept the map's range: Boston and Iceland-Faroe
54-76 m short. The mapping now maps the travel time the map's path stands for in every case. (3) The study's 20 m gate
reads `first_range_m`, which the chain did not move with `range_m` (illustrative summer: -6.5 m on bearing, 0/6 in the
gate; Iceland-Faroe the reverse): the chain was wrong; it now moves `first_range_m` and `arrivals` with the range. Levantine at
8 km is not a weak-precursor case after all: its first arrival is 30.8 dB under the strongest, but a family 0.5 ms later is
within 2.1 dB of it, so the leading edge is within 0.4 ms of the first arrival (0.6 m). Sydney is the case where the
strongest family lies far behind (31.9 ms at 8 km): the leading-edge rule maps that family's time back to 8 km where the
first-arrival map puts it ~48 m far (`test_the_table_maps_the_arrival_the_detector_times`).

**Not yet a general fix.** The first A10G run fixed the illustrative profile at every range and Sydney, over-corrected
Boston, and left Denmark Strait, deep silt and Levantine (4-6 km) untouched, for the three faults above. The faults are
removed in the head that follows; its runs are owed. The scenes keep `water_depth_known: false` (D-101, kept by the owner
so records did not change): until a scene writes its depth the chain needs `range_mapping.water_depth_m`, which the study
gives from the scene.

AFTER for the fixed head: owed by the GPU runs launched
from `d57d733` and later heads (the job lines are in the package report); a reduced scene did not finish on one CPU core in
30 minutes.

### The 88f4f96 runs (A10G, 2026-12-09) and what is still wrong

On-bearing strongest detection's range error, before (flat) -> after, and pings with a detection in the 20 m gate after
(the in-gate detection can be another detection than the on-bearing strongest: the gate counts any detection whose
covered ranges, `first_range_m` to `first_range_m + extent_m`, reach the ship; the new study prints both). Worst first:

| case | range | before | after | in gate after |
| --- | --- | --- | --- | --- |
| deep silt (1000 m, array 50 m) | 4 km | +360 m | +360 m | 0/6 |
| Denmark Strait summer (600 m) | 4 / 6 / 8 / 10 / 12 km | +161 / +108 / +83 / +116 / +33 m | +163 / +111 / +87 / +121 / +39 m | 0, 0, 0, 0, 2 of 6 |
| Iceland-Faroe summer (450 m) | 12 km | +251 m | +124 m | 0/6 |
| Levantine summer (120 m) | 4 / 6 / 8 km | +31 / +39 / +68 m | +31 / +39 / +36 m | 1, 0, 0 of 6 |
| Gulf of Lion winter (90 m) | 4 km | -83 m | -81 m | 6/6 |
| Boston summer (80 m) | 4 / 6 / 8 / 10 / 12 km | +71 / +112 / +162 / +196 / +234 m | -20 / -38 / -28 / -44 / -65 m | 6/6 each |
| Iceland-Faroe summer | 4 / 6 / 8 / 10 km | +137 / +121 / +120 / +122 m | -4 / -7 / -7 / -5 m | 6/6 each |
| Sydney shelf summer | 4 / 6 / 8 / 10 / 12 km | +13 / +25 / +29 / +54 / +48 m | -11 / 0 / +4 / +5 / 0 m | 6/6 each |
| illustrative summer | 4 / 6 / 8 / 10 / 12 km | (+64 / +88 / +122 / +155 / +188 m) | 0 / -8 / -7 / -6 / -5 m | 6/6 each |
| Levantine summer | 10 / 12 km | +89 / +89 m | -6 / 0 m | 6, 4 of 6 |
| deep silt | 6 / 8 / 10 / 12 km | (+300 to +375 m) | +1 / -4 / -7 / -11 m | 6/6 each |
| winters and the constant-speed control | all | within 12 m | within 10 m (Boston winter -2 -> +10 m at 12 km) | 6/6 |

Gulf of Lion summer and `flank_env_summer_mud_60m`: nothing on the ship's bearing before or after (not a range problem).

Table level, reproducing these: the mapper given the BEFORE run's range as the detector's time gives the AFTER numbers
to within 1 m in every row checked (Denmark Strait +163.1 / +87.0 / +39.0, Iceland-Faroe 12 km +123.9, deep silt 4 km
+357.7, Boston -19.7 / -65.8, Sydney +4.7, illustrative -6.6). So the chain does what the table says; the faults are in
what the table is built for, or in what time the detector reports:

- **Nominal depth.** The code's default nominal depth is the array's (10 m; 50 m for deep silt). The ship is at 4 m. In
  Denmark Strait's surface duct and deep silt's 1000 m of refracting water the first arrival at 10 m (50 m) and at 4 m
  differ by up to 170 m (4 km) of range; the reported sigma said so (Denmark Strait 4 km: 86.8 m). The flank deployment
  files now set `range_mapping: {target_depth_m: 4.0, depth_interval_m: [2.0, 6.0]}` (the ship class's depth). Predicted
  from the BEFORE times: Denmark Strait -8.5 / +1.4 / -16.7 m at 4 / 8 / 12 km; deep silt 4 km +358 -> -159 m (better, still
  wrong); Levantine 4 km -0.8 -> +30.9 m and Boston 8 km -19.7 -> -47.2 m (both worse than with the array's depth, both still
  no worse than flat). A submerged target is now mapped as a ship.
- **The detector's time is not the ship's first arrival** in four rows, and I have not found why: at Boston the BEFORE
  range (+162 m at 8 km) is 47 m EARLIER than the own-rays first arrival at 4 m (+209 m flat), so any correct table maps
  it short (-47 m); deep silt at 4 km the same way (-159 m); Iceland-Faroe at 12 km the other way (+124 m: a later family
  timed); Gulf of Lion winter at 4 km is -83 m before and after (not the mapping). Finding out needs the chain's per-ping
  report (first range, extent, arrivals) beside the simulator's arrivals for the same pings: the study's JSON (`--out`
  without `--no-write`).

**So it is not a general fix.** Fixed at every range: the illustrative summer profile, Sydney, Iceland-Faroe to 10 km,
Levantine at 10-12 km, deep silt from 6 km. Predicted fixed by the 4 m nominal depth: Denmark Strait. Open: Boston
(over-corrected 20-65 m), deep silt at 4 km, Iceland-Faroe at 12 km, Levantine at 4-6 km.

### The 7be9952 runs (A10G, 2026-12-09; the ship's 4 m) and the next head

Measured (on-bearing strongest / in-gate detection, median over the pings, before = `--range-mapping flat` or the
earlier flat runs; in-gate pings after):

| case | km | on-bearing before -> after (m) | in-gate after (m) | in gate after |
| --- | --- | --- | --- | --- |
| Iceland-Faroe summer | 12 | +251 -> +124 | - | 0/6 |
| Levantine summer | 8 / 10 / 12 | +68 / +89 / +88 -> +36 / +57 / +56 | - | 0/6 |
| Levantine summer | 4 | +31 -> +31 | +27 | 1/6 |
| Gulf of Lion winter | 4 | -83 -> -82 | -82 | 6/6 |
| Boston summer | 4 / 6 / 8 / 10 / 12 | +71 / +112 / +162 / +196 / +234 -> -19 / -37 / -47 / -44 / -65 | the same | 6/6 |
| deep silt | 4 | (+360) -> -153 | -13 | 6/6 |
| Denmark Strait summer | 4 / 6 / 8 / 10 / 12 | +161 / +108 / +83 / +116 / +33 -> -8 / -4 / +2 / +53 / -15 | -8 / -4 / 0 / +4 / -15 | 6/6 each |
| Iceland-Faroe summer | 4 / 6 / 8 / 10 | +137 / +121 / +120 / +122 -> -5 / -8 / -7 / -5 | -11 / -8 / -7 / -5 | 6/6 |
| Levantine summer | 6 | +39 -> +8 | +8 | 6/6 |
| deep silt | 6 / 8 / 10 / 12 | (+300 to +375) -> -11 / -12 / -13 / -14 | the same | 6/6 |
| Sydney, illustrative summer, winters, control | all | | within 15 m | 6/6 |

The Denmark Strait prediction holds: the ship's 4 m in place of the array's 10 m took it from +83 to +161 m to inside the
gate at every range (the 10 km on-bearing +53 m is another detection: the in-gate one is +4 m). Deep silt at 4 km is in
the gate too (-13 m); its on-bearing strongest (-153 m) is another detection.

What the detector times, against the simulator's own eigenrays for the same points (the scene's provider at ping 0; flat
range minus the ship's mean slant range):

- Iceland-Faroe 12 km: detection +247.5 m; first arrival +127 m at -10 dB (one bottom contact); strongest family +258 m.
  The detector timed the strongest family, the table the first arrival.
- Levantine 6 / 8 km: detection +46.8 / +65.7 m; first arrival -0.1 / +31.6 m at -5.7 / -4.8 dB; strongest +64 / +96 m.
  A later family, not the first arrival.
- Boston 4 / 8 / 12 km: detection +61.5 / +155.5 / +229.5 m; the simulator's FIRST arrival to the nearest of the ship's
  points +79 / +203 / +296 m (0 to -2 dB, 3 to 10 bottom contacts). The detection is 18 / 48 / 66 m EARLIER than every
  modelled arrival, growing with range; its single-sample peaks start 50 to 70 m after its leading edge (a 140 to 164 m
  wide multiscale detection). No time-to-range table can fix a time before any arrival; the mapping's correction there is
  the right one for the modelled arrivals (-89 / -209 / -299 m). Not explained; a follow-up on the detector's leading edge
  of wide hull-scale groups (and the simulator's echo timing at many bottom contacts).
- Gulf of Lion winter 4 km: -83 m before and after (the mapping's correction is ~0 there); the same kind of early edge
  (single-sample peaks start 120 m after it, SNR 45 to 51 dB). Not the mapping.
- Deep silt 4 km in-gate -13 m: fine; the hull's nearest point is 12 m nearer than its mean.

The next head caps the leading-edge margin at 3 dB (`arrival_margin_db`, ours, one value for every site: first arrivals
4.8 to 10 dB under the strongest family were not timed) and adds the family ambiguity to the sigma. Replaying the 7be9952
detections' own times through it (table level, the same mapper as the chain): Iceland-Faroe 12 km +123 -> -8 m (sigma
83 m); Levantine 4 / 8 / 10 / 12 km +31 / +35 / +57 / +56 -> -1 / +3 / -7 / -7 m; **Levantine 6 km +7 -> -25 m (worse)**;
**Boston 10 km -44 -> -62 m (worse)**; **illustrative summer 4 km -1 -> -17 m (worse, inside the gate)**; Boston, Sydney,
Denmark Strait, deep silt and the illustrative profile otherwise unchanged; winters closer to zero (Boston winter 12 km
+9 -> +6 m). The flank deployment files' interval is now 2 to 300 m (the ship to the large submerged class), so the sigma
states the depth ambiguity of a target that is not a ship, and every detection reports the depth it assumed.

Open after this head: Boston summer (the detector's edge before any modelled arrival), Gulf of Lion winter at 4 km (the
same, not the mapping), Levantine 6 km (-25 m predicted).

### The 7e543bc runs (L40S, 2026-12-09) and the early leading edge

Measured with the 3 dB margin: the replay's predictions held to the metre. Iceland-Faroe 12 km +251 -> -7 m (6/6 in the
gate); Levantine 4 / 8 / 10 / 12 km +31 / +68 / +89 / +89 -> -1 / +4 / -6 / -7 m (6/6 each); the three rows predicted
worse are worse: **Levantine 6 km -24 m, Boston 10 km -61 m, illustrative summer 4 km -16 m** (all 6/6 in the gate: the
detection's covered ranges reach the ship). Every case with something on the ship's bearing is now 6/6 in the gate at
every range; Gulf of Lion summer and `flank_env_summer_mud_60m` have nothing on the bearing (before as after).

**Boston summer: the simulator's echo was early (fixed).** Matched-filtering the simulated Boston 8 km ping myself (the
chain's pulse compression, a beam steered at the ship by hand) put the echo's onset at +154.5 m flat, 49 m before the
scene's own provider's first eigenray to the ship's nearest point (+203.4 m): the record itself was early, not the
detector. Cause: the eigenray tier built each arrival's apparent position at the speed at the SOURCE's depth
(`EigenraySet.sound_speed = c(z_src)`, 1503.71 m/s at 10 m) while the synthesis kernel turns its distance back into time
with the RECORD's speed (1510.26 m/s, the profile at the reference depth 0): every echo lands early by
(c_src / c_record - 1) x range (-0.43 %: -35 m at 8 km, -52 m at 12 km). Fix (`sim/bellhop.py` `_kernel_speed`, also
Bellhop3D): `make_provider` gives the eigenray tiers the record's speed and the apparent positions use it; where the two
speeds agree (isovelocity water, a source at the reference depth) the source's own value is kept, so those scenes are
bit for bit as before. After: the onset at +195.6 m (the nearest point's first eigenray +203.4 m; the approaching ship's
HFM range-Doppler coupling accounts for a few metres). Tests: `tests/python/test_eigenray_kernel_speed.py`.

Scenes the fix moves (eigenray or eigenray3d tier, the array's speed and the record's apart): 24, the largest
`flank_env_deep_silt_1000m_woa` (-4.5 m per km of range), `flank_12km_woa_boston_mass_bay_summer` (-4.3 m/km),
`flank_env_summer_mud_60m_woa` (-2.0 m/km), `flank_12km_woa_med_west_gulf_of_lion_summer` (-1.3 m/km), Boston winter
(+1.0 m/km), `flank_env_summer_mud_60m` (and `_wind`, -0.9 m/km), `flank_env_deep_silt_1000m` (and `_wind`, -0.7 m/km), the
other WOA twins and `flank_12km_ocean_front` (+/-0.5 m/km or less). Unchanged bit for bit: `flank_12km`, `flank_patrol`,
`flank_12km_summer_profile` / `_winter_profile`, the trial, target, relief and fjord scenes (their speeds agree), and every
tier other than eigenray / eigenray3d (the FLS scenes). Before -> after on the moved scenes: the GPU study rerun.

**Gulf of Lion winter at 4 km (-83 m): not a timing error.** The record's echo starts where the eigenrays say (-24.9 m
against the nearest point's -13.5 m). The detection's leading edge sits at a fixed range (3936 to 3943 m flat in all six
pings, while the ship closes from 4076 to 3999 m): a stationary bright patch of the scene's bottom reverberation ~130 m
ahead of the ship at ping 0, 8 to 10 dB over its surroundings, which the hull-scale detector (100 m span) merges with the
ship's 45 to 58 dB echo into one detection (extent 142 m shrinking to 62 m as the ship reaches it); its leading edge is
the patch. Not the mapping and not the simulator's timing; a detector grouping matter, left as it is (changing it moves
every flank result).

