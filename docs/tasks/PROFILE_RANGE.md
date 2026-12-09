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
**Since 2026-12-09 (the owner) this fix is OPT-IN, `propagation.kernel_speed: record`; the default `source` is the timing
before it.** The live chain's ray depth takes record speed x time as arc length, and with the fix on the depth of a
150 m target at 6 km went 148.5 -> 296.9 m (`docs/tasks/HANDOFF_chain_depth_and_profile_imaging.md`). Every result in
this document marked 9bacc68 was measured with the fix on, i.e. with `kernel_speed: record`.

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

#### The 24 scenes the simulator fix moves

The record's `environment.sound_speed` on a profile scene is the profile at the environment's `reference_depth_m`,
default 0 m, the SURFACE (`environment.resolve`), not the speed at the array unless the scene sets the reference depth
to it (the trial, target, fjord, realenv and the 12 km illustrative scenes do; the WOA and flank_env site scenes do not).
`docs/RECORD_FORMAT.md` says the field is the speed at the sonar; on these 24 scenes it is not. With range mapping on,
the chain maps the time it measured with whatever speed the record states, so the mapped range does not depend on it;
the flat range does (the record's speed x time). Writing the speed at the array instead would move every one of these
records again: not done, a decision for the owner. The echo shift the fix removes (speed at the array against the
record's, at the scene's own target range; ours, from the scene files):

| scene | array depth (m) | record speed (m/s, at 0 m) | speed at the array (m/s) | target range (m) | echo shift before the fix (m) |
| --- | --- | --- | --- | --- | --- |
| `flank_12km_woa_boston_mass_bay_summer` | 10 | 1510.26 | 1503.71 | 12027 | -52.2 |
| `flank_env_deep_silt_1000m_woa` | 50 | 1531.54 | 1524.68 | 10032 | -44.9 |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | 10 | 1527.29 | 1525.34 | 12027 | -15.4 |
| `flank_12km_woa_boston_mass_bay_winter` | 10 | 1464.92 | 1466.34 | 12027 | +11.7 |
| `flank_env_summer_mud_60m_woa` | 10 | 1520.07 | 1516.97 | 4079 | -8.3 |
| `flank_env_deep_silt_1000m` (and `_wind`) | 50 | 1510.00 | 1509.00 | 10032 | -6.6 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 10 | 1470.14 | 1470.87 | 12027 | +6.0 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 10 | 1466.59 | 1467.20 | 12027 | +5.0 |
| `flank_env_summer_mud_60m` (and `_wind`) | 10 | 1522.00 | 1520.67 | 4079 | -3.6 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 10 | 1473.45 | 1473.86 | 12027 | +3.3 |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 10 | 1503.23 | 1503.57 | 12027 | +2.7 |
| `flank_12km_ocean_front` (and `_wind`) | 20 | 1502.00 | 1501.67 | 11547 | -2.6 |
| `flank_12km_woa_sydney_shelf_summer` | 10 | 1531.30 | 1531.10 | 12027 | -1.6 |
| `flank_env_winter_sand_200m_woa` | 10 | 1495.46 | 1495.74 | 8040 | +1.5 |
| `flank_12km_woa_med_east_levantine_summer` | 10 | 1545.51 | 1545.35 | 12027 | -1.2 |
| `flank_env_winter_sand_200m` (and `_wind`) | 10 | 1480.00 | 1480.17 | 8040 | +0.9 |
| `flank_12km_woa_sydney_shelf_winter` | 10 | 1518.40 | 1518.51 | 12027 | +0.9 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 10 | 1486.49 | 1486.39 | 12027 | -0.8 |
| `flank_env_gravel_30m_woa` | 8 | 1481.43 | 1481.48 | 3105 | +0.1 |
| `flank_12km_woa_med_east_levantine_winter` | 10 | 1519.59 | 1519.58 | 12027 | -0.1 |

Where else the same mismatch could live, checked: the `refracted` tier (FLS and SAS thermocline scenes) builds its
eigenray sets with the speed it was made with, the record's (`sim/refraction.py`): consistent, unchanged. Reverberation
on the eigenray tier (`sim/reverb.py`, `reverb_bistatic.py`) bins its power by the eigenrays' own delays, not by
apparent positions: its timing was right and is unchanged. Reverberation over relief (`reverb_relief.py`), the passive
one-way sources (`sim/sources.py`) and the per-path treatments (`sim/perpath.py`) build apparent positions from the
eigenray set's speed, so they had the same error on these scenes and take the same fix. Arrival comparisons
(`docs/own_rays_vs_bellhop.json`, `tests/python/test_own_rays_vs_bellhop.py`, `docs/benchmarks/eigenray_wind_h8wx.json`,
`docs/benchmarks/bellhop_nbeams_before_after.json`) compare delays and amplitudes, not records: unaffected. Committed chain
results on these scenes are moved and are regenerated on a GPU: the 12 km study (`docs/design/flank_12km*.json`), the
gallery (`docs/figures/gallery.json`), the classification evaluations (`docs/benchmarks/classify_rules_eval_*.json`),
the trade study (`docs/design/flank_trade_study.json`).

#### Follow-ups for the owner

- Gulf of Lion winter at 4 km (-82 m, 6/6 in the gate): a scene effect. A stationary bright patch of the scene's bottom
  reverberation, at 3936 to 3943 m flat in all six pings, 8 to 10 dB above its surroundings and ~130 m ahead of the ship
  at ping 0, merged with the ship's 45 to 58 dB echo by the hull-scale detector (100 m span) into one detection whose
  extent shrinks from 142 to 62 m as the ship closes from 4076 to 3999 m; its leading edge is the patch. The detector's
  grouping is not changed (it would move every flank result).
- The record's `environment.sound_speed` is the surface's on 24 profile scenes, not the array's (above).
- Whether to drop `water_depth_known: false` on the profile scenes (the chain then needs no depth override).

### The final runs (9bacc68, A10G, 2026-12-09): every head, worst first

On-bearing strongest detection's range error (median over six pings; the strongest detection on the ship's bearing at
any range) for flat (before: `--range-mapping flat`, or the earlier flat runs), 7be9952 (the ship's 4 m), 7e543bc (the
3 dB margin) and 9bacc68 (the simulator's echo timing fixed), with the in-gate detection's error and the in-gate count
at 9bacc68. Where the two columns differ the on-bearing strongest is another detection: Denmark Strait summer at 8 and 10
km (a second family 130 m behind the ship's first, 1 dB stronger on some pings: in gate -3 and -2 m), deep silt at 4 km
(in gate -9 m). Gulf of Lion summer and `flank_env_summer_mud_60m`: nothing on the ship's bearing at any head.

| case | km | on-bearing strongest: flat (before) | 7be9952 | 7e543bc | 9bacc68 | in-gate detection 9bacc68 | pings in gate 9bacc68 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `flank_12km_woa_giuk_denmark_strait_summer` | 10 | +116 | +53 | +53 | +48 | -2 | 5/6 |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 4 | -83 | -82 | -82 | -82 | -82 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 12 | +33 | -15 | -15 | -23 | -23 | 6/6 |
| `flank_12km_woa_boston_mass_bay_summer` | 10 | +196 | -44 | -61 | -17 | -17 | 6/6 |
| `flank_12km_summer_profile` | 4 | - | +0 | -16 | -17 | -17 | 6/6 |
| `flank_12km_woa_med_east_levantine_summer` | 6 | +39 | +8 | -24 | -16 | -16 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 4 | -12 | -8 | -11 | -13 | -13 | 6/6 |
| `flank_12km_woa_boston_mass_bay_winter` | 4 | -10 | -6 | -9 | -13 | -13 | 6/6 |
| `flank_12km_woa_med_east_levantine_summer` | 10 | +89 | +57 | -6 | -11 | -11 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 4 | +161 | -8 | -8 | -11 | -11 | 6/6 |
| `flank_12km_winter_profile` | 4 | - | -10 | -11 | -11 | -11 | 6/6 |
| `flank_env_winter_sand_200m` | 4 | - | -10 | -10 | -11 | -11 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 4 | -10 | -9 | -9 | -11 | -11 | 6/6 |
| `flank_12km_woa_med_east_levantine_winter` | 4 | -10 | -10 | -10 | -10 | -10 | 6/6 |
| `flank_12km_woa_sydney_shelf_winter` | 4 | -1 | -10 | -10 | -10 | -10 | 6/6 |
| `flank_12km_woa_boston_mass_bay_winter` | 8 | -5 | +5 | -2 | -10 | -10 | 6/6 |
| `flank_12km_woa_sydney_shelf_summer` | 4 | +13 | -11 | -11 | -10 | -10 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 4 | +137 | -5 | -5 | -2 | -10 | 6/6 |
| `flank_env_winter_sand_200m` | 10 | - | -3 | -9 | -10 | -10 | 6/6 |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 6 | -9 | -4 | -8 | -9 | -9 | 6/6 |
| `flank_env_gravel_30m` | 4 | - | -9 | -9 | -9 | -9 | 6/6 |
| `flank_env_deep_silt_1000m` | 4 | - | -153 | -153 | -149 | -9 | 6/6 |
| `flank_12km_woa_boston_mass_bay_winter` | 6 | -7 | -1 | -2 | -8 | -8 | 6/6 |
| `flank_12km` | 4 | - | -8 | -8 | -8 | -8 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 12 | +251 | +124 | -7 | -8 | -8 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 6 | -7 | -5 | -6 | -8 | -8 | 6/6 |
| `flank_12km_woa_med_east_levantine_winter` | 6 | -8 | -8 | -8 | -8 | -8 | 6/6 |
| `flank_12km_woa_med_east_levantine_summer` | 12 | +89 | +57 | -7 | -8 | -8 | 6/6 |
| `flank_12km_woa_sydney_shelf_winter` | 6 | +1 | -7 | -7 | -7 | -7 | 6/6 |
| `flank_12km_summer_profile` | 6 | - | -8 | -8 | -7 | -7 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 6 | -7 | -4 | -5 | -7 | -7 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 6 | +121 | -8 | -8 | -7 | -7 | 6/6 |
| `flank_env_deep_silt_1000m` | 6 | - | -11 | -11 | -7 | -7 | 6/6 |
| `flank_12km_winter_profile` | 10 | - | -6 | -7 | -7 | -7 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 10 | -6 | +3 | -3 | -7 | -7 | 6/6 |
| `flank_env_gravel_30m` | 6 | - | -7 | -7 | -7 | -7 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 12 | -5 | +6 | -1 | -7 | -7 | 6/6 |
| `flank_12km_woa_med_east_levantine_winter` | 10 | -7 | -5 | -7 | -7 | -7 | 6/6 |
| `flank_12km_woa_sydney_shelf_summer` | 10 | +54 | +5 | +5 | +7 | +7 | 6/6 |
| `flank_env_winter_sand_200m` | 12 | -6 | +2 | -5 | -7 | -7 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 6 | +108 | -4 | -4 | -7 | -7 | 6/6 |
| `flank_12km_woa_med_east_levantine_winter` | 8 | -7 | -5 | -7 | -7 | -7 | 6/6 |
| `flank_12km_woa_med_east_levantine_winter` | 12 | -6 | -4 | -7 | -7 | -7 | 6/6 |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 8 | -6 | -3 | -5 | -7 | -7 | 6/6 |
| `flank_12km_woa_boston_mass_bay_summer` | 6 | +112 | -37 | -37 | -7 | -7 | 6/6 |
| `flank_12km_woa_boston_mass_bay_summer` | 8 | +162 | -47 | -47 | -7 | -7 | 6/6 |
| `flank_env_winter_sand_200m` | 8 | -7 | -4 | -6 | -7 | -7 | 6/6 |
| `flank_12km_woa_boston_mass_bay_summer` | 12 | +234 | -65 | -65 | -7 | -7 | 6/6 |
| `flank_env_winter_sand_200m` | 6 | - | -6 | -6 | -6 | -6 | 6/6 |
| `flank_12km_winter_profile` | 6 | - | -6 | -6 | -6 | -6 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 8 | -6 | -3 | -4 | -6 | -6 | 6/6 |
| `flank_12km_woa_boston_mass_bay_winter` | 10 | -1 | +8 | +4 | -6 | -6 | 6/6 |
| `flank_env_deep_silt_1000m` | 8 | +324 | -12 | -12 | -6 | -6 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 8 | -6 | +2 | -3 | -6 | -6 | 6/6 |
| `flank_12km_winter_profile` | 12 | -5 | -4 | -6 | -6 | -6 | 6/6 |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 10 | -6 | -1 | -4 | -6 | -6 | 6/6 |
| `flank_12km_woa_boston_mass_bay_winter` | 12 | -2 | +10 | +6 | -6 | -6 | 6/6 |
| `flank_12km_woa_sydney_shelf_summer` | 8 | +29 | +5 | +5 | +6 | +6 | 6/6 |
| `flank_12km_woa_sydney_shelf_winter` | 8 | +2 | -6 | -6 | -6 | -6 | 6/6 |
| `flank_12km` | 6 | - | -6 | -6 | -6 | -6 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 8 | +120 | -7 | -7 | -6 | -6 | 6/6 |
| `flank_12km_summer_profile` | 8 | +122 | -6 | -6 | -6 | -6 | 6/6 |
| `flank_env_gravel_30m` | 8 | -6 | -6 | -6 | -6 | -6 | 6/6 |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 12 | -5 | +3 | -4 | -6 | -6 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 10 | -5 | -2 | -3 | -6 | -6 | 6/6 |
| `flank_env_deep_silt_1000m` | 10 | - | -13 | -13 | -6 | -6 | 6/6 |
| `flank_12km_woa_med_east_levantine_summer` | 8 | +68 | +36 | +4 | +5 | +5 | 6/6 |
| `flank_12km_winter_profile` | 8 | -6 | -3 | -5 | -5 | -5 | 6/6 |
| `flank_env_deep_silt_1000m` | 12 | +291 | -14 | -14 | -5 | -5 | 6/6 |
| `flank_12km_summer_profile` | 12 | +188 | -5 | -6 | -5 | -5 | 6/6 |
| `flank_12km_woa_sydney_shelf_winter` | 10 | +3 | -5 | -5 | -5 | -5 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 12 | -4 | -1 | -2 | -5 | -5 | 6/6 |
| `flank_12km_woa_sydney_shelf_winter` | 12 | +4 | -4 | -4 | -5 | -5 | 6/6 |
| `flank_12km_summer_profile` | 10 | - | -6 | -6 | -5 | -5 | 6/6 |
| `flank_12km` | 8 | -5 | -5 | -5 | -5 | -5 | 6/6 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 10 | +122 | -5 | -5 | -5 | -5 | 6/6 |
| `flank_env_gravel_30m` | 12 | -4 | -4 | -4 | -4 | -4 | 6/6 |
| `flank_env_gravel_30m` | 10 | - | -4 | -4 | -4 | -4 | 6/6 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 8 | +83 | +2 | +2 | +126 | -3 | 6/6 |
| `flank_12km` | 12 | -3 | -3 | -3 | -3 | -3 | 6/6 |
| `flank_12km` | 10 | - | -3 | -3 | -3 | -3 | 6/6 |
| `flank_12km_woa_sydney_shelf_summer` | 12 | +48 | -0 | -0 | +2 | +2 | 6/6 |
| `flank_12km_woa_sydney_shelf_summer` | 6 | +25 | +0 | +0 | +1 | +1 | 6/6 |
| `flank_12km_woa_boston_mass_bay_summer` | 4 | +71 | -19 | -19 | +1 | +1 | 6/6 |
| `flank_12km_woa_med_east_levantine_summer` | 4 | +31 | +31 | -1 | +0 | +0 | 6/6 |

What is left, worst first: Gulf of Lion winter at 4 km (-82 m, the reverberation patch merged by the hull-scale
detector; a scene effect, not changed); Denmark Strait summer 12 km (-23 m); Boston summer 10 km, illustrative summer
4 km and Levantine 6 km (-17, -17, -16 m: the three rows the 3 dB margin made worse, now inside the 20 m gate). Every
other case is within -13 to +7 m, as the constant-speed control (-3 to -8 m: the leading edge of the ship's nearest
point against its mean range).

#### The margin rule: 3 dB kept

Replayed on the 9bacc68 detections' own times (the same tables, nominal 4 m; median error in m; rules: `first`, the
first arrival; `const3`, the first within 3 dB of the strongest, the default; `snr`, within the detection's SNR over
`min_snr_db`; `spread`, the SNR margin unless the strongest family lies more than the hull span (100 m) behind, then 3 dB;
`hull`, the earliest 100 m window holding the strongest window's power less the SNR margin):

| case | first | const3 | snr | spread | hull |
| --- | --- | --- | --- | --- | --- |
| Levantine summer 4 / 6 / 8 / 10 / 12 km | +31 / +15 / +36 / +52 / +55 | -1 / -17 / +5 / -11 / -8 | +31 / +15 / +36 / +52 / +55 | +31 / +15 / +36 / -7 / -8 | +31 / +15 / +36 / +52 / +55 |
| Iceland-Faroe summer 12 km | +123 | -8 | +122 | -8 | +123 |
| Boston summer 10 km | +7 | -18 | +7 | +7 | +7 |
| illustrative summer 4 km | -2 | -18 | -2 | -2 | -2 |
| Boston winter 4 to 12 km | -12 to -3 | -14 to -6 | -12 to -3 | -12 to -3 | -12 to -3 |

No rule tied to the modelled spread beats the constant: the spread rule wins back Boston 10 km and the illustrative 4 km
(-18 -> +7, -2 m) but loses Levantine 4 to 8 km (-1 / -17 / +5 -> +31 / +15 / +36 m), outside the gate; the hull-window
rule behaves as the first arrival. With 3 dB the worst row is 18 m (inside the gate) against 36 m for the best
alternative. 3 dB stays (ours, one value for every site); the family ambiguity it cannot resolve is in the sigma.

#### The simulator fix, before -> after on the moved scenes the study runs (7e543bc -> 9bacc68, A10G)

The same chain on both heads; only the simulated echo timing differs. Flat rows are the record's own timing; auto rows
the chain's default. Worst moved: Boston summer flat +162 -> +203 m at 8 km and +234 -> +296 m at 12 km (the echo no
longer 41 and 62 m early), mapped -47 -> -7 and -65 -> -7 m; Boston winter flat -5 -> -13 and -2 -> -14 m (its echo had
been 12 m late at 12 km), mapped -2 -> -10 and +6 -> -6 m; Denmark Strait summer 12 km mapped -15 -> -23 m (in gate 6/6
both). Denmark Strait summer 8 km's on-bearing +2 -> +126 m is the other family turning strongest on four pings (SNR
22.7 -> 20.7 dB): its in-gate detection is +0 -> -3 m. Not in the study and moved by the fix (no chain result committed
for them here): `flank_env_deep_silt_1000m_woa` (-44.9 m at its 10 km target), `flank_env_summer_mud_60m_woa` (-8.3 m),
`flank_env_winter_sand_200m_woa`, `flank_env_gravel_30m_woa`, the `_wind` twins and `flank_12km_ocean_front` (and
`_wind`): their figures and gallery rows are regenerated with the scene pages.

| scene | km | mapping | on-bearing before -> after (m) | in-gate before -> after (m) | in gate before -> after | median SNR before -> after (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_12km_woa_boston_mass_bay_summer` | 8 | flat | +162 -> +203 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_boston_mass_bay_winter` | 8 | flat | -5 -> -13 | -5 -> -13 | 6 -> 6 | 34.9 -> 35.1 |
| `flank_12km_woa_sydney_shelf_summer` | 8 | flat | +29 -> +30 | +24 -> +24 | 2 -> 1 | 28.9 -> 29.0 |
| `flank_12km_woa_sydney_shelf_winter` | 8 | flat | +2 -> +2 | +2 -> +2 | 6 -> 6 | 28.5 -> 28.2 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 8 | flat | +83 -> +206 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_giuk_denmark_strait_winter` | 8 | flat | -6 -> -9 | -6 -> -9 | 6 -> 6 | 30.8 -> 31.2 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 8 | flat | +120 -> +121 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 8 | flat | -6 -> -8 | -6 -> -8 | 6 -> 6 | 28.5 -> 28.4 |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | 8 | flat | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 8 | flat | -6 -> -8 | -6 -> -8 | 6 -> 6 | 52.5 -> 52.6 |
| `flank_12km_woa_med_east_levantine_summer` | 8 | flat | +68 -> +69 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_med_east_levantine_winter` | 8 | flat | -7 -> -7 | -7 -> -7 | 6 -> 6 | 35.7 -> 35.7 |
| `flank_env_deep_silt_1000m` | 8 | flat | +324 -> +329 | - -> - | 0 -> 0 | - -> - |
| `flank_env_summer_mud_60m` | 8 | flat | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_env_winter_sand_200m` | 8 | flat | -7 -> -8 | -7 -> -8 | 6 -> 6 | 34.7 -> 34.7 |
| `flank_12km_woa_boston_mass_bay_summer` | 8 | auto | -47 -> -7 | -47 -> -7 | 6 -> 6 | 26.9 -> 26.9 |
| `flank_12km_woa_boston_mass_bay_winter` | 8 | auto | -2 -> -10 | -2 -> -10 | 6 -> 6 | 34.9 -> 35.1 |
| `flank_12km_woa_sydney_shelf_summer` | 8 | auto | +5 -> +6 | +5 -> +6 | 6 -> 6 | 28.9 -> 29.0 |
| `flank_12km_woa_sydney_shelf_winter` | 8 | auto | -6 -> -6 | -6 -> -6 | 6 -> 6 | 28.5 -> 28.2 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 8 | auto | +2 -> +126 | +0 -> -3 | 6 -> 6 | 22.7 -> 20.7 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 8 | auto | -3 -> -6 | -3 -> -6 | 6 -> 6 | 30.8 -> 31.2 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 8 | auto | -7 -> -6 | -7 -> -6 | 6 -> 6 | 31.5 -> 31.6 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 8 | auto | -4 -> -6 | -4 -> -6 | 6 -> 6 | 28.5 -> 28.4 |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | 8 | auto | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 8 | auto | -5 -> -7 | -5 -> -7 | 6 -> 6 | 52.5 -> 52.6 |
| `flank_12km_woa_med_east_levantine_summer` | 8 | auto | +4 -> +5 | +4 -> +5 | 6 -> 6 | 30.1 -> 29.8 |
| `flank_12km_woa_med_east_levantine_winter` | 8 | auto | -7 -> -7 | -7 -> -7 | 6 -> 6 | 35.7 -> 35.7 |
| `flank_env_deep_silt_1000m` | 8 | auto | -12 -> -6 | -12 -> -6 | 6 -> 6 | 26.4 -> 26.3 |
| `flank_env_summer_mud_60m` | 8 | auto | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_env_winter_sand_200m` | 8 | auto | -6 -> -7 | -6 -> -7 | 6 -> 6 | 34.7 -> 34.7 |
| `flank_12km_woa_boston_mass_bay_summer` | 12 | flat | +234 -> +296 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_boston_mass_bay_winter` | 12 | flat | -2 -> -14 | -2 -> -14 | 6 -> 6 | 38.3 -> 38.8 |
| `flank_12km_woa_sydney_shelf_summer` | 12 | flat | +48 -> +50 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_sydney_shelf_winter` | 12 | flat | +4 -> +2 | +4 -> +2 | 6 -> 6 | 33.0 -> 33.4 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 12 | flat | +33 -> +26 | +28 -> +23 | 2 -> 3 | 18.2 -> 18.3 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 12 | flat | -5 -> -11 | -5 -> -11 | 6 -> 6 | 31.9 -> 31.7 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 12 | flat | +251 -> +250 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 12 | flat | -4 -> -7 | -4 -> -7 | 6 -> 6 | 28.0 -> 28.2 |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | 12 | flat | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 12 | flat | -5 -> -8 | -5 -> -8 | 6 -> 6 | 44.0 -> 44.0 |
| `flank_12km_woa_med_east_levantine_summer` | 12 | flat | +89 -> +88 | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_med_east_levantine_winter` | 12 | flat | -6 -> -6 | -6 -> -6 | 6 -> 6 | 42.2 -> 42.3 |
| `flank_env_deep_silt_1000m` | 12 | flat | +291 -> +300 | - -> - | 0 -> 0 | - -> - |
| `flank_env_summer_mud_60m` | 12 | flat | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_env_winter_sand_200m` | 12 | flat | -6 -> -7 | -6 -> -7 | 6 -> 6 | 34.0 -> 34.0 |
| `flank_12km_woa_boston_mass_bay_summer` | 12 | auto | -65 -> -7 | -65 -> -7 | 6 -> 6 | 22.1 -> 22.9 |
| `flank_12km_woa_boston_mass_bay_winter` | 12 | auto | +6 -> -6 | +6 -> -6 | 6 -> 6 | 38.3 -> 38.8 |
| `flank_12km_woa_sydney_shelf_summer` | 12 | auto | -0 -> +2 | -0 -> +2 | 6 -> 6 | 24.8 -> 24.7 |
| `flank_12km_woa_sydney_shelf_winter` | 12 | auto | -4 -> -5 | -4 -> -5 | 6 -> 6 | 33.0 -> 33.4 |
| `flank_12km_woa_giuk_denmark_strait_summer` | 12 | auto | -15 -> -23 | -15 -> -23 | 6 -> 6 | 18.5 -> 18.5 |
| `flank_12km_woa_giuk_denmark_strait_winter` | 12 | auto | -1 -> -7 | -1 -> -7 | 6 -> 6 | 31.9 -> 31.7 |
| `flank_12km_woa_giuk_iceland_faroe_summer` | 12 | auto | -7 -> -8 | -7 -> -8 | 6 -> 6 | 20.6 -> 20.7 |
| `flank_12km_woa_giuk_iceland_faroe_winter` | 12 | auto | -2 -> -5 | -2 -> -5 | 6 -> 6 | 28.0 -> 28.2 |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | 12 | auto | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | 12 | auto | -4 -> -6 | -4 -> -6 | 6 -> 6 | 44.0 -> 44.0 |
| `flank_12km_woa_med_east_levantine_summer` | 12 | auto | -7 -> -8 | -7 -> -8 | 6 -> 6 | 25.2 -> 25.3 |
| `flank_12km_woa_med_east_levantine_winter` | 12 | auto | -7 -> -7 | -7 -> -7 | 6 -> 6 | 42.2 -> 42.3 |
| `flank_env_deep_silt_1000m` | 12 | auto | -14 -> -5 | -14 -> -5 | 6 -> 6 | 27.1 -> 27.1 |
| `flank_env_summer_mud_60m` | 12 | auto | - -> - | - -> - | 0 -> 0 | - -> - |
| `flank_env_winter_sand_200m` | 12 | auto | -5 -> -7 | -5 -> -7 | 6 -> 6 | 34.0 -> 34.0 |


#### Next steps (open at the end of sonar-iiql)

- The record's `environment.sound_speed` on the 24 site scenes is the surface's (`reference_depth_m` 0), not the
  array's, against `docs/RECORD_FORMAT.md`; writing the array's moves those records again (owner's decision).
- `water_depth_known: false` on the profile scenes: the chain then needs `range_mapping.water_depth_m` (the study gives it).
- Gulf of Lion winter 4 km (-82 m): the hull-scale detector merges a stationary bright reverberation patch ~130 m ahead
  with the ship; a detector grouping question, not changed (proposed for `docs/STATUS.md` known limits).
- Denmark Strait summer 12 km (-23 m, in gate 6/6) and the three 3 dB-margin rows (-16 to -17 m, in gate): watch.
- The moved scenes not in the 12 km study (`*_woa` flank_env twins, `_wind` twins, `flank_12km_ocean_front`): their
  gallery rows and pages regenerate on a GPU.

#### The record's speed at the array (bb1b481; the owner, 2026-12-09: "the record should be the speed at the array")

With a profile the simulator now writes `environment.sound_speed` as the local profile at the receive pose's depth, ping
by ping (the array's reference point; a towed or several-row array: its reference point; a platform that changes depth
gets each ping's own value), on every tier; scenes without a profile are unchanged. Every tier's apparent positions
follow the ping's record speed (`sim/bellhop.py` `KERNEL_SPEED`, set by `simulate_ping`; the refracted tier too), so the
echoes keep the eigenrays' own delays: the echo timing of 9bacc68 is unchanged and only what the record states moves.
Records that change: the 25 eigenray-tier site scenes above whose array speed differs from the surface's (largest:
`flank_env_deep_silt_1000m_woa` 1531.54 -> 1524.68 m/s, Boston summer 1510.26 -> 1503.71, `flank_env_summer_mud_60m_woa`
1520.07 -> 1516.97; then Gulf of Lion summer -1.95, Boston winter +1.42, summer mud (and `_wind`, `_spline`) -1.33, deep
silt (and `_wind`) -1.00, Denmark Strait +0.73 / +0.61, the rest under 0.5 m/s). Unchanged bit for bit (the array already
at the reference depth): all FLS and SAS thermocline scenes (refracted tier), the trial, realenv, fjord and 12 km
illustrative scenes (33 profile scenes). What moves on the changed scenes: the flat range by (c_array / c_surface - 1) x
range (Boston summer -0.43 %: -35 m at 8 km), the receive window's sample count, and the beamformer's steering speed
(at Boston summer's 5.7 degrees off broadside a 0.43 % speed difference turns the bearing by 0.025 degrees); the mapped
range does not depend on the record's speed (the table maps the time with the speed it was measured with). Tests:
`tests/python/test_record_speed_at_array.py`. Measured before -> after: the GPU job lines in the package report.

Measured (A10G, ff7df39 against 9bacc68, the 12 km site study at 8 and 12 km, on-bearing strongest / in-gate, m):

| case | km | mapping | before -> after (on-bearing) | in gate before -> after |
| --- | --- | --- | --- | --- |
| Boston summer | 12 / 8 | flat | +296 -> +243 / +203 -> +168 | 0 -> 0 |
| Denmark Strait summer | 8 | flat | +206 -> +84 (the other family no longer strongest) | 0 -> 0 |
| Denmark Strait summer | 12 | flat | +26 -> +34 | +23 -> +51 (3/6 -> 2/6) |
| Boston winter | 12 / 8 | flat | -14 -> -2 / -13 -> -5 | 6/6 |
| deep silt | 12 / 8 | flat | +300 -> +292 / +329 -> +324 | 0 -> 0 |
| Denmark Strait winter, Iceland-Faroe winter, Gulf of Lion winter | 8, 12 | flat | -11...-7 -> -6...-4 | 6/6 |
| Denmark Strait summer | 8 | mapped | +126 -> -2 (on-bearing family flip; in gate -3 -> -3) | 6/6 |
| Levantine summer, Sydney summer, Iceland-Faroe summer, Denmark Strait summer | 12 | mapped | -8 -> -4, +2 -> +5, -8 -> -6, -23 -> -22 | 6/6 |
| every other row (Boston summer mapped included) | 8, 12 | both | within 0.5 m | unchanged |

The flat ranges moved by the speed ratio as predicted (Boston summer -35 m at 8 km, -53 m at 12 km); the mapped ranges
stayed put to within 4 m (the record's speed cancels in the mapping), the one large mapped change being the on-bearing
detection switching family at Denmark Strait 8 km (its in-gate detection unchanged at -3 m).

