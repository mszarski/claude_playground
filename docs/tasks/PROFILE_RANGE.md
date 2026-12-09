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
  and the two ends of an interval (default: the surface to the bed). At each range the FIRST arrival's one-way time is
  kept (the chain times detections on their leading edge, D-158), made non-decreasing along range and inverted linearly.
- A detection at the one-speed range `r_flat` (time `t = r_flat / c_rec`) moves by `R(t) - sqrt((c_rec t)^2 - dz^2)`: the
  profile's part only. A profile equal to the record's speed everywhere gives no correction; the chain's other conventions
  (a slant range taken as horizontal) are as they were.
- `range_mapping_sigma_m`: half the correction's spread over the interval's ends and the nominal depth.
- Where no ray reaches the nominal depth at that time (a true shadow; no bed under a downward-refracting profile) the
  detection keeps `r_flat` and says `range_mapping: flat_shadow`.
- Where `imaging_profile` already placed a detection on a curved path (its `sample_range` differs from its map range),
  that range is kept; the mapping takes the points the map held straight (beyond the direct-ray shadow).
- The bed: `range_mapping.water_depth_m`, else `elevation.water_depth`, the record's `water_depth`,
  `coverage.water_depth_m` (all three flank deployment files give 100 m there).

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
+54 m; slope over silt +300 to +375 m. The winter (well-mixed) twins sit within 7 m. AFTER: owed by the GPU runs launched
from `d57d733` and later heads (the job lines are in the package report); a reduced scene did not finish on one CPU core in
30 minutes.

