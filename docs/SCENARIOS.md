# Realistic scenarios, mode by mode

Every mode of the suite has scenarios with extended scenes, run end to end: simulate,
condition, (estimate motion,) image, (detect and track). Every one of the **141** scenario
files in `configs/scenarios` is catalogued visually in [`SCENARIO_ATLAS.md`](SCENARIO_ATLAS.md)
with four per-scenario artefacts (plus the gallery's result figures and animations), all made
from its YAML file:

| What | Where | Made by |
| --- | --- | --- |
| Geometry diagram: plan and side view (including one-way sources, mirror walls, short-range windows, range-dependent beds/SSPs and 3-D seabed contours); for Bellhop scenarios the sound-speed profile and transmission loss; for `refracted` scenarios the depth profile | `docs/scenarios/<name>.png` (**all 132 of 132** scenario files) and `docs/scenarios/transmission_loss.json` | `tools/scenario_diagrams.py` |
| 3-D scene, multipath & formed-beam-sector diagram: 3-D perspective of the water column, boundaries/relief, depth drop-lines, 3-D specular surface/bottom bounce paths, target trajectories, sloped 3-D formed sector corridor + target-bearing `-3 dB` lobe (`D-297`, `sonar-08sh`), 3-D array geometry, and 2-D Az × El `-3 dB` pattern | `docs/figures/scenes/<name>_3d.png` (**all 132 of 132** scenario files) | `tools/scenario_beams_3d.py` |
| Result figure: the image, detections, tracks | `docs/figures/<name>.png` | `tools/gallery.py` |
| Animation | `docs/figures/<name>.gif` | `tools/gallery.py` |
| Scene pages (D-248): rays and bounces per tier, beams, the boundary and water models in force with their sources, the parts of the signal, and an interactive 3-D WebGL page with a steerable 3-D volumetric beam lobe (and optional sound at each hydrophone) | **All 132 of 132** scenarios committed under `docs/figures/scenes/` (`<name>.png` 2-D ray/beam/signal page and `<name>.html` CDN 3-D WebGL page, rendered on CUDA/host with Bellhop and Bellhop3D including the four tone-and-sweep scenes and the six `eigenray3d` scenes; `index.html` and `index.json` list all 132, and `flank_trial_100m.audio/` holds its sidecar hydrophone audio). Since D-253 the live chain drawn on the same page (`--chain`: detections, tracks, truth; `docs/tasks/VISUALIZATION.md` section 15), two such pages under `docs/figures/scenes/chain/`; all nine FLS sonars run with their tuned deployment files (`D-292`, `sonar-tpex`, `sonar-w3fq`, D-303, D-304) | `tools/scenario_view.py` |

- **Mills cross (`sonar-v3at`, 2026-12-04):** every scene below that names a 2-D FLS sonar (`fls_120k`, `fls_170k`,
  `fls_300k`, `fls_330k`, `fls_400k`, `fls_750k`) now runs its Mills cross `fls_*_cross` (the same receive line with a
  vertical transmit line). Its default beam keeps the old vertical field and makes the old sonar's records bit for bit
  (all but `metadata.array_id`; `tests/python/test_mills_cross.py`), so every number below stands as measured; the
  tables still name the receive line's sonar. Narrow mode (opt-in, the transmit beam steered across pings) and the
  line-array twins are the six scenes added at the end of the FLS list (`docs/FLS_3D_DESIGN.md` Sec. 7.0).
- On a CPU: `tools/gallery.py --backend host` (full size) or `--quick` (thinned: fewer
  scatterers and pings, same geometry and processing). `--only a,b` picks scenarios.
  `tests/python/test_realistic_scenes.py` runs the thinned versions and checks each object
  shows where it should.
- On a GPU: `GPUSONAR_JOB=gallery GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 tools/gpu_job.sh`, or
  `tools/gallery.py --backend cuda`.
- Numbers below are in `docs/figures/gallery.json`, regenerated on CUDA in `D-297` (`a10g-large`, Hugging Face job
  `6b0fcd1c54072e8b7177212e`, `714.4 s` across all 26 scenes; `l4x1` unavailable in `SCHEDULING`), reproducing `D-279`'s
  L4 run (`6b0d19b56c5d61fff190b8fd`, `627.6 s`) to every printed target, track, class and dB figure (`flank_12km`
  `centroid_error_m` `3.482 -> 3.485 m`), with `FLANK_MULTIPATH = True` and
  `RANGE_DOPPLER = "full"` on by default (`sonar-ittr`), `classify.MAX_STEP_FRACTION = 0.65` (`D-292`, `sonar-ya9s`),
  the 2 s hyperbolic long-range baseline (D-262) and D-272's default
  `exp(+i omega t)` sub-critical reflection and Bellhop `.arr` phase (`propagation.reflection_phase: exp_plus_iwt`;
  `--no-flank-multipath --range-doppler off` reproduces D-273's `bd3fa6f0`).
  **Worse against D-273's gallery (`bd3fa6f0`, job `6b0c0bef54072e8b71703d2d`), first:** `flank_12km` the ship's track
  0.3 -> 2.3 m from its hull (centre 2.6 -> 3.5 m, speed 6.30 ± 0.21 m/s, 11 tracks); FLS mooring buoys shift by up to
  +0.2 m (`fls_120k_transit` 0.7 -> 0.8 m, `fls_330k_transit` 0.4 -> 0.6 m). **Better:** `flank_patrol` wreck **14.1 ->
  5.6 m** (`static`, speed **0.19 -> 0.06 m/s**) and submarine **0.9 -> 0.3 m** from outline (**3.11 -> 3.02 m/s**,
  detections 4 to 5 -> 2 to 3, confirmed tracks 5 -> 3: 1 mover, 1 static, 1 multipath, 0 uncertain);
  `flank_env_gravel_30m` ship **15.0 -> 8.4 m** from its hull (centre 15.0 -> 8.5 m, speed 4.71 ± 0.45 m/s);
  `flank_env_winter_sand_200m` ship **4.4 -> 3.6 m** from its hull (centre 7.3 -> 6.8 m, speed 6.03 ± 0.04 m/s, 32-ch peak
  44.6 dB); `flank_far_mover` ship **1.2 -> 0.5 m** from its hull (centre 6.8 -> 6.7 m, speed 5.96 ± 0.02 m/s). Every named
  target is tracked as before with the same class; SAS, pool, harbour, rail and buried-object scenes agree to the digits
  quoted. Earlier: D-273 (`exp_plus_iwt` before `sonar-ittr`) vs D-262 (`4720050`, `legacy_d36`) moved `flank_env_gravel_30m`
  8.4 -> 15.0 m and `flank_patrol` wreck 3.4 -> 14.1 m while improving `flank_env_winter_sand_200m` 9.3 -> 4.4 m (31.2 ->
  44.6 dB); D-262 vs D-253 (`082dd21`, 1 s sweep) moved `flank_env_winter_sand_200m` 2.8 -> 9.3 m and
  `flank_env_deep_silt_1000m` tracks 3 -> 2 (nearest track 301 -> 305 m off, 304.5 m in D-279). The gallery of D-253 (job 6b0947c46c5d61fff188c465, tree
  `81364e0`, committed whole as `082dd21`) is described in the rest of this item and the next. That run has every change to the default chain and simulator up to
  D-253, among them the detector rework (`DECISIONS.md` D-93), source levels as RMS (D-102), the
  four changes of default of D-137 to D-140 (the 12 km and `flank_env_*` scenarios keep arrivals
  by energy; a scenario's sound speed follows its water, 1496.8 m/s where it was 1500, for
  example), the tracker's most-probable-pair association (D-141), detections at their reflection
  time (D-156), the classifier's measured-position fit and outline scoring (D-157), the SAS motion
  fixes and scene draws (D-164, D-171), the Flank echo placement (D-172), the leading-edge range in
  the flank scenes (D-178), the surface reverberation's geometric-mean rule (D-216) and
  the reverberation's Doppler per frequency (D-251).
- **The gallery of D-253, worse against the file before it, first** (D-251): `fls_170k_traffic` gains one mover that is
  not on a moving object (movers 3 -> 4; **explained since by D-259**, issue `sonar-4pon` closed: a
  track on the crossing boat's still wake, a false mover in 5 of 8 full-size seeds under the default
  reverberation law and 3 of 8 under `doppler: centre`, a difference that is not significant; the
  committed 0 before was a favourable draw, so this scene's false movers are a rate, not one number);
  `flank_env_gravel_30m` confirmed tracks 3 -> 2 (one static lost; **D-259: it was on no object**, a
  four-row track of 11 to 15 dB arrivals about 100 m beyond the ship). Also moved:
  `fls_120k_transit` detections a ping 6 to 9 -> 5 to 8; `fls_120k_cluttered_seabed` confirmed
  tracks 65 -> 66; `flank_patrol` 3 to 6 -> 4 to 6 detections a ping (static 2 -> 3, uncertain
  2 -> 1; D-216's, D-259: `bistatic_rule: mean_angle` restores [6,5,5,5,3,4] and its classes exactly); `flank_env_winter_sand_200m` multipath 3 -> 4, uncertain 1 -> 0; the Flank peaks over
  the median by up to 0.4 dB. Every named target is tracked as before with the same class; the
  pool, harbour, seafloor, SAS, rail and buried-object numbers agree to the digits quoted below.
  The file before it (the D-178 gallery, job 6b054768c97b8ed4fcd78015, tree `4a80876`, with
  `buried_objects` from job 6b08c12b54072e8b71683be9, `8391941`) predates other decisions too, so
  not every difference is D-251's. The one-detection differences held back since D-240 (issue
  `sonar-pli3`) are closed: superseded by the new realisation, not explained (D-253; for `flank_patrol`
  corrected by D-259 as above; D-216 not verified on `fls_120k_transit` or `flank_env_winter_sand_200m`).
- Before that, the D-174 gallery (job 6b05051fc97b8ed4fcd725d4, tree `77f5b98`): against it
  the D-178 file changed only `flank_patrol` and the six Flank scenes. Where the text below
  says "before D-178" it means that file. Where a result is worse than an earlier run, or
  different in kind, the text says so (`STATUS.md`, open items 16, 43 to 45 and 87). "The older
  CPU run" is a full-size CPU run from a much older tree.
- Positions of tracked objects: "from its centre" is the track's distance from the
  object's centre at the time the track's state holds (its last detection's reflection
  time, D-156); "from its outline" or "from its hull" is the distance to the nearest
  point of an extended object (D-157); a point object has one number.
- The scenes above are the gallery. Every file in `configs/scenarios`, including the
  trial, fjord and range-dependent scenarios that are not in the gallery, is listed in
  "Every scenario file" near the end.
- **CPU times** are from the older CPU run and were not measured again on this tree;
  `gallery.json` now holds the CUDA run's times instead (0.3 to 100 s a scenario, 625 s
  for all 26 in D-273's gallery; 639 s in D-262's, 498 s in D-253's: the 2 s sampled pulse is slower to simulate). They are wall-clock on a 4-core x86_64 container with nothing else running. The
  host backend uses all four cores (OpenMP). An earlier version of this table was measured
  with several jobs sharing the machine and before the synthesis kernel was reworked
  (`DECISIONS.md` D-51); those times were 4 to 8 times longer and its note that the host
  backend was single-threaded was wrong.
- Tracks are classified from the track alone (`classify.py`): mover, static, line (sliding
  along a row of other tracks), multipath (another arrival of an object: within the range, bearing
  and velocity gates of a group grown from an established track, transitively; the object is the
  group's earliest established arrival, D-155), uncertain.

**Which propagation tier each family uses, and why.**

- **FLS** uses `free_field` or `image_source`. At tens to hundreds of metres straight rays are exact to a fraction
  of a beam. Its 3-D effects are reflections off walls and tilted beds, done by image sources (D-201).
- **SAS** uses `free_field`, with one multipath scene (`sas_auv_multipath`).
- **Long-range flank scenes** use `eigenray` (Bellhop, 2-D). Every shipped one has a level bed or one
  range profile on every bearing, where N × 2-D is exact.
- **`eigenray3d`** (Bellhop3D) is used only by the six illustrative scenes with relief across the bearing. Where it
  matters and where it does not: "Flank array over 3-D relief".

All of it is simulation. The scenes in the table below are clouds of point scatterers on
object surfaces (`DECISIONS.md` D-41): they give highlights, shadows, layover and speckle,
not specular glints, diffraction or resonances. Specular shapes exist now (D-65) and are
used only in the three target scenarios listed under "Scenarios for the SST-equivalence
work".

| Mode | Scenario | Sonar | Scene | Physics in the run | CPU time |
| --- | --- | --- | --- | --- | --- |
| FLS, pool, Phase 1 | `pool_fls_l12_5d` | L12-5, 5 MHz, both mux halves | far wall, side wall, cinder block, pipe, rope, two wires | free field, shadows, 12-bit ADC, noise | 15 s |
| FLS, pool, Phase 2 | `pool_fls_p4_2v` | P4-2v, 2.7 MHz | far wall, three steps, ladder, three lane floats | same | 11 s |
| FLS, sea, Phase 3 | `harbour_fls_750k` | 64 elements, 750 kHz | sandy floor, quay wall, six pilings, mooring block, rocks | free field, shadows, absorption, receiver noise (sonar-lhd7) | 14 s |
| FLS, sea, Phase 4 | `seafloor_objects_fls` | 128 elements, 300 kHz | seafloor, sphere, box, rocks | free field, shadows, receiver noise (sonar-lhd7) | 5 s |
| FLS, owner's design | `fls_120k_transit` | `fls_120k`, 300 m, 20° vertical | boat hull under way, boat at anchor, buoy, seabed pinnacle | AUV at 20 m making 2 m/s; seabed and surface reverberation fixed in the world, ownship Doppler, noise; 10 pings, detection, tracking | 77 s |
| FLS, owner's design | `fls_170k_transit` | `fls_170k`, 450 m, 5° tilted up 2° | same objects | same | 3 min |
| FLS, owner's design | `fls_330k_transit` | `fls_330k`, 300 m, 5° tilted up 3.5° | same objects | same | 3 min |
| FLS, cluttered seabed | `fls_120k_cluttered_seabed` | `fls_120k` | boat with keel, propeller and wake; anchored boat; sand, 22 boulders, 12 pieces of debris, a pipeline | same, 8 pings | 54 s |
| FLS, rough sea | `fls_120k_rough_surface` | `fls_120k` | swell and wind sea on the surface (wave facets), boat with wake, kayak, buoy | same; the surface is the facets, bottom reverberation, noise at 10 m/s wind | 2 min |
| FLS, traffic | `fls_170k_traffic` | `fls_170k` | three boats: closing, crossing, at anchor, two with wakes | as the transits, 8 pings | 2 min |
| SAS, AUV | `wreck_sas` | `sas_minsas120`, 330 kHz, 48 elements (16 elements at 200 kHz before 2026-12-09) | seafloor, 3 m box | free field, shadows, unknown sway and heave, motion estimation | 42 s |
| SAS, AUV | `minefield_sas` | same | rippled sand, two 2 m cylinders, sphere, rocks | same | 56 s |
| SAS, owner's design | `sas_minsas_survey` | `sas_minsas120`, 330 kHz | wreck (hull, deckhouse, mast), cable, rocks, calibration cube | two opposite legs, shadows, exact navigation; 2 cm pixels | 3 min |
| SAS, rocks | `sas_minsas_boulder_field` | same | 45 boulders, 15 to 90 cm radius, on sand | one leg, shadows; 2 cm pixels | 98 s |
| SAS, developed speckle | `sas_minsas_speckle` | same | a seabed of 5000 scatterers per square metre (2.6 per resolution cell), cube, cable, rocks, pipe | one leg, shadows; 390,000 seabed scatterers | 14 min |
| SAS, rocks | `sas_minsas_rocky_ripples` | same | rippled sand, a 12-rock outcrop, 35 stones, a cable | same | 105 s |
| SAS, rail | `rail_objects` | P4-2v on the rail | pool floor, ball, pipe, brick, pebbles | free field, shadows, stop-and-go | 3 min |
| 3D, buried | `buried_objects` | sub-bottom, 20 kHz, raster | buried cylinder and sphere, rough interface, sediment clutter | refraction at the interface | 109 s |
| Flank array | `flank_patrol` | 32 hydrophones, 6–10 kHz | moving 56 m target, small vehicle, wreck | Bellhop multipath, bottom and surface reverberation, ambient noise, six pings, detection and tracking | 11 min |
| Flank array | `flank_trial_1000m` (also 100 m, 2000 m) | 8 hydrophones, 27.5 kHz | one +10 dB target | Bellhop multipath, bottom reverberation, ambient noise | 11 s |
| Flank, owner's design | `flank_far_mover` | 32 hydrophones, 6–10 kHz, 185 dB | ship-sized mover at 6 km | ownship at 1.5 m/s, Bellhop, reverberation with ownship Doppler, noise; six pings, tracking | 4 min |
| Flank, 12 km | `flank_12km` | `flank_long_range`: 32 hydrophones, 4–6 kHz, 197 dB, 2 s hyperbolic sweep (D-262) | ship-sized mover at 12 km | same; 100 m isovelocity over sand | 2 min |
| Flank, other oceans | `flank_env_winter_sand_200m`, `flank_env_summer_mud_60m`, `flank_env_gravel_30m`, `flank_env_deep_silt_1000m` | same | the same ship at 8, 4, 3 and 10 km | same, each with its own profile, bottom and depth | 2 min, 52 s, 2 min, 59 s |

Point-target scenarios for measuring resolution (`point_grid_*`, `stripmap_points`,
`rail_points`, `pool_wires_l12_5d`) and the long-range link-budget cases
(`flank_target_*km`) are separate; see `RESULTS.md`. They have geometry diagrams too.

## Forward-looking sonar

FLS figures use Hann aperture weighting, a 30 log r range gain and the paper's dynamic
range compression for display. "Over median" is the mean image power over an object's
scatterers against the image median, after the range gain.

### Phase 1 pool: `pool_fls_l12_5d`

![pool_fls_l12_5d](figures/pool_fls_l12_5d.png)

| Object | Over median |
| --- | --- |
| Wire at 1 m / 2 m | 77.5 / 66.8 dB |
| Pipe (5 cm, vertical) | 48.0 dB |
| Cinder block | 42.6 dB |
| Far wall at 2.8 m | 31.0 dB |
| Side wall (grazing) | 13.1 dB |
| Rope | 3.8 dB |

- The far wall shows only from about −0.1 to +0.65 m across. Left of that it is in the
  cinder block's shadow (−0.74 to −0.08 m by geometry); towards both edges of the fan its
  return falls away.
- The mottled patch at left between 1.3 and 1.75 m has no object in it: it is the side
  wall seen through a grating lobe (the probe's pitch is one wavelength at 5 MHz).
- Only a 16 cm slab around the probe's depth is modelled (its elevation beam is about 4
  degrees), so there is no floor or surface multipath, which the plan expects to be
  strong in a real pool. Wall speckle is under-developed (150,000 scatterers per square
  metre against about 250,000 for one per resolution cell).

### Phase 2 pool: `pool_fls_p4_2v`

![pool_fls_p4_2v](figures/pool_fls_p4_2v.png)

Steps 34 to 41 dB, ladder 52 to 56 dB, floats 46 to 49 dB, far wall 48 dB over median.
The three floats, 0.6 m apart at 7.5 m, merge into one arc: the 19 mm aperture resolves
about 0.3 m there and the display is saturated by objects 50 dB above the background.
The steps stand against the wall and hide it on the left.

### Phase 3 harbour: `harbour_fls_750k`

![harbour_fls_750k](figures/harbour_fls_750k.png)

Quay wall 55.8 dB, pilings 56 to 59 dB, mooring block 38 dB, seafloor 35.7 dB over
median. The mooring block and the rocks cast long shadows at this 2 m altitude. The floor
is 60 scatterers per square metre, far below one per resolution cell, so it is a field of
separate points. The sonar config itself is a placeholder (`fls_750k`).

### Phase 4 seafloor: `seafloor_objects_fls`

![seafloor_objects_fls](figures/seafloor_objects_fls.png)

Sphere 43.5 dB, box 44.2 dB, rocks 35.4 dB, seafloor 28.2 dB over median; the floor behind
the sphere is more than 10 dB darker than beside it (`test_scene_objects.py`). One ping,
300 kHz, receive chain taken as already at baseband.

### The owner's designs under way: `fls_120k_transit`, `fls_170k_transit`, `fls_330k_transit`

![fls_120k_transit geometry](scenarios/fls_120k_transit.png)

![fls_120k_transit](figures/fls_120k_transit.png)

![fls_120k_transit animation](figures/fls_120k_transit.gif)

![fls_170k_transit](figures/fls_170k_transit.png)

![fls_170k_transit animation](figures/fls_170k_transit.gif)

![fls_330k_transit](figures/fls_330k_transit.png)

![fls_330k_transit animation](figures/fls_330k_transit.gif)

An AUV at 20 m makes 2 m/s. A boat hull crosses at 4 m/s; a second boat lies at anchor;
a buoy is moored near the surface; a pinnacle stands on the seabed. Seabed and surface
reverberation are fixed in the world, so the moving sonar sees them Doppler shifted by
bearing. Ten pings; detections go to a tracker working in world coordinates. In the
animations the picture is fixed to the world: the ownship triangle moves up it and static
objects stay put.

| Target | `fls_120k_transit` (300 m) | `fls_170k_transit` (450 m) | `fls_330k_transit` (300 m) |
| --- | --- | --- | --- |
| Boat under way, 4.0 m/s to port | tracked, 0.6 m, 3.79 m/s | tracked, 1.3 m, 4.20 m/s | tracked, 0.8 m, 4.00 m/s |
| Boat at anchor | tracked, 1.0 m, 0.03 m/s | tracked, 2.6 m, 0.12 m/s | tracked, 1.4 m, 0.20 m/s |
| Mooring buoy | tracked, 0.7 m, 0.12 m/s | tracked, 0.2 m, 0.05 m/s | tracked, 0.4 m, 0.06 m/s |
| Seabed pinnacle | tracked, 6.1 m, 0.04 m/s | not in the beam | not in the beam |
| Detections per ping / confirmed tracks | 5 to 8 / 5 | 3 to 5 / 4 | 3 to 4 / 4 |
| Track classes | 1 mover (the boat under way), 4 static, 0 uncertain | 1 mover, 2 static, 1 uncertain | 1 mover, 2 static, 1 uncertain |
| Tracks called movers that are not on a moving object | 0 | 0 | 0 |

- Position is the track's distance from the object's centre (the boats are 0.0 m from
  their outline; the pinnacle 0.02 m); speed is the track's. Every named object that is tracked is in its true
  class: the boat under way a mover (3.80 ± 0.04, 4.22 ± 0.03 and 4.01 ± 0.05 m/s), the
  anchored boat, the buoy and the pinnacle static. The uncertain track in the 170 and 330 kHz scenes (and the fourth
  static track in 120 kHz) is not on a named object.
- The 5 degree beams of the two higher-frequency sonars are tilted up and never reach the
  seabed, so the pinnacle is absent, as designed.
- The pinnacle (120 kHz) and the anchored boat (170 kHz) were `uncertain` in the gallery
  at `1442de5`; they are static since D-155 scored each object by its established track.
- At 330 kHz the anchored boat was not tracked in the older CPU run: its strongest cell
  reached 11.8 to 12.4 dB over the local background, under the 13 dB a detection must
  have, against 21.5 to 23.7 dB for the boat under way, 39 m closer. Echoes are now 3 dB up
  against the same noise (D-102). Absorption at 330 kHz is about 100 dB/km, so those 39 m
  cost 8 dB both ways, plus spreading. The smaller boat's margin over the 13 dB was not
  measured again.
- The 170 kHz sonar is specified to 450 m (was 600 m): the link budget in `DESIGN.md` gives
  35 dB on a boat hull there.

### A cluttered seabed: `fls_120k_cluttered_seabed`

![fls_120k_cluttered_seabed geometry](scenarios/fls_120k_cluttered_seabed.png)

![fls_120k_cluttered_seabed](figures/fls_120k_cluttered_seabed.png)

![fls_120k_cluttered_seabed animation](figures/fls_120k_cluttered_seabed.gif)

40 m of water, so the seabed lies inside the 20 degree beam from about 115 m. On it: sand
texture, 22 boulders of 0.5 to 1.6 m radius, 12 pieces of debris (boxes of 0.6 to 2 m),
and a 0.3 m pipeline 180 m long. On the surface: an 11 m boat crossing at 5 m/s, built
from a hull, a fin keel, a propeller and rudder cluster and a 70 m bubble wake, and an 8 m
boat at anchor.

| Quantity | Result |
| --- | --- |
| Boat under way (true velocity 1.71, −4.70 m/s) | tracked, 0.9 m from its centre, velocity 1.70, −4.73 m/s; classified mover (5.04 ± 0.09 m/s) |
| Boat at anchor | tracked, 0.8 m, 0.04 m/s; classified static |
| Detections per ping | 54 to 65 |
| Confirmed tracks | 66 |
| Track classes | 1 mover, 53 static, 2 line, 10 uncertain |
| Tracks called movers that are not the boat | 0 |

- Everything on the bed makes tracks. From the tracks alone, 53 are static (boulders,
  debris, the anchored boat), 2 are called line ("line": motion along a linear feature
  such as the pipeline cannot be told from the feature standing still), and 10 jump about
  too much to say (65 tracks, 48 static, 3 line and 13 uncertain in the D-178 gallery). Before the line rule and the requirement that a mover be seen on most
  pings, 24 tracks were called movers.
- The boat under way is the only mover. A track counts in its row only if its SNR is
  within 6 dB of the boat's (D-154); the seabed tracks in its corridor are at most 18.7 dB
  against its 25.4. Between D-141 and D-154 it was classified line, and the gallery at
  `1442de5` had 47 static, 10 line and 8 uncertain tracks; the line tracks fell to 3 in the
  D-174 gallery (D-156, D-157) and to 2 in the gallery of D-253.
- The pipeline shows as a line across the picture, and the wake as a streak astern of the
  moving boat. The wake is a fixed cloud laid down at the start; it does not grow.
- Direct paths only: no surface or bottom bounce to the objects.

### A rough sea: `fls_120k_rough_surface`

![fls_120k_rough_surface geometry](scenarios/fls_120k_rough_surface.png)

![fls_120k_rough_surface](figures/fls_120k_rough_surface.png)

![fls_120k_rough_surface animation](figures/fls_120k_rough_surface.gif)

10 m/s of wind over an irregular wind sea 1.2 m in significant height: a Pierson–Moskowitz
spectrum sampled at 30 wave trains with random phases, spread 25 degrees about the wind.
Each train travels at its own deep-water speed, so crests move through the world (the
longest, 83 m, at 11 m/s) and the pattern changes shape as it goes. The 20 degree beam's
half-power edge meets the underside of the surface at about 115 m; the surface closer in
is seen further down the beam.

| Quantity | Result |
| --- | --- |
| Boat under way with wake | tracked, 1.0 m from its centre, velocity **0.46, 5.55 m/s** (true 0.87, 4.92); classified mover (5.6 ± 0.3 m/s) |
| Kayak (three −22 dB points) | **not tracked** |
| Mooring buoy | **not tracked** |
| Detections per ping / confirmed tracks | 42 to 55 / 56 |
| Track classes | 8 mover, 1 static, 5 line, 42 uncertain |
| Tracks called movers that are not on a moving object | **6** |

- The boat is tracked and called a mover, **but its velocity is off: 0.46, 5.55 m/s against
  a true 0.87, 4.92, and the classifier's speed is 5.6 ± 0.3 m/s against a true 5.0.** Of the
  other 55 tracks, 42 are uncertain (seen on too few pings, or jumping), which is what wave
  glints should be; **7 are called movers, 6 of them not on a moving object** (13 in the
  gallery at `1442de5`, before D-157): specular points sliding on moving wave faces 52 to
  118 m ahead, where the beam meets the surface (`STATUS.md`, item 45). Bright wave faces do
  move, at metres per second, so speed alone does not reject them. A kayak-sized target is
  lost.

**What the bands are, and which frame they are in** (`tools/rough_surface_bands.py`):

![rough_surface_bands](figures/rough_surface_bands.png)

- Top row, the surface alone on a world-fixed grid. Flat water has no bands. Two regular
  wave trains, the first version of this scene, give evenly spaced slanted stripes that go
  black: with only tilted Lambert facets, a wave's back face returns nothing once its slope
  exceeds the grazing angle (5.4 degrees for that swell, reached beyond 215 m). The
  irregular sea gives patches instead of stripes, and tilt-independent small-scale
  roughness (−30 dB per square metre, a placeholder) makes the dark parts darker instead
  of black. Depth of the banding against flat water, 90th minus 10th percentile of 4 m
  averages: 12.1 dB for the regular trains, 10.7 dB for the irregular sea, 8.6 dB as shipped.
- Bottom row, two pings a second apart, the sonar having advanced 2 m. **With the waves
  frozen, the pattern does not move in the world frame (0 m) and so moves back 2 m in the
  sonar's frame: it is fixed to the world, not to the view.** With the waves travelling,
  it moves 10 m ahead and 2 m to port in that second, the speed of the long waves.
  (Measured by cross-correlation after dividing out the fall-off with range, which is
  fixed to the sonar and otherwise dominates the measurement.)
- In the earlier version the crests only drifted at 0.36 m/s and the speckle was the same
  on every ping, so over the 3.5 s of the animation nothing visibly moved in either frame.
  The speckle is now drawn afresh each ping, as the small scatterers on a real surface
  lose their phase in milliseconds.
- Still not there: breaking, bubble plumes, one crest shadowing another, Doppler from the
  water's orbital motion. The patch of facets is finite (45 to 297 m ahead, 150 m either
  side) and its edges show. Strengths are placeholders (see the scenario file).
- **The same scene at 330 kHz showed no surface at all.** One resolution cell of surface is
  about −31 dB there, below that sonar's noise floor at 250 m. A 330 kHz sonar would need a
  shorter range or more source level to work under a rough surface.

### Traffic: `fls_170k_traffic`

![fls_170k_traffic geometry](scenarios/fls_170k_traffic.png)

![fls_170k_traffic](figures/fls_170k_traffic.png)

![fls_170k_traffic animation](figures/fls_170k_traffic.gif)

| Boat | True velocity (m/s) | Track velocity (m/s) | Position (from its centre) | Class |
| --- | --- | --- | --- | --- |
| Closing from 400 m | −5.98, 0.52 | −5.97, 0.48 | 4.5 m | mover, 6.01 ± 0.02 m/s |
| Crossing at 300 m | 0.35, 3.98 | 0.37, 4.24 | 0.2 m | mover, 4.31 ± 0.18 m/s |
| At anchor at 350 m | 0, 0 | −0.10, 0.09 | 1.6 m | static, 0.12 m/s |

6 to 15 detections per ping gave 13 confirmed tracks for three boats. Classes: 4 mover,
5 static, 1 line, 3 uncertain; **one mover is not on a moving object** (none in the D-178
gallery, where the classes were 3 mover and 6 static). **Which track and why (D-259, issue
`sonar-4pon` closed):** a track on the crossing boat's wake, which is fixed bubble points; it hops
between two wake clusters 11 m apart and reads 2.54 ± 0.33 m/s against the 2.31 m/s the mover rule
needs. Over 8 full-size seeds (CPU, reproducing the L4 gallery exactly at its own seed) such a false
mover appears in 5 under the default reverberation law and in 3 under `doppler: centre` (two
discordant seeds, sign test p = 0.5): a rate, not shown to be caused by D-251. The three boats are
classed right on all 16 runs. `D-292` (`sonar-ya9s` closed) enabled `classify.max_step_fraction: 0.65` (`rule: "hop"`)
by default, demoting single-step two-cluster wake hops across both engines, while on this gallery seed (`seed=42`)
the wake track steps across intermediate clusters below `0.65 * net` and remains `1` false mover. `tools/gallery.py --evidence` (opt-in) writes each track's classifier
evidence; a guard test holds the rate on the quick scene over three seeds.

- Each boat is 0.0 m from its outline. The closing boat's detections are on its propeller,
  5.3 m astern of amidships (D-169), hence 4.5 m from its centre (`5.8 m` with `RANGE_DOPPLER = "full"`).
- The crossing boat was classified line at 15.4 m/s in the gallery at `ebdb22a`: the
  tracker joined it to its wake. The most-probable-pair association (D-141) was made for
  this boat (`DECISIONS.md`).

### Multipath off a quay and a cross-slope: `fls_120k_quay_multipath` (`sonar-0nsi`)

Not in the gallery; geometry, 2-D, 3-D and WebGL scene pages in `docs/scenarios/` and `docs/figures/scenes/`. Measured on the CPU (host backend) on 2026-11-26, as below; the chain is the
transit scenes' (`tools/gallery.py` `run_fls_transit`, settings unchanged, window 12 to 78 m), on the scene
with half its densities and 4 pings. **What got worse with multipath under default settings: the chain tracks the ghosts as objects** (opt-in planar-wall and bed ghost classification added in `D-292`, `sonar-izys` closed: see below).

The 120 kHz sonar 3 m deep, tilted 10 degrees down, runs at 1 m/s along a quay wall 20 m to starboard. The bed
is 12 m deep under it and deepens towards the wall at 5 degrees, a slope across the look direction. The tier is
`image_source` with the surface, the tilted bed (`bottom_slope`) and the wall as a `{point, normal}` plane, one
surface or bed bounce and one wall bounce a leg. A moored sphere stands in mid-water 45 m ahead, 8 m to
starboard, 6 m deep; a block sits on the bed. The wall's coefficient (0.7) is a placeholder.

The sphere's echoes against the image geometry (one ping; the sphere alone; peaks of the fan image; levels re the
sphere's direct echo; "mixed" is out one way and back the other; ranges are 0.55 m short of the centre's for
every path, the sphere's radius, so the table gives the offset from the direct echo):

| Path | Geometry: range beyond direct, bearing | Image peak | Level |
| --- | --- | --- | --- |
| direct | 0, 10.06 deg | 0, 10.10 deg | 0 dB |
| bed, mixed (back via the bed) | +1.27 m, 8.13 deg | +1.35 m, 8.10 deg | -3.1 dB |
| bed, mixed (out via the bed) | +1.27 m, 10.06 deg | +1.35 m, 10.20 deg | -4.2 dB |
| bed, both legs | +2.54 m, 8.13 deg | +2.58 m, 8.10 deg | -6.6 dB |
| the same over a level bed | +2.30 m, 9.57 deg | +2.31 m, 9.60 deg | -4.6 dB |
| wall, mixed (back via the wall) | +4.75 m, 35.36 deg | +4.80 m, 35.50 deg | -7.1 dB |
| wall, mixed (out via the wall) | +4.75 m, 10.06 deg | +4.80 m, 10.30 deg | -7.7 dB |
| wall, both legs | +9.50 m, 35.36 deg | +9.66 m, 35.60 deg | -11.4 dB |

- The cross-slope moves the bed ghost 1.44 degrees (1.5 beams of 0.93 degrees) off where a level bed puts it:
  the image of a point h above a bed tilted by alpha lies 2 h sin(alpha) across the bearing (`PHYSICS_NOTES.md`
  section 30). The bearing is the cone angle the line array measures, asin of the direction's component along
  the array, which differs from the azimuth for paths that arrive from below (9.57 against 10.06 degrees over the
  level bed is that alone). In free field none of these peaks is there (below -55 dB).
- The bed ghosts are strong: the sand reflects at nearly 1 below its critical angle (about 25 degrees; the path
  meets the bed at about 20 degrees).
- The wall ghost lies behind the quay wall, 24 m across from the sphere.
- The chain (CFAR, clusters, world tracker, classifier) on the full scene: 83 to 103 detections a ping and 86
  confirmed tracks as shipped, 92 to 109 and 94 in free field; the seabed's scatterers make most of both. Tracks
  within 3 m of a ghost: as shipped, one on the wall ghost behind the wall (41.6, 29.3), one on the
  out-via-the-wall copy on the sphere's bearing (52.5, 7.6), and three on the bed ghosts 1 to 3 m beyond the
  sphere; in free field only the sphere's own two tracks. Under default classifier settings (no wall geometry
  supplied) `multipath` is 0; with `D-292`'s opt-in `classify.multipath.walls` and `bed_static` (`sonar-izys`
  closed, `tests/python/test_image_planes.py`), wall and bed ghosts reclassify as `multipath` (`{static: 15,
  multipath: 0} -> {static: 8, multipath: 8}` across both Python and C++ engines). Movers not on a moving object: 2 as
  shipped, 0 with a level bed, 0 without the wall, 1 in free field (four pings; not attributed to multipath).

### Ghosts in a pool lane: `pool_fls_p4_2v_walls` (`sonar-0nsi`)

Not in the gallery; no figure. CPU, host backend, one ping, 2026-11-26. The P4-2v probe of `pool_fls_p4_2v`
in a 4 m lane: side walls at y = -2 and +2 and the far wall at 9.5 m are scatterers and mirrors (coefficient 0.8, a
placeholder; one wall bounce a leg; floor and surface left out as in the gallery pool scenes). The floats' ghosts
against the image geometry (floats alone; levels re the float at y = +0.6 m):

| Ghost | Geometry: range, bearing | Image peak | Level |
| --- | --- | --- | --- |
| float_3 via the starboard wall, mixed | 7.88 m, 24.39 deg | 7.83 m, 24.6 deg | -5.1 dB |
| float_3, both legs | 8.23 m, 24.39 deg | 8.19 m, 24.4 deg | -10.3 dB |
| float_2, both legs | 8.50 m, 28.07 deg | 8.46 m, 28.2 deg | -10.6 dB |
| float_1 via the port wall, mixed | 7.88 m, -24.39 deg | 7.83 m, -24.6 deg | -2.3 dB |
| float_1, both legs | 8.23 m, -24.39 deg | 8.18 m, -24.4 deg | -7.8 dB |

The peaks are 0.05 m short of the centres, the floats' radius. In the full scene at a tenth of its densities the
ghosts stand 58 to 64 dB over the image median and the median itself rises: the floats stand 67.4 dB over it
with walls and 83.2 dB in free field (the walls' own echoes come back through the other walls).

### Multi-band Kirchhoff/SBR triangle-mesh shipwrecks: `fls_120k`, `fls_330k`, `fls_400k` and `fls_750k` (D-303)

![fls_multiband_mesh_comparison](figures/mesh_showcase/fls_multiband_mesh_comparison.png)

Rendered via `tools/mesh_scenarios_showcase.py --backend cuda` on NVIDIA A10G (`a10g-large`, Hugging Face job `6b10aaf52568543f63de1ad7`; individual mid-approach + close-in frames: [`fls_120k_mesh_shipwreck.png`](figures/mesh_showcase/fls_120k_mesh_shipwreck.png), [`fls_330k_mesh_shipwreck.png`](figures/mesh_showcase/fls_330k_mesh_shipwreck.png), [`fls_400k_mesh_shipwreck.png`](figures/mesh_showcase/fls_400k_mesh_shipwreck.png), [`fls_750k_mesh_harbour_hull.png`](figures/mesh_showcase/fls_750k_mesh_harbour_hull.png)). Each 12-ping approach runs both Hann-tapered sinc polar fan backprojection (`recon.fan_image`) and its sonar's tuned `configs/deploy/<sonar>.yaml` `LiveChain` (`look: boresight`, `0` derivation warnings across all four; `ours`):

| Scenario | Sonar & Band | Range × Azimuth Res | Approach Range | Scatterers | Close-In Peak | Confirmed Tracks | Warnings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fls_120k_mesh_shipwreck` | `fls_120k` (128 ch, 110–130 kHz) | 3.75 cm × 0.83° | 95 → 56 m | 240,558 | +71.2 dB | 13 | 0 |
| `fls_330k_mesh_shipwreck` | `fls_330k` (128 ch, 315–345 kHz) | 2.50 cm × 0.92° | 65 → 38 m | 250,006 | +76.8 dB | 10 | 0 |
| `fls_400k_mesh_shipwreck` | `fls_400k` (256 ch, 370–430 kHz) | 1.25 cm × 0.43° | 50 → 28 m | 294,078 | +83.3 dB | 92 | 0 |
| `fls_750k_mesh_harbour_hull` | `fls_750k` (64 ch, 650–850 kHz) | 0.38 cm × 1.60° | 28 → 16 m | 288,070 | +57.4 dB (+74.8 mid) | 39 | 0 |

## Synthetic aperture sonar

**Every SAS scene in this section except `sas_auv_multipath` is free field: no surface or bed
multipath** (D-201). With bed multipath on `sas_minsas120` (`53` pings, `D-411`), the `bed, mixed` copy of a target `1–3 m` above the bed is `+3.2 to +4.4 dB` brighter than the direct echo and the sharpness measure falls from `83,564` to `45,994` at `1.0 cm` (`90,922` to `39,274` at `2.5 cm`; before `D-411` on `sas_auv`: `178,767 -> 63,747`, its section below; issue `sonar-ya2c`), so the SAS images and numbers here are the easy case.

### `wreck_sas` and `minefield_sas`

![wreck_sas](figures/wreck_sas.png)

![minefield_sas](figures/minefield_sas.png)

| Quantity | `wreck_sas` | `minefield_sas` |
| --- | --- | --- |
| Sway error after motion estimation, RMS | 0.053 λ | 0.022 λ |
| Heave error, RMS | 0.044 λ | 0.044 λ |
| Sharpness: navigation only / estimated / true motion | 60 / 220 / 225 | 140 / 275 / 278 |
| Scatterers (scene draw of D-171) | 13,555 | 20,558 |

- Navigation is not told about 10 mm RMS of sway (more than a wavelength) and 4 mm of
  heave; displaced-phase-centre estimation recovers both and the image matches the
  true-motion one.
- In `minefield_sas` the cylinder lying across track, the one along track, the sphere and
  the rocks each show a highlight towards the sonar and a shadow away from it; the sand
  ripples show as stripes because their slopes change the Lambert return.
- Tall objects are laid over towards the sonar and smeared along track (they are above
  the image plane). The seafloor is 25 to 30 scatterers per square metre: separate points,
  not developed speckle.

### The owner's design: `sas_minsas_survey`

![sas_minsas_survey geometry](scenarios/sas_minsas_survey.png)

![sas_minsas_survey](figures/sas_minsas_survey.png)

![sas_minsas_survey animation](figures/sas_minsas_survey.gif)

Two parallel legs in opposite directions, 100 m apart, each looking to starboard at the
same seabed from 50 m at 12 m altitude. The animation shows leg 1's image building up as
pings are added. The whole of leg 1 at one image pixel per file pixel is
`figures/sas_minsas_survey_leg1_full.png`.

| Object, dB over the image median | Leg 1 (sonar at y = 0) | Leg 2 (sonar at y = 100 m) |
| --- | --- | --- |
| `seabed` | 46.6 | 46.6 |
| `wreck_hull` | 39.5 | 37.9 |
| `wreck_deckhouse` | 30.5 | 28.6 |
| `wreck_mast` | 1.2 | 4.0 |
| `cable` | 54.2 | 48.2 |
| `rocks` | 44.7 | 49.4 |
| `calibration_cube` | 52.0 | 49.7 |

- The wreck's shadow falls away from the sonar on each leg: the strip of seabed beyond the
  wreck is 38 dB (leg 1) and 41 dB (leg 2) below the strip in front of it.
- The 0.5 m calibration cube images as a square of the right size (first crop).
- The seabed's number is high because it is measured at its scatterers, which are isolated
  bright points on an otherwise empty floor; the median is the empty floor. The mast, 4 to
  7 m above the seabed, is laid over and smeared and barely shows.
- **Ghosts.** Fainter copies of the hull and the cable appear about 10 m up and down the
  track. See "Ghosts, and the element count" below.
- Navigation is exact here; `wreck_sas` and `minefield_sas` show unknown motion.

### Resolution of the MINSAS-class sonar

The first survey images were made at 5 cm pixels with the sonar set to 3.3 cm along track
and advancing 0.4 m per ping. These things changed:

| Change | Why | Measured on a point target at 45 to 50 m (`test_minsas_resolution.py`) |
| --- | --- | --- |
| Projector 4.2 cm long (was 6.6 cm) | along-track resolution is half the projector length | 2.0 cm along track |
| 0.544 m per ping at 2.18 m/s (was 0.4 m at 1.6 m/s) | exactly half the 1.088 m array: phase centres of successive pings are evenly spaced | along-track ambiguities −36 dB (were −15 dB at 0.27 m) |
| Image pixel 2 cm (was 5 cm) | one pixel per resolution cell | — |
| 48 receive elements at 2.27 cm (were 32 at 3.4 cm) | moves the along-track grating lobe from 7.6 to 11 degrees | ghost of a point: −47 to −54 dB at 10.3 m (was −42 dB at 6.9 m) |
| Aperture 1.6 beamwidths, weighted by the beam patterns | lower sidelobes at the same width | nearest along-track sidelobes −36 dB (were −23 dB) |
| Hamming-weighted pulse compression, for the figures | bright points stop smearing in range | range sidelobes beyond 10 cm −41 dB (were −26 dB); ground-range width 2.6 cm (1.8 cm unweighted) |

So the figures resolve 2.0 cm × 2.6 cm; without the range weighting the same data gives
2.0 cm × 1.9 cm, Kraken's published post-processed figure for the MINSAS 120, with −15 dB
range sidelobes. The seabed in these scenes has far fewer scatterers than resolution
cells (8 to 18 per square metre against 2,000 cells), so it images as separate points, not
as developed speckle.

### A seabed with developed speckle: `sas_minsas_speckle`

![sas_minsas_speckle geometry](scenarios/sas_minsas_speckle.png)

![sas_minsas_speckle](figures/sas_minsas_speckle.png)

![sas_minsas_speckle animation](figures/sas_minsas_speckle.gif)

The other survey scenes have 8 to 18 seabed scatterers per square metre against about
2000 resolution cells: separate points on black. Here a 13 m × 6 m strip has 5000 per
square metre, 2.6 in every cell, and every one of the 390,000 is synthesised. Objects have
the same density on their surfaces.

| Quantity | Result |
| --- | --- |
| Speckle contrast of bare seabed (standard deviation of intensity over its mean; 1.0 is fully developed) | 1.21 |
| Calibration cube / cable over bare seabed | 26.9 dB / 18.7 dB |
| Level where the cube's along-track copy falls (10.3 m along), over bare seabed | +2.1 dB |
| Level where the cable's copy falls, over bare seabed | +0.3 dB |
| CPU time (four cores) | 14 min |

- This is what the sonar's picture should look like: continuous texture, objects with a
  bright face and a clean shadow.
- **The ambiguity copies are covered.** The question left open by the sparse scenes was
  whether the −47 dB along-track copy of each object would show on a real seabed. Where
  the cube's copy falls, the image is 2 dB above the surrounding seabed on average (the
  copy is about as strong as the seabed itself, 29 dB below the cube); the cable's is
  lost. Neither is visible in the picture. A much brighter object than these would still
  show.
- `tools/calibrate_sim.py sas` run on this figure's full-resolution picture reads back
  6100 scatterers per square metre (5000 were put in) and a 9 cm² speckle cell.
- The strip is small because of the cost. The same density over the 40 m × 28 m survey
  scene is 5.6 million scatterers: a GPU job.

### Rocks: `sas_minsas_boulder_field` and `sas_minsas_rocky_ripples`

![sas_minsas_boulder_field geometry](scenarios/sas_minsas_boulder_field.png)

![sas_minsas_boulder_field](figures/sas_minsas_boulder_field.png)

![sas_minsas_boulder_field animation](figures/sas_minsas_boulder_field.gif)

![sas_minsas_rocky_ripples geometry](scenarios/sas_minsas_rocky_ripples.png)

![sas_minsas_rocky_ripples](figures/sas_minsas_rocky_ripples.png)

![sas_minsas_rocky_ripples animation](figures/sas_minsas_rocky_ripples.gif)

| Scenario | Object, dB over the image median |
| --- | --- |
| `sas_minsas_boulder_field` | sand 42.0, boulders 46.0 |
| `sas_minsas_rocky_ripples` | rippled sand 42.7, outcrop 42.8, stones 44.3, cable 47.2 |

- Each rock shows a bright face towards the sonar (at low y) and a shadow behind it whose
  length grows with the rock's height and its range. The three crops under each image are
  at the image's own 2 cm pixels.
- The ripples show as stripes because their slopes change the Lambert return; the cable is
  a thin bright line.
- Rocks are rough spheres half sunk in the sand. Real rocks have facets and glints these do
  not.
- **Ghosts, and the element count.** Receive phase centres half a pitch apart put a grating
  lobe at asin(λ / pitch) off broadside, so every scatterer has a defocused copy up and
  down the track. With the first array (32 elements at 3.4 cm) the copy was 6.9 m away and
  −42 dB on a point target; the cable and the wreck's outline showed twice. The sonar now
  has 48 elements at 2.27 cm over the same 1.09 m: the copy is 10.3 m away and −47 to
  −54 dB, depending on the geometry (`test_minsas_resolution.py`), for half as many
  channels again. It still shows beside the brightest objects in these figures, because
  they are 50 dB and more above the floor: the simulated seabed is empty between its
  scatterers, and the figures show 42 dB of range anchored on that empty floor. On a
  seabed with developed speckle the copies are covered (`sas_minsas_speckle`, above). More elements do not
  help much further: the receive element narrows with the pitch, and the projector's
  sidelobes fall slowly.

### Surface and bottom multipath: `sas_auv_multipath` and `sas_auv_multipath_free` (`sonar-0nsi`)

Not in the gallery; no figure (2-D/3-D scene pages in [`figures/scenes/sas_auv_multipath.png`](figures/scenes/sas_auv_multipath.png)). Measured on NVIDIA L4 (`cuda` backend, HF job `6b1b3ef01d2c2e31c0b35f00`), full scene, 53 pings (`0.544 m/ping`, `sas_minsas120` since D-411), known navigation, image on the bed plane (`x in [5, 25] m`, `y in [36, 50] m`) at `1.0 cm` (simulation `9.68 s` with multipath, `5.85 s` without; `sas_image` `0.30 s`). The `sas_minsas120` sonar (`330 kHz`, `48` channels, `40 kHz` LFM, `2.5 ms` pulse, Wenz + `36 dB` self-noise) sits 10 m deep and 15 m above a flat bed of medium sand in 25 m of water, under a flat surface; `image_source` with the energy rule (3 bounces). **What got worse with multipath: the image's contrast.** The seabed median rises `4.87 dB` (its scatterers' surface-reflected paths), and the gallery's sharpness measure falls from `83,564` to `45,994` at `1.0 cm` (`90,922` to `39,274` at `2.5 cm`; before D-411 on 90-ping `sas_auv` at `2.5 cm`: `+2.9 dB` median rise, `178,767 -> 63,747`).

| Point target | Copy | Ground range: geometry, image (`1.0 cm`) | dB over the median: multipath (free field) |
| --- | --- | --- | --- |
| 1 m above the bed | direct (laid over) | 37.62, 37.620 m | 88.7 (93.6) |
| | via the bed, mixed | 38.01, 38.010 m | 93.1 (none: 56.3) |
| | via the bed, both legs | 38.41, 38.410 m | 84.8 (none: 28.2) |
| | via the surface, mixed | 43.21, 43.210 m | 67.1 (none: 22.0) |
| 3 m above | direct | 43.07, 43.070 m | 89.7 (94.5) |
| | bed, mixed | 44.09, 44.090 m | 92.8 (none: 42.7) |
| | bed, both | 45.11, 45.110 m | 84.7 (none: 19.5) |
| | surface, mixed | 47.70, 47.710 m | 58.9 (none: 4.3) |
| 8 m above (moored) | direct | 37.74, 37.740 m | 88.7 (93.6) |
| | bed, mixed | 40.70, 40.700 m | 83.7 (none: 15.2) |
| | bed, both | 43.63, 43.630 m | 70.8 (none: 40.6, the direct echo's defocused smear) |
| | surface, mixed | 41.83, 41.810 m | 58.9 (none: 23.8) |

All at the target's own along-track position. "None": the free-field value is the background or a sidelobe there.

- The bed's copies land further out in ground range, one at half and one at the whole of the extra bed path.
  For the `1 m` and `3 m` targets above the bed, the mixed copy (two pairs, out and back exchanged, adding in phase) is the BRIGHTEST echo: `+4.4` and `+3.2 dB` over the direct echo (`+2.7 to +6.6 dB` before D-411 on `sas_auv`). For the `8 m` moored target, `sas_minsas120`'s narrower `19 deg` elevation beam centred at `15 deg` attenuates the steeper `bed, mixed` path (`-5.0 dB` below direct at `1.0 cm`, `-1.5 dB` at `2.5 cm`; before D-411 it was `+6.6 dB` above direct). Its range history is the mean of the target's and its image's, about that of the target's foot on the bed, so it focuses on the bed plane, where the direct echo of a target above the bed is laid over towards the sonar and defocused.
- The surface copies are `21.6 to 30.8 dB` below the direct echo (`12 to 24 dB` before D-411): the path arrives far above the elevation beam.
- Seabed scatterers carry the bed's normal (`slope: [0, 0]`), so their coincident bed image adds nothing; the
  sphere on the bed is a Lambert surface for the same reason.

### Kirchhoff/SBR triangle-mesh shipwrecks: `sas_minsas_mesh_shipwreck` and `sas_uhf_mesh_shipwreck` (D-303)

![sas_shipwreck_comparison](figures/mesh_showcase/sas_shipwreck_comparison.png)

Rendered via `tools/mesh_scenarios_showcase.py --backend cuda` on NVIDIA A10G (`a10g-large`, Hugging Face job `6b10aaf52568543f63de1ad7`; individual full-swath + 3-ROI frames: [`sas_minsas_mesh_shipwreck.png`](figures/mesh_showcase/sas_minsas_mesh_shipwreck.png), [`sas_uhf_mesh_shipwreck.png`](figures/mesh_showcase/sas_uhf_mesh_shipwreck.png)). Both 64-ping stripmap passes fly at 16 m altitude (`0.544 m` per ping, half the 1.088 m array) past the identical 18 m × 4.5 m × 3.0 m faceted `ship_hull` (`sbr_bounces: 2`, `cast_shadow: true`), two proud truncated-cone `manta_mine`s (`sbr_bounces: 2`), and a 16 cm 3-bounce `trihedral` calibration corner (`sbr_bounces: 3`; `ours`):

| Scenario | Sonar & Band | Theoretical Res | Image Pixel | Scatterers | Wreck Peak (re sunlit bed) | Shadow Median | CUDA Backprojection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sas_minsas_survey` (leg 0 reference) | `sas_minsas120` (310–350 kHz) | 2.1 × 1.9 cm | 2.00 cm | 21,367 | +66.3 dB | −14.4 dB | 1.22 s |
| `sas_minsas_mesh_shipwreck` | `sas_minsas120` (310–350 kHz, 48 ch) | 2.1 × 1.9 cm | 1.50 cm | 390,149 | +83.7 dB | −17.2 dB | 0.66 s |
| `sas_uhf_mesh_shipwreck` | `sas_uhf_600k` (550–650 kHz, 96 ch) | 1.0 × 0.75 cm | 0.75 cm | 527,591 | +100.9 dB | −5.8 dB | 3.91 s (14.8M px) |

### Rail SAS: `rail_objects`

![rail_objects](figures/rail_objects.png)

Ball 29.7 dB, pipe 31.7 dB, brick 30.1 dB, pebbles 27.7 dB over median, each with a shadow
on the floor behind it. Rail positions are exact here (`rail_position_errors` has the
perturbed case, not yet imaged with correction).

## 3D imaging of buried objects: `buried_objects`

![buried_objects](figures/buried_objects.png)

| Quantity | True | Refraction on | Refraction off |
| --- | --- | --- | --- |
| Depth of the cylinder's brightest return | top at 0.25 m, axis at 0.30 m | 0.26 m | 0.23 m |
| Depth of the sphere's brightest return | top at 0.14 m | 0.14 m | 0.13 m |
| Cylinder over sediment clutter | — | 20.3 dB | — |

**Regenerated on 2026-11-27, after D-240** (L4, job 6b08c12b54072e8b71683be9, commit `8391941`; until then
the figure and table were from the gallery of D-179, when the sediment model was one refracted path with unit
transmission). Since D-212 the scene uses `penetration: fluid` with medium sand's density ratio and loss at its
own 1700 m/s (class values, not a survey): the cylinder falls 5.2 dB and the sphere 3.6 dB in the full raster
(D-212's CPU run), cylinder over clutter 21.12 -> 20.32 dB on the L4, as D-212's CPU run gave, depths unchanged
(`gallery.json`). Regenerated in D-253 (20.32 dB) and under D-272 `exp_plus_iwt` in D-273 (20.35 dB, `20.3 dB`
above). The clutter level relative to the objects is still an
assumption (the scenario's `rms_amplitude`), not a prediction.

## Flank array: `flank_patrol`

![flank_patrol](figures/flank_patrol.png)

| Target | Result over six pings |
| --- | --- |
| Submarine-like target, 56 m, +16 dB in all, 3.0 m/s along x | tracked; velocity 2.98, 0.01 m/s; 0.3 m from its outline (5.3 m from its centre); classified mover (3.02 ± 0.03 m/s) |
| Wreck on the seabed, +12 dB, not moving | tracked; speed 0.06 m/s; 5.6 m from truth (`14.1 m` in D-273 without `FLANK_MULTIPATH`, `3.4 m` under `legacy_d36`); classified static |
| Small vehicle, −3 dB, 2 m/s | **not detected**: a hard target left so on purpose (below) |

- **The small vehicle is a hard target on purpose (D-198; the owner, 2026-11-26: "I'd leave it
  and say so in the scenario's description; a -3 dB target at 2.2 km over that seabed should be
  hard").** It is below the scene's reverberation, not lost to a defect: bottom reverberation
  (Lambert −27 dB) is 21.9 dB above the noise at 2.2 km, and the vehicle's 4 m cell stands 3.8 to
  5.1 dB above its local background (median 4.4 dB; 28 full-size pings, seeds 17 to 26) against the
  gallery detector's 12 dB cut. Against noise alone it would be 23.8 dB up and detected. The live
  chain's defaults miss it by 0.8 dB (cell mean 5.0 dB against its 5.8 dB threshold); its opt-in
  range integration `cfar.integrate_cells: [1, 4, 16]` (D-97) detects it on both pings tried (10.6
  and 10.3 dB) at the cost of one extra detection a ping near 4150 m. **The noise-only link budget
  (`SonarEquation` without `reverberation_db`) predicts about 30 dB for it; with the reverberation term added in
  D-221/D-227 (`sonar-w2w3` closed), the 4-image budget predicts 10.25 dB against 12.06 dB stationary (`8.6 dB`
  moving) under D-272** (`docs/PHYSICS_NOTES.md` Sec. 32). `test_realistic_scenes.py::test_flank_patrol_detects_and_tracks`
  asserts that it is not tracked, so a change that starts detecting it is noticed. The other
  options D-198 measured (a stronger vehicle, a lower gallery cut) were not applied.
- Range is the leading edge of each detection (D-178). Before D-178 it was the
  power-weighted centroid of a detection made of several surface and bottom arrivals, the
  later ones stronger: the submarine read 25.8 m from its outline (26.1 m from its
  centre), velocity 2.94, −0.23 m/s, and the wreck 5.8 m.
- 4 to 5 detections per ping gave 5 confirmed tracks for two objects: 1 mover (the
  submarine), 3 static (one the wreck), 1 uncertain; no mover is off a moving object (4 to 6
  detections in D-253/D-262, 3 to 6 with 2 static and 2 uncertain in the D-178 gallery).
  The scene is classified since D-178. Multipath splits the wreck's echo into several
  clusters, each of which starts a track; clustering that merges them is not written
  (`STATUS.md`).
- Detection runs on power summed into 4 m range cells, with CFAR windows sized in metres,
  because multipath spreads each echo over tens of metres.
- The outcome depends on the assumed seabed (−27 dB Lambert), wind (5 m/s) and noise
  (45 dB); none is measured. Highlights have no aspect dependence, reverberation has no
  Doppler spread, and the platform stands still.

## Flank array over 3-D relief (`sonar-d7sw`)

**Where 3-D matters and where it does not.** The `eigenray3d` tier is kept, opt-in, and used by these five scenes
and `flank_seamount_3d` only. One-way level at the target, 3-D minus Bellhop3D's own N × 2-D mode (the bed's
horizontal refraction alone; negative means quieter in 3-D):

| Case | 3-D minus N × 2-D | Matters? |
| --- | --- | --- |
| Level bed (`flank_level_3d`) | +0.002 dB (the programs agree to 0.001 to 0.003 dB, D-197) | no |
| 1° across the look (`flank_bank_3d`) | within 0.02 dB; arrivals 0.4 to 0.5° up-slope; peak moves 0.015° of a 3.6° beam | no |
| Sill crossing at 45° (`flank_ridge_3d`) | −0.20 dB | no |
| Within a few water depths, even over a seamount | within 0.07 dB to 1.8 km (D-149) | no |
| Behind a seamount's flank (`flank_seamount_3d_opening`) | −3.98, −2.33 dB at 4.5, 6 km | **yes** |
| Down a canyon along the look (`flank_canyon_3d`) | +6.16 dB; arrivals to 13.9° off; peak 2.8 dB lower, the detector misses it | **yes** |

It is the default nowhere. A 3-D scenario takes 3 to 7 minutes on the CPU, against seconds for the 2-D tier's
eigenrays. It has no reverberation over relief. Its levels rest on a per-receiver scaling to Bellhop3D's loss run
(up to 10.4 dB, in the canyon). It runs an external GPL-3 program. Every other long-range scenario has a level bed
or one profile on every bearing, where N × 2-D is exact.

Rule of thumb (ours, from these six scenes): use `eigenray3d` when the target is beyond a few water depths AND the
bed beside or under the path slopes by several degrees across the bearing (a seamount flank, a canyon or fjord
wall, a steep bank); otherwise `eigenray`. The cross-slope warning does not yet tell these apart: it flags the
sill and misses the canyon (an issue is filed). All of this relief is illustrative. More in
`docs/tasks/PROPAGATION_3D.md` section 0.

Five scenarios at the opt-in `eigenray3d` tier (Bellhop3D, `GPUSONAR_BELLHOP3D`), each paired with an `eigenray`
twin (Bellhop 2-D, `GPUSONAR_BELLHOP`) that differs only in the tier and in how the bed is spelt: the twin's bed is
the 3-D bed's profile along the target's bearing (`bathymetry.profile_along`), i.e. what an N × 2-D run sees there.
All are ILLUSTRATIVE: no relief was measured, the sonar is `flank_32` (itself unconfirmed), every target is +10 dB
in 45 dB of noise, and **none has reverberation**: over relief the 3-D tier would need a receiver per scattering
cell, which its disk cap refuses (as `flank_seamount_3d`). No diagram: `tools/scenario_diagrams.py` draws neither a
3-D bed nor this tier.

**What limits the numbers.** Three references are measured at each target (one-way, the array's leg; tests in
`tests/python/test_3d_scenarios.py`):

- **3-D**: the `eigenray3d` provider, whose eigenrays are scaled per receiver to Bellhop3D's own incoherent TL.
- **N × 2-D**: Bellhop3D's N × 2-D mode, same program, same hat-beam fan and bed grid. "3-D minus N × 2-D" is the
  bed's horizontal refraction alone.
- **Twin**: our 2-D tier on the twin's profile. It also carries the 2-D tier's own excess over relief (Bellhop's
  arrivals over a piecewise-linear bed are louder than its TL run, `docs/tasks/PROPAGATION_3D.md` section 2), so
  "3-D minus twin" is not all 3-D.

Levels read from the simulated records (the beamformed echo peak) differ between the tiers by up to
0.6 dB over a LEVEL bed, where the eigenray energies agree to 0.003 dB. That is coherent interference between
arrivals 0.4 ms apart, whose delays differ by up to 8 µs between the programs. Record peaks are therefore quoted,
not tested. Run times are on the shared 4-core CPU, 2026-11-26. The scenario time is the provider's (its
Bellhop3D runs, two a source position: arrivals and TL) plus the synthesis.

| Scenario (twin) | Shows | 3-D minus N × 2-D, one-way | 3-D minus twin, one-way / two-way | Arrivals off the bearing, mean / largest strong | Beamformed peak, 3-D and twin, against truth | Above the sonar's resolution? |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_level_3d` (`flank_level_nx2d`) | control: a level 100 m bed | +0.002 dB (three targets) | +0.002 / +0.01 dB | 0.0006° | within 0.03°; peaks +0.6 dB (interference, above) | no effect, as it must be |
| `flank_bank_3d` (`flank_level_nx2d`) | a bed sloping 1° across the look | +0.02, +0.01, −0.00 dB (north, broadside, south) | broadside +0.01 / +0.03 dB; north −0.20, south +0.21 dB (the slope along those bearings, not in the level twin) | 0.41 to 0.48° up-slope / 3.0 to 3.3° | broadside −0.018° and −0.003°; the 3-D shift 0.015° | no: 0.015° against a 3.6° beam, no level change |
| `flank_seamount_3d_opening` (`_nx2d`) | target opening 1.5 → 6 km behind a seamount's flank | −0.00, −0.18, −3.98, −2.33 dB at 1.5, 3, 4.5, 6 km | +0.07, +0.71, −2.65, −2.06 / +0.18, +1.13, −6.21, −6.75 dB | 0.00, −0.45, −0.36, −1.21° / 0.03, 2.0, 7.3, 7.3° | 3 km: 3-D −3.33°, twin −3.98° (truth −4.00); others within 0.2° | level: yes (4 dB one-way, 6 dB two-way behind the flank); bearing: 0.67° at 3 km, a fifth of the beam |
| `flank_ridge_3d` (`flank_ridge_nx2d`) | a sill crossing the bearing at 45° | −0.20 dB | −1.86 / −3.36 dB (mostly the twin's own excess) | 0.20° / 0.65° | +0.03° and +0.02° | no: 3-D adds 0.2 dB although the cross-slope warning flags the bearing |
| `flank_canyon_3d` (`flank_canyon_nx2d`) | a canyon along the look direction | **+6.16 dB** | +6.17 / +12.33 dB | −0.10° / 13.9° | +0.14° and +0.01°; peak −2.8 dB (the energy arrives spread in delay) | level: yes; the warning does not flag it |

Run time and disk (Bellhop3D runs per source position: receivers, seconds for the arrivals run and the TL run,
binary arrivals file; the scenario's two source positions are the array and the projector 0.5 m below it):

| Scenario | Bellhop3D runs | Provider | Synthesis (4 pings or 1) | Twin, whole run | Energy rescaled to TL (largest) |
| --- | --- | --- | --- | --- | --- |
| `flank_level_3d` | 3 receivers: 17.6 s + 17.5 s, 25 kB | 70 s | 119 s | 131 s | 0.0004 dB |
| `flank_bank_3d` | 3 receivers: 66 + 68 s, 26 kB | 270 s | 138 s | 134 s | 0.00 dB |
| `flank_seamount_3d_opening` | 4 receivers (one a ping): 90 + 91 s, 5.4 kB | 363 s | 22 s | 38 s | 1.36 dB |
| `flank_ridge_3d` | 1 receiver: 68 + 80 s, 6.9 kB | 308 s | 9 s | 62 s | 3.28 dB |
| `flank_canyon_3d` | 1 receiver: 60 + 69 s, 32 kB | 270 s | 4 s | 23 s | **10.4 dB** |

(With the provider's nodes for every ping asked for at once, as the measurement did; `run_scenario` asks ping by
ping, which can add runs for the mover: not measured.) Every arrivals file was under 33 kB, far below the
provider's 300 MB cap.

### Control: `flank_level_3d`

Three targets at 5 km (bearings 12° north of broadside, broadside, 12° south) over a level 100 m bed, sonar 30 m,
targets 50 m deep. Over a level bed the tier must equal the 2-D tier (D-197: within 0.2 dB). Measured: one-way
energies agree within 0.003 dB, eigenray by eigenray within 0.01 dB in amplitude and 8 µs in delay. Arrivals
stay in their bearing's plane (0.0006°). Both tiers detect all three targets. The gallery detector (CFAR on
4 m cells, `tools/gallery.py` `run_flank`) puts them within 0.25° of truth at both tiers. The beamformed peaks are
within 0.04°.

### Bank: `flank_bank_3d`

The same scene over a bed deepening 1° to the north, across the look direction (`plane`, slope `tan 1°`). Broadside
runs along a depth contour, so its N × 2-D bed is level and the twin is exact there. Every bottom bounce is turned
out of its plane towards the deeper side. The document's estimate is 0.17° a bounce at 5° grazing (formula of
`PROPAGATION_3D.md` section 3); with this scene's numbers, 100 m of water, 5 km and a 20 m source-to-target depth
offset, the steeper paths bounce more often and at larger angles. Measured: the energy-weighted arrival direction at
the array is 0.41 to 0.48° on the up-slope (south) side of the true bearing; the strong steep paths are up to 3.3°
off. **The level does not change** (3-D minus N × 2-D within 0.02 dB). The beamformed peak moves 0.015°. The
gallery detector's bearings at the 3-D tier are 12.50, 0.25 and −11.84° (truth 12, 0, −12); at the twin 12.00,
0.15 and −12.15°. The 0.5° is the detector's cluster scatter, which reaches 0.25° over the level bed too, not the
bed.
**3-D does not matter here** at this sonar's 3.6° beam, and the cross-slope warning rightly does not fire (0.35° at
its 10° grazing, under its 1.8°). The ±0.2 dB between the bank's off-broadside targets and the level twin is the
slope along those bearings; Bellhop3D's N × 2-D mode, which follows it, agrees with the 3-D field.

### Seamount, target opening: `flank_seamount_3d_opening`

The bed of `flank_seamount_3d`. A target 50 m deep opens at 10 m/s along the flank bearing (94°, 4° south of
broadside) over four pings 150 s apart: 1.5, 3, 4.5 and 6 km. The pings are a time-lapse. The track runs along one
bearing because the 2-D twin takes one profile on every bearing, so it is exact only on one. Before the seamount
3-D and N × 2-D agree (0.00 dB). Over the crest (3 km) they still agree (−0.18 dB); arrivals turn up to 2°, and the
beamformed peak is 0.67° off truth (0.2 of a beam). The twin there is 0.7 dB quieter for its own reasons. Behind
the flank the 3-D field is 3.98 dB (4.5 km) and 2.33 dB (6 km) below N × 2-D, and 2.65 and 2.06 dB below the
twin; two-way, 6.2 and 6.8 dB. The record's echo peak at 4.5 km is 4.0 dB lower, its SNR 17.6 against 21.6 dB.
At 6 km neither tier detects (SNR 11 dB, under the gallery detector's 12 dB).

### Oblique sill: `flank_ridge_3d`

A straight Gaussian ridge (`bathymetry.ridge`) 60 m high in 120 m of water (sigma 250 m), crossing broadside at
2.5 km at 45°. Sonar and target are 30 m deep, the target 5 km out, 30 m above the crest. The cross-slope warning
flags the bearing (5.9° across it, 2.1° at its 10° grazing). Measured: **3-D adds only −0.20 dB**; arrivals
0.20° off on average, at most 0.65°. The twin is 1.86 dB louder, which is our 2-D tier's arrivals over a
piecewise-linear profile (the `sonar-6c8` mechanism), not horizontal refraction. A warning that fires is not a
measured effect: here the paths that matter cross the sill near grazing, where the turn is small.

### Canyon along the look: `flank_canyon_3d`

A trough (`bathymetry.ridge` with height −150 m) cut into a 100 m shelf, axis 250 m deep (sigma 400 m), running
east from under the sonar. Sonar and target are 50 m deep, the target 5 km down the axis. On the axis the bed is
level, so N × 2-D sees 250 m of water everywhere. The twin equals Bellhop3D's N × 2-D within 0.01 dB. **3-D is
6.16 dB louder** (one-way; 12.3 dB two-way): the walls (to 12.8°) turn paths back towards the axis, which act as
a horizontal duct, with arrivals up to 13.9° off the bearing. Uncertain:

- **The cross-slope warning does not see this case.** It reads the slope across the bearing on the bearing, which
  is zero on the axis.
- **The split between arrivals is uncertain.** The provider rescaled this receiver's merged hat-beam arrivals by
  10.4 dB to Bellhop3D's TL run, the largest correction seen (the seamount's 1.4, the ridge's 3.3). The level is
  Bellhop3D's.
- **The record's echo peak is 2.8 dB LOWER than the twin's**, and the gallery detector misses the target at the
  3-D tier (SNR 18.3 dB at the peak; the twin's 21.2 dB is detected). The extra energy arrives spread over many
  wall paths, not in the peak.

## Flank array at long range

### The owner's design: `flank_far_mover`

![flank_far_mover geometry](scenarios/flank_far_mover.png)

![flank_far_mover](figures/flank_far_mover.png)

![flank_far_mover animation](figures/flank_far_mover.gif)

Ownship makes 1.5 m/s along its own 32-hydrophone array (four boards, 6–10 kHz, 185 dB,
1 s sweep). A ship-sized target (+25 dB over five highlights) crosses at 6 m/s, 6 km off
the beam, in 100 m of isovelocity water.

| Quantity | Result |
| --- | --- |
| Ship | tracked, 0.5 m from its hull (6.7 m from its centre), velocity −5.61, 0.04 m/s (true −6, 0); classified mover (5.96 ± 0.02 m/s) |
| Peak over map median with 8 / 16 / 32 hydrophones | 21.5 / 24.8 / 28.0 dB |
| Detections per ping / confirmed tracks | 1 to 3 / 2 |
| Track classes | 1 mover, 1 multipath |

Each doubling of the array adds about 3 dB, as it should. The second track is attached to
the ship as a later arrival (`2` multipath tracks under `legacy_d36` in D-262); no mover is off a moving object. **Before
D-178 the ship's track was 34.2 m from its hull** (36.3 m from its centre), almost all in
range: the cluster's power-weighted centroid of the direct and the later, stronger surface
and bottom arrivals. With the leading edge and `RANGE_DOPPLER = "full"` it is 0.5 m (`1.2 m` in D-273 with `RANGE_DOPPLER = "off"`, `0.9 m` under `legacy_d36`). Over ten seeds the distance to the hull is 36.9 -> 0.4 m (D-178).

### 12 km: `flank_12km`

![flank_12km geometry](scenarios/flank_12km.png)

![flank_12km](figures/flank_12km.png)

![flank_12km animation](figures/flank_12km.gif)

**What frequency and power reach 12 km.** `tools/flank_range_study.py` and `DESIGN.md`
section 5: with spherical spreading, a +25 dB target, a 1 s pulse and 15.8 dB in one row at the
beamformer output (what the chain's own detector needs of one row for a detection probability of
0.5 on one ping, `buildspec.detection`; 17.4 dB for 0.9; the figure was a typed 13 dB before),

- the present 27.5 kHz band cannot do it (about 322 dB would be needed; absorption alone
  is about 136 dB over the round trip), and on the same budget reaches about 2.7 km;
- the best frequency is **4 to 6 kHz**;
- there, 32 hydrophones at half-wavelength spacing need **198 dB re 1 µPa at 1 m**, about
  515 W of acoustic power from an omnidirectional projector; 16 need 201 dB (1030 W),
  64 need 195 dB (257 W).

`flank_long_range` was sized on the typed 13 dB with 2 dB in hand: 32 hydrophones at 15 cm (4.8 m),
4–6 kHz, 1 s, 197 dB (about 420 W acoustic if omnidirectional; electrical power depends on
a projector not yet chosen). **Since D-262 it transmits a 2 s hyperbolic sweep at the same 197 dB** (plain
filter; the owner's decision, D-256): nothing is seen inside 1.5 km (0.75 km with 1 s), and a mover's raw matched-filter
range reads 6 m per m/s of range rate off (`RANGE_DOPPLER = "full"` corrects the ownship component before tracking and
the target component at scoring and classification, D-277, D-279). Against the detector's own figure one row
has +1.9 dB of margin at 12 km in free field (detection probability 0.94 on one ping), two rows +4.4 dB (1.00),
three +5.9 dB (1.00) (with the 1 s sweep -1.1 / +1.4 / +2.9 dB, 0.22 / 0.87 / 0.99). These are the budget's
figures for a steady point echo: at the deep planning site at sea state 3, measured through the simulator and the
chain, the three-row face with the 1 s sweep held neither the resolved `large_submerged` hull nor the moving ship
(D-260), and with the 2 s baseline holds every target, the resolved hulls by only +1.28 / +0.73 dB on one seed,
and not at sea state 4 (D-262; `flank_12km_deep_sea_state_5` below). In this scenario, 100 m of isovelocity water
over sand (the gallery of D-279, 2 s baseline under D-272's `exp_plus_iwt` with `RANGE_DOPPLER = "full"`):

| Quantity | Result |
| --- | --- |
| Ship at 12 km | tracked, 2.3 m from its hull (3.5 m from its centre; `0.3 m` and `2.6 m` in D-273 with `RANGE_DOPPLER = "off"`), velocity −5.87, −0.11 m/s (true −6, 0); classified mover (6.30 ± 0.21 m/s). Under `legacy_d36` (D-262): 1.1 m (7.2 m), 6.13 ± 0.24 m/s; with the 1 s sweep (D-253): 2.1 m (10.9 m), 5.67 ± 0.50 m/s |
| Track classes | 1 mover, 10 multipath (1 mover, 10 multipath, 1 uncertain in D-262; 1 mover, 11 multipath with the 1 s sweep) |
| Peak over map median with 8 / 16 / 32 hydrophones | 22.2 / 25.6 / 28.8 dB (21.9 / 25.2 / 28.2 in D-262; 20.3 / 23.2 / 25.6 with the 1 s sweep) |
| Detections per ping / confirmed tracks | 5 to 13 / 11 (6 to 14 / 12 in D-262; 7 to 15 / 12 with the 1 s sweep) |
| One-way loss to the target, Bellhop (no absorption) | 67.2 dB, against 81.6 dB for spherical spreading |

- The shallow channel carries 14 dB more each way than spherical spreading, so this case
  has margin the link budget does not count. (The two losses are from
  `docs/scenarios/transmission_loss.json`, regenerated at `e10b17f`: 67.17 dB, 0.08 dB
  below the earlier file.) Since D-155 the eleven tracks (`twelve` in D-262/D-253) are one object: the ship, a mover,
  and its arrivals by longer paths (from the true range to about 130 m beyond), grouped as
  its multipath. The strongest of them lies about 80 m beyond the true range, which is why
  the earlier rule (strongest first, echoes only farther out) left four movers and four
  uncertain tracks unattached, and why the nearest-track scoring called the ship
  `uncertain` (3.3 m/s) or `multipath` in the runs before (issue sonar-ygc). Over ten seeds
  the ship is one mover on every seed.
- **With the leading-edge range (D-178) the ship was 9.8 m from its centre, where it was 4.7 m
  before D-178** (2.1 m from its hull in both; 5.68 -> 5.66 m/s); 10.9 m in the gallery of D-253
  (2.1 m from its hull, 5.67 m/s); 7.2 m in D-262 (`1.1 m` from its hull, 6.13 m/s); 2.6 m in D-273 (`0.3 m` from its hull,
  6.30 m/s); **3.5 m in D-279 with `RANGE_DOPPLER = "full"` (`2.3 m` from its hull, 6.30 m/s)**. Over ten seeds the median
  distance to the hull went 2.3 -> 3.4 m, and seed 60 3.0 -> 65.4 m (track hopping,
  `DECISIONS.md` D-178). The gallery's 6.05 m/s, 68 m from truth, was the D-155 gallery's,
  before the measured-position fit (D-157) and the echo placement (D-172).

### Other oceans: `flank_env_*`

Same sonar, same ship, four environments. Geometry diagrams with the profile and the
transmission loss are in `docs/scenarios/flank_env_*.png`.

![flank_env_winter_sand_200m geometry](scenarios/flank_env_winter_sand_200m.png)

![flank_env_summer_mud_60m geometry](scenarios/flank_env_summer_mud_60m.png)

![flank_env_gravel_30m geometry](scenarios/flank_env_gravel_30m.png)

![flank_env_deep_silt_1000m geometry](scenarios/flank_env_deep_silt_1000m.png)

The table is the gallery of D-279 (the 2 s hyperbolic baseline under `exp_plus_iwt` with `RANGE_DOPPLER = "full"`); D-273 (`RANGE_DOPPLER = "off"`), D-262 (`legacy_d36`) and D-253 (1 s linear sweep) figures in brackets.

| Scenario | Water | Bottom (speed, density, loss) | Range | One-way loss: Bellhop / spherical | Ship | Peak over median, 32 hydrophones |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_env_winter_sand_200m` | 200 m, speed rising with depth (1480 to 1483.4 m/s): a surface duct | sand: 1650 m/s, 1.9, 0.8 dB/λ | 8 km | 64.2 / 78.1 dB | tracked, **3.6 m from its hull** (4.4 in D-273; 9.3 in D-262; 2.8 in D-253), −5.62 m/s | 44.6 dB (31.2; 30.4) |
| `flank_env_summer_mud_60m` | 60 m, warm layer over a thermocline (1522 to 1490 m/s) | mud: 1500 m/s, 1.5, 0.2 dB/λ | 4 km | 88.8 / 72.2 dB | **not detected** in six pings (the same) | 12.5 dB (12.5; 12.4) |
| `flank_env_gravel_30m` | 30 m, isovelocity | gravel: 1800 m/s, 2.0, 0.6 dB/λ | 3 km | 52.9 / 69.8 dB | tracked, **8.4 m from its hull** (15.0 in D-273; 8.4 in D-262; 10.0 in D-253), −4.58 m/s | 31.9 dB (29.9; 31.4) |
| `flank_env_deep_silt_1000m` | 1000 m, thermocline over cold deep water; ownship at 50 m | silt: 1575 m/s, 1.7, 1.0 dB/λ | 10 km | 72.6 / 80.0 dB | detected 300 m long in range; not tracked at its true position (the same) | 11.9 dB (11.9; 11.9) |

![flank_env_winter_sand_200m](figures/flank_env_winter_sand_200m.png)

![flank_env_winter_sand_200m animation](figures/flank_env_winter_sand_200m.gif)

![flank_env_summer_mud_60m](figures/flank_env_summer_mud_60m.png)

![flank_env_gravel_30m](figures/flank_env_gravel_30m.png)

![flank_env_deep_silt_1000m](figures/flank_env_deep_silt_1000m.png)

- **The ocean matters more than the 2 dB of margin.** In summer over mud the profile bends
  sound down into a bottom that absorbs it: 17 dB more loss each way than spherical
  spreading at only 4 km, and the ship is not seen. In winter over sand the same sonar
  holds it at 8 km with 45 dB (31 dB under `legacy_d36`).
- In deep water the ship's echo arrives about 300 m late in range with the right bearing.
  That is consistent with a path by way of the bottom, the direct path being refracted
  away from a target near the surface; this was not confirmed by tracing the arrivals.
  Range from such a path needs the propagation model to correct it, which is not written.
  The nearest track reads −5.63, 0.05 m/s against a true −6, 0, 304 m from the hull (`304.5 m` in D-279, `304.3 m` in D-273, `304.6 m` in
  D-262; with the 1 s sweep −3.10, −0.35 m/s, 301 m). The two tracks there are 1 mover, 1 multipath (three with the 1 s
  sweep, 1 mover and 2 multipath); the mover, not on the ship's true position, counts as one not on a moving object,
  the only one in the Flank scenes. Which track it is was not examined.
- **In winter over sand, in D-279 under `exp_plus_iwt` with `RANGE_DOPPLER = "full"`, the ship is a mover at
  6.03 ± 0.04 m/s (true 6.0), 3.6 m from its hull and 6.8 m from its centre** (`4.4 m` and `7.3 m` in D-273), its track
  −5.62, 0.05 m/s, with 3 tracks (1 mover, 2 multipath, 0 uncertain) and 44.6 dB with 32 hydrophones. Under `legacy_d36`
  (D-262) it was 6.26 ± 0.48 m/s, 9.3 m from its hull (13.2 m from its centre), 6 tracks (1 uncertain), 31.2 dB; in D-253
  (1 s sweep) 5.99 ± 0.06 m/s, 2.8 m from its hull (19.4 m from its centre), 5 tracks. Before D-178 it read 5.24 ±
  0.38 m/s (a stray detection taken at the track's birth, `STATUS.md` item 45), 2.7 m from its hull and 29.1 m from its
  centre.
- **Over gravel, in D-279 with `RANGE_DOPPLER = "full"`, the ship's track is 8.4 m from its hull (8.5 m from its centre;
  `15.0 m` in D-273 with `RANGE_DOPPLER = "off"`)**, a mover at 4.71 ± 0.45 m/s (true 6.0), its track −4.58, −0.11 m/s;
  1 confirmed track (`multipath` 2 -> 0); 1 to 3 detections a ping; the peak 31.9 dB with 32 hydrophones (25.5 and 28.9 dB
  with 8 and 16). Under `legacy_d36` (D-262) it was 8.4 m from its hull (9.1 m from its centre), 4.41 ± 0.56 m/s, 3 tracks
  (1 mover, 2 multipath), 29.9 dB. With the 1 s sweep (D-253): **the ship's track was 10.0 m short of its hull with the
  leading-edge range, where it was 33.7 m beyond it before D-178** (11.8 m from its centre, was 33.7), 5.79 ± 0.07 m/s,
  2 tracks (1 mover, 1 multipath; 3 in D-178, one static on no object, D-259), peak 31.4 dB.
- In summer over mud nothing is detected, with the 2 s baseline as with the 1 s sweep (peak 12.5 dB with 32
  hydrophones, 12.4 before). Against the D-178 gallery the gallery of D-253
  moves the peaks over the median by 0.4 dB at most (winter over sand 30.1 -> 30.4 dB with 32
  hydrophones, deep silt 11.8 -> 11.9) and one ping's detections in winter over sand (3 -> 4);
  the D-178 regeneration had left the peaks and detections a ping as before it.
- The one-way losses in the table are from `docs/scenarios/transmission_loss.json`,
  regenerated at `e10b17f` (0.04 to 0.11 dB lower with the water's own sound speed); the
  table's rounded values did not change.
- Bottom parameters are textbook values for each sediment, not measurements, and the
  Lambert strengths for bottom reverberation are placeholders. Bellhop's loss here excludes
  volume absorption (about 0.3 dB/km at 5 kHz), which the simulation adds separately.
- All four are range-independent: one profile and a flat bottom everywhere.

### 12 km over a depth-varying profile (sonar-h8wx)

The owner (2026-12-08): "make the 12km headline case a varying profile one too, i think site scenes are the important
ones". `flank_12km_summer_profile` and `flank_12km_winter_profile` are `flank_12km`'s geometry (array, platform, ship at
12 km, window, sand bed, reverberation, noise, seed) over a depth-varying profile, `paths: own`; `flank_12km` stays as
the constant-speed control. Waters (ILLUSTRATIVE, ours; no measured cast): `configs/environments/shelf_100m_sand_summer_profile.yaml`
(a warm layer of 1522 m/s over a thermocline to 1492 m/s at 30 m and 1490 m/s at the bed, the shape of
`summer_60m_mud_profile`: downward-refracting) and `configs/environments/shelf_100m_sand_winter_profile.yaml` (1480.0 rising to
1481.7 m/s, the gradient of `winter_200m_sand_profile`: a surface duct). `tools/flank_12km_study.py` runs them first,
with the `flank_env_*` sites, and reports them worst first before the control. Pages are not drawn yet.

`flank_12km_summer_profile_unmeasured` (sonar-iiql) is the summer scene with `profile_known: false`: the same samples, a
record without the profile, so the chain maps echo time to range with the record's one speed and the ship lies about 200 m
too far; `flank_12km_summer_profile` carries the profile and the chain maps through it by default
(`docs/tasks/PROFILE_RANGE.md`).

### Wind twins (sonar-h8wx)

The long-range `eigenray` scenes reflect their eigenrays from a flat, lossless surface by a stated override
(`propagation.wind_speed: 0.0` under `environment_overrides`) although their sites have wind; the owner (2026-12-08)
kept them so, as controls, and asked for wind as an addition. Seven have a twin `<base>_wind` that differs only by
dropping that override, so its surface bounces take the site's wind (D-351's default `time_spread.surface`):
`flank_12km_wind`, `flank_env_deep_silt_1000m_wind`, `flank_env_gravel_30m_wind`, `flank_env_summer_mud_60m_wind`,
`flank_env_winter_sand_200m_wind`, `flank_patrol_wind` and `flank_12km_ocean_front_wind` (range-dependent water: the
surface grazing angle is approximate there). A twin is about 30 times slower to simulate on a CPU than its base (one
reduced ping of `flank_12km`: 552 s against 18.6 s). What the wind does to each path, all 24 scenes: `docs/RESULTS.md`,
"The site's wind on the long-range eigenray scenes"; held by `tests/python/test_wind_twins.py`. The 12 km margin with
wind: `tools/flank_12km_study.py --wind` (opt-in). Pages for the twins are not drawn yet.

## Flank array: `flank_trial_1000m`

![flank_trial_1000m](figures/flank_trial_1000m.png)

![flank_trial_1000m animation](figures/flank_trial_1000m.gif)

Peak at 1000.1 m on the target's bearing, 30 dB over the map median, in multipath, bottom
reverberation and ambient noise. `RESULTS.md` has the 100 m and 2000 m cases and the
comparison with the spherical-spreading estimate.

## Scenarios for the SST-equivalence work

Nine scenarios were added with the simulator work that closes the gap to SST (APL-UW
TR 0702; `DECISIONS.md` D-62 to D-78). A tenth, `asiaex_dahl_2004`, holds the forward-scatter geometry
Dahl (2004) prints (`docs/references/CONFORMANCE.md` A7). They are test and validation set-ups, not gallery
scenes: `tools/gallery.py` does not run them, so there is no result figure, animation or
CPU time for them here, except the two validation figures below. They have no geometry
diagram yet either: `tools/scenario_diagrams.py` has not been run since they were added
(it draws every file in `configs/scenarios`; whether it handles the new item types,
`type: target` and the `sources:` block that replaced the `sst_asiaex` relay geometry (D-123),
has not been tried).

| Scenario | Sonar | Scene | Physics in the run | Checked by |
| --- | --- | --- | --- | --- |
| `rail_cylinder_glint` | `sas_rail` (2.72 MHz), 151 pings | a smooth rigid rod, 10 cm long and 2 cm across (ka = 115), parallel to the rail | specular glint by the Kirchhoff approximation, `resolved: true` because the rod is in its own near field (L²/λ = 18 m); each ping sees one glint, and the image shows the line | `test_scene_targets.py`: line at y = 1.8704 m (expected 1.8706), off-rod / on-rod 0.002; the rod turned 20° is −67 dB |
| `fls_glints_on_sediment` | `fls_300k`, 1 ping, sonar 1 m above the bed | a seabed of point scatterers that follows the bottom scattering model at each ping's grazing angles; a smooth sphere (TS = 10 log10(a²/4) = −16.5 dB at any aspect) and a cylinder across the line of sight | glints from the two shapes; sediment numbers are `bottom.PLACEHOLDER_SAND`, illustrative | `test_scene_targets.py`: sphere image level within 0.5 dB of a²/4; `test_scene_sediment.py` for the seabed |
| `fls_highlight_target_aspect` | `fls_120k`, 8 pings 2 s apart | a target in the SST manner: five highlights along a 20 m body that crosses ahead while turning, a table of strength against aspect, one highlight that answers late, a small position jitter | the strength follows the table ping by ping as the aspect changes. The table is illustrative, not a measured target | `test_scene_targets.py` |
| `flank_sst_shallow` | `flank_32`, 4 pings 15 s apart | one target at 1 km in 100 m of isovelocity water | bounce paths time-spread by a wind-roughened surface; bottom reverberation from a rough fluid sediment; surface reverberation (Chapman–Harris, at 6-10 kHz just above its 0.4-6.4 kHz fitted band); a volume-scattering layer. Sediment, volume strength and bubble loss are placeholders. The surface's slope for time spreading is the long-wave slope of Dahl 1996 eq. (A7) from the wind (0.0199 at 6 m/s), the default since `docs/references/CONFORMANCE.md` A4; before it, the Cox-Munk total (0.0337, `slope_law: cox_munk_total`): the facet decay time is now 0.59 times (5.32 -> 3.14 ms mean on the sonar-target surface bounce), the angular spread 0.77 times what the file gave | `test_timespread.py`; added in the earlier part of the round (D-62, D-63) |
| `flank_sst_spread` | `flank_32`, 4 pings 15 s apart | the same channel | every option beyond SST's time spreading: `angle_spread`, `doppler`, `decay_time: facet`, `multi_bounce: convolve` (the last is the default since D-82). Few taps and lines, because every bounce ray becomes 1 + taps × `doppler_lines` rays each way. Same placeholders, and the same slope change as `flank_sst_shallow` (A4: tails x0.59, angles x0.77) | `test_timespread.py`, on both engines |
| `sst_pursuit` | five `flank_32` hydrophones as a forward-looking sonar on a vehicle at 20 m/s; a 0.1 s tone at 9.9 kHz, 1 ping | TR 0702's "Pursuit" example (Sec. 3, Fig. 2) as far as the report describes it: a three-highlight target fleeing at 2.5 m/s, 2124 m ahead; vehicle at 350 m in 1275 m of water | surface reverberation (Chapman–Harris) with `geometry: bistatic` and `band_taper`, over image-source paths that include bottom-reflected legs (bottom coefficient 0.5); wind noise; the target echo. Chapman–Harris at 9.9 kHz is above its fitted 0.4-6.4 kHz, and for a pair of grazing angles it is the geometric mean of the two strengths, TR 0702 Sec. 6.4.2's rule, since A3 (`docs/references/CONFORMANCE.md` Sec. 1.1; before, the law at the mean grazing angle, up to about 6 dB higher on pairs with a bottom-bounced leg; `bistatic_rule: mean_angle` keeps it). Moved by A3 (one run each, seed 2, `tools/sst_validation.py`; mean_angle -> geometric_mean): bottom-bounce streak on its track 16.7 -> 15.6 dB over the run without a bottom, excess after onset 13.8 -> 12.3 dB, median ridge over noise 30.1 -> 29.8 dB, band reverberation over noise 15.6 -> 15.6 dB; the committed `docs/figures/sst_validation.{md,json}` and `sst_pursuit.png` hold the numbers before A3 until regenerated. Speeds, depths, beams, pulse, wind and levels are **ours** (`unconfirmed`); the 230 dB source level only sets reverberation about 10 dB over noise. No target-radiated noise: one-way sources exist (D-123) but TR 0702 gives no level for it, so the file has none. 15 s for one ping in the run behind the committed matrix (4 shared cores, CPU) | `test_sst_validation.py`, `tools/sst_validation.py`; figure below |
| `sst_asiaex` | one `flank_32` hydrophone as the receiver; projector 500 m away; a 3 ms pulse at 8 kHz, 20 pings 5 s apart | TR 0702's forward-scatter example (Sec. 12.2–12.6, Figs. 3–5): direct, surface, bottom, surface-bottom and bottom-surface arrivals inside 35 ms | time spreading with wind 3 m/s and the bottom rms height 0.012 and mean-square slope 0.045 that TR 0702 prints; the one-way path is a radiating source (`sources:`, D-123; until then a −20 dB relay 0.1 m from the projector) and the receiver does not transmit. Water depth (100 m), source and receiver depths (30 m, 50 m), sound speed, ping interval, the sediment and the wind laws are **ours** (`unconfirmed`); the surface slope is the long-wave slope of Dahl 1996 eq. (A7), 0.0135 at 3 m/s (the Cox-Munk total 0.0184 before `docs/references/CONFORMANCE.md` A4: the rule-of-thumb surface tail 2.91 -> 2.14 ms). Dahl (2004) prints a 2001 ASIAEX layout (source 25 m, arrays at 26 and 52 m, 467-500 m, 105 m of water, sets 6-8 at 7 m/s); whether TR 0702's Run/Set 22 used it is not stated, and with it the five arrivals do not fit TR 0702's description (at 26 m the surface arrival overlaps the direct one and the two two-bounce arrivals overlap each other; at 52 m the bottom-surface arrival is at 37 ms, past the 35 ms of the figures), so the file keeps its own depths | the same; figure below |
| `asiaex_dahl_2004` | one `flank_32` hydrophone at 52 m as the receiver; a one-way source at 25 m, 467 m away; 3 ms CW at 8 kHz (20 kHz by overriding the waveform), 20 pings 5 s apart | the forward-scatter geometry and sea Dahl (2004, Sec. IV.A) prints for the 2001 ASIAEX sets 6-8 (CONFORMANCE.md A7): 105 m of water, the lower array, the range of his Fig. 4 (it gives his printed 9.4-degree iso-speed grazing angle: 9.36 computed), wind 7 m/s and the measured rms wave height 0.3 m in place of the wind law's 0.262 | time spreading of the surface bounce with that height and the long-wave slope of Dahl 1996 eq. (A7) (0.0213); fully rough at 8 kHz (coherent share 3e-5). Arrivals 3.62 ms (surface) and 11.67 ms (bottom) after the direct one in constant 1525 m/s; Dahl's Fig. 3c shows the bottom arrival at about 13.7 ms in refracting water (read from figure): recorded, not fitted. **Ours** (`unconfirmed`): the constant sound speed (his profile is about 1521-1528 m/s), the sediment (medium sand; none printed), the ping interval, the source level and taper. Vertical coherence at 52 m, 20 kHz, 0.30 m: ours 0.12 against 0.69 measured (read from his Fig. 5), an expected failure | `test_asiaex_dahl_2004.py` |
| `sst_echo_level` | `flank_32` hydrophones, omnidirectional, 1 ping, 2 kHz of band | one highlight of known target strength; a flat surface (coefficient −1) and a flat bottom (0.5), one bounce at most per leg, so six groups of eigenray pairs arrive as six separate pulses | a geometry for a calculation, not a sonar: the compressed echo against the sonar equation and TR 0702 eqs. 36–38, 66, 68. The tool also runs it free-field, and with a sampled m-sequence pulse and a moving target | `test_sst_validation.py`: 0.004 dB free field; 0.005 dB and 0.13 µs in the image medium |
| `sst_sediment_reverb` | `flank_8` hydrophones, omnidirectional, 20 m above a flat bed; a 2 ms tone at 20 kHz, 6 pings | a bed of `medium_sand` (`configs/sediments.yaml`) | scattering-function reverberation, direct path only, no absorption, against σ(grazing)·πcT/R³. The tool also runs the same sediment as point scatterers, and LFM pulses of three bandwidths with a point target | `test_sst_validation.py`: mean +0.27 dB, −0.17 to +0.59 dB |

The two worked examples are **not numerical reproductions of TR 0702's figures**: the
report does not print the parameters, and the figures below are compared only with
closed forms for our own geometry (`RESULTS.md`, "Validation against TR 0702").

![sst_pursuit: spectrogram and level with the closed-form curves](figures/sst_pursuit.png)

Pursuit: the target echo arrives at 2.7900 s at 10133.73 Hz, 30 Hz below the
reverberation ridge (`figures/sst_validation.md`). The first validation run showed a
defect in the bistatic reverberation's Doppler (with the bottom in, the spectrogram
changed before any bottom path could arrive), which has since been fixed
(`DECISIONS.md` D-80); this figure was regenerated after the fix, with the matrix, on
2026-11-19 (`26586a3`) and 2026-11-20 (`1debe6d`). After the fix the ridge follows the
closed form within 0.75 Hz in the median and the bottom-bounce streak starts at 1.750 s
(2D/c = 1.700 s); with the first run's code the figures were 1.2 Hz and 1.725 s
(`RESULTS.md`).

![sst_asiaex: no time spreading, sum, convolve](figures/sst_asiaex.png)

ASIAEX: arrivals at 0, 3.97, 9.20, 20.68 and 30.57 ms within 0.20 µs of the image
equations; with time spreading the bounce arrivals grow tails (surface −8 dB, bottom
−19 dB re peak 0.3-0.7 ms after the pulse) and vary from ping to ping (surface 2.86 dB, bottom
1.08 dB standard deviation over 20 pings, with SST's Lorentzian Doppler spectrum, D-144).
Before `docs/references/CONFORMANCE.md` A4 (the Cox-Munk total slope) these were −6 / −15 dB and
1.88 / 0.97 dB: the shorter surface tail leaves less of itself under the bottom arrival's window,
which is why the bottom's numbers move although its own slope (0.045, TR 0702) did not. The
surface tail fits the rule of thumb at 2.18 ms against 2.14 (2.94 against 2.91 before).

Made by: `PYTHONPATH=python python3 tools/sst_validation.py --out docs/figures/sst_validation.md --json docs/figures/sst_validation.json --figures docs/figures`
(about 2 minutes on the CPU).

## Every scenario file

All 177 files in `configs/scenarios`, one line each (with side-by-side geometry, 3-D beam &
scene, 2-D ray/signal and interactive 3-D WebGL links for all 177 in
[`SCENARIO_ATLAS.md`](SCENARIO_ATLAS.md)). "Gallery" means `tools/gallery.py` runs
it and the sections above show its figure and numbers. The 70 `eigenray`
scenarios run our own 2-D tracer (`paths: own`, D-361; the default since D-379) and need no Bellhop; only six of the seven
`eigenray3d` scenarios need Bellhop3D (`flank_seamount_3d_own3d` runs our own 3-D tracer) (`GPUSONAR_BELLHOP3D`), and `paths: bellhop` callers Bellhop (`GPUSONAR_BELLHOP`). **All 132 of 132** scenario files of 2026-12-04 have (the nine realistic-environment twins of sonar-umqd, 2026-12-08, and the 36 scenes of wave 10 have their geometry diagrams and 3-D views, drawn on the host 2026-12-09; their scene pages and WebGL pages are owed to the next GPU gallery run) (2026-12-04; the 24 FLS scenes moved to a Mills cross were redrawn in the
second documentation sweep, `sonar-l9cf`, their pages on the host with the NumPy engine): (1) a 2-D geometry diagram in
`docs/scenarios/<name>.png` (`tools/scenario_diagrams.py`, resolving site environments and
sea states, one-way sources, mirror walls, short-range dual windows, pulse trains,
range-dependent Bellhop sections and 3-D seabed contours), (2) a static 3-D scene, multipath
and volumetric beam diagram in `docs/figures/scenes/<name>_3d.png`
(`tools/scenario_beams_3d.py`), (3) a GPU-simulated 2-D physics/eigenray/signal page in
`docs/figures/scenes/<name>.png`, and (4) an interactive 3-D WebGL scene and steerable
volumetric beam explorer in `docs/figures/scenes/<name>.html` (`tools/scenario_view.py
--all --quick --backend cuda --3d --three cdn`, with Bellhop and Bellhop3D).

Since `DECISIONS.md` D-100 a scenario states its water once, in an `environment` block
that may name a site in `configs/environments/`; a typed value that contradicts the site
is an error unless named under `environment_overrides`. Two kinds of inconsistency are
kept as they were and are named in the files (D-101): 9 Bellhop scenarios reflect eigenrays
from a flat surface in a windy sea, and 21 simulate a bottom the record does not mention.
Those are D-101's counts; later scenes followed the same pattern, and counted in the tree at
D-245, 23 files name `propagation.wind_speed` under `environment_overrides` (the five Doppler
scenes of D-231 and D-237 and the two 12 km large-submerged scenes of D-243 among them) and 40 state
`water_depth_known: false`.
The third is resolved: of the 47 scenarios that typed a sound speed disagreeing with their
temperature, 44 now take the speed the water gives (1496.8 m/s at 12 deg C and 35 PSU,
1489.8 at 10 deg C, 1482.4 in the fresh-water tank at 20 deg C) and three keep theirs on
purpose, each saying why in its file (`flank_elevation_rehearsal`, `sst_pursuit`,
`sst_asiaex`). The numbers that come from `docs/figures/gallery.json`
(the gallery sections above) are from a run made after that change, so for the gallery
scenes among the 44 they are measured at the water's speed. **Every other number quoted
in this file for those 44 scenarios, in the gallery sections or outside them, was
measured at the nominal speed and has not been measured again.** The trial, 12 km and `flank_env_*`
scenarios no longer state a bounce order or an arrival count (the energy rule of D-105
decides); the other shallow scenarios still state one far below what that rule would keep
(`STATUS.md`, open item 22).

### Point targets, for measuring resolution

| Scenario | What it is | Views |
| --- | --- | --- |
| `point_grid_l12_5d` | Point grid for the L12-5 probe (5 MHz), pool water; two pings, one per multiplexer half. | [Geometry](scenarios/point_grid_l12_5d.png) · [3-D](figures/scenes/point_grid_l12_5d_3d.png) · [Page](figures/scenes/point_grid_l12_5d.png) · [WebGL](figures/scenes/point_grid_l12_5d.html) |
| `point_grid_p4_2v` | Point grid for the P4-2v phased array (2.7 MHz), pool water. | [Geometry](scenarios/point_grid_p4_2v.png) · [3-D](figures/scenes/point_grid_p4_2v_3d.png) · [Page](figures/scenes/point_grid_p4_2v.png) · [WebGL](figures/scenes/point_grid_p4_2v.html) |
| `point_grid_fls_300k` | Point grid for the 300 kHz, 128-element forward-looking sonar. | [Geometry](scenarios/point_grid_fls_300k.png) · [3-D](figures/scenes/point_grid_fls_300k_3d.png) · [Page](figures/scenes/point_grid_fls_300k.png) · [WebGL](figures/scenes/point_grid_fls_300k.html) |
| `point_grid_fls_750k` | Point grid for the 750 kHz sonar (the plan's Phase 3; every value a placeholder), 5 to 45 m. | [Geometry](scenarios/point_grid_fls_750k.png) · [3-D](figures/scenes/point_grid_fls_750k_3d.png) · [Page](figures/scenes/point_grid_fls_750k.png) · [WebGL](figures/scenes/point_grid_fls_750k.html) |
| `point_grid_sas_auv` | Point grid for the MINSAS 120 model (the generic 200 kHz array before 2026-12-09; the name stays). L4 CUDA (`6b1b3ef01d2c2e31c0b35f00`): all 12 targets (`30, 60, 100, 140 m` × `−3, 0, +3 deg`) peak within `2 mm` / `0.0 deg`; two-way `330 kHz` absorption loss at `140 m` is `23.4 dB` (`+6.97 dB` over `200 kHz`), leaving `53.2–57.7 dB` SNR over noise median at `140 m` (`98.3–102.7 dB` at `30 m`). | [Geometry](scenarios/point_grid_sas_auv.png) · [3-D](figures/scenes/point_grid_sas_auv_3d.png) · [Page](figures/scenes/point_grid_sas_auv.png) · [WebGL](figures/scenes/point_grid_sas_auv.html) |
| `point_grid_sas_rail` | Point grid for the P4-2v on the rail, pool water. | [Geometry](scenarios/point_grid_sas_rail.png) · [3-D](figures/scenes/point_grid_sas_rail_3d.png) · [Page](figures/scenes/point_grid_sas_rail.png) · [WebGL](figures/scenes/point_grid_sas_rail.html) |
| `point_grid_flank_32` | Point grid for the 32-hydrophone flank array. | [Geometry](scenarios/point_grid_flank_32.png) · [3-D](figures/scenes/point_grid_flank_32_3d.png) · [Page](figures/scenes/point_grid_flank_32.png) · [WebGL](figures/scenes/point_grid_flank_32.html) |
| `point_grid_flank_8` | Point grid for eight Flank hydrophones at 27.5 kHz. | [Geometry](scenarios/point_grid_flank_8.png) · [3-D](figures/scenes/point_grid_flank_8_3d.png) · [Page](figures/scenes/point_grid_flank_8.png) · [WebGL](figures/scenes/point_grid_flank_8.html) |
| `point_grid_flank_8_low` | The same in the board's low band. | [Geometry](scenarios/point_grid_flank_8_low.png) · [3-D](figures/scenes/point_grid_flank_8_low_3d.png) · [Page](figures/scenes/point_grid_flank_8_low.png) · [WebGL](figures/scenes/point_grid_flank_8_low.html) |
| `point_grid_flank_4x8` | Point grid for four Flank boards of eight (32 hydrophones). | [Geometry](scenarios/point_grid_flank_4x8.png) · [3-D](figures/scenes/point_grid_flank_4x8_3d.png) · [Page](figures/scenes/point_grid_flank_4x8.png) · [WebGL](figures/scenes/point_grid_flank_4x8.html) |
| `pool_wires_l12_5d` | Thin wires on a frame at 0.5, 1 and 2 m: beam width and range resolution of the L12-5 probe. | [Geometry](scenarios/pool_wires_l12_5d.png) · [3-D](figures/scenes/pool_wires_l12_5d_3d.png) · [Page](figures/scenes/pool_wires_l12_5d.png) · [WebGL](figures/scenes/pool_wires_l12_5d.html) |
| `stripmap_points` | Stripmap SAS with known navigation past three point targets, 53 pings on the MINSAS 120 model (90 on the generic 200 kHz array before 2026-12-09). | [Geometry](scenarios/stripmap_points.png) · [3-D](figures/scenes/stripmap_points_3d.png) · [Page](figures/scenes/stripmap_points.png) · [WebGL](figures/scenes/stripmap_points.html) |
| `rail_points` | Rail SAS past point targets with the P4-2v stepped along a motorised rail. | [Geometry](scenarios/rail_points.png) · [3-D](figures/scenes/rail_points_3d.png) · [Page](figures/scenes/rail_points.png) · [WebGL](figures/scenes/rail_points.html) |
| `rail_position_errors` | `rail_points` with the carriage a fraction of a millimetre off its commanded position. | [Geometry](scenarios/rail_position_errors.png) · [3-D](figures/scenes/rail_position_errors_3d.png) · [Page](figures/scenes/rail_position_errors.png) · [WebGL](figures/scenes/rail_position_errors.html) |

### Forward-looking sonar

| Scenario | What it is | Views |
| --- | --- | --- |
| `pool_fls_l12_5d` | Gallery. Phase 1 pool: far wall, side wall, cinder block, pipe, rope, wires. | [Geometry](scenarios/pool_fls_l12_5d.png) · [3-D](figures/scenes/pool_fls_l12_5d_3d.png) · [Page](figures/scenes/pool_fls_l12_5d.png) · [WebGL](figures/scenes/pool_fls_l12_5d.html) · [Gallery](figures/pool_fls_l12_5d.png) |
| `pool_fls_p4_2v` | Gallery. Phase 2 pool or dock, 5 to 10 m: wall, steps, ladder, lane floats. | [Geometry](scenarios/pool_fls_p4_2v.png) · [3-D](figures/scenes/pool_fls_p4_2v_3d.png) · [Page](figures/scenes/pool_fls_p4_2v.png) · [WebGL](figures/scenes/pool_fls_p4_2v.html) · [Gallery](figures/pool_fls_p4_2v.png) |
| `harbour_fls_750k` | Gallery. Phase 3 harbour: sandy floor, quay wall, six pilings, mooring block, rocks. | [Geometry](scenarios/harbour_fls_750k.png) · [3-D](figures/scenes/harbour_fls_750k_3d.png) · [Page](figures/scenes/harbour_fls_750k.png) · [WebGL](figures/scenes/harbour_fls_750k.html) · [Gallery](figures/harbour_fls_750k.png) |
| `seafloor_objects_fls` | Gallery. A sphere, a box and rocks on a flat seafloor, with shadows. | [Geometry](scenarios/seafloor_objects_fls.png) · [3-D](figures/scenes/seafloor_objects_fls_3d.png) · [Page](figures/scenes/seafloor_objects_fls.png) · [WebGL](figures/scenes/seafloor_objects_fls.html) · [Gallery](figures/seafloor_objects_fls.png) |
| `fls_120k_transit` | Gallery. The 120 kHz design under way at 2 m/s: boat under way, boat at anchor, buoy, pinnacle; reverberation with ownship Doppler; 10 pings. Its surface reverberation is Chapman-Harris at 120 kHz: fitted at 0.4-6.4 kHz, so an extrapolation that no read source covers (`docs/references/CONFORMANCE.md`). | [Geometry](scenarios/fls_120k_transit.png) · [3-D](figures/scenes/fls_120k_transit_3d.png) · [Page](figures/scenes/fls_120k_transit.png) · [WebGL](figures/scenes/fls_120k_transit.html) · [Gallery](figures/fls_120k_transit.png) |
| `fls_120k_transit_realenv` | Realistic-environment twin of `fls_120k_transit` (sonar-umqd; a new file, the base unchanged): late-summer thermocline (ours, Mackenzie from an illustrative cast), a 4 m sand-wave crest 150 m ahead under bistatic bottom reverberation; `refracted`. | [Geometry](scenarios/fls_120k_transit_realenv.png) · [3-D](figures/scenes/fls_120k_transit_realenv_3d.png) · [Page](figures/scenes/fls_120k_transit_realenv.png) · [WebGL](figures/scenes/fls_120k_transit_realenv.html) |
| `fls_170k_transit` | Gallery. The same objects with the 170 kHz design out to 450 m. Its surface reverberation is Chapman-Harris at 170 kHz: fitted at 0.4-6.4 kHz, so an extrapolation that no read source covers (`docs/references/CONFORMANCE.md`). | [Geometry](scenarios/fls_170k_transit.png) · [3-D](figures/scenes/fls_170k_transit_3d.png) · [Page](figures/scenes/fls_170k_transit.png) · [WebGL](figures/scenes/fls_170k_transit.html) · [Gallery](figures/fls_170k_transit.png) |
| `fls_330k_transit` | Gallery. The same with the 330 kHz design out to 300 m. Its surface reverberation is Chapman-Harris at 330 kHz: fitted at 0.4-6.4 kHz, so an extrapolation that no read source covers (`docs/references/CONFORMANCE.md`). | [Geometry](scenarios/fls_330k_transit.png) · [3-D](figures/scenes/fls_330k_transit_3d.png) · [Page](figures/scenes/fls_330k_transit.png) · [WebGL](figures/scenes/fls_330k_transit.html) · [Gallery](figures/fls_330k_transit.png) |
| `fls_120k_cluttered_seabed` | Gallery. Boat with keel, propeller and wake over sand, boulders, debris and a pipeline. Its surface reverberation is Chapman-Harris at 120 kHz: fitted at 0.4-6.4 kHz, so an extrapolation that no read source covers (`docs/references/CONFORMANCE.md`). | [Geometry](scenarios/fls_120k_cluttered_seabed.png) · [3-D](figures/scenes/fls_120k_cluttered_seabed_3d.png) · [Page](figures/scenes/fls_120k_cluttered_seabed.png) · [WebGL](figures/scenes/fls_120k_cluttered_seabed.html) · [Gallery](figures/fls_120k_cluttered_seabed.png) |
| `fls_120k_rough_surface` | Gallery. A wind sea of wave facets at 10 m/s, boat with wake, kayak, buoy. | [Geometry](scenarios/fls_120k_rough_surface.png) · [3-D](figures/scenes/fls_120k_rough_surface_3d.png) · [Page](figures/scenes/fls_120k_rough_surface.png) · [WebGL](figures/scenes/fls_120k_rough_surface.html) · [Gallery](figures/fls_120k_rough_surface.png) |
| `fls_170k_traffic` | Gallery. Three boats: closing, crossing, at anchor. Its thinned test form carries the loosened anchored-boat limit (D-121). Its surface reverberation is Chapman-Harris at 170 kHz: fitted at 0.4-6.4 kHz, so an extrapolation that no read source covers (`docs/references/CONFORMANCE.md`). | [Geometry](scenarios/fls_170k_traffic.png) · [3-D](figures/scenes/fls_170k_traffic_3d.png) · [Page](figures/scenes/fls_170k_traffic.png) · [WebGL](figures/scenes/fls_170k_traffic.html) · [Gallery](figures/fls_170k_traffic.png) |
| `fls_170k_traffic_realenv` | Realistic-environment twin of `fls_170k_traffic` (sonar-umqd; a new file, the base unchanged): winter mixed water (ours, 1488.0 to 1489.0 m/s), a bed shoaling 1 % ahead under bistatic bottom reverberation; `refracted`. | [Geometry](scenarios/fls_170k_traffic_realenv.png) · [3-D](figures/scenes/fls_170k_traffic_realenv_3d.png) · [Page](figures/scenes/fls_170k_traffic_realenv.png) · [WebGL](figures/scenes/fls_170k_traffic_realenv.html) |
| `fls_glints_on_sediment` | A smooth sphere and cylinder that glint, on a seabed whose scatterers follow the bottom scattering model. | [Geometry](scenarios/fls_glints_on_sediment.png) · [3-D](figures/scenes/fls_glints_on_sediment_3d.png) · [Page](figures/scenes/fls_glints_on_sediment.png) · [WebGL](figures/scenes/fls_glints_on_sediment.html) |
| `fls_highlight_target_aspect` | A five-highlight target crossing ahead while turning, strength against aspect from an illustrative table. | [Geometry](scenarios/fls_highlight_target_aspect.png) · [3-D](figures/scenes/fls_highlight_target_aspect_3d.png) · [Page](figures/scenes/fls_highlight_target_aspect.png) · [WebGL](figures/scenes/fls_highlight_target_aspect.html) |
| `fls_120k_quay_multipath` | The 120 kHz design along a quay wall over a bed sloping 5 degrees across the look direction (image sources off the wall and the tilted bed, `sonar-0nsi`): a moored sphere and its ghosts, a block on the bed; truth entries for the ghosts. | [Geometry](scenarios/fls_120k_quay_multipath.png) · [3-D](figures/scenes/fls_120k_quay_multipath_3d.png) · [Page](figures/scenes/fls_120k_quay_multipath.png) · [WebGL](figures/scenes/fls_120k_quay_multipath.html) |
| `fls_120k_sea_state_mine` | The 120 kHz Mills cross over a mesh mine on the bed in a sea of state 4 (image sources; `sonar-kvjc`): the coherent surface loss on the surface bounces, the mine per first-order leg pair and a moored buoy's shadow per leg, each on by default with its opt-out (`tests/python/test_equivalence_scenes.py`). | [Geometry](scenarios/fls_120k_sea_state_mine.png) · [3-D](figures/scenes/fls_120k_sea_state_mine_3d.png) · [Page](figures/scenes/fls_120k_sea_state_mine.png) · [WebGL](figures/scenes/fls_120k_sea_state_mine.html) |
| `pool_fls_p4_2v_walls` | The P4-2v in a 4 m pool lane whose side and far walls are mirrors (`sonar-0nsi`): ghost floats in the side walls; truth entries for them. | [Geometry](scenarios/pool_fls_p4_2v_walls.png) · [3-D](figures/scenes/pool_fls_p4_2v_walls_3d.png) · [Page](figures/scenes/pool_fls_p4_2v_walls.png) · [WebGL](figures/scenes/pool_fls_p4_2v_walls.html) |
| `fls_120k_mesh_shipwreck` | 3-D triangle-mesh showcase (D-303; `ours`). `fls_120k` (128 ch, 110–130 kHz, 3.75 cm range res, 0.83° beam) approaching an 18 m × 4.5 m × 3.0 m faceted `ship_hull` (`sbr_bounces: 2`, `cast_shadow: true`) and two proud `manta_mine`s from ~95 m down to ~56 m over 12 pings at 14 m altitude. CUDA (`a10g-large`, job `6b10aaf52568543f63de1ad7`): close-in peak +71.2 dB re sunlit seabed, 13 confirmed `LiveChain` tracks (`deploy/fls_120k.yaml`), 0 warnings. | [Geometry](scenarios/fls_120k_mesh_shipwreck.png) · [3-D](figures/scenes/fls_120k_mesh_shipwreck_3d.png) · [Page](figures/scenes/fls_120k_mesh_shipwreck.png) · [WebGL](figures/scenes/fls_120k_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/fls_120k_mesh_shipwreck.png) |
| `fls_330k_mesh_shipwreck` | 3-D triangle-mesh showcase (D-303; `ours`). `fls_330k` (128 ch, 315–345 kHz, 2.50 cm range res, 0.92° beam) approaching the 18 m faceted `ship_hull`, two proud `manta_mine`s, and a 90° `dihedral` corner reflector from ~65 m down to ~38 m over 12 pings at 10 m altitude. CUDA: close-in peak +76.8 dB, 10 confirmed `LiveChain` tracks (`deploy/fls_330k.yaml`), 0 warnings. | [Geometry](scenarios/fls_330k_mesh_shipwreck.png) · [3-D](figures/scenes/fls_330k_mesh_shipwreck_3d.png) · [Page](figures/scenes/fls_330k_mesh_shipwreck.png) · [WebGL](figures/scenes/fls_330k_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/fls_330k_mesh_shipwreck.png) |
| `fls_400k_mesh_shipwreck` | 3-D triangle-mesh showcase (D-303; `ours`). `fls_400k` (256 ch, 370–430 kHz, 1.25 cm range res, 0.43° beam; unconfirmed design values) approaching the 18 m faceted `ship_hull`, two proud `manta_mine`s, and a 3-bounce `trihedral` marker from ~50 m down to ~28 m over 12 pings at 8 m altitude. CUDA: close-in peak +83.3 dB, 92 confirmed `LiveChain` tracks (`deploy/fls_400k.yaml`), 0 warnings. | [Geometry](scenarios/fls_400k_mesh_shipwreck.png) · [3-D](figures/scenes/fls_400k_mesh_shipwreck_3d.png) · [Page](figures/scenes/fls_400k_mesh_shipwreck.png) · [WebGL](figures/scenes/fls_400k_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/fls_400k_mesh_shipwreck.png) |
| `fls_750k_mesh_harbour_hull` | 3-D triangle-mesh showcase (D-303; `ours`). `fls_750k` (64 ch, 650–850 kHz, 0.375 cm range res, 1.60° beam) approaching (~28 m down to ~16 m over 12 pings at 4 m altitude) a 14 m × 3.6 m × 2.2 m faceted `ship_hull` (`sbr_bounces: 2`, `cast_shadow: true`) beside a 90° `dihedral` harbour quay corner (`sbr_bounces: 2`) and two harbour pilings on harbour mud. CUDA: mid-approach peak +74.8 dB, close-in +57.4 dB, 39 confirmed `LiveChain` tracks (`deploy/fls_750k.yaml`), 0 warnings. | [Geometry](scenarios/fls_750k_mesh_harbour_hull.png) · [3-D](figures/scenes/fls_750k_mesh_harbour_hull_3d.png) · [Page](figures/scenes/fls_750k_mesh_harbour_hull.png) · [WebGL](figures/scenes/fls_750k_mesh_harbour_hull.html) · [Showcase](figures/mesh_showcase/fls_750k_mesh_harbour_hull.png) |
| `fls_170k_ship_wake_curtain` | Crossing surface vessel with a 3-D aerated microbubble `ShipWake` (`Hall 1989`, `Trevorrow et al. 1994`, `Medwin & Clay 1998`; D-308, `ours`): volumetric wake backscatter plus `60.6 dB` two-way acoustic wake-curtain attenuation on a target behind the wake while an unobstructed target is `0.00 dB` unchanged. | [Geometry](scenarios/fls_170k_ship_wake_curtain.png) · [3-D](figures/scenes/fls_170k_ship_wake_curtain_3d.png) · [Page](figures/scenes/fls_170k_ship_wake_curtain.png) · [WebGL](figures/scenes/fls_170k_ship_wake_curtain.html) |
| `fls_330k_3d_avoidance` | Steerable-elevation 3-D FLS (`fls_330k_3d`, `16 × 64` = `1024 ch`, `2.20 mm` pitch; D-304, `sonar-m1r`, `ours`): disambiguates co-bearing (`0°`), equal-slant-range (`~45 m`) `surface`, `midwater`, and `seabed` obstacles while removing `+h^2/2R` slant-range bias. | [Geometry](scenarios/fls_330k_3d_avoidance.png) · [3-D](figures/scenes/fls_330k_3d_avoidance_3d.png) · [Page](figures/scenes/fls_330k_3d_avoidance.png) · [WebGL](figures/scenes/fls_330k_3d_avoidance.html) |
| `fls_120k_thermocline` | 120 kHz FLS at 24 m in the base of an illustrative thermocline (ours; `sonar-xp9i`): spheres below it, above it and at its own depth in the shadow zone beyond 183 m (no direct path; Bellhop agrees); curved paths by the `refracted` tier (both simulator engines). | [Geometry](scenarios/fls_120k_thermocline.png) · [3-D](figures/scenes/fls_120k_thermocline_3d.png) · [Page](figures/scenes/fls_120k_thermocline.png) · [WebGL](figures/scenes/fls_120k_thermocline.html) |
| `fls_120k_thermocline_iso` | Isovelocity twin of `fls_120k_thermocline` (the speed at its sonar everywhere). | [Geometry](scenarios/fls_120k_thermocline_iso.png) · [3-D](figures/scenes/fls_120k_thermocline_iso_3d.png) · [Page](figures/scenes/fls_120k_thermocline_iso.png) · [WebGL](figures/scenes/fls_120k_thermocline_iso.html) |
| `fls_120k_thermocline_mesh` | The thermocline water with a Manta-shaped mine on the bed and a drifting box (Kirchhoff PO, 2-bounce SBR, MeshBVH shadows on the bed walked along the curved paths; `sonar-xp9i`). | [Geometry](scenarios/fls_120k_thermocline_mesh.png) · [3-D](figures/scenes/fls_120k_thermocline_mesh_3d.png) · [Page](figures/scenes/fls_120k_thermocline_mesh.png) · [WebGL](figures/scenes/fls_120k_thermocline_mesh.html) |
| `fls_120k_thermocline_mesh_iso` | Isovelocity twin of `fls_120k_thermocline_mesh`. | [Geometry](scenarios/fls_120k_thermocline_mesh_iso.png) · [3-D](figures/scenes/fls_120k_thermocline_mesh_iso_3d.png) · [Page](figures/scenes/fls_120k_thermocline_mesh_iso.png) · [WebGL](figures/scenes/fls_120k_thermocline_mesh_iso.html) |
| `fls_120k_thermocline_obj` | The thermocline water with a mesh read from a Wavefront file, `configs/meshes/finned_cylinder.obj` (1464 triangles, ours; the loader reads vertices and faces only), hanging at 40 m, its shadow on the bed (`sonar-xp9i`; the owner's addition). | [Geometry](scenarios/fls_120k_thermocline_obj.png) · [3-D](figures/scenes/fls_120k_thermocline_obj_3d.png) · [Page](figures/scenes/fls_120k_thermocline_obj.png) · [WebGL](figures/scenes/fls_120k_thermocline_obj.html) |
| `fls_120k_thermocline_obj_iso` | Isovelocity twin of `fls_120k_thermocline_obj`. | [Geometry](scenarios/fls_120k_thermocline_obj_iso.png) · [3-D](figures/scenes/fls_120k_thermocline_obj_iso_3d.png) · [Page](figures/scenes/fls_120k_thermocline_obj_iso.png) · [WebGL](figures/scenes/fls_120k_thermocline_obj_iso.html) |
| `fls_330k_3d_thermocline` | The 16 × 64 elevation-measuring FLS (`fls_330k_3d`) at 24 m in the base of `fls_120k_thermocline`'s illustrative thermocline (ours; `sonar-cto5`): spheres below it (45 m, 100 m ahead), above it (8 m, 80 m) and in it (21 m, 110 m); curved paths by the `refracted` tier. With elevation measured, the imaging correction needs no assumed depth (`docs/tasks/FLS_REFRACTION.md`). | [Geometry](scenarios/fls_330k_3d_thermocline.png) · [3-D](figures/scenes/fls_330k_3d_thermocline_3d.png) · [Page](figures/scenes/fls_330k_3d_thermocline.png) · [WebGL](figures/scenes/fls_330k_3d_thermocline.html) |
| `fls_330k_3d_thermocline_iso` | Isovelocity twin of `fls_330k_3d_thermocline` (the speed at its sonar everywhere). | [Geometry](scenarios/fls_330k_3d_thermocline_iso.png) · [3-D](figures/scenes/fls_330k_3d_thermocline_iso_3d.png) · [Page](figures/scenes/fls_330k_3d_thermocline_iso.png) · [WebGL](figures/scenes/fls_330k_3d_thermocline_iso.html) |
| `fls_120k_transit_line` | Line-array twin of `fls_120k_transit` on `fls_120k` (`sonar-v3at`): the scenes moved to the Mills cross `fls_120k_cross`, whose default beam makes the same records; this twin keeps the comparison runnable. | [Geometry](scenarios/fls_120k_transit_line.png) · [3-D](figures/scenes/fls_120k_transit_line_3d.png) · [Page](figures/scenes/fls_120k_transit_line.png) · [WebGL](figures/scenes/fls_120k_transit_line.html) |
| `fls_120k_cluttered_seabed_line` | Line-array twin of `fls_120k_cluttered_seabed` (`sonar-v3at`). | [Geometry](scenarios/fls_120k_cluttered_seabed_line.png) · [3-D](figures/scenes/fls_120k_cluttered_seabed_line_3d.png) · [Page](figures/scenes/fls_120k_cluttered_seabed_line.png) · [WebGL](figures/scenes/fls_120k_cluttered_seabed_line.html) |
| `fls_120k_thermocline_line` | Line-array twin of `fls_120k_thermocline` (`sonar-v3at`). | [Geometry](scenarios/fls_120k_thermocline_line.png) · [3-D](figures/scenes/fls_120k_thermocline_line_3d.png) · [Page](figures/scenes/fls_120k_thermocline_line.png) · [WebGL](figures/scenes/fls_120k_thermocline_line.html) |
| `fls_120k_cross_narrow_avoidance` | Narrow mode of the Mills cross (`sonar-v3at`, opt-in): `fls_120k_cross`'s whole transmit line, 5°, steered −7.5, −2.5, +2.5, +7.5° over four pings; three obstacles 0.2 m apart in slant range at 7.5° up, level and 7.5° down; `recon/mills_cross.py` measures each one's elevation (`EXAMPLES.md` example 3a). | [Geometry](scenarios/fls_120k_cross_narrow_avoidance.png) · [3-D](figures/scenes/fls_120k_cross_narrow_avoidance_3d.png) · [Page](figures/scenes/fls_120k_cross_narrow_avoidance.png) · [WebGL](figures/scenes/fls_120k_cross_narrow_avoidance.html) |
| `fls_120k_cross_narrow_thermocline` | Narrow mode on the thermocline scene: one steer cycle; the measured elevation supplies the profile correction's depth (`tools/fls_refraction_study.py narrow`). | [Geometry](scenarios/fls_120k_cross_narrow_thermocline.png) · [3-D](figures/scenes/fls_120k_cross_narrow_thermocline_3d.png) · [Page](figures/scenes/fls_120k_cross_narrow_thermocline.png) · [WebGL](figures/scenes/fls_120k_cross_narrow_thermocline.html) |
| `fls_120k_cross_narrow_thermocline_iso` | Isovelocity twin of `fls_120k_cross_narrow_thermocline`. | [Geometry](scenarios/fls_120k_cross_narrow_thermocline_iso.png) · [3-D](figures/scenes/fls_120k_cross_narrow_thermocline_iso_3d.png) · [Page](figures/scenes/fls_120k_cross_narrow_thermocline_iso.png) · [WebGL](figures/scenes/fls_120k_cross_narrow_thermocline_iso.html) |
| `fls_120k_thermocline_terrace` | `fls_120k_thermocline` over a terraced bed (sonar-mrjd; `base:` the scene): a scarp rising to a terrace at 46 m by 130 m, then a step down to 52 m (ILLUSTRATIVE, ours); the `refracted` tier's curved paths reflect from a bed that is not level (N x 2-D sections, `sim/refraction_bed.py`). | [Geometry](scenarios/fls_120k_thermocline_terrace.png) · [3-D](figures/scenes/fls_120k_thermocline_terrace_3d.png) · [Page](figures/scenes/fls_120k_thermocline_terrace.png) · [WebGL](figures/scenes/fls_120k_thermocline_terrace.html) |

### Synthetic aperture sonar and buried objects

| Scenario | What it is | Views |
| --- | --- | --- |
| `wreck_sas` | Gallery. Stripmap past a 3 m box with sway and heave that navigation does not report; motion estimation. | [Geometry](scenarios/wreck_sas.png) · [3-D](figures/scenes/wreck_sas_3d.png) · [Page](figures/scenes/wreck_sas.png) · [WebGL](figures/scenes/wreck_sas.html) · [Gallery](figures/wreck_sas.png) |
| `minefield_sas` | Gallery. Rippled sand, two 2 m cylinders, a sphere, rocks; unknown motion. | [Geometry](scenarios/minefield_sas.png) · [3-D](figures/scenes/minefield_sas_3d.png) · [Page](figures/scenes/minefield_sas.png) · [WebGL](figures/scenes/minefield_sas.html) · [Gallery](figures/minefield_sas.png) |
| `sas_minsas_survey` | Gallery. The MINSAS-class design, two opposite legs over a wreck, a cable, rocks and a calibration cube. | [Geometry](scenarios/sas_minsas_survey.png) · [3-D](figures/scenes/sas_minsas_survey_3d.png) · [Page](figures/scenes/sas_minsas_survey.png) · [WebGL](figures/scenes/sas_minsas_survey.html) · [Gallery](figures/sas_minsas_survey.png) |
| `sas_minsas_boulder_field` | Gallery. 45 boulders of 15 to 90 cm radius on sand. | [Geometry](scenarios/sas_minsas_boulder_field.png) · [3-D](figures/scenes/sas_minsas_boulder_field_3d.png) · [Page](figures/scenes/sas_minsas_boulder_field.png) · [WebGL](figures/scenes/sas_minsas_boulder_field.html) · [Gallery](figures/sas_minsas_boulder_field.png) |
| `sas_minsas_rocky_ripples` | Gallery. Rippled sand, a rock outcrop, stones, a cable. | [Geometry](scenarios/sas_minsas_rocky_ripples.png) · [3-D](figures/scenes/sas_minsas_rocky_ripples_3d.png) · [Page](figures/scenes/sas_minsas_rocky_ripples.png) · [WebGL](figures/scenes/sas_minsas_rocky_ripples.html) · [Gallery](figures/sas_minsas_rocky_ripples.png) |
| `sas_minsas_speckle` | Gallery. A seabed of 5000 scatterers per square metre (2.6 per resolution cell). | [Geometry](scenarios/sas_minsas_speckle.png) · [3-D](figures/scenes/sas_minsas_speckle_3d.png) · [Page](figures/scenes/sas_minsas_speckle.png) · [WebGL](figures/scenes/sas_minsas_speckle.html) · [Gallery](figures/sas_minsas_speckle.png) |
| `rail_objects` | Gallery. Rail SAS in the pool: ball, pipe, brick, pebbles on the floor. | [Geometry](scenarios/rail_objects.png) · [3-D](figures/scenes/rail_objects_3d.png) · [Page](figures/scenes/rail_objects.png) · [WebGL](figures/scenes/rail_objects.html) · [Gallery](figures/rail_objects.png) |
| `rail_cylinder_glint` | A smooth rigid rod parallel to the rail, a specular target seen as one glint per ping. | [Geometry](scenarios/rail_cylinder_glint.png) · [3-D](figures/scenes/rail_cylinder_glint_3d.png) · [Page](figures/scenes/rail_cylinder_glint.png) · [WebGL](figures/scenes/rail_cylinder_glint.html) |
| `buried_cylinder` | 3D near-field imaging of one cylinder 0.3 m below a flat sediment interface, with refraction. | [Geometry](scenarios/buried_cylinder.png) · [3-D](figures/scenes/buried_cylinder_3d.png) · [Page](figures/scenes/buried_cylinder.png) · [WebGL](figures/scenes/buried_cylinder.html) |
| `buried_objects` | Gallery. A buried cylinder and sphere under a rough interface with sediment clutter. | [Geometry](scenarios/buried_objects.png) · [3-D](figures/scenes/buried_objects_3d.png) · [Page](figures/scenes/buried_objects.png) · [WebGL](figures/scenes/buried_objects.html) · [Gallery](figures/buried_objects.png) |
| `sas_auv_multipath` | Stripmap SAS 15 m above a flat bed of medium sand under a flat surface (image sources, energy rule; `sonar-0nsi`): point targets 1, 3 and 8 m above the bed, a sphere on it, a Lambert seabed; truth entries for the multipath copies. | [Geometry](scenarios/sas_auv_multipath.png) · [3-D](figures/scenes/sas_auv_multipath_3d.png) · [Page](figures/scenes/sas_auv_multipath.png) · [WebGL](figures/scenes/sas_auv_multipath.html) |
| `sas_auv_multipath_realenv` | Realistic-environment twin of `sas_auv_multipath` (sonar-umqd; a new file, the base unchanged): late-summer thermocline between the sonar and the bed (ours), the scatterer seabed on a 1 degree across-track slope; `refracted`. | [Geometry](scenarios/sas_auv_multipath_realenv.png) · [3-D](figures/scenes/sas_auv_multipath_realenv_3d.png) · [Page](figures/scenes/sas_auv_multipath_realenv.png) · [WebGL](figures/scenes/sas_auv_multipath_realenv.html) |
| `sas_auv_multipath_free` | The same in free field (`base: sas_auv_multipath`), for the difference. | [Geometry](scenarios/sas_auv_multipath_free.png) · [3-D](figures/scenes/sas_auv_multipath_free_3d.png) · [Page](figures/scenes/sas_auv_multipath_free.png) · [WebGL](figures/scenes/sas_auv_multipath_free.html) |
| `sas_auv_mesh_multipath` | A mesh mine on the bed under the multipath SAS of `sas_auv_multipath` (`sonar-kvjc`): its bed- and surface-bounce echoes take their own aspect and shadow; sea state 3 on the surface paths. 7 pings (`sas_minsas120` since D-411; 12 before). | [Geometry](scenarios/sas_auv_mesh_multipath.png) · [3-D](figures/scenes/sas_auv_mesh_multipath_3d.png) · [Page](figures/scenes/sas_auv_mesh_multipath.png) · [WebGL](figures/scenes/sas_auv_mesh_multipath.html) |
| `sas_auv_mesh_multipath_realenv` | Realistic-environment twin of `sas_auv_mesh_multipath` (sonar-umqd; a new file, the base unchanged): winter mixed water (ours, 1488.0 to 1488.4 m/s), bed flat (nothing in the scene for relief to act on); `refracted`. | [Geometry](scenarios/sas_auv_mesh_multipath_realenv.png) · [3-D](figures/scenes/sas_auv_mesh_multipath_realenv_3d.png) · [Page](figures/scenes/sas_auv_mesh_multipath_realenv.png) · [WebGL](figures/scenes/sas_auv_mesh_multipath_realenv.html) |
| `sas_minsas_mesh_shipwreck` | 3-D triangle-mesh showcase (D-303; `ours`). Stripmap SAS pass (`sas_minsas120`, 330 kHz, 40 kHz BW, ~2.1 × 1.9 cm resolution, 64 pings) past an 18 m × 4.5 m × 3.0 m faceted `ship_hull` (`sbr_bounces: 2`, `cast_shadow: true`), two proud `manta_mine`s (`sbr_bounces: 2`), and a 16 cm 3-bounce `trihedral` corner (`sbr_bounces: 3`) on a 300 pt/m² seabed. CUDA (`a10g-large`, job `6b10aaf52568543f63de1ad7`, 1.50 cm px): wreck peak +83.7 dB, shadow median −17.2 dB re sunlit seabed (0.66 s CUDA backprojection). | [Geometry](scenarios/sas_minsas_mesh_shipwreck.png) · [3-D](figures/scenes/sas_minsas_mesh_shipwreck_3d.png) · [Page](figures/scenes/sas_minsas_mesh_shipwreck.png) · [WebGL](figures/scenes/sas_minsas_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/sas_minsas_mesh_shipwreck.png) |
| `sas_uhf_mesh_shipwreck` | 3-D triangle-mesh showcase (D-303; `ours`). Sub-centimetre stripmap SAS pass (`sas_uhf_600k`, 600 kHz, 100 kHz BW, 1.0 × 0.75 cm resolution, 64 pings; unconfirmed design values) over the identical shipwreck, proud `manta_mine`s, and 3-bounce `trihedral` corner on a 420 pt/m² seabed for 1-to-1 comparison with `sas_minsas_mesh_shipwreck`. CUDA (0.75 cm px, 14.8M pixels): wreck peak +100.9 dB, shadow median −5.8 dB re sunlit seabed (3.91 s CUDA backprojection). | [Geometry](scenarios/sas_uhf_mesh_shipwreck.png) · [3-D](figures/scenes/sas_uhf_mesh_shipwreck_3d.png) · [Page](figures/scenes/sas_uhf_mesh_shipwreck.png) · [WebGL](figures/scenes/sas_uhf_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/sas_uhf_mesh_shipwreck.png) |
| `sas_auv_thermocline` | Stripmap SAS at 10 m over an illustrative thermocline (12-18 m, -10 m/s; ours) to points 1 m and 3 m above a medium-sand bed (`sonar-xp9i`, D-332): the focus SAS loses when one sound speed is assumed; `refracted` tier. | [Geometry](scenarios/sas_auv_thermocline.png) · [3-D](figures/scenes/sas_auv_thermocline_3d.png) · [Page](figures/scenes/sas_auv_thermocline.png) · [WebGL](figures/scenes/sas_auv_thermocline.html) |
| `sas_auv_thermocline_iso` | Isovelocity twin of `sas_auv_thermocline` (1505.1 m/s, the speed at the sonar, everywhere). | [Geometry](scenarios/sas_auv_thermocline_iso.png) · [3-D](figures/scenes/sas_auv_thermocline_iso_3d.png) · [Page](figures/scenes/sas_auv_thermocline_iso.png) · [WebGL](figures/scenes/sas_auv_thermocline_iso.html) |

### Flank array (32 hydrophones, 6 to 10 kHz)

| Scenario | What it is | Views |
| --- | --- | --- |
| `flank_target_1km`, `flank_target_5km`, `flank_target_10km` | One target in noise in shallow water at each range; the link-budget cases. Needs Bellhop. | `flank_target_1km`: [Geometry](scenarios/flank_target_1km.png) · [3-D](figures/scenes/flank_target_1km_3d.png) · [Page](figures/scenes/flank_target_1km.png) · [WebGL](figures/scenes/flank_target_1km.html)<br>`flank_target_5km`: [Geometry](scenarios/flank_target_5km.png) · [3-D](figures/scenes/flank_target_5km_3d.png) · [Page](figures/scenes/flank_target_5km.png) · [WebGL](figures/scenes/flank_target_5km.html)<br>`flank_target_10km`: [Geometry](scenarios/flank_target_10km.png) · [3-D](figures/scenes/flank_target_10km_3d.png) · [Page](figures/scenes/flank_target_10km.png) · [WebGL](figures/scenes/flank_target_10km.html) |
| `flank_target_1km_realenv` | Realistic-environment twin of `flank_target_1km` (sonar-umqd; a new file, the base unchanged): late-summer shelf thermocline (ours, downward refracting), a 12 m sand bank across the line of sight at 600 m, N x 2-D paths and bistatic reverberation over it; `eigenray`. | [Geometry](scenarios/flank_target_1km_realenv.png) · [3-D](figures/scenes/flank_target_1km_realenv_3d.png) · [Page](figures/scenes/flank_target_1km_realenv.png) · [WebGL](figures/scenes/flank_target_1km_realenv.html) |
| `flank_target_5km_realenv` | Realistic-environment twin of `flank_target_5km` (sonar-umqd; a new file, the base unchanged): the same summer water, a 15 m sand bank at 2.5 km, N x 2-D paths and bistatic reverberation over it; `eigenray`. | [Geometry](scenarios/flank_target_5km_realenv.png) · [3-D](figures/scenes/flank_target_5km_realenv_3d.png) · [Page](figures/scenes/flank_target_5km_realenv.png) · [WebGL](figures/scenes/flank_target_5km_realenv.html) |
| `flank_seamount_3d` | ILLUSTRATIVE (unconfirmed relief). The flank array over a 180 m seamount in 200 m of water, a target 4 km out over its flank, at the opt-in `eigenray3d` tier (Bellhop3D: needs `GPUSONAR_BELLHOP3D`; about 4 minutes on the CPU: four Bellhop3D runs of about a minute, arrival files under 1 kB). One `bathymetry` for the whole scenario. No reverberation (the 3-D provider would need a receiver per cell). Not in the gallery. | [Geometry](scenarios/flank_seamount_3d.png) · [3-D](figures/scenes/flank_seamount_3d_3d.png) · [Page](figures/scenes/flank_seamount_3d.png) · [WebGL](figures/scenes/flank_seamount_3d.html) |
| `flank_seamount_3d_opening`, `flank_seamount_3d_opening_nx2d` | ILLUSTRATIVE (`sonar-d7sw`). The same seamount, a target opening along the flank bearing from 1.5 to 6 km over four pings, at `eigenray3d` and its N × 2-D twin at `eigenray` (the bearing's profile). Behind the flank the 3-D field is 4.0 and 2.3 dB below N × 2-D. About 6.5 min (3-D) and 40 s (twin) on the CPU. Section "Flank array over 3-D relief". | `flank_seamount_3d_opening`: [Geometry](scenarios/flank_seamount_3d_opening.png) · [3-D](figures/scenes/flank_seamount_3d_opening_3d.png) · [Page](figures/scenes/flank_seamount_3d_opening.png) · [WebGL](figures/scenes/flank_seamount_3d_opening.html)<br>`flank_seamount_3d_opening_nx2d`: [Geometry](scenarios/flank_seamount_3d_opening_nx2d.png) · [3-D](figures/scenes/flank_seamount_3d_opening_nx2d_3d.png) · [Page](figures/scenes/flank_seamount_3d_opening_nx2d.png) · [WebGL](figures/scenes/flank_seamount_3d_opening_nx2d.html) |
| `flank_level_3d`, `flank_bank_3d`, `flank_level_nx2d` | ILLUSTRATIVE (`sonar-d7sw`). Three targets at 5 km over a level 100 m bed (control: the tiers agree within 0.003 dB) and over a bed sloping 1° across the look (arrivals 0.4° up-slope, no level change), and their level-bed `eigenray` twin. About 3 and 7 min (3-D), 2 min (twin). | `flank_level_3d`: [Geometry](scenarios/flank_level_3d.png) · [3-D](figures/scenes/flank_level_3d_3d.png) · [Page](figures/scenes/flank_level_3d.png) · [WebGL](figures/scenes/flank_level_3d.html)<br>`flank_bank_3d`: [Geometry](scenarios/flank_bank_3d.png) · [3-D](figures/scenes/flank_bank_3d_3d.png) · [Page](figures/scenes/flank_bank_3d.png) · [WebGL](figures/scenes/flank_bank_3d.html)<br>`flank_level_nx2d`: [Geometry](scenarios/flank_level_nx2d.png) · [3-D](figures/scenes/flank_level_nx2d_3d.png) · [Page](figures/scenes/flank_level_nx2d.png) · [WebGL](figures/scenes/flank_level_nx2d.html) |
| `flank_ridge_3d`, `flank_ridge_nx2d` | ILLUSTRATIVE (`sonar-d7sw`). A sill crossing the bearing at 45° (`bathymetry.ridge`), a target 5 km behind it: 3-D adds −0.2 dB; the twin is 1.9 dB louder for its own reasons. About 5 min (3-D), 1 min (twin). | `flank_ridge_3d`: [Geometry](scenarios/flank_ridge_3d.png) · [3-D](figures/scenes/flank_ridge_3d_3d.png) · [Page](figures/scenes/flank_ridge_3d.png) · [WebGL](figures/scenes/flank_ridge_3d.html)<br>`flank_ridge_nx2d`: [Geometry](scenarios/flank_ridge_nx2d.png) · [3-D](figures/scenes/flank_ridge_nx2d_3d.png) · [Page](figures/scenes/flank_ridge_nx2d.png) · [WebGL](figures/scenes/flank_ridge_nx2d.html) |
| `flank_canyon_3d`, `flank_canyon_nx2d` | ILLUSTRATIVE (`sonar-d7sw`). A canyon along the look direction (a trough, `bathymetry.ridge` with negative height), a target 5 km down its axis: 3-D is 6.2 dB louder one-way than N × 2-D; the cross-slope warning does not flag it. About 4.5 min (3-D), 25 s (twin). | `flank_canyon_3d`: [Geometry](scenarios/flank_canyon_3d.png) · [3-D](figures/scenes/flank_canyon_3d_3d.png) · [Page](figures/scenes/flank_canyon_3d.png) · [WebGL](figures/scenes/flank_canyon_3d.html)<br>`flank_canyon_nx2d`: [Geometry](scenarios/flank_canyon_nx2d.png) · [3-D](figures/scenes/flank_canyon_nx2d_3d.png) · [Page](figures/scenes/flank_canyon_nx2d.png) · [WebGL](figures/scenes/flank_canyon_nx2d.html) |
| `flank_patrol` | Gallery. Six pings 12 s apart in 100 m of water: a 56 m target crossing near 3 km, a small vehicle near 2.2 km (−3 dB: below the scene's reverberation, never detected, left as a hard target on purpose, D-198), a wreck. Needs Bellhop. | [Geometry](scenarios/flank_patrol.png) · [3-D](figures/scenes/flank_patrol_3d.png) · [Page](figures/scenes/flank_patrol.png) · [WebGL](figures/scenes/flank_patrol.html) · [Gallery](figures/flank_patrol.png) |
| `flank_elastic_layered_bottom` | The flank line over an inline bottom that is elastic and layered on the Bellhop tier (`sonar-kvjc`): the whole inline bottom reaches Bellhop (shear column and `.brc`); before, only speed, density and attenuation did. 1 ping. | [Geometry](scenarios/flank_elastic_layered_bottom.png) · [3-D](figures/scenes/flank_elastic_layered_bottom_3d.png) · [Page](figures/scenes/flank_elastic_layered_bottom.png) · [WebGL](figures/scenes/flank_elastic_layered_bottom.html) |
| `flank_patrol_doppler` | `flank_patrol` with a Doppler-resolving ping (`docs/tasks/DOPPLER.md` option C, package D2): a 1 s Hann tone at 8 kHz, then the 6-10 kHz sweep, back to back (a 2 s ping); `flank_patrol`'s energy, half to each segment (`energy_share`), so the sweep has 3 dB less; the peak 1.1 dB higher (201.1 dB rms derived from `source_energy_db`). Everything unconfirmed about the transmitter waits on the owner (DOPPLER.md section 5, questions 1 to 3; the file's header). Measured (`tools/doppler_study.py`, two pings; ours): the small vehicle's tone with a Doppler bank 10.9 dB over its background (ceiling 36.3), the sweep at zero Doppler 6.4 dB (`flank_patrol`'s 7.0): the sweep's reverberation fills the tone's Doppler cells, so the tone gains 4.5 dB, not the 33 dB of a tone alone (DOPPLER.md, "D2 done"). Not in the gallery. Needs Bellhop. | [Geometry](scenarios/flank_patrol_doppler.png) · [3-D](figures/scenes/flank_patrol_doppler_3d.png) · [Page](figures/scenes/flank_patrol_doppler.png) · [WebGL](figures/scenes/flank_patrol_doppler.html) |
| `flank_patrol_doppler_underway` | The same with the platform at 1.5 m/s along the array (the baseline's under-way case: the bottom's ridge on the small vehicle's beam at −0.62 m/s). Measured: tone with the bank 7.8 / 36.8 dB, sweep 7.3 dB (the same cause). Not in the gallery. Needs Bellhop. | [Geometry](scenarios/flank_patrol_doppler_underway.png) · [3-D](figures/scenes/flank_patrol_doppler_underway_3d.png) · [Page](figures/scenes/flank_patrol_doppler_underway.png) · [WebGL](figures/scenes/flank_patrol_doppler_underway.html) |
| `flank_patrol_doppler_tone` | `flank_patrol_doppler` with the tone at 10.5 kHz, above the 6-10 kHz sweep (D3; D2's control as a scene: the tone there reached 37.7 dB over its background where the tone at 8 kHz gave 10.9 dB). For the live chain's tone path (`chain.doppler.tone`). Its simulation exceeded 4 h on a CPU (`docs/tasks/DOPPLER.md` D3.1); measured through the chain on an L4 in the `doppler` GPU job (D-241, job 6b08c9d86c5d61fff187b793, 6 pings; ours): **with the tone path off the chain is blind** (0 of 6 pings for all three targets, 26 false detections on 4 target-free pings); with it on small vehicle 6 of 6 (rate 1.964 to 1.997 against 1.996 m/s), submarine 6 of 6, wreck 6 of 6 by the sweep, 1 false detection on those pings at the default budget. Not in the gallery. Needs Bellhop. | [Geometry](scenarios/flank_patrol_doppler_tone.png) · [3-D](figures/scenes/flank_patrol_doppler_tone_3d.png) · [Page](figures/scenes/flank_patrol_doppler_tone.png) · [WebGL](figures/scenes/flank_patrol_doppler_tone.html) |
| `flank_sst_shallow` | A target at 1 km in 100 m of water with time-spread bounce paths, sediment and surface reverberation and a volume layer; placeholders throughout. | [Geometry](scenarios/flank_sst_shallow.png) · [3-D](figures/scenes/flank_sst_shallow_3d.png) · [Page](figures/scenes/flank_sst_shallow.png) · [WebGL](figures/scenes/flank_sst_shallow.html) |
| `flank_sst_spread` | The same channel with angle spreading, Doppler spreading within the pulse and convolved multi-bounce tails. | [Geometry](scenarios/flank_sst_spread.png) · [3-D](figures/scenes/flank_sst_spread_3d.png) · [Page](figures/scenes/flank_sst_spread.png) · [WebGL](figures/scenes/flank_sst_spread.html) |
| `flank_patrol_wind` | Wind twin of `flank_patrol` (sonar-h8wx): the 3 km patrol in 100 m with the site's wind on its surface bounces (the most surface-bounce loss of the 100 m scenes); the base stays the flat-surface control. | [Geometry](scenarios/flank_patrol_wind.png) · [3-D](figures/scenes/flank_patrol_wind_3d.png) · [Page](figures/scenes/flank_patrol_wind.png) · [WebGL](figures/scenes/flank_patrol_wind.html) |
| `flank_seamount_3d_own3d` | ILLUSTRATIVE relief: `flank_seamount_3d` with the eigenrays from our own clean-room 3-D tracer (`propagation.paths: own3d`, sonar-0r95, opt-in) in place of Bellhop3D; the target's one-way level differs from Bellhop3D's by -0.16 dB (`docs/tasks/OWN_RAYS_3D.md` section 5.1). | [Geometry](scenarios/flank_seamount_3d_own3d.png) · [3-D](figures/scenes/flank_seamount_3d_own3d_3d.png) · [Page](figures/scenes/flank_seamount_3d_own3d.png) · [WebGL](figures/scenes/flank_seamount_3d_own3d.html) |

### Validation against TR 0702

| Scenario | What it is | Views |
| --- | --- | --- |
| `sst_pursuit` | The report's "Pursuit" example as far as it is described: a vehicle at 20 m/s chasing a three-highlight target; our own parameters. | [Geometry](scenarios/sst_pursuit.png) · [3-D](figures/scenes/sst_pursuit_3d.png) · [Page](figures/scenes/sst_pursuit.png) · [WebGL](figures/scenes/sst_pursuit.html) · [Gallery](figures/sst_pursuit.png) |
| `sst_asiaex` | The report's forward-scatter example: a 3 ms pulse at 8 kHz over about 500 m, now by a one-way source (`sources:`), no longer a relay point. | [Geometry](scenarios/sst_asiaex.png) · [3-D](figures/scenes/sst_asiaex_3d.png) · [Page](figures/scenes/sst_asiaex.png) · [WebGL](figures/scenes/sst_asiaex.html) · [Gallery](figures/sst_asiaex.png) |
| `asiaex_dahl_2004` | Dahl (2004)'s 2001 ASIAEX layout as printed: source 25 m, a hydrophone at 52 m, 467 m, 105 m of water, 3 ms CW at 8 kHz (20 kHz by override), wind 7 m/s, rms wave height 0.3 m. Sound speed, sediment, ping interval are ours. Not a reproduction of the paper's coherence curves (vertical coherence an expected failure). | [Geometry](scenarios/asiaex_dahl_2004.png) · [3-D](figures/scenes/asiaex_dahl_2004_3d.png) · [Page](figures/scenes/asiaex_dahl_2004.png) · [WebGL](figures/scenes/asiaex_dahl_2004.html) |
| `asiaex_dahl_2004_realenv` | Realistic-environment twin of `asiaex_dahl_2004` (sonar-umqd; a new file, the base unchanged): a profile of our shape inside Dahl's Fig. 3a range, 1528 to 1521 m/s (read from figure), flat printed 105 m bed; `eigenray`. | [Geometry](scenarios/asiaex_dahl_2004_realenv.png) · [3-D](figures/scenes/asiaex_dahl_2004_realenv_3d.png) · [Page](figures/scenes/asiaex_dahl_2004_realenv.png) · [WebGL](figures/scenes/asiaex_dahl_2004_realenv.html) |
| `sst_echo_level` | One highlight of known strength with one bounce per leg: the compressed echo against the sonar equation. States `bottom_coefficient: 0.5`. | [Geometry](scenarios/sst_echo_level.png) · [3-D](figures/scenes/sst_echo_level_3d.png) · [Page](figures/scenes/sst_echo_level.png) · [WebGL](figures/scenes/sst_echo_level.html) |
| `sst_sediment_reverb` | Bottom reverberation from `medium_sand` against the integral of its scattering strength. | [Geometry](scenarios/sst_sediment_reverb.png) · [3-D](figures/scenes/sst_sediment_reverb_3d.png) · [Page](figures/scenes/sst_sediment_reverb.png) · [WebGL](figures/scenes/sst_sediment_reverb.html) |

### Flank boards at 27.5 kHz, and the first long-range design

| Scenario | What it is | Views |
| --- | --- | --- |
| `flank_trial_100m`, `flank_trial_1000m`, `flank_trial_2000m` | Eight hydrophones, 190 dB, a +10 dB target at each range in shallow water. Needs Bellhop. `flank_trial_1000m` is in the gallery. | `flank_trial_100m`: [Geometry](scenarios/flank_trial_100m.png) · [3-D](figures/scenes/flank_trial_100m_3d.png) · [Page](figures/scenes/flank_trial_100m.png) · [WebGL](figures/scenes/flank_trial_100m.html)<br>`flank_trial_1000m`: [Geometry](scenarios/flank_trial_1000m.png) · [3-D](figures/scenes/flank_trial_1000m_3d.png) · [Page](figures/scenes/flank_trial_1000m.png) · [WebGL](figures/scenes/flank_trial_1000m.html) · [Gallery](figures/flank_trial_1000m.png)<br>`flank_trial_2000m`: [Geometry](scenarios/flank_trial_2000m.png) · [3-D](figures/scenes/flank_trial_2000m_3d.png) · [Page](figures/scenes/flank_trial_2000m.png) · [WebGL](figures/scenes/flank_trial_2000m.html) |
| `flank_trial_1000m_realenv` | Realistic-environment twin of `flank_trial_1000m` (sonar-umqd; a new file, the base unchanged): winter mixed water (ours, 1481.8 to 1482.3 m/s), a bed shoaling from 30 to 26 m towards the target, N x 2-D paths and bistatic reverberation over it; `eigenray`. | [Geometry](scenarios/flank_trial_1000m_realenv.png) · [3-D](figures/scenes/flank_trial_1000m_realenv_3d.png) · [Page](figures/scenes/flank_trial_1000m_realenv.png) · [WebGL](figures/scenes/flank_trial_1000m_realenv.html) |
| `flank_far_mover` | Gallery. 32 hydrophones in the 6 to 10 kHz band against a ship-sized mover at 6 km, ownship at 1.5 m/s. Needs Bellhop. | [Geometry](scenarios/flank_far_mover.png) · [3-D](figures/scenes/flank_far_mover_3d.png) · [Page](figures/scenes/flank_far_mover.png) · [WebGL](figures/scenes/flank_far_mover.html) · [Gallery](figures/flank_far_mover.png) |
| `flank_far_mover_doppler` | `flank_far_mover` with the train of `flank_patrol_doppler` (8 kHz Hann tone, then the 6-10 kHz sweep; half the energy each; peak 1.0 dB higher). The baseline found noise, not reverberation, behind the ship here. Measured: tone with the bank 47.9 / 51.7 dB, sweep 24.1 / 24.2 dB (`flank_far_mover`'s 27.2 / 27.8: half the energy). Not in the gallery. Needs Bellhop. | [Geometry](scenarios/flank_far_mover_doppler.png) · [3-D](figures/scenes/flank_far_mover_doppler_3d.png) · [Page](figures/scenes/flank_far_mover_doppler.png) · [WebGL](figures/scenes/flank_far_mover_doppler.html) |

### The 12 km design (`flank_long_range`: 4 to 6 kHz, 197 dB, a 2 s hyperbolic sweep since D-262, 32 hydrophones a row; the deep-site scenes three rows)

| Scenario | What it is | Views |
| --- | --- | --- |
| `flank_12km` | Gallery. A ship-sized mover (+25 dB, a placeholder) at 12 km in 100 m of isovelocity water over sand; one row. Needs Bellhop. Keeps arrivals by energy: 64, the cap (1.4 % of arrival energy left out, as a one-ping run at the tree of D-181 warns; this row said 1.5 % before; D-137). | [Geometry](scenarios/flank_12km.png) · [3-D](figures/scenes/flank_12km_3d.png) · [Page](figures/scenes/flank_12km.png) · [WebGL](figures/scenes/flank_12km.html) · [Gallery](figures/flank_12km.png) |
| `flank_12km_gaussbeam` | New-physics twin (sonar-pygu) of `flank_12km`: geometric Gaussian beams in the own tracer (`own_construction: gaussian`); the target's level -0.16 dB, SNR -0.11 dB on a reduced run. Pages not drawn yet. | |
| `flank_12km_txpattern` | New-physics twin (sonar-pygu) of `flank_12km`: an illustrative source pattern on the eigenrays (`own_source_pattern`); the target's level -1.22 dB, SNR -0.62 dB on a reduced run. Pages not drawn yet. | |
| `flank_12km_2row` | The same with two stacked rows on the face (outer rows 1.5 m apart); the ship 4 m deep. Needs Bellhop. | [Geometry](scenarios/flank_12km_2row.png) · [3-D](figures/scenes/flank_12km_2row_3d.png) · [Page](figures/scenes/flank_12km_2row.png) · [WebGL](figures/scenes/flank_12km_2row.html) |
| `flank_12km_summer_profile_unmeasured` | `flank_12km_summer_profile` with `profile_known: false`: the same samples, a record without the profile, so the chain maps echo time to range with the one speed (the bias case; sonar-iiql). Pages are not drawn yet. | |
| `flank_12km_3row` | The same with three rows. Needs Bellhop. | [Geometry](scenarios/flank_12km_3row.png) · [3-D](figures/scenes/flank_12km_3row_3d.png) · [Page](figures/scenes/flank_12km_3row.png) · [WebGL](figures/scenes/flank_12km_3row.html) |
| `flank_12km_doppler` | `flank_12km` with a 1 s Hann tone at 5 kHz, then the 4-6 kHz sweep (half the energy each; peak 1.0 dB higher; the ping 2 s: twice the duty the 1 s sweep was sized for, an owner question; since D-262 the baseline's own pulse is 2 s too). The ship's radial speed is small (−0.50 m/s): the Doppler path is not expected to help, and the scene is there to show it. Measured: tone with the bank 33.2 / 28.8 dB, sweep 21.2 / 21.3 dB (`flank_12km`'s 24.0 / 24.6). Not in the gallery. Needs Bellhop. | [Geometry](scenarios/flank_12km_doppler.png) · [3-D](figures/scenes/flank_12km_doppler_3d.png) · [Page](figures/scenes/flank_12km_doppler.png) · [WebGL](figures/scenes/flank_12km_doppler.html) |
| `flank_12km_deep` | The trade study's noise-limited planning site `deep_no_bottom_return` (configs/builds/environments/illustrative.yaml) by name: no bottom, isovelocity, 5 m/s, no bubble law, with the planner's water (Ainslie-McColm at 12 C and 50 m). Image-source paths: direct and rough surface image only (no Bellhop). The three-row face (`flank_long_range_3row`) at 225 m, the own depth the depth plan recommends; `flank_12km_large_submerged`'s three hulls, a ship at +29 degrees (range rate -3.65 m/s) and a +25 dB point moving with the platform (range rate 0). Issue `sonar-rctz`; not in the gallery. Run through the chain only as `flank_12km_deep_sea_state_5` (next row), which states the bubble law. | [Geometry](scenarios/flank_12km_deep.png) · [3-D](figures/scenes/flank_12km_deep_3d.png) · [Page](figures/scenes/flank_12km_deep.png) · [WebGL](figures/scenes/flank_12km_deep.html) |
| `flank_12km_deep_sea_state_5` | The same at the planning site `deep_no_bottom_return_sea_state_5` (12.6 m/s, the apl_1994 bubble law at each surface bounce); sea states 3 and 4 by `--set environment.sea_state=N`. The check of the transmit table's noise-limited claims through the simulator and both chain engines: the baseline design (1 s, 197 dB, sea state 3, as it was then; since D-262 the 2 s hyperbolic sweep, below) and the sea-state-5 alternate (4 s, 200 dB; D-255); the `doppler` job's opt-in `deep12` sub-run (`docs/tasks/DOPPLER.md` "Deep site at 12 km"). **Measured** (D-260; NVIDIA L4, C++ chain and the Python chain on the baseline's case, one seed, 6 pings and 4 target-free pings a case; `docs/tasks/doppler_deep12_eval.json`; ours): **the baseline (1 s, 197 dB, linear, plain filter) at sea state 3 holds neither the closing nor the oblique hull nor the ship (0 of 6 pings each)**; the crossing hull 6 of 6 (+2.95 dB) and the point 6 of 6 (+3.41 dB against +2.79 predicted); the alternate (4 s, 200 dB) at sea state 5 holds neither hull with any filter (linear plain 0 / 0, with the bank 0 / 0, hyperbolic 2 / 0 of 6). The planner's margins hold for an unresolved, non-moving target: the hull's five highlights resolve in range and the detector tests 0.375 m and 2 m cells only (hull minus point -3.8 to -6.0 dB in the same case). Energy candidates measured: at sea state 3 hyperbolic 2 s at 197 dB holds every target on 6 of 6 (closing +1.28, oblique +0.73 dB, the oblique hull not tracked), hyperbolic 1 s at 200 dB and linear 2 s with the bank on 5 or 6 of 6; at sea state 4 the 2 s hyperbolic sweep does not hold the hulls; at sea state 5 only 4 s at 203 dB (oblique 4 of 6) and 8 s at 203 dB (6 of 6), no single listed projector. No false detection at the default budget on 72 target-free pings. The owner's decision that followed is D-256. **With the 2 s hyperbolic baseline from its own configuration** (D-262, job 6b0a8a7854072e8b716cb7a8): sea state 3 every target 6 of 6 (closing +1.28 dB, crossing +5.13, point +6.12, ship +6.26; the oblique hull +0.73 dB as `ss3_hfm2`: thin, one seed), sea state 4 the two hulls 0 of 6, sea state 5 nothing held; not yet merged into `doppler_deep12_eval.json` (`sonar-n8ho`). Not in the gallery. | [Geometry](scenarios/flank_12km_deep_sea_state_5.png) · [3-D](figures/scenes/flank_12km_deep_sea_state_5_3d.png) · [Page](figures/scenes/flank_12km_deep_sea_state_5.png) · [WebGL](figures/scenes/flank_12km_deep_sea_state_5.html) |
| `flank_12km_large_submerged` | `flank_12km`'s water, array, platform and seed with three `large_submerged` targets (the class the owner set the 12 km requirement for first, D-235) at its low +25 dB (five +18.01 dB highlights along a 100 m hull), 50 m deep: closing at 6 m/s bow-on (range rate −5.61 m/s), oblique at 2 m/s (−0.50, 0.50 m/s from its beam's own-motion ridge) and crossing at 2 m/s (on the ridge). The 1 s linear sweep, stated in its file since D-262 (the bank's scene). **With the 2 s hyperbolic baseline set** (D-262, job 6b0a8a7954072e8b716cb7aa, 6 pings): closing 9.84 dB, oblique 10.0, crossing 12.61, all 6 of 6 and tracked as movers (not yet in a committed JSON, `sonar-n8ho`). With the 1 s sweep: Measured (`docs/tasks/DOPPLER.md` "Large submerged at 12 km", both engines, 6 pings; ours): all three detected on 6 of 6 and tracked, margins 8.0 to 11.4 dB (3 to 6 dB under the planner's point target: the hull's highlights resolved in range); `combine: cfar` +0.6 to +0.9 dB. Regenerated on an L4 under D-251 (D-260): 7.99 / 9.22 / 11.38 dB; on alternating pings the closing hull **no longer tracked at the last ping** (was `uncertain`). **Why the same sweep holds the hull here and not at the deep site** (D-260): this shelf is reverberation-limited with margin to spare (energy buys 1 to 2.4 dB for four times the energy, D-247), so the 3 to 6 dB the resolved hull loses still leaves 8 dB or more; at the deep site at sea state 3 the point has only +3.4 dB. Not in the gallery. Needs Bellhop. | [Geometry](scenarios/flank_12km_large_submerged.png) · [3-D](figures/scenes/flank_12km_large_submerged_3d.png) · [Page](figures/scenes/flank_12km_large_submerged.png) · [WebGL](figures/scenes/flank_12km_large_submerged.html) |
| `flank_12km_large_submerged_tone` | The same with a 1 s Hann tone at 6.5 kHz (0.5 kHz above the 4-6 kHz sweep, the rule of `flank_patrol_doppler_tone`), then the sweep, in one 2 s ping; half the energy each. Measured on one ping only (58 min a ping to simulate on the CPU): the tone gives the closing and oblique targets' range rates within 0.06 m/s, not the crossing one's (in the notch); 4 false tone detections beyond ±32° through the array's grating lobes at 6.5 kHz. On an L4 (D-243, job 6b08f68754072e8b7168e9c6, 6 pings): closing and oblique 6 of 6 with their rates, crossing 6 of 6 by the sweep only; 22 false detections on 4 target-free pings at the default budget with the tone path on, all the tone's, against 0 with it off; **D-246 corrects that reading: they are mostly an artefact of the simulator** (its boundary reverberation's Doppler was one shift at the record's centre frequency, 5.3 kHz on this train, so the 6.5 kHz tone saw still water at 0.815 of its physical ridge; D-249, fixed by D-251), not a property of the tone path. With the grating-lobe notch (merged, D-246) the same pings gave 25 at the notch's edge under the old simulator (job 6b0911926c5d61fff1888f01). **With the corrected simulator (D-252, job 6b0947c354072e8b71697a5a, 4 target-free pings): 0 false detections at the default budget with the notch, 17 without it (all on a lobe's ridge), 1 with the tone path off.** The tone path is off by default (D-244, D-252). Not in the gallery. Needs Bellhop. | [Geometry](scenarios/flank_12km_large_submerged_tone.png) · [3-D](figures/scenes/flank_12km_large_submerged_tone_3d.png) · [Page](figures/scenes/flank_12km_large_submerged_tone.png) · [WebGL](figures/scenes/flank_12km_large_submerged_tone.html) |
| `flank_12km_two_ships` | `flank_12km` with a second ship beyond the first, at one bearing and one velocity, 850 m apart in range: the test scene of echo grouping's reach (a group reaches no farther than one gate from its object, D-172). Needs Bellhop. | [Geometry](scenarios/flank_12km_two_ships.png) · [3-D](figures/scenes/flank_12km_two_ships_3d.png) · [Page](figures/scenes/flank_12km_two_ships.png) · [WebGL](figures/scenes/flank_12km_two_ships.html) |
| `flank_env_winter_sand_200m` | Gallery. The same ship at 8 km in winter water over sand (a surface duct). Needs Bellhop. | [Geometry](scenarios/flank_env_winter_sand_200m.png) · [3-D](figures/scenes/flank_env_winter_sand_200m_3d.png) · [Page](figures/scenes/flank_env_winter_sand_200m.png) · [WebGL](figures/scenes/flank_env_winter_sand_200m.html) · [Gallery](figures/flank_env_winter_sand_200m.png) |
| `flank_env_summer_mud_60m` | Gallery. At 4 km under a summer thermocline over mud: not detected. Needs Bellhop. | [Geometry](scenarios/flank_env_summer_mud_60m.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m.html) · [Gallery](figures/flank_env_summer_mud_60m.png) |
| `flank_env_summer_mud_60m_spline` | New-physics twin (sonar-pygu) of `flank_env_summer_mud_60m`: the profile as a not-a-knot spline (`ssp_interpolation: S`); the target's one-way level 11.8 dB lower (the spline's overshoot). Pages not drawn yet. | |
| `flank_env_gravel_30m` | Gallery. At 3 km in 30 m over gravel. Needs Bellhop. Keeps arrivals by energy: 64, the cap (14 % left out; D-137). | [Geometry](scenarios/flank_env_gravel_30m.png) · [3-D](figures/scenes/flank_env_gravel_30m_3d.png) · [Page](figures/scenes/flank_env_gravel_30m.png) · [WebGL](figures/scenes/flank_env_gravel_30m.html) · [Gallery](figures/flank_env_gravel_30m.png) |
| `flank_env_deep_silt_1000m` | Gallery. At 10 km in 1000 m over silt. Needs Bellhop. | [Geometry](scenarios/flank_env_deep_silt_1000m.png) · [3-D](figures/scenes/flank_env_deep_silt_1000m_3d.png) · [Page](figures/scenes/flank_env_deep_silt_1000m.png) · [WebGL](figures/scenes/flank_env_deep_silt_1000m.html) · [Gallery](figures/flank_env_deep_silt_1000m.png) |
| `flank_short_range_mode` | The short-range mode (opt-in; `docs/design/short_range_mode.md`): the shipped 2 s hyperbolic sweep (blind inside 1.5 km) alternating with the same sweep cut to 0.25 s (blind inside 187.5 m), stated in `sonar_overrides.short_range`; free field and ambient noise; a ship-sized mover at 12 km, a still +10 dB object at 800 m and a +10 dB mover opening from 1300 m at 4 m/s; ten pings, long and short in turn. Measured (ours, both engines, the same report): the near object on 5 of 5 short pings and tracked; the mover one track across 1.5 km from both kinds; the ship on 5 of 5 long pings, its detections the baseline's to the printed digit; without the block the near object is in no record. `tests/python/test_short_range_mode.py`. Worse or not shown (D-265): the mode costs the long mode 18 % of its update rate; the simulator makes each ping on its own, so the short ping's echoes from beyond 3 km in the next long window are not simulated (the scene is free field; a reverberating site with the mode is not run); no device run. | [Geometry](scenarios/flank_short_range_mode.png) · [3-D](figures/scenes/flank_short_range_mode_3d.png) · [Page](figures/scenes/flank_short_range_mode.png) · [WebGL](figures/scenes/flank_short_range_mode.html) |
| `flank_12km_ocean_front` | 12 km across a 2.5-D North-East shelf-break thermal front (`OceanFront`) with stochastic Garrett–Munk internal waves (`InternalWaveField`, `sonar-pup`; `ours`): per-bearing `.ssp` sections routed into `BellhopProvider`. Needs Bellhop. | [Geometry](scenarios/flank_12km_ocean_front.png) · [3-D](figures/scenes/flank_12km_ocean_front_3d.png) · [Page](figures/scenes/flank_12km_ocean_front.png) · [WebGL](figures/scenes/flank_12km_ocean_front.html) |
| `flank_passive_moving_ships` | Passive listening (`96 ch` `flank_long_range_3row`, `transmit: false`, D-305; `ours`): two closing ships (`4`-blade `120 RPM` freighter & `5`-blade `150 RPM` patrol vessel) with `Wales–Heitmeyer` + `Ross` cavitation spectra, `DEMON` blade-rate envelopes, and machinery harmonics. | [Geometry](scenarios/flank_passive_moving_ships.png) · [3-D](figures/scenes/flank_passive_moving_ships_3d.png) · [Page](figures/scenes/flank_passive_moving_ships.png) · [WebGL](figures/scenes/flank_passive_moving_ships.html) |
| `flank_passive_moving_ships_realenv` | Realistic-environment twin of `flank_passive_moving_ships` (sonar-umqd; a new file, the base unchanged): late-summer shelf, 150 m of water over sand shoaling 1 % towards the ships, in place of the base's no-bottom water; `eigenray`. | [Geometry](scenarios/flank_passive_moving_ships_realenv.png) · [3-D](figures/scenes/flank_passive_moving_ships_realenv_3d.png) · [Page](figures/scenes/flank_passive_moving_ships_realenv.png) · [WebGL](figures/scenes/flank_passive_moving_ships_realenv.html) |
| `flank_12km_wind` | Wind twin of `flank_12km` (sonar-h8wx): the base's stated flat-surface override (`propagation.wind_speed: 0.0`) dropped, so its surface bounces take the site's wind (`time_spread.surface`, D-351's default: the coherent part on the ray, the rest as taps spread after it); `flank_12km` stays the control. About 30 times the base's CPU time (the taps; the file's header). | [Geometry](scenarios/flank_12km_wind.png) · [3-D](figures/scenes/flank_12km_wind_3d.png) · [Page](figures/scenes/flank_12km_wind.png) · [WebGL](figures/scenes/flank_12km_wind.html) |
| `flank_12km_ocean_front_wind` | Wind twin of `flank_12km_ocean_front` (sonar-h8wx): the site's wind on the surface bounces of a range-dependent front in which every arrival touches the surface; the base stays the flat-surface control. | [Geometry](scenarios/flank_12km_ocean_front_wind.png) · [3-D](figures/scenes/flank_12km_ocean_front_wind_3d.png) · [Page](figures/scenes/flank_12km_ocean_front_wind.png) · [WebGL](figures/scenes/flank_12km_ocean_front_wind.html) |
| `flank_env_winter_sand_200m_wind` | Wind twin of `flank_env_winter_sand_200m` (sonar-h8wx): the site's wind on the surface bounces of the 200 m winter duct. | [Geometry](scenarios/flank_env_winter_sand_200m_wind.png) · [3-D](figures/scenes/flank_env_winter_sand_200m_wind_3d.png) · [Page](figures/scenes/flank_env_winter_sand_200m_wind.png) · [WebGL](figures/scenes/flank_env_winter_sand_200m_wind.html) |
| `flank_env_summer_mud_60m_wind` | Wind twin of `flank_env_summer_mud_60m` (sonar-h8wx): the site's wind on the surface bounces of 60 m of summer water over mud. | [Geometry](scenarios/flank_env_summer_mud_60m_wind.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_wind_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m_wind.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m_wind.html) |
| `flank_env_gravel_30m_wind` | Wind twin of `flank_env_gravel_30m` (sonar-h8wx): the site's wind on the surface bounces of 30 m over gravel (many bounces). | [Geometry](scenarios/flank_env_gravel_30m_wind.png) · [3-D](figures/scenes/flank_env_gravel_30m_wind_3d.png) · [Page](figures/scenes/flank_env_gravel_30m_wind.png) · [WebGL](figures/scenes/flank_env_gravel_30m_wind.html) |
| `flank_env_deep_silt_1000m_wind` | Wind twin of `flank_env_deep_silt_1000m` (sonar-h8wx): the site's wind on the surface bounces in 1000 m over silt. | [Geometry](scenarios/flank_env_deep_silt_1000m_wind.png) · [3-D](figures/scenes/flank_env_deep_silt_1000m_wind_3d.png) · [Page](figures/scenes/flank_env_deep_silt_1000m_wind.png) · [WebGL](figures/scenes/flank_env_deep_silt_1000m_wind.html) |
| `flank_12km_summer_profile` | `flank_12km` with a depth-varying summer thermocline (1522 m/s above 15 m, 1492 m/s at 30 m, 1490 m/s at the bed; ILLUSTRATIVE, ours): downward-refracting, the hard case for a hull array near the surface (sonar-h8wx). Everything else is `flank_12km`'s, which stays the constant-speed control. | [Geometry](scenarios/flank_12km_summer_profile.png) · [3-D](figures/scenes/flank_12km_summer_profile_3d.png) · [Page](figures/scenes/flank_12km_summer_profile.png) · [WebGL](figures/scenes/flank_12km_summer_profile.html) |
| `flank_12km_winter_profile` | `flank_12km` with a winter mixed layer (1480.0 m/s at the surface rising to 1481.7 m/s at the bed by pressure; ILLUSTRATIVE, ours): upward-refracting, a surface duct (sonar-h8wx). | [Geometry](scenarios/flank_12km_winter_profile.png) · [3-D](figures/scenes/flank_12km_winter_profile_3d.png) · [Page](figures/scenes/flank_12km_winter_profile.png) · [WebGL](figures/scenes/flank_12km_winter_profile.html) |
| `flank_bottom_chalk` | A bottom-bottom echo over chalk (sonar-z25q; Jensen, Kuperman, Porter and Schmidt 2011 Table 1.3, confirmed) at about 39.8 deg grazing: the elastic coefficient loses about 9 dB a bounce where the same row as a fluid loses 0.04 dB. One ping, 0.25 s pulse. | [Geometry](scenarios/flank_bottom_chalk.png) · [3-D](figures/scenes/flank_bottom_chalk_3d.png) · [Page](figures/scenes/flank_bottom_chalk.png) · [WebGL](figures/scenes/flank_bottom_chalk.html) |
| `flank_bottom_moraine` | The same over moraine (sonar-z25q; Jensen et al. 2011 Table 1.3, confirmed): about 1.1 dB a bounce against 0.9 dB as a fluid. | [Geometry](scenarios/flank_bottom_moraine.png) · [3-D](figures/scenes/flank_bottom_moraine_3d.png) · [Page](figures/scenes/flank_bottom_moraine.png) · [WebGL](figures/scenes/flank_bottom_moraine.html) |
| `flank_rain_25mmh` | Rain noise (sonar-z25q; Ma, Nystuen and Lien 2005, confirmed): `receiver.ambient_noise.rain_rate_mm_hr: 25` at 5 m/s wind raises the 5 kHz noise from the Wenz 51.5 dB to about 64.0 dB re 1 uPa^2/Hz. | [Geometry](scenarios/flank_rain_25mmh.png) · [3-D](figures/scenes/flank_rain_25mmh_3d.png) · [Page](figures/scenes/flank_rain_25mmh.png) · [WebGL](figures/scenes/flank_rain_25mmh.html) |
| `flank_rain_100mmh` | The same at 100 mm/h: about 74.8 dB re 1 uPa^2/Hz at 5 kHz (sonar-z25q). | [Geometry](scenarios/flank_rain_100mmh.png) · [3-D](figures/scenes/flank_rain_100mmh_3d.png) · [Page](figures/scenes/flank_rain_100mmh.png) · [WebGL](figures/scenes/flank_rain_100mmh.html) |
| `flank_deep_chen_millero` | A deep-water echo through a profile from the Chen-Millero / UNESCO equation (Wong and Zhu 1995 form, confirmed) for an ILLUSTRATIVE cast to 1000 m (ours) (sonar-z25q); one ping. | [Geometry](scenarios/flank_deep_chen_millero.png) · [3-D](figures/scenes/flank_deep_chen_millero_3d.png) · [Page](figures/scenes/flank_deep_chen_millero.png) · [WebGL](figures/scenes/flank_deep_chen_millero.html) |
| `flank_12km_woa_boston_mass_bay_summer` | `flank_12km` at a real place (sonar-pavk): Massachusetts Bay off Boston, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_boston_mass_bay_summer.png) · [3-D](figures/scenes/flank_12km_woa_boston_mass_bay_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_boston_mass_bay_summer.png) · [WebGL](figures/scenes/flank_12km_woa_boston_mass_bay_summer.html) |
| `flank_12km_woa_boston_mass_bay_winter` | `flank_12km` at a real place (sonar-pavk): Massachusetts Bay off Boston, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_boston_mass_bay_winter.png) · [3-D](figures/scenes/flank_12km_woa_boston_mass_bay_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_boston_mass_bay_winter.png) · [WebGL](figures/scenes/flank_12km_woa_boston_mass_bay_winter.html) |
| `flank_12km_woa_giuk_denmark_strait_summer` | `flank_12km` at a real place (sonar-pavk): the Denmark Strait (Greenland-Iceland gap), summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_giuk_denmark_strait_summer.png) · [3-D](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.html) |
| `flank_12km_woa_giuk_denmark_strait_winter` | `flank_12km` at a real place (sonar-pavk): the Denmark Strait (Greenland-Iceland gap), winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_giuk_denmark_strait_winter.png) · [3-D](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.html) |
| `flank_12km_woa_giuk_iceland_faroe_summer` | `flank_12km` at a real place (sonar-pavk): the Iceland-Faroe Ridge, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_giuk_iceland_faroe_summer.png) · [3-D](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.html) |
| `flank_12km_woa_giuk_iceland_faroe_winter` | `flank_12km` at a real place (sonar-pavk): the Iceland-Faroe Ridge, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_giuk_iceland_faroe_winter.png) · [3-D](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.html) |
| `flank_12km_woa_med_east_levantine_summer` | `flank_12km` at a real place (sonar-pavk): the Levantine shelf off Israel, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_med_east_levantine_summer.png) · [3-D](figures/scenes/flank_12km_woa_med_east_levantine_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_med_east_levantine_summer.png) · [WebGL](figures/scenes/flank_12km_woa_med_east_levantine_summer.html) |
| `flank_12km_woa_med_east_levantine_winter` | `flank_12km` at a real place (sonar-pavk): the Levantine shelf off Israel, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_med_east_levantine_winter.png) · [3-D](figures/scenes/flank_12km_woa_med_east_levantine_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_med_east_levantine_winter.png) · [WebGL](figures/scenes/flank_12km_woa_med_east_levantine_winter.html) |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | `flank_12km` at a real place (sonar-pavk): the Gulf of Lion shelf, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_med_west_gulf_of_lion_summer.png) · [3-D](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.png) · [WebGL](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.html) |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | `flank_12km` at a real place (sonar-pavk): the Gulf of Lion shelf, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_med_west_gulf_of_lion_winter.png) · [3-D](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.png) · [WebGL](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.html) |
| `flank_12km_woa_sydney_shelf_summer` | `flank_12km` at a real place (sonar-pavk): the NSW shelf off Sydney, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_sydney_shelf_summer.png) · [3-D](figures/scenes/flank_12km_woa_sydney_shelf_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_sydney_shelf_summer.png) · [WebGL](figures/scenes/flank_12km_woa_sydney_shelf_summer.html) |
| `flank_12km_woa_sydney_shelf_winter` | `flank_12km` at a real place (sonar-pavk): the NSW shelf off Sydney, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither. | [Geometry](scenarios/flank_12km_woa_sydney_shelf_winter.png) · [3-D](figures/scenes/flank_12km_woa_sydney_shelf_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_sydney_shelf_winter.png) · [WebGL](figures/scenes/flank_12km_woa_sydney_shelf_winter.html) |
| `flank_env_winter_sand_200m_woa` | `flank_env_winter_sand_200m` with the WOA23 water of an analogue place (sonar-pavk): the Celtic Sea outer shelf, winter; the analogue is ours (`configs/sites.yaml`); every other line the base's. | [Geometry](scenarios/flank_env_winter_sand_200m_woa.png) · [3-D](figures/scenes/flank_env_winter_sand_200m_woa_3d.png) · [Page](figures/scenes/flank_env_winter_sand_200m_woa.png) · [WebGL](figures/scenes/flank_env_winter_sand_200m_woa.html) |
| `flank_env_summer_mud_60m_woa` | `flank_env_summer_mud_60m` with the WOA23 water of an analogue place (sonar-pavk): the New England Mud Patch, summer; the analogue is ours (`configs/sites.yaml`); every other line the base's. | [Geometry](scenarios/flank_env_summer_mud_60m_woa.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_woa_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m_woa.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m_woa.html) |
| `flank_env_gravel_30m_woa` | `flank_env_gravel_30m` with the WOA23 water of an analogue place (sonar-pavk): the Dover Strait approaches, winter; the analogue is ours (`configs/sites.yaml`); every other line the base's. | [Geometry](scenarios/flank_env_gravel_30m_woa.png) · [3-D](figures/scenes/flank_env_gravel_30m_woa_3d.png) · [Page](figures/scenes/flank_env_gravel_30m_woa.png) · [WebGL](figures/scenes/flank_env_gravel_30m_woa.html) |
| `flank_env_deep_silt_1000m_woa` | `flank_env_deep_silt_1000m` with the WOA23 water of an analogue place (sonar-pavk): the Tasman slope off Sydney, summer; the analogue is ours (`configs/sites.yaml`); every other line the base's. | [Geometry](scenarios/flank_env_deep_silt_1000m_woa.png) · [3-D](figures/scenes/flank_env_deep_silt_1000m_woa_3d.png) · [Page](figures/scenes/flank_env_deep_silt_1000m_woa.png) · [WebGL](figures/scenes/flank_env_deep_silt_1000m_woa.html) |
| `flank_12km_gaussbeam` | `flank_12km` with one option on (sonar-pygu): geometric Gaussian beams in our own tracer (`propagation.own_construction: gaussian`, opt-in) in place of the hat beams; in this smooth water the target's level stays within 0.5 dB of the hat beams'. | [Geometry](scenarios/flank_12km_gaussbeam.png) · [3-D](figures/scenes/flank_12km_gaussbeam_3d.png) · [Page](figures/scenes/flank_12km_gaussbeam.png) · [WebGL](figures/scenes/flank_12km_gaussbeam.html) |
| `flank_12km_txpattern` | `flank_12km` with one option on (sonar-pygu): a source beam pattern applied to every eigenray by its launch angle (`propagation.own_source_pattern`, opt-in; ILLUSTRATIVE pattern, ours: -3 dB at +-10 deg to -30 dB beyond +-40 deg); steep bottom-bounce paths lose level. | [Geometry](scenarios/flank_12km_txpattern.png) · [3-D](figures/scenes/flank_12km_txpattern_3d.png) · [Page](figures/scenes/flank_12km_txpattern.png) · [WebGL](figures/scenes/flank_12km_txpattern.html) |
| `flank_env_summer_mud_60m_spline` | `flank_env_summer_mud_60m` with one option on (sonar-pygu): the 4-point summer profile interpolated by a not-a-knot cubic spline (`propagation.environment.ssp_interpolation: S`, opt-in), which overshoots to 1526 m/s at 5 m and dips to 1471 m/s at 50 m. | [Geometry](scenarios/flank_env_summer_mud_60m_spline.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_spline_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m_spline.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m_spline.html) |
| `flank_12km_summer_profile_unmeasured` | `flank_12km_summer_profile` with the vehicle not told the profile (sonar-iiql; `profile_known: false`): the chain maps echo time to range with the record's one speed and places the bottom-bounced ship about 200 m too far at 12 km (`docs/tasks/PROFILE_RANGE.md`). | [Geometry](scenarios/flank_12km_summer_profile_unmeasured.png) · [3-D](figures/scenes/flank_12km_summer_profile_unmeasured_3d.png) · [Page](figures/scenes/flank_12km_summer_profile_unmeasured.png) · [WebGL](figures/scenes/flank_12km_summer_profile_unmeasured.html) |

### Stacked rows: elevation and depth

**What these scenes show, and what they do not (D-266, `docs/tasks/DEPTH_RANGE.md`).** They show the stacked rows'
depth at about 1 km with a short pulse (the 1 s sweep by override, or the short-range mode's 0.25 s pings), in
their own geometry. They are not a measurement against range. Measured against range with the face's deployed
chain, the depth is **dishonest in 100 m of water at 1 to 2 km** (22 of 28 depths; a ship 4 m deep at 1.7 km reads
95.7 +- 27.4 m and is called submerged on 4 of 4 pings; even at 1 km a 60 m target reads 70.4 +- 3.5 m), and **as
deployed it cannot tell a submerged target from a ship at 12 km** (the gradient prior: 2400 m of sigma there). With
the water known, from own depth 225 m in deep water, the rows tell 30 m from the surface to 2 km and 300 m to 12 km.
`flank_elevation_shallow`'s 50 m target at 1 km is held by its test only to within 10 m
(`tests/python/test_elevation.py`). Not fixed: `sonar-4e2h`.

| Scenario | What it is | Views |
| --- | --- | --- |
| `flank_elevation_free` | Three rows on the face, rolled 3 degrees, three targets near 1 km above, level with and below the vehicle, free field: the reported depths must be the targets'. Keeps the 1 s linear sweep by stated override since D-262 (the 2 s baseline sees nothing inside 1.5 km). | [Geometry](scenarios/flank_elevation_free.png) · [3-D](figures/scenes/flank_elevation_free_3d.png) · [Page](figures/scenes/flank_elevation_free.png) · [WebGL](figures/scenes/flank_elevation_free.html) |
| `flank_elevation_shallow` | Three rows at 30 m in 100 m of water over sand, a target at 50 m depth 1 km away; image-source multipath to second order. The 1 s linear sweep by stated override since D-262. | [Geometry](scenarios/flank_elevation_shallow.png) · [3-D](figures/scenes/flank_elevation_shallow_3d.png) · [Page](figures/scenes/flank_elevation_shallow.png) · [WebGL](figures/scenes/flank_elevation_shallow.html) |
| `flank_elevation_rehearsal` | The full stacked-row system as it would run: raw 102.4 kHz samples on twelve boards with their own clocks, the vehicle rolled and rolling, a deep and a shallow target near 1 km. Chain: `configs/deploy/flank_elevation_rehearsal.yaml`. The 1 s linear sweep by stated override since D-262. | [Geometry](scenarios/flank_elevation_rehearsal.png) · [3-D](figures/scenes/flank_elevation_rehearsal_3d.png) · [Page](figures/scenes/flank_elevation_rehearsal.png) · [WebGL](figures/scenes/flank_elevation_rehearsal.html) |
| `flank_face_2row_shallow` | Two rows on the face, 100 m over sand, a target at 60 m depth 3 km away. This is the geometry in which two rows cannot separate direct, surface and bottom echoes, and the depth sigma now says so (`STATUS.md`, open item 6). Without `elevation` the two engines disagree on it (C++ 2 detections, Python 1; found by D-264, not fixed, `sonar-hygi`). | [Geometry](scenarios/flank_face_2row_shallow.png) · [3-D](figures/scenes/flank_face_2row_shallow_3d.png) · [Page](figures/scenes/flank_face_2row_shallow.png) · [WebGL](figures/scenes/flank_face_2row_shallow.html) |
| `flank_elevation_short_range` | `flank_elevation_free`'s three targets near 1 km with the shipped 2 s sweep and the short-range mode (the same sweep at 0.25 s in turn): the targets are inside the long pulse's blind range, the short pings give each its depth within 2 m in both engines. | [Geometry](scenarios/flank_elevation_short_range.png) · [3-D](figures/scenes/flank_elevation_short_range_3d.png) · [Page](figures/scenes/flank_elevation_short_range.png) · [WebGL](figures/scenes/flank_elevation_short_range.html) |

### The staged builds: trials in open water

Each is the rehearsal of one build's trial and is run through that build's deployment
file: `tools/sonar_live.py configs/deploy/<file>.yaml --scenario <name> --out DIR`. Raw
samples at 102.4 kHz with every board on its own clock. Image-source multipath with one
bounce stated.

| Scenario | What it is | Views |
| --- | --- | --- |
| `flank_testauv_trial_1row` | Stage 1: the one-row prototype on the test AUV at 10 m in 30 m of water, a +10 dB target at 500 m, 15 m deep. | [Geometry](scenarios/flank_testauv_trial_1row.png) · [3-D](figures/scenes/flank_testauv_trial_1row_3d.png) · [Page](figures/scenes/flank_testauv_trial_1row.png) · [WebGL](figures/scenes/flank_testauv_trial_1row.html) |
| `flank_static_trial_2row` | Stage 2: the two-row static frame against a target 2.6 km away, 30 m below it. | [Geometry](scenarios/flank_static_trial_2row.png) · [3-D](figures/scenes/flank_static_trial_2row_3d.png) · [Page](figures/scenes/flank_static_trial_2row.png) · [WebGL](figures/scenes/flank_static_trial_2row.html) |
| `flank_static_trial_3row` | Stage 3: the three-row static frame against a target at 150 m, 8 m below it. | [Geometry](scenarios/flank_static_trial_3row.png) · [3-D](figures/scenes/flank_static_trial_3row_3d.png) · [Page](figures/scenes/flank_static_trial_3row.png) · [WebGL](figures/scenes/flank_static_trial_3row.html) |
| `flank_static_free` | The three-row static frame in free field, three targets about 400 m off at known depths. | [Geometry](scenarios/flank_static_free.png) · [3-D](figures/scenes/flank_static_free_3d.png) · [Page](figures/scenes/flank_static_free.png) · [WebGL](figures/scenes/flank_static_free.html) |
| `flank_static_passing` | A target passing the three-row frame 400 m off at 3 m/s, eight pings, 30 m of water over sand. | [Geometry](scenarios/flank_static_passing.png) · [3-D](figures/scenes/flank_static_passing_3d.png) · [Page](figures/scenes/flank_static_passing.png) · [WebGL](figures/scenes/flank_static_passing.html) |
| `flank_trial_sea_state_bubble` | The one-row Flank test-AUV build in a sea of state 5 with the site's bubble law (taken by `time_spread.surface`) and a small vessel hull as a triangle mesh, the first long-range mesh target, per leg pair (`sonar-kvjc`). 2 pings. | [Geometry](scenarios/flank_trial_sea_state_bubble.png) · [3-D](figures/scenes/flank_trial_sea_state_bubble_3d.png) · [Page](figures/scenes/flank_trial_sea_state_bubble.png) · [WebGL](figures/scenes/flank_trial_sea_state_bubble.html) |

### The projector's direct sound and receiver overload (D-125)

| Scenario | What it is | Views |
| --- | --- | --- |
| `flank_testauv_direct_overload` | The one-row prototype with a 0.1 s pulse, targets at 150 m and 350 m, and a front end that overloads on the projector's direct sound and recovers slowly. No hardware value in it is measured. | [Geometry](scenarios/flank_testauv_direct_overload.png) · [3-D](figures/scenes/flank_testauv_direct_overload_3d.png) · [Page](figures/scenes/flank_testauv_direct_overload.png) · [WebGL](figures/scenes/flank_testauv_direct_overload.html) |
| `flank_testauv_direct_overload_fast` | The same with a front end that is dead for 5 ms after it last clipped and recovers with a 2 ms time constant. | [Geometry](scenarios/flank_testauv_direct_overload_fast.png) · [3-D](figures/scenes/flank_testauv_direct_overload_fast_3d.png) · [Page](figures/scenes/flank_testauv_direct_overload_fast.png) · [WebGL](figures/scenes/flank_testauv_direct_overload_fast.html) |
| `flank_testauv_direct_overload_gain_switch` | The same with the gain held 40 dB down while the projector transmits; nothing clips. Headroom 2.8 dB since source levels are RMS. | [Geometry](scenarios/flank_testauv_direct_overload_gain_switch.png) · [3-D](figures/scenes/flank_testauv_direct_overload_gain_switch_3d.png) · [Page](figures/scenes/flank_testauv_direct_overload_gain_switch.png) · [WebGL](figures/scenes/flank_testauv_direct_overload_gain_switch.html) |

### Trials in fjord-type water (D-106; `tools/fjord_rehearsal.py`)

The profile (a sound-speed maximum of 1495 m/s at 19 m), the section of basins and sills
and the seabed are **illustrative**, modelled on one site; the late tail's numbers are one
fjord, one night, 4 to 8 kHz; K-distributed noise (shape 3.5) at a 1.9 m/s wind level. All
need Bellhop and keep twelve arrivals.

| Scenario | What it is | Views |
| --- | --- | --- |
| `fjord_testauv_trial_1row` | `flank_testauv_trial_1row` in the fjord's water: target at 500 m. | [Geometry](scenarios/fjord_testauv_trial_1row.png) · [3-D](figures/scenes/fjord_testauv_trial_1row_3d.png) · [Page](figures/scenes/fjord_testauv_trial_1row.png) · [WebGL](figures/scenes/fjord_testauv_trial_1row.html) |
| `fjord_static_trial_2row` | The two-row static frame against a target 2.6 km away; a 53 m sill blocks the direct path. | [Geometry](scenarios/fjord_static_trial_2row.png) · [3-D](figures/scenes/fjord_static_trial_2row_3d.png) · [Page](figures/scenes/fjord_static_trial_2row.png) · [WebGL](figures/scenes/fjord_static_trial_2row.html) |
| `fjord_static_trial_3row` | The three-row static frame against a target at 150 m. | [Geometry](scenarios/fjord_static_trial_3row.png) · [3-D](figures/scenes/fjord_static_trial_3row_3d.png) · [Page](figures/scenes/fjord_static_trial_3row.png) · [WebGL](figures/scenes/fjord_static_trial_3row.html) |

### Water that changes with range (D-110; `tools/ssp_range_study.py`)

The profiles are **illustrative**; nobody measured them. Range is horizontal distance from
the sonar, the same on every bearing. All need Bellhop, keep twelve arrivals and reflect
eigenrays from a flat surface.

| Scenario | What it is | Views |
| --- | --- | --- |
| `ssp_front_static_trial_2row` | The two-row static frame against a target at 2.6 km, 60 m deep, with a front 1.2 to 1.4 km out. | [Geometry](scenarios/ssp_front_static_trial_2row.png) · [3-D](figures/scenes/ssp_front_static_trial_2row_3d.png) · [Page](figures/scenes/ssp_front_static_trial_2row.png) · [WebGL](figures/scenes/ssp_front_static_trial_2row.html) |
| `ssp_thermocline_static_trial_3row` | The three-row static frame against the same target under a mixed layer that deepens from 15 m at the array to 45 m at 3 km. The case behind `elevation.sector_from_rays` (D-116). | [Geometry](scenarios/ssp_thermocline_static_trial_3row.png) · [3-D](figures/scenes/ssp_thermocline_static_trial_3row_3d.png) · [Page](figures/scenes/ssp_thermocline_static_trial_3row.png) · [WebGL](figures/scenes/ssp_thermocline_static_trial_3row.html) |
| `ssp_front_testauv_trial_1row` | The one-row prototype against a target at 500 m, 15 m deep, in 30 m of water, with a front 200 to 300 m out. | [Geometry](scenarios/ssp_front_testauv_trial_1row.png) · [3-D](figures/scenes/ssp_front_testauv_trial_1row_3d.png) · [Page](figures/scenes/ssp_front_testauv_trial_1row.png) · [WebGL](figures/scenes/ssp_front_testauv_trial_1row.html) |
| `flank_rain_25mmh`, `flank_rain_100mmh` | Rain noise (sonar-z25q, opt-in `receiver.ambient_noise.rain_rate_mm_hr`, Ma, Nystuen and Lien 2005) on one Flank ping: 25 and 100 mm/h over the Wenz wind noise at 5 m/s; the same scene with the key 0 or absent has no rain. Noise in the 4-6 kHz band +12.4 / +23.2 dB, the target's SNR down by as much (`examples/new_physics_comparisons.py`). | pages not drawn yet (drawn on a GPU after wave 10) |
| `flank_deep_chen_millero` | A deep-water Flank echo through a profile made with the Chen-Millero / UNESCO equation (sonar-z25q; Wong and Zhu 1995 ITS-90 form) from an illustrative cast; own_rays eigenray tier. | pages not drawn yet (drawn on a GPU after wave 10) |
| `flank_bottom_chalk`, `flank_bottom_moraine` | A bottom-bounce echo over the Jensen et al. (2011) Table 1.3 elastic rows (sonar-z25q) at about 39 deg grazing: chalk loses about 9 dB per bounce through its slow shear wave, moraine about 1.1 dB; `environment.bottom: medium_sand` gives the tree's sand. | pages not drawn yet (drawn on a GPU after wave 10) |

Results for the last five groups are tables, not figures: `RESULTS.md` ("Deployment
defaults: before and after", "Water that changes with range", "A trial in fjord-type water
against the open-water rehearsal", and the regenerated fjord and 12 km tables in "Six fixes
after the first whole-suite run"), `docs/figures/fjord_rehearsal.md`,
`docs/figures/ssp_range_study.md`, and `docs/design/direct_sound_study.json`.

## What no scenario has yet

- Multipath in the gallery pool scenes. Surface and floor bounces arrive well outside the probes'
  narrow elevation beams; bounces off the side walls lie in the fan and show as ghost targets,
  which `pool_fls_p4_2v_walls` now has (`sonar-0nsi`); the gallery scenes `pool_fls_l12_5d` and
  `pool_fls_p4_2v` are unchanged and free field.
- Surface or bottom bounce paths to the objects in the free-field forward-looking sea scenes
  (`fls_120k_cluttered_seabed`, `fls_120k_rough_surface`, `seafloor_objects_fls`,
  `harbour_fls_750k`, `fls_glints_on_sediment`, `fls_highlight_target_aspect`). The four FLS
  scenes at `image_source` (`fls_120k_transit`, `_170k_transit`, `_330k_transit`,
  `fls_170k_traffic`) DO give their objects first-order surface and bottom bounce paths (three
  eigenrays a leg, nine pairs a scatterer); this list said otherwise until `sonar-0nsi`.
  Reverberation is statistical in all of them.
- Multipath in a gallery SAS scene: all are free field; `sas_auv_multipath` (not in the gallery)
  has surface and bottom multipath.
- Reverberation (the scattering-function model) over a tilted bed: refused; a sloping bed is
  given as scene scatterers (`fls_120k_quay_multipath`).
- 3-D propagation in a gallery scene: every gallery scene is N × 2-D at most. The six scenarios at
  the opt-in `eigenray3d` tier (`flank_seamount_3d` and the five of `sonar-d7sw`) are illustrative, not in the
  gallery, and targets in noise: no reverberation over relief at that tier (a receiver per scattering cell would be
  needed; `docs/tasks/PROPAGATION_3D.md` P5).
- Waves that move as waves do, breaking, or a bubble layer; a wake that grows.
- A 3-D scene for the Flank long-range array (4 to 6 kHz, 12 km),
  where the exposure is largest (`PROPAGATION_3D.md` section 3), or a moving platform over relief (a Bellhop3D run
  per source position). A short-range FLS or SAS scene beyond the three image-plane scenes: a narrow channel with
  two non-parallel banks was not added; the existing quay, pool lane and sloping-bed scenes already exercise a wall,
  several walls and a tilted bed.
- A range-dependent ocean in a gallery scene. Three trial scenarios have a sound speed
  that changes with range (`ssp_*`) and three a seabed section with sills (`fjord_*`),
  all illustrative and all as rings about the sonar; none has a front lying across a map.
- Fully developed speckle on large surfaces (scatterer counts are kept affordable).
- Specular echoes in a realistic scene. Smooth spheres, cylinders, plates and discs can
  now glint (`rail_cylinder_glint`, `fls_glints_on_sediment`), but no gallery scene uses
  them, and hulls, pipelines and pool walls are still Lambert point clouds.
- A seabed with relief under the scattering-function reverberation, moving scatterers,
  K-distributed reverberation, or a sampled transmit pulse: the options exist and are
  tested, and no shipped scenario turns them on (a sampled pulse appears only in the
  validation tool's variant of `sst_echo_level`).
- Classification: telling a boat from a boulder, or the ship from its multipath.
