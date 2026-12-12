# D-420 validation on 12 December 2026

The package remains open. The initial measurements below are synthetic, single-ping CPU checks. The first comparison uses the shipped two-row static deployment. The second uses the 120 kHz FLS deployment with reverberation removed from the simulated input in both modes. Both compare the same samples with `chain.environment.mode` set to `off` and `auto`.

## Where the results got worse

The terraced scene produced eight detections with sections off and six with sections on. Both modes matched all three labelled centres. The extra returns have not been classified. The values below are horizontal errors in metres, matching each detection to at most one centre within 10 m. This deployment does not report depth.

| fls_120k_thermocline_terrace | Off | Auto | Change |
|---|---:|---:|---:|
| Shadow zone | 0.247 | 0.394 | +0.146 |
| Below thermocline | 1.654 | 1.769 | +0.115 |
| Above thermocline | 0.862 | 0.862 | <0.001 |

## Ocean front

The point in `ssp_front_static_trial_2row` is at 2,600.363 m horizontal range and 60 m depth. Both modes returned one detection. Absolute range error fell from 1.783 to 0.583 m. Depth went from 20.09 to 89.97 m, crossing the true depth and remaining 29.97 m off. A better range does not establish reliable depth.

The first implementation clipped a tilted map at the bed. That erased broadside and produced two edge artefacts. Restoring the full projected grid with marked straight-delay padding recovered the central return. The rolled-fan regression checks the padding separately. The remaining depth error warrants separate arrival and elevation analysis before release.

## Reproduction

Run from the repository root with a built Python module and PYTHONPATH=python.

```bash
python tools/live_section_study.py --out front.json ssp_front_static_trial_2row
python tools/live_section_study.py --out terrace.json --no-reverb fls_120k_thermocline_terrace
```

For a wider comparison omit the scene names and use `--all-pings`. The study screens resolved configs, checks that a section was emitted and records per-scene failures. It reports horizontal distance to labelled centres, which includes bearing error, separately from depth. Range errors above use only radial distance. Review fallback deployment choices and missing truth before interpreting a full table.

## Verification and limits

- Built pre-package revision `09b3a88` separately. With no section, all six host reports matched exactly after removing processing time. The probes used one seeded point ping for each of flank_vehicle, fls_120k and fls_330k_3d with both engines. The deployed configuration tests also compare off and auto on scene records.
- Host CTest registered 275 tests with five device skips and zero failures. The range-map and record suites passed 23 tests. The environment tests check direct delays against the horizontal integral, guard transitions, file priority, the ladder, changing uncertainty, wrapped bearings, coverage and the tilted fan.
- Built both changed CUDA translation units for SM 89. Tested the Metal arithmetic on the host. These initial checks predate the A10G study below. Native Metal and the six-shard integration run remain unconfirmed. The local build excludes Ceres motion estimation.
- The live switch remains `auto`. The simulator follow-up changes recording as described below.

## A10G study on 5ffde59

[Hugging Face job 6b1cce30cc12545d656437e9](https://huggingface.co/jobs/mszarski/6b1cce30cc12545d656437e9) ran the five selected pytest files on one NVIDIA A10G with CUDA 12.6. All 221 passed with three warnings and no skips. The native CUDA bearing test ran. That case alone does not establish parity for every engine and deployment. The study ran separately after pytest.

The one-ping C++ host and CUDA runs agreed within 0.000002 m on the reported horizontal and absolute depth errors. The front retained 29.972 m absolute depth error in auto. The reduced terrace trial excluded reverberation and retained all three matches with the losses above.

### Matching radius

Each 12 km scene has two labelled ship centres per ping over four pings. Each mode had zero matches within 60 m in both scenes. The control produced 11 detections per mode and the wind case produced five per mode. A miss means no qualifying match. Counts alone do not tell us whether these detections were echoes from the ships.

For a separate sensitivity check, run the following on the simulator follow-up.

```bash
PYTHONPATH=python python tools/live_section_study.py --engine cpp --backend host --all-pings \
  --flank-diagnostic-gate-m 120 --out radius.json flank_12km_ocean_front flank_12km_ocean_front_wind
```

The diagnostic repeats one-to-one assignment at 120 m on the same reports. It leaves the primary matches, lost counts and errors unchanged. Nearest distances can share a detection and do not by themselves count as matches. On the host the control gained one match per mode, 100.07 m from the labelled centre on ping four.

## Simulator follow-up

At the owner's request the simulator records available sections by default. Use `record.environment_section: false` to omit them. The record schema and live reader are unchanged. The GPU job explicitly enabled recording and ran before this default changed.

The new default test failed on 5ffde59 and passed with the change. The host suites passed 458 Python cases including the diagnostic tests, with one CUDA and seven Metal device skips. All eight Metal C++ host tests passed, including the one- and four-sector comparisons and shader text checks. These checks do not compile the Objective-C++ or Metal shaders with Apple's toolchain.

## Depth handoff and study limits

The A10G service reported a timeout after 96 minutes despite the shell exit marker. Only 19 of 24 study rows arrived. Seven scenes returned measurements (29 paired pings), six lacked Bellhop3D, and six withheld depth with no usable range section. The two FLS real-environment scenes and three SSP trials did not return full-study rows. The full terrace case with reverberation matched all nine labelled centres per mode across three pings. The worst horizontal increase was 0.104 m. This is separate from the reduced terrace trial.

The original control's first ping preserved the samples and all 24 sectors across copying and HDF5. Both live engines reported `consistent` and `flat_no_bed` together. The study now lists range-mapping states and flags affected pings. The updated wind and no-wind fixtures test the 400 m depth, 24 bearings, speed variation, HDF5, in-memory copying, and the live resolver. They keep the scene's wind treatment but use one ping, 1,005 beams and no diffuse reverberation. They test data transfer, not the full scene's scientific accuracy.

## Corrected records on 6299d6ec

The A10G job 6b1cebd4cc12545d65648208 ended with a failure. Both 12 km comparisons exceeded the internal 78-minute limit in auto. Their simulations completed and the records had 400 m depth and 24 bearings. The selected tests passed 15/15, including both handoff cases and the CUDA bearing check.

All three FLS scenes below finished. These are first pings with reverberation, host simulation and C++ CUDA processing. Both modes matched all ten labelled centres in total. Neither reported a missing bed. The times come from the job's stage logs.

| FLS scene | Matched per mode | Largest increase in horizontal error (m) | Simulation (s) | Live auto (s) |
|---|---:|---:|---:|---:|
| 120 kHz thermocline terrace | 3/3 | 0.1044 | 174.77 | 27.78 |
| 170 kHz real-environment traffic | 3/3 | <0.000001 | 279.79 | 78.24 |
| 120 kHz real-environment transit | 4/4 | 0.00130 | 294.16 | 13.67 |

## Demand-driven range mapping (local CPU comparison)

Asking for every bearing saved no work. On this shared four-core VM the exhaustive run used 1,894 CPU seconds versus 1,760 before. The saved FLS terrace ping (one ping, no diffuse reverberation) also showed no gain. C++ took 116 versus 111 CPU seconds, Python 119 versus 114. Each engine's six detection dictionaries were byte-identical to its own baseline after JSON key sorting.

On the saved 12 km control handoff record, two neighbouring queries used 156 versus 1,760 CPU seconds including preparation. Adding two queries across north brought the total to 316 seconds. All 28 answers, depth metadata and the exported first table matched 6299d6ec byte for byte as JSON. This is a mapper microbenchmark using the 24 original sectors, 41 rays, 100 m steps and 20 m receiver depth. Queries were at 12,000 m with 10 dB margin, first at 0.81 and 0.83 radians, then −0.04 and 2π − 0.04, then all 24 stored bearings. These times measure process CPU time, including both OpenMP threads. The measurements are single trials under concurrent load.

The host build passed 54 C++ live tests and eight Metal host tests. Native Metal remains unverified.

## Section ray stepping (local CPU comparison)

A standalone C++ benchmark used sector 3 of the same 12 km control record, receiver depth 20 m, 400 m water depth, 2,001 rays over ±30 degrees, 400 maximum reflections, and queries at depths 4, 2 and 300 m. With one thread on the shared VM it took 306.309 CPU seconds before and 228.905 after over 192 ranges from 11,040 to 12,950 m at 10 m spacing. The 17,834 arrivals matched byte for byte when printed as hexadecimal floats with reflection counts and flags. A shorter run over 12 ranges from 11,940 to 12,050 m took 22.948 and 16.181 CPU seconds. This measures ray tracing alone. Both builds passed the section tests against the Python reference, including the new range-knot cases.

## Full-resolution 12 km handoff, first ping only

The no-wind run still missed both ship centres at 60 and 120 m. In wind the cold-sector ship went from a diagnostic-only match to a primary match. The across-front ship was missed. The nearest return can be unrelated clutter. These are distances to the labelled centres. The historical no-wind 100.07 m diagnostic match was on ping four, which was not repeated.

| 6299d6ec C++ host, 32 vCPUs | Off, nearest (m) | Auto, nearest (m) | Detections off / auto | Matches at 60 m off / auto |
|---|---:|---:|---:|---:|
| No wind, across front | 349.19 | 288.34 | 3 / 3 | 0 / 0 |
| No wind, cold sector | 208.51 | 191.08 | same ping | 0 / 0 |
| Wind, across front | 12999.64 | 12965.93 | 1 / 1 | 0 / 0 |
| Wind, cold sector | 101.88 | 42.97 | same ping | 0 / 1 |

Jobs 6b1d080383f78225c4a0952b and 6b1d080383f78225c4a09529 completed successfully. Each simulated 8,040 beams with reverberation, 400 m water depth and 24 sectors. Every auto detection used the recorded bed and a consistent profile. Simulation took 20.66 and 152.58 seconds. Auto processing took 2214.08 and 2215.51 seconds respectively, including 109.00 and 112.98 seconds of imaging preparation and 702.22 and 700.61 seconds of range tables.

For the off-mode no-wind first ping, changing the bearing step from 0.5 to 0.25 to 0.125 degrees gave 3, 3 and 2 detections in a host replay without coverage. Nearest horizontal distances were 349/209, 350/213 and 350/283 m respectively. No gate or deployment change. The new nearest-error diagnostic reports signed range bias, along-track and lateral errors relative to the line of sight, angular error in the world horizontal plane and distance to the moving outline for the same return. The primary score remains one-to-one against centres.

## Flank grid sensitivity (local, one sector)

The 12 km control record contains 24 bearings, 65 range knots over 14,301.75 m and 41 depths through 400 m. Against the configured synthetic water at time zero, halfway between range knots at stored bearings and depths, linear interpolation gave 0.009 m/s RMS and 0.217 m/s maximum absolute speed error. At the cold-sector ship's azimuth, over stored depths and range knots up to the ship, sampling the nearest bearing gave 1.693 m/s RMS and 13.81 m/s maximum error. Interpolating the two neighbouring speed fields gave 0.841 and 6.80 m/s. For the other ship both maximum errors were below 0.022 m/s. This compares speed fields, not interpolated travel times or detection accuracy.

A two-thread C++ microbenchmark used the saved 45-degree slice, 2,001 rays, 20 m receiver, target depth 4 m with 2–300 m interval and 3 dB margin. Range tables covered 11,600–12,000 m. Of 81 input ranges from 11,800 to 12,000 m every 2.5 m, 44 were outside the invertible part of every table and 37 were mapped. Coarser depth grids retained the 30, 50 and 100 m knots. Differences below are maxima over those 37 probes compared with 10 m in each dimension. None is an absolute error against physical truth.

| Range step (m) | Depth step (m) | CPU seconds | Range change (m) | Sigma change (m) |
|---:|---:|---:|---:|---:|
| 10 | 10 | 45.10 | 0 | 0 |
| 5 | 10 | 90.57 | <0.001 | 2.28 |
| 20 | 10 | 24.46 | <0.001 | 19.47 |
| 40 | 10 | 12.57 | <0.001 | 15.84 |
| 10 | 20 | 24.34 | 0.064 | 4.63 |
| 10 | 40 | 17.26 | 0.204 | 9.29 |
| 20 | 20 | 14.04 | 0.064 | 2.83 |

The uncertainty moved even when the nominal range barely changed. Keep the existing grid pending broader convergence evidence.

## Faster crossing calculation

The original 6299d6ec solver took 62.68 CPU seconds on the same 400 m band and 10 m grids. The derivative-reuse version took 45.10 s. The bracket predictor plus derivative reuse took 19.31 s, or 3.25 times faster than the original. All 81 outputs including uncertainty and mapping status agreed to 14 significant digits at fixed spacing. With both steps set to 20 m, the combined version took 6.87 s (9.12 times faster), with the 0.064 m range and 2.83 m sigma changes above. These are single trials on a shared VM, not whole-ping gains.

On the 192-range fan the combined prototype took 93.05 CPU seconds versus 306.31 before either change. The 17,834 arrivals matched exactly. A separate C++ stress test (mt19937 seed 142012, 300 random sections with 10 range nodes and 17 depth nodes, sloped beds, 40 launches per section, half limited by time) matched all 12,000 endpoints against the derivative-reuse version. It checked horizontal range, depth, time, sine, validity, surface and bottom counts and grazing angles as hexadecimal floats or integers. The host build also passed the six new Python-reference cases, 54 C++ live and eight Metal host checks.

## What carries over to uniform water

With a flat 400 m bottom and the first speed column repeated over all 65 range knots, the section selects the 1D solver. In the same 11,600–12,000 m band at 10 m spacing, median CPU time over 20 builds per version was 0.368 s on 6299d6ec and 0.373 s on 651f59e4. All 81 probes agreed to 14 significant digits in all trials. There was no measurable speedup here. A changing bottom can still select the 2D solver even if the water profile stays the same. Building tables on demand helps when there are distinct tables that go unused.

## Full-resolution first ping with on-demand tables

On 32-vCPU hosts, the study timed simulation, then off and auto processing of the same ping, with reverberation. Each job measured one ping. The study JSON matched the corresponding 6299d6ec baseline exactly in both cases. These timings include no grid change.

| Scene | Baseline (s) | On demand (s) | Tables built out of 24 | Table time (s) | Coverage (s) |
|---|---:|---:|---:|---:|---:|
| No wind | 2235.92 | 1637.19 | 4 | 117.44 | 1384.11 |
| Wind | 2369.44 | 1720.92 | 2 | 58.24 | 1395.20 |

Jobs 6b1d0f52cc12545d6564f501 and 6b1d0f52cc12545d6564f502 both completed with exit code zero.

## Combined changes at the original resolution

The 32-vCPU jobs applied the 651f59e4 code changes and phase timers. Both passed 11 preliminary checks and completed with exit code zero. Comparing the parsed study rows after excluding only the new nearest_error field gave exact equality with each original CPU row. These ratios cover one simulation plus off and auto processing of the first ping. They do not predict steady-state throughput with cached tables.

| Scene | Job | Imaging (s) | Tables (s) | Coverage (s) | Total (s) | Baseline / total |
|---|---|---:|---:|---:|---:|---:|
| No wind | 6b1d1826cc12545d65650f54 | 64.54 | 33.14 | 186.82 | 306.84 | 7.29× |
| Wind | 6b1d1826cc12545d65650f56 | 68.05 | 18.27 | 215.38 | 463.95 | 5.11× |

No-wind range biases changed from +194.85 to −27.65 m and +105.23 to +64.94 m when enabling sections. Bearing offsets stayed at +1.426° and −0.872°, leaving lateral errors of 286.64 and −180.19 m. Both misses remain at both gates. With wind the cold-sector return still moves from 101.88 to 42.97 m, giving one match at 60 m with sections enabled.

The original 6299d6ec CUDA comparison on A10G (6b1d0ca6cc12545d6564edf5) completed with exit code zero in 2984.48 and 3151.73 s per case, with one GPU and 24 CPU threads each. Both cases agreed with host match decisions at both gates. All reported distances differed by less than 0.0001 m. The different host hardware and thread counts prevent isolating GPU speedup. This job did not run the combined changes.

The local terraced FLS replay with six detections gave byte-identical detection JSON per engine. The C++ and Python host runs took 98.49 and 91.24 CPU seconds with the combined changes compared with 111.44 and 113.51 initially. Each timing is a single observation on a shared machine.

## Coarser grids across 24 bearings

The 24 speed fields, depth and range knots in the wind and no-wind records were identical. The local test used these fields once, independently building each sector over 11,600–12,000 m with the earlier 2,001-ray settings. Each sector had 81 probes between 11,800 and 12,000 m. All variants mapped the same 1,630 inputs and reported the same 314 outside the table. The columns below compare absolute differences from the 10 m baseline on mapped inputs. Range step here means table spacing. The ray integrator's maximum step stayed at 10 m.

| Table step | Depth grid | CPU seconds | Median range shift | 95th percentile | Maximum | Shifts >10 m | Max sigma shift |
|---|---|---:|---:|---:|---:|---:|---:|
| 10 m | 10 m | 480.48 | 0 | 0 | 0 | 0 | 0 |
| 20 m | 10 m | 248.62 | <0.001 m | 2.89 m | 94.13 m | 4 | 38.02 m |
| 10 m | 20 m plus knots | 302.96 | 0.028 m | 27.14 m | 94.27 m | 118 | 24.05 m |
| 20 m | 20 m plus knots | 166.73 | 0.028 m | 23.19 m | 94.27 m | 117 | 24.05 m |
| 10 m | 10 m through 100 m, then 20 m | 336.14 | 0.003 m | 0.10 m | 94.13 m | 56 | 26.53 m |

The 20 m depth grid retained 30, 50 and 100 m. CPU totals are single observations on a shared VM with four threads on baseline, combined and mixed-depth tests and two on the isolated changes. Two bearings with large differences (225° and 285°) also ran at 5 m table spacing with original depths. Two of 162 probes differed from 10 m by over 10 m, with a maximum of 92.45 m. The reference itself is sensitive to spacing. These differences do not measure error against physical truth.

## Coarse first-ping replays

Each 32-vCPU job simulated one full first ping at original resolution, retained 23 of 41 recorded section depths for live processing, then replayed the same samples with two table spacings. Timers confirmed 10 and 20 m table steps. The 65 horizontal water samples and 24 bearings stayed unchanged. Times below cover only auto live processing with coverage, excluding simulation and the off comparison. Baselines come from the earlier combined jobs. Each cell is a single run.

| Scene | Original (s) | Coarse depth only (s) | Coarse depth and table (s) | Time saved vs original |
|---|---:|---:|---:|---:|
| No wind | 285.09 | 203.06 | 191.51 | 32.8% |
| Wind | 302.44 | 196.44 | 189.38 | 37.4% |

Both coarse variants kept all four reported bearings and the same match decisions at 60 and 120 m. No wind still missed both centres and wind matched one at 60 m. Against the original, the largest reported range shift was under 0.064 m and the largest sigma shift was 5.35 m. The off comparison reproduced the original detections exactly. The wider probe results argue against making either grid change the default.

The first two jobs stopped before compilation when a test edit matched both range-map paths. The corrected experiment targeted the section path only. Jobs 6b1d1ee1cc12545d6565207a and 6b1d1ee1cc12545d65652079 each passed 11 preliminary tests and completed with exit code zero. No GPU or integration runs were part of this comparison.

## Section fan prefix reuse

Retaining the partial step at a previous output range changed subsequent arrivals. A local build with the copy at the shortened step disabled failed both new `SectionRayFan` tests. The original code and the corrected cache passed both. The tests compare a batch to independent single-range fans, with and without a bottom reflection, including a duplicate range and queries near a range knot. The live C++ suite passed 56 tests and the Metal host suite passed eight. Native Metal, CUDA, Python suites and whole-ping timing were outside this branch's checks.

The standalone benchmark uses 40 synthetic sections with seed 3499, varying bed depth, zero through five allowed reflections and 10 or 20 m maximum integration steps. Both builds use the same input sequence. Timing covers construction of the 115-ray fans. Arrival queries and hexadecimal text output are outside the timer. From the checkout root on Linux with GCC and OpenMP, run the following commands to compare this branch with its parent.

```bash
set -eu
export OMP_NUM_THREADS=1
out=$(mktemp -d)
git archive 17eed6a6 libs/live libs/core | tar -x -C "$out"
for tree in "$out" .; do
  exe="$out/after"
  if [ "$tree" = "$out" ]; then exe="$out/before"; fi
  g++ -std=c++20 -O3 -DNDEBUG -fopenmp -I"$tree/libs/live/include" -I"$tree/libs/core/include" \
    tools/benchmark_section_fan.cpp "$tree/libs/live/src/raytrace.cpp" -o "$exe"
done
for run in before after after before; do
  "$out/$run" > "$out/$run.out"
  wc -l "$out/$run.out"
  sha256sum "$out/$run.out"
done
cmp "$out/before.out" "$out/after.out"
```

On the shared Linux host with GCC 14.2.0 the two measurements of the original build were 14.1993 and 13.7157 CPU seconds, against 10.2271 and 7.42553 with step reuse. The ratio of mean times was 1.58. Each run emitted 64,741 rows with the same SHA-256 `539bfef24f0428b8089071c1881e2c6b089b04e81cc5be7364c5bb35d03a663a`. Floating-point and random input generation can vary across toolchains. Compare the two revisions on the same machine.

An earlier two-thread prototype on the 24 original 10 m sectors above matched all 1,944 printed probe rows at 14 significant digits. Its table builds used 365.80 CPU seconds versus the earlier four-thread 480.48. This single observation used different thread counts. Neither measurement establishes an end-to-end speedup.
