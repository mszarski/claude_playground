# The simulator: how it works and how far to trust it

Part of the handoff set (`README.md` in this directory is the entry point; `OUTPUTS.md` has the
gallery and the results tables; `SOFTWARE.md` the processing chain; `TESTS.md` the test suite;
`EXAMPLES.md` commands that run on a CPU). Written at decision D-181 (`docs/DECISIONS.md`); brought to
D-201 and the opt-in 3-D tier on 2026-11-26, and to D-225 (the merge `b88c458`: conformance alignments,
sediment penetration, elastic rock, engine selection and record) the same day, and to D-229 (the merge
`61cfb66`: the Williams-Jackson and Jackson-Briggs opt-ins, the sites' boundary scattering and
`reverberation: site`, the Doppler limits the Doppler scoping found) the same day, and to D-234 (the merge
`4057d65`: pulse trains and `source_energy_db`, the four Doppler scenes and what they found) the same day, and to
D-240 (the merge `8581533`: the `penetration: rough` cost cap, the scene `flank_patrol_doppler_tone`, the
`buried_objects` gallery entry regenerated) on 2026-11-27, and to D-245 (the merge `f40d4c3`: the two 12 km
large-submerged scenes, the simulator on the device in the Doppler GPU job, the tone scene simulated there)
the same day, and to D-250 (the merge `bda7c7d` of the sixth batch: the boundary reverberation's Doppler at
one frequency found, D-249; the correction of the tone scene's false detections, D-246; the
hyperbolic sweep through both simulator engines, D-247; the visualization's read-only scene trace and opt-in
taps, D-248) the same day, and to D-254 (the merge `e06fac8` of the seventh batch: the reverberation's Doppler
per frequency as the default, D-251; the tone scene recounted with it, D-252; the gallery regenerated, D-253)
the same day, and to D-261 on 2026-11-28 (the merge `08ddfab` of the eighth batch: the two deep-site scenes and what
they measured, D-260; the site's bubble law reaching the simulator only through the scene; the D-251-stale outputs
regenerated). **What the deep site found first (D-260):** with the planner's site, noise, absorption and surface in
the simulator, the class's hulls, whose five highlights resolve in range, come 3.8 to 6.0 dB under an unresolved
point of the same strength through the chain, so the planner's margins hold for a point only; the 1 s linear
baseline failed there at sea state 3 for the resolved hull (`docs/STATUS.md` open item 90). Brought to D-263 the
same day (the merge `e16e214` of the ninth batch): **since D-262 the 12 km baseline (`flank_long_range` and the
face builds) transmits a hyperbolic sweep of 2 s at 197 dB** (initially `{type: sampled, source: hfm}`, which was
5 to 17 times slower on a CPU than an analytic sweep; **made native analytic `WaveformType::Hfm = 4` (`type: hfm`) in `PingRecord` schema `1.1.0` in D-283 `5e8c65a`, removing the 5x–17x CPU slowdown and the `384 KB`/ping sampled replica**); the scenes that exist for the
linear sweep state the 1 s sweep by override (the three elevation scenes, `flank_12km_large_submerged`); the
trains and the 0.1 s builds are unchanged; FLS, SAS and flank records hash identical (D-262, D-283, `docs/STATUS.md` items
96 to 100, 111). Brought to D-267 the same day (the merge `cd620b4` of the tenth batch), to **D-272/D-273**, and to **D-289 / D-290 on `claude/gpu-sonar-suite-u289p5`**: the
depth study (D-266) found the stacked rows' depth dishonest in 100 m of water at 1 to 2 km on clean image-source
multipath; **D-268 (`c0ae437c`) and D-280 (`3c32d61`) fixed the stacked-row 24 m `lead` truncation, shoulder search and water-column fallback
(`sonar-4e2h`) and the multipath-timing exact replica, vertical slowness, carrier-fringe guard and F4 secondary-arrival guard (`sonar-1l0m`, `sonar-ehf2`)** (`0/60` dishonest deep-water cases on L4 job `6b0d455854072e8b717244ad`). The short-range mode (D-265; tracker and classifier observable windows fixed in
D-269, `40b88ebd`, wired into `buildspec.py` in D-281) runs two kinds of ping in one record set; **by default each ping is simulated on its own, and since
D-271 (`084ff30c`) opt-in `short_range.cross_ping` / `pings.cross_ping` synthesises preceding transmissions' echoes,
basin tails and boundary reverberation arriving in the next ping's window** (sign slip corrected: at range `R`, ping
`k - 1`'s scatterers sit at farther range `R + c dt / 2 = R + 3.19 km`, raising `shelf_100m_sand` background by at most
`+0.077 dB`). **Since D-272 (`M-1`, the owner: "yes implement on this branch"), `rayleigh_reflection`,
`elastic_reflection`, `fluid_transmission` and Bellhop/Bellhop3D `.arr` phases use the suite's `exp(+i omega t)` time
convention by default (`propagation.reflection_phase: exp_plus_iwt`, `+Phi` sub-critical phase advance: `0.59 dB` median
against exact 3-D Pekeris normal modes vs `4.44 dB` median under pre-D-272 `legacy_d36`), with opt-in `legacy_d36`
reproducing earlier records; all committed gallery, depth-range, Doppler and design outputs are regenerated on NVIDIA L4 (`D-273`, `D-275`, `D-279`, `D-280`, `D-283`, `D-284`), **D-291 to D-297** added an Apple Silicon Metal 3 synthesis backend (`libs/sim/src/synth_metal.{metal,mm}` with 48-bit `ds_float` `< 0.05 ps` delay accuracy, [`docs/METAL.md`](../METAL.md)), swath-wide cross-slope channelling warnings (`sonar-cu1g` closed), CUDA traces and WAVs for all 4 slow Doppler scenes (`job 6b0f647454072e8b71760e82`), and formed-beam 3-D corridor views across all shipped scenes (`sonar-08sh` closed), and **D-299 to D-303** added public ocean/seabed feeds (`environment_feeds.py`, `tools/fetch_environment.py`, `WOA23`/`GEBCO`/`Argo`/`CRUST1.0`, 75-term `TEOS-10` sound speed, `cast_anchor_local` live CTD blending, D-299/`sonar-mhu8` closed), non-singular `(U, W)` N-layer fluid-sediment reflection (`layered_reflection`, J&R Eq. `13.26` & App. M `M.36–M.47`, Bellhop `.brc` `Bottom Opt 'F'`/`'F~'`, elastic $W_{pp}/W_{ps}$ transmission, and `bounce.exe`/`krakenc.exe`/`scooter.exe` wave oracles, `sonar-3k1`/`sonar-hpzg` closed), 3-D `TriangleMesh` Kirchhoff `PO` + 2/3-bounce `SBR` + 30-bit Morton `MeshBVH` seabed shadow occlusion (`sim/mesh_targets.py`, D-301), and `receive.analog_filter` & `receive.impairments` (D-301). Two short-range scenes:
`flank_short_range_mode`, `flank_elevation_short_range`.

Swept against the tree on 2026-12-04 to D-337 (`sonar-ho7w`): the opt-in `refracted` tier and its ten scenes (D-332, D-337; sections 1 and 4), Fortran Bellhop built by the CMake build and bellhopcxx single-threaded by default (D-333), bellhopcuda opt-in (D-331), the stage timers and the HFM re-seed interval (D-330, D-335; default 8 on host and CUDA, 4 on Metal since D-338; section 7). Swept again after D-344 (`sonar-l9cf`): SPARC as a separate-process test oracle (D-343), the FLS scenes on Mills crosses (D-344), environment construction and ambient noise by component (D-342); 132 scenarios. Brought to **D-378** (2026-12-07): `z = 0` at the sea surface across all 132 scenes (D-352), own curved-ray tracer `own_rays.cpp` default across all 35 `eigenray` scenes (`paths: own`, D-355, D-361), `SPARC`-clean multi-caustic KMAH + $A_3/A_2$ duct regularisation in `refracted` (`0` `xfail`s, D-366), `196.6x` C++20 OpenMP `mesh_targets.cpp` & 2-stage zero-atomic GPU synthesis (D-367), `WorldTexture` K-clutter (D-371), 3-D relief/sediment/surface laws (D-374–D-376), sub-ping `PoseRingBuffer` maneuvering & 3-D Fermat ray-triad Doppler (D-377), and C++20 `acoustic_laws.cpp` (D-378).

Everything in this project that looks like a result is a result on simulated data. This file says
what makes that data, which parts were checked against what, and which parts are known to be wrong
or unchecked. Code: `python/gpusonar/sim/` (NumPy reference and orchestration) and `libs/sim` (the
C++, CUDA, and Apple Metal kernels behind it). Deeper documents: [`docs/PHYSICS_NOTES.md`](../PHYSICS_NOTES.md) (equations and
derivations), [`docs/SCENARIOS.md`](../SCENARIOS.md) and [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md) (all shipped scenes across geometry, 2-D, 3-D formed-beam and interactive WebGL views), [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md) and [`docs/REFERENCES.md`](../REFERENCES.md)
(every source with its status, plus Section 7 open acoustic/3-D specifications), [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md) (open simulator extensions, section 4), [`docs/SIM_CALIBRATION.md`](../SIM_CALIBRATION.md), [`docs/RESULTS.md`](../RESULTS.md).

Status words are those of `docs/REFERENCES.md`: **confirmed** (read in the source itself), **via
secondary** (read in an opened document that attributes it), **ours** (our derivation, tested as
stated), **unconfirmed** (in the code, not checked against any opened document).

## 1. What the simulator does not model, or gets wrong

Read this before trusting a number. Item numbers are those of `docs/STATUS.md`, "Open and known
wrong"; bd ids are issues in `.beads/issues.jsonl`.

**None of the owner's own data has been through it** (public open data sets were processed in D-313, `docs/calibration/*.json`). The simulator has never been fitted to, or compared with, a
recording from any of the sonars it simulates (issue `sonar-sul`, open, P1; `docs/tasks/REAL_DATA.md`).
The only measured data it has met are other people's channel soundings (section 5). Every sonar
config value marked `unconfirmed`, every sediment, every target strength and every noise level is a
placeholder or a class default until then.

| What | Consequence | Where recorded |
| --- | --- | --- |
| Objects default to clouds of point scatterers (`sim/scene.py`, D-41); 3-D `TriangleMesh` Kirchhoff `PO` + `SBR` + `MeshBVH` shadows are opt-in (`libs/sim/src/mesh_targets.cpp` `196.6x` C++20 OpenMP in D-367, `sim/mesh_targets.py`, D-301) | Default point-cloud objects show highlights, layover and speckle without coherent facet glints, multi-bounce corner traps or resonances; analytic smooth spheres/cylinders/plates/discs (`sim/targets.py`, D-65) and opt-in `type: mesh` / `{shape: mesh}` 3-D `TriangleMesh` models (`libs/sim/src/mesh_targets.cpp`, `sim/mesh_targets.py`, `D-301`, `D-367`: Gordon 1975 `via secondary` / Lavia et al. 2018 Eq. 1 `confirmed` planar-triangle Kirchhoff `PO`, Ling et al. 1989 `via secondary` 2/3-bounce ray-tube `SBR`, and 30-bit Morton `MeshBVH` target-cast seabed acoustic shadows in FLS and SAS) add coherent facets, multi-bounce retroreflection and seabed shadows, while structural elastic shell resonances and edge-diffraction wedges remain unmodelled (the PO integral carries the physical-optics part of an edge's return; no fringe/GTD term). Since sonar-r6hk the wreck and mine meshes of eight scenes carry a diffuse Lambert layer through `material` (strengths `ours, unconfirmed`: no published value was found) and are tessellated to a lambda/8 chord sagitta; facet roughness (`roughness_rms_m`, coherent loss) is opt-in, also by a named hull condition (`roughness:`, Schultz 2007 Table I Rt50; the Rt50 -> rms factor is ours; by default it acts on single-bounce facets only, so it barely moves the shipped hulls' in-scene level; opt-in `roughness_bounces: all` applies it at every SBR bounce too, sonar-h5es, `docs/tasks/SAS_IMAGE_QUALITY.md` sections 13 and 13.1) | `STATUS.md` "Simulator limits so far"; `PHYSICS_NOTES.md` Sec. 38; D-301, D-367 |
| Target strengths are assumed | The ship's +25 dB, every class in `configs/builds/targets/reference_classes.yaml`: placeholders. Detection ranges scale with them directly | `STATUS.md` open question 7 |
| Six propagation tiers; four in every scenario but twenty-three: the opt-in fifth (`eigenray3d`, six scenes) traces 3-D, the opt-in sixth (`refracted`, 17 scenes, counted from the tree by `tools/system_summary.py`, 2026-12-08: 13 of 2026-12-04 and four realistic-environment twins of sonar-umqd) curves paths through a depth-only profile | `free_field`, `image_source` (isovelocity; flat boundaries, and opt-in since `sonar-0nsi` a tilted bed and walls as any plane, exact for straight rays, no roughness or diffraction on those paths; both engines since `sonar-k9v7`), `sediment` (one refracted ray; `penetration: constant \| fluid \| rough` since D-212 and D-213, plus `D-375` `patch_correlation_m` along-track decorrelation: transmission and attenuation through the interface, the evanescent field below the critical angle, and opt-in roughness-scattered sub-critical penetration; the two buried scenes use `fluid`), `eigenray` (our C++20/NumPy `own_rays` tracer by default across all 35 scenes since D-361, `paths: bellhop` oracle; opt-in since sonar-pygu: transmission-loss fields coherent / incoherent / semicoherent with `tools/own_rays_tl.py`, geometric Gaussian beams `own_construction: gaussian`, a source pattern `own_source_pattern`, n2-linear / spline / PCHIP profiles; the option-by-option matrix against Bellhop in `docs/tasks/OWN_TRACER_CAPABILITIES.md`). Over a seamount the 2-D tier is 3.8 dB too loud on the flanks at 8 kHz against Bellhop3D (`tests/python/test_seamount_3d.py`, D-149). A fifth, opt-in tier `eigenray3d` (Bellhop3D run as a separate process, `sim/bellhop3d.py`, approved by the owner 2026-11-26) traces 3-D; six illustrative scenarios use it (`flank_seamount_3d` and the five of `sonar-d7sw`, section 4), and `D-374` added opt-in `Bellhop3DProvider.batched_eigenrays` 3-D relief reverberation. Its acceptance test against Bellhop3D's converged 3-D field takes about 8 minutes and runs only with `GPUSONAR_SLOW_ORACLES=1`. Since D-294 (`sonar-cu1g` closed), `reverb_relief.cross_slope_report` evaluates cross-slope across the swath footprint so canyon channelling (`flank_canyon_3d`, `+6.16 dB`, `2.02°` effective turn) warns while benign oblique sills (`flank_ridge_3d`, `-0.20 dB`, `0.88°`) do not over-warn. Why 3-D is the default nowhere: it changes the level only behind steep relief (−4.0 dB behind a seamount's flank) or down a canyon along the look (+6.2 dB), and adds nothing over a level bed (+0.002 dB), a 1° cross-slope (0.02 dB) or an oblique sill (−0.2 dB); measured, `sonar-d7sw`, table in `docs/tasks/PROPAGATION_3D.md` section 0. A sixth, opt-in tier `refracted` (`sim/refraction.py`, `sonar-xp9i`; both engines since phase 2, C++ `libs/sim/src/refraction.cpp`, `SPARC`-clean `0` `xfail`s since `D-366`) traces curved paths through a depth-only profile for FLS and SAS without an outside program; 17 scenes use it (four thermocline scenes and their isovelocity twins, D-332, the 3-D FLS thermocline scene and its twin, D-337, and three Mills-cross scenes of D-344 that take it by `base:` or name it: `fls_120k_thermocline_line`, `fls_120k_cross_narrow_thermocline` and its `_iso` twin; and four realistic-environment twins of sonar-umqd, `fls_120k_transit_realenv`, `fls_170k_traffic_realenv`, `sas_auv_multipath_realenv`, `sas_auv_mesh_multipath_realenv`; section 4; `docs/tasks/FLS_REFRACTION.md`) | `sonar-6c8` explained (D-197, corrected by D-199); `sonar-rcq` (done, D-202) packages P1 to P6 in `docs/tasks/PROPAGATION_3D.md` |
| Range-dependent water is rings about the sonar (D-110) | Since D-308 (`sonar-pup`) a front lying across a map can be given per bearing at the `eigenray` tier (opt-in `ocean_3d`: `front`, `internal_waves`; one 2-D section per azimuth bin, `flank_12km_ocean_front`); horizontal refraction across it is not modelled. Only the `eigenray` tier (`own_rays` or `Bellhop`) has range-dependent water; `refracted` takes a depth-only profile (`profiles_by_range` not built, D-332); the other tiers use the local speed and warn | item 26; D-308 |
| Arrivals are cut by energy with a cap (D-105, D-137; 64, kept by the owner after 128 was measured: `RESULTS.md` "The arrival cap: 128 tried, 64 kept"; ranking after the wind's loss is written but off, `docs/tasks/HANDOFF_sonar-emsw.md`) | `flank_12km` leaves out 1.4 % of a point's arrival energy at the cap of 64 (measured in `EXAMPLES.md` example 5; `SCENARIOS.md` says 1.5 %), `flank_env_gravel_30m` 14 % | item 22; `sonar-9b8` (open): the rule lowers the gravel-water peak 3.3 dB |
| 9 Bellhop scenarios reflect eigenrays from a flat surface in a windy sea; 21 simulate a bottom the record does not mention (D-101's counts; at D-245, 23 files name `propagation.wind_speed` under `environment_overrides` and 40 state `water_depth_known: false`) | Kept on purpose so records did not change; each is named under `environment_overrides` in its file (D-101) | item 21 |
| A scenario's sound-speed profile is written into its records (`sonar-iiql`, 2026-12-08) | `environment/profile_depth` / `profile_speed` carry the local (range-0) profile, so the live chain maps echo time to range through it by default (`chain.range_mapping`). `environment: {profile_known: false}` writes none (the vehicle did not measure one: the one-speed bias case). Records of scenes without a profile are unchanged | `docs/tasks/PROFILE_RANGE.md` |
| Reverberation Doppler was one shift at the centre frequency (found 2026-11-27, `sonar-l8yp`; fixed the same day, the owner: "FIx it") | Until 2026-11-27 each sector (or bistatic component) was shifted as a whole by `2 (v . u) fc / c`, exact at the record's centre frequency only; a line at f should move by `2 (v . u) f / c` (TR 0702 eqs. (63)-(64)). On a wide band the edges were off by (f - fc) / fc of the shift (4-6 kHz: 20 %); a 6.5 kHz tone on the 4.0-6.6 kHz train saw the still water at 0.815 of its physical ridge, which made the tone path's false detections of `flank_12km_large_submerged_tone`. Now the default is `doppler: per_frequency` (each sector's pulse time-scaled; both engines and the CUDA sum, which built and passed in the GPU suite of D-254); `doppler: centre` reproduces every earlier record bit for bit. **What moved, worst first (D-251):** on the regenerated gallery `fls_170k_traffic` gains one mover not on a moving object (`sonar-4pon`) and `flank_env_gravel_30m` loses one confirmed track (3 -> 2); the 12 km tone-and-sweep scene's compressed beam reverberation is 1 to 7.8 dB lower 6 to 18 degrees off broadside; whole-record levels on the 21 moving-platform scenes within 0.1 dB; the generator 1.0 to 1.14 times slower in C++, 1.1 to 1.4 in NumPy. The gallery and all D-251-affected Doppler, 12 km and validation JSONs are regenerated (`D-253`, `D-260`, `D-273`, `D-275`, `D-279`, `D-283`; `sonar-rar0`, `sonar-n8ho`, `sonar-tmvu` closed) | `docs/PHYSICS_NOTES.md` 14.7; `test_reverb_doppler.py` |
| Scattering-function reverberation: flat boundary, horizontally stratified medium, incoherent eigenray pairs, one Doppler shift per echo, new noise every ping (opt-in `WorldTexture` spatial K-clutter since D-371; C++20 `acoustic_laws.cpp` since D-378) | No waveform phase coherence ping-to-ping: wrong for a still sonar over a still bottom. By default monostatic, uniform boundary, Gaussian statistics; `geometry: bistatic`, `strength_map`, `statistics: {model: k}` and `texture` (`WorldTexture`, `python/gpusonar/sim/reverb.py`, `libs/sim/src/reverb_cuda.cu`, D-371: spatially persistent world-frame gamma K-clutter) lift those; on a bistatic item `bathymetry` (relief, D-73, plus D-374 `max_bounces`, separated TX/RX ground points, and `eigenray3d`) and `scatterer_motion` (D-72) lift the flat boundary and the still scatterers. Coarse boundary laws and `build_reverb_power` run in OpenMP C++20 (`libs/sim/src/acoustic_laws.cpp`, D-378) | `STATUS.md` "Simulator limits so far"; D-371, D-374, D-378 |
| Surface reverberation has no Doppler spread at long range (D-228) | `scatterer_motion.wind_speed` moves the scatterers vertically only, so every surface-limited gain of a Doppler-resolving waveform measured on simulated data is an upper bound; no source read in the repository gives a model | `STATUS.md` item 59; `docs/tasks/DOPPLER.md` package D1 |
| `source_level_db_rms` scales the pulse before its window (D-228) | A tapered pulse's true RMS level is below the key's: a Hann CW at the same key carries 0.39 of the energy (free field, ours). It matters when tones and sweeps are compared at one key. Since D-231 the key keeps that meaning and the opt-in `source_energy_db` states the energy at 1 m instead (the level derived; measured on a free-field echo within 1e-3 dB); the four Doppler scenes use it | `STATUS.md` "Simulator limits so far"; `docs/tasks/DOPPLER.md` section 2.3 |
| Reverberation over relief (`D-374` opt-ins) | By default (`max_bounces: 0`), legs with a bottom bounce before the scattering cell are left out (5 to 6 dB low beyond five water depths over a reflective level bed); opt-in `max_bounces > 0`, separated bistatic TX/RX ground points, and `eigenray3d` (`Bellhop3DProvider.batched_eigenrays`) lift those in `reverb_relief.py` (`D-374`). Shadowing uses straight rays; the scattering-function reverberation over a tilted image-source bed is refused | same; `sonar-7iy`, `sonar-3rnh` (`D-374`); `docs/tasks/PROPAGATION_3D.md` P1, P5 |
| Bellhop's arrivals over a piecewise-linear bed (D-197, D-199) | Over relief Bellhop's arrivals output depends on how the bed file is written. On the three `fjord_*` beds as shipped the summed arrivals agree with Bellhop's own loss run within 0.2, 0.3 and 1.1 dB at the target; the 2-row scenario's 2.7 dB from the loss run is its limit of 12 arrivals, not the bed. Kept; whether the 2-row scenario keeps that limit is the owner's | `sonar-2e9e`; `docs/tasks/PROPAGATION_3D.md` question 9 |
| `fls_170k_transit` reverberation | 1 to 1.5 dB off its expected power over the second half of the record; cause not investigated | item 32 |
| Time spreading of bounce paths (`D-376` steep-angle opt-in) | The default decay-time rule (`D-217`, Dahl 1996 large-scale slope law) reads 1.89 over `SPACE'08` above 12° grazing (1.68 overall, 0.96 below); since `D-376` opt-in `slope_tail: two_scale` addresses the `SPACE'08` steep decay tail. Small-angle geometry, no shadowing. The coherent-phase wander is linear within a ping | items 27, 28, 47; D-376 |
| Boundary models (`D-300`, `D-375`, `D-376`) | **Against Gallaudet's (2001) printed values at 68 kHz and 3 m/s wind (D-193), `bubble_layer_surface` lay above the data, by 3.4 dB at 44-66° grazing and 13.0 dB at 27-38° with `apl_1994`, so "a lower bound" is no longer said of it against data** (it is still true of the positive term it omits); since D-216 its default extinction is `dahl_1997` (−44.4 / −43.7 dB against the printed −41.5 / −51.3: −2.2 and +6.9 dB); **since D-376 opt-in `bragg_capillary` (`whitecap_onset_m_s`, `68–750 kHz`) and `dahl_1999_bistatic` directional wave slopes extend high-frequency and bistatic surface scattering**. **Opt-in N-layer fluid-sediment reflection (`layered_reflection`, `< 1e-14` C++/Python parity, `2.1e-6` vs `bounce.exe`), J&R Eq. `13.26` rough perturbation, App. M `M.36–M.47` stratified volume scattering, and Bellhop `.brc` (`Bottom Opt 'F'`/`'F~'`) were added in D-300 (`sonar-3k1` closed), elastic $W_{pp}/W_{ps}$ transmission & `CRUST1.0` rows in `sonar-hpzg` closed, and 3-D anisotropic power-law sediment volume `volume_model: spectral_3d` + `J&R (13.78)` composite-roughness validity warnings & Wagner `pi^(-1/2)` pin in D-375**; the composite split is ours; small-slope stays the default (the owner; repeated D-229) | `REFERENCES.md` sections 3, 4; `docs/references/CONFORMANCE.md`; D-300, D-375, D-376 |
| Sediments | 20 named sediments with per-parameter provenance are class defaults, not site values; five named site rows (Gallaudet 2001; Jackson and Briggs 1992 ×3; Williams and Jackson 1998, its sigma2 ours) are one site each (D-209, D-224), plus two `CRUST1.0` (`Laske et al. 2013`, `confirmed`) elastic basement rows (`crust1_oceanic_basalt`, `crust1_continental_basement`, D-300); the seven soft rows carry `sigma2_range` [0.0008, 0.005] for information; grain-size input defaults to the printed relations (D-209: up to 0.68 dB from the table interpolation; Gallaudet's printed density missed by 7.5e-5, D-223); `rock` and `pebbles` carry a Lambert parameter (pebbles' is flagged unconfirmed) | `configs/sediments.yaml`, D-88, D-132, D-209, D-224, D-300 |
| The sediment fit tool fits with small-slope since A10 (D-210) and the `--sediment` row's grain-size prior (D-211) | Without prior bounds a small-slope fit can over-claim on one-frequency, volume-dominated data (5 of 10 silt draws flagged nothing); with the default prior, w2 or gamma2 ends on a bound in 8 of 10 draws and the tool says so. A fit takes 7.5 s against 0.2 s | items 30, 51 |
| The sediment tier below the critical angle | With `fluid` the evanescent field is 80 to 95 dB too quiet against measured sub-critical penetration; the default `constant` 20 to 30 dB too loud; the opt-in `rough` lies inside the book's measured range (along-track spatial world-patch decorrelation tracked in `SIM-6` `sonar-zl0i`); since D-236 `roughness.max_pairs` (default 1 000 000, ours) raises before any pairing, never truncates. The shipped buried scenes (1700 m/s) have no sub-critical point | D-212, D-213, D-236; `sonar-zl0i`; items 48, 57 |
| A placeholder sound speed in the reverberation bindings | `kSoundSpeedNotUsed`, 1500 m/s, in `python/bindings/bind_simcpp.cpp`; several study tools keep their own `1500` | item 31 |
| The basin's late reverberation tail (D-106) | No Doppler; none behind the direct sound or the boundary reverberation; its numbers are one fjord, one night, 4 to 8 kHz | `STATUS.md` "Simulator limits so far" |
| Direct sound and receiver overload (D-125) | The model exists; no hardware value in it is measured. The projector is one point source of the stated level in every direction and across the whole sweep: the Neptune T170 ring (D-320) and its vertical stacks of two and four are not given a beam pattern, so a ring's weak radiation along its vertical axis, where the rows sit above it, is not simulated and the direct sound is overstated by an amount not on record. Since D-321 the face sonars put the projector at the bottom centre of the face, `transmit.lever_arm: [0, 0, 1]` (208.7 dB re 1 uPa, +38.3 dB over full scale at the nearest hydrophone of the 3 x 32, `docs/design/direct_sound_study.json`); the scene figures were drawn with the former `[4, 0, 0]` | `SCENARIOS.md`, direct-overload group; `docs/handoff/HARDWARE.md` section 1, rows 6 and 7 |
| The Mills-cross FLS transmit line (`sonar-v3at`) | The line is a continuous aperture's sinc on a cone about its axis (`core/directivity.hpp` `line_directivity`), time-delay steered; no element patterns, coupling, shading or per-element errors; the configured source level is the default beam's (`transmit.default_beam`) and any other beam's is scaled by its driven elements at equal per-element drive, `20 log10(n / n_default)` dB (`sonar-z7v9`, ours: the in-phase axial sum; no mutual radiation impedance, no per-element drive limit), so `v5` is +12.04 dB over `v20` on every cross and narrow mode on `fls_120k_cross` and `fls_400k_cross` is 12.04 dB louder than in D-344 (the link budget in `docs/DESIGN.md` Sec. 5 is the default beam's). Imaging's optional transmit weighting (`directivity_weight`, `fov_factor`, off by default) still treats a steered ping's transmit as a tilted element. `recon.mills_cross.cycle_images` compresses with a Hann replica by default (`sonar-z7v9`; three echoes 0.2 m apart: within 0.13 deg, against 1.44 deg off with the rectangular replica, which stays selectable). Narrow mode needs the same scatterer in a pixel across a cycle: a target's own motion between pings smears its elevation (ownship motion is taken out by `recon.mills_cross.cycle_images`). Coded transmit (several beams a ping) is not built (`sonar-j530`) | `docs/FLS_3D_DESIGN.md` Sec. 7.0; `tests/python/test_mills_cross.py` |
| The two faces (D-322) | The shipped scenes run the default 3 x 32 (`flank_long_range_3row` of build `flank_face_3x32`, 96 channels). The 3 x 40 alternate (`flank_long_range_3x40*` of builds `flank_face_3x40`, `_2ring`, `_4ring`, `_8k`, `_ss5`, 120 channels) has no scenario: it was simulated by putting a build's sonar in place of `flank_12km_deep_sea_state_5`'s (`tools/doppler_gpu_runs.sh` `deep12`, `GPUSONAR_DOPPLER_DEEP12_BUILDS`), five seeds, on an L4. Its ambient noise between hydrophones is drawn with the isotropic coherence (the default), so the simulated row gain is the true directivity index (13.8 dB at 5 kHz), not 10 log10(40) | `docs/tasks/FACE_3X40_STUDY.md` |
| `fls_300k` analogue gain ramp | A placeholder so that a 300 m echo registers in 16 bits; flagged unconfirmed in its config | `STATUS.md` |
| Each ping is simulated on its own by default (D-265; opt-in `cross_ping` since D-271) | With `cross_ping` off (default), one ping's echoes arriving in the next ping's window are not made. With opt-in `short_range.cross_ping` or `pings.cross_ping` (`084ff30c`), `simulate_ping` and `run_scenario` synthesise up to `lookback_pings` preceding transmissions' `scene` echoes, `basin` tails and `reverberation` items in pre-TVG/pre-ADC units (`platform.motion` refused). At long-ping range `R`, the preceding short ping's scatterers sit at `r_short = R + c dt / 2 = R + 3.19 km` (`+0.077 dB` max diffuse rise on `shelf_100m_sand`; discrete ridges or convergence zones at `R + 3.19 km` can still matter) | `docs/design/short_range_mode.md` section 8; D-271; `sonar-qsna` |
| Sub-critical bottom reflection phase sign, fixed; outputs regenerated (D-272, D-273, D-279, D-280) | Until D-272 (`M-1`), `rayleigh_reflection`, `elastic_reflection` and `fluid_transmission` returned Jackson and Richardson's `exp(-i omega t)` `-Phi` phase un-conjugated inside an `exp(+i omega t)` synthesiser, and D-36 conjugated `bellhop.py` (`-1j`) to match it (4.44 dB median / up to 22.7 dB coherent TL error against exact 3-D Pekeris normal modes). **Fixed as the default since D-272** (`propagation.reflection_phase: exp_plus_iwt`, `+Phi` / `+1j` across `libs/sim`, `libs/live`, `sim/propagation.py`, `sim/bellhop.py`, `sim/bellhop3d.py`; `0.59 dB` median against exact Pekeris modes); `reflection_phase: legacy_d36` reproduces pre-D-272 records bit for bit. All committed gallery, depth-range, Doppler and design outputs are regenerated on NVIDIA L4 (`D-273`, `D-279`, `D-280`, `D-283`, `D-284`) | `docs/PHYSICS_NOTES.md` Sec. 34; D-272, D-273, D-279; `test_reflection_phase_study.py` |
| Navigation & maneuvering kinematics (`PoseRingBuffer` in D-377) | Sway and heave unknown to navigation, DVL altitude noise, rail position errors and attitude rates are simulated, and since `D-377` opt-in sub-ping `PoseRingBuffer` (`libs/sim/include/sonar/sim/pose_buffer.hpp`, `python/gpusonar/sim/simulator.py`) populates `navigation.ins` across `[t_tx, t_rx_end]` (`100 Hz`), evaluates retarded target hit-time `t_hit` and `rx_pose` separately, and computes 3-D Fermat ray-triad Doppler (`libs/sim/src/paths.cpp`). An along-track (surge) error is not simulated (estimating one is issue `sonar-7k2`), nor a drifting INS, nor a navigation-to-sonar clock offset | `sim/simulator.py` `simulate_collection`; `libs/sim/include/sonar/sim/pose_buffer.hpp`; D-377 |
| What no scenario has | Wall multipath in the gallery pool scenes (`pool_fls_p4_2v_walls`, not in the gallery, has it); bounce paths to objects in the free-field FLS sea scenes (the four at `image_source` have first-order ones); multipath in a gallery SAS scene (`sas_auv_multipath` has it); waves that move as waves; a long-range clutter scene (`sonar-kal`); a sampled transmit pulse in a shipped scenario | `SCENARIOS.md` "What no scenario has yet" |
| Parts still in NumPy (`D-367`, `D-378` moved `mesh_targets` & `acoustic_laws` to C++20; remaining tracked in `RTSIM-6` / `RTSIM-7`) | Ambient noise (2.0 s of a 15 to 31 s ping), the reverberation's random draws & fine-law evaluation (`RTSIM-6`), time spreading's taps, scene modifiers, ADC, board clocks. Path pairing has no CUDA or Metal backend | `RESULTS.md` "What in the simulator still runs in NumPy"; D-367, D-378 |

Milestone 12 (`sonar-dzu`, realistic propagation and reverberation) and `sonar-k7m` (closer to SST)
were closed on 2026-11-25 after an audit against the code, tests and decisions: every listed item is
done in open-literature form, as far as open literature allows (the APL-UW boundary models as published
cannot be: TR 9407 is distribution-limited and unread). **Of the 13 Bucket 3 acoustic & 3-D propagation extensions in [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md) Section 7 and [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md) Section 4, 4 are closed in `.beads` (`sonar-rcq` in D-202; `sonar-hpzg` elastic rock provenance & `W_pp`/`W_ps` shear transmission and `sonar-3k1` open-literature `(U, W)` layered seafloor in D-300; `sonar-pup` per-bearing fronts in D-308) and 9 more are code-complete through `D-368` and `D-374`–`D-376`** (`sonar-ya2c` SAS `nadir_blank_factor` & `multipath_suppression: auto` in D-368; `sonar-3rnh` & `sonar-7iy` `eigenray3d` relief reverberation, `max_bounces`, and separated TX/RX ground points in D-374; `sonar-zl0i`, `sonar-uc2c` & `sonar-cct8` sub-critical along-track patch decorrelation, composite-roughness Wagner `Lambda` & anisotropic sediment volume in D-375; `sonar-xtqu`, `sonar-64sm` & `sonar-9le` steep-angle curvature time-spread, Dahl `W12` & `68–750 kHz` `capillary_spectral` surface scattering in D-376), leaving **3 remaining open acoustic/3-D items** (`PROP-1` `sonar-9b8` gravel arrival-energy truncation, `PROP-2` native C++20 3-D horizontal-refraction ray tracer, and `SIM-2` `sonar-kal` horizontal surface-wave orbital Doppler & clutter scene). Other open simulator issues: `sonar-sul` (real data, P1), `sonar-yus6`, `sonar-6t5`, `sonar-6fc`, `sonar-ugc`, `sonar-f3mi`, `sonar-5bf2`, `sonar-2e9e`, `sonar-ttr1`, `sonar-i28`, `sonar-egj`, `sonar-l6j` (`sonar-cu1g` closed in D-294; `sonar-80b` closed by D-198).

## 2. The pipeline

![simulate_ping, stage by stage](../simulation_setup/ping_pipeline.png)

How a ping is set up (frames, lever arms, where each tier's rays start and end, how the two legs become an echo,
with figures and worked examples): [`docs/SIMULATION_SETUP.md`](../SIMULATION_SETUP.md). What is not equivalent
between tiers, families, engines and backends, scenario by scenario: [`docs/SYSTEM_SUMMARY.md`](../SYSTEM_SUMMARY.md).

One function runs a scenario: `run_scenario` in `python/gpusonar/sim/simulator.py`. It returns
ping records in the one record format (`docs/RECORD_FORMAT.md`), and the processing chain that
reads them is the chain that reads a recording: the simulator hands over nothing a real sonar
would not (true clock errors, true element positions and the true trajectory are used for
synthesis and then removed or kept beside the records as `truth`).

```mermaid
flowchart TD
  Y["scenario YAML<br/>configs/scenarios/NAME.yaml<br/>config.load_scenario_config (base:, overrides)"]
  E["one environment per site<br/>environment.resolve, apply_to_scenario<br/>configs/environments, configs/sediments.yaml"]
  S["sonar model<br/>SonarModel.load(sonar, sonar_overrides)<br/>configs/sonars"]
  SC["scene: scatterers, targets, seabed, surface facets, volume<br/>sim/scene.py build_scene, sim/targets.py<br/>rng = default_rng(seed)"]
  P["propagation provider: sim/propagation.py make_provider(fidelity)<br/>free_field | image_source | sediment | eigenray | refracted"]
  BH["Bellhop, a separate GPL-3 program<br/>sim/bellhop.py BellhopProvider<br/>(also the oracle of the image-source tier)"]
  W["optional wrappers<br/>timespread.wrap (rough-boundary spreading)<br/>basin.attach (late tail)"]
  subgraph PING["per ping: simulator.simulate_ping"]
    A["scene.evaluate, scene.visible (shadowing)<br/>two_way_paths: eigenray pairs, amplitudes, range rates"]
    K["echo synthesis: Doppler, spreading, absorption, beam patterns<br/>core.synthesize_into (C++ / CUDA kernel)<br/>sim/waveform.py synthesize (sampled pulse)"]
    R["boundary and volume reverberation<br/>sim/reverb.py add_reverberation<br/>strength laws: sim/bottom.py, sim/surface.py"]
    O["one-way sources, projector's direct sound<br/>sim/sources.py add_sources, direct_arrival"]
    C["sync reference, board clocks, channel errors<br/>sim/receiver.py add_reference_signal, apply_channel_errors"]
    N["ambient noise<br/>sim/noise.py (Wenz fit, coherence, K, alpha-stable)<br/>sim/noise_fit.py (fitted to a recording)"]
    F["front end: gain ramp or overload model, ADC<br/>sim/receiver.py apply_hardware_tvg, apply_front_end, apply_adc"]
    A --> K --> R --> O --> C --> N --> F
  end
  NAV["platform motion and navigation errors<br/>simulate_collection: sway, heave, DVL noise<br/>platform.legs, raster, rates"]
  REC["PingRecord list (+ truth beside it)<br/>core.RecordWriter: NAME.h5"]
  CH["the same chain as real data<br/>recon.prepare, fan_image, sas_image; motion.estimate_motion<br/>live.LiveChain / libs/live; pipeline.run"]
  Y --> E --> P
  Y --> S --> PING
  Y --> SC --> PING
  P -. "fidelity: eigenray" .-> BH --> W
  P --> W --> PING
  NAV --> PING
  PING --> REC --> CH
```

Notes on the diagram, each checked in `simulator.py`:

- **Bellhop is never linked.** It is an external program run as a separate process
  (`GPUSONAR_BELLHOP` names it; else the built-in Fortran `bellhop.exe` / `bellhop3d.exe` that the CMake build
  fetches at the pinned revision and builds into `python/gpusonar/_bin` when `gfortran` is installed, option
  `SONAR_BUILD_BELLHOP`, default ON, sonar-vuey, `docs/OPEN_SOURCE.md` 3.18; else PATH. `tools/build_oracles.sh` builds it alongside `Bellhop3D`, `KRAKEN`, `Kraken/bounce.exe`, `Kraken/krakenc.exe` + `field.exe`, `Scooter/scooter.exe`, `Scooter/sparc.exe`, and with `--bhc` `bellhopcxx` and `bellhopcuda`). Which program runs: `GPUSONAR_BELLHOP` (Fortran `bellhop.exe` by default; `bellhopcxx` or `bellhopcuda`, the CPU and CUDA builds of A-New-BellHope/bellhopcuda, only when named there, or as a warned PATH fallback after Fortran, cxx before cuda, refused under `GPUSONAR_BELLHOP_NO_FALLBACK=1`); the provider records it as `program`. They do not give Fortran's arrivals bit for bit: multi-threaded they do not merge arrivals (sonar-249n, `docs/tasks/BELLHOP_PROGRAMS.md`). Since sonar-vuey the simulator runs bellhopcxx as `-1 -mem=1GB` (one thread: it merges, matching Fortran's chain results within 0.03 dB on four scenes, D-331, and is repeatable); `GPUSONAR_BHC_ARGS` replaces that when set (empty: multi-threaded as before); bellhopcuda is unchanged (multi-threaded; its results differ from Fortran's and are not repeatable). The provider records the arguments as `program_args`. It has two roles: the ray
  tracer of the `eigenray` tier (without it those scenarios and their tests skip; Bellhop3D runs the opt-in `eigenray3d` tier of six more: `flank_seamount_3d` and the five 3-D scenes of `sonar-d7sw`), and
  the oracle the `image_source` tier is tested against. KRAKEN, `bounce.exe`, `krakenc.exe` + `field.exe`, `scooter.exe`, `sparc.exe` (pulses in the time domain, since
  sonar-1a0t), Bellhop3D and PyRAM are separate-process / test-only oracles
  (`tests/python/kraken_oracle.py`, `bellhop3d_oracle.py`, `test_ram_crosscheck.py`, `test_wave_oracles.py`,
  `sparc_oracle.py` with `test_sparc_oracle.py`).
- **Two engines.** Path pairing, reverberation and sampled-pulse synthesis exist in NumPy and in
  C++ (`sim/engine.py`): `engine="numpy"` or `GPUSONAR_SIM_ENGINE=numpy` selects the reference.
  Analytic-pulse synthesis is C++ only, on the host or on CUDA (`backend=`). Since D-219 an explicit
  `cpp` without the C++ simulator raises `EngineUnavailable`; the default falls back to NumPy with
  one warning a process; a module older than the sources raises `StaleModuleError` naming the binding.
  Since D-220 the run's engine reaches every provider the simulator builds itself, and every record
  says which engine ran each stage: `metadata.extra_json` `{"gpusonar": {"engine": {"eigenrays",
  "pairing", "synthesis", "reverberation"}}}` (`sim/engine.py` docstring; schema unchanged).
- **Order inside a ping** is the order of the boxes; `taps.sim_capture(dir)` saves the samples
  after each stage (`echoes`, `reverberation`, `reference_and_clocks`, `noise`, `hardware_gain`,
  `adc`) for inspection (`docs/ARCHITECTURE.md`).
- **Truth is removed.** Board clock errors drive synthesis and are then cleared from the record
  (`_set_board_clocks(truth=False)`); with `platform.motion` the record's pose is the nominal track
  unless `nav_knows_disturbance`; overload truth is returned beside the records
  (`ScenarioResult.front_end`), never in them.
- **A written file** (`run_scenario(..., output=path)`) holds the records, the scenario as typed
  (`config_yaml` attribute) and a `truth` group (platform and scatterer positions, velocities,
  amplitudes, the fidelity tier, labels). `EXAMPLES.md` example 2 shows one.

## 3. The models

"PN" is `docs/PHYSICS_NOTES.md`; "RES" is `docs/RESULTS.md`. Agreement numbers are quoted from RES
unless marked "measured here" (run for `EXAMPLES.md` on this tree, CPU).

| Model | Code | Equation or description | Source and status | Scenario keys and defaults | Validated by | Agreement |
| --- | --- | --- | --- | --- | --- | --- |
| Echo synthesis: delay, Doppler, spreading, both directivities | `libs/sim` kernel via `core.synthesize_into`; sampled pulses `sim/waveform.py` (since D-231 also pulse trains: `source: train`, tone, sweep and gap segments built as one sampled envelope, `build_train`) | PN 3 (one-way chain, variable delay), 15, 19 | TR 0702 Sec. 8-9: confirmed; the analytic-pulse kernel and the four-pass arrival-time solve: ours (D-83); the train's construction and energy accounting: ours (D-231); the comb's Schroeder phases: unconfirmed (not read in this repository, as the code says) | `sonar` config `transmit.waveform`; `segments`, `energy_share`, `source_energy_db` (opt-in); `synthesis.beam_floor_db` (off) | `test_sim.py`, `test_sampled_waveform.py`, `test_sampled_engine.py`, `test_pulse_train.py` (a one-segment train is today's sweep bit for bit; C++ against NumPy 6.0e-8 rms on a train with beams, absorption and motion) | delay within 0.01 carrier period; amplitude 0.5 %; arrival time with a 30 m/s receiver within 0.2 µs; Doppler within 0.2 % (RES "Simulator") |
| A steered transmit line (Mills-cross FLS, opt-in narrow beams; `sonar-v3at`) | `core/directivity.hpp` `line_directivity` in the synthesis kernel (host, CUDA; Metal shader unrun on Apple hardware) when the record's beam block (`metadata.extra_json` `gpusonar.transmit_beam`) names a steer, `synthesize_into(tx_line=)`; NumPy `transmit_beams.line_pattern` (sampled synthesis, reverberation, beam floor) | `sinc(0.886 (f / f_c) (d . a - b . a) / bw_el)` times the element's azimuth factor: a cone about the line axis `a` through the steered boresight `b` | the uniform line's pattern in sin-space: Urick 1983 Ch. 3, via secondary; the cone form and time-delay steering: ours | `transmit.line`, `transmit.beams`, `transmit.schedule`, `transmit.default_beam` (`docs/CONFIGURATION.md`); default schedules unsteered (the element pattern, which equals the cone there); every cross offers `v20` and `v5` (`sonar-z7v9`) | `test_mills_cross.py` (24 point projectors summed; both engines; CUDA against host in the GPU job) | axis within 0.01 deg, -3 dB width within 2 %, main lobe within 0.2 dB of the 24-element sum (ours) |
| Free field | `propagation.FreeFieldProvider` | direct path, 1/r | standard | `fidelity: free_field` (the default when `fidelity` is left out) | `test_sim.py` | flank echo level at 1 km against SL − 2TL + TS within 0.7 dB |
| Isovelocity images | `propagation.ImageSourceProvider` | PN 2.2 (straight-line model) | TR 0702 Sec. 5.4: confirmed; Rayleigh fluid-bottom coefficient: standard (an elastic bottom when it has a shear speed: J&R (9.34)-(9.40), confirmed, D-214); the energy rule for bounce order: ours (D-105); the general construction runs in C++ too since D-205; an `{axis, position}` wall takes only axis 0 or 1 (D-219) | `fidelity: image_source`; `propagation: {surface_z: 0, bottom_z, bottom \| bottom_coefficient (no default, D-104), max_order \| arrival_floor_db: 20, max_order_cap: 8, walls}`; opt-in (`sonar-0nsi`, ours): `bottom_slope`, walls as `{point, normal, coefficient[, bounds]}`, `wall_order` (`PHYSICS_NOTES.md` section 30) | `test_propagation.py` against Bellhop, Pekeris waveguide; `test_propagation_defaults.py` | coherent TL 0.06 dB median, 0.4 dB worst; first four delays within 2 µs (RES); measured here: 0.062 / 0.392 dB, 1.92 µs (`EXAMPLES.md` example 11) |
| Curved paths in a depth profile (opt-in, `sonar-xp9i` phase 1) | `refraction.RefractedProvider` | PN 47 | closed form per layer and ray-tube spreading: ours (derived, PN 47); caustic phase: one passage confirmed against Bellhop (phase 2, PN 47.10), more than one not counted; boundary models: the image-source tier's, at the curved grazing angle | `fidelity: refracted`; `propagation: {profile (from environment.profile), bottom_z, bottom \| bottom_coefficient, max_order \| energy rule, max_turns: 2, caustic_clip: 10, absorption (filled), temperature_profile}`; both engines since phase 2 (`libs/sim/src/refraction.cpp`; the assembly, apparent sensor and curved shadows shared Python); walls and `bottom_slope` refused; bistatic, relief and volume-sheet reverberation and the wake curtain run along the curved paths (phase 2) | `test_refraction.py` (closed forms, Fermat, isovelocity, fan code, Bellhop at 120 and 330 kHz, the shadow boundary, the caustic phase at 12 kHz), `test_refraction_sim.py` (both engines), `test_refraction_cpp.py` (engines equal), `test_refraction_limits.py`, `test_refraction_device.py` (CUDA) | isovelocity: image-source tier's delays to 1.1e-12 s; Bellhop at nodes: median a few hundredths of a wavelength (docs/tasks/fls_refraction_measurement.json); engines: delays to 3.3e-16 s, the rest to the bit |
| Refraction into sediment | `propagation.SedimentProvider`, `snell_crossing`; `sim/penetration.py`, `libs/sim/src/penetration.cpp` | one refracted ray through a flat interface; with `penetration: fluid` V_wp(θ)/√a_rho per leg, attenuation along the sediment leg and the evanescent field below the critical angle; with `rough` also a seeded patch sum; with opt-in `elastic_shear: true` (`D-300`, `sonar-hpzg` closed) elastic P-wave `W_pp(θ)` & SV-wave `W_ps(θ)` transmission (PN 37) | Snell: standard; J&R (2007) (8.18), (8.26), (8.47), (8.55), (8.68), (9.41)-(9.42), (15.1)-(15.16): confirmed; the split of 1/a_rho, the frozen-patch realisation and its defaults: ours | `fidelity: sediment`; `propagation: {sediment_speed, interface_z, penetration: constant \| fluid \| rough, elastic_shear: false, bottom, subcritical, roughness: {w2, gamma2, K0 \| sediment, K0, max_pairs}}` (`max_pairs` since D-236; `elastic_shear` since D-300); `buried_cylinder` and `buried_objects` use `fluid` with medium sand at 1700 m/s (D-212) | `test_sediment_penetration.py`, `test_sediment_roughness.py`, `test_layered_and_elastic_bottom.py`, `test_sim_cpp.py`, `test_scene_objects.py`; RES "3D near-field imaging of a buried object" | engines equal to 1e-13 (`fluid`), `< 1e-13` energy balance `|R|^2 + F_p + F_s = 1` (`elastic_shear`), and to rounding (`rough`, 2.6e-12 of an amplitude) |
| Eigenrays in a profile | `sim/bellhop.py` `BellhopProvider`, `OceanEnvironment` | PN 2.3-2.5, 27 (range-dependent speed) | Bellhop (Acoustics Toolbox, GPL-3, external): the community reference code, "not independently re-validated" (`OPEN_SOURCE.md`); our lookup grid and delay correction: ours | `fidelity: eigenray`; `propagation: {max_range, range_step (max_range / 200), depth_step, max_arrivals \| arrival_floor_db: 20, max_arrivals_cap: 64, wind_speed: 0, angles: (-80, 80), environment: {...}}` | `test_kraken_crosscheck.py` (normal modes), `test_ram_crosscheck.py` (parabolic equation), `test_wave_oracles.py` (`bounce.exe`, `krakenc.exe`, `scooter.exe`), `test_seamount_3d.py`, `test_ssp_range.py`, `test_long_range.py` | Bellhop's own rays (not the provider) minus modes at 8 kHz: at most 0.21 dB over 1 to 10 km (RES; asserted: under 0.5 dB, under 0.1 dB from 2 km); the provider with 80 arrivals within 0.5 dB of the modes (asserted); `1/B` pulse-gated broadband TL (`Abraham 2019` §3.2.4.2, `confirmed`): `0.008 dB` vs `scooter.exe` and `0.010 dB` vs `PyRAM` (`test_wave_oracles.py`); lookup between grid nodes: delays within 20 µs |
| Eigenrays over a 3-D bed (opt-in, since 2026-11-26) | `sim/bellhop3d.py` `Bellhop3DProvider` | Bellhop3D's 3-D run (hat beams, 241 elevation x 361 azimuth by default); its beam contributions merged into eigenrays and scaled per receiver to its own TL run (`docs/tasks/PROPAGATION_3D.md` P2, P3) | Bellhop3D (Acoustics Toolbox, GPL-3, separate process, the owner's approval 2026-11-26): file formats read in the Toolbox (format only); the merge and TL scaling: ours | `fidelity: eigenray3d`; `propagation: {bathymetry, n_alpha: 241, n_beta: 361, azimuth_span: 120, grid_step: 12.5, max_file_mb: 300, ...}` (`CONFIGURATION.md`); the top-level `bathymetry` key gives one bed to the provider, the reverberation and the scene seafloor | `test_bellhop3d_reader.py`, `test_bellhop3d_provider.py`, `test_eigenray3d_scenario.py`, `test_seamount_3d.py::test_eigenray3d_tier_over_the_seamount` (`GPUSONAR_SLOW_ORACLES=1`) | level bed within 0.16 dB of image sources; over the seamount within 1.17 dB of Bellhop3D's converged 3-D field at four bearings (P4). **When it matters:** beyond a few water depths with relief sloping several degrees across the bearing (behind a seamount's flank −4.0 dB, down a canyon +6.2 dB against N × 2-D). **When not:** a level bed (+0.002 dB), a 1° cross-slope, an oblique sill (−0.2 dB), near ranges (0.07 dB to 1.8 km, D-149). Cost: 3 to 7 min a scenario on the CPU; no reverberation over relief (`sonar-d7sw`, `test_3d_scenarios.py`) |
| Absorption | `acoustics.absorption` | PN 6.1 | Francois-Garrison, Ainslie-McColm: via secondary (within 0.6 % and 3 % of 21 published values); Thorp: confirmed (TR 0702 eq. 42) | `environment.absorption: francois_garrison` (default) \| `ainslie_mccolm` \| `thorp` \| `none`; water from `temperature_c: 10`, `salinity_psu: 35`, `ph: 8` | `test_medium_models.py`, `test_literature_models.py` | as in the status column |
| Sound speed from the water & public feeds | `acoustics.sound_speed`, `environment_feeds.py`, `tools/fetch_environment.py` | Mackenzie nine-term default; opt-in `teos10_poly` 75-term specific-volume polynomial + Saunders `p(z)` (PN 39); `WOA23`/`Argo`/`CMEMS` ladder & `cast_anchor_local` live CTD blending | Mackenzie: **unconfirmed in print** (held to arlpy 1.9.3 to 1e-13); Roquet et al. (2015) / IOC `TEOS-10` Table K.1 & Saunders (1981): **confirmed**; `cast_anchor_local` `exp(-dz/decay_m)` blend: **ours** (`D-299`) | `environment: {temperature_c, salinity_psu, sound_speed_formula: mackenzie \| teos10_poly}` or a typed `sound_speed_m_s` (D-140) | `test_medium_models.py`, `test_environment.py`, `test_environment_feeds.py` | Mackenzie 1496.8 m/s at 12 °C and 35 PSU; `TEOS-10` check value to `6.8e-13 m/s` |
| Bottom reflection (fluid, elastic & N-layer) | `propagation.rayleigh_reflection`; `sim/bottom.py` `halfspace`, `fluid_halfspace`, `layered_reflection`; `libs/core/include/sonar/core/reflection.hpp` `sonar::elastic_reflection`, `sonar::layered_reflection` | fluid half-space; elastic half-space when `shear_speed > 0` (`rock`, `crust1_*`); non-singular `(U, W)` N-layer fluid-sediment recursion & Bellhop `.brc` (`Bottom Opt 'F'`/`'F~'`, PN 37) | standard; J&R (9.34)-(9.40) & Brekhovskikh & Lysanov (2003) §2.4: confirmed; `CRUST1.0` (`Laske et al. 2013`): confirmed; `rock` row's shear values: unconfirmed (arXiv:1601.06078) | `environment.bottom: {speed, density, attenuation[, shear_speed, shear_attenuation, layers: [...]]}` or `{sediment: name}`; fluid rock `{sediment: rock, shear_speed: 0}` | `test_propagation.py::test_rayleigh_reflection_limits`, `test_sediment_table.py`, `test_elastic_bottom.py`, `test_elastic_live.py`, `test_layered_and_elastic_bottom.py`, `test_wave_oracles.py` | elastic to 1e-12; `layered_reflection` `< 1e-14` C++/Python parity and `2.1e-6` vs `Kraken/bounce.exe` |
| Bottom scattering, Lambert | `sim/reverb.py` | S = µ sin θᵢ sin θₛ | the law and −29 dB as a thesis quotes them: confirmed there, the original paper not opened; a deep-water value at about 1 kHz, not a high-frequency one; rock by measured values: confirmed | `reverberation: [{mu_db}]`; default −29 dB (D-89; warns at 10 kHz and above); `{sediment: rock \| pebbles}` | `test_reverberation.py` | level against the analytic prediction within 2 dB in every range bin, mean within 1 dB |
| Bottom scattering, rough & stratified fluid sediment | `sim/bottom.py` | PN 13, 37; perturbation, Kirchhoff, small-slope, composite; opt-in J&R Eq. `13.26` rough layered perturbation & App. M `M.36–M.47` stratified Stockhausen volume (`D-300`) | perturbation and volume terms: ours, equal to published forms to 1e-10 (and to Mourad and Jackson 1989, Williams and Jackson 1998 and Jackson and Briggs 1992 to 1e-13 dB, D-222); J&R (13.26) & App. M (M.36)-(M.47) via Olson & Jackson (2020) `arXiv:2009.12420`: confirmed / via secondary; small-slope validity limits: confirmed; composite recipe: ours, with Wagner's shadowing (confirmed) since D-223; Mourad-Jackson (1989) & Williams-Jackson (1998) opt-ins | `reverberation: [{model: fluid_sediment, sediment: name \| rho, nu, delta, w2, gamma2, sigma2, layers: [...], roughness_model: small_slope}]` (default since D-86) | `test_bottom.py`, `test_bottom_models.py`, `test_sediment_literature.py`, `test_williams_jackson_1998.py`, `test_jackson_briggs_1992.py`, `test_layered_and_elastic_bottom.py`; `sst_sediment_reverb` | reverberation against σ(g)·πcT/R³: mean +0.27 dB, −0.17 to +0.59 dB; N-layer thin-limit reduces to half-space to `< 1e-12` |
| Surface scattering | `sim/surface.py`, `acoustics.chapman_harris_db` | PN 13, 23.3; bistatic: the geometric mean of the two strengths (TR 0702 Sec. 6.4.2, confirmed; `bistatic_rule`, D-216) | Chapman-Harris: via secondary (McDaniel 1993 eq. (27)); `bubble_layer_surface` extinction `dahl_1997` by default (Dahl et al. 1997 Table II, confirmed; D-216) and `facet_attenuation`; `kraus_surface`: via secondary; `bubble_layer_surface`: via secondary (a dissertation that prints the published model's terms) | `reverberation: [{model: chapman_harris \| kraus_surface \| bubble_layer_surface, wind_speed}]`; wind from `environment.wind_speed_m_s` (5) or `sea_state` | `test_surface.py`, `test_surface_models.py`, `test_bubble_layer.py`, `test_gallaudet_boundaries.py` | Chapman-Harris level at 8 m/s against S(θ)·area/r⁴ within 2 dB in every bin; the two printed forms agree within 0.3 dB. Against Gallaudet's printed band means at 68 kHz and 3 m/s (D-193): `bubble_layer_surface` 3.4 and 13.0 dB above, the other models 10.7 to 22.2 dB above |
| Rough-surface coherent loss | `acoustics.surface_coherent_reflection` | Rayleigh-parameter factor exp(−Γ²/2) | ours (standard result, not checked against an opened print) | `propagation.wind_speed` (0: flat) on the eigenray tier | `test_timespread.py` | to 1e-12 against the factor; overstates the loss when used alone (D-38) |
| Bubble loss per surface bounce | `sim/surface.py` | PN 20.4 | `apl_1994`: via secondary; `hall_novarini`: via secondary, an upper estimate above 10 kHz | opt-in through the surface models' `extinction` and `time_spread.surface` | `test_bubble_layer.py` | no measurement could be opened (`REFERENCES.md` section 1, "Not settled") |
| Time, angle and Doppler spreading of bounce paths | `sim/timespread.py` | PN 3.6, 16 | TR 0702 eqs. 89-103 (rule of thumb, coherence relations): confirmed; the facet model, tap directions, Doppler width: ours; the large-scale slope 0.0046 ln(2.1 U²) (Dahl 1996 eq. (A7), confirmed; the default since D-217); the opt-in exact Kirchhoff tail (Dahl 1996 eqs. (4), (7)-(10), (13), confirmed; D-218) | `time_spread: {surface: {wind_speed \| rms_height, slope_law: large_scale \| cox_munk_total ...}, bottom, taps: 6, coherence_length: 10, decay_time: facet \| kirchhoff_go \| rule_of_thumb, doppler: false, doppler_spectrum: gaussian, multi_bounce: convolve, angle_spread: false, tail_quantile, coherent_phase}` | `test_timespread.py`, `test_coherent_phase.py`; measured channels (section 5) | mean excess delay within 8 % of the rule over 300 realisations; Gaussian Doppler shape inside the measured spread for 15 of 18 arrivals |
| Scattering-function reverberation | `sim/reverb.py`, `reverb_bistatic.py`, `reverb_relief.py`, `reverb_specular.py` | PN 5.4, 14, 17 | the scattering-function idea of TR 0702 Sec. 10-11: confirmed; the generator itself is not Sec. 11.3's algorithm (no Cholesky factor or overlap-add): it convolves the pulse with a Gaussian sequence per direction, ours, with levels held to the same integral (`figures/sst_validation.md`, rows Sec. 11.2 and 11.3); K shape from a density per cell: Abraham and Lyons 2002 eqs. (15), (19), confirmed, cell area ours; Doppler keying, relief, statistics options: ours (D-72, D-73, D-80) | `reverberation: [{boundary_z, n_azimuth, max_range, geometry: monostatic, statistics, strength_map, band_taper, guard, bathymetry, scatterer_motion, exclude_specular, doppler: per_frequency, offset_db: 0}]` | `test_reverberation.py`, `test_reverb_bistatic.py`, `test_reverb_motion.py`, `test_reverb_relief.py`, `test_reverb_statistics.py`, `test_reverb_specular.py` | against point scatterers on the same seabed within 2 dB in every range block; coherence J0(kd) within 0.1; Rayleigh statistics: scintillation index 1 ± 0.25 |
| Volume scattering | `sim/reverb.py` `volume_layer_strength`; scene item `volume` | PN 6.3 | TR 0702 Sec. 6.5: confirmed (a layer as a sheet) | `reverberation: [{model: volume, layer: [top, bottom], sv_db}]` | `test_volume.py`, `test_reverberation.py` | within 2 dB in every range bin, mean within 1 dB |
| Targets & 3-D meshes | `sim/targets.py`, `sim/mesh_targets.py`, `sim/scene.py` | PN 4, 12, 38 | highlight model TR 0702 Sec. 9.2: confirmed; geometric-acoustics shapes: ours; planar-triangle Kirchhoff `PO` (`Lavia et al. 2018` Eq. 1 `confirmed`, `Gordon 1975` `via secondary`, `sinc`+Taylor `ours`), 30-bit Morton `MeshBVH` (`Möller & Trumbore 1997` `confirmed`, `Lauterbach et al. 2009` `via secondary`), 2/3-bounce `SBR` (`Ling et al. 1989` `via secondary`, scalar acoustic adaptation `ours`, `D-301`) | scene items `points`, `target` (highlights, aspect table, `{shape: mesh}`), `mesh` (`.obj` or `plate`, `box`, `dihedral`, `trihedral`, `cylinder_hull`, `manta_mine`, `ship_hull`, `method: po \| po_sbr`, `cast_shadow`), `sphere`, `cylinder`, `plate`, `box`, `hull`, `boat`, ... | `test_scene_targets.py`, `test_scene_objects.py`, `test_scene_sediment.py`, `test_mesh_kirchhoff_sbr.py` | `MeshBVH` `0/1,000` ray mismatches vs Möller–Trumbore; flat plate `PO` matches closed form (`FLAT_PHASE = +1j`); dihedral/trihedral `SBR` retroreflection (`test_mesh_kirchhoff_sbr.py`) |
| Ambient noise | `sim/noise.py` | PN 7, 20.3 | four-term fit to the Wenz curves: via secondary (three prints; the attribution to the originals is unconfirmed); Cron-Sherman surface coherence: function only | `receiver.ambient_noise: {model: wenz \| level_db \| {model: fitted, file}, coherence: isotropic, spectrum: shaped, statistics}`; wind 5 m/s, shipping 0.5 from the environment | `test_noise.py`, `test_baseband_noise.py`, `test_noise_statistics.py`, `test_noise_fit.py` | against the requested spectrum within 1 dB, 0.5 to 30 kHz; coherence against sin(kd)/(kd) within 0.12 |
| One-way sources, direct sound, overload | `sim/sources.py`, `sim/receiver.py` | PN 20.1, 22 | ours | `sources: [...]`, `pings.transmit: false`; sonar keys `transmit.direct_path`, `receive.overload` (absent by default) | `test_oneway_sources.py`, `test_direct_overload.py` (20 tests against closed forms) | closed forms |
| Receiver: gain ramp, analog filter, RF/IF impairments, ADC, board clocks, sync reference, channel errors | `sim/receiver.py`, `simulator._set_board_clocks` | quantisation to `adc_bits` / `adc_full_scale`; per-board offset, drift, jitter; opt-in `analog_filter` (`butterworth`, `chebyshev1`, `bessel`, PN 40) & `impairments` (phase noise, I/Q gain/phase imbalance, DC offset, `D-301`) | ours; Thomson (1949) Bessel & Valkama et al. (2001) IRR: `via secondary`; clean-room inspired by `NVIDIA/cuRF` v0.1.0 (`Apache-2.0`); hardware values from sonar config, many `unconfirmed` | `receiver: {adc: true, noise_rms: 0}`; sonar `receive.analog_filter`, `receive.impairments`, `receive.boards[*].clock_offset, clock_drift_ppm, jitter_rms` | `test_calibration_sync.py`, `test_decimate.py`, `test_receiver_analog_filter.py` | sync 0.43 µs worst residual on `flank_testauv_trial_1row`; I/Q IRR matches closed form within `< 0.05 dB` (`test_receiver_analog_filter.py`) |
| Platform motion and navigation errors | `simulator.simulate_collection`, `run_scenario` | piecewise-linear true track; navigation reports the nominal one | ours (the paper's first-order kinematic model) | `platform: {position, rpy, velocity, rates, motion: {sway_rms, heave_rms, correlation_pings: 8, nav_knows_disturbance: false, dvl_altitude_noise}, legs, raster, stop_and_go}` | `test_motion.py`, `test_realistic_scenes.py` | measured here, `wreck_sas` full size on a CPU: sway error 0.053 λ, heave 0.044 λ, equal to `docs/figures/gallery.json` (L4) |
| A basin's late tail | `sim/basin.py` | PN 26 | ours, fitted to one data set | `basin_reverberation: {...}` (opt-in) | `test_basin.py` | RES "A basin's late reverberation: the fit" |

The absolute echo level through the whole path (`run_scenario`, then pulse compression) is
checked in closed form: compressed peak minus (SL − 2TL + TS) is 0.004 dB in free field
(`sst_echo_level`, RES "Closed forms through `run_scenario` and the processing chain").

## 4. The scenario catalogue

`configs/scenarios/` holds **177 files**: the 76 described before `sonar-0nsi`, its four multipath scenes
(`fls_120k_quay_multipath`, `pool_fls_p4_2v_walls`, `sas_auv_multipath`, `sas_auv_multipath_free`), `flank_seamount_3d` (added 2026-11-26 with the `eigenray3d` tier)
the nine 3-D scenes and twins of `sonar-d7sw` (2026-11-26; flank table below), `asiaex_dahl_2004` (D-217) and the four Doppler
scenes of D-231 (`flank_patrol_doppler`, `flank_patrol_doppler_underway`, `flank_far_mover_doppler`, `flank_12km_doppler`)
and `flank_patrol_doppler_tone` (D-237), and the two 12 km large-submerged scenes of D-243
(`flank_12km_large_submerged`, `flank_12km_large_submerged_tone`), and the two deep-site scenes of issue `sonar-rctz`
(`flank_12km_deep`, `flank_12km_deep_sea_state_5`), the two scenes of the short-range mode (`flank_short_range_mode`,
`flank_elevation_short_range`; `docs/design/short_range_mode.md`), the six 3-D mesh Kirchhoff/SBR shipwreck and harbour scenes of D-303
(`sas_minsas_mesh_shipwreck`, `sas_uhf_mesh_shipwreck`, `fls_120k_mesh_shipwreck`, `fls_330k_mesh_shipwreck`, `fls_400k_mesh_shipwreck`, `fls_750k_mesh_harbour_hull`), and the four Wave 3 scenes
(`fls_330k_3d_avoidance`, `fls_170k_ship_wake_curtain`, `flank_12km_ocean_front`, `flank_passive_moving_ships`), and the eight
thermocline scenes of `sonar-xp9i` (`fls_120k_thermocline`, `fls_120k_thermocline_mesh`, `fls_120k_thermocline_obj`, `sas_auv_thermocline`,
each with its `_iso` twin; fidelity `refracted`, both engines since phase 2), and `fls_330k_3d_thermocline` with its
`_iso` twin (`sonar-cto5`: the thermocline on the elevation-measuring 16 x 64 FLS), and the six of `sonar-v3at` (the
Mills cross: three line-array twins `fls_120k_transit_line`, `fls_120k_cluttered_seabed_line`, `fls_120k_thermocline_line`,
and three narrow-mode scenes `fls_120k_cross_narrow_avoidance`, `fls_120k_cross_narrow_thermocline` with its `_iso`
twin), and the four of `sonar-kvjc` (`fls_120k_sea_state_mine`, `sas_auv_mesh_multipath`,
`flank_elastic_layered_bottom`, `flank_trial_sea_state_bubble`: the equivalence fixes acting), and the nine realistic-environment
twins of `sonar-umqd` (2026-12-08, `<base>_realenv`: a depth-varying profile and, where the scene can show it, bed relief, on the
`refracted` or `eigenray` tier; the bases unchanged; `docs/tasks/REALENV_TWINS.md`), and the 31 of wave 10 (2026-12-08): `sonar-h8wx`'s seven wind twins (`<base>_wind`: the site's wind on the surface bounces where the base keeps a flat surface by a stated override) and the two depth-varying profiles of the design point (`flank_12km_summer_profile`, `flank_12km_winter_profile`), `sonar-pavk`'s twelve `flank_12km_woa_*` scenes (the design point in WOA23 climatological water at six places, summer and winter) and four `flank_env_*_woa` twins, `sonar-z25q`'s five physics examples on the long-range face (`flank_bottom_chalk`, `flank_bottom_moraine`, `flank_rain_25mmh`, `flank_rain_100mmh`, `flank_deep_chen_millero`), and `sonar-mrjd`'s `fls_120k_thermocline_terrace`; then `sonar-pygu`'s three own-tracer option twins (`flank_12km_gaussbeam`, `flank_12km_txpattern`, `flank_env_summer_mud_60m_spline`), `sonar-0r95`'s `flank_seamount_3d_own3d` and `sonar-iiql`'s `flank_12km_summer_profile_unmeasured`. Since `sonar-v3at` every scene that used a 2-D FLS sonar uses its Mills cross (`fls_*_cross`, the same receive
line with a vertical transmit line; its default beam makes the line-array sonar's records). `docs/SCENARIOS.md` lists all 177.
`tools/scenario_view.py` makes a scene page for any scenario (rays, bounces, beams, the models in force, the
signal's parts) and a 3-D page with sound (D-248; `docs/tasks/VISUALIZATION.md` sections 12 to 14); it reads
the simulator and changes nothing in it (the opt-in taps leave records bit-identical). Four scenes have no rays
or sound and six no sound on a CPU; one page a family is committed (`docs/figures/scenes/index.html`,
`OUTPUTS.md`).

Columns: **tier** is `fidelity`; **used by** names the tests under `tests/python/` (without the
`test_` prefix and `.py`) and tools that load the file by name; **gallery** means
`tools/gallery.py` runs it and `OUTPUTS.md` shows its figure. **Cost**: "CPU" is the older
full-size 4-core run quoted in `docs/SCENARIOS.md` (not re-measured on this tree), "L4" is
`seconds` in `docs/figures/gallery.json` (simulate and process, CUDA). Where neither exists the
cost was never recorded as a scenario; the tests that use the file run inside the suite. A scenario
at the `eigenray` tier needs Bellhop. Since sonar-vuey the CMake build makes one when `gfortran` is installed
(option `SONAR_BUILD_BELLHOP`, `python/gpusonar/_bin`; found with no environment variable).

### Point targets, for measuring resolution (14)

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `point_grid_l12_5d` | `l12_5d` | free | grid for the 5 MHz probe, two pings (one per multiplexer half) | `sim` (by pattern `point_grid_<sonar>`) | seconds |
| `point_grid_p4_2v` | `p4_2v` | free | grid for the 2.7 MHz phased array | `sim`, `pipeline` | seconds |
| `point_grid_fls_300k` | `fls_300k_cross` | free | grid for the 300 kHz FLS | `backproject`, `literature_models`, `medium_models`, `sediment_table`; `gpu_benchmark_all.py` | seconds |
| `point_grid_fls_750k` | `fls_750k_cross` | free | grid for the 750 kHz placeholder sonar | `sim` | seconds |
| `point_grid_sas_auv` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | free | grid for the MINSAS 120 model (the 200 kHz generic array before 2026-12-09) | `sim` | seconds |
| `point_grid_sas_rail` | `sas_rail` | free | grid for the rail SAS | `sim` | seconds |
| `point_grid_flank_32` | `flank_32` | free | 20 targets, 1 to 9 km | `sim`; `EXAMPLES.md` examples 2, 12 | 1.5 s (measured here) |
| `point_grid_flank_8`, `_8_low`, `_4x8` | `flank_8`, `flank_8_low`, `flank_4x8` | free | grids for the Flank boards | `sim` | seconds |
| `pool_wires_l12_5d` | `l12_5d` | free | thin wires: beam width and range resolution | `scene_objects` | seconds |
| `stripmap_points` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | free | stripmap with exact navigation, 53 pings (90 before the sonar swap) | `sas`, `pipeline`, `taps`, `holoscan`, `multigpu`, `hardcoded_defaults`; `configs/chains/stripmap_points.yaml` | not recorded |
| `rail_points` | `sas_rail` | free | rail SAS past points, 151 stop-and-go pings | `sas` | not recorded |
| `rail_position_errors` | (base `rail_points`) | free | the carriage a fraction of a millimetre off; shows `base:` | `scene_objects` | not recorded |

### Forward-looking sonar (38)

Receiver noise (`sonar-lhd7`, 2026-12-08): every FLS scene but `point_grid_p4_2v` has noise. A calibrated sonar (`fls_120k`, `fls_170k`, `fls_330k`, `fls_400k`, `fls_330k_3d`) at sea takes `receiver.ambient_noise: {model: wenz}` with the environment's wind and shipping (else 5 m/s and 0.5, the stated defaults); the uncalibrated `fls_300k` and `fls_750k` take a white `noise_rms` at the same in-band Wenz level against the FLS design source level 210 dB (ours; the derivation is in each scene's header and `tests/python/test_fls_receiver_noise.py`); the pool probes take their pool scene's white level. Before, 26 of the 40 had none and their shadows imaged black (`docs/tasks/VISUAL_REVIEW.md` item 6, with the before -> after numbers). Since the owner's "dont keep shadows dark" (2026-12-08), 28 of the 34 sea FLS scenes also set `receiver.self_noise: true` (left out: `fls_330k_transit`, `fls_170k_transit`, `fls_170k_traffic`, `fls_120k_cluttered_seabed` and its `_line` twin, `fls_330k_3d_avoidance`: a detection test got worse with it): the receiver's own noise from its sonar file, Mellen (1952) p. 480's operating noise factor with a general figure F = 3 dB, eta = 0.1 (ours, unconfirmed; `docs/references/thermal_noise_mellen_1952.md` section 4), 12.8 dB over the thermal floor, added in power.

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `pool_fls_l12_5d` | `l12_5d` | free | pool walls, block, pipe, rope, wires; shadows, 12-bit ADC | gallery; `realistic_scenes` | CPU 15 s; L4 3.0 s |
| `pool_fls_p4_2v` | `p4_2v` | free | wall, steps, ladder, floats | gallery; `realistic_scenes` | CPU 11 s; L4 1.7 s |
| `harbour_fls_750k` | `fls_750k_cross` | free | quay wall, pilings, rocks; absorption | gallery; `realistic_scenes` | CPU 14 s; L4 1.6 s |
| `seafloor_objects_fls` | `fls_300k_cross` | free | sphere, box, rocks with shadows | gallery; `realistic_scenes`, `scene_objects`; `EXAMPLES.md` example 3 | CPU 5 s (measured here: 5 s on 2 threads); L4 0.3 s |
| `fls_120k_transit` | `fls_120k_cross` | image | boats, buoy, pinnacle; reverberation with ownship Doppler; 10 pings, tracking | gallery; `realistic_scenes`, `simcal`, `taps`, `classify_rules_eval`; `calibrate_sim.py` | CPU 77 s; L4 10.4 s |
| `fls_120k_transit_realenv` | `fls_120k_cross` | refracted | sonar-umqd twin (`base:` the scene): late-summer thermocline (ours), a 4 m sand-wave crest under bistatic bottom reverberation | `realenv_twins` | CPU 235 s a ping (about 39 min for 10; base 42 s a ping); `docs/tasks/REALENV_TWINS.md` |
| `fls_170k_transit` | `fls_170k_cross` | image | the same out to 450 m | gallery; `realistic_scenes` | CPU 3 min; L4 17.6 s |
| `fls_330k_transit` | `fls_330k_cross` | image | the same at 330 kHz | gallery; `realistic_scenes` | CPU 3 min; L4 14.7 s |
| `fls_120k_cluttered_seabed` | `fls_120k_cross` | free | boat with wake over boulders, debris, a pipeline | gallery; `realistic_scenes` | CPU 54 s; L4 9.3 s |
| `fls_120k_rough_surface` | `fls_120k_cross` | free | wave facets at 10 m/s wind, kayak, buoy | gallery; `rough_surface_bands.py` | CPU 2 min; L4 18.7 s |
| `fls_170k_traffic` | `fls_170k_cross` | image | three boats: closing, crossing, at anchor | gallery; `realistic_scenes` | CPU 2 min; L4 14.5 s |
| `fls_170k_traffic_realenv` | `fls_170k_cross` | refracted | sonar-umqd twin: winter mixed water (ours), a bed shoaling 1 % ahead under bistatic bottom reverberation | `realenv_twins` | CPU 334 s a ping (about 45 min for 8); `docs/tasks/REALENV_TWINS.md` |
| `fls_glints_on_sediment` | `fls_300k_cross` | free | specular sphere and cylinder on a model-driven seabed | `scene_targets`; `gpu_benchmark_all.py` | not recorded |
| `fls_highlight_target_aspect` | `fls_120k_cross` | free | a five-highlight target, strength against aspect | `scene_targets` | not recorded |
| `fls_120k_quay_multipath` | `fls_120k_cross` | image (tilted bed, a `{point, normal}` wall) | a quay wall and a bed sloping 5 degrees across the look; a moored sphere's ghosts via the wall and the bed; 6 pings | `multipath_scenes` | sphere alone, one ping: 10 s on the CPU (measured here) |
| `pool_fls_p4_2v_walls` | `p4_2v` | image (three `{point, normal}` walls, no surface or floor) | a 4 m lane: ghost floats in the side walls | `multipath_scenes` | 0.1 of the densities: 35 s on the CPU (measured here) |
| `fls_120k_mesh_shipwreck` | `fls_120k_cross` | free | 18 m `ship_hull` mesh (`po_sbr`, 2-bounce SBR, `cast_shadow`) + `manta_mine` on sand, 12 approach pings; since sonar-r6hk lambda/8 tessellation (`max_sagitta_m`) and a diffuse layer from `material` on wreck and mines | `mesh_showcase_scenarios`; `mesh_scenarios_showcase.py` | A10G 0.20 s BP |
| `fls_330k_mesh_shipwreck` | `fls_330k_cross` | free | the same wreck at 330 kHz plus a tilted 90° `dihedral`, 12 approach pings | `mesh_showcase_scenarios`; `mesh_scenarios_showcase.py` | A10G 0.18 s BP |
| `fls_400k_mesh_shipwreck` | `fls_400k_cross` | free | 400 kHz inspection FLS (`0.43°` az, `1.25 cm` range) over the wreck + 3-bounce `trihedral`, 12 pings | `mesh_showcase_scenarios`; `mesh_scenarios_showcase.py` | A10G 0.44 s BP |
| `fls_750k_mesh_harbour_hull` | `fls_750k_cross` | free | 750 kHz close-in harbour `ship_hull` + 90° `dihedral` quay corner + pilings, 12 pings | `mesh_showcase_scenarios`; `mesh_scenarios_showcase.py` | A10G 0.22 s BP |
| `fls_170k_ship_wake_curtain` | `fls_170k_cross` | free | crossing vessel with 3-D aerated microbubble `ShipWake` (`Hall 1989` / `Medwin & Clay 1998`): volumetric wake backscatter + `60.6 dB` two-way acoustic wake-curtain shadowing (D-308) | `wakes_and_fronts` | seconds |
| `fls_330k_3d_avoidance` | `fls_330k_3d` | free | `16 x 64` steerable-elevation 3-D FLS disambiguating co-bearing, equal-slant-range `surface`, `midwater` and `seabed` obstacles while removing `+h^2/2R` slant bias (D-304, `sonar-m1r`) | `fls3d` | seconds |
| `fls_120k_thermocline`, `_iso` | `fls_120k_cross` | refracted (`_iso`: isovelocity twin) | a 120 kHz FLS at 24 m in the base of an illustrative thermocline (ours): spheres below it, above it, and at its own depth in the shadow zone beyond 183 m (no direct path; Bellhop agrees), 3 pings (`sonar-xp9i`) | `refraction_sim`; `fls_refraction_study.py` | CPU about 5 s a ping (measured here) |
| `fls_120k_thermocline_terrace` | (base `fls_120k_thermocline`) | refracted (N x 2-D bed sections) | sonar-mrjd: the same water, targets and pings over a terraced bed (ILLUSTRATIVE, ours: a scarp to a terrace at 46 m, a step down to 52 m): the curved paths reflect from a bed that is not level (`sim/refraction_bed.py`) | `refraction_bed` | not recorded |
| `fls_120k_thermocline_mesh`, `_iso` | `fls_120k_cross` | refracted | the same water: a Manta mine on the bed and a drifting box by PO + 2-bounce SBR, MeshBVH shadows on the bed walked along the curved paths, 2 pings | `refraction_sim`; `fls_refraction_study.py` | CPU about 35 s a ping (measured here) |
| `fls_120k_thermocline_obj`, `_iso` | `fls_120k_cross` | refracted | the same water: a mesh read from a Wavefront file, `configs/meshes/finned_cylinder.obj` (1464 triangles, ours; the loader reads `v`/`f` only), hanging at 40 m, its shadow on the bed, 2 pings | `refraction_sim` | CPU about 45 s a ping (measured here) |
| `fls_330k_3d_thermocline`, `_iso` | `fls_330k_3d` | refracted (`_iso`: isovelocity twin) | the `16 x 64` elevation-measuring FLS at 24 m in the same illustrative thermocline (ours): spheres below it, above it and inside it, all with a direct path, 2 pings; each voxel is imaged with its own depth's travel time (`fls3d.image_fls3d(sound_speed_profile=)`, D-337, `sonar-cto5`) | `fls3d`; `fls_refraction_measure.py` | not recorded |
| `fls_120k_transit_line`, `fls_120k_cluttered_seabed_line`, `fls_120k_thermocline_line` | `fls_120k` | as their bases | line-array twins (`base:` the scene) of three scenes that moved to the Mills cross (`sonar-v3at`): the comparison stays runnable; the cross's default beam makes the same records | `mills_cross` | as their bases |
| `fls_120k_cross_narrow_avoidance` | `fls_120k_cross` | free | narrow mode (opt-in): the 5 deg transmit beam steered -7.5, -2.5, +2.5, +7.5 deg across four pings; three obstacles 0.2 m apart in slant range at 7.5 deg up, level and 7.5 deg down, which the horizontal receive line alone puts in one cell; `recon/mills_cross.py` gives each its elevation | `mills_cross`; `EXAMPLES.md` example 3a | seconds |
| `fls_120k_cross_narrow_thermocline`, `_iso` | `fls_120k_cross` | refracted | narrow mode on `fls_120k_thermocline` (and its twin): one steer cycle; the measured elevation gives the profile correction a depth (`tools/fls_refraction_study.py narrow`) | `mills_cross`, `refraction_cpp` | not recorded |
| `fls_120k_sea_state_mine` | `fls_120k_cross` | image | sonar-kvjc: a mesh mine on the bed in a sea of state 4: the coherent surface loss on the image_source paths, the mesh per first-order leg pair and a buoy's shadow per leg (all on by default) | `equivalence_scenes` | seconds |

### Synthetic aperture sonar and buried objects (19)

Noise (sonar-2djs): every SAS scene has ambient noise (Wenz; the uncalibrated sonars through the 215 dB SAS design source
level), and all but `buried_cylinder` and `buried_objects` also the receiver's self-noise (`receiver.self_noise: true`: the
sonar's `receive.self_noise`, Mellen 1952 p. 480 with a general F 3 dB / eta 10 %, ours and unconfirmed, 12.8 dB over
thermal). On the MINSAS scenes it puts the image noise about 16 dB under the bed at 50 m, which now sets the shadows
(`docs/tasks/SAS_IMAGE_QUALITY.md` sections 8 and 11).

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `wreck_sas` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | free | unknown sway and heave, motion estimation, 47 pings (80 before); seabed 5000 per m² (about 2.4 million points) and receiver noise since sonar-2djs | gallery; `realistic_scenes`, `scene_objects`; `EXAMPLES.md` example 4 | GPU since sonar-2djs (before: CPU 70 s on 2 threads, L4 2.6 s at 25 per m²); tests thin the seabed |
| `minefield_sas` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | free | rippled sand, cylinders, sphere, rocks; unknown motion; seabed 5000 per m² and receiver noise since sonar-2djs | gallery; `realistic_scenes`; `gpu_benchmark_all.py` | GPU since sonar-2djs (before: L4 5.8 s at 30 per m²); tests thin the seabed |
| `sas_minsas_survey` | `sas_minsas120` | free | two opposite legs over a wreck, a cable, a cube; seabed 5000 per m² (about 6.2 million points) and Wenz noise since sonar-2djs | gallery; `realistic_scenes`, `minsas_resolution`, `moving_ownship` | GPU since sonar-2djs (before: CPU 3 min, L4 16.3 s at 8 per m²); tests thin the seabed |
| `sas_minsas_boulder_field` | `sas_minsas120` | free | 45 boulders on sand (5000 per m², Wenz noise since sonar-2djs) | gallery; `realistic_scenes`, `minsas_resolution` | GPU since sonar-2djs (before: L4 17.1 s at 18 per m²) |
| `sas_minsas_rocky_ripples` | `sas_minsas120` | free | rippled sand, outcrop, stones, cable (5000 per m², Wenz noise since sonar-2djs) | gallery; `realistic_scenes`, `minsas_resolution` | GPU since sonar-2djs (before: L4 20.2 s at 18 per m²) |
| `sas_minsas_speckle` | `sas_minsas120` | free | 5000 scatterers per m² (445,567 in all): developed speckle; Wenz noise since sonar-2djs | gallery; `realistic_scenes`, `simcal` | CPU 14 min; L4 92.3 s |
| `rail_objects` | `sas_rail` | free | ball, pipe, brick, pebbles; stop-and-go; floor 3.0e+6 per m² (about 280,000 points) and receiver noise since sonar-2djs | gallery; `realistic_scenes` | GPU since sonar-2djs (before: L4 15.8 s at 40,000 per m²) |
| `rail_cylinder_glint` | `sas_rail` | free | a smooth rod: one glint per ping | `scene_targets`; `gpu_benchmark_all.py` | not recorded |
| `buried_cylinder` | `subbottom` | sediment (`penetration: fluid`, medium sand at 1700 m/s, D-212) | refraction into the sediment, one cylinder | `scene_objects` | not recorded |
| `buried_objects` | `subbottom` | sediment (`penetration: fluid`, D-212; its gallery figure regenerated after D-240, cylinder over clutter 21.12 -> 20.32 dB) | cylinder and sphere under a rough interface; raster of 625 positions | gallery; `realistic_scenes`, `sediment_penetration` | CPU 109 s; L4 20.1 s (`gallery.json`, job 6b08c12b54072e8b71683be9; 19.5 s before) |
| `sas_auv_multipath` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | image (flat, medium sand, energy rule: 3 bounces) | surface and bottom multipath of targets 1, 3 and 8 m above the bed; 53 pings (90 before the sonar swap) | `multipath_scenes` | CPU 48 s to simulate with half the seabed (measured here) |
| `sas_auv_multipath_realenv` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | refracted | sonar-umqd twin: late-summer thermocline between sonar and bed (ours), the scatterer seabed on a 1 degree slope | `realenv_twins` | CPU 3.3 s a ping (about 5 min for 90); `docs/tasks/REALENV_TWINS.md` |
| `sas_auv_multipath_free` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | free | its free-field twin | `multipath_scenes` | CPU 10 s with half the seabed (measured here) |
| `sas_minsas_mesh_shipwreck` | `sas_minsas120` | free | 22 m x 5.6 m `ship_hull` with a midship bridge and no hold (sonar-r6hk; was the 18 m FLS hull) (`po_sbr`, `cast_shadow`) + two `manta_mine`s + 16 cm `trihedral`, lambda/8 tessellation and `material` diffuse layers at 2500 per m^2, 64 pings (`1.50 cm` px) | `mesh_showcase_scenarios`; `mesh_scenarios_showcase.py` | A10G 0.66 s BP Seabed 5000 per m2 (2 per resolution cell, about 5.4 M points: a GPU scene) and Wenz receiver noise since sonar-2djs. |
| `sas_uhf_mesh_shipwreck` | `sas_uhf_600k` | free | 600 kHz / 100 kHz BW ultra-high-res twin (`0.75 cm` px, 14.8M pixels) over the same 22 m wreck, mines & `trihedral` (mines watertight since sonar-r6hk) | `mesh_showcase_scenarios`; `mesh_scenarios_showcase.py` | A10G 3.91 s BP Seabed 12,500 per m2 (1 per cell, about 13.6 M points: a GPU scene) and Wenz receiver noise since sonar-2djs. |
| `sas_auv_thermocline`, `_iso` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | refracted (max_order 1) | stripmap SAS at 10 m over an illustrative thermocline (12-18 m, -10 m/s; ours) to points 1 m and 3 m above a medium-sand bed, 53 pings (90 before the sonar swap); `_iso` its isovelocity twin (`sonar-xp9i`) | `refraction_sim`; `fls_refraction_study.py` | not recorded |
| `sas_auv_mesh_multipath` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | image | sonar-kvjc: a mesh mine on the bed under the multipath SAS, its bed- and surface-bounce echoes per leg pair; sea state 3 on the surface paths | `equivalence_scenes` | seconds |
| `sas_auv_mesh_multipath_realenv` | `sas_minsas120` (since 2026-12-09, sonar-v6rn; `sas_auv` before) | refracted | sonar-umqd twin: winter mixed water (ours); bed flat (nothing for relief to act on) | `realenv_twins` | CPU 2.6 s a ping; `docs/tasks/REALENV_TWINS.md` |

### Flank array, 32 hydrophones, 6 to 10 kHz (24)

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `flank_target_1km`, `_5km`, `_10km` | `flank_32` | eigenray | one target in noise and reverberation: the link-budget cases | `long_range`; `sonar_live.py --emulate` example | not recorded |
| `flank_target_1km_realenv`, `flank_target_5km_realenv` | `flank_32` | eigenray (N x 2-D over relief) | sonar-umqd twins: late-summer shelf thermocline (ours), a sand bank across the line of sight, bistatic reverberation over it | `realenv_twins` | CPU 205 s (1 km), 22.5 min (5 km: GPU); `docs/tasks/REALENV_TWINS.md` |
| `flank_seamount_3d` | `flank_32` | eigenray3d (Bellhop3D) | ILLUSTRATIVE relief: a 180 m seamount in 200 m of water, a target 4 km out over its flank, one top-level `bathymetry`; no reverberation (a target in noise) | `eigenray3d_scenario` (the bed's distribution; both engines on a stand-in) | CPU 231 s with Bellhop3D (`docs/tasks/PROPAGATION_3D.md` P5) |
| `flank_patrol` | `flank_32` | eigenray | six pings, a 56 m mover, a small vehicle, a wreck; detection and tracking. The −3 dB small vehicle is below the scene's bottom reverberation (3.8 to 5.1 dB over its background against the gallery's 12 dB cut) and never detected: a hard target left so on purpose (D-198) | gallery; `realistic_scenes`, `hsb`; `sonar_live_hsb.py` | CPU 11 min; L4 50.3 s |
| `flank_patrol_doppler`, `_underway` | `flank_32` | eigenray | `flank_patrol` with a pulse train: a 1 s Hann tone at 8 kHz, then the 6-10 kHz sweep, half the energy each (`source_energy_db`); the second with the platform at 1.5 m/s. The tone in the sweep's band is masked by the sweep's reverberation: small vehicle 10.9 dB (under way 7.8) where the tone alone reached 39.8 (D-231) | `doppler_scenes` (the margin tests with `GPUSONAR_DOPPLER_STUDY=1`); `doppler_study.py` | the margin study 5 to 11 min a scene on one core (`test_doppler_scenes.py`) |
| `flank_patrol_doppler_tone` | `flank_32` | eigenray | `flank_patrol_doppler` with the tone at 10.5 kHz, above the 6-10 kHz sweep (D-237; D2's control as a scene: the tone there reached 37.7 dB over its background); for the live chain's tone path. Simulating its 6 pings did not finish in 4 h 40 min on this CPU (`docs/tasks/DOPPLER.md` D3.1); on an L4 in the `doppler` GPU job, 189 s (D-241): with the tone path on the three targets 6 of 6, **with it off the default chain is blind there** (0 of 6 for all three, 26 false detections on 4 target-free pings) | `doppler_scenes` (the acceptance with `GPUSONAR_DOPPLER_CHAIN=1`, not run as a test); `doppler_tone_eval.py`; the `doppler` job's `tone` sub-run | over 4 h 40 min on a CPU for 6 pings; L4 189 s (D-241) |
| `flank_sst_shallow` | `flank_32` | image | time-spread bounce paths, sediment and surface reverberation, a volume layer | `timespread`; `decay_time_sensitivity.py` | not recorded |
| `flank_sst_spread` | `flank_32` | image | the same with angle and Doppler spreading, multi-bounce tails | `timespread` | not recorded |
| `flank_seamount_3d_opening`, `_nx2d` | `flank_32` | eigenray3d; eigenray | the same seamount, a target opening 1.5 to 6 km along the flank bearing over four pings, and its N × 2-D twin: 3-D is 4.0 and 2.3 dB below N × 2-D behind the flank | `3d_scenarios`, `eigenray3d_scenario` | CPU 3-D 6.5 min (provider 363 s, synthesis 22 s), twin 38 s (measured here, `sonar-d7sw`) |
| `flank_level_3d`, `flank_bank_3d`, `flank_level_nx2d` | `flank_32` | eigenray3d; eigenray | three targets at 5 km over a level bed (control) and a bed sloping 1° across the look, and their level twin | `3d_scenarios`, `eigenray3d_scenario` | CPU 3.2 and 6.8 min, twin 2.2 min (measured here) |
| `flank_ridge_3d`, `_nx2d` | `flank_32` | eigenray3d; eigenray | a sill crossing the bearing at 45°; target behind it | `3d_scenarios`, `eigenray3d_scenario` | CPU 5.3 min, twin 62 s (measured here) |
| `flank_canyon_3d`, `_nx2d` | `flank_32` | eigenray3d; eigenray | a canyon along the look direction; target down its axis: 3-D 6.2 dB louder than N × 2-D | `3d_scenarios`, `eigenray3d_scenario` | CPU 4.6 min, twin 23 s (measured here) |
| `flank_elastic_layered_bottom` | `flank_32` | eigenray | sonar-kvjc: an inline elastic, layered bottom reaching Bellhop (shear column and `.brc`) | `equivalence_scenes` | seconds (Bellhop) |
| `flank_patrol_wind` | `flank_32` | eigenray | sonar-h8wx wind twin of `flank_patrol`: the base's stated flat-surface override dropped, so the surface bounces take the site's wind (`time_spread.surface`, D-351's default) | `wind_twins` | about 30 times the base on a CPU (the taps; the file's header) |
| `flank_seamount_3d_own3d` | `flank_32` | eigenray3d (`paths: own3d`) | sonar-0r95: `flank_seamount_3d` with our own clean-room 3-D tracer in place of Bellhop3D, opt-in (ILLUSTRATIVE relief); the target's one-way level differs from Bellhop3D's by -0.16 dB (`docs/tasks/OWN_RAYS_3D.md` section 5.1) | none by name (`own_rays3d` checks the tracer; `own_rays3d_vs_bellhop3d.py` the geometry) | about 100 s a source position for the eigenrays, one core (the file's header) |

### Validation against TR 0702 (4), and Dahl 2004's ASIAEX geometry (1) with its realistic-environment twin (1)

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `sst_pursuit` | `flank_32` | image | a vehicle at 20 m/s chasing a three-highlight target; `band_taper` | `sst_validation`, `batched`; `tools/sst_validation.py` | whole validation tool: about 2 min on a CPU (RES) |
| `sst_asiaex` | `flank_32` | image | forward scatter over about 500 m by a one-way source, 20 pings | `sst_validation` | same |
| `sst_echo_level` | `flank_32` | image | one highlight against the sonar equation | `tools/sst_validation.py` | same |
| `sst_sediment_reverb` | `flank_8` | free | `medium_sand` reverberation against the integral of its strength | `tools/sst_validation.py`, `gpu_benchmark_all.py` | same |
| `asiaex_dahl_2004` | `flank_32` | image | Dahl 2004's printed ASIAEX geometry and sea (source 25 m, receiver 52 m, 467 m, 105 m water, 7 m/s, rms height 0.3 m); its vertical coherence is a strict xfail (0.12 against 0.69 measured) (D-217) | `asiaex_dahl_2004`, `kirchhoff_go` | not recorded |
| `asiaex_dahl_2004_realenv` | `flank_32` | eigenray | sonar-umqd twin: a profile of our shape inside Dahl's Fig. 3a range (1528 to 1521 m/s, read from figure); printed flat 105 m bed | `realenv_twins` | CPU 1 s a ping; `docs/tasks/REALENV_TWINS.md` |

The first four's parameters are ours and marked `unconfirmed` in the files: TR 0702 does not print them. `asiaex_dahl_2004` takes Dahl 2004's printed geometry and sea; its sound speed, bottom, source level and window are ours.

### Flank boards at 27.5 kHz, and the first long-range design (6)

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `flank_trial_100m`, `_1000m`, `_2000m` | `flank_8` | eigenray | eight hydrophones, a +10 dB target; reverberation- or noise-limited by range | `long_range`; `_1000m` is in the gallery | CPU 11 s; L4 2.4 s (`_1000m`) |
| `flank_trial_1000m_realenv` | `flank_8` | eigenray (N x 2-D over relief) | sonar-umqd twin: winter mixed water (ours), a bed shoaling 30 to 26 m, bistatic reverberation over it | `realenv_twins` | CPU 76 s; `docs/tasks/REALENV_TWINS.md` |
| `flank_far_mover` | `flank_array` | eigenray | a ship-sized mover at 6 km, ownship at 1.5 m/s, six pings | gallery; `realistic_scenes` | CPU 4 min; L4 25.5 s |
| `flank_far_mover_doppler` | `flank_array` | eigenray | `flank_far_mover` with the train of `flank_patrol_doppler`; noise-limited, so the tone keeps its margin (47.9 dB with the bank; D-231) | `doppler_scenes`; `doppler_study.py` | as above |

### The 12 km design (50)

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `flank_12km` | `flank_long_range` | eigenray | the design point: a mover at 12 km in 100 m over sand, six pings | gallery; `realistic_scenes`, `detector`, `classify`, `deployment_defaults` and five more; `EXAMPLES.md` example 5 | CPU 2 min (older run); measured here 5 min 42 s on 2 threads with the live chain; L4 102.4 s with the 2 s pulse (D-262's gallery; 52.3 s before) |
| `flank_12km_2row`, `_3row` | `flank_long_range_2row`, `_3row` | eigenray | the same with stacked rows; the ship 4 m deep | `multipath_depth`, `buildspec`; `flank_12km_study.py` | not recorded |
| `flank_12km_doppler` | `flank_long_range` | eigenray | `flank_12km` with a 1 s Hann tone at 5 kHz, then the 4-6 kHz sweep (a 2 s ping); the ship's radial speed is small, so the Doppler path is not expected to help (tone with the bank 33.2 dB; D-231) | `doppler_scenes`; `doppler_study.py` | as above |
| `flank_12km_large_submerged` | `flank_long_range` | eigenray | `flank_12km`'s water, array, platform and seed with three `large_submerged` targets (assumed class values) 50 m deep: closing at 6 m/s bow-on, oblique and crossing at 2 m/s; the 1 s linear sweep, stated in its file since D-262 (the bank's scene; with the 2 s hyperbolic baseline set, 9.84 / 10.0 / 12.61 dB, all tracked as movers, D-262). The 1 s sweep alone holds all three on 6 of 6 pings, 7.98 to 11.41 dB, 2.5 to 5.9 dB under the planner's point target (the hull's highlights resolve in range) | `large_submerged_scenes`; `doppler_tone_eval.py --alternate`, `doppler_bank_eval.py`; the `doppler` job's opt-in `ls12` sub-run | CPU 27 min for 6 pings (`docs/tasks/DOPPLER.md` LS.1) |
| `flank_12km_large_submerged_tone` | `flank_long_range` | eigenray | the same with a 1 s Hann tone at 6.5 kHz above the 4-6 kHz sweep in one 2 s ping (D-243). With the tone path on, 22 false detections on 4 target-free pings at the default budget, all the tone's (device run); **D-246: mostly an artefact of this simulator's reverberation Doppler at the train's 5.3 kHz centre (section 1, D-249; fixed by D-251), not a property of the tone path**; with the grating-lobe notch 25, at the notch's edge, under the old law. **With the corrected simulator (D-252, job 6b0947c354072e8b71697a5a): 0 false detections on 4 target-free pings at the default budget with the notch, 17 without it, 1 with the tone path off** | `large_submerged_scenes`; `doppler_tone_eval.py`; the `ls12` sub-run | CPU 58 min a ping (LS.1); the device run in job 6b08f68754072e8b7168e9c6 |
| `flank_12km_deep` | `flank_long_range_3row` | image_source | the trade study's noise-limited planning site `deep_no_bottom_return` by name (no bottom, isovelocity, 5 m/s, no bubble law; the planner's water: Ainslie-McColm at 12 C and 50 m), direct path and rough surface image only, the three-row face at the planner's 225 m; `flank_12km_large_submerged`'s three hulls, a ship at +29 degrees (-3.65 m/s) and a +25 dB point moving with the platform (range rate 0) | `deep12_scenes`; `doppler_bank_eval.py --chain-set elevation={}` | CPU 17 s a ping (1 s LFM, 96 channels) |
| `flank_12km_deep_sea_state_5` | `flank_long_range_3row` | image_source | the same at `deep_no_bottom_return_sea_state_5` (12.6 m/s, the apl_1994 bubble law through `time_spread.surface.bubble_loss_db`); sea states 3 and 4 by `--set environment.sea_state=N`: the check of the transmit table's noise-limited claims, the baseline (1 s, 197 dB, sea state 3) and the sea-state-5 alternate (4 s, 200 dB; D-255). Measured (D-260, L4, one seed, 6 pings): the baseline holds neither the closing nor the oblique hull nor the ship at sea state 3; the alternate neither hull at sea state 5. The site's `bubble_model` reaches the simulator only through the scene's `time_spread.surface.bubble_loss_db` (a test holds the two equal); the scene's noise is the planner's at the band centre, +1.62 / -1.37 dB at 4 / 6 kHz (band mean +0.13 dB) | `deep12_scenes`; the `doppler` job's opt-in `deep12` sub-run | CPU 17 s a ping (1 s LFM), 567 s a ping (4 s HFM, sampled) |
| `flank_12km_two_ships` | `flank_long_range` | eigenray | two ships 852 m apart at one bearing and velocity: echo grouping's chain-merge case (D-172, issue `sonar-a5x`) | `classify_rules_eval.py --scenes` (a study scene; no test loads it by name) | not recorded |
| `flank_env_winter_sand_200m` | `flank_long_range` | eigenray | 8 km in a surface duct | gallery; `realistic_scenes` | CPU 2 min; L4 55.5 s with the 2 s pulse (26.3 s before) |
| `flank_env_summer_mud_60m` | `flank_long_range` | eigenray | 4 km under a thermocline over mud: not detected | gallery; `realistic_scenes` | CPU 52 s; L4 12.5 s with the 2 s pulse (7.3 s before) |
| `flank_env_gravel_30m` | `flank_long_range` | eigenray | 3 km in 30 m over gravel; 14 % of arrival energy cut at the cap | gallery; `study_resume` | CPU 2 min; L4 78.1 s with the 2 s pulse (31.8 s before) |
| `flank_env_deep_silt_1000m` | `flank_long_range` | eigenray | 10 km in 1000 m over silt | gallery | CPU 59 s; L4 18.9 s with the 2 s pulse (11.7 s before) |
| `flank_short_range_mode` | `flank_long_range` with `short_range` | free | the short-range mode (opt-in; `docs/design/short_range_mode.md`): the 2 s hyperbolic sweep alternating with the same sweep cut to 0.25 s; a ship at 12 km, a still object at 800 m (inside the long pulse's 1.5 km blind range) and a mover opening through 1.5 km; ten pings | `short_range_mode` | simulation 10 s for ten pings, each chain 70 s (measured here, one thread) |
| `flank_12km_ocean_front` | `flank_long_range` | eigenray (`front` + `internal_waves`) | 12 km across a 2.5-D NE shelf-break thermal front with internal waves (one seeded realisation of WKB modes with Garrett–Munk-type modal weights, peak RMS 0.25 m/s by its inputs, ours; not a fitted Garrett–Munk spectrum) (`sonar-pup`: per-bearing `.ssp` sections) | `wakes_and_fronts` | seconds |
| `flank_passive_moving_ships` | `flank_long_range_3row` | free (`transmit: false`, `ship_signature`) | passive listening (`96 ch`): two closing ships (`4`-blade `120 RPM` freighter & `5`-blade `150 RPM` patrol vessel) with `Wales–Heitmeyer` + `Ross` cavitation, `DEMON` blade-rate envelopes, and machinery harmonics (D-305) | `passive_ship_signature` | ~4 s (`engine=cpp`) |
| `flank_passive_moving_ships_realenv` | `flank_long_range_3row` | eigenray (N x 2-D over relief; `transmit: false`) | sonar-umqd twin: late-summer shelf, 150 m over sand shoaling towards the ships (ours), in place of the base's no-bottom water | `realenv_twins` | CPU 178 s a capture (about 12 min for 4); `docs/tasks/REALENV_TWINS.md` |
| `flank_12km_wind`, `flank_12km_ocean_front_wind` | `flank_long_range` | eigenray | sonar-h8wx wind twins: the base's stated flat-surface override (`propagation.wind_speed: 0.0`) dropped, so the surface bounces take the site's wind (`time_spread.surface`, D-351's default); the bases stay as controls | `wind_twins`; `eigenray_wind_paths.py` | about 30 times the base on a CPU (the taps; the files' headers) |
| `flank_env_winter_sand_200m_wind`, `flank_env_summer_mud_60m_wind`, `flank_env_gravel_30m_wind`, `flank_env_deep_silt_1000m_wind` | `flank_long_range` | eigenray | the same wind twins of the four site scenes | `wind_twins`; `eigenray_wind_paths.py` | about 30 times the base on a CPU (the taps) |
| `flank_12km_summer_profile`, `flank_12km_winter_profile` | `flank_long_range` | eigenray | `flank_12km` with a depth-varying profile (ILLUSTRATIVE, ours): a downward-refracting summer thermocline (1522 m/s above 15 m, 1492 m/s at 30 m) and an upward-refracting winter mixed layer (a surface duct); `flank_12km` stays the constant-speed control | `flank_12km_profiles`, `wind_twins`; `flank_12km_study.py` | not recorded |
| `flank_12km_woa_boston_mass_bay_summer`, `flank_12km_woa_boston_mass_bay_winter`, `flank_12km_woa_giuk_denmark_strait_summer`, `flank_12km_woa_giuk_denmark_strait_winter`, `flank_12km_woa_giuk_iceland_faroe_summer`, `flank_12km_woa_giuk_iceland_faroe_winter` | `flank_long_range` | eigenray | sonar-pavk: `flank_12km` in WOA23 climatological water at a real place (Massachusetts Bay 80 m, Denmark Strait 600 m, Iceland-Faroe Ridge 450 m), summer and winter; water depth and bed (sand) are ours, WOA gives neither; written by `tools/woa_site_profile.py` | `woa_site_profile` (by pattern) | not recorded |
| `flank_12km_woa_med_east_levantine_summer`, `flank_12km_woa_med_east_levantine_winter`, `flank_12km_woa_med_west_gulf_of_lion_summer`, `flank_12km_woa_med_west_gulf_of_lion_winter`, `flank_12km_woa_sydney_shelf_summer`, `flank_12km_woa_sydney_shelf_winter` | `flank_long_range` | eigenray | the same at the Levantine shelf off Israel (120 m), the Gulf of Lion shelf (90 m) and the NSW shelf off Sydney (120 m) | `woa_site_profile` (by pattern) | not recorded |
| `flank_env_winter_sand_200m_woa`, `flank_env_summer_mud_60m_woa`, `flank_env_gravel_30m_woa`, `flank_env_deep_silt_1000m_woa` | `flank_long_range` | eigenray | sonar-pavk: the four site scenes with the WOA23 water of an analogue place (Celtic Sea outer shelf, New England Mud Patch, Dover Strait approaches, Tasman slope; the analogue is ours, `configs/sites.yaml`); every other line the base's | `woa_site_profile` | not recorded |
| `flank_bottom_chalk`, `flank_bottom_moraine` | `flank_face_1row` | image | sonar-z25q: a bottom-bottom echo over an elastic bed (Jensen et al. 2011 Table 1.3 rows, confirmed) at about 39.8 deg grazing: chalk loses about 9 dB a bounce where the same row as a fluid loses 0.04 dB; moraine about 1.1 dB | `new_physics_examples`; `examples/new_physics_comparisons.py` | seconds (one ping, 0.25 s pulse) |
| `flank_rain_25mmh`, `flank_rain_100mmh` | `flank_face_1row` | image | sonar-z25q: the opt-in rain noise (`receiver.ambient_noise.rain_rate_mm_hr`, Ma, Nystuen and Lien 2005, confirmed) at 5 m/s wind: about 64.0 and 74.8 dB re 1 uPa^2/Hz at 5 kHz against the Wenz 51.5 dB | `rain_noise`, `new_physics_examples` | seconds |
| `flank_deep_chen_millero` | `flank_face_1row` | eigenray | sonar-z25q: a deep-water echo through a profile from the Chen-Millero / UNESCO equation for an ILLUSTRATIVE cast (ours) to 1000 m | `new_physics_examples`; `examples/new_physics_comparisons.py` | seconds |
| `flank_12km_gaussbeam`, `flank_12km_txpattern` | `flank_long_range` | eigenray | sonar-pygu: `flank_12km` with one own-tracer option on: geometric Gaussian beams (`own_construction: gaussian`), or an ILLUSTRATIVE source beam pattern by launch angle (`own_source_pattern`); opt-in | `own_rays_twins`, `own_rays_options` | not recorded |
| `flank_env_summer_mud_60m_spline` | `flank_long_range` | eigenray | sonar-pygu: the site's 4-point summer profile by a not-a-knot cubic spline (`ssp_interpolation: S`, opt-in): 1526 m/s at 5 m, 1471 m/s at 50 m on these knots | `own_rays_twins` | not recorded |
| `flank_12km_summer_profile_unmeasured` | `flank_long_range` | eigenray | sonar-iiql: `flank_12km_summer_profile` with `profile_known: false`: the record carries no profile and the chain places the bottom-bounced ship about 200 m too far at 12 km (`docs/tasks/PROFILE_RANGE.md`) | none by name (`docs/tasks/PROFILE_RANGE.md`) | not recorded |

### Stacked rows: elevation and depth (5)

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `flank_elevation_free` | `flank_long_range_3row` | free | three rows, rolled 3°, three targets above, level, below; the 1 s linear sweep by stated override since D-262 (targets near 1 km, inside the 2 s baseline's blind range) | `elevation`; `flank_elevation_bench.py` | not recorded |
| `flank_elevation_shallow` | `flank_long_range_3row` | image | 100 m over sand, a target at 50 m depth; the 1 s linear sweep by override since D-262 | `elevation` | not recorded |
| `flank_elevation_rehearsal` | `flank_long_range_3row_clocks` | image | raw 102.4 kHz samples on twelve boards with their own clocks, rolling; the 1 s linear sweep by override since D-262 | `elevation`, `deployment_defaults` | not recorded |
| `flank_face_2row_shallow` | `flank_long_range_2row` | image | the geometry in which two rows cannot separate direct, surface and bottom echoes | `elevation` | not recorded |
| `flank_elevation_short_range` | `flank_long_range_3row` with `short_range` | free | `flank_elevation_free`'s targets near 1 km with the shipped 2 s sweep and the short-range mode: the depths from the short pings | `short_range_mode` | not recorded |

These scenes show the stacked rows' depth at about 1 km with the short pulse (`flank_elevation_short_range`:
within 2 m from the short pings, D-265). They are not a measurement against range: `tools/depth_range_sweep.py`
(D-266, `docs/tasks/DEPTH_RANGE.md`) builds its own cases from 1 to 12 km and found the pre-D-268 depth dishonest in
100 m of water at 1 to 2 km (**fixed in D-268**, `c0ae437c`: 0 dishonest on `test_depth_range_sweep.py`) and, with the
deployed gradient prior, uninformative beyond about 2 km (`docs/STATUS.md` item 101).

### Staged builds: trials in open water (6)

Each is the rehearsal of one build, run through that build's deployment file
(`tools/sonar_live.py configs/deploy/<file>.yaml --scenario <name> --out DIR`).

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `flank_testauv_trial_1row` | `flank_testauv_1row_clocks` | image | stage 1: one row on the test AUV, a target at 500 m; board sync, decimation | `elevation`, `decimate`; `EXAMPLES.md` example 5 | measured here: 8 s on 2 threads, four pings, simulate and chain |
| `flank_static_trial_2row` | `flank_static_2row_clocks` | image | stage 2: two rows, a target 2.6 km away | `elevation`, `decimate` | not recorded |
| `flank_static_trial_3row` | `flank_static_3row_clocks` | image | stage 3: three rows, a target at 150 m | `elevation`, `decimate` | not recorded |
| `flank_static_free` | `flank_static_3row` | free | three targets at known depths | `elevation` | not recorded |
| `flank_static_passing` | `flank_static_3row` | image | a target passing at 3 m/s, eight pings | `elevation` | not recorded |
| `flank_trial_sea_state_bubble` | `flank_testauv_1row` | image | sonar-kvjc: sea state 5 with the site's bubble law taken by time_spread.surface, and a small vessel as a triangle mesh (the first long-range mesh target), per leg pair | `equivalence_scenes` | seconds |

### Direct sound and receiver overload, D-125 (3)

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `flank_testauv_direct_overload` | `flank_testauv_1row` | image | a front end that overloads on the projector's direct sound and recovers slowly | `direct_overload` | not recorded |
| `flank_testauv_direct_overload_fast`, `_gain_switch` | (base: the first) | image | a fast-recovering front end; a gain held 40 dB down during transmit | `direct_overload` (by pattern) | not recorded |

### Fjord-type water, D-106 (3), and water that changes with range, D-110 (3)

All six are **illustrative**: nobody measured the profiles or the section of sills.

| Scenario | Sonar | Tier | What it exercises | Used by | Cost |
| --- | --- | --- | --- | --- | --- |
| `fjord_testauv_trial_1row`, `fjord_static_trial_2row`, `fjord_static_trial_3row` | the staged builds' `_clocks` sonars | eigenray | the three trials in a fjord's water, with sills, a late basin tail and K-distributed noise | `basin`; `fjord_rehearsal.py` | `docs/figures/fjord_rehearsal.md` |
| `ssp_front_static_trial_2row`, `ssp_front_testauv_trial_1row` | the same | eigenray | a front between the sonar and the target | `ssp_range`; `ssp_range_study.py` | `docs/figures/ssp_range_study.md` |
| `ssp_thermocline_static_trial_3row` | `flank_static_3row_clocks` | eigenray | a mixed layer that deepens with range (the case behind `elevation.sector_from_rays`, D-116) | `ssp_range`, `refraction_rays` | same |

### How a scenario file is written

A real, short one: `configs/scenarios/wreck_sas.yaml` (comments shortened here).

```yaml
name: wreck_sas                 # a label; the file name is what tools use
sonar: sas_auv                  # configs/sonars/sas_auv.yaml: array, waveform, receive window, ADC
fidelity: free_field            # propagation tier: free_field | image_source | sediment | eigenray | eigenray3d
sonar_overrides:                # merged into the sonar config for this scenario only
  receive: {kind: baseband, sample_rate: 100.0e+3, window: {range: [38.0, 52.0]}}
environment: {base: coastal_12c, water_depth_m: 40.0, absorption: none}   # one site: configs/environments/coastal_12c.yaml, changed here
environment_overrides:          # the free field has no bed in its paths: the depth places the scene, and it says so
  environment.water_depth_m: "..."
platform:
  position: [0, 0, 25.0]        # m, north-east-down; z = 0 at the sea surface, the seafloor at z = 40, so 15 m altitude
  rpy: [0, 0, 0]                # roll, pitch, yaw, rad
  velocity: [1.2, 0, 0]         # m/s; 0.24 m per ping
  motion: {sway_rms: 0.01, heave_rms: 0.004, correlation_pings: 8.0,   # the TRUE track wanders by this much
           nav_knows_disturbance: false, dvl_altitude_noise: 0.001,    # navigation reports the straight line
           seafloor_depth: 40.0}                                       # the DVL's bed
pings: {count: 80, interval: 0.2}                    # s between transmits
scene:                          # a list of items; each draws scatterers from the scenario's one generator
  - {type: seafloor, label: seafloor, x_range: [-3.0, 22.0], y_range: [34.0, 53.0], depth: 40.0, density: 5000.0, lambert_mu_db: -27.0}   # 2 per resolution cell (sonar-2djs)
  - {type: box, label: wreck, min: [8.0, 41.0, 39.0], max: [11.0, 42.0, 40.0], density: 120.0, mu_db: -15.0}
receiver: {noise_rms: 1.5e-7, adc: false, self_noise: true}   # ambient (Wenz rule) and self-noise (the sonar's receive.self_noise), record units (sonar-2djs); no quantisation
seed: 5                         # numpy default_rng(seed): scene, motion, noise, reverberation
```

Keys a larger scenario adds (all read in `run_scenario`; an unknown scene item type raises):

| Key | What it sets |
| --- | --- |
| `base: other_scenario` | start from another file and change only what is written here (`rail_position_errors.yaml` is five lines). `unconfirmed:` lists accumulate through `base` (`config.merge_flags`) |
| `propagation: {...}` | the tier's options (the models table above); for `eigenray` the Bellhop grid and `environment`; for `eigenray3d` the Bellhop3D fan and grid |
| `bathymetry` (top level) | one 3-D bed for the whole scenario: the `eigenray3d` provider's, every bottom reverberation item's and every scene `seafloor`'s; the other tiers do not see it. Only the six `eigenray3d` scenarios have it (`flank_seamount_3d` and the five of `sonar-d7sw`; `CONFIGURATION.md`) |
| `environment` | inline values, a name under `configs/environments/`, or `{base: name, ...}`. Propagation, time spreading, reverberation, noise and absorption take the site's values from it (D-100). Since D-227 a site may state `bottom_scattering` and `surface_scattering`, and a scenario's `reverberation: site` (opt-in, in place of a list) takes the items the one rule `environment.boundary_scattering` gives; no shipped scenario takes its reverberation from the site (`test_site_scattering.py`) |
| `environment_overrides: {dotted.key: "reason"}` | the only way to keep a typed value that contradicts the site; without it the contradiction is an error |
| `reverberation: [...]` | boundary and volume reverberation items (models table) |
| `time_spread`, `basin_reverberation`, `sources` | opt-in models; absent, the record is bit-identical to what it was before they existed |
| `receiver.ambient_noise` | `{model: wenz}`, `{level_db: 45}` or `{model: fitted, file: ...}` |
| `pings: {count, interval, start_ns, transmit}` | `transmit: false` is a passive capture |
| `platform: {legs \| raster \| motion \| rates, stop_and_go}` | survey legs, a stop-and-go raster, unknown motion, attitude rates during the ping |
| `synthesis: {beam_floor_db}` | skip paths far down both beam patterns |
| scene `seafloor` with `synthesis: convolution` | fast synthesis of the same seabed scatterers; the default in SAS-mode scenarios where supported (free field only; section 7.2, sonar-43ov, sonar-lnnh) |
| `truth`, `unconfirmed`, `description` | carried, not simulated |

**Overrides.** There are three levels, and they compose:

1. `sonar_overrides` in the file changes the sonar for that scenario (usually the receive window
   and sampling, so that only the range of interest is synthesised).
2. `load_scenario_config(name, overrides)` deep-merges a dict over the file: mappings merge,
   everything else (lists included, so the whole `scene`) is replaced. This is what tests and
   `tools/gallery.py --quick` use.
3. `base:` in a new file, found through `GPUSONAR_CONFIG_PATH` or given as a path.

**Numbers.** Write exponents with a sign: `38.0e+3`, not `38.0e3`. Our loader reads both, plain
PyYAML reads the second as a string (D-180; `tests/python/test_yaml_numbers.py`).

**Quick mode.** A scenario file has no quick switch. `tools/gallery.py --quick` and
`tools/classify_rules_eval.py --quick` apply the per-scene thinning in `gallery.py`'s `QUICK` table
(scatterer densities × 0.1 to 0.5, 4 or 40 pings, coarser pixels, 12 to 16 Bellhop arrivals) and
write to `build/gallery_quick/`, never to `docs/figures`. A thinned scene is a different random
draw, so its numbers are not the full-size numbers (section 6).

### An environment built in Python (sonar-z5oc)

A scenario's `environment:` can be built in Python and handed in with `envbuild.scenario(env, "<scenario>")`: the
scenario's own environment is REPLACED (not merged) and the result is expanded as the YAML path expands it, so values the
scenario types against the new site are reported as for a file. Opt-in noise: `receiver.ambient_noise.components` and
`.extra` (docs/CONFIGURATION.md); a ship with its own source spectrum: `ship_signature.source_spectrum_db`. Bellhop
can be given a surface shape (`altimetry`), a bottom that changes with range (`geoacoustics_by_range`) and the profile
interpolation (`ssp_interpolation`) through `envbuild.ocean(...)`; a scenario's `propagation.environment` takes the same
keys. Added since, all opt-in (sonar-z25q): rain noise (`receiver.ambient_noise.rain_rate_mm_hr`, Ma, Nystuen and Lien
2005), the Chen-Millero sound speed (`formula="chen_millero"`, Wong and Zhu 1995) and the Jensen et al. (2011) Table 1.3
seabed rows `jensen_2011_*` (moraine, chalk, limestone by name); vacuum and rigid bottoms came with D-382. What is not
modelled (KRAKEN outside the tests and the rest): `docs/tasks/ENVIRONMENT_NOISE_VIZ.md`.

## 5. Validation and calibration

**What is missing first:** no comparison with data from the project's own sonars; no measured
target strength; no site. The comparisons below are against other models, closed forms and three
public channel data sets.

| Compared | Against | Result | Source |
| --- | --- | --- | --- |
| Image-source tier | Bellhop, Pekeris waveguide (100 m, 1600 m/s bottom), 1 kHz, 0.1 to 3 km | coherent TL 0.06 dB median, 0.4 dB worst; incoherent (1 and 8 kHz) 0.1 dB median, 0.7 dB worst; first four delays within 2 µs | `test_propagation.py`; RES "Propagation, reverberation and noise". Reproduced here: `EXAMPLES.md` example 11 |
| Bellhop's own rays; the eigenray tier | KRAKEN normal modes, 8 kHz, 1 to 10 km, incoherent | Bellhop's rays (not our provider): at most 0.21 dB (RES; no test asserts it: the bound is 0.5 dB), below 0.1 dB from 2 km (asserted); the eigenray tier with 80 arrivals within 0.5 dB at every range (asserted); with only 8 arrivals kept, 4.9 dB too much loss at 10 km (the fault that led to D-39) | `test_kraken_crosscheck.py`; RES "Rays against normal modes at 8 kHz" |
| Eigenray tier | PyRAM 1.3.0 parabolic equation, Pekeris and an upslope wedge, 6, 8, 10 kHz, 500 m window averages | largest window difference 1.42 dB, depth mean at most 0.44 dB; bounds 3 dB and 1 dB | `test_ram_crosscheck.py` docstring (D-149); RES "Rays against normal modes at 8 kHz" records it |
| N-layer `layered_reflection` (`(U, W)` recursion) | `Kraken/bounce.exe` plane-wave reflection coefficient (`D-300`) | `< 1e-14` C++ vs Python parity; `2.1e-6` max complex reflection difference vs `bounce.exe` | `test_layered_and_elastic_bottom.py`, `test_wave_oracles.py`; PN 37 |
| Eigenray / Bellhop broadband `1/B` pulse-gated TL | `Scooter/scooter.exe` `.grn` cylindrical Hankel wavenumber quadrature & `PyRAM` (`Abraham 2019` §3.2.4.2, `confirmed`, `D-300`) | `0.008 dB` vs `scooter.exe` and `0.010 dB` vs `PyRAM` (`krakenc.exe` + `field.exe` leaky Pekeris modes cross-checked) | `test_wave_oracles.py`; PN 41 |
| `refracted` tier, past two caustic passages | `Scooter/sparc.exe` (time-marched FFP, separate process), a compact sound channel scaled to 1 kHz, 600 m | the 3-turn path: SPARC 178.9 deg from the tier (sign wrong: its 0/1 caustic index), +0.7 dB; one passage (500 m) -6.3 deg, -0.33 dB | `test_sparc_oracle.py` (`GPUSONAR_SLOW_ORACLES=1`; the fault `xfail(strict=True)`); `docs/tasks/FLS_REFRACTION.md` |
| `refracted` tier, gradient duct and thermocline | SPARC, 1 kHz (duct, 200-500 m) and 1.5 kHz (thermocline, scaled from the scenes' 120 kHz, 50-150 m) | single paths: phase within 22 deg, level within 3.2 dB; a near-grazing coincident group in the duct at 500 m 15.9 dB too loud (`xfail(strict=True)`) | `test_sparc_oracle.py` (`GPUSONAR_SLOW_ORACLES=1`) |
| Image-source tier, fluid and layered bottoms | SPARC, 30 m isovelocity water, 1 kHz, 100 and 200 m | fluid half-space: first bottom bounce phase -14 deg at 16.7 deg grazing, -1.1 deg at 8.5 deg (plane-wave coefficient on a spherical wave), level within 0.12 dB; a head wave -40.9 dB re the direct arrival at 200 m, which the tier lacks. 1 m soft layer: first bounce +18 / +1.5 deg; the whole window correlates 0.83-0.88 (one-frequency layered coefficient) | `test_sparc_oracle.py` |
| Eigenray tier, N × 2-D | Bellhop3D over a 180 m seamount, 8 kHz | −3.8 dB on the flanks (ours too loud), −2.2 dB over the summit: quantified (D-149). At converged oracle beams (481 × 361 Gaussian, D-197) ours minus 3-D is −3.99 and −4.01 dB on the flanks, −2.17 over the summit, +0.01 and −0.62 beside; Bellhop 2-D and Bellhop3D's N × 2-D mode agree to 0.001 dB on a level bed, and the 1.0 dB recorded at 7 km with D-149 was the oracle's 121 Gaussian elevation beams | `test_seamount_3d.py`, `test_bellhop_nx2d_agreement.py`; D-149, D-197 |
| `eigenray3d` tier | Bellhop3D's converged 3-D field over the same seamount, bearings −24, −4, 16, 36°, 0.5 to 6.5 km | ours minus 3-D −0.01, −0.10, −1.17, +0.01 dB (bound 1.5 dB); ours minus N × 2-D −0.45, +3.37, +2.24, −0.71 dB | `test_seamount_3d.py::test_eigenray3d_tier_over_the_seamount` (8 minutes, `GPUSONAR_SLOW_ORACLES=1`); `docs/tasks/PROPAGATION_3D.md` P4 |
| Boundary models at 68 kHz | Gallaudet (2001), printed band means, one site, 3 m/s wind | bottom (`fluid_sediment`, the site's fitted inputs) −0.2 and +3.9 dB from the means; surface `bubble_layer_surface` +3.4 and +13.0 dB (above the data); printed values are raw sonar-equation numbers with up to −9 dB of transmit-pattern bias, averaging unstated | `test_gallaudet_boundaries.py` (characterisations); D-193 |
| Range-dependent sound speed | closed forms and Bellhop | 37 tests | `test_ssp_range.py`; RES "Water that changes with range" |
| Echo level end to end | SL − 2TL + TS | 0.004 dB free field; 0.005 dB and 0.13 µs through images | `tools/sst_validation.py`; RES "Closed forms through `run_scenario`" |
| Reverberation level | analytic prediction, Lambert seabed | within 2 dB in every range bin, mean within 1 dB; `medium_sand`: mean +0.27 dB | `test_reverberation.py`, `sst_sediment_reverb` |
| TR 0702 (SST), section by section | what the report states | a 61-row matrix, `docs/figures/sst_validation.md`. **Neither worked example is a numerical reproduction**: the report prints no parameters | `test_sst_validation.py`; RES "Validation against TR 0702" |
| Francois-Garrison absorption | 21 published values | within 0.6 % | `REFERENCES.md` section 7 |
| Time spreading | measured channels, three sets (below) | Gaussian Doppler shape confirmed at three sites; decay-time rule not settled; one fitted rms height per recording closes the coherent-share gap; one K shape per sea does not predict scintillation | `tools/channel_validation.py`, `channel_watermark.py`, `channel_smartocean.py`; RES "Time spreading against measured channels"; PN 21 |
| Ambient noise | requested spectrum; sin(kd)/(kd) | within 1 dB, 0.5 to 30 kHz; coherence within 0.12 | `test_noise.py` |
| GPU kernels | host kernels | sampled-pulse synthesis host against CUDA 3.9e-7 | RES "Sampled pulses and per-ray Doppler in the C++ engine" |

**The measured channel data sets** are fetched at test time and **never committed**
(`tools/fetch_channels.py`; `docs/OPEN_SOURCE.md` section 3.13; the tests
skip when the data directory variable, `GPUSONAR_UACR_DIR` or `GPUSONAR_WATERMARK_DIR`, is not set):

| Set | Licence as `OPEN_SOURCE.md` records it | Band | Used for |
| --- | --- | --- | --- |
| Underwater Acoustic Channel Repository (UACR) on Zenodo, the "Purple" recordings among them | CC BY 4.0 | 12.5 kHz | Doppler shape and width, decay time, coherent share; the basis of D-84 |
| Watermark benchmark channels (three of five) | **not recorded: to check**; the archive carries no licence text | 14 and 35 kHz | Doppler shape, scintillation, band ratio; no geometry or sea state is stated |
| SFI Smart Ocean | CC BY 4.0; behind a login, supplied to a session by the owner | 4 to 8 kHz | one clean surface bounce, noise statistics (K shape 3.5), the fjord tail |

No data set states a sea state: every sea parameter in those comparisons is fitted or assumed, and
each table in RES says which.

**Calibrating the simulator to a log** (`python/gpusonar/simcal.py`, `tools/calibrate_sim.py`,
`docs/SIM_CALIBRATION.md`). The simulator is linear in each contribution, so each boundary and the
noise are simulated alone, imaged exactly as the log is, reduced to a range profile (median over
bearings, which ignores targets), and the log's profile is fitted as a non-negative sum of them.
The factors are written as scenario overrides (`offset_db` per boundary, the noise level). A log
with unknown gains gives only differences between terms. A SAS image gives scatterer density and
shadow depth from its speckle, never absolute levels.

The self-check (`tests/python/test_simcal.py`) hides three settings in a simulated log. Run on
this tree (`EXAMPLES.md` example 9, and the test itself with `-s`):

| Quantity | Hidden | Found here | `SIM_CALIBRATION.md` and RES said when first written |
| --- | --- | --- | --- |
| Bottom strength offset | +6.0 dB | +5.9 dB | +6.1 dB |
| Surface strength offset | −4.0 dB | −4.0 dB | −4.0 dB |
| Ambient noise level | 38.0 dB re 1 µPa²/Hz | 38.6 dB | 38.0 dB |
| Misfit | — | 0.16 dB RMS | 0.17 dB RMS |

The test passes (its tolerances are 1.0, 1.5 and 1.0 dB). `SIM_CALIBRATION.md` and RES were
corrected to the "found here" column on 2026-11-24 (D-182); which change moved the numbers was not
traced. The log comes from the same simulator, so this checks the method, not
the models: model error (a seabed that is not Lambert, a beam pattern that is not the config's) is
not in these numbers. **No real log has been through `calibrate_sim.py`** (`docs/tasks/REAL_DATA.md`,
`sonar-sul`): the owner has to supply the data and the facts listed in that file's section 3.

## 6. Determinism and reproducibility

- **One seed per scenario.** `seed` makes `numpy.random.default_rng(seed)` in `run_scenario`; the
  scene is drawn from it first, then, in order, motion disturbances, board clock jitter,
  reverberation and noise for each ping. `time_spread` and `basin_reverberation` take the same
  seed unless they state their own; one-way sources have their own generator
  (`default_rng([seed, 0x50])`), so adding a source does not change the rest.
  `simulate_ping` called directly with no `rng` draws fresh noise each call: pass one.
- **Same machine, same seed: identical samples.** Measured here with
  `docs/handoff/examples/determinism.py` on `fls_120k_transit` (two pings, reverberation, noise,
  ADC): two runs hash the same; seed 1 differs.
- **C++ against NumPy engine: rounding only.** The same run with `engine="numpy"` differs by
  6.2e-9 against a largest sample of 0.018 (relative 3.4e-7, single precision), so sample hashes
  differ while every result agrees. `STATUS.md` item 32 notes that `fls_120k_rough_surface` gives
  different hashes on the two engines and that nobody checked whether beyond single precision.
- **Host against GPU: rounding only.** The gallery regenerated on an NVIDIA L4 at D-179 equals
  the D-174 gallery, a different job on the same GPU type, "to GPU rounding (relative 4e-4 at
  most; detection, track and class counts equal)" for every scene the code change did not touch
  (D-179). Host against CUDA, RES reports agreement "to the digits printed" on whole scenarios.
  Measured here: `wreck_sas` at full size on this CPU gives sway 0.053 λ, heave 0.044 λ and
  sharpness 59.62 / 219.62 / 224.55, the values in `docs/figures/gallery.json` from the L4.
  Detection counts can differ where a cell sits within rounding of its threshold
  (`detect.cfar` docstring).
- **A scene re-draw.** Changing anything that changes how many random numbers the scene consumes
  (an item's extent or density, an added item, a different ping count before a draw) gives a new
  realisation of everything drawn after it. D-171 widened the SAS scenes' seabed from 48 m to 53 m
  ground range: `wreck_sas` went from 9,180 to 13,555 scatterers and `minefield_sas` from 14,870 to
  20,558, and "before and after are not paired": the motion disturbance, the speckle and the object
  levels are all new draws. Compare such changes over several seeds
  (`tools/classify_rules_eval.py --seeds N` does this for the tracking scenes), not on one.
  `--quick` is a re-draw too.
- **Replay.** A recording replayed through the same chain gives the same reports
  (`tests/python/test_live.py::test_replaying_the_recording_gives_the_same_reports`; `EXAMPLES.md`
  example 6: identical apart from `processing_seconds`). The two live-chain engines agree to about
  1e-7 relative on every number of the report, not bit for bit (`EXAMPLES.md` example 5).
- **Not reproducible from the repository alone:** anything at the `eigenray` tier without Bellhop;
  the measured-channel comparisons without the fetched data; GPU timings without an L4.

## 7. Where a ping's time goes: the stage timers (sonar-0kor)

**Opt-in; off, nothing is measured and no record changes** (`python/gpusonar/sim/stage_timer.py`; every hook returns
at its first line when no collection is active). Switch them on with `GPUSONAR_SIM_TIMINGS=1` (then `run_scenario`
attaches `timings` to its `ScenarioResult`) or around any call with `with stage_timer.collect() as t:` (then
`t.as_dict()`). The tool prints the table and writes JSON:

```bash
GPUSONAR_BELLHOP=... tools/sim_stage_timing.py --scene flank_12km_3row --pings 2 --sim-backend cuda --json t.json
tools/sim_stage_timing.py --scene fls_120k_transit --pings 3 --check-off --digest   # also: records the same with the timers off?
GPUSONAR_JOB=simtiming GPUSONAR_ORACLES=1 tools/gpu_job.sh                          # the package's set on a GPU job
```

- **Stages** are laps of `simulate_ping` that partition the ping's wall time exactly (their sum is the ping's wall by
  construction): `setup`, `scene_evaluate`, `paths` (eigenrays and pairing; on the first ping of a Bellhop scene it
  holds the Bellhop run), `beam_floor`, `echo_synthesis`, `echo_taps_and_basin`, one `reverberation_<i>_<model>` per
  item, `reverberation_series` and `echo_synthesis_wait` (both with the overlap only, below), `cross_ping`, `sources`, `direct_arrival`, `reference_and_clocks`,
  `noise`, `receiver_gain`, `adc`, `record_assembly`, `other`.
- **Detail** is timed with its own clock inside a stage and is a split of it, not added to it:
  `bellhop.program`, `bellhop.read_arrivals`, `bellhop.eigenray_lookup`, `echo_synthesis.synthesize_into` (the whole
  C++ call: host preparation, transfer, kernel and read-back are not separated: no timer was added inside the C++),
  and per reverberation item `power_setup` (with `power.eigenrays`, `power.beam_patterns`, `power.pairs`) and
  `series_cpp` (with `.draws`, `.accumulate`, `.finish`) or `series_numpy`.
- **Run** laps: `config_and_provider`, `scene_build`, `pings_s`, `between_pings`, `write_output`.
- **Concurrency.** The stages run one after another on the calling thread; inside a stage OpenMP threads (host
  synthesis and reverberation sum), `parallel_normal`'s threads (the draws) or the device work while it waits.
  One exception, on CUDA by default and on Metal only with `GPUSONAR_SIM_OVERLAP=1` (never run on Apple hardware): since the same package (`sim/overlap.py`) the echo synthesis runs on a worker
  thread while the calling thread works out every reverberation item's power setup (the `reverberation_<i>_*`
  stages), then each item's series in item order (`reverberation_series`); the series are added after the echoes, so
  the record is the one made in turn. The synthesis's own seconds are then the detail `echo_synthesis.synthesize_into`;
  on CUDA the series' C++ sum waits for the kernel (one thing at a time on the device's default stream), so
  `reverberation_series` holds that wait and `echo_synthesis_wait` is what is left of it (0 in the measured scenes).
- **Backends.** The timers are Python-side and work the same on host, CUDA and Metal; on Metal they are written to the
  same interface and have not been run (no Apple hardware here).
- **Records.** On the host backend the records with the timers on are the records with them off bit for bit
  (`tests/python/test_stage_timer.py`; `tools/sim_stage_timing.py --check-off`). On CUDA two runs of the same scene
  are not bit for bit the same whether or not the timers are on: the echo kernel adds with atomic float adds whose
  order is not fixed (measured: largest difference 6.3e-7 of the peak on `flank_12km_3row`, 1.2e-7 on
  `fls_120k_transit`; job `6b1235b09a452457e186a909`, A10G). That was so before this package; the tests hold CUDA
  records to 1e-5 of the peak.

What the timers measured, and what was made faster without changing a record, is in `docs/RESULTS.md`,
"Simulator stage timers and speed-ups (sonar-0kor)".

### 7.1 The HFM re-seed interval (sonar-td8u)

**Default per backend: 8 on host and CUDA, 4 on Metal** (the owner, 2026-12-04: "yes 8 for cpu and cuda, metal stays at
4"; D-335 built the switch with 4 everywhere). The echo kernel puts the phase of a hyperbolic sweep exactly every
`interval` samples and steps it by a recurrence in between (`synth_kernel.hpp`; Metal `synth_metal.metal`). The step is
exact for a quadratic phase only; for HFM it is off at step k of a block by D3 k (k - 1) (k - 2) / 6 cycles, D3 the
phase's third difference a sample (`docs/PHYSICS_NOTES.md` Sec. 48). A longer interval does fewer exact evaluations
(a `log1p` and three trigonometric pairs a block) and so less work a sample. The default is set in ONE place, C++
`sim::hfm_reseed_default(Backend)`, read from Python as `core.synth_hfm_reseed_default(backend)`
(`python/gpusonar/sim/reseed.py`); `SynthParams::hfm_reseed_interval` 0 means it, and `synthesize` resolves it before
any kernel runs. Override on every backend:

```yaml
synthesis: {hfm_reseed_interval: 4}      # 1, 2, 4, 8 or 16; absent: the backend's default; anything else refused
```

or `simulate_ping(..., hfm_reseed_interval=4)`, or `core.synthesize_into(..., hfm_reseed_interval=4)`.

- **4 makes the records made before the default moved,** bit for bit on the host (checked against the hashes of the
  module built before the switch: `flank_12km`, and the 12 km-like test scene at 8 kHz and 102.4 kHz).
- **What it reaches:** given, every kernel call of the ping: two-way echoes, `cross_ping`, one-way `sources`, the direct
  arrival, a basin's own-ping pulse (`sim/reseed.py` carries the ping's value to `sim/sources.py`). CW, LFM, Gaussian
  and sampled pulses are re-seeded every 16 as before and ignore it (their phase is quadratic: the recurrence is exact).
  Direct calls of `core.synthesize_into` outside a ping (tools, figures) take the backend's default.
- **`extra_json`:** a record whose HFM echoes used an interval other than 4 says which, `{"gpusonar":
  {"hfm_reseed_interval": 8}}`: every default host or CUDA HFM record now carries it; a Metal default record, a record
  made at 4, and every record made before, carry nothing. So a record made at 4 and one made at 8 can be told apart.
- **Engines:** the NumPy engine has no analytic-pulse synthesis (`sim/engine.py`), so an HFM echo goes through the C++
  kernel on either engine and takes the same interval; there is no second implementation to hold equal.
- **Backends:** host and CUDA run the same kernel body (8 by default); Metal has its own and stays at 4 (float32
  stepping; never compiled or run: `docs/METAL.md`). **A Metal record and a host record of the same HFM scene differ by
  the 4-against-8 stepping (about 2e-7 of the peak) besides float32: compare them at the same interval.** On CUDA the
  records differ run to run by the kernel's atomic adds (up to ~7e-7 of the peak, D-330), the size of the 4-to-8 move.
- **What moved** (`docs/RESULTS.md`, "HFM re-seed interval", "The default moved"; ours): host records, worst first,
  `flank_12km_3row` by 2.1e-7 of the peak (rms 8.0e-8), `flank_12km` 1.8e-7, `flank_patrol` sent as HFM 6.3e-8,
  `flank_12km_deep` 4.4e-8; a later CUDA ping of `flank_12km_3row` 16.72 -> 12.40 s, a host ping of
  `flank_12km` 220.5 -> 147.9 s. Through the chain on `flank_12km_3row` and `flank_12km_deep` (4 pings) detections,
  SNR to 4 decimals, track confirmation and kinds are the same; depth reads move by at most 1.6 mm, inside CUDA's own
  run-to-run spread. Tool `tools/hfm_reseed_study.py --intervals 4 default`, job `GPUSONAR_JOB=hfmreseed`.
- **Committed results made at 4, and which are stale** (sonar-7gmg, 2026-12-04; ours). Only records whose pulse was the
  analytic `type: hfm` took the interval: the shipped Flank sonars send it since D-283 (merged 2026-12-01); before that
  they sent `{type: sampled, source: hfm}`, which this interval never reached, and the named `hfm<T>` cases of the deep12
  and HFM-Doppler tools still do. So `docs/design/flank_12km.json`, `flank_stage2.json`, `multipath_depth_study.json`,
  `short_range_mode.json` and the Doppler evaluations of 2026-11-29 (`doppler_bank_eval`, `doppler_d3_eval`,
  `doppler_large_submerged_eval`, `doppler_baseline`) and `hfm_doppler_eval.json` were never made at interval 4 and are
  not stale by D-338. Made at 4 and regenerated: `docs/design/direct_sound_study.json` (host, about 40 s): its 12 moved
  numbers are all `peak_db_re_adc` of the 3-row sonar's two coupling recovery sets, the largest by 5.1e-9 dB; the
  current tree at 4 reproduces the committed file exactly, so that is the whole of D-338's move there. Made at 4 on CUDA
  and NOT regenerated (on the device the 4-to-8 move is inside its own run-to-run spread, and each would also take in
  everything merged since): `docs/figures/gallery.json` and its long-range figures, `docs/tasks/doppler_deep12_eval.json`
  (its `<ss>_baseline` cases only), `face3x40_deep12_eval.json` (its `ss3_baseline` / build baselines),
  `depth_range_sweep.json`, `audit_measurements.json`, and `docs/handoff/examples/live_flank_12km_*`; the GPU job lines
  are in the sonar-7gmg report. `face3x40_deep12_eval_job1.json` records a superseded projector position and
  is kept as it is. The timings quoted at 4 (e.g. EXAMPLES.md 5b, `18 min 21 s` on four CPU threads) are of the old
  interval.

### 7.2 Dense SAS seabeds: the cost and the opt-in convolution seabed (sonar-43ov)

A point seabed costs, every ping, host NumPy work per point (scene evaluation with shadows, pairing, beam floor: about
4.9 us a point) and kernel work per kept path x element x pulse sample (30.5 ns an update on one CPU core, 2.6 to 5.6 ns
on an A10G with the kernel as it was at the start of wave 10). `sas_minsas_survey` (6.16 M points, 2.77 M kept a ping,
48 elements, 150 pulse samples) took 83 s a ping on the A10G, 3.7 h a run. `tools/sas_synth_cost.py` prints the stage
table, the paths reaching the kernel and the kernel's ns per update for any scene.

`synthesis: convolution` on a `type: seafloor` item (opt-in; `python/gpusonar/sim/fast_seabed.py`; on the C++ engine the
whole ping is `core.SimConvSeabed` in `libs/sim/src/conv_seabed.cpp`, on CUDA `libs/sim/src/conv_seabed_cuda.cu` with
the bed kept on the device, sonar-lnnh) keeps the same scatterers and replaces the per-pair pulse by
four fine-grid weights per (scatterer, element) and one FFT convolution per element and time-compression bin. Against
the point kernel: -59 dB record error energy on a moving sparse bed; on a 100,000-point dense bed the SAS image is the
same to -75 dB (complex correlation 0.9999998), with speckle, grain, shadow and level unchanged; 8.5 times faster on
one CPU core for that scene (160.9 s -> 18.9 s), 39.5 s a survey ping on one core. Free field only; its limits and
the measurements are in `docs/tasks/SAS_IMAGE_QUALITY.md` section 14. Tests: `tests/python/test_fast_seabed.py`,
`tests/python/test_conv_seabed_cpp.py` (C++ against NumPy), `tests/python/test_conv_seabed_device.py` (CUDA against
the host C++, GPU job). Since `sonar-lnnh` it is the SAS default (the owner, 2026-12-09): a SAS scenario's seafloor item without
`synthesis` takes it where the scenario allows (free field, a still Lambert bed, an analytic pulse, no beam plan, clock
errors, cross-ping echoes, INS pose table or wake curtain), else the point bed with one log line why. Known limit: raw
element records differ from the point bed's by -58 to -67 dB of a patch's energy off the transmit main lobe (-71 dB at
broadside), the SAS image by -80 dB or less; set `synthesis: points` for raw off-broadside records. On an A10G the
`survey`'s ping takes 1.26 s against 14.3 s with the point bed (job logs `convgpu2`, `convgpu8`; section 15.4 of
`docs/tasks/SAS_IMAGE_QUALITY.md` has every scene). The SAS static scatterers (mesh points, boxes, spheres, trihedral SBR points) go through the same synthesizer by default in SAS mode since D-416 (`synthesis.static_scatterers: convolution`, `points` opts out; `points` default elsewhere; section 15.5 there). `tools/conv_bed_image_check.py` compares the two beds' SAS images on a shipped scene.
