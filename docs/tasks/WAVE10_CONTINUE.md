# Wave 10: instructions for the agent that continues (written 2026-12-09)

Read `CLAUDE.md`, `docs/HANDOFF.md` sections 2, 3, 4 and 11, then `docs/DECISIONS.md` D-388 to D-406 (what was
merged, what is open, the owner's decisions). The owner pays per token now: be brief, work one package at a time,
push after each, and ask before any default result moves.

## State

- Development branch `claude/gpu-sonar-suite-u289p5` holds all eight wave 10 package branches (D-407, D-409, D-411,
  D-412) and the `sonar-gb8x` fixes (D-408, D-410). Full GPU suite on the first merge (six shards, 2026-12-09,
  commit 1ad6bc8): 6,540 passed, 0 failed, 177 scenarios; that run predates D-407 to D-412.
- In progress, no result yet: a six-shard GPU suite on commit 4c9aad6, and another agent tightening the 5 km check
  of `test_depth_range_sweep.py` named in D-410 (D-413).
- Owner's switches: D-406 shipped `propagation.kernel_speed: record` and `chain.imaging_profile.record_profile: true`
  OFF; D-410 flipped `kernel_speed` to `record` (owner 2026-12-09) and D-408 flipped `record_profile` to `true`.
- The `pkg/w10-*` branches on GitHub and the bundle `w10-branches.bundle.bin` in the Hugging Face dataset
  `mszarski/gpusonar-ci` are no longer needed for merging.

## Merged (branch -> decision)

| Branch | Decision | What |
| --- | --- | --- |
| `pkg/w10-refs2` | D-407 | four reading notes (Butler 2018, Chen 2019, Olson 2016, Haghighat 2016); cover-only Blondel note dropped |
| `pkg/w10-tsrefs` | D-407 | opt-in per-bounce hull roughness (`roughness_bounces: first \| all`) |
| `pkg/w10-convgpu` | D-407 | convolution seabed as the SAS default (C++, CUDA); `static_scatterers: convolution` opt-in |
| `pkg/w10-metal` | D-407 | Metal kernels (passive, mesh PO/SBR, seabed FFT), `docs/METAL.md` inventory |
| `pkg/w10-range` | D-407 | record states the sound speed at the array depth; 25 records move |
| `pkg/w10-hull` | D-409 | small-craft and displacement hull meshes, opt-in |
| `pkg/w10-sasambig` | D-411 | along-track ambiguity weight default; eight `sas_auv` scenes (and three `base:` twins) on `sas_minsas120` |
| `pkg/w10-flsnoise` | D-412 | flat 36 dB receiver self-noise; `fls_330k_3d` `cell_statistic: multiscale` |

Related, no branch: D-408 and D-410 (`sonar-gb8x`: `record_profile` fix, `ray_depth` travel-time sound speed,
bounce-aware `profile_depth_sigma`, `kernel_speed: record`).

## Still open: worse / limits from D-407 to D-412

- D-407: the GPU redraw of the gallery and nine SAS scene pages (convolution seabed) is owed. `pkg/w10-metal` is
  host-emulated and syntax-checked, never compiled on Apple Silicon; `sim_mesh_sbr_evaluate` with
  `roughness_rms_m > 0` refuses `Backend::Metal` and `metal_arithmetic`; Metal lags `static_scatterers: convolution`
  (`docs/tasks/CPP_PARITY.md` 3.9). `pkg/w10-range` moved 25 records (mapped ranges 4 m or less,
  `docs/tasks/PROFILE_RANGE.md`). `static_scatterers: convolution` stays opt-in (`default: points`) until its
  reframe difference is explained.
- D-408: the full six-shard GPU suite had not run on D-408 when written.
- D-409: all hull dimensions in `configs/meshes/hull_forms.yaml` are `ours, unconfirmed`; the NACA 00xx thickness
  form is `unconfirmed`. `displacement_hull` does not cure the horizontal beam-aspect excess (36.0-44.4 dB at 25 kHz
  vs old 36.8-45.9 dB; 51.7-77.6 dB at band vs old 59.2-75.0 dB).
- D-410: at 5 km in `test_depth_range_sweep.py:340` (`cast_growth`), `no_growth` and `cast_here` both reach the
  surface ceiling (`331.6 m`), so the check holds as `<=` there (strict `<` holds at 1.7 km); the check is being
  tightened (D-413, in progress). Eigenray scenes with a record sound speed unlike the source-depth speed change
  echo timing; `kernel_speed: source` opts out.
- D-411: `stripmap_points` bounds widened (peak position 3 -> 4 mm, range-uniformity ratio 1.08 -> 1.10). The
  `point_grid_sas_auv` 140 m row loses about 25 dB more to absorption at 330 kHz than at 200 kHz. The
  `docs/SCENARIOS.md` multipath table keeps its 2026-11-26 `sas_auv` figures. Gallery and SAS scene pages of the
  swapped scenes wait on the GPU redraw.
- D-412: `fls_170k_traffic` and `fls_170k_traffic_realenv` do not set `receiver.self_noise: true` (owner decision
  on `docs/tasks/hull_pending/traffic_scene.diff`); their five-seed closing-boat test is `xfail(strict=True)`. The
  36 dB level is `ours`; element sensitivity and preamplifier noise are `unconfirmed`. Shadow-fill multipath
  (`image_source` with wind on the 7 bed scenes) is not switched; it awaits the wind shadow study and a real
  shadow-contrast anchor (`docs/tasks/HANDOFF_sonar-lhd7.md`).

## Still open: work with no branch, by priority

1. `sonar-qp1m`: regenerate the stale rows of `docs/own_rays_vs_bellhop.json` at Bellhop's fixed step, the step
   ladder, the spline twin's 40x beam ladder, Gulf of Lion summer (0.7 dB under the exact form at its target).
   Commands in `docs/tasks/HANDOFF_sonar-nye6.md`. CPU jobs on the GPU boxes.
2. `sonar-emsw`: finish ranking arrivals after the wind's surface loss (`rank_after_loss`, off).
   `docs/tasks/HANDOFF_sonar-emsw.md`.
3. Remaining Bellhop gaps: coherent loss on relief and fjord scenes, the `flank_ridge_nx2d` row drift, the twelve
   options not built (`docs/tasks/OWN_TRACER_CAPABILITIES.md`), a full table of the own 3-D tracer against
   Bellhop3D.
4. `sonar-0aby` (embed three.js, redraw every scene page), examples with every option on, a fresh whole-project
   audit.

## Waiting on the owner

- A real FLS or SAS image with a known shadow (the shadow-depth anchor); element sensitivity and preamplifier
  noise (the 36 dB self-noise is ours); a Mac for Metal; the board and per-ping time budget.
- Decisions: fast static scatterers as SAS default once the reframe test passes; a default hull condition
  (recommended: none until a diffuse strength has a source); the wreck scenes' hull form.

## Practical notes from this session

- GPU jobs: archive a commit, upload it to the dataset, run `tools/gpu_job.sh`; `GPUSONAR_ONLY` takes full
  `tests/python/...` paths separated by spaces. A10G and L40S queue for hours when many jobs are submitted at once:
  six shards at a time is the practical limit. Job logs are fetched with `hf jobs logs <id>`.
- Scene pages: draw in six parallel jobs of about 30 scenes (`tools/scenario_view.py <names> --3d --three cdn
  --audio none --quick --backend cuda --timeout 2400 --out docs/figures/scenes`), then build the index locally with
  `--all --skip-existing --index` from the `.facts.json` files and delete the `.facts.json`, `.trace.json` and
  `thumbs/` afterwards.
- `tests/python/test_timespread.py::test_flank_static_trial_2row_and_perpath_bit_exact_regression` fails on the
  development machine and passes in the GPU job (`docs/handoff/TESTS.md` section 4).
- Agents must merge the development branch into their branch before every report; `docs/tasks/SAS_IMAGE_QUALITY.md`
  sections are numbered 8 to 13.1 on the development branch and new sections take the next free number.
