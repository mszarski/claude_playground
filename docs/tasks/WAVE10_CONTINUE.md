# Wave 10: instructions for the agent that continues (written 2026-12-09)

Read `CLAUDE.md`, `docs/HANDOFF.md` sections 2, 3, 4 and 11, then `docs/DECISIONS.md` D-388 to D-406 (what was
merged, what is open, the owner's decisions). The owner pays per token now: be brief, work one package at a time,
push after each, and ask before any default result moves.

## State

- Development branch `claude/gpu-sonar-suite-u289p5` holds the first merge of wave 10. Full GPU suite on it (six
  shards, 2026-12-09, commit 1ad6bc8): 6,540 passed, 0 failed. 177 scenarios.
- Shipped OFF by the owner's choice (D-406): `propagation.kernel_speed: record` and
  `chain.imaging_profile.record_profile: true`.
- Eight package branches are NOT merged. They are on GitHub as `pkg/w10-convgpu`, `-range`, `-metal`, `-refs2`,
  `-tsrefs`, `-flsnoise`, `-sasambig`, `-hull` (pushed 2026-12-09 with the owner's permission, at the heads in the
  table below): `git fetch origin 'refs/heads/pkg/w10-*:refs/heads/pkg/w10-*'`. A second copy is the git bundle
  `w10-branches.bundle.bin` in the private Hugging Face dataset `mszarski/gpusonar-ci` (needs the development
  branch at or after commit e77d1f5).

## The branches, in the order to merge them

Each merge: merge the development branch into the package branch, resolve, rerun its tests, run the full GPU suite
(`tools/gpu_job.sh`, `GPUSONAR_SHARD=I/6`, `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1`), one `docs/DECISIONS.md` entry
(next is D-407), move the five Since-lines, push.

| Order | Branch (head) | What | State |
| --- | --- | --- | --- |
| 1 | `pkg/w10-refs2` (90a3bea) | reading notes: Butler 2018, Chen 2019, Olson 2016, Haghighat 2016, Blondel 2009 | documents only; merges cleanly; drop the cover-only Blondel note |
| 2 | `pkg/w10-tsrefs` (95be4c1) | opt-in per-bounce hull roughness (`roughness_bounces`) | finished; CUDA parity passed; two document conflicts (already resolved once inside `pkg/w10-hull`) |
| 3 | `pkg/w10-convgpu` (3f96c9f) | fast (convolution) seabed as the SAS default, C++ and CUDA; fast static scatterers opt-in | finished; merges cleanly; rerun the twelve test files its report names; gallery and nine SAS scene pages need a GPU redraw |
| 4 | `pkg/w10-metal` (57e8412) | Metal versions of the passive, mesh and seabed-FFT kernels; inventory and Mac checklist in `docs/METAL.md` | finished; never compiled; merge after 3 (three conflicts) |
| 5 | `pkg/w10-range` (4b3a358) | the record states the sound speed at the array (owner 2026-12-09) | finished and measured; 25 records change; mapped ranges moved 4 m or less |
| 6 | `pkg/w10-flsnoise` (7b6e247) | receiver self-noise flat 36 dB (owner 2026-12-09), shadow fill | part done; `docs/tasks/HANDOFF_sonar-lhd7.md` on the branch says what is safe |
| 7 | `pkg/w10-sasambig` (130b928) | the eight `sas_auv` scenes remodelled on the MINSAS 120 (owner 2026-12-09) | not ready: at least nine tests failing; `docs/tasks/HANDOFF_sonar-v6rn.md` on the branch |
| 8 | `pkg/w10-hull` (72b4f50) | small-craft and displacement hull meshes | built, no test run; `docs/tasks/HANDOFF_sonar-ba7d.md` on the branch |

## Work with no branch yet, by priority

1. `sonar-gb8x`: the chain's ray depth by travel time, and the receive-window edge artefact when imaging through a
   record's profile; then switch `kernel_speed: record` and `record_profile: true` on by default with a before ->
   after for the owner. `docs/tasks/HANDOFF_chain_depth_and_profile_imaging.md`. This decides FLK-3 (partly met).
2. `sonar-qp1m`: regenerate the stale rows of `docs/own_rays_vs_bellhop.json` at Bellhop's fixed step, the step
   ladder, the spline twin's 40x beam ladder, Gulf of Lion summer (0.7 dB under the exact form at its target).
   Commands in `docs/tasks/HANDOFF_sonar-nye6.md`. CPU jobs on the GPU boxes.
3. `sonar-emsw`: finish ranking arrivals after the wind's surface loss (`rank_after_loss`, off).
   `docs/tasks/HANDOFF_sonar-emsw.md`.
4. Hull roughness images under three fouling conditions: rerun after branch 3 is merged (the job timed out on the
   slow point seabed; baseline saved only in the session's scratch, so rerun it too).
5. Remaining Bellhop gaps: coherent loss on relief and fjord scenes, the `flank_ridge_nx2d` row drift, the twelve
   options not built (`docs/tasks/OWN_TRACER_CAPABILITIES.md`), a full table of the own 3-D tracer against
   Bellhop3D.
6. After the merges: `sonar-0aby` (embed three.js, redraw every scene page), examples with every option on, a
   fresh whole-project audit.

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
