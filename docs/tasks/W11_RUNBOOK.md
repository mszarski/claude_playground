# Wave 11 runbook for the next session (written 2026-12-10 21:10 for a cheaper-model orchestrator)

State: `origin/claude/gpu-sonar-suite-u289p5` at `b56f9e36` (D-417, D-418, D-421 merged; full 6-shard GPU suite
6,616 passed, 0 failed on `2b9751e5`). Open packages below, each on its own branch and worktree under
`.claude/worktrees/`. Every prompt is self-contained: hand it to one subagent as written. Run at most two at once
(the VM has 2 cores). Order: D-416, then D-420a..d one after another; D-419 last.

## STATUS 2026-12-10 23:55 (everything paused; no subagents, jobs or processes running)

Pushed or merged locally: D-422 (docs only, merged locally as `b10f1a49`, not yet pushed). Done earlier: D-417, D-418, D-421.

| Package | State | Next action |
|---|---|---|
| **D-416** `pkg/w11-decide` @ `92458b1e` (pushed) | Two parts. **A** SAS `static_scatterers: convolution` default (`fast_seabed.static_default`): GPU job `6b1b86041d2c2e31c0b4c1de` passed everything it covers (test_fls_receiver_noise, test_static_scatterers_conv, test_scene_objects, test_fls_deploy, test_surface_frame reframe, sas_multipath, sas, sas_scene_realism); speed up to 2x, record error vs points -67 to -105 dB (7 of 15 SAS scenes measured; worst `sas_uhf_mesh_shipwreck` 860 -> 436 s, -66.9 dB). **B** `fls_170k_traffic` mesh hulls + self-noise: FAILS 4 tests in test_realistic_scenes.py (closing boat lost from seed 63; same on the pre-merge commit; before: 4 of 5 held with Lambert hulls and no self-noise). | **Owner decision pending: ship A only** (recommended): back out B (traffic yaml, `NO_SELF_NOISE` set, the xfail removal; keep the `static_default` change and its test), measure the 8 SAS scenes not yet measured, write D-416 worse-first, merge. B waits for a closing-boat diagnosis (likely the margin problem of D-422: a mesh hull is dimmer than the Lambert hull; candidate fixes: hull reflection/sagitta, or the detector opt-in below). |
| **D-420** `pkg/w11-liverange` @ `82358dee` (pushed) | About 35-40% done. Done: design (`docs/tasks/LIVE_RANGE_DEPENDENT.md`), schema 1.2.0, simulator emission, 2-D ray tracer C++ + Python, the WIP builds (all 43 targets; one 46-line stale body deleted), ctest 274/274, test_live_cpp.py 197 passed, test_live_range_dependent.py 4 passed (section tracer C++ == Python to 1e-11, RangeMapper per sector, depth sigma, coverage), ~150 ray/refraction/elevation/coverage tests pass. Not verified: test_range_map.py and test_record.py (timeout), two flank_face_2row elevation tests (too slow on this VM; run them on an L4 or the base branch). Not started: no-range-data invariant test, ladder-refresh and guard parity tests through LiveChain, imaging with the bearing axis, CUDA/Metal. Unknown: whether the `chain.environment.*` config path (mode switch, file input, guard) is wired in chain.cpp / live.py; D-420a's first job must check. | D-420a remainder (about 1.5-2 h: run the unverified files on an L4, steps 3 and 4 of its prompt), then b (2-3 h), c (3-4 h, highest risk; use the strongest model), d (3-4 h, mostly GPU jobs and the full suite). Total about 10-13 h wall clock. |
| **D-422** `pkg/w11-anchor` @ `718f97b5` (merged locally) | Done, docs only. Diagnosis: physical margin loss, not a mistuned chain. In `fls_170k_transit` the anchored boat's echo is ~8 dB over the new 36 dB floor; the shipped CFAR (pfa 1e-7, guard 12, train 62, min_snr_db 13) needs ~12.6 dB, so the detector drops it before the tracker (flagged cells near it 15-28 per ping -> 0-3; six of ten pings without a hit). Single realisation, local CPU, no job id. No fix made. | Optional, owner's call: opt-in per-sonar pfa 1e-6 / `min_snr_db` 12 in both engines, then the before/after table on 7 self-noise FLS scenes (fls_170k_transit, fls_120k_transit, fls_330k_transit, fls_120k_cluttered_seabed, fls_120k_rough_surface, seafloor_objects_fls, harbour_fls_750k) before any default moves. It would also help the D-416 B closing boat. |
| **D-419** `pkg/w11-wreck` @ `deb38633` (pushed) | Paused. See `docs/tasks/HANDOFF_sonar-yyr9.md`. The mesh diffuse layer makes the navigation image sharper than the true-motion image (69 vs 59) and fails two tests. | After D-416 and D-420. Diffuse-only diagnostic first; the owner decides if `wreck_sas` loses its diffuse layer. |

Other open items: `sonar-549q` (`fls_400k` confirmed tracks rise under hull fouling, D-417); owner decisions listed at the end
of this file; Bellhop gaps and `sonar-0aby` (three.js and page redraw) from `WAVE10_CONTINUE.md` are not started.

Merge discipline: one batch, one 6-shard suite on the merged head, one push. D-422 is docs only and can ride with the next batch.


## Common rules for every subagent (prepend to each prompt)

```
Repo /home/antigravity/mszarski/claude_playground. Read AGENTS.md (binding). Be brief.
- Work only in your worktree. Do NOT run `bd`. Do NOT merge into claude/gpu-sonar-suite-u289p5. Push your branch, report.
- Python: /home/antigravity/venv/bin/python, PYTHONPATH=<worktree>/python, OMP_NUM_THREADS=1, one pytest at a time.
  Copy python/gpusonar/_gpusonar*.so from the main checkout into the worktree when there is no C++ change; never commit it.
- C++ build (only if C++ changed), outside the worktree, -j1:
  cmake -S <wt> -B /home/antigravity/build-<name> -G Ninja -DCMAKE_BUILD_TYPE=Release -DSONAR_BUILD_TESTS=ON
  -DSONAR_BUILD_PYTHON=ON -DSONAR_ENABLE_CUDA=OFF -DSONAR_BUILD_HOLOSCAN=OFF -DSONAR_CERES_DIR=/opt/ceres-nosuitesparse
  -DSONAR_ALLOW_SUITESPARSE=OFF -DSONAR_BUILD_BELLHOP=OFF -DPython3_EXECUTABLE=/home/antigravity/venv/bin/python
  then cmake --build /home/antigravity/build-<name> -j1. test_live_cpp.py program tests need a temporary <wt>/build symlink.
- GPU tests on Hugging Face (L4). Commit first, then:
  H=$(git rev-parse --short HEAD); git archive --format=tar.gz HEAD > /tmp/<name>-$H.tar.gz
  /home/antigravity/venv/bin/hf upload mszarski/gpusonar-ci /tmp/<name>-$H.tar.gz <name>-$H.tar.gz --repo-type dataset
  /home/antigravity/venv/bin/hf jobs run --detach --flavor l4x1 --timeout 3h -s HF_TOKEN nvidia/cuda:12.6.3-devel-ubuntu24.04 bash -c "apt-get update -qq && apt-get install -y -qq python3-venv python3-pip > /dev/null && python3 -m venv /opt/b && /opt/b/bin/pip install -q huggingface_hub && export PATH=/opt/b/bin:\$PATH && hf download mszarski/gpusonar-ci <name>-$H.tar.gz --repo-type dataset --local-dir /w > /dev/null && mkdir -p /w/s && tar -xzf /w/<name>-$H.tar.gz -C /w/s && cd /w/s && GPUSONAR_ONLY='<space-separated test files>' bash tools/gpu_job.sh && echo JOB_EXIT 0"
  Full suite instead of GPUSONAR_ONLY: six jobs with GPUSONAR_ORACLES=1 GPUSONAR_SHARD=1/6 .. 6/6.
  Wait with a shell loop: `while hf jobs ps -a | grep -q <id-prefix>.*RUNNING; do sleep 300; done` (hf jobs wait can drop).
  Read: hf jobs logs <id> | grep -E "[0-9]+ (passed|failed)|^FAILED|JOB_EXIT". Delete the tarball afterwards.
- Docs: one `### D-NNN` entry appended to docs/DECISIONS.md, leading with what got worse, every number with its job id;
  set the line `- **Since 2026-12-04 (D-323 to D-NNN)...` in README.md, docs/ARCHITECTURE.md, docs/FUTURE_WORK.md,
  docs/HANDOFF.md, docs/handoff/README.md; run tests/python/test_overview_docs.py. If a test asks, regenerate
  docs/SYSTEM_SUMMARY.md + json with `python tools/system_summary.py` (no flags). YAML numbers as 38.0e+3.
- Commit: git -c core.hooksPath=/dev/null commit, explicit paths, never .beads/, *.so, _bin/*; no model names.
- Never change a shipped default or weaken a test without the owner; if needed, stop and report numbers.
```

## Orchestrator merge recipe (after a package reports)

```
git fetch -q origin pkg/<branch> && git merge --no-ff -m "Merge pkg/<branch>: <summary> (D-NNN)" origin/pkg/<branch>
# doc conflicts (Since lines, DECISIONS order): python3 tools/resolve_doc_conflicts.py <conflicted files>
#   Since lines -> keep the highest D number; DECISIONS -> keep both entries in D order.
#   (tools/resolve_doc_conflicts.py)
PYTHONPATH=python OMP_NUM_THREADS=1 /home/antigravity/venv/bin/python -m pytest tests/python/test_overview_docs.py -q -p no:cacheprovider
git -c core.hooksPath=/dev/null commit --no-edit; git worktree remove --force .claude/worktrees/<name>
```
Push only after a 6-shard GPU suite on the merged head passes (zero failures). Batch merges, one suite, one push.

## D-416 owner decisions (small; branch pkg/w11-decide, worktree .claude/worktrees/w11-decide)

```
Commit 0899533f exists: fls_170k_traffic gets hull_mesh + receiver.self_noise (traffic_scene.diff applied, deleted),
the xfail on test_fls_170k_closing_boat_is_held_on_five_seeds_with_receiver_self_noise removed, SAS static scatterers
convolution made the default (python/gpusonar/sim/fast_seabed.py, tests/python/test_static_scatterers_conv.py).
Owner approved both default moves 2026-12-10. Do:
1. Check fls_170k_traffic_realenv also gets receiver.self_noise: true (and the mesh hulls if it has the same boats).
2. Check whether the C++ simulator engine has its own static-scatterer path that needs the same default; keep engines equal.
3. GPU job, GPUSONAR_ONLY: tests/python/test_realistic_scenes.py tests/python/test_fls_receiver_noise.py
   tests/python/test_static_scatterers_conv.py tests/python/test_scene_objects.py tests/python/test_fls_deploy.py plus the
   reframe test (grep -rln reframe tests/python) and any test_sas*.py that references static_scatterers or seafloor synthesis.
   Zero failures. Fix real failures; if a bound would have to move, stop and report numbers.
4. Before->after numbers: closing boat on 5 seeds (held count); SAS scenes changed by the default (simulation time and
   peak/sharpness), worst first.
5. D-416 entry; update docs/tasks/WAVE10_CONTINUE.md "Waiting on the owner" (traffic and fast scatterers decided,
   sonar-emsw closed as no effect, hull condition stays none) and docs/STATUS.md. Push pkg/w11-decide.
```

## D-420 live chain range-dependent environment (top priority; split in four, run in order)

Design (owner-approved, read first): `docs/tasks/LIVE_RANGE_DEPENDENT.md` on branch `pkg/w11-liverange`.
Done: schema 1.2.0 `environment/section` (`c40b1845`), simulator opt-in `record.environment_section` (`7266019e`),
2-D range-dependent ray tracer C++ + Python (`9d298d1b`), and WIP `b6e590b4` (never built or tested): new
`libs/live/{include/sonar/live,src}/environment_section.*`, edits to range_map, coverage, environment, chain, options,
backproject.hpp / backproject_kernel.hpp, bind_live.cpp, bind_refraction.cpp, elevation.py, live.py, and
`tests/python/test_live_range_dependent.py`. Worktree `.claude/worktrees/w11-liverange`.

### D-420a: make the WIP build and pass (C++ and Python equal)

```
In .claude/worktrees/w11-liverange (branch pkg/w11-liverange, head b6e590b4 = WIP). Read docs/tasks/LIVE_RANGE_DEPENDENT.md.
1. Build (C++ recipe, name liverange). Fix compile errors in the WIP; keep the design.
2. Make these pass, Python == C++ to ~1e-9: tests/python/test_live_range_dependent.py, tests/python/test_live_cpp.py,
   tests/python/test_range_map.py, tests/python/test_record.py, the raytrace/refraction tests touched by 9d298d1b, and the
   C++ suites (ctest --test-dir /home/antigravity/build-liverange -E pytest --output-on-failure).
3. Add the no-range-data invariant test (design 6.2): shipped deploy configs flank_vehicle.yaml, fls_120k.yaml,
   fls_330k_3d.yaml give results identical (or within 1e-12) to the base branch when no section is present.
4. Cover RangeMapper per-sector tables, SoundSpeedLadder per-ping refresh, Coverage range-dependent bottom, and the
   consistency guard (over 3 sigma widen, over 6 sigma fall back to 1-D) with parity tests in both engines.
Commit in small steps, push after each green step. Report what passes and what is left for imaging.
```

### D-420b: ImagingProfile on the host with a bearing axis

```
After D-420a. Extend ImagingProfile and recon::BpProfileTable / DsProfileHeader with an n_az (bearing sector) axis per
design 5.2 item 2; layout must be unchanged when n_az == 1 (existing tests prove it). Host path only in this step.
Tests: Python == C++ imaging delays through a range-dependent section; n_az == 1 bit-identical to before; flank front case
and FLS sloping-bed case. Push.
```

### D-420c: CUDA and Metal

```
After D-420b. Make libs/recon/src/backproject_cuda.cu, libs/live/src/beamform_cuda.cu (bp_profile_key, resolve_profile
cache key must include the bearing axis), libs/recon/src/backproject_metal.mm and libs/live/src/live_metal.{mm,metal}
read the n_az table. Host == CUDA parity test (run on the GPU job; local build has CUDA off). Metal: mirror CUDA; it is
compile-checked only where the repo already checks Metal; native runs stay 'unconfirmed'. Push.
```

### D-420d: proof, numbers, suite, docs

```
After D-420c.
1. Scenario test: an ocean front between vehicle and target (use ssp_front_* or flank_12km_ocean_front with
   record.environment_section: true): the 1-D chain misplaces range/depth, the range-dependent chain fixes it; report
   before -> after. Same for an FLS sloping-bed scene.
2. Table, worst first, for every shipped scene whose records would carry a section with environment_section on
   (flank and FLS): position/depth error and detections with chain.environment.mode off vs auto. Do NOT flip the default;
   the owner decides from this table (he wants it on when data is present, with the guard).
3. Full 6-shard GPU suite, zero failures.
4. Docs: D-420 entry (schema 1.1.0 -> 1.2.0, worse first), docs/RECORD_FORMAT.md 1.2.0, docs/CONFIGURATION.md
   (chain.environment.*, record.environment_section), docs/STATUS.md, the Since lines, tools/system_summary.py. Push.
```

## D-422 anchored boat drops out of fls_170k_transit (small; branch pkg/w11-anchor, worktree exists, nothing done)

```
In .claude/worktrees/w11-anchor (branch pkg/w11-anchor). D-418 (gallery job 6b1b3bf11d2c2e31c0b34f1e): with the D-412
36 dB receiver self-noise, boat_at_anchor in fls_170k_transit stops being tracked (confirmed tracks 4 -> 2, detections a
ping [4..6] -> [2..4]); boat_under_way and mooring_buoy still hold.
Diagnose with a few pings on CPU (GPUSONAR_SIM_ENGINE=cpp), same seeds, receiver.self_noise false vs true: the anchored
boat's SNR per ping, the CFAR threshold and min_snr_db, the cell statistic, the tracker M-of-N (configs/deploy/fls_170k.yaml
and the scenario). Answer: real physical loss (echo near the new floor; document it) or a chain setting not tuned for
the new floor? If a fix is justified, make it opt-in in both engines (python/gpusonar/{live,detect,classify}.py and
libs/live, parity in tests/python/test_live_cpp.py) and measure before -> after on fls_170k_transit, fls_120k_transit,
fls_330k_transit, fls_120k_cluttered_seabed, fls_120k_rough_surface, seafloor_objects_fls, harbour_fls_750k, worst first.
No default change. D-422 entry. Push.
```

## D-419 broken steel wreck (paused; see docs/tasks/HANDOFF_sonar-yyr9.md, branch pkg/w11-wreck at deb38633)

```
Follow docs/tasks/HANDOFF_sonar-yyr9.md "Left to do". Step 1 first: a diffuse-only run (mesh reflection 0, diffuse on)
with images and sharpness for nav / estimated / true motion, to tell a motion bug in the mesh diffuse layer
(python/gpusonar/sim/scene.py _add_mesh, add_surface with normals) from a sharpness-metric failure. Report before fixing
if a test bound or the wreck_sas diffuse setting would change (owner decides).
```

## Owner decisions still waiting

- D-420 default: on when range data is present (owner inclined yes) after the D-420d table.
- D-419: diffuse layer off in `wreck_sas` as a fallback, if the focus fault is not fixed.
- Default hull condition: none until a measured diffuse strength is found (owner is looking).
- Follow-up `sonar-549q`: why fls_400k confirmed tracks rise under hull fouling (D-417).
