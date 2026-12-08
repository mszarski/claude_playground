# AGENTS.md

This file is the guidance for coding agents working in this repository.

## What this repository is

**The GPU sonar suite is the main work here.** One GPU software suite for a forward-looking sonar (FLS), a
synthetic aperture sonar (SAS) and a long-range flank array: a C++20/CUDA/Metal core (`libs/`), the
Python package `gpusonar` (`python/gpusonar/`), applications (`apps/`), tools (`tools/`), YAML configuration
(`configs/`), tests (`tests/cpp` GoogleTest, `tests/python` pytest) and documents (`docs/`). One record
format, one backprojection kernel, one simulator for all modes, across OpenMP host, NVIDIA CUDA, and Apple
Silicon Metal 3 (`docs/METAL.md`) backends. The long-range live chain exists in two engines, Python
(`python/gpusonar/live.py`) and C++ (`libs/live`), held equal by tests. It is simulation and analysis, and calibration against public open data sets
(D-313, `docs/calibration/*.json`): nothing has run on a vehicle, the boards, the owner's own data, or native macOS hardware yet.

## Read first

1. `docs/handoff/README.md`: reading orders, current state, risks, what waits on the owner.
   `docs/FUTURE_WORK.md`: complete takeover roadmap — applied owner recommendations (`D-291`–`D-303`), completed
   software & physics packages, all 21 remaining non-wet-end open packages (`10` of `13` Bucket 3 acoustic/3-D items code-complete through `D-376`), and hardware/Metal/real-data bring-up.
2. `docs/HANDOFF.md`, all of it. Sections 2 (rules), 3 (build and test on this machine) and 11 (how to
   work here) are binding. Then `docs/handoff/SOFTWARE.md` (and `docs/METAL.md`), `TESTS.md`, `SIMULATION.md`,
   `HARDWARE.md`, `EXAMPLES.md`, `OUTPUTS.md` as the task needs.
3. Visual & system overviews: `docs/ARCHITECTURE.md` (how simulation and real chains work end to end),
   `docs/FLANK_PHYSICS_PRIMER.md` (wave-to-beam Flank physics primer),
   `docs/HYDROPHONE_LAYOUTS.md` (all 39 base sonars, flank builds, formed sector banks, and 3-D beam patterns), and
   `docs/SCENARIO_ATLAS.md` (all 132 scenarios with geometry diagrams, 2-D ray views, and 3-D formed-beam views).
   `docs/SYSTEM_SUMMARY.md` (the whole system on one page, generated from the tree by `tools/system_summary.py`:
   every scenario, the capability matrix with what is NOT equivalent between tiers, families, engines and backends,
   worst first, and what validates what) and `docs/SIMULATION_SETUP.md` (how a ping is set up: frames, lever arms,
   where rays start and end per tier, how echoes are formed; figures by `tools/simulation_setup_diagrams.py`).
4. `docs/STATUS.md`: what works, what is wrong, and "Open questions for the project owner".
   `docs/DECISIONS.md`: why. It is append-only: later entries amend earlier ones; add a new entry or a
   pointer, never rewrite an old one. Before changing a file, `grep -n "<file or key>" docs/DECISIONS.md`.
5. The task documents: `docs/tasks/AGENT_EXECUTION_PLAYBOOK.md` (master 25-package agent manual, conflict-free
   parallel worktree waves, and verification gates), `docs/tasks/REALTIME_TICK_SIMULATION_HOST.md` (real-time
   tick-driven external simulation host & non-stop-and-hop maneuvering ownship/reflector kinematics), and
   `docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md` (turnkey remote-box real-data calibration tooling & runbook), plus
   work that waits on the owner or open acoustic/3-D extensions: `docs/tasks/VEHICLE_ADAPTERS.md`,
   `docs/tasks/REAL_DATA.md`, `docs/tasks/PROPAGATION_3D.md`, `docs/tasks/SST_GAPS_JACKSON.md` (with the reading notes
   in `docs/references/` and Section 7 of `docs/ASSUMPTIONS_AND_REFERENCES.md`).
6. Sources & assumptions: `docs/ASSUMPTIONS_AND_REFERENCES.md`, `docs/PHYSICS_NOTES.md` (Secs. 1–57), and `docs/REFERENCES.md`, with status words
   `confirmed` (read in the source), `via secondary`, `ours`, `unconfirmed`. Every change names its source
   in those words.

Where documents disagree, trust: code and configs, then `docs/DECISIONS.md`, `docs/STATUS.md`,
`docs/RESULTS.md`, the rest. Do not quote a number from memory: find it in `docs/RESULTS.md` or a JSON
under `docs/` and check the decision that last moved it. Current counts and timings live in
`docs/STATUS.md`, `docs/handoff/README.md` and `docs/handoff/TESTS.md`, not here.

## Rules that bind every change (the owner's)

- Tests before or alongside every change; a behaviour change has a test that fails before and passes
  after. Never call work done with a failing test. Never weaken a test without saying so plainly.
- The two live-chain engines stay equal: a behaviour change in `python/gpusonar/live.py`, `detect.py` or
  `classify.py` is made in `libs/live` in the same package, held by `tests/python/test_live_cpp.py`.
- Stop and ask the owner before: a default result moves (bring before -> after numbers on a
  representative case, worst first); changing the record schema (`docs/RECORD_FORMAT.md`, at 1.1.0 since
  D-283); changing any FPGA code; adding a large or copyleft dependency; acting when a paper and a
  cited reference disagree in a way that changes results. New behaviour is opt-in unless the owner says
  otherwise; the defaults the owner chose are listed in `docs/HANDOFF.md` section 2.
- GPL/LGPL code is used only as a separate test oracle or a separately run tool, never linked or copied
  into the core. As used now: our clean-room C++20/NumPy `own_rays` solver is the `eigenray` tier's default (`paths: own`, D-361, D-379), while Bellhop (GPL-3) is the opt-in `paths: bellhop` program and credibility oracle, and Bellhop3D (GPL-3) is the
  opt-in `eigenray3d` tier's program (approved by the owner 2026-11-26), both run as separate processes;
  KRAKEN, `bounce.exe`, `krakenc.exe` + `field.exe`, `scooter.exe`, `sparc.exe` (time-domain pulses; owner 2026-12-04), and optional `bellhopcxx` and `bellhopcuda` (its CUDA build; all GPL-3, opt-in programs of the tiers too, never the default) are test oracles run as separate processes; PyRAM (BSD-3) is a test oracle imported by
  `tests/python` only. Record every open-source decision in `docs/OPEN_SOURCE.md`.
- Unconfirmed hardware facts live in config, not code.
- Do not invent a number a paper reports.
- Licensed downloaded data sets are never committed or redistributed; only derived tables and figures.
- The distribution-limited report named in `docs/REFERENCES.md` is never fetched or read, from anywhere.
- Privacy: no personal details or project content to any outside service other than the GPU job service
  the owner approved (`docs/HANDOFF.md` sections 2 and 4); web searches use generic terms only; no
  accounts, forms or emails; paywalled or login-gated pages: move on. Never print or paste a token.
- Writing: plain statements; what failed or got worse first; every number names its source.

## Build and test (sonar suite)

The machine is small (4 cores, 15 GB, a few GB of disk, no GPU) and shared: build with `-j2` at most, `-j1`
when other builds run; run one pytest process at a time; never the whole suite at once for a quick check.

```bash
# CPU build in a worktree (options as in CMakeLists.txt); the Python module lands in <worktree>/python/gpusonar/
cmake -S <worktree> -B <build dir outside the worktree> -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON -DSONAR_ENABLE_CUDA=OFF -DSONAR_BUILD_HOLOSCAN=OFF \
  -DSONAR_CERES_DIR=/opt/ceres-nosuitesparse -DSONAR_ALLOW_SUITESPARSE=OFF
cmake --build <build dir> -j1
export PYTHONPATH=<worktree>/python OMP_NUM_THREADS=1

# One test file, some tests of a file, one test
python3 -m pytest tests/python/test_live_cpp.py -q -p no:cacheprovider
python3 -m pytest tests/python/test_detector.py -q -k range_estimate
python3 -m pytest "tests/python/<file>.py::<test name>" -q -p no:cacheprovider

# C++ tests
ctest --test-dir <build dir> -E pytest --output-on-failure        # all GoogleTest cases
ctest --test-dir <build dir> -R 'Tracker\.' --output-on-failure    # one GoogleTest suite
```

- `tools/test.sh [extra ctest args]` configures, builds and runs everything (GoogleTest, and pytest as the
  single ctest entry `pytest`); `SONAR_BUILD_DIR`, `CMAKE_BUILD_TYPE`, `SONAR_CMAKE_ARGS` override. It
  builds at full width, so on this machine use the steps above.
- The main checkout's built module can be older than the C++ sources: rebuild before trusting a failure.
- The program tests in `tests/python/test_live_cpp.py` need `<worktree>/build/bin/sonar_live`: make a
  temporary `build` symlink to the build directory and remove it afterwards. The false failures it causes
  (and the others known) are in `docs/handoff/TESTS.md` section 4.
- GPU: the full GPU suite runs through `tools/gpu_job.sh` in the GPU job (`docs/handoff/TESTS.md`; launch
  mechanics in `docs/HANDOFF.md` section 4) and is run before every merge. `bash tools/gpu_job.sh --help`
  lists its switches and job modes (`GPUSONAR_JOB=benchmark|gallery|elevbench|liveablate|benchall|clseval|falsealarm|doppler|depthrange|motion|tradestudy|bhprograms|simtiming|hfmreseed`).
- Bellhop is part of the build (sonar-vuey): all 35 2-D `eigenray` scenarios and `make_eigenray_provider` run our clean-room `own_rays` solver natively without `gfortran` or Bellhop (D-361, D-379). With `gfortran` and `make`, CMake option `SONAR_BUILD_BELLHOP` (default
  ON) fetches the Acoustics Toolbox (GPL-3) at the revision `tools/build_oracles.sh` pins and builds `bellhop.exe` and
  `bellhop3d.exe` as separate programs (never linked) into `<build>/bin` and `python/gpusonar/_bin` (git-ignored, never
  commit) for `eigenray3d` (Bellhop3D), `paths: bellhop` oracle tests, and stratified `depthplan.py`. The package finds them after the variables below and before PATH, so the Bellhop tests then run instead of
  skipping. Without `gfortran`, or offline, the build carries on with one loud warning
  (`-DSONAR_BELLHOP_SOURCE_DIR=<local checkout>` builds offline; `-DSONAR_BUILD_BELLHOP=OFF` switches it off).
  bellhopcxx / bellhopcuda are not built by default (`tools/build_oracles.sh --bhc`). `docs/OPEN_SOURCE.md` 3.18, 3.20.
- Oracles: `tools/build_oracles.sh <out-dir>` builds Bellhop, Bellhop3D, KRAKEN (`kraken.exe`, `krakenc.exe`, `bounce.exe`, `field.exe`), `Scooter/scooter.exe` and `Scooter/sparc.exe` (needs `gfortran`) and
  prints the `export` line as its last line.

| Variable | What it enables |
| --- | --- |
| `GPUSONAR_BELLHOP=<path>/bellhop.exe` | Fortran Bellhop for `paths: bellhop` oracle checks and stratified `depthplan.py` (2-D `eigenray` runs natively via `own_rays` without it); unset: the built-in `python/gpusonar/_bin/bellhop.exe` of the CMake build, else PATH (else Bellhop oracle tests skip) |
| `GPUSONAR_BELLHOP3D=<path>/bellhop3d.exe` | Bellhop3D: the `eigenray3d` tier and its tests (else `bellhop3d.exe` beside `GPUSONAR_BELLHOP`) |
| `GPUSONAR_BELLHOP_NO_FALLBACK=1` | refuse a substitute Bellhop program (including `bellhopcxx`, `bellhopcuda`; on PATH in that order, after Fortran); without it a fallback warns once and is recorded on the provider as `program` (from the oracle audit-fix package, 2026-12-03) |
| `GPUSONAR_BELLHOPCXX=<path>/bellhopcxx`, `GPUSONAR_BELLHOPCUDA=<path>/bellhopcuda` | the program comparison tests against Fortran (`test_bellhop_programs_equal.py`; `tools/build_oracles.sh --bhc` builds both, CUDA where a GPU is); not the simulator's program, which only `GPUSONAR_BELLHOP` / `GPUSONAR_BELLHOP3D` name. `GPUSONAR_REQUIRE_BHC=1` turns their skips into failures; `GPUSONAR_BHC_CORPUS=<dir>` the scene runs captured by `tools/bellhop_programs.py capture` (sonar-249n) |
| `GPUSONAR_BHC_ARGS="-mem=1GB"` | the arguments for `bellhopcxx` / `bellhopcuda` (never Fortran), before the dimension flag. Unset: `bellhopcxx` gets `-1 -mem=1GB` (one thread: merges pairs as Fortran does, repeatable; sonar-vuey) and `bellhopcuda` none. Set, even empty, it replaces that default (`GPUSONAR_BHC_ARGS=` runs bellhopcxx multi-threaded as before). `-1` is refused for `bellhopcuda` (`docs/tasks/BELLHOP_PROGRAMS.md`) |
| `GPUSONAR_BHC_ORACLES=1` (GPU job) | also build bellhopcxx and bellhopcuda (implies `GPUSONAR_ORACLES=1`, sets `GPUSONAR_REQUIRE_BHC=1`); `GPUSONAR_JOB=bhprograms` compares the programs on the shipped scenes |
| `GPUSONAR_KRAKEN_DIR=<dir>` | the KRAKEN normal-mode cross-checks, and `scooter.exe` / `sparc.exe` under its `Scooter/` |
| `GPUSONAR_REQUIRE_ORACLES=1` | an oracle test that would skip fails instead (`tests/python/oracle_gate.py`) |
| `GPUSONAR_SLOW_ORACLES=1` | the slow `eigenray3d` acceptance against Bellhop3D and the SPARC pulse comparisons (`test_sparc_oracle.py`; not part of the suite) |
| `GPUSONAR_DOPPLER_CHAIN=1` | the chain's acceptance on `flank_patrol_doppler_tone` in `test_doppler_scenes.py` (needs Bellhop; not part of the suite; the test itself never run: the scene's simulation did not finish in 4 h 40 min on a CPU, D-237; its tool ran end to end on an L4 in `GPUSONAR_JOB=doppler`, D-241) |
| `GPUSONAR_DOPPLER_JOB_QUICK=1` | `test_doppler_gpu_job.py`'s run of the `doppler` job mode in its quick host form (needs Bellhop; about ten minutes; not part of the suite; it measures nothing). The mode's own variables: `bash tools/doppler_gpu_runs.sh --help` |
| `GPUSONAR_HSB_STUDY=1`, `GPUSONAR_HSB_TIMING=1` | Sensor Bridge measurements in `test_hsb.py` (opt-in studies, not tests) |
| `GPUSONAR_DOPPLER_STUDY=1` | the five margin tests of `test_doppler_scenes.py` (minutes a scene on a CPU; not part of the suite, D-231) |
| `GPUSONAR_SIM_ENGINE=numpy` or `cpp` | which simulator engine the tests use (unset: C++ when built, else NumPy with one warning); `cpp` on a module without the C++ simulator raises `EngineUnavailable`, which the tests turn into a skip (`sim/engine.py`, `tests/python/conftest.py`) |
| `GPUSONAR_ORACLES=1` (GPU job) | build Bellhop, Bellhop3D, KRAKEN, install PyRAM 1.3.0, set `GPUSONAR_REQUIRE_ORACLES=1` |
| `GPUSONAR_CERES=1` (GPU job) | build Ceres without SuiteSparse, so motion estimation is built and tested |
| `GPUSONAR_HOLOSCAN_CPP=1` (GPU job) | install the Holoscan C++ package and build the C++ operators |
| `GPUSONAR_HSB=1` (GPU job) | build Holoscan Sensor Bridge (implies `GPUSONAR_HOLOSCAN_CPP=1`) for `test_hsb.py` |
| `GPUSONAR_SHARD=I/N` (GPU job) | run shard I of N of the test files only (`tools/test_shards.py`: every file in exactly one shard; C++ suites in shard 1), so the suite runs as N jobs at once |

The full table, including the data-set variables, is `docs/handoff/TESTS.md` section 1.

## How work is done here (`docs/HANDOFF.md` section 11)

1. One `bd` issue per package; only the orchestrating session runs `bd`. An agent in a worktree does not,
   and lists follow-ups in its report.
2. One git worktree per package under `.claude/worktrees/<name>`, on its own branch.
3. Tests first, in both engines.
4. Before a merge: re-read the diff, rerun the affected test files, run the full GPU suite.
5. Ask before a default moves; new behaviour is opt-in.
6. Write it down: one `docs/DECISIONS.md` entry per package, leading with what got worse; update the
   state lines in `docs/STATUS.md`; file follow-ups.
7. Commit (when asked) with `git -c core.hooksPath=/dev/null commit`, staging explicit paths, never
   `.beads/`. Remove worktrees, build directories, large outputs and tarballs after use: the disk is small.
8. YAML: write `38.0e+3`, not `38.0e3` (PyYAML reads the latter as a string; `tests/python/test_yaml_numbers.py`).

## Issue Tracking

Use the `bd` command for all issue tracking instead of markdown TODOs:

- Create issues: `bd create "Task description" -p 1 --json`
- Find work: `bd ready --json`
- Update status: `bd update <id> --status in_progress --json`
- View details: `bd show <id> --json`

Use `--json` flags for programmatic parsing.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:46cd31e7 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
