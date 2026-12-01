# How the benchmark and evaluation files were made

The tables and their reading are in [`docs/RESULTS.md`](../RESULTS.md) (starting with the *Executive benchmark summary* at the top of `Performance`); this page lists every benchmark and timing script in `tools/`, the GPU job modes of `tools/gpu_job.sh` (`docs/HANDOFF.md` section 4), and the exact commands that reproduce each committed file or table row.

**Caveats before rerunning:**
- Rerunning any script on a newer commit times current code rather than regenerating a historical snapshot ("Tool as of" below names the commit or decision that wrote each file).
- None of the committed files has run on a Jetson, a DGX Spark, a dedicated Linux host with Sensor Bridge's `31 MB` socket buffers (`rmem_max`), or a ConnectX RoCE NIC ([`docs/FUTURE_WORK.md`](../FUTURE_WORK.md) section 5).
- Always set `PYTHONPATH=python` (and `OMP_NUM_THREADS=1` or `4` as noted); on rented GPU containers use `tools/gpu_job.sh` (`bash tools/gpu_job.sh --help` is the authority on job variables).

---

## 1. Kernel backprojection, sessions & conditioning: `bench_*`, `session_*`, `conditioning_*` (`tools/benchmark.py`)

Run on rented GPU machines through `tools/gpu_job.sh` with `GPUSONAR_JOB=benchmark`, which invokes `tools/benchmark.py --backend cuda` with `--scale` (`GPUSONAR_SCALE`, default `2`), `--pixel` (`GPUSONAR_PIXEL`, default `0.05` m), and `--modes` (`GPUSONAR_MODES`, default `sas,fls,flank`). Protocol (ASASIN Sec. III-C): each fixed simulated dataset is processed three times in a row and the third run is reported (`BENCHMARK_JSON {...}` on stdout, or `--out FILE.json`). `sync` is not part of these runs.

```bash
# Reproduce locally on a CUDA machine (or via GPUSONAR_JOB=benchmark on HF Jobs)
PYTHONPATH=python python3 tools/benchmark.py --backend cuda --scale 2 --out bench_l4.json
PYTHONPATH=python python3 tools/benchmark.py --backend cuda --scale 2 --pixel 0.02 --modes sas --out session_l4_2cm.json
PYTHONPATH=python python3 tools/benchmark.py --backend cuda --scale 2 --modes conditioning --out conditioning_a10g.json
```

| Files in `docs/benchmarks/` | Command (inside the job) | Tool as of | What changed between rounds |
| --- | --- | --- | --- |
| `before_pretest/bench_{t4,l4,a10g,a100}.json` | `tools/benchmark.py --backend cuda --scale 2` (modes `sas,fls,flank`, 5 cm pixels) | `b9d613f` (2026-11-16), moved here in `2dfd853` | the backprojection kernel before the float32 beam pre-test |
| `bench_{t4,l4,a10g,a100,a10gx2}.json` | the same | `2dfd853` (2026-11-16, `D-35`) | after the float32 pre-test; `a10gx2` adds `multi_gpu_*` on two A10Gs |
| `session_{t4,l4,a100,a10gx2}.json` | the same | `c9d4067` (T4, 2x A10G) and `33171a0` (L4, A100), 2026-11-16 (`D-40`) | also times `BackprojectSession` (`session_*` entries with samples resident on the device) |
| `session_{t4,l4,a100,a10gx2}_2cm.json` | `tools/benchmark.py --backend cuda --scale 2 --pixel 0.02 --modes sas` (`GPUSONAR_PIXEL=0.02 GPUSONAR_MODES=sas`) | `c9d4067` (2x A10G), `33171a0` (others) (`D-40`) | compute-bound SAS image at 2 cm (`6400 x 3000` pixels) |
| `conditioning_{t4,a10g}.json` | `tools/benchmark.py --backend cuda --scale 2 --modes conditioning` (`GPUSONAR_MODES=conditioning`) | `001de53` (2026-11-16, `D-42`) | baseband conversion + pulse compression (`cuFFT` vs 4-vCPU host) |

---

## 2. All CUDA stages host-vs-device table: `gpu_benchmark_all_l4*.{json,md}` (`tools/gpu_benchmark_all.py`)

Times every stage with a CUDA implementation (`synthesis`, `reverb`, `scenarios`, `imaging`, `conditioning`, `detect`, `live`, `hostonly`) on both `host` and `cuda` backends (1 warm-up + best of `N` runs) and checks relative RMS numerical agreement between host and device. Pings use ideal clocks (`sync` omitted); `minefield_sas` in the committed files predates `D-171`'s wider seabed (`sonar-egj`).

```bash
# GPU job mode: GPUSONAR_JOB=benchall GPUSONAR_ORACLES=1 GPUSONAR_CERES=1
PYTHONPATH=python python3 tools/gpu_benchmark_all.py --json docs/benchmarks/gpu_benchmark_all_l4.json --out docs/benchmarks/gpu_benchmark_all_l4.md
PYTHONPATH=python python3 tools/gpu_benchmark_all.py --only live,detect --backend host   # quick subset on CPU
```

| Files in `docs/benchmarks/` | Decision / commit | Notes |
| --- | --- | --- |
| `gpu_benchmark_all_l4_15f1121.{json,md}` | `15f1121` (2026-11-18) | initial L4 sweep across all groups (`live` 1 row with `cell_statistic: mean`: `9.5 ms`) |
| `gpu_benchmark_all_l4_d9cb5b7.{json,md}`, `gpu_benchmark_all_l4_batched.{json,md}` | `d9cb5b7` (2026-11-18) | 93 cases including batched reverberation kernels |
| `gpu_benchmark_all_l4.{json,md}` | `e8d30de` (2026-11-19) | read by `tools/design_report.py` and checked by `tests/python/test_architecture.py` (`1 / 2 / 3` rows `0.015 / 0.028 / 0.040 s` before `D-150` moved multiscale statistic to CUDA) |

---

## 3. Live-chain stage ablation (ideal clocks): `live_chain_ablation_l4_*.json` (`tools/live_chain_ablation.py`)

Measures per-ping `processing_seconds` (median after ping 0 across `--repeats` interleaved passes) on `1`, `2`, and `3` stacked rows (`popoto_vehicle.yaml` / `popoto_vehicle_elevation.yaml` without `sync`), toggling deployment stages (`multiscale` vs `mean`, `coverage`, `elevation`, gradient terms) one at a time.

```bash
# GPU job mode: GPUSONAR_JOB=liveablate
PYTHONPATH=python python3 tools/live_chain_ablation.py --backend cuda --json live_chain_ablation_l4.json
```

- Committed files: `live_chain_ablation_l4_{e8d30de,1368f3d,b54b4d1,3d666df,b2a918e}.json`. The authoritative deployed figure (`12.73 / 25.92 / 37.52 ms/ping` for `1 / 2 / 3` rows on L4 with `--fmad=false`) is `live_chain_ablation_l4_b2a918e.json` (`D-150`, job `6b0119eeefaf5e14f4b457ca`).
- Full-rate `102.4 kHz` (`0.5–13 km`) vs decimate-first GPU timing (`0.48 / 1.03 / 1.49 s` for `1 / 2 / 3` rows) is written to `docs/design/popoto_stage2.json` by `tools/popoto_elevation_bench.py --full-rate --backend cuda` (`GPUSONAR_JOB=elevbench`, `D-136`).

---

## 4. Live-chain timing with board `sync` & GPU Doppler `sweep_bank` (`tools/live_chain_timing.py`)

Measures real deployment chain latency including multi-board clock synchronisation (`sync_s` / `stage_s` + `chain_s`) on `102.4 kHz` Popoto trial streams (`D-191..D-195`), and measures the GPU Doppler `sweep_bank` (`off -> max -> cfar`) and `doppler.tone` paths (`D-241`, `D-242`, `D-287`).

```bash
# 1, 2 and 3 rows with multi-board clock sync (4 OpenMP threads, C++ & Python engines; D-192, D-195)
OMP_NUM_THREADS=4 PYTHONPATH=python python3 tools/live_chain_timing.py --omp-threads 4 --repeats 5

# GPU Doppler sweep_bank timing on scenes and stacked-row trials (D-241, D-242, D-287 job 6b0e96446c5d61fff192f809)
OMP_NUM_THREADS=4 PYTHONPATH=python python3 tools/live_chain_timing.py \
  --scene flank_patrol --scene-pings 3 --doppler --doppler-combine off max cfar --sim-backend cuda --backend cuda --json timing_flank.json
OMP_NUM_THREADS=4 PYTHONPATH=python python3 tools/live_chain_timing.py \
  --rows 2 --engine cpp --doppler --doppler-combine off max cfar --backend cuda --json timing_2row.json
# Or via the doppler GPU job mode:
# GPUSONAR_JOB=doppler GPUSONAR_ORACLES=1 GPUSONAR_DOPPLER_RUNS=timing bash tools/gpu_job.sh
```

---

## 5. Holoscan Sensor Bridge frame-path & loopback timing (`tools/hsb_frame_timing.py`, `tests/python/test_hsb.py`)

Profiles `FrameReceiver.take` and `HsbLiveApp`'s single-thread greedy schedule at Popoto `102.4 kHz` rates (`32 / 64 / 96` channels whole-array, or `--per-board` for `4 / 8 / 12` independent 8-channel board streams) without needing physical NIC hardware (`D-186..D-190`, `D-285`), and runs live UDP-patched Sensor Bridge loopback studies when `GPUSONAR_HSB=1` is built.

```bash
# Pure-host frame-path & serial-schedule backlog timing (no Holoscan/GPU required)
PYTHONPATH=python python3 tools/hsb_frame_timing.py --rows 3 --schedule serial --engine cpp
PYTHONPATH=python python3 tools/hsb_frame_timing.py --rows 3 --per-board --schedule serial --engine cpp

# Real-time Sensor Bridge loopback timing & start-up loss studies on an L4 GPU job (GPUSONAR_HSB=1; D-186..D-190, D-285)
GPUSONAR_HSB_TIMING=1 PYTHONPATH=python python3 -m pytest tests/python/test_hsb.py -k timing -s -q
GPUSONAR_HSB_STUDY=1  PYTHONPATH=python python3 -m pytest tests/python/test_hsb.py -k study  -s -q
# Host sysctl / socket-buffer readiness check before bare-metal NIC/RoCE runs (D-189):
python3 tools/hsb_host_check.py --build popoto_face_3x32
```

---

## 6. 12 km Deep-Site Sea-State & Sparse-Hull Evaluations (`tools/deep12_eval.py`, `tools/doppler_bank_eval.py`)

Evaluates the `3 x 32` Popoto face at `12 km` across Sea States 3, 4, and 5 (`popoto_12km_deep` and `popoto_12km_deep_sea_state_5`, `apl_1994` bubble loss) against `tools/popoto_trade_study.py`'s analytical point-target predictions (`docs/tasks/doppler_deep12_eval.json`, `D-260`, `D-262`, `D-275`), and evaluates opt-in `cfar.hull_span_m: 100.0` (`D-288`, job `6b0ea55a6c5d61fff19305f5`).

```bash
# Analytical point-target prediction only (instant on CPU):
PYTHONPATH=python python3 tools/deep12_eval.py --predict ss3_baseline

# Full 6-ping Bellhop + CUDA simulation & both-engine chain evaluation:
# GPUSONAR_JOB=doppler GPUSONAR_ORACLES=1 GPUSONAR_DOPPLER_RUNS=deep12 GPUSONAR_DOPPLER_DEEP12_CASES="ss3_baseline" bash tools/gpu_job.sh
PYTHONPATH=python python3 tools/deep12_eval.py /work/doppler --json docs/tasks/doppler_deep12_eval.json

# Compare default detector vs opt-in sparse multi-highlight hull detector (D-288):
PYTHONPATH=python python3 tools/doppler_bank_eval.py popoto_12km_deep --off-only --background 4 --sim-backend cuda --backend cuda \
  --chain-set cfar.hull_span_m=100.0 --truth-at reflection --gate-range-m 100 --json hull_deep12.json
```

---

## 7. 90-Case Depth-vs-Range Honesty Sweep (`tools/depth_range_sweep.py`)

Evaluates stacked-row `elevation` depth and opt-in `multipath_depth` surface-echo timing across `1.7–12 km` and target depths `4–300 m` on both C++ and Python engines (`docs/tasks/depth_range_sweep.json`, `D-266`, `D-268`, `D-273`, `D-280` job `6b0d455854072e8b717244ad`).

```bash
# Closed-form aperture, surface-delay, and gradient-prior sigma tables (seconds on CPU):
PYTHONPATH=python python3 tools/depth_range_sweep.py --physics

# Full 90-case 2 s HFM GPU sweep (deep own=225 m, deep own=30 m, 100 m sand own=30 m; ~25 min on L4):
# GPUSONAR_JOB=depthrange bash tools/gpu_job.sh
PYTHONPATH=python python3 tools/depth_range_sweep.py --backend cuda --multipath --out /tmp/depth_sweep.json
```

---

## 8. Multi-Seed Classifier Evaluations: `classify_rules_eval_*.json` (`tools/classify_rules_eval.py`)

Runs the 12 moving-target gallery scenes across 10 random seeds (`GPUSONAR_JOB=clseval` with `GPUSONAR_ORACLES=1` and `GPUSONAR_CLSEVAL_ARGS="--seeds 10 --commit <hash>"`) and saves per-ping track captures so candidate classifier rules can be re-scored offline (`classify_rules_eval_{089c619,190f8ce,a479519,afe0806,c148f56,e0d9665}.json`, `D-152..D-170`).
