# Results

Measured by this repository's tests and tools. Accuracy numbers were produced on the
**CPU (host) backend**; the tests of the earlier sections also passed on the CUDA backend
(NVIDIA T4), and the sections from "Results since decision D-82" on say for each table
where it ran. Speed numbers
are in "Performance" and say which machine each came from; the command that wrote each file
in `docs/benchmarks/` is in `docs/benchmarks/README.md`.
Each row names what it is compared with. Where the brief asks for a comparison that
could not be made, that is stated.

## Performance

### Executive benchmark summary (through D-297; D-298 to D-313: section "Measured in D-298 to D-313")

**Caveats and unmeasured boundaries first:**
1. **Nothing here has run on a Jetson, a DGX Spark, a native Apple Silicon Mac (`Backend::Metal`), a ConnectX RoCE NIC, a Linux host with Sensor Bridge's own socket buffers (`rmem_max >= 31,326,208`), a physical Flank board, or real water** (`STATUS.md`, [`METAL.md`](METAL.md), [`FUTURE_WORK.md`](FUTURE_WORK.md) sections 5–6). All GPU timing figures come from x86_64 Hugging Face Jobs containers (`CUDA 12.6`, reference card NVIDIA L4 `l4x1`); hardware counters (`ncu`) are blocked there (`ERR_NVGPUCTRPERM`).
2. **Ideal-clock vs board-synchronised chain benchmarks:** `bench_*.json`, `gpu_benchmark_all_l4*.json`, and `live_chain_ablation_l4_*.json` measure pings with ideal clocks (`sync` omitted); end-to-end Flank trial timings with multi-board clock resampling (`sync`) are measured separately by `tools/live_chain_timing.py` (`D-192`, `D-195`).
3. **Per-board Sensor Bridge queue clamp (`D-285`, `D-291`):** Python `HsbLiveApp` (`python/gpusonar/sources/hsb.py`, `receiver_pages_for`, `HSB_MAX_PAGES = 4096`) clamps `LinuxReceiverOp(..., pages=min(self._queue, 4096))` (the only Sensor Bridge receiver in the tree: there is no C++ `HsbSourceOp`; `libs/holoscan_ops` holds `ReplaySourceOp`, `UdpSourceOp`, `RecordSinkOp`, `LiveChainOp`, `PassiveBearingsOp`, `ReportSinkOp`) (`sonar-sjvq` closed), keeping host holding capacity at `self._queue` (`1.33 s` NIC ring burst at `3072 frames/s` on 12 boards).
4. **12 km detection margins (`D-262`, `D-288`, `D-293`):** Sea State 3 (`6.9 m/s` wind) and Sea State 5 (`12.6 m/s` wind) figures are simulated over `1` seed (`6` pings) at an illustrative site with assumed class target strengths (`+25 dB` `large_submerged` / `ship`); `cfar.hull_span_m: 100.0` (`hull_highlights: 5`) is now default on long-range Flank builds (`D-293`, Q67: `+0.073..+0.082 dB` single-sample point threshold shift, `+2.1..+3.4 dB` on resolved 100 m hulls), and `flank_face_3x32_ss5` (`4 s` `203 dB` HFM, D-293, Q68) relies on an `unconfirmed` `2 x Massa TR-1075D` phased pair.

| Workload & configuration | Measured throughput / latency / margin | Hardware & backend | Tool, artifact & job / decision |
| --- | --- | --- | --- |
| **Backprojection — SAS `2560 x 1200` (`5 cm`, `400` pings, `80 s` collection, culled `b = 16`)** | One-shot: **`1.26 / 0.68 / 0.69 / 0.68 s`** (`64–118x` RT)<br/>Session (samples resident): **`0.80 / 0.36 / 0.33 / 0.19 s`** (`100–412x` RT; `2x A10G` **`0.19 s`**, `1.71x`) | T4 / L4 / A10G / A100 (`CUDA`) | `tools/benchmark.py --scale 2`; `docs/benchmarks/{bench,session}_*.json` (`D-35`, `D-40`) |
| **Backprojection — SAS `6400 x 3000` (`2 cm`, session, culled)** | **`4.61 / 2.18 / 1.99 / 1.19 s`** (`17–67x` RT; `2x A10G` **`1.15 s`**, `1.73x`, `4.5e10` pixel-records/s) | T4 / L4 / A10G / A100 (`CUDA`) | `tools/benchmark.py --pixel 0.02`; `session_*_2cm.json` (`D-40`) |
| **Backprojection — FLS fan (`6.4 Mpixel`) & Flank map (`7.7 Mpixel`, `14.3 s` cycle)** | FLS one-shot: **`0.20 / 0.09 / 0.10 / 0.13 s`** (A10G session `0.085 s`)<br/>Flank one-shot: **`0.27 / 0.16 / 0.17 / 0.15 s`** (`54–96x` RT; A10G session `0.073 s`, `197x` RT) | T4 / L4 / A10G / A100 (`CUDA`) | `tools/benchmark.py --scale 2`; `bench_*.json`, `session_*.json` (`D-35`, `D-40`) |
| **SAS conditioning (`16 ch x 95,334` passband samples @ `1 MHz` -> compressed IQ)** | **`6.2 ms/ping`** on T4 (`35x` over `217 ms` host, `32x` RT); **`3.4 ms/ping`** on A10G (`48x` over `165 ms` host, `58x` RT) | T4 / A10G (`cuFFT` vs 4-vCPU host) | `tools/benchmark.py --modes conditioning`; `conditioning_{t4,a10g}.json` (`D-42`) |
| **Live chain (`1 / 2 / 3` rows = `32 / 64 / 96` ch), ideal clocks (no board `sync`)** | Working rate: **`12.73 / 25.92 / 37.52 ms/ping`** (`mean` stat: `9.92 / 22.88 / 33.94 ms`; fine map kept device-resident since `D-292` `sonar-1m4`)<br/>Full `102.4 kHz` (`0.5–13 km`): **`0.48 / 1.03 / 1.49 s/ping`** (vs `18.93 s` 2 s HFM interval) | L4 (`C++ CUDA`) | `tools/live_chain_ablation.py` (`live_chain_ablation_l4_b2a918e.json`, job `6b0119eeefaf5e14f4b457ca`, `D-150`); `flank_stage2.json` (`D-136`) |
| **Live chain (`1 / 2 / 3` rows = `32 / 64 / 96` ch), with multi-board `sync` (`102.4 kHz`)** | **C++: `0.048 / 0.054 / 0.065 s/ping`** (down from `1.05–1.83 s` pre-`D-191`)<br/>**Python: `0.084 / 0.18 / 0.25 s/ping`** (1 row decimated first; 2 & 3 rows full rate) | L4 (`CUDA` + 4 OMP threads) | `tools/live_chain_timing.py`; jobs `6b076cffb6a90bbe997ea8e8` (`D-195`), `6b076087b6a90bbe997e9449` (`D-192`) |
| **GPU Doppler `sweep_bank` (`off -> max -> cfar`, `BankBpRowKernel` + filter LRU + resident detector)** | `flank_patrol` (`35` hyp): **`0.113 -> 0.213 -> 0.250 s`** (`1.84x / 1.67x` over `D-242`; `17.1x / 16.1x` over loop)<br/>`flank_far_mover` (`45` hyp): **`0.059 -> 0.152 -> 0.188 s`** (`2.30x / 1.99x` over `D-242`)<br/>`flank_face_2x32` (`64` ch, `2` rows, `3` hyp): **`0.056 -> 0.053 -> 0.057 s`**<br/>Filter `prepare` cache: host `2 s` LFM **`354.0 -> 0.10 ms`** (`3,612x`), L4 **`1.01–1.75 ms`** | L4 (`C++ CUDA`, median ping 2+) | `tools/live_chain_timing.py --doppler`; job `6b0e96446c5d61fff192f809` (`D-287`, `sonar-j1f9`) |
| **Apple Silicon Metal 3 `ds_float` numerical accuracy (`Backend::Metal`)** | Delay error **`< 0.05 ps`**, carrier phase error **`< 2.0e-9 cycles`** vs `double` across 12 km Flank, SAS, and `5 MHz` FLS (`48-bit` Dekker/Knuth mantissa; M1–M4 hardware timing `unconfirmed`) | Linux x86_64 CI (`DsFloat48.*`): host C++ emulation of the double-single arithmetic, not a Metal compile; the shaders were only text-checked (`MetalShaders.TextCheckBalancedDelimitersNoDoubleAndEntryPointParity`) | `tests/cpp/test_metal.cpp`, `tests/python/test_metal_backend.py`, `docs/METAL.md` (`D-296`, `sonar-azds`) |
| **Analytic `WaveformType::Hfm = 4` simulation & suite speedup (schema `1.1.0`)** | **`5x–17x` faster 2 s HFM CPU echo synthesis** (`-384 KB/ping` replica; `rel_rms < 5e-4` vs `SampledWaveform`); GPU suite Shard 2 `68m -> 37m 47s`, Shard 3 `71m -> 48m 41s` | 4-thread CPU & L4 / A10G (`CUDA`) | `libs/sim/src/synth.cpp`; jobs `6b0e203d54072e8b7173e7fd`, `6b0e075d6c5d61fff192646b`, `6b0e04e26c5d61fff1926007` (`D-283`) |
| **Sensor Bridge loopback at Flank `102.4 kHz` (`32 / 64 / 96` ch, whole-array & per-board)** | Whole-array (`38.5 KB` @ 32 ch): **`40/40` L4 runs pass** (`0.25 s` start-up window; **`0.318 ms`** median / **`1.2–3.4 ms`** post-start worst delay; C++ chain `0.06–0.11 s` @ 64–96 ch)<br/>Per-board (`9.7 KB` 8-ch frames): 4-board (`1x32`) **`4/4` pings, `0.089 ms` median delay** (`0.124 s` host frame-path / `3 s`); 8 & 12 boards (`0.241 / 0.376 s` host / `3 s`) clamped to `pages <= 4096` (`D-291`, `sonar-sjvq`) | L4 (`Holoscan 4.6` + `HSB 2.7` UDP emulator) | `tests/python/test_hsb.py`, `tools/hsb_frame_timing.py`; jobs `6b0666a6d0582cfbbefda036`, `6b0693c6d0582cfbbefdf55e` (`D-187..D-192`), `6b0e96446c5d61fff192f809` (`D-285`) |
| **12 km Deep-Site SS3 (`2 s` `197 dB` HFM) & SS5 (`4 s` `203 dB` HFM) margins (`3 x 32` face, `apl_1994` bubbles, 6 pings)** | **Default `cfar.hull_span_m: 100.0` (`D-293`) on `flank_12km_deep`:** `oblique` **`+6.85 -> +9.48 dB` (`+2.63 dB`)**, detections **`[9..9] -> [5..5]`**, `closing` **`multipath -> mover`**, `0` false alarms on 4 background pings (`point` `-0.073..-0.09 dB`; 2-scale SS3 `closing` `+1.28 dB`, `oblique` `+0.73 dB`)<br/>**SS5 alternate (`4 s` `203 dB` HFM, `D-293`):** `closing` **`5/6` (`+1.22 dB`)**, `oblique` **`4/6` (`+0.56 dB`)**, `ship` **`6/6`** (a `+2.1..2.8 dB` gain with `hull_span_m: 100.0` printed here had no source on record (no decision, JSON or test holds it; 2026-12-03) and is withdrawn: the hull gains on record are `+2.1..+3.4 dB`, D-293, and `+2.68 / +2.37 dB` on the same echo, D-319; over five seeds the alternate holds `closing` `21/30`, `oblique` `19/30` and fails at seed 62, D-322) | L4 & A10G (`C++ & Python` equal) | `tools/deep12_eval.py`, `doppler_deep12_eval.json` (job `6b0a8a7854072e8b716cb7a8`, `D-262`, `D-275`); `test_hull_detect.py`, job `6b0ea55a6c5d61fff19305f5` (`D-288`, `D-293`) |

---

**The live chain with board synchronisation, on the Flank trials' pings (D-190 to D-192, D-195).** L4,
`tools/live_chain_timing.py`, 4 OpenMP threads, chain time a ping after the first, median: C++
0.048 / 0.054 / 0.065 s and Python 0.084 / 0.18 / 0.25 s at 32 / 64 / 96 channels (the one-row build
decimates first: D-195, job 6b076cffb6a90bbe997ea8e8; 64 and 96 channels at the full rate: D-192, job
6b076087b6a90bbe997e9449). Before D-191 the C++ engine took 1.05 to 1.12 s a ping at 64 channels and
1.64 to 1.83 s at 96 through Sensor Bridge, almost all of it the board resampler. Every output was the
same to the bit through these changes. The device figures below, and every benchmark file under
`docs/benchmarks/`, are of pings with ideal clocks and no board synchronisation stage
(`tools/gpu_benchmark_all.py` and `tools/live_chain_ablation.py` leave `sync` out): D-190 to D-195
changed only that stage, the decimate-first correction and the receive path, so those files were not
re-measured and still stand for the work they measure.

**The live chain with the Doppler options, on the scenes (D-241, D-242, D-287).** L4, `tools/live_chain_timing.py`
in the `doppler` GPU job, median s a ping after the first, backend cuda, C++ chain, bank off -> `combine:
max` -> `combine: cfar` (`max_range_rate_m_s: 3`). These are other pings than the trials' above (the scenes'
sonars and windows), so the two sets are not to be compared ping for ping.

| Scene | Before D-242: the per-hypothesis loop (job 6b08c9d954072e8b71685cd6, D-241) | After D-242 and its fix: `doppler.batched: auto` (job 6b090cd56c5d61fff1888217, D-242) | After D-287 (`sonar-j1f9`): `BankBpRowKernel` + filter cache + stacked-row batching + resident detector (job 6b0e96446c5d61fff192f809, D-287) |
| --- | --- | --- | --- |
| `flank_patrol` (35 hyp, 269,235 samples) | 0.112 -> 3.558 -> 3.935 | 0.115 -> 0.393 -> 0.418 | **0.113 -> 0.213 -> 0.250** (`map` 0.139 / 0.144 s; 1.84x / 1.67x faster than D-242, 17.1x / 16.1x over unbatched 3.649 / 4.019 s) |
| `flank_far_mover` (45 hyp, 50,206 samples) | 0.062 -> 2.410 -> 2.766 | 0.062 -> 0.349 -> 0.374 | **0.059 -> 0.152 -> 0.188** (`map` 0.083 / 0.087 s; 2.30x / 1.99x faster than D-242, 16.2x / 14.9x over unbatched 2.450 / 2.800 s) |
| `flank_12km` (1 s LFM at D-241/D-242) | 0.019 -> 0.372 -> 0.532 | 0.019 -> 0.097 -> 0.108 | — (`flank_12km` transmits 2 s HFM since D-262; `sweep_bank` takes LFM only) |
| `flank_face_2x32` trial (64 ch, 2 stacked rows, 3 hyp) | unbatched | unbatched (per-hypothesis loop on multi-row) | **0.056 -> 0.053 -> 0.057** (`batched_calls: 1`, `prepare` 0.20 ms, `map` 2.15 ms) |

**Worse / remaining cost first:** even after D-287 (`b346a21`), with 35 to 45 hypotheses the bank still costs `1.9 to 3.2 times` the plain filter on `flank_patrol` and `flank_far_mover` (down from `3.4 to 6.0 times` in D-242 / D-245 and `32 to 45 times` in D-241's loop), and stays off by default because `combine: max` loses 3.4 to 5.3 dB of margin (`D-232`). Across-ping LRU caching (`8` host banks, `4` CUDA device banks) cuts `2 s` LFM `prepare` on 1 CPU thread from **`354.01 -> 0.098 ms` (`3,612x`)** and on L4 from **`70–110 -> 1.01–1.75 ms`** (`0` H2D filter upload on warm pings), while `BankBpRowKernel` evaluates FP64 reference delays and carrier `(cos, sin)` phasors once per `kTile = 8` hypotheses in registers and hands device-resident `fine` / `cell_mean` / `given_level` directly to `multiscale_cells_cuda_resident` (`0` output drift: bit-for-bit on host, `< 1e-5` on CUDA with `--fmad=false`). In D-241's loop run the Python engine took `flank_patrol` 0.196 -> 4.684 -> 5.370, `flank_far_mover` 0.114 -> 4.232 -> 4.824, `flank_12km` 0.061 -> 1.063 -> 1.198, and the tone path on `flank_12km_doppler` C++ 0.033 -> 0.207, Python 0.048 -> 0.241 (`docs/tasks/DOPPLER.md` D8.2). The JSON is in the approved dataset under `doppler_timing`, not committed (D-241).

**Multiscale statistic on the device (D-150).** L4, `tools/live_chain_ablation.py --backend cuda`,
median of three repeats, ms a ping, as deployed, 1 / 2 / 3 rows: 16.01 / 29.53 / 40.64 before
(tree `1368f3d`, job 6b01109defaf5e14f4b45051), 12.73 / 25.92 / 37.52 after (tree `b2a918e`,
job 6b0119eeefaf5e14f4b457ca, `--fmad=false`); `cell_statistic: mean` in the same run 9.92 /
22.88 / 33.94. Identical detections; background within 4.2e-16 on the live pings
(`docs/benchmarks/live_chain_ablation_l4_{1368f3d,b54b4d1,3d666df,b2a918e}.json`).

**Backprojection FLOP/s, derived, not verified.** Flank map (`tools/benchmark.py flank`, scale 1:
one group, 32 elements, 1,928,000 points): 1,698 float32 and 281 float64 operations a point,
counted from `backproject_kernel.hpp` (ours; add or multiply 1, fused multiply-add 2; divisions,
square roots, sines and cosines counted apart, so the counts understate the arithmetic
executed). Kernel time 4.875 ms (Nsight Systems, median of 6, job 6b01155fefaf5e14f4b45409):
672 GFLOP/s float32 and 111 GFLOP/s float64. Hardware counters (Nsight Compute) are refused on
the Hugging Face jobs (ERR_NVGPUCTRPERM); the L4's published peak was not opened. The whole flank
`BackprojectSession` call takes 38.4 ms, of which the kernel is 4.9 ms and copies 6.4 ms.


Source: `tools/benchmark.py`, run through `tools/gpu_job.sh` on rented x86_64 GPU machines
(Hugging Face Jobs, CUDA 12.6). Raw output: `docs/benchmarks/*.json`. Protocol as in the
paper: each dataset processed three times in a row, the last run reported. Times cover the
backprojection call only, including copying pings into the kernel's input and the
host-to-device transfer. They exclude simulation and conditioning, which run on the CPU.
**None of these is a DGX Spark or a Jetson.**

Datasets (simulated, fixed):

- **SAS:** `sas_auv`, 400 pings × 16 channels × 9,534 baseband samples; seafloor image
  2560 × 1200 pixels at 5 cm (128 m × 60 m); linear interpolation; each ping limited to
  the beam's λ/D extent. Collection time 80 s.
- **FLS:** `l12_5d`, both mux halves (2 × 64 channels); fan of 4000 ranges × 1602 bearings.
- **Flank:** `flank_32`, one ping of 32 channels × 171,072 baseband samples; map of
  16,000 ranges × 482 bearings out to 10 km. Ping cycle 14.3 s.

Two rounds were run. The first exposed that the kernel's float64 work dominated on most
GPUs; the kernel was then changed to reject out-of-beam (point, ping) pairs with a
float32 test before any float64 work and to skip float64 trigonometry for pings without
attitude rates. Images are unchanged (same tests, bit-identical culled and unculled).

Current kernel:

| GPU | SAS, no culling | SAS, culling b = 16 | SAS real-time factor (culled) | FLS fan (6.4 Mpixel) | Flank map (7.7 Mpixel) | Flank real-time factor |
| --- | --- | --- | --- | --- | --- | --- |
| Tesla T4 | 1.48 s | 1.26 s | 64× | 0.20 s | 0.27 s | 54× |
| L4 | 0.81 s | 0.68 s | 118× | 0.09 s | 0.16 s | 90× |
| A10G | 0.80 s | 0.69 s | 116× | 0.10 s | 0.17 s | 82× |
| A100 (80 GB) | 0.86 s | 0.68 s | 118× | 0.13 s | 0.15 s | 96× |

Before the change (`docs/benchmarks/before_pretest/`), for the SAS dataset:

| GPU | No culling | Culling b = 16 | Culling speedup |
| --- | --- | --- | --- |
| Tesla T4 | 13.68 s | 2.13 s | 6.4× |
| L4 | 7.46 s | 1.22 s | 6.1× |
| A10G | 6.55 s | 1.14 s | 5.7× |
| A100 (80 GB) | 1.05 s | 0.80 s | 1.3× |

- **Float64 was the bottleneck.** The T4, L4 and A10G run float64 at a small fraction of
  their float32 rate; the A100 does not, and was 6× faster than the A10G before the
  change although its nominal float32 throughput is lower. The float32 pre-test made the
  unculled kernel 9× faster on the T4 and 8× on the L4 and A10G.
- **Ray culling now adds 1.16× to 1.26×** on these GPUs, because the pre-test already
  skips most of what culling skips. The paper's "factor of two" was measured against a
  kernel without such a test; the first-round figures (5.7× to 6.4×) are the comparable
  ones here, and they depend strongly on the GPU's float64 speed. The culled image is
  bit-identical on every GPU; 11% of (ping, block) pairs are kept.
- **These one-shot SAS numbers are overhead-bound.** Three very different GPUs finish in
  0.68 s: what is left is mostly copying 0.5 GB of samples into the kernel's input and
  uploading it, which a one-shot call repeats every time. The session figures below
  remove that.
- Real-time factor is collection time over imaging time for this image size. It excludes
  conditioning (see "Conditioning on the device" below) and motion estimation.
- **FLS:** a 6.4-megapixel fan takes 0.09–0.20 s. The frame rate the rig can deliver is
  not known yet, so no real-time factor is claimed.

**Sessions: samples kept on the device** (`docs/benchmarks/session_*.json`, D-40). The
tables above are one-shot calls, which rebuild the kernel inputs and upload 0.5 GB of
samples every time. A session does both once (0.28 s on the A10G host, 0.37 s on the T4
host; 489 MB resident) and each call then moves only points and image. Third of three
runs, images bit-identical to the one-shot calls on every row:

| GPU, dataset | One-shot | Session | Session, culled | Real-time factor (session, culled) | Two GPUs (session, culled) | Scaling on two |
| --- | --- | --- | --- | --- | --- | --- |
| Tesla T4, SAS 2560 × 1200 at 5 cm | 1.53 s | 1.04 s | 0.80 s | 100× | — | — |
| L4, SAS 2560 × 1200 at 5 cm | 0.81 s | 0.49 s | 0.36 s | 225× | — | — |
| A10G, SAS 2560 × 1200 at 5 cm | 0.83 s | 0.44 s | 0.33 s | 243× | 0.19 s | 1.71× |
| A100 (80 GB), SAS 2560 × 1200 at 5 cm | 0.70 s | 0.23 s | 0.19 s | 412× | — | — |
| Tesla T4, SAS 6400 × 3000 at 2 cm | 6.61 s | 6.15 s | 4.61 s | 17× | — | — |
| L4, SAS 6400 × 3000 at 2 cm | 3.36 s | 3.03 s | 2.18 s | 37× | — | — |
| A10G, SAS 6400 × 3000 at 2 cm | 3.09 s | 2.71 s | 1.99 s | 40× | 1.15 s | 1.73× |
| A100 (80 GB), SAS 6400 × 3000 at 2 cm | 2.02 s | 1.38 s | 1.19 s | 67× | — | — |
| Tesla T4, FLS fan 4000 × 1602 | 0.20 s | 0.19 s | — | — | — | — |
| A10G, FLS fan 4000 × 1602 | 0.094 s | 0.085 s | — | — | — | — |
| Tesla T4, flank map 16000 × 482 | 0.18 s | 0.15 s | — | 94× (no culling) | — | — |
| A10G, flank map 16000 × 482 | 0.18 s | 0.073 s | — | 197× (no culling) | — | — |

- **The overhead was the per-call upload.** With it gone the 5 cm image takes 1.04 s on
  the T4, 0.49 s on the L4, 0.44 s on the A10G and 0.23 s on the A100: the GPUs separate
  again.
- **The benchmark is no longer overhead-bound at 2 cm.** The A10G images 4.5 × 10¹⁰
  pixel-records per second at both pixel sizes (4.46 and 4.53), so the 2 cm figure
  measures the kernel.
- **Multi-GPU:** two A10G give 1.71× to 1.73× over one, with an identical image (the
  one-shot figure was 1.13× to 1.20×, bounded by each device's upload). What is left of
  the gap to 2× is not broken down; point and image transfers run per call on each device.
- Two-GPU scaling was measured on one GPU type only (A10G).

**Conditioning on the device** (`docs/benchmarks/conditioning_*.json`, D-42). Raw
real-passband SAS pings (16 channels × 95,334 samples at 1 MHz) to compressed complex
baseband: conversion with decimation, then pulse compression. Per ping, third of three
runs, against the 0.2 s ping interval:

| Machine | Host (CPU threads) | Device (cuFFT) | Speed-up | Real-time factor on the device | Largest difference from the host result |
| --- | --- | --- | --- | --- | --- |
| Tesla T4 job (4 vCPU) | 217 ms (0.92× real time) | 6.2 ms | 35× | 32× | 2.5 × 10⁻⁷ of the peak |
| A10G job (4 vCPU) | 165 ms (1.2× real time) | 3.4 ms | 48× | 58× | 2.1 × 10⁻⁷ of the peak |

- **Conditioning, not backprojection, was the limit on a whole SAS chain.** On the CPU it
  barely keeps up with the sonar (and falls behind on the T4 machine), while the kernel
  images at 100× real time or more. On the device, conditioning plus the session
  backprojection (0.33 s per 400 pings, culled, A10G) comes to about 4 ms per ping, some
  50× real time. Motion estimation is still CPU and is not in that figure.
- The first device call of a run includes making the FFT plans (24 to 34 ms per ping in
  the first run above); plans are cached per size and device.
- Samples go to the device and back for each stage; they are not yet handed to the
  backprojection session without returning to host memory.
- Whitening, median TVG, calibration and DRC are still host only.

**Power-law fit** (the paper's Fig. 9 model, `y = a·x^b`, runtime against single-precision
GFLOPS), four GPUs, SAS dataset:

| Runs | Fit | R² in log space |
| --- | --- | --- |
| Sessions, 2 cm image, no culling (compute-bound) | y ≈ 783 · x^−0.57 | 0.34 |
| Sessions, 2 cm image, culled | y ≈ 779 · x^−0.59 | 0.44 |
| Sessions, 5 cm image, no culling | y ≈ 188 · x^−0.60 | 0.38 |
| One-shot calls, 5 cm, no culling (overhead-bound) | y ≈ 88 · x^−0.46 | 0.94 |
| One-shot calls, 5 cm, culled (overhead-bound) | y ≈ 74 · x^−0.46 | 0.87 |
| First round, no culling | y ≈ 644 · x^−0.49 | 0.08 |
| Paper (its own data, seven GPUs) | y ≈ 485307 · x^−0.755 | not stated |

- The GFLOPS values used (T4 8,141; L4 30,290; A10G 31,240; A100 19,490) are nominal
  float32 figures **recalled from vendor specifications and not verified here**; the paper
  took its values from Wikipedia, which the build container cannot reach.
- Only the exponent is comparable with the paper; its prefactor belongs to its dataset.
  On the compute-bound session timings ours is −0.57 to −0.60 against the paper's −0.755.
- **The fit is poor (R² 0.34 to 0.44) and should not be used to predict a new GPU.** The
  A100 is twice as fast as the T4-L4-A10G trend puts a card of its nominal float32 rate
  (without it the exponent stays at −0.58 to −0.61 but the prefactor moves by 40%). The
  kernel's float64 reference-delay solve favours cards with fast float64, which a
  single-precision GFLOPS axis cannot represent; the unverified GFLOPS figures may also
  be wrong. The high R² of the one-shot rows was three cards sitting on the same overhead
  floor, not a good model.

CPU reference point: the build container's 4 cores run the culling test set at about
1e8 pixel-records per second; the GPUs above reach 1e10 to 3e10 on the SAS dataset.

## FLS: resolution on simulated point targets

Source: `tests/python/test_fls.py`. Free-field point target, no noise, 12-bit ADC,
sound speed 1480 m/s, uniform aperture weighting, sinc interpolation, pulse compressed.
Widths are −3 dB. Definitions: `DECISIONS.md` D-26.

| Sonar | Elements | Range | Range width | Theory for the pulse | Nominal c/2B | Beam width | Theory 0.886·λ/L |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `l12_5d`, two-ping full aperture | 128 | 1.5 m | 278.8 µm | 260.8 µm (+6.9%) | 296.0 µm (−5.8%) | 0.3886° | 0.3913° (−0.7%) |
| `l12_5d`, one mux half | 64 | 1.5 m | 278.8 µm | 260.8 µm (+6.9%) | 296.0 µm (−5.8%) | 0.7589° | 0.7826° (−3.0%) |
| `p4_2v` | 64 | 7.0 m | 347.1 µm | 323.9 µm (+7.2%) | 367.6 µm (−5.6%) | 1.4186° | 1.4386° (−1.4%) |

All are inside the 10% acceptance band. The range width sits about 7% above the ideal
Gaussian figure because baseband conversion keeps 1.5× the −6 dB bandwidth and tapers the
band edges.

Grating lobes of the linear probe (`l12_5d`, pitch 0.3 mm against a 0.296 mm wavelength),
target at 20° bearing:

| Quantity | Value |
| --- | --- |
| Largest steering angle with no grating lobe in visible space | 0° (none) |
| Predicted lobe bearing at centre frequency | −40.1° |
| Predicted lobe level, narrowband, element pattern only | −4.2 dB |
| Measured lobe bearing in the image | −38.7° |
| Measured lobe peak level in the image | −33.2 dB |

The measured level is far below the narrowband figure because the pulse is two cycles
long: away from the true bearing only a few elements overlap in time, so the lobe is
smeared instead of focused. A longer or narrower-band pulse would raise it towards the
narrowband value.

## FLS: PICMUS plane-wave benchmark

Source: `python/gpusonar/benchmarks.py`, `tests/python/test_picmus.py`.
Data: PICMUS simulation, resolution phantom, IQ, 128-element L11-4v at 5.208 MHz,
from the Hugging Face mirror `zeahub/picmus` (a format conversion of the original).
Metric: mean −6 dB width of the envelope over the eleven point targets, as in the
challenge. Sinc interpolation, uniform weighting, no post-processing.

| Plane waves | Receive aperture | Axial FWHM | Lateral FWHM |
| --- | --- | --- | --- |
| 1 | full | 0.395 mm | 0.324 mm |
| 11 | full | 0.395 mm | 0.297 mm |
| 75 | full | 0.393 mm | 0.300 mm |
| 1 | F-number 1.75 | 0.409 mm | 0.706 mm |
| 11 | F-number 1.75 | 0.409 mm | 0.500 mm |
| 75 | F-number 1.75 | 0.408 mm | 0.519 mm |

- **Comparison: with the challenge's own evaluation, not with the paper.** The IUS 2016 paper
  (Liebgott et al., opened) defines the CNR (eq. 1) and the −6 dB width but prints no values.
  The challenge archive's evaluation code (`us_contrast.m`, `us_resolution.m`) is ported in
  `benchmarks.py` and reproduces every value the archive printed for the reference images (36
  per-cyst CNRs, the width means). Against the archive's reference DAS (F 1.75, Tukey 25 % receive
  taper), with the challenge's metric, simulation, IQ:

  | Plane waves | CNR, ours | CNR, reference | Axial, ours / reference | Lateral, ours / reference |
  | --- | --- | --- | --- | --- |
  | 1 | 8.63 dB | 9.72 dB | 0.402 / 0.40 mm | 0.734 / 0.82 mm |
  | 11 | 11.62 dB | 12.26 dB | 0.401 / 0.40 mm | 0.516 / 0.54 mm |
  | 75 | 15.13 dB | 15.36 dB | 0.402 / 0.40 mm | 0.535 / 0.56 mm |

  Our CNR is 0.2 to 1.1 dB below and our lateral width 4 to 10 % narrower: our kernel cuts the
  receive aperture at F 1.75 with a hard edge where the reference tapers it. With the full
  aperture our CNR is 7.37 / 10.61 / 15.06 dB. The test's bounds (at most 1.5 dB below, never
  above; width ratio 0.85 to 1.0) were set from these values.
- What was checked instead: the kernel matches an independent float64 delay-and-sum on
  this data to 2e-4 relative; all eleven targets are found on the phantom's 5 mm lattice;
  axial width is the same for 1 and 75 plane waves; compounding does not blur.
- Not yet measured: the experimental and in-vivo sets, the speckle (KS) and distortion metrics.
- The targets image 0.2 mm deeper than the nominal lattice (10.2, 15.2, … mm). The
  offset is uniform; the challenge's own reference images show it too (peaks at 10.175, 20.155,
  40.188 mm), so it is a property of the data, not of the kernel.

## Equivalence across families (sonar-kvjc, 2026-12-04 and 05)

**What got worse, first (batch 8's GPU suite, then measured here on the CPU).** (0a) The rough surface makes one deep
target two detections at long range: a target 150 m deep seen from 225 m on the image_source tier with the 12 km site's
5 m/s wind (the default `time_spread.surface`) gives a second detection behind the direct and surface arrivals: at 6 km
6047.7 m, 13.2 dB beside 6008.0 m, 23.4 dB (ping 2 of 2); at 12 km 12029.4 m, 13.6 dB beside 12004.0 m, 31.5 dB (ping 1 of
2); with `propagation.wind_speed: null` one detection on every ping (6007.9 to 6008.0 m, 23.3 to 23.9 dB; 12004.0 m, 31.7 to
31.8 dB). It is the incoherent tail of the surface paths, spread tens of milliseconds after them. No shipped long-range
scene shows it as shipped: the 12 km scenes run Bellhop with a stated flat surface; the controlled chain cases built on them
(`tests/python/test_detector.py`, `test_multipath_depth.py`, `test_refraction_rays.py`) now state that flat surface. (0b)
The shipped `flank_face_2row_shallow` (image_source, 5 m/s) loses its target on the fourth of four pings in the
wide-elevation chain of `tests/python/test_elevation.py` (below threshold; 15.3 dB with the flat surface); pings 2 and 3
are 15.5 and 16.0 dB against 15.2 and 15.3 dB. That test is held as a strict expected failure. (Ours, the chain on the
python engine, on `tests/python/test_multipath_depth.py` `chain_scenario` and on the scene, each with and without the opt-out.)
(1) Two FLS acceptance tests cross their thresholds with the site's wind on the image_source
surface by default (the owner, 2026-12-04: "switch them on directly in the existing scenes too") and are held as strict
expected failures, not loosened: `fls_330k_transit`'s crossing boat tracks at 2.27 m/s (4.0 +- 1.2 wanted), and in the
thinned `fls_170k_traffic` the closing boat is not classified a mover on the second of three seeds. Both pass with
`propagation.wind_speed: null` (the flat surface of before), measured in the same run (`tests/python/test_realistic_scenes.py`;
ours). (2) The record-level before -> after (record RMS and peak, one ping end to end) is not measured: the runs did not finish
on the shared CPU (GPU-job item). (3) The per-pair targets and shadows (`sim/perpath.py`) change the records of
`fls_120k_quay_multipath`, the four FLS transit scenes, `pool_fls_p4_2v_walls`, `sas_auv_multipath`, `sst_echo_level` and
`sst_pursuit`; their size is not measured either (the same item).

**The wind model.** The first form of the fix (the eigenray tier's coherent-only exp(-Gamma^2/2) per bounce) removed the
surface-bounce paths at FLS and SAS frequencies (-188 to -3083 dB on those pairs: Gamma >> 1) and failed five acceptance tests.
The default is now energy-aware: the site's wind becomes `time_spread.surface` (sim/timespread.py: the coherent part
exp(-Gamma^2) of the intensity on the specular ray, the incoherent rest as taps spread after it; TR 0702 eqs. 89-103
`confirmed`, facet model `ours`), on image_source, refracted, eigenray and eigenray3d alike. With it three of the five tests pass
again (`fls_120k_transit`, the FLS deployment run in both live engines). The coherent-only form stays selectable
(`propagation.surface_loss: coherent`). No long-range Bellhop result moves: every shipped Bellhop scene with wind states a flat
surface (`propagation.wind_speed: 0` under `environment_overrides`).

The table: every shipped image_source scene whose paths change, two-way level at the scene's target scatterers (incoherent
sum of |amplitude|^2 over all eigenray pairs, the time-spread taps included, spreading and boundary reflections, before beam
patterns, absorption and the pulse), after minus before, worst first. Source: ours,
`PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/equivalence_evidence.py --print`, `docs/benchmarks/equivalence_kvjc.json`.
(`flank_passive_moving_ships` takes the default too and has no target scatterers to measure.)

| scenario | site wind (m/s) | level at targets, all pairs (dB) | strongest pair (dB) | pairs with a surface bounce, taps included (dB) | strongest surface-bounce pair (dB) |
| --- | --- | --- | --- | --- | --- |
| `flank_static_trial_2row` | 5 | -1.07 | +0.00 | -1.10 | -0.16 |
| `flank_elevation_shallow` | 5 | -0.88 | +0.00 | -1.08 | -0.87 |
| `fls_170k_ship_wake_curtain` | 4 | -0.79 | +0.00 | -1.21 | -3.62 |
| `sst_pursuit` | 8 | +0.79 | +3.46 | +1.03 | +3.91 |
| `sas_auv_mesh_multipath` | 6.9 | +0.78 | +0.00 | +1.26 | -0.88 |
| `fls_170k_traffic` | 5 | -0.77 | +0.03 | -1.39 | +0.03 |
| `fls_120k_sea_state_mine` | 9.8 | -0.63 | +0.00 | -0.92 | -8.65 |
| `flank_face_2row_shallow` | 5 | +0.50 | +0.00 | +0.51 | -0.12 |
| `flank_testauv_trial_1row` | 5 | +0.33 | +0.00 | +0.35 | -0.34 |
| `flank_static_trial_3row` | 5 | +0.29 | +0.00 | +0.35 | -3.27 |
| `fls_330k_transit` | 5 | -0.28 | +0.00 | -0.47 | -3.97 |
| `fls_170k_transit` | 5 | -0.17 | +0.00 | -0.30 | -2.47 |
| `flank_testauv_direct_overload` | 5 | +0.14 | +0.00 | +0.23 | -2.91 |
| `flank_testauv_direct_overload_fast` | 5 | +0.14 | +0.00 | +0.23 | -2.91 |
| `flank_testauv_direct_overload_gain_switch` | 5 | +0.14 | +0.00 | +0.23 | -2.91 |
| `fls_120k_transit` | 5 | -0.07 | +0.00 | -0.11 | -2.27 |
| `fls_120k_transit_line` | 5 | -0.07 | +0.00 | -0.11 | -2.27 |
| `flank_static_passing` | 5 | +0.05 | +0.00 | +0.09 | -0.76 |
| `flank_elevation_rehearsal` | 5 | +0.04 | +0.00 | +0.08 | -0.21 |

The other fixes moved no shipped record: no shipped scene has an environment bubble law without its own
`time_spread.surface.bubble_loss_db`, and no shipped Bellhop scene has an inline bottom with shear or layers
(`tests/python/test_site_equivalence.py` holds both). Warnings now said on loading, moving nothing: seven free_field scenes
with a site bed (`docs/SYSTEM_SUMMARY.md` section 2).

## The site's wind on the long-range eigenray scenes (sonar-h8wx, 2026-12-08)

The 24 long-range `eigenray` scenes reflect their eigenrays from a flat, lossless surface by a stated override
(`propagation.wind_speed: 0.0` under `environment_overrides`) although their sites have wind. The owner (2026-12-08)
kept them unchanged, as controls, and asked for wind as an addition: seven `_wind` twins (`docs/SCENARIOS.md`, "Wind
twins") drop the override, so their surface bounces take the site's wind (D-351's default `time_spread.surface`: the
coherent part exp(-Gamma^2) of the intensity stays on the ray, the rest arrives as taps spread after it). No shipped
record, figure or pin moved. Source: `tools/eigenray_wind_paths.py` → `docs/benchmarks/eigenray_wind_h8wx.json` (ours,
simulated; host; one way, platform to the scene's first point, incoherent sums of |amplitude|^2; before = the scene as
shipped, after = the same without the override, which is what its twin is).

**What the wind costs, worst first.** The coherent intensity of the arrivals that touch the surface falls, one way, by:
`flank_12km_ocean_front` -9.98 dB (all 20 of its arrivals touch the surface), `ssp_thermocline_static_trial_3row`
-8.36, `flank_patrol_doppler_tone` -6.14, `flank_patrol` and its two other Doppler variants -5.98, `flank_env_gravel_30m`
-5.03, `flank_far_mover` (and `_doppler`) -4.74, `ssp_front_testauv_trial_1row` -4.18, `flank_env_deep_silt_1000m`
-3.24, `flank_12km_large_submerged_tone` -3.05, `flank_12km` (and `_2row`, `_3row`, `_doppler`, `_two_ships`) -2.92,
`flank_12km_large_submerged` -2.90, `ssp_front_static_trial_2row` -2.31, `flank_env_winter_sand_200m` -2.30, the three
`fjord_*` scenes (1.9 m/s) -0.97 / -0.53 / -0.39, `flank_env_summer_mud_60m` -0.15. The coherent sum of all arrivals
falls by 0.02 to 9.98 dB (`flank_12km` 2.63 dB). Simulation time: one reduced ping of `flank_12km` (two hydrophones,
the ship only, no reverberation or noise, window -100 to +400 m about it) took 552 s on one core with the wind against
18.6 s with the flat surface; the same reduced ping of `flank_patrol` with the wind did not finish in 15 minutes.

**What does not move.** All intensity including the incoherent taps moves by -0.63 to +0.30 dB (`flank_12km` -0.07 dB):
the model moves the surface paths' energy into a tail behind each arrival rather than removing it (TR 0702's split,
`confirmed` in D-351; no bubble loss at these sites). Arrivals without a surface bounce do not move (0.00 dB). On the
reduced `flank_12km` ping above the record's echo energy is -0.52 dB and its strongest sample -2.76 dB with the wind.
So the "14 dB more each way than spherical spreading" of `docs/handoff/OUTPUTS.md` 1.8 (Bellhop's incoherent loss under a
flat surface, `docs/design/flank_range_study.json`) holds in energy within a dB; what the wind changes is how much of
it arrives coherently, on the delays the matched filter and detector see.

**The 12 km margin with wind** is in the next section's table (row 1, illustrative profiles and shipped sites).

## The 12 km ship over depth-varying water: real sites, illustrative profiles, the shipped sites (sonar-h8wx, 2026-12-09)

The owner (2026-12-08): "make the 12km headline case a varying profile one too, i think site scenes are the important
ones", and the 12 km question at real places (World Ocean Atlas 2023 summer and winter water at six sites, sonar-pavk;
water depth and bottom ours). Source: `tools/flank_12km_study.py` on GPUs (simulator and chain CUDA; ours, simulated, one
seed, six pings, the ship of `flank_12km`: five points of +18 dB at 4 m depth crossing at 6 m/s, the array at 10 m, the
deployment files as shipped, so the chain knows no profile) → `docs/design/flank_12km_profiles_h8wx.json` and
`docs/design/flank_12km_profiles_range_h8wx.json`. "In the gate": a detection whose ranges reach the ship's within 20 m
(the study's rule, unchanged). "On its bearing": the strongest detection within 1.5 degrees of the ship's bearing at any
range in the window (new in this package), its median SNR and median range error. Flat surface unless "wind".

**Worse, first.**
1. **Gulf of Lion summer (WOA23, 90 m, mud): nothing on the ship's bearing at 4, 6, 8, 10 or 12 km**, and neither for the
   shipped `flank_env_summer_mud_60m` at 4 to 12 km (summer thermocline over mud). These are real misses.
2. **In five of the six WOA summers, and in the illustrative summer profile and the shipped deep silt, the ship is seen on
   its bearing on 6 of 6 pings but placed tens to hundreds of metres beyond it**, so it fails the 20 m gate: the record's one
   sound speed is the water's at the top (the scenes evaluate the profile at 0 m; 10 m in the two illustrative profile
   environments since d5aca37), faster than the path's mean under a summer thermocline. The chain images at that one speed:
   `imaging_profile: {mode: scene}` (D-362) has no profile in a simulated record, and even with one falls back to one-speed
   delays beyond the direct-ray shadow. The error grows with range (Boston summer +71, +112, +162, +196, +234 m at 4, 6, 8, 10,
   12 km). A real vehicle measuring the speed at its own depth would make the same error (docs/RECORD_FORMAT.md: the record
   carries the speed "at the sonar"); about 10 m of the 188 m at 12 km on the illustrative summer comes from the 0 m
   evaluation.

| case (12 km, row 1, flat) | in the gate | on its bearing | SNR on bearing (dB) | range error (m) |
| --- | --- | --- | --- | --- |
| WOA Gulf of Lion summer | 0/6 | 0/6 | — (wind: 0/6 on bearing) | — |
| WOA Denmark Strait summer | 2/6 | 6/6 | 18.5 (wind 17.5) | +33 (wind +33) |
| WOA Iceland-Faroe summer | 0/6 | 6/6 | 20.6 (wind 18.1) | +251 (wind +254) |
| WOA Boston (Mass. Bay) summer | 0/6 | 6/6 | 22.1 (wind 20.9) | +234 (wind +234) |
| WOA Sydney shelf summer | 0/6 | 6/6 | 24.8 (wind 21.4) | +48 (wind +51) |
| WOA Levantine summer | 0/6 | 6/6 | 25.2 (wind 22.7) | +89 (wind +91) |
| WOA Iceland-Faroe winter | 6/6 | 6/6 | 28.0 (wind 27.9) | -4 |
| WOA Denmark Strait winter | 6/6 | 6/6 | 31.9 (wind 29.7) | -5 |
| WOA Sydney shelf winter | 6/6 | 6/6 | 33.0 (wind 29.5) | +4 |
| WOA Boston winter | 6/6 | 6/6 | 38.3 (wind 30.5) | -2 |
| WOA Levantine winter | 6/6 | 6/6 | 42.2 (wind 37.3) | -6 |
| WOA Gulf of Lion winter | 6/6 | 6/6 | 44.0 (wind 43.6) | -5 |
| `flank_env_summer_mud_60m` at 12 km | 0/6 | 0/6 | — | — |
| illustrative summer profile (`flank_12km_summer_profile`) | 0/6 | 6/6 | 25.2 (wind 23.0) | +188 (wind +187) |
| `flank_env_deep_silt_1000m` at 12 km | 0/6 | 6/6 | 27.1 (wind 28.9) | +291 (wind +291) |
| `flank_env_winter_sand_200m` at 12 km | 6/6 | 6/6 | 34.0 (wind 33.0) | -6 |
| illustrative winter profile (`flank_12km_winter_profile`) | 6/6 | 6/6 | 37.7 (wind 31.8) | -5 |
| `flank_env_gravel_30m` at 12 km | 6/6 | 6/6 | 37.7 (wind 34.8) | -4 |
| `flank_12km`, constant speed (the control) | 6/6 | 6/6 | 26.9 (wind 20.7) | -1 (wind +1) |
| `flank_12km`, image-source paths (reference) | 6/6 | 6/6 | 20.7 | -3 |

Two and three rows (flat; illustrative and shipped scenes only) give the same in-gate counts; on-bearing SNR 29.1 / 25.3 dB
(summer profile), 28.5 / 27.1 (deep silt), 27.7 / 25.2 (control). Range sweep (row 1, flat): every WOA winter site is in the
gate on 6 of 6 pings at 4, 6, 8 and 10 km; Sydney summer is in it on 5, 2, 2, 0 of 6 and Levantine summer on 1, 0, 0, 0 of 6
at 4, 6, 8, 10 km, every other summer site on none, all of them (but the Gulf of Lion) on their bearing on 6 of 6; the
illustrative summer profile on its bearing at 32.7 / 34.1 / 30.8 / 29.4 dB with +64 / +88 / +122 / +155 m, deep silt at
19.9 to 26.4 dB with +300 to +375 m. The wind (row 1, 5 m/s at every site: the environments' figure, not a measurement) costs
the constant-speed control 6.2 dB of on-bearing SNR and the illustrative winter profile 5.9 dB; at the WOA sites it costs 0.0
(Iceland-Faroe winter) to 7.8 dB (Boston winter) of on-bearing SNR and changes no in-gate count (row 1). Each "wind" case took up to 31 minutes on an L40S (most 8 to 14) against under two minutes flat.

## The arrival cap raised to 128 (sonar-emsw, 2026-12-09)

The owner's decision of 2026-12-09: "raise the arrival cap to 128". Without a stated `max_arrivals`, the eigenray
tiers keep the arrivals within `arrival_floor_db` (20 dB) of a point's strongest up to `max_arrivals_cap` (D-105);
its default is now 128 (64 before), one constant (`sim/bellhop.py` `DEFAULT_MAX_ARRIVALS_CAP`) for `paths: own` on
both engines, `paths: bellhop` and `eigenray3d`. Measured here (ours; this tree, the own tracer on the C++ engine,
one ping, a shared 4-core CPU with `OMP_NUM_THREADS=2`; tool runs listed in the package report). Worse first:

- **Run time.** The gravel scenes reach the new cap over a ping (128 arrivals) and their echo synthesis, which grows
  with the arrival pairs (as the square of the arrivals), took 1.9 times (`flank_env_gravel_30m`, 169 -> 320 s) and
  5.7 times (`flank_env_gravel_30m_woa`, 72 -> 408 s) as long; an earlier pair of runs of `flank_env_gravel_30m` read
  69 -> 616 s. The machine was shared: an unchanged scene (`flank_env_winter_sand_200m`, the same 51 arrivals and
  the same record) read 43 -> 56 s, so these are not timings; the GPU timings are owed. Peak memory did not move
  (606 to 661 MB for gravel, 2.0 GB for `flank_12km`).
- **Cost without effect.** `flank_env_gravel_30m_wind` keeps 126 arrivals at its ship where it kept 64, and its
  level there does not move: the arrivals are chosen on flat-surface amplitudes and the site's wind takes nearly all of
  the energy of the extra (many surface bounces). Its pairs grow as the plain gravel scene's do.
- **Still at the cap.** `flank_env_gravel_30m` over a whole ping keeps 128 and leaves out 1.7 % of a point's arrival
  energy at the worst point (22 % at 64), and warns; at its ship 0.1 % (16 % at 64).

At the targets (the scene's point targets from the platform, our tracer, incoherent; two-way is twice the one-way
change in dB), arrivals kept at the target, and the record's energy over one ping (noise and reverberation included):

| Scene | Target level, one-way / two-way (dB) | Arrivals at the target, cap 64 -> 128 | Energy left out at the target | Record energy, one ping (dB) | Arrivals over the ping |
| --- | --- | --- | --- | --- | --- |
| `flank_env_gravel_30m_woa` | +0.81 / +1.63 | 64 -> 121 | 17.4 % -> 0.4 % | +1.08 | 64 -> 128 |
| `flank_env_gravel_30m` | +0.74 / +1.49 | 64 -> 126 | 15.8 % -> 0.1 % | +1.05 | 64 -> 128 |
| `flank_12km_two_ships` | +0.06 / +0.13 | 64 -> 82 | 1.7 % -> 0.2 % | not run | |
| `flank_12km`, `_2row`, `_3row`, `_doppler` | +0.05 / +0.10 | 64 -> 78 | 1.4 % -> 0.3 % | +0.03 (`flank_12km`) | 64 -> 82 |
| `flank_12km_large_submerged`, `_tone` | +0.05 / +0.10 | 64 -> 78 | 1.5 % -> 0.3 % | not run | |
| `flank_env_gravel_30m_wind`, `flank_12km_wind` | 0.00 | 64 -> 126, 64 -> 78 | 0.0 % | not run | |
| the other 24 eigenray scenes the cap governs | 0.00 | 5 to 46, under 64 | unchanged | 0.000 where run | unchanged where run |

The other 24: the remaining `flank_env_*` scenes and their `_wind` / `_woa` twins, `flank_12km_ocean_front` (and
`_wind`), `flank_elastic_layered_bottom`, the four `_nx2d` scenes, the six `eigenray3d` scenes (Bellhop3D), and
`asiaex_dahl_2004_realenv` and `flank_passive_moving_ships_realenv` (no point target; records identical). Records
compared over one ping and identical: `flank_env_winter_sand_200m`, `flank_ridge_nx2d`, `flank_elastic_layered_bottom`,
`asiaex_dahl_2004_realenv`, `flank_passive_moving_ships_realenv`. Scenes that state `max_arrivals` or
`max_arrivals_cap` (the 12 km WOA and profile scenes state 128 already) do not move.

Against converged Bellhop (`docs/own_rays_vs_bellhop.json`, rows regenerated for the eight scenes above whose target
reached the cap; Bellhop run as a separate program): Bellhop's own target level moves by the same amount, -53.51 ->
-52.77 dB at `flank_env_gravel_30m` and -67.23 -> -67.18 dB at the `flank_12km` scenes, and the gate (the hat
construction, the default) still passes on all eight: own minus Bellhop +0.005 dB at the gravel ship, -0.009 dB at
12 km. The pair construction (not the default) at the gravel ship moves from -0.52 to -0.94 dB (it failed the gate
before too).

## Gallery regenerated with `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` (D-279)

Full-size gallery on an L4 on branch `claude/gpu-sonar-suite-u289p5` (Hugging Face job `6b0d19b56c5d61fff190b8fd`),
`docs/figures/` (57 files), against the gallery of D-273 below (`bd3fa6f0`, job `6b0c0bef54072e8b71703d2d`). One run, one
seed per scene. Every number is read from `gallery.json`. Only tracking scenes (`run_fls_transit`, `run_fls_clutter`,
`run_flank`, `run_flank_far`) changed processing (`FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` on by default,
`sonar-ittr`; `--no-flank-multipath --range-doppler off` reproduces D-273's gallery).
- What got worse: **`flank_12km` the ship's track 0.31 -> 2.32 m from the hull** (from its centre 2.61 -> 3.48 m, speed
  6.30 ± 0.21 m/s unchanged, 11 tracks); FLS mooring buoys shift by up to +0.16 m (`fls_120k_transit` 0.69 -> 0.77 m,
  `fls_170k_transit` 0.17 -> 0.21 m, `fls_330k_transit` 0.44 -> 0.60 m) and `fls_170k_traffic` `boat_closing` from centre
  4.51 -> 5.85 m (0.00 m from outline).
- Better: **`flank_patrol` the wreck's track 14.13 -> 5.57 m from truth** (`static`, speed **0.19 ± 0.06 -> 0.06 ±
  0.07 m/s**) and **submarine 0.94 -> 0.27 m from its outline** (speed **3.11 ± 0.05 -> 3.02 ± 0.03 m/s**, true 3.0;
  detections a ping [5,4,5,4,5,4] -> [3,3,3,3,3,2], confirmed tracks 5 -> 3: 1 mover, 1 static, 1 multipath, 0 uncertain);
  **`flank_env_gravel_30m` the ship's track 15.02 -> 8.42 m from the hull** (from centre 15.02 -> 8.54 m, speed 4.71 ±
  0.45 m/s, 1 track); **`flank_env_winter_sand_200m` the ship 4.44 -> 3.64 m from the hull** (from centre 7.27 -> 6.83 m,
  speed 6.03 ± 0.04 m/s, 3 tracks); **`flank_far_mover` the ship 1.16 -> 0.49 m from the hull** (from centre 6.77 ->
  6.73 m, speed 5.96 ± 0.02 m/s, 2 tracks); FLS moving boats' centres tighten (`fls_120k_transit` 0.59 -> 0.45 m,
  `fls_170k_transit` 1.26 -> 0.84 m, `fls_330k_transit` 0.84 -> 0.57 m).
- Unchanged: every named target is tracked as before with the same class (`flank_env_deep_silt_1000m` nearest track
  304.34 -> 304.48 m, 2 tracks; `flank_env_summer_mud_60m` 0 detections); SAS, pool, harbour, rail and buried-object
  scenes agree to the digits quoted. The `seconds` entries sum to 627.6 s (625.3 s in D-273).

## Gallery regenerated with the `exp(+i omega t)` reflection phase (D-272, D-273)

Full-size gallery on an L4 on branch `claude/post-d267-audit-fixes` (Hugging Face job `6b0c0bef54072e8b71703d2d`,
committed whole in `bd3fa6f0`), `docs/figures/` (57 files), against the gallery of D-262 below (`4720050`). One run, one
seed per scene. Every number is read from `gallery.json`. Only scenes with fluid or elastic bottom reflections or
sediment transmission (`image_source`, `sediment` with `penetration: fluid`, `eigenray` Bellhop) changed physics
(`propagation.reflection_phase: exp_plus_iwt` by default; `legacy_d36` reproduces D-262's records).
- What got worse: **`flank_env_gravel_30m` the ship's track 8.37 -> 15.02 m from the hull** (from its centre 9.14 ->
  15.02 m), while confirmed tracks fall 3 -> 1 (`multipath` 2 -> 0) and speed improves 4.41 ± 0.56 -> 4.71 ± 0.45 m/s
  (true 6.0); **`flank_patrol` the wreck's track 3.41 -> 14.13 m from truth** (`static`, speed 0.06 ± 0.02 -> 0.19 ±
  0.06 m/s; submarine 0.99 -> 0.94 m from its outline, detections a ping [6,6,5,5,4,4] -> [5,4,5,4,5,4]);
  `flank_far_mover` ship 0.91 -> 1.16 m from its hull (from centre 8.37 -> 6.77 m, speed 5.94 ± 0.05 -> 5.96 ±
  0.02 m/s, confirmed tracks 3 -> 2, 32-ch peak 28.6 -> 28.0 dB); `fls_120k_transit` pinnacle from centre 4.04 ->
  6.13 m (from outline 0.00 -> 0.02 m, speed 0.27 ± 0.18 -> 0.04 ± 0.03 m/s, confirmed tracks 8 -> 5, `uncertain` 1 ->
  0); `flank_trial_1000m` peak 29.84 -> 29.65 dB.
- Better: **`flank_env_winter_sand_200m` the ship's track 9.29 -> 4.44 m from the hull** (from centre 13.16 ->
  7.27 m), speed **6.26 ± 0.48 -> 6.03 ± 0.04 m/s**, confirmed tracks 6 -> 3 (`multipath` 4 -> 2, `uncertain` 1 -> 0),
  8/16/32-ch peak **24.8 / 28.2 / 31.2 -> 37.9 / 41.3 / 44.6 dB** (+13.4 dB: sub-critical sand duct constructive under
  `exp_plus_iwt`); **`flank_12km` the ship 1.14 -> 0.31 m from the hull** (from centre 7.18 -> 2.61 m), speed 6.30 ±
  0.21 m/s, confirmed tracks 12 -> 11 (`uncertain` 1 -> 0), 32-ch peak 28.2 -> 28.8 dB; `flank_env_gravel_30m` 32-ch
  peak 29.9 -> 31.9 dB; `buried_objects` cylinder over clutter 20.32 -> 20.35 dB.
- Unchanged: every named target is tracked as before with the same class (`flank_env_deep_silt_1000m` ship still
  untracked at its true position, nearest track 304.6 -> 304.3 m, 2 tracks; `flank_env_summer_mud_60m` 0 detections,
  12.5 dB); free-field FLS, SAS, pool and rail scenes agree to the digits quoted. The `seconds` entries sum to 625.3 s
  (638.9 s in D-262).

## Gallery regenerated with the 2 s hyperbolic baseline (D-262)

Full-size gallery on an L4 at the ninth batch's tree (Hugging Face job 6b0a8a776c5d61fff18bd237, tree `dfe9733`,
committed whole as `4720050`), `docs/figures/`, against the gallery of D-253 below. One run, one seed per scene. Every
number is read from `gallery.json`. Only the long-range scenes on `flank_long_range` changed transmission (a 2 s
hyperbolic sweep at 197 dB for the 1 s linear sweep).
- What got worse: **`flank_env_winter_sand_200m` the ship's track 2.76 -> 9.29 m from the hull** (from its centre
  19.4 -> 13.2 m), confirmed tracks 5 -> 6 (uncertain 0 -> 1), speed 5.99 ± 0.06 -> 6.26 ± 0.48 m/s (true 6.0);
  **`flank_env_deep_silt_1000m` confirmed tracks 3 -> 2** (multipath 2 -> 1), its ship still not tracked at its
  true position (the nearest track 301.2 -> 304.6 m off), detections a ping [2,2,3,3,3,2] -> [1,1,1,2,3,3];
  `flank_12km` one multipath track now uncertain (multipath 11 -> 10, uncertain 0 -> 1); `flank_env_gravel_30m`
  confirmed tracks 2 -> 3 (multipath 1 -> 2), speed 5.79 ± 0.07 -> 4.41 ± 0.56 m/s (true 6.0).
- Better: `flank_12km` the ship 2.10 -> 1.14 m from the hull (10.9 -> 7.2 m from its centre), speed 5.67 ± 0.50 ->
  6.13 ± 0.24 m/s; `flank_env_gravel_30m` 10.02 -> 8.37 m from the hull.
- Peak over the median, 32 hydrophones: `flank_12km` 25.6 -> 28.2 dB, winter sand 30.4 -> 31.2, gravel 31.4 ->
  29.9, deep silt 11.9 -> 11.9, summer mud 12.4 -> 12.5 (no detection before or after).
- Unchanged: every named target is tracked as before with the same class; `flank_far_mover` (6-10 kHz),
  `flank_trial_1000m`, the FLS, SAS, flank, pool and rail scenes numerically as before. The `seconds` entries sum
  to 639 s (498 before): the simulator is slower with the sampled 2 s pulse.

## Gallery regenerated with the per-frequency reverberation Doppler (D-251, D-253)

Full-size gallery on an L4 at the seventh batch's tree (Hugging Face job 6b0947c46c5d61fff188c465, tree
`81364e0`, committed whole as `082dd21`), `docs/figures/` (57 files), against the D-178 gallery below with
`buried_objects` of `8391941`. One run, one seed per scene. The file before it predates other decisions too
(D-180 to D-250), so not every difference is D-251's; nothing here separates them. Every number is read from
`gallery.json`.
- What got worse: **`fls_170k_traffic` one mover not on a moving object** (0 -> 1; movers 3 -> 4, static
  6 -> 5; issue `sonar-4pon`: which track and why is not known); **`flank_env_gravel_30m` confirmed tracks
  3 -> 2** (static 1 -> 0); `fls_120k_transit` detections a ping [6,7,7,6,7,9,8,7,7,7] ->
  [5,5,6,5,6,8,8,6,7,7]; `flank_12km` ship from its centre 9.8 -> 10.9 m (to the hull 2.11 -> 2.10 m);
  `flank_env_winter_sand_200m` ship from its centre 17.7 -> 19.4 m (to the hull 2.79 -> 2.76 m), speed
  6.06 ± 0.07 -> 5.99 ± 0.06 m/s (true 6.0); `flank_patrol` submarine from its centre 2.6 -> 2.9 m (to its
  outline 1.02 -> 0.99 m).
- Also moved: `fls_120k_cluttered_seabed` confirmed tracks 65 -> 66 (static 48 -> 53, line 3 -> 2,
  uncertain 13 -> 10; detections a ping 54 to 63 -> 54 to 65); `flank_patrol` detections a ping
  [6,5,5,5,3,4] -> [6,6,5,5,4,4] (static 2 -> 3, uncertain 2 -> 1; wreck 3.5 -> 3.4 m); 
  `flank_env_winter_sand_200m` multipath 3 -> 4, uncertain 1 -> 0, detections on one ping 3 -> 4;
  `fls_170k_traffic` one ping 13 -> 12 detections; `fls_120k_rough_surface` one ping 50 -> 49; the Flank
  peaks over the median by up to 0.4 dB (winter sand 30.1 -> 30.4 dB with 32 hydrophones, deep silt 11.8 ->
  11.9, `flank_12km` 20.1 -> 20.3 with 8).
- Unchanged: every named target is tracked as before with the same class (D-251); the pool, harbour,
  seafloor, SAS, rail and buried-object numbers to the digits the documents quote (`buried_objects` 20.32 dB);
  the `seconds` entries sum to 498 s (489 before). The one-detection differences of the fourth batch's job
  (issue `sonar-pli3`) are closed by this regeneration: superseded by the new realisation, not explained
  (D-253).

## Gallery regenerated with D-178 (leading-edge range)

Full-size gallery on an L4 (job 6b054768c97b8ed4fcd78015, tree `4a80876`), `docs/figures/`, against
the D-174 gallery (job 6b05051fc97b8ed4fcd725d4). One run, one seed per scene. Only `flank_patrol`
and the six Flank scenes moved, and each moved number equals the gallery seed (k = 0) of D-178's
ten-seed evaluation (`classify_rules_eval` on the D-172 captures, tree `7e1d265`) to the digits shown.
- What got worse: `flank_env_gravel_30m` ship 33.7 m beyond -> 10.0 m short of its hull (smaller,
  other side; 11.8 m from its centre, was 33.7), speed 5.92 -> 5.79 m/s (true 6.0); `flank_12km`
  ship from its centre 4.7 -> 9.8 m (to the hull 2.14 -> 2.11 m), speed 5.68 -> 5.66 ± 0.50 m/s;
  `flank_env_winter_sand_200m` ship to the hull 2.71 -> 2.79 m; `flank_far_mover` speed 6.00 ->
  5.94 m/s.
- Better: `flank_far_mover` ship to the hull 34.2 -> 0.9 m (centre 36.3 -> 8.2 m), confirmed
  tracks 4 -> 3 (multipath 3 -> 2); `flank_env_winter_sand_200m` speed 5.24 ± 0.38 -> 6.06 ± 0.07
  m/s (true 6.0), centre 29.1 -> 17.7 m; `flank_patrol` submarine 25.8 -> 1.0 m from its outline
  (centre 26.1 -> 2.6 m), velocity 2.94, −0.23 -> 2.98, 0.02 m/s (true 3.0, 0), wreck 5.8 -> 3.5 m.
- New: `flank_patrol` is classified (D-178): 5 tracks, 1 mover (the submarine, 3.02 ± 0.02 m/s),
  2 static (one the wreck), 2 uncertain, no mover off a moving object; the small vehicle has no
  detection (D-198: it is below the scene's bottom reverberation, 3.8 to 5.1 dB over its background
  against the 12 dB cut, and is left as a hard target on purpose; `SCENARIOS.md`, `flank_patrol`). Each flank entry of `gallery.json` records `range_estimate: first`.
- Unchanged: every other scene, to GPU rounding (largest relative change 4e-4, on a 0.009 m/s
  track velocity; every count and class equal), and so D-175 moved nothing in the gallery; every
  detection count, also in the moved scenes; every animation (at most 2 grey levels); in the moved
  figures only the track panels. `flank_env_deep_silt_1000m`'s untracked ship 302.3 -> 301.2 m;
  `summer_mud` has no detection. No test expectation changed.

## Gallery regenerated with D-164, D-171 and D-172

Full-size gallery on an L4 (job 6b05051fc97b8ed4fcd725d4, tree `77f5b98`), `docs/figures/`, against
the one before (the D-155 gallery, L4 job 6b01577eefaf5e14f4b49804). That one also predated D-156 and
D-157, which move most of what changed. One run, one seed per scene.
- What got worse: `wreck_sas` sharpness with estimated motion 274.4 -> 219.6 and true motion 280.6
  -> 224.6, and its wreck over the median 29.3 -> 26.9 dB; `minefield_sas` sharpness 319.8 ->
  275.4 (true 318.0 -> 277.9). Both are new scene draws (D-171: seabed y 34-53 m, scatterers 9,180
  -> 13,555 and 14,870 -> 20,558), so before and after are not paired; the estimate is 0.978 and
  0.991 of the true-motion sharpness (0.978, 1.006 before). `flank_12km` ship 6.05 -> 5.68 m/s
  (true 6.0; ± 0.50), the measured-position fit (D-157).
- Unchanged: every detection count and confirmed-track count; the image-only scenes (`pool_*`,
  `seafloor_objects_fls`, `harbour_fls_750k`, `sas_minsas_*`, `rail_objects`, `buried_objects`,
  `flank_trial_1000m`, `summer_mud`) to rounding (at most 2 grey levels, in at most 0.031 % of
  pixels); every animation but the two re-drawn SAS scenes (at most 2 grey levels); in the FLS,
  flank figures only the track panels change; every named object's class.
- Motion (D-164, D-171): sway error `wreck_sas` 0.089 -> 0.053 λ, `minefield_sas` 0.081 -> 0.022 λ;
  heave 0.098 -> 0.044 and 0.087 -> 0.044 λ.
- Classes (D-156, D-157): equal to the gallery seed of `classify_rules_eval_afe0806.json` in every
  count and kind. `fls_120k_rough_surface` movers off a moving object 13 -> 6 (movers 15 -> 8);
  `fls_170k_traffic` 1 -> 0 (line tracks 4 -> 1); `fls_120k_cluttered_seabed` line tracks 9 -> 3;
  `flank_env_winter_sand_200m` 1 -> 0, its ship 4.79 -> 5.24 m/s (true 6.0).
- Positions (D-157 outline scoring, D-172 echo placement): extended objects are now scored from
  their outline (`position_error_m`) with `centroid_error_m` kept. Flank ship to the hull:
  `flank_12km` 67.9 -> 2.1 m (4.7 m from the centre), `flank_far_mover` 42.2 -> 34.2 m,
  `gravel_30m` 38.4 -> 33.7 m, `winter_sand_200m` 19.8 -> 2.7 m (29.1 m from the centre).
  FLS boats 0.0 m from their outline (0.2 to 4.5 m from the centre; `boat_closing` 4.5 m,
  D-169). `flank_patrol` submarine 25.9 -> 25.8 m (26.1 m from the centre).

## Gallery regenerated with the row-strength rule (D-154)

Full-size gallery on an L4 (job 6b013d75efaf5e14f4b47980, tree `b394e81`), `docs/figures/`: the one
change of class is `fls_120k_cluttered_seabed`'s boat under way, `line` → **`mover`** (4.9 m/s; true
5.0), movers 0 → 1, line tracks 10 → 9; movers not on a moving object stay 0. Everything else agrees
with the run before (tree of commit `a26d588`'s gallery) to GPU rounding: the largest relative changes
are in near-zero velocity components (6e-6 m/s), and the timings vary as between any two runs.

## Classification: the opt-in detection rules over ten seeds (D-152)

Source: `tools/classify_rules_eval.py`, `docs/benchmarks/classify_rules_eval_190f8ce.json` (12 gallery
scenes with movers, full size, CUDA on an L4, 10 seeds each; truth association as the gallery's:
15 m gate for FLS, 200 m for Flank). False movers with the rules off: 16.0 +- 4.5 a seed index summed
over the scenes (10 to 25), 160 in all.

| Rule | Real targets lost (captures) | False movers removed (total) | False movers a seed index |
| --- | --- | --- | --- |
| off | 0 | 0 | 16.0 +- 4.5 |
| `min_mover_cells` 3 | 0 | 20 | 14.0 +- 4.0 |
| `min_mover_cells` 4 | 0 | 86 | 7.4 +- 2.9 |
| `min_mover_cells` 5 | 3 | 126 | 3.4 +- 1.4 |
| `min_mover_cells` 6 | 4 | 136 | 2.4 +- 1.0 |
| `min_mover_cells` 8 | 9 | 139 | 2.1 +- 0.7 |
| `row_snr_db` 6 | 0 (4 gained) | 0 | 16.0 +- 4.5 |
| `row_snr_db` 3 | 0 (4 gained) | -2 | 16.2 +- 4.7 |

`fls_120k_rough_surface` decides the trade-off (glint movers 12.3 +- 3.5 a seed); 4 cells has no margin
on its boat (median extent 4.0 cells in 3 captures). Not changed by any rule: `flank_12km`'s ship was a
mover on 3 of 10 seeds (one mover on 10 of 10 since D-155's grouping and scoring,
`classify_rules_eval_a479519.json`); the `summer_mud` and `deep_silt` ships are never tracked.

## SAS with known navigation

**Every shipped SAS scene except `sas_auv_multipath` is free field** (no surface or bed multipath; D-201): with bed multipath the bed-bounce copy of a target above the bed is its brightest echo, 2.7 to 6.6 dB over the direct one, and the gallery's sharpness measure falls from 178,767 to 63,747 (`sas_auv_multipath` against its free-field twin; issue `sonar-ya2c`). The SAS numbers below are the free-field case.

Source: `tests/python/test_sas.py`, scenarios `stripmap_points` and `rail_points`. CPU.
Widths are −3 dB. Navigation is the simulator's truth.

Stripmap: `sas_auv` (200 kHz, 40 kHz LFM, 16 receivers at 4 cm, element length D = 4 cm),
15 m altitude, 1.6 m/s, 90 pings at 0.32 m, each ping processed over the beam's λ/D extent.

| Target ground range | Along-track width | Against D/2 = 20.00 mm | Along-track position error |
| --- | --- | --- | --- |
| 38.0 m | 20.49 mm | +2.5% | −2.0 mm |
| 41.2 m | 20.74 mm | +3.7% | −2.0 mm |
| 45.0 m | 20.51 mm | +2.6% | −2.0 mm |

- Ground-range width at 41.2 m: 18.84 mm against 17.68 mm (0.886·c/2B projected onto the
  seafloor), +6.6%.
- The width does not change with range, as D/2 predicts. A real aperture of the same
  0.64 m array would resolve about 10 cm at this range.
- Processing the whole main lobe (null to null) instead gives 15.6 mm, finer than D/2.
  D/2 is the figure for a processed extent of λ/D; that extent is the default.
- The constant −2 mm along-track offset is a tenth of a resolution cell. It is consistent
  with range-Doppler coupling of the LFM pulse on a moving platform, which nothing
  compensates yet; that attribution has not been tested by removing the motion.

Rail: `sas_rail` (P4-2v probe, 2.72 MHz, 64 elements), 151 stop-and-go positions at 2 mm
(0.30 m of travel), target at 2.0 m.

| Quantity | Measured | Theory |
| --- | --- | --- |
| Along-track width | 1.579 mm | 1.558 mm = 0.886·λR/(2L), L = 0.3095 m (+1.3%) |

On a rail the element beam (about 110°) is far wider than the angle the rail subtends,
so resolution is limited by the rail length, not by D/2 (which would be 0.125 mm and
would need 5.7 m of rail at this range).

## Flank array: beamforming and the sonar equation

Source: `tests/python/test_flank.py`. CPU. Free field (`free_field` tier), one ping.

Far-field beamformer against backprojection, `flank_32`, target at 5 km, bearings 0°, 17°
and −35°: the two complex maps differ by less than 2% of the peak over a ±6° by ±1 m
patch. At 8 m (inside the 96 m Fraunhofer distance) the far-field beamformer keeps 49% of
the peak and its beam is 13.6° wide against 3.2° for backprojection.

Beam width (−3 dB) and ambiguities, uniform weighting:

| Array | Measured width | Theory | Highest lobe outside the main lobe, measured (wideband pulse) | Predicted, single frequency | Predicted, band average |
| --- | --- | --- | --- | --- | --- |
| `flank_32`, 32 × 9.4 cm, 6–10 kHz | 3.14° | 3.16° (0.886·λ/L) | −17.6 dB | −13.2 dB (a sidelobe) | −15.1 dB |
| `flank_8` dense, 8 × 2.7 cm, 20–35 kHz | 12.83° | 12.82° | −17.4 dB | −12.8 dB (a sidelobe) | −14.9 dB |
| `flank_8` sparse, 8 elements over 3 m | 0.70° | 0.73° (array factor at 27.5 kHz) | −10.2 dB | 0.0 dB (a full ambiguity) | −8.3 dB |

- `flank_32` and the dense Flank layout have no grating lobes at broadside; what is
  listed is the ordinary first sidelobe.
- The sparse layout buys an 18× narrower beam with ambiguities: at any single frequency
  some other bearing responds at full height. Over the 20–35 kHz band those lobes fall at
  different bearings and average down to about −8 dB (−10 dB measured with the simulated
  pulse). `flank.ambiguity_report` produces this for any layout and band.

Sonar equation against simulation, `flank_32`, 200 dB source, 1 s LFM, 10 dB target,
white noise at 50 dB re 1 µPa²/Hz, 32 hydrophones:

| Range | Predicted output SNR | Simulated output SNR (mean of two noise draws) |
| --- | --- | --- |
| 1 km | 53.7 dB | 52.4 dB |
| 5 km | 20.5 dB | 18.7 dB |
| 10 km | 1.9 dB | 4.2 dB |

- All within the 3 dB acceptance band. Predicted detection range at a 13 dB threshold:
  6.7 km.
- At 10 km the simulated figure reads high because the peak is picked from a noisy
  envelope at low SNR.
- This is spherical spreading plus absorption in white noise. Multipath, reverberation
  and ambient noise spectra are milestone 12, and will change these numbers.

## Flank array: adaptive beamforming, detection, tracking

Source: `tests/python/test_detect.py`. CPU. `flank_32`, 0.1 s pulse, targets near 2 km.

| Check | Result |
| --- | --- |
| MVDR against conventional, white noise only (target SNR) | 17.3 dB against 19.7 dB: 2.4 dB worse (as first measured). Since `sonar-gw0o` (blended sub-bands, loading at least 10 x the noise floor, white-noise-gain limit 3 dB: the same with and without the limit), `test_detect.py`'s scene measured again: 22.8 dB against 22.8 dB (19.9 dB with the brick-wall sub-bands and no floor, 20.8 dB with the blended sub-bands alone) |
| MVDR against conventional, with a broadband jammer 30 dB above ambient at −20° | 19.4 dB against 5.5 dB: 13.9 dB better (as first measured). Since `sonar-gw0o`: 22.6 dB against 7.5 dB, 15.1 dB better (22.4 dB before it, on the same run); target peak 0.89 of conventional |
| MVDR output looking straight at the jammer | within 1.5 dB of conventional (nothing to reject) |
| CA-CFAR false-alarm rate on noise with a 20 dB level ramp, design 1e-2 and 1e-3 | within 25% of design |
| Split-window normaliser on a 30 dB level ramp | background flat within 0.5 dB |
| Detection of a 10 dB target at 2040 m, 12°, in noise | range within 1 m, bearing within 1°, SNR above 20 dB |
| Tracking a target crossing at 5 m/s over 20 pings, two injected false alarms per ping | position within 10 m at 1.9 km, velocity within 1 m/s, at most one spurious confirmed track |

- MVDR's 2.4 dB loss in white noise was the price of estimating a 32 × 32 covariance per
  sub-band from one ping. The loading tied to the noise floor (`sonar-gw0o`) removes it; MVDR still pays off only
  when there is something directional to reject.
- The MVDR here rejects interference that extends in range (jammers, directional noise,
  reverberation). It does not separate two point targets at the same range: the cell under
  test is kept out of the covariance so that the echo is not cancelled.
- The last pulse length of a compressed record has only a partial replica overlap. Beam
  maps mark it (`BeamMap.n_valid`); running CFAR over it produces false alarms.
- A target's own sidelobes cross a CFAR threshold at the same range and other bearings.
  The tracking test keeps the strongest detection per ping; a sidelobe-aware clustering
  step is not written.

## Flank array: calibration and multi-board synchronisation

Source: `tests/python/test_calibration_sync.py`. CPU.

Calibration, `flank_32`, five known sources at 1 km from −40° to +40°. Injected: gain
1 dB RMS, phase 20° RMS, element position 5 mm RMS in the array plane.

| Quantity | Worst error over 32 channels |
| --- | --- |
| Gain | 0.007 dB |
| Phase | 0.015° |
| Position | 0.018 mm |

Applying the estimate restores the beam peak to within 1% and removes most of the raised
far-sidelobe floor. Noise-free; errors with noise have not been characterised. The array's
mean gain, mean phase and mean position offset cannot be observed and are set to 1, 0, 0.

Synchronisation, `flank_4x8` (four boards, 32 hydrophones, 20–35 kHz). Injected clock
offsets of 310, −170 and 52 µs and drifts of 12, −8 and 25 ppm relative to the first
board, plus 20 ns of jitter. Shared reference: two out-of-band chirp bursts per ping.

| Quantity | Result | Requirement |
| --- | --- | --- |
| Offset estimate, worst error | 0.05 µs | — |
| Drift estimate, worst error | 0.00014 ppm | — |
| Misalignment left after resampling | 0.50 µs | 1.43 µs (a twentieth of a period at 35 kHz) |
| Beam peak, unsynchronised, against a single-clock array | −8.2 dB | — |
| Beam peak, synchronised | −0.003 dB | — |
| Largest difference on any lobe above −20 dB | 0.18 dB | 1 dB |

- The 0.50 µs residual is dominated by the resampler acting on the reference bursts
  themselves, which sit at 38–48 kHz, close to the 51.2 kHz Nyquist limit. In the acoustic
  band the alignment is better than that, as the beam pattern shows.
- The stage raises `SyncError` and refuses to pass the record on when the residual exceeds
  the tolerance (tested by giving it the wrong reference description).
- The 1PPS and direct-path methods recover offsets in their tests (to 1 ns and 0.5 µs);
  they do not measure drift within a ping.

## Propagation, reverberation and noise (milestone 12; closed 2026-11-25 as done as far as open literature allows)

Source: `tests/python/test_propagation.py` (needs Bellhop, an external GPL-3 program run
as a separate process), `test_reverberation.py`, `test_noise.py`. CPU.

| Check | Result | Tolerance asked |
| --- | --- | --- |
| Image-source provider against Bellhop, Pekeris waveguide (100 m, 1600 m/s bottom), 1 kHz: coherent transmission loss, 0.1–3 km | 0.06 dB median, 0.4 dB worst | "within stated tolerances": 0.3 dB median, 1 dB worst |
| Same, incoherent transmission loss, 1 and 8 kHz | 0.1 dB median, 0.7 dB worst | 1 dB |
| Same, delays of the first four arrivals | within 2 µs | 2 µs |
| Bellhop provider lookup between grid nodes against a direct Bellhop run, 8 kHz | delays within 20 µs | 20 µs |
| Echo of a target at 1 km through the `eigenray` tier against the `image_source` tier | envelope correlation above 0.9, energy within 1 dB | — |
| Bottom reverberation level against time, Lambert seabed, against the analytic prediction | within 2 dB in every range bin, mean within 1 dB | 2 dB |
| Scattering-function reverberation level against the same analytic prediction (6 pings averaged) | within 2 dB in every range bin, mean within 1 dB | 2 dB |
| Scattering-function against point-scatterer reverberation, same seabed | within 2 dB in every range block | — |
| Coherence of generated reverberation between hydrophones 1 and 2 spacings apart | J0(kd) within 0.1 | — |
| Surface reverberation level, Chapman–Harris at 8 m/s, against S(θ) × area / r⁴ (`test_surface.py`) | within 2 dB in every range bin | — |
| Chapman–Harris formula against its second published form (wind in m/s, constant 107) | within 0.3 dB | — |
| Reverberation envelope statistics | Rayleigh: mean within 3%, scintillation index 1 ± 0.25 | — |
| Clutter with patch texture (shape 1) | scintillation index 2.0–2.6 against 1.2 without | K-distributed "can be made" |
| Generated ambient noise against the requested spectrum, 0.5–30 kHz | within 1 dB | — |
| Coherence between hydrophones in isotropic noise against sin(kd)/(kd) | within 0.12 | — |

- Bellhop writes bounce phases for the opposite time convention; the reader conjugates
  them. Before that the coherent comparison was off by 4 dB median. **(Amended in D-272,
  `claude/post-d267-audit-fixes`:** Bellhop's `.arr` phase was already in `exp(+i omega t)`
  (`+Phi > 0`); it was `rayleigh_reflection` that returned J&R's `exp(-i omega t)` `-Phi`
  un-conjugated, so D-36 conjugated `bellhop.py` backwards to match it. Against exact 3-D
  Pekeris normal modes, `exp_plus_iwt` (`+Phi` / `+1j`, now the default) gives `0.59 dB`
  median error vs `4.44 dB` median under `legacy_d36`; `PHYSICS_NOTES.md` Sec. 34.)
- The Munk-profile test checks Bellhop's own output for sound-channel behaviour. No
  provider of ours claims a refracting profile except the Bellhop one, so there is nothing
  independent to compare there.
- Range-dependent bathymetry (`OceanEnvironment(bathymetry=...)`, passed to Bellhop as a
  bathymetry file): a ridge rising from 200 m to 60 m at 4 km leaves the loss unchanged
  before it (within 0.3 dB), gives no arrivals inside it, and adds more than 1.5 dB behind
  it at 8 kHz (measured 2 to 10 dB). The model is 2-D: one depth profile on every bearing.
  Reverberation still assumes a flat boundary, so there is no ridge echo yet.
- Not done: bubble absorption and a high-frequency surface model (Chapman–Harris is a
  400–6400 Hz fit), a Jackson-type bottom model, volume scattering, time spreading, the
  RAM cross-check. TR 0702 has no fully specified worked example to
  reproduce (`PHYSICS_NOTES.md` section 9).
- **Since then** (the two sentences above on the flat boundary and on what is not done are
  the state of 2026-11-16 and are kept as the record of it; what each decision measured is
  in `DECISIONS.md` and the sections named): reverberation over relief, opt-in on a
  `geometry: bistatic` item, so a ridge now returns an echo (D-73; `test_reverb_relief.py`);
  bubble loss per surface bounce (D-68; `apl_1994` adopted, D-123); a high-frequency surface
  model, the bubble-layer model for 12–70 kHz (D-87, D-132); a rough fluid-sediment bottom
  from the open literature, which is not the published Jackson model (D-63, D-66, D-86,
  D-132); volume layers ("Time spreading of bounce paths and volume layers" below); time
  spreading (D-62 and later); the cross-check against PyRAM (D-149; "Rays against normal
  modes at 8 kHz" below).
- The ambient-noise coefficients (four-term fit to the Wenz curves) were checked against
  two independent copies of the formulas, not against the original book.

## Rays against normal modes at 8 kHz

Source: `tests/python/test_kraken_crosscheck.py`. Bellhop and KRAKEN, both run as separate
programs. Isovelocity 100 m of water over a fluid bottom (1600 m/s, 1.8 g/cm³, 0.5 dB/λ),
source at 30 m, receiver at 50 m, 8 kHz, 1 to 10 km. Incoherent transmission loss (arrivals
summed in power against modes summed in power; the coherent field at 8 kHz changes over
centimetres and is not a useful comparison).

| Check | Result |
| --- | --- |
| Rays minus modes, 1–10 km | at most 0.21 dB |
| Rays minus modes, 2–10 km | below 0.1 dB (−0.01 dB at 10 km, where the loss is 66.2 dB) |
| Eigenray provider with 80 arrivals kept, against modes | within 0.5 dB at every range |
| Eigenray provider with 8 arrivals kept, at 10 km | 4.9 dB too much loss one way |

"Rays" in the first two rows are Bellhop's own arrivals (`run_bellhop`), not our eigenray
provider; 0.21 dB is the value measured when this was written, and no test asserts it:
`test_incoherent_loss_of_rays_and_modes_agree` bounds the difference at 0.5 dB over 1 to
10 km and 0.1 dB from 2 km. Our provider is the third row, held by
`test_arrival_cap_of_the_provider` (80 arrivals within 0.5 dB at every range).

- **A fault this check found.** The long-range scenarios first shipped with 8 arrivals per
  leg. That keeps the strongest paths, so the peak of the compressed echo was right, but
  it dropped two thirds of the one-way energy at 10 km, and with it most of the
  reverberation. The scenarios now keep 24 to 80 arrivals (D-39) and the table below was
  re-measured.
- RAM (parabolic equation) was not run when this section was written. It has been since
  (D-149): `tests/python/test_ram_crosscheck.py` compares the eigenray tier's coherent
  transmission loss with PyRAM 1.3.0 (a test oracle only) in a Pekeris waveguide and an
  upslope wedge at 6, 8 and 10 kHz, in 500 m range windows from 0.5 to 5 km. Measured, as its
  docstring records (2026-11-21): the largest window difference 1.42 dB (Pekeris, 6 kHz,
  82 m), the mean over the windows of one depth at most 0.44 dB in magnitude (Pekeris, 8 kHz,
  50 m); bounds 3 dB and 1 dB (ours). Point by point the two do not compare (in large part
  because before D-272 `bellhop.py` carried D-36's inverted `-Phi` sub-critical phase,
  accounting for the `4.6 to 4.8 dB` median point difference noted in `test_ram_crosscheck.py`).
  The test skips without PyRAM and Bellhop; the GPU job installs both.

## Long-range scenarios at the eigenray tier

Source: `tests/python/test_long_range.py`, scenarios `flank_target_{1,5,10}km` and
`flank_trial_{100,1000,2000}m`. Bellhop arrivals (16 to 80 per leg, so up to 6400 two-way
paths per target), isovelocity water over a flat fluid bottom (1600 m/s, 1.8 g/cm³,
0.5 dB/λ), flat sea surface, Ainslie–McColm absorption at 12 °C, ambient noise with
isotropic-field coherence across the array, +10 dB target, one ping, conventional
beamforming. All add bottom reverberation by the scattering-function method
(Lambert, −27 dB). Output SNR is the peak of the
compressed echo over the mean background on the same beam. "Spherical estimate" is the
sonar-equation tool with the same source, noise and target, noise only. CPU.

| Scenario | Water depth | Output SNR | Same, without reverberation | Spherical estimate | Difference |
| --- | --- | --- | --- | --- | --- |
| `flank_32`, 200 dB source, 1 s LFM, noise 45 dB: 1 km | 100 m | 28.1 dB | 57.9 dB | 58.8 dB | −30.7 dB |
| 5 km | 100 m | 24.1 dB | 29.6 dB | 25.7 dB | −1.6 dB |
| 10 km | 100 m | 18.6 dB | 18.1 dB | 7.2 dB | +11.4 dB |
| `flank_8`, 190 dB source, 0.5 s LFM, noise 38 dB: 100 m | 30 m | 53.6 dB | 83.1 dB | 86.9 dB | −33.3 dB |
| 1 km | 30 m | 26.2 dB | 39.3 dB | 36.6 dB | −10.4 dB |
| 2 km | 30 m | 21.6 dB | 22.1 dB | 13.1 dB | +8.5 dB |

- At long range the shallow-water duct keeps more energy than spherical spreading
  assumes, so the noise-only estimate is pessimistic there by about 10 dB in this
  environment. At short range multipath interference can cost a few dB (−3.8 dB at 100 m
  without reverberation).
- The Flank trial in 30 m of water is reverberation-limited at 100 m and 1 km (30 and
  13 dB below the figure without reverberation) and noise-limited at 2 km.
- With this seabed and source the flank array is reverberation-limited at 1 km (30 dB
  below the noise-only figure), about evenly limited at 5 km (reverberation costs 5.5 dB)
  and noise-limited at 10 km (the 0.5 dB change there is within one noise draw). The
  balance depends directly on the assumed −27 dB Lambert parameter and 45 dB noise level,
  neither measured.
- The SNR here is a peak. Multipath spreads the echo over tens of milliseconds, so the
  energy gain of the duct is larger than the peak gain shown.
- **Sensitivity to the sea surface** (flank scenarios, 5 m/s wind, not shipped as
  scenarios). Adding Chapman–Harris surface reverberation: 26.4, 22.7 and 19.4 dB at 1, 5
  and 10 km (a loss of 1.7 and 1.4 dB at 1 and 5 km; +0.8 dB at 10 km, within a noise
  draw). Adding the rough-surface reflection loss as well: 36.4, 28.3 and 18.4 dB. The
  SNR *rises* at 1 and 5 km because the coherent-loss model strips surface-bounce paths,
  and those carry most of the reverberation while the target's direct path is untouched.
  That model overstates the loss (D-38), so this is a bound on the effect, not an estimate.
- **This is not a detection-range prediction.** The shipped scenarios have bottom
  reverberation only, with a projector taken as omnidirectional, and no
  surface roughness loss, no platform self-noise, one noise draw, and an idealised flat
  bottom. The plan's own caveat applies: each of those can move the result by 10 dB.
- The SNR is the peak within 60 ms after the first arrival over the mean noise power on
  the same beam. Multipath spreads the echo, so its energy is higher than its peak shows.

## 3D near-field imaging of a buried object

Source: `tests/python/test_volume.py`. CPU. A `subbottom` sonar (20 kHz, 20 kHz
bandwidth, one projector, four receivers) rastered over a 1.8 m square at 7.5 cm steps
(625 pings), 1.5 m above the seabed. Water 1500 m/s, sediment 1700 m/s. A 0.5 m cylinder
(a line of scatterers on its axis) buried 0.30 m. Navigation is the truth. The volume is
built as horizontal layers at 5 mm depth steps.

| Quantity | Refraction on | Refraction off |
| --- | --- | --- |
| Depth of the brightest voxel | 0.300 m | 0.265 m |
| Error against the true 0.30 m | 0.000 m | −0.035 m (predicted at nadir: −0.035 m) |
| Peak level | reference | −0.75 dB |
| Level in the depth slice at the true depth | reference | −15.0 dB |

- "Defocuses with refraction off": mostly it is misplaced. The peak drops by only
  0.75 dB because this aperture subtends at most about 27° at the object, so the delay
  error is nearly the same for every ping and reads as a depth shift. A wider aperture
  or a larger sound-speed contrast would blur it more.
- The travel-time routine matches a brute-force least-time search to 1e-10 and satisfies
  Snell's law at the crossing point to 1e-7.
- Not modelled: transmission loss and attenuation in the sediment, a rough or sloping
  interface, shear waves, and the cylinder's own scattering (it is a line of points).
- Multi-layer GeoTIFF output of the volume is not written yet.

## Motion estimation

Source: `tests/python/test_motion.py`. CPU. Scenario: `sas_auv` at 200 kHz (wavelength
7.5 mm), 40 pings at 0.24 m (so 4 of 16 phase centres overlap between pings), 15 m
altitude, speckle seafloor of 25 scatterers/m² plus one bright point, short Gaussian
pulse. True trajectory: smooth random sway of 10 mm RMS (39 mm peak, five wavelengths)
and heave of 4 mm RMS. Navigation reports a straight level line; the DVL altitude has
1 mm noise. 1248 delay measurements, none rejected.

| Quantity | Result | Stated bound |
| --- | --- | --- |
| Sway error, RMS | 0.099 mm = λ/76 (0.109 before D-164) | λ/20 |
| Heave error, RMS | 0.324 mm = λ/23 (0.328 before D-164) | λ/4 |
| Sway error after the coarse pass only | 0.295 mm | — |
| Point-response peak, navigation only, against the true-motion image | −10.01 dB | — |
| Point-response peak, after motion estimation | +0.03 dB | within 1 dB |

- Sway and heave rows re-measured after D-164 (ping 0's height free); the other rows are from before D-164.
- Seeds 1-8 all inside both bounds after D-164; worst sway 0.24 mm (seed 2, from 0.87).
- Both Ceres passes converged (8 and 7 iterations).
- Heave is the weaker estimate, as expected: grazing angles here span only 17° to 27°, so
  the delays say much more about sway than heave, and the DVL term carries the altitude.
- Solver checks on synthetic delays: exact delays are inverted to 10 µm; with twelve
  20 µs outliers the Huber loss keeps sway inside a wavelength (3.8 mm) where the squared
  loss gives 198 mm; correlation weighting cuts the error by more than 3× when a fifth of
  the measurements are poor.
- Not measured: image contrast loss (only the point-response peak), behaviour with
  attitude errors, and anything on real data.

## SAS on an extended scene with unknown motion (`wreck_sas`)

Free field, as every shipped SAS scene but `sas_auv_multipath` ("SAS with known navigation").

Source: scenario `wreck_sas`; `tests/python/test_scene_objects.py` (the end-to-end test
runs only where there is a CUDA device; the figures below are from a CPU run of the same
steps). A 3 × 1 × 1 m box on a seafloor of 7500 Lambert scatterers, 80 pings at 0.24 m,
15 m altitude, sway 10 mm RMS (27 mm peak, 3.6 wavelengths) and heave 4 mm RMS that
navigation does not report. Chain: simulate, pulse compress, displaced-phase-centre
motion estimation, backprojection at 2.5 cm.

![wreck_sas with navigation only, estimated motion and true motion](figures/wreck_sas.png)

| Quantity | Navigation only | Estimated motion | True motion |
| --- | --- | --- | --- |
| Sway error, RMS | 1.34 λ | 0.053 λ | — |
| Heave error, RMS | — | 0.044 λ | — |
| Image sharpness (Σ I² · N / (Σ I)²) | 60 | 220 | 225 |
| Seafloor over shadow behind the box | 13.7 dB | 14.7 dB | 14.8 dB |
| Box face over seafloor | 20.4 dB | 20.3 dB | 20.2 dB |

- Sway, heave and sharpness are from the regenerated gallery (`docs/figures/gallery.json`, L4,
  job 6b05051fc97b8ed4fcd725d4, equal to rounding in the D-178 regeneration, job
  6b054768c97b8ed4fcd78015, and in D-253's, job 6b0947c46c5d61fff188c465; 13,555 scatterers since D-171); the other rows, the navigation-only
  sway and the timings below are from the earlier CPU run of the 7500-scatterer scene.
- With the estimated track the image is within 3% of the true-motion sharpness; with
  navigation alone it is 3.7 times less sharp. The shadow contrast barely depends on
  focus because the shadow is much larger than the blur.
- The bright band at 40.6 to 41 m is the box's top and near face laid over towards the
  sonar (it is 1 m above the image plane), and it smears along track for the same reason.
- The seafloor is 25 scatterers per square metre, far fewer than one per resolution cell,
  so it shows as separate points, not developed speckle. Synthesis took 245 s on four CPU
  cores; motion estimation 1 s (2528 delay measurements).

## Kernel accuracy

Source: `tests/python/test_backproject.py`.

| Check | Result | Requirement |
| --- | --- | --- |
| Carrier phase error, 32-element flank array, 10 kHz, targets 0.2–10 km, platform moving and yawing | below 0.05° | below 1° |
| Carrier phase error, 128-element probe, 5 MHz, 0.75–3 m, both mux halves | below 0.05° | below 1° |
| Kernel against independent float64 reference, nearest / linear | 2e-5 relative | — |
| Kernel against independent float64 reference, sinc | 2e-4 relative | — |
| Same with a platform moving at 3 m/s, weights on | 2e-4 relative | — |

The phase errors are the worst case over random targets, against long-double arithmetic.
The tests assert 0.05°; the requirement is 1°.

## Conditioning, pulse compression and post-processing

Source: `tests/python/test_conditioning.py`. CPU.

| Check | Measured | Against |
| --- | --- | --- |
| LFM compression gain, B = 4 kHz, T = 0.25 s | 29.99 dB | 10·log10(BT) = 30.00 dB |
| LFM compression gain, B = 4 kHz, T = 0.05 s | 23.00 dB | 23.01 dB |
| LFM compression gain, B = 15 kHz, T = 0.02 s | 24.76 dB | 24.77 dB |
| Unweighted LFM peak sidelobe | −13.3 dB ± 1 | −13.3 dB (sinc) |
| Hamming-weighted replica peak sidelobe | below −30 dB | — |
| Whitening (Eq. 9): in-band spread of a 12 dB tilt + 6 dB ripple, after | below 1 dB | flat |
| Median TVG (Eq. 10): intensity spread over a 30 dB decay, after | below 1 dB | flat |
| Median TVG with a 60 dB target on 6 of 64 channels: change in gain | below 3 dB | a mean-based gain would notch by more than 40 dB |
| DRC (Eq. 11–12): output median for targets 0.1, 0.2, 0.5 | within 0.001 | the target |
| Calibration: residual after removing injected gain, phase, delay | below 1e-4 | exact |
| Doppler bank, 1 s LFM, target closing at 6 m/s | 6 m/s ± 1 (1 m/s grid) | truth; the zero-Doppler replica loses more than half the peak |

The compression gain is the output SNR over the input SNR measured in the signal band.

## Ray culling

Source: `tests/python/test_culling.py::test_report_cpu_speedup`. **CPU backend, 4 cores.**
Stripmap geometry: `sas_auv`, 200 pings over 64 m of track, 16 receivers each, image
400 × 240 points, linear interpolation, field of view 1.5 × FWHM. Best of three runs.
Without culling: 1.78 s.

| Block size b | Speedup | (ping, block) pairs kept |
| --- | --- | --- |
| 4 | 1.60× | 19% |
| 8 | 1.68× | 21% |
| 16 | 1.62× | 25% |
| 32 | 1.61× | 33% |

- The image with culling on is bit-identical to the image without it, in every test.
- The paper reports "a factor of two" for its GPU implementation on its own data. These
  figures are CPU and a different geometry, so they are not a like-for-like comparison.
  The gain depends on how much of the image each ping can see: a 15 m collection where
  each ping covered most of the image gave only 1.1×.
- These CPU figures predate the kernel's float32 pre-test. With it, the same unculled
  run takes 1.11 s and culling adds about 1.1×. GPU figures are in "Performance".

## Simulator

Source: `tests/python/test_sim.py`.

| Check | Result |
| --- | --- |
| Echo delay, Gaussian pulse, three probes | within 0.01 carrier period |
| Echo amplitude (spreading, absorption, both directivities) | within 0.5% |
| Echo delay, LFM by matched filter, four sonars | within 0.02 / bandwidth |
| Flank echo level at 1 km against SL − 2TL + TS + sensitivity | within 0.7 dB (absorption varies across the sweep) |
| Time-domain synthesis against frequency-domain oracle | 5e-3 relative (Gaussian truncation) |
| Arrival time with a 30 m/s receiver | within 0.2 µs of the implicit solution |
| Doppler shift, 5 m/s closing target, 8 kHz | within 0.2% of 53.5 Hz |

## MINSAS-class SAS: resolution on a simulated point target

Free field, as every shipped SAS scene but `sas_auv_multipath` ("SAS with known navigation").

Source: `tests/python/test_minsas_resolution.py`; survey geometry (12 m altitude, 45 to 50 m
ground range, 64 pings), `sas_minsas120`.

| Quantity | Design | Measured |
| --- | --- | --- |
| Along-track width, −3 dB | 2.1 cm (half the 4.2 cm projector) | 2.0 cm |
| Ground-range width, unweighted | 1.9 cm (c / 2B, 40 kHz, on the ground at 15 degrees) | 1.9 cm |
| Ground-range width, Hamming replica | — | 2.6 cm |
| Range sidelobes beyond 10 cm, unweighted / Hamming | — | −26 dB / −41 dB |
| Along-track sidelobes beyond 5 cm, default aperture / 1.6 beamwidths weighted | — | −23 dB / −36 dB |
| Along-track ghosts at 0.4 m per ping / 0.544 m per ping (half the array) | — | −15 dB / −36 dB |
| Along-track ambiguity (grating lobe of the receive phase centres): 32 elements at 3.4 cm / the shipped 48 at 2.27 cm | — | −42 dB, 6.9 m away at 51 m / −47 to −54 dB, 10.3 m away |

Kraken's sheet for the MINSAS 120 gives 3.3 cm × 3.0 cm, or 2.1 cm × 1.9 cm post-processed;
the simulated sonar is set to the finer figure. This is a simulation of a design, not a
measurement of that product.

## Flank array: frequency and source level for 12 km

Source: `tools/flank_range_study.py`, `docs/design/flank_range_study.json`, checked against
the sonar equation in `tests/python/test_design.py`. Target +25 dB (a placeholder), 1 s
pulse, wind 5 m/s, spherical spreading plus absorption, and 15.8 dB in one row at the
beamformer output: what the chain's detector needs of one row on `flank_face_1x32` for a
detection probability of 0.5 on one ping (17.4 dB for 0.9; `DECISIONS.md` D-117, D-134).
Source levels are RMS.

| Array | Best frequency | Source level | Acoustic power, omnidirectional |
| --- | --- | --- | --- |
| 8 hydrophones | 4.2 kHz | 204 dB | 2060 W |
| 16 | 4.2 kHz | 201 dB | 1030 W |
| 32 | 4.2 kHz | 198 dB | 515 W |
| 64 | 4.2 kHz | 195 dB | 257 W |
| the present 8 at 27.5 kHz | — | 322 dB (not possible); 190 dB reaches 2.7 km | — |

Until D-117 this table was computed for a typed 13 dB and read 3 dB lower in every row
(201, 198, 195, 192 dB; 319 dB and 2.8 km for the present array). The shipped design
(32 hydrophones, 197 dB) was sized on that table plus 2 dB; against the detector's need it
is 1.1 dB short with one row ("The 12 km margins with the detector's threshold" and
"Six fixes after the first whole-suite run", below). The table was regenerated after the
detector's tests were recounted (D-134): 15.6 dB became 15.8 dB and each power rose by 3 %.

Bellhop for 100 m of isovelocity water over sand gives 14 dB less loss each way at 4 kHz
(70.4 dB against 84.6 dB including absorption): there, noise alone would ask for only
172.5 dB with 16 hydrophones, and reverberation decides. Simulated outcomes in five oceans are in
`SCENARIOS.md`.

## CPU speed after the synthesis kernel rework

Four cores of an x86_64 container, nothing else running; the same scenarios before and
after `DECISIONS.md` D-51. "Before" for the whole scenarios was measured with other jobs
sharing the machine, so only the synthesis line is a like-for-like comparison.

| What | Before | After |
| --- | --- | --- |
| Synthesis, `fls_120k_transit`, one ping (1691 scatterers, 128 channels, 10 ms pulse) | 7.95 s | 1.40 s (5.7×) |
| The same on one thread / four threads | — | 12.3 s / 3.1 s before the phasor recurrence: 4.0× from threads |
| `fls_120k_transit`, 10 pings, whole scenario | 512 s (shared) | 77 s |
| `fls_170k_transit` | 1090 s (shared) | 198 s |
| `fls_330k_transit` | 885 s (shared) | 169 s |
| `fls_120k_cluttered_seabed` | 279 s (shared) | 54 s |
| `flank_patrol`, synthesis per ping (real samples at 64 kHz, 1 s pulse, multipath) | not separated | 91 s of about 100 s |

Simulator accuracy tests (delays, amplitudes, Doppler, the frequency-domain oracle;
`test_sim.py`) pass unchanged. The kernel is shared with the CUDA build.

## Simulation and imaging on a GPU against four CPU cores

Whole gallery scenarios (simulate, image, detect, track), same code, `--backend cuda` on an
NVIDIA L4 against `--backend host` on four x86_64 cores. Numbers reported by the two runs
agree to the digits printed (speckle contrast 1.2115 on both; the same 57 tracks and
classes under the rough sea).

| Scenario | Scatterers | CPU, four cores | L4 | What limits the GPU run |
| --- | --- | --- | --- | --- |
| `sas_minsas_speckle` | 445,567 | 818 s | 96 s | synthesis is on the device; path geometry per ping is NumPy |
| `sas_minsas_boulder_field` | 27,620 | 98 s | 18 s | |
| `fls_120k_rough_surface` | 77,106 | 140 s | 33 s | |
| `fls_120k_transit` | 1,691 | 77 s | 49 s | boundary reverberation is generated on the CPU |
| `fls_120k_cluttered_seabed` | 7,882 | 54 s | 39 s | the same |

The more of a scene is explicit scatterers, the more the GPU gives. Scenes whose
background is statistical reverberation are held back by its CPU generator.

This table is from the earlier pair of runs. The gallery was run again on an L4 at commit
`4530dc4`, a later tree; `docs/figures/gallery.json` is from that run and gives 95, 18,
18, 11 and 7 s for these five scenarios, in the table's order. The CPU column was not
measured again on that tree, and the rough sea now gives 56 tracks, not 57.

## Long-range live chain

Source: `tests/python/test_live.py`, `tools/sonar_live.py --scenario flank_far_mover`.

| Quantity | Result |
| --- | --- |
| Processing per ping, 32 channels × 50,134 complex samples, backprojection kernel, four CPU cores | 0.55 s |
| The same with the NumPy far-field beamformer | 6.1 s |
| Tracks at the last of six pings, both beamformers | 1 mover (the ship, −5.8 and −6.0 m/s against −6) with 4 multipath tracks attached |
| Replay of the chain's own recording | same track identities and classes, positions equal to 1e-6 m |
| Four boards with offsets over 100 µs, synchronised on the shared reference | residual under 1 µs; target at 600 m found within 1.5 m and 1 degree; without the stage the peak is under half as high |
| Standing target seen from an ownship making 1.5 m/s, pose from navigation datagrams | classified static, under 0.6 m/s; without navigation it carries ownship's 1.5 m/s |

## The live chain in C++ against the Python chain

Source: `tests/python/test_live_cpp.py`, `tests/cpp/test_live.cpp`; the 12 km rows are the
`flank_12km` scenario (32 hydrophones, 22,934 complex samples a ping at 8 kHz, Bellhop
multipath, reverberation, noise) through `configs/deploy/flank_vehicle.yaml` on four CPU
cores.

| Quantity | Result |
| --- | --- |
| Clusters, tracker state and history, classes (mover, static, line, multipath) on the same detections | equal to 1e-8 |
| Whole reports on six simulated pings | same detections within 0.05 m and 0.05°, same track identities, classes and parents |
| Board synchronisation, four boards | offsets equal to the Python stage's within 0.05 µs; the target focuses, and does not without it |
| Stream assembler on the emulated board's blocks | same pings, sample for sample; a lost block drops its ping in both |
| `flank_12km`, six pings: detections per ping, track classes and ranges | identical in both chains (5, 7, 10, 11, 14, 7 detections; ten tracks) |
| `flank_12km`, processing per ping | C++ 0.42–0.51 s, Python 0.51–0.55 s (the kernels are shared; the ping interval is 19.9 s) |
| The standalone program over UDP with navigation datagrams | all pings assembled, ownship position from navigation, mover and static tracks |
| `sonar_live --listen`: an untriggered stream of real samples over UDP, two noise sources | every stretch recorded; both sources within 0.6° in at least 80% of frames |
| The Holoscan application of C++ operators (`sonar_live_holoscan`, Holoscan 4.6.0, on an L4) against the standalone program on a replay | reports identical field for field (processing time aside); the recorder's copy equals the raw input |
| The Holoscan application fed by the emulated board over UDP with navigation | all pings, ownship position from navigation, mover and static tracks |
| Sensor Bridge 2.7.0 built natively against Holoscan 4.6.0 on an L4 (`tools/build_hsb.sh`) | builds (272 targets, about 7.5 minutes) and imports, receiver operator and emulator included |
| Frames-to-pings operator inside Holoscan behind a stand-in for Sensor Bridge's receiver, six pings as 502 frames of 153,728 bytes | reports equal to the direct chain's (processing time aside); no frame lost; with one frame withheld exactly one ping is dropped |
| Loopback through Sensor Bridge's emulator and `LinuxReceiverOp` | with the stock emulator: not run, its raw socket is refused in Hugging Face containers ("Failed to create socket: Operation not permitted"). With the opt-in UDP-socket patch it runs; see "Sensor Bridge loopback" below; the loopback test has passed at real time since D-153 |

## Bearings by sparse Bayesian learning

Source: `tests/python/test_doa.py`, `tests/cpp/test_live.cpp`. `flank_long_range`: 32
hydrophones at half a wavelength, 4–6 kHz, conventional beam 3.2° wide at broadside.
Simulated echoes and simulated noise sources; no real data.

| Quantity | Result |
| --- | --- |
| Two echoes of one ping at one range, 1.8°, 2.0° and 2.5° apart (at −10°, +3° and +21°) | both found within 0.4°; the conventional spectrum of the same snapshots has one maximum between them |
| An echo 15 dB below another two beamwidths away | found within 0.5°; with the strong echo alone, nothing is reported at the sidelobe |
| Noise only | no bearing above a 12 dB threshold |
| Chain with `doa: sbl` on the two-echo ping | two detections at the echoes' bearings where `doa: map` gives one |
| Passive, two noise sources 2.8° apart (−20° and −17.2°, the second 3 dB down), 4 s of data | both within 0.6° in at least 80% of frames; the conventional bearing-time record has one lobe over the pair |
| Passive, sources at −20° and +15° through the standalone program | both within 0.6° in at least 80% of frames |
| Passive, one source 10 dB below the noise at each hydrophone | found in at least 90% of frames, median bearing within 0.3°; its power comes back within 20% and the noise level within 10%, in the samples' units |
| Time for one active range gate (two-echo ping, 0.25° grid over ±40°) | 45 ms |
| Time for one passive frame of 208 ms of data (0.5° grid) | about 170 ms |
| `flank_12km`, `doa: sbl`: bearings of the last ping's detections on the ship (0.0° to 0.54° of bearing wide) | spread 0.32°, against 1.09° from the map |
| `flank_12km`, `doa: sbl`: processing per ping, four CPU cores here | 0.84–1.57 s with the kernels of `sbl_kernel.hpp` (one triangular solve per bearing); 1.7–3.9 s with the Eigen reference (a full solve), same bearings to 0.001°; 3–7.7 s before the iteration cap was lowered from 60 to 20, bearings unchanged to 0.02° |
| The kernels against the Eigen reference (`test_kernel_path_gives_the_eigen_paths_answer`) | same iteration count, spectrum to 1e-5, peaks to 1e-6°, on active gates and multi-snapshot passive frames |

### On a GPU (L4, Hugging Face Job, CUDA 12.6)

Source: `tools/live_benchmark.py` on the six `flank_12km` pings; `tests/python/test_doa.py`.
The whole suite on that machine, CUDA build with the Holoscan C++ operators: 437 passed,
46 skipped (Bellhop, KRAKEN, Ceres, PICMUS data and the ultrasound reference were not
installed in that job), C++ suites all passed.
The host rows are that machine's CPU (faster than the four cores used above).

| Chain per ping (median of pings 2–6) | Host | CUDA |
| --- | --- | --- |
| `doa: map` | 0.303 s | 0.018 s |
| `doa: sbl` | 1.21 s | 0.48 s |

Detections of the last ping agree between host and CUDA in both modes (range within 0.5 m,
bearing within 0.02°), and the CUDA solver gives the host kernels' spectrum, peaks and
iteration count on an active gate and on passive frames. One gate on the device takes
69 ms including building its frame. SBL gains 2.5 times, not the map's 17: each
iteration is three small kernel launches plus host work (the noise estimate, the choice
of bearings in play), and one frequency's 32 × 32 factorisation is serial in one thread.

### Track classes against the simulated truth (`flank_12km`, last ping)

Source: `tools/flank_truth_check.py`. Truth: the ship's direct echo is at 12,000 m; a
track within 15 m of that should be a mover, a track further out is a later bottom- and
surface-bounce arrival and should be multipath. The ship spans −6 to +114 m along track.

| | `doa: map` | `doa: sbl` |
| --- | --- | --- |
| Tracks | 10 | 9 |
| Class right | 8 | 7 |
| What is wrong | one direct-range track called static (a young track, −1.6 m/s); one late arrival left "uncertain" and used as the parent of four others | two tracks 9 and 14 m behind the direct echo called multipath of it (they may be the second- and third-order bounces, 7 and 15 m of excess path by geometry: the 15 m line is not sharp) |
| Multipath tracks attached to a direct-range track | 1 of 5 | 8 of 8 |
| Tracks whose along-track position is on the ship | 6 of 10 | 9 of 9 (one 1.3 m past the bow) |

So neither mode is wrong about what is moving; SBL places the arrivals on the ship in
bearing and gives one source with its echoes, where the map gives three movers and a
second group hanging off a mis-estimated track.

Limits: SBL does not separate arrivals in range, only in bearing at a range the detector
found; a line array's bearing is a cone, so a bottom-bounce arrival at a steep angle
appears at a shifted bearing.

## Time spreading of bounce paths and volume layers (SST TR 0702 Sec. 12 and 6.5)

Source: `tests/python/test_timespread.py`, `tools/timespread_study.py`,
`tests/python/test_reverberation.py`. The model and what it substitutes for the
unavailable TR 9407 are in `DECISIONS.md` D-62.

| Quantity | Result |
| --- | --- |
| Coherent part of a surface-bounce ray | the Rayleigh-parameter factor, to 1e-12 |
| Coherent plus incoherent intensity, mean of 400 realisations | the flat-boundary intensity within 6% |
| Mean excess delay of the incoherent part, bounce in mid-path | mss × half the one-way time (TR 0702's rule), within 8% over 300 realisations |
| The same, bounce near the source | mss × twice the short leg, within 10% of the rule |
| Correlation of the tap amplitudes at the lag where the model says 1/e | 0.37 ± 0.08; under 0.12 at forty times that lag; unchanged for ever when nothing moves |
| Scatterers 0.6 m apart / 360 m apart | fade together / independently |
| A ping with and without time spreading | identical up to the first bounce arrival, different after it, and different again 30 s later |
| Volume layer (−70 dB re 1/m, 20 m thick) as a sheet: level against the sonar equation | within 2 dB in every range bin, mean within 1 dB |

One target at 1 km in 100 m of water, flank array at 8 kHz, wind 6 m/s (rms height
0.19 m, mean-square slope 0.034, rms vertical speed 0.39 m/s), 40 pings 15 s apart, one
hydrophone after pulse compression, relative to a flat surface:

| | Energy of all bounce arrivals | Strongest bounce peak | Its scintillation index | Energy 5 to 12 ms after it |
| --- | --- | --- | --- | --- |
| Coherent loss only (the simulator before) | −6.7 dB | −56 dB | 0 | −61 dB |
| Time spreading | +0.8 dB | −6.4 dB | 0.71 | +5.6 dB |

These numbers were produced when `multi_bounce` defaulted to `sum`. Since D-82 the default
is `convolve`, which changes paths with two or more rough bounces (single-bounce rays are
bit-identical); the table was not re-measured.

So the earlier model removed the surface-bounce arrivals almost entirely at this
frequency and sea state; with time spreading their energy is kept, arrives spread over
milliseconds and fades from ping to ping. The direct echo is unchanged (within 0.07 dB).
Not compared with measurements: the shape of the tail is a placeholder exponential.

## Bottom scattering from a rough fluid sediment (`sim/bottom.py`)

Source: `tests/python/test_bottom.py`. Derived here (D-63), not taken from a handbook.

| Check | Result |
| --- | --- |
| Pressure-release limit, backscatter and bistatic out of plane | 4 k⁴ sin²θᵢ sin²θₛ W to 1e-6 |
| Rigid limit, backscatter | 4 k⁴ (1 + cos²θ)² W to 1e-6 |
| No contrast / swapping incident and scattered directions | no scattering / same value to 1e-10 |
| Reflection coefficient: below the critical angle without loss, at normal incidence | magnitude 1; (Z − 1)/(Z + 1) |
| Volume term against a layer-by-layer sum over depth | equal to 1e-5; a fifth or less below the critical angle |
| Roughness term against frequency at a fixed angle | f^(4 − γ₂) to 1e-9 |
| Reverberation with the model against Lambert's law, bin by bin | the ratio of the two strengths at each bin's grazing angle, within 5% |

With the placeholder sand (illustrative values, not a measured sediment), backscattering
strength in dB at 5°, 10°, 20°, 30°, 45°, 60°:

| Frequency | 5° | 10° | 20° | 30° | 45° | 60° |
| --- | --- | --- | --- | --- | --- | --- |
| 30 kHz | −47.7 | −38.1 | −30.8 | −26.5 | −25.1 | −24.0 |
| 100 kHz | −46.0 | −36.4 | −29.4 | −26.0 | −24.7 | −23.3 |
| 300 kHz | −43.7 | −34.1 | −27.4 | −25.2 | −24.0 | −22.2 |

Lambert's law at −27 dB gives −48.2, −42.2, −36.3, −33.0, −30.0, −28.2 at the same angles:
the two differ by up to 6 dB in shape across a swath, which is the point of having the model.
These numbers describe the placeholder, not any seabed.

## SST-equivalence additions: what the next eight sections are

The eight sections from here to "Validation against TR 0702" were measured by the agents who
did each piece of work, on their own branches, on the CPU. Each section gives its command.
Three things apply to all of them:

- The full CPU suite and a GPU job on the merged tree were running, with no result
  reported, when this was written. Each agent ran its own test files and the neighbouring
  ones; the counts are given per section.
- Three things changed after these sections were first measured, and each is marked where
  it applies: the reverberation Doppler defect was fixed (D-80), sampled-pulse synthesis
  and the pairing of rays with a range rate moved into the C++ engine (D-81), and
  `time_spread.multi_bounce` now defaults to `convolve` (D-82).
- Several commands are one-off measurement scripts kept in the session's scratch
  directory, not in the repository. Where that is so the row says "one-off script" and
  names the test that asserts the same thing.
- Everything measured here is opt-in. Default outputs were checked bit-identical before
  and after on both engines (six scenario hashes for the scene work, 16 arrays for the
  reverberation work).

## Targets, specular shapes and sediment scatterers (`sim/targets.py`)

Source: `tests/python/test_scene_targets.py` (19 tests), `tests/python/test_scene_sediment.py`
(5 tests); the numbers were printed by a one-off script (`measure.py`, run with
`PYTHONPATH=python:tests/python`) and the same checks are asserted in those tests.
Decisions D-64, D-65. Formulas from arXiv:1805.06945 unless marked ours.

| Check | Result |
| --- | --- |
| Sphere strength | a²/4 at 20 random aspects, to 1e-12 dB |
| Exact rigid sphere (partial-wave series, ours) against a²/4 | within 0.63 dB for ka ≥ 10; 0.23 dB for ka ≥ 20; 1.3 dB for ka ≥ 5; 2.4 dB for ka ≥ 2 |
| Bistatic sphere glint | equal angles, coplanar, and the shortest path among 200,000 surface points |
| Cylinder broadside (a = 0.1 m, L = 1 m, 100 kHz, ka = 42) | 5.2289 dB against 10 log10(aL²/2λ) = 5.2288 dB |
| Cylinder nulls at kL sinθ = mπ | below 2e-3 of the peak |
| Cylinder pattern against eq. (6) | 0.3% at 45° from broadside (the largest of the first eight angles checked), 1.7% at 60°; same for resolved and unresolved |
| Glint line against eq. (1) by quadrature | amplitude and phase within the 1/ka stationary-phase error |
| Large-plate mirror (3 m plate, 1 m away, 160,000 points) | sum / image = 0.99993 + 0.0063i |
| FLS image of a 1.2 m cylinder at 6 m | peak at range 5.900 m (expected 5.900) and bearing −3.00° / +4.00° (expected −3 / +4); middle and far end more than 15 dB down |
| FLS glint level | −9.05 dB against −8.31 dB for a line mirror |
| SAS rail image of a 10 cm rod (`rail_cylinder_glint`) | line min/max 1.00 along the rod; off-rod / on-rod 0.002; line at y = 1.8704 m (expected 1.8706) |
| Same rod turned 20° | image maximum −67 dB relative to parallel |
| Sphere in `fls_glints_on_sediment` | image level within 0.5 dB of a²/4 against a 0 dB reference point |
| Sediment field, 108,000 scatterers, 9 grazing bins 4.7°–68° | per-bin difference from `bottom.backscattering_strength_db` between −0.06 and +0.10 dB (1σ 0.03–0.09 dB per bin); whole field +0.033 dB (1σ 0.013 dB) |
| Scatterer seabed against scattering-function reverberation, 12 range blocks | −1.16 to +0.35 dB, mean −0.25 dB |
| Per-ping amplitudes on both engines (`test_both_engines_get_the_per_ping_amplitudes`) | records agree to rtol 1e-5, free-field and image-source providers |
| Default scenes | sample hashes identical before and after for six scenarios on both engines |

- The 0.7 dB shortfall of the FLS glint level is explained, not measured: an array focused
  at range d is slightly out of focus on the reflection from a line mirror, whose
  wavefront comes from 2d.
- The sediment test asserts each bin within 4 standard errors and 0.25 dB and the whole
  field within 0.06 dB; the observed whole-field value is 2.5σ on seed 0.
- The six hashed scenarios: `seafloor_objects_fls`, `rail_points`, `pool_wires_l12_5d`,
  `stripmap_points`, `fls_120k_rough_surface`, `rail_objects`. `flank_far_mover` needs
  Bellhop and did not run. `fls_120k_rough_surface` gives different hashes on the C++ and
  NumPy engines both before and after this change; the difference is older and has not
  been looked into (`STATUS.md`, open questions).
- Tests at the time: 24 new passed; 101 existing in the files around the change passed,
  3 skipped. The SAS rail test takes about 60 s.
- Not confirmed: eq. (6)'s phase (D-65). Not carried: a target response's curvature
  across the band; bounce paths use the direct path's aspect and angles (D-64).

## Bottom and surface models from the open literature (`sim/bottom.py`, `sim/surface.py`)

Source: `tools/boundary_models_study.py`, `tests/python/test_bottom_models.py`,
`tests/python/test_surface_models.py`. Decisions D-66, D-67, D-68.

Command: `PYTHONPATH=python python3 tools/boundary_models_study.py --frequency 10e3 30e3 100e3`

Placeholder sand (illustrative, not a seabed), 100 kHz, roughness term of the
backscattering strength in dB:

| Grazing | 2° | 5° | 10° | 20° | 45° | 75° | 85° | 90° |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `perturbation` (default) | −63.5 | −48.6 | −39.0 | −32.8 | −33.4 | −20.8 | −5.7 | diverges |
| `kirchhoff` | −40.1 | −40.1 | −39.9 | −39.2 | −35.2 | −20.6 | −5.5 | 3.6 |
| `small_slope` | −63.5 | −48.6 | −39.0 | −32.7 | −33.3 | −20.4 | −5.5 | 3.6 |
| `combined` | −55.2 | −46.7 | −38.8 | −32.8 | −33.3 | −19.9 | −3.5 | 3.0 |

- Composite correction for this placeholder: +8.3 dB at 2°, +1.9 dB at 5°, with a
  large-scale rms slope of 1.9°.
- Hemisphere energy, ∫σ dΩ / (|V|² sin θᵢ), placeholder sand at 30/100/300 kHz and
  20/40/70° incidence: 0.88–1.00 Kirchhoff, 0.87–1.03 small-slope, 0.81–1.03 combined.
  One-off script, not in the repository; the tests bound it at 0.75–1.06.
- Kirchhoff integral against direct quadrature: within 1e-3, and within 2e-3 of the
  closed form for γ₂ = 3.
- Our perturbation factor against Jackson's form as printed in arXiv:2009.12420: 1e-10.
  This is the only check of ours against a published form; the Kirchhoff, small-slope and
  composite expressions are our own derivations (D-66).

Named sediments (arXiv:1809.08459 Table 1, attributed there to TR 9407; attenuation at
20 kHz). As printed: medium sand 1845 kg/m³, 1767 m/s, 10.0 dB/m, 1.410e-4 m^(4−γ), 3.25,
−20.0 dB/m; very fine silt 1147, 1476, 1.4, 1.638e-5, 3.25, −28.6. Converted with our
assumed water reference of 1000 kg/m³ and 1500 m/s:

| Sediment | rho | nu | delta | w2 | gamma2 | sigma2 |
| --- | --- | --- | --- | --- | --- | --- |
| `medium_sand` | 1.845 | 1.178 | 0.01619 | 1.410e-4 | 3.25 | 0.00100 |
| `very_fine_silt` | 1.147 | 0.984 | 0.001893 | 1.638e-5 | 3.25 | 0.000986 |

Command: `PYTHONPATH=python python3 tools/boundary_models_study.py --frequency 20e3 100e3 --wind 10`

Total backscattering strength in dB (roughness plus volume):

| Sediment, frequency, model | 2° | 10° | 20° | 30° | 45° | 75° | 90° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `medium_sand`, 20 kHz, default | −64.0 | −38.1 | −30.0 | −26.5 | −25.5 | −16.7 | diverges |
| `medium_sand`, 20 kHz, `combined` | −50.1 | −37.1 | −29.9 | −26.9 | −25.4 | −14.6 | −1.7 |
| `medium_sand`, 100 kHz, default | −59.2 | −33.3 | −25.3 | −22.1 | −22.5 | −11.8 | diverges |
| `medium_sand`, 100 kHz, `combined` | −35.1 | −29.5 | −25.2 | −23.2 | −21.4 | −12.7 | −10.0 |
| `very_fine_silt`, 20 kHz, default (volume-dominated) | −53.2 | −36.1 | −32.0 | −30.0 | −28.4 | −26.9 | diverges |
| `very_fine_silt`, 100 kHz, `combined` | −53.2 | −36.1 | −31.9 | −30.0 | −28.4 | −26.6 | −10.8 |

Medium sand is rough enough for the composite split to matter: at 100 kHz the large-scale
rms slope is 8.9°, and the composite correction to the roughness term is +24 dB at 2° and
+4 dB at 10°. That low-angle level depends on `small_scale_kh = 0.5`, which is our choice.

Surface bubble loss per bounce, `hall_novarini`, 10 m/s wind, 10° grazing, against
`arlpy.uwa.bubble_surface_loss` (an optional comparison in the study tool only):

| Frequency | Ours (dB) | arlpy (dB) | Ratio |
| --- | --- | --- | --- |
| 10 kHz | 4.4 | 1.9 | 2.3× |
| 30 kHz | 21.6 | 4.9 | 4.4× |
| 100 kHz | 101.7 | 13.5 | 7.5× |

At 5 m/s the ratios are 1.2×, 2.4× and 4×. **The bubble law is weak above about 10 kHz**:
it grows too fast with frequency and is an upper estimate there, not a prediction. The
code warns above 10 kHz. No better-founded law could be read (D-68); a measured table per
bounce is the recommended input.

Empirical laws as printed in arXiv:2210.06535 (no validity range is given there):

| Quantity | Result |
| --- | --- |
| Surface backscatter at 30 kHz, 10 m/s, 10° / 20°: `kraus_surface` | −30.0 / −26.9 dB |
| The same: Chapman–Harris (existing) | −28.3 / −24.5 dB |
| `searay_bottom`, 100 kHz, 20°: mud / sand / gravel / rock | −38.7 / −29.1 / −18.2 / −7.2 dB |

Tests at the time: `PYTHONPATH=python python3 -m pytest tests/python/test_bottom.py
tests/python/test_bottom_models.py tests/python/test_surface_models.py
tests/python/test_timespread.py tests/python/test_reverberation.py
tests/python/test_surface.py tests/python/test_volume.py tests/python/test_long_range.py
tests/python/test_architecture.py -q`: 74 passed, 7 skipped (first round); the five
bottom, surface, time-spread and sediment files after the sediment rows: 55 passed.

## Bistatic reverberation, K statistics and TR 0702's coherence relations

Source: `tests/python/test_reverb_bistatic.py`, `tests/python/test_reverb_statistics.py`,
`tests/cpp/test_sim_paths.cpp`; numbers printed by a one-off script (`measure.py` in the
reverberation work's scratch directory, `PYTHONPATH=python python3 measure.py`). NumPy and
C++ gave the same figures wherever both were run. Decisions D-69, D-70, D-71.

| Check | Result |
| --- | --- |
| Coincident platforms against monostatic power (10-bin blocks) | mean +0.006 dB, max 0.19 dB |
| Bistatic power against an independent Cartesian-grid integral (transmitter 155 m from receiver) | −0.07 to +0.07 dB per 1 ms bin |
| Reciprocity (swap transmitter and receiver; different grids) | 0.003 dB |
| Patch level against μ sin g₁ sin g₂ A / (R₁² R₂²); patch arrival time against (R₁+R₂)/c | within 1%; within half a bin |
| Bistatic point scatterers against the scattering function (24 channel-realisations each) | mean −0.22 dB, −0.85 to +0.68 dB |
| Component Doppler against eq. (71), three patches (measured / closed form) | −95.29 / −95.29, +2.27 / +2.15, −35.62 / −35.38 Hz |
| Series Doppler (spectral centroid, 50 ms tone) against eq. (71) | +128.1 / +130.0, +236.1 / +238.4, −22.8 / −21.5 Hz |
| `fluid_sediment` at the bistatic azimuth against the model's own ratio | within 0.1% |
| K second moment, shape 0.5 / 2 / 10 / 1e7 (closed form 6 / 3 / 2.2 / 2) | 6.014 / 3.000 / 2.194 / 2.004; mean power 1.002 / 1.000 / 0.999 |
| K third moment, shape 2 / 10 (closed form 18 / 7.92) | 17.81 / 7.85 |
| Sum of N azimuth cells | follows 2(1 + 1/(N·shape)) within the test's 5% |
| TR 0702 eq. (89), coherence bandwidth | 7.971 Hz against 7.958 Hz |
| TR 0702 eq. (96), coherence time (tone autocorrelation divided out) | 40.06 ms against 39.79 ms |
| TR 0702 eq. (103), coherence length | 0.2973 m against 0.2984 m |
| Replica-correlation gain, LFM 20 ms at 0.5 / 1 / 2 / 4 kHz (TR 0702 p. 70) | +2.73, +3.01, +3.13 dB per octave (8.87 dB over three; ideal 9.03) |
| Engine agreement in the new modes | 5 bistatic cases plus texture and taper cases pass at the 5e-6 tolerance, generator state identical |

The Doppler rows above are for single patches and a geometry without a bottom, and were
measured with one Doppler shift per (sector, elevation) component. With several eigenrays
per leg that grouping was wrong; components are now also keyed by Doppler bin: see "The
defect the validation found, and its fix" below.

Leakage along a long record (D-71). A 30 m to 3 km CW record, 100 dB of level change,
generated intensity over expected power, both engines:

| Part of the record | 50–75% | 75–90% | 90–97% | 97–99.5% | last 0.5% |
| --- | --- | --- | --- | --- | --- |
| Default | +7 dB | +15 dB | +25 dB | +37 dB | +54 dB |
| `band_taper: true` | 0.2 dB or less throughout | | | | |

Found in the default generator and left as it is: `reverberation_power` puts each ring in
its nearest time bin, giving −1.4 to +1.7 dB of ripple between neighbouring 1 ms bins (the
mean over ten bins is right, 0.006 dB); and the default Doppler is 13% too large at 30°
grazing because it has no cos(elevation).

Tests at the time: `PYTHONPATH=python python3 -m pytest tests/python/test_reverb_bistatic.py
tests/python/test_reverb_statistics.py -q`: 47 passed, 5 skipped (CUDA).
`./build/tests/cpp/test_sim_paths`: 10 passed, including
`Reverb.ComponentsHaveTheirOwnDirectionAndDoppler`. 15 reverberation-related Python files:
205 passed, 28 skipped (CUDA, Bellhop). **Not run:** any CUDA build of this;
`test_cuda_bistatic_reverberation_matches_the_host` (5 cases) and the CUDA tests of
`test_sim_cpp.py` are waiting for a GPU job. Bistatic mode was not exercised with Bellhop.

## Reverberation: moving scatterers and a seabed with relief

Source: `tests/python/test_reverb_motion.py` (15 tests), `tests/python/test_reverb_relief.py`
(20 tests); numbers from one-off scripts in the reverberation work's scratch directory
(`PYTHONPATH=python python3 measure2.py`; `explore8.py` for the 300-seed energy check;
`explore10.py` for the Bellhop comparison). The three series rows are printed by
`pytest tests/python/test_reverb_motion.py -s -k three_cases`. Decisions D-72, D-73.

| Check | Result |
| --- | --- |
| Scatterer Doppler of a patch against eq. (72), three patches (measured / closed form) | −25.16 / −25.14, −22.51 / −22.39, +16.68 / +16.70 Hz |
| Spread of a patch against the closed form (isotropic 0.2 m/s) | 5.929 / 5.930, 6.942 / 6.941, 4.342 / 4.338 Hz |
| Series, static platforms and moving scatterers | centroid +25.1 Hz (closed form +28.8), width 38.4 Hz (37.4) |
| Series, moving platforms and static scatterers | centroid +237.4 Hz (+238.4), width 11.6 Hz (11.6, the pulse's own) |
| Series, both | centroid +267.2 Hz (+267.5), width 36.7 Hz (37.4) |
| Coherence time from scatterer spread, 0.3 m/s at 10 kHz | 39.36 ms against 39.79 ms from eq. (96) |
| Mean power with motion | expected power array identical; realised energy ratio 1.03 ± 0.06 over 300 seeds |
| Sloping plane against the flat code at perpendicular heights, three slopes, bistatic | within ±0.0012 dB; first return at the specular time |
| Reciprocity over relief | 0.003 dB (plane), 0.005 dB (mound) |
| Ridge shadow, three azimuths: dark interval measured / from geometry | 0.148–0.439 / 0.147–0.442 s, 0.194–0.577 / 0.193–0.580 s, 0.179–0.532 / 0.178–0.535 s |
| Patch on a slope (level; time; direction; Doppler) | within 2%; half a bin; 0.02; 1 Hz |
| Point-scatterer seabed against the scattering function on a 0.25 / −0.15 slope | mean −0.33 dB, −0.65 to −0.10 dB |
| Bellhop N×2-D over a level bed against the flat run | within 0.02 dB per block |
| Bellhop, a bank on one bearing | +4 to +5.5 dB on the facing slope; other bearings unchanged |
| Heave over a nadir patch; horizontal speed at 30° grazing | 2fw/c within 1%; the cos(30°) factor |

The three series cases gave the same figures on both engines. They use 48 seeds of a
single speckle cell, hence the 3.7 Hz miss on the first centroid.

Cost of leaving out legs with a bottom bounce (the default over relief), measured on a
level bed: 60 m of water, sonar 40 m above the bed, bottom reflection 0.5, surface −1,
successive 40 ms blocks from 0.06 s:

| Block | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shortfall | 0.0 dB | 0.17 dB | 2.5 dB | 4.5 dB | 5.2 dB | 5.5 dB | 5.6 dB | 5.6 dB |

Tests at the time, with `GPUSONAR_BELLHOP` set: the ten reverberation-related files gave
171 passed, 17 skipped (CUDA). The 30-minute suite (`test_realistic_scenes`,
`test_simcal` and others) was not rerun. The Bellhop N×2-D path was tested only on a
small 30 m case. No kernel or `.cu` file changed, but nothing here has run on a GPU.

## `band_taper` on the shipped scenarios

Source: one-off script (`PYTHONPATH=python GPUSONAR_BELLHOP=<path to bellhop.exe> python3
taper_scenarios.py`). Scene emptied, one ping, 4 seeds. Generated intensity over expected
power, relative to 25–50% of the record, over 50–75 / 75–90 / 90–97 / 97–100% of the
record. D-71.

| Scenario, item | Power max/end | Taper off (dB) | Taper on (dB) |
| --- | --- | --- | --- |
| `fls_120k_transit` bottom | 31.6 dB | +0.17 / +0.10 / +0.10 / +0.10 | +0.20 / +0.12 / +0.13 / +0.14 |
| `fls_120k_transit` surface | 41.7 dB | +0.13 / +0.02 / −0.09 / −0.13 | +0.14 / +0.02 / −0.10 / −0.14 |
| `fls_170k_transit` bottom | 57.3 dB | −1.50 / −1.62 / −1.35 / −1.07 | −1.51 / −1.65 / −1.37 / −1.10 |
| `fls_170k_transit` surface | 45.8 dB | +1.06 / +1.24 / +1.25 / +1.25 | +1.09 / +1.26 / +1.28 / +1.29 |
| `fls_330k_transit` bottom | 56.2 dB | +0.25 / −0.39 / +0.06 / +0.07 | +0.24 / −0.42 / +0.04 / +0.01 |
| `fls_330k_transit` surface | 39.3 dB | −0.15 / +0.30 / +0.34 / +0.34 | −0.16 / +0.30 / +0.34 / +0.34 |
| `flank_trial_100m` bottom | 45.8 dB | −1.81 / −21.63 / −23.55 / −23.92 | −1.53 / −21.50 / −23.47 / −23.81 |

- The taper changes nothing here beyond 0.06 dB on the FLS scenarios and 0.3 dB on
  `flank_trial_100m`: none of these shows leakage, and the default stays off.
- The offsets of 1 to 1.5 dB on `fls_170k_transit` are the same with and without the
  taper, so they are not leakage. **Their cause has not been investigated.**
- The `flank_trial_100m` figures are not leakage either: its pulse is 0.5 s, longer than
  the 0.44 s record, so this short-pulse measure does not apply. Raw intensity varies by
  about 31 dB across that record.
- Other shipped scenarios were not measured. `flank_target_10km` has a narrow window
  (9600–10400 m) and is unaffected by construction; a full-window `flank_32` record
  (100 m to 10 km) would be affected.

## Sampled transmit waveforms (`sim/waveform.py`)

Source: `PYTHONPATH=python python3 -m pytest tests/python/test_sampled_waveform.py -q -s`
(36 passed). Decisions D-74, D-75. Only TR 0702 was used as a source.

Sampled LFM against the analytic LFM (`sas_auv`, Tukey 0.2, omnidirectional, no
absorption, moving sonar; relative rms of the record; the same for real and baseband
output):

| Envelope samples per cycle of bandwidth | Error |
| --- | --- |
| 1.25 | 1.3e-2 |
| 2 | 1.9e-4 |
| 4 | 1.4e-5 |
| 8 (default) | 2.4e-6 |
| 16 | 1.3e-6 (float32 floor) |

| Check | Result |
| --- | --- |
| Rectangular pulse edges (not band-limited) | 1.5e-2 at 2×, 5.6e-3 at 8×, confined to the pulse ends |
| With beam patterns and absorption | 8.5e-4 (`fls_300k`), 4.8e-4 (`flank_32` cut to 20 ms) |
| Every tier (free field, image source, image source with time spread, image source with reverberation, sediment, Bellhop eigenray), real and baseband | 1.3e-4 to 3.8e-4 |
| Phase codes through `recon.prepare` (`flank_8`, 7.5 kchip/s in a 15 kHz band): peak position and amplitude | within 1/50 chip of the two-way delay; within 2% of the echo amplitude |
| Barker 13 peak sidelobe | −21.9 dB baseband, −21.7 dB real (ideal chips −22.3 dB) |
| 127-chip m-sequence peak sidelobe | −22.3 dB (ideal chips −23.0 dB); the gap is the band limit |
| C++ `pulse_compress` against the NumPy reference | 6e-7; 1.5e-6 with `doppler_scale` 1.004 |
| Doppler, two-burst wideband pulse, target or sonar closing at 12 m/s: echo against b(Γ(t − t0)) on a carrier ΓF, Γ from TR 0702 eq. 68 | within 7e-8 |
| The same against a carrier-shift-only model | wrong by 0.88 |
| Burst spacing | gap/Γ within 2 µs |
| `doppler_bank` on a 511-chip m-sequence | finds −6 m/s within 0.5 m/s |
| NumPy sampled synthesis against the analytic kernel, 300 scatterers × 128 channels, `fls_300k`, 4 shared cores | 18–22 s with beams, 7 s omnidirectional, against 1.0–1.4 s |

TR 0702's `VarDelay` script (parameters read from the text, p. 20–21 and eq. 29):

| Check | Result |
| --- | --- |
| Tone frequencies | at n·f1·(1 − dT/dt) within 0.02 Hz in each second |
| Output against x(t − T(t)): M = 6 Hann (SST's default order) / M = 16 Hann / M = 16 Kaiser | 5.1e-3 / 2.3e-4 / 1.5e-6 |

TR 0702 eq. 19, the design rule for the Hann-windowed sinc interpolator (worst of
passband error and image leakage). The TR gives no error figure; this is what the rule
buys:

| α | M at the rule | At the rule | At twice the rule | Well below the rule |
| --- | --- | --- | --- | --- |
| 0.5 | 6 | −39.1 dB | −54.3 dB | −11.2 dB (M = 2) |
| 0.8 | 14 | −33.6 dB | −54.6 dB | −13.1 dB (M = 6) |
| 0.9 | 26 | −29.4 dB | −54.6 dB | −13.1 dB (M = 12) |

So the rule gives roughly 1–3% amplitude error. Our default interpolator (16-tap Kaiser,
shape 12) measures −117 dB for α up to 0.5; a 16-tap Hann gives −62 dB.

- When this section was measured, sampled-pulse echoes were synthesised in NumPy only.
  They are now synthesised by the C++ kernel on the host (17.7 s to 2.4 s in the case
  timed); see "Sampled pulses and per-ray Doppler in the C++ engine" below.
- Found outside this work: the analytic kernel's arrival-time solve stops after 3 passes
  outbound and 4 on return. For a target closing at 12 m/s at 400 m the residual is
  0.14 µs, or 0.007 rad at 8 kHz; measured 6.9e-3 against the closed form with 3 passes
  and 7e-8 with 8. The kernel was left as it is.
- Tests at the time: the new file 36 passed; eight existing files the change touches or
  depends on (`test_sim`, `test_conditioning`, `test_record`, `test_sim_cpp`,
  `test_pipeline`, `test_reverberation`, `test_timespread`, `test_design`) 165 passed,
  17 skipped. The full Python suite was started and killed at a 30-minute limit on a
  shared machine; C++ GoogleTest was not run.

## Angle and frequency spreading of bounce paths (`time_spread` options)

Source: `tests/python/test_timespread.py` (28 passed: 12 old, 16 new),
`tools/timespread_study.py`. Decisions D-76, D-77. With the options off the eigenrays are
identical to the previous version (field by field on 6 random two-boundary cases against
the old file, plus a golden-sum test in the repository).

| Check | Result |
| --- | --- |
| Doppler rms width against the closed form, at Γ² ≫ 1 and at Γ² ≈ 0.5 | within 3% |
| Tone coherence against lag: exp(−t²/2σ_t²), σ_t = 1/(2πσ_ν) (TR 0702 eq. 96) | within 0.06 |
| Line powers against the incoherent energy; mean power of the frozen tail | sum to 1e-9; within 10% |
| End to end through the kernel: a 0.5 s CW ping | four lines at f0, f0+ν_out, f0+ν_back, f0+ν_out+ν_back within 0.3 Hz |
| Tap geometry: following each tap's launch direction to the surface | reproduces its excess delay and arrival direction within 3% at small slopes (11% at mss 4e-4; the error scales as turn/grazing) |
| rms angle spread against the closed forms | within 5–6% |
| Tail coherence across vertical and horizontal apertures against exp(−d²/2σ_d²), σ_d = λ/(2πσ_S) (TR 0702 eq. 103), at 0.5, 1 and 1.5 σ_d | within 0.08 |
| Two equal rough bounces, `multi_bounce: convolve`, against τ·exp(−τ/T) | within 0.004 per tap of 40 |
| Partially coherent two-bounce case: energy and mean | to 1e-9 |
| Facet decay time | agrees with a Monte Carlo of slopes (asserted in the test) |

Command: `PYTHONPATH=python python3 tools/timespread_study.py --pings 16` (wind 6 m/s,
8 kHz, target 1 km, 100 m of water; about 25 minutes on a loaded machine). Closed forms
per eigenray:

| Ray (surface, bottom bounces) | Grazing | Coherent | T rule | T facet | Doppler rms | Coh. time | In-plane | Across | L vert. | L horiz. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,0 | 4.57° | 0.35 | 10.57 ms | 5.32 ms | 0.41 Hz | 0.390 s | 9.30° | 0.74° | 0.18 m | 2.31 m |
| 1,1 | 12.41° | 4.5e-4 | 8.08 ms | 4.23 ms | 0.89 Hz | 0.179 s | 3.38° | 0.73° | 0.52 m | 2.35 m |
| 1,1 | 10.20° | 5.3e-3 | 6.34 ms | 3.27 ms | 0.73 Hz | 0.217 s | 12.40° | 2.20° | 0.14 m | 0.78 m |

The Doppler widths, 0.41–0.89 Hz, are well under TR 0702's "less than 10 Hz" (p. 98),
which is used as a bound only. The facet decay time is about half the TR 0702 rule at
these grazing angles.

Two-bounce tail (surface-bottom-surface ray, 24 taps):

| `multi_bounce` | Energy in the first three mean delays | rms | Mean |
| --- | --- | --- | --- |
| `sum` (the default when this was measured) | 0.61 / 0.26 / 0.11 | 8.85 ms | 11.31 ms |
| `convolve` (the default since D-82) | 0.57 / 0.34 / 0.08 | 7.40 ms | 11.31 ms |

This table came from a separate rerun of the same function after the ray selection was
fixed; the full tool was not rerun end to end afterwards.

Pings (16 pings, 3 taps, strongest bounce arrival, 32-hydrophone horizontal line):

| Case | Peak level re flat | Coherence end to end | Neighbours | Paths per ping |
| --- | --- | --- | --- | --- |
| Time spreading | −11.65 dB | 1.00 | 1.00 | 196 |
| + `angle_spread` | −15.07 dB | 0.83 | 1.00 | 196 |
| + `doppler` (gaussian) | −9.36 dB | 1.00 | 1.00 | 1024 |
| + both | −14.10 dB | 0.74 | 1.00 | 1024 |

These pings were run when `multi_bounce` defaulted to `sum` (the scenario's bounce paths
with two rough bounces therefore used it); they were not re-measured after D-82.

The peak-level column is not a reliable comparison: 16 pings, 3 taps, one sample, and with
an LFM a Doppler line also shifts in delay. Only the coherence columns mean something, and
the end-to-end coherence was not checked against a closed form at ping level (the
provider-level test above does that). Nothing here was compared with measured angle or
Doppler spreads.

## Validation against TR 0702 (`tools/sst_validation.py`)

Source: `tests/python/test_sst_validation.py`; scenarios `sst_pursuit`, `sst_asiaex`,
`sst_echo_level`, `sst_sediment_reverb`. Decision D-78. As first run: 24 passed, 2 xfailed,
in 92 s on the C++ engine and 120 s with `GPUSONAR_SIM_ENGINE=numpy`. The two xfail markers
have since been removed with the fix of the reverberation Doppler defect (D-80), and the
file passed together with the four `test_reverb_*` files (108 passed, 5 skipped for CUDA).

**Which run the numbers come from.** The committed matrix, its JSON and the two figures
were made by the first full run, before that fix, and had not been regenerated when this
was written. They have been since: regenerated on 2026-11-19 (commit `26586a3`) and again
on 2026-11-20 (commit `1debe6d`, D-144), both after the fix, so the committed files are
not the first run's; where this section's prose and the matrix differ, the matrix is the
later run (`git log -- docs/figures/sst_validation.md`). The Pursuit rows on reverberation below carry the numbers after the fix, from
`PYTHONPATH=python python3 tools/sst_validation.py --only pursuit --json <file>`; all other
numbers in this section are from the first full run. The figure of the Pursuit example is
the one from before the fix. (Since: both figures were regenerated with the matrix on
2026-11-19, `26586a3`, and 2026-11-20, `1debe6d`, after the fix.)

Command (matrix, numbers and figures, about 2 minutes):
`PYTHONPATH=python python3 tools/sst_validation.py --out docs/figures/sst_validation.md --json docs/figures/sst_validation.json --figures docs/figures`

**The full matrix is [`figures/sst_validation.md`](figures/sst_validation.md)**: 61 rows,
section by section through TR 0702 (Sec. 2 to 12), each with what TR 0702 states, which
feature of ours it exercises, the test that checks it, and the measured number or the
reason it cannot be checked; then the readings chosen for the inconsistent passages
(items 17–24 of `PHYSICS_NOTES.md` Sec. 11), each pinned by a test. Rows marked "feature
report" quote a number from the sections above and were not re-measured. The numbers are
also in `figures/sst_validation.json`.

**Neither worked example is a numerical reproduction of TR 0702's figures.** The report
does not print the parameters; ours are marked `unconfirmed` in the scenario files, and
every comparison below is with a closed form for our geometry.

### Pursuit (TR 0702 Sec. 3, Fig. 2; `sst_pursuit`)

![sst_pursuit: spectrogram and level, with the closed-form curves](figures/sst_pursuit.png)

One ping as written (7 s to run); reverberation-only runs averaged over 3 pings.

| Feature TR 0702 names | Result |
| --- | --- |
| Reverberation hook (early return from overhead through sidelobes, late return from the main lobe). After the fix | settled ridge minus the closed form of exact eq. (71): median −0.75 Hz, max 12.7 Hz (resolution cell 14.4 Hz); 98% of segments inside a one-pulse-length bracket; shift 124 Hz before 0.7 s, 264 Hz after 4 s (late closed form 266 Hz). First run, against the first-order form: −1.2 / 12.5 Hz, 97% of 178 segments, 128 / 261 Hz, measured on the run without the bottom |
| Bottom-bounce streak. After the fix | onset 1.750 s against 2D/c = 1.700 s; on the eq. (71) track it is 16.7 dB above the no-bottom run. First run: 1.725 s, 14.1 dB |
| Target echo | arrival 2.7900 s (closed form 2.7889); frequency 10133.73 Hz (eq. 68: 10133.73); record against eqs. (66)+(68) for the three highlights: 0.32% rms, level +0.009 dB |
| Doppler separation of the echo | 25 Hz below the ridge; −5.6 dB re reverberation in the 9.6–10.2 kHz band (the level rises 0.6 dB); its spectrogram cell is 12.9 dB above the reverberation there |
| Reverberation dominates | ridge PSD over noise PSD: median 25.4 dB; band level over noise: median 11.2 dB, above it in 95% of segments |
| The parts add | full minus echoes minus reverberation is noise at 50.6 dB re µPa²/Hz, against 50.6 asked for |
| Reverberation Doppler against exact eq. (71) | first run: the first-order form was 3.6 Hz low at 20 m/s and 9.9 kHz. Since the fix the bistatic mode uses the exact factor (D-80) |

Time spreading does not matter in this scene: the direct echo is unchanged (0.0); the echo
with a surface-reflected leg is −5.5 dB re direct and changes by −0.7 dB. It is left out
of the scenario file.

### ASIAEX forward scatter (TR 0702 Sec. 12.2–12.6, Figs. 3–5; `sst_asiaex`)

![sst_asiaex: no spreading, sum, convolve](figures/sst_asiaex.png)

As printed in TR 0702: 8 kHz, 3 ms, 500 m, 20 pings, wind 3 m/s, bottom rms height 0.012
and mean-square slope 0.045. Ours (`unconfirmed`): water 100 m, source 30 m, receiver
50 m, c = 1500 m/s, ping interval 5 s, a medium-sand reflection coefficient,
Pierson–Moskowitz and Cox–Munk wind laws. The one-way path is made with a −20 dB relay
0.1 m from the projector (D-78).

| Statement | Result |
| --- | --- |
| Arrival times, eqs. (36)–(37) | 0, 3.97, 9.20, 20.68, 30.57 ms; max error 0.20 µs |
| Arrival levels, eq. (38) | max error 0.002 dB |
| No time spread: identical, crisp | relative std over 20 pings 6e-16; 0.3–0.7 ms after a pulse: −39 to −43 dB re peak |
| With time spread: variability (std of level over 20 pings) | direct 0.00, surface 1.88, bottom 0.97, surface-bottom 1.42, bottom-surface 3.33 dB |
| With time spread: tails after the pulse | surface −6 dB, bottom −15 dB re peak |
| Decay against the Sec. 12.4 rule | surface 2.95 ms fitted against 2.91 (200 pings); bottom 7.69 against 7.50 (40 realisations) |
| Surface Doppler spread "less than 10 Hz" | 0.31 Hz AR(1) half-width (closed form 0.33); 0.59 Hz Gaussian rms (closed form 0.68); from 800 pings 50 ms apart |

- The "less than 10 Hz" remark does not settle the sin g against 1/sin g question (D-76):
  TR 0702's printed p. 101 rule gives 6.5 Hz for this geometry, also under 10 Hz. The
  question is settled by the derivation, not by this number.
- `multi_bounce` (this comparison is why `convolve` became the default, D-82): `sum`
  does not show SST's stated defect with these parameters; it shows
  the opposite sign. On the surface-bottom path the bottom is 93% coherent with the
  longer decay, and `sum` gives all scattered energy the summed delay (8.2 ms mean
  against 2.4 ms for `convolve`). Relative to `convolve`, `sum` is −2.3 dB right after the
  pulse and +3.7 dB later (tail centroid 3.1 against 2.1 ms). In a variant with both
  bounces fully rough and of equal decay, `sum` is +1.6 dB in the first half of the pulse
  and −0.8 dB at 2–5 ms after it, which is the defect as TR 0702 words it. TR 0702 does
  not say how SST combined bounces.

### Closed forms through `run_scenario` and the processing chain

| Check | Result |
| --- | --- |
| Echo level, free field (`sst_echo_level`) | compressed peak minus (SL − 2TL + TS): 0.004 dB |
| Echo level, image medium | six groups of eigenray pairs: max 0.005 dB, 0.13 µs |
| Moving highlight, sampled m-sequence, `doppler_bank` | range rate −6.00 m/s (true −6.0); eq. (68) scale equals the exact one to 1e-12; peak over sonar equation 1.003; synthesis ran as `numpy_sampled` |
| `medium_sand` reverberation against σ(g)·πcT/R³ (`sst_sediment_reverb`) | mean +0.27 dB, −0.17 to +0.59 dB (12 blocks, grazing 8–42°, 48 ping-channels) |
| Point scatterers, same sediment | against the integral: mean +0.04 dB; against scattering-function reverberation: mean −0.23 dB (−1.15 to +0.33) |
| Signal-to-reverberation after pulse compression, 1 / 2 / 4 kHz | 27.39 / 30.68 / 33.38 dB against 27.44 / 30.45 / 33.46 closed form; max error 0.23 dB; +3.29 and +2.70 dB per octave |
| Eqs. (36), (37), (40), (41) as printed, 7 bounce sequences of up to 3 bounces | agree with a leg-by-leg unfolding and the provider to 1e-16 |

### The defect the validation found, and its fix

As first merged, bistatic reverberation gave each component, an (azimuth sector, elevation
of the receive ray) pair, one Doppler shift: the power-weighted mean over all transmit
paths and times arriving from there. Pairs with different transmit legs that share a
receive ray therefore shared a shift, where eq. (71) gives each pair its own. The
validation pinned this with two strict xfail tests. It is fixed (D-80): components are
also keyed by a bin of total Doppler shift, and the shift is the exact factor of
eqs. (71)/(72). Both tests,
`test_reverberation_gives_each_eigenray_pair_its_own_doppler` and
`test_bottom_paths_change_nothing_before_they_can_arrive`, pass with their markers removed.

Before-numbers are from the first validation run; after-numbers from
`PYTHONPATH=python python3 tools/sst_validation.py --only pursuit --json <file>` after the
fix.

| Quantity | Before | After |
| --- | --- | --- |
| Mean Doppler from dead ahead against per-pair eq. (71), with one bottom bounce | off by up to 34 Hz | 1.5 Hz |
| The same, without a bottom | 1.7 Hz | 1.4 Hz |
| Largest change before any bottom path can arrive (1.7 s) | +12.4 dB at 1.27 s, 10045 Hz | +4.6 dB at 0.875 s, 10045 Hz (test limit 6 dB) |
| 40 Hz above the bottom streak's track, relative to no bottom | +4.5 dB | −0.4 dB |
| Bottom streak on the eq. (71) track, relative to no bottom | 14.1 dB | 16.7 dB |
| Bottom streak on the "direct both ways" track | not in the first report | +1.1 dB |
| Bottom streak onset (closed form 1.700 s) | 1.725 s | 1.750 s (inside the test's 1.65–1.85 s window) |
| Hook: settled ridge minus closed form, median / max (cell 14.4 Hz) | −1.2 / 12.5 Hz, against the first-order form | −0.75 / 12.7 Hz, against exact eq. (71) |
| Hook: segments inside the one-pulse bracket | 97% | 98% |
| Hook: shift before 0.7 s / after 4 s | 128 / 261 Hz | 124 / 264 Hz (late closed form 266 Hz) |

- In the component table before the fix, the 22.6° component sat in a beam null for the
  direct pair; its Doppler was 185.8 Hz with the bottom and 243.8 Hz without.
- The remaining +4.6 dB before onset, at 0.875 s, is read by the fix's author as the
  difference in random draws between the two runs (adding the bottom adds components, so
  the sequences differ). It was not isolated further.

Cost of the fix, on the Pursuit reverberation item (72 sectors, 90 elevation bins, 0.1 s
pulse, 20 m/s), one ping (one-off script `cost.py`, not in the repository):

| `max_doppler_bins` | Sequences | Time for the ping |
| --- | --- | --- |
| 1 (the old behaviour) | 2484 | 5.8 s |
| 128 (default) | 12770 | 28.3 s |

New tests in `test_reverb_bistatic.py`:
`test_doppler_bins_cover_the_shifts_at_the_pulse_resolution`;
`test_doppler_of_one_direction_changes_along_the_record` (with one elevation bin the mean
shift follows eq. (71) within one bin at every time; with a single Doppler bin it is off
by more than 100 Hz);
`test_eigenray_pairs_keep_their_own_doppler_and_arrive_no_earlier` (power and Doppler
unchanged before 2D/c; mean shift within 3 Hz of the four-pair integration afterwards).
Default (monostatic) outputs are bit-identical to before, and bistatic with nothing
moving is unchanged; bistatic realisations with motion changed. Tests at the time:
`test_sst_validation.py`, `test_reverb_bistatic.py`, `test_reverb_motion.py`,
`test_reverb_relief.py`, `test_reverb_statistics.py` together 108 passed, 5 skipped
(CUDA), with Bellhop available; `test_reverberation.py` and `test_sim_cpp.py` passed. The
30-minute suites were not rerun. Nothing new needs a GPU run for this fix; the CUDA tests
of `test_sim_cpp.py` and `test_cuda_bistatic_reverberation_matches_the_host` are still
outstanding.

### What could not be checked

- No one-way source: target-radiated noise in Pursuit, tonals, SST's `DirectSignal`.
- Not implemented: K-distributed noise; removal of near-specular reverberation when time
  spreading is on; a near-specular surface scattering model. This rules out Figs. 3–4
  panels 3–5.
- Needs sources that could not be opened: the McDaniel wind laws and the 3 m/s against
  4 m/s story; all Table 6 boundary classes (TR 9407).
- No data or formulas in TR 0702: the ASIAEX measurements (figures only); the CASS/GSM
  ray-identity heuristics.
- Not used by us: eqs. (32)–(33); eq. (42) Thorp (0.78 against 0.68 dB/km
  Francois–Garrison at 8 kHz, for scale); Sec. 11.3 in its Cholesky form.
- Possible but not done: the Lloyd's-mirror correlation of eigenray pairs, end to end.
- Not run: the full existing suite alongside the new file (only it and
  `test_architecture.py`), and nothing on a GPU.

Since then (the list above is the state of 2026-11-17 and is kept as the record of it):
one-way sources (`sources:`, SST's `DirectSignal`), K-distributed noise and opt-in removal of
near-specular reverberation (`exclude_specular`, bistatic items only) exist (D-123); Thorp
absorption is selectable as `absorption: thorp` (D-132). Still missing: a near-specular
surface scattering model (TR 0702's is McDaniel's), so Figs. 3–4 panels 3–5 still cannot be
checked; the Pursuit scenario still has no noisy target. The matrix rows say which tests hold
each (`figures/sst_validation.md`).

## Sensor Bridge loopback (emulator to `LinuxReceiverOp` to the chain)

Source: `tests/python/test_hsb.py`, `tools/sonar_live_hsb.py`, Hugging Face Jobs with
`GPUSONAR_HSB=1`. The emulator is built with the opt-in UDP-socket patch (D-79), because
those containers refuse raw sockets; the jobs printed `raw sockets not permitted: Sensor
Bridge emulator patched to use a UDP socket`. Six simulated `flank_32` pings, 2 s apart,
1 s lead, host backend chain.

**State, plainly:** the transport and the report comparison were seen working in jobs.
The loopback test as a whole
(`test_loopback_through_sensor_bridge_gives_the_direct_chains_reports`) has **not yet
passed in a job**. Its last two assertions were wrong in the test, not in the transport;
they were corrected and the correction was checked locally without transport, but not
re-run on a GPU. They await the GPU job on the merged tree, which was running with no
result reported when this was written. The last finished job therefore still shows
`1 failed, 7 passed`.

**Since then (D-151, D-153, D-162, D-163, D-173; the numbers are those decisions', in
`DECISIONS.md`).** The paragraph above and the table and list below are the state of
2026-11-17 and are kept as the record of it. Now:

- The loopback test passes in jobs, at real time. The burst lost at pace 1.0 was datagrams
  refused by the receiver's full socket buffer while the board sent its owed frames back to
  back after a stall (D-151); the board now spreads its catch-up: 20 runs at real time with
  the spread lost nothing, 3 of 14 with the old burst did. The test runs at pace 1.0 by the
  owner's ruling (D-153; `GPUSONAR_HSB_PACE` still overrides). First job at pace 1.0: L4,
  `6b012ef14fdc5ab3c55c698a`, the Sensor Bridge and Holoscan selection 22 passed, 0 failed.
- The margin is thin: the container's `rmem_max` (212,992 bytes) is about 20 ms of stream.
  With one OpenMP thread per vCPU the receiver thread waited 5 to 13 ms for a CPU on an
  8-vCPU L4 host and the occasional frame was lost. The test now runs the chain at half the
  available CPUs (`receive --chain-omp-threads`, opt-in; D-162) and asserts the worst
  receive delay under 5 ms. L4: loss with a halved buffer in 9 of 15 runs before, 0 of 10
  after; normal buffer 0 of 6; worst delay 10 to 13 ms before, 1 to 2 ms after; about 10 %
  more chain time. Loopback alone 8 of 8 passed, worst delay 0.8 to 2.3 ms (job
  `6b037e168d268c0fbd23006c`).
- `receive` always stops (D-163): it used to hang without statistics when the stream ended
  before `--pings` pings were reported. It now stops on the ping count or after `--idle`
  seconds, prints the statistics, and exits with status 3 if fewer pings were reported than
  asked. An idle stop after the board has gone is reported as `shutdown_error` (a clean
  shutdown would need a change inside Sensor Bridge).
- `serve --scenario` and `engine: cpp` have real-time loopback tests of their own; each
  run's reports equal the direct chain of the same engine (largest difference 0.0). The
  OpenMP count is half of min(affinity, cgroup CPU quota). On a quota-limited a10g-small
  (160 runs, job `6b04bedcc97b8ed4fcd6969f`): 0 of 80 runs lost frames with the cap at pace
  1.0 and 0.5, default and halved buffer, worst delay at most 2.4 ms; without it 2 to 20 of
  20 per configuration, worst 169 ms; 40 to 57 % more chain time with one thread there.
  Not repeated on an L4 (D-173).
- Still untested: the RoCE receiver; the unpatched emulator on a machine with CAP_NET_RAW;
  the CUDA chain backend through this path; any board. `serve` has no `--backend`.

| Job | Machine | Frame | Pace | Frames sent / used | Lost or damaged | Datagrams dropped | Pings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `6afc5bf64643bac7ac62879d` | L4 | 1600 samples, 153,728 B | 1.0 | 502 / 497 | 5 lost | 76 | 6 |
| `6afc69c94643bac7ac62961f` | L4 | 800, 76,928 B | 1.0 | 1003 / 1002 | 1 lost | 17 | 6 |
| `6afc6c054643bac7ac6298d9` | L4 | 400, 38,528 B | 1.0 | 2006 / 2005 | 1 damaged | 13 | 6 |
| `6afcb0ef4643bac7ac62d092` | T4 | 400 | 1.0 (1 run) | 2005 used | 1 lost (frame 748) | 19 | 6 |
| same | T4 | 400 | 0.5 (3 runs) | 2006 / 2006 | 0 | 0 | 6 |
| same | T4 | 400 | 0.25 (2 runs) | 2006 used | 0 | 0 | 6 |
| `6afcb4cf884144d2f44f7d51` | T4 | 400 | 0.5 (3 runs) | 2006 / 2006 | 0 | 0 | 6 |
| same | T4 | 400 | 1.0 (1 run) | 2005 used | 1 lost (frame 427) | 19 | 6 |

- Report comparison: in every clean run, `largest differences from the direct chain:
  {'track_m': 0.0, 'range_m': 0.0, 'bearing_deg': 0.0}`, with the same sequence numbers,
  times, track ids and kinds, and detection counts. The clean runs are those at pace 0.5
  or 0.25, across two T4 jobs.
- **At real-time pace every run lost one burst** of 13 to 19 datagrams (76 with the
  largest frame), which cost one frame (five with the largest). It fell between pings each
  time, so all 6 pings still came out. **The reason is not established.** What is known:
  the receiver's socket buffer is the system default (208 KB), which the container cannot
  raise. A guess that the pinned receiver thread was the cause could not be tested (the
  Python binding takes one core number and refuses a set).
- Settings now: frame 400 samples (38,528 bytes; 160 frames/s at real time, 80 in the
  test), receiver queue 256 frames, test pace 0.5 then (1.0 since D-153; `GPUSONAR_HSB_PACE` overrides).
- Chain time per ping: about 450 ms for the first and 85–95 ms after on the L4; 643 ms
  then about 130 ms on the T4.
- Verified in jobs: transport statistics, report equality, the tool's two roles as
  separate processes, stopping after N pings, the sender detecting the receiver's
  disconnect and exiting 0. Enumeration (BOOTP) and the control plane are ordinary UDP
  already and worked unpatched; the receiver logs `SIOCSARP operation failed: r=-1, e=1`
  (it cannot seed the ARP table without NET_ADMIN) and carries on.
- The two corrected assertions: the stream carries no navigation, so both tracks are
  `mover` (the job output shows `{"mover": 2}`; the test had expected a `static` track);
  and the recording is now compared with a copy of the records taken before the chain
  conditions them in place.
- Local: `19 passed, 4 skipped` for `test_hsb.py`, `test_flank_stream.py`, `test_live.py`.
- Untested then: the RoCE receiver; the unpatched emulator on a machine with CAP_NET_RAW;
  `engine: cpp`, the CUDA chain backend, `serve --scenario`, navigation and the
  idle-timeout stop through this path; frames larger than 400 samples at reduced pace; a
  full `gpu_job.sh` run without `-k hsb`. (Since: `engine: cpp`, `serve --scenario` and the
  idle stop are tested, and full-suite jobs include this path; see "Since then" above.)

## Sensor Bridge at Flank rates (D-186, issue sonar-x8v)

**What failed first: at every Flank row count the real-time loopback lost frames, in nearly every
run, and nothing tried in the container stopped it.** Not an L4: no L4 was available for three hours,
so these are Hugging Face `a10g-large` jobs (12-CPU quota, 48 CPUs listed, `rmem_max` 212,992 B), jobs
`6b063a21d0582cfbbefd60a3` and `6b0641ce1460ffe1d5e98956`, 210 runs, measured by
`tests/python/test_hsb.py::test_flank_rate_loopback_study`. Each run: the build's shortest trial
(1 row `flank_testauv_trial_1row`; 2 rows `flank_static_trial_3row`'s scene with the two-row sonar;
3 rows `flank_static_trial_3row`; 4 pings 3 s apart, boards on their own clocks), `serve --replay` at
pace 1.0, `receive` with the build's deployment file at the trial's sound speed, the chain's OpenMP on
6 threads (half the quota), `--queue` 4 s of stream, 400-sample frames (256 a second).

| Rows (channels, Mbit/s of samples) | Engine | Runs | Runs with frames lost or damaged | Frames lost a run (median, max) | Runs with a ping dropped | Worst receive delay (median of runs, range) | Median receive delay | Chain s a ping after the first (median, max) vs interval | Sender's worst lateness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (32, 78.6) | C++ | 20 | 12 | 1, 8 | 2 | 8.6 ms, 4.4-27.0 | 0.33 ms | 0.13, 0.16 vs 3 s | 10.6-25.4 ms |
| 2 (64, 157.3) | C++ | 20 | 20 | 11, 57 | 1 | 3.9 ms, 1.2-13.3 | 0.61 ms | 1.40, 1.66 vs 3 s | 11.5-26.0 ms |
| 3 (96, 235.9) | C++ | 20 | 20 | 11.5, 66 | 3 | 5.4 ms, 1.6-28.5 | 0.87 ms | 2.17, 2.48 vs 3 s | 15.5-33.6 ms |
| 1 | Python | 10 | 6 | 1.5, 4 | 0 | 12.4 ms, 3.6-22.5 | 0.32 ms | 0.17, 0.21 vs 3 s | 10.4-14.1 ms |
| 2 | Python | 10 | 10 | 11, 14 | 0 | 3.2 ms, 1.6-12.6 | 0.61 ms | 1.69, 1.94 vs 3 s | 11.0-24.7 ms |
| 3 | Python | 10 | 10 | 368, 721 | 0 | 5.1 ms, 1.5-9.1 | 0.88 ms | 2.64, 2.91 vs 3 s | 15.9-25.8 ms |

Default socket buffer in all rows above. Variants, C++ engine, 10 runs each, runs with frames lost or
damaged at 1 / 2 / 3 rows (most frames lost in a run):

| Variant | 1 row | 2 rows | 3 rows |
| --- | --- | --- | --- |
| `--socket-buffer 212992` (granted 425,984 B, the most `rmem_max` allows) | 5 (4) | 10 (16) | 10 (84) |
| the same with 200-sample frames (512 a second) | 10 (28) | 10 (51) | 10 (286) |
| the doubled buffer, chain OpenMP on 2 threads | 8 (7) | 10 (25) | 10 (142) |
| default buffer, chain OpenMP on 2 threads | 8 (10) | 10 (64) | 10 (57) |

- Every lost datagram was refused by the receiver's full socket buffer: the socket's kernel drop count
  equals `RcvbufErrors` in all 210 runs; no CPU throttling was recorded. Every ping was accounted for
  (reported plus dropped equals sent). 45 frames in all arrived damaged.
- The C++ chain keeps up at every row count; the Python engine at 3 rows does not: with 2.6-2.9 s of
  chain a ping and its per-frame work at 256 frames of 115 kB a second, the receiver's queue overflowed
  (368 frames lost in the median run, against about 11 refused at the socket).
- For comparison, `flank_32` (49 Mbit/s) on the same machines: 4 of 4 loopbacks lossless, worst delay
  0.8 to 3.5 ms (job `6b063a21d0582cfbbefd60a3`).
- On loopback the 212,992-byte buffer holds 92 datagrams of 2,304 bytes of accounting: about 12.8,
  6.5 and 4.4 ms of the 32-, 64- and 96-channel streams; one 96-channel frame is a burst of 82
  datagrams.
- The emulated board (Python, `HsbBoardEmulator`) ran 10 to 34 ms late at some point in every run and
  then caught up at twice the frame rate (`catch_up: spread`).
- **The loss is regular, not random**: at 64 and 96 channels 16 of 20 C++ runs lost 9 to 13 frames
  (two lost 49 to 66), about 3 frames a ping of the 4; in the last job every 96-channel C++ run lost
  exactly 12 frames, 985 datagrams (12 x 82). Something done once a ping on the receiving side is the
  lead; where the losses fall against the chain's runs (`loss_around`, as in the `flank_32` study) was
  not measured: no job was left.
- **Measured since (D-187): "about 3 frames a ping" was wrong; the loss is at the start of the run.**
  `GPUSONAR_HSB_STUDY=1`, `test_flank_rate_loopback_study`, which now prints where each missing frame
  lies (`FLANK_LOSS`). C++ engine, real time, default socket buffer, 4 pings.

  | Machine (job) | Queue | Rows | Runs | Frames lost a run | Frame numbers lost | Pings reported | Worst receive delay of a run, ms |
  |---|---|---|---|---|---|---|---|
  | L4 (`6b0666a6d0582cfbbefda036`) | 1024 (4 s) | 1 | 6 | 1, 0, 0, 0, 0, 0 | 3 | 4 of 4 | 0.9 to 8.8 |
  | | | 2 | 6 | 5, 4, 3, 3, 3, 3 | 1 to 5 | 4 of 4 | 1.6 to 3.1 |
  | | | 3 | 6 | 3 in each | 1 to 3 | 4 of 4 | 1.8 to 3.4 |
  | a10g-large (`6b066a2cd0582cfbbefda4be`) | 1024 (4 s) | 1 | 6 | 1, 1, 1, 1, 1, 2 | 3 to 4 | 4 of 4 | 10.4 to 12.7 |
  | | | 2 | 6 | 11 or 13 | 1 to 13 | 4 of 4 | 1.2 to 1.7 |
  | | | 3 | 6 | 12 or 13 | 1 to 13 | 4 of 4 | 1.5 to 1.8 |
  | L4 (`6b066a811460ffe1d5e9c92a`) | 64 (0.25 s) | 2, 3 | 4, 4 | 647 to 893; 1138 to 1160 | none of the first 64 missing is at the start | 4 of 4 | 1.3 to 2.0 |
  | | 256 (1 s, the old default) | 2, 3 | 4, 4 | 73 to 81; 588 to 618 | none of the first 64 missing is at the start | 4 of 4 | 1.3 to 1.8 |
  | | 1024 (4 s) | 2, 3 | 4, 4 | 2 to 5; 2 to 3 | all at the start | 4 of 4 | 1.3 to 3.0 |
  | | 3072 (12 s) | 2, 3 | 4, 4 | 14 to 22; 14 to 16 | all at the start | 4 of 4 | 1.2 to 2.1 |

  The delay column is the worst receive delay of each run over all its frames (the 8.8 ms and the
  10 to 13 ms at one row are frames 1 and 2, held up at the start with frame 3 lost). With the short
  queues the frames lost are the queue's own (the chain takes 1.1 and 1.7 s a ping at 2 and 3 rows on
  an L4); they fell between these trials' 0.12 to 0.5 s windows, so every ping still came through.
  The earlier a10g-large study's runs that lost 49 to 66 frames or a ping were not located.
- Last job, `6b064e8e1460ffe1d5e9a072` (a10g-large, the test selection 3 times): at 32 channels the C++
  engine lost nothing in 3 of 3 runs, the Python engine in 2 of 3, but the worst receive delay was 4.6
  to 8.6 ms (flank_32's bound is 5 ms); 64 channels lost 10 to 12 frames in every run, 96 channels 12
  in every run; every assertion before the recording comparison held in all 15 Flank runs (losses
  counted as socket refusals, every ping accounted for, the chain within the interval, reports equal
  to the direct chain's on the same pings, largest difference 0.0). The recording comparison failed in
  all 15: it compared with the assembled samples, from which a Flank deployment's recording differs
  by float32 rounding (2e-9 to 7e-9 V, also without transport, checked on the CPU). It now compares
  with the direct chain's own recording of the same pings; **that correction has not run on a GPU**.
  In the same job 2 of 12 runs of the existing `flank_32` loopback tests failed their 5 ms bound
  (6.7 and 6.3 ms; the other 10 were 0.73 to 0.88 ms): this host, not a change.
- The test now asserts what held in every run (losses only as counted socket refusals, every ping
  accounted for, no malformed frame, the chain within the ping interval, reports equal to the direct
  chain's on the pings that came through) and ends as an expected failure with the numbers when frames
  were lost or the worst receive delay reached 5 ms (`DEPLOYMENT.md`, "Through Holoscan Sensor Bridge's receiver").
- **Since (D-188 to D-192, D-200; the numbers are those decisions', all on an L4).** The receiver names
  its damaged frames (`damaged_frames`); a frame missing or damaged in the first 0.25 s of stream is
  start-up loss and the test passes (40 of 40 runs, job 6b0693c6d0582cfbbefdf55e; D-188). The frame
  path decodes only the rows a window takes and the boards' rows are resampled together (D-190 to
  D-192), every output the same to the bit. Chain time a ping after the first through Sensor Bridge:

  | Engine, channels | the table above (a10g-large) | D-190 (L4) | D-191 | D-192 |
  |---|---|---|---|---|
  | C++, 64 | 1.40 s | 1.05 to 1.12 s | 0.09 to 0.11 s | 0.06 to 0.07 s |
  | C++, 96 | 2.17 s | 1.64 to 1.83 s | 0.13 to 0.17 s | 0.08 to 0.11 s |
  | Python, 64 | 1.69 s | 0.27 to 0.30 s | (unchanged) | 0.18 to 0.22 s |
  | Python, 96 | 2.64 s | 0.42 to 0.47 s | (unchanged) | 0.28 to 0.32 s |

  On an L4 the Python engine was already real time at 96 channels with the 4 s queue (2.1 s a ping
  before D-190); the (3, python) case is in the suite since D-190. The first run of a job's first
  32-channel C++ case has shown a worst receive delay of 6.4 to 10.8 ms with no frame lost (D-190 to
  D-192; issue `sonar-6rs`). One stream per board through Sensor Bridge (D-200) ran only at
  `flank_32`'s rate; on this container's CPU its frame path costs 0.36 to 0.37 s of a 3 s ping
  interval with 400-sample frames at 96 channels, Sensor Bridge's own cost a frame not included. Still
  not measured: a host with Sensor Bridge's own socket setup (D-189, issue `sonar-02c`), the RoCE
  receiver, per-board frames at a Flank build's rate.

## Sampled pulses and per-ray Doppler in the C++ engine

Source: `tests/python/test_sampled_engine.py` (new), `tests/cpp/test_sim_synth.cpp` (new),
`tests/python/test_timespread.py`. Decision D-81. This removes the two NumPy fallbacks of
the sections "Sampled transmit waveforms" and "Angle and frequency spreading" on the host.
**The CUDA side is written and was not compiled or run when these numbers were taken**; the
tests that check it are listed at the end and skip without a device.

C++ kernel against the NumPy reference for a sampled pulse
(`PYTHONPATH=python python3 -m pytest tests/python/test_sampled_engine.py -q -s`, 46 cases,
real and baseband):

| Case group | Relative rms |
| --- | --- |
| Sampled LFM, omnidirectional, oversample 2 and 8 | 5.3e-8 to 5.4e-8 |
| Beams and absorption, 0 / 3 / 8 knots, with platform acceleration | 3.2e-8 to 6.0e-8 |
| Every tier (free field, image source, time spread, reverberation, sediment, Bellhop) | 1.2e-9 to 4.9e-7 |
| Barker, m-sequence, HFM, stepped FM | 4.8e-8 to 5.8e-8 |
| 12 m/s closing at 400 m, target or sonar moving | 2.6e-9 to 3.3e-9 |
| Board clock errors (3 µs, 40 ppm) | 5.9e-8 |

- Worst single sample: 3.4e-7 of the peak. Test tolerance: 2e-6 rms and 5e-6 per sample.
- The differences are float32 rounding: the kernel adds each path into the float32
  record, NumPy sums in double and rounds once.
- Independent of NumPy: a table of ones reproduces the analytic CW pulse exactly; a ramp
  envelope is read to 2e-12; three weighted bands give the weighted sum of the knot gains.
- Analytic scenarios against the previous build: 7 of 7 hash identically
  (`point_grid_flank_32`, `point_grid_fls_300k`, `point_grid_sas_auv`,
  `point_grid_flank_8`, `flank_sst_shallow`, `rail_points`, `flank_sst_spread`). Two
  Bellhop scenarios were not compared (the script ran without `GPUSONAR_BELLHOP`).

Timing (one-off script `timing.py beams|omni`, not in the repository): 300 scatterers ×
128 channels, `fls_300k`, 1 ms pulse, 4 shared cores at load 8, best of 3 for the C++
rows, one run for NumPy.

| | NumPy (before) | C++ (after) | Analytic kernel |
| --- | --- | --- | --- |
| Beams and absorption | 17.7 s | 2.4 s | 0.80 s |
| Omnidirectional | 2.8 s | 0.54 s | 0.32 s |

The C++ sampled path is still 3× the analytic kernel with beams, attributed to the
nine-band sum at every sample (not profiled). A 10^5-scatterer scene was not timed, and a
`flank_32` timing case did not finish inside its 280 s limit, so it has no number.

Arrival-time pass count. The counts are now parameters; the analytic default is still
(3, 4) and sampled pulses use (8, 8). Error against the closed form for 12 m/s closing at
400 m, 8 kHz CW (relative rms, which is the phase error in rad):

| Passes (out, back) | (3, 4) default | (4, 4) | (4, 5) | (5, 5) | (8, 8) |
| --- | --- | --- | --- | --- | --- |
| Error | 6.9e-3 | 5.5e-5 | 5.5e-5 | 4.4e-7 | 3.7e-8 |

- The default's error matches the predicted 2πf (R/c)(v/c)³ = 6.9e-3. It is a constant
  phase offset of the echo; the Doppler factor itself is right.
- Cost: the solves alone take about 0.33 µs (3, 4) to 1.2 µs (8, 8) of core time per
  (path, channel) pair, against 40 µs or more for a pair with a 1 ms pulse in the window:
  about 2% at most. These figures are noisy (±50%) because the machine was loaded;
  whole-ping times did not resolve the difference.
- Whether the analytic default becomes (4, 4) is an open question for the owner
  (`STATUS.md`).

Pairing with a range rate per ray (`sim::two_way_paths_doppler`):

| Check | Result |
| --- | --- |
| C++ against NumPy pairing on random rays (5 cases: either leg, moving scatterers, Lambert weights with normals) | 1e-14 |
| `flank_sst_spread` through the C++ pairing and through the old NumPy one | bit-identical record |
| End to end on the C++ engine: a 0.5 s tone through a bounce with `doppler` | three Doppler lines within 0.3 Hz |

Tests at the time: 331 Python tests passed, 32 skipped (the CUDA tests plus existing
skips), across `test_sampled_waveform`, `test_sampled_engine`, `test_timespread`,
`test_sim`, `test_sim_cpp`, `test_propagation`, `test_scene_objects`,
`test_scene_sediment`, `test_architecture`, `test_reverberation`, `test_reverb_bistatic`,
`test_record`, `test_pipeline`, `test_conditioning`, `test_design`. All eight C++
GoogleTest binaries passed, run directly (`test_sim_synth`: 5 pass, 1 CUDA skip). The
full Python suite was not run to completion (killed after 10 minutes on a loaded machine).

To be run on a GPU build (all skip in the development container):
`test_sampled_engine.py::test_cuda_and_host_kernels_agree_on_a_sampled_pulse` (6 cases),
`::test_cuda_and_host_agree_on_a_sampled_pulse_through_a_scenario` (2 cases),
`::test_cuda_kernel_takes_the_arrival_pass_count`,
`test_timespread.py::test_per_ray_doppler_on_the_cuda_kernel_matches_the_host`,
`build/tests/cpp/test_sim_synth --gtest_filter=Synth.CudaAndHostAgreeOnASampledPulse`, and
the existing CUDA tests of `test_sim.py` and `test_sim_cpp.py`, because the analytic pair
function now takes its pass count from the parameter block.

### What in the simulator still runs in NumPy

Profiled with a one-off script (`prof.py <scenario>`, not in the repository), one ping,
C++ engine. In these profiles C++ synthesis dominates (24.1 of 30.8 s; 6.8 of 15.5 s); the
largest NumPy item is ambient noise.

| Where | Behaviour | Cost |
| --- | --- | --- |
| `reverb.py`: bistatic components when the extension lacks them (`cpp_has_components`) | explicit warning, the whole generator falls to NumPy | only on an old build; not measured |
| `reverb.py::_series_cpp`: random draws and K texture (`CellTexture`) | silent; NumPy on both engines by design (same seeds, D-61) | 0.67 s of 3.6 s reverberation (`flank_sst_spread`); 1.07 s of 5.8 s (`flank_sst_shallow`) |
| `reverb.py::reverberation_power`, `reverb_bistatic.directional_power` | NumPy on both engines | 0.03 s per ping |
| `noise.py::gaussian_noise` | NumPy only; no C++ exists | 2.0 s of a 15–31 s ping (32 × 115,200 samples) |
| `timespread.py` (taps, angle and frequency spreading) | NumPy only; wraps the inner provider | 4 ms for one scatterer; not measured for large scenes |
| `ImageSourceProvider` with a wall on axis 2, or field points not shaped [S, 3] | silent NumPy | not measured |
| `scene.py` / `targets.py` modifiers (`Scene.evaluate`) | NumPy only | about 10 ms per ping (`fls_glints_on_sediment`), after a one-off 0.77 s import of `bottom.py` |
| `simulator.py`: `beam_floor_db` filter, ADC, board clocks | NumPy only | not measured; not visible in the profiles |
| Bellhop provider | external process plus NumPy | not measured |
| Sampled pulse: table build; `table_factor: 0`; more than 32 knots | the table build is NumPy; the other two fall back with a warning | table build 0.02 s once |

## Stages ported from NumPy to C++

Source: `tests/python/test_beamform_cpp.py`, `tests/python/test_sim_cpp.py`,
`tests/cpp/test_beamform.cpp`, `tests/cpp/test_sim_paths.cpp`. Timings on four shared CPU
cores with other jobs running: indicative.

| Stage | C++ against NumPy | Time, C++ / NumPy |
| --- | --- | --- |
| Far-field beamformer (32 channels × 6000 samples, 81 bearings; rect, Hann, Hamming) | map within 2e-7 of its peak | 33 ms / 443 ms |
| MVDR, same ping (default and non-default sub-bands, block, loading) | within 9e-7 of the peak | 280 ms / 405 ms |
| MVDR against a jammer: target over the beam floor | 19.4 dB (conventional 5.5 dB), as in Python | |
| Array calibration from five pings: gain, phase, element position | 5e-7 dB, 9e-6°, 5e-9 m; recovers injected errors within 0.02 dB, 1°, 0.3 mm | 4.7 ms / 12 ms |
| Live chain per ping with `beamformer: farfield` / `mvdr` (C++ engine against Python engine) | same tracks, classes and positions | 0.17 s / 1.4 s; 0.63 s / 3.9 s |
| Paths, 20,000 points: free field, image sources (constant and Rayleigh bottom, walls), sediment refraction | delays identical to 3e-16; amplitudes to 4e-15 | 50,000 points: 1.5–19 ms / 2.6–54 ms |
| Pairing outbound and return paths (1.25 million paths) | bit-identical indices | 54 ms / 214 ms |
| Reverberation, same random numbers, ten cases (line and planar arrays, decimated, passband, moving, beam patterns) | sample for sample within 3e-7 of the largest sample (single-precision FFT) | |
| One ping of `fls_120k_transit` (128 channels, 767 sectors, two boundaries): reverberation / whole ping | whole ping within 3.5e-7 of the peak | 1.9–2.1 s / 6.4–7.6 s; 4.3–4.6 s / 8.7–9.9 s |

The reverberation sum's CUDA build was compiled and run on an L4: ten cases against the
host and against NumPy, and a whole scenario, agree within the tests' 1e-4 of the peak.
Its speed on the device has not been measured.

MVDR gains least: its cost is one matrix product per block, and the build uses no
instruction-set flags, so Eigen runs SSE2 where NumPy's BLAS uses AVX.

Found while porting: the image-source provider dropped a vertical wall's reflection
coefficient on paths that also met a Rayleigh bottom. Fixed in both implementations
(`test_wall_coefficient_applies_to_bottom_bounce_paths_too`); no shipped scenario
combines walls with that bottom, so no result in this file changes.

## Track classification

Source: `tests/python/test_classify.py` (synthetic tracks) and the gallery
(`docs/figures/gallery.json`, the full-size CUDA run on an NVIDIA L4 on `claude/gpu-sonar-suite-u289p5`,
job `6b0d19b56c5d61fff190b8fd`, D-279, with `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` on by default, the 2 s
hyperbolic long-range baseline and D-272's `exp(+i omega t)` reflection phase; range from the leading edge in the flank and
Flank scenes, D-178). Against D-273's gallery (`bd3fa6f0`, `--no-flank-multipath --range-doppler off`): `flank_patrol`
5 -> 3 tracks (`static` 3 -> 1, `multipath` 0 -> 1, `uncertain` 1 -> 0); all other rows identical ("Gallery regenerated
with `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"`" above). Against D-262's gallery (`4720050`, `legacy_d36`),
D-273 moved `fls_120k_transit` 8 -> 5 tracks (`static` 6 -> 4, `uncertain` 1 -> 0),
`flank_far_mover` 3 -> 2 (`multipath` 2 -> 1), `flank_12km` 12 -> 11 (`uncertain` 1 -> 0),
`flank_env_winter_sand_200m` 6 -> 3 (`multipath` 4 -> 2, `uncertain` 1 -> 0), `flank_env_gravel_30m` 3 -> 1
(`multipath` 2 -> 0). Earlier: D-262 vs D-253 moved `flank_env_deep_silt_1000m` 3 -> 2 tracks, `flank_env_winter_sand_200m` +1
uncertain, `flank_12km` 1 multipath -> uncertain, `flank_env_gravel_30m` 2 -> 3; D-253 vs D-178 added 1 false mover on
`fls_170k_traffic` (`sonar-4pon`, explained in D-259) and moved `flank_env_gravel_30m` 3 -> 2.

| Scene | Confirmed tracks | Mover | Static | Line | Multipath | Uncertain | Movers not on a moving object |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fls_120k_transit` | 5 | 1 | 4 | 0 | — | 0 | 0 |
| `fls_170k_transit` | 4 | 1 | 2 | 0 | — | 1 | 0 |
| `fls_330k_transit` | 4 | 1 | 2 | 0 | — | 1 | 0 |
| `fls_120k_cluttered_seabed` | 66 | 1 | 53 | 2 | — | 10 | 0 |
| `fls_120k_rough_surface` | 56 | 8 | 1 | 5 | — | 42 | 6 |
| `fls_170k_traffic` | 13 | 4 | 5 | 1 | — | 3 | 1 |
| `flank_patrol` | 3 | 1 | 1 | — | 1 | 0 | 0 |
| `flank_far_mover` | 2 | 1 | 0 | — | 1 | 0 | 0 |
| `flank_12km` | 11 | 1 | 0 | — | 10 | 0 | 0 |
| `flank_env_winter_sand_200m` | 3 | 1 | 0 | — | 2 | 0 | 0 |
| `flank_env_gravel_30m` | 1 | 1 | 0 | — | 0 | 0 | 0 |
| `flank_env_deep_silt_1000m` | 2 | 1 | 0 | — | 1 | 0 | 1 (the ship is not tracked at its true position) |

In the gallery of D-279 (`FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, `exp_plus_iwt`) the `flank_12km` ship is a
mover at 6.30 ± 0.21 m/s, 2.3 m from its hull (3.5 m from its centre; in D-273's `RANGE_DOPPLER = "off"` 0.3 m and 2.6 m;
in D-262's `legacy_d36` 6.13 ± 0.24 m/s, 1.1 m and 7.2 m; in D-253's 1 s sweep 5.67 ± 0.50 m/s, 2.1 m and 10.9 m);
`flank_patrol`'s submarine is a mover at 3.02 ± 0.03 m/s, 0.3 m from its outline (3.11 ± 0.05 m/s, 0.9 m in D-273), the
wreck static at 5.6 m from truth (0.06 ± 0.07 m/s; 14.1 m in D-273, 3.4 m in D-262). Regenerated with D-178 (L4, job 6b054768c97b8ed4fcd78015): the counts and every flank
position equal the gallery seed of D-178's ten-seed run; against the D-174 gallery only
`flank_far_mover` changed (4 -> 3 tracks, one multipath fewer) and `flank_patrol` is new. The
`flank_12km` ship is a mover at 5.66 ± 0.50 m/s, 2.1 m from its hull (9.8 m from its centre);
`flank_patrol`'s submarine a mover at 3.02 ± 0.02 m/s (true 3.0), 1.0 m from its outline, the wreck
static. Regenerated with D-164, D-171 and D-172, after D-156 and D-157 (L4, job
6b05051fc97b8ed4fcd725d4): the counts equal the gallery seed of `classify_rules_eval_afe0806.json`. `fls_120k_rough_surface`
keeps 6 movers off a moving object (13 before D-157; sonar-9ir); the `flank_12km` ship was a mover at
5.68 ± 0.50 m/s, 2.1 m from its hull (D-172). Every named object that is tracked is in its true
class. The rest of this paragraph is of the D-155 gallery (L4, job 6b01577eefaf5e14f4b49804). The
ship in `flank_12km` is one mover at 6.05 ± 0.35 m/s (true 6.0), 68 m from truth, with its eleven other tracks its multipath; before D-155 its scored track was
`uncertain` (3.3 ± 0.5 m/s) among 4 movers, 4 multipath and 4 uncertain tracks. The anchored boat in
`fls_170k_transit` and the pinnacle in `fls_120k_transit` are `static` (scored by their established
track, D-155). `fls_120k_rough_surface` kept 13 movers off a moving object (issue sonar-9ir). Twenty
tracks of pure position noise (1 m) give no movers.

That gallery predated D-156 (detections at their reflection time). Ten-seed effect of D-156 on the
same scenes, gallery pipeline (`docs/benchmarks/classify_rules_eval_c148f56.json` against
`classify_rules_eval_a479519.json`; L4, job 6b017453efaf5e14f4b4ecc2): no target class changes,
false movers 158 -> 152, `flank_12km` report error at the last ping (median over seeds) range
|11.8| -> |4.4| m and cross-range -54.6 -> -32.0 m (seed 56: +9.0 -> -91.4 m, track hopping),
`fls_170k_traffic` `boat_closing` 3.2 -> 4.6 m from the boat's centre (its detections are on its propeller, 5.3 m astern of amidships; outline error 0.00 m; D-169).
The live chain at 12 km (`configs/deploy/flank_vehicle.yaml`, seeds 51-60, host; Python, C++
and `sonar_live` within 5e-6 m of each other): range error +49.7 -> +49.5 m, cross-range -23.1 ->
+26.1 m, total 55.1 -> 56.2 m, speed 6.1 m/s in both (true 6.0) (sonar-2hz). `flank_patrol`
(seeds 17-26, host): submarine cross-range +5.6 -> -0.3 m, report error 29.3 -> 29.5 m (a +29 m
range bias, sonar-a98), wreck 7.6 m in both, small vehicle never tracked.

D-157 (the classifier fits the measured positions; `cfar.range_estimate: first` opt-in; extended
objects scored from their outline). Live chain at 12 km, seeds 51-60, mean (Python and C++ within
5e-6 m):

| run | range (m) | cross-range (m) | to the hull (m) | to the centre (m) | speed (m/s, true 6.0) |
| --- | --- | --- | --- | --- | --- |
| before (b5d75b8) | +49.5 | +26.0 | 49.4 | 56.1 | 6.1 |
| measured-position fit (default) | +50.6 | -23.2 | 50.7 | 56.0 | 6.4 |
| and `range_estimate: first` | +0.9 | -23.3 | 1.0 | 23.3 | 6.3 |

Gallery pipeline, ten seeds of twelve scenes (`docs/benchmarks/classify_rules_eval_afe0806.json`;
L4, job 6b02383cefaf5e14f4b6fe35): targets in their class 195 -> 194, false movers with the rules
off 152 -> 94; the loss is `fls_120k_cluttered_seabed` seed 69, `boat_under_way` a line (a mover
with `row_snr_db 6`). `flank_12km` median report error from the centre 35.4 -> 52.7 m, from the
hull 8.2 m. `flank_patrol` (seeds 17-26): submarine 29.5 -> 28.0 m, one false mover (seed 4).

## Simulator calibration against a log with hidden settings

Source: `tests/python/test_simcal.py`; see `SIM_CALIBRATION.md`. The first four rows are what
the test prints at the tree of D-181 (CPU, 2026-11-24, `pytest tests/python/test_simcal.py -s`);
which change moved them from the first values was not traced. The SAS rows below are the
first values and were not updated: the same run prints 647 and 8450 per m² and cells of 6.5
and 5.8 cm².

| Quantity | Hidden | Found |
| --- | --- | --- |
| Bottom strength offset, absolute log | +6.0 dB | +5.9 dB (was +6.1 when first written) |
| Surface strength offset | −4.0 dB | −4.0 dB |
| Ambient noise level | 38.0 dB re 1 µPa²/Hz | 38.6 dB (was 38.0) |
| Fit misfit | — | 0.16 dB RMS (was 0.17) |
| Bottom minus surface offset, log scaled by an unknown 37 dB | 10.0 dB | within 1.5 dB |
| Seabed density from SAS image speckle, sparse / dense | 400 / 6000 per m² | 620 / 8000 per m² |
| Speckle cell area | 5.2 cm² (design) | 5.6 to 6.6 cm² |

The logs come from the same simulator, so these numbers show the method works, not how
well the simulator's models fit a real sea.

## Sea surface: frame and band depth

Source: `tools/rough_surface_bands.py`, `docs/figures/rough_surface_bands.json` (regenerated at commit `e10b17f`,
water at 1496.8 m/s: band depths 12.1 / 10.7 / 8.6 dB and correlation 0.38 at 1500 m/s).

| Quantity | Result |
| --- | --- |
| Pattern shift in the world frame over 1 s, waves frozen, sonar advancing 2 m | 0 m (correlation 0.37 after detrending, fresh speckle each ping) |
| The same, waves travelling | 10 m ahead, 2 m to port |
| Band depth against flat water: two regular trains / irregular sea / with small-scale roughness | 12.0 / 10.8 / 8.5 dB |

## Results since decision D-82: what the next sections are

Everything from here to "Not yet measured" was measured after `DECISIONS.md` D-82, on the
CPU (host) backend in the development container unless a GPU is named. Each table names
the command or the committed file that produces it. The measurements were made on the
work-package branches at the time; **the full CPU suite and a GPU job have not been rerun
on the final tree** (`STATUS.md`, "State of verification of this tree"). Where a number
was first quoted in a hand-back report and a committed generated file also holds it, the
committed file's value is the one printed here.

Illustrative inputs are named as such where they occur: no target strength, source level,
trial-site profile or seabed in these tables is a measurement.

## Every stage with a CUDA backend on an L4 (`tools/gpu_benchmark_all.py`)

Source: `docs/benchmarks/gpu_benchmark_all_l4_15f1121.md` (first run, tree `15f1121`; `gpu_benchmark_all_l4.md` now holds
the `e10b17f` rerun) and
`docs/benchmarks/gpu_benchmark_all_l4_batched.md` (after the batched reverberation and
beamformer kernels, tree `3383429`; its header shows an empty commit field because the
job ran from a tarball). NVIDIA L4 through Hugging Face Jobs; host is an AMD EPYC 7R13
with 8 threads; best of three after a warm-up; agreement is the relative rms difference
between host and CUDA outputs. Command:
`GPUSONAR_JOB=benchall GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 tools/gpu_job.sh`.
The second job also ran 340 selected tests first, all passing, and 93 CUDA cases with no
error.

A third run, on commit `d9cb5b7` after the detector, ray, coverage and deployment-default
merges (`docs/benchmarks/gpu_benchmark_all_l4_d9cb5b7.md`), followed a full-suite job on the
same GPU (1477 passed, 24 skipped). Its 93 cases ran with no error and agree with the table
below to a few per cent, except the live chain on the device. With the backprojection map
it takes 0.0155 s a ping for one row instead of 0.0095 s (two rows 0.0275 against 0.0209,
three rows 0.0380 against 0.0307), and with the far-field beamformer 0.0199 s instead of
0.0127 s; the MVDR chain (0.201 s) and all host times are unchanged. The cause has not been
measured.

| Stage, case | Host, s | CUDA, s | Speed-up | Host-CUDA rel. rms |
| --- | --- | --- | --- | --- |
| Echo synthesis, `fls_120k_transit` (4 pings, 128 channels, 1,691 scatterers) | 5.62 | 0.559 | 10.0× | 6.6e-7 |
| Echo synthesis, `minefield_sas` (20 pings, 14,870 scatterers; the scene before D-171, which now draws 20,558: not re-timed) | 14.30 | 0.337 | 42.4× | 8.1e-7 |
| Echo synthesis, flank array, sampled m-sequence pulse | 13.52 | 0.700 | 19.3× | 3.9e-7 |
| Echo synthesis, one ping of 20 points (`point_grid_fls_300k`) | 0.0096 | 0.0468 | 0.21× | 4.5e-8 |
| Backprojection, SAS, 200 pings, 1.5 million pixels (one call / session) | 11.91 / 11.75 | 0.346 / 0.184 | 34.5× / 64.0× | 1.8e-7 |
| Backprojection, FLS, 1.6 million pixels | 1.19 | 0.0434 | 27.4× | 3.5e-6 |
| Baseband conversion, `sas_auv` raw | 0.954 | 0.0155 | 61.5× | 3.3e-7 |
| Pulse compression, `sas_auv` | 0.0454 | 0.0071 | 6.4× | 3.1e-7 |
| CFAR, 241 bearings × 8,000 cells | 0.0620 | 0.0083 | 7.5× | 0 |
| Sparse Bayesian bearing gate, 24 gates | 2.15 | 1.10 | 2.0× | 0 |
| Live chain, one row, C++ engine, backprojection map, per ping (first run, tree `15f1121`, before the multiscale detector) | 0.149 | 0.0095 | 15.6× | 3.2e-7 |

The live-chain row is not the current figure. `docs/benchmarks/gpu_benchmark_all_l4.json`
(tree `e10b17f`, with the multiscale detector of D-93 on the CPU) holds 0.1514 s on the host
and 0.0155 s on the device for one row (9.8×, rel. rms 3.4e-7), 0.0282 s for two rows and
0.0395 s for three. With the multiscale statistic on the device (D-150) the chain as
deployed takes 12.73 / 25.92 / 37.52 ms a ping
(`docs/benchmarks/live_chain_ablation_l4_b2a918e.json`; "Performance"). These live-chain cases leave
the board synchronisation stage out (ideal clocks); with it, on the Flank trials, see "Performance",
first paragraph (D-191, D-192, D-195).

Small cases are slower on the device (the 20-point ping above): the transfer costs more
than the work.

**Reverberation, before and after the batched kernels.** The first run showed the device
giving almost nothing (1.0 to 1.3 times): it had only the steering sum, under 10 % of the
kernel. "Host before" and "CUDA before" are the first file, the others the second.

| Kernel (`sim_reverb_accumulate`), case | Host before | CUDA before | Host now | CUDA now | CUDA now against host now |
| --- | --- | --- | --- | --- | --- |
| monostatic flank, 1,176 components | 1.46 s | 1.22 s | 1.45 s | 0.260 s | 5.6× |
| moving FLS, 1,536 | 1.36 | 1.01 | 1.32 | 0.189 | 7.0× |
| K-distributed flank, 392 | 0.479 | 0.396 | 0.472 | 0.083 | 5.7× |
| bistatic, moving platforms, 25,540 | 15.30 | 14.63 | 9.92 | 1.41 | 7.0× |
| bistatic with scatterer motion, 58,576 | 57.46 | 55.84 | 27.32 | 3.09 | 8.8× |
| bistatic over bathymetry, 3,528 | 4.54 | 3.84 | 4.25 | 0.659 | 6.4× |

| Whole reverberation generator, case | Host before | CUDA before | Host now | CUDA now | Speed-up now |
| --- | --- | --- | --- | --- | --- |
| monostatic flank | 4.33 s | 4.07 s | 3.59 s | 0.870 s | 4.1× |
| moving FLS | 2.62 | 2.29 | 2.27 | 1.04 | 2.2× |
| bistatic, moving platforms | 23.70 | 23.03 | 13.99 | 4.71 | 3.0× |
| bistatic with scatterer motion | 73.32 | 71.61 | 34.02 | 8.29 | 4.1× |
| bistatic over bathymetry | 10.19 | 9.45 | 7.94 | 3.65 | 2.2× |

Host outputs are bit-identical before and after (the full `sst_pursuit` reverberation
matched the earlier build exactly). The random draws stay in NumPy by design (D-61), now on
threads: 8.4 million deviates take 81 ms on one thread and 23 ms on eight.

**Beamformers per ping** (C++ chain, 241 bearings × 15,467 samples; host → CUDA):

| Rows | Far field | MVDR |
| --- | --- | --- |
| 1 | 0.192 → 0.0127 s (15.1×) | 1.67 → 0.200 s (8.4×) |
| 2 | 0.402 → 0.0281 s (14.3×) | 3.48 → 0.406 s (8.6×) |
| 3 | 0.586 → 0.0415 s (14.1×) | 5.17 → 0.608 s (8.5×) |

In the first run both beamformers had no device code (1.0 to 1.07 times). The Python
engine's far-field beamformer went from 3.03 s in NumPy to 0.197 s on the host through the
C++ code and 0.0205 s on the device.

**Whole scenarios** (host / CUDA, first run → second run):

| Scenario | Host, s | CUDA, s |
| --- | --- | --- |
| `sst_pursuit` | 12.02 → 6.99 | 11.64 → 2.44 |
| `flank_sst_shallow` | 23.90 → 22.28 | 9.76 → 3.15 |
| `flank_sst_spread` | 58.0 → 57.0 | 9.12 → 4.69 |
| `flank_12km` (Bellhop) | 118 → 117 | 34.1 → 29.3 |
| `flank_far_mover` (Bellhop) | 137 → 135 | 31.1 → 19.8 |

Not sped up, with the reason: the host kernel's transforms (bit-identity forbids another
length); the random draws; the reverberation's power geometry (8.3 s of the Bellhop
`flank_12km` run, 28 % of its CUDA time); the conventional bearing gate (host).

## The long-range detector: thresholds, detection probability, false alarms

Source: `tests/python/test_detector.py`, `tests/cpp/test_detector.cpp`; the tables are from
the detector work package's runs through the C++ chain and are restated in
`DEPLOYMENT.md`, "The detector". The statistic and its closed forms are in D-93 to D-96.

**Detection probability against one row's budget SNR** (point echo; 50 pings a level for
one row, 20 for three; closed form in brackets). "Old" is the earlier cell-mean detector
(`cell_statistic: mean`).

| One row's SNR, dB | 11 | 12.5 | 14 | 15.5 | 17 | 18.5 | 20 | 21.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 row, new | 0 (0.01) | 0.08 (0.05) | 0.32 (0.22) | 0.56 (0.58) | 0.98 (0.92) | 1 | 1 | 1 |
| 1 row, old | 0 | 0 | 0 | 0 | 0 (0.002) | 0.24 (0.08) | 0.58 (0.62) | 0.92 (0.95) |
| 3 rows, new | 0.45 (0.44) | 0.95 (0.83) | 0.95 (0.99) | 1 | 1 | | | |
| 3 rows, old | 0 | 0 | 0 | 0 | 0 | | | |

A point echo needs 15.1 dB of one row's SNR for a detection probability of 0.5 where the
old detector needed 19.7 dB, with one, two or three rows alike (its threshold did not move
with rows). The best this architecture can do for a point echo at the same budget is
12.5 dB; the 2.6 dB between are the Hann aperture window (1.76 dB), the echo falling
between map samples (0.5 dB), and the second test and search factor (0.3 dB). These are
from before the detector recount of D-134, which added 0.11 to 0.15 dB ("Six fixes after
the first whole-suite run").

**What each build's detector needs** (`buildspec.detection`, from
`live.budget_threshold_db`; `docs/DESIGN.md` prints the same):

| Build | Rows | One row's SNR for a detection probability of 0.5 / 0.9 |
| --- | --- | --- |
| `flank_face_1x32` | 1 | 15.8 / 17.4 dB |
| `flank_face_2x32` | 2 | 13.2 / 14.8 dB |
| `flank_face_3x32` | 3 | 11.8 / 13.4 dB |
| `flank_static_2x32` | 2 | 13.0 / 14.6 dB |
| `flank_static_3x32` | 3 | 11.5 / 13.1 dB |
| `flank_testauv_1x32` | 1 | 15.3 / 17.0 dB |

These are the values since D-134; before it each was 0.11 to 0.15 dB lower (both to two
decimals in "Six fixes after the first whole-suite run").

**Extended echoes** (Monte Carlo of the statistic alone; total energy needed for a
detection probability of 0.5, stated as a point's peak SNR):

| Extent | Old | Sample and cell (default) | + 8 m mean | + 8 m and 32 m means |
| --- | --- | --- | --- | --- |
| point | 18.0 dB | 13.0 | 13.1 | 13.2 |
| 5 m | 20.8 | 16.3 | 15.0 | 15.1 |
| 20 m | 25.0 | 20.2 | 17.9 | 16.9 |
| 100 m | 30.5 | 25.4 | 23.0 | 20.6 |

The longer means are an option, not the default (D-97): with them `flank_patrol` gives a
fourth, `uncertain` track against three targets.

**Scenarios through the chain, old → new** (both engines give the same lines; detections
per ping, strongest `snr_db`, tracks at the last ping). Measured before source levels
became RMS (D-102) and the noise took its spectrum (D-103); levels have risen 3 dB since.

| Scenario | True targets | Old | New (default) |
| --- | --- | --- | --- |
| `flank_testauv_trial_1row` | 1 | 1, 48.7 dB, static | 1, 52.7 dB, static |
| `flank_static_trial_2row` | 1 | 1, 32.7, static | 1, 37.0, static |
| `flank_static_trial_3row` | 1 | 2 to 3, 68.7, 2 static | 1, 73.8, 1 static |
| `flank_elevation_free` | 3 | 3, 38.5, 3 static | 3, 44.7, 3 static |
| `flank_12km` (image-source stand-in) | 1 | 3 of 6 pings, 13.7, `uncertain` from ping 5 | every ping, 17.5, `mover` from ping 3 |
| `flank_12km_2row` | 1 | never detected | every ping, 14.7, `mover` from ping 3 |
| `flank_12km_3row` | 1 | 1 of 6 pings, 11.9, no track | every ping, 15.9, `mover` from ping 3 |
| `flank_elevation_shallow` (multipath) | 1 | 1, 43.4, static | 1, 49.3, static |
| `flank_face_2row_shallow` (multipath) | 1 | 1, 34.5, static | 1, 37.7, static |
| `flank_target_1km` (Bellhop, 1 ping) | 1 | 4 detections, 18.5 | 1 detection, 27.0 |
| `flank_patrol` (Bellhop) | 3 | 3 to 5, 30.9; mover, static, multipath, uncertain | 3 every ping, 36.5; mover, mover, static |

Two close targets: 30 m apart in range give two detections and two tracks, 6 m one; 10
degrees apart two, 1.5 degrees one. Stated resolution: two echoes are two detections
beyond 20 m in range or 7.9 degrees in bearing.

**False alarms on noise-only pings.** Two measurements, on different trees:

| Budget a ping | 3 | 1 | 0.3 | 0.1 |
| --- | --- | --- | --- | --- |
| One row, 120 pings a case (budget package, 0.8 km window) | 2.78 | 1.07 | 0.36 | 0.16 |
| Three rows, the same | 3.37 | 1.22 | 0.40 | 0.125 |
| One row (detector package, 12 km window) | 3.3 | 1.3 | 0.35 | 0.12 |
| Three rows, 90 pings (detector package) | 3.8 | 1.7 | 0.47 | 0.22 |

The later measurement puts three rows at 1.1 to 1.3 times the budget, the earlier at about
twice. The per-sample false-alarm probability is right for both row counts (exceedances
1.02 to 1.07 times the design); the excess comes from the search factor and the cell
mean's looks (`STATUS.md`, open item 14). At the default budget (one false detection in a
thousand pings) 220 one-row noise pings gave none, and 90 three-row pings gave one.
Superseded: the search factor and the looks were since replaced and measured again on 400
and 300 pings per row count ("Six fixes after the first whole-suite run", D-134).

**Timing** (C++ chain, host, 2 threads, median seconds per ping, old → new): `flank_12km`
0.603 → 0.619; `flank_12km_3row` 1.775 → 1.788; `flank_static_trial_3row`
1.644 → 1.576; `flank_patrol` 1.333 → 1.306. No measurable cost.

## The 12 km margins with the detector's threshold (old → new, per build)

Source: `tools/design_report.py` → `docs/DESIGN.md` Secs. 5 and "12 km design point";
`tools/flank_range_study.py` → `docs/design/flank_range_study.json`;
`tests/python/test_buildspec.py`, `test_design.py`. Reference ship (+25 dB, a
placeholder), free field, 5 m/s wind, spherical spreading and absorption. "Old" is the
typed 13 dB at the summed map with a closed-form row gain of 0, 2.4 or 3.7 dB. "New" is one
row's SNR against what the build's own detector needs for a detection probability of 0.5
on one ping, rows included (D-117).

| Build | Rows | Margin at 12 km, old → new | Detection probability at 12 km | Reach, ship, old → new (at 0.9) | Reach, small target (+5 dB), old → new |
| --- | --- | --- | --- | --- | --- |
| `flank_face_1x32` | 1 | +1.6 → -1.0 dB | 0.24 | 12.8 → 11.5 km (10.8) | 5.3 → 4.7 km |
| `flank_face_2x32` | 2 | +4.0 → +1.5 dB | 0.89 | 14.0 → 12.8 km (12.0) | 6.0 → 5.3 km |
| `flank_face_3x32` | 3 | +5.4 → +3.0 dB | 0.99 | 14.7 → 13.5 km (12.7) | 6.4 → 5.7 km |
| `flank_static_2x32` | 2 | -6.0 → -8.2 dB | 0.00 | 9.4 → 8.5 km (7.9) | 3.7 → 3.3 km |
| `flank_static_3x32` | 3 | -4.7 → -6.7 dB | 0.00 | 9.9 → 9.1 km (8.5) | 3.9 → 3.5 km |
| `flank_testauv_1x32` | 1 | -10.6 → -12.7 dB | 0.00 | 7.7 → 7.0 km (6.4) | 2.9 → 2.6 km |

One row's SNR at 12 km is 14.6 dB on every face build. The two-row margin is +1.55 dB,
which the detector package's own table rounded to +1.6 and `DESIGN.md` prints as +1.5.
The source level is "not chosen" for the test AUV and the static array; their rows use the
face's 197 dB. Since the detector recount (D-134) the "new" margins are -1.1 / +1.4 /
+2.9 dB and the probabilities 0.22 / 0.87 / 0.99 on the face; the table as it stands now
is in "Six fixes after the first whole-suite run".

Other consequences, from the same files:

- At 194 dB with a 1 s pulse three rows have 0.0 dB of margin (detection probability
  0.50; it was +2.4 dB) and two rows -1.5 dB (0.16; it was +1.0 dB). Since D-134: -0.1 dB
  (0.46) and -1.6 dB (0.13).
- Depth plan, three rows, deep non-ducting water, ship: the best own depth is still 225 m;
  the margin there goes from +11.3 to +9.0 dB, and the band of own depths that hold it
  narrows from 110–280 m to 125–265 m (one row: from 140–260 m to 165–250 m). These are
  from before the detector recount of D-134; the planner was not regenerated
  (`STATUS.md`, open item 37).
- Through the chain (`tools/flank_12km_study.py` → `docs/design/flank_12km.json`): the
  ship is detected on 6 of 6 pings in the image-source, noise-only and Bellhop cases with
  one, two and three rows, with a mover track confirmed at ping 3 in each, and with one
  and two rows at 12 km in the gravel and winter-sand waters; it is not detected in
  `deep_silt_1000m` or `summer_mud_60m`. In Bellhop's field one detection spans 112 to
  118 m and its first arrival is within 4 m of the ship. The file has since been
  regenerated with the shipped deployment files and three rows in every water ("Six fixes
  after the first whole-suite run").

## The link budget against the chain: where the gap went

**This section is noise-only**: a point target in free field and noise. The link budget and the
coverage model now have a reverberation term (issue `sonar-w2w3`; `gpusonar.reverb_budget`,
`SonarEquation(reverberation_db=...)`, `coverage.reverberation`), used where a scene or configuration
gives the boundaries' scattering; a budget without it is optimistic where reverberation dominates. For
`flank_patrol` (full size, seed 17, one ping; `tests/python/test_reverb_budget.py`), each target's clean
echo peak over the mean background on its beam, measured / with the term / noise-only (dB): submarine
26.6 / 28.8 / 48.8, small vehicle 6.9 / 10.3 / 34.6, wreck 29.4 / 28.6 / 46.0 (before the echo fix of
2026-11-26: 26.5, 10.0, 24.7 with the term, worst 4.7 dB, rms 3.3); the same targets as stationary points
(the submarine one +16 dB point, the vehicle stopped) measure 28.3, 10.2, 29.4, within 0.9 dB of the
prediction (rms 0.6). Reverberation over noise measured / predicted 19.7 / 19.9, 24.5 / 24.3, 16.7 / 17.4. The six rays
were not the cause (D-227: 6 to 1000 arrivals move the predictions by under 0.15 dB): the wreck, 2 m above the bed,
lost its bottom-reflected paths' interference when they added as power; what is left in the scene as shipped
is the targets' motion (the vehicle's 2 m/s costs its 1 s LFM 3.4 dB) and extent (the submarine's highlights,
1.7 dB), which a coverage class does not have. D-198's figures (3.8 to
5.1 dB, the gallery's 4 m cells and CFAR) are a different measure of the same scene.

Source: `tools/surface_image_validation.py --only-chain` →
`docs/design/surface_image_validation.json` (`through_chain`); a point target at 12 km in
free field, one row, 12 pings.

| State of the tree | Chain's detector reads | Budget | Gap |
| --- | --- | --- | --- |
| before source levels were RMS (D-102), old detector | 32.5 dB | 44.6 dB | 12.2 dB |
| after D-102 | 35.5 dB | 44.6 dB | 9.1 dB |
| after the multiscale detector (D-93), as committed | 41.40 dB | 44.64 dB | 3.24 dB |

The convention accounted for exactly 3.01 dB. The 3.24 dB that remain:

| Term | dB | Where it belongs |
| --- | --- | --- |
| Hann aperture window | -1.76 | inside the detector's threshold |
| This echo's place between map samples | -1.06 | inside the threshold as its mean, -0.51 |
| Sweep taper with the absorption's slope across the band | -0.26 | left out by the budget |
| Noise spectrum's slope across the band | -0.13 | left out by the budget |
| Row gain across the band | -0.06 | left out by the budget |
| Sum | -3.27 | |
| Unexplained | +0.04 | |

So the budget is 0.45 dB kind; the three terms are stated and not added (D-117).

## Source levels as RMS, and baseband noise with the array's coherence

Source: `tests/python/test_source_level.py`, `test_baseband_noise.py`;
`tools/direct_sound_study.py` → `docs/design/direct_sound_study.json`.

**D-102 (RMS).** Every echo, reverberation and direct-arrival amplitude of a calibrated
sonar rose 3.01 dB against unchanged noise. Link budgets did not move: they always took
the number as RMS. Consequences for overload by the projector's direct sound, as
configured (197 dB, sensitivity -208 dB re 1 V/µPa, gain 43 dB, full scale 2.61 V: all
flagged unconfirmed):

| Quantity | Before | After |
| --- | --- | --- |
| Three-row face, nearest hydrophone (1.69 m from the projector) | 19.1 dB over full scale | 22.1 dB |
| Three-row face, farthest hydrophone (6.37 m) | 7.6 dB | 10.6 dB |
| Distance at which the direct sound falls to full scale | 15.3 m | 21.6 m |
| `flank_testauv_direct_overload_gain_switch`, headroom with the gain held down | 5.8 dB | 2.8 dB |

All 96 hydrophones of the face are overloaded during the pulse. From the same file: the
static frame's nearest hydrophone (0.26 m) is 38.3 dB over, the test AUV's (0.30 m)
37.0 dB over.

**D-103 (noise).**

| Case | Earlier draw (white, independent) | Now |
| --- | --- | --- |
| Array gain, 32 hydrophones at 5 kHz, 0.09 m pitch (closed form N²/ΣΓ, matched by measurement) | 15.05 dB | 13.0 dB |
| The same, 0.15 m pitch | 15.05 dB | 15.0 dB |
| Chain target SNR, `flank_testauv_trial_1row` | 53.2 dB | 50.8 dB |
| Chain target SNR, `flank_face_2row_shallow` | 37.0 dB | 36.7 dB |

One track either way in both chain cases (measured before the detector merge). Record
noise power rose 1.2 dB on both, because the 8 kHz-wide band reaches down to 1 kHz.
`coherence: independent, spectrum: flat` reproduces the earlier draw sample for sample.

## The environment schema: identity before and after

Source: the environment work package's comparison of commit `4897a29` with baseline
`a1a3baf` (harness and hashes in the session scratch area, not in the repository).

| Check | Result |
| --- | --- |
| Explicit configuration of all 69 scenarios then present | equal |
| Bellhop's input file and provider settings, 15 eigenray scenarios | byte-identical |
| First-ping record hashes, 138 scenario-engine pairs | 129 identical, 0 different, 9 not run |
| Full-length record hashes | 8 of 138 pairs, all identical |

What the energy rule of D-105 would keep where a scenario states a bounce order is
tabulated in D-105.

## Depth from multipath timing

Source: `PYTHONPATH=python python3 tools/multipath_depth_study.py` →
`docs/design/multipath_depth_study.json`; `tests/python/test_multipath_depth.py`. One-row
face sonar at 225 m, flat surface, ambient noise at 5 m/s wind, 36 pings a case; the water
is taken as known, so the sigma is the fit's own.

| Target depth | Range | rms error, strongest arrival at about 17 dB / 26 dB | Worst at 17 dB | Median sigma | Track of 6 pings, rms |
| --- | --- | --- | --- | --- | --- |
| 150 m | 1 km | 0.02 / 0.01 m | 0.03 m | 0.10 m | 0.25 m |
| 150 m | 3 km | 0.02 / 0.02 | 0.11 | 0.29 | 0.25 |
| 150 m | 6 km | 0.08 / 0.02 | 0.27 | 0.58 | 0.25 |
| 150 m | 12 km | 2.79 / 0.13 | 8.85 | 1.81 | 1.25 |
| 40 m | 1 km | 0.02 / 0.02 | 0.03 | 0.10 | 0.25 |
| 40 m | 3 km | 0.34 / 0.04 | 2.04 | 0.29 | 0.25 |
| 40 m | 6 km | 0.69 / 0.09 | 4.05 | 0.58 | 0.25 |
| 40 m | 12 km | 0.24 / 0.23 | 0.28 | 1.18 | 0.25 |

A depth was given on every ping except 3 % at 40 m, 12 km, 17 dB. Truth was inside two
sigma in 94 to 100 % of pings. Near the threshold at 12 km a depth was given on 22 % of
pings at 11.9 dB, 82 % at 14.7 dB, all at 17.6 dB.

**What an unknown sound-speed gradient adds** (first-order rule, own depth 225 m), next to
the stacked rows:

| Range | Multipath depth, 150 m target, gradient unknown by 0.05 / 0.005 per second | Stacked-row depth, refraction, same | Stacked-row depth, angle noise alone, 13 / 20 dB |
| --- | --- | --- | --- |
| 1 km | 6.7 / 0.7 m | 17 / 1.7 m | 7 / 3 m |
| 3 km | 60 / 6 | 150 / 15 | 21 / 9 |
| 6 km | 240 / 24 | 600 / 60 | 42 / 19 |
| 12 km | 960 / 96 | 2400 / 240 | 85 / 38 |

The rule, τ_refracted/τ_flat − 1 ≈ r²g/(2c(z_own + z_target)), against the ray code in
isothermal water, 50 m and 120 m: 3.4 % at 1 km (rule 3.3 %), 32 % at 3 km (30 %), 143 % at
6 km (120 %).

Other cases: no false depth in 140 single-arrival echoes; noise-only windows exceed the
threshold in 0.5 to 2 %. In 100 m over sand, a 70 m target at 2 km reads 70.1 m with the
bottom in the pattern and 99.7 m without (flagged `bottom_unmodelled`). With two rows at
6 km the multipath depth (150.1 ± 0.6 m) selects the true elevation among five possible
ones on both engines. Where it fails is in `STATUS.md`, open items 9, 10 and 13 (item 10,
the test AUV in 30 m of water, now answers `unresolvable`). Time: 20
to 45 ms per examined detection at 6 to 12 km, 80 ms at 3 km, 0.2 s at 1 km, one core.

## Depth by rung: what the profile knowledge is worth

Source: `PYTHONPATH=python python3 tools/refraction_depth_study.py --bellhop` →
`docs/design/refraction_depth_study.json`; `PHYSICS_NOTES.md` Sec. 28. Five illustrative
waters, two targets each, measurement taken as exact, truth from an independent midpoint
ray integration. Cells are median |error| / median sigma in metres; a count in brackets is
the number of cases with a depth where it is not all of them. A "rung" is one level of
knowledge of the sound-speed profile on the chain's ladder (`elevation.profile`).

**The true water limits everything first.** Of ten cases a direct path exists in 10 at
1 km, 5 at 3 km, 3 at 6 km, 2 at 12 km; a direct and a surface path together in 10, 5, 3
and 0.

Single row, depth from multipath timing:

| Rung | 1 km | 3 km | 6 km | 12 km |
| --- | --- | --- | --- | --- |
| nothing but the sound speed at the vehicle | 3.0 / 6.5 | 18.2 / 63 | 47 / 306 (2 of 3) | none |
| isothermal water assumed | 2.9 / 6.3 | 22.1 / 33 (3 of 5 within two sigma) | 0.0 / 110 | none |
| profile sampled 10 m about own depth | 2.7 / 6.5 | 18.2 / 61 | 32 / 297 (2 of 3) | none |
| profile sampled through the whole column | 0.0 / 0.0 | 0.0 / 2.6 | 0.0 / 3.9 | none |
| the true profile supplied | 0.0 / 0.0 | 0.0 / 2.5 | 0.0 / 3.9 | none |

Stacked rows, elevation traced by arcs:

| Rung | 1 km | 3 km | 6 km | 12 km |
| --- | --- | --- | --- | --- |
| nothing but the sound speed at the vehicle | 5.7 / 17 | 51 / 150 | 156 / 442 | 802 / 1549 |
| isothermal water assumed | 0.7 / 17 | 0.0 / 150 | 0.0 / 599 | 14 / 1396 |
| profile sampled 10 m about own depth | 8.7 / 15 | 37 / 126 | 167 / 360 | 790 / 1645 |
| whole column, or the true profile | 0.0 / 1.1 | 0.0 / 12.5 | 0.0 / 18 | 0.0 / 8.9 |

Both fused: 4.2 / 11.6, 34 / 106 and 104 / 414 m at 1, 3 and 6 km with only the local
speed; 0.0 / 0.9, 0.0 / 7.8 and 0.0 / 12 m with the whole column. No fusion at 12 km.

**The estimator itself on pings simulated with Bellhop** (deep profile, vehicle at 225 m,
one row), depth ± sigma in metres:

| Target, range | Flat boundaries, no profile | Rays, local speed only | Rays, whole column | Rays, true profile |
| --- | --- | --- | --- | --- |
| 150 m, 1 km | 149.7 ± 6.7 | 149.1 ± 7.9 | 149.4 ± 0.1 | 149.4 ± 0.1 |
| 150 m, 3 km | 146.4 ± 59 | 145.9 ± 60 | 149.4 ± 0.2 | 149.4 ± 0.2 |
| 150 m, 6 km | 131.3 ± 221 | 131.0 ± 221 | 147.0 ± 3.7 | 147.1 ± 3.7 |
| 150 m, 12 km | 384 ± 1512 | 383 ± 1504 | no depth | no depth |
| 40 m, 1 km | 38.2 ± 2.5 | 38.0 ± 2.8 | 39.9 ± 0.1 | 40.0 ± 0.1 |
| 40 m, 3 km | 21.9 ± 13.3 | 21.8 ± 13.4 | 39.7 ± 0.2 | 39.8 ± 0.2 |
| 40 m, 6 km | no depth | no depth | no depth | no depth |
| 40 m, 12 km | no depth | no depth | **377 ± 18 (wrong)** | no depth |

The 377 m is wrong (truth 40 m): that profile was sampled to 500 m of 1000 m and continued
flat below. It carries the ambiguity flag and `bottom_unmodelled`.

**The ensemble at 3 km** (stage-2 study rerun; gradients -0.15, -0.05 and 0.017 per
second, extents 25, 50 and 100 m; of 8 cases):

| Rung | Within two sigma | Within the ensemble's span | Either |
| --- | --- | --- | --- |
| nothing but the local speed | 6 | 6 | 6 |
| isothermal assumed | 5 | 6 | 6 |
| sampled 10 m about own depth | 5 | 5 | 5 |

The ensemble does not raise coverage of the truth (D-115).

**The first ladder study** (`tools/flank_stage2_study.py` →
`docs/design/flank_stage2.json`; four illustrative profiles, 200 m water, vehicle at
50 m, targets at 20 and 120 m; median / worst depth error in metres):

| Rung | 1 km | 3 km | 6 km | 12 km |
| --- | --- | --- | --- | --- |
| straight line at the local speed | 10.4 / 25 | 50.9 / 122 | 80.4 / 156 | 71.6 / 163 |
| isothermal assumed | 8.9 / 30 | 31.4 / 115 | 43.0 / 95 | 45.7 / 145 |
| mixed layer assumed, layer 25 % too deep | 3.2 / 18 | 8.5 / 105 | 45.8 / 88 | 20.3 / 119 |
| mixed layer, right parameters | 0.0 / 0 | 0.1 / 0 | 0.1 / 0 | 0.4 / 1 |
| sampled 10 m about own depth | 12.6 / 16 | 46.7 / 115 | 51.9 / 167 | 71.0 / 167 |
| sampled through the whole column | 0.0 / 1 | 0.3 / 5 | 0.3 / 19 | 2.1 / 16 |

These rows are from the stage-2 work package's report; they were not re-read from the JSON
for this file.

## The coverage picture: validation

The coverage picture's reverberation term (`coverage.reverberation`, issue `sonar-w2w3`) is in it
where the configuration gives the boundaries' scattering; otherwise the member says
`"reverberation": "not included: <reason>"` and its probabilities are noise-limited, optimistic where
reverberation dominates. Every shipped face and vehicle deployment file now gives it, from its site by the
one rule (`gpusonar.environment.boundary_scattering`: the illustrative shelf's stated Lambert −27 dB bottom,
Chapman-Harris at its 5 m/s wind); the rehearsal file says why it is not included. Validation of the term:
J&R (G.13) for one path each way within 0.2 dB; the rays against the simulator's own integral (image
sources) within 0.3 dB from 1 to 4 km; reverberation over noise against simulated data within 1.3 dB
on `flank_patrol` (2.2 to 3.6 km), `flank_target_10km` (−6.5 measured, −5.2 predicted) and
`flank_env_deep_silt_1000m` (−15.1, −15.4); signal over reverberation on `sst_sediment_reverb` (fluid
sediment) within 0.6 dB at 50 to 120 m (`tests/python/test_reverb_budget.py`).

Source: `tests/python/test_coverage.py`, `test_refraction_rays.py`.

| Against | Agreement |
| --- | --- |
| `lloyd.py` in isovelocity water with a flat surface, two-way factor against its peak figure, targets 4 to 300 m deep, 1 to 13 km | 0.13 dB at most, 0.03 dB median; 0.44 dB with the projector 4 m below the array |
| Rough surface with `apl_1994` bubbles | between `lloyd.py`'s peak and energy figures (up to 2.3 dB above the peak), because the scattered part is added as power |
| Bottom: one-way power sum against the image series with the Rayleigh coefficient | 0.3 dB at the same bounce order |
| A 100 m shelf (duct) | factor 6 to 10 dB against `lloyd.py`'s 9 to 20 dB peak and 20 to 33 dB energy: bottom paths are added as power and limited to three bounces, a cautious choice |
| Bellhop, four stage-2 waters | passes at the test's tolerances: direct-path presence agrees on at least 90 % of points; one-way power within 3 dB at the median and 6 dB on at least 80 %. The exact figures were not recorded |
| `buildspec.budget` and `live.detection_probability` | equal to 1e-6 |
| `flank_12km` (sonar at 10 m, 100 m over sand) | without bottom or water depth: under 0.1 probability, yet the chain detects the ship at 20 to 23 dB; with both: probability 1.0. This is why both are required (D-120) |

## Simulator stage timers and speed-ups (sonar-0kor)

Status: **ours** (measured). Source: `tools/sim_stage_timing.py` through `GPUSONAR_JOB=simtiming`
(`tools/sim_speed_runs.sh`) on Hugging Face Jobs, flavour `a10g-small`, one NVIDIA A10G (23 GB, driver 620.73.04),
CUDA 12.6 image. Job `6b1235b09a452457e186a909`: the stage timers alone (commit `e47767f`), every scene below.
Job `6b123cd29a452457e186b04b`: "before" (`e47767f`) and "after" (`a9db491`: the arrivals reader, the eigenray
lookup, the reverberation setup and the first form of the overlap) in one job on one machine, the same built module
in both trees. Job `6b12486e9a452457e186bb99`: the same "before", `a9db491`, and the final tree (`5045434`: the
overlap in two phases) in one job, and the 6-ping and host runs of the final tree.
Seconds of `simulate_ping` wall time per ping (the stages partition it exactly); "first" holds the one-off Bellhop
run on the eigenray scenes; "later" is the median of the later pings. Not included: Python start-up and imports,
scenario loading before `run_scenario`, the chain. Metal: not run (no Apple hardware); the timers and every
speed-up here are Python-side and reach Metal through the same calls, untimed (`docs/METAL.md`).

**What did not change, or got worse, first.** Nothing made the echo synthesis faster: it was 65 % of a later CUDA
ping on `flank_12km_3row` (15.6 s) and is now 93 % of it; it is 96.5 % of a host ping (568.6 s), and its arithmetic
cannot be changed without changing the record (below). The Bellhop program itself (10.1 to 10.4 s once a run) is
unchanged. On the host the gain is 2 % of a 12 km ping (`flank_12km`, one machine); the final tree's host run of
`flank_12km_3row` on another job instance was 10.4 s slower a ping than the first job's (599.41 against 588.99 s)
although its reverberation was 4.7 s faster: the unchanged synthesis call took 15.1 s longer there (583.71 against
568.59 s), the spread between machines, not the code (the records hash the same). On FLS, SAS and
`flank_12km_deep` the gain is within the noise. CUDA records are not bit for
bit the same from run to run with or without this package (the echo kernel adds with atomic float adds: two runs of
the same tree differ by 4.5e-7 to 6.3e-7 of the peak on `flank_12km_3row`, 1.2e-7 on `fls_120k_transit`), so on
CUDA "the same record" means within that.

**Where the time went before** (job `6b1235b09a452457e186a909`, later ping, s; share of the ping):

| Scene (channels) | Backend | Ping | Echo synthesis | Reverberation (items) | of which power setup | Noise | First ping (Bellhop program + reader) | GPU busy (mean) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `flank_12km_3row` (96), 2 pings | CUDA | 23.98 | 15.60 (65 %) | 7.74 (32 %) | 7.21 | 0.62 | 43.03 (10.37 + 7.36) | 48 % |
| the same, 6 pings | CUDA | 23.91 | 15.60 | 7.68 | | 0.59 | 41.88 | 58 % |
| `flank_12km` (32), 4 pings | CUDA | 13.11 | 5.20 (40 %) | 7.64 (58 %) | | 0.27 | 30.97 | 28 % |
| `flank_12km_3row` with `flank_long_range_3x40` (120), 2 pings | CUDA | 27.83 | 19.50 (70 %) | 7.56 (27 %) | | 0.75 | 45.92 | 54 % |
| `flank_12km_deep` (96, image sources), 4 pings | CUDA | 2.05 | 1.14 (56 %) | 0.28 | | 0.61 (30 %) | 2.15 | 66 % |
| `fls_120k_transit` (128), 3 pings | CUDA | 1.45 | 0.12 | 0.72 (50 %) | | 0.59 (41 %) | 1.64 | 12 % |
| `minefield_sas` (16), 2 pings | CUDA | 0.06 | 0.02 | none | | 0.00 | 0.16 | 0 % |
| `flank_12km_3row` (96), 2 pings | host | 588.99 | 568.59 (96.5 %) | 19.82 (3.4 %) | 7.22 | 0.57 | 604.29 (10.43 + 7.30) | |
| `flank_12km` (32), 2 pings | host | 227.20 | 216.73 (95.4 %) | 10.22 | | 0.24 | 245.19 | |
| `flank_12km_deep` (96), 2 pings | host | 44.19 | 37.23 (84 %) | 6.30 (14 %) | | 0.64 | 44.06 | |
| `fls_120k_transit` (128), 3 pings | host | 7.51 | 3.96 (53 %) | 2.93 (39 %) | | 0.62 | 7.58 | |
| `minefield_sas` (16), 2 pings | host | 1.16 | 1.10 (95 %) | none | | 0.00 | 1.15 | |

The echo synthesis is one `synthesize_into` call; its host preparation, transfers, kernel and read-back were not
timed apart (no timer was added inside the C++). It scales with the channel count (0.1625 s a channel on CUDA at
96, 32 and 120 channels), as the kernel's work does. The reverberation's power setup was a Python loop over every
pair of 64 arrival slots on every ring (`power.pairs` 2.4 s Lambert, 3.8 s Chapman-Harris), plus a Bellhop eigenray
lookup per ring point (0.52 s an item); its C++ or CUDA sum was 0.15 to 0.4 s on CUDA and 6.0 s on the host.

**Before -> after, each change bit for bit** (job `6b123cd29a452457e186b04b`, the two trees on one machine):

| Change (commit) | What it times | CUDA, `flank_12km_3row` | Host, `flank_12km` | Equality evidence |
| --- | --- | --- | --- | --- |
| Arrivals reader, one conversion pass (`ab091c4`) | `bellhop.read_arrivals`, once a run | 7.41 -> 6.26 s | 7.37 -> 6.25 s | values bit for bit against the reader before on a 12 km Bellhop grid and hand-written files (`test_bellhop_reader_speed.py`) |
| Eigenray lookup one step a grid node (`ceccfbd`) | `bellhop.eigenray_lookup` in each reverberation item, a ping | 0.52 -> 0.06 to 0.11 s an item | 0.53 -> 0.06 s an item | bit for bit against the loop over points (same file) |
| Power setup over the rings that carry power (`5c58550`) | `power.pairs`, a ping | Lambert 2.71 -> 1.02 s, Chapman-Harris 3.87 -> 1.36 s | 2.35 -> 1.01 s, 3.69 -> 1.40 s | bit for bit against the loop before, six laws, both engines (`test_reverb_setup_speed.py`) |
| Echo synthesis beside the reverberation on CUDA and Metal (`a9db491`) | the ping | the first item's CPU work hidden behind the kernel: 24.47 -> 18.21 s with the three above (job `6b123cd29a452457e186b04b`) | not used on the host | bit for bit on the host with it forced on, both engines; CUDA within 1e-5 of the peak (`test_sim_overlap.py`) |
| The overlap in two phases: every item's setup beside the kernel, then the series in order (`5045434`) | the ping | 18.27 -> 16.79 s (job `6b12486e9a452457e186bb99`) | not used on the host | the same, with K statistics, a bistatic item and a volume layer added |

Whole pings, before -> after (later ping; first ping; `run_scenario` wall). CUDA: job `6b12486e9a452457e186bb99`,
"before" (`e47767f`) -> first overlap (`a9db491`) -> final (`5045434`) on one machine; host: job
`6b123cd29a452457e186b04b`, before -> `a9db491` on one machine (the overlap is not used on the host, so `5045434` is
the same code there):

| Scene (channels) | Backend | Later ping, s | First ping, s | Run, s | GPU busy | Records |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_12km_3row` (96), 2 pings | CUDA | 23.91 -> 18.27 -> 16.79 (-30 %) | 41.83 -> 34.83 -> 33.67 | 65.85 -> 53.14 -> 50.50 | 47 -> 59 -> 62 % | within the device's run-to-run rounding (two runs of one tree: 6.1e-7 to 6.9e-7 of the peak) |
| the same, 6 pings | CUDA | 23.91 -> 16.71 (-30 %; before: job `6b1235b09a452457e186a909`) | 41.88 -> 33.19 | 161.64 -> 116.83 | 58 -> 80 % | as above |
| `flank_12km` (32), 4 pings | CUDA | 13.23 -> 7.23 -> 5.79 (-56 %) | 30.78 -> 23.95 -> 22.38 | 70.52 -> 45.72 -> 39.80 | 30 -> 46 -> 52 % | as above |
| `flank_12km_3row` with the 120-channel sonar, 2 pings | CUDA | 27.98 -> 22.23 -> 20.75 (-26 %) | 45.84 -> 38.89 -> 37.44 | 73.94 -> 61.16 -> 58.23 | 54 -> 63 -> 65 % | as above |
| `flank_12km_deep` (96), 4 pings | CUDA | 2.08 -> 2.07 -> 2.00 | 2.25 -> 2.19 -> 2.17 | 8.51 -> 8.41 -> 8.31 | 57 -> 74 -> 68 % | as above |
| `fls_120k_transit` (128), 3 pings | CUDA | 1.55 -> 1.43 -> 1.48 (noise) | 1.82 -> 1.46 -> 1.57 | 4.92 -> 4.32 -> 4.54 | under 10 % | as above |
| `minefield_sas` (16), 2 pings | CUDA | 0.063 -> 0.063 -> 0.063 | 0.16 | 0.24 | 0 % | as above |
| `flank_12km` (32), 2 pings | host | 227.92 -> 222.98 (-2.2 %) | 245.28 -> 239.20 | 473.30 -> 462.21 | | SHA-256 of every record equal |
| `flank_12km_deep` (96), 2 pings | host | 44.93 -> 45.35 (noise) | 44.49 -> 45.03 | | | SHA-256 equal |
| `fls_120k_transit` (128), 3 pings | host | 7.45 -> 7.41 | 7.42 -> 7.40 | | | SHA-256 equal (and equal to job `6b1235b09a452457e186a909`) |
| `flank_12km_3row` (96), 2 pings | host | 588.99 (job `6b1235b09a452457e186a909`) -> 599.41 (job `6b12486e9a452457e186bb99`, another machine: synthesis 568.59 -> 583.71, reverberation 19.82 -> 15.08) | 604.29 -> 613.57 | 1193.38 -> 1213.01 | | SHA-256 equal across the two jobs |
| any | Metal | not run | | | | |

With the overlap on CUDA the reverberation's series waits for the kernel inside its own C++ sum (the device runs one
thing at a time on the default stream), so in the final tree the stage `reverberation_series` holds the wait (13.4 s
of a 16.8 s ping on `flank_12km_3row`) and `echo_synthesis_wait` reads 0. What a later CUDA ping still spends beside
the kernel's 15.6 s is the noise (0.6 to 0.9 s) and the series' own draws and sums. On the job's CPU the four
equality test files passed (36 tests in job `6b123cd29a452457e186b04b`, 38 with the two-phase cases in job `6b12486e9a452457e186bb99`, CUDA tests
included).

**The next biggest share: the echo kernel, not changed.** Its per-sample work is fixed arithmetic in double
precision (three phase evaluations and three sine-cosine pairs each re-seed of the phasor, every 4 samples for an
HFM pulse); a different summation order or precision is a result change. A study outside the build (the kernel
header compiled on its own on this development CPU, one thread, 64 paths of a 12 km HFM echo, 2 s, 4-6 kHz, baseband
8 kHz) measured the re-seed interval: 4 samples (today) 26.4 ns a path-sample; 8 samples 20.0 ns (relative rms
difference 1.3e-7, largest 3.7e-7 of the peak); 16 samples 12.9 ns (8.8e-7 rms, 1.4e-6 of the peak). It is not
implemented: it moves records, needs the owner, and would change the host, CUDA and Metal kernels together.

## HFM re-seed interval of the echo kernel (sonar-td8u)

The first part below was measured when 4 was every backend's default (D-335); the default then moved to 8 on host and
CUDA (Metal stays at 4): "The default moved" at the end of this section.

Status: **ours** (measured). Source: `tools/hfm_reseed_study.py` through `GPUSONAR_JOB=hfmreseed` (with
`GPUSONAR_ORACLES=1`: Fortran Bellhop) on Hugging Face Jobs, flavour `a10g-small` (one NVIDIA A10G), CUDA 12.6 image,
job `6b127d11eac0109646adbf16`, commit `ea1c6b6`; 1951 s running. Each scene with its own seed; interval 4 is the key
left out (the default). "Later ping": median `simulate_ping` wall seconds of the pings after the first (the first holds
the Bellhop run); "synthesis": the C++ call's seconds in it (`echo_synthesis.synthesize_into`). Differences: largest
over the pings of max |x - x4| / max |x4| and of rms(x - x4) / rms(x4), samples as stored. "4 again": the same tree
simulated twice at 4, the kernel's own run-to-run rounding on CUDA (atomic adds; D-330). Metal: not run (no Apple
hardware).

**What got worse, or is approximate, first.** The records at 8 and 16 are not the default records: on the host the
difference is 1.8e-7 (8) and 5.3e-7 (16) of the peak on `flank_12km`. On CUDA the change is of the size of the device's
own run-to-run rounding (4 again: 4.5e-7 of the peak; 8: 6.8e-7; 16: 7.3e-7 on `flank_12km_3row`), so the device
alone cannot tell 4 from 8. No chain result moved beyond the eighth figure: the largest moves (16 against 4,
`flank_12km_3row`, 4 pings) are the depth read on ping 3, 41.7805 -> 41.7797 m (-0.8 mm; 4 again: +0.25 mm), and its
elevation, 0.631139 -> 0.631128 degrees (-1.1e-5; 4 again: +3.4e-6); SNR 25.3197 -> 25.3197 dB (-4e-7 dB on ping 1).
The host speed-up is for one ping of one scene on one machine; the CUDA one for one device. Metal steps in float32 and
was only emulated (`docs/PHYSICS_NOTES.md` Sec. 48.5): there 16 is expected to cost a few 1e-6 of the peak.

| Scene, backend | Interval | Later ping (s) | Synthesis (s) | max \|x - x4\| / peak | rms ratio |
| --- | --- | --- | --- | --- | --- |
| `flank_12km_3row`, CUDA, 4 pings | 4 | 16.69 | 15.61 | 0 | 0 |
|  | 4 again | 16.66 | 15.60 | 4.5e-7 | 1.25e-7 |
|  | 8 | 12.38 | 11.27 | 6.8e-7 | 1.47e-7 |
|  | 16 | 10.20 | 9.09 | 7.3e-7 | 2.53e-7 |
| `flank_12km`, CUDA, 4 pings | 4 | 5.79 | 5.20 | 0 | 0 |
|  | 4 again | 5.80 | 5.20 | 4.4e-7 | 1.30e-7 |
|  | 8 | 4.32 | 3.76 | 4.9e-7 | 1.54e-7 |
|  | 16 | 3.60 | 3.04 | 6.2e-7 | 2.58e-7 |
| `flank_12km`, host (job machine's CPU), 2 pings | 4 | 222.30 | 216.52 | 0 | 0 |
|  | 8 | 148.61 | 142.66 | 1.8e-7 | 8.1e-8 |
|  | 16 | 111.63 | 105.89 | 5.3e-7 | 2.4e-7 |

Through the deployment chain (`tools/flank_12km_study.py` `measure`, given these records; `flank_vehicle_elevation`
without its sync section, chain on the host; `flank_12km_3row` simulated on CUDA, 4 pings, the same seeds):

| Interval | Pings detected | SNR a ping (dB) | Detections a ping | Track confirmed at ping | Track kind, speed error | Depth read a ping (m) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 4/4 | 25.3197, 24.7668, 26.1251, 26.2193 | 2, 2, 2, 2 | 3 | mover, -0.29802 m/s | 12.5461, 35.5296, 41.7805, 20.9986 |
| 4 again | 4/4 | 25.3197, 24.7668, 26.1251, 26.2193 | 2, 2, 2, 2 | 3 | mover, -0.29802 m/s | 12.5460, 35.5293, 41.7808, 20.9985 |
| 8 | 4/4 | 25.3197, 24.7668, 26.1251, 26.2193 | 2, 2, 2, 2 | 3 | mover, -0.29802 m/s | 12.5460, 35.5294, 41.7805, 20.9984 |
| 16 | 4/4 | 25.3197, 24.7668, 26.1251, 26.2193 | 2, 2, 2, 2 | 3 | mover, -0.29802 m/s | 12.5460, 35.5294, 41.7797, 20.9984 |

Track kinds at the last ping: one mover and one multipath track at every interval; range and bearing errors agree to
1e-8 m and 1e-8 degrees. Default records unchanged (host, SHA-256 of the samples of one ping against the module built
at `96a0200`, before the switch, on this repository's 4-core machine): `flank_12km` (HFM, Bellhop)
`4407bf02...1962`, `fls_120k_transit` (LFM) `6bc69064...9fe3`, `minefield_sas` (LFM) `6af236c9...2af2`, the same
before and after. CUDA tests on the job: `Synth.*` 10 of 10 passed (`Synth.CudaHonoursTheHfmReseedInterval`: device
against host within 1e-6 of the peak at 4, 8 and 16), `tests/python/test_hfm_reseed.py` 24 of 24 passed.

### The default moved: 8 on host and CUDA, 4 on Metal (the owner, 2026-12-04)

Status: **ours** (measured). The owner: "yes 8 for cpu and cuda, metal stays at 4". Before = interval 4 given explicitly
(what every backend made until then; on the host bit for bit the records of the module before the switch, below);
after = the key left out (8 on host and CUDA). Source: job `6b12a52a5f905d98005528a4` (a10g-small, A10G, CUDA 12.6
image, commit `b36c404`, 3291 s running) for CUDA and `flank_12km` on the job's host; the host rows marked "local" on
this repository's 4-core machine, one ping, `tools/hfm_reseed_study.py --intervals 4 default` (Bellhop for the eigenray
scenes). `flank_patrol` ships a linear sweep; it is run here with `--set sonar_overrides.transmit.waveform.type=hfm`
(6-10 kHz hyperbolic, 1 s), the only way a `flank_32` scene sends HFM: no shipped `flank_32` scene does.

**What moved, worst first.** Every default record of a scene with a two-way HFM pulse moves on host and CUDA. On the
host, `flank_12km_3row` by 2.1e-7 of the peak (rms 8.0e-8), `flank_12km` 1.8e-7 (8.1e-8), `flank_patrol` with HFM
6.3e-8 (1.7e-8), `flank_12km_deep` 4.4e-8 (1.4e-8). On CUDA the move is the size of the device's own run-to-run rounding: `flank_12km_3row` 4 again
7.1e-7 of the peak, default 6.7e-7; `flank_12km` 4.0e-7 against 5.0e-7; `flank_patrol` (HFM) 5.0e-7 against 4.9e-7;
`flank_12km_deep` 8.4e-8 against 8.5e-8. Through the chain nothing moved beyond the run-to-run spread of CUDA: on
`flank_12km_3row` (4 pings) detections, SNR to 4 decimals, the ping a track is confirmed, the track kinds and the speed
error to 1e-7 m/s are the same; the depth read moves by at most 0.3 mm (ping 3: 41.78085 -> 41.78059 m; 4 again:
41.78098). On `flank_12km_deep` (4 pings, both movers, the chain told no water depth) detections (5 a ping), SNR to 4
decimals, confirmation at ping 3 and the track kinds (2 movers, 3 static) are the same; depth reads move by up to
1.6 mm on about 800 m (oblique, ping 3: 895.7574 -> 895.7590 m), less than a second run at 4 moves them on CUDA (up to
3.3 mm: closing, ping 4), with sigmas of 1874 m and more. Metal records now differ from host and CUDA records of the same HFM scene by the
4-against-8 stepping besides float32; compare them at the same interval.

| Scene, backend | Before (4): later ping, s | After (default 8): later ping, s | Synthesis s, before -> after | max \|x - x4\| / peak | rms ratio | 4 again (CUDA floor) |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_12km_3row`, CUDA, 4 pings | 16.72 | 12.40 | 15.61 -> 11.26 | 6.7e-7 | 1.59e-7 | 7.1e-7, 1.43e-7 |
| `flank_12km`, CUDA, 4 pings | 5.80 | 4.32 | 5.20 -> 3.76 | 5.0e-7 | 1.62e-7 | 4.0e-7, 1.40e-7 |
| `flank_12km_deep`, CUDA, 4 pings | 2.05 | 1.69 | 1.14 -> 0.83 | 8.5e-8 | 1.83e-8 | 8.4e-8, 1.50e-8 |
| `flank_patrol` with HFM, CUDA, 3 pings | 10.45 | 8.00 | 9.27 -> 6.70 | 4.9e-7 | 1.04e-7 | 5.0e-7, 1.02e-7 |
| `flank_12km`, host (job), 2 pings | 220.50 | 147.92 | 214.69 -> 142.07 | 1.8e-7 | 8.1e-8 | 0 |
| `flank_12km_3row`, host (local), 1 ping | 947.56 | 695.57 | 910.81 -> 655.13 | 2.1e-7 | 8.0e-8 | 0 |
| `flank_12km_deep`, host (local), 1 ping | 69.22 | 50.10 | 60.13 -> 41.03 | 4.4e-8 | 1.4e-8 | 0 |
| `flank_patrol` with HFM, host (local), 1 ping | 564.61 | 373.56 | 551.12 -> 361.21 | 6.3e-8 | 1.7e-8 | 0 |

The local host rows are one ping each, the first (it holds the Bellhop run on the eigenray scenes: "later ping" is that
ping there), on a shared machine: their seconds are indicative only.

Chain, before -> after (CUDA records, chain on the host; `tools/flank_12km_study.py` `measure`):

| Scene, target | Pings detected | SNR a ping (dB) | Detections a ping | Track confirmed at | Depth read a ping (m), before -> after |
| --- | --- | --- | --- | --- | --- |
| `flank_12km_3row`, ship | 4/4 -> 4/4 | 25.3197, 24.7668, 26.1251, 26.2193 (both) | 2 -> 2 | 3 -> 3 | 12.5461, 35.5293, 41.7809, 20.9985 -> 12.5461, 35.5293, 41.7806, 20.9986 |
| `flank_12km_deep`, closing | 4/4 -> 4/4 | 17.1642, 17.3937, 18.1440, 17.7941 (both) | 5 -> 5 | 3 -> 3 | 815.611, 774.308, 756.696, 746.729 -> 815.610, 774.309, 756.697, 746.728 |
| `flank_12km_deep`, oblique | 4/4 -> 4/4 | 17.0799, 17.2820, 16.7300, 17.8588 (both) | 5 -> 5 | 3 -> 3 | 775.815, 855.899, 895.757, 760.127 -> 775.815, 855.899, 895.759, 760.127 |

Default records unchanged where they should be: on the host, interval 4 given explicitly makes the records of the module
built before the switch bit for bit (`flank_12km`, one ping: `4407bf02...1962`, as recorded before the switch; the 12 km-like test scene of
`tests/python/test_hfm_reseed.py` at 8 kHz baseband `bfea5d4f...94a2` and at 102.4 kHz real `ca0296fb...06b8`, both
the same as before); and the job's host `flank_12km` records at 4 and at the default hash as the earlier job's at 4
and 8 (`b63ec675...`, `e6daf176...`). Tests on the job: `Synth.*` 10 of 10; `test_hfm_reseed.py`, `test_live_cpp.py`,
`test_hfm_baseline.py`, `test_multipath_depth.py`, `test_elevation.py`, `test_detector.py`: 292 passed. Locally 43
further test files that simulate an HFM pulse passed unchanged (the list: sonar-td8u's report).

## Ray code and chain timings

One core of the shared development machine (noisy to about 10 %).

| What | Time |
| --- | --- |
| Fan of 1200 rays to 12 km read at two ranges | 0.15 ms |
| Arrivals at one depth | 6 µs |
| Elevation to depth by arcs (`ray_depth_arcs`) | 5 µs |
| Eigenrays from a 2401-ray fan | 3.9 ms (Python reference 0.40 s) |
| Multipath detection through rays, 6 to 12 km | 0.07 to 0.3 s (flat pattern: 0.03 to 0.06 s) |
| The same at 1 km | 0.35 to 0.8 s (flat: 0.22 s) |
| Coverage refresh, deep water, no bottom | 0.03 s |
| Coverage refresh, 200 m with bottom, 10 own depths | 0.47 s |
| Coverage refresh, 1000 m with bottom | 0.31 s; 0.83 s with a 7-member ensemble |
| Detection-probability table, once | 0.5 s |

On `flank_12km` with the face deployment chain (C++ engine, 3 pings): 0.70 s per ping as
shipped, 0.62 to 0.72 s with multipath through rays, 0.84 to 0.88 s with coverage. Closed
forms: in isovelocity water the fan's times equal the image solution to nanoseconds and
its amplitudes 1/R to 0.2 %.

## Bellhop programs: Fortran, bellhopcxx, bellhopcuda (sonar-249n)

Status `ours`. A10G (Hugging Face a10g-small, 8 vCPUs), simulator and chain on the device, C++ chain engine, 4 pings,
each scene's own seed. Jobs: `6b120ff29a452457e1866d43` (every row but the one marked "coordinator") and the
coordinator's `6b1204ee9a452457e18657ef` (`flank_12km_3row` with the 120-channel sonar). Seconds inside the Bellhop program
(two runs a scene), whole simulation, and the chain a ping (median after the first). Programs as the simulator runs them
unless stated: bellhopcxx and bellhopcuda on all cores but one, with their default 4 GiB of arrival memory.

| Scene | Program | In Bellhop (s) | Simulation (s) | Chain a ping (s) |
| --- | --- | --- | --- | --- |
| `flank_12km` | Fortran | 10.2 | 71.6 | 0.0195 |
| | bellhopcxx | 17.9 | 84.2 | 0.0189 |
| | bellhopcxx `-mem=1GB` | 14.2 | 80.5 | 0.0189 |
| | bellhopcxx `-1 -mem=1GB` | 10.0 | 70.4 | 0.0198 |
| | bellhopcuda | 17.3 | 84.3 | 0.0189 |
| | bellhopcuda `-mem=1GB` | 14.4 | 80.8 | 0.0186 |
| `flank_12km_3row` | Fortran | 10.1 | 113.5 | 0.0303 |
| | bellhopcxx | 18.0 | 127.2 | 0.0294 |
| | bellhopcxx `-1 -mem=1GB` | 9.9 | 113.2 | 0.0300 |
| | bellhopcuda | 17.2 | 127.3 | 0.0290 |
| | bellhopcuda `-mem=1GB` | 14.5 | 124.1 | 0.0302 |
| `flank_12km_3row`, 120 channels (coordinator) | Fortran / bellhopcxx2d / bellhopcuda2d | 10.2 / 17.6 / 17.4 | 130.2 / 144.2 / 144.2 | not given |
| `flank_env_gravel_30m` | Fortran | 3.8 | 46.2 | 0.0205 |
| | bellhopcxx | 8.6 | 52.5 | 0.0199 |
| | bellhopcxx `-1 -mem=1GB` | 4.6 | 47.2 | 0.0206 |
| | bellhopcuda | 7.1 | 51.2 | 0.0199 |
| `flank_patrol` | Fortran | 2.8 | 34.5 | 0.0746 |
| | bellhopcxx | 8.4 | 42.3 | 0.0782 |
| | bellhopcxx `-1 -mem=1GB` | 3.6 | 32.9 | 0.0747 |
| | bellhopcuda | 7.7 | 41.6 | 0.0765 |

What got worse: neither program is faster than Fortran here; as run they are 4 to 6 s slower a scene (the default 4 GiB
arrival allocation on every run, and twice the arrivals written and paired because they do not merge pairs on more than
one thread), and they move the chain's results (target SNR -5.0 to +3.3 dB, one target appearing on `flank_patrol`;
`docs/tasks/BELLHOP_PROGRAMS.md` section 1). bellhopcxx `-1 -mem=1GB` matched Fortran's results within 0.03 dB.
Arrival comparison on the captured runs of all 36 `eigenray` scenes with bellhopcxx (25 on the device, jobs
`6b120ff2eac0109646acf3af` and `6b123aa39a452457e186ae6a`, with bellhopcuda too; 11 on this machine's CPU, one run each),
after joining pairs: coherent pressure p99 over receivers 5.86 dB on `flank_env_deep_silt_1000m`, 3.45 dB on
`flank_12km_ocean_front`, 2.29 dB on `flank_env_winter_sand_200m` (none explained), 1.26 dB on
`fjord_static_trial_2row`, 0.30 to 1.20 dB elsewhere; joined energy p99 0.009 to 0.75 dB; bellhopcuda's arrivals equal
bellhopcxx's on every run compared. Not measured: GPU start-up on its own, the `eigenray3d` tier with bellhopcuda on the device beyond the level-bed
test, the chain's results on the other 32 scenes, any other GPU.

## Deployment defaults: before and after

Source: the deployment-defaults work package (`tests/python/test_deployment_defaults.py`;
measurement data in the session scratch area). "Before" is each deployment file at commit
`ad56d73`, "after" the shipped file; the same simulated records, C++ engine.

| Case | State | Detected | Track at ping | Bearing error | Elevation (true) | Depth (true) | Stated depth sigma |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ssp_thermocline_static_trial_3row`, water changes with range | before | 4/4 | none | +1.02° | -31.1° (-0.66°) | 19.3 m (60 m) | 122 m |
| | after | 4/4 | 3 | -0.08° | +1.67° | 50.8 m | 124 m |
| `ssp_front_static_trial_2row`, both waters | before and after equal | 4/4 | 3 | -0.07°, -0.08° | -4.22°, +3.65° (-0.66°) | 12.8 m, 75.1 m (60 m) | 125 m |
| fjord static 2-row and 3-row, every variant | before and after equal to the printed digits | | | | | | |
| `flank_elevation_rehearsal`, deep / shallow target | before and after equal | 3/3 | 2 | -0.03°, -0.02° | -1.71° (-1.70°), +1.59° (+1.29°) | 60.3 m (60 m), 2.8 m (8 m) | 3.5 m |
| `flank_12km`, 2 rows | before | 6/6 | 3 | -0.2° to -0.4° | 3 of 6 pings ambiguous | track 2.1 m (4 m) | 2531 m |
| | after | 6/6 | 3 | same | 5 of 6 ambiguous | track 34.5 m | 2611 m |
| `flank_12km`, 3 rows | before | 6/6 | 3 | -0.2° to -0.5° | 1 of 6 ambiguous, alternatives at ±22° | track 0.9 m (4 m) | 2566 m |
| | after | 6/6 | 3 | same | 3 of 6 ambiguous, no ±22° | track 1.5 m | 2565 m |

Per-ping processing time is unchanged within the noise (for example 4.11 → 4.03 s for the
three-row static file). Coverage costs about 0.6 s on the first ping. Self-tests of the
six builds on both engines: five pass 7 of 7; `flank_face_2x32` passes 6 of 7. In its
failing `rehearsal` test the same scenario reads, per ping (true elevation -0.57°): with
no boundaries -0.47°, -0.43°, -0.30° (depth 55, 53, 46 m for 60 m); with the surface only
+0.19° (20 m); with both boundaries and no roll rate +0.03° to +0.09° (25 to 29 m); as
generated, with a roll rate of 1.5° a second, -1.37°, -1.39°, +0.36° (98, 97, 11 m). The
reported depth sigma is 10.9 m against the last ping's 49 m of error. Superseded: with
`elevation.multipath_sigma` (D-133) the sigma on those pings is 25.0, 24.4 and 41.0 m and
all six builds pass 7 of 7; the 12 km rows of the table were also rerun ("Six fixes after
the first whole-suite run").

Multipath depth on the test AUV (`ssp_front_testauv_trial_1row`, target at 15 m in 30 m of
water): the flat pattern gives 30.3 ± 3.5 m on 4 of 4 pings with the note
`bottom_unmodelled` in the water that changes with range; through rays with flagged depths
withheld it gives no depth (reason `window`) in both waters. Superseded: `window` was a
bug; the answer is now `unresolvable` (D-136, "Six fixes after the first whole-suite
run").

## Water that changes with range

Source: `GPUSONAR_BELLHOP=... tools/ssp_range_study.py --out docs/figures/ssp_range_study.md`
(about 3 minutes); `tests/python/test_ssp_range.py`. The committed table was regenerated
with the shipped deployment files (commit `29d4505`), so its "as deployed" rows are the
"after" rows above. It was regenerated again at `4e153cb`; only the two test-AUV multipath
rows changed (`unresolvable`). The profiles are illustrative.

**Bellhop's 2-D field against closed forms:**

| Check | Result |
| --- | --- |
| The same profile given twice, 1.5 km apart, against the single profile: six strongest arrivals at nine receivers | same reflections; within 0.6 µs and 0.3 % in amplitude |
| Constant gradient in range (1480 m/s at the source, 1520 m/s at 2 km): direct delay against the closed form | 0.05 to 0.23 µs along the gradient, 2 to 10 µs off it; launch angle within 0.05°. A straight line at the local speed is 0.7 to 16 ms out |
| Front, horizontal ray (1500 to 1470 m/s between 900 and 1100 m) | within 2 µs; the local speed alone is 27 ms (41 m) out at 3 km |

**The chain, told nothing about the change** (4 pings each; median of the pings):

| Scenario | Quantity | Water changes with range | Local profile everywhere |
| --- | --- | --- | --- |
| `ssp_front_static_trial_2row`: front 1.2 to 1.4 km out, target at 2.6 km, 60 m deep | detected; SNR | 4/4; 45.7 dB | 4/4; 45.5 dB |
| | first-arrival range minus straight-line distance | +21.5 m | +10.2 m |
| | elevation; depth as deployed / with the local profile given | -4.2°; 12.8 / 83.1 m | +3.7°; 75.1 / 80.4 m |
| `ssp_thermocline_static_trial_3row`: mixed layer 15 m at the array, 45 m at 3 km | detected; SNR | 4/4; 42.6 dB | 4/4; 43.7 dB |
| | first-arrival range | +14.2 m | +10.2 m |
| | elevation; depth as deployed / with the local profile given | +1.67°; 50.8 / 55.0 m | -5.4°; 67.7 / 56.9 m |
| `ssp_front_testauv_trial_1row`: front 200 to 300 m out, target at 500 m, 15 m deep, water 30 m | detected; SNR | 4/4; 57.1 dB | 4/4; 51.5 dB |
| | first-arrival range; bearing error | +7.0 m; -0.18° | +7.8 m; -0.32° |

Detection did not change; bearing did not change where no elevation correction was
applied; range followed the sound (+11.3 m behind the front, +4.0 m under the deepening
layer). Even in the local water the first arrival reads 10 m long, because no ray reaches
the target without a bottom reflection in this water. The stated one sigma on every
stacked-row depth here is 122 to 125 m. No multipath depth was given at 2.6 km in either
water.

## A basin's late reverberation: the fit

Source: `tools/basin_reverberation_fit.py` → `docs/figures/basin_reverberation_fit.md` and
`.png`; data: SFI Smart Ocean (4 to 8 kHz, one fjord, one night; CC BY 4.0; not
committed). The curve fitted is the share of the received energy still to come against
delay, median of 80 soundings per hydrophone.

| Form (numbers fitted) | R1, 274 m: rms / largest misfit, dB | R2, 1020 m |
| --- | --- | --- |
| exponential (2) | 0.59 / 1.33 to -30 dB; 0.81 / 2.14 to -40 dB; decay 0.145 to 0.158 s | 0.55 / 1.57; 0.49 / 1.59; decay 0.160 to 0.162 s |
| power law (3) | 0.18 / 0.47; exponent 11 to 14 | equal to the exponential (exponent above 400) |
| two exponentials (4) | 0.17 / 0.44 | equal to the exponential |

Read back through the model (`sim/basin.py`) against the measurement:

| | R1, 274 m | R2, 1020 m |
| --- | --- | --- |
| `energy_db`, `onset_s`, `decay_s` | -4.2, 0.010, 0.145 | +0.2, 0.010, 0.160 |
| 90 / 99 / 99.9 % of energy within, ms: model (measured) | 156 (165) / 489 (465) / 823 (866) | 272 (275) / 642 (636) / 1011 (1012) |
| rms spread, ms: model (measured) | 102 (100) | 143 (145) |
| share of late energy repeating over five chirps 3 s apart | 0.5 to 0.7 | 0.35 to 0.65 |
| tail energy relative to the source at 1 m (183 dB) | -43.1 dB | -61.1 dB |

Bellhop over the charted section puts 98 to 99 % of its energy in the first 50 ms: without
this model the simulator has nothing like the measured tail.

## A trial in fjord-type water against the open-water rehearsal

Source: `tools/fjord_rehearsal.py --ranges 300,1000,2000` →
`docs/figures/fjord_rehearsal.md` and `.json`, **as made at commit `f2bf420`. The tool has
since been fixed and the file regenerated; the numbers below are the earlier ones, and the
regenerated ones are in "Six fixes after the first whole-suite run"** (`STATUS.md`, open
item 18). C++ synthesis, Bellhop for
the fjord's water, the C++ chain of each build's deployment file as shipped then; four
pings and one seed per variant. The fjord's profile, section and seabed are illustrative;
the own-ping level is a what-if that nothing measured. Target SNR in dB:

| Build, target | open water | profile and section | + late tail | fjord as shipped | + own ping at -43 dB (what-if) |
| --- | --- | --- | --- | --- | --- |
| test AUV, 1 row, 10 dB target at 500 m | 47.5 | 39.4 | 26.3 | 26.5 | not detected |
| the same at 300 m | 55.8 | 52.8 | 29.9 | – | not detected |
| the same at 1000 m | 32.3 | 31.0 | 22.5 | – | not detected |
| the same at 2000 m | 16.3 | 28.6 | 24.4 | – | 24.2 |
| static, 2 rows, 15 dB target at 2.6 km, 1 s pulse | 32.3 | 34.9 | 15.0 | 15.1 | 15.0 |
| static, 3 rows, 10 dB target at 150 m | 68.6 | 64.0 | 24.6 | 24.6 | 14.0 |

- A track on the target is confirmed at ping 3 in every detected case.
- With the tail (one row, 500 m) there are 20 to 47 detections per ping at other bearings
  and 16 to 32 tracks off the target; none in open water. None exceeds 15 dB.
  `chain.min_snr_db: 15` leaves 0.5 detections per ping and no false track with the
  target's SNR unchanged.
- The tail caps the reported SNR near B·T/(2E + E²), about 25 dB for the 274 m set and
  20 dB for the 1 km set, because the echo's own tail fills the detector's window.
- Range: the strongest arrival is a bottom bounce 19 to 21 m late at 500 m and 1 km; at
  2.6 km there is no direct path (a 53 m sill blocks it) and range reads 28 to 41 m long.
- Depth, three rows at 150 m: 21.3 to 21.8 m for a target at 18.0 m (stated sigma 2.6 m)
  with the deployed sound-speed assumption; 18.0 to 18.6 m with the profile given as
  `chain.elevation.ssp`. Two rows at 2.6 km: no usable depth (sigma about 120 m).
- Own depth (`tools/fjord_depth_plan.py` → `docs/figures/fjord_depth_plan.md`, flat 70 m
  seabed): worth at most 3 to 4 dB at these ranges; at 2.6 km, 5 to 29 m is best.

## The reach of the facet tail (`time_spread.tail_quantile`)

Source: `tools/channel_smartocean.py tail` → `docs/figures/facet_tail_smartocean.md`. Mean
excess delay T in milliseconds read by each fit, two seeds; the model's surface is fitted
to the measured tail with two numbers (height, vertical speed) and the slope is Cox-Munk's
for that wind, not fitted.

| | exponential fit, first 0.9 ms | facet-shape fit, 0.9 ms | exponential fit, 3 ms |
| --- | --- | --- | --- |
| measured (SFI Smart Ocean, R1 surface reflection) | 0.50 | 1.08 | 0.96 |
| facet rule, taps over three mean decay times (as shipped), 24 taps | 0.67 / 0.63 | 2.21 / 1.96 | 0.44 / 0.44 |
| facet rule, `tail_quantile: 0.99`, 24 taps | 0.37 / 0.37 | 0.56 / 0.53 | 0.56 / 0.60 |
| facet rule, `tail_quantile: 0.999`, 48 taps | 0.39 / 0.37 | 0.53 / 0.50 | 0.60 / 0.63 |
| rule of thumb, as shipped, 24 taps | 4.00 / 4.00 | 4.00 / 4.00 | 0.96 / 1.02 |

Neither window is matched. Model over measured was 1.34, 2.05 and 0.46 across the three
fits and is 0.74, 0.52 and 0.60 with the quantile: an error of one kind.

At the 12.5 kHz site (UACR "Purple", first recording, 60 m and 200 m files, 8 arrivals, 2
seeds), arrivals inside / outside the measured spread and the median ratio: decay time
3 / 5 and 1.06 as shipped, 4 / 4 and 1.06 with 0.99 and 48 taps; mean excess delay 5 / 3
and 1.13 as shipped, 7 / 1 and 1.04 with 0.99 and 48 taps. These Purple figures are from
the work package's report; no committed file holds them.

## The wander of the coherent surface arrival (`time_spread.coherent_phase`)

Source: `tools/coherent_phase_study.py` → `docs/figures/coherent_phase_study.md` and
`.json`; computed from the phase law, not through the synthesis kernel. 5 kHz, echo out
and back by the surface.

| Path | Sea | rms phase, rad | Loss of a 1 s pulse, dB: no Doppler in the replica / best shift | Four pings 5 s apart added coherently, loss, dB |
| --- | --- | --- | --- | --- |
| 12 km, grazing 0.1° | all tried, to sea state 4 | 0.024 at most | 0.00 / 0.00 | 0.00 |
| 2.6 km, 2.0° | swell 25 cm rms, 10 s, across the path | 0.71 | 0.07 / 0.00 | 1.9 |
| 2.6 km | sea state 4 (upper bound), across | 1.39 | 0.88 / 0.07 | 2.1 |
| 500 m, 2.9° | swell 25 cm, across | 1.03 | 0.15 / 0.00 | 3.0 |
| 500 m | sea state 4, across | 2.14 | 1.75 / 0.07 | 3.8 |
| 274 m, 12.9° | sea state 4 | 7.1 to 9.6 | 5.7 to 7.2 / 1.1 to 1.6 | 5.9 to 6.4 |

At 12 km the coherent arrival does not wander: the Fresnel zone is kilometres long and a
1 s pulse integrates fully. The sea-state rows take all of the wind-law height as large-scale and are
an upper bound. Kernel test: a 1 s tone by the surface both ways against a 5 s swell
reproduces the predicted phase within the pulse and from ping to ping on both engines
(`tests/python/test_coherent_phase.py`).

Against the measurement (SFI Smart Ocean, R1): phase variance 0.010 rad² with the measured
0.8 cm height against 0.0084 measured; the half-band estimator reads 1.42 on the model and
1.57 ± 0.07 on the data.

## Time spreading against measured channels

Source: `tools/channel_validation.py --data <dir> --sites all --seeds 2 --receivers 4
--figures docs/figures --out docs/figures/channel_validation_purple.md`,
`tools/channel_watermark.py`, `tools/channel_smartocean.py`; tables in
`docs/figures/channel_validation_{purple,sites,watermark,smartocean}.md`;
`PHYSICS_NOTES.md` Sec. 21. The data are fetched at test time and not committed
(`OPEN_SOURCE.md` 3.13). No data set states a sea state: every sea parameter is fitted or
assumed, and each table says which.

**UACR "Purple", 12.5 kHz** (one fitted number per recording, the wind: 3.96, 3.70 and
9.14 m/s):

| Quantity | Result |
| --- | --- |
| Doppler spectrum shape of surface arrivals, w90/w50 (a Gaussian has 2.44) | measured 2.0 to 3.1; the Gaussian option is inside the measured spread for 13 of 18 arrivals in width and 15 of 18 in shape, the Lorentzian for 4 and 7 (the basis of D-84) |
| Cross-arrival Doppler width, measured over closed form | median 0.96, scatter ×1.18, 45 arrivals |
| Decay time through the estimators at 60 m and 200 m | facet rule 8 arrivals inside and 13 outside; rule of thumb 4 and 15 |
| Measured over model decay time, grazing above 12° | facet 1.26, rule of thumb 0.76 |
| The same below 12°, with the 1 km rows (unreliable: dozens of merged paths) | facet 2.52, rule of thumb 1.20 |
| With the rms height fitted as well (two numbers per recording): coherent share of the other arrivals | 20 inside, 0 outside (19 and 4 with the wind law's height) |
| With a K shape fitted as well (three numbers): scintillation of the other arrivals at 60 m | 7 inside, 2 outside (1 and 11 without); at 200 m in the rough recording it fails (measured 0.8 to 0.9 against 2.2 to 5.7) |

**Watermark** (no geometry or sea state stated, so only tests that need none):

| Channel | Doppler shape w90/w50 | Scintillation of fully scattered arrivals, median (10 to 90 %) | Upper over lower band width ratio (frequency ratio) |
| --- | --- | --- | --- |
| NOF1, Oslofjord, 14 kHz, 750 m, 59 soundings | 2.50 | 0.74 (0.66 to 0.82), 12 arrivals | 1.112 ± 0.042 (1.240) |
| NCS1, Norwegian shelf, 14 kHz, 540 m, 60 soundings | 2.48 | 0.92 (0.72 to 1.24), 718 arrivals | 1.158 ± 0.003 (1.240) |
| BCH1, Brest harbour, 35 kHz, 800 m, one sounding on 4 hydrophones | 2.94 | 0.13 (0.04 to 0.48), 7 arrivals | 1.011 ± 0.004 (1.113) |

**SFI Smart Ocean, 4 to 8 kHz** (160 recordings; a near-calm night):

| Quantity | Result |
| --- | --- |
| Mean excess delay of the one clean surface bounce, first 0.9 ms / 3 ms window | measured 0.50 / 0.96 ms; facet rule through the same estimators 0.67 / 0.44 ms; rule of thumb over 4 / 0.96 ms. Not settled |
| Coherent share of that arrival | 0.987 at the peak (0.978 to 0.992 over the night): 0.8 cm rms height, a fitted quantity, so not a test |
| Peak's fluctuation | about 70 % phase (0.0084 rad² against 0.0037 relative amplitude variance); scintillation index 0.015 |
| R1 surface reflection after the direct arrival | isovelocity 4.14 ms; with the two casts 4.53 and 4.45 ms; measured 4.28 to 4.43 ms |
| R2 strongest-arrival loss | isovelocity 60.2 dB; casts 58.2 and 57.1 dB; measured about 71 dB (no direct path; no R2 arrival can be named with confidence) |
| Delay spread, 90 % of energy within | 165 ms at 274 m, 275 ms at 1020 m |
| Noise, 4 to 8 kHz | 62.9 dB re 1 µPa²/Hz at R1 (station machinery, lines near 3.7 and 7.3 kHz); 43.9 dB at R2, K-distributed with shape 3.5 |

**Detection with the long-range array against the decay rule**
(`tools/decay_time_sensitivity.py` → `docs/figures/decay_time_sensitivity.md`; target SNR,
one row, C++ chain, two seeds; reduced Bellhop settings of 12 arrivals and 3 taps;
regenerated at `e10b17f`, the run of `f68cc4d` in brackets):

| Case | No spreading | Facet | Rule of thumb | Difference | Seed spread |
| --- | --- | --- | --- | --- | --- |
| 12 km, image source, 6 pings | 17.7 dB (13.5) | 17.6 (13.5) | 17.8 (13.5) | +0.2 dB (-0.1) | 0.1 dB (0.1) |
| 12 km, Bellhop | 20.2 (15.1) | 19.7 (15.0) | 19.4 (14.8) | -0.3 (-0.2) | 0.1 (0.2) |
| 3 km, gravel, 30 m | 34.3 (32.5) | 35.3 (32.8) | 34.9 (32.4) | -0.4 (-0.4) | 0.8 (0.7) |
| 8 km, sand, 200 m | 30.4 (22.9) | 30.7 (23.3) | 29.8 (23.0) | -0.9 (-0.3) | 0.2 (0.9) |

The levels moved with the detector rework, source levels as RMS, the water's own speed and
the energy rule; the difference between the rules stays under 1 dB.
| 4 km, mud, summer | not detected | not detected | not detected | | |

These were measured before the detector, level and noise changes.

## One-way sources, direct sound and overload, fitted noise, the surface image, tonal analysis

Short tables from the work packages between D-82 and D-105; each test file holds the
assertions.

**One-way sources** (`PYTHONPATH=python python3 -m pytest tests/python/test_oneway_sources.py -q`):

| Check | Result |
| --- | --- |
| Kernel pulse against a streamed tone, source and receiver both moving | identical samples to 5.5e-5 |
| Level against SL − 20 log r − αr | within 0.01 dB (free field) |
| Tonal Doppler against TR 0702 eq. 63 | within 0.02 Hz of a shift over 90 Hz |
| Noise spectrum level at the hydrophone | mean within 0.25 dB |
| Lloyd's mirror, 28 receiver depths | within 1 % of the two-path closed form |
| Passive chain, two noise sources on the two-row array | bearings within 0.6°, elevations within 1.5° |
| ASIAEX by a one-way source instead of the relay: arrival time / level, largest error | 0.194 µs / 0.0026 dB (relay: 0.204 µs / 0.0025 dB) |

**Noise fitted to a recording** (`tests/python/test_noise_fit.py`, synthetic ground truth,
8-hydrophone line with an interferer at 30°): fitted spectrum within 0.6 dB; coherence
0.02 rms against the closed form; regenerated noise within 0.7 dB and 0.03 rms; beam power
within 1 dB with the interferer at 30 ± 2°.

**The surface image** (`tools/surface_image_validation.py` →
`docs/design/surface_image_validation.json`; `tests/python/test_lloyd.py`). Target at 4 m,
12 km, 4 to 6 kHz, two-way factor on the free-field echo (single frequency / band energy /
peak of the compressed echo):

| Own depth | Flat surface | 9.8 m/s wind with `apl_1994` bubbles |
| --- | --- | --- |
| 10 m | -34.2 / -33.9 / -34.1 dB | -13.6 dB |
| 75 m | 0.0 / +0.2 / 0.0 | -2.4 |
| 225 m | +12.0 / +11.8 / +11.7 | +6.9 |
| 450 m (first null) | -94 / -3.8 / -6.2 | -5.4 |

Agreement: simulator image paths on both engines 0.9 dB (peak); the C++ chain with noise
0.6 dB over -15 to +12 dB (the test's tolerance for the chain was loosened from 1.0 to
1.5 dB after the level and noise changes);
Bellhop with the surface image only 0.1 dB (0.6 dB in the 10 m / 4 m null).

**Passive tonal analysis** (`tests/python/test_tonal.py`): the Goertzel sum equals the FFT
bin to 1e-9; a tone in white noise on 32 hydrophones is recovered within 2 % in amplitude,
0.5 dB in SNR, 0.1° in bearing; frequency error 1.7 to 1.8 times the Cramér-Rao bound.

## Six fixes after the first whole-suite run

Source: commits `565d69e` to `4e153cb` (decisions D-133 to D-136; `PHYSICS_NOTES.md`
Sec. 29). CPU build. Checked by the generator's self-tests (six builds, 7 of 7 each, both
engines), `ctest -E pytest` (136 of 136, one CUDA test skipped) and nineteen pytest files
run one at a time. **Not run for these commits: the whole pytest suite, any GPU job, any
Bellhop check of the new depth-sigma term in refracting water.** Where an older section
of this file states a value these supersede, a line there points here.

### The detector's thresholds, before and after (D-134)

Source: `buildspec.detection` → `docs/DESIGN.md`, `docs/design/derived.json`,
`flank_range_study.json`, `projector_requirements.json` (regenerated);
`tests/python/test_buildspec.py`. One row's budget SNR each build's detector needs, at the
build's own window and the default false-alarm budget:

| Build | Rows | Detection probability 0.5: before, after | 0.9: before, after | A detection's `snr_db` at least: before, after |
| --- | --- | --- | --- | --- |
| `flank_face_1x32` | 1 | 15.65, 15.77 dB | 17.25, 17.38 dB | 13.50, 13.61 dB |
| `flank_face_2x32` | 2 | 13.09, 13.24 | 14.70, 14.84 | 11.07, 11.21 |
| `flank_face_3x32` | 3 | 11.64, 11.78 | 13.24, 13.37 | 9.76, 9.89 |
| `flank_static_2x32` | 2 | 12.82, 12.96 | 14.47, 14.60 | 10.82, 10.95 |
| `flank_static_3x32` | 3 | 11.37, 11.52 | 13.02, 13.14 | 9.52, 9.65 |
| `flank_testauv_1x32` | 1 | 15.16, 15.27 | 16.85, 16.96 | 13.02, 13.12 |

The rise is 0.11 to 0.15 dB. About 0.02 dB of it is the looks of a cell mean (5.48, from
the replica's autocorrelation, where the plan took 5.80; 5.42 measured on the map); the
rest is the count of tests. No deployment file changed (`--check-shipped` passes).

**The 12 km design point with them** (reference ship of +25 dB, free field, 5 m/s wind,
197 dB; one row's SNR at 12 km is 14.6 dB on the face, 4.6 dB on the static frame's row
and 2.5 dB on the test AUV's):

| Build | Rows | Margin at 12 km: before, after | Detection probability: before, after | Reach, ship (at 0.9) / small target, after |
| --- | --- | --- | --- | --- |
| `flank_face_1x32` | 1 | -1.0, -1.1 dB | 0.24, 0.22 | 11.5 km (10.7) / 4.7 km |
| `flank_face_2x32` | 2 | +1.5, +1.4 | 0.89, 0.87 | 12.7 km (11.9) / 5.3 km |
| `flank_face_3x32` | 3 | +3.0, +2.9 | 0.99, 0.99 | 13.4 km (12.6) / 5.7 km |
| `flank_static_2x32` | 2 | -8.2, -8.3 | 0.00, 0.00 | 8.5 km / 3.3 km |
| `flank_static_3x32` | 3 | -6.7, -6.9 | 0.00, 0.00 | 9.0 km / 3.5 km |
| `flank_testauv_1x32` | 1 | -12.7, -12.8 | 0.00, 0.00 | 6.9 km / 2.6 km |

Reach moved by 0.1 km at most. 32 hydrophones in one row still need 198 dB for 12 km
(197.9 dB, 515 W acoustic, omnidirectional). At 194 dB with a 1 s pulse three rows now
have -0.1 dB of margin (detection probability 0.46; it was 0.0 dB and 0.50) and two rows
-1.6 dB (0.13; it was -1.5 dB and 0.16). **Not regenerated:** the depth planner
(`docs/design/flank_depth_planner.json`, `.png`) and `docs/figures/fjord_depth_plan.md`,
so the depth-plan margins printed in this file and in `DESIGN.md` are 0.11 to 0.15 dB
kind.

### False alarms: the old factor, the measured constants, the verification

Source: `tools/detector_search_factor.py` (measures the constants; `--verify` checks the
whole detector); `tests/python/test_detector.py`, `tests/cpp/test_detector.cpp`.
400 noise-only pings for each of one, two and three rows of 32, 0.8 km window, each test
alone, counted on the chain's own map with the detector's own code.

| Test, rows | Flat factor 2.5: found / asked at 10, 3, 1, 0.3, 0.1 a ping | Constant with the growth law, same budgets | Pooled, 3 a ping and fewer |
| --- | --- | --- | --- |
| sample, 1 | 0.83, 0.86, 0.85, 0.93, 1.05 | 0.215, 0.197, 0.179, 0.176, 0.184 | 0.191 ± 0.005 |
| sample, 2 | 1.05, 1.14, 1.19, 1.28, 1.38 | 0.215, 0.211, 0.203, 0.201, 0.201 | 0.208 ± 0.005 |
| sample, 3 | 1.08, 1.19, 1.35, 1.43, 1.60 | 0.188, 0.189, 0.198, 0.194, 0.204 | 0.192 ± 0.004 |
| cell mean, 1 | 0.63, 0.69, 0.67, 0.64, 0.70 | 0.524, 0.534, 0.488, 0.445, 0.465 | 0.515 ± 0.015 |
| cell mean, 2 | 0.67, 0.73, 0.75, 0.75, 0.82 | 0.528, 0.539, 0.524, 0.499, 0.525 | 0.532 ± 0.015 |
| cell mean, 3 | 0.71, 0.79, 0.92, 1.08, 1.18 | 0.550, 0.571, 0.627, 0.704, 0.730 | 0.598 ± 0.016 |

Counts are 28 to 4327 an entry; the cell-mean rows were measured with the looks corrected.
Pooled over budgets of 3 to 0.1 a ping the flat factor ran 0.86, 1.16 and 1.24 times the
budget for one, two and three rows. The pooled constants are in the code as
`kSearchSample` and `kSearchMean`. The three-row cell mean's constant rises as the budget
tightens (0.55 to 0.73): the growth law does not hold it, and the cause is not found.

**The whole detector with the constants in** (both tests; 300 other noise-only pings per
row count):

| Rows | Found / budget at 3, 1, 0.3 a ping | Counts |
| --- | --- | --- |
| 1 | 0.96, 0.92, 0.89 | 860, 276, 80 |
| 2 | 0.91, 0.93, 0.90 | 817, 278, 81 |
| 3 | 0.87, 0.86, 0.79 | 784, 258, 71 |

Statistical error is 0.03, 0.06 and 0.10 at the three budgets. All are within about 20 %
of the budget, and under it: a place both tests flag is one detection, and each test was
calibrated alone. **Nothing is measured at the default budget** (one false detection in a
thousand pings; about 100 000 pings would be needed). By its measured trend the three-row
cell mean could run 1.5 times over its share there. The constants belong to one map
(bearings every 0.5 degrees, 2 m cells of 8 samples, Hann window, 15 m merge).

### False alarms at the default budget, counted (D-168, issue sonar-ydi)

Source: `tools/detector_search_factor.py --at-default` and `--replay`; L4; HF jobs
6b03d2718d268c0fbd23ad8d (long-range), 6b03efcc130a00b5aa8290a6 (flank, static two rows),
6b04188d7a38dcb7ff6e8e25 (static three rows, timed out at about 43 000 pings: its count is from the
last progress line, not split by test). The shipped detector (both tests, the constants in the
code, 1e-3 a ping) through the C++ chain on CUDA, on noise-only pings. "Detector" is its own
output (the chain's `min_snr_db` floor set to 0); "reported" is what the chain as shipped reports,
above 9 dB. Intervals are exact Poisson 95 %.

| Map, rows | Pings | Detector: found, / budget (95 %) | Reported > 9 dB / budget |
| --- | --- | --- | --- |
| long-range (D-134), 1 | 100 000 | 79, 0.79 (0.63–0.98) | 0.79 |
| long-range, 2 | 100 000 | 90, 0.90 (0.72–1.11) | 0.60 (0.46–0.77) |
| long-range, 3 | 89 594 | 72, 0.80 (0.63–1.01) | 0.37 (0.25–0.52) |
| flank_32, 1 | 100 000 | 76, 0.76 (0.60–0.95) | 0.74 (0.58–0.93) |
| static, 2 | 41 553 | 42, 1.01 (0.73–1.37) | 0.75 (0.51–1.06) |
| static, 3 | 40 000 | 29, 0.73 (0.49–1.04) | not split (job timed out) |

Pooled over all six: 0.82 of the budget (0.74–0.91). No ping held more than one false detection.
The one-row intervals lie just under the budget; the constants are kept (owner's choice, D-168).

Each test alone, replayed exactly on the host (the replay matched the GPU count on all five maps):

| Map, rows | Single sample / its share (constant it implies; table) | Cell mean / its share (implied; table) |
| --- | --- | --- |
| long-range, 1 | 0.70 (0.49–0.97); 0.134; 0.191 | 0.94 (0.69–1.25); 0.484; 0.515 |
| long-range, 2 | 0.66 (0.45–0.93); 0.137; 0.208 | 1.22 (0.93–1.57); 0.649; 0.532 |
| long-range, 3 | 0.69 (0.47–0.98); 0.133; 0.192 | 0.94 (0.68–1.27); 0.561; 0.598 |
| flank, 1 | 0.64 (0.44–0.90); 0.122; 0.191 | 0.90 (0.66–1.20); 0.464; 0.515 |
| static, 2 | 0.67 (0.37–1.13); 0.140; 0.208 | 1.35 (0.90–1.95); 0.717; 0.532 |

Pooled: the single-sample test runs 0.67 of its share (0.57–0.79); the two-row cell mean 1.26
(1.01–1.55); the one-row and three-row cell means 0.92 and 0.94. D-134 expected the three-row cell
mean to run about 1.5 times over at the default; it does not.

### Two stacked rows at 3 km: what they read, and the sigma they now state (D-133)

Source: the `flank_face_2x32` rehearsal scenario with the target moved through the
column, three pings each, C++ chain (`PHYSICS_NOTES.md` Sec. 29.1);
`tests/python/test_multipath_sigma.py`. Two rows 1.5 m apart, array 30 m deep in 100 m of
water, target at 3 km.

| Target depth | Elevation read | Depth reported |
| --- | --- | --- |
| 10 m | +0.49° to +0.57° | 0 to 4 m |
| 25 m | +0.36° to +0.42° | 8 to 11 m |
| 45 m | +0.37° to +0.53° | 2 to 11 m |
| 60 m | -1.43° to -1.38° | 95 to 98 m |
| 80 m | -1.33° to -1.21° | 93 to 100 m |
| 95 m | -1.49° to -1.41° | 92 to 96 m |

The reading is the sea surface (+0.57°) or the sea bed (-1.34°). It says in which part of
the column the target is and no more.

| Case | Depth error | Stated sigma: before, with `multipath_sigma` | Error in sigmas: before, after |
| --- | --- | --- | --- |
| Rehearsal self-test, target at 60 m, three pings (98.5, 97.0, 11.0 m read) | 38.5, 37.0, 49.0 m | 14.5, 14.5, 10.9 m; 25.0, 24.4, 41.0 m | 2.6, 2.5, 4.5; 1.54, 1.52, 1.19 |
| The 18 pings of the sweep | | 19 to 48 m | worst 1.53 |
| Two rows at 1 km, targets at 10, 30, 60, 90 m, 12 pings | 0.4 to 6.3 m | 3.9 to 38 m | at most 0.59 |
| Three rows at 1 km, target at 60 m | 1.1 to 1.6 m | 3.9 m (the term 1.8 m; not flagged) | |

Both engines give the same rehearsal figures, and the three depths are flagged
`depth_multipath_limited`. At 1 km with two rows the term is too wide by three to five
times for the targets at 10 and 30 m (22 to 38 m stated). The weak-pull limit agrees with
its closed form within 5 % in three geometries. The `shallow` self-test of the two-row
builds passes with a 118 m sigma that comes from the attitude-gap term, which was there
before.

### Multipath depth through rays on the test AUV (D-136)

Source: `docs/figures/ssp_range_study.md` (regenerated; only these two rows changed),
`tests/python/test_refraction_rays.py`. `ssp_front_testauv_trial_1row`: target 15 m deep
in 30 m of water, array and projector at 10 m, 2 kHz of band.

| State | Answer |
| --- | --- |
| before | no depth, reason `window`, on every detection (a NaN delay sized the beam window) |
| with the window fixed only | 29.8 m for the 15 m target (the 0.6 m of water left was fitted) |
| as committed | no depth, `multipath_reason: unresolvable`, `multipath_searched_m` [29.3, 29.9] m, in both waters and with or without a bottom model |

The surface echo separates only from 29.3 m down, the sea bed is at 30 m, and the depth
step the delay can resolve is 9.8 m. The flat pattern is unchanged.

### The FLS merge on six full scenes (D-135)

Source: `tools/gallery.py` with `gallery.FLS_MERGE` off (head) and on (merged); CPU, one
simulation each; `tests/python/test_realistic_scenes.py`, `test_detect.py`. The merge is
the multiscale detector's grouping rule (`detect.group_flagged`) with the chain's own
distances, 1.9 m in range and 0.73°.

| Scene | Tracks: `gallery.json` / head / merged | Named objects, in the same order |
| --- | --- | --- |
| `fls_120k_transit` | 7 / 7 / 6 | pinnacle 0.62 / 0.53 / 0.03 m/s; others unchanged |
| `fls_170k_transit` | 4 / 4 / 3 | anchored boat static / uncertain / static (0.03 / 0.14 / 0.02 m/s) |
| `fls_330k_transit` | 2 / 4 / 3 | anchored boat not tracked / 1.68 m / 2.29 m; pinnacle not tracked in all three |
| `fls_170k_traffic` | 11 / 13 / 8 | anchored boat 0.16 / 0.18 / 0.18 m/s; false movers 3 / 2 / 0 |
| `fls_120k_cluttered_seabed` | 65 / 64 / 36 | line tracks 15 / 16 / 0; false movers 4 / 4 / 7; anchored boat 0.02 / 0.03 / 0.32 m/s |
| `fls_120k_rough_surface` | 57 / 56 / 52 | boat under way 4.72 / 4.72 / 8.08 m/s (true 5.0), mover / mover / uncertain |

The `gallery.json` column is the file before its regeneration at commit `4530dc4`. The
regenerated file equals the "head" column in every cell of this table.

In the thinned `fls_170k_traffic` test the merge takes the anchored boat from 1.92 to
0.29 m/s. The thinned `fls_120k_transit` test fails with it (pinnacle 1.6 m/s against a
1.2 limit). It is left off; the slowest scene, `fls_120k_rough_surface`, took 4.7 minutes.

### The fjord rehearsal, regenerated

Source: `tools/fjord_rehearsal.py --ranges 300,1000,2000` →
`docs/figures/fjord_rehearsal.md` and `.json` (commit `506e959`; the file's header says
`b808d73`, one commit earlier, before the scoring change). The earlier table was from
`f2bf420`, before the detector rework. Target SNR in dB, earlier → regenerated:

| Build, target | open water | profile and section | + late tail | fjord as shipped | + own ping at -43 dB (what-if) |
| --- | --- | --- | --- | --- | --- |
| test AUV, 1 row, 10 dB target at 500 m | 47.5 → 55.5 | 39.4 → 49.5 | 26.3 → 33.5 | 26.5 → 33.8 | not detected, both |
| the same at 300 m | 55.8 → 62.9 | 52.8 → 61.5 | 29.9 → 46.5 | – | not detected, both |
| the same at 1000 m | 32.3 → 40.9 | 31.0 → 39.5 | 22.5 → 28.4 | – | not detected, both |
| the same at 2000 m | 16.3 → 26.2 | 28.6 → 37.6 | 24.4 → 32.4 | – | 24.2 → 32.0 |
| static, 2 rows, 15 dB target at 2.6 km, 1 s pulse | 32.3 → 39.6 | 34.9 → 43.9 | 15.0 → 43.6 | 15.1 → 50.0 | 15.0 → 43.5 |
| static, 3 rows, 10 dB target at 150 m | 68.6 → 76.6 | 64.0 → 71.6 | 24.6 → 29.1 | 24.6 → 29.1 | 14.0 → not detected (0 of 4 pings) |

- The tool ran every variant: the three that carry the open-water noise into the fjord
  scenario name it under `environment_overrides`.
- The two-row tail variants moved most because of the scoring. The detector reports the
  echo and the basin tail as one detection at their energy-weighted range, 61 to 64 m
  behind the target; the tool had scored that detection as "behind" the target. It now
  takes a detection's first arrival and extent.
- A track on the target is confirmed at ping 3 in every case where it is detected. In the
  three-row own-ping what-if the target is not detected and a track appears at ping 4 (it
  was detected on 4 of 4 pings, track at ping 3).
- Detections that are not the target: at most 7.2 a ping (they were up to 56). Tracks not
  on the target: none with the deployed settings (they were up to 54); one alternative
  setting (CFAR guard 30 m, train 100 m, fjord as shipped, one row) leaves 2.
- `chain.min_snr_db: 15` on the one-row fjord variant leaves 1.5 detections a ping, no
  track off the target and the target's SNR unchanged (33.8 dB).
- Range: the detection reads 24 to 31 m long at 500 m and 21 to 27 m at 1 km, its first
  arrival within 2 m; at 2.6 km the detection reads 42 to 64 m long and its first arrival
  6 to 8 m.
- Depth, three rows at 150 m: 21.4 to 21.6 m for a target at 18.0 m (stated sigma 2.7 m)
  as deployed, 18.1 to 18.4 m with the profile given. Two rows at 2.6 km with the tail:
  41 m for 60 m with 127 m of sigma.

### The 12 km study, rerun with the shipped deployment files

Source: `tools/flank_12km_study.py` with Bellhop set → `docs/design/flank_12km.json`,
regenerated at commit `e10b17f` (64 arrivals kept by energy, D-137; water at 1496.8 m/s,
D-140); the run of `1efa598` in brackets where it differs. All 21 cases, six pings each.
Cells are one / two / three rows.

| Case | Pings detected | Median SNR, dB | Track confirmed at ping | Pings with several possible elevations |
| --- | --- | --- | --- | --- |
| `flank_12km`, image-source paths | 6 / 6 / 6 | 17.7 / 14.5 / 14.9 (17.8 / 14.9 / 14.2) | 3 / 3 / 3 | – / 5 / 5 (– / 5 / 6) |
| the same, noise only | 6 / 6 / 6 | 17.2 / 15.0 / 15.2 (16.4 / 14.9 / 14.4) | 3 / 3 / 3 | – / 5 / 4 (– / 5 / 5) |
| `flank_12km`, Bellhop (100 m over sand) | 6 / 6 / 6 | 22.4 / 20.1 / 20.9 (24.0 / 22.4 / 23.5) | 3 / 3 / 3 | – / 5 / 4 (– / 6 / 4) |
| `flank_env_deep_silt_1000m`, Bellhop | 0 / 0 / 0 | – | none | – |
| `flank_env_gravel_30m`, Bellhop | 6 / 6 / 6 | 33.8 / 34.3 / 34.4 (33.9 / 35.0 / 35.1) | 3 / 3 / 3 | – / 0 / 0 |
| `flank_env_summer_mud_60m`, Bellhop | 0 / 0 / 0 | – | none | – |
| `flank_env_winter_sand_200m`, Bellhop | 6 / 6 / 6 | 23.6 / 31.4 / 32.6 (24.7 / 32.9 / 33.9) | 3 / 3 / 3 | – / 6 / 6 |

Against the run of `1efa598`: the same pings detected and the same track ping in every
case; the Bellhop SNRs 0.1 to 2.6 dB lower with the extra arrivals and the water's own
speed, the image-source ones within 0.8 dB either way. At `1efa598` detection, SNR and
tracks were identical to the file before it in every case that existed.
With `sector_from_rays` more detections carry the ambiguity flag than before (two rows
were 0 to 3 of 6 pings, three rows 1), except in the gravel water, where none does. The
depth sigma at 12 km is 2960 to 3010 m.

## Four default changes (D-137 to D-140)

CPU build, one run each, shipped deployment files, C++ chain. Every figure is one seed.

### Arrivals kept by energy (D-137)

Measured before the arcs and the water's sound speed were applied. The `flank_env_*`
scenarios are at their own ranges.

| Scenario | Kept | Energy left out | Simulation, s per ping | Pings detected | SNR, dB |
| --- | --- | --- | --- | --- | --- |
| `flank_face_2row_shallow` | 1 → 8 bounces (cap) | next order -4.2 dB | 0.2 → 1.0 | 4/4 → 4/4 | 40.4 → 39.2 |
| `flank_testauv_trial_1row` | 1 → 8 (cap) | next order -18.8 dB | 0.4 → 0.9 | 4/4 → 4/4 | 55.5 → 58.0 |
| `flank_static_trial_2row` | 1 → 8 (cap) | next order -4.8 dB | 0.8 → 10.2 | 4/4 → 4/4 | 39.6 → 38.7 |
| `flank_12km` | 40 → 64 arrivals (cap) | 9.8 % → 1.5 % | 18.3 → 41.1 | 6/6 → 6/6 | 24.0 → 22.4 |
| `flank_12km_2row` | 40 → 64 (cap) | 9.7 % → 1.5 % | 31.2 → 74.2 | 6/6 → 6/6 | 22.4 → 19.9 |
| `flank_12km_3row` | 40 → 64 (cap) | 9.7 % → 1.5 % | 46.5 → 110.1 | 6/6 → 6/6 | 23.5 → 21.2 |
| `flank_env_gravel_30m` | 40 → 64 (cap) | 34.1 % → 14.1 % | 15.8 → 36.7 | 6/6 → 6/6 | 33.4 → 30.2 |
| `flank_env_winter_sand_200m` | 40 → 50 | 2.7 % → 0.2 % | 15.7 → 22.8 | 6/6 → 6/6 | 21.9 → 21.6 |
| `flank_env_summer_mud_60m` | 40 → 13 | 0 → 2.8 % | 3.6 → 2.6 | 0/6 → 0/6 | not detected |
| `flank_env_deep_silt_1000m` | 40 → 14 | 0 → 0.3 % | 4.4 → 3.2 | 0/6 → 0/6 | not detected |

Every detected case still confirms its track at ping 3. Detection extent went from 6 m to
58–104 m in the three trials and from 114–118 m to 128–142 m at 12 km.
`flank_12km_2row` gives a depth on 2 pings of 6 (was 6 of 6). `flank_face_2row_shallow`
reads 88 to 95 m for a target at 60 m (16 to 18 m before, also wrong). The budget's 12 km
margins (-1.1 / +1.4 / +2.9 dB) did not move: `tools/design_report.py` rewrites its
outputs byte-identical.

Generator self-tests after D-137, both engines: `flank_testauv_1x32`,
`flank_static_3x32`, `flank_face_1x32`, `flank_face_2x32` and `flank_face_3x32` pass;
`flank_static_2x32` fails `shallow` and `rehearsal` (candidates 3.7° from the truth,
sigma 46.5 m). First-arrival range errors -2.2 to +0.7 m; `range_m` errors +5.7 to
+31.5 m; extents 58 to 110 m.

### Enclosed water: `min_snr_db: 15` against the short CFAR window (D-138)

Fjord scenarios as shipped; both settings keep the target on 4 pings of 4 with one, two
and three rows.

| Setting | Other detections per ping (1 / 2 / 3 rows) | Tracks off the target |
| --- | --- | --- |
| `min_snr_db: 15` | 1.5 / 1.5 / 0.2 | 0 |
| short CFAR window (guard 30 m, training 100 m) | 6.0 / 0.5 / 1.8 | 2 (one row) |

In the own-ping what-if neither holds the target everywhere, and the short window finds a
10 dB target that `min_snr_db: 15` does not (three rows at 150 m: 4/4 at 10.6 dB; one row
at 1 km: 3/4 at 13.7 dB). With three rows `min_snr_db: 15` confirmed the track at ping 4;
since the tracker change (D-141) it confirms at ping 3, as the other settings do
(`docs/figures/fjord_rehearsal.md` regenerated at `e10b17f`).

Fjord table regenerated (`docs/figures/fjord_rehearsal.md`); the fjord rows are unchanged,
the open-water rows moved with D-137: one row 55.5 → 58.0 dB at 500 m, 40.9 → 47.4 at
1 km, 26.2 → 38.5 at 2 km; two rows 39.6 → 38.9 dB with candidates on 4 of 4 pings; three
rows 76.6 → 76.8 dB.

### Stepped ray against arcs (D-139)

Same records, `ray_method: steps` against `arcs`; the two engines' moves agree to 0.001 m.

| Where | Largest move of `depth_m` |
| --- | --- |
| generator self-tests, six builds, both engines | 0.003 m |
| `flank_elevation_free`, 1 km | 0.08 m |
| `flank_face_2row_shallow`, 3 km | 0.01 m |
| `ssp_thermocline_static_trial_3row`, `ssp_front_static_trial_2row`, profile given, 2.6 km | 0.33 m |
| `flank_12km_2row`, `_3row`, 12 km | 0.46 m, 0.55 m (a track: 0.61 m) |
| fjord, two and three rows, profile given | 0.04 m, 0.02 m |

Outside the shipped cases (own depth 10 to 225 m, 150 m to 12 km, ±10°): at most 0.9 m in
+0.017 /s; up to 2.8 m at 12 km in -0.017 /s; up to 10 m at 12 km in -0.05 /s. An exactly
level ray in -0.017 /s at 3 km: the stepped ray is 51 m from the closed form, the arcs
0.02 m.

### Sound speed from the water (D-140)

Unweighted MINSAS along-track sidelobe -32.8 dB at 1489.8 m/s (-34.8 at 1500).
`fls_120k_transit` thinned: 10, 11, 10, 13 detections (12, 11, 10, 12).
`fls_120k_cluttered_seabed` thinned, 8 pings: 58 confirmed tracks (65), 6 movers (8), both
boats `uncertain` (were `static` and `line`).

### The gallery after the four changes

Source: `tools/gallery.py`, full size, CUDA on an NVIDIA L4 (Hugging Face job, tree of
commit `ebdb22a`) → `docs/figures/gallery.json`. Before → after; scenes not listed changed
by a detection or less, or not at all.

| Scene | What moved |
| --- | --- |
| `flank_12km` | ship `uncertain` (4.3 m/s) → `multipath` (5.1 m/s, true 6.0); tracks 8 → 12 (movers 2 → 4, multipath 3 → 7, uncertain 3 → 1); detections per ping 3–13 → 7–15 |
| `flank_far_mover` | tracks 2 → 4 (multipath 1 → 2, uncertain 0 → 1); ship still `mover` (5.9 m/s) |
| `flank_env_gravel_30m` | tracks 1 → 2 (one multipath); detections per ping 1–2 → 1–3 |
| `flank_env_winter_sand_200m` | movers 1 → 2, one of them not on a moving object (0 before) |
| `flank_trial_1000m` | peak over median 30.2 → 29.8 dB |
| `fls_120k_transit` | pinnacle `static` → `uncertain`; tracks 7 → 8 |
| `fls_170k_transit` | anchored boat `uncertain` → `static` |
| `fls_170k_traffic` | crossing boat `mover` (4.5 m/s) → `line` (15.4 m/s); tracks 13 → 14; movers not on a moving object 2 → 3 |
| `fls_120k_cluttered_seabed` | movers 5 → 9, not on the boat 4 → 8; static 31 → 21, line 16 → 19, uncertain 12 → 15; boat under way 5.7 → 4.9 m/s, still `mover` |
| `fls_120k_rough_surface` | tracks 56 → 54; movers not on the boat 7 → 8 |
| `flank_patrol` | detections per ping 5–7 → 3–6 |

### The gallery's changes, seed by seed

Source: `tools/gallery.py`'s scene runners called from a script outside the repository,
full size, CPU, host backend, Bellhop for the long-range scenes. Sound speed and
`max_arrivals` set in a copy of the configuration (both the scene's and Bellhop's copy of
the speed); nothing in the repository changed. At each scene's own seed (63, 61, 51) the
runs reproduced the stored GPU galleries before and after the four changes exactly
(classes, speeds, track counts, peaks). "Old" is 1500 m/s and 40 arrivals, "new" is the
water's speed and the energy rule; the FLS scenes differ only in speed.

`fls_170k_traffic`, crossing boat (true 4.0 m/s), class and fitted speed:

| Seed | 63 | 64 | 65 | 66 | 67 | 68 | 69 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 m/s | mover 4.5 | line 12.1 | uncertain 13.1 | uncertain 6.7 | line 17.9 | mover 14.5 | mover 4.3 |
| 1496.8 m/s | line 15.4 | mover 9.2 | mover 4.2 | uncertain 6.7 | mover 18.1 | uncertain 9.7 | mover 4.3 |

The boat closing head-on is a `mover` at 6.0 m/s on all 14 runs.

`fls_120k_cluttered_seabed`, movers that are not the boat:

| Seed | 61 | 62 | 63 | 64 | 65 | 66 | 67 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 m/s | 4 | 2 | 5 | 4 | 6 | 2 | 2 |
| 1496.8 m/s | 8 | 3 | 6 | 7 | 2 | 1 | 3 |

The boat under way is a `mover` on 6 of 7 seeds at 1500 m/s (`line` on seed 65) and 5 of 7
at 1496.8 m/s (`line` on 62, `uncertain` on 65). Static tracks 18 to 31 at 1500 m/s.

`flank_12km`, the ship's own track:

| Seed | 51 | 52 | 53 | 54 | 55 | 56 |
| --- | --- | --- | --- | --- | --- | --- |
| old | uncertain 4.3 | uncertain 5.2 | multipath 4.6 | multipath 4.3 | multipath 3.9 | uncertain 5.7 |
| new | multipath 5.1 | multipath 5.8 | mover 5.3 | multipath 4.7 | mover 5.3 | uncertain 3.2 |

Confirmed tracks: old 8 to 11, new 12 to 13. Movers off a moving object: none in any run.

`flank_env_gravel_30m` (seeds 51 to 53) and `flank_env_winter_sand_200m` (its own
profile water; only the arrivals rule differs):

| Water, setting | Peak over median, 32 hydrophones, dB | Ship position error, m | Movers off a moving object |
| --- | --- | --- | --- |
| gravel, old | 34.7, 34.5, 34.7 | 24, 23, 24 | 0, 0, 0 |
| gravel, new | 31.4, 31.4, 31.2 | 38, 39, 39 | 0, 0, 0 |
| gravel, 1500 m/s with the energy rule (seed 51) | 31.5 | 39 | 0 |
| gravel, 1496.8 m/s with 40 arrivals (seed 51) | 34.6 | 23 | 0 |
| winter sand, 40 arrivals | 30.4, 30.1, 30.1 | 31, 29, 22 | 0, 0, 0 |
| winter sand, energy rule | 30.1, 29.8, 29.7 | 31, 28, 24 | 1, 0, 0 |

The ship is a tracked `mover` in every gravel and winter-sand run.

### Why the tracker loses the crossing boat, and four association rules

Source: per-ping detections of full-size scenes saved from `tools/gallery.py`'s runners
(CPU, scenes as shipped) and replayed through `gpusonar.detect.Tracker` and variants of
its association step, scored as the gallery scores (`classify_and_score`). Replaying the
shipped tracker reproduced the stored classes of every run. Scripts outside the
repository; nothing in it changed.

**The fault.** In `fls_170k_traffic` the crossing boat's hull gives one strong detection
(SNR 29 to 33 dB) within 1.3 m of the truth on every ping. Its wake gives detections fixed
in the water 5 to 10 m apart for 60 m astern. A new track starts with a speed sigma of
6 m/s, so on its second ping its gate reaches the next wake detection forward; taking it
gives the track a forward speed that predicts it onto the next one. Several such tracks
climb the wake at 11 to 14 m/s and, because each track takes its nearest gated detection
in list order rather than the best pair first, they take the hull's detection from the
hull's own track. The track nearest the boat at the last ping is then one of the climbers
(seed 64: started 48 m astern, 12.1 m/s, classed `line`).

**Rules compared** (all keep "confirmed tracks choose first" except where stated):
in order (shipped); closest pair first (Mahalanobis d²); likelihood first (d² + ln|S|);
most hits first, then d²; optimal one-to-one assignment (Hungarian, d², no tiers).
A named object is right if a moving one is a `mover` within 20 % of its true speed and a
still one is `static`; objects no rule tracks (kayak, buoy, pinnacle) count as wrong in all.

| Scene (seeds) | In order | Closest first | Likelihood first | Most hits first | Hungarian |
| --- | --- | --- | --- | --- | --- |
| `fls_170k_traffic` (7), right / false movers | 16/21, 11 | 19/21, 11 | **21/21, 7** | 21/21, 10 | 19/21, 17 |
| `fls_120k_cluttered_seabed` (3) | 5/6, 17 | 4/6, 2 | 4/6, 2 | 4/6, 2 | 4/6, 4 |
| `fls_120k_rough_surface` (3) | 2/9, 22 | 2/9, 31 | **1/9, 34** | 1/9, 26 | 3/9, 21 |
| `fls_120k_transit` (3) | 11/12, 0 | 11/12, 0 | 11/12, 0 | 11/12, 1 | 11/12, 0 |
| `fls_170k_transit` (3) | 9/12, 0 | 8/12, 0 | 8/12, 0 | 8/12, 0 | 8/12, 0 |
| `fls_330k_transit` (3) | 9/12, 0 | 9/12, 0 | 9/12, 0 | 9/12, 0 | 9/12, 0 |
| all 22 runs | 52/72, 50 | 53/72, 44 | 54/72, 43 | 54/72, 39 | 54/72, 42 |
| `flank_12km` (6), ship a `mover` | 2/6 | – | 2/6 | 1/6 | 3/6 |

The crossing boat is right on 7 of 7 seeds with every rule that does not go in list order
(2 of 7 in order). In the cluttered scene the boat's track is right with every rule; where
it becomes `line` it is because twice as many seabed objects now keep steady tracks and
some fall in the corridor ahead of and astern of it. In the rough-surface scene every rule
but the Hungarian gives more movers among the wave glints. At 12 km no rule helps: the
ship's own track is mostly classed as an echo of a stronger track (the classifier's
multipath rule), not lost by association.

### The gallery with most-probable-first association (D-141)

Source: `tools/gallery.py`, full size, CUDA on an NVIDIA L4 (Hugging Face job, tree of
commit `1442de5`) → `docs/figures/gallery.json`. Against the gallery before it (tree of
`ebdb22a`): no image number and no detection count moved in any scene; only tracks and
classes did. Scenes not listed are unchanged.

| Scene | Before → after |
| --- | --- |
| `fls_170k_traffic` | crossing boat `line` 15.4 m/s → **`mover` 4.5 m/s** (true 4.0); tracks 14 → 13; movers off a moving object 3 → 1 |
| `fls_120k_cluttered_seabed` | movers not the boat 8 → 0; static 21 → 47, line 19 → 10, uncertain 15 → 8; **boat under way `mover` → `line`** (4.9 m/s both) |
| `fls_120k_rough_surface` | **movers off a moving object 8 → 13**; tracks 54 → 56; boat `mover` 4.9 → 5.5 m/s (true 5.0), 0.7 → 1.4 m off |
| `fls_170k_transit` | **anchored boat `static` → `uncertain`** (0.24 ± 0.05 m/s) |
| `fls_120k_transit` | pinnacle still `uncertain`, 0.82 → 0.06 m/s |
| `flank_12km` | ship `multipath` 5.1 → `uncertain` 3.3 m/s (true 6.0); 26 → 24 m off |
| `flank_env_winter_sand_200m` | **ship 6.0 → 4.8 m/s** (true 6.0), still `mover`; 31 → 20 m off |
| `flank_env_deep_silt_1000m` | ship not tracked in either; nearest track 6.1 → 3.1 m/s |
| `flank_env_gravel_30m` | tracks 2 → 3 (one `static`) |
| `flank_patrol` | submarine 25.4 → 25.9 m off |

For the six FLS scenes these are the numbers the replay of saved detections gave for the
scene's own seed ("Why the tracker loses the crossing boat"): the same classes, false-mover
counts and speeds to 0.1 m/s. The long-range
scenes were not replayed beforehand.

### Shallow trials with the whole bounce series, and the self-test judged by depth (D-142, D-143)

One ping each, CPU, energy rule at caps 8, 12 and 16:

| Trial | Cap 8 | Cap 12 | Cap 16 |
| --- | --- | --- | --- |
| `flank_testauv_trial_1row` (30 m) | cut, next order -18.0 dB, 1.3 s/ping | 9 bounces, 1.1 s | 9 bounces, 1.3 s |
| `flank_face_2row_shallow` (100 m) | cut, -4.1 dB, 1.2 s | cut, -10.6 dB, 2.6 s | 14 bounces, 3.4 s |
| `flank_static_trial_2row` (100 m) | cut, -4.7 dB, 12.8 s | 12 bounces, 25.6 s | 12 bounces, 26.5 s |
| `flank_static_trial_3row` (30 m, no stated order) | 5 bounces | | |

Generator self-tests, six builds, both engines: at cap 8 with the angle rule 40 of 42
(`flank_static_2x32` `shallow`, `rehearsal`); at cap 16 with the angle rule 41 of 42
(`flank_face_2x32` `rehearsal`); at cap 16 judged by depth 42 of 42. Over the 54
ambiguous detections the judge's fold of the chosen candidate is within 1.6 m of the
chain's depth (0.005 m in free field).

| Case, cap 16 | Depth read, m (truth 60) | Stated sigma, m | Error / sigma |
| --- | --- | --- | --- |
| `flank_face_2row_shallow`, three pings, multipath term on | 73.7, 89.8, 92.6 | 18.7, 20.0, 20.0 | 0.73, 1.49, 1.63 |
| the same, angle's sigma only | 73.7, 89.8, 92.6 | 15.1, 14.5, 14.6 | 0.91, 2.05, 2.23 |
| `flank_static_trial_2row`, deployment file, two pings | 14.1, 13.2 (sea-bed bounce, -3.42°) | 123.3 | 0.37, 0.38 |
| `flank_face_2x32` `rehearsal`, ambiguous ping | 35.3; candidate 64.0 | 42.0 | 0.09 (by depth); 3.3° (by angle) |

Decimated against full-rate chain, two-row static trial, bounce reading: elevation
-3.29 / -3.42°, -3.32 / -3.44° (stated sigma 1.0°); depth 20.1 / 14.1, 18.8 / 13.2,
15.8 / 17.2 m (stated 123 m); track depth 19.5 / 13.6 m.

### Generated files regenerated after D-137 to D-143

Each tool run on the tree of commit `e10b17f` (CPU, idle machine but for the tool), its
output compared number by number with the file it replaced.

- `docs/figures/rough_surface_bands.json`: band depths within 0.12 dB (table under "Sea
  surface: frame and band depth").
- `docs/design/surface_image_validation.json`: the rough-surface rows' energy with the
  scattered part 0.1 to 0.16 dB lower; nothing else moved.
- `docs/design/flank_elevation_bench.json`, every entry re-measured on one tree (the old
  file mixed runs: its notes and under-load timings are gone with it):
  - `static_2row` reads a sea-bed bounce, 13 to 17 m for 60 m, sigma 123 m (was direct,
    52 to 58 m, sigma 122 m: D-142, open item 38).
  - `face_2row` is ambiguous on every ping at -3.87 degrees, 33 m (was about 0 degrees,
    26 to 34 m). `shallow` reads 46 m (44). `static_3row_300m_shallow` reads the direct
    path, 21.4 m (a bottom bounce, 27.7 m). `static_3row` 17.05 m (17.36).
  - `testauv_1row`: range error 10.1 to 10.2 m (0.4 to 0.9) and bearing error -0.24 to
    -0.28 degrees (under 0.01). The bench scores `range_m`, the energy-weighted centre of
    the direct echo and its nine bounces (open item 39); the bearing shift was not
    examined.
  - Free field: depth errors within 0.05 m, as before. Chain time per ping at scenario
    size 0.73 / 1.65 / 2.50 s for one, two and three rows (0.63 / 1.41 / 2.54).
- `docs/design/flank_stage2.json`: the study part regenerated identical; the CUDA
  timing (NVIDIA L4, Hugging Face job on `e10b17f`) re-measured: one full-rate ping of 0.5
  to 13 km takes 0.48 / 1.03 / 1.50 s for one, two and three rows (0.48 / 1.02 / 1.51 in
  the run of `5d91ba6`); decimating first 0.78 / 1.31 / 1.78 s. Load average 9 to 16 on 8
  threads again (the job builds first): upper figures.
- `docs/design/flank_range_study.json`, `flank_elevation_study.json` and the stage-2
  study: identical.
- `docs/figures/sst_validation.*`: the shift against the run of `5956b10` bisected to two
  commits. Pursuit: `99665ef`, source levels as RMS (D-102), every level involving echo or
  reverberation 3.01 dB higher (ridge over noise 27.13 to 30.14 dB), as intended. ASIAEX:
  `710b7ef`, the Gaussian Doppler spectrum by default (D-84), which the reproduction took
  although it meant to keep SST's rules; named Lorentzian again (D-144), every ASIAEX value
  equals the `5956b10` run.
- `docs/figures/fjord_depth_plan.md`: margins 0.1 to 0.2 dB lower; conclusions unchanged.
- `docs/benchmarks/gpu_benchmark_all_l4.{md,json}`: every stage with a CUDA backend, NVIDIA
  L4, tree of `e10b17f`: 93 cases, 36 host-only rows, none with an error. The tables it
  replaces (first run, commit `15f1121`) are kept as `gpu_benchmark_all_l4_15f1121.*`. The
  C++ live chain on the device, one / two / three rows: 0.0155 / 0.0282 / 0.0395 s a ping
  (0.0155 / 0.0275 / 0.0380 at `d9cb5b7`; 0.0097 / 0.0212 / 0.0310 at `15f1121`); on the
  host 0.151 / 0.306 / 0.455 s. The 6 to 9 ms on the device are the multiscale detector,
  which runs on the CPU (below, "Where the live chain's time per ping goes on the device").
- `docs/figures/ssp_range_study.*`, rerun from an empty results file (the tool reuses stored
  cases): only the depths with the local profile given moved, by 0.2 to 0.6 m (arc rays,
  D-139); detections, SNRs, elevations and the as-deployed depths are unchanged.
- `docs/figures/fjord_rehearsal.*`, rerun from an empty results file with the one-row ranges
  of the earlier file (`--ranges 300,1000,2000`): the fjord rows unchanged but for track
  confirmation (three rows, `min_snr_db: 15`: ping 3, was 4; D-141) and one track off the
  target in the one-row late tail at 1 km (none before). Open water: `range_m` offsets
  larger with the whole bounce series (+4.6 to +11.2 m at 2 km for one row; first arrivals
  unchanged), the two-row trial one sea-bed elevation, 36 m for 60 m (was candidates; D-142),
  the three-row trial 16.9 m (17.2).
- `docs/design/flank_12km.json`, `class_cases` (`--classes`, 21 minutes): every target class
  detected on the same pings, tracked from ping 3 and classed a mover, as before; SNR within
  0.4 dB except the submerged mover at 12 km in 100 m over sand with Bellhop (three rows):
  24.5 dB (31.7) with 64 arrivals kept by energy. Two rows now state a depth for the ship and
  the submerged movers (sigma 630 to 2510 m, covering the truth), where they stated none.
- `docs/scenarios/*.png` and `transmission_loss.json` (the 55 scenario diagrams in the
  repository; `tools/scenario_diagrams.py` mended, it stopped at the first scenario with a
  reverberation block): one-way losses 0.04 to 0.11 dB lower with the water's own speed.
- `docs/DESIGN.md` (`tools/design_report.py`, after all of the above): the 12 km margins
  unchanged (-1.1 / +1.4 / +2.9 dB); the depth-plan figures 0.1 to 0.2 dB lower and the
  three-row ship depth band 130 to 265 m (125 to 265); the bench and benchmark figures as
  above. Its test-AUV range "within 10.2 m" is the bench's `range_m` (open item 39).
- `docs/figures/decay_time_sensitivity.*`, rerun with the settings its rows name (the
  image-source case at 6 pings; the Bellhop cases at 3 pings, 12 arrivals and 3 taps; echo
  levels over 24 pings) into empty files and assembled under the same labels.
  `tools/decay_time_sensitivity.py` mended: since D-137 its `--max-arrivals` no longer
  reached the Bellhop scenarios. The tool runs the `multi_bounce: sum` variant on the first
  seed only, so that column has one seed (two before). Rule of thumb minus facet within
  1 dB in every case, as before (table under "Detection with the long-range array against
  the decay rule").
- `docs/design/flank_depth_planner.json`, `.png` (18 minutes): every margin 0.11 to 0.15 dB
  lower, as the detector recount of D-134 moved the thresholds (15.65 to 15.77 dB for one
  row on the face). Recommended own depths unchanged; reaches on the planner's grid one
  step shorter where a margin crossed zero (a large AUV at 13 m from the one-row face:
  5.68 to 4.90 km); three rows in deep water hold a ship from 130 m (125).

### Where the live chain's time per ping goes on the device (issue `sonar-y7a`)

Source: `tools/live_chain_ablation.py --backend cuda` (GPU job `liveablate`, NVIDIA L4, tree
of `e8d30de`) → `docs/benchmarks/live_chain_ablation_l4_e8d30de.json`. The benchmark's
live-chain case (C++ engine, map bearings, backprojection, the deployment file's chain without
`sync`), 8 pings, median after the first, three repeats in turn; repeats agree within 0.5 ms
(1.2 ms once). Milliseconds a ping, one / two / three rows:

| Variant | Time per ping | Against as deployed |
| --- | --- | --- |
| as deployed | 15.79 / 28.92 / 40.55 | |
| no coverage | 15.86 / 29.10 / 40.52 | +0.1 / +0.2 / -0.0 |
| no `sector_from_rays` | – / 28.96 / 40.34 | – / +0.0 / -0.2 |
| elevation step 0.5° (0.25° deployed) | – / 28.93 / 39.96 | – / +0.0 / -0.6 |
| attitude at transmit (arrival deployed) | – / 30.21 / 42.66 | – / +1.3 / +2.1 |
| no gradient terms | – / 28.63 / 40.52 | – / -0.3 / -0.0 |
| `cell_statistic: mean` (multiscale deployed) | 9.82 / 22.58 / 33.31 | **-6.0 / -6.3 / -7.2** |
| the chain section of `15f1121` | 15.91 / 27.56 / 37.55 | +0.1 / -1.4 / -3.0 |
| the same with `cell_statistic: mean` | **9.77 / 21.15 / 30.31** | -6.0 / -7.8 / -10.2 |

The first run's device times (`15f1121`) were 9.7 / 21.2 / 31.0 ms: its chain section with the
detector of that time reproduces them on today's code within 0.7 ms. The multiscale detector
(D-93) is `multiscale_detect` in `libs/live/src/detector.cpp`, CPU only, fed by the fine
power map brought back from the device every ping; `mean` runs `detect::cfar` on the
chain's backend. On the host the same variants are within the run-to-run spread (±20 ms on a
300 ms ping here). All variants report the same 3 detections on the last ping.

## Measured in D-193 to D-201 and the 3-D work (a summary; the entries and files named hold the rest)

| What | Result | Source |
| --- | --- | --- |
| Boundary models against Gallaudet (2001), printed band means, 68 kHz, 3 m/s wind | **`bubble_layer_surface` lies above the data**: +3.4 dB at 44-66° grazing, +13.0 dB at 27-38° (so "a lower bound" is not said of it against data); `hall_novarini` +12.6 / +22.2, `chapman_harris` +15.1 / +19.9 (outside its range), `kraus_surface` +10.7 / +15.8 dB. Bottom, `fluid_sediment` with the site's fitted inputs: −0.2 dB at 48-66°, +3.9 dB at 29-37°; the five roughness models agree to 0.001 dB there; class default `fine_silt` 5.0 and 0.8 dB low. The site is a silt-sand mixture (6.36 phi) | D-193; `tests/python/test_gallaudet_boundaries.py` (characterisations) |
| K reverberation shape from a density per cell (Abraham and Lyons 2002) | our `shape` is the paper's alpha (moments 1 to 6 to 1e-12); its worked example recomputed: 1.685 dB above Rayleigh at alpha 10 (printed 1.7), 2.694 dB at alpha 5 (printed 2.7) at a false-alarm probability of 1e-6; with `shape` given, outputs unchanged to the bit | D-196; `tests/python/test_reverb_statistics.py` |
| Bellhop 2-D against Bellhop3D's N × 2-D mode, level bed, 8 kHz | 0.001 dB at equal beams; the 1.0 dB at 7 km recorded with D-149 was the oracle's 121 Gaussian elevation beams (1.12 dB too quiet; 0.00 at 481); our provider within 0.19 dB of image sources from 2 to 7 km | D-197; `tests/python/test_bellhop_nx2d_agreement.py` |
| The fjord beds (piecewise linear), one-way loss at the target, 2-row / 3-row / 1-row | shipped 58.29 / 40.03 / 50.63 dB; every arrival summed 55.77 / 40.03 / 50.48; Bellhop's own loss run 55.57 / 39.71 / 49.38 (the 2-row's 2.7 dB is its 12-arrival limit) | D-199 (corrects D-197); `docs/tasks/PROPAGATION_3D.md` section 2 |
| Image sources off a tilted bed and walls (opt-in), `fls_120k_quay_multipath` | the sphere's bed ghost at +2.58 m and 8.10° (geometry +2.54 m, 8.13°), −6.6 dB on the direct echo; the 5° cross-slope moves it 1.44°; the wall ghost at +4.80 m, 35.5° (geometry +4.75, 35.36), −7.1 dB. The FLS chain tracks the ghosts as objects; its `multipath` class fires on none (4 pings, one seed) | D-201; `tests/python/test_image_planes.py`, `test_multipath_scenes.py`; issue `sonar-izys` |
| SAS with bed multipath, `sas_auv_multipath` against `sas_auv_multipath_free` | bed-bounce copy 2.7 to 6.6 dB over the direct echo; seabed median +2.9 dB; sharpness 178,767 -> 63,747 | D-201; issue `sonar-ya2c` |
| The `eigenray3d` tier over the seamount (hat 241 × 181) against Bellhop3D's converged 3-D field, bearings −24, −4, 16, 36° | ours − 3-D −0.01, −0.10, −1.17, +0.01 dB (bound 1.5 dB); ours − N × 2-D −0.45, +3.37, +2.24, −0.71 dB | `docs/tasks/PROPAGATION_3D.md` P4; `test_seamount_3d.py::test_eigenray3d_tier_over_the_seamount` (`GPUSONAR_SLOW_ORACLES=1`, 8 minutes) |
| The `eigenray3d` tier's cost, shared 4-core CPU | a level bed 3.3 s a run; the seamount 19 to 219 s a run; `flank_seamount_3d` 231 s (four runs of 57 s), arrival files under 1 kB; 3.6 to 4.8 kB a receiver binary | `docs/tasks/PROPAGATION_3D.md`, "Cost of the eigenray3d tier" |
| `flank_patrol`'s small vehicle | 3.8 to 5.1 dB over its local background (median 4.4, 28 pings) against the 12 dB cut; bottom reverberation 21.9 dB over the noise at 2.2 km; the link budget's ~30 dB has no reverberation term | D-198 |

## Measured in D-230 to D-233 (the third 2026-11-26 batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records or the planner's model; none is from real water.

| What | Result | Source |
| --- | --- | --- |
| The sweep's Doppler bank through the live chain, both engines (equal to the printed digit), margin off → on | **every target loses**: `flank_patrol` wreck 14.63 → 9.33 dB, `flank_12km` ship 9.11 → 5.57, `flank_far_mover` ship 12.35 → 8.84, `flank_patrol` submarine 11.69 → 8.32; the background of the maximum over 17 to 35 hypotheses rises 4.8 to 5.6 dB, more than the mismatch recovered (a point: 11.1 of 11.7 dB on the map). Regenerated on an L4 under D-251 (2026-11-27, `sonar-rar0`; DOPPLER.md "The outputs D-251 made stale, regenerated"): `flank_12km` and `flank_far_mover` the same to 0.03 dB (12.36 -> 8.83 for the far mover) | D-232; `docs/tasks/DOPPLER.md` 9.1, 9.4; `docs/tasks/doppler_bank_eval.json`, `doppler_bank_threshold.json` |
| The bank's cost a ping, CPU of this machine, 1 thread | 22 to 51 times the chain a ping on the scenes (`flank_12km` 22 to 25, `flank_patrol` 29 to 32, `flank_far_mover` 44 to 51; `docs/tasks/DOPPLER.md` table 9.5 and `doppler_bank_eval.json`: D-232's "22 to 32" leaves out `flank_far_mover`), 2.3 to 2.9 times on the Flank trial pings. Regenerated on an L4 under D-251 (2026-11-27, `sonar-rar0`; DOPPLER.md "The outputs D-251 made stale, regenerated"): the JSON's `flank_12km` and `flank_far_mover` times are now the L4's (bank 5.0 and 5.8 times the chain; the CPU figures are table 9.5's only) | D-232; `docs/tasks/DOPPLER.md` 9.5 |
| A tone and the 6-10 kHz sweep in one ping, `flank_patrol_doppler`, small vehicle, tone with the bank over its background | **10.9 dB** (the tone alone, D-228: 39.8); sweep muted 33.9; sweep first 17.7 (the sweep's own margin 1.4); tone at 10.5 kHz, above the band, 37.7; a four-tone comb 3.9; under way 7.8. Noise-limited: `flank_far_mover_doppler` 47.9, `flank_12km_doppler` 33.2. The tone's margins scatter about ±3 dB (two background pings) | D-231; `docs/tasks/DOPPLER.md`, "D2 done" |
| A single tone's fade against the sweep, 20 Bellhop geometries | worst 11.0 dB under the sweep, spread 18.7 dB; a four-tone comb lifts the worst case 1.3 to 1.7 dB at a mean cost of 1.3 to 1.7 dB | D-231; `docs/tasks/DOPPLER.md`, "D2 done" |
| Pulse trains against references | a one-segment train is today's sampled sweep bit for bit; C++ against NumPy 6.0e-8 rms (worst sample 1.5e-7 of the peak); the train's envelope against its pieces 1.4e-12 on its grid; a target closing at 6 m/s: the echo is the train time-scaled to 5.7e-8 | D-231; `tests/python/test_pulse_train.py` |
| The 12 km trade study, shipped 3 x 32, margin at 12 km, bound A | **`xl_auv` (+5 dB) not met at any of 6 sites**: −4.6 dB (shelf) to −27.1 (sea state 5), −116.1 (summer mud); `ship` −6.1 (sea state 5), −96.1 (summer mud), met at the other four (+8.8 deep, +21.3 shelf, +10.2 slope, +29.8 winter sand); `large_submerged` −7.1, −4.7, then +8.4, +15.4, +10.5, +9.5. **The planner's figures, for an unresolved, non-moving target**: measured at the deep site (one of the four) the shipped baseline does not hold the resolved hull (D-260, "Measured by the deep-site package") | D-233; `docs/design/flank_trade_study.md` |
| Stacked rows against reverberation, shelf, bistatic generator, one site, 3 pings | today's chain gains 2.47 dB (2 rows) and 3.38 dB (3 rows); the planner assumes 0 | D-233; `docs/design/flank_trade_study.md` section 5 |
| The trade study against the chain (simulator and C++ chain) | `xl_auv` at 8 km within 0.7 dB; ship at 12 km 4.8 dB low | D-233; `docs/design/flank_trade_study.md` section 6 |

## Measured in D-235 to D-240 (the fourth 2026-11-26 batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records or the planner's model (CPU, host backend, Bellhop); none is
from real water and none from a GPU, except the suite and gallery jobs named.

| What | Result | Source |
| --- | --- | --- |
| The tone above the sweep's band in one ping (`flank_patrol_doppler_tone`) through the chain | **not measured**: simulating its 6 pings did not finish in 4 h 40 min on this CPU | D-237; `docs/tasks/DOPPLER.md` D3.1; `sonar-iu67` |
| The tone path's false detections on `flank_patrol`'s tone pings | **43 to 50 a ping** at the notch's edges on the first run; 1, 0, 0 with the leakage rule, which was designed on the same records (not an independent test); one (2983 m, 22.8°, +0.24 m/s, 18.4 dB) unexplained | D-237; `docs/tasks/DOPPLER.md` D3.1, D3.3 |
| The default chain on `flank_12km_doppler` (a train compressed whole) | ship on **0 of 6** pings; 6 of 6 with the tone path on (the sweep part of the replica alone); the tone gives the rate on 1 ping of 6 (-0.573 m/s, true -0.499). Regenerated on an L4 under D-251 (2026-11-27, `sonar-rar0`; DOPPLER.md "The outputs D-251 made stale, regenerated"): the same; its background on 4 pings (2 before): tone path off **4 false detections at the default budget** (1 in 2 before), on 0 | D-237; `docs/tasks/doppler_d3_eval.json` |
| `doppler.combine: cfar`, margin off -> cfar (D-232's max), 6 pings | wreck (still) 14.63 -> **14.15** (9.33), -0.48 dB against a +0.69 dB correction; `flank_12km` ship 9.11 -> 9.63 (5.57); `flank_far_mover` ship 12.35 -> 13.65 (8.84; regenerated on an L4 under D-251: 12.36 -> 13.63 (8.83), the rest the same); `flank_patrol` submarine 11.69 -> 13.20 (8.32); small vehicle on 3 of 6 pings (1 off or max) | D-237; `docs/tasks/DOPPLER.md` D3.2 |
| The CFAR combiner on noise, long-range array, 60 pings | 0.66 to 0.86 of the off count at 3, 1 and 0.3 false detections a ping; not measured at the default budget | D-237; `docs/tasks/DOPPLER.md` D3.2 |
| The tone path on alternating pings, `flank_patrol` (tone at 10.5 kHz, then the sweep) | small vehicle on 3 of 3 tone pings, range rate 1.972 to 1.992 m/s (true 2.00), tone margin 19.5 to 26.0 dB; submarine 2 of 3; the wreck in the notch, kept by the sweep pings | D-237; `docs/tasks/DOPPLER.md` D3.3 |
| FLK-3, `large_submerged` and `ship`, 3 x 32, margin at 12 km | free field +2.9 dB both (one row -1.1); `deep_no_bottom_return_sea_state_5` -7.1, -6.1; `summer_60m_mud_profile` -4.7, -96.1; met at the other four sites; status "partly met" (no computed number moved). The planner's, for a point target; since D-260 the cell also states the measured verdicts (the baseline fails at sea state 3 for the closing and oblique hulls and the ship) | D-238, D-260; `docs/DESIGN.md` |
| `reverberation_rows_gain` with the trade study's measured 3.38 dB (an input, not a default), `xl_auv`, 3 x 32 face, shelf | farthest range held (gaps allowed; called reach before sonar-9c0x) 2.56 -> 8.02 km, margin at 12 km -4.62 -> -3.92 dB; `incoherent` is 3.99 dB for 3 rows, 2.54 dB for 2; default bit-identical over 23 dumped outputs | D-236 |
| `roughness.max_pairs` | default 1 000 000; the most an existing test needs is 116 964; under the cap nothing moved (SHA-256, both engines) | D-236 |
| The GPU suite in shards | three L4 jobs done about 60 minutes after launch, against 85 minutes of tests alone unsharded; shards of 22, 28 and 36 minutes of tests by count, planned 28 each by weight (not yet run) | D-239 |
| The gallery's `buried_objects` on an L4 at the fourth batch's tree | cylinder over clutter 21.12 -> 20.32 dB (D-212's prediction); depths unchanged; the job's other scenes not committed (three differ by one detection a ping, `sonar-pli3`; closed by the whole gallery's regeneration of D-253, the differences superseded, not explained) | job 6b08c12b54072e8b71683be9; commit `8391941` |

## Measured in D-241 to D-245 (the fifth batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records; the device runs are NVIDIA L4 jobs through Hugging Face
(their JSON in the approved dataset, not committed), the CPU runs `docs/tasks/doppler_large_submerged_eval.json`.

| What | Result | Source |
| --- | --- | --- |
| The tone path on `flank_12km_large_submerged_tone` (tone at 6.5 kHz above the 4-6 kHz sweep, one ping), device run | **22 false detections on 4 target-free pings at the default budget, all the tone's, against 0 with the tone path off**; attributed by D-243 to the grating lobes of the 0.15 m pitch (0.65 wavelengths at 6.5 kHz) beyond ±32.4 degrees. **Corrected by D-246: mostly an artefact of the simulator** (the reverberation's Doppler at the train's 5.3 kHz centre, D-249), not a property of the tone path; with the simulator fixed (D-251) the count is 0 with the lobe notch and 17 without it, on 4 target-free pings (D-252; the section after next). On the CPU: 3 to 5 false tone detections on every tone ping, at \|bearing\| 31.95 to 40.0 degrees | D-243 (job 6b08f68754072e8b7168e9c6); `docs/tasks/DOPPLER.md` LS.1 item 0 |
| `flank_patrol_doppler_tone` through the chain, 6 pings | **tone path off: 0 of 6 pings for all three targets, 26 false detections on 4 target-free pings**; on: small vehicle 6 of 6 (rate 1.964 to 1.997 against 1.996 m/s), submarine 6 of 6 (rate on 2 pings: -0.568, -0.422 against -0.608), wreck 6 of 6 by the sweep; 1 false detection at the default budget, 16 at 3 a ping (12 the tone's; 12 allowed); engines within 0.05 m, 0.05 deg, 0.05 dB; simulated in 189 s (the CPU did not finish in 4 h 40 min) | D-241 (job 6b08c9d86c5d61fff187b793) |
| The first suite on the fifth batch | **4 failed**, 2996 passed: bit-identity comparisons between two programs on cuda, a kernel instantiated in two `.cu` files; after the fix 3002 passed, 117 skipped, 4 xfailed | D-242, D-245 |
| False detections at the default budget (1e-3 a ping) on noise, long-range array | bank off 39 in 40 000 pings (0.97 of the budget; 95 %: 0.69 to 1.33); `combine: cfar` 8 in 10 296 (0.78; 0.34 to 1.53); `combine: max` 0 in 16 557 (0; 0 to 0.22). The rows with the bank stopped at their one-hour limit | D-241 (job 6b08c9d854072e8b71685cd4) |
| The bank's cost a ping on the device | 3.4 to 6.0 times the chain (the table in "Performance"); 4 to 9 times less than the loop | D-242, D-245 |
| Large submerged at 12 km, the sweep alone (bank off), 6 pings, CPU | all three geometries 6 of 6: closing (-5.61 m/s) 7.98 dB, oblique (-0.50) 9.22 dB, crossing (-0.39) 11.41 dB; 2.5 to 5.9 dB under the planner's point target; `combine: cfar` +0.59 to +0.87 dB. Regenerated on an L4 under D-251 (2026-11-27, `sonar-rar0`; DOPPLER.md "The outputs D-251 made stale, regenerated"): 7.99 / 9.22 / 11.38 dB, cfar +0.61 to +0.87; on alternating pings the closing hull **no longer tracked at the last ping** (was `uncertain`) | D-243; `docs/tasks/doppler_large_submerged_eval.json` |
| The same, tone and sweep in one ping, device run | closing 6 of 6 (rate -5.536 to -5.598), oblique 6 of 6 (-0.454 to -0.551), crossing 6 of 6 by the sweep only; tone path off 6, 5 and 6 of 6 | D-243 (job 6b08f68754072e8b7168e9c6) |
| The eval tools' truth for a fast mover at 12 km | 45 m off after 8 s when taken at ping time; opt-in `--truth-at reflection`, `--gate-range-m` (defaults unchanged) | D-243 |
| The batched bank on the host against the loop | bit for bit (C++); defaults: 12 of 12 report hashes equal a build of `02bce49`; the Python engine with `batched: on` within the engines' tolerances only; on the device the tone's interpolated rate within 1e-5 m/s of the host's (seen 2.1e-8 m/s apart on 1 m/s) | D-242 |
| A 4 s pulse at the same level against 1 s | 6 dB only for an echo with no radial speed; the linear sweep's closed-form peak loss with the plain filter on a mover 8.8 / 14.8 dB at 2 / 8 m/s for 1 s, 14.8 / 20.9 dB for 4 s (from the transmit study, merged since: D-247 and the next section) | D-244 |

## Measured in D-246 to D-250 (the sixth batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records or the repository's own model (sites illustrative, target
strengths assumed); the device runs are NVIDIA L4 jobs through Hugging Face (their JSON in the approved dataset,
not committed); the CPU measurements are in `docs/tasks/hfm_doppler_eval.json`, `docs/design/flank_trade_study.json`
and `docs/tasks/VISUALIZATION.md`.

| What | Result | Source |
| --- | --- | --- |
| The simulator's boundary reverberation Doppler (found; **fixed by D-251**, next section) | one shift 2 (v.u) fc / c at the record's centre frequency where each frequency should shift by 2 (v.u) f / c: against the true shift 25 % off at 4 kHz and 17 % at 6 kHz for a 4-6 kHz band (D-250's correction of "about 20 to 25 %"); on the 4.0-6.6 kHz train the 6.5 kHz tone's still water at 0.815 of its physical ridge. The owner: "FIx it" | D-249, D-250; `docs/tasks/DOPPLER.md` GL.8 |
| The tone path on `flank_12km_large_submerged_tone`, 4 target-free pings, default budget, device | lobe notch off 22 (rates on the lobe ridge scaled by 0.815: mean -0.010 m/s, sd 0.061), on 25 (at the notch's edge): the simulator, not the chain; alternating pings (CW, simulated Doppler right) **0 false tone detections in 6 tone pings** with the notch on, where the CPU run without it had 3 to 5 a ping | D-246 (job 6b0911926c5d61fff1888f01) |
| Far-sidelobe false tone detections on a field of 2000 still scatterers (synthetic), lobe notch off -> on | 15 -> 0 in 6 pings at -35 dB a scatterer; 15 -> 2 at -30 dB; 11 -> 5 in 4 pings at -25 dB; no remedy (`sonar-wntj`) | D-246; `docs/tasks/DOPPLER.md` GL.1 item 2 |
| The lobe notch's cost under way, long-range array, 6.5 kHz, 1.5 m/s | a band 0.69 to 0.87 m/s wide about 2.3 m/s from each beam's own ridge on beams from 24 degrees: 7 to 16 % of headings at 2 m/s, 3 to 4 % at 8 m/s; nothing inside ±22 degrees | D-246; GL.3 |
| The default chain with the notch's code | byte for byte as before: 24 of 24 hashes against `d54deb9` | D-246; GL.5 |
| The hyperbolic sweep on `flank_12km_large_submerged`, C++ chain, 6 pings, plain filter (closing / oblique / crossing margin) | **small gain**: linear 1 s 7.98 / 9.22 / 11.41 dB; hyperbolic 1 s 8.83 / 8.79 / 11.63; linear 4 s same level 9.17 / 11.37 / 12.48; hyperbolic 4 s 10.40 / 11.20 / 13.35; linear 4 s `combine: cfar` 10.83 / 12.33 / 13.60. Four times the energy buys 1 to 2.4 dB (reverberation-limited). The noise-limited case not run (`sonar-rctz`) | D-247 (job 6b091ba66c5d61fff188a75c) |
| The shipped transmitter (1 s, 197 dB) at the deep site, both classes, 12 km, **the planner's model for an unresolved, non-moving target** | holds up to sea state 3 (+2.4 / +3.3 dB); at sea state 4 -4.0 / -1.9 dB with the bubble law, -0.2 / +1.4 dB without (`large_submerged` / `ship`). **Measured through the chain (D-260) it does not hold the resolved hull or the moving ship at sea state 3** ("Measured by the deep-site package") | D-247; `docs/design/flank_trade_study.md` section 0 |
| Least energy a ping holding both classes at the deep site, sea states 2 to 6, the planner's for a point target | with the bubble law 197, 197, 203, 206, 212 dB re 1 uPa^2 s at 1 m (measured for the resolved hull, D-260: about 200 dB at sea state 3 with no Doppler loss; at sea state 5 209 dB only as 4 s at 203 dB, 212 dB for every target); without it 200 at sea state 4 and 203 at 5; sea state 6 needs 8 s at 203 dB (no single source identified; 6 km blind range) | D-247; section 0 |
| The linear sweep's closed-form peak loss on a mover, plain filter | 8.8 / 14.8 dB at 2 / 8 m/s for 1 s; 17.8 / 23.9 dB for 8 s. Measured in free field (targets 20 dB over the class's low end): 6.5 to 12.3 dB at 1 s, 11.7 to 18.1 dB at 4 s | D-247; `docs/tasks/DOPPLER.md` HFM.2, HFM.4 |
| The hyperbolic sweep in free field at 12 km, both engines, still platform | holds its zero-speed margin within -0.8 to +0.8 dB at 2 to 8 m/s for 1 to 8 s; range bias 3 T m per m/s (4-6 kHz); 2.6 dB more energy at 4.25 than at 5.75 kHz; main lobe 2 % wider, first sidelobe -12.7 against -13.3 dB | D-247; HFM.2 to HFM.4 |
| The 3-D pages of the visualization | 96 pages (the tree before the two 12 km large-submerged scenes) loaded in headless Chromium with no error; embedded pages 0.74 to 0.89 MB, CDN pages 44 to 200 kB; `eigenray3d` rays 0 to 13.7 m from the target, travel time within 0.18 ms of the provider's delay | D-248; `docs/tasks/VISUALIZATION.md` 13.1 |
| The sound of the visualization | 90 of 96 scenarios with sound (48 as recorded, 42 heterodyned), checked by spectrum, envelope, peak time and level only: **nobody has listened**; the four `rail_*` scenes' heterodyned files silent; 72 single arrivals silent; records bit-identical with the per-item taps off and on (SHA-256, both engines) | D-248; VISUALIZATION.md 14.2, 14.3 |
| Full GPU suite, three shards, sixth batch's tree `67d962b` | **3321 passed, 121 skipped, 5 xfailed, none failed**; the fifth expected failure `test_hsb.py`'s frame-loss limit at 102.4 kHz (D-186); two of the new skips the browser checks | D-250 (jobs 6b0935f554072e8b71696d01, 6b0935f66c5d61fff188b937, 6b0935f754072e8b71696d05) |

## Measured in D-251 to D-254 (the seventh batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records; the device runs are NVIDIA L4 jobs through Hugging Face (their
JSON in the approved dataset, not committed); the CPU measurements are in `docs/PHYSICS_NOTES.md` 14.7 and
`docs/tasks/VISUALIZATION.md` section 15.

| What | Result | Source |
| --- | --- | --- |
| The regenerated gallery against the file before it (D-178's, with `buried_objects` of `8391941`) | **`fls_170k_traffic` one mover not on a moving object** (0 -> 1, `sonar-4pon`); **`flank_env_gravel_30m` confirmed tracks 3 -> 2**; `fls_120k_transit` detections a ping 6 to 9 -> 5 to 8; `fls_120k_cluttered_seabed` 65 -> 66 tracks; every named target tracked as before with the same class ("Gallery regenerated with the per-frequency reverberation Doppler"). **Explained since (D-259):** the false mover is a wake track, 5 of 8 full-size seeds under the default law and 3 of 8 under `doppler: centre` (not significant), not shown to be D-251's; the gravel track lost was on no object; `flank_patrol`'s difference is D-216's | D-251, D-253 (job 6b0947c46c5d61fff188c465), D-259 |
| Outputs made before D-251 with a moving platform and boundary reverberation | **regenerated** (2026-11-27): the stale parts of `docs/tasks/doppler_{baseline,bank_eval,d3_eval,large_submerged_eval}.json` and `docs/design/flank_12km.json` on an L4 (jobs 6b0a02356c5d61fff18a11a6, 6b0a02366c5d61fff18a11aa), `docs/handoff/examples/gallery_quick_fls_120k_transit.json` on this CPU (confirmed tracks 7 -> 10, all D-251's). Worse: the closing hull untracked at the last alternating ping; `flank_12km_doppler`'s default chain 4 false detections on 4 target-free pings. The rest within 0.2 dB (`sst_pursuit`'s bank 12.7 -> 12.5) | D-251; `sonar-rar0`; DOPPLER.md "The outputs D-251 made stale, regenerated" |
| The reverberation generator's time, host, one ping's items, per-frequency against centre | C++ 1.0 to 1.14 times (`fls_120k_transit` 1.92 -> 1.95 s, `flank_far_mover` 3.2 -> 3.6 s), NumPy 1.1 to 1.4 times (2.77 -> 3.10 s, 5.4 -> 7.5 s); inside whole scene runs on a shared machine 0.8 to 1.5 times, `sst_pursuit` 1.44 times; the device cost not measured | D-251; `docs/PHYSICS_NOTES.md` 14.7 |
| One lit sector at 22.5 degrees, 3 m/s, Hann tones at 4.5 and 6.5 kHz about 5.5 kHz | `centre` (before) 20.28 / 20.41 Hz; `per_frequency` (now) 16.63 / 24.01 Hz in NumPy, the C++ host and the batched form; closed form 16.63 / 24.02 Hz | D-251; `test_reverb_doppler.py` |
| The 6.5 kHz tone's ridge on the 4.0-6.6 kHz train, beamformed, over its physical place | 0.817 -> 1.007 (residual rms 0.10 and 0.12 Hz) | D-251; PHYSICS_NOTES 14.7 |
| The 21 shipped scenes with a moving platform and boundary reverberation, CPU, quick forms, centre -> per_frequency | whole-record level within 0.1 dB everywhere; the 12 km tone-and-sweep scene's compressed beam reverberation 1 to 7.8 dB lower 6 to 18 degrees off broadside; twelve long-range scenes and the flank scene within 0.31 dB a block, the same detections a ping, SNRs within 0.16 dB | D-251 |
| `doppler: centre`; still platforms or no boundary reverberation under the new default | bit for bit the earlier records (SHA-256, four scenes, both engines); bit-identical (eight scenes, both engines) | D-251 |
| The tone path on `flank_12km_large_submerged_tone`, 4 target-free pings, default budget, device, corrected simulator | tone path on: **0 false detections with the lobe notch (auto), 17 with it off, all on a lobe's ridge**; tone path off 1 (before D-251: 25 and 22). At 3 a ping: off 16; on with the notch 25 (3 the tone's, 22 the sweep path's). Target pings, detections matching no target: notch 7 (2 at the own notch's edge, 5 from the sweep path), no notch 45 (38 on a lobe's ridge). Not shown: more than 4 pings, the far-sidelobe case on a real scene | D-252 (job 6b0947c354072e8b71697a5a, tree `81364e0`) |
| `flank_patrol_doppler_tone` (still platform) | as D-241: 1 false detection in 4 pings at the default budget (at the own notch's edge); 16 at 3 a ping, 12 the tone's | D-252 |
| The chain view and its taps | report lines bit-identical to a build of `67d962b` with taps off and on (12 of 12 hashes); the engines' taps equal at 1e-5, the trackers' at 1e-8; cost within noise (`fls_120k_cluttered_seabed` 12.45 against 12.38 s a ping, `flank_patrol` 4.11 against 3.93 s); 15 chain views, `--chain-engine both` no difference; pages 0.78 to 1.23 MB embedded, 0.28 to 0.43 MB on the CDN; **an FLS's tracks 150 to 230 m behind the sonar with the chain's default `look: starboard`** (the viewer sets `look: port`) | D-253; `docs/tasks/VISUALIZATION.md` 15, 15.2 |
| Audio by record | time stretch for records under 0.5 s: a 0.27 ms rail record x1833 (0.50 s), a 3 ms FLS record at 3.75-6.25 MHz x391 (1.17 s); the four `rail_*` scenes 290 WAV files, none all zero (272 silent before); nobody has listened | D-253; VISUALIZATION.md 15.1 |
| Full GPU suite, three shards, seventh batch's tree `81364e0` | **3392 passed, 122 skipped, 4 xfailed, none failed**; the tracker-view branch alone 3357 passed | D-254 (jobs 6b0947c254072e8b71697a54, 6b0947c254072e8b71697a58, 6b0947c36c5d61fff188c461) |

## Measured in D-339 to D-344 (batch 6; a summary, worst first; added 2026-12-04, `sonar-l9cf`)

Sources: the decision entries D-339, D-342, D-343 and D-344 and the files they name
(`docs/tasks/AUDIT_MEASUREMENTS.md` for D-339; `tests/python/test_sparc_oracle.py` for D-343;
`tests/python/test_mills_cross.py`, job `6b12b2eedccc34da944d6822`, for D-344). Copied from those entries, not
recomputed here. All ours, simulated. D-338's numbers are in "HFM re-seed interval of the echo kernel" above.

**Worse, or not shown, first:**

| What | Measured | Source |
| --- | --- | --- |
| False alarms at the deep 12 km site, `cfar.noise_model: map` alone | baseline `flank_face_3x32` 7.3e-3 -> 3.2e-3 a ping (6000 pings, 95 % interval 1.9e-3 to 4.9e-3); sea-state-5 alternate 1.2e-2 -> 4.3e-3 (3000 pings) and 7.4e-3 -> 2.6e-3 (3500 pings, other seeds). No configuration is shown to hold 1e-3 at 95 % | D-339 |
| The same with `cfar.false_alarms_per_ping: 2.0e-4` | baseline 4 in 6000 (6.7e-4, interval 1.8e-4 to 1.7e-3); alternate 9 in 6500 (1.4e-3); with 1e-4 the alternate 4 in 3500 (1.1e-3) | D-339 |
| What `map` costs | the alternate's `oblique` target 30 -> 28 of 30 pings; margins -0.15 dB (-0.34 dB at a 1e-4 budget); thresholds: cell mean 4.94 -> about 5.3 to 5.4 dB, hull 6.88 -> 7.00 dB | D-339 |
| The cause found | a 2 m cell mean holds 4.56 looks a row on the beams' noise, not the replica's 5.54; white noise on the same pings drops the detector's own count 13 times; the hull scale's top-K model draws from 283 looks where its window has about 400 chances | D-339 |
| `refracted` tier against SPARC, two caustic passages | the 3-turn arrival 178.9 degrees from SPARC's (wrong sign), level +0.7 dB; strict expected failure | D-343 |
| `refracted` tier against SPARC, near-grazing group in a gradient duct | 15.9 dB too loud; no path flagged as a caustic; cause not traced; strict expected failure | D-343 |
| Image-source tier against SPARC | no head wave (SPARC: -40.7 dB re the direct arrival at 200 m); first bottom bounce phase off by up to -14 degrees near 17 degrees grazing, level within 0.43 dB; layered coefficient at one frequency correlates 0.83 to 0.88 over 60 ms | D-343 |
| Energy SPARC carries that the `refracted` tier has no path for | 17 to 34 % of the window in the duct, 37 to 53 % in the channel | D-343 |
| SPARC's reach | 12 km at 5 to 8 kHz: about 78 days coarse, about 3.4 years at the accuracy used | D-343 |
| Steered transmit line, plane against cone | for a 7.5 degree steer the tilted plane is off by 1.00 degree at 30 degrees azimuth, 2.18 at 45, 3.73 at 60 | D-344 |
| Narrow-mode elevation, close echoes | three echoes 0.2 m apart read 8.94 for a true 7.50 degrees with the default replica window, within 0.13 degrees with Hann; a target closing at 0.5 m/s reads +2.52 for +3.00 degrees (+2.97 with `cell`) | D-344 |
| Cross against line-array records on CUDA | relative rms 2.36e-8 (`fls_120k_transit`), 5.27e-7 (`harbour_fls_750k`), the size of two runs of one sonar | D-344 |
| Wind and wave feeds | never run against the live services (hosts not reachable here) | D-342 |

**Better:**

| What | Measured | Source |
| --- | --- | --- |
| SPARC agrees | free space: phase within 5.7 degrees at 150 m (0.73 at the halved step); Lloyd mirror image level +0.04 / +0.01 dB at 60 / 120 m; fluid waveguide against the image-source tier: window correlation 0.9970 / 0.9756 at 100 / 200 m; one caustic passage in the channel: phase -6.3 degrees, level -0.33 dB | D-343; `test_sparc_oracle.py` docstrings |
| Mills cross default beam | record templates and whole pings (up to 3 each) bit for bit the line-array sonar's on the host, both engines, every field but `metadata.array_id` (24 scenes) | D-344 |
| Narrow-mode elevation, one point at 50 m, no noise | within 0.007 degrees | D-344 |
| Through the thermocline with the traced launch angle | depth within 0.005, 0.19 and 0.52 m where range times sin(elevation) is off by 2.69, 8.18 and 57 m (three targets, one profile, no noise) | D-344 |
| Environment built in Python | resolves equal to the YAML path; the Wenz spectrum and Bellhop's default `.env` held bit for bit | D-342 |

## The own eigenray tracer against converged Bellhop: the parity gate (`sonar-1b94`; opt-in `propagation.paths: own`; 2026-12-05)

Ours, this machine's CPU, one core, the C++ engine (equal to NumPy, `test_own_rays.py`), `tools/own_rays_vs_bellhop.py`
on branch `auditfix-36-rayparity`; Bellhop is the CMake build's Fortran `bellhop.exe`, run as a program. Full table:
`docs/own_rays_vs_bellhop.json`; causes per scene: `docs/tasks/OWN_RAYS.md` section 4; physics: `docs/PHYSICS_NOTES.md`
Sec. 51. The gate: the one-way incoherent level at the target within 0.5 dB, the grid's node-by-node incoherent level
within 1.0 dB at the 90th percentile, and 95 % of arrival clusters (one bounce history within a tenth of a period,
summed coherently) within 1 dB, against CONVERGED Bellhop; where Bellhop is shown wrong, against the exact closed form
or the wave reference (PyRAM), as the verdict table says. No scenario's results moved: nothing ships with `paths: own`.

**Updated in D-355 (`sonar-1b94`, 2026-12-06; `docs/own_rays_vs_bellhop.json` regenerated):** **35 of 35 scenes now meet their parity gate (`0` outside):** 30 directly against converged Bellhop (`flank_env_summer_mud_60m` moved from fail to pass: target `+0.031 dB`, grid p90 `0.182 dB`, arrival clusters `96.55 %`, and `99.33 %` [`149/150`] against the exact closed form after `8x` critical-wedge + 10-level grazing refinement and asymmetric hat half-widths), 2 against the exact closed form (`flank_env_deep_silt_1000m` `98.5 %`, `flank_12km_ocean_front` `99.3 %`), and 3 against range-step-converged PyRAM (`dr <= 3.5 * dz / max_slope`, eliminating the `1.25 lambda` vertical stair-riser dissipation at `dr = 8 * lam = 2.37 m`: `fjord_static_trial_2row` `+0.29` to `+0.40 dB`, `flank_ridge_nx2d` `-0.19` to `+0.32 dB`, `flank_seamount_3d_opening_nx2d` `+0.06` to `+0.46 dB`). The 2026-12-05 D-350 baseline snapshot is preserved below for before -> after comparison:

**Worst first (D-350 baseline before D-355): 2 of 35 scenes were outside every gate; 29 met it against converged Bellhop, 2 against the exact closed
form (Bellhop wrong there), 2 against PyRAM over relief.**

- **`fjord_static_trial_2row`, outside (before D-355; meets converged PyRAM in D-355 at +0.29..+0.40 dB):** ours and Bellhop agree within 0.06 dB in the water column's energy in every
  500 m window, both 1.10 to 2.24 dB above PyRAM over slopes to 8.9 deg, where a one-way, stair-stepped PE is itself in
  doubt; no second wave reference was run. Against Bellhop its arrival clusters are 65.6 % (grid p90 1.16 dB; `69.2 %`, `0.99 dB` in D-355).
- **`flank_env_summer_mud_60m`, outside (before D-355; passes Bellhop and 99.33 % closed form in D-355):** against the exact closed form ours matches 81.3 % of the arrival clusters
  (89.3 % with 4 and 10 times the rays: it saturates), Bellhop 78.7 %; cause not found then (diagnosed in D-355 as critical-angle wedge undersampling plus an asymmetric test cluster sum).
- **Fixed in ours, before -> after** (against converged Bellhop unless named):
  - Image beams at the surface and the bed (a beam within its width of a boundary lent nothing across it):
    `flank_env_winter_sand_200m` target -0.74 -> -0.03 dB; `ssp_thermocline_static_trial_3row` clusters 90.8 -> at
    the gate; `flank_env_gravel_30m` many-bounce arrivals against the exact closed form, p90 1.66 -> 0.00 dB (clusters
    94.9 -> at the gate); summer mud against the closed form, level p90 2.53 -> 0.60 dB.
  - Hat beams in place of pair bracketing (the first parity step): `flank_12km` family -0.39 -> -0.04 dB,
    `flank_ridge_nx2d` -1.36 -> -0.61 dB.
  - The default construction's worst arrivals against the closed form (-11.7, -6.2 dB) are a bounce history's edge rays
    (a beam tapers to zero beyond the last traced ray; the closed form keeps full amplitude to the edge): counted and
    bounded in the test, not a fault in the arithmetic.
- **Bellhop wrong, by the exact closed form:** `flank_env_deep_silt_1000m` (Bellhop's delays up to 20 us off; its
  clusters 74.4 %, ours 98.5 %); the ocean front's local water (Bellhop at its shipped 201 beams 38.0 %, ours 98.9 %).
- **Over relief, by PyRAM:** ridge and seamount opening within 1.0 dB in every window (ours up to +0.62 and +1.00 dB,
  Bellhop +0.71 and +1.15 dB): the earlier "1.7 dB too loud" was three receiver depths' coherent lines, not the column.

**Owner list: shipped `n_beams` not converged (raising one moves a shipped result; none changed; full chain before -> after in `docs/tasks/BELLHOP_NBEAMS_STUDY.md` and `docs/benchmarks/bellhop_nbeams_before_after.json`):** `flank_12km_ocean_front`
(201 beams; 3.70 dB at the target), and the automatic count on `ssp_front_testauv_trial_1row` (1.68 dB),
`fjord_testauv_trial_1row` (0.85 then -0.31 dB: not converged at 5600 either; converges at 11200 in D-355), `ssp_thermocline_static_trial_3row` (0.60),
`flank_ridge_nx2d` (0.33), `flank_env_winter_sand_200m` (0.33), `fjord_static_trial_3row` (0.29), `fjord_static_trial_2row`,
`ssp_front_static_trial_2row`, `flank_env_summer_mud_60m` (0.1 to 0.2 dB at the target, the grid beyond the criterion).

**Time** (one source depth's grid, shipped beams): `flank_12km` Bellhop 8.8 s, own 1.4 s; `flank_12km_two_ships` 9.5 /
2.0 s; converged Bellhop on the ocean front (20100 beams, four sections) 52 s against own 3.0 s.

Verdict per scene (at D-350; in D-355 both `fjord_static_trial_2row` and `flank_env_summer_mud_60m` pass their gates above):

| Scene | Verdict |
| --- | --- |
| `fjord_static_trial_2row` | **outside at D-350; meets converged PyRAM in D-355 (+0.29 to +0.40 dB)**: ours and Bellhop within 0.06 dB of each other, both +1.10 to +2.24 dB above stair-stepped `dr = 8 * lam` PyRAM over slopes to 8.9 deg |
| `fjord_static_trial_3row` | gate against converged Bellhop |
| `fjord_testauv_trial_1row` | gate against converged Bellhop |
| `flank_canyon_nx2d` | gate against converged Bellhop |
| `flank_elastic_layered_bottom` | gate against converged Bellhop |
| `flank_level_nx2d` | gate against converged Bellhop |
| `flank_patrol` | gate against converged Bellhop |
| `flank_patrol_doppler` | gate against converged Bellhop |
| `flank_patrol_doppler_tone` | gate against converged Bellhop |
| `flank_patrol_doppler_underway` | gate against converged Bellhop |
| `flank_ridge_nx2d` | PyRAM, column energy in 500 m windows: ours +0.01 to +0.62 dB (-0.19 to +0.32 dB at converged `dr` in D-355), Bellhop +0.01 to +0.71 dB |
| `flank_seamount_3d_opening_nx2d` | PyRAM, column energy: ours +0.07 to +1.00 dB (+0.06 to +0.46 dB at converged `dr` in D-355), Bellhop +0.11 to +1.15 dB |
| `flank_target_10km` | gate against converged Bellhop |
| `flank_target_1km` | gate against converged Bellhop |
| `flank_target_5km` | gate against converged Bellhop |
| `flank_12km` | gate against converged Bellhop |
| `flank_12km_2row` | gate against converged Bellhop |
| `flank_12km_3row` | gate against converged Bellhop |
| `flank_12km_doppler` | gate against converged Bellhop |
| `flank_12km_large_submerged` | gate against converged Bellhop |
| `flank_12km_large_submerged_tone` | gate against converged Bellhop |
| `flank_12km_ocean_front` | exact closed form of its local water: ours 98.9 % of 561 (99.3 % in D-355; 6.86 us), Bellhop at 201 beams 38.0 % (19.88 us); against converged Bellhop (8040 beams) target +0.05 dB (-0.01 dB in D-355), grid p90 0.09 dB (0.04 dB in D-355) |
| `flank_12km_two_ships` | gate against converged Bellhop |
| `flank_env_deep_silt_1000m` | exact closed form: ours 98.5 % of 203 arrivals (worst delay 0.66 us), Bellhop 74.4 % (19.98 us) |
| `flank_env_gravel_30m` | gate against converged Bellhop |
| `flank_env_summer_mud_60m` | **outside at D-350; gate against converged Bellhop (+0.03 dB, p90 0.18 dB, 96.6 %) and 99.3 % exact closed form in D-355** |
| `flank_env_winter_sand_200m` | gate against converged Bellhop |
| `flank_far_mover` | gate against converged Bellhop |
| `flank_far_mover_doppler` | gate against converged Bellhop |
| `flank_trial_1000m` | gate against converged Bellhop |
| `flank_trial_100m` | gate against converged Bellhop |
| `flank_trial_2000m` | gate against converged Bellhop |
| `ssp_front_static_trial_2row` | gate against converged Bellhop |
| `ssp_front_testauv_trial_1row` | gate against converged Bellhop |
| `ssp_thermocline_static_trial_3row` | gate against converged Bellhop |

Against converged Bellhop, every scene (D-350 baseline table; see `docs/own_rays_vs_bellhop.json` for D-355's regenerated rows):

| Scene | Bellhop beams: shipped (converged?) / reference | Bellhop target level shipped -> reference (dB) | Own minus converged Bellhop: target (dB), grid p90 (dB), arrival clusters within 1 dB | Gate | Bellhop / own (s, shipped beams) |
| --- | --- | --- | --- | --- | --- |
| `fjord_static_trial_2row` | 2660 (no) / 26600 | -58.29 -> -58.34 | +0.08, 1.16, 65.6 % | **fail** | 1.1 / 0.4 |
| `flank_ridge_nx2d` | 10841 (no) / 108410 | -60.47 -> -60.25 | -0.61, 0.92, 76.3 % | **fail** | 3.1 / 0.7 |
| `flank_seamount_3d_opening_nx2d` | 12441 (yes) / 124410 | -56.43 -> -56.43 | -0.01, 0.66, 87.5 % | **fail** | 2.7 / 0.9 |
| `flank_12km_ocean_front` | 201 (no) / 20100 | -74.84 -> -71.14 | +0.05, 0.09, 73.9 % | **fail** | 3.0 / 3.3 |
| `flank_env_deep_silt_1000m` | 11201 (yes) / 112010 | -72.62 -> -72.62 | -0.01, 0.05, 75.1 % | **fail** | 2.1 / 1.4 |
| `flank_env_winter_sand_200m` | 9201 (no) / 92010 | -64.19 -> -63.86 | -0.03, 0.02, 99.7 % | pass | 2.9 / 1.3 |
| `flank_env_summer_mud_60m` | 5201 (no) / 52010 | -88.97 -> -88.88 | +0.04, 0.54, 87.1 % | **fail** | 0.9 / 0.3 |
| `fjord_testauv_trial_1row` | 560 (no) / 5600 | -50.63 -> -50.09 | +0.21, 0.35, 95.5 % | pass | 0.4 / 0.1 |
| `ssp_thermocline_static_trial_3row` | 2660 (no) / 26600 | -58.72 -> -58.08 | +0.02, 0.15, 96.0 % | pass | 0.8 / 0.2 |
| `flank_env_gravel_30m` | 4399 (yes) / 43990 | -53.51 -> -53.51 | -0.00, 0.01, 100.0 % | pass | 3.2 / 0.5 |
| `flank_trial_2000m` | 12655 (yes) / 126550 | -52.92 -> -52.91 | -0.01, 0.01, 100.0 % | pass | 3.2 / 0.5 |
| `flank_trial_1000m` | 7155 (yes) / 71550 | -48.52 -> -48.52 | -0.01, 0.01, 100.0 % | pass | 1.3 / 0.2 |
| `flank_12km_two_ships` | 14001 (yes) / 140010 | -67.23 -> -67.23 | -0.01, 0.01, 100.0 % | pass | 9.3 / 2.2 |
| `flank_12km` | 13201 (yes) / 132010 | -67.23 -> -67.23 | -0.01, 0.01, 100.0 % | pass | 9.1 / 2.5 |
| `flank_12km_2row` | 13201 (yes) / 132010 | -67.23 -> -67.23 | -0.01, 0.01, 100.0 % | pass | 8.5 / 1.6 |
| `flank_12km_3row` | 13201 (yes) / 132010 | -67.23 -> -67.23 | -0.01, 0.01, 100.0 % | pass | 8.6 / 2.3 |
| `flank_12km_doppler` | 13201 (yes) / 132010 | -67.23 -> -67.23 | -0.01, 0.01, 100.0 % | pass | 8.6 / 1.7 |
| `ssp_front_testauv_trial_1row` | 586 (no) / 5860 | -46.50 -> -44.82 | -0.07, 0.15, 99.2 % | pass | 0.2 / 0.1 |
| `ssp_front_static_trial_2row` | 2660 (no) / 26600 | -59.16 -> -59.05 | -0.03, 0.19, 98.8 % | pass | 0.8 / 0.2 |
| `flank_elastic_layered_bottom` | 2640 (yes) / 26400 | -48.52 -> -48.52 | -0.00, 0.01, 100.0 % | pass | 1.5 / 0.6 |
| `flank_12km_large_submerged` | 13201 (yes) / 132010 | -67.32 -> -67.32 | -0.01, 0.01, 100.0 % | pass | 8.4 / 2.1 |
| `flank_12km_large_submerged_tone` | 13993 (yes) / 139930 | -67.32 -> -67.32 | -0.01, 0.01, 100.0 % | pass | 8.6 / 2.0 |
| `flank_target_10km` | 16801 (yes) / 168010 | -66.06 -> -66.06 | -0.00, 0.01, 100.0 % | pass | 7.6 / 2.4 |
| `flank_target_1km` | 2401 (yes) / 24010 | -52.09 -> -52.09 | -0.00, 0.01, 100.0 % | pass | 0.4 / 0.2 |
| `flank_patrol` | 7201 (yes) / 72010 | -58.26 -> -58.25 | -0.01, 0.01, 100.0 % | pass | 2.2 / 0.9 |
| `flank_patrol_doppler` | 7201 (yes) / 72010 | -58.26 -> -58.25 | -0.01, 0.01, 100.0 % | pass | 2.2 / 0.8 |
| `flank_patrol_doppler_underway` | 7201 (yes) / 72010 | -58.26 -> -58.25 | -0.01, 0.01, 100.0 % | pass | 2.3 / 0.9 |
| `flank_patrol_doppler_tone` | 7471 (yes) / 74710 | -58.26 -> -58.26 | -0.00, 0.01, 100.0 % | pass | 2.4 / 0.9 |
| `flank_target_5km` | 8801 (yes) / 88010 | -61.50 -> -61.51 | +0.01, 0.01, 100.0 % | pass | 2.6 / 0.9 |
| `flank_far_mover` | 11521 (yes) / 115210 | -62.94 -> -62.94 | +0.00, 0.01, 100.0 % | pass | 4.2 / 1.1 |
| `flank_far_mover_doppler` | 11521 (yes) / 115210 | -62.94 -> -62.94 | +0.00, 0.01, 100.0 % | pass | 4.1 / 1.3 |
| `flank_trial_100m` | 2205 (yes) / 22050 | -35.69 -> -35.68 | -0.01, 0.01, 100.0 % | pass | 0.3 / 0.1 |
| `flank_level_nx2d` | 10841 (yes) / 108410 | -61.51 -> -61.51 | -0.00, 0.01, 100.0 % | pass | 2.8 / 0.9 |
| `fjord_static_trial_3row` | 300 (no) / 3000 | -40.03 -> -39.75 | +0.00, 0.07, 99.2 % | pass | 0.2 / 0.1 |
| `flank_canyon_nx2d` | 10841 (yes) / 108410 | -63.94 -> -63.93 | -0.01, 0.04, 100.0 % | pass | 2.9 / 1.6 |

## Measured in D-354 to D-359 (batch 8 GPU evidence, 35/35 own-tracer parity, performance & Metal fixes, opt-in FLK-3 false-alarm & surface remedies, and GPU/Metal `imaging_profile`; worst first; added 2026-12-06)

Sources: `docs/tasks/BATCH8_EVIDENCE_SD4E.md` & `docs/benchmarks/equivalence_kvjc.json` (`D-354`), `docs/own_rays_vs_bellhop.json`, `docs/tasks/BELLHOP_NBEAMS_STUDY.md` & `docs/benchmarks/bellhop_nbeams_before_after.json` (`D-355`), `docs/METAL.md` (`D-356`), `docs/tasks/FALSE_ALARM_5SCV.md` & `docs/tasks/falsealarm_5scv/*.json` (`D-357`), `docs/tasks/SURFACE_TAIL_LMXZ.md` & `docs/tasks/surface_tail_lmxz.json` (`D-358`), and `docs/tasks/LIVE_IMAGING_PROFILE_GPU.md` & `docs/benchmarks/live_imaging_profile_gpu.json` (`D-359`). All ours, simulated or computed on NVIDIA L4 (`l4x1`) and A10G (`a10g-large`), with `0` shipped-default result drift unless opted in.

| What | Measured (worst / cost first, then before -> after) | Source |
| --- | --- | --- |
| **D-354 (`sonar-sd4e`): CUDA gallery under D-349..D-352, D-351 record-level before -> after, 33 CUDA scene pages & 132/132 Mills cross** | **worse under D-351 default rough surface (4 `image_source` FLS scenes):** `fls_330k_transit` `mover_inbound` centroid `0.85 -> 1.88 m`, speed `3.21 -> 2.41 m/s`, detections `[11..13] -> [17..35]`; `fls_170k_traffic` `boat_closing` centroid `5.85 -> 6.80 m`, `boat_crossing` `static -> mover`, tracks `8 -> 12`; `fls_120k_transit` `mover_closing` `0.45 -> 0.56 m`, tracks `7 -> 15`; `fls_120k_cluttered` tracks `9 -> 13` (`test_documented_full_size_classes` passes unchanged). **D-349 long-range shifts:** `flank_12km` tracks `11 -> 12`, `flank_env_gravel_30m` `8.42 -> 9.02 m`, `flank_env_winter_sand_200m` `3.64 -> 2.75 m`. **All 10 D-352 re-framed scenes:** `0` scalar diffs `> 1e-4` (`sas_auv_survey` `0.00e+00`, worst `harbour_fls_750k` `2.99e-07` dB). **Speed & Mills cross:** L4 gallery **`714.4 -> 520.2 s` (`-27.2 %`)**; `test_mills_cross.py` (`GPUSONAR_MILLS_ALL=1`) **`132 passed, 0 skipped, 0 failed`** (`4064.9 s`) | `docs/figures/gallery.json` (`l4x1` job `6b14a7dfdccc34da9455c85b`), `docs/benchmarks/equivalence_kvjc.json` (`l4x1` job `6b14a8265f905d98005d7bf6`), Mills job `6b14a7e05f905d98005d7aec` |
| **D-355 (`sonar-1b94`, `sonar-k1gh`): own 2-D tracer `35/35` parity, `Nx2D` 3-D bathymetry slicing & 10-scene Bellhop `n_beams` study** | **worse / cost:** adaptive grazing + critical-wedge refinement adds ~`15 %` rays on steep-bottom scenes (`flank_env_summer_mud_60m` `0.3 -> 0.4 s`, still faster than `0.9 s` Bellhop); raising Bellhop `n_beams` on `flank_12km_ocean_front` `201 -> 8040` raises runtime `8.1 -> 45.7 s` (`paths: own`: `28.7 s`). **Parity (`35/35` gates met, `0` outside):** `flank_env_summer_mud_60m` passes converged Bellhop directly (`+0.031 dB` target, `0.182 dB` grid p90, `96.55 %` clusters) and `99.33 %` (`149/150`) of exact closed-form clusters; `fjord_static_trial_2row` matches range-step-converged PyRAM (`dr <= 3.5 * dz / max_slope`) within **`+0.29..+0.40 dB`** across all 500 m windows (ridge `-0.19..+0.32 dB`, seamount `+0.06..+0.46 dB`). **Bellhop `n_beams` study:** `flank_12km_ocean_front` at `201` beams loses `3.61 dB` one-way and misses its 2nd ship (`1 -> 2` confirmed tracks at `8040` beams or `paths: own`); `fjord_testauv_trial_1row` converges at `11200` beams | `docs/own_rays_vs_bellhop.json`, `docs/tasks/BELLHOP_NBEAMS_STUDY.md`, `docs/benchmarks/bellhop_nbeams_before_after.json` (`l4x1` jobs `6b14b93edccc34da94562589`, `6b14c7e75f905d98005e1e53`) |
| **D-356 (`sonar-95wk`, `sonar-99lx`, `sonar-8t4c`): cgroup CPU quota, fused SBL DOA, `0 ULP` AVX2 4-ch synthesis & Metal shader fixes** | **cost:** none on outputs (`0 ULP` host synthesis parity verified by SHA-256; Metal runtime still awaits native macOS hardware). **Before -> after:** `a10g-large` (128 host threads, 12-vCPU cgroup quota) SBL DOA gate **`4900 -> 10 ms` (`490x`)**, `test_doa.py` **`631.1 -> 9.5 s` (`66x`)**, passive DOA/elevation tests **`29–173x` faster**; on `l4x1` `flank_static_trial_2row` in `test_elevation.py` **`1081 -> 413 s` (`2.6x`)** and `test_decimate.py` **`2175 -> 823 s` (`2.6x`, saving ~`40 min` across shards)**; 4 Metal MSL address-space and `408`-byte `constant`-offset defects fixed (`test_metal.cpp`) | `libs/core/include/sonar/core/parallel.hpp`, `libs/live/src/doa.cpp`, `libs/sim/src/synth.cpp`, `docs/METAL.md` (`l4x1` job `6b14ca55dccc34da945681bd`, `a10g-large` job `6b14ca545f905d98005e2f6c`) |
| **D-357 (`sonar-5scv`): opt-in `cfar.{cell,hull}_false_alarms_per_ping` 10 000-ping `FLK-3` calibration** | **cost when opted in (`cal_s350e7`: `3.5e-5, 5.0e-6, 2.0e-6`):** `-0.106 dB` planning margin vs `D-349` (`-0.391 dB` vs pre-`D-349`), less than half scalar `5.0e-5`'s `-0.225 dB` penalty (`1` additional trade-study cell flips on top of `D-349`). **Proof over 10 000 target-free pings per build:** **`cal_s350e7` proves `FLK-3 <= 1.0e-3` at one-sided 95 % on BOTH builds**: `flank_face_3x32` SS3 **`4 / 10 000`** (`4.0e-4`, one-sided 95 % bound **`9.15e-4 <= 1.0e-3`**), `flank_face_3x32_ss5` SS5 **`3 / 10 000`** (`3.0e-4`, bound **`7.75e-4 <= 1.0e-3`**), `0 / 5` failed 12 km seeds (`29/30` SS5 `closing`). Margin-recovery option `cal_s150e6` (`1.5e-4, 5.0e-6, 1.0e-6`) gains **`+0.138 dB` over `D-349`** (recovering `5/10` `D-349` trade-study cells), proves SS5 (`3 / 10 000`), and gives `6 / 10 000` on SS3 (bound `1.18e-3`) | `docs/tasks/FALSE_ALARM_5SCV.md`, `docs/tasks/falsealarm_5scv/*.json` (`l4x1` jobs `6b14b63cdccc34da94561b50`, `6b14b6675f905d98005dcd51`, `6b14b668dccc34da94561be3`, `6b14b669dccc34da94561be9`, `6b14b66a5f905d98005dcd5f`, `6b14b66b5f905d98005dcd66`) |
| **D-358 (`sonar-lmxz`): opt-in rough-surface tail suppression, `dahl` coherence & Smallest-Of CFAR** | **trade-offs when opted in:** `cfar.tail_span_m: 60.0` (`tail_decay_db: 6.0`) suppresses secondary contacts up to `60 m` behind a loud highlight; `cfar.background: smallest_of` costs `+0.175 dB` cell threshold on white Gaussian noise at `N_ref = 64`; `time_spread.coherence_length: dahl` widens angular spread vs `monostatic_half` while keeping energy exact. **Measured remedies:** `tail_span_m: 60.0` (or `time_spread.max_spacing: 4.0e-3`) reduces 6 km & 12 km deep `image_source` target detections **`2 -> 1`**; `coherence_length: dahl` restores `fls_330k_transit` inbound boat **`2.41 -> 2.99 m/s`** (`<= 0.35 m/s` of `3.0 m/s`) and `fls_170k_traffic` closing boat **`3/3` seeds `mover`, `0` false movers**; `smallest_of` restores `flank_face_2row_shallow` ping 4 **`0 -> 1` detection at `44.38 dB` (`4/4` pings)** | `docs/tasks/SURFACE_TAIL_LMXZ.md`, `docs/tasks/surface_tail_lmxz.json`, `docs/PHYSICS_NOTES.md` Sec. 52 (`l4x1` jobs `6b14ae0d5f905d98005dae62`, `6b14ed175f905d98005ed27f`) |
| **D-359 (`sonar-cqy6`): resident CUDA, `cuda_graph` & Metal Unified Memory fast path for `LiveChain` `imaging_profile`** | **physical boundary (unchanged):** 12 km downward-refracting `temperate_climatology.yaml` has no boundary-free ray past `8.85 km` (one-way shadow is masked `0` beyond `8.85 km`, so `imaging_profile` stays off on 12 km face files). **L4 CUDA steady-state `ms/ping` (`0 ULP` C++ map parity vs D-353, Python vs C++ `< 1e-6`):** `flank_12km_deep` (`4.04M` px, 3 rows) C++ **`241.23 -> 80.99 ms` (`2.98x`**, extra overhead over `off` cut **`13.4x` from `+173.15` to `+12.91 ms`**), Python **`640.05 -> 139.77 ms` (`4.58x`**; **`7.64x`** on `12.14M` px); `fls_120k_live_thermocline` (`1.60M` px) C++ **`77.83 -> 20.78 ms` (`3.75x`)**, Python **`118.21 -> 55.28 ms` (`2.14x`)**; Ping-1 `ProfileTable` build `5.0x` faster (`parallel_for_host`, bit-identical); `cell_block_summary` fallback `294.6 -> 1.45 ms` (`203.6x`) | `docs/tasks/LIVE_IMAGING_PROFILE_GPU.md`, `docs/benchmarks/live_imaging_profile_gpu.json` (`l4x1` job `6b151928dccc34da9457d237`) |

## Measured in D-349 (the long-range default `cfar.noise_model: map` at 2e-4 a ping; worst first; added 2026-12-05, `sonar-942c`)

Sources: `docs/tasks/falsealarm_d349/` (the four parts, the two pools, the jobs; written by
`tools/detector_search_factor.py --at-default --scene` and `--pool`), `docs/tasks/AUDIT_MEASUREMENTS.md` ("The proof of
D-349"), and the regenerated planning files named below. All ours, simulated or computed; the illustrative deep site at
12 km and assumed target strengths.

| What | Measured | Source |
| --- | --- | --- |
| **FLK-3's 1e-3 a ping, the 10 000-ping proof** | **not shown**: `flank_face_3x32` at sea state 3, 9 in 10 000 target-free pings (9.0e-4; 95 % 4.1e-4 to 1.7e-3; one-sided bound 1.6e-3); `flank_face_3x32_ss5` at sea state 5, 6 in 10 000 (6.0e-4; 2.2e-4 to 1.3e-3; bound 1.2e-3). FLK-3 stays partly met | `pooled_base.json`, `pooled_alt.json`; jobs `6b13748bdccc34da9450791d`, `6b13748bdccc34da9450791f`, `6b13748c5f905d9800585936`, `6b13748cdccc34da94507927` (l4x1, tree `2150208`) |
| The detector's own budget, 2e-4 a ping | the measured rate is 3 to 4.5 times it; both pooled 95 % intervals lie wholly above it: the budget is a setting, not the rate achieved | the same |
| One part alone | `alt_a` 1 in 5000 has its bound (9.5e-4) under 1e-3, `alt_b` 5 in 5000 does not; the pool is the proof | `alt_a.json`, `alt_b.json` |
| The detector before D-349 on the same pings | 82 and 71 in 10 000 (8.2e-3, 7.1e-3): about 9 and 12 times as many | the pools' `variants.before` |
| Planning threshold, design point (`buildspec.detection`) | +0.28 to +0.31 dB on every long-range build: one row 15.8 -> 16.1 dB, three rows 11.8 -> 12.1 dB for P_d 0.5 | `docs/handoff/hardware_builds.json` |
| Free-field margin at 12 km, ship (+25 dB) | 1 / 2 / 3 rows +1.8 / +4.4 / +5.8 -> +1.5 / +4.1 / +5.5 dB; P_d one row 0.93 -> 0.89; reach -150 to -190 m (ship), -80 to -115 m (small) | the same |
| Depth planner (`flank_depth_planner.json`, 39 plans, Bellhop) | recommended margins median -0.29 dB; eight `xl_auv` plans chosen by reach move their own depth (worst: `flank_face_1x32` winter site 85 -> 21 m, margin at 12 km -12.7 -> -19.5 dB at an unchanged reach of 2.53 km); five reaches shorter, by up to 727 m (`flank_face_2x32` `xl_auv`, `ladder_1` 7.61 -> 6.89 km); the shelf `xl_auv` worked example: 5 m loses its lone 3.98 km lobe (+0.25 -> -0.06 dB), 53 m leaves the 1.80 km tie, the plan stays 33 m | `docs/design/flank_depth_planner.json`; `docs/handoff/EXAMPLES.md` section 13 |
| 3 x 40 study, per-site 12 km margins | every one -0.27 to -0.31 dB, none changes sign | `docs/tasks/face3x40_study.json` |
| Trade study, run again whole (`GPUSONAR_JOB=tradestudy`, cpu-xl job `6b13f315dccc34da94529b28`, tree `e1a452f`) | **six cells turn from held to not held**: `--transmit` `ship` at the deep site, sea state 5, 1 s at 200 dB (+0.14 -> -0.14 dB) and 2 s at 197 dB (+0.16 -> -0.12 dB); the grid's `xl_auv` over the shelf `2x96|1k|1s|197dB` bound B (+0.17 -> -0.11), `3x96|1k|1s|197dB` bound A (+0.21 -> -0.08), `3x96|2k|1s|197dB` B (+0.23 -> -0.04), `3x96|2k|2s|194dB` B (+0.25 -> -0.02); in the sensitivity four `xl_auv` cells at sea state 1 (winter sand `3x64` A, `1x64` noise only; slope `2x64` A and B). The smallest geometry that holds grows in 12 answers; with the sweep bank no geometry that fits the face holds `xl_auv` over the shelf (`3x32|2k|1s|200dB` before), and `3x96` bound B now holds it at no site. Every margin -0.26 to -0.32 dB (grid, 3402 cells, median -0.28; transmit, 416 cells, median -0.28); least energy a sea state unchanged (197 to 212 dB); crosscheck measured minus predicted -1.25 -> -1.27 dB (ship, 12 km), +6.18 -> +6.16 dB (`xl_auv`) | `docs/design/flank_trade_study.{json,md}` |
| Trade study, rows block | the measurement unchanged (row powers and correlations within 0.0003 dB); the detector's rows gain 3.99 -> 4.02 dB (three rows), 2.54 -> 2.56 dB (two); the shelf plans with the measured gain -0.30 to -0.31 dB; the 3 x 32 `xl_auv` with the measured gain no longer holds its 5.68 km lobe (farthest range held 5.68 -> 2.56 km at 33 m) | the same, `rows_measurement` |
| `flank_12km.json`, the deployment files' chain on simulated 12 km pings (L4 job `6b13f316dccc34da94529b2d`, tree `e1a452f`; the file before was D-273's, so this mixes every change since) | **worse**: in the gravel water detections off the ship 4 / 25 / 69 -> 0 / 45 / 120 in 6 pings (one / two / three rows), `uncertain` tracks 1 / 3 / 10 -> 0 / 10 / 20, three rows also a second mover track and three later-arrival tracks; better: winter sand 15 / 21 / 28 -> 0 / 0 / 15, Bellhop sand 5 / 6 / 6 -> 1 / 3 / 5. The ship detected where it was (6 of 6 in four waters, 0 of 6 in deep silt and summer mud), tracked from ping 3; median SNR +0.7 to +6.3 dB but winter sand two and three rows -0.8, -1.0 dB. Class cases: detections, tracks and classes unchanged, median SNR -0.9 to +5.2 dB. Three rows' depth readings in the class cases moved away from the truth (still within two of their wide sigmas): the ship at 12 km 238 ± 2514 -> 710 ± 2175 m (true 4 m), the submerged mover at 12 km 227 ± 2514 -> 784 ± 3438 m and at 6 km 53 ± 633 -> 326 ± 1790 m (true 150 m), the cylinder 38 ± 632 -> 288 ± 872 m; two rows' unchanged (`docs/DESIGN.md`, the class table). | `docs/design/flank_12km.json`; `docs/handoff/OUTPUTS.md` section 2.1 |

## Measured in D-298 to D-313 (Waves 1 to 5; a summary, worst first; added 2026-12-03)

Sources: the four committed JSONs `docs/calibration/open_*.json` (D-313, read for every D-313 number below) and,
for D-298 to D-312, the decision entries only: those packages committed no measurement JSON, so their numbers
come from `docs/DECISIONS.md` and the test files it names and were not recomputed here. **No full GPU suite with
nothing failed has run on any tree after D-297** (`STATUS.md`, "Full GPU suite history").

**Worse, or not shown, first:**

| What | Number | Source |
| --- | --- | --- |
| SWellEx-96 noise spectrum against the calibrated 32-channel simulation (D-313) | level at 1 kHz within 1.02 dB of the 27-channel north HLA (69.88 against 70.90 dB) but the **slopes differ by 13.2 dB a decade** (-6.28 against -19.52 dB/decade); against the real 32-channel slice the level differs by **9.65 dB** (69.88 against 79.53 dB, slope -11.67) | `docs/calibration/open_array_32plus_swellex96.json` (`arrays.*`, `gpusonar_32ch_calibrated_sim`) |
| SWellEx-96 bearings against GPS (D-313) | 27-channel north HLA MVDR +174.0° against GPS +178.88° (4.9° off); 55-channel combined -179.0° against -173.6° (5.4° off); south HLA (427 m from the ship): plane-wave MVDR -27.0°, -137.0° with 500 m focusing, where the JSON's GPS bearing from that array is -93.47° (the JSON does not state whether the array and GPS bearings share a frame; the decision reads the focused value as the vessel's) | the same JSON (`gps_sproul`, `arrays.*`) |
| ARIS 3 MHz mesh simulation against the real tank (D-313) | calibrated highlight-to-shadow 27.79 dB (15.88 uncalibrated) against **36.58 dB real** (water tank) and 37.01 dB (turntable): 8.8 dB short | `docs/calibration/open_fls_multifreq_oculus_aris.json` (`aris_3mhz_calibration`) |
| Oculus 1.2 MHz range profile after calibration (D-313) | 5.31 dB RMS (7.48 uncalibrated); the other three bands 1.43 to 2.89 dB | the same JSON (`oculus_band_summary`) |
| Active flank beam-space calibration (D-313) | simulated data only (`flank_32`): fitted bottom offset 3.837 against 4.0 dB injected, noise 58.99 against 61.0 dB, beam-space RMS residual 2.93 dB; no public active flank-array record exists | `open_array_32plus_swellex96.json` (`active_32ch_flank_beamspace_check`) |
| Wave 5 code (D-313) | no full suite; its own test files (`test_open_*_cal.py`) only | `git log 1a83dae..f3fa3bd` |
| Nix packaging (D-307) | no `nix build` has run; nothing measured | D-307 |
| Open-data catalogue (D-311), primer diagrams (D-298, D-309) | no measurement: catalogue and figures; the figure annotations are worked examples, not results | D-298, D-309, D-311 |

**Measured (D-313, public open data sets; derived numbers only, no raw data committed):**

| Data set | Before -> after calibration (range-profile RMS unless stated) | Source |
| --- | --- | --- |
| Simrad EK80 calibration sphere, 3 sectors | 23.82 -> 5.89 dB; `ek80_polarfront` 8.26 -> 4.17 dB | `open_4hydrophone_watermark_uacr.json` (`part1_ek80_monostatic_split_beam`) |
| Watermark BCH1, 4 channels | 6.59 -> 2.53 dB | the same (`part2_active_hydrophone_soundings`) |
| Watermark KAU1, 4 / 16 channels | 4.43 -> 3.13 dB / 3.25 -> 1.91 dB | the same |
| UACR SPACE'08, 4 channels | 3.90 -> 1.91 dB | the same |
| UACR passive noise, 4 channels | RMS residual 0.28 dB (`blue_noise`), 1.21 dB (`purple_noise_1`) | the same (`part3_passive_ocean_noise_4ch`) |
| Oculus 750 kHz / 1.2 / 2.1 / 3.0 MHz | 8.05 -> 2.89 / 7.48 -> 5.31 / 5.62 -> 1.43 / 7.79 -> 2.87 dB | `open_fls_multifreq_oculus_aris.json` |
| FKt231024 InSAS 3 cm against `sas_minsas120` over the 25 cm DEM | amplitude KS distance 0.310 -> 0.138 (flat sediment); shadow dB KS 0.028 (calibrated shadow sim, -19.49 dB against -23.54 dB real ridge shadow) | `open_sas_insas_picmus.json` (`part1_fkt231024_insas`) |
| PICMUS experimental, 128 channels | cyst CNR 6.85 dB; speckle SI 1.149; wire -6 dB FWHM 0.570 x 0.516 mm | the same (`part2_picmus_experimental`) |

**Measured on simulated or synthetic cases (D-299 to D-312; numbers as the decisions state them, not recomputed):**

| Decision | Number | Test named by the decision |
| --- | --- | --- |
| D-299 | TEOS-10 75-term sound speed within 6.8e-13 m/s of the IOC check value 1538.948272191274 m/s | `test_environment_feeds.py` |
| D-300 | `layered_reflection` against `bounce.exe` 2.1e-6 max abs(R) over 1 to 89°; elastic energy balance < 1e-13; 1/B gated TL against `scooter.exe` 0.008 dB, PyRAM 0.010 dB | `test_layered_and_elastic_bottom.py`, `test_wave_oracles.py` |
| D-301 | plate TS within 0.02 dB of closed form; `MeshBVH` 0 of 1000 ray mismatches; dihedral/trihedral SBR > +18 dB over PO; 1 % RC mismatch < 0.15 dB loss, < 0.25° phase | `test_mesh_kirchhoff_sbr.py`, `test_receiver_analog_filter.py` |
| D-302 | DLPack: 0 byte copies; CUDA Graph replay < 1e-6 relative | `test_dlpack.cpp`, `test_dlpack_and_graph.py` |
| D-303 | `sas_uhf_mesh_shipwreck` 14.8 M pixels backprojected in 3.91 s (A10G, job `6b10aaf52568543f63de1ad7`); peaks +83.7 / +100.9 dB | figures `docs/figures/mesh_showcase/*.png` (no JSON) |
| D-304 | `fls_330k_3d`: VFOV 6.3° (16 rows) to 26.6° (2 rows); > 28 dB out-of-plane rejection at 15°; depth errors +0.013 / +0.062 / +0.043 m, ground range <= 0.012 m on a made triad | `test_fls3d.py` |
| D-305 | passive stream C++ against NumPy 2.084e-10 relative RMS, 6.04x single thread; SBL DOA < 0.03°; DEMON 4 and 5 blades at 21.44 / 23.89 dB SNR | `test_passive_ship_signature.py` |
| D-306 | JPDA (opt-in): RMS track error 4.666 -> 1.739 m, final 5.610 -> 1.042 m, 0 swaps (2 targets, 12 false arrivals a ping, 18 pings); grating veto 5 -> 0 false detections, 5 of 5 real target kept | `test_jpda_and_grating_veto.py` |
| D-308 | ocean front: bottom reverberation 7.547 dB on the front's bearing, <= 0.044 dB elsewhere; ship wake: 60.57 dB shadowing behind the wake, 0 dB on clear bearings | `test_wakes_and_fronts.py` |
| D-310 | sparse hydrophone calibration < 1.2 dB offset error (synthetic); TVG inversion < 0.25 dB | `test_simcal_hydrophones_and_vendor.py` |
| D-312 | imSAR -3 dB widths 0.890 against 0.885 m (range), 0.134 against 0.132 m (along track); phase -89.96° against -90.00° at 10 GHz; ISAR correlation > 0.999 | `test_airborne_sar_isar.py` |

## Measured in D-275 to D-289 (NVIDIA L4, A10G and CPU, both chain engines; a summary, worst first)

Every number here is ours, on simulated records across both C++ and Python engines on NVIDIA L4 (`l4x1`), `a10g-large`, and CPU (`232` C++ GoogleTest cases in `ctest -E pytest`, `231` passed + `1` CPU-only skip on CUDA; `184` Python test files; `102` scenario files).

| What | Result | Source |
| --- | --- | --- |
| **Q72 anchored pre-mission sound-speed profile (`supplied.anchor_local: true`, default on `buildspec` `sound_speed.rung: "pre_mission"` since D-281; `sonar-q5o4` closed, `sonar-971n` open)** | **what still fails first (`tools/refraction_depth_study.py --q72 --bellhop`, `237` cases across 4 perturbations of `slope_1000m_silt_profile`):** unmeasured mixed-layer shifts (`+-15 m`) or baroclinic eddies deeper than `z_own + 75 m` still bound worst-case single-ping `\|dz\|` to `60.0 / 92.5 / 186.5 / 296.3 / 636.1 / 564.1 m` at `1.7 / 2.0 / 3.0 / 5.0 / 8.0 / 12.0 km` (`1/46` false `2*sigma` submerged call on a `4 m` ship at `5 km`; shipped `flank_face_3x32.yaml` remains on `rung: local`). **Before -> after (`gradient_prior` -> unanchored `supplied` -> Q72 anchored + `ensemble`):** median `\|dz\|` (`sigma`, `submerged >= 60 m` 2-sigma separation): `1.7 km` `49.0 -> 20.5 -> 12.1 m` (`+-48.7 -> +-18.7 m`, `8/24 -> 18/24`); `3.0 km` `117.0 -> 55.8 -> 40.4 m` (`+-149.8 -> +-56.7 m`, `0/24 -> 13/24`); `8.0 km` **`388.5 -> 27.5 -> 3.5 m`** (`+-1127.7 -> +-32.6 m`, **`0/24 -> 15/24`**); `12.0 km` **`148.8 -> 52.7 -> 16.4 m`** (`+-2479.4 -> +-69.7 m`, **`0/24 -> 9/24`**). On 96-ch Bellhop `eigenray` waveforms at `8 km` (`z_true = 150 m`, `+3 m/s` surface warming): `626.8 +- 1144.7 -> 143.80 +- 24.63 m` (`\|py - cpp\| = 2e-5 m`) | D-276 (`6d327f3`), D-281 (`13eb191`) |
| **Gallery defaults flipped to `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` (`sonar-ittr`), regenerated on NVIDIA L4 (`627.6 s`, 57 files)** | **worse against D-273 (`bd3fa6f0`):** `flank_12km` ship outline distance `0.31 -> 2.32 m` (`centroid` `2.61 -> 3.48 m`, `mover` `6.30 +- 0.21 m/s`, `11` tracks); FLS still mooring buoys shift up to `+0.16 m`; `fls_170k_traffic` `boat_closing` centroid `4.51 -> 5.85 m` (`0.00 m` from outline); `--leading-bearing edge` rejected after D-277 L4 job `6b0cf41c54072e8b7171b7b0` showed it worsened `gravel_30m` `15.02 -> 26.10 m`. **Better:** `flank_patrol` wreck **`14.13 -> 5.57 m`** (`static`), submarine **`0.94 -> 0.27 m`** (`3.02 m/s`), tracks **`5 -> 3`** (`0` `uncertain`); `flank_env_gravel_30m` **`15.02 -> 8.42 m`** (`1` track); `flank_env_winter_sand_200m` **`4.44 -> 3.64 m`**; `flank_far_mover` **`1.16 -> 0.49 m`**; FLS moving boats' centroids `0.59 -> 0.45 m`, `1.26 -> 0.84 m`, `0.84 -> 0.57 m` | D-277 (`28821cd`), D-279 (`7e96c83`, L4 job `6b0d19b56c5d61fff190b8fd`); `docs/figures/gallery.json` |
| **`LiveChain` `cfar.range_edge_correction: pulse` default (`sonar-82nx`) and `multipath_depth` exact replica correlation, per-row slowness steering, and F4 `secondary_arrival` guard (`sonar-ehf2`)** | **worse / residual:** two tracks end `0.006 m` and `0.019 m` further from truth (`flank_12km_two_ships` `ship_b`, `flank_patrol` `wreck`); weak highlights within `3 dB` of a stronger skirt read as that skirt; in `100 m` sand (`own_depth = 30 m`) at `3 km, z = 30 m` `+3 dB` 2 s HFM energy clears `min_gain = 12` on a bottom-bounce alias (`0.6 +- 0.9 m`, `0/6` honest) and `8 km, z = 30–60 m` shallow waveguide aliasing remains. **Better (`job 6b0d455854072e8b717244ad`, 90 cases, `Engines equal: yes` on all 90):** **`0` dishonest timing pings and `0` wrong timing calls across all 60 deep-water cases** (`deep, 225 m` holds `30..300 m` `"submerged"` `6/6` from `1.7` to `12 km`; `100 m, 30 m, 8 km, z = 4 m` `42.6 +- 2.5 m` `"submerged"` -> **`5.9 +- 2.5 m` `"surface"`, `0` wrong calls**; `ghost_dishonest` **`4 -> 2`**, `mp_dishonest` **`47 -> 30`**); `flank_face_{1,2}x32` `"free"` range checks `-3.06 / -3.31 m` -> within `0.056 / 0.059 m` | D-280 (`3c32d61`, L4 jobs `6b0d455854072e8b717244ad`, `6b0d4ade54072e8b71724a3d`); `docs/tasks/depth_range_sweep.json` |
| **`PingRecord` schema `1.1.0` (`WaveformType::Hfm = 4`), `LiveChain` `range_doppler: full` default (`off` opt-out), and `42/42` Flank self-tests against true range (`sonar-o6tv`)** | **trade-offs:** schema `1.0.0` binaries reject `waveform_type = 4` (`1.1.0` reads `1.0.0` and `1.1.0`); `range_doppler: full` multiplies tracker radial-velocity scatter by `f_stop T / B = 6.0 s` (`~2 m` scatter at `+-0.35 m/s`) and single-ping detections carry no range rate (`flank_depth_planner.json` shifts `+1.1e-7 dB` from exact Tukey integral). **Better:** removes `384 KB`/ping sampled replica and speeds up 2 s HFM CPU simulation **`5x–17x`** (`rel_rms < 5e-4` vs `SampledWaveform`; GPU Shard 2 `68m -> 37m 47s`, Shard 3 `71m -> 48m 41s`); **all 6 Flank builds (`42/42` trials including `stream`) pass `--self-test` directly against true range** (`predicted_range_bias_m: None`, L4 job `6b0e04e354072e8b7173bdea`), with raw `flank_face_{1,2,3}x32` errors **`-0.0156 / -0.0166 / +0.0057 m`** on `free`, **`+0.2386 / +0.0596 / +0.0584 m`** on `shallow`, and **`+0.6966 / +0.0313 / +0.0780 m`** on `rehearsal` | D-283 (`5e8c65a`, L4/A10G jobs `6b0e04e354072e8b7173bdea`, `6b0e203d54072e8b7173e7fd`, `6b0e075d6c5d61fff192646b`, `6b0e04e26c5d61fff1926007`); `D-275` (`10d0c5b`: `ss3_baseline` merged into `doppler_deep12_eval.json`) |
| **Per-board Flank Sensor Bridge timing, whole-array `clock_ppm`/`clock`, and Holoscan `--listen` parity (`sonar-pnyv` closed, `sonar-sjvq` open)** | **what failed first (`GPUSONAR_HSB_TIMING=1`, L4 job `6b0e96446c5d61fff192f809`):** 8- and 12-board per-board streams (`2048` / `3072 frames/s`, `0.241 / 0.376 s` host frame-path per `3 s`; `serial_schedule` peak backlog `404` frames) fail in `HsbLiveApp` with `pages=8192 [12288] can be at most 4096` (`sonar-sjvq`). **What passed:** 4-board (`1x32`, `1024 frames/s`, `9,728 B` frames) passes **`4/4` pings at `0.089 ms` median receive delay** (vs `0.318 ms` whole-array `38,528 B`, `0.124 s` host frame-path / `3 s`); `UdpSourceOp`, `sonar_live_holoscan`, `FrameReceiver`, and `receive` honour whole-array `clock_ppm`/`clock` and match `sonar_live --listen` (`decimate`, `blanking`, `tonal`; `12/12` `test_holoscan_cpp.py`, `44` `test_hsb.py` CUDA cases) | D-285 (`dead117`, L4 jobs `6b0e96446c5d61fff192f809`, `6b0ea1de54072e8b7174743a`) |
| **Python `< 3`-cell window refusal parity (`sonar-r8nr`), `fls_300k`/`fls_750k` deployments (`sonar-w3fq`), and diagram/reference checks (`sonar-bbqr`, `sonar-8fzu`)** | existing `fls_{120k,170k,330k}.yaml` and `l12_5d`/`p4_2v` tracker tuning left open for owner Q65; `LiveChain._fine_map` refuses `< 3`-cell windows identically to C++ (eliminating Python's `~2900 dB` short-CW nonsense); `fls_750k.yaml` (`range_cell_m: 0.15`, `look: boresight`) cuts quick `harbour_fls_750k` detections `3591 -> 71` while detecting all `6` pilings, `mooring_block`, `quay_wall`, and `20/20` `point_grid_fls_750k`; `software_diagrams.py` names all `10` `.cu` units and `DESIGN.md` shows `reach_limited_by` | D-284 (`6e1c97d`), D-286 (`e89ce75`) |
| **GPU Doppler `sweep_bank` `BankBpRowKernel`, filter LRU, stacked-row batching, and resident detector (`sonar-j1f9` closed)** | `0` output drift (`< 1e-5` CUDA with `--fmad=false`); host `2 s` LFM `prepare` **`354.01 -> 0.098 ms` (`3,612x`)**, L4 `prepare` **`70–110 -> 1.01–1.75 ms`**; L4 C++ CUDA median ping 2+: `flank_patrol` `max` **`0.393 -> 0.2133 s` (`1.84x`)**, `cfar` **`0.418 -> 0.2499 s` (`1.67x`)**; `flank_far_mover` `max` **`0.349 -> 0.1515 s` (`2.30x`)**, `cfar` **`0.374 -> 0.1880 s` (`1.99x`)**; `flank_face_2x32` (`64 ch`, `2` rows, `3` hyp) batched **`0.0564 -> 0.0533 -> 0.0568 s`** | D-287 (`b346a21`, L4 job `6b0e96446c5d61fff192f809`); "Performance" above |
| **Opt-in aspect-free sparse multi-highlight hull detector (`cfar.hull_span_m`, `cfar.hull_highlights`, `sonar-2bjq`)** | **trade-offs when enabled (`0.0` default off, awaiting Q67):** `+0.092 dB` (1 row) / `+0.075 dB` (3 rows) single-sample threshold increase (`-0.09 dB` on `point`/`crossing` at 12 km), merges two targets on one beam within `hull_span_m`, widens radial `sigma_r` `15.0 -> 52.2 m` (`~3.5x` wider short-track radial `sigma_v`), `0.06 -> 0.08 s/ping` C++ CUDA. **Gains:** `detect::topk_gamma_tail` matches closed forms to `1e-9` and 200k-trial MC within `4 %` (`2.125` vs `2.20` false alarms on 24 noise pings); **`+3.43 / +3.41 dB`** on closing/oblique 100 m hulls at `4.8 km` (`5` seeds, `seen = 1.0` `mover` vs `0` mover tracks at `0.0`); on 12 km `flank_12km_deep` (`a10g-large` job `6b0ea55a6c5d61fff19305f5`, both engines identical): `oblique` **`+6.85 -> +9.48 dB` (`+2.63 dB`)**, detections **`[9..9] -> [5..5]`**, `closing` **`multipath -> mover`**, `0` false detections on 4 background pings | D-288 (`3e4f378`, job `6b0ea55a6c5d61fff19305f5`); `test_hull_detect.py` |
| **Full 3-shard CUDA GPU suite (`b965256`, D-289)** | **`3771 passed, 47 skipped, 4 xfailed, none failed`** (`1189 + 1408 + 1174` passed; GoogleTest **`232`** cases, `231` passed + `1` CPU-only skip in `32.17 s`, `0` failed; an earlier `a10g-large` Shard 1 trial `6b0e93896c5d61fff192f603` hit `sonar-4zx` cgroup-throttled `6.64–9.16 ms` `flank_32` jitter with `0` lost frames and passed `1189/1189` on `l4x1`) | D-289 (`6b0ea1de54072e8b7174743a`, `6b0e90796c5d61fff192f358`, `6b0e907a6c5d61fff192f35a`); before: D-283 `3695`, D-282 `3692`, D-278 `3684` |

## Measured in D-268 to D-273 (branch `claude/post-d267-audit-fixes`; NVIDIA L4 and CPU, both chain engines; a summary, worst first)

Every number here is ours, on simulated records across both C++ and Python engines on NVIDIA L4 (`l4x1`) and CPU (`224/224`
C++ tests in `ctest -E pytest` from `222` source cases; `180` Python test files).

| What | Result | Source |
| --- | --- | --- |
| **Sub-critical reflection and Bellhop arrival phase fixed to `exp(+i omega t)` by default (`M-1`, `propagation.reflection_phase: exp_plus_iwt \| legacy_d36`)** | against an exact convention-free 3-D lossless Pekeris normal-mode Helmholtz solver (`tools/reflection_phase_study.py`): **`0.59 dB` median error** (`1.03 dB` RMS at `1 kHz`, `1.52 dB` RMS at `5 kHz`) vs **`4.44 dB` median** (`6.35 dB` RMS at `1 kHz`, `22.73 dB` max at `5 kHz`) under pre-D-272 `legacy_d36`, and matches Bellhop's native coherent `'C'` `.shd` field (`test_propagation.py`). **Worse on regenerated L4 gallery (`6b0c0bef54072e8b71703d2d`, `625.3 s`):** `flank_env_gravel_30m` ship `8.37 -> 15.02 m` from hull (tracks `3 -> 1`, speed `4.41 -> 4.71 m/s`), `flank_patrol` wreck `3.41 -> 14.13 m` (`static`), `flank_far_mover` `0.91 -> 1.16 m`. **Better:** `flank_env_winter_sand_200m` ship **`9.29 -> 4.44 m`**, speed **`6.26 ± 0.48 -> 6.03 ± 0.04 m/s`**, 32-ch peak **`31.2 -> 44.6 dB`**, tracks `6 -> 3`; `flank_12km` **`1.14 -> 0.31 m`**, `uncertain` `1 -> 0` | D-272 (`de001e1b`), D-273 (`bd3fa6f0`); `PHYSICS_NOTES.md` Sec. 34; job `6b0c0bef54072e8b71703d2d` |
| **Outputs regenerated under `exp_plus_iwt` (`doppler_*.json`, `flank_12km.json`, `flank_depth_planner`, `flank_trade_study`, `flank_patrol` budget)** | **worse / shifted:** `large_submerged` `bank` (`cfar`) `off` `7.99/9.22/11.38 -> 7.83/8.65/11.16 dB`, `on` `8.81/10.09/11.99 -> 9.06/9.57/11.67 dB` (`crossing` `static -> mover`, all 3 `mover` with `cfar`); `doppler_baseline` `k12_scene` `24.05/25.94 -> 25.15/25.27 dB`, `k12_cwhann` bank `34.73 -> 32.37 dB`; `flank_patrol` stationary `small_vehicle` `12.06` vs `10.25 dB` 4-image budget (`+1.81 dB` from bounces `4..7`). **Better:** `large_submerged` `alternate` **recovers `closing` hull track** (`False -> True`, `kind: mover` with tone path on, fixing `sonar-2bjq`); `flank_depth_planner` and `flank_trade_study` `shelf_100m_sand` `xl_auv` reach **`2.56 -> 4.90 km`** (`8.80 km` with `3.38 dB` measured row gain), `large_submerged` held at **5 of 6** sites; `flank_12km.json` `by_rows` & `classes` unchanged | D-273 (`bd3fa6f0`, `1c9399c0`, jobs `6b0c0bef6c5d61fff18f23ba`, `6b0c63cf6c5d61fff18f9556`); `DOPPLER.md` "The outputs D-272 made stale, regenerated" |
| **Stacked-row depth and multipath timing against range (`sonar-4e2h`, `sonar-1l0m`), CPU + L4 `hfm2` sweep (`90` cases, both engines equal on all `90`)** | `0` dishonest of `16` pooled CPU cases (`5` `xfail`s removed) + L4 `hfm2` sweep (`depth_range_sweep.json`): in `100 m` sand (`own_depth` 30 m), `4 m` ship at `1.7 / 2.0 / 3.0 km` reads **`0.9 +- 39.3` / `2.6 +- 40.8` / `3.2 +- 46.5 m`** (`6/6` honest, **0 wrong calls**; was `99.8 +- 30.4 m` `"submerged"`), `60 m` at `1.7 / 2.0 km` **`65.0 +- 9.3` / `44.4 +- 18.6 m`** (`6/6` honest `"submerged"`); **residual shallow interference:** `z = 4 m` at `5 km` `77.5 +- 29.1 m` (`0/6` honest with known water, `undecided` as deployed) and `z = 30 m` at `3 km` `5/1` (`150, 300 m` in `100 m` water are synthetically below the seabed). Deep `225 m`: `29/30` cases `6/6` honest (`12 km 300 m` `5/1`, `0` wrong calls), timing holds `60, 150, 300 m` from `1.7` to `12 km` (`6/6` honest) and withholds `4 m` at `1.7` and `3 km` (`below_search_floor`) | D-268 (`c0ae437c`), D-273 (`bd3fa6f0`, job `6b0c0bef54072e8b71703d2f`); `DEPTH_RANGE.md` DR.8 |
| **Short-range mode tracking, classification, sparse schedules & overlap movers (`M-2`, `M-3`, `M-4`, `sonar-qsna`)** | observable window `[r_min_obs, r_max_obs]` + `range_doppler_dt` pulse-transition gate: `flank_short_range_mode` 12 km ship `"uncertain"` -> **`"mover"`**, 800 m target `"uncertain"` -> **`"static"`**, crossing target **`"mover"`**; `every: 3` (93 % of long update rate) holds and classifies 800 m target as `"static"`; 8 m/s overlap mover stays **1 `"mover"` track** across `42 m` HFM jumps; streaming emulators fail fast (`A2`) with `short_range`; `Coverage::update` refreshes per ping; `WavSource` builds `type: sampled`; `LiveChain` hashes replica contents | D-269 (`40b88ebd`); `docs/design/short_range_mode.md` section 7 |
| **Cross-ping echoes and boundary reverberation (`short_range.cross_ping` / `pings.cross_ping`, opt-in)** | **sign slip in D-265 corrected:** at range `R`, ping `k - 1`'s scatterers sit at `r_prev(R) = R + c dt / 2 = R + 3.19 km` (not `R - 6 km`); diffuse carryover on `shelf_100m_sand` raises long-ping background by at most **`+0.077 dB`** (`+0.015 dB` long -> short, `+0.005 dB` long -> long; `< 0.001 dB` deep / SS5). Full waveform simulation (`084ff30c`) matches `RealPassband -> to_baseband` within `0.52°` phase and `< 0.05 dB`, and passes both C++ and Python `LiveChain` engines identically on a 100 m sand shelf | D-271 (`084ff30c`); `docs/design/short_range_mode.md` section 8 |
| **2-row parity (`sonar-hygi`), multi-row `tone_lobe_notch` (`M-8b`), passband-anchored `elevation` (`dr = 0.125 c / B` + parabolic sub-grid `el.range`), and C++/CUDA/pybind/CLI hardening (`M-5..M-17`)** | `flank_face_2row_shallow` without `elevation`: C++ and Python **agree identically**; `plan_tone` on `2x32` / `3x32` recovers `pitch = 0.15 m`; `elevation` `dr = 0.125 * c / band` anchored to integer multiples of `dr` + parabolic sub-grid range refinement + `min_quality` arrival preference keeps full-rate and decimated `flank_static_trial_2row` equal to `0.000 m / 0.001 deg / 0.01 m`, holds `flank_static_free` within `< 0.02 m` of true slant range, and tracks `ssp_thermocline_static_trial_3row` under `D-272`; gitless `test_tools_help.py` (`80c96bb1`) unskips `86` `--help` checks in tarball GPU jobs | D-270 (`c86c0d0e`), D-273 (`80c96bb1`, `169a7e5f`, `bd3fa6f0`, `d149701e`) |
| **Full GPU suite, three shards (`l4x1`, `l40sx1`, `a10g-large`, `1c9399c0`)** | **3680 passed, 40 skipped, 4 xfailed, none failed** (`224/224` C++ `ctest`, `0` failed) | D-273 (jobs `6b0c8ee16c5d61fff18fec55`, `6b0c943254072e8b717120f0`, `6b0c793d54072e8b7170e2bd`) |

## Measured in D-264 to D-267 (the tenth batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records: depth against range on the CPU (both chain engines, the 1 s linear
sweep on the grid, 8 spot cases of the 2 s hyperbolic sweep; `tools/depth_range_sweep.py`, `docs/tasks/DEPTH_RANGE.md`,
`docs/tasks/depth_range_sweep.json`); the GPU grid with the 2 s sweep (job 6b0aaa826c5d61fff18c3ee2) agrees by
D-266 and its tables are not committed. "Dishonest": the truth more than 2 sigma from the stated depth. Image source,
a flat surface reflecting -1, a +25 dB point, four pings a case. *(Note: `sonar-4e2h`, `sonar-1l0m`, `sonar-hygi` and
`sonar-qsna` in this table were subsequently fixed in D-268 to D-273 above.)*

| What | Result | Source |
| --- | --- | --- |
| **The deployed stacked-row depth, 100 m of water, own depth 30 m, 1 to 2 km (F1)** | **dishonest on 22 of the 28 depths given** (24 of 68 in all, 7 wrong calls): 70.4 +- 3.5 m for 60 m at 1 km; 83.9 +- 11.6 m for 30 m at 1.7 km; 7.1 +- 12.3 m for 60 m at 2 km; **a ship 4 m deep at 1.7 km 95.7 +- 27.4 m, called submerged on 4 of 4 pings** (2 s sweep 99.8 +- 30.4 m), at 8 km on 2 of 4; two seeds the same to 0.1 m; not fixed at D-267 (`sonar-4e2h`, fixed in D-268); five strict expected failures | D-266; DR.1, DR.4 |
| The same, deep water, own depth 30 m | 6 dishonest of 132, all at 1.7 km: a 30 m target 3.4 +- 10.2 m, called surface on 4 of 4 (fixed in D-268) | DR.4 |
| The same, deep water, own depth 225 m | 3 dishonest of 140, all at 12 km (3 of 12 submerged pings 2.2 to 2.6 sigma off); no wrong call; 16 dishonest ghost detections (a deep target's surface pair) at 1 to 2 km | DR.4 |
| **As deployed (gradient prior 0.05 /s)** | the depth sigma 17.0 / 48.5 / 67.0 / 150.4 / 417 / 1067 / 2401 m at 1 / 1.7 / 2 / 3 / 5 / 8 / 12 km: no target of the class told from the surface beyond 2 km; **at 12 km depth cannot tell a submerged target from a ship** | DR.2, DR.5 |
| Where the rows tell a target from the surface, water known | own depth 225 m, deep water: 30 m to 2 km, 60 m to 5 km, 150 m to 8 km, 300 m to 12 km; own depth 30 m: 30 m only at 1 km; 100 m of water: nowhere honestly | DR.5 |
| The opt-in multipath timing stage (no shipped build) | from 225 m, deep water: every depth 1.7 to 12 km, sigma 0.2 to 1.2 m; dishonest 16 of 28, 22 of 84, 23 of 108 (100 m; deep at 30 m; deep at 225 m); a ship 8.0 +- 0.3 m at 3 km (called submerged), 67.0 +- 1.5 m at 2 km in 100 m of water (called submerged); 304.5 +- 0.7 m for 300 m at 1 km (`sonar-1l0m`, fixed in D-268) | D-266 F2, F3; DR.4 |
| The 1.7 km rehearsal failure (D-262) | F1 on one ping (35.4 +- 11.7 m for 60 m), no depth on another; the direct echo leads the surface and bottom pairs by 2.8 and 4.4 range cells (4.8 and 7.4 at 1 km) | D-266; DR.3 |
| **The leading-edge range's offset (corrected cause)** | set by the echo's SNR, not by the pulse length: about (c / 2 pi B) sqrt(S / F) before the peak; at equal SNR pulses of 0.1 to 4 s read alike, -1.4 to -1.9 m at 37 dB; the simulator's replica peaks within 6 mm of 2R/c | D-264 |
| `cfar.range_edge_correction: pulse` (opt-in) | **worse:** two tracks 0.006 m and 0.019 m further from the truth (`flank_12km_two_ships` ship_b, `flank_patrol` wreck); point echoes within 2 mm on average (36 cases, 4 seeds); the face builds' "free" range self-check -3.06 m (1x32) and -3.31 m (2x32), failing, -> within 0.06 m, passing; long-range ranges move 0.5 to 0.8 m on some pings; an FLS scene at most 0.09 m; default `off`: 12 of 12 report hashes equal the base | D-264 |
| The short-range mode (opt-in; 0.25 s after each 2 s ping) | **worse:** the long mode's update rate 82 % (a cycle of 23.2 s for 18.93 s); the 0.25 s pulse 9.0 dB less energy; the short ping's echoes in the next long window not simulated at D-265 (simulated opt-in since D-271); a 4 m/s mover's range about 21 m apart between the two kinds. On `flank_short_range_mode`: without it nothing inside 1500 m; with it the object at 800 m on 5 of 5 short pings and tracked, a mover opening through 1.5 km one track, the 12 km ship as the baseline alone; `flank_elevation_short_range`: 10, 60 and 160 m at 1 km within 2 m | D-265; `docs/design/short_range_mode.md` |
| The engines on `flank_face_2row_shallow` without `elevation` | **disagree at D-264: C++ 2 detections, Python 1** (fixed in D-270, `sonar-hygi`) | D-264 |
| Full GPU suite, three shards, tenth batch's tree `904c744` | **3567 passed, 126 skipped, 9 xfailed, none failed** (the five more expected failures D-266's, removed in D-268) | D-267 (jobs 6b0aaa8054072e8b716d27fd, 6b0aaa8054072e8b716d27ff, 6b0aaa816c5d61fff18c3ede) |

## Measured in D-262 and D-263 (the ninth batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records; device runs NVIDIA L4 jobs through Hugging Face; one seed, 6 pings
a case at the deep site; illustrative site, assumed class values. `docs/tasks/DOPPLER.md` HB.1 to HB.4.

| What | Result | Source |
| --- | --- | --- |
| **What the 2 s hyperbolic baseline (197 dB, plain filter) cost** | **nothing seen inside 1.5 km** (0.75 km before); the three elevation scenes keep the 1 s linear sweep, no depth at 12 km measured (measured since, D-266: the tenth batch's section above); the face builds' trials at 1700 m (1000 m before): the three-row rehearsal's depth 28 m, 35 m and none for 60 m true (fails; with the 1 s sweep at 1.7 km no depth, at 1.0 km 59, 60, 63 m); the one- and two-row 3 m range check missed by about 0.06 m (the leading edge 3.0 m early at 2 s, 1.6 m at 1 s; corrected by D-264: -3.06 / -3.31 m, the offset set by the echo's SNR, not the pulse length); a mover's range 6 m per m/s off, no range rate; the simulator 5 to 17 times slower on a CPU, the chain's cost a ping unchanged (0.9 to 2.8 s, C++, CPU) | D-262; HB.1 |
| The baseline from its own configuration, deep site, sea state 3, bubble law, 12 km | **every target 6 of 6**: closing hull +1.28 dB, crossing +5.13, point +6.12, ship +6.26; the oblique hull +0.73 dB as D-260's `ss3_hfm2` (the same transmission; detected and not tracked there): **thin, one seed** | D-262 (job 6b0a8a7854072e8b716cb7a8); not yet in `doppler_deep12_eval.json` (`sonar-n8ho`) |
| The same, sea state 4 / sea state 5 | sea state 4 the two hulls 0 of 6; sea state 5 nothing held (needs a larger transmitter not yet identified) | D-262 |
| The baseline on the 12 km shelf (`flank_12km_large_submerged` with the 2 s hyperbolic sweep set) | closing 9.84 dB, oblique 10.0, crossing 12.61, all 6 of 6 and tracked as movers (the 1 s linear sweep 7.98, 9.22, 11.41 dB, D-243) | D-262 (job 6b0a8a7954072e8b716cb7aa) |
| Quick forms before -> after, CPU, 3 pings (`tools/doppler_bank_eval.py`) | margins up 1.55 to 3.49 dB on the six long-range cases (for example `flank_12km` 8.08 -> 11.57 dB); the range error moves by about (6 - 2.5) m per m/s times the range rate as predicted; no false detection on 1 target-free ping | HB.2 |
| The planner, free field, the ship-sized +25 dB at 12 km | one row's SNR 14.6 -> 17.6 dB; margins one / two / three rows -1.1 / +1.4 / +2.9 -> **+1.9 / +4.4 / +5.9 dB** (detection probability 0.22 / 0.87 / 0.99 -> 0.94 / 1.00 / 1.00); the model's, for an unresolved, non-moving target | HB.3; `DESIGN.md` |
| The depth plan, three rows | +3.0 dB at the noise-limited sites, +1.6 to +2.9 at the reverberation-limited ones; held at the same 4 of 6 sites by both classes; `deep_no_bottom_return_sea_state_5` -4.0 / -3.1 dB (`large_submerged` / `ship`; -7.1 / -6.1 before) | HB.3 |
| Projector (via secondary, the repository's sheets) | 2 s at 197 dB: the TR-1075D gives it (201.7 dB at its 30 % rating; 10.6 % duty needed); the TR-1075A 0.1 dB to spare at 6 kHz; the T335 out (10 % duty rating); no sheet states the longest pulse at that drive | D-262; `docs/design/projector_selection.md` |
| The gallery | "Gallery regenerated with the 2 s hyperbolic baseline" above: worse first the winter-sand ship's track 2.76 -> 9.29 m, deep silt 3 -> 2 tracks | D-262 (job 6b0a8a776c5d61fff18bd237) |
| Full GPU suite, three shards, ninth batch's tree `dfe9733` | **3507 passed, 124 skipped, 4 xfailed, none failed**; the slowest shard 60 minutes of tests (40 before) | D-263 (jobs 6b0a8a766c5d61fff18bd22e, 6b0a8a766c5d61fff18bd232, 6b0a8a7754072e8b716cb7a3) |

## Measured in D-255 to D-261 (the eighth batch; a summary, worst first; the entries and files named hold the rest)

Every number here is ours, on simulated records; the device runs are NVIDIA L4 jobs through Hugging Face (their JSON
in the approved dataset, not committed, except where a committed file is named); the CPU runs as their entries say.
The deep site's measurement is in the section after "Not yet measured".

| What | Result | Source |
| --- | --- | --- |
| **The baseline then shipped (1 s linear) at the deep site, sea state 3, 12 km** | **does not hold the closing or the oblique `large_submerged` hull or the ship (0 of 6 pings each)**; the planner's margins are for an unresolved, non-moving target ("Measured by the deep-site package") | D-260; `docs/tasks/doppler_deep12_eval.json` |
| The owner's decisions | the baseline at sea state 3, an alternate at sea state 5, an FLS deployment block (D-255); after the measurement the baseline's waveform a 2 s hyperbolic sweep at 197 dB, plain filter, and sea state 5 as needing a larger transmitter not yet identified (D-256; done in D-262, merged D-263: the ninth batch's section above; the results before it in this file are of the 1 s linear sweep) | D-255, D-256 |
| The outputs D-251 made stale, regenerated on an L4 | **worse:** the closing hull untracked at the last alternating ping of `flank_12km_large_submerged` (was `uncertain`); `flank_12km_doppler`'s default chain 4 false detections on 4 target-free pings at the default budget (1 in 2 before); the rest within 0.2 dB (the rows marked "Regenerated on an L4 under D-251" above) | D-260 (jobs 6b0a02356c5d61fff18a11a6, 6b0a02366c5d61fff18a11aa); `docs/tasks/DOPPLER.md` "The outputs D-251 made stale, regenerated" |
| `fls_170k_traffic`'s false mover over seeds, full size, CPU | a wake track a mover in **5 of 8** seeds under the default reverberation law, 3 of 8 under `doppler: centre` (two discordant seeds, sign test p = 0.5); it hops between two wake clusters 11 m apart, 2.54 +- 0.33 m/s against 2.31 m/s needed; the three boats classed right on all 16 runs; best existing options (`significance` 8 or `linear.width` 6 m) 2 of 8 | D-259 |
| The gallery's other differences | `flank_patrol`: `bistatic_rule: mean_angle` restores [6,5,5,5,3,4] and its classes exactly (D-216's); `flank_env_gravel_30m`'s lost static track was on no object (four rows of 11 to 15 dB arrivals about 100 m beyond the ship) | D-259 |
| Tracks with the measured range rate, on the device, both engines | `flank_patrol_doppler_tone` small vehicle static on every ping -> a mover from ping 3, speed 1.09 -> 2.03 m/s (true 2.0), velocity error 1.37 -> 0.53 m/s; submarine and wreck unchanged; `flank_12km_large_submerged_tone` oblique target a mover from ping 3 (2.09 against 2.0 m/s); on alternating pings at 12 km the oblique target's class flickers on four pings; off byte for byte (10 of 10 hashes) | D-258 (job 6b0a0d1f6c5d61fff18a381b) |
| The tracker's closed form, a still target at 3 km, six pings 12 s apart | velocity sigma along the line of sight 0.0398 -> 0.0209 m/s with the rate, across 1.034 m/s either way, to 1e-9, both engines | D-258; `docs/tasks/DOPPLER.md` D5.3 |
| FLS deployment files on the quick `fls_120k_transit` | with the file every track ahead, 0.36 to 1.85 m from its object; with the defaults every track astern, 219 to 471 m off; flank and long-range reports with `look: boresight` code byte for byte (8 of 8 hashes); one range resolution a cell on the quick `harbour_fls_750k` gives 3591 detections a ping | D-257 |
| Full GPU suite, three shards, eighth batch's tree `3fb6bf4` | **3494 passed, 124 skipped, 4 xfailed, none failed**; the first run on the batch (`ff04b58`) 3488 passed, **3 failed** (new files, fixed) | D-261 (jobs 6b0a30146c5d61fff18ac1ab, 6b0a301554072e8b716b9b00, 6b0a30156c5d61fff18ac1ae); D-260 |

## Not yet measured

Speed on the DGX Spark and Jetson; multi-GPU scaling on a dataset large enough to show it.
The full CPU suite at the present tree: the last whole CPU run on record is on the tree of
D-157 (commit `605a4e1`, 2026-11-22; 157 of 157 ctest entries, `STATUS.md`); it has not been
rerun in one process since, and each later package (D-158 to D-289, plus `232` C++ `ctest -E pytest` cases at `b965256`) ran its affected test files on CPU and the full suite on CUDA.
The full GPU suite last ran on `b965256` (D-289) as three shards on `l4x1` and `a10g-large` (Hugging Face
jobs `6b0ea1de54072e8b7174743a`, `6b0e90796c5d61fff192f358`, `6b0e907a6c5d61fff192f35a`): **3771 passed, 47 skipped, 4 xfailed, none failed** (before: 3695 passed at D-283, 3692 passed at D-282, 3684 passed at D-278, 3680 passed at D-273, and 3567 passed at D-267). Also not measured: depth against range on a rough
surface, an extended target, or higher sea states (D-266, D-280; the flat `image_source` 90-case L4 `hfm2` sweep is
measured and committed in `docs/tasks/depth_range_sweep.json`, D-280 job `6b0d455854072e8b717244ad`, and 96-ch Bellhop `eigenray` depth at 8 km is measured in D-276); the short-range
mode with `platform.motion`, or its Bellhop-profile `carryover` sites (`100 m` sand `image_source` +
`lambert` carryover is measured in D-271, and `test_short_range_mode.py` runs in the CUDA suite); a 10-seed `classify_rules_eval` gallery
comparison under `exp_plus_iwt` and D-279's defaults (`sonar-mgt`); the deep site on more than one seed (on `flank_12km_deep` opt-in `cfar.hull_span_m: 100.0` boosts `oblique` `+6.85 -> +9.48 dB` and fixes `closing` `multipath -> mover` on 1 seed in D-288, and 4.8 km 100 m hulls are measured over 5 seeds), the tone path's false-alarm rate on a train scene over more than 4 target-free pings (D-252
counts 4), the reverberation's per-frequency law's cost on the device, `update_and_gate` and false movers from the range
rate on a scene (D-258), the projector's response
across 4-6 kHz for a hyperbolic sweep, anyone listening to the visualization's sound, several seeds of the 12 km scenes; Sensor Bridge's socket receiver on a host set up as its guide asks, and
its RoCE receiver (D-189, `sonar-02c`); 8- and 12-board per-board frames through `HsbLiveApp` at a Flank build's rate (4-board `1x32` passes `4/4` pings at `0.089 ms` median delay in D-285 job `6b0e96446c5d61fff192f809`, while 8 and 12 boards await clamping `LinuxReceiverOp` `pages <= 4096` in `sonar-sjvq`); the link
budget and coverage against measured reverberation (every site value is illustrative). Anything on real
hardware or in real water: every number in this file is from simulation, from analysis,
or from other people's published channel soundings ([`docs/FUTURE_WORK.md`](FUTURE_WORK.md)).

## Measured by the deep-site package (2026-11-27, branch `deepsea`, merged with the eighth batch, D-261; `sonar-rctz`, `sonar-rar0`; a summary, worst first)

Every number here is ours, on simulated records (NVIDIA L4 jobs 6b0a02346c5d61fff18a11a1, 6b0a02356c5d61fff18a11a4, tree
`1166ca6`; `docs/tasks/doppler_deep12_eval.json`; `docs/tasks/DOPPLER.md` "Deep site at 12 km: measured"); site
illustrative, class values assumed; one seed, 6 pings a case. Held: detected on half the pings or more.

| What | Result | Source |
| --- | --- | --- |
| The baseline (3 x 32, 1 s, 197 dB, linear, plain filter) at the deep site, sea state 3, bubble law, 12 km | **FAILS its acceptance: the closing hull, the oblique hull and the ship 0 of 6 pings**; the crossing hull 6 of 6 (+2.95 dB); the planner's +25 dB point 6 of 6 (+3.41 dB against +2.79 predicted); both engines equal (6e-7 dB). With the bank the ship 6 of 6 (+2.62), the closing and oblique hulls 0 of 6 | `doppler_deep12_eval.json` `ss3_lfm1`, `ss3_lfm1_cfar` |
| The sea-state-5 alternate (4 s, 200 dB) at sea state 5 | **FAILS for the closing and oblique hulls** with every waveform (linear plain 0 / 0; bank 0 / 0; hyperbolic 2 / 0 of 6); the ship 0 of 6 linear plain, 5 with the bank, 6 hyperbolic; crossing 4 / 5 / 5; the point 5 / 6 / 6 | `ss5_lfm4p200`, `_cfar`, `ss5_hfm4p200` |
| The planner against the chain | the point within 0.62 dB in all 11 cases where it is detected on every ping: **the table's margins hold for an unresolved, non-moving target**; the class's hull with resolved highlights 2.4 to 6.3 dB under its own prediction with no Doppler loss (the detector tests 0.375 m and 2 m cells only; the hulls span 25 to 100 m in range) | DOPPLER.md DM.2 (a) |
| The linear sweep's plain filter on a mover, 4 s at 200 dB, sea state 3 (against the hyperbolic sweep) | ship (-3.44 m/s) 9.3 dB, closing hull 6.0, oblique 3.3, crossing 2.2 dB (closed forms 17.2, 19.3, 8.8, 7.6); the bank 0.55 to 0.78 dB under the hyperbolic sweep in this row of DM.2 (b) (was written "within 0.6 to 0.9 dB"; corrected by the document sweep after D-261), at 25.6 s a ping with three rows on the L4 (plain 0.14 s) | DM.2 (b) |
| What accepts the resolved hull, measured (job 6b0a19496c5d61fff18a650c; predictions written before the run) | sea state 3: 200 dB re 1 uPa^2 s a ping with no Doppler loss holds every target on 5 or 6 of 6 (hyperbolic 2 s at 197 dB, hyperbolic 1 s at 200 dB, linear 2 s at 197 dB with the bank), the resolved hulls by only +0.2 to +1.3 dB; **not at sea state 4** (hyperbolic 2 s: closing and oblique 0 of 6). Sea state 5: 209 dB holds them as 4 s at 203 dB (oblique 4 of 6), **not as 8 s at 200 dB** (2 of 6); 212 dB holds every target 6 of 6; **no single listed projector for any sea-state-5 option**. The oblique hull detected but not tracked in four cases (not investigated). One seed | DOPPLER.md DM.6, DM.7 |
| False detections, 72 target-free pings, default budget | 0 in every case | `background_default_budget` |
| Why the shelf differs | on the reverberation-limited shelf (`flank_12km_large_submerged`) the same 1 s sweep holds every hull on 6 of 6 pings at 8.0 to 11.4 dB, 2.5 to 5.9 dB under the planner's point (D-243; 7.99 / 9.22 / 11.38 regenerated): the margin has room for what the resolution costs, and energy buys little there (four times the energy 1 to 2.4 dB, D-247); at the deep site at sea state 3 the point has +3.4 dB, less than the 3.8 to 6.0 dB the resolved hull loses | D-243, D-247, D-260 |
