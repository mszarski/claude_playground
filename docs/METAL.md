# Apple Silicon Metal 3 + Accelerate Backend (`Backend::Metal`)

## Current Status

- **What has and has not been checked (read first):** nothing here has been compiled by Apple's Metal toolchain (`xcrun metal`) or run on an Apple GPU. The tests run on Linux with `SONAR_HAVE_METAL=OFF`: they compile `ds_float.hpp` as ordinary C++ and run its arithmetic on the x86 CPU against `double` (a host emulation of what the shaders would compute, assuming the Metal compiler honours `MTLMathModeSafe` and contracts nothing), check the `.metal` and `.mm` sources as text (balanced delimiters, no `double`, kernel names matching the names the dispatchers ask for), and check the Linux build's refusals. That is what "verified" means below; this document said "CI-verified" before.
- **Implemented, host-tested on Linux (`SONAR_HAVE_METAL=OFF`):** The complete Objective-C++ unified-memory runtime (`libs/core/src/metal_runtime.mm`), portable 48-bit double-single header (`libs/core/include/sonar/core/ds_float.hpp`), six standalone Metal 3 compute shader libraries (`*.metal`), Objective-C++ host dispatchers (`*.mm`), Accelerate `vDSP` batched FFT integration, C++20 `Backend::Metal` dispatch hooks, and Python `gpusonar` bindings are written, and `tests/cpp/test_metal.cpp` and `tests/python/test_metal_backend.py` check on the host: 48-bit `ds_float` arithmetic against IEEE-754 `double` (C++ on x86), shader text checks (delimiters, no `double`, entry-point names), and clean runtime error reporting when built without Metal. The Objective-C++ runtime, the dispatchers and the shaders themselves have never been compiled.
- **Not in the Metal kernel: the sound-speed profile correction (`sonar-xp9i` phase 2, 2026-12-04).** The host and CUDA
  backprojection kernel take travel times through a depth-only profile (`BpOptions::profile`, `docs/PHYSICS_NOTES.md`
  Sec. 47.9); `backproject_metal.{metal,mm}` were not changed and `backproject(..., backend=Metal)` refuses the option
  (tested on Linux). The Metal synthesis of the `refracted` tier's scenes needs nothing new (it receives apparent
  positions, as CUDA's does, which is held on a CUDA device) but has not been run on Apple hardware.
- **The HFM re-seed interval (`sonar-td8u`): Metal's default stays 4; host and CUDA moved to 8 (the owner, 2026-12-04:
  "yes 8 for cpu and cuda, metal stays at 4").** Why: the Metal kernel steps the phasor in float32 (host and CUDA in
  double), so its own rounding grows along a block (emulated: 7.3e-7 rad at 4, 9.7e-7 at 8, 5.0e-6 at 16 on the 12 km
  sweep at 8 kHz; `docs/PHYSICS_NOTES.md` Sec. 48.5), and it has never been compiled or run on Apple hardware. The
  default lives in one place, C++ `sim::hfm_reseed_default(Backend)` (`core.synth_hfm_reseed_default`); `synthesize`
  resolves it on the host before dispatch, so the shader always receives a value, 4 unless a scenario's
  `synthesis.hfm_reseed_interval` (or `simulate_ping(hfm_reseed_interval=)`) asks for another. **A Metal record and a
  host or CUDA record of the same HFM scene now differ by the 4-against-8 stepping (about 2e-7 of the peak) besides
  float32: compare them at the same interval** (`MetalRuntime.QueriesAndDispatchContracts` on macOS compares at 4 and 16,
  and Metal's default against the host at 4). `synth_metal.metal` reads `MetalSynthParams::hfm_reseed_interval` (the slot
  of the former `pad_end`, same size and offset; `synth_metal.mm` fills it). Held on Linux: the three structs field for
  field between `.metal` and `.mm` (`test_metal_synth_params_struct_matches_the_host_copy_field_for_field`), the shader
  reading the field (`test_metal_synth_kernel_reads_the_hfm_reseed_interval`), and the float32 stepping emulated in
  NumPy (`test_metal_float32_hfm_stepping_error_at_each_interval`). **Before considering 8 on Metal, on the first Apple
  run:** (1) `ctest -R Metal` and `tests/python/test_metal_backend.py` on the device; (2) one 12 km HFM scene
  (`popoto_12km`, a few pings) on Metal at 4 and at 8 and on the host at 4 and 8 (`tools/hfm_reseed_study.py --scene
  popoto_12km --sim-backend metal --intervals 4 8 --repeat-default`): the Metal-against-host difference at each
  interval, Metal's run-to-run spread (its `atomic_float` adds), and the time a ping; (3) the chain on those records
  (`--chain`). 8 there is worth it only if Metal at 8 stays within its own float32 floor of the host at 8.
- **Ready for Apple Silicon hardware validation (`M1` / `M2` / `M3` / `M4`):** Native GPU execution has not yet been run on physical macOS hardware because CI runs on Linux. When built on macOS with `-DSONAR_ENABLE_METAL=ON` (or default `AUTO`), both `ctest` and `pytest` automatically run end-to-end `Backend::Metal` parity checks against `Backend::Host`.
- **Sources (`docs/REFERENCES.md` status words):** Knuth error-free `two_sum` and Dekker-Veltkamp FMA `two_prod` double-word arithmetic (standard algorithms; Joldes et al. 2017 Algorithm 6) and Apple Metal Shading Language 3.0 (`MTLLanguageVersion3_0`, `MTLMathModeSafe`, `MTLResourceStorageModeShared`, `atomic_float`) and Accelerate `vDSP` documentation: `unconfirmed` (none was opened for this repository; `docs/REFERENCES.md` had no row for them, one was added 2026-12-03; this document called them `confirmed` before); travel-time and phase error budgets: `ours`, measured on the host in `test_metal.cpp` and `test_metal_backend.py`.

---

## Architecture Overview

### 1. Zero-Copy Unified Memory (`SharedMetalBuffer`)

Apple Silicon SoCs (`M1`–`M4`) share a cache-coherent unified memory pool between CPU performance/efficiency cores, the Apple GPU, and Accelerate AMX coprocessors:

- **Zero-copy page wrapping:** `SharedMetalBuffer::wrap_or_upload` (`libs/core/src/metal_runtime.mm`) checks `[device hasUnifiedMemory]` and system VM page alignment (`getpagesize()`, `16 KiB` on arm64 macOS). Page-aligned host allocations—including `SlabAllocator(Backend::Metal)` slabs (`libs/core/src/allocator.cpp`)—are wrapped directly via `[device newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:nil]` with zero allocation and zero `memcpy`.
- **Pooled shared fallback:** Unaligned callers draw from a per-device thread-safe LRU pool of `MTLResourceStorageModeShared` buffers. CPU stages (such as Accelerate `vDSP` FFTs) and Metal compute encoders operate directly on `[buffer contents]` in unified physical RAM with zero PCIe bus transfer.

### 2. 48-Bit Double-Single Precision (`ds_float.hpp`)

Apple GPUs and Metal Shading Language (`MSL`) do not provide hardware `FP64` (`double`). How much single precision (`FP32`, `24` mantissa bits) would cost depends on the delay and the frequency of each regime. **Correction (2026-12-03, read first):** this section said that the `FP32` spacing at `16 s`, $16 \times 2^{-23} \approx 1.91\,\mu\text{s}$, means `0.057` carrier cycles for "Popoto 12 km at `30 kHz`", `0.63` cycles for `sas_minsas120` and `9.5` cycles for `l12_5d`, "destroying" coherent imaging. That was wrong twice: Popoto works at `4–6 kHz`, not `28–30 kHz`, and the `16 s` spacing was applied to SAS and FLS delays that are 40 to 4,000 times shorter, where `FP32` spacing is correspondingly finer.

Rounding a two-way delay $\tau = 2R/c$ once to `FP32` errs by at most half its spacing. Over the shipped sonars (`configs/sonars/*.yaml`, longest window range, highest band frequency, `ours`, `tests/python/test_primer_numbers.py`):

| Regime | Longest $\tau$ | Half `FP32` spacing | Phase error at $f_{\max}$ |
| --- | --- | --- | --- |
| Popoto face builds (`12.7 km`, `6 kHz`) | `16.9 s` | `0.95 µs` | `0.0057` cycles (`2.1°`) |
| `fls_170k` (`450 m`, `180 kHz`) | `0.60 s` | `30 ns` | `0.0054` cycles (`1.9°`) |
| `sas_minsas120` (`200 m`, `350 kHz`) | `0.27 s` | `15 ns` | `0.0052` cycles (`1.9°`) |
| `fls_750k` (`50 m`, `850 kHz`) | `0.067 s` | `3.7 ns` | `0.0032` cycles (`1.1°`) |
| `l12_5d` (`2.95 m` window, `6.25 MHz`) | `3.9 ms` | `0.23 ns` | `0.0015` cycles (`0.5°`) |

So **one rounding of the delay costs at most about `0.006` cycles (`2°`) in every shipped regime**, which does not by itself destroy coherent beamforming. The double-single type is therefore not justified by delay rounding alone. What it guards against is error that accumulates before the delay exists and after: delays formed from positions of hundreds to thousands of metres (squares, a sum, a square root, a division, each rounding at its own magnitude), sums of many such terms, and the phase argument $f_c \tau$ itself, which is `~10^5` cycles at Popoto and FLS ranges where `FP32` spacing is about `0.008` cycles. How large that accumulated error would be in each kernel was **not measured**: no `FP32`-only version of the kernels has been compared with `double`. Until it is, the case for `ds_float` is a precaution, strongest for the long Popoto and `fls_170k` delays and the multi-hundred-metre SAS apertures, and its cost on Apple GPUs is unmeasured too.

`libs/core/include/sonar/core/ds_float.hpp` represents critical scalars as an unevaluated pair `struct ds_float { float hi; float lo; }`:

| Operation | Algorithm | Effective Precision |
| --- | --- | --- |
| `two_sum` / `quick_two_sum` | Knuth branchless error-free addition | Exact ($s + e = a + b$) |
| `two_prod` | Hardware FMA `fma(a, b, -p)` | Exact ($p + e = a \times b$, no Veltkamp split overflow) |
| `ds_add` / `ds_sub` | Joldes et al. (2017) AccurateDWPlusDW | ~48 bits ($7.1 \times 10^{-15}$ relative, cancellation-safe) |
| `ds_mul` / `ds_div` | Cross-term FMA + 3-stage Hida-Li-Bailey | ~48 bits |
| `ds_sqrt` | `FP32` $1/\sqrt{a}$ seed + 2 Newton `ds_float` steps + Karp residual polish | ~48 bits |
| `ds_frac_cycles(fc, tau)` | Four `two_prod` cross-products reduced via exact `x - trunc(x)` before summation | $< 10^{-13}$ cycles vs quantized inputs ($< 10^{-5}$ cycles vs raw `FP64` $\tau$ at $f_c \tau = 8 \times 10^7$ cycles) |

At $t = 16\,\text{s}$, `ds_float` travel-time resolution is $16 \times 2^{-47} \approx 0.11\,\text{ps}$. Measured errors against IEEE-754 `double` (`sim::arrival_time`, `recon::reference_delay`, and `recon::refracted_time` in `tests/cpp/test_metal.cpp`, source: `ours`):

| Regime | Max `arrival_time` Error | Max `reference_delay` Error | Max Carrier Phase Error |
| --- | --- | --- | --- |
| Popoto-like 12 km (`t = 16 s`; the test uses `28 kHz`, above Popoto's `4–6 kHz` band, so the phase error shown is larger than Popoto's) | `2.84e-14 s` (`0.028 ps`) | `4.26e-14 s` (`0.043 ps`) | `8.11e-10 cycles` |
| SAS `sas_minsas120` (`180 m`, `330 kHz`) | `4.16e-16 s` (`0.00042 ps`) | `5.83e-16 s` (`0.00058 ps`) | `1.30e-10 cycles` |
| FLS `l12_5d`-like (`35 m`, `5 MHz`; the shipped `l12_5d` window ends at `2.95 m`) | `3.89e-16 s` (`0.00039 ps`) | `1.60e-16 s` (`0.00016 ps`) | `1.94e-09 cycles` |
| Snell seabed refraction (`refracted_time`) | `1.91e-17 s` | — | — |

To prevent the Metal shader compiler from contracting `s - a` in `two_sum`, `metal_runtime.mm` compiles every `.metal` library with `MTLCompileOptions.languageVersion = MTLLanguageVersion3_0` and `mathMode = MTLMathModeSafe` (`fastMathEnabled = NO` on macOS 13/14 SDKs).

### 3. Accelerate `vDSP` + Metal 3 Hybrid Pipeline

Rather than maintaining a custom MSL radix-N FFT for arbitrary prime/composite sonar window lengths, `metal_runtime.mm` pairs Metal 3 compute shaders with Apple's hardware-tuned `<Accelerate/Accelerate.h>` `vDSP` library running directly on unified `MTLResourceStorageModeShared` buffers:

- **Power-of-two lengths ($N = 2^k$):** Cached `FFTSetup` (`vDSP_create_fftsetup`), split-complex pack/unpack (`vDSP_ctoz` / `vDSP_ztoc`), and `vDSP_fft_zip` / `vDSP_fft_zrip` dispatched across channels or Doppler hypotheses via Grand Central Dispatch (`dispatch_apply`).
- **General lengths ($N \neq 2^k$):** Cached Bluestein chirp-z convolution plans built on `vDSP_fft_zip` (with exact modular phase `(k * k) % (2 * n)` so long transforms incur zero trigonometric drift).

### 4. Module Coverage

| Library | Metal Shader & Host Dispatcher | Accelerated Kernels |
| --- | --- | --- |
| `libs/sim` | `synth_metal.{metal,mm}`, `reverb_metal.{metal,mm}` | `synth_pairs_kernel` (`CW`, `LFM`, `Gaussian`, `Arbitrary` cubic envelope, `D-283` `HFM` `ds_log1p` + phasor re-seed every `hfm_reseed_interval` samples (Metal's default 4, `sonar-td8u`), `atomic_float` accumulation); scattering-function reverberation (`D-251` $2 \times 8$ Blackman-sinc per-frequency Doppler + `vDSP` batched FFT/IFFT) |
| `libs/dsp` | `pulse_compression_metal.{metal,mm}` | `to_baseband` (`prepare_ping`) and matched-filter `pulse_compress` (`compress_ping`) via Metal band/taper/multiply kernels + `vDSP` batched FFTs |
| `libs/recon` | `backproject_metal.{metal,mm}` | `cull_points_kernel` (FOV cone + motion/aperture margin) and `backproject_points_kernel` (`ds_float` 3-pass `reference_delay`, `Analytic`/`SoftwareTable`/`Texture` trajectory lookup, Snell refraction, `Nearest`/`Linear`/`Sinc` interpolation, `BpSession` resident unified buffers) |
| `libs/detect` | `cfar_metal.{metal,mm}` | `cell_averaging_cfar_kernel` (2-D range $\times$ bearing CA-CFAR with `ds_float` sums) |
| `libs/live` | `live_metal.{metal,mm}`, `live_metal.hpp` | `multiscale_cells_metal` + resident handoff (`D-288` `detector_hull_kernel`), `sweep_bank_metal` (`D-287` tiled `bank_bp_row_kernel` + LRU filter cache), `tone_bank_metal`, `farfield_metal`, `mvdr_metal`, `range_bearing_power_metal`, and `ds_float` SBL DOA (`sbl_metal_*`) |

---

## macOS Apple Silicon Setup & Build

### 1. Prerequisites (macOS 13.3+ Ventura / Sonoma / Sequoia, Xcode Command Line Tools)

Install Xcode Command Line Tools (provides `clang++` with Objective-C++20, `Metal.framework`, `Foundation.framework`, and `Accelerate.framework`) and Homebrew dependencies:

```bash
xcode-select --install
brew install cmake ninja libomp hdf5 eigen pybind11 gcc
```

*(Optional: `gcc` provides `gfortran` if you also build the external Bellhop / Bellhop3D / KRAKEN acoustic test oracles via `tools/build_oracles.sh`.)*

### 2. Configure & Build with CMake

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSONAR_ENABLE_METAL=ON \
  -DSONAR_ENABLE_CUDA=OFF \
  -DSONAR_BUILD_TESTS=ON \
  -DSONAR_BUILD_PYTHON=ON \
  -DOpenMP_ROOT="$(brew --prefix libomp)"

cmake --build build -j4
```

- `-DSONAR_ENABLE_METAL=AUTO` (the default) automatically enables `SONAR_HAVE_METAL=1` on `APPLE` when `Metal`, `Foundation`, and `Accelerate` frameworks are found, and disables it cleanly on Linux.
- `-DSONAR_ENABLE_METAL=ON` on a non-Apple OS stops at CMake configure time with a clear fatal error.

### 3. Running Tests on macOS

```bash
export PYTHONPATH="$PWD/python" OMP_NUM_THREADS=1

# C++ GoogleTest suite (ds_float precision + shader checks + live Metal vs Host GPU parity)
ctest --test-dir build -R Metal --output-on-failure

# Python Metal backend tests
python3 -m pytest tests/python/test_metal_backend.py -q -p no:cacheprovider
```

---

## Python & Pipeline Usage

### Backend Queries and Explicit `Backend.Metal`

```python
import gpusonar as gs
from gpusonar import pipeline

print("Compiled:", gs.core.metal_compiled())
print("Available:", gs.core.metal_available())
for idx in range(gs.core.metal_device_count()):
    print(f"Metal GPU {idx}: {gs.core.metal_device_name(idx)}")

# Automatic priority: Backend.Cuda -> Backend.Metal -> Backend.Host
res = pipeline.run("configs/pipelines/fls_point_grid.yaml")  # backend: auto

# Explicit Metal execution (raises RuntimeError if no Metal GPU is usable)
res_metal = pipeline.run("configs/pipelines/fls_point_grid.yaml", backend="metal")
```

### Simulator & Multi-Tile Reconstruction

- **Simulator (`gpusonar.sim`):** Pass `backend=gs.core.Backend.Metal` to `simulate_scenario(...)` or `simulate_ping(...)`. Simulated records record `"cpp_metal"` under `metadata.extra_json["gpusonar"]["engine"]`.
- **Simulator stage timers and speed-ups (sonar-0kor): written for Metal, not run or timed on Apple hardware.** The
  stage timers (`sim/stage_timer.py`, `GPUSONAR_SIM_TIMINGS=1`, `tools/sim_stage_timing.py --sim-backend metal`) are
  Python-side and time the Metal backend through the same interface as host and CUDA. The package's speed-ups are all
  Python-side and reach every backend: the Bellhop arrivals reader and eigenray lookup, and the reverberation power
  setup, are the same code on every backend; the echo synthesis beside the reverberation (`sim/overlap.py`) is used
  on CUDA by default and on Metal only when `GPUSONAR_SIM_OVERLAP=1` asks for it (a worker thread makes the same `synthesize_into` call; `metal_runtime.mm` guards its registry
  and plan cache with mutexes, but two threads using the Metal backend at once has never been run). No Metal source
  (`synth_metal.{metal,mm}`, `reverb_metal.{metal,mm}`) was changed, so the existing Metal checks
  (`ctest -R Metal`, `tests/python/test_metal_backend.py`) are unaffected; on the first Apple run, time a 12 km scene with and
  without `GPUSONAR_SIM_OVERLAP=1`, compare the records, and only then consider making it the default there.
- **Tiled backprojection (`gpusonar.recon.multigpu`):** `backproject_tiles(records, grid_points, backend="metal")` reuses Unified Memory `BpSession` buffers across tiles.
