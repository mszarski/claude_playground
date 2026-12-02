# Apple Silicon Metal 3 + Accelerate Backend (`Backend::Metal`)

## Current Status

- **Implemented & CI-verified on Linux (`SONAR_HAVE_METAL=OFF`):** The complete Objective-C++ unified-memory runtime (`libs/core/src/metal_runtime.mm`), portable 48-bit double-single header (`libs/core/include/sonar/core/ds_float.hpp`), six standalone Metal 3 compute shader libraries (`*.metal`), Objective-C++ host dispatchers (`*.mm`), Accelerate `vDSP` batched FFT integration, C++20 `Backend::Metal` dispatch hooks, and Python `gpusonar` bindings are implemented and verified in `tests/cpp/test_metal.cpp` and `tests/python/test_metal_backend.py` (48-bit `ds_float` numerical parity against IEEE-754 `double`, shader syntax and entry-point cross-checks, and clean runtime error reporting when built without Metal).
- **Ready for Apple Silicon hardware validation (`M1` / `M2` / `M3` / `M4`):** Native GPU execution has not yet been run on physical macOS hardware because CI runs on Linux. When built on macOS with `-DSONAR_ENABLE_METAL=ON` (or default `AUTO`), both `ctest` and `pytest` automatically run end-to-end `Backend::Metal` parity checks against `Backend::Host`.
- **Sources (`docs/REFERENCES.md` status words):** Knuth error-free `two_sum` and Dekker-Veltkamp FMA `two_prod` double-word arithmetic (`confirmed`, standard IEEE-754 algorithms; Joldes et al. 2017 Algorithm 6); Apple Metal Shading Language 3.0 (`MTLLanguageVersion3_0`, `MTLMathModeSafe`, `MTLResourceStorageModeShared`, `atomic_float`) and Accelerate `vDSP` (`confirmed`, Apple developer documentation); travel-time and phase error budgets (`ours`, measured in `test_metal.cpp` and `test_metal_backend.py`).

---

## Architecture Overview

### 1. Zero-Copy Unified Memory (`SharedMetalBuffer`)

Apple Silicon SoCs (`M1`–`M4`) share a cache-coherent unified memory pool between CPU performance/efficiency cores, the Apple GPU, and Accelerate AMX coprocessors:

- **Zero-copy page wrapping:** `SharedMetalBuffer::wrap_or_upload` (`libs/core/src/metal_runtime.mm`) checks `[device hasUnifiedMemory]` and system VM page alignment (`getpagesize()`, `16 KiB` on arm64 macOS). Page-aligned host allocations—including `SlabAllocator(Backend::Metal)` slabs (`libs/core/src/allocator.cpp`)—are wrapped directly via `[device newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:nil]` with zero allocation and zero `memcpy`.
- **Pooled shared fallback:** Unaligned callers draw from a per-device thread-safe LRU pool of `MTLResourceStorageModeShared` buffers. CPU stages (such as Accelerate `vDSP` FFTs) and Metal compute encoders operate directly on `[buffer contents]` in unified physical RAM with zero PCIe bus transfer.

### 2. 48-Bit Double-Single Precision (`ds_float.hpp`)

Apple GPUs and Metal Shading Language (`MSL`) do not provide hardware `FP64` (`double`). Single-precision `FP32` (`24` mantissa bits) has a unit-in-the-last-place (ULP) of:

$$\text{ULP}_{32}(16\,\text{s}) = 16 \times 2^{-23} \approx 1.91\,\mu\text{s}$$

which corresponds to $0.057$ carrier cycles at $30\,\text{kHz}$ (Popoto 12 km), $0.63$ cycles at $330\,\text{kHz}$ (`sas_minsas120`), and $9.5$ cycles at $5\,\text{MHz}$ (`l12_5d`)—destroying coherent synthetic aperture and forward-looking beamforming.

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
| Popoto 12 km (`t = 16 s`, `28 kHz`) | `2.84e-14 s` (`0.028 ps`) | `4.26e-14 s` (`0.043 ps`) | `8.11e-10 cycles` |
| SAS `sas_minsas120` (`180 m`, `330 kHz`) | `4.16e-16 s` (`0.00042 ps`) | `5.83e-16 s` (`0.00058 ps`) | `1.30e-10 cycles` |
| FLS `l12_5d` (`35 m`, `5 MHz`) | `3.89e-16 s` (`0.00039 ps`) | `1.60e-16 s` (`0.00016 ps`) | `1.94e-09 cycles` |
| Snell seabed refraction (`refracted_time`) | `1.91e-17 s` | — | — |

To prevent the Metal shader compiler from contracting `s - a` in `two_sum`, `metal_runtime.mm` compiles every `.metal` library with `MTLCompileOptions.languageVersion = MTLLanguageVersion3_0` and `mathMode = MTLMathModeSafe` (`fastMathEnabled = NO` on macOS 13/14 SDKs).

### 3. Accelerate `vDSP` + Metal 3 Hybrid Pipeline

Rather than maintaining a custom MSL radix-N FFT for arbitrary prime/composite sonar window lengths, `metal_runtime.mm` pairs Metal 3 compute shaders with Apple's hardware-tuned `<Accelerate/Accelerate.h>` `vDSP` library running directly on unified `MTLResourceStorageModeShared` buffers:

- **Power-of-two lengths ($N = 2^k$):** Cached `FFTSetup` (`vDSP_create_fftsetup`), split-complex pack/unpack (`vDSP_ctoz` / `vDSP_ztoc`), and `vDSP_fft_zip` / `vDSP_fft_zrip` dispatched across channels or Doppler hypotheses via Grand Central Dispatch (`dispatch_apply`).
- **General lengths ($N \neq 2^k$):** Cached Bluestein chirp-z convolution plans built on `vDSP_fft_zip` (with exact modular phase `(k * k) % (2 * n)` so long transforms incur zero trigonometric drift).

### 4. Module Coverage

| Library | Metal Shader & Host Dispatcher | Accelerated Kernels |
| --- | --- | --- |
| `libs/sim` | `synth_metal.{metal,mm}`, `reverb_metal.{metal,mm}` | `synth_pairs_kernel` (`CW`, `LFM`, `Gaussian`, `Arbitrary` cubic envelope, `D-283` `HFM` `ds_log1p` + 4-sample phasor re-seed, `atomic_float` accumulation); scattering-function reverberation (`D-251` $2 \times 8$ Blackman-sinc per-frequency Doppler + `vDSP` batched FFT/IFFT) |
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
- **Tiled backprojection (`gpusonar.recon.multigpu`):** `backproject_tiles(records, grid_points, backend="metal")` reuses Unified Memory `BpSession` buffers across tiles.
