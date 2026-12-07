# Apple Silicon Metal 3 + Accelerate Backend (`Backend::Metal`)

## Current Status

- **What has and has not been checked (read first):** nothing here has been compiled by Apple's Metal toolchain (`xcrun metal`) or run on an Apple GPU. The tests run on Linux with `SONAR_HAVE_METAL=OFF`: they compile `ds_float.hpp` as ordinary C++ and run its arithmetic on the x86 CPU against `double` (a host emulation of what the shaders would compute, assuming the Metal compiler honours `MTLMathModeSafe` and contracts nothing), compile the `__METAL_VERSION__` branch of `ds_float.hpp` and all six `.metal` shaders under a host C++14 compiler (`-fsyntax-only -std=c++14` with a minimal `<metal_stdlib>` stub) to check C++14 syntax, struct fields, arity, and `const` qualification, check all 55 shared structs field-for-field and type-for-type between `.metal` and `.mm`, check that every pointer and reference parameter in `ds_float.hpp` (MSL section) and all six `.metal` files carries an explicit MSL address-space qualifier and no `constant` kernel buffer is bound with a dynamic byte offset, and check the Linux build's refusals. That is what "verified on Linux" means below; this document said "CI-verified" before.
- **Implemented, host-tested on Linux (`SONAR_HAVE_METAL=OFF`):** The complete Objective-C++ unified-memory runtime (`libs/core/src/metal_runtime.mm`), portable 48-bit double-single header (`libs/core/include/sonar/core/ds_float.hpp`), six standalone Metal 3 compute shader libraries (`*.metal`), Objective-C++ host dispatchers (`*.mm`), Accelerate `vDSP` batched FFT integration, C++20 `Backend::Metal` dispatch hooks (including `doa_gate` reporting `"metal"` when `!fallback`), and Python `gpusonar` bindings are written, and `tests/cpp/test_metal.cpp` and `tests/python/test_metal_backend.py` check them on Linux as described above. The Objective-C++ runtime and dispatchers have never been compiled on macOS, and the shaders have never been compiled by `xcrun metal` or run on an Apple GPU.
- **The sound-speed profile correction is in the Metal kernels, written and host-checked, never compiled or run on
  Apple hardware (`sonar-cto5`, 2026-12-04; `sonar-cqy6`, 2026-12-06; D-332 had refused it there).** `backproject_metal.{metal,mm}` takes
  the profile's tables (`BpOptions::profile`) through `ds_reference_delay_profile_core` in `ds_float.hpp` (the
  double-single counterpart of the host and CUDA kernel's profile path), and `live_metal.{metal,mm}`
  (`backprojection_power_metal_resident` and `range_bearing_power_metal`, `sonar-cqy6`) evaluates polar `(bearing, fine_range)`
  row power and cell reductions directly in Unified Memory (`live_bp_row_power_kernel` + `live_bp_cell_reduce_kernel` + 16-entry
  `SharedMetalBuffer` profile LRU keyed by `ImagingTable::id`) for both `LiveChain` engines without a host `std::complex<float>`
  round-trip. What was checked, on Linux only: that same `ds_float.hpp`
  source compiled for the host against the double kernel (`MetalDsFloat.ProfileCorrectionParityWithDoubleKernel`;
  `core.debug_delays(arithmetic="metal")` in `tests/python/test_recon_profile.py`), host C++14 `-fsyntax-only` compilation
  of all six `.metal` shaders, and the shaders and dispatchers as text (buffers 10-12 bound, parameter structs field for field,
  `tests/python/test_metal_backend.py`). The error bound and the first commands to run on a Mac: section "The Sound-Speed Profile Correction" below. The refusal is
  gone; `test_profile_correction_metal_equals_host` (Metal against host images) skips here and has never run.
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
  (`flank_12km`, a few pings) on Metal at 4 and at 8 and on the host at 4 and 8 (`tools/hfm_reseed_study.py --scene
  flank_12km --sim-backend metal --intervals 4 8 --repeat-default`): the Metal-against-host difference at each
  interval, Metal's run-to-run spread (its `atomic_float` adds), and the time a ping; (3) the chain on those records
  (`--chain`). 8 there is worth it only if Metal at 8 stays within its own float32 floor of the host at 8.
- **A steered transmit line's cone (`sonar-v3at`, D-344): in the Metal synthesis shader, written, never compiled or
  run.** `synth_metal.metal` `synth_tx_directivity` mirrors `core/directivity.hpp` `line_directivity` (host and CUDA)
  when `MetalSynthParams::tx_line_x` is set (four float fields `tx_line_x`, `tx_line_y`, `tx_line_z`,
  `tx_line_offset` appended to the struct; `synth_metal.mm` fills them). Only a Mills-cross sonar's steered beam
  sets them; the default (unsteered) beam leaves the element pattern as before. Held on Linux by text checks only
  (`tests/python/test_mills_cross.py::test_metal_synthesis_carries_the_line_fields_in_both_struct_copies`: the
  two struct copies field for field, the shader calling it in both directivity sites). On the first Apple run, add one
  narrow-mode scene (`fls_120k_cross_narrow_avoidance`) on Metal against the host.
- **Ready for Apple Silicon hardware validation (`M1` / `M2` / `M3` / `M4`):** Native GPU execution has not yet been run on physical macOS hardware because CI runs on Linux. When built on macOS with `-DSONAR_ENABLE_METAL=ON` (or default `AUTO`), both `ctest` and `pytest` automatically run end-to-end `Backend::Metal` parity checks against `Backend::Host`.
- **Sources (`docs/REFERENCES.md` status words):** Knuth error-free `two_sum` and Dekker-Veltkamp FMA `two_prod` double-word arithmetic (standard algorithms; Joldes et al. 2017 Algorithm 6) and Apple Metal Shading Language 3.0 (`MTLLanguageVersion3_0`, `MTLMathModeSafe`, `MTLResourceStorageModeShared`, `atomic_float`) and Accelerate `vDSP` documentation: `unconfirmed` (none was opened for this repository; `docs/REFERENCES.md` had no row for them, one was added 2026-12-03; this document called them `confirmed` before); travel-time and phase error budgets: `ours`, measured on the host in `test_metal.cpp` and `test_metal_backend.py`.

---

## Architecture Overview

Which stages have a Metal kernel beside host and CUDA (generated from `tools/architecture_diagrams.py` `STAGES` and
`METAL_STAGES`; the same rows as a table in [`SYSTEM_SUMMARY.md`](SYSTEM_SUMMARY.md) section 5):

![Backends: host, CUDA and Metal per stage](architecture/backends.png)

### 1. Zero-Copy Unified Memory (`SharedMetalBuffer`)

Apple Silicon SoCs (`M1`–`M4`) share a cache-coherent unified memory pool between CPU performance/efficiency cores, the Apple GPU, and Accelerate AMX coprocessors:

- **Zero-copy page wrapping:** `SharedMetalBuffer::wrap_or_upload` (`libs/core/src/metal_runtime.mm`) checks `[device hasUnifiedMemory]` and system VM page alignment (`getpagesize()`, `16 KiB` on arm64 macOS). Page-aligned host allocations—including `SlabAllocator(Backend::Metal)` slabs (`libs/core/src/allocator.cpp`)—are wrapped directly via `[device newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:nil]` with zero allocation and zero `memcpy`.
- **Pooled shared fallback:** Unaligned callers draw from a per-device thread-safe LRU pool of `MTLResourceStorageModeShared` buffers. CPU stages (such as Accelerate `vDSP` FFTs) and Metal compute encoders operate directly on `[buffer contents]` in unified physical RAM with zero PCIe bus transfer.

### 2. 48-Bit Double-Single Precision (`ds_float.hpp`)

Apple GPUs and Metal Shading Language (`MSL`) do not provide hardware `FP64` (`double`). How much single precision (`FP32`, `24` mantissa bits) would cost depends on the delay and the frequency of each regime. **Correction (2026-12-03, read first):** this section said that the `FP32` spacing at `16 s`, $16 \times 2^{-23} \approx 1.91\,\mu\text{s}$, means `0.057` carrier cycles for "Flank 12 km at `30 kHz`", `0.63` cycles for `sas_minsas120` and `9.5` cycles for `l12_5d`, "destroying" coherent imaging. That was wrong twice: Flank works at `4–6 kHz`, not `28–30 kHz`, and the `16 s` spacing was applied to SAS and FLS delays that are 40 to 4,000 times shorter, where `FP32` spacing is correspondingly finer.

Rounding a two-way delay $\tau = 2R/c$ once to `FP32` errs by at most half its spacing. Over the shipped sonars (`configs/sonars/*.yaml`, longest window range, highest band frequency, `ours`, `tests/python/test_primer_numbers.py`):

| Regime | Longest $\tau$ | Half `FP32` spacing | Phase error at $f_{\max}$ |
| --- | --- | --- | --- |
| Flank face builds (`12.7 km`, `6 kHz`) | `16.9 s` | `0.95 µs` | `0.0057` cycles (`2.1°`) |
| `fls_170k` (`450 m`, `180 kHz`) | `0.60 s` | `30 ns` | `0.0054` cycles (`1.9°`) |
| `sas_minsas120` (`200 m`, `350 kHz`) | `0.27 s` | `15 ns` | `0.0052` cycles (`1.9°`) |
| `fls_750k` (`50 m`, `850 kHz`) | `0.067 s` | `3.7 ns` | `0.0032` cycles (`1.1°`) |
| `l12_5d` (`2.95 m` window, `6.25 MHz`) | `3.9 ms` | `0.23 ns` | `0.0015` cycles (`0.5°`) |

So **one rounding of the delay costs at most about `0.006` cycles (`2°`) in every shipped regime**, which does not by itself destroy coherent beamforming. The double-single type is therefore not justified by delay rounding alone. What it guards against is error that accumulates before the delay exists and after: delays formed from positions of hundreds to thousands of metres (squares, a sum, a square root, a division, each rounding at its own magnitude), sums of many such terms, and the phase argument $f_c \tau$ itself, which is `~10^5` cycles at Flank and FLS ranges where `FP32` spacing is about `0.008` cycles. How large that accumulated error would be in each kernel was **not measured**: no `FP32`-only version of the kernels has been compared with `double`. Until it is, the case for `ds_float` is a precaution, strongest for the long Flank and `fls_170k` delays and the multi-hundred-metre SAS apertures, and its cost on Apple GPUs is unmeasured too.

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
| Flank-like 12 km (`t = 16 s`; the test uses `28 kHz`, above Flank's `4–6 kHz` band, so the phase error shown is larger than Flank's) | `2.84e-14 s` (`0.028 ps`) | `4.26e-14 s` (`0.043 ps`) | `8.11e-10 cycles` |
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
| `libs/sim` | `synth_metal.{metal,mm}`, `reverb_metal.{metal,mm}` | `D-367` 2-stage zero-atomic deterministic sample-tiled echo synthesis (`synth_prepare_pairs_kernel` -> `synth_compact_pairs_kernel` -> `synth_accumulate_tiles_kernel`: `CW`, `LFM`, `Gaussian`, `Arbitrary` cubic envelope, `D-283` `HFM` `ds_log1p` + phasor re-seed every `hfm_reseed_interval` samples, Metal's default 4, `sonar-td8u`, `synth_pairs_kernel` legacy single-pass preserved); scattering-function reverberation (`D-251` $2 \times 8$ Blackman-sinc per-frequency Doppler + `D-371` world-frame K-texture `Gamma x Rayleigh` deviates + `vDSP` batched FFT/IFFT) |
| `libs/dsp` | `pulse_compression_metal.{metal,mm}` | `to_baseband` (`prepare_ping`) and matched-filter `pulse_compress` (`compress_ping`) via Metal band/taper/multiply kernels + `vDSP` batched FFTs |
| `libs/recon` | `backproject_metal.{metal,mm}` | `cull_points_kernel` (FOV cone + motion/aperture margin) and `backproject_points_kernel` (`ds_float` 3-pass `reference_delay`, `Analytic`/`SoftwareTable`/`Texture` trajectory lookup, Snell refraction, `Nearest`/`Linear`/`Sinc` interpolation, `BpSession` resident unified buffers) |
| `libs/detect` | `cfar_metal.{metal,mm}` | `cell_averaging_cfar_kernel` (2-D range $\times$ bearing CA-CFAR with `ds_float` sums) |
| `libs/live` | `live_metal.{metal,mm}`, `live_metal.hpp` | `backprojection_power_metal_resident` (`sonar-cqy6` `live_bp_row_power_kernel` + `live_bp_cell_reduce_kernel` + Unified Memory `DsProfileHeader`/`excess`/`dsin` LRU cache + zero-copy `kDLMetal` DLPack), `multiscale_cells_metal` + resident handoff (`D-288` `detector_hull_kernel`), `sweep_bank_metal` (`D-287` tiled `bank_bp_row_kernel` + LRU filter cache + `D-369` `compress_with_cached_filter_metal` winning-hypothesis demodulation), `tone_bank_metal`, `farfield_metal`, `mvdr_metal`, `range_bearing_power_metal`, and `ds_float` SBL DOA (`sbl_metal_*`) |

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

## The Sound-Speed Profile Correction (`sonar-cto5`, `sonar-cqy6`; written and host-checked, never run on Apple hardware)

**Read first.** No Metal compiler has seen this code and no Apple GPU has run it. It is held exactly as the rest of the
Metal port is held: the double-single arithmetic, which is ordinary C++ in `ds_float.hpp`, compiled and run on x86
against the double kernel; the `.metal` and `.mm` files checked as text and under a host C++14 compiler (`-fsyntax-only`). If the Metal compiler contracts or reorders
the error-free transforms (it must not under `MTLMathModeSafe`), the host emulation says nothing about the GPU.

**Design.** The rule D-06 sets for the double kernel holds with `double` replaced by `ds_float` (48 bits): every
quantity the host and CUDA kernel's profile path forms in double (`profile_time`, `apparent_vector`, `profile_speed`,
the receiver iteration, the split into sample index, fraction and carrier phase) is formed in `ds_float`
(`ds_profile_time_core`, `ds_apparent_vector`, `ds_profile_speed`, `ds_reference_delay_profile_core`); the element
differentials stay float32 on the curved receive direction (`ds_element_delay_f`, `ds_element_split`, which the
kernel now calls for its existing path too, with the same arithmetic as before). The tables are the same float32
values; their interpolation is written as nested linear blends in `ds_float`, so a weight's rounding multiplies only
the difference between neighbouring nodes. The header (steps, knots, listed sensor depths) is one constant buffer
(`DsProfileHeader`, buffer 10), the two tables device buffers 11 and 12, uploaded per call in `backproject_metal.mm` and cached in a 16-entry Unified Memory LRU keyed by `ImagingTable::id` in `live_metal.mm` (`sonar-cqy6`); both beam
pre-tests are widened by the tables' `angle_margin` as on host and CUDA. Packing is shared by the dispatchers and the
emulation (`libs/recon/include/sonar/recon/metal_profile.hpp`), so the emulation is fed what the GPU would be. In `libs/live` (`sonar-cqy6`), `backprojection_power_metal_resident` dispatches `live_bp_row_power_kernel` directly from `(origin, dirs, fine_ranges)` (skipping host `Vec3d` grid generation and `std::complex<float>` norm passes) and `live_bp_cell_reduce_kernel` into persistent `SweepBankDeviceMaps` Unified Memory buffers consumed directly by `multiscale_cells_metal_resident` and `fine_power_dlpack()` (`kDLMetal`) in both `LiveChain` engines.

**Error bound against the double kernel (ours).** (1) Reference delay: each `ds_float` operation errs by at most
about `2^-47` relative (7.1e-15, the table above); the profile path is some 50 operations deep on a delay `tau`, so
`|d tau| <~ 50 x 7.1e-15 x tau`, 7e-14 s at `tau` = 0.2 s (150 m); the inputs' conversion to `ds_float` adds the same
order. The interpolation fractions are rounded to float after being formed in `ds_float`: `|d f| <= 2^-24`, which
moves the excess by `2^-24` times a neighbour difference of the table (at most 1.4e-6 s along range and 4.5e-6 s along
depth in the FLS thermocline's default table, measured, ours: under 3e-13 s). (2) The split: the fraction and the phase are each
rounded once to float in both kernels: they may differ by one unit in the last place (`2^-24` sample or cycle).
(3) The element differential is float32 in both, from inputs that agree to their float rounding: the sample position
and the phase move by at most a few `2^-24` relative to `dtau fs` and `fc dtau` (up to 61 cycles of carrier across
`fls_120k`'s 0.77 m line at 120 kHz: about 7e-6 cycles in the worst case). Together: **sample position within
`1e-12 fs + 2^-22 (1 + |dtau fs|)` samples and phase within `1e-12 fc + 2^-22 (1 + |fc dtau|)` cycles of the double
kernel's**, the same pixels dropped. The tests hold 1e-12 s on the delay, 2e-5 samples and 2e-5 cycles.

**Measured (host emulation, x86, ours).** Synthetic table with a moving, turning platform, trajectory tables in all
three lookup modes, listed and interpolated sensor depths, NaN cells (`ctest -R Metal`, 101 888 element delays):
reference delay worst 7.3e-14 s, sample position 1.2e-7 samples, phase 1.2e-7 cycles, the same 16 (point, mode) pairs
dropped. `fls_120k_thermocline` with its real tables (`test_metal_arithmetic_delays_against_the_double_kernel`, 128
elements x 60 points, moving platform): sample position worst 3.0e-8 samples (median 0), phase worst 2.4e-7 cycles over
7040 element delays, the same 640 dropped by both; against the exact per-element solve worst 5.7e-9 s. Against the exact per-element solve the Metal arithmetic errs as the double kernel does
(D-332: worst 9.1e-9 s, 0.39 degree at 120 kHz).

**Not done here.** The CUDA graph limit is lifted on CUDA (`sonar-cto5` for `BpSession`; `sonar-cqy6` for `LiveChain`'s `backprojection_power_cuda_graph` in both engines); Metal has no
graph path, and Doppler multi-hypothesis `sweep_bank` does not fuse `BpProfileTable` into `sweep_bank_metal` (or `sweep_bank_cuda`). The Metal synthesis of the `refracted` tier's scenes needs nothing new but has not run on Apple hardware.

**Address-space, `const`, and buffer-offset audit (`sonar-8t4c`, Linux C++14 + static checks; still unrun on `xcrun metal`).** Auditing the `__METAL_VERSION__` branch of `ds_float.hpp` and all six `.metal`/`.mm` pairs turned up four MSL defects that would have rejected compilation or violated Metal buffer alignment on first macOS build (`ours`):
1. `SONAR_DS_ADDRESS_CONST` (`constant` on Metal) previously qualified `DsBpGroup&` and `ds_mat3&` even though `backproject_metal.metal` and `live_metal.metal` pass thread-local copies (`g.ds`, `rot`), while `DsProfileHeader&` (buffer 10, `offset: 0`) really is a `constant` buffer. Changing `SONAR_DS_ADDRESS_CONST` to `thread` alone would have broken `DsProfileHeader&`. Instead, `SONAR_DS_ADDRESS_CONST` (`constant`) now qualifies only `DsProfileHeader&`; `DsBpGroup&` uses `SONAR_DS_ADDRESS_THREAD_CONST` (`thread const` on Metal, `const` on C++); and `ds_mat3_mul_vec` / `ds_mat3_transpose_mul_vec` take `ds_mat3` by value.
2. Thirteen mutable output reference parameters in `ds_float.hpp` (`ds_sincos`, `ds_floor_int64`, `ds_arrival_time_core`, `ds_reference_position_core`, `ds_profile_time_core`, `ds_element_delay_f`, `ds_element_split`) lacked an MSL address space (`thread` required in MSL C++14); all now carry `SONAR_DS_ADDRESS_THREAD`.
3. `ds_trajectory_residual_core`, `ds_reference_delay_core`, and `ds_reference_delay_profile_core` took `SONAR_DS_ADDRESS_DEVICE DsTrajEntry*` (`device` without `const` on Metal, masked on host C++ where `SONAR_DS_ADDRESS_DEVICE` was `const`), rejecting `device const DsTrajEntry* traj_table` from `backproject_metal.metal`. Those three parameters now use `SONAR_DS_ADDRESS_DEVICE_IN` (`device const` on Metal, `const` on C++), and `SONAR_DS_ADDRESS_DEVICE` is non-`const` on C++ too.
4. `live_metal.metal` `bank_bp_row_kernel` declared `constant MetalLiveBpGroup& g [[buffer(1)]]` while `live_metal.mm` bound `[enc setBuffer:b_groups.handle() offset:row * sizeof(MetalLiveBpGroup) atIndex:1]` (`sizeof(MetalLiveBpGroup) == 408`, `408 % 16 == 8`, violating Metal `constant` buffer offset alignment for `row >= 1`). `bank_bp_row_kernel` now takes `device const MetalLiveBpGroup* groups [[buffer(1)]]` (`const MetalLiveBpGroup g = groups[0];`), matching `backproject_metal.metal` (`408 % 8 == 0` is valid for `device` buffers and places `g.ds` in `thread` space).
Held on Linux by `test_metal_all_shared_structs_address_spaces_and_constant_offsets`, `test_metal_shaders_host_cxx14_syntax_and_const_check`, and `MetalShaders.AddressSpacesAndConstantBufferOffsets` (`tests/python/test_metal_backend.py`, `tests/cpp/test_metal.cpp`; verified in `253/253` C++ tests and `414` Python tests on `l4x1` job `6b14ca55dccc34da945681bd` and `a10g-large` job `6b14ca545f905d98005e2f6c`, [`docs/tasks/PERF_AND_BACKEND_PARITY.md`](tasks/PERF_AND_BACKEND_PARITY.md)).

**What to run first on a Mac (in this order).**

```bash
cmake -S . -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release -DSONAR_ENABLE_METAL=ON -DSONAR_ENABLE_CUDA=OFF \
  -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON -DOpenMP_ROOT="$(brew --prefix libomp)"
cmake --build build-metal -j4
ctest --test-dir build-metal -R Metal --output-on-failure          # the shaders compile at their first dispatch here
export PYTHONPATH="$PWD/python" OMP_NUM_THREADS=1
python3 -m pytest tests/python/test_recon_profile.py -q -p no:cacheprovider -k "metal or Metal"   # Metal vs host
python3 -m pytest tests/python/test_metal_backend.py -q -p no:cacheprovider
```

A shader compile error appears at the first `Backend::Metal` call (`metal_get_pipeline` compiles the embedded source);
`test_profile_correction_metal_equals_host` then holds the corrected FLS image on Metal to the host's within 1e-4 of
the peak, as `tests/python/test_refraction_device.py` holds CUDA.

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
