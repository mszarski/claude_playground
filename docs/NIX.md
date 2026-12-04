# Reproducible Multi-Architecture Nix Flake (`flake.nix`)

## Verification Status & Limitations

**Since D-340 (2026-12-04): evaluated, and two derivations built, on the development machine; the default package and `nix flake check` not yet.** Not done: the default package (with Bellhop), `nix flake check`, `nix flake lock` (no `flake.lock` is committed; locking is the owner's), any CUDA output. The flake's own `nixpkgs` input (`github:NixOS/nixpkgs/nixos-unstable`) is refused by that machine's network proxy, so these ran with `--no-write-lock-file --override-input nixpkgs https://channels.nixos.org/nixos-unstable/nixexprs.tar.xz`. Built: `acoustics-toolbox` (it passes `tests/python/test_raytrace.py` as `GPUSONAR_BELLHOP`) and `gpusonar-core` (check phase: 251 of 251 ctest cases; 253 passed, 5 skipped of its three pytest files). The builds found three errors, fixed since (D-340). Statements below that nothing was ever run predate this. Run these first, on a machine with Nix and network access, in this order:

```bash
nix flake lock                                   # writes flake.lock (commit it)
nix flake show                                   # evaluates every output
nix build .#acoustics-toolbox                    # the separate GPL-3 programs (gfortran)
nix build .#gpusonar-core                        # the core, Bellhop-free; runs its own checkPhase
nix build                                        # the default: core joined with Bellhop
ls -l result/bin/bellhop.exe result/lib/python3*/site-packages/gpusonar/_bin/
nix flake check                                  # includes checks.<system>.default: Bellhop tests, oracle skips fail
nix develop -c python3 -c 'import os; print(os.environ["GPUSONAR_BELLHOP"])'
```

- **Verification status (`docs/REFERENCES.md` status words):**
  - **Audited and verified in this Linux container (`confirmed` / `ours`):**
    - The `nix` / `nix-instantiate` CLI was **not installed** in the Ubuntu 24.04 development container where this flake was written (Nix 2.34 is there since; `nix-instantiate --parse` now runs in `test_nix_flake.py`, and evaluation fails for want of `nixpkgs`, see above). Live `nix build` / `nix flake check` store evaluation is therefore **`unconfirmed`** here and ready to run on any Linux or macOS machine with Nix (`>= 2.18` with `experimental-features = nix-command flakes`).
    - Every CMake cache variable (`SONAR_ENABLE_CUDA`, `SONAR_ENABLE_METAL`, `SONAR_BUILD_TESTS`, `SONAR_BUILD_PYTHON`, `SONAR_BUILD_HOLOSCAN`, `SONAR_ALLOW_SUITESPARSE`, `SONAR_CERES_DIR`), build artifact path (`bin/sonar_live`, `libs/*/libsonar_*.a`, `python/gpusonar/_gpusonar*.so`), and `gpusonar.config.config_dir()` lookup (`Path(__file__).resolve().parents[2] / "configs"`) was audited 1-for-1 against `CMakeLists.txt`, `libs/*/CMakeLists.txt`, `python/bindings/CMakeLists.txt`, and `python/gpusonar/config.py` (`confirmed`).
    - `Acoustics-Toolbox` commit `8b4682bd719d5d17f5a1c798039d6be8235e3859` (2025-10-08) NAR SHA-256 (`sha256-MuRERPZJDoB6BrUfJBquwIShv3ZPOBvaM0Xbk7Pvjco=`) was computed directly from the clean `git archive` tree of a local clone of the toolbox at that commit, and portable `gfortran -O3 -ffree-line-length-none -std=gnu -fallow-argument-mismatch` compilation was verified first-hand across all eight executables (`bellhop.exe`, `bellhop3d.exe`, `kraken.exe`, `krakenc.exe`, `bounce.exe`, `scooter.exe`, `field.exe`, `field3d.exe`) (`ours`).
    - `PyRAM` `1.3.0` universal wheel SHA-256 (`sha256-aJ0BbB0yTEkE7bMnJK+gAQAlOklK1yEH3JQux8flgBk=`) was verified directly from PyPI release metadata (`pypi.org/pypi/pyram/1.3.0/json`, `confirmed`).
    - Lexical, delimiter/interpolation balance, license-firewall, CMake-flag parity, and `tools/build_oracles.sh --portable` checks run in `tests/python/test_nix_flake.py` (`ours`; automatically upgrades to `nix-instantiate --parse` whenever Nix is on `PATH`).
  - **Hardware / store evaluation still `unconfirmed`:**
    - **`nix build` (and `nix flake lock`, `nix flake check`, `nix develop`) has never been run, anywhere.** Nothing in this
      document about what the flake builds or installs has been seen to work; it is what the files say they do.
    - First `nix flake lock` / `nix build` run on `x86_64-linux`, `aarch64-linux` (Jetson AGX Orin / Grace Hopper), and `aarch64-darwin` (Apple Silicon `M1`–`M4` Metal 3).

---

## Supported Systems & Flake Outputs

`flake.nix` depends **only** on `nixpkgs` (no external `flake-utils` input) and targets three architectures:

| System | Default `packages.<system>.default` Backend | Optional CUDA Output (`.#gpusonar-cuda`) |
| --- | --- | --- |
| `x86_64-linux` | OpenMP C++20 host + Python `gpusonar` (`SONAR_ENABLE_CUDA=OFF`, `SONAR_ENABLE_METAL=OFF`) | Yes (`SONAR_ENABLE_CUDA=ON`, `sm_80;86;87;89;90`) |
| `aarch64-linux` | OpenMP C++20 host + Python `gpusonar` (`SONAR_ENABLE_CUDA=OFF`, `SONAR_ENABLE_METAL=OFF`) | Yes (`SONAR_ENABLE_CUDA=ON`, Jetson Orin `sm_87`, Grace Hopper `sm_90`) |
| `aarch64-darwin` | Apple Metal 3 + `Accelerate` `vDSP` + `libomp` (`SONAR_ENABLE_METAL=ON`, `SONAR_ENABLE_CUDA=OFF`) | Not applicable (macOS) |

### Packages (`packages.<system>.*`)

| Attribute | Source File | License | Contents |
| --- | --- | --- | --- |
| `default` / `gpusonar` *(since sonar-8dq8)* | `flake.nix` `withBellhop` | as `gpusonar-core`, plus the GPL-3 programs of `acoustics-toolbox` beside it | `gpusonar-core` joined by symlinks (`symlinkJoin`) with `acoustics-toolbox`'s `bellhop.exe` and `bellhop3d.exe` in `bin/` and in `site-packages/gpusonar/_bin/`, where `find_bellhop` / `find_bellhop3d` look after the environment variables: the `eigenray` tiers run with no variable set. Aggregation of two derivations, nothing linked |
| `gpusonar-core` | `nix/gpusonar.nix` | **None declared: the project's licence is undecided** (no `LICENSE` file; owner's decision). Its dependencies are permissive (`BSD-3` / `MIT` / `Apache-2.0` / header-only `MPL-2.0`) | `$out/bin/sonar_live`, `$out/lib/libsonar_*.a`, `$out/include/sonar/`, `$out/share/gpusonar/configs`, and `$out/lib/python3.X/site-packages/gpusonar` (pure `.py` + `_gpusonar*.so`) |
| `gpusonar-cuda` / `gpusonar-cuda-core` *(Linux)* | `flake.nix` `withBellhop` / `nix/gpusonar.nix` | None declared for the project (undecided, as above) + NVIDIA CUDA redistributables (unfree) | Same layout compiled with `nvcc`, `libcufft`, `libcurand`, `libcublas` for `CMAKE_CUDA_ARCHITECTURES=80;86;87;89;90` |
| `ceres-bsd` | `nix/ceres-bsd.nix` | `BSD-3-Clause` | `ceres-solver` built strictly with `-DSUITESPARSE=OFF -DCXSPARSE=OFF -DEIGENSPARSE=ON -DLAPACK=ON` |
| `acoustics-toolbox` | `nix/acoustics-toolbox.nix` | `GPL-3.0-or-later` *(separate-process tools only)* | `$out/bin/{bellhop,bellhop3d,kraken,krakenc,bounce,scooter,field,field3d}.exe` pinned at `8b4682bd719d5d17f5a1c798039d6be8235e3859` |
| `pyram` | `nix/pyram.nix` | `BSD-3-Clause` *(test-only oracle)* | `PyRAM` `1.3.0` parabolic-equation solver (`numpy`, `scipy`, `numba`) |

The core derivation is built with `-DSONAR_BUILD_BELLHOP=OFF`, passed from `flake.nix` through `nix/gpusonar.nix`'s
`extraCmakeFlags` (that file must not name Bellhop: `test_nix_flake.py`'s GPL firewall). Without it the CMake build
would try to fetch the Acoustics Toolbox in the network-less sandbox and print its warning.

### Development shells and checks (since sonar-8dq8)

| Attribute | What it has |
| --- | --- |
| `devShells.default` | the core's build inputs, Python, and `acoustics-toolbox` on PATH with `GPUSONAR_BELLHOP` / `GPUSONAR_BELLHOP3D` set to its programs. An in-tree CMake build there needs no gfortran: with `GPUSONAR_BELLHOP` naming a program it builds none and says so in one status line |
| `devShells.core` | the former default: no GPL-3 program |
| `devShells.with-oracles` | as before: also KRAKEN and the rest, PyRAM, `GPUSONAR_KRAKEN_DIR` |
| `checks.default` | the default package's Python with no variable set and `GPUSONAR_REQUIRE_ORACLES=1`: asserts `find_bellhop()` / `find_bellhop3d()` return the joined `_bin` programs, then runs `test_bellhop_builtin.py`, `test_raytrace.py::test_arrival_times_against_bellhop` and `test_long_range.py` (minutes; chosen for build time, not the whole suite) |
| `checks.gpusonar-core` | the core package (its build runs its own `checkPhase`) |

---

## Quick Start Commands

Generate `flake.lock` once on a machine with Nix enabled (`experimental-features = nix-command flakes`):

```bash
nix flake lock
```

### 1. Build the Default Package (OpenMP on Linux, Metal 3 on Apple Silicon; with Bellhop)

```bash
nix build .#gpusonar             # .#gpusonar-core for the package without the GPL-3 programs
./result/bin/sonar_live --help
```

### 2. Development Shell (`nix develop`: with Bellhop; `nix develop .#core`: no copyleft tools)

```bash
nix develop
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSONAR_CERES_DIR="$SONAR_CERES_DIR" \
  -DSONAR_ALLOW_SUITESPARSE=OFF
cmake --build build -j2
ctest --test-dir build -E pytest --output-on-failure
```

### 3. Development Shell with External Acoustic Oracles (`Bellhop`, `Bellhop3D`, `KRAKEN`, `PyRAM`)

`devShells.<system>.with-oracles` places the separate-process `acoustics-toolbox` binaries on `PATH`, installs `pyram` `1.3.0` into the shell Python environment, and exports `GPUSONAR_BELLHOP`, `GPUSONAR_BELLHOP3D`, `GPUSONAR_KRAKEN_DIR`, and `SONAR_PORTABLE_ORACLES=1`:

```bash
nix develop .#with-oracles
GPUSONAR_REQUIRE_ORACLES=1 OMP_NUM_THREADS=1 \
  pytest tests/python/test_wave_oracles.py tests/python/test_ram_crosscheck.py -q -p no:cacheprovider
```

### 4. NVIDIA CUDA Build & Development Shell (`x86_64-linux` & `aarch64-linux`)

```bash
# Build CUDA-enabled C++ & Python package (A100 sm_80, A10G sm_86, Orin sm_87, L4 sm_89, Hopper sm_90)
nix build .#gpusonar-cuda

# Enter CUDA development shell
nix develop .#cuda
```

### 5. Portable Non-Nix Oracle Script (`tools/build_oracles.sh --portable`)

Outside Nix (for example inside multi-architecture container images or shared CI runners where `-march=native` would emit non-portable AVX-512 or Apple M2 instructions), pass `--portable` or set `SONAR_PORTABLE_ORACLES=1` (`NIX_BUILD_TOP` also activates this automatically):

```bash
tools/build_oracles.sh --portable /opt/acoustics-toolbox
```

---

## Platform-Specific Notes

### Apple Silicon (`aarch64-darwin` — Metal 3 + Accelerate)

- `nix/gpusonar.nix` configures `-DSONAR_ENABLE_METAL=ON -DSONAR_ENABLE_CUDA=OFF`, links `llvmPackages.openmp` (`-DOpenMP_ROOT=${llvmPackages.openmp}`), and pulls `Metal`, `Foundation`, and `Accelerate` frameworks (`docs/METAL.md`).
- **macOS Nix sandbox & GPU access:** Apple's `sandbox-exec` profile used during pure `nix build` on macOS restricts IOKit user-client connections to the physical GPU on some macOS configurations. `test_metal` and `test_metal_backend.py` check `metal_available()` and still verify `ds_float` 48-bit precision and MSL shader structure when hardware device creation is sandboxed; run `ctest --test-dir build -R Metal` inside `nix develop` to execute full hardware Metal compute parity against `Backend::Host`.

### ARM64 Linux (`aarch64-linux` — Jetson AGX Orin & Grace Hopper)

- `CMAKE_CUDA_ARCHITECTURES` includes `87` (Jetson AGX Orin / Orin NX Ampere iGPU) and `90` (NVIDIA Grace Hopper GH200) alongside `80`, `86`, and `89`.
- **Host kernel driver (`libcuda.so.1`):** Pure Nix store binaries link against `libcudart`, `libcufft`, `libcurand`, and `libcublas` from `nixpkgs`, while the user-mode driver library `libcuda.so.1` is supplied at runtime by the host OS (NixOS `hardware.nvidia.package`, `nvidia-container-toolkit` `/run/opengl-driver/lib`, or `nixGL` on Ubuntu/JetPack hosts).

---

## License Firewalls & Why Holoscan Is Excluded from Pure Derivations

1. **SuiteSparse firewall (`nix/ceres-bsd.nix`):**
   Standard Linux/nixpkgs `ceres-solver` builds link GPL-2.0+ `SuiteSparse` (`CHOLMOD/Supernodal`, `SPQR`). `nix/ceres-bsd.nix` overrides `ceres-solver` with explicit SuiteSparse-free `buildInputs` and `-DSUITESPARSE=OFF -DCXSPARSE=OFF -DEIGENSPARSE=ON -DLAPACK=ON`, while `nix/gpusonar.nix` passes `-DSONAR_ALLOW_SUITESPARSE=OFF` (`docs/OPEN_SOURCE.md` Sec. 3.8).
2. **GPL-3.0+ oracle firewall (`nix/acoustics-toolbox.nix`):**
   `acoustics-toolbox` (`meta.license = lib.licenses.gpl3Plus`) is **never** passed to `nix/gpusonar.nix` and never enters the closure of `packages.<system>.gpusonar-core` or `gpusonar-cuda-core`. Since sonar-8dq8 (the owner: "we need nix to build all the things") it IS in the closure of `packages.<system>.default` / `gpusonar` / `gpusonar-cuda` and of `devShells.<system>.default`, as separate executables joined beside the core package by symlinks, never linked or copied into it. Whoever passes the default package on passes GPL-3 programs on and owes their source (`docs/OPEN_SOURCE.md` 3.18); `gpusonar-core` is the output without them.
3. **Why NVIDIA Holoscan stays outside the pure Nix derivation (`-DSONAR_BUILD_HOLOSCAN=OFF`):**
   As documented in `docs/OPEN_SOURCE.md` Sec. 3.1, Holoscan SDK (4.6 on CUDA 12 / 5.0 breaking redesign on CUDA 13) and Holoscan Sensor Bridge ship binary/apt/wheel artifacts tied to specific Ubuntu glibc versions, CMake `>= 3.30` / `>= 4.0`, and L4T/JetPack kernel-bypass NIC drivers, and are unavailable on `aarch64-darwin`. Keeping `-DSONAR_BUILD_HOLOSCAN=OFF` is meant to let `flake.nix` build from source on all three target architectures (never run: see the top of this document); Holoscan C++ and Sensor Bridge workflows continue to run through `GPUSONAR_HOLOSCAN_CPP=1` / `GPUSONAR_HSB=1 tools/gpu_job.sh`.
