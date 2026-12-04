# Core `gpusonar` C++20 / CUDA / Apple Metal 3 + Python (`pybind11`) derivation.
#
# License hygiene (`AGENTS.md`, `docs/OPEN_SOURCE.md`):
# - Links ONLY permissive / file-level-copyleft libraries: HDF5, Eigen3 (MPL-2.0 header-only),
#   `ceresBsd` (BSD-3-Clause with `-DSUITESPARSE=OFF -DCXSPARSE=OFF`), OpenMP, GoogleTest (BSD-3),
#   pybind11 (BSD-3), and platform GPU SDKs (Apple Metal/Accelerate on `aarch64-darwin` or
#   optional NVIDIA CUDA Toolkit when `enableCuda = true` on `x86_64-linux` / `aarch64-linux`).
# - Enforces `-DSONAR_ALLOW_SUITESPARSE=OFF` and `-DSONAR_BUILD_HOLOSCAN=OFF`.
# - External GPL propagation oracles are NEVER in `buildInputs` or linked here.
{ lib
, stdenv
, cmake
, ninja
, pkg-config
, hdf5
, eigen
, gtest
, llvmPackages
, ceresBsd
, python3Packages
, apple-sdk ? null
, darwin ? null
, cudaPackages ? null
, enableCuda ? false
, runTests ? true
, src ? ../.
  # CMake flags the caller adds (flake.nix passes the switch that turns off the build's own fetch of the
  # separate propagation programs: the sandbox has no network, and the flake provides those programs as their
  # own derivation). Empty by default.
, extraCmakeFlags ? [ ]
}:

assert enableCuda -> (stdenv.hostPlatform.isLinux && cudaPackages != null);

let
  inherit (stdenv.hostPlatform) isDarwin isLinux;

  # Compatible across both modern `nixpkgs` (`pkgs.apple-sdk` in Darwin `stdenv`, 24.11+)
  # and legacy `darwin.apple_sdk.frameworks` package sets.
  darwinFrameworks =
    if !isDarwin then
      [ ]
    else if apple-sdk != null then
      [ apple-sdk ]
    else if (darwin != null && darwin ? apple_sdk) then
      (with darwin.apple_sdk.frameworks; [
        Metal
        Foundation
        Accelerate
      ])
    else
      [ ];

  # Clang `stdenv` (default on `aarch64-darwin`, optional on Linux) needs `llvmPackages.openmp`;
  # GCC `stdenv` on Linux already ships `libgomp`.
  openmpInputs = lib.optionals stdenv.cc.isClang [
    llvmPackages.openmp
  ];

  cudaNativeInputs = lib.optionals enableCuda (
    lib.optional (cudaPackages ? cuda_nvcc) cudaPackages.cuda_nvcc
    ++ lib.optional (!(cudaPackages ? cuda_nvcc) && (cudaPackages ? cudatoolkit)) cudaPackages.cudatoolkit
  );

  cudaBuildInputs = lib.optionals enableCuda (
    lib.optional (cudaPackages ? cuda_cudart) cudaPackages.cuda_cudart
    ++ lib.optional (cudaPackages ? cuda_cccl) cudaPackages.cuda_cccl
    ++ lib.optional (cudaPackages ? libcufft) cudaPackages.libcufft
    ++ lib.optional (cudaPackages ? libcurand) cudaPackages.libcurand
    ++ lib.optional (cudaPackages ? libcublas) cudaPackages.libcublas
    ++ lib.optional (cudaPackages ? cudatoolkit) cudaPackages.cudatoolkit
  );

  pythonRuntimeDeps = with python3Packages; [
    numpy
    scipy
    h5py
    pyyaml
    matplotlib
  ];
in
stdenv.mkDerivation {
  pname = if enableCuda then "gpusonar-cuda" else "gpusonar";
  version = "0.1.0";

  inherit src;

  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
    python3Packages.python
    python3Packages.pybind11
  ] ++ cudaNativeInputs;

  buildInputs = [
    hdf5
    eigen
    ceresBsd
  ]
  ++ lib.optionals runTests [ gtest ]
  ++ openmpInputs
  ++ darwinFrameworks
  ++ cudaBuildInputs;

  propagatedBuildInputs = pythonRuntimeDeps;

  nativeCheckInputs = lib.optionals runTests [
    python3Packages.pytest
  ];

  # Every flag below matches `CMakeLists.txt` 1-for-1:
  # - `SONAR_CERES_DIR` (`CMakeLists.txt` line 130) expects the install prefix of SuiteSparse-free
  #   Ceres (`find_package(Ceres QUIET CONFIG PATHS "${SONAR_CERES_DIR}" NO_DEFAULT_PATH)`).
  # - `CMAKE_CUDA_ARCHITECTURES=80;86;87;89;90` covers Ampere (`A100` `sm_80`, `A10G` `sm_86`),
  #   Jetson AGX Orin (`aarch64-linux` `sm_87`), Ada (`L4` `sm_89`), and Hopper / Grace Hopper (`sm_90`).
  cmakeFlags = [
    "-DCMAKE_BUILD_TYPE=Release"
    "-DSONAR_BUILD_PYTHON=ON"
    "-DSONAR_BUILD_HOLOSCAN=OFF"
    "-DSONAR_ALLOW_SUITESPARSE=OFF"
    "-DSONAR_CERES_DIR=${ceresBsd}"
    "-DSONAR_BUILD_TESTS=${if runTests then "ON" else "OFF"}"
    "-DPython3_EXECUTABLE=${python3Packages.python.interpreter}"
  ]
  ++ lib.optionals isDarwin [
    "-DSONAR_ENABLE_METAL=ON"
    "-DSONAR_ENABLE_CUDA=OFF"
    "-DOpenMP_ROOT=${llvmPackages.openmp}"
  ]
  ++ lib.optionals (isLinux && !enableCuda) [
    "-DSONAR_ENABLE_CUDA=OFF"
    "-DSONAR_ENABLE_METAL=OFF"
  ]
  ++ lib.optionals (isLinux && enableCuda) [
    "-DSONAR_ENABLE_CUDA=ON"
    "-DSONAR_ENABLE_METAL=OFF"
    "-DCMAKE_CUDA_ARCHITECTURES=80;86;87;89;90"
  ]
  ++ extraCmakeFlags;

  # Pure Linux Nix build sandboxes do not expose `/dev/nvidia*` host driver nodes; run build-time
  # C++ GoogleTest + fast Python smoke checks on host/Metal builds, and run full CUDA/pytest suites
  # via `nix develop .#cuda` or `nix develop .#with-oracles`.
  doCheck = runTests && (!enableCuda);

  checkPhase = ''
    runHook preCheck
    export OMP_NUM_THREADS=1
    ctest --output-on-failure -E '^pytest$'
    PYTHONPATH="../python''${PYTHONPATH:+:$PYTHONPATH}" \
      ${python3Packages.python.interpreter} -m pytest \
      ../tests/python/test_yaml_numbers.py \
      ../tests/python/test_metal_backend.py \
      ../tests/python/test_nix_flake.py \
      -q -p no:cacheprovider
    runHook postCheck
  '';

  # `CMakeLists.txt` defines in-tree build outputs (`bin/sonar_live`, `libs/*/libsonar_*.a`,
  # and `python/gpusonar/_gpusonar*.so`) without `install(...)` rules. Install binaries,
  # libraries, public headers, shipped YAML configs, and the complete `gpusonar` Python package.
  installPhase = ''
    runHook preInstall

    mkdir -p "$out/bin" "$out/lib" "$out/include" "$out/share/gpusonar"
    install -Dm755 bin/sonar_live "$out/bin/sonar_live"

    find libs -maxdepth 2 \( -name 'libsonar_*.a' -o -name 'libsonar_*.so*' -o -name 'libsonar_*.dylib' \) \
      -exec cp -P {} "$out/lib/" \;

    for inc in ../libs/*/include/sonar; do
      if [ -d "$inc" ]; then
        cp -r "$inc" "$out/include/"
      fi
    done

    cp -r ../configs "$out/share/gpusonar/configs"

    siteDir="$out/${python3Packages.python.sitePackages}"
    mkdir -p "$siteDir"
    cp -r ../python/gpusonar "$siteDir/gpusonar"
    find "$siteDir/gpusonar" -name '__pycache__' -type d -exec rm -rf {} +

    # `gpusonar.config.config_dir()` resolves `Path(__file__).resolve().parents[2] / "configs"`
    # when `GPUSONAR_CONFIG_DIR` is unset (`$out/lib/pythonX.Y/configs`). Symlinking `configs`
    # there allows installed Python imports to locate all shipped sonars/scenarios automatically.
    ln -s "$out/share/gpusonar/configs" "$siteDir/../configs"

    runHook postInstall
  '';

  pythonImportsCheck = [ "gpusonar" ];

  meta = with lib; {
    description = "Multi-backend (OpenMP, NVIDIA CUDA, Apple Silicon Metal 3) sonar simulation, imaging, and live detection suite";
    # No `license` here on purpose: the project's own licence is undecided (the owner has not chosen one; there is
    # no LICENSE file at the repository root). The licences listed here before 2026-12-03, [ bsd3 mit asl20 mpl20 ],
    # are licences of dependencies and vendored files (for example pybind11, GoogleTest, Ceres and pocketfft:
    # BSD-3; Eigen: MPL-2.0), not of this project (docs/OPEN_SOURCE.md 3.16, docs/NIX.md).
    # tests/python/test_nix_flake.py asks for a matching `license` once a LICENSE file exists.
    mainProgram = "sonar_live";
    platforms =
      if enableCuda then [
        "x86_64-linux"
        "aarch64-linux"
      ] else [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
  };
}
