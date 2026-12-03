# BSD-3-Clause Ceres Solver derivation without GPL SuiteSparse or LGPL CXSparse.
#
# Why this override exists (`docs/OPEN_SOURCE.md` Sec. 1 & 3.8, `CMakeLists.txt` lines 122-143):
# Upstream Ceres Solver is BSD-3-Clause, but standard distro / nixpkgs builds link SuiteSparse
# (`CHOLMOD/Supernodal`, `SPQR`: GPL-2.0+) and CXSparse (LGPL-2.1+). `gpusonar`'s root CMakeLists.txt
# inspects `CERES_COMPILED_COMPONENTS` and refuses any Ceres built with SuiteSparse when
# `-DSONAR_ALLOW_SUITESPARSE=OFF` (the project default).
#
# Disabling `SUITESPARSE` and `CXSPARSE` while enabling `EIGENSPARSE` and `LAPACK` (with built-in
# BSD `MINIGLOG` so downstream `find_package(Ceres CONFIG)` needs no external glog/gflags closure)
# keeps the entire `gpusonar` motion-estimation dependency graph strictly permissive.
{ lib
, ceres-solver
, cmake
, ninja
, eigen
, blas
, lapack
}:

(ceres-solver.overrideAttrs (oldAttrs: {
  pname = "ceres-solver-bsd";

  nativeBuildInputs = [
    cmake
    ninja
  ];

  # Replace `buildInputs` / `propagatedBuildInputs` wholesale rather than appending so
  # `suitesparse`, `cxsparse`, and `metis` cannot remain in the Nix store closure across
  # any nixpkgs release.
  buildInputs = [
    eigen
    blas
    lapack
  ];

  propagatedBuildInputs = [
    eigen
    blas
    lapack
  ];

  cmakeFlags = [
    "-DSUITESPARSE=OFF"
    "-DCXSPARSE=OFF"
    "-DEIGENSPARSE=ON"
    "-DLAPACK=ON"
    "-DGFLAGS=OFF"
    "-DMINIGLOG=ON"
    "-DBUILD_TESTING=OFF"
    "-DBUILD_EXAMPLES=OFF"
    "-DBUILD_BENCHMARKS=OFF"
    "-DUSE_CUDA=OFF"
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
  ];

  # `BUILD_TESTING=OFF` omits Ceres's own unit test binaries (`doCheck = true` in stock nixpkgs).
  doCheck = false;

  meta = (oldAttrs.meta or { }) // {
    description = "Ceres Solver nonlinear least-squares library built strictly without SuiteSparse/CXSparse (BSD-3-Clause)";
    license = lib.licenses.bsd3;
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
      "aarch64-darwin"
    ];
  };
}))
