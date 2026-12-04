{
  description = "gpusonar — reproducible multi-architecture (x86_64-linux, aarch64-linux, aarch64-darwin Metal 3) sonar suite and portable acoustic test oracles";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];

      forAllSystems = nixpkgs.lib.genAttrs systems;

      # Clean source filter excluding local build directories, git worktrees, caches, and issue DBs.
      cleanSrc = nixpkgs.lib.cleanSourceWith {
        src = self;
        filter = path: type:
          let
            rel = nixpkgs.lib.removePrefix (toString self + "/") (toString path);
            base = baseNameOf (toString path);
          in
          !(
            base == ".git"
            || base == ".beads"
            || base == ".claude"
            || base == "build"
            || base == "result"
            || base == "__pycache__"
            # Programs a local CMake build copied beside the Python package (git-ignored, GPL-3): never in a source.
            || base == "_bin"
            || base == ".pytest_cache"
            || nixpkgs.lib.hasPrefix "build" rel
            || nixpkgs.lib.hasPrefix ".claude/" rel
            || nixpkgs.lib.hasPrefix ".beads/" rel
          );
      };

      perSystem = system:
        let
          pkgs = import nixpkgs { inherit system; };
          inherit (pkgs) lib;
          inherit (pkgs.stdenv.hostPlatform) isLinux;

          # Pure BSD-3 Ceres Solver (`-DSUITESPARSE=OFF -DCXSPARSE=OFF`) for motion estimation.
          ceresBsd = pkgs.callPackage ./nix/ceres-bsd.nix { };

          # Separate-process GPL-3.0+ Acoustics Toolbox binaries (NEVER linked into `gpusonar`).
          acousticsToolbox = pkgs.callPackage ./nix/acoustics-toolbox.nix { };

          # Test-only BSD-3 PyRAM 1.3.0 parabolic-equation oracle (`tests/python` only).
          pyram = pkgs.python3Packages.callPackage ./nix/pyram.nix { };

          # The core derivation never builds, fetches or links the GPL-3 propagation programs: the CMake option that
          # would fetch the Acoustics Toolbox at build time (cmake/BellhopProgram.cmake, sonar-vuey) is switched off
          # here, so the network-less sandbox neither tries nor warns. The programs come from `acousticsToolbox`
          # below, a separate derivation, joined to the core only in the default outputs (sonar-8dq8).
          coreCmakeFlags = [ "-DSONAR_BUILD_BELLHOP=OFF" ];

          # Default pure OpenMP (Linux) or Apple Metal 3 + Accelerate (aarch64-darwin) build, without Bellhop.
          gpusonarCore = pkgs.callPackage ./nix/gpusonar.nix {
            inherit ceresBsd;
            src = cleanSrc;
            enableCuda = false;
            apple-sdk = pkgs.apple-sdk or null;
            darwin = pkgs.darwin or null;
            cudaPackages = null;
            extraCmakeFlags = coreCmakeFlags;
          };

          # The default outputs (sonar-8dq8; the owner: "we need nix to build all the things"): the core package,
          # unchanged underneath, joined with symlinks to the separate `acousticsToolbox` derivation's Bellhop and
          # Bellhop3D. They land in `site-packages/gpusonar/_bin`, where `find_bellhop` / `find_bellhop3d` look after the
          # environment variables (python/gpusonar/sim/bellhop.py, BUILTIN_DIR), and in `bin/` for PATH. Aggregation of
          # two derivations, not linking: the programs still run as separate processes (docs/OPEN_SOURCE.md 3.18).
          withBellhop = core: pkgs.symlinkJoin {
            name = "${core.name}-with-bellhop";
            paths = [ core ];
            postBuild = ''
              site="$out/${pkgs.python3Packages.python.sitePackages}/gpusonar"
              mkdir -p "$site/_bin" "$out/bin"
              for exe in bellhop.exe bellhop3d.exe; do
                ln -s "${acousticsToolbox}/bin/$exe" "$site/_bin/$exe"
                ln -s "${acousticsToolbox}/bin/$exe" "$out/bin/$exe"
              done
            '';
            passthru = {
              inherit core acousticsToolbox;
            };
            meta = core.meta // {
              description = core.meta.description + ", with the separate GPL-3 Bellhop and Bellhop3D programs beside it";
              mainProgram = "sonar_live";
            };
          };

          gpusonar = withBellhop gpusonarCore;

          # Lazy CUDA package set on `x86_64-linux` and `aarch64-linux` (Jetson Orin / Grace Hopper).
          # Evaluated ONLY when `.#gpusonar-cuda` or `devShells.<system>.cuda` is requested, keeping
          # default builds 100% free of unfree NVIDIA redistributables.
          pkgsCuda = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
            };
          };

          ceresBsdCuda = pkgsCuda.callPackage ./nix/ceres-bsd.nix { };

          gpusonarCudaCore = pkgsCuda.callPackage ./nix/gpusonar.nix {
            ceresBsd = ceresBsdCuda;
            src = cleanSrc;
            enableCuda = true;
            cudaPackages = pkgsCuda.cudaPackages;
            apple-sdk = null;
            darwin = null;
            extraCmakeFlags = coreCmakeFlags;
          };

          gpusonarCuda = withBellhop gpusonarCudaCore;

          basePythonEnv = pkgs.python3.withPackages (ps: with ps; [
            numpy
            scipy
            h5py
            pyyaml
            matplotlib
            pybind11
            pytest
          ]);

          oraclePythonEnv = pkgs.python3.withPackages (ps: with ps; [
            numpy
            scipy
            h5py
            pyyaml
            matplotlib
            pybind11
            pytest
            pyram
          ]);

          # The eigenray check (sonar-8dq8): the default package's Python, no environment variable, and oracle skips
          # turned into failures, so the tests below must find the joined Bellhop (`_bin`) and run it. A few minutes.
          eigenrayCheck = pkgs.runCommand "gpusonar-eigenray-check" {
            nativeBuildInputs = [ basePythonEnv ];
          } ''
            cp -r ${cleanSrc} src
            chmod -R u+w src
            cd src
            export HOME="$TMPDIR" OMP_NUM_THREADS=1 GPUSONAR_REQUIRE_ORACLES=1
            export PYTHONPATH="${gpusonar}/${pkgs.python3Packages.python.sitePackages}"
            unset GPUSONAR_BELLHOP GPUSONAR_BELLHOP3D
            python -c 'from gpusonar.sim.bellhop import find_bellhop; from gpusonar.sim.bellhop3d import find_bellhop3d; b, b3 = find_bellhop(), find_bellhop3d(); print(b, b3); assert b and "/_bin/" in b and b3 and "/_bin/" in b3'
            python -m pytest -q -p no:cacheprovider \
              tests/python/test_bellhop_builtin.py \
              tests/python/test_raytrace.py::test_arrival_times_against_bellhop \
              tests/python/test_long_range.py
            touch "$out"
          '';
        in
        {
          packages = {
            # Bellhop included (the core joined with the separate `acoustics-toolbox` programs).
            default = gpusonar;
            inherit gpusonar;
            # Bellhop-free: for anyone who must pass the package on without GPL-3 programs.
            gpusonar-core = gpusonarCore;
            ceres-bsd = ceresBsd;
            acoustics-toolbox = acousticsToolbox;
            inherit pyram;
          } // lib.optionalAttrs isLinux {
            gpusonar-cuda = gpusonarCuda;
            gpusonar-cuda-core = gpusonarCudaCore;
          };

          checks = {
            # The default check runs Bellhop (oracle skips fail); the core package's build runs its own checkPhase.
            default = eigenrayCheck;
            gpusonar-core = gpusonarCore;
          };

          devShells = {
            # Development shell with Bellhop (sonar-8dq8): the separate `acoustics-toolbox` programs on PATH and named
            # by GPUSONAR_BELLHOP / GPUSONAR_BELLHOP3D, so the `eigenray` tiers run and their tests do not skip. The
            # in-tree CMake build then needs no gfortran: with GPUSONAR_BELLHOP naming a program it builds none and
            # stays quiet (cmake/BellhopProgram.cmake).
            default = pkgs.mkShell {
              name = "gpusonar-dev";
              inputsFrom = [ gpusonarCore ];
              packages = [
                basePythonEnv
                acousticsToolbox
              ];
              shellHook = ''
                export OMP_NUM_THREADS="''${OMP_NUM_THREADS:-1}"
                export SONAR_CERES_DIR="${ceresBsd}"
                export GPUSONAR_BELLHOP="${acousticsToolbox}/bin/bellhop.exe"
                export GPUSONAR_BELLHOP3D="${acousticsToolbox}/bin/bellhop3d.exe"
                if [ -d "$PWD/python/gpusonar" ]; then
                  export PYTHONPATH="$PWD/python''${PYTHONPATH:+:$PYTHONPATH}"
                fi
              '';
            };

            # Pure permissive C++20 + Python development shell (no GPL tools on PATH; the former default).
            core = pkgs.mkShell {
              name = "gpusonar-core-dev";
              inputsFrom = [ gpusonarCore ];
              packages = [
                basePythonEnv
              ];
              shellHook = ''
                export OMP_NUM_THREADS="''${OMP_NUM_THREADS:-1}"
                export SONAR_CERES_DIR="${ceresBsd}"
                if [ -d "$PWD/python/gpusonar" ]; then
                  export PYTHONPATH="$PWD/python''${PYTHONPATH:+:$PYTHONPATH}"
                fi
              '';
            };

            # Development shell adding separate-process Acoustics Toolbox binaries + test-only PyRAM.
            with-oracles = pkgs.mkShell {
              name = "gpusonar-with-oracles";
              inputsFrom = [ gpusonarCore ];
              packages = [
                oraclePythonEnv
                acousticsToolbox
              ];
              shellHook = ''
                export OMP_NUM_THREADS="''${OMP_NUM_THREADS:-1}"
                export SONAR_CERES_DIR="${ceresBsd}"
                export SONAR_PORTABLE_ORACLES=1
                export GPUSONAR_BELLHOP="${acousticsToolbox}/bin/bellhop.exe"
                export GPUSONAR_BELLHOP3D="${acousticsToolbox}/bin/bellhop3d.exe"
                export GPUSONAR_KRAKEN_DIR="${acousticsToolbox}/bin"
                if [ -d "$PWD/python/gpusonar" ]; then
                  export PYTHONPATH="$PWD/python''${PYTHONPATH:+:$PYTHONPATH}"
                fi
              '';
            };
          } // lib.optionalAttrs isLinux {
            # NVIDIA CUDA development shell (`x86_64-linux` workstations/servers & `aarch64-linux` Jetson Orin / Grace Hopper).
            cuda = pkgsCuda.mkShell {
              name = "gpusonar-cuda-dev";
              inputsFrom = [ gpusonarCudaCore ];
              packages = [
                (pkgsCuda.python3.withPackages (ps: with ps; [
                  numpy
                  scipy
                  h5py
                  pyyaml
                  matplotlib
                  pybind11
                  pytest
                ]))
              ];
              shellHook = ''
                export OMP_NUM_THREADS="''${OMP_NUM_THREADS:-1}"
                export SONAR_CERES_DIR="${ceresBsdCuda}"
                export CUDA_PATH="${pkgsCuda.cudaPackages.cudatoolkit}"
                if [ -d "$PWD/python/gpusonar" ]; then
                  export PYTHONPATH="$PWD/python''${PYTHONPATH:+:$PYTHONPATH}"
                fi
              '';
            };
          };
        };
    in
    {
      packages = forAllSystems (system: (perSystem system).packages);
      devShells = forAllSystems (system: (perSystem system).devShells);
      checks = forAllSystems (system: (perSystem system).checks);
    };
}
