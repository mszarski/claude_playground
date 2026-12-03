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

          # Default pure OpenMP (Linux) or Apple Metal 3 + Accelerate (aarch64-darwin) build.
          gpusonar = pkgs.callPackage ./nix/gpusonar.nix {
            inherit ceresBsd;
            src = cleanSrc;
            enableCuda = false;
            apple-sdk = pkgs.apple-sdk or null;
            darwin = pkgs.darwin or null;
            cudaPackages = null;
          };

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

          gpusonarCuda = pkgsCuda.callPackage ./nix/gpusonar.nix {
            ceresBsd = ceresBsdCuda;
            src = cleanSrc;
            enableCuda = true;
            cudaPackages = pkgsCuda.cudaPackages;
            apple-sdk = null;
            darwin = null;
          };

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
        in
        {
          packages = {
            default = gpusonar;
            inherit gpusonar;
            ceres-bsd = ceresBsd;
            acoustics-toolbox = acousticsToolbox;
            inherit pyram;
          } // lib.optionalAttrs isLinux {
            gpusonar-cuda = gpusonarCuda;
          };

          devShells = {
            # Pure permissive C++20 + Python development shell (no GPL tools on PATH).
            default = pkgs.mkShell {
              name = "gpusonar-dev";
              inputsFrom = [ gpusonar ];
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
              inputsFrom = [ gpusonar ];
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
              inputsFrom = [ gpusonarCuda ];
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
    };
}
