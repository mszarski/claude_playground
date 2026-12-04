#!/usr/bin/env bash
# Build the external propagation programs (Acoustics Toolbox: Bellhop, Bellhop3D, KRAKEN, KRAKENC, BOUNCE,
# FIELD, SCOOTER) for the eigenray tier and the wave-oracle cross-check tests. CPU only; needs gfortran and make.
# They are GPL-3 and are run as separate programs: nothing is linked into this suite.
# The clone is pinned to commit 8b4682b (2025-10-08), the one the oracle tests' margins were measured
# against (docs/OPEN_SOURCE.md), not the moving HEAD.
#
# Usage: tools/build_oracles.sh [--portable] [--bhc] <out-dir>
#   --portable (or SONAR_PORTABLE_ORACLES=1, or non-empty NIX_BUILD_TOP): compile with portable
#     -O3 -ffree-line-length-none instead of -march=native (and drop -Bstatic) so Nix and multi-arch
#     builds are reproducible across x86_64-linux, aarch64-linux, and aarch64-darwin.
#   The last line printed is: export GPUSONAR_BELLHOP=<out-dir>/Bellhop/bellhop.exe GPUSONAR_KRAKEN_DIR=<out-dir>
#   with GPUSONAR_BELLHOP3D=<out-dir>/Bellhop/bellhop3d.exe added when Bellhop3D built. Bellhop, KRAKEN, KRAKENC,
#   BOUNCE, FIELD and SCOOTER are required (the script fails without them); a missing Bellhop3D only warns (its
#   tests then skip, or fail under GPUSONAR_REQUIRE_ORACLES=1: tests/python/oracle_gate.py).
#   --bhc (or SONAR_BHC_ORACLES=1; opt-in, sonar-249n): also clone github.com/A-New-BellHope/bellhopcuda (GPL-3) at
#     commit d28b217 into <out-dir>/bellhopcuda and build it with CMake and a C++17 compiler (no gfortran): the CPU
#     programs bellhopcxx, bellhopcxx2d, bellhopcxx3d, bellhopcxxnx2d always, and where nvcc and a GPU are present
#     (its CMake asks for the GPU's own architecture, `native`) the CUDA programs bellhopcuda, bellhopcuda2d,
#     bellhopcuda3d, bellhopcudanx2d too (-DBHC_ENABLE_CUDA=ON builds both). They land in <out-dir>/bellhopcuda/bin
#     and the last line gains GPUSONAR_BELLHOPCXX=<that>/bellhopcxx and, when built, GPUSONAR_BELLHOPCUDA=<that>/
#     bellhopcuda: the comparison tests' variables (tests/python/test_bellhop_programs_equal.py), not the simulator's
#     program, which stays GPUSONAR_BELLHOP (Fortran). A failed CUDA build only warns; a failed CPU build fails.
#     Default precision (double, BHC_USE_FLOATS=OFF). SONAR_BHC_JOBS sets the build's parallel jobs (default 2).
for _arg in "$@"; do
  case "$_arg" in -h|--help) sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "$0"; exit 0;; esac
done
set -euo pipefail
portable=0
bhc=0
[ "${SONAR_BHC_ORACLES:-0}" = "1" ] && bhc=1
if [ "${SONAR_PORTABLE_ORACLES:-0}" = "1" ] || [ -n "${NIX_BUILD_TOP:-}" ]; then
  portable=1
fi
out=""
for arg in "$@"; do
  case "$arg" in
    --portable) portable=1 ;;
    --bhc) bhc=1 ;;
    -*)
      echo "usage: $0 [--portable] [--bhc] <out-dir> (an option is not a directory; --help prints the header)" >&2; exit 2 ;;
    *)
      if [ -n "$out" ]; then
        echo "usage: $0 [--portable] [--bhc] <out-dir> (expected one <out-dir>; --help prints the header)" >&2; exit 2
      fi
      out="$arg" ;;
  esac
done
if [ -z "$out" ]; then
  echo "usage: $0 [--portable] [--bhc] <out-dir> (an option is not a directory; --help prints the header)" >&2; exit 2
fi
command -v gfortran > /dev/null || { echo "gfortran is not installed (apt-get install gfortran)" >&2; exit 1; }
rm -rf "$out"
commit=8b4682bd719d5d17f5a1c798039d6be8235e3859
git init -q "$out"
git -C "$out" fetch -q --depth 1 https://github.com/oalib-acoustics/Acoustics-Toolbox "$commit"
git -C "$out" checkout -q FETCH_HEAD
# The Makefile at that commit selects an Apple M2 CPU (-mcpu=apple-m2):
# default mode uses the host CPU (-march=native); --portable uses ISA-neutral -O3 -ffree-line-length-none.
if [ "$portable" -eq 1 ]; then
  sed -e 's/-mcpu=apple-m2 -Bstatic/-O3 -ffree-line-length-none/' \
      -e 's/-mcpu=apple-m2/-O3 -ffree-line-length-none/' \
      -e 's/ -O1 / /' \
      "$out/Makefile" > "$out/Makefile.tmp" && mv "$out/Makefile.tmp" "$out/Makefile"
else
  sed 's/-mcpu=apple-m2/-march=native/' "$out/Makefile" > "$out/Makefile.tmp" && mv "$out/Makefile.tmp" "$out/Makefile"
fi
(cd "$out" && make -k all > "$out/build.log" 2>&1 || true)
ls "$out/Bellhop/bellhop.exe" "$out/Kraken/kraken.exe" "$out/Kraken/krakenc.exe" \
   "$out/Kraken/bounce.exe" "$out/KrakenField/field.exe" "$out/Scooter/scooter.exe" > /dev/null
line="export GPUSONAR_BELLHOP=$out/Bellhop/bellhop.exe GPUSONAR_KRAKEN_DIR=$out"
if [ -x "$out/Bellhop/bellhop3d.exe" ]; then
  line="$line GPUSONAR_BELLHOP3D=$out/Bellhop/bellhop3d.exe"
else
  echo "warning: Bellhop3D did not build ($out/build.log); its oracle tests will skip" >&2
fi
if [ "$bhc" -eq 1 ]; then
  # bellhopcxx / bellhopcuda (GPL-3; separate programs, nothing linked or copied into this suite; docs/OPEN_SOURCE.md).
  command -v cmake > /dev/null || { echo "--bhc needs cmake" >&2; exit 1; }
  bhc_commit=d28b2173c51281905963ccd6612c36015da4b623
  bhc_dir="$out/bellhopcuda"
  git clone -q https://github.com/A-New-BellHope/bellhopcuda "$bhc_dir"
  git -C "$bhc_dir" checkout -q "$bhc_commit"
  git -C "$bhc_dir" submodule -q update --init --recursive
  cuda_flag=OFF
  if command -v nvcc > /dev/null && nvidia-smi -L > /dev/null 2>&1; then cuda_flag=ON; fi
  if ! { cmake -S "$bhc_dir" -B "$bhc_dir/build" -DCMAKE_BUILD_TYPE=Release -DBHC_ENABLE_CUDA=$cuda_flag \
           -DBHC_BUILD_EXAMPLES=OFF > "$bhc_dir/build.log" 2>&1 && \
         cmake --build "$bhc_dir/build" -j "${SONAR_BHC_JOBS:-2}" >> "$bhc_dir/build.log" 2>&1; }; then
    if [ "$cuda_flag" = "ON" ]; then
      echo "warning: the CUDA build of bellhopcuda failed ($bhc_dir/build.log); building the CPU programs only" >&2
      cuda_flag=OFF
      cmake -S "$bhc_dir" -B "$bhc_dir/build-cpu" -DCMAKE_BUILD_TYPE=Release -DBHC_ENABLE_CUDA=OFF \
            -DBHC_BUILD_EXAMPLES=OFF >> "$bhc_dir/build.log" 2>&1
      cmake --build "$bhc_dir/build-cpu" -j "${SONAR_BHC_JOBS:-2}" >> "$bhc_dir/build.log" 2>&1
    else
      echo "bellhopcxx did not build ($bhc_dir/build.log)" >&2; exit 1
    fi
  fi
  ls "$bhc_dir/bin/bellhopcxx" > /dev/null
  line="$line GPUSONAR_BELLHOPCXX=$bhc_dir/bin/bellhopcxx"
  if [ -x "$bhc_dir/bin/bellhopcuda" ]; then
    line="$line GPUSONAR_BELLHOPCUDA=$bhc_dir/bin/bellhopcuda"
  else
    echo "warning: bellhopcuda was not built (no nvcc or no GPU here, or its build failed): its tests will skip" >&2
  fi
fi
echo "$line"
