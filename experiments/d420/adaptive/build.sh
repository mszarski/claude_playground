#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
f=(-O3 -DNDEBUG -std=c++20 -fPIC -fopenmp -DSONAR_HAVE_CUDA=0 -I../perf-build/libs/live -I../../d420-perf/libs/live/src -isystem ../deps/usr/include/eigen3)
for h in ../../d420-perf/libs/*/include; do f+=("-I$h"); done
g++ "${f[@]}" "$@" -Wl,--start-group ../perf-build/libs/*/*.a -Wl,--end-group
