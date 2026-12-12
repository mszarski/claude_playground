#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=${SRC:-/w/s}
build=${BUILD:-$src/build}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-24} OPENBLAS_NUM_THREADS=1
opts=()
for h in "$src"/libs/*/include; do opts+=("-I$h"); done
g++ -std=c++20 -O3 -DNDEBUG -fopenmp -DSONAR_HAVE_CUDA=0 "${opts[@]}" bench.cpp -Wl,--start-group "$build"/libs/*/*.a -Wl,--end-group -o bench
./bench "${INPUT:-/w/allwater.bin}" "${REPEATS:-2}" "${1:-full}"
