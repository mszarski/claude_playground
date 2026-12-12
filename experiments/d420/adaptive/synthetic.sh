#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
bash build.sh synthetic.cpp -o reference
bash build.sh -iquote "$PWD/include" synthetic.cpp raytrace.cpp -o changed
time ./reference > reference.log
time ./changed > changed.log
wc -l reference.log changed.log
cmp reference.log changed.log
