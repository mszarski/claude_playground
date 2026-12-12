#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python cache.py
sed -e 's/"allwater.bin"/"..\/allwater.bin"/' -e 's/{10,10},{20,20}/{10,10}/' ../coarse24.cpp > dense.cpp
bash build.sh -iquote "$PWD/include" dense.cpp raytrace.cpp -o cached
./cached > cached.log
