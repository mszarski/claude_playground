#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
while [ "$(wc -l < depth.log)" -lt 24 ]; do sleep 5; done
bash run-cache.sh
../host/bin/python summarize.py depth.log cached.log
