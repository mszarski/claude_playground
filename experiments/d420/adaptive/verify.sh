#!/bin/bash
set -euo pipefail
while kill -0 70794 2>/dev/null; do sleep 5; done
bash build.sh check_dp.cpp -o check_dp
./check_dp
bash synthetic.sh
