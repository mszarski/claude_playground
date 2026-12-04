#!/usr/bin/env bash
# The simulator's stage timers on the long-range scenes and a few others, host and device (sonar-0kor), for the GPU job.
#
# Usage: tools/sim_speed_runs.sh <out-dir>     run by tools/gpu_job.sh (GPUSONAR_JOB=simtiming) after its CUDA build
#                                              (with GPUSONAR_ORACLES=1 for Bellhop), from the root of a built checkout
# Each run is tools/sim_stage_timing.py (the table, per-ping record digests, a JSON in <out-dir>), with the GPU's
# utilisation sampled once a second by nvidia-smi during the run (mean, and the share of seconds at 50 % or more).
#   GPUSONAR_SIMTIMING_RUNS   the runs, ";"-separated, each "label|backend|scene|pings|extra arguments[|main]" (a last
#                             field "main": in this tree only, not in GPUSONAR_SIMTIMING_TREES; default: the
#                             package's set: popoto_12km_3row 2 and 6 pings, popoto_12km 4, the 3-row scene with the
#                             120-channel sonar 2, popoto_12km_deep 4, fls_120k_transit 3, minefield_sas 2 on cuda;
#                             popoto_12km_3row 2, popoto_12km 2, popoto_12km_deep 2, fls_120k_transit 3, minefield_sas 2
#                             on host)
#   GPUSONAR_SIMTIMING_TREES  other trees to run the same set in, ";"-separated "label:path" (each with python/gpusonar;
#                             the built module is copied into it): a before/after in one job on one machine
#   GPUSONAR_SIMTIMING_LIMIT  seconds one run may take (default 3000)
#   GPUSONAR_SIMTIMING_PYTEST test files to run first with pytest (space separated; e.g. the package's equality tests
#                             on this machine's CPU and device)
case "${1:-}" in -h|--help|"") sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "$0"; exit 0;; -*) echo "out-dir must not look like an option" >&2; exit 2;; esac
set -u
OUT=$1
mkdir -p "$OUT"
DEFAULT="3row_2|cuda|popoto_12km_3row|2|--check-off;3row_6|cuda|popoto_12km_3row|6|;1row_4|cuda|popoto_12km|4|;3x40_2|cuda|popoto_12km_3row|2|--set sonar=popoto_long_range_3x40;deep_4|cuda|popoto_12km_deep|4|;fls_3|cuda|fls_120k_transit|3|--check-off;sas_2|cuda|minefield_sas|2|;3row_2_host|host|popoto_12km_3row|2|;1row_2_host|host|popoto_12km|2|;deep_2_host|host|popoto_12km_deep|2|;fls_3_host|host|fls_120k_transit|3|--check-off;sas_2_host|host|minefield_sas|2|"
RUNS=${GPUSONAR_SIMTIMING_RUNS:-$DEFAULT}
LIMIT=${GPUSONAR_SIMTIMING_LIMIT:-3000}
MODULE=$(ls python/gpusonar/_gpusonar*.so | head -1)
TREES="main:$PWD"
[ -n "${GPUSONAR_SIMTIMING_TREES:-}" ] && TREES="$TREES;$GPUSONAR_SIMTIMING_TREES"
status=0
if [ -n "${GPUSONAR_SIMTIMING_PYTEST:-}" ]; then
  echo "=== pytest ${GPUSONAR_SIMTIMING_PYTEST} ==="
  # shellcheck disable=SC2086
  PYTHONPATH=python python3 -m pytest -q -rs -p no:cacheprovider $GPUSONAR_SIMTIMING_PYTEST 2>&1 | tail -40 || status=1
fi
IFS=';' read -ra run_list <<< "$RUNS"
IFS=';' read -ra tree_list <<< "$TREES"
for run in "${run_list[@]}"; do
  IFS='|' read -r label backend scene pings extra only <<< "$run"
  for tree in "${tree_list[@]}"; do
    tlabel=${tree%%:*}; tpath=${tree#*:}
    [ "${only:-}" = "main" ] && [ "$tpath" != "$PWD" ] && continue
    [ "$tpath" = "$PWD" ] || cp -f "$MODULE" "$tpath/python/gpusonar/"
    name="${label}_${tlabel}"
    echo "=== SIMTIMING $name: $backend $scene $pings $extra ($(git -C "$tpath" log -1 --format=%h 2>/dev/null || echo "$tlabel")) ==="
    smi=""
    if command -v nvidia-smi > /dev/null; then
      nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 1 > "$OUT/$name.gpu" 2>/dev/null &
      smi=$!
    fi
    # shellcheck disable=SC2086
    (cd "$tpath" && PYTHONPATH=python timeout "$LIMIT" python3 tools/sim_stage_timing.py --scene "$scene" --pings "$pings" \
        --sim-backend "$backend" --digest --json "$OUT/$name.json" $extra) > "$OUT/$name.log" 2>&1 || { status=1; echo "RUN FAILED $name"; }
    [ -n "$smi" ] && kill "$smi" 2>/dev/null
    grep -av "^STAGE_TIMING" "$OUT/$name.log" | grep -avE "warn|^\s*$" | cut -c1-200
    grep -a "^STAGE_TIMING" "$OUT/$name.log" || true
    [ -f "$OUT/$name.gpu" ] && awk '{u+=$1; if($1>=50)b++; n++} END{if(n)printf "GPU_UTIL %s: mean %.0f %%, share of seconds at >=50 %%: %.0f %%, samples %d\n", L, u/n, 100*b/n, n}' L="$name" "$OUT/$name.gpu"
  done
done
exit "$status"
