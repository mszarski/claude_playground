#!/usr/bin/env bash
# Build with the CUDA backend and run every test on a GPU machine.
# Written for a clean nvidia/cuda:*-devel-ubuntu24.04 container (for example a Hugging
# Face Job); on a provisioned host just run tools/test.sh.
#
# Usage: tools/gpu_job.sh [pytest args]  from a checkout; the default job (GPUSONAR_JOB unset or "tests") builds,
#                                        runs ctest and then pytest on tests/python with these args appended
#        GPUSONAR_TARBALL_REPO=<user>/<dataset> tools/gpu_job.sh    fetch gpusonar.tar.gz from that dataset first
#        SONAR_CMAKE_ARGS="..." tools/gpu_job.sh    extra arguments for the CMake configure step
#        GPUSONAR_ORACLES=1 tools/gpu_job.sh    also build Bellhop, Bellhop3D, KRAKEN (with SCOOTER and SPARC) and install the PE oracle PyRAM (the CMake build's own Bellhop, SONAR_BUILD_BELLHOP, is then off)
#                                               1.3.0 for the tests that need them, and set GPUSONAR_REQUIRE_ORACLES=1 so
#                                               that an oracle test that skips fails instead
#        GPUSONAR_BHC_ORACLES=1 tools/gpu_job.sh  (implies GPUSONAR_ORACLES=1; sonar-249n) also build bellhopcxx and
#                                               bellhopcuda (GPL-3, separate programs) at the pinned commit
#                                               (tools/build_oracles.sh --bhc), export GPUSONAR_BELLHOPCXX and
#                                               GPUSONAR_BELLHOPCUDA for tests/python/test_bellhop_programs_equal.py and set
#                                               GPUSONAR_REQUIRE_BHC=1 so that those tests fail instead of skipping; the
#                                               simulator's program stays GPUSONAR_BELLHOP (Fortran)
#        GPUSONAR_CERES=1 tools/gpu_job.sh      also build Ceres, so motion estimation is built and tested
#        GPUSONAR_HOLOSCAN_CPP=1 tools/gpu_job.sh  also install the Holoscan C++ package and build the C++ operators
#        GPUSONAR_NVUS=1 tools/gpu_job.sh       also build the ultrasound reference's native module (no SDK)
#        GPUSONAR_SHARD=I/N tools/gpu_job.sh    run shard I of N of the test files only (tools/test_shards.py), so the
#                                               suite can run as N jobs at once; the C++ suites run in shard 1; the
#                                               suite has passed when every shard has
#        GPUSONAR_ONLY="<test files>" tools/gpu_job.sh  after the build, run only these pytest files (space separated;
#                                               instead of the suite or a shard), with GPUSONAR_ONLY_ARGS appended (e.g. -s
#                                               to keep the tests' printed lines) and, when GPUSONAR_ONLY_CTEST names a ctest
#                                               regex, only those C++ suites first; for checking one package on the device
#        GPUSONAR_HSB=1 tools/gpu_job.sh        also build Holoscan Sensor Bridge 2.7.0 (emulator, Linux receiver, Python;
#                                               implies GPUSONAR_HOLOSCAN_CPP=1) for tests/python/test_hsb.py; where raw
#                                               sockets are refused it sets HSB_UDP_PATCH=1 HSB_EMULATOR_UDP_SOCKET=1 itself
# Other jobs (GPUSONAR_JOB=<mode>; each runs instead of the tests and exits with the tool's status):
#        GPUSONAR_JOB=benchmark tools/gpu_job.sh  run tools/benchmark.py --backend cuda (GPUSONAR_SCALE, default 2;
#                                               GPUSONAR_PIXEL, default 0.05 m; GPUSONAR_MODES, default sas,fls,flank);
#                                               output in the log only, nothing uploaded
#        GPUSONAR_JOB=gallery tools/gpu_job.sh  run tools/gallery.py --backend cuda --out /work/gallery (set GPUSONAR_ORACLES=1
#                                               and GPUSONAR_CERES=1 too; GPUSONAR_GALLERY_ARGS appended); uploaded to the
#                                               dataset folder GPUSONAR_UPLOAD_PATH, default gallery
#        GPUSONAR_JOB=elevbench tools/gpu_job.sh  run tools/popoto_elevation_bench.py --full-rate --backend cuda
#                                               (GPUSONAR_ELEVBENCH_ARGS appended); uploads docs/design/popoto_stage2.json
#                                               to GPUSONAR_UPLOAD_PATH, default elevbench
#        GPUSONAR_JOB=liveablate tools/gpu_job.sh  run tools/live_chain_ablation.py --backend cuda (issue sonar-y7a;
#                                               GPUSONAR_LIVEABLATE_ARGS appended); uploads live_chain_ablation.json to
#                                               GPUSONAR_UPLOAD_PATH, default liveablate
#        GPUSONAR_JOB=benchall tools/gpu_job.sh  run tools/gpu_benchmark_all.py: every stage with a CUDA backend, host
#                                               against CUDA (GPUSONAR_ORACLES=1 for the Bellhop scenarios; GPUSONAR_SCALE,
#                                               default 1; GPUSONAR_BENCHALL_ARGS e.g. "--only live,imaging --repeats 5";
#                                               GPUSONAR_BENCHALL_PYTEST="<-k expression>" runs those tests first;
#                                               GPUSONAR_UPLOAD_PATH: folder in the upload dataset, default benchall)
#        GPUSONAR_JOB=clseval tools/gpu_job.sh  run tools/classify_rules_eval.py --backend cuda (the opt-in classification
#                                               rules over several seeds; set GPUSONAR_ORACLES=1 for the Popoto scenes;
#                                               GPUSONAR_CLSEVAL_ARGS appended, e.g. "--seeds 10 --commit abc1234"); uploads
#                                               the JSON, the table and the captures to GPUSONAR_UPLOAD_PATH, default clseval
#        GPUSONAR_JOB=falsealarm tools/gpu_job.sh  run tools/detector_search_factor.py --at-default --backend cuda: the
#                                               detector's false detections at the default budget on noise-only pings
#                                               (issue sonar-ydi; GPUSONAR_FA_ARGS appended, e.g. "--maps long_range");
#                                               uploads at_default.json to GPUSONAR_UPLOAD_PATH, default falsealarm;
#                                               GPUSONAR_FA_RUNS (opt-in, sonar-cl0q): `|`-separated runs <name>:<arguments>,
#                                               one call each (GPUSONAR_FA_ARGS appended to every one), its JSON and log
#                                               under <name>/, uploaded after each run
#        GPUSONAR_JOB=doppler tools/gpu_job.sh  (with GPUSONAR_ORACLES=1: Bellhop for the eigenray scenes) the Doppler
#                                               measurements a CPU cannot finish (docs/tasks/DOPPLER.md D3.1, table 9.5):
#                                               tools/doppler_gpu_runs.sh /work/doppler, simulator and chain on the device;
#                                               GPUSONAR_DOPPLER_RUNS=tone,falsealarm,timing (default all), each under its own
#                                               limit; doppler_tone_eval.json, doppler_bank_at_default.json, timing_*.json and
#                                               the logs, uploaded after each sub-run to GPUSONAR_UPLOAD_PATH, default doppler
#                                               (bash tools/doppler_gpu_runs.sh --help lists its variables)
#        GPUSONAR_JOB=depthrange tools/gpu_job.sh  the depth estimate against range on the three-row face with the 2 s
#                                               hyperbolic baseline (tools/depth_range_sweep.py --backend cuda; docs/tasks/
#                                               DEPTH_RANGE.md): deep water at own depths 30 and 225 m and 100 m of water at
#                                               30 m, 1.7 to 12 km, targets at 4 (a ship), 30, 60, 150 and 300 m, two seeds;
#                                               GPUSONAR_DEPTHRANGE_ARGS replaces the sweeps' common arguments; one JSON a
#                                               sweep, uploaded after each to GPUSONAR_UPLOAD_PATH, default depthrange,
#                                               then the pooled tables (tables.md, pooled.json)
#        GPUSONAR_JOB=tradestudy tools/gpu_job.sh  (with GPUSONAR_ORACLES=1: Bellhop) tools/popoto_trade_study.py run
#                                              again, every section, on the host's cores in separate processes (grid and
#                                              sensitivity one a site), merged by --merge, then --report; GPUSONAR_GIT_HEAD
#                                              stamps the tree, GPUSONAR_TRADESTUDY_PROCS (nproc), _TIMEOUT (150m, a part's);
#                                              parts, logs and popoto_trade_study.{json,md} uploaded to GPUSONAR_UPLOAD_PATH,
#                                              default tradestudy; it needs no GPU: a cpu flavor with
#                                              SONAR_CMAKE_ARGS=-DSONAR_ENABLE_CUDA=OFF
#        GPUSONAR_JOB=simtiming tools/gpu_job.sh  (with GPUSONAR_ORACLES=1: Bellhop) the simulator's stage timers on the
#                                              long-range scenes and others, host and device (tools/sim_speed_runs.sh
#                                              /work/simtiming; its --help lists GPUSONAR_SIMTIMING_RUNS, _TREES, _LIMIT);
#                                              log only, nothing uploaded
#        GPUSONAR_JOB=hfmreseed tools/gpu_job.sh  (with GPUSONAR_ORACLES=1: Bellhop) the HFM re-seed interval of the
#                                              echo kernel (sonar-td8u; default 8 on host and CUDA, 4 on Metal):
#                                              tools/hfm_reseed_study.py on each of GPUSONAR_HFMRESEED_RUNS (";"-separated
#                                              "scene|backend|pings|extra arguments"; default popoto_12km_3row and
#                                              popoto_12km_deep on cuda with the chain, popoto_12km on cuda and on host;
#                                              4 against the default), each under GPUSONAR_HFMRESEED_LIMIT s (3000); GPUSONAR_HFMRESEED_CTEST
#                                              (a ctest regex) and GPUSONAR_HFMRESEED_PYTEST (test files) run first; the
#                                              JSONs printed to the log (HFMRESEED_JSON lines), nothing uploaded
#        GPUSONAR_JOB=bhprograms tools/gpu_job.sh  (with GPUSONAR_BHC_ORACLES=1) Fortran Bellhop, bellhopcxx and bellhopcuda
#                                               on the suite's own Bellhop runs (tools/bellhop_programs.py): capture the runs
#                                               of GPUSONAR_BHPROG_SCENES (default every eigenray-tier scene; one ping each),
#                                               compare the arrivals (GPUSONAR_BHPROG_MAX_CASES runs a scene, default 4),
#                                               bellhopcxx run to run and single-threaded (repeat), then the chain's results
#                                               per program on GPUSONAR_BHPROG_RESULTS (default popoto_12km popoto_12km_3row
#                                               popoto_env_gravel_30m flank_patrol), then the comparison tests on the capture;
#                                               JSONs uploaded to GPUSONAR_UPLOAD_PATH, default bhprograms;
#                                               GPUSONAR_BHPROG_STEPS picks steps (default capture,compare,repeat,results,
#                                               tests), GPUSONAR_BHPROG_PINGS the results' pings (default 4)
#        GPUSONAR_JOB=motion tools/gpu_job.sh  (with GPUSONAR_CERES=1) the motion-estimation tests
#                                               (tests/python/test_motion*.py), then tools/motion_study.py timing
#                                               (delay estimation: NumPy, C++ host, CUDA); log only, nothing uploaded
# Uploads (gallery, elevbench, liveablate, benchall, clseval, falsealarm, doppler, depthrange, tradestudy, bhprograms) happen only when GPUSONAR_UPLOAD_REPO names a Hugging Face
# dataset (the job needs a token that may write to it).
case "${1:-}" in -h|--help) sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "$0"; exit 0;; esac
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "no GPU visible (a CPU flavor: build with SONAR_CMAKE_ARGS=-DSONAR_ENABLE_CUDA=OFF)"
apt-get update -qq
apt-get install -y -qq cmake ninja-build g++ git python3-dev python3-pip python3-venv \
    libhdf5-dev libeigen3-dev libgtest-dev libgmock-dev libomp-dev > /dev/null
python3 -m venv /opt/venv
. /opt/venv/bin/activate
pip install -q numpy scipy h5py pyyaml pytest pybind11 hdf5plugin huggingface_hub rasterio pyproj matplotlib
# Holoscan SDK 4.x (CUDA 12 build) for the operator tests; they skip if this fails.
pip install -q holoscan-cu12==4.6.0 || echo "holoscan not installed"
ulimit -s 32768 || true
if [ -n "${GPUSONAR_TARBALL_REPO:-}" ]; then
  hf download "$GPUSONAR_TARBALL_REPO" gpusonar.tar.gz --type dataset --local-dir /work > /dev/null
  mkdir -p /work/src && tar -xzf /work/gpusonar.tar.gz -C /work/src
  cd /work/src
fi
if [ "${GPUSONAR_CERES:-0}" = "1" ]; then
  # Ceres Solver without SuiteSparse (BSD; SuiteSparse is GPL), for motion estimation.
  git clone -q -b 2.2.0 --depth 1 https://github.com/ceres-solver/ceres-solver /opt/ceres-src
  cmake -S /opt/ceres-src -B /opt/ceres-build -G Ninja -DSUITESPARSE=OFF -DCXSPARSE=OFF -DLAPACK=OFF \
        -DGFLAGS=OFF -DMINIGLOG=ON -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DUSE_CUDA=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/ceres-nosuitesparse > /dev/null
  cmake --build /opt/ceres-build > /dev/null && cmake --install /opt/ceres-build > /dev/null
fi
holoscan_flag=""
[ "${GPUSONAR_HSB:-0}" = "1" ] && GPUSONAR_HOLOSCAN_CPP=1
if [ "${GPUSONAR_HOLOSCAN_CPP:-0}" = "1" ]; then
  # Headers and CMake files of the same SDK version as the Python wheel (the wheel has neither).
  apt-get install -y -qq --no-install-recommends holoscan=4.6.0-1 'holoscan-cuda-12=4.6.0*' > /dev/null
  pip install -q "cmake>=3.30.4"            # Holoscan 4.6's CMake files ask for it; Ubuntu 24.04 has 3.28
  hash -r
  holoscan_flag="-DSONAR_BUILD_HOLOSCAN=ON"
fi
nvcc --version | tail -1
[ "${GPUSONAR_BHC_ORACLES:-0}" = "1" ] && GPUSONAR_ORACLES=1
# Bellhop is built once: with GPUSONAR_ORACLES=1 by tools/build_oracles.sh below (with KRAKEN and the rest, exported as
# GPUSONAR_BELLHOP), so the CMake build's own Bellhop (SONAR_BUILD_BELLHOP, sonar-vuey) is switched off; without it the
# CMake option stays as configured (gfortran is not installed here then, so it says once that it is not built).
bellhop_flag=""
[ "${GPUSONAR_ORACLES:-0}" = "1" ] && bellhop_flag="-DSONAR_BUILD_BELLHOP=OFF"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSONAR_ENABLE_CUDA=ON \
      -DPython3_EXECUTABLE="$(which python3)" $holoscan_flag $bellhop_flag ${SONAR_CMAKE_ARGS:-}
cmake --build build
if [ "${GPUSONAR_ORACLES:-0}" = "1" ]; then
  # External GPL-3 propagation programs, run as separate processes (docs/OPEN_SOURCE.md).
  apt-get install -y -qq gfortran make > /dev/null
  bhc_flag=""
  if [ "${GPUSONAR_BHC_ORACLES:-0}" = "1" ]; then
    # bellhopcxx and bellhopcuda too (sonar-249n); their comparison tests must then run, not skip.
    bhc_flag="--bhc"
    export GPUSONAR_REQUIRE_BHC="${GPUSONAR_REQUIRE_BHC:-1}"
    bhc_start=$(date +%s)
  fi
  eval "$(SONAR_BHC_JOBS="${SONAR_BHC_JOBS:-$(nproc)}" tools/build_oracles.sh $bhc_flag /opt/at | tail -1)"
  [ -n "$bhc_flag" ] && echo "oracles with bellhopcxx/bellhopcuda built in $(( $(date +%s) - bhc_start )) s: GPUSONAR_BELLHOPCXX=${GPUSONAR_BELLHOPCXX:-} GPUSONAR_BELLHOPCUDA=${GPUSONAR_BELLHOPCUDA:-}"
  # PyRAM (BSD-3, docs/OPEN_SOURCE.md): a parabolic-equation test oracle, imported by tests/python only. The numpy
  # the suite was built against is held (numba bounds numpy); a failure does not stop the job: the oracle gate
  # then fails the PyRAM tests, which name `pyram`, under GPUSONAR_REQUIRE_ORACLES.
  pip install -q pyram==1.3.0 "numpy==$(python3 -c 'import numpy; print(numpy.__version__)')" || echo "pyram not installed"
  # The oracles were asked for: a test that skips for want of one fails instead (tests/python/oracle_gate.py).
  export GPUSONAR_REQUIRE_ORACLES="${GPUSONAR_REQUIRE_ORACLES:-1}"
fi
if [ "${GPUSONAR_NVUS:-0}" = "1" ]; then
  # The NVIDIA ultrasound reference's native module at the pinned commit with the
  # long-window patch, without its SDK: for the nvus_scanner source's tests.
  eval "$(tools/build_nvus_reference.sh /opt/nvus | tail -1)"
fi
if [ "${GPUSONAR_HSB:-0}" = "1" ]; then
  # NVIDIA Holoscan Sensor Bridge, built natively (its own flow is a Docker build): the board
  # emulator and the Linux receiver operator for the loopback test of sources/hsb.py.
  # Its emulator sends through a raw socket; where the container does not permit one, build it with
  # the opt-in patch that lets it use an ordinary UDP socket, and switch that on.
  if ! python3 -c "import socket; socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_RAW)" 2> /dev/null; then
    export HSB_UDP_PATCH=1 HSB_EMULATOR_UDP_SOCKET=1
    echo "raw sockets not permitted: Sensor Bridge emulator patched to use a UDP socket"
  fi
  hsb_env=$(tools/build_hsb.sh /opt/hsb | tail -1) && eval "$hsb_env" || echo "Sensor Bridge not built: its tests will skip"
fi
if [ "${GPUSONAR_JOB:-tests}" = "benchmark" ]; then
  PYTHONPATH=python python3 tools/benchmark.py --backend cuda --scale "${GPUSONAR_SCALE:-2}" --pixel "${GPUSONAR_PIXEL:-0.05}" \
      --modes "${GPUSONAR_MODES:-sas,fls,flank}"
  exit 0
fi
if [ "${GPUSONAR_JOB:-tests}" = "gallery" ]; then
  # Every mode's realistic scenario, simulated and imaged; figures and numbers are uploaded
  # to GPUSONAR_UPLOAD_REPO (a Hugging Face dataset) when it is set.
  PYTHONPATH=python python3 tools/gallery.py --backend cuda --out /work/gallery ${GPUSONAR_GALLERY_ARGS:-}
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
    hf upload "$GPUSONAR_UPLOAD_REPO" /work/gallery "${GPUSONAR_UPLOAD_PATH:-gallery}" --type dataset > /dev/null
  fi
  exit 0
fi
if [ "${GPUSONAR_JOB:-tests}" = "elevbench" ]; then
  # One full-length ping at the boards' rate per row count through the C++ chain on the device
  # (tools/popoto_elevation_bench.py --full-rate); the updated popoto_stage2.json is uploaded when a repo is set.
  status=0
  PYTHONPATH=python python3 tools/popoto_elevation_bench.py --full-rate --backend cuda ${GPUSONAR_ELEVBENCH_ARGS:-} || status=$?
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
    mkdir -p /work/elevbench && cp docs/design/popoto_stage2.json /work/elevbench/ && \
      hf upload "$GPUSONAR_UPLOAD_REPO" /work/elevbench "${GPUSONAR_UPLOAD_PATH:-elevbench}" --type dataset > /dev/null
  fi
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "liveablate" ]; then
  # The live chain's time per ping on the device with the deployment files' additions switched off one at a time
  # (tools/live_chain_ablation.py, issue sonar-y7a); the JSON is uploaded when a repo is set.
  mkdir -p /work/liveablate
  status=0
  PYTHONPATH=python python3 tools/live_chain_ablation.py --backend cuda --json /work/liveablate/live_chain_ablation.json ${GPUSONAR_LIVEABLATE_ARGS:-} || status=$?
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ] && [ -f /work/liveablate/live_chain_ablation.json ]; then
    hf upload "$GPUSONAR_UPLOAD_REPO" /work/liveablate "${GPUSONAR_UPLOAD_PATH:-liveablate}" --type dataset > /dev/null
  fi
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "benchall" ]; then
  # Every stage with a CUDA backend timed on the host and on the device (tools/gpu_benchmark_all.py):
  # the table goes to the log, and with the JSON to GPUSONAR_UPLOAD_REPO (a Hugging Face dataset) when it is set.
  mkdir -p /work/benchall
  status=0
  if [ -n "${GPUSONAR_BENCHALL_PYTEST:-}" ]; then
    # A narrow test selection first (its prints shown), e.g. GPUSONAR_BENCHALL_PYTEST="batched or reverb".
    PYTHONPATH=python python3 -m pytest -q -s -rs tests/python -k "$GPUSONAR_BENCHALL_PYTEST" || echo "PRETEST_EXIT $?"
  fi
  PYTHONPATH=python python3 tools/gpu_benchmark_all.py --backend cuda --scale "${GPUSONAR_SCALE:-1}" --out /work/benchall/gpu_benchmark_all.md \
      --json /work/benchall/gpu_benchmark_all.json ${GPUSONAR_BENCHALL_ARGS:-} || status=$?
  [ -f /work/benchall/gpu_benchmark_all.md ] && cat /work/benchall/gpu_benchmark_all.md
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ] && [ -f /work/benchall/gpu_benchmark_all.md ]; then
    hf upload "$GPUSONAR_UPLOAD_REPO" /work/benchall "${GPUSONAR_UPLOAD_PATH:-benchall}" --type dataset > /dev/null
  fi
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "clseval" ]; then
  # The opt-in classification rules (D-152) over several seeds of the gallery's mover scenes
  # (tools/classify_rules_eval.py); the JSON, table and captures are uploaded when a repo is set.
  mkdir -p /work/clseval
  status=0
  PYTHONPATH=python python3 tools/classify_rules_eval.py --backend cuda --captures /work/clseval/captures \
      --json /work/clseval/classify_rules_eval.json --table /work/clseval/classify_rules_eval.md ${GPUSONAR_CLSEVAL_ARGS:-} || status=$?
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
    hf upload "$GPUSONAR_UPLOAD_REPO" /work/clseval "${GPUSONAR_UPLOAD_PATH:-clseval}" --type dataset > /dev/null
  fi
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "falsealarm" ]; then
  # The multiscale detector's false detections at the default budget on noise-only pings through the C++ chain on the
  # device (tools/detector_search_factor.py --at-default, issue sonar-ydi; GPUSONAR_FA_ARGS appended, e.g.
  # "--maps long_range --pings 100000"); the JSON is uploaded to GPUSONAR_UPLOAD_PATH, default falsealarm, when a repo is set.
  mkdir -p /work/falsealarm
  status=0
  if [ -n "${GPUSONAR_FA_RUNS:-}" ]; then
    IFS='|' read -r -a fa_runs <<< "$GPUSONAR_FA_RUNS"
    for fa_run in "${fa_runs[@]}"; do
      fa_name="${fa_run%%:*}"; fa_args="${fa_run#*:}"
      mkdir -p "/work/falsealarm/$fa_name"
      echo "falsealarm run $fa_name: $fa_args"
      set -f                     # the arguments are split on spaces but never globbed ([-40.0,40.0,0.5] stays as written)
      # shellcheck disable=SC2086
      PYTHONPATH=python python3 tools/detector_search_factor.py --at-default --backend cuda --json "/work/falsealarm/$fa_name/at_default.json" \
          $fa_args ${GPUSONAR_FA_ARGS:-} 2>&1 | tee "/work/falsealarm/$fa_name/run.log" || status=1
      set +f
      if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
        hf upload "$GPUSONAR_UPLOAD_REPO" "/work/falsealarm/$fa_name" "${GPUSONAR_UPLOAD_PATH:-falsealarm}/$fa_name" --type dataset > /dev/null || true
      fi
    done
    exit "$status"
  fi
  PYTHONPATH=python python3 tools/detector_search_factor.py --at-default --backend cuda --json /work/falsealarm/at_default.json ${GPUSONAR_FA_ARGS:-} || status=$?
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ] && [ -f /work/falsealarm/at_default.json ]; then
    hf upload "$GPUSONAR_UPLOAD_REPO" /work/falsealarm "${GPUSONAR_UPLOAD_PATH:-falsealarm}" --type dataset > /dev/null
  fi
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "doppler" ]; then
  # The tone scene end to end, the bank's false detections at the default budget and a ping's cost with the bank, on the
  # device (tools/doppler_gpu_runs.sh: each sub-run limited, its JSON written as it goes and uploaded after it).
  status=0
  bash tools/doppler_gpu_runs.sh /work/doppler || status=$?
  ls -l /work/doppler
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "depthrange" ]; then
  # The stacked-row (and multipath-timing) depth against range with the baseline pulse, simulator and chain on the device
  # (tools/depth_range_sweep.py); each sweep's JSON is uploaded as soon as it is written.
  mkdir -p /work/depthrange
  status=0
  common="${GPUSONAR_DEPTHRANGE_ARGS:---ranges 1700,2000,3000,5000,8000,12000 --depths 4,30,60,150,300 --waveform hfm2 --pings 3 --seeds 1,2 --multipath}"
  for sweep in "deep_own225:--water deep --own 225" "deep_own30:--water deep --own 30" "shelf100_own30:--water 100 --own 30"; do
    name="${sweep%%:*}"
    # shellcheck disable=SC2086
    PYTHONPATH=python python3 tools/depth_range_sweep.py --backend cuda $common ${sweep#*:} --json "/work/depthrange/$name.json" \
        > "/work/depthrange/$name.log" 2>&1 || status=$?
    tail -n 40 "/work/depthrange/$name.log"
    if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
      hf upload "$GPUSONAR_UPLOAD_REPO" /work/depthrange "${GPUSONAR_UPLOAD_PATH:-depthrange}" --type dataset > /dev/null || true
    fi
  done
  # The sweeps pooled: the tables of docs/tasks/DEPTH_RANGE.md and their JSON.
  PYTHONPATH=python python3 tools/depth_range_sweep.py --table /work/depthrange/deep_own225.json /work/depthrange/deep_own30.json /work/depthrange/shelf100_own30.json --json /work/depthrange/pooled.json \
      > /work/depthrange/tables.md 2>&1 || status=$?
  tail -n 30 /work/depthrange/tables.md
  if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
    hf upload "$GPUSONAR_UPLOAD_REPO" /work/depthrange "${GPUSONAR_UPLOAD_PATH:-depthrange}" --type dataset > /dev/null || true
  fi
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "tradestudy" ]; then
  # tools/popoto_trade_study.py run again on the face builds as they are, every section, in separate processes on the
  # host's cores (OMP_NUM_THREADS=1 each; the device is not used): the grid and the sensitivity one process a site, the
  # transmit options, the rows measurement with its monostatic check; then the coverage and the crosscheck on the merged
  # grid; then --report. Needs GPUSONAR_ORACLES=1 (Bellhop). Parts, logs and the merged docs/design/popoto_trade_study.{json,md}
  # are uploaded to GPUSONAR_UPLOAD_PATH (default tradestudy) after each phase.
  W=/work/tradestudy; mkdir -p "$W"
  export OMP_NUM_THREADS=1 PYTHONPATH=python
  status=0
  procs="${GPUSONAR_TRADESTUDY_PROCS:-$(nproc)}"
  limit="${GPUSONAR_TRADESTUDY_TIMEOUT:-150m}"
  up() { if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then hf upload "$GPUSONAR_UPLOAD_REPO" "$W" "${GPUSONAR_UPLOAD_PATH:-tradestudy}" --type dataset > /dev/null || true; fi; }
  sites=$(python3 -c "from gpusonar import buildspec as bs; print(' '.join(e['name'] for e in bs.environments_of(bs.load('popoto_face_3x32'))))")
  : > "$W/phase1.txt"
  for s in $sites; do
    echo "grid_$s --grid --site $s" >> "$W/phase1.txt"
    echo "sens_$s --sensitivity --site $s" >> "$W/phase1.txt"
  done
  echo "tx --transmit" >> "$W/phase1.txt"
  echo "rows --measure-rows --monostatic-check" >> "$W/phase1.txt"
  part() { name=$1; shift; timeout "$limit" python3 tools/popoto_trade_study.py "$@" --out "$W/$name" > "$W/$name.log" 2>&1; echo "part $name: exit $?"; }
  export -f part; export W limit
  date; xargs -P "$procs" -L 1 bash -c 'part "$@"' _ < "$W/phase1.txt"; date
  up
  cp docs/design/popoto_trade_study.json "$W/merged.json"
  # shellcheck disable=SC2046
  python3 tools/popoto_trade_study.py --merge $(for s in $sites; do echo "$W/grid_$s.json" "$W/sens_$s.json"; done) "$W/tx.json" "$W/rows.json" \
      --out "$W/merged" || status=$?
  cp "$W/merged.json" "$W/cov.json"; cp "$W/merged.json" "$W/cross.json"
  printf '%s\n' "cov --coverage" "cross --crosscheck" | xargs -P 2 -L 1 bash -c 'part "$@"' _; date
  python3 -c "import json, sys; R = json.load(open(sys.argv[1])); [R.update({k: json.load(open(f))[k]}) for k, f in (('coverage', sys.argv[2]), ('crosscheck', sys.argv[3]))]; open(sys.argv[1], 'w').write(json.dumps(R, indent=1, default=float) + '\n')" \
      "$W/merged.json" "$W/cov.json" "$W/cross.json" || status=$?
  cp "$W/merged.json" docs/design/popoto_trade_study.json
  python3 tools/popoto_trade_study.py --report || status=$?
  cp docs/design/popoto_trade_study.json docs/design/popoto_trade_study.md "$W/"
  grep -h "^part \|Traceback\|Error" "$W"/*.log | head -50 || true
  up
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "simtiming" ]; then
  # Where the simulator's time goes, stage by stage (sonar-0kor; sim/stage_timer.py), host and device.
  status=0
  bash tools/sim_speed_runs.sh /work/simtiming || status=$?
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "hfmreseed" ]; then
  # The echo kernel's HFM re-seed interval (sonar-td8u; tools/hfm_reseed_study.py): time a ping, the records'
  # difference from interval 4 and the chain's results at each interval, host and device. Log only.
  out=/work/hfmreseed
  mkdir -p "$out"
  status=0
  [ -n "${GPUSONAR_HFMRESEED_CTEST:-}" ] && { ctest --test-dir build -R "$GPUSONAR_HFMRESEED_CTEST" --output-on-failure 2>&1 | tail -30 || status=1; }
  # shellcheck disable=SC2086
  [ -n "${GPUSONAR_HFMRESEED_PYTEST:-}" ] && { PYTHONPATH=python python3 -m pytest -q -rs -p no:cacheprovider $GPUSONAR_HFMRESEED_PYTEST 2>&1 | tail -40 || status=1; }
  runs="${GPUSONAR_HFMRESEED_RUNS:-popoto_12km_3row|cuda|4|--chain --repeat-default --intervals 4 default;popoto_12km_deep|cuda|4|--chain --repeat-default --intervals 4 default;popoto_12km|cuda|4|--repeat-default --intervals 4 default;popoto_12km|host|2|--intervals 4 default}"
  IFS=';' read -ra run_list <<< "$runs"
  for run in "${run_list[@]}"; do
    IFS='|' read -r scene backend pings extra <<< "$run"
    name="${scene}_${backend}"
    echo "=== HFMRESEED $name: $pings pings $extra ==="
    # shellcheck disable=SC2086
    PYTHONPATH=python timeout "${GPUSONAR_HFMRESEED_LIMIT:-3000}" python3 tools/hfm_reseed_study.py --scene "$scene" \
        --pings "$pings" --sim-backend "$backend" --json "$out/$name.json" $extra 2>&1 | grep -a "^RESEED" || { status=1; echo "RUN FAILED $name"; }
    [ -f "$out/$name.json" ] && python3 -c "import json, sys; d = json.load(open(sys.argv[1])); print('HFMRESEED_JSON', json.dumps(d))" "$out/$name.json"
  done
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "bhprograms" ]; then
  # Fortran Bellhop, bellhopcxx and bellhopcuda on the suite's own runs (tools/bellhop_programs.py, sonar-249n).
  out=/work/bhprograms
  mkdir -p "$out"
  status=0
  up() { if [ -n "${GPUSONAR_UPLOAD_REPO:-}" ]; then
           hf upload "$GPUSONAR_UPLOAD_REPO" "$out" "${GPUSONAR_UPLOAD_PATH:-bhprograms}" --type dataset --exclude "corpus/*" > /dev/null || true; fi; }
  scenes="${GPUSONAR_BHPROG_SCENES:-$(grep -l '^fidelity: eigenray$' configs/scenarios/*.yaml | xargs -n1 basename | sed 's/\.yaml$//' | tr '\n' ' ')}"
  # bellhopcxx as the simulator would run it (all cores but one: no arrival merging), on one thread (-1: merging, as
  # Fortran), and bellhopcuda.
  programs="--program cxx=$GPUSONAR_BELLHOPCXX --program cxx1=$GPUSONAR_BELLHOPCXX,-1"
  [ -n "${GPUSONAR_BELLHOPCUDA:-}" ] && programs="$programs --program cuda=$GPUSONAR_BELLHOPCUDA"
  steps=",${GPUSONAR_BHPROG_STEPS:-capture,compare,repeat,results,tests},"
  if [[ "$steps" == *,capture,* ]]; then
  # shellcheck disable=SC2086
  PYTHONPATH=python timeout "${GPUSONAR_BHPROG_CAPTURE_LIMIT:-3600}" python3 tools/bellhop_programs.py capture $scenes --out "$out/corpus" \
      --sim-backend cuda --scene-limit "${GPUSONAR_BHPROG_SCENE_LIMIT:-300}" --json "$out/capture.json" || status=$?
  up
  fi
  if [[ "$steps" == *,compare,* ]]; then
  # shellcheck disable=SC2086
  PYTHONPATH=python timeout "${GPUSONAR_BHPROG_COMPARE_LIMIT:-3600}" python3 tools/bellhop_programs.py compare "$out/corpus" $programs \
      --max-cases "${GPUSONAR_BHPROG_MAX_CASES:-4}" --json "$out/compare.json" || status=$?
  up
  fi
  if [[ "$steps" == *,repeat,* ]]; then
  PYTHONPATH=python timeout 1800 python3 tools/bellhop_programs.py repeat "$out/corpus" --program "cxx=$GPUSONAR_BELLHOPCXX" \
      --max-cases 1 --json "$out/repeat_cxx.json" || status=$?
  if [ -n "${GPUSONAR_BELLHOPCUDA:-}" ]; then
    PYTHONPATH=python timeout 1800 python3 tools/bellhop_programs.py repeat "$out/corpus" --program "cuda=$GPUSONAR_BELLHOPCUDA" \
        --max-cases 1 --json "$out/repeat_cuda.json" || status=$?
  fi
  up
  fi
  if [[ "$steps" == *,results,* ]]; then
  # Each program as the simulator runs it; bellhopcxx on one thread with less arrival memory (deterministic, joins
  # pairs as Fortran does); both builds with less arrival memory (GPUSONAR_BHC_ARGS through the NAME=PATH,ARG form).
  mem="${GPUSONAR_BHPROG_MEM:--mem=1GB}"
  # shellcheck disable=SC2086
  PYTHONPATH=python timeout "${GPUSONAR_BHPROG_RESULTS_LIMIT:-5400}" python3 tools/bellhop_programs.py results \
      ${GPUSONAR_BHPROG_RESULTS:-popoto_12km popoto_12km_3row popoto_env_gravel_30m flank_patrol} \
      --program "fortran=$GPUSONAR_BELLHOP" --program "cxx=$GPUSONAR_BELLHOPCXX" --program "cxx1m=$GPUSONAR_BELLHOPCXX,-1,$mem" \
      --program "cxxm=$GPUSONAR_BELLHOPCXX,$mem" \
      ${GPUSONAR_BELLHOPCUDA:+--program "cuda=$GPUSONAR_BELLHOPCUDA" --program "cudam=$GPUSONAR_BELLHOPCUDA,$mem"} \
      --pings "${GPUSONAR_BHPROG_PINGS:-4}" --sim-backend cuda --backend cuda --json "$out/results.json" || status=$?
  up
  fi
  if [[ "$steps" == *,tests,* ]]; then
    # The measurements go to the log as they come (a time limit keeps them), and to tests.log.
    set -o pipefail
    GPUSONAR_BHC_CORPUS="$out/corpus" PYTHONPATH=python python3 -m pytest -q -rs -s tests/python/test_bellhop_programs_equal.py \
        tests/python/test_bellhop_program_choice.py tests/python/test_bellhop3d_reader.py 2>&1 | tee "$out/tests.log" \
        | grep --line-buffered -E "bellhop programs|passed|failed|FAILED|XFAIL|Error" | cut -c1-1200 || status=$?
    up
  fi
  exit "$status"
fi
if [ "${GPUSONAR_JOB:-tests}" = "motion" ]; then
  status=0
  PYTHONPATH=python python3 -m pytest -q -rs tests/python/test_motion.py tests/python/test_motion_delays.py || status=$?
  PYTHONPATH=python python3 tools/motion_study.py timing || status=$?
  exit "$status"
fi
if [ -n "${GPUSONAR_ONLY:-}" ]; then
  # A few files only (and, if asked, a few C++ suites), for checking one package on the device.
  status=0
  if [ -n "${GPUSONAR_ONLY_CTEST:-}" ]; then
    echo "=== ctest -R ${GPUSONAR_ONLY_CTEST} ==="
    ctest --test-dir build --output-on-failure -E pytest -R "$GPUSONAR_ONLY_CTEST" || status=$?
  fi
  echo "=== pytest ${GPUSONAR_ONLY} ==="
  # shellcheck disable=SC2086
  PYTHONPATH=python${PYTHONPATH:+:$PYTHONPATH} python3 -m pytest -q -rs --durations=0 --durations-min=0.5 $GPUSONAR_ONLY ${GPUSONAR_ONLY_ARGS:-} "$@" || status=$?
  exit "$status"
fi
# GPUSONAR_SHARD=I/N: this job runs shard I of N of the test files (tools/test_shards.py: every file in exactly one
# shard); the C++ suites run in shard 1 only. Unset: everything, as before. The per-test seconds printed at the end
# (--durations) are what tools/test_shards.py --weights reads.
shard_files="tests/python"
if [ -n "${GPUSONAR_SHARD:-}" ]; then
  shard_files=$(python3 tools/test_shards.py "$GPUSONAR_SHARD")
  echo "=== shard $GPUSONAR_SHARD: $(echo "$shard_files" | wc -l) test files ==="
fi
if [ -z "${GPUSONAR_SHARD:-}" ] || [ "${GPUSONAR_SHARD%%/*}" = "1" ]; then
  echo "=== ctest (C++ suites) ==="
  if ! ctest --test-dir build --output-on-failure -E pytest > /tmp/ctest.log 2>&1; then
    cat /tmp/ctest.log
    exit 1
  fi
  tail -n 5 /tmp/ctest.log
fi
echo "=== pytest (${GPUSONAR_SHARD:-all}, with skip reasons) ==="
# shellcheck disable=SC2086
PYTHONPATH=python${PYTHONPATH:+:$PYTHONPATH} python3 -m pytest -q -rs --durations=0 --durations-min=0.5 $shard_files "$@"
