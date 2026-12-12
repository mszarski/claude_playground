set -eu
cd /workspace/d420-receiver
export PYTHONPATH="$PWD/python" OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 GPUSONAR_SIM_TIMINGS=1 MPLCONFIGDIR=/workspace/work/simulation/mpl
exec taskset -c 3 ../work/host/bin/python -u ../work/simulation/run_receiver.py "$@"
