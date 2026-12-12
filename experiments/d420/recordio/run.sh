set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/d420-perf/python
export MPLCONFIGDIR="$PWD/mpl" TMPDIR="$PWD"
for n in full-control fls_120k_thermocline_terrace flank_12km_ocean_front_wind suite/historic; do
 for t in 0 16 32; do
   if [[ $n != full-control && $n != suite/historic && $t != 0 ]]; then continue; fi
   name="${n##*/}-$t"
   ./bench "../$n.h5" "$t" 5 1 "$name"
   ../host/bin/python verify.py "$name" >&2
 done
done
