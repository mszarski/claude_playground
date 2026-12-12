set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
bash buildpair.sh
./pair {full-control,fls_120k_thermocline_terrace,flank_12km_ocean_front_wind,historic}-0-{base,fast}.h5 {full-control,historic}-{16,32}-base.h5 > sweep.log 2> sweep.err
