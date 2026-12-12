set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
for n in full-control suite/historic; do
 for t in 16 32; do
  ./bench "../$n.h5" "$t" 0 0 "${n##*/}-raw-$t"
 done
done
./reader {full-control,historic}-raw-{16,32}-base.h5 >rawread.log 2>rawread.err
