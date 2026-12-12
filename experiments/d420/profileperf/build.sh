set -eu
export TMPDIR=$PWD
python patch.py
for t in base depth combined reuse;do
 g++ -O3 -DNDEBUG -std=c++20 -fPIC -fopenmp -DSONAR_HAVE_CUDA=0 -I$t -I../perf-build/libs/recon -I$ROOT/libs/recon/include -I$ROOT/libs/core/include bench.cpp -o $t.run
 ./$t.run $t.bin >$t.log
 cmp base.bin $t.bin
done
