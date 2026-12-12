set -euo pipefail
cd /workspace/d420-record-io
out=/workspace/work/recordio
export TMPDIR="$out" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
flags=(-fopenmp -std=c++20 -Wall -O3 -DNDEBUG -DSONAR_HAVE_CUDA=0 -Ilibs/io/include -Ilibs/core/include -Ilibs/sim/include -Ilibs/dsp/include -I../work/deps/usr/include/hdf5/serial -isystem ../work/deps/usr/include -Itests/cpp)
libs=(../work/perf-build/libs/{io/libsonar_io,sim/libsonar_sim,dsp/libsonar_dsp,core/libsonar_core}.a ../work/deps/usr/lib/x86_64-linux-gnu/libgtest{,_main}.a /usr/lib/x86_64-linux-gnu/libhdf5_serial.so.310)
g++ "${flags[@]}" tests/cpp/test_support.cpp tests/cpp/test_record_io.cpp libs/io/src/record_file.cpp -Wl,--start-group "${libs[@]}" -Wl,--end-group -o "$out/test_record_io"
(cd "$out" && ./test_record_io)
if grep -q 'read_native_integers' libs/io/src/record_file.cpp; then
 sed -e '1i#include <cstdlib>' -e 's/if (!read_native_integers/if (!std::getenv("NATIVE_IO") || !read_native_integers/' libs/io/src/record_file.cpp > "$out/compare.cpp"
 g++ "${flags[@]}" "$out/compare.cpp" "$out/reader.cpp" "${libs[3]}" "${libs[6]}" -o "$out/finalreader"
 cd "$out"
 ./finalreader {full-control,historic}-{16,32}-base.h5 {full-control,historic}-raw-{16,32}-base.h5 check-*.h5 >final.log
 (head -n -3 summarize.py; echo "summarize('final.log',2,[3])") | ../host/bin/python
fi
