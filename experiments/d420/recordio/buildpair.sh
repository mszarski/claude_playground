set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
../host/bin/python genpair.py
g++ -fopenmp -Wall -std=c++20 -O3 -DNDEBUG -I../../d420-perf/libs/io/include -I../../d420-perf/libs/core/include -I../deps/usr/include/hdf5/serial record_pair.cpp reader.cpp ../perf-build/libs/core/libsonar_core.a /usr/lib/x86_64-linux-gnu/libhdf5_serial.so.310 /lib/x86_64-linux-gnu/libdeflate.so.0 -o pair
