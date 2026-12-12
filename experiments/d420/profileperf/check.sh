set -eu
deps=/workspace/work/deps/usr
flags=(-Ilibs/core/include -Ilibs/recon/include -O3 -DNDEBUG)
g++ "${flags[@]}" -std=c++20 -DSONAR_HAVE_CUDA=0 -isystem "$deps/include" tests/cpp/test_profile_reuse.cpp -L"$deps/lib/x86_64-linux-gnu" -lgtest_main -lgtest -pthread -o "$TMPDIR/check"
"$TMPDIR/check"
g++ "${flags[@]}" -std=c++20 -fopenmp -DSONAR_HAVE_CUDA=0 -c libs/recon/src/backproject.cpp -o "$TMPDIR/host.o"
"$TMPDIR/cuda13/nvidia/cu13/bin/nvcc" "${flags[@]}" -std=c++17 -arch=sm_89 -DSONAR_HAVE_CUDA=1 -c libs/recon/src/backproject_cuda.cu -o "$TMPDIR/device.o"
