# Run only inside the disposable Hugging Face job after the normal Release host build.
# Source directory and baseline extension remain untouched, including if the second build fails.
set -euo pipefail
scratch=$(mktemp -d)
mkdir "$scratch/src"
tar --exclude=./build --exclude=./.git --exclude='*.so' -cf - . | tar -xf - -C "$scratch/src"
cmake -S "$scratch/src" -B "$scratch/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSONAR_BUILD_TESTS=OFF -DSONAR_BUILD_HOLOSCAN=OFF -DPython3_EXECUTABLE="$(which python)" -DSONAR_ENABLE_CUDA=OFF -DCMAKE_CXX_FLAGS=-DPOCKETFFT_CACHE_SIZE=4
cmake --build "$scratch/build" --target _gpusonar -j16
modules=("$scratch"/src/python/gpusonar/_gpusonar*.so)
test "${#modules[@]}" -eq 1 && test -f "${modules[0]}"
OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/python" python -u /w/sim_bench.py --only both --cache-so "${modules[0]}" --rounds 2 --pings 2
