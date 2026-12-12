# Host simulation experiments

These are isolated benchmarks of existing CPU paths. None of the changes are applied to a project branch. All local scripts here assume this directory is /workspace/work/simulation. Python and C++ runs are limited to two logical CPUs locally.

## Reproduction

For the local FFT comparison, build_cache.py needs ../perf-build and ../host/bin/ninja plus the current host extension from ../../d420-perf. It recompiles only the three translation units that include pocketfft_hdronly.h with POCKETFFT_CACHE_SIZE=4 and links the modified extension into this directory. The built-in PocketFFT cache uses a mutex and is keyed by transform length. There is no change to the numerical method. It retains plans for up to four lengths per template specialization, so a workload with many different large FFT lengths should also check retained memory and contention.

    export TMPDIR="$PWD"
    taskset -c 2,3 python build_cache.py
    bash env.sh sim_bench.py --cache-so "$PWD"/_gpusonar*.so --only both --rounds 2 --pings 2 > serial.log 2>&1
    python summarize.py

sim_bench.py can also run from any existing installation using --only adc without a second build. The script compares alternating fresh processes and includes one warm-up simulation before the timed one-ping repeats. It hashes returned sample arrays and verifies the dtype, dimensions, ADC storage and scale against the baseline in each scenario. This does not check all other record fields or the whole test suite. All cases use the C++ host engine. The ADC prototype only changes contiguous real float32 data with a Python float amplitude and integer 1–24 bit ADC. Its other inputs fall back to the existing implementation. The receiver data is processed in blocks of 65,536 values. Each output block doubles as scratch space, so the input remains untouched and no full-frame temporaries are needed.

For an isolated disposable Linux runner, hf_cache.sh from the checkout root expects the normal Release host build, the usual Python dependencies and /w/sim_bench.py. It builds the comparison extension in a second temporary source tree. It does not submit jobs.

## Additional receiver experiment

The following replay also handles white noise and self-noise on real float32 buffers. It uses the project's existing parallel_normal function in blocks of 4,194,304 doubles. The original white noise adds at float64 and then converts to float32. Self-noise converts first and adds at float32. The prototype preserves the two operations separately and compares three seeds for each, including a non-multiple block tail and final PCG64 state. This is an isolated experiment for the stated inputs. It does not generalize to colored noise, complex buffers or arbitrary generator classes.

    bash env.sh noise.py verify
    for mode in base tile_noise tile_noise base; do
      bash env.sh noise.py "$mode" point_grid_fls_300k point_grid_fls_300k point_grid_fls_300k >> "$mode.noise.jsonl"
    done
    python summarize.py

Each noise replay uses a fresh simulation, three runs per process, two processes per variant. The medians in summarize.py include all six runs. Repeating the command appends more runs. The first logs sim_adc.log and sim_fft.log had overlapping processes and are only for parity checks. Use serial.log for timings.
