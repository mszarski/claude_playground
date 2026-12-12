# Repeated profile lookup microbenchmark

Run in this directory with the source and existing build directory at their original paths. No checkout edits, network access, GPU, pytest or paid compute required.

```sh
export ROOT=/workspace/d420-perf PATH=/workspace/work/host/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 4 bash build.sh
for t in base combined reuse; do : > "$t.extra"; done
for t in base reuse combined reuse combined base combined base reuse; do
  taskset -c 4 ./$t.run /dev/null >> "$t.extra"
done
python stats.py
```

Based on c55ddf7abd854e66c968a85ce0063142324155e4. combined.patch and reuse.patch are alternatives, both relative to the original header. The latter includes both changes from the former and reuses an identical transmit leg when available. It guards against azimuth changes from signed zero. Before shipping check CUDA compiler compatibility of std::signbit, test all backends, measure realistic whole-ping speed and investigate any regressions. Metal code is separate and unchanged. Numerical checks assume valid finite profile values or NaN for shadow boundaries. The CPU harness uses synthetic data and tests the actual inline kernel directly. It compares serialized members of every RefDelay (720,027 total, all identical across base, depth-only, combined and reuse). Times in ms are median process CPU times from four runs of three measured passes after one warmup each.

Case | base | combined | reuse | combined speedup | reuse speedup
---|---|---|---|---|---
0 stationary uniform profile|27.17|9.96|8.18|2.73|3.32
1 stationary varied profile|26.37|9.48|7.90|2.78|3.34
2 moving single plane|27.45|18.98|16.81|1.45|1.63
3 moving periodic 24 bearings|54.22|49.42|43.07|1.10|1.26
4 moving clamped 24 bearings exact depths|47.76|42.30|36.36|1.13|1.31
5 turning interpolated depth + residual|45.97|45.65|46.83|1.01|0.98
6 turning periodic 24 bearings + shadows|69.25|68.97|69.18|1.00|1.00
7 stop and hop exact depths|8.65|6.52|4.82|1.33|1.80
8 scalar no profile control|8.99|9.01|9.27|1.00|0.97

This affects lookup during reconstruction. Scalar speed bypasses profile and range mapping already. Flat profiles at the reference speed have cheap zero table preparation. No measured benefit claimed for cold map preparation or entire simulations.
