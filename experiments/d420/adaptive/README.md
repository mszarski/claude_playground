# Scratch adaptive interpolation experiments

These experiments do not change either checkout. They use the previously recorded sound speed fields stored in ../allwater.bin (float64 little-endian, 65 ranges, 41 depths and 24 × 65 × 41 row-major speeds). SHA-256 f325c4ff8f14a600dd6c1e4697af8e31ec87f5fb5ca559f075f8a18579b52cb2.

## Depth knot selection

Given endpoints i and j from the original depth grid, test the error of linear reconstruction for every intermediate knot and range. Retain that interval only if the maximum error is at most 0.0001 m/s. Find the path with fewest intervals by dynamic programming. Since the original and reconstructed surfaces are both bilinear inside each original cell, the same bound holds within cells up to rounding. It does not bound gradients, path changes, or the outputs of discontinuous decisions.

From this directory, the paired benchmark uses the existing CPU static build. It includes knot selection in adaptive timings. The smoke test uses a short artificial path to check the build and input handling. Omit smoke for the full computational workload.

    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    SRC=../../d420-perf BUILD=../perf-build INPUT=../allwater.bin bash bench.sh smoke
    SRC=../../d420-perf BUILD=../perf-build INPUT=../allwater.bin bash bench.sh

The benchmark checks repeatability and reproduction of the earlier local pilot. Its output thresholds are specific to that data. The C++ and Python implementations selected identical subsequences on these fields. To reproduce the original local pilot and compare with the earlier baseline, run the following commands from this directory.

    ../host/bin/python profile.py
    bash build.sh adaptive.cpp -o adaptive
    ./adaptive mask0.0001.bin > depth.log
    ../host/bin/python summarize.py depth.log

Across 24 sectors and 1,630 mapped probes, the pilot retained 26.71 of 41 depths on average and used 335.23 CPU s against the earlier baseline of 480.48 CPU s. Status was unchanged for all 1,944 probes. Maximum nominal shift was 0.000041 m and 15 sigma differences exceeded 1 m with maximum 3.531 m. This pilot excludes Python selection time. It compares two threads to a prior four-thread measurement on a shared machine. Use the paired benchmark for further timing claims.

## Reuse during adaptive angular subdivision

The existing solver subdivides pairs of rays with different histories. At successive ranges, the same middle launch often reappears. Keep a small, per-pair cache of the latest state at each of the 22 recursion levels, keyed by that exact launch. Stop before an integration step shortened by the requested output range. Finish that step on a copy so future longer queries follow the uninterrupted numerical sequence. Keep the remaining step budget across calls. The prototype assumes the existing increasing range order and only applies to the 2D path.

    bash run-cache.sh
    ../host/bin/python summarize.py cached.log
    bash synthetic.sh

The original resolution took 365.80 CPU seconds with this prototype, compared with 480.48 CPU seconds previously. All 1,944 probe outputs matched to the 14 significant digits printed. A separate two-thread stress comparison on 40 random synthetic sections (seed 3499) produced 64,741 arrival rows per binary, identical in all exported fields formatted in hexadecimal. User CPU fell from 13.94 s to 7.83 s including text output. Only the test cases measured establish equality. Before integration rebuild all dependants against the changed header and review the step-limit semantics, degenerate step lengths, and stack costs. This scratch build replaces one compiled source file against existing static libraries.

## Wider query sweep

The following sensitivity test uses the same cached prototype in both arms to reduce runtime, checks both arms against the narrower pilot and varies queries and margins without changing the water field. The sweep retains the same section geometry, range band and angular discretization, so it does not establish generalization to other scenes.

    python cache.py
    bash build.sh -iquote "$PWD/include" sensitivity.cpp raytrace.cpp -o sensitivity
    ./sensitivity > sensitivity.log 2> sensitivity-times.log
    ../host/bin/python sensitivity.py

Across 24 sectors, 361 input distances from 11,500 through 12,400 m and seven criteria (earliest and one through six dB), 27,742 of 60,648 probes were mapped in both arms. No statuses differed. Maximum nominal shift was 0.1571 m and maximum sigma shift was 4.6476 m. Seventeen sigma differences exceeded one metre, all under the 3 dB criterion. The 99th percentile of both shifts stayed below 0.000041 m. The original 81 probes at 3 dB reproduced both prior pilots at the 14 printed significant digits. Summed CPU time in the two cached arms was 373.47 s with all original depths and 268.56 s with compressed depths. These timings cover table construction only. The metrics reflect correlated samples from one field, and neither a production guarantee nor a physical error estimate.

For greater confidence, use separate water fields, geometries and window widths and compare high-resolution references before considering an opt-in release. Keep profile simplification restricted to inputs with known section semantics. A compressed profile can alter the represented gradient, metadata, validity and branch choices even at very small reconstruction error.
