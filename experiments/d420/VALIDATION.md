# D-420 validation record

The D-420 integration commit is `03b88485d1f4c57fae1ea9eda0c3158e42fefd37`. The six A10G jobs tested `c86335f726e80a14330e245614058adb1083cb26`. Their only failures were the three-row thermocline regression and generated system summary. Both passed unchanged in the focused A10G rerun of refraction, elevation and documentation on the integration commit. The rerun overlaps the suite and should be counted separately.

The performance jobs tested `4852cbe45baee017ff9614a7d3165d9deda7beef`. The inventory test in job 1 looks for the sonar and scenario counts in the first eight lines. Commit `7d569e46d7231beab0322809cfd56007ee47fd1e` moves the inventory above the D-420 notes in docs/STATUS.md. All 133 state-document and system-summary checks passed locally on this revision. The two suites assign files to jobs differently.

## Hugging Face runs

Counts are Python tests. Job 1 of each full suite also ran CTest successfully with one non-CUDA build check skipped. Exit is the inner job exit code.

| Run | Job | Passed | Failed | Skipped | Expected failures | Exit |
|---|---|---:|---:|---:|---:|---:|
| D-420 1 | `6b1d2c9183f78225c4a0f8a8` | 908 | 0 | 7 | 4 | 0 |
| D-420 2 | `6b1d2c91cc12545d65653c29` | 1487 | 0 | 15 | 0 | 0 |
| D-420 3 | `6b1d2c91cc12545d65653c27` | 1179 | 1 | 16 | 1 | 1 |
| D-420 4 | `6b1d2c91cc12545d65653c25` | 1288 | 0 | 65 | 4 | 0 |
| D-420 5 | `6b1d2c9183f78225c4a0f8a6` | 867 | 0 | 19 | 0 | 0 |
| D-420 6 | `6b1d2c9183f78225c4a0f8a4` | 996 | 1 | 28 | 0 | 1 |
| Focused | `6b1d361f83f78225c4a10e20` | 139 | 0 | 0 | 0 | 0 |
| Performance 1 | `6b1d382883f78225c4a115f8` | 839 | 1 | 12 | 3 | 1 |
| Performance 2 | `6b1d3828cc12545d6565577d` | 877 | 0 | 17 | 1 | 0 |
| Performance 3 | `6b1d3827cc12545d65655771` | 1260 | 0 | 11 | 0 | 0 |
| Performance 4 | `6b1d3827cc12545d6565576d` | 1673 | 0 | 57 | 4 | 0 |
| Performance 5 | `6b1d3828cc12545d6565577b` | 1037 | 0 | 18 | 1 | 0 |
| Performance 6 | `6b1d382883f78225c4a115f5` | 1048 | 0 | 35 | 0 | 0 |

## Scope

Both suites exercised all eight ocean-front cases covering the handoff and the Python host, C++ host and C++ CUDA engines with wind and with a flat surface. The FLS bearing-section test ran on host and CUDA. These results establish that the records reach each engine. They do not guarantee a match at 60 m. The adaptive depth experiment stays offline. Native Apple Metal remains unverified.

Skips include opt-in studies, unavailable optional reference datasets and software, platform-specific checks and a Holoscan loopback drop in each suite. Expected failures include known acoustic reference mismatches. See the individual job logs for details.

## Ocean-front test times

Seconds measured by pytest on the four-A10G runners. Each case uses one engine. Setup generates the shared fixture once per surface condition. This is a single comparison on different hosts, so timing differences include runner variability.

| Operation | D-420 | Performance |
|---|---:|---:|
| call flat-surface-cpp-cuda | 270.83 | 196.35 |
| call flat-surface-cpp-host | 270.70 | 196.57 |
| call flat-surface-python-host | 271.14 | 196.37 |
| call wind-cpp-cuda | 253.15 | 181.32 |
| call wind-cpp-host | 253.65 | 181.77 |
| call wind-python-host | 253.60 | 182.10 |
| setup flat-surface | 17.47 | 17.50 |
| setup wind | 179.43 | 181.44 |
