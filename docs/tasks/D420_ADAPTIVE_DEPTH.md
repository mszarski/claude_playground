# Offline adaptive depth experiment

A small sound-speed interpolation error can still produce a large change in reported uncertainty.
In the wider local prototype sweep the largest uncertainty shift was 4.65 m. Keep the full measured
section for records, simulation and live processing. There is no new configuration switch. Only
callers that explicitly invoke this helper receive a proposed subset of the depth grid.

## Use on a working copy

`sonar/live/adaptive_depth.hpp` provides a standalone C++20 function. Supply a strictly increasing,
finite depth grid in metres, one or more complete rows of finite positive speeds in m/s, and a
finite nonnegative absolute tolerance in m/s. Each row uses the same depth grid. The first and
last depths are always retained. The returned indices apply to every supplied row. For example,
a section with one row per horizontal range can be sampled as follows.

```cpp
#include "sonar/live/adaptive_depth.hpp"

int main() {
  const std::vector<double> depth{0, 1, 3, 4, 8};
  const std::vector<double> speed{1500, 1501, 1503, 1504, 1508,
                                  1501, 1502, 1504, 1503, 1499};
  const auto selection = sonar::live::experimental::select_depth_knots(depth, speed, 0.0);
  // selection.indices = {0, 2, 4}, selection.max_speed_error = 0 m/s
  std::vector<double> sampled_depth, sampled_speed;
  for (auto i : selection.indices) sampled_depth.push_back(depth[i]);
  for (std::size_t row = 0; row < speed.size(); row += depth.size()) {
    for (auto i : selection.indices) sampled_speed.push_back(speed[row + i]);
  }
}
```

To study independent bearings, call once per bearing. To keep one shared grid across bearings,
pass all rows together. The helper has no access to records and does not handle other fields
such as uncertainty or bathymetry. Preserve those inputs separately. A per-bearing grid cannot
be written back as a section that requires a shared depth axis.

## Method and limits

The algorithm is ours. It links two original depths whenever a straight line between them
reconstructs every intermediate speed within tolerance in every row. Dynamic programming finds
a path with the fewest intervals. Equal-cost paths use the earliest predecessor at each endpoint.
The measured maximum error uses double precision. For bilinear interpolation, differences inside
each original cell are convex combinations of the four corner differences, up to rounding. This
argument gives no bound on gradients, ray paths, uncertainty or classification. Selection costs
at most O(rows × depths³) operations and O(depths) extra storage. It is intended for small depth
grids and offline comparisons.

Run the tests in a configured build with GoogleTest enabled.

```sh
cmake --build build --target test_adaptive_depth -j1
ctest --test-dir build -R '^AdaptiveDepth\.' --output-on-failure
```

## Evidence and scope

The synthetic input was the first `flank_12km_ocean_front` recording described in
[D-420 validation](D420_VALIDATION.md), with 24 bearings, 65 ranges and 41 depths. The SHA-256
of the range, depth and speed vectors concatenated as little-endian doubles was
`f325c4ff8f14a600dd6c1e4697af8e31ec87f5fb5ca559f075f8a18579b52cb2`. With a tolerance
of 0.0001 m/s and independent bearings, this helper reproduced every prototype index.
It retained 641 of 984 depth positions and the maximum speed difference was 0.000099907 m/s.

Hugging Face job `6b1d2310cc12545d65652930` timed the earlier prototype on 24 host threads.
Across two passes per variant, median table construction fell from 16.08 s to 12.11 s including
selection. All 1,944 probe statuses agreed. Among 1,630 mapped probes, the largest range and
uncertainty shifts were 0.000041 m and 3.53 m. This measures one range band, 11,600–12,000 m.

The separate local sensitivity sweep on that input used 361 query distances per bearing from
11,500 through 12,400 m, the earliest arrival and margins of 1 through 6 dB, with the same
prefix cache in both arms. All 60,648 statuses agreed. Of 27,742 mapped comparisons, 17 had an
uncertainty shift above 1 m, with maxima of 4.65 m in uncertainty and 0.1571 m in range.
Those correlated probes share a single water field. Wider validation on independent fields and
an end-to-end timing comparison are still needed before considering live use.
