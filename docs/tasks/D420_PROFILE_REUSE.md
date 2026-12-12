# D-420 profile lookup reuse

**Experiment, 2026-12-12. Source: ours.** Turning receivers and the scalar control showed
no clear speedup. The scalar control took 9.27 ms versus 8.99 ms in the local synthetic
trial below. Whole-ping timing, device runtime parity and integration remain open.

## What changes

The shared C++ and CUDA backprojection kernel spends time looking up the same profile
corners. Three opportunities preserve the existing interpolation and delay model.

- With a single sensor depth or an exact listed depth, the second plane has zero stride
  and zero weight. Read the first plane once. When the stride is nonzero, a missing
  path in a neighbouring plane must still reject the lookup even if its weight is zero.
- At transmit time, reuse the transmit leg at an identical receiver position. For
  azimuth-dependent profiles, compare the horizontal sign bits too. Signed zeros can
  select different azimuth blocks through `atan2`.
- Stop the receiver iteration if the updated delay equals the input exactly. The pose,
  residual and profile lookup would repeat at the same time. Otherwise retain three
  updates followed by a final evaluation at the arrival time. Keep the velocity
  calculation even when the delay is unchanged.

Scalar water without a profile uses a separate path. Grid spacing, profile table
construction and the separate Metal shader are unchanged.

## Verification

Run `ctest --test-dir <build> -R '^ProfileReuse[.]' --output-on-failure` after building
`test_profile_reuse`. The three GoogleTests passed before and after the change on CPU.
They cover a shadow on a distinct zero-weight plane, signed-zero azimuths and the
arrival-time split with stationary, moving and separated receivers. The production
host and CUDA translation units compiled locally with GCC and CUDA 13.0.88 (sm_89).
No GPU or Metal device ran these checks.

The following are exploratory CPU measurements from a standalone single-threaded
`reference_delay` harness (GCC -O3, 80,003 points per case, median of 12 measured
passes after warmups). Each row measures delay evaluation alone. A comparison of all
serialized result fields across the nine cases, including missing corners and table
boundaries, matched bit for bit on 720,027 inputs. Use whole-ping trials before
estimating user-visible savings.

| Synthetic case | Original ms | Reuse ms |
| --- | ---: | ---: |
| Turning receiver with trajectory residual | 45.97 | 46.83 |
| Scalar control | 8.99 | 9.27 |
| Turning receiver with shadows, 24 azimuths | 69.25 | 69.18 |
| Moving, 24 periodic azimuths | 54.22 | 43.07 |
| Moving, 24 clamped azimuths and exact depths | 47.76 | 36.36 |
| Moving, one sensor plane | 27.45 | 16.81 |
| Stop and hop, exact depths | 8.65 | 4.82 |
| Stationary, varied profile | 26.37 | 7.90 |
| Stationary, uniform profile | 27.17 | 8.18 |
