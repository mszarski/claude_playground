# Host receiver memory use

These implementation choices are ours. They change temporary array sizes in the shared Python receiver used by both simulator engines. They do not change any scene settings, sampling rates or record fields.

## ADC

Quantisation still creates a separate result array and reads the input without modifying it. Looping in Python can cost more on short inputs. Only C-contiguous, real float32 frames above 65,536 samples take the blocked path. One 65,536-sample float32 temporary occupies 256 KiB. Each block uses the original NumPy expression, including its scalar promotion, rounding ties to even, asymmetric clipping limits and conversion to float32. Complex inputs retain the original treatment of signed zeros.

On a shared Linux VM on 12 December 2026 the original whole-frame quantiser took 179 ms and the blocked one took 67 ms of median process CPU time. This was an isolated quantisation check, not a whole-ping measurement. The input was a 32 × 914,583 float32 array from NumPy default_rng(12).uniform(-2, 2), with 24 bits and full scale 2.5. We used six calls each in alternating order, timing the call with time.process_time on one CPU. The block size is a memory tradeoff, not a tuning parameter of the receiver model.

The direct checks in tests/python/test_receiver_blocks.py cover block tails, half steps, clipping, storage metadata and the original array expression. They also bound the size of the temporary passed to rounding. In separate one-ping C++ host replays of point_grid_flank_32 and point_grid_fls_300k, the SHA-256 of the returned samples matched the respective pre-change results.
