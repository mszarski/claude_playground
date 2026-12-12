# Host receiver memory use

These implementation choices are ours. They change temporary array sizes in the shared Python receiver used by both simulator engines. They do not change any scene settings, sampling rates or record fields.

## ADC

Quantisation still creates a separate result array and reads the input without modifying it. Looping in Python can cost more on short inputs. Only C-contiguous, real float32 frames above 65,536 samples take the blocked path. One 65,536-sample float32 temporary occupies 256 KiB. Each block uses the original NumPy expression, including its scalar promotion, rounding ties to even, asymmetric clipping limits and conversion to float32. Complex inputs retain the original treatment of signed zeros.

On a shared Linux VM on 12 December 2026 the original whole-frame quantiser took 179 ms and the blocked one took 67 ms of median process CPU time. This was an isolated quantisation check, not a whole-ping measurement. The input was a 32 × 914,583 float32 array from NumPy default_rng(12).uniform(-2, 2), with 24 bits and full scale 2.5. We used six calls each in alternating order, timing the call with time.process_time on one CPU. The block size is a memory tradeoff, not a tuning parameter of the receiver model.

The direct checks in tests/python/test_receiver_blocks.py cover block tails, half steps, clipping, storage metadata and the original array expression. They also bound the size of the temporary passed to rounding. In separate one-ping C++ host replays of point_grid_flank_32 and point_grid_fls_300k, the SHA-256 of the returned samples matched the respective pre-change results.

## Real white noise and receiver self-noise

A parallel draw can allocate worker buffers as well as the output, so this is not a 32 MiB limit on total memory. The receiver allocates one full result, reuses a buffer of at most 4,194,304 float64 draws (32 MiB) and delegates each block to the existing parallel_normal generator. The latter also supplies its serial fallback. Small frames, non-contiguous inputs, other sample types and custom generators retain the original whole-frame expressions. The complex, spectrum-shaped and fitted-noise calculations are unchanged.

Sample order matters. The white noise term is added in float64 and the sum rounded to float32. Self-noise rounds to float32 first and then adds. The dedicated self-noise generator still follows its own sequence. The regression checks compare both sample bits and subsequent generator state, including a buffered half-word, a partial final block and a non-PCG generator.

On 12 December 2026 we replayed one ping each of point_grid_flank_32 and point_grid_fls_300k in that order, using the C++ simulator engine on one Linux CPU. Python's resource.getrusage(resource.RUSAGE_SELF).ru_maxrss after the second ping fell from 1,529 MiB with blocked ADC alone to 1,295 MiB with blocked noise as well. This was one process per variant. The sample SHA-256 for both scenes agreed with the pre-change results. The 32-channel scene has no noise enabled and serves as the unchanged control.
