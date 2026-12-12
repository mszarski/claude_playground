# Isolated record I/O benchmarks

These are local, single-thread Linux prototypes. They modify generated files in this scratch folder only. The integration branch and its binaries have no dependency on this code. Source is the D-420 implementation of `libs/io/src/record_file.cpp` from the sibling checkout. The simulator writes gzip level 1 when an output file is requested. The live logger defaults to uncompressed.

## Limits and recommended sequence

On the original floating-point recordings, the libdeflate writer produced files between 0.35% smaller and 1.14% larger. The largest increase for an integer test was 1.98%. The standard reader occasionally took longer on these new files. Logical data and metadata were bitwise equal across each tested pair. The compressed bytes and file sizes can differ. All timings here cover record operations on a shared VM with a warm filesystem cache. They exclude the simulator, analysis and physical disk durability guarantees. No GPU, Metal or other operating system was tested.

1. First consider the existing-library integer reader. Feed HDF5 the native integer storage type for canonical files, then convert in place. The read destination is the tail of the existing float buffer. Advancing forward leaves each unread word intact even at odd lengths. Use the exact input type guard. Other layouts go through ordinary HDF5 conversion. This path is independent of libdeflate and brings no benefit to float recordings.
2. Separately consider opt-in libdeflate for compressed I/O. The writer shuffles each channel at the full scalar or complex sample width, emits a standard zlib stream and writes one HDF5 chunk. It processes integer storage one channel at a time. The optional reader only handles recognized native rows with exactly the shuffle and deflate filters. It falls back to HDF5 on unrecognized filter settings, skipped filters or incomplete decoding. This benchmark uses Debian libdeflate 1.23 from libdeflate0 (MIT/Expat) and HDF5 1.14.5. The only installed libdeflate package here is the runtime, so the experiments declare the C ABI in scratch files. Production would require the official header, feature detection, dependency review, project documentation and tests on supported systems. Keep classic HDF5 handling for unsupported builds, alternate storage and live or concurrently modified files. Direct raw chunk reads assume static files throughout size negotiation and data transfer. Preserve the existing reader for untrusted or changing input until the direct path gets dedicated validation.
3. There is no change to record ownership or deep-copy semantics. The `runs.log` columns also capture one record copy as a timing control. The copy arms use identical code and differences there reflect measurement noise.

## Measurements

Sources are `runs.log` (five alternating timed pairs plus warm-up), `read.log`, `rawread.log` and `sweep.log` (seven alternating timed pairs plus warm-up). Times below are medians in milliseconds. Writer timings include creating, writing and closing a single-ping file. Reader timings cover one call on an open file.

| Original float recording | Standard write | Fast write | Size change | Standard read of standard file | Fast read of same file | Fast read of new file |
|---|---:|---:|---:|---:|---:|---:|
| 32-channel complex, no wind | 398.89 | 171.02 | +0.48% | 41.58 | 17.45 | 20.53 |
| 32-channel complex, wind | 257.67 | 102.98 | +0.51% | 38.77 | 20.65 | 26.57 |
| 128-channel complex FLS terrace | 543.25 | 216.70 | +1.14% | 99.21 | 49.45 | 61.07 |
| 96-channel real historical | 1258.17 | 504.44 | −0.35% | 254.89 | 141.44 | 141.50 |

Integer tests take the original array, choose an ADC scale and add explicit tie, zero and clipping samples. They compare the resulting standard quantized data against the experimental code. Quantizing float recordings is itself lossy. The speedups preserve the standard integer result.

| Integer fixture | Standard raw | In-place raw | Standard gzip | In-place gzip |
|---|---:|---:|---:|---:|
| Complex int16 | 79.18 | 4.25 | 111.65 | 43.34 |
| Complex int32 | 14.33 | 2.35 | 56.92 | 41.81 |
| Real int16 | 42.50 | 35.90 | 198.18 | 186.38 |
| Real int32 | 64.21 | 34.17 | 193.89 | 174.39 |

Both the original package and h5py independently read all eight writer pairs. `verify.py` compares sample bytes, dtypes, record scale and storage, dataset contents, attributes, names, object types, compression, shuffle and chunk dimensions. Reader checks covered 216 records varying scalar or complex layout, int16 or int32, three scales, six lengths and three compression levels. All sample bytes matched, including warm-ups. All header-only reads left sample data empty. Additional paired decoder cases used big-endian data, alternate chunk width, Fletcher32, an unshuffled compressed file, uncompressed data and one skipped-filter row.

## Local reproduction

Run in `/workspace/work/recordio` with the existing build and four sibling recordings. The absolute locations in the scripts are specific to this VM. Rerunning overwrites benchmark logs and generated fixtures only inside this folder. About 550 MB of temporary scratch space is needed. Use the commands sequentially.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/d420-perf/python TMPDIR="$PWD" MPLCONFIGDIR="$PWD/mpl"
bash build.sh
bash run.sh >runs.log 2>verify.log
bash buildread.sh
./reader {full-control,historic}-{16,32}-base.h5 >read.log 2>read.err
bash raw.sh
bash pair.sh
../host/bin/python fixtures.py
./pair check-*.h5 >check.log 2>check.err
../host/bin/python summarize.py >results.txt
```

The original file is compiled with a runtime branch for each scratch comparison. `FAST_IO` selects the writer in `record_fast.cpp` and `NATIVE_IO` selects the reader in `record_read.cpp` or `record_pair.cpp`. The harness alternates these internally. The prototype environment variables are absent from the project.
