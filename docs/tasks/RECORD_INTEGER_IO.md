# Integer record read experiment

The compressed real int16 case had a worse median read time on this shared VM,
even though six of seven paired runs improved. Treat compressed real data as
inconclusive. The largest gains were on complex integer recordings, where
HDF5 previously converted each member of a compound type to float.

The C++ reader checks that the dataset exactly matches the native integer
layout requested by the record. HDF5 still handles all filters. The reader
uses the end of the existing float buffer for the integer bytes and converts
them in forward order, including the existing single-precision scale. Other
layouts retain HDF5 conversion. No change to the writer, file format, storage
defaults or Python implementation. Converting a float recording to integer
storage for this benchmark introduces quantization. The comparison is
between two reads of the same quantized file.

## Host evidence

Linux, GCC 14.2, C++20, -O3, HDF5 1.14.5, one CPU thread. A disposable
harness switched between the original HDF5 conversion and the native path
on an open file. It timed RecordReader::read(0) after a warm-up, alternating
the order of seven pairs. Times are medians in milliseconds. The last column
takes the median of the seven within-pair ratios. The filesystem cache was
warm. These timings exclude simulation and file creation.

| Sample shape | Storage | Compression | HDF5 ms | Native ms | Paired speedup |
|---|---|---|---:|---:|---:|
| Complex 32 × 40507 | int16 | none | 56.11 | 3.05 | 18.46× |
| Complex 32 × 40507 | int32 | none | 14.13 | 2.17 | 6.45× |
| Complex 32 × 40507 | int16 | gzip 1 | 91.52 | 33.35 | 2.74× |
| Complex 32 × 40507 | int32 | gzip 1 | 49.34 | 35.94 | 1.40× |
| Real 96 × 143670 | int16 | none | 39.51 | 33.91 | 1.18× |
| Real 96 × 143670 | int32 | none | 42.00 | 35.86 | 1.18× |
| Real 96 × 143670 | int16 | gzip 1 | 168.88 | 174.94 | 1.08× |
| Real 96 × 143670 | int32 | gzip 1 | 172.34 | 169.49 | 1.02× |

All 16 tests in the C++ test_record_io executable passed before and after
the change. RecordIo.NativeIntegerDecodeMatchesHdf5ConversionBitForBit
checks both widths and both layouts against the fallback on the same
dataset, including clipped values, odd real lengths and non-unit scaling.
Run the test_record_io target from a configured host build to repeat it.

A separate scratch comparison checked decoded float bytes, storage tag,
scale and header-only reads across 216 generated three-channel records
(real and complex, both widths, scales 1, 0.23 and 1/32768, lengths 1, 2, 3,
17, 713 and 32767, compression levels 0, 1 and 5). All matched, as did six
alternate layout and filter fixtures including foreign byte order. Other
platforms and the full integration suite were outside this experiment.
