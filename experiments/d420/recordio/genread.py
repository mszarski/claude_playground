from pathlib import Path
s=Path('../../d420-perf/libs/io/src/record_file.cpp').read_text().replace('#include <hdf5.h>', '#include <hdf5.h>\n#include <cstring>\n#include <cstdlib>')
pos=s.index('}  // namespace\n\n// --- Writer')
s=s[:pos]+'''
template<class I>
void read_native(hid_t ds, hid_t mem, Samples& s) {
  static_assert(sizeof(I) <= sizeof(float));
  // Store raw bytes at the end of the output. For 16-bit input each decoded
  // float consumes two more bytes, meeting the source at the final sample.
  const auto count = s.data.size();
  auto* bytes = reinterpret_cast<unsigned char*>(s.data.data()) + count * (sizeof(float) - sizeof(I));
  check(H5Dread(ds, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes), "read integer samples");
  const float scale = static_cast<float>(s.storage_scale);
  for (size_t i=0; i<count; ++i) {
    I word;
    std::memcpy(&word, bytes + i * sizeof(I), sizeof(I));
    s.data[i] = static_cast<float>(word) * scale;
  }
}

bool try_read_native(hid_t ds, Samples& s) {
  if (!std::getenv("NATIVE_IO") || s.data.empty() ||
      (s.storage!=StorageType::Int16 && s.storage!=StorageType::Int32)) return false;
  Hid disk(H5Dget_type(ds), Kind::Type, "get storage type");
  Hid mem=sample_type(s.storage,s.is_complex());
  // Let HDF5 handle any noncanonical layout, endian swap or mismatched metadata.
  if (H5Tequal(mem,disk) <= 0) return false;
  if (s.storage == StorageType::Int16) read_native<std::int16_t>(ds,mem,s);
  else read_native<std::int32_t>(ds,mem,s);
  return true;
}

'''+s[pos:]
start=s.index('      // Always read as float32')
end=s.index('\n    }\n  }',start)
block=s[start:end].replace('Always read','Read')
s=s[:start]+'      if (!try_read_native(ds,s)) {\n'+'\n'.join('  '+l for l in block.splitlines())+'\n      }'+s[end:]
Path('record_read.cpp').write_text(s)
