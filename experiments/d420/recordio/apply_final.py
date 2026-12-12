from pathlib import Path
p=Path("libs/io/src/record_file.cpp")
s=p.read_text().replace('#include <cstdio>', '#include <cstdio>\n#include <cstring>\n#include <span>')
i=s.index("}  // namespace\n\n// --- Writer")
s=s[:i]+'''template <typename I>
void decode_in_place(hid_t ds, hid_t mem, Samples& s) {
  static_assert(sizeof(I) <= sizeof(float));
  // Stage the words at the end of the output. Each float ends at or before
  // the end of its input word, so forward expansion preserves all unread bytes.
  auto buffer = std::as_writable_bytes(std::span{s.data});
  auto* src = buffer.last(s.data.size() * sizeof(I)).data();
  check(H5Dread(ds, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, src), "read samples");
  const auto scale = static_cast<float>(s.storage_scale);
  for (std::size_t i = 0; i < s.data.size(); ++i) {
    I word;
    std::memcpy(&word, src + i * sizeof(I), sizeof(I));
    s.data[i] = static_cast<float>(word) * scale;
  }
}

bool read_native_integers(hid_t ds, Samples& s) {
  if (s.data.empty() || (s.storage != StorageType::Int16 && s.storage != StorageType::Int32)) {
    return false;
  }
  Hid disk(H5Dget_type(ds), Kind::Type, "get samples type");
  Hid mem = sample_type(s.storage, s.is_complex());
  // Leave byte swapping, other compound layouts and mismatched tags to HDF5.
  if (H5Tequal(disk, mem) <= 0) return false;
  if (s.storage == StorageType::Int16) {
    decode_in_place<std::int16_t>(ds, mem, s);
  } else {
    decode_in_place<std::int32_t>(ds, mem, s);
  }
  return true;
}

'''+s[i:]
i=s.index("      // Always read as float32")
j=s.index("\n    }\n  }",i)
s=s[:i]+'      if (!read_native_integers(ds, s)) {\n'+'\n'.join('  '+line for line in s[i:j].splitlines()[1:])+'\n      }'+s[j:]
p.write_text(s)
