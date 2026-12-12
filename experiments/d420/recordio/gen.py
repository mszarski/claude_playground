from pathlib import Path
s=Path('../../d420-perf/libs/io/src/record_file.cpp').read_text()
s=s.replace('#include <hdf5.h>', '''#include <hdf5.h>
#include <cstdlib>
#include <algorithm>
// Prototype ABI only. Use <libdeflate.h> and feature-detect in the production build.
extern "C" {
struct libdeflate_compressor;
libdeflate_compressor* libdeflate_alloc_compressor(int);
void libdeflate_free_compressor(libdeflate_compressor*);
std::size_t libdeflate_zlib_compress_bound(libdeflate_compressor*,std::size_t);
std::size_t libdeflate_zlib_compress(libdeflate_compressor*,const void*,std::size_t,void*,std::size_t);
}
''')
pos=s.index('}  // namespace\n\n// --- Writer')
s=s[:pos]+'''
// HDF5 shuffle applied at full sample width including any complex pair.
template<size_t N>
static void shuffle(const unsigned char* __restrict src,unsigned char* __restrict dst,size_t samples){
 for(size_t b=0;b<N;++b)for(size_t i=0;i<samples;++i)dst[b*samples+i]=src[i*N+b];
}

static void packed_write(hid_t ds,const Samples& s,int level){
 using C=libdeflate_compressor;
 std::unique_ptr<C,decltype(&libdeflate_free_compressor)> c(libdeflate_alloc_compressor(level),libdeflate_free_compressor);
 if(!c)throw std::bad_alloc();
 std::size_t n=std::size_t(s.n_samples);
 std::size_t count=n*s.stride();
 std::size_t width=storage_size(s.storage)*s.stride();
 std::size_t bytes=n*width;
 std::vector<unsigned char> tmp(bytes),packed(libdeflate_zlib_compress_bound(c.get(),bytes));
 std::vector<short> i16;
 std::vector<int> i32;
 if(s.storage==StorageType::Int16)i16.resize(count);
 if(s.storage==StorageType::Int32)i32.resize(count);
 for(std::int64_t row=0;row<s.n_channels;++row){
  const float* src=s.channel(row);
  const unsigned char* buf=reinterpret_cast<const unsigned char*>(src);
  auto fill=[&](auto& data){
   using I=typename std::decay_t<decltype(data)>::value_type;
   double inv=1./s.storage_scale;
   for(size_t i=0;i<count;++i){
    double val=std::nearbyint(static_cast<double>(src[i])*inv);
    data[i]=static_cast<I>(std::clamp(val,double(std::numeric_limits<I>::min()),double(std::numeric_limits<I>::max())));
   }
   buf=reinterpret_cast<const unsigned char*>(data.data());
  };
  if(s.storage==StorageType::Int16)fill(i16);
  if(s.storage==StorageType::Int32)fill(i32);
  switch(width){
   case 2:shuffle<2>(buf,tmp.data(),n);break;
   case 4:shuffle<4>(buf,tmp.data(),n);break;
   case 8:shuffle<8>(buf,tmp.data(),n);break;
   default: throw std::logic_error("Unsupported width");
  }
  auto k=libdeflate_zlib_compress(c.get(),tmp.data(),bytes,packed.data(),packed.size());
  if(!k)throw std::runtime_error("compression failed");
  hsize_t where[2]={static_cast<hsize_t>(row),0};
  check(H5Dwrite_chunk(ds,H5P_DEFAULT,0,where,k,packed.data()),"compressed row");
 }
}

'''+s[pos:]
s=s.replace('      switch (s.storage) {','''      if(impl_->options.compression_level==1 && std::getenv("FAST_IO")){
       packed_write(ds,s,1);
      } else switch (s.storage) {''')
Path('record_fast.cpp').write_text(s)
