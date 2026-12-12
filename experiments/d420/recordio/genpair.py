from pathlib import Path
s=Path('record_read.cpp').read_text()
s=s.replace('#include <hdf5.h>', '''#include <hdf5.h>
// Prototype ABI only. Use <libdeflate.h> and feature-detect in the production build.
extern "C" {
struct libdeflate_decompressor;
libdeflate_decompressor* libdeflate_alloc_decompressor();
void libdeflate_free_decompressor(libdeflate_decompressor*);
int libdeflate_zlib_decompress(libdeflate_decompressor*,const void*,std::size_t,void*,std::size_t,std::size_t*);
}
''')
p=s.index('template<class I>\nvoid read_native')
s=s[:p]+'''
template <size_t N>
void unshuffle(const unsigned char* __restrict src, unsigned char* __restrict dst, size_t n) {
  for(size_t i=0;i<n;++i)for(size_t b=0;b<N;++b)dst[i*N+b]=src[n*b+i];
}

bool read_packed(hid_t ds, hid_t mem, const Samples& s, unsigned char* target) {
  // Only accept the writer's native type, row chunk layout, and exact filter order.
  Hid opts(H5Dget_create_plist(ds),Kind::Plist,"get dataset properties");
  if(H5Pget_layout(opts)!=H5D_CHUNKED || H5Pget_nfilters(opts)!=2)return false;
  hsize_t chunk[2]={};
  auto n=static_cast<size_t>(s.n_samples);
  if(H5Pget_chunk(opts,2,chunk)!=2||chunk[0]!=1||chunk[1]!=n)return false;
  size_t width=s.stride()*storage_size(s.storage);
  if(width!=H5Tget_size(mem)||n==0||n>64*1024*1024/width)return false;
  size_t nr=1;
  unsigned val=0;
  if(H5Pget_filter2(opts,0,nullptr,&nr,&val,0,nullptr,nullptr)!=H5Z_FILTER_SHUFFLE
       ||nr!=1||val!=width)return false;
  nr=1;
  if(H5Pget_filter2(opts,1,nullptr,&nr,&val,0,nullptr,nullptr)!=H5Z_FILTER_DEFLATE)return false;
  using D=libdeflate_decompressor;
  std::unique_ptr<D,decltype(&libdeflate_free_decompressor)> dec(libdeflate_alloc_decompressor(),libdeflate_free_decompressor);
  if(!dec)return false;
  size_t bytes=n*width;
  std::vector<unsigned char> data(bytes),packed(bytes+bytes/8+256);
  for(std::int64_t row=0;row<s.n_channels;++row){
    hsize_t where[2]={static_cast<hsize_t>(row),0};
    hsize_t sz=0;
    if(H5Dget_chunk_storage_size(ds,where,&sz)<0||sz==0||sz>packed.size())return false;
    uint32_t skip=0;
    if(H5Dread_chunk(ds,H5P_DEFAULT,where,&skip,packed.data())<0||skip)return false;
    size_t actual=0;
    if(libdeflate_zlib_decompress(dec.get(),packed.data(),sz,data.data(),bytes,&actual)!=0||actual!=bytes)return false;
    switch(width){
      case 2:unshuffle<2>(data.data(),target,n);break;
      case 4:unshuffle<4>(data.data(),target,n);break;
      case 8:unshuffle<8>(data.data(),target,n);break;
      default:return false;
    }
    target+=bytes;
  }
  return true;
}
'''+s[p:]
s=s.replace('  check(H5Dread(ds, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes)', '  if(!read_packed(ds,mem,s,bytes))check(H5Dread(ds, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes)')
s=s.replace('(s.storage!=StorageType::Int16 && s.storage!=StorageType::Int32)','(s.storage!=StorageType::Float32 && s.storage!=StorageType::Int16 && s.storage!=StorageType::Int32)')
s=s.replace('  if (s.storage == StorageType::Int16) read_native', '  if (s.storage == StorageType::Float32)return read_packed(ds,mem,s,reinterpret_cast<unsigned char*>(s.data.data()));\n  if (s.storage == StorageType::Int16) read_native')
Path('record_pair.cpp').write_text(s)
