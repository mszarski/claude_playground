#include "sonar/io/record_file.hpp"
#include <chrono>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <filesystem>
#include <random>
#include <string>
using namespace sonar;
using namespace sonar::io;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){
 if(argc!=6) return 2;
 auto r=RecordReader(argv[1]).read(0);
 auto& s=r.samples;
 int store=std::atoi(argv[2]),iters=std::atoi(argv[3]),level=std::atoi(argv[4]);
 WriterOptions opts;
 opts.compression_level=level;
 if(store){
  s.storage=store==16?StorageType::Int16:StorageType::Int32;
  float peak=0;
  for(auto v:s.data)peak=std::max(peak,std::abs(v));
  s.storage_scale=std::ldexp(double(peak),store==16?-14:-30);
  // Include saturation, tie rounding, negative, and zero inputs.
  for(int i=0;i<16;++i)s.data[i]=float((i-8.5)*s.storage_scale);
  s.data[17]=float(peak*8); s.data[18]=-s.data[17];s.data[19]=-0.;
 }
 auto ns=[](auto t){return std::chrono::duration<double>(Clock::now()-t).count();};
 for(int rep=-1;rep<iters;++rep){
  for(int pass=0;pass<2;++pass){
   bool fast=(pass+(rep&1))%2;
   if(fast)setenv("FAST_IO","1",1);else unsetenv("FAST_IO");
   auto name=std::string(argv[5])+(fast?"-fast.h5":"-base.h5");
   auto t=Clock::now();
   { RecordWriter w(name,opts); w.write(r);w.close(); }
   auto write=ns(t);t=Clock::now();
   auto check=RecordReader(name).read(0);
   auto read=ns(t);
   if(!store && check.samples.data!=s.data) return 3;
   t=Clock::now();
   auto clone=check;
   double copy=ns(t);
   if(clone.samples.data!=check.samples.data)return 4;
   if(rep>=0)std::cout<<argv[5]<<' '<<store<<' '<<level<<' '<<rep<<' '<<fast<<' '<<write<<' '<<read<<' '<<copy<<' '<<std::filesystem::file_size(name)<<' '<<s.data.size()*4<<std::endl;
  }
 }
}
