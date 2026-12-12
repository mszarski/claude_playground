#include "sonar/io/record_file.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
using namespace sonar;
using namespace sonar::io;
using Clock=std::chrono::steady_clock;
void compare(std::string path,int reps) {
 RecordReader reader(path);
 unsetenv("NATIVE_IO");
 auto ref=reader.read(0);
 for(int i=-1;i<reps;++i){
  for(int j=0;j<2;++j){
   bool fast=(j+(i&1))%2;
   if(fast)setenv("NATIVE_IO","1",1);else unsetenv("NATIVE_IO");
   auto t=Clock::now();
   auto got=reader.read(0);
   double elapsed=std::chrono::duration<double>(Clock::now()-t).count();
   if(got.samples.data.size()!=ref.samples.data.size() || got.samples.storage!=ref.samples.storage || got.samples.storage_scale!=ref.samples.storage_scale||
      std::memcmp(got.samples.data.data(),ref.samples.data.data(),ref.samples.data.size()*sizeof(float)))throw std::runtime_error("mismatch "+path);
   if(i>=0) std::cout<<path<<" "<<i<<" "<<fast<<" "<<elapsed<<std::endl;
  }
 }
 if(!reader.read(0,false).samples.data.empty())throw std::runtime_error("metadata-only read loaded samples");
}
int main(int argc,char** argv){
 for(int i=1;i<argc;++i)compare(argv[i],7);
 std::mt19937 rng(1249);
 for(auto kind:{SampleKind::RealPassband,SampleKind::ComplexBaseband})
  for(auto ty:{StorageType::Int16,StorageType::Int32}){
   for(auto scale:{1.,0.23,1.0/32768.0}){
    for(int len:{1,2,3,17,713,32767}){
     PingRecord r;
     auto& s=r.samples;
     s.resize(3,len,kind);
     s.storage=ty;s.storage_scale=scale;
     auto mag=ty==StorageType::Int16?38000.:2200000000.;
     for(auto& x:s.data)x=std::uniform_real_distribution<double>(-mag,mag)(rng)*scale;
     if(s.data.size()>=6)for(int i=0;i<6;++i)s.data[i]=float((i-2.5)*scale);
     for(int level:{0,1,5}){
      WriterOptions o;o.compression_level=level;
      {RecordWriter w("edge.h5",o);w.write(r);w.close();}
      compare("edge.h5",0);
     }
    }
   }
  }
 std::cerr<<"PASS 216 edge records and canonical benchmark files\n";
}
