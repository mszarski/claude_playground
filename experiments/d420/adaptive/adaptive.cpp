#include "sonar/live/raytrace.hpp"
#include "sonar/live/range_map.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <ctime>
using namespace sonar::live;
int main(int argc,char **argv){ std::ifstream mask(argv[1],std::ios::binary);
 std::ifstream in("../allwater.bin",std::ios::binary);
 auto read=[&](int n){std::vector<double> x(n); in.read((char*)x.data(),8*n);return x;};
 auto r=read(65),z=read(41); for(int k=0;k<24;++k){auto c=read(65*41);
 if(!in)return 2;
 { int dr=10,dz=0; char keep[41]; if(!mask.read(keep,41)) return 3;
  std::vector<double> zz,cc;
  for(int i=0;i<65;i++)for(int j=0;j<41;j++)if(keep[j]){
    if(i==0)zz.push_back(z[j]);
    cc.push_back(c[41*i+j]);
  }
  RaySection2D sec(r,zz,cc,{},400.);
  RangeMappingOptions o;
  o.step=dr;o.target_depth=4;o.depth_lo=2;o.depth_hi=300;
  auto start=clock();
  auto tab=build_section_range_map(sec,20.,1501.6666666666667,11600.,12000.,o);
  std::cout<<std::setprecision(14)<<k<<" "<<dr<<" "<<dz<<" "<<zz.size()<<" "<<double(clock()-start)/CLOCKS_PER_SEC;
  for(int i=0;i<81;i++){
    auto result=tab->map(11800.+2.5*i,3.);
    std::cout<<' '<<result.range<<' '<<result.sigma<<' '<<int(result.status);
  }
  std::cout<<std::endl;
 }
}
}
