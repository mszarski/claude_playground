#define main pilot
#include "bench.cpp"
#undef main
#include <limits>
int main(){
  std::ifstream in("../allwater.bin",std::ios::binary);
  auto r=read(in,NR),z=read(in,NZ);
  for(int k=0;k<NS;k++){
    auto c=read(in,NR*NZ);
    for(int mode=0;mode<=1;mode++){
      auto data=mode?simplify(z,c):Data{z,c};
      RaySection2D sec(r,std::move(data.z),std::move(data.c),{},400.);
      RangeMappingOptions opt;
      opt.step=10.;opt.target_depth=4.;opt.depth_lo=2.;opt.depth_hi=300.;opt.rays=2001;
      const auto start=std::clock();
      auto table=build_section_range_map(sec,20.,1501.6666666666667,11600.,12000.,opt);
      std::cerr<<k<<' '<<mode<<' '<<double(std::clock()-start)/CLOCKS_PER_SEC<<std::endl;
      for(int m:{-1,1,2,3,4,5,6}){
        std::cout<<std::setprecision(14)<<k<<' '<<mode<<' '<<m;
        for(int i=0;i<=360;i++){
          auto p=table->map(11500.+2.5*i,m<0?std::numeric_limits<double>::infinity():double(m));
          std::cout<<' '<<p.range<<' '<<p.sigma<<' '<<int(p.status);
        }
        std::cout<<std::endl;
      }
    }
  }
}
