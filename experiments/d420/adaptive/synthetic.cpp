#include "sonar/live/raytrace.hpp"
#include <random>
#include <iostream>
#include <iomanip>
#include <algorithm>
using namespace sonar::live;
int main(){
  std::mt19937 gen(3499);
  std::uniform_real_distribution<double> rnd(-1.,1.);
  std::cout<<std::hexfloat;
  std::vector<RayArrival> out;
  for(int it=0; it<40; ++it){
    std::vector<double> r{0., 135., 396., 510., 803., 932., 1290.}, z{0., 5., 8., 20., 40., 50., 74., 82., 110., 130., 175.};
    std::vector<double> c,bed;
    for (double x:r){
      bed.push_back(130.+19.*rnd(gen));
      for(double y:z) c.push_back(1490.+4.*rnd(gen)+0.02*y+x*0.001);
    }
    if(it%5==0) bed.clear();
    RaySection2D sec(r,z,c,bed,(it%3==0)?155.:0.);
    std::vector<double> ranges=r;
    for(int j=0;j<32;++j)ranges.push_back(980.+j*4.+rnd(gen));
    ranges.push_back(1010.);
    ranges.push_back(1010.);
    ranges.push_back(510.+1e-13);
    std::sort(ranges.begin(),ranges.end());
    RayBottom rock{true, 1650., 1.4, 0.3};
    SectionRayFan fan(sec, 35.+18.*rnd(gen), ranges, 0.95, 115, it%6, 10., rock, it%2 ? 10. :20.);
    for(std::size_t k=0;k<ranges.size();k++){
      for(double depth: {0.01, 1., 9., 45., 80., 110., 126., 135.}){
        out.clear(); fan.arrivals(k,depth,out);
        for(const auto& a:out) std::cout<<it<<' '<<k<<' '<<depth<<' '<<a.time<<' '<<a.p<<' '<<a.launch<<' '<<a.s_end<<' '<<a.amplitude<<' '<<a.grazing_surface<<' '<<a.grazing_bottom<<' '<<a.n_surface<<' '<<a.n_bottom<<' '<<a.caustic<<' '<<a.has_bottom_refl<<' '<<a.bottom_refl<<'\n';
      }
    }
  }
}
