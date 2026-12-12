#include "sonar/live/raytrace.hpp"
#include "sonar/live/range_map.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <omp.h>

using namespace sonar::live;
using V = std::vector<double>;
constexpr int NR=65, NZ=41, NS=24, NP=81;
constexpr double tol=1e-4;
void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
V read(std::ifstream& in,size_t n) {
  V v(n);
  check(bool(in.read(reinterpret_cast<char*>(v.data()),sizeof(double)*n)),"missing data");
  for(double x:v)check(std::isfinite(x),"non-finite input");
  return v;
}
struct Data { V z,c; double error=0.; };
// Shortest subsequence preserving the original piecewise bilinear field
// within tol, measured at every original knot of the section.
Data simplify(const V& z,const V& c) {
  std::array<int,NZ> cost{},prev{};
  for(int j=1;j<NZ;++j) {
    cost[j]=NZ+1;
    for(int i=0;i<j;++i){
      if(cost[i]+1>=cost[j])continue;
      bool fits=true;
      for(int k=i+1;k<j&&fits;++k){
        const double f=(z[k]-z[i])/(z[j]-z[i]);
        for(int q=0;q<NR*NZ;q+=NZ){
          if(std::abs(c[q+i]+(c[q+j]-c[q+i])*f-c[q+k])>tol){fits=false;break;}
        }
      }
      if(fits){cost[j]=1+cost[i];prev[j]=i;}
    }
  }
  std::vector<int> keep;
  for(int j=NZ-1;j>=0;j=j==0?-1:prev[j])keep.push_back(j);
  std::reverse(keep.begin(),keep.end());
  Data result;
  for(int j:keep)result.z.push_back(z[j]);
  for(int q=0;q<NR*NZ;q+=NZ){
    for(int j:keep)result.c.push_back(c[q+j]);
    for(size_t l=1;l<keep.size();++l){
      int i=keep[l-1],j=keep[l];
      for(int k=i+1;k<j;++k){
        const double t=(z[k]-z[i])/(z[j]-z[i]);
        result.error=std::max(result.error,std::abs(std::lerp(c[q+i],c[q+j],t)-c[q+k]));
      }
    }
  }
  return result;
}
struct Sample {double r,s; int status; bool operator==(const Sample&)const=default;};
using Samples=std::array<std::array<Sample,NP>,NS>;
double percentile(V x,double p){
  std::sort(x.begin(),x.end());
  double t=p*(x.size()-1);
  return std::lerp(x.at(std::floor(t)),x.at(std::ceil(t)),t-std::floor(t));
}
int main(int argc,char** argv){
  check(argc>=2,"usage: bench allwater.bin [repeats] [smoke]");
  const int repeats=argc>2?std::stoi(argv[2]):2;
  bool smoke=argc>3&&std::string(argv[3])=="smoke";
  check(repeats>0,"bad repeats");
  std::ifstream in(argv[1],std::ios::binary);
  const V r=read(in,NR),z=read(in,NZ);
  for(int j=0;j<NZ;++j)check(z[j]==j*10.,"unexpected depths");
  check(r.front()==0.&&r.back()>=12000.&&std::is_sorted(r.begin(),r.end()),"unexpected ranges");
  std::array<V,NS> c;
  for(auto& x:c)x=read(in,NR*NZ);
  check(in.peek()==EOF,"unexpected file size");
  V times[2];
  Samples first[2]{};
  std::cout<<std::setprecision(12)<<"threads "<<omp_get_max_threads()<<" smoke "<<smoke<<" tolerance "<<tol<<std::endl;
  for(int pass=0;pass<2*repeats;++pass){
    const int mode=(pass%2)^(pass/2%2);
    std::array<double,NS> err{};
    std::array<int,NS> knots{};
    Samples result{};
    const double wall=omp_get_wtime();
    auto cpu=std::clock();
    #pragma omp parallel for schedule(dynamic,1)
    for(int k=0;k<NS;++k) {
      auto data=mode?simplify(z,c[k]):Data{z,c[k]};
      err[k]=data.error;
      knots[k]=static_cast<int>(data.z.size());
      RaySection2D sec(r,std::move(data.z),std::move(data.c),{},400.);
      RangeMappingOptions opt;
      opt.step=10.;opt.target_depth=4.;opt.depth_lo=2.;opt.depth_hi=300.;opt.rays=smoke?51:2001;
      const double start=smoke?100.:11600.;
      auto table=build_section_range_map(sec,20.,1501.6666666666667,start,start+400.,opt);
      for(int i=0;i<NP;++i) {
        auto p=table->map(start+200.+2.5*i,3.);
        result[k][i]={p.range,p.sigma,int(p.status)};
      }
    }
    const double dt=omp_get_wtime()-wall;
    const double cpu_s=double(std::clock()-cpu)/CLOCKS_PER_SEC;
    const double max_error=*std::max_element(err.begin(),err.end());
    check(max_error<=tol+1e-10,"interpolation bound failed");
    if(times[mode].empty())first[mode]=result;
    else check(result==first[mode],"repeatability failure");
    times[mode].push_back(dt);
    std::cout<<"pass "<<pass<<" mode "<<(mode?"adaptive":"original")<<" wall_s "<<dt<<" cpu_s "<<cpu_s<<" mean_knots "<<std::accumulate(knots.begin(),knots.end(),0.)/NS<<" max_speed_delta "<<max_error<<std::endl;
  }
  V dr,ds;
  int changes=0;
  for(int k=0;k<NS;++k)for(int i=0;i<NP;++i){
    auto a=first[0][k][i],b=first[1][k][i];
    changes+=a.status!=b.status;
    if(a.status!=1||b.status!=1)continue;
    check(std::isfinite(a.r+b.r+a.s+b.s)&&a.s>=0.&&b.s>=0.,"invalid sample");
    dr.push_back(std::abs(a.r-b.r));ds.push_back(std::abs(a.s-b.s));
  }
  check(!dr.empty(),"no mapped probes");
  std::cout<<"mapped "<<dr.size()<<" status_changes "<<changes<<" median_wall_speedup "<<percentile(times[0],.5)/percentile(times[1],.5)<<std::endl;
  for(double p:{.5,.95,1.})std::cout<<"quantile "<<p<<" range_delta_m "<<percentile(dr,p)<<" sigma_delta_m "<<percentile(ds,p)<<std::endl;
  if(!smoke){
    check(dr.size()==1630&&changes==0,"mapped probe regression");
    // Descriptive local reproduction bounds. No claim on absolute accuracy.
    check(percentile(dr,1.)<.001&&percentile(ds,1.)<4.,"different from local sweep; inspect drift");
  }
  std::cout<<"BENCH_OK"<<std::endl;
}
