#define main pilot
#include "bench.cpp"
#undef main
int main(){
  std::ifstream in("../allwater.bin",std::ios::binary);
  auto r=read(in,NR),z=read(in,NZ);
  std::ifstream mask("mask0.0001.bin",std::ios::binary);
  for(int k=0;k<NS;k++){
    auto c=read(in,NR*NZ);
    auto data=simplify(z,c);
    V keep;
    for(double v:z)if(mask.get()==1)keep.push_back(v);
    check(data.z==keep,"different selections");
  }
  std::cout<<"DP choices identical"<<std::endl;
}
