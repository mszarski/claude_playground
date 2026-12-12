#include "sonar/recon/backproject_kernel.hpp"
#include <vector>
#include <iostream>
#include <ctime>
#include <fstream>
using namespace sonar;
using namespace sonar::recon;
__attribute__((noinline)) void run(const BpGroup&g, const BpProfileTable*p, const std::vector<Vec3d>&xs, std::vector<RefDelay>&rs, bool hop,const TrajectoryAccess&a){
 for(size_t i=0;i<xs.size();++i)rs[i]=reference_delay(g,xs[i],hop,0,a,p);
}
int main(int argc,char**argv){
 std::vector<Vec3d> xs;
 for(int i=0;i<80000;++i)xs.emplace_back(0.1*((i*421)%60000)-3000.,0.1*((i*271)%100000)-5000.,(i%1201)*0.1);
 xs.emplace_back(0.,0.,10.);
 xs.emplace_back(0.,6000.,120.);
 xs.emplace_back(0.,6000.01,100.);
 std::vector<RefDelay> rs(xs.size());
 std::ofstream f(argv[1],std::ios::binary);
 for(int c=0;c<9;++c){
 BpGroup g{};
 g.sound_speed=1500;g.sample_rate=18000;g.carrier=32000;g.tx_pos=g.rx_pos={0.,0.,10.};
 g.static_attitude=1;g.rot0=rotation_ned(0.,0.,0.);
 if(c>=2)g.rx_vel={3.,1.,0.};
 if(c==5||c==6){g.static_attitude=0;g.rx_rates={0.001,0.002,0.01};g.ref_lever={0.2,1.,0.3};g.rx_vel.z=0.8;}
 TrajectoryAccess a{};
 Vec3f residual[]={{0,0,0},{.001F,.003F,.002F},{.002F,0,0}};
 if(c==5){g.traj_count=3;g.traj_dt=4.;a.table=residual;a.mode=static_cast<PositionLookup>(1);}
 BpProfileTable p{};
 p.c_ref=1500;p.n_zs=c>=4 ? 3:1;p.zs0=c>=4 ? 0:10;p.dzs=10;p.nz=13;p.dz=10;p.nr=601;p.dr=10;
 if(c==4||c==7){p.zs_exact=1;p.zs_nodes[1]=10;p.zs_nodes[2]=20;}
 if(c==3||c==4||c==6){p.n_az=24;p.daz=2*3.141592653589793/24;p.az_periodic=c!=4;}
 std::vector<float> e(p.n_zs*p.nz*p.nr*p.n_az),d(e.size());
 if(c>0)for(int i=0;i<(int)e.size();++i){e[i]=0.000001F*(i%197);d[i]=0.00001F*(i%241);if(c==6&&i%379==0)d[i]=kNaN;}
 p.dsin=d.data();p.excess=e.data();
 for(int rep=0;rep<4;++rep){
 auto start=std::clock();
 run(g,c==8?nullptr:&p,xs,rs,c==7,a);
 std::cout<<c<<" "<<rep<<" "<<1.e3*(std::clock()-start)/CLOCKS_PER_SEC<<"\n";
 }
 for(const auto&r:rs){
 auto write=[&](const auto&x){f.write(reinterpret_cast<const char*>(&x),sizeof(x));};
 write(r.tau);write(r.r_tx);write(r.r_rx);write(r.v);write(r.w);write(r.n0);write(r.frac0);write(r.phase0);write(r.c_rx);write(r.tx_dir);
 }
 }
}
