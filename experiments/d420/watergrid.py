import numpy as np
from gpusonar.config import load_scenario_config
from gpusonar.sim.bellhop import OceanEnvironment
from gpusonar.sim.ocean_fronts import RangeAzimuthOcean
from gpusonar import RecordReader
from scipy.interpolate import RegularGridInterpolator
cfg=load_scenario_config('flank_12km_ocean_front')
e=cfg['environment']; p=cfg['propagation']
base=OceanEnvironment(e['water_depth'],np.array(e['profile']['depth']),np.array(e['profile']['speed']),bottom=e['bottom'])
o=RangeAzimuthOcean.from_config(base,**{k:p[k] for k in ('front','internal_waves','azimuth_step_deg')})
s=RecordReader('../work/full-control.h5').read(0).environment.section
r=np.array(s.range);z=np.array(s.depth);a=np.array(s.azimuth);v=np.array(s.speed).reshape(len(a),len(r),len(z))
print('grid',v.shape,r[-1])
def water(az,ranges,depths=z):
 x=np.cos(az[:,None])*ranges
 y=np.sin(az[:,None])*ranges
 return o.speed_at_xy(x,y,depths,t=0)
def stats(name,err):
 d=np.abs(err)
 print(name, 'rms %.4f p95 %.4f max %.4f'%(np.sqrt((d*d).mean()),np.percentile(d,95),d.max()),flush=True)
stats('node',water(a,r)-v)
stats('midrange',water(a,(r[1:]+r[:-1])/2)-(v[:,1:]+v[:,:-1])/2)
az=np.deg2rad(np.arange(30.,150.1,1.))
ref=water(az,r)
for n in [12,24,48,96]:
 angles=np.arange(n)*2*np.pi/n
 samples=water(angles,r)
 u=az*n/(2*np.pi)
 lo=np.floor(u).astype(int); w=(u-lo)[:,None,None]
 lin=(1-w)*samples[lo]+w*samples[(lo+1)%n]
 snap=samples[np.floor(u+.5).astype(int)%n]
 stats(str(n)+' linear',lin-ref)
 stats(str(n)+' nearest',snap-ref)
 if n==24:
  stats('two methods',lin-snap)
  for item in cfg['scene']:
   x,y,_=np.mean(item['positions'],axis=0)
   theta=np.arctan2(y,x)
   j=theta*n/(2*np.pi); b=int(j); f=j-b
   true=water(np.array([theta]),r)[0]
   print(item['label'],np.rad2deg(theta))
   use=r<=np.hypot(x,y)
   stats("path linear",(samples[b]*(1-f)+samples[b+1]*f-true)[use])
   stats("path nearest",(samples[round(j)]-true)[use])
   stats('linear',samples[b]*(1-f)+samples[b+1]*f-true)
   stats('nearest',samples[round(j)]-true)
