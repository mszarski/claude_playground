import numpy as np
from gpusonar import recon,flank,core
from gpusonar.sim import Scene, make_pose,simulate_ping
from gpusonar.sonar import SonarModel
import inspect,sys,hashlib
np.show_runtime()
BEARINGS=np.radians(np.arange(-40.,40.01,1.))
sonar=SonarModel.load('flank_32',{'receive':{'window':{'range':[100.,400.]}}})
scene=Scene().add_points([[40.,250.,0.],[-60.,320.,0.]],target_strength_db=10.)
rec=simulate_ping(sonar,make_pose(position=(0.,0.,0.), velocity=(1.5,0.,0.)),scene,environment={'sound_speed':1500.},sequence=0,time_ns=0,noise_rms=1e-5,rng=np.random.default_rng(5))
recon.prepare([rec])
x=rec.samples.array
print(hashlib.sha256(x).hexdigest(),x.dtype,np.fft.fft(x).dtype)
got=core.mvdr_beamform_cpp(rec.copy(),list(BEARINGS),keep_weights=True,batched=False)
d=got['weights']
cw=np.asarray(d['coeff'])
print('cw',cw[0,0,0,:3])
for variant in sys.argv[1:]:
 src=inspect.getsource(flank.mvdr_beamform)
 if variant=='cast':src=src.replace('b @ b.conj().T for b in blocks','(b @ b.conj().T).astype(np.complex128) for b in blocks')
 if variant=='outer':src=src.replace('b @ b.conj().T for b in blocks','b.astype(np.complex128) @ b.conj().T for b in blocks')
 if variant=="matmul":src=src.replace("b @ b.conj().T for b in blocks","np.matmul(b, b.conj().T, dtype=np.complex128) for b in blocks")
 if variant=='xk':src=src.replace('xk = np.fft.ifft(X * mask[None, :], axis=1)','xk = np.fft.ifft(X * mask[None, :], axis=1).astype(np.complex128)')
 if variant=='double':src=src.replace('X = np.fft.fft(x, axis=1)','X = np.fft.fft(x.astype(np.complex128), axis=1)')
 ns=dict(vars(flank));exec('from __future__ import annotations\n'+src,ns)
 want=ns['mvdr_beamform'](rec.copy(),BEARINGS,engine='numpy',keep_weights=True)
 nw=want.weights.coeff
 print(variant,'nw',nw[0,0,0,:3],'coeff',abs(cw-nw).max()/abs(nw).max(),'map',abs(got['data']-want.data).max()/abs(want.data).max())
 cpp=flank.MvdrWeights(cw,np.asarray(d['f_abs']),np.asarray(d['tau']),int(d['block']),want.weights.ranges)
 for b0,r in ((49,253.),(29,325.)):
  c=cpp.response(b0,r-.5,r+.5); n=want.weights.response(b0,r-.5,r+.5); q=abs(c-n)/(1e-6+1e-3*abs(n)); i=q.argmax()
  print(variant,b0,'ratio',q[i],'index',i,'cv',c[i],'nv',n[i], 'first',n[:3])
