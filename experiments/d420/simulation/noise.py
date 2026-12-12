"""Scratch-only receiver experiment. Keeps arithmetic order and checks generator state."""
import inspect,sys,runpy,hashlib
import numpy as np
import gpusonar as gs
from gpusonar.sim import simulator, receiver, parallel_normal
from adc import tiled
orig_noise=receiver.add_noise

def add_block(x,scale,g,precast=False):
    if x.dtype!=np.float32 or not x.flags.c_contiguous or scale<=0:
        if precast: return x + (scale*g.standard_normal(x.shape)).astype(x.dtype)
        return orig_noise(x,scale,g)
    y=np.empty_like(x)
    z=x.ravel()
    out=y.ravel()
    n=1<<22
    noise=np.empty(min(z.size,n),np.float64)
    for i in range(0,z.size,n):
        v=z[i:i+n]
        d=out[i:i+n]
        t=noise[:v.size]
        parallel_normal.standard_normal(g,t)
        np.multiply(t,scale,out=t)
        if precast:
            np.copyto(d,t,casting='unsafe')
            np.add(v,d,out=d)
        else:
            np.add(v,t,out=d)
    return y

def patch():
    source=inspect.getsource(simulator.simulate_ping)
    old='samples = samples + (np.sqrt(n0 * fs_self / 2.0) * g.standard_normal(samples.shape)).astype(samples.dtype)'
    assert source.count(old)==1
    source=source.replace(old,'samples = add_block(samples, np.sqrt(n0 * fs_self / 2.0), g, precast=True)')
    namespace=dict(vars(simulator),add_block=add_block)
    exec('from __future__ import annotations\n'+source,namespace)
    simulator.simulate_ping=namespace['simulate_ping']
    receiver.add_noise=add_block
    receiver.quantise=tiled

if __name__=='__main__':
    if sys.argv[1]=='verify':
        for precast in (True,False):
            for seed in (1,17,45):
                x=np.random.default_rng(seed*10).standard_normal((7,800001),dtype='f4')
                a,b=np.random.default_rng(seed),np.random.default_rng(seed)
                scale=0.00019
                ref=x+(scale*a.standard_normal(x.shape)).astype('f4') if precast else orig_noise(x,scale,a)
                out=add_block(x,scale,b,precast)
                assert hashlib.sha256(ref).digest()==hashlib.sha256(out).digest() and a.bit_generator.state==b.bit_generator.state
        print('PASS',parallel_normal.stats)
    else:
        if sys.argv[1]=='tile_noise':patch()
        sys.argv=sys.argv[1:]
        runpy.run_path('bench.py',run_name='__main__')
