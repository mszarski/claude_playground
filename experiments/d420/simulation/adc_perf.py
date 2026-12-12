import numpy as np,time,statistics
from gpusonar.sim import receiver
x=np.random.default_rng(12).uniform(-2,2,(32,914583)).astype('f')
def base(x,bits,full_scale):
    step = full_scale / 2.0 ** (bits - 1)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return (np.clip(np.rint(x / step), lo, hi) * step).astype(np.float32),step

def tiled(x,bits,full_scale):
    step = full_scale / 2.0 ** (bits - 1)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    out=np.empty_like(x)
    dst,src=out.ravel(),x.ravel()
    for i in range(0,src.size,65536):
        a=dst[i:i+65536]
        np.divide(src[i:i+65536],step,out=a)
        np.rint(a,out=a)
        np.clip(a,lo,hi,out=a)
        np.multiply(a,step,out=a)
    return out,step
runs={base:[],receiver.quantise:[],tiled:[]}
for it in range(6):
 for fn in list(runs)[::1 if it%2==0 else -1]:
    t=time.process_time()
    y,s=fn(x,24,2.5)
    runs[fn].append(time.process_time()-t)
    del y
for fn,times in runs.items():print(fn.__name__,statistics.median(times))
