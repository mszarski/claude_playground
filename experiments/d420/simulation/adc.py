import numpy as np
from gpusonar.sim import receiver
baseline=receiver.quantise

def tiled(x,bits,full_scale):
    if not (x.dtype == np.float32 and x.flags.c_contiguous and type(full_scale) is float and 0 < full_scale < 1e30 and 0 < bits <=24 and type(bits) is int):
        return baseline(x,bits,full_scale)
    step=full_scale/2.0**(bits-1)
    lo,hi=-(2**(bits-1)), 2**(bits-1)-1
    result=np.empty_like(x)
    dst=result.ravel()
    src=x.ravel()
    for i in range(0,src.size,65536):
        a=dst[i:i+65536]
        np.divide(src[i:i+65536],step,out=a)
        np.rint(a,out=a)
        np.clip(a,lo,hi,out=a)
        np.multiply(a,step,out=a)
    return result,step

if __name__=='__main__':
    import sys,runpy
    if sys.argv[1]=='tiled': receiver.quantise=tiled
    sys.argv=sys.argv[1:]
    runpy.run_path('bench.py',run_name='__main__')
