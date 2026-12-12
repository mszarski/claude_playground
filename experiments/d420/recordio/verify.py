import sys
import numpy as np
import gpusonar as gs
import h5py
p,q=[sys.argv[1]+'-'+tag+'.h5' for tag in ('base','fast')]
def equal(x,y):
    a=np.asarray(x); b=np.asarray(y)
    assert a.dtype==b.dtype and a.shape==b.shape
    if a.dtype.kind in "OSU":assert np.array_equal(a,b)
    else:assert a.tobytes()==b.tobytes()
a,b=[gs.RecordReader(path).read(0) for path in (p,q)]
equal(a.samples.array,b.samples.array)
assert a.samples.storage==b.samples.storage and a.samples.storage_scale==b.samples.storage_scale
with h5py.File(p,'r') as f,h5py.File(q,'r') as g:
    l=['/']; k=['/']
    f.visit(l.append); g.visit(k.append)
    assert l==k
    for ix in l:
        x,y=f[ix],g[ix]
        assert type(x)==type(y)
        assert set(x.attrs)==set(y.attrs)
        for attr in x.attrs: equal(x.attrs[attr],y.attrs[attr])
        if isinstance(x,h5py.Dataset):
            assert (x.compression,x.compression_opts,x.chunks,x.shuffle)==(y.compression,y.compression_opts,y.chunks,y.shuffle)
            if ix.endswith('/samples'):
                assert x.compression=='gzip' and x.compression_opts==1 and x.shuffle
            equal(x[()],y[()])
    print("PASS",sys.argv[1],len(k),"HDF5 objects and samples",a.samples.array.shape)
