import h5py,shutil,pathlib
for layout in ('raw','endian','fletcher','unshuffled','stripe','alternate'):
    dest='check-'+layout+'.h5'
    shutil.copyfile('edge.h5',dest)
    with h5py.File(dest,'r+') as f:
        parent=next(iter(f['pings'].values()))
        orig=parent['samples']
        data=orig[:]
        dtype=orig.dtype
        if layout=='endian':dtype=dtype.newbyteorder('>')
        del parent['samples']
        args={} if layout=='raw' else dict(compression='gzip',shuffle=layout!='unshuffled',chunks=(1,data.shape[1] if layout!='stripe' else 145),fletcher32=layout=='fletcher')
        d=parent.create_dataset('samples',shape=data.shape,dtype=dtype,**args)
        d[:]=data
        if layout=='alternate': d.id.write_direct_chunk((1,0),data[1].tobytes(),filter_mask=3)
