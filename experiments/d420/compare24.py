import numpy as np
x=np.loadtxt('coarse24.log')
x=x[:len(x)//2*2]
a,b=x[::2],x[1::2]
assert np.all(a[:,0]==b[:,0]) and np.all(a[:,1]==10) and np.all(b[:,1]==20)
print(len(a),a[:,4].sum(),b[:,4].sum(),a[:,4].sum()/b[:,4].sum())
v=a[:,5:].reshape(len(a),-1,3);w=b[:,5:].reshape(v.shape)
print('status',np.unique(np.stack((v[:,:,2],w[:,:,2]),axis=-1).reshape(-1,2),axis=0, return_counts=True))
valid=(v[:,:,2]==1)&(w[:,:,2]==1)
d=abs(v[:,:,:2]-w[:,:,:2])
print('p50 p95 max',np.percentile(d[valid],[50,95,100],axis=0))
print('>1m >5m >10m',[(d[valid]>i).sum(axis=0).tolist() for i in (1,5,10)])
for i in range(2):
 j,k=np.unravel_index(np.argmax(d[:,:,i]*valid),valid.shape)
 print(j*15,11800+k*2.5,v[j,k],w[j,k])
