import sys
import numpy as np
orig=np.loadtxt('../coarse24.log')[::2]
for f in sys.argv[1:]:
 q=np.loadtxt(f,ndmin=2)
 if len(q)==0:continue
 base=orig[q[:,0].astype(int)]
 v=base[:,5:].reshape(len(q),-1,3)
 w=q[:,5:].reshape(v.shape)
 valid=(v[:,:,2]==1)&(w[:,:,2]==1)
 diff=abs(v[:,:,:2]-w[:,:,:2])[valid]
 print(f,len(q),round(q[:,4].sum(),2),round(base[:,4].sum()/q[:,4].sum(),2),'status flips',(v[:,:,2]!=w[:,:,2]).sum(),'n',len(diff),'p50 95 max',np.percentile(diff,[50,95,100],axis=0).round(6).tolist(),'>10m',(diff>10).sum(axis=0), 'identical',np.array_equal(v,w))
