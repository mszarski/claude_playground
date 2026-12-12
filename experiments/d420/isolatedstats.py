import numpy as np
a=np.loadtxt('coarse24.log')
b=np.loadtxt('isolated24.log')
x=np.vstack((a,b,np.loadtxt('finecheck.log',ndmin=2)))
for dr,dz in [(10,10),(20,10),(10,20),(20,20),(5,10)]:
 q=x[(x[:,1]==dr)&(x[:,2]==dz)]
 base=a[2*q[:,0].astype(int)]
 v=base[:,5:].reshape(len(q),-1,3)
 w=q[:,5:].reshape(v.shape)
 valid=(v[:,:,2]==1)&(w[:,:,2]==1)
 diff=abs(v[:,:,:2]-w[:,:,:2])[valid]
 print(dr,dz,len(q),round(q[:,4].sum(),2),round(base[:,4].sum()/q[:,4].sum(),2),'status flips',(v[:,:,2]!=w[:,:,2]).sum(),'n',len(diff),'p50 95 max',np.percentile(diff,[50,95,100],axis=0).round(3).tolist(),'>10m',(diff>10).sum(axis=0))
 for j in np.where(np.isin(q[:,0],[15,19]))[0]: print(int(q[j,0])*15,w[j,33].round(3))
