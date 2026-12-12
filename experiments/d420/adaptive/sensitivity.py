import numpy as np
x=np.loadtxt('sensitivity.log',ndmin=2)
n=len(x)//14
x=x[:n*14].reshape(n,2,7,-1)
if n==0:exit()
a=x[:,:,:,3:].reshape(n,2,7,361,3)
for ix,name in enumerate(['../coarse24.log','depth.log']):
 orig=np.loadtxt(name)[::(2 if ix==0 else 1),5:].reshape(-1,81,3)[:n]
 print('reproduced prior',name,np.array_equal(orig,a[:,ix,3,120:201]))
for m in range(7):
 b=a[:,0,m];q=a[:,1,m]
 valid=(b[:,:,2]==1)&(q[:,:,2]==1)
 d=np.abs(b[:,:,:2]-q[:,:,:2])[valid]
 print(n,'sectors',x[0,0,m,2],int(valid.sum()),'status flips',(b[:,:,2]!=q[:,:,2]).sum(),'max Δ',d.max(0).round(6),'over 1 m',(d>1.).sum(0),'over 10 m',(d>10.).sum(0))
