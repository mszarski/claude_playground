import numpy as np
a=np.fromfile('../allwater.bin')
z=a[65:106]
c=a[106:].reshape(24,65,41)
def select(v,tol):
    # Minimal number of retained knots under uniform linear reconstruction error.
    n=len(z)
    best=[None]*n
    best[0]=[0]
    for end in range(1,n):
        for start in sorted(range(end),key=lambda i:len(best[i])):
            if start==end-1:break
            mix=(z[start+1:end]-z[start])/(z[end]-z[start])
            recon=v[:,start,None]+(v[:,end]-v[:,start])[:,None]*mix
            if np.max(np.abs(recon-v[:,start+1:end]))<=tol:break
        best[end]=best[start]+[end]
    return best[-1]
for tol in [1e-4,1e-3,1e-2]:
    m=np.array([np.isin(np.arange(41),select(v,tol)) for v in c])
    print(tol,m.sum(1))
    m.tofile('mask%g.bin'%tol)
