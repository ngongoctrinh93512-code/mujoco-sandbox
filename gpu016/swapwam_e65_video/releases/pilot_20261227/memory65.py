"""Past-only range proxy. One call to finish() per completed outbound load."""
import numpy as np
from scipy.spatial import cKDTree

class Memory:
    def __init__(self):
        self.history=[]
    def finish(self,stop,flight,xy,h,r):
        assert not self.history or self.history[-1][0]<stop
        assert np.isfinite(xy).all() and np.isfinite(h-r).all()
        self.history.append((stop,flight,cKDTree(xy,copy_data=True),np.array(h-r,copy=True)))
    def query(self,start,flight,xy,h):
        assert not self.history or self.history[-1][0]<start
        b=np.full((5,len(h)),np.nan)
        same=np.full(len(h),np.nan)
        first=same.copy()
        for i,(end,fl,tree,z) in enumerate(self.history):
            if i>0 and i<len(self.history)-5 and fl!=flight:
                continue
            d,j=tree.query(xy,distance_upper_bound=3.00000001)
            hit=d<=3.
            if i==0:first[hit]=z[j[hit]]
            if fl==flight:same[hit]=z[j[hit]]
            if len(self.history)-i<=5:b[len(self.history)-1-i,hit]=z[j[hit]]
        def med(n):
            m=np.full(len(h),np.nan)
            ok=np.isfinite(b[:n]).any(axis=0)
            if ok.any():m[ok]=np.nanmedian(b[:n,ok],axis=0)
            return m
        return dict(first=h-first,last=h-b[0],three=h-med(3),five=h-med(5),same=h-same)

