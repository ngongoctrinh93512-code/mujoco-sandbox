import numpy as np
def load_interval(q,hi,lo):
    z=np.where(q>=hi,1,np.where(q<=lo,-1,0))
    def intervals(mask):
        a=np.flatnonzero(np.diff(np.r_[0,mask,0]))
        return zip(a[::2],a[1::2])
    for i,j in intervals(z==0):z[i:j]=z[i-1] if i else -1
    for k in [-1,1]:
        for i,j in intervals(z==k):
            if j-i<20 and i and j<len(z):z[i:j]=-k
    legs=list(intervals(z==1))
    if len(legs)!=1 or legs[0][1]>=len(q):raise ValueError('ambiguous tension interval '+str(legs))
    return legs[0]
