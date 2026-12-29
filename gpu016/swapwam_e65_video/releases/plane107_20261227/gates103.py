"""A common offline approach diagnostic for actual and simulated empty legs."""
import numpy as np
def gates(t,xy,z,v,vz,center,end):
    out={}
    d=np.linalg.norm(xy-np.asarray(center),axis=1)
    assert np.all(np.diff(t)>0)
    for lim in (80,60,40,20,10,5):
        hits=np.where((d<=lim)&(t<=end))[0]
        if not len(hits):continue
        j=hits[0];assert j>0
        w=(d[j-1]-lim)/(d[j-1]-d[j])
        assert 0<=w<=1
        s,h,u,b=[(1-w)*a[j-1]+w*a[j] for a in (t,z,v,vz)]
        out.update({'t'+str(lim):end-s,'z'+str(lim):h-np.interp(end,t,z),'v'+str(lim):u,'vz'+str(lim):b})
    if 't5' in out:out['duration']=out['t80']-out['t5']
    return out
