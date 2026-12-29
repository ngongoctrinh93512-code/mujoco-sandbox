def intervals(x,hi,lo):
    # Same hysteresis and short-run handling as E65, with multiple trips.
    q=x[:,9]/9.81
    z=np.where(q>=hi,1,np.where(q<=lo,-1,0))
    def spans(b):
        edges=np.flatnonzero(np.diff(np.r_[0,b,0]))
        return zip(edges[::2],edges[1::2])
    for i,j in spans(z==0):z[i:j]=z[i-1] if i else -1
    for k in (-1,1):
        for i,j in spans(z==k):
            if j-i<20 and i and j<len(z):z[i:j]=-k
    return [(i,j) for i,j in spans(z==1) if j<len(x)]
from audit76 import table,read,load
import sys, numpy as np
from pathlib import Path
def path(z):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(z[:,1:3],axis=0),axis=1))]
def curve(z):
    q=path(z)
    return np.stack([np.interp(np.linspace(0,q[-1],101),q,a) for a in z[:,1:3].T],1)
def main():
    geo=Path('../E75/terrain/frames.csv')
    if geo.exists() and '--save' in sys.argv:
        a=np.array([[float(x[k]) for k in ('t','x','y')] for x in read(geo)[2943:4147]])
        assert abs(a[0,0]-294.3)<1.e-3 and abs(a[-1,0]-414.6)<1.e-3
        t=a[np.flatnonzero(a[:,1]>=360)[0]:]
        info=dict(meters=path(a)[-1],local=path(t)[-1],arc=curve(t).round(5).tolist())
        Path('reference.json').write_text(__import__('json').dumps(info))
    ref=load('reference.json');rows=[]
    for r in read('detour.csv'):
        if r['status']!='ok':continue
        x=np.load(Path(r['batch'])/'out'/(r['arm']+'.npz'))['flight']
        iv=intervals(x,42.,32.)
        assert len(iv)==4
        i=iv[1][1];j,k=iv[2]
        z=x[i:j+1];t=z[np.flatnonzero(z[:,1]>=360)[0]:]
        d=np.linalg.norm(curve(t)-np.array(ref['arc']),axis=1)
        rows.append(dict(batch=r['batch'],arm=r['arm'],return_s=z[-1,0]-z[0,0],return_pp=z[0,7]-z[-1,7],xy=path(z)[-1],error_m=path(z)[-1]-ref['meters'],local_shape_mae=d.mean(),local_shape_p90=np.percentile(d,90),loaded_s=x[k,0]-x[j,0],loaded_pp=x[j,7]-x[k,7],error_soc=x[-1,7]-15))
    table('geometry.csv',rows)
    print('matched completed',len(rows))
if __name__=='__main__':main()
