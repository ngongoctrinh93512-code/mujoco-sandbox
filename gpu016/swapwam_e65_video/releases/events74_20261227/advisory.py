"""Shared streaming observer with integer displays, 10 Hz past-only measurements, and 1 Hz predictions."""
from pathlib import Path
import sys,numpy as np
sys.path[:0]=[str(Path('../E73/anomaly').resolve()),str(Path('../E72/watch').resolve())]
from detector import Detector
from reserve72 import Sensors,Library,Persistent
lib=Library('long')
def observe(a,x):
    assert float(x[0,0])>0 and np.isfinite(x).all() and np.all(np.diff(x[:,0])>=0) and not x[:,10].any()
    v=a['records'][0]
    values=np.vstack([[0,*v[5:8],0,0,0,v[4],0,0,0],x])
    ticks=np.arange(int(np.floor(x[-1,0]*10+1.e-6))+1)/10
    ii=np.searchsorted(values[:,0],ticks+1e-6,side='right')-1
    assert min(ii)>=0 and (ticks-values[ii,0]).max()<=.102
    z=values[ii];r=np.floor(z[:,7]+.5)
    detector=Detector();sens=Sensors();ev=[];inputs=[]
    for j,(t,h) in enumerate(zip(ticks,z)):
        q=h[9]/9.81
        if j:ev.extend(detector.step(t,*h[1:4],h[6],q))
        if not j%10:inputs.append(sens.read(r[j],h[1],h[2],np.hypot(h[4],h[5]),h[6],q>=30.))
    p=Persistent();pred=lib.predict(inputs)[:,0]
    flags=np.array([p.update(s-u) for s,u in zip(r[::10],pred)])
    if np.any(z[:,7]<20):assert np.all(np.diff(z[:,7])<=1.e-6)
    cross=ticks[r<20][0] if (r<20).any() else None
    times=[int(k) for k in np.flatnonzero(flags) if cross is None or k<cross]
    same=[e for e in ev if e['kind']=='local']
    return dict(transport=sum(e['kind']=='transport' for e in ev),local=len(same),window=sum(e['end']-e['start'] for e in same),extra=sum(e['kind']=='no_transfer_return' for e in ev),
      first=times[0] if times else None,cross=cross,hit=None if cross is None else any(15<=cross-k<=60 for k in times))

