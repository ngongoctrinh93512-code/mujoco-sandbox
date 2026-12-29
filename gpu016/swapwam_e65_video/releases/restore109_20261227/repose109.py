"""Fixed-pose sensitivity. Match the original E104 radar predictions on the raw flight."""
from pathlib import Path
import json,sys,numpy as np,pandas as pd
from scipy.ndimage import map_coordinates
sys.path.insert(0,'../E104')
from sensor104 import Survey
R=Path('..')
jobs=pd.read_csv(R/'E85/base/run/jobs.csv')
home=pd.read_csv(R/'E79/history/home.csv').set_index('rid')
source=sum([json.load(open(R/f'E104/base/sensor104_{host}.json')) for host in [14,16]],[])
checks={(r['case'],r['method']):r for r in source if r['region']=='all' and r['phase']==1}
rows=[]
for j,i in enumerate(jobs.case):
    q=json.load(open(R/f'E106/base/runs106/{i}_rise.json'));b=q['world']['B']
    start=home.loc[i,['x','y']].to_numpy(float)
    p=R/'E79/scene/world'/i
    m=json.load(open(p/'scene_meta.json'));o=m['real_B'];field=np.load(p/'z_grid.npy')
    assert np.linalg.norm(np.subtract(o[:2],b[:2]))<1.e-6
    origin=np.array([m['x_min'],m['y_min']])
    h0=float(map_coordinates(field,(start-origin)[::-1,None],order=1)[0])
    U,V=start-origin
    Y,X=np.indices(field.shape);w=np.clip((5-np.hypot(X-U,Y-V))/2.,0.,1.)
    oldgrid=((1-w)*field+w*h0).astype('<f4')
    a=np.load(R/f'E104/offline104/{i}.npz')
    loaded=a['phase']==1
    xy=a['xy'][loaded];z=a['height'][loaded]
    rad=a['radar'][loaded];valid=a['valid'][loaded]
    r=np.linalg.norm(xy-b[:2],axis=1)
    base=map_coordinates(oldgrid,(xy-origin).T[::-1],order=1,cval=np.nan).astype(float)-h0
    corr,n=Survey(R/f'E104/prior104/{i}.npz').offset(xy,1)
    d0=z-base-corr
    assert abs(abs(d0[valid]-rad[valid]).sum()-checks[i,'history']['sumerr'])<.01
    # At r below 8 m the E100 height correction has already reached its plateau.
    assert np.min(xy[r<8,0])>m['pad_B'][0]-59
    surface=z-base-(b[2]-o[2]);move=json.load(open('shift109.json')).get(i,0.)
    w=np.clip((8.-r)/5.,0.,1.);w=w*w*(3.-2.*w)
    d1=(1-w)*d0+w*surface
    for name,area in [('inner',r<=3.),('transition',(r>3.)&(r<8.)),('near',r<8.),('loaded',r>=0.)]:
        for method,v in [('plane',d1),('restore',d1-w*move)]:
            mask=area&valid;ok=(v>=.1)&(v<=58.8)
            e=v[mask]-rad[mask]
            rows.append(dict(case=i,group='early' if j<30 else 'late',zone=name,arm=method,packets=int(sum(area)),good=len(e),err=float(abs(e).sum()),bias=float(e.sum()),large=int(sum(abs(e)>5)),fp=int(sum(area&ok&~valid)),fn=int(sum(mask&~ok)),adjusted=int(abs(b[2]-o[2])>.0001)))
d=pd.DataFrame(rows);d.to_csv('repose109.csv',index=False)
for h in [d,d.query("zone=='near'")]:
    group=['zone','arm'] if len(h)==len(d) else ['adjusted','arm']
    a=h.groupby(group)[['good','err','large','fp','fn']].sum();a['mae']=a.err/a.good;print(a.round(3))
