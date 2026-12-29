"""Offline profile diagnostics. Each segment starts at the calibrated force window, use the signed displacement from pickup."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,hashlib
sys.path.insert(0,'../E66')
from score import intervals,get
root=Path('..');z=root/'inputs/yu.parquet'
def read_raw():
    assert hashlib.sha256(z.read_bytes()).hexdigest()==get(root/'E68/independent/approved_source.json')['sha256']
    df=pd.read_parquet(z,columns='rid t_s local_x_m local_y_m rel_h_m vxy vup soc_pct'.split(),filters=[('work_date','in',list(lines))])
    return {k:q.sort_values('t_s')['t_s local_x_m local_y_m rel_h_m vxy vup soc_pct'.split()].to_numpy(dtype=float) for k,q in df.groupby('rid')}
lines={'2026-12-07':'short','2026-12-08':'short','2026-12-22':'long','2026-12-25':'long'}
def profile(rows,m,x):
    t=x[:,0]-x[0,0];xy=x[:,1:3]-x[0,1:3];length=np.linalg.norm(xy[-1])
    assert length>40. and np.all(np.diff(t)>=0)
    u=xy[-1]/length
    along=xy@u;across=xy@np.array([-u[1],u[0]])
    dh=x[:,3]-x[0,3]
    for kind,vals in [('sec',range(1,20)),('pct',[1,2,3,5,7,10,12,15,20,25,30,35,40,50,60,70,80,85,90,95,98,100])]:
        for loc in vals:
            if kind=='sec':k=np.argmin(abs(t-loc))
            elif loc==100:k=len(t)-1
            else:k=np.flatnonzero(along>=length*loc/100)[0]
            rows.append(dict(**m,kind=kind,loc=loc,t=t[k],distance=along[k],cross=across[k],dh=dh[k],peak=dh[:k+1].max(),v=x[k,4],vz=x[k,5],pp=x[0,6]-x[k,6],length=length))
targets=pd.read_csv('../E64/v7/physics/trips.csv')
targets=targets[targets.work_date.isin(lines)]
targets=targets.merge(pd.read_csv('../E64/battery/sorties.csv')[['rid','route','fold']],on='rid',validate='m:1')
assert len(targets)==671
def simulate(d,tag,rows):
    g=targets[targets.fold=='test']
    for path in sorted(Path(d,'continuous').glob('*/result.json')):
        r=get(path);rid=r['case'];x=np.load(path.with_name('trace.npz'))['flight']
        q=g[g.rid==rid].sort_values('lap')
        first=q.iloc[0]
        sim=np.c_[x[:,:4],np.hypot(x[:,4],x[:,5]),x[:,6:8]]
        spans=intervals(x,first.level_hi,first.level_lo)
        assert len(spans)>=r['metrics']['delivered']
        for k,(i,j) in enumerate(spans[:r['metrics']['delivered']],1):
            profile(rows,dict(route=first.route,rid=rid,lap=k,arm=tag),sim[i:j+1])
def build():
    rows=[];raw=read_raw()
    for a in targets.itertuples():
        x=raw[a.rid][a.hook_i:a.drop_i+1]
        assert abs(x[0,0]-a.hook_s)<.001 and abs(x[-1,0]-a.drop_s)<.001
        profile(rows,dict(route=a.route,rid=a.rid,lap=a.lap,arm=a.fold),x)
    for name in ['damped','guided','speed','gentle']:simulate('../E70/'+name,name,rows)
    out=pd.DataFrame(rows)
    out.to_csv('motion_base.csv',index=False,float_format='%.8f')
    return out
if __name__=='__main__':
    data=build()
    for line in ['short','long']:
        g=data.query("route==@line and kind=='sec' and arm in ['test','fit','guided','damped','speed'] and loc in [2,4,6,8,10,12,14]")
        print(g.groupby(['loc','arm'])[['distance','dh','v','vz']].median().unstack().round(1).to_string())

