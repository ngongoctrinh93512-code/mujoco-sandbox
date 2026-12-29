"""Retrospective evaluation only. Nothing from here is imported by policies."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
import pandas as pd
from batch83 import plan
from score83 import ARMS
def profile(w,begin,end):
    # coordinates normalized separately per flight to compensate for displaced pickup and drop.
    assert np.isfinite(w).all() and np.all(np.diff(w[:,0])>0)
    uv=w[:,1:3]
    xy=lambda t:np.array([np.interp(t,w[:,0],q) for q in uv.T])
    start=xy(begin);delta=xy(end)-start
    length=np.linalg.norm(delta);assert length>200
    u=delta/length
    p=(uv-start)@u/length
    v=abs((uv-start)@np.array([-u[1],u[0]]))
    cols=np.c_[w[:,0],v,w[:,3:]]
    out=[]
    for progress in np.arange(1,10)/10:
        h=np.flatnonzero((w[:,0]>=begin)&(w[:,0]<=end)&(p>=progress))[0]
        assert p[h-1]<progress and w[h,0]-w[h-1,0]<=1.01
        out.append(cols[h-1]+(cols[h]-cols[h-1])*(progress-p[h-1])/(p[h]-p[h-1]))
    g=np.array(out)
    g[:,[0,2]]-=g[0,[0,2]]
    return g
def simulate(r):
    g=np.asarray(r['track'])
    w=np.c_[g[:,:4],np.hypot(g[:,4],g[:,5]),g[:,6]]
    return profile(w,r['records'][1][0],r['records'][2][0])
def main():
    raw=Path('../inputs/yu.parquet')
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==json.loads(Path('../E68/independent/approved_source.json').read_text())['sha256']
    tr,ids,_=plan();r=Path('result')
    truth=pd.read_csv('../E81/truth81.csv').set_index('case')
    cols='t_s local_x_m local_y_m rel_h_m vxy vup'.split()
    df=pd.read_parquet(raw,columns=['rid']+cols,filters=[('rid','in',ids)])
    rows=[];matched=[];miss=[]
    for i in ids:
        q={k:json.loads(Path(f'test/{i}_{k}.json').read_text()) for k in ARMS}
        if i not in truth.index or not all(a['metrics']['finished'] for a in q.values()):
            miss.append(i);continue
        g=truth.loc[i];f=df.loc[df.rid==i].sort_values('t_s')
        w=f[cols].to_numpy(float);assert np.max(abs(w[:,0]-np.arange(len(w))*.1))<.001
        real=profile(w[round(g.h*10):round(g.d*10)+1],g.h,g.d);matched.append(i)
        for k,a in q.items():
            est=simulate(a);e=est-real
            rows.append(dict(case=i,arm=k,seconds_10_90=est[-1,0],real_seconds=real[-1,0],time_error=e[-1,0],
                abs_offset_mae=abs(e[:,1]).mean(),rel_height_mae=abs(e[1:,2]).mean(),
                vxy_mae=abs(e[:,3]).mean(),vz_mae=abs(e[:,4]).mean(),
                vxy_bias=e[:,3].mean(),late_vxy_bias=e[5:,3].mean(),late_rel_height_bias=e[5:,2].mean()))
    out=pd.DataFrame(rows);assert len(matched)+len(miss)==16 and len(out)==len(matched)*6
    print('matched',len(matched),'excluded',miss,flush=True)
    summary=out.groupby('arm').mean(numeric_only=True)
    print(summary.round(3).to_string(),flush=True)
    out.to_csv(r/'human_cases.csv',index=False,float_format='%.7f')
    summary.to_csv(r/'human_summary.csv',float_format='%.7f')
if __name__=='__main__':main()
