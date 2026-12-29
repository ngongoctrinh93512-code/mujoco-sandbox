"""A pilot sees a warning at its start. Count both unhelpfully early starts and active warnings."""
from pathlib import Path
import pandas as pd,numpy as np,os
os.chdir(Path(__file__).resolve().parent)
def save(d,f):d.to_csv(f+'.csv',index=False,float_format='%.6f')
def assess(data,name):
    data=data[data.cross.isna()|(data.sec<data.cross)].copy()
    assert not (data.soc<20).any()
    q=[];s=[];e=[]
    for m in ['at25','at30','rate','median','q80','blind','blind80']:
        data['alarm']=data.soc<=int(m[2:]) if m.startswith('at') else data[m]<20
        data['false_sec']=data.alarm & (data.target>=20)
        data['starts']=data.alarm & ~data.groupby('rid').alarm.shift(1,fill_value=False)
        for rid,g in data.groupby('rid'):
            b=g.iloc[0];u=g[g.alarm];low=np.isfinite(b.cross)
            first=u.sec.min()
            lead=b.cross-first
            left=b.cross-u.sec
            q.append(dict(line=b.line,rid=rid,method=m,low=low,cross=b.cross,final=b.final,first=first,lead=lead,
               any_low=int(low and len(u)>0),early15=int(lead>=15),early30=int(lead>=30),tooearly=int(lead>60),
               active15=int(left.between(15,60).any()),active30=int(left.between(30,60).any()),
               false=int(not low and len(u)>0),fp_secs=g.false_sec.sum(),starts=g.starts.sum(),obs=len(g)))
        if not m.startswith('at'):
            for line,w in data.groupby('line'):
                for key,g in [('all',w),('20_45',w[w.soc<=45])]:
                    err=g[m]-g.target
                    e.append(dict(line=line,method=m,group=key,n=len(g),flights=g.rid.nunique(),bias=err.mean(),mae=err.abs().mean(),p90=err.abs().quantile(.9),
                    flight_mae=err.abs().groupby(g.rid).mean().mean(),under=(err>0).mean(),pin80=np.maximum(.8*err,-.2*err).mean()))
    d=pd.DataFrame(q)
    for (line,m),g in d.groupby(['line','method'],sort=False):
        s.append(dict(line=line,method=m,n=len(g),low=g.low.sum(),**{k:g[k].sum() for k in 'any_low early15 early30 active15 active30 tooearly false fp_secs starts obs'.split()},median_lead=g.lead.median()))
    a=pd.DataFrame(s);v=pd.DataFrame(e)
    save(d,name+'cases');save(a,name+'summary');save(v,name+'errors')
    return d,a,v
if __name__=='__main__':
    d,a,v=assess(pd.read_csv('pred.csv'),'')
    print(a.round(1).to_string(index=False))
    print(v.query("group=='20_45'").round(2).to_string(index=False))
    print(d.query("low and line=='long'").pivot(index='rid',columns='method',values='lead').round(1).to_string())

