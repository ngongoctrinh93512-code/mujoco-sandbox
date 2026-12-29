import pandas as pd, numpy as np
from reserve72 import Persistent
from score72 import save
def run(df,methods=('median','blind','q80','blind80')):
    rows=[]
    for rid,d in df.groupby('rid'):
        b=d.iloc[0];low=np.isfinite(b.cross)
        g=d[d.sec<b.cross] if low else d
        def counter(m,thr,v):
            t=g.sec.to_numpy()[v]
            lead=b.cross-t
            starts=v & ~np.r_[False,v[:-1]]
            rows.append(dict(rid=rid,line=b.line,method=m,threshold=thr,n=1,low=int(low),alarms=int(v.any()),early15=int(np.any(lead>=15)),early30=int(np.any(lead>=30)),
              active15=int(np.any((lead>=15)&(lead<=60))),active30=int(np.any((lead>=30)&(lead<=60))),starts=starts.sum(),fp=int(v.any() and not low),
              false_seconds=(v&(g.target.to_numpy()>=20)).sum(),outside=int(np.any(v&(g.target.to_numpy()>=20))),nuisance=int(np.any(starts&(g.target.to_numpy()>=20)))))
        for thr in range(20,46):
            counter('static',thr,g.soc.to_numpy()<=thr)
        for m in methods:
            z=Persistent()
            counter(m,20,g[m].to_numpy()<20)
            counter(m+'_3of5',20,np.array([z.update(j) for j in g[m]]))
    a=pd.DataFrame(rows)
    s=pd.concat([a,a.assign(line='both')]).groupby(['line','method','threshold'],as_index=False).sum(numeric_only=True)
    return a,s
if __name__=='__main__':
    a,s=run(pd.read_csv('pred.csv'));save(s,'sensitivity');save(a.query("method=='median_3of5'"),'persistent')
    print(s.query("line=='both' and (method!='static' or threshold<=30)").to_string(index=False))
    print(s.query("line!='both' and method in ['median','median_3of5']").to_string(index=False))
