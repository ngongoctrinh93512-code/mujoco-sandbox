from pathlib import Path
import json,pandas as pd
P=Path(__file__).resolve().parent
r=pd.read_csv(P/'cases.csv')
g=pd.read_csv(P/'points.csv')
f=pd.read_csv(P/'wait.csv')
items=[]
for w in f.itertuples():
    a=r[r.rid==w.rid]
    assert len(a)==4
    row={'route':w.line,'kg':round(a.kg.mean(),1)}
    for q in a.itertuples():
        x=g[(g.rid==w.rid)&(g.version==q.version)].sort_values('p')
        assert len(x)==81
        row['real']=[x.vxy_real.round(3).tolist(),x.rel_h_m_real.round(3).tolist(),q.real_s,q.real_pp,q.real_v]
        row[q.version]=[x.vxy.round(3).tolist(),x.rel_h_m.round(3).tolist(),q.dt,q.pp,q.v,q.all_wh,q.all_s,q.mid_wh]
    items.append(row)
(P/'速度与能耗.html').write_text((P/'template.html').read_text().replace('/*rows*/',json.dumps(items,separators=(',',':'),allow_nan=False)))
