"""First-pass template, separate from cold day plan. No observations after first return in forecast."""
from geo_report import observed,scene,compare,ROOT,DIR
import pandas as pd,numpy as np

def sections(a):
    r=np.hypot(a[:,1],a[:,2])
    start=None
    armed=False
    for i,dist in enumerate(r):
        if dist>=25 and start is None:start=i
        if dist>=45:armed=True
        if armed and dist<=25:
            leg=a[start:i+1].copy()
            leg[:,0]-=leg[0,0]
            yield leg
            start=None
            armed=False
        elif dist<25:
            start=None

def main():
    meta=pd.read_csv(ROOT/'sample.csv').set_index('code')
    results=[]
    for file in sorted((ROOT/'observed').glob('F[0-9][0-9][0-9].csv')):
        row=meta.loc[file.stem]
        _,origin,scale=scene(row)
        tr=observed(file.stem,origin,scale)
        tr[:,1:3]-=tr[0,1:3]
        passes=sections(tr)
        first=next(passes)
        saved=first.copy()
        rest=list(passes)
        for j,actual in enumerate(rest,2):
            stats=compare(actual,saved)
            results.append(dict(code=file.stem,model=row.model,lap=j,template_gap=float(np.diff(saved[:,0]).max()),**stats))
    g=pd.DataFrame(results)
    g.to_csv('replay_pairs.csv',index=False)
    out=[]
    for subset,z in [('second',g[g.lap==2]),('later',g)]:
        for m,u in z.groupby('model'):
            v=u[(u.template_gap<=.5)&(u.max_gap_s<=.5)]
            out.append(dict(model=m,subset=subset,available=len(u),n=len(v),records=v.code.nunique(),cross_m=v.cross_m.mean(),height_m=v.shape_z_m.mean(),time_mdape=v.return_ape_pct.median(),xy_at_clock_m=v.clock_xy_m.median(),coverage=100*v.paired_s.sum()/v.observed_ticks.sum()))
    print(pd.DataFrame(out).round(2).to_string(index=False))
    pd.DataFrame(out).to_csv('replay_summary.csv',index=False)
if __name__=='__main__':main()
