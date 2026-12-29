"""Slice primary minus the earlier terminal policy by their actual command differences."""
from source_pack import *
import pandas as pd
def main():
    t=pd.read_csv(OUT/'power_records.csv')
    def tab(m):
        return t[t.method==m].set_index(['site','b','rep','seed']).sort_index()
    p=tab('power/5B_full');q=tab('terminal/5B_full')
    assert p.index.equals(q.index) and p.i.equals(q.i)
    d=pd.DataFrame(dict(new=p.delta,old=q.delta,gain=p.net-q.net,kg=p.kg-q.kg,s=p.t-q.t,soc=p.soc-q.soc,
                        improved=p.net>q.net,harmed=p.net<q.net,passes=p.safe-q.safe)).reset_index()
    assert len(d)==150 and d.passes.eq(0).all()
    r=d.groupby(['new','old']).agg(n=('gain','size'),avg=('gain','mean'),total=('gain','sum'),kg=('kg','sum'),seconds=('s','sum'),
        soc_mean=('soc','mean'),wins=('improved','sum'),losses=('harmed','sum'))
    r['contribution']=r.total/len(d)
    assert abs(r.contribution.sum()-float(p.net.mean()-q.net.mean()))<1.e-8
    r.to_csv(OUT/'gap.csv');d.to_csv(OUT/'gap_rows.csv',index=False)
    print(r.round(3))
    print('end SOC <=19',sum(p.soc<=19),sum(q.soc<=19))
    print('earlier resolved by unit',d.groupby('site').gain.mean())
if __name__=='__main__':main()
