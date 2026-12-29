"""Reuse only earlier complete sorties, never the target laps or target SOC loss."""
import pandas as pd, numpy as np
from pathlib import Path
from fleet.estimate import OUT, summarize
def main():
    f=pd.read_csv(OUT/'oof.csv',index_col='record_id')
    t=pd.read_parquet('../inputs/zhushan_v2/02_竹山架次.parquet',columns=['record_id','datetime_bjt','date']).set_index('record_id')
    f=f.join(t).sort_values(['datetime_bjt'],kind='stable')
    assert not f.datetime_bjt.isna().any()
    rows=[]
    for _,g in f.groupby(['model','aircraft_fe','site_id','date']):
        prior=[]
        for r in g.itertuples():
            prev=[]
            for a in reversed(prior):
                dt=(r.datetime_bjt-a.datetime_bjt).total_seconds()
                if dt<max(900.,a.flight_s) or abs(a.range_m-r.range_m)>50 or abs(a.dh_m-r.dh_m)>30:
                    continue
                prev.append(a)
                if len(prev)==3: break
            if prev:
                historical=np.median([a.obs_pp/a.platform_laps for a in prev])
                rows.append((r.Index,','.join(a.Index for a in prev),historical))
            prior.append(r)
    pr=pd.DataFrame(rows,columns=['record_id','earlier','median_per']).set_index('record_id')
    x=f.join(pr)
    x['repeat_per']=x.median_per.fillna(x.fixed70_per)
    x['simple_per']=(74.6+2*x.range_m/11.98)*11000/3600/21.525
    scores=[]
    for var in ['simple_per','fixed70_per','repeat_per']:
        x[var+'_4']=x[var]*4
        x[var+'_5']=x[var]*5
        x[var+'_n']=x[var]*x.platform_laps
        for label,q in [('all',x),('history',x[x.earlier.notna()])]:
            for (m,n),z in q[q.platform_laps.isin([4,5])].groupby(['model','platform_laps']):
                y=z[z.battery_end_pct>=10.]
                scores.append(dict(model=m,laps=int(n),cohort=label,method=var,**summarize(z,var+'_n'),
                    eligible10=len(y),covered10=(y[var+'_n']<=y.battery_start_pct-10).mean()))
    d=pd.DataFrame(scores)
    print(d.round(3).to_string(index=False))
    d.to_csv(OUT/'history_scores.csv',index=False)
    x[['earlier','median_per','repeat_per','simple_per','repeat_per_4','repeat_per_5','fixed70_per_4','fixed70_per_5']].to_csv(OUT/'past_only.csv')
    print(x.loc['R4210033698',['earlier','median_per','repeat_per','repeat_per_4']])
if __name__=='__main__':main()
