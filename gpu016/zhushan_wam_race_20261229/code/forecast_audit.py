"""Report prediction errors for every arm, not just the selected actions. No fitting on target scores."""
from source_pack import *
import pandas as pd
def main():
    d=np.load(OUT/'physical.npz')
    data=[]
    for j,s in enumerate(SIX):
        for b in range(1,6):
            for u,i in enumerate(arms):
                r=load(f'raw/heldout15/{s}_{b}_{i}.json')
                assert r['site']==s and r['i']==i and r['b']==b
                for m in VARS:
                    drop,clock,_,_,clear,swing,fail,contact,_=d[m][j*5+b-1,u]
                    row=dict(site=s,b=b,i=i,mode=m,drop=drop,clear=clear,swing=swing,safe=int(r['safe_pass']),
                        fail_brier=(np.clip(fail,0,1)-(1-int(r['safe_pass'])))**2,
                        clear_abs=abs(clear-r['min_canopy_clr_m']),swing_abs=abs(swing-r['max_swing_deg']))
                    if r['safe_pass'] and r['laps']>0:
                        row['drop_proxy']=(97.-1.6-r['end_soc_pct'])/r['laps']
                        row['drop_abs']=abs(row['drop_proxy']-drop)
                        row['sec_abs']=abs((r['total_time_s']-129.)/r['laps']-clock)
                    data.append(row)
    df=pd.DataFrame(data); assert len(df)==3150
    keys=['drop_abs','sec_abs','clear_abs','swing_abs','fail_brier']
    df.to_csv(OUT/'error_rows.csv',index=False)
    agg=df.groupby('mode')[keys].mean()
    agg['n_all']=df.groupby('mode').size()
    agg['n_safe']=df.groupby('mode').safe.sum()
    agg.to_csv(OUT/'error_table.csv')
    print(agg.round(4).to_string())
    site=df.groupby(['mode','site'])[keys].mean()
    site.to_csv(OUT/'error_site.csv')
    print('5B vs sensors by site', (site.loc['5B_full']-site.loc['sensors']).round(3))
if __name__=='__main__':main()

