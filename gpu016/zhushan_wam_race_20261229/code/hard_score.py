"""Recompute hard-site pilot and recovery without altering the locked 20-site scores."""
from sprint import *
import pandas as pd
from hard_grid import HARD,test_grid
from recovery_grid import choices
from score_power import validate
from cold_score import seed
def main():
    config=load('code/recovery.json')
    seen=set()
    legacy={}
    for tag in ['dev6','test6']:legacy.update(load(f'results/{tag}.json')['sites'])
    for kind in ['hard','recovery']:
        rows=[]
        for f in sorted(Path('raw',kind).glob('*.json')):
            r=load(f);s,b,i=r['site'],r['b'],r['i']
            validate(r)
            rep=r.get('rep',0)
            if kind=='hard':
                assert s in HARD and b in [0,3,4] and r['seed']==7291000+100*S.index(s)+b
                c=test_grid(s)[i]
                if i==0:
                    q=legacy[s]['rows'][b][0]
                    assert all(q[u]==r[u] for u in ['net_yuan_per_h_schemeA','safe_pass','laps','total_time_s','end_soc_pct','failure_reason','min_canopy_clr_m'])
            else:
                assert s in HARD[1:] and b in (1,2,3) and rep in (1,2,3)
                assert r['seed']==12739000+(10+S.index(s))*100+17*b+config['offset']+rep*10000
                c=choices(s)[i];assert list(c)==config['candidates'][s][i]
                assert len(r['lap'])<=1 and r['laps']<=1
                assert all(v[1]=='swap_battery' for v in r['lap'])
            assert list(c)==r['requested']
            assert all(v==(c[4] if p=='CRUISE_TO_B' else c[2]) for p,v in r['speeds'])
            assert all(a=='continue' or t==a for a,t,soc in r['lap'])
            assert (kind,s,b,i,rep) not in seen
            seen.add((kind,s,b,i,rep))
            last=r['points'][-1]
            t0=r['phases'][-1]
            rows.append(dict(site=s,i=i,b=b,rep=rep,seed=r['seed'],height=c[0],loaded=c[2],empty=c[4],command=c[3],stop=c[5],
                safe=int(r['safe_pass']),collision=int(r['true_phys_collision']),laps=r['laps'],net=r['net_yuan_per_h_schemeA'],
                clr=r['min_canopy_clr_m'],soc=r['end_soc_pct'],reason=r['failure_reason'],end_phase=last[1],end_duration=last[0]-t0[1],
                start_final_charge=t0[2],last_radar=last[-3],last_z=last[4]))
        df=pd.DataFrame(rows)
        assert len(df)==(81 if kind=='hard' else 54)
        assert df.groupby(['site','i']).size().eq(3 if kind=='hard' else 9).all()
        if kind=='recovery':assert df.seed.nunique()==27
        df.to_csv(D/(kind+'_records.csv'),index=False)
        z=df.groupby(['site','i','height','loaded','empty','command','stop']).agg(n=('safe','size'),safe=('safe','sum'),contact=('collision','sum'),
                 net=('net','mean'),min_soc=('soc','min'),min_clr=('clr','min'),duration=('end_duration','mean'))
        z.to_csv(D/(kind+'_by_site.csv'))
        print(kind,len(df))
        if kind=='recovery':print(z.round(2).to_string())
        else:print(df[df.site==HARD[0]][['i','b','end_phase','end_duration','start_final_charge','last_radar']].round(2).to_string(index=False))
if __name__=='__main__':main()
