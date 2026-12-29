"""Individual results and independent seven-draw pair audits for the frozen policy."""
import pandas as pd,numpy as np,json,itertools
from source_pack import *
from terminal_rule import change
from functools import lru_cache
from cold_score import seed
Z=Path('raw/terminal')
def main():
    from terminal_plan import orders
    plan=load('code/terminal.json');assert plan==orders()
    assert [(r['site'],r['b']) for r in plan]==list(itertools.product(SIX,range(1,6)))
    used=set()
    @lru_cache(None)
    def fetch(s,b,rep,i,k=0):
        f=Z/f'{s}_{b}_{rep}_{i}_{k}.json'
        r=load(f);used.add(f)
        assert r['site']==s and r['b']==b and r['seed']==seed(s,b)+2300000+rep*10000
        assert r['rep']==rep and r['i']==i and r['trigger']==k and r['dt']==.002
        if k:
            ref=fetch(s,b,rep,i)
            assert len(r['history'])>=k and r['history'][:k]==ref['history'][:k]
            assert i==20 and r['work'][k]==21 and r['work'].count(21)==1
        assert all(a==i for j,a in enumerate(r['work']) if j!=k or k==0)
        assert r['valid_kg_schemeA']==(r['raw_kg'] if r['safe_pass'] else 0.)
        if r['safe_pass']:
            assert r['min_canopy_clr_m']>=3 and r['end_soc_pct']>=15 and r['max_swing_deg']<=30
            assert r['violations']==0 and not r['true_phys_collision'] and r['laps']>=1
        pay=(r['valid_kg_schemeA']*.16448169275842278-18.66-r['energy_wh']*.0007936234346310782)*3600/r['total_time_s']-40.005397789686
        assert abs(pay-r['net_yuan_per_h_schemeA'])<.15
        return r
    rows=[]
    for row in plan:
        s,b=row['site'],row['b']
        for rep in range(1,8):
            def add(m,r):
                rows.append(dict(method=m,site=s,b=b,rep=rep,seed=r['seed'],i=r['i'],trigger=r['trigger'],
                    net=r['net_yuan_per_h_schemeA'],safe=int(r['safe_pass']),contact=int(r['true_phys_collision']),
                    reason=r['failure_reason'],t=r['total_time_s'],kg=r['valid_kg_schemeA'],clr=r['min_canopy_clr_m'],
                    soc=r['end_soc_pct'],swing=r['max_swing_deg'],laps=r['laps']))
            for name,i in row['controls'].items():add(name,fetch(s,b,rep,i))
            for policy in row['proposals']:
                i=policy['initial'];ref=fetch(s,b,rep,i);hs=ref['history']
                m=policy['mode'];add('pooled/'+m,ref)
                k=next((j for j in range(1,len(hs)+1) if change(policy,hs[:j])),0)
                if k:
                    assert hs[k-1]['base']=='continue' and i==20
                    assert hs[k-1]['soc']-19>=1.22*max(policy['next_drop'],max(v['drop'] for v in hs[:k]))+.5
                    assert policy['allow'] and hs[k-1]['ratio']<=1.48 and hs[k-1]['swing']<=23
                add('terminal/'+m,fetch(s,b,rep,i,k))
    assert used==set(Z.glob('*.json')) and len(used)>=560
    tab=pd.DataFrame(rows);assert tab.seed.nunique()==210 and tab.groupby('method').size().eq(210).all()
    key='terminal/5B_full'
    def vector(name):return tab[tab.method==name].set_index(['site','b','rep']).sort_index()
    root=vector(key);stats=[];pairs=[]
    for name in sorted(tab.method.unique()):
        v=vector(name);assert v.index.equals(root.index)
        gap=(root.net*100).round().astype(int)-(v.net*100).round().astype(int)
        city=gap.groupby('site').mean().values/100.
        draws=gap.groupby('rep').mean().values/100.
        lo,hi=np.quantile(np.random.default_rng(4791).choice(city,(50000,len(city))).mean(1),[.025,.975])
        null=np.array(list(itertools.product([-1,1],repeat=len(city))))@city
        p=np.mean(abs(null)>=abs(city.sum())-1.e-9)
        stats.append(dict(method=name,net=v.net.mean(),safe=v.safe.sum(),contact=v.contact.sum(),adjusted=int((v.trigger>0).sum()),
               kg_h=v.kg.sum()*3600/v.t.sum(),time_net=np.average(v.net,weights=v.t),worst_soc=v.soc.min(),worst_clr=v.clr.min()))
        pairs.append(dict(first=key,second=name,avg=gap.sum()/21000,different=int(((v.i!=root.i)|(v.trigger!=root.trigger)).sum()),
            lo=lo,hi=hi,p=p,sites_up=int((city>0).sum()),sites_down=int((city<0).sum()),safe_change=int(root.safe.sum()-v.safe.sum()),
            collision_change=int(root.contact.sum()-v.contact.sum()),draws_up=int((draws>0).sum()),draws_down=int((draws<0).sum()),
            **{'draw'+str(i+1):q for i,q in enumerate(draws)}))
    print('verified trials',len(used),'distinct conditions',tab.seed.nunique())
    df=pd.DataFrame(stats).sort_values(['safe','net'],ascending=False)
    tab.to_csv(OUT/'terminal_records.csv',index=False)
    tab.groupby(['method','site']).agg(net=('net','mean'),safe=('safe','sum'),collision=('contact','sum')).to_csv(OUT/'terminal_sites.csv')
    df.to_csv(OUT/'terminal_board.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'terminal_deltas.csv',index=False)
    print(df.head(15).round(3).to_string(index=False))
if __name__=='__main__':main()

