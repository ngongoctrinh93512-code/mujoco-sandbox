"""Reconstruct choices from prior telemetry, verify identical prefixes and independently price simulated responses."""
from source_pack import *
import pandas as pd
from functools import lru_cache
from cold_score import seed
from reserve import action
from terminal_rule import change
from power_rule import revision
import itertools,sys
from power_lock import gen

def validate(r):
    assert r['dt']==.002
    assert r['valid_kg_schemeA']==(r['raw_kg'] if r['safe_pass'] else 0.)
    if r['safe_pass']:
        assert r['violations']==0 and r['laps']>0 and r['end_soc_pct']>=15
        assert r['min_canopy_clr_m']>=3 and r['max_swing_deg']<=30 and not r['true_phys_collision']
    pay=(r['valid_kg_schemeA']*.16448169275842278-18.66-r['energy_wh']*.0007936234346310782)*3600/r['total_time_s']-40.005397789686
    assert abs(pay-r['net_yuan_per_h_schemeA'])<.15

def values(kind):
    lock=load('code/power.json'); assert lock==gen()
    dev=kind=='reserve_dev'
    root=Path('raw')/kind
    n=7 if dev else lock['reps']
    used=set()
    def expected(s,b,rep):
        return seed(s,b)+(2300000+10000*rep if dev else lock['seeds_added'][rep-1])
    @lru_cache(None)
    def fetch(s,b,rep,i,k=0,d=0):
        if not k:d=0
        if dev:
            f=(root if k else Path('raw/terminal'))/f'{s}_{b}_{rep}_{i}_{k}.json'
        else:f=root/f'{s}_{b}_{rep}_{i}_{k}_{d}.json'
        r=load(f);validate(r)
        if f.parent==root:used.add(f)
        assert r['site']==s and r['b']==b and r['seed']==expected(s,b,rep)
        assert r['rep']==rep and r['i']==i and r['trigger']==k and r.get('delta',d)==d
        if k:
            ref=fetch(s,b,rep,i)
            assert d in (-6,4) and ref['history'][k-1]['base']=='continue'
            assert r['history'][:k]==ref['history'][:k]
            assert r['work'][k]==(d if dev else [i,d])
        assert all(v==i for j,v in enumerate(r['work']) if not k or j!=k)
        assert len(r['work'])==1+sum(h['base']=='continue' for h in r['history'])
        return r
    rows=[]
    def add(m,s,b,rep,r,d=0):
        rows.append(dict(method=m,site=s,b=b,rep=rep,seed=r['seed'],i=r.get('i',-1),trigger=r.get('trigger',0),
            delta=d if r.get('trigger',0) else 0,net=r['net_yuan_per_h_schemeA'],safe=int(r['safe_pass']),
            contact=int(r['true_phys_collision']),reason=r['failure_reason'],t=r['total_time_s'],kg=r['valid_kg_schemeA'],
            clr=r['min_canopy_clr_m'],soc=r['end_soc_pct'],swing=r['max_swing_deg'],laps=r['laps']))
    for row in lock['rows']:
        s,b=row['site'],row['b']
        for rep in range(1,n+1):
            if not dev:
                for m,i in row['controls'].items():add(m,s,b,rep,fetch(s,b,rep,i))
            for p in row['proposals']:
                i=p['initial'];m=p['mode']
                r=fetch(s,b,rep,i);hs=r['history']
                add('pooled/'+m,s,b,rep,r)
                k=action(p,hs)
                add('reserve/'+m,s,b,rep,fetch(s,b,rep,i,k,-6),-6)
                if not dev:
                    k=next((j for j in range(1,len(hs)+1) if change(p,hs[:j])),0)
                    add('terminal/'+m,s,b,rep,fetch(s,b,rep,i,k,4),4)
                    k,d=revision(p,hs)
                    z=fetch(s,b,rep,i,k,d)
                    assert revision(p,z['history'])==(k,d)
                    add('power/'+m,s,b,rep,z,d)
    if not dev:
        from separate import separated
        split=separated(lock['rows']);assert split==load('code/split.json')
        for row in split['rows']:
            s,b=row['site'],row['b']
            for rep in range(1,n+1):
                for p in row['proposals']:
                    i=p['initial'];r=fetch(s,b,rep,i)
                    k,d=revision(p,r['history'])
                    z=fetch(s,b,rep,i,k,d)
                    assert revision(p,z['history'])==(k,d)
                    add('split/'+p['mode'],s,b,rep,z,d)
    assert used==set(root.glob('*.json'))
    print(kind,'trajectories',len(used))
    table=pd.DataFrame(rows)
    assert not table.duplicated(['method','site','b','rep']).any()
    assert table.seed.nunique()==n*30 and table.groupby('method').size().eq(n*30).all()
    if not dev:
        rows=[]
        for f in Path('raw/fresh16/raw/heldout16').glob('*.json'):
            chain=load(f);assert len(chain)==5
            for r in chain:
                s,b,m=r['site'],r['sortie_idx'],r['policy'];validate(r)
                assert r['seed']==expected(s,b,1)
                assert r['active_god']==(m=='god_view_oracle')
                assert set(r['speed'])<=set(c[0] for c in r['commands'])
                add('legacy/'+m,s,b,1,r)
        old=pd.DataFrame(rows)
        assert len(old)==480 and not old.duplicated(['site','b','method']).any() and old.method.nunique()==16
        assert set(old.method)==set(pd.read_csv(OUT/'leaderboard.csv').method.str.extract(r'^(legacy/.*)$')[0].dropna())
        first=pd.concat([table.loc[table.rep==1],old],ignore_index=True)
        summarize(first,'fresh16',lock['primary'])
        summarize(table,'split',split['secondary'])
    summarize(table,kind,'reserve/5B_full' if dev else lock['primary'])

def summarize(tab,tag,primary):
    def get(m):return tab[tab.method==m].set_index(['site','b','rep']).sort_index()
    a=get(primary);stats=[]
    for name in tab.method.unique():
        v=get(name);assert a.index.equals(v.index) and a.seed.equals(v.seed)
        diff=(100*a.net).round().astype(int)-(100*v.net).round().astype(int)
        city=diff.groupby('site').mean().values/100.
        draws=diff.groupby('rep').mean().values/100.
        lo,hi=np.quantile(np.random.default_rng(48189).choice(city,(50000,6)).mean(1),[.025,.975])
        null=np.array(list(itertools.product([-1,1],repeat=6)))@city
        p=np.mean(abs(null)>=abs(city.sum())-1.e-9)
        stats.append(dict(method=name,net=v.net.mean(),safe=v.safe.sum(),contact=v.contact.sum(),
            more=sum(v.delta>0),less=sum(v.delta<0),kg_h=v.kg.sum()*3600/v.t.sum(),
            time_net=np.average(v.net,weights=v.t),worst_soc=v.soc.min(),worst_clr=v.clr.min(),
            advantage=diff.mean()/100.,lo=lo,hi=hi,p=p,safety_gap=a.safe.sum()-v.safe.sum(),
            contact_gap=a.contact.sum()-v.contact.sum(),draw_wins=sum(draws>0),draw_losses=sum(draws<0),
            better_sites=sum(city>0),worse_sites=sum(city<0),
            different=int(((a.i!=v.i)|(a.trigger!=v.trigger)|(a.delta!=v.delta)).sum()) if 'legacy/' not in name else None,
            **{'draw'+str(i+1):q for i,q in enumerate(draws)}))
    df=pd.DataFrame(stats).sort_values('net',ascending=False)
    tab.to_csv(OUT/f'{tag}_records.csv',index=False)
    tab.groupby(['method','site']).agg(net=('net','mean'),safe=('safe','sum'),collision=('contact','sum')).to_csv(OUT/f'{tag}_sites.csv')
    df.to_csv(OUT/f'{tag}_board.csv',index=False)
    rivals=df[df.method!=primary]
    wins=((rivals.advantage>0)&(rivals.safety_gap>=0)&(rivals.contact_gap<=0))
    print(tag,primary,len(a),'strict wins',wins.sum(),'of',len(rivals),flush=True)
    print(df[df.method.str.startswith(primary.split('/')[0]+'/')|df.method.isin(['pooled/5B_full','local/5B_full','fixed/P20','legacy/god_view_oracle','legacy/pi_rl_wam_dit5b'])].iloc[:,:7].round(3).to_string(index=False))
if __name__=='__main__':
    for k in sys.argv[1:] or ['reserve_dev','power']:
        assert k in ('reserve_dev','power')
        values(k)

