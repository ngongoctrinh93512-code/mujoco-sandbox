"""Reproduce the decision log, then score all trials and the entire population, no filtering on safety."""
from sprint_lock import *
from score_power import validate
from sprint_protocol import expected
from functools import lru_cache
from collections import Counter
ROOT=Path('raw/sprint')
def legacy():
    res=[]
    for f in sorted(Path('raw/sprint16/raw/heldout16').glob('*.json')):
        rr=load(f)
        assert len(rr)==5
        for r in rr:
            validate(r)
            s,b,m=r['site'],r['sortie_idx'],r['policy']
            assert r['active_god']==(m=='god_view_oracle')
            assert set(r['speed'])<=set(c[0] for c in r['commands'])
            assert r['seed']==expected(s,b,1,S,SIX)
            res.append(summary('legacy/'+m,s,b,1,r))
    t=pd.DataFrame(res)
    old=pd.read_csv(OUT/'fresh16_board.csv')
    assert set(t.method)==set(old.loc[old.method.str.startswith('legacy/'),'method'])
    assert len(t)==480 and t.method.nunique()==16
    return t
def summary(name,s,b,rep,r):
    return dict(method=name,site=s,b=b,rep=rep,seed=r['seed'],i=r.get('i',-1),trigger=r.get('trigger',0),delta=r.get('delta',0),
        net=r['net_yuan_per_h_schemeA'],safe=int(r['safe_pass']),collision=int(r['true_phys_collision']),
        reason=r['failure_reason'],t=r['total_time_s'],kg=r['valid_kg_schemeA'],clr=r['min_canopy_clr_m'],
        soc=r['end_soc_pct'],swing=r['max_swing_deg'],laps=r['laps'])
def records(plan):
    files=set()
    @lru_cache(None)
    def fetch(s,b,rep,i,k=0,d=0):
        f=ROOT/f'{s}_{b}_{rep}_{i}_{k}_{d}.json'
        r=load(f);files.add(f)
        validate(r)
        assert all(r[n]==v for n,v in zip(['site','b','rep','i','trigger','delta'],[s,b,rep,i,k,d]))
        assert r['seed']==expected(s,b,rep,S,SIX) and r['dt']==.002
        h,v,kg=actions(s)[ALL_IDS.index(i)]
        assert r['requested']==[h,38.71 if i==0 else h,v,kg]
        assert set(r['speeds']).issubset({v})
        hist=r['history'];soc=97.
        for q,z in enumerate(hist):
            assert abs(soc-z['soc']-z['drop'])<1.e-7 and z['drop']>=0
            soc=z['soc']
        assert len(r['work'])==1+sum(o['base']=='continue' for o in hist)
        if k:
            ref=fetch(s,b,rep,i)
            assert d in (-6,-4,2,4) and ref['history'][k-1]['base']=='continue'
            assert ref['history'][:k]==hist[:k] and r['work'][k]==[i,d]
        assert all(a==i for u,a in enumerate(r['work']) if k!=u or k==0)
        return r
    data=[]
    for row in plan['rows']:
        s,b=row['site'],row['b']
        for rep in range(1,REPS+1):
            for name,p in row['policies'].items():
                i=p['initial'];base=fetch(s,b,rep,i)
                k,d=decide(p,base['history'])
                res=fetch(s,b,rep,i,k,d)
                assert decide(p,res['history'])==(k,d)
                if k:assert decide(p,res['history'][:k-1])==(0,0)
                data.append(summary(name,s,b,rep,res))
    t=pd.DataFrame(data)
    assert len(files)==len(list(ROOT.glob('*.json'))) and files==set(ROOT.glob('*.json'))
    assert len([f for f in files if f.name.endswith('_0_0.json')])==897
    assert not t.duplicated(['method','site','b','rep']).any()
    assert t.seed.nunique()==72*REPS
    print('verified fixed and changed responses',len(files),'assignments',len(t))
    return t
def comparison(table,ref,tag):
    def select(name):return table[table.method==name].set_index(['site','b','rep']).sort_index()
    a=select(ref)
    assert len(a) and a.seed.nunique()==len(a)
    nsites=a.index.get_level_values('site').nunique()
    z=np.random.default_rng(11470).integers(0,nsites,size=(30000,nsites))
    # For 20 sites, use a seeded Monte Carlo test. Exact enumeration for 6.
    if nsites<=10:flips=np.array(list(itertools.product([-1,1],repeat=nsites)))
    else:flips=np.random.default_rng(1001).choice([-1,1],size=(50000,nsites))
    counts=a.groupby(level='site').size().values
    weights=counts/len(a)
    rows=[]
    for name in sorted(table.method.unique()):
        q=select(name);assert q.index.equals(a.index) and q.seed.equals(a.seed)
        gain=(a.net*100).round().astype(int)-(q.net*100).round().astype(int)
        per=gain.groupby(level='site').mean().values/100
        rep=gain.groupby(level='rep').mean().values/100
        draws=np.sum((per*counts)[z],1)/np.sum(counts[z],1)
        lo,hi=np.quantile(draws,[.025,.975])
        null=flips@(per*weights)
        p=(abs(null)>=abs(gain.mean()/100)-1.e-8).mean()
        dm=None if name.startswith('legacy/') else sum((q.i!=a.i)|(q.trigger!=a.trigger)|(q.delta!=a.delta))
        rows.append(dict(method=name,n=len(q),net=q.net.mean(),safe=q.safe.sum(),collision=q.collision.sum(),
            more=sum(q.delta>0),less=sum(q.delta<0),low_soc=sum(q.soc<=19),
            time_net=np.average(q.net,weights=q.t),kg_h=3600*q.kg.sum()/q.t.sum(),min_clr=q.clr.min(),
            gap=gain.sum()/(100*len(q)),lo=lo,hi=hi,p=p,safe_gap=a.safe.sum()-q.safe.sum(),collision_gap=a.collision.sum()-q.collision.sum(),
            different=dm,sites_up=sum(per>0),sites_down=sum(per<0),draws_up=sum(rep>0),draws_down=sum(rep<0),
            **{'draw'+str(j+1):v for j,v in enumerate(rep)}))
    df=pd.DataFrame(rows).sort_values('net',ascending=False,kind='stable')
    df.to_csv(D/(tag+'.csv'),index=False)
    d=df[df.method!=ref];wins=(d.gap>0)&(d.safe_gap>=0)&(d.collision_gap<=0)
    print(tag,ref,'strict wins',wins.sum(),'/',len(d),'tied net',sum(d.gap==0))
    print(df.iloc[:6,:7].round(3).to_string(index=False))
    print(df[df.method==ref].iloc[:,:7].round(3).to_string(index=False))
def main():
    plan=load('code/sprint_lock.json')
    assert plan==build()
    t=records(plan);old=legacy()
    full=t.groupby('method').size()
    complete=full[full==72*REPS].index
    assert len(complete)==35
    panel=t[t.method.isin(complete)]
    six=t[t.site.isin(SIX)]
    earlier=pd.read_csv(OUT/'power_board.csv').method.str.replace('local/','prior/',regex=False)
    assert set(earlier)<=set(six.method)
    assert len(six)==99*30*REPS
    assert set(old.seed)==set(six[six.rep==1].seed)
    first=pd.concat([six[six.rep==1],old],ignore_index=True)
    ledger=pd.concat([t,old],ignore_index=True)
    ledger.to_csv(D/'records.csv',index=False)
    ledger.groupby(['method','site']).agg(n=('safe','size'),net=('net','mean'),safe=('safe','sum'),collision=('collision','sum')).to_csv(D/'sites.csv')
    ref=plan['primary']
    comparison(panel,ref,'twenty')
    comparison(six,ref,'six')
    comparison(first,ref,'first')
    comparison(six,plan['source_only'],'transfer')
    comparison(panel[~panel.site.isin(SIX)],ref,'other14')
if __name__=='__main__':main()
