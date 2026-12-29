"""Independent battery audit. Read-only on all outputs of the simulator and frozen controllers."""
from fit_world import *
import learn,pandas as pd
from collections import defaultdict
from functools import lru_cache
def get(path):return json.loads(Path(path).read_text())
keys=[(S[j],b) for j,b,w in new_conditions()]
six=[(s,b) for s,b in keys if s in SIX]
def seed(s,b):return 8913000+100*(SIX.index(s) if s in SIX else 10+S.index(s))+b*17
def check(r,s,b):
    assert r['site']==s and r['seed']==seed(s,b)
    assert r['dt']>0 and r['valid_kg_schemeA']==(r['raw_kg'] if r['safe_pass'] else 0.)
    assert not r['safe_pass'] or (not r['true_phys_collision'] and r['violations']==0 and r['laps']>=1 and
        r['min_canopy_clr_m']>=3 and r['end_soc_pct']>=15 and r['max_swing_deg']<=30)
    rate=(r['valid_kg_schemeA']*.16448169275842278-18.66-r['energy_wh']*.0007936234346310782)*3600/r['total_time_s']-40.005397789686
    assert abs(rate-r['net_yuan_per_h_schemeA'])<.15,(s,b,rate,r['net_yuan_per_h_schemeA'])
@lru_cache(None)
def get_arm(s,b,i):
    folder='common' if i<7 else 'follow'
    r=get(f'raw/{folder}/{s}_{b}_{i}.json')
    check(r,s,b)
    assert (r['b'],r['i'])==(b,i) and r['requested']==list(M[i])
    assert all(v==M[i,2] for v in r['loaded_commands'])
    return r
def pack(choices,keys):
    assert len(choices)==len(keys)
    return {(s,b):get_arm(s,b,i) for (s,b),i in zip(keys,choices)}
def generate():
    policies={}
    lock=get('fit/locked.json')
    assert [tuple(r[:2]) for r in lock['keys']]==keys and lock['menu']==M[:7].tolist()
    for k,v in lock['actions'].items():policies['seven/'+k]=pack(v,keys)
    for k,pol in read('models').items():
        t={}
        for s,b in keys:
            last=Z[s]['rows'][0][0] if b==1 else t[s,b-1]
            i=learn.act(Z[s],b,last,pol)
            t[s,b]=get_arm(s,b,i)
        policies['prior/'+k]=t
    for k,v in get('encoder/actors.json').items():policies['transfer/'+k]=pack(v['actions'],six)
    ex=get('code/extension_locked.json')
    assert [tuple(t) for t in ex['keys']]==six
    for k,v in ex['actions'].items():policies['eleven/'+k]=pack(v,six)
    old=defaultdict(dict)
    for f in Path('raw/old').glob('*.json'):
        for r in get(f):
            s=r['site'];b=r['sortie_idx'];k=r['policy']
            check(r,s,b);assert bool(r['active_god'])==(k=='god_view_oracle') and not (s,b) in old[k]
            assert set(r['speed'])<=set(c[0] for c in r['commands'])
            old[k][s,b]=r
    assert len(old)==16 and all(set(v)==set(six) for v in old.values())
    for k,v in old.items():policies['legacy/'+k]=v
    policies['upper/best7']={(s,b):max([get_arm(s,b,i) for i in range(7)],key=lambda r:r[TAGS[0]]) for s,b in keys}
    return policies
def stats(data,cond):
    arr=[data[k] for k in cond]
    def a(k):return np.array([r[k] for r in arr])
    return dict(n=len(arr),safe=a('safe_pass').sum(),collision=a('true_phys_collision').sum(),
        margin=a('margin_breach_3m').sum(),swing=a('swing_violation').sum(),energy=a('energy_wh').mean(),
        net=a(TAGS[0]).mean(),net_time=np.average(a(TAGS[0]),weights=a('total_time_s')),
        throughput=3600*a('valid_kg_schemeA').sum()/a('total_time_s').sum(),raw=a(TAGS[1]).mean())
def compare(data,other,cond):
    dif=np.array([data[k][TAGS[0]]-other[k][TAGS[0]] for k in cond])
    g=pd.Series(dif).groupby([k[0] for k in cond]).mean().values
    lo,hi=np.percentile(np.random.default_rng(2901).choice(g,(20000,len(g))).mean(1),[2.5,97.5])
    p=np.nan
    if len(g)<=10:
        null=np.asarray(list(itertools.product([1,-1],repeat=len(g))))@g
        p=np.mean(abs(null)>=abs(g.sum())-1e-8)
    return dict(net_gap=dif.mean(),site_gap=g.mean(),lo=lo,hi=hi,sign_flip=p,better_sites=sum(g>1.e-7),worse_sites=sum(g< -1.e-7),
        better=sum(dif>0),worse=sum(dif<0),safe_gap=sum(int(data[k]['safe_pass'])-int(other[k]['safe_pass']) for k in cond))
def main():
    tables=generate()
    out=[];cmp=[];detail=[]
    for name,t in tables.items():
        for (s,b),r in t.items():
            detail.append(dict(model=name,site=s,b=b,action=r.get('i',-1),reason=r['failure_reason'],**{k:r[k] for k in TAGS}))
    pd.DataFrame(detail).to_csv(R/'decisions.csv',index=False)
    for scope,cond in [('six',six),('twenty',keys),('other14',[k for k in keys if k not in six])]:
        for name,t in tables.items():
            if not set(cond)<=t.keys():continue
            out.append(dict(scope=scope,model=name,**stats(t,cond)))
            for ref in ['seven/5B_full','eleven/5B_full','transfer/5B_full']:
                if set(cond)<=tables[ref].keys():cmp.append(dict(scope=scope,first=ref,second=name,**compare(tables[ref],t,cond)))
    df=pd.DataFrame(out).sort_values(['scope','net'],ascending=[True,False])
    df.to_csv(R/'leaderboard.csv',index=False)
    pd.DataFrame(cmp).to_csv(R/'contrasts.csv',index=False)
    fc=np.load(F/'forecasts.npz');ref=np.array([[[get_arm(s,b,i)[k] for k in TAGS] for i in range(7)] for s,b in keys])
    scores=[]
    for k in fc.files:
        v=fc[k];assert v.shape==ref.shape
        scores.append(dict(model=k,**{f'mae_{tag}':np.abs(v[...,j]-ref[...,j]).mean() for j,tag in enumerate(TAGS)},
            brier=np.mean((v[...,2].clip(0,1)-ref[...,2])**2)))
    pd.DataFrame(scores).to_csv(R/'dynamics.csv',index=False)
    for scope in ['six','twenty']:
        print(df.query('scope==@scope')[['model','safe','collision','net','throughput']].head(12).round(3).to_string(index=False))
if __name__=='__main__':main()

