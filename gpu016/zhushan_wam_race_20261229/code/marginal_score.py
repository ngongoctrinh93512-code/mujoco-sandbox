"""Verify the predeclared secondary comparison without overwriting primary scores."""
import boost_score as bs
from marginal_lock import *
from boost_protocol import PRIMARY as MAIN
from functools import lru_cache
from collections import Counter
ROOT=Path('raw/marginal')

def replay():
    plan=load('code/marginal_lock.json')
    assert plan==build()[0]
    incumbent=load('code/boost_lock.json')
    data=[];used=set()
    @lru_cache(None)
    def get(s,b,r,i,k=0,d=0):
        name=f'{s}_{b}_{r}_{i}_{k}_{d}.json'
        hit=[q/name for q in [ROOT,bs.REF,bs.NEW] if (q/name).exists()]
        assert len(hit)==1,(name,hit)
        f=hit[0]
        if f.parent==ROOT:used.add(f)
        z=load(f);validate(z)
        assert tuple(z[n] for n in ('site','b','rep','i','trigger','delta'))==(s,b,r,i,k,d)
        assert z['seed']==expected(s,b,r,S,SIX) and z['dt']==.002
        h,v,mass=menu(s)[ARMS.index(i)]
        assert z['requested']==[h,38.71 if i==0 else h,v,mass] and set(z['speeds'])<={v}
        seq=[i]*(1+sum(h['base']=='continue' for h in z['history']))
        if k:
            assert 65<=mass+d<=90 and d in (-6,4,8)
            a=get(s,b,r,i)
            assert a['history'][:k]==z['history'][:k] and a['history'][k-1]['base']=='continue'
            seq[k]=[i,d]
        assert seq==z['work']
        soc=97.
        for e in z['history']:
            assert abs(soc-e['drop']-e['soc'])<1.e-7 and e['drop']>=0.
            soc=e['soc']
        return z
    for t,(row,other) in enumerate(zip(plan['rows'],incumbent['rows'],strict=True)):
        s,b=keys[t];assert (s,b)==(row['site'],row['b'])==(other['site'],other['b'])
        for name,p in row['policies'].items():
            i=p['initial']
            assert i==other['policies'][name.replace('marginal/','boost/')]['initial']
            for r in (1,2,3):
                base=get(s,b,r,i)
                k,d=choose(p,base['history'])
                z=get(s,b,r,i,k,d)
                assert choose(p,z['history'])==(k,d)
                if k:
                    assert choose(p,z['history'][:k-1])==(0,0)
                    assert choose(p,z['history'][:k])==(k,d)
                    if d==8:assert b<=3 and p['kg']<=82
                data.append(bs.tab.summary(name,s,b,r,z))
    assert used==set(ROOT.glob('*.json'))
    df=pd.DataFrame(data)
    assert len(df)==216*7 and df.seed.nunique()==216 and not df.duplicated(['method','seed']).any()
    print('branches',len(used),'replayed decisions',len(df))
    return df

def main():
    m=replay();old=pd.read_csv(BOUT/'records.csv')
    t=pd.concat([m,old],ignore_index=True)
    assert Counter(t.groupby('method').size())==Counter({216:60,90:64,30:16})
    t.to_csv(OUTM/'records.csv',index=False)
    full=t.groupby('method').size()
    panel=t[t.method.isin(full[full==216].index)]
    six=t[t.site.isin(SIX)&~t.method.str.startswith('legacy/')]
    first=t[t.site.isin(SIX)&(t.rep==1)]
    # Identical assignment at the three sites and unchanged outcomes on all others.
    rec=pd.read_csv(BOUT/'shared_cases.csv')
    same=panel.copy()
    for a in rec.to_dict(orient='records'):
        ix=same.seed==a['seed'];assert ix.sum()==60
        for k,v in a.items():
            if k not in ('method','site','b','rep','seed'):same.loc[ix,k]=v
    same.to_csv(OUTM/'shared_records.csv',index=False)
    checks=[]
    bs.tab.D=OUTM
    for name,q in [('first',first),('six',six),('twenty',panel),('shared',same),('other14',panel[~panel.site.isin(SIX)])]:
        bs.tab.comparison(q,PRIMARY,name)
        board=pd.read_csv(OUTM/(name+'.csv'))
        primary=q[q.method==PRIMARY].sort_values('seed')
        assert set(board.method)==set(q.method) and set(pd.read_csv(BOUT/(name+'.csv')).method)<=set(board.method)
        for r in board.itertuples():
            a=q[q.method==r.method].sort_values('seed')
            assert np.array_equal(a.seed,primary.seed)
            assert (r.safe,r.collision,r.n)==(a.safe.sum(),a.collision.sum(),len(a))
            cents=lambda v:sum(round(x*100) for x in v.net)
            assert abs(cents(a)/(r.n*100)-r.net)<1.e-8
            assert abs((cents(primary)-cents(a))/(r.n*100)-r.gap)<1.e-8
        for method in (MAIN,PRIMARY):
            a=board.set_index('method').loc[method]
            rest=board[board.method!=method]
            win=(rest.net<a.net-1.e-8)&(rest.safe<=a.safe)&(rest.collision>=a.collision)
            checks.append(dict(sample=name,method=method,net=a.net,n=a.n,safe=a.safe,contacts=a.collision,
                wins=win.sum(),others=len(rest),ties=(abs(rest.net-a.net)<1e-8).sum(),highest_other=rest.net.max(),
                gap_best=a.net-rest.net.max(),unbeaten=','.join(rest[~win].method)))
    pd.DataFrame(checks).to_csv(OUTM/'audit.csv',index=False)
    t.groupby(['method','site']).agg(n=('seed','size'),safe=('safe','sum'),contact=('collision','sum'),net=('net','mean')).to_csv(OUTM/'sites.csv')
    print('PASS complete prior scope, causal prefixes, matched actual seeds, independent cent totals, unchanged initial assignments')
if __name__=='__main__':main()
