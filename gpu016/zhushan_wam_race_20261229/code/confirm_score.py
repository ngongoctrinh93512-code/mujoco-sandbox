"""Evaluate independent seeds after one declared policy redesign."""
from score import *
from robust import hist,AA,MM,fit,MODES
def main():
    manifest=get('code/confirm.json')
    assert list(map(tuple,manifest['keys']))==keys
    train=hist();assert np.isfinite(train[...,0]).sum()==984
    for mode in MODES:
        assert manifest['policies'][mode]==fit(mode,train,new_conditions())
    expected={tuple(j) for j in manifest['jobs']}
    assert len(expected)==len(list(Path('raw/confirm').glob('*.json')))==163
    assert not {seed(*t)+401000 for t in keys}&{seed(*t) for t in keys}
    records={}
    for s,b,i in expected:
        r=get('raw/confirm/%s_%s_%s.json'%(s,b,i))
        assert r['seed']==seed(s,b)+401000 and r['b']==b and r['i']==i
        check(dict(r,seed=seed(s,b)),s,b)
        assert (s in SIX or i<7) and list(MM[i])==r['requested']
        assert all(v==MM[i,2] for v in r['loaded_commands'])
        records[s,b,i]=r
    tables={};used=set();details=[]
    for name,v in manifest['policies'].items():
        t={}
        assert len(v)==len(keys)
        for (s,b),i in zip(keys,v):
            r=records[s,b,i];used.add((s,b,i));t[s,b]=r
            details.append(dict(model=name,site=s,b=b,action=i,seed=r['seed'],reason=r['failure_reason'],**{k:r[k] for k in TAGS}))
        tables[name]=t
    assert used==expected
    pd.DataFrame(details).to_csv(R/'second_decisions.csv',index=False)
    rows=[];paired=[]
    for tag,cond in [('six',six),('twenty',keys),('other14',[k for k in keys if k not in six])]:
        for name,t in tables.items():
            rows.append(dict(scope=tag,model=name,**stats(t,cond)))
            paired.append(dict(scope=tag,first='5B_full',second=name,
                  changed=sum(t[k]['i']!=tables['5B_full'][k]['i'] for k in cond),
                  **compare(tables['5B_full'],t,cond)))
    df=pd.DataFrame(rows).sort_values(['scope','net'],ascending=[True,False])
    df.to_csv(R/'second.csv',index=False)
    pd.DataFrame(paired).to_csv(R/'second_paired.csv',index=False)
    site=[]
    for s in S:
        for name,t in tables.items():site.append(dict(site=s,model=name,**stats(t,[k for k in keys if k[0]==s])))
    pd.DataFrame(site).to_csv(R/'second_sites.csv',index=False)
    print(df[df.scope!='other14'][['scope','model','safe','collision','net','throughput']].round(3).to_string(index=False))
if __name__=='__main__':main()

