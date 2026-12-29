"""Conditional comparisons. No new absolute rates inferred for conditions that cancel."""
from score import *
from robust import MM
def main():
    cfg=get('code/confirm.json')['policies']
    methods=['sensors','M3_RGB1f_full','M1_WAM_Full17f_full','5B_single','5B_zero','5B_swap','LCB','Mean','Maximin','MatchedLCB']
    @lru_cache(None)
    def obs(s,b,i,r):
        a=get('raw/pairs/%s_%d_%d_%d.json'%(s,b,i,r))
        assert a['seed']==seed(s,b)+401000+20000*r
        check(dict(a,seed=seed(s,b)),s,b)
        assert (a['b'],a['i'])==(b,i) and a['requested']==list(MM[i])
        assert all(v==MM[i,2] for v in a['loaded_commands'])
        return a
    rows=[];details=[]
    for subset,cond in [('six',six),('twenty',keys)]:
        for name in methods:
            gains=[];safeties=[];crashes=[];n_diff=0;sites=set()
            for s,b in cond:
                j=keys.index((s,b));i=cfg['5B_full'][j];k=cfg[name][j]
                if i==k:continue
                sites.add(s);n_diff+=1
                effects=[]
                for d in range(1,7):
                    x=obs(s,b,i,d);y=obs(s,b,k,d)
                    diff=[x[TAGS[0]]-y[TAGS[0]],int(x['safe_pass'])-int(y['safe_pass']),int(x['true_phys_collision'])-int(y['true_phys_collision'])]
                    details.append(dict(scope=subset,second=name,site=s,b=b,seed=x['seed'],first_action=i,other_action=k,
                           first_net=x[TAGS[0]],other_net=y[TAGS[0]],first_safe=x['safe_pass'],other_safe=y['safe_pass'],gap=diff[0]))
                    effects.append(diff)
                gap,passed,crash=np.array(effects).T
                gains.append(gap);safeties.append(passed);crashes.append(crash)
            def total(x):return np.sum(x,axis=0) if len(x) else np.zeros(6)
            g=total(gains)/len(cond)
            rows.append(dict(scope=subset,second=name,n=len(cond),changed=n_diff,sites=len(sites),
                mean_gap=g.mean(),min_gap=g.min(),max_gap=g.max(),positive=(g>1e-9).sum(),negative=(g< -1e-9).sum(),
                safe_gap_total=total(safeties).sum(),collision_gap_total=total(crashes).sum(),
                **{'draw'+str(i+1):x for i,x in enumerate(g)}))
    assert obs.cache_info().misses==len(list(Path('raw/pairs').glob('*.json')))==414
    pd.DataFrame(rows).to_csv(R/'replicates.csv',index=False);pd.DataFrame(details).to_csv(R/'pair_details.csv',index=False)
    c=pd.read_csv(R/'second_paired.csv')
    combined=[]
    for z in rows:
        r=c[(c.scope==z['scope']) & (c.second==z['second'])].iloc[0]
        assert z['changed']==r.changed
        q=np.array([r.net_gap]+[z['draw'+str(i+1)] for i in range(6)])
        combined.append(dict(scope=z['scope'],second=z['second'],changes=z['changed'],sites=z['sites'],avg=q.mean(),initial=r.net_gap,
            added=z['mean_gap'],min=q.min(),max=q.max(),won=int((q>1.e-8).sum()),lost=int((q< -1.e-8).sum()),
            safe_change=int(r.safe_gap+z['safe_gap_total'])))
    pd.DataFrame(combined).to_csv(R/'pooled.csv',index=False)
    print(pd.DataFrame(rows).iloc[:,:11].round(3).to_string(index=False))
if __name__=='__main__':main()

