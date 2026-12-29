"""Offline one-step policy improvement on actual paired terminal actions.
No fresh evaluation scores. All six development sites are explicitly treated as known here.
"""
from sprint_fit import *
from sprint_runtime import decide
def pairs():
    out=[];taken=set()
    for kind in ['reserve_dev','terminal','power']:
        for f in sorted(Path('raw',kind).glob('*.json')):
            z=load(f);s=z['site'];b=z['b'];i=z['i'];k=z['trigger']
            if not k:continue
            d=z.get('delta',4 if kind=='terminal' else -6)
            a=Path('raw/power') if kind=='power' else Path('raw/terminal')
            name=f"{s}_{b}_{z['rep']}_{i}_0"+('_0' if kind=='power' else '')+'.json'
            r=load(a/name)
            assert (r['seed'],d,i,k) not in taken
            taken.add((r['seed'],d,i,k))
            h=r['history'][:k]
            assert z['history'][:k]==h and z['seed']==r['seed'] and h[-1]['base']=='continue'
            old=r['net_yuan_per_h_schemeA'];new=z['net_yuan_per_h_schemeA']
            dif=int(z['safe_pass'])-int(r['safe_pass'])
            out.append(dict(site=s,seed=r['seed'],b=b,i=i,delta=d,net=new-old,safe=dif,
                util=new-old+120*dif-300*(int(z['true_phys_collision'])-int(r['true_phys_collision'])),
                ratio=h[-1]['ratio'],swing=h[-1]['swing'],soc=h[-1]['soc'],drop=max(v['drop'] for v in h)))
    assert len(out)==287
    return pd.DataFrame(out)
def prior_risk(m,s,i,enc):
    # For controllers with no pretrained sling head, use their own launch observations.
    j=S.index(s)
    if m.startswith('5B'):
        return float(enc[j,ALL_IDS.index(i),:,-2:].sum(1).mean())
    q=X[j,9]/X[j,8]
    return float(np.clip(.45+1.5*(q-1.32),0.,1.))
def train():
    data=pairs()
    # Only pairs with both base and the specific counterfactual observed are used.
    # Fit smooth binary gates by exact enumeration. The common limits
    # are chosen across all modalities, penalizing safety regressions.
    opts=np.array(list(itertools.product([.35,.4,.45,.5,.55,.6,.7,1.1],[1.22,1.28,1.34,1.40,1.46],[.0,.1,.2,.3])))
    a=data[data.delta==4]
    assert set(a.i)=={20}
    edge=(a.soc-19)/a['drop']
    rough=(a.b>=4).astype(float)
    scores=[];summ=[]
    for m in VARS:
        enc=embed(m)
        risk=np.array([prior_risk(m,s,20,enc) for s in a.site])
        pick=(risk[:,None]<opts[None,:,0])&(edge.to_numpy()[:,None]>=opts[None,:,1]+rough.to_numpy()[:,None]*opts[None,:,2])
        gain=pick.T@a.util.to_numpy()
        count=pick.sum(0)
        scores.append(gain)
        summ.append(count)
    # Share decision surface, average all modalities. Ties closest to a moderate margin.
    obj=np.mean(scores,0)
    best=np.where(obj>=obj.max()-1.e-9)[0]
    idx=min(best,key=lambda k:(np.abs(opts[k]-[.45,1.34,.2])*[1,2,1]).sum())
    # Downward change is most valuable at low charge under high mass spread.
    neg=data[data.delta==-6]
    cfg=np.array(list(itertools.product([1.14,1.18,1.22,1.26,1.30],[0.,.10,.20,.30],[0.,.1,.2,.3])))
    edge=((neg.soc-19)/neg['drop']).to_numpy()
    mask=edge[:,None]<cfg[None,:,0]+np.asarray(neg.b>=4)[:,None]*cfg[None,:,1]+np.asarray(neg.i==21)[:,None]*cfg[None,:,2]
    scores2=mask.T@neg.util.to_numpy()
    idx2=int(scores2.argmax())
    params=dict(up=opts[idx].tolist(),down=cfg[idx2].tolist(),upN=len(a),downN=len(neg),
        upObjective=obj[idx],downObjective=scores2[idx2],up_count={m:int(n[idx]) for m,n in zip(VARS,summ)},down_count=int(mask[:,idx2].sum()))
    return data,params
if __name__=='__main__':
    df,out=train()
    df.to_csv(D/'paired.csv',index=False)
    print(out)
    f=D/'paired_fit.json'
    if f.exists():assert json.loads(f.read_text())==out
    else:f.write_text(json.dumps(out,allow_nan=False))
