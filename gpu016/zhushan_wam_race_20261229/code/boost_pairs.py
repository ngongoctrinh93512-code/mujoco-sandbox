"""Learn a shared switching gate on exact +4/-6 counterfactuals.
Log the smaller historical steps too, but do not impute unobserved responses.
"""
from boost_energy import *
from boost_policy import charge,choose
def pairs():
    rec=[];seen=set()
    for src in ['power','terminal','reserve_dev','sprint']:
        for f in sorted(Path('raw',src).glob('*.json')):
            a=load(f);k=a['trigger']
            if not k:continue
            i,s,b,rep,d=a['i'],a['site'],a['b'],a['rep'],a.get('delta',4 if src=='terminal' else -6)
            sub='terminal' if src=='reserve_dev' else src
            y=load(Path('raw',sub,f'{s}_{b}_{rep}_{i}_0'+('_0' if sub!='terminal' else '')+'.json'))
            assert a['seed']==y['seed'] and (a['seed'],i,k,d) not in seen
            seen.add((a['seed'],i,k,d))
            h=y['history'][:k]
            assert a['history'][:k]==h and h[-1]['base']=='continue'
            m=menu(s)[ARMS.index(i)][2]
            gain=a['net_yuan_per_h_schemeA']-y['net_yuan_per_h_schemeA']
            ok=int(a['safe_pass'])-int(y['safe_pass'])
            collision=int(a['true_phys_collision'])-int(y['true_phys_collision'])
            rec.append(dict(src=src,seed=a['seed'],site=s,b=b,i=i,k=k,kg=m,d=d,net=gain,safe=ok,contact=collision,
                swing=h[-1]['swing'],tension=h[-1]['ratio'],soc=h[-1]['soc'],util=gain+120*ok-300*collision))
    assert len(rec)==492
    return pd.DataFrame(rec)
def risk_of(m,s,i):
    z=views(m)
    j=S.index(s)
    if m.startswith('5B'):return float(z[j,ARMS.index(i),:,-2:].sum(1).mean())
    return float(np.clip(.45+1.5*(X[j,9]/X[j,8]-1.32),0.,1.))
def learn():
    p=pairs()
    oof=pd.read_csv(BOUT/'energy_oof.csv')
    t=p.merge(oof,on=['seed','site','b','i','k'],validate='many_to_one',how='left')
    assert len(t)==492 and not t.isna().any().any()
    # Never use another treatment's outcome as a proxy for the requested action.
    t=t[t.d.isin([-6,4])]
    ds=t.d.values
    floor=t.rule.values
    decline=floor[:,None]+.5*np.clip(t[VARS].values-floor[:,None],-3.,4.)
    margin=(t.soc.values[:,None]-19.)-decline
    ratio=(t.soc.values[:,None]-19.)/np.maximum(1.,decline)
    rough=(t.b.values[:,None]>=4).astype(float)
    risk=np.array([[risk_of(m,s,i) for m in VARS] for s,i in zip(t.site,t.i)])
    soft=((t.swing.values<23.)&(t.tension.values<1.48)&(t.kg.values<=86))[:,None]
    candidates=[]
    # Use only the first eligible landing when there is a single likely remaining lap.
    for stop in [1.50,1.60,1.70,1.80]:
        band=ratio<=stop
        def value(pick):
            result=(np.clip(t.util.values,-180.,180.)@pick)/len(t)
            return result.mean()-.25*result.std()
        down=[]
        for lo,stress,heavy,tense in itertools.product([-1.,0.,1.,2.,3.],[0.,1.,2.,3.,4.],[0.,1.,2.,3.,4.],[0.,2.,4.]):
            threshold=lo+stress*rough+heavy*(t.kg.values[:,None]>=85)+tense*(t.tension.values[:,None]>=1.42)
            take=(ds==-6)[:,None]&band&(margin<threshold)
            down.append((value(take),lo,stress,heavy,tense))
        up=[]
        for hi,widen,r in itertools.product([3.,4.,5.,6.,7.,8.],[0.,1.,2.,3.,4.,5.,6.],[.4,.45,.50,.55,.6,.7,1.1]):
            take=(ds==4)[:,None]&band&soft&(risk<r)&(margin>=hi+widen*rough)
            if not (take&(t.safe.values[:,None]<0)).any():up.append((value(take),hi,widen,r))
        for x,l,st,h,tens in down:
            for y,u,w,r in up:
                if l+st+h+tens<=u+w and l+h+tens<=u:candidates.append((x+y,[l,st,u,w,stop,r,h,tens]))
    best=max(x[0] for x in candidates)
    gate=min([a for v,a in candidates if v>=best-1e-9],key=lambda a:sum(abs(q-v) for q,v in zip(a,[0,2,5,3,1.6,.5,0,0])))
    lo,stress,hi,widen,stop,r,heavy,tense=gate
    threshold=lo+stress*rough+heavy*(t.kg.values[:,None]>=85)+tense*(t.tension.values[:,None]>=1.42)
    drop=(t.kg.values>=72)[:,None]&(margin<threshold)&(ratio<=stop)
    add=~drop&soft&(risk<r)&(margin>=hi+widen*rough)&(ratio<=stop)
    assert not (drop&add).any()
    keep=drop&(ds==-6)[:,None]|add&(ds==4)[:,None]
    records=[]
    for j,m in enumerate(VARS):
        for d in (-6,4):
            g=t[ds==d];q=t[keep[:,j]&(ds==d)]
            records.append(dict(method=m,delta=d,available=len(g),selected=len(q),mean_available=g.net.mean(),mean_selected=q.net.mean(),
                safe_available=g.safe.sum(),safe_selected=q.safe.sum(),gain=q.net.sum(),contact=q.contact.sum()))
    return p,gate,pd.DataFrame(records)
if __name__=='__main__':
    pairs_df,gate,table=learn()
    pairs_df.to_csv(BOUT/'pairs.csv',index=False)
    table.to_csv(BOUT/'final_pairs.csv',index=False)
    print(gate)
    print(table.round(2).to_string(index=False))
    f=BOUT/'final_gate.json'
    if f.exists():assert load(f)==gate
    else:f.write_text(json.dumps(gate))
