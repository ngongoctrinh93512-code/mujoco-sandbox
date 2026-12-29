"""A matched intervention model for the final loaded leg.
Keep old seeds and explicit interventions together, split by site for validation.
Use only old development responses. No boost trial or reference set is opened.
"""
from marginal_menu import *
from scipy.spatial.distance import cdist
from scipy.linalg import cho_solve,cho_factor
from boost_pairs import pairs
from score_power import validate
from functools import lru_cache
OUTM=Path('marginal')
MENU_NEW=load('code/marginal_menu.json')
@lru_cache(None)
def rollout(mode):
    result={}
    assert MENU_NEW==build_menu()
    for view in ['start','center','finish']:
        for part in [0,1]:
            f=f'encoder/marginal_{view}_{part}_{mode}.npz'
            with np.load(f) as z:
                assert str(z['sha'])==str(np.load('encoder/'+mode+'.npz')['sha'])
                assert str(z['menu'])==hashlib.sha256(Path('code/marginal_menu.json').read_bytes()).hexdigest()
                sites=sorted(MENU_NEW)[part::2]
                assert set(z.files)==set(sites)|{'sha','menu'}
                for s in sites:
                    q=z[s]
                    assert q.shape==(len(MENU_NEW[s]),278 if mode.startswith('5B') else 276)
                    assert np.isfinite(q).all()
                    result.setdefault(s,[]).append(q)
    return {s:np.stack(q,1).astype(float) for s,q in result.items()}
@lru_cache(None)
def future_out(mode,s,i,d):
    return rollout(mode)[s][MENU_NEW[s].index(configuration(s,i,d))]
def linked(extra=True):
    out=[];seen=set()
    future={expected(s,b,r,S,SIX) for s,b in keys for r in (1,2,3)}
    for sub in ['terminal','reserve_dev','power','sprint']+(['boost_fill'] if extra else []):
        for f in sorted(Path('raw',sub).glob('*.json')):
            r=load(f)
            if not r['trigger']:continue
            s,b,rep,i,k,seed=[r[n] for n in ('site','b','rep','i','trigger','seed')]
            d=r.get('delta',4 if sub=='terminal' else -6)
            base={'reserve_dev':'terminal','boost_fill':'sprint'}.get(sub,sub)
            root=Path('raw',base)
            y=load(root/f'{s}_{b}_{rep}_{i}_0{"" if base=="terminal" else "_0"}.json')
            validate(y);validate(r)
            h=y['history'][:k]
            assert r['history'][:k]==h and y['seed']==seed and seed not in future
            assert h[-1]['base']=='continue' and (seed,i,k,d) not in seen
            seen.add((seed,i,k,d))
            z=configuration(s,i,d);h0,hm,v,m=z
            assert 65<=m<=90 and z in MENU_NEW[s] and d in DELTAS and d
            gain=r['net_yuan_per_h_schemeA']-y['net_yuan_per_h_schemeA']
            a,b1=y['history'][k:k+1],r['history'][k:k+1]
            # Truncated legs are used for utility, not as exact charge labels.
            valid=bool(a and b1)
            if valid:
                assert abs(a[0]['drop']-h[-1]['soc']+a[0]['soc'])<1e-6
                assert abs(b1[0]['drop']-h[-1]['soc']+b1[0]['soc'])<1e-6
            duration=r['total_time_s']-y['total_time_s']
            excess=r['raw_kg']-y['raw_kg']-d
            comparable=bool(r['safe_pass'] and y['safe_pass'] and r['laps']==y['laps'])
            retie=float('nan')
            if comparable:
                retie=round(-excess/12)
                assert abs(excess+12*retie)<.05 and abs(duration-45*retie)<8.,(f,excess,duration)
            out.append(dict(seconds=duration,excess=excess,comparable=comparable,retie=retie,site=s,seed=seed,b=b,rep=rep,i=i,k=k,d=d,h=h0,v=v,kg=m-d,source=sub,net=gain,valid=valid,
                pass_gain=int(r['safe_pass'])-int(y['safe_pass']),collision_gain=int(r['true_phys_collision'])-int(y['true_phys_collision']),
                previous=y['end_soc_pct'],changed=r['end_soc_pct'],lap_gain=r['laps']-y['laps'],
                soc=h[-1]['soc'],prev=max(u['drop'] for u in h),swing=h[-1]['swing'],ratio=h[-1]['ratio'],
                charge_delta=b1[0]['drop']-a[0]['drop'] if valid else np.nan,
                swing_delta=b1[0]['swing']-a[0]['swing'] if valid else np.nan,
                strain_delta=b1[0]['ratio']*m-a[0]['ratio']*(m-d) if valid else np.nan))
    df=pd.DataFrame(out)
    assert len(df)==(544 if extra else 492)
    a=pairs().sort_values(['seed','i','d'])
    z=df[df.source!='boost_fill'].sort_values(['seed','i','d'])
    assert (a[['seed','i','d','net']].values==z[['seed','i','d','net']].values).all()
    return df
def context(s,i,d):
    j=S.index(s)
    h,_,v,m=configuration(s,i,d)
    x=X[j]
    return [x[0]/400.,x[1]/60.,x[4]/20.,x[5]/20.,x[9]/x[8],x[10]/20.,h/30.,v/12.,(m-d/2)/80.,d/6.]
def feature_set(keys,m):
    rows=np.array([context(*k) for k in keys])
    if m=='sensors':return [rows]
    ref=np.stack([future_out(m,s,i,0) for s,i,d in keys])
    out=np.stack([future_out(m,s,i,d) for s,i,d in keys])
    deltas=np.array([d for s,i,d in keys])[:,None,None]
    assert np.all(deltas!=0)
    slope=(out-ref)/deltas
    return [rows,ref[:,:,:256],slope[:,:,:256],slope[:,:,256:],out[:,:,256:]]
def gram(keys,m,train):
    # The scale estimate comes from distinct training actions, independently of held-out sites.
    z=feature_set(keys,m)
    weights=[1.] if m=='sensors' else [.4,.15,.2,.15,.1]
    g=0.
    for block,w in zip(z,weights):
        x=block.reshape(len(keys),-1)
        if block is z[0]:x=x/np.maximum(x[train].std(0),.02)
        dist=cdist(x,x,'sqeuclidean')
        scale=np.median(dist[np.ix_(train,train)][np.triu_indices(len(train),1)])
        g+=w*np.exp(-dist/max(scale,1e-8))
    return g
def fit(train,m,query):
    # Average slopes on repeated identical actions. Robust bounds limit large swings from timing quantization.
    train=train[train.valid].copy()
    for name,lo,hi in [('charge_delta',-.2,1.4),('swing_delta',-.8,.8),('strain_delta',-.5,4.)]:
        train[name]=(train[name]/train.d).clip(lo,hi)
    grouped=train.groupby(['site','i','d'])
    a=grouped[['charge_delta','swing_delta','strain_delta']].mean()
    count=grouped.size().to_numpy()
    keys=list(a.index);uu=sorted(set(query)-set(keys));points=keys+uu
    g=gram(points,m,np.arange(len(keys)))
    vals=a.to_numpy()
    center=np.average(vals,axis=0,weights=np.sqrt(count))
    mat=g[:len(keys),:len(keys)]+np.diag(.45+3./count)
    y=cho_solve(cho_factor(mat),vals-center)
    forecast=center+g[:,:len(keys)]@y
    mapping={k:j for j,k in enumerate(points)}
    return np.stack([forecast[mapping[k]]*k[2] for k in query])
def fold(df,m):
    z=np.full((len(df),3),np.nan)
    for s in sorted(set(df.site)):
        ix=df.site==s
        a=df[ix]
        z[ix]=fit(df[~ix],m,list(zip(a.site,a.i,a.d)))
    assert np.isfinite(z).all()
    return z
def run():
    OUTM.mkdir(exist_ok=True)
    df=linked();df.to_csv(OUTM/'paired.csv',index=False)
    print('measured',len(df),'exact next legs',df.valid.sum(),'sites',df.site.nunique(),flush=True)
    rows=[];p=df[['site','seed','i','b','k','d']].copy()
    for m in VARS:
        pred=fold(df,m)
        rec=dict(mode=m)
        for k,name in enumerate(['charge_delta','swing_delta','strain_delta']):
            p[m+'_'+name]=pred[:,k]
            err=(df[name]-pred[:,k])[df.valid]
            rec[name+'_mae']=abs(err).mean()
            rec[name+'_rmse']=np.sqrt((err**2).mean())
        rows.append(rec)
    p.to_csv(OUTM/'oof.csv',index=False)
    a=pd.DataFrame(rows);a.to_csv(OUTM/'by_site_cv.csv',index=False)
    print(a.round(4).to_string(index=False))
if __name__=='__main__':run()
