"""Offline contextual bandit. Predict deployment value from the common pilot experiment.
The regressions learn how each action fares in later simulated missions. Known-site
development includes prior evaluation sets, hence requires entirely fresh test draws.
"""
from boost_pairs import *
from score_power import validate
from scipy.special import softmax
def observations(extra=True):
    y=corpus()
    if extra:
        y=np.concatenate([y,np.full((len(S),6,4,y.shape[-1]),np.nan)],2)
        files=set()
        for s in P:
            for b,i in itertools.product(w0,range(37,41)):
                f=Path('raw/boost_dev')/f'{s}_{b}_0_{i}_0_0.json'
                z=load(f);validate(z);files.add(f)
                assert z['seed']==7291000+S.index(s)*100+b
                assert z['requested']==P[s][i-37] and z['site']==s and z['i']==i and z['b']==b
                assert z['trigger']==z['delta']==z['rep']==0 and set(z['speeds'])<={13.5}
                y[S.index(s),b,ARMS.index(i)]=record(BANK['names'],z)
        assert len(files)==192 and files==set(Path('raw/boost_dev').glob('*.json'))
        assert np.isfinite(y[...,0]).sum()==2112
    z=y[:,w0].transpose(0,2,1,3)
    j,u=np.where(np.isfinite(z[:,:,0,0]));v=z[j,u]
    a=np.array([menu(S[k])[q] for k,q in zip(j,u)])
    h,speed,kg=a.T
    net,safe,col,laps,mass,time,soc,energy,clr,swing=v[:,:,:10].transpose(2,0,1)
    income=net+safe*.75*(kg[:,None]*laps-mass).clip(-10,10)*.16448169275842278*3600/np.maximum(time,1.)
    good=(np.nanmin(y[j,:,u,1],axis=1)==1)&(np.nanmin(y[j,:,u,8],axis=1)>=3.5)
    return pd.DataFrame(dict(site=[S[k] for k in j],j=j,u=u,i=[ARMS[k] for k in u],h=h,speed=speed,kg=kg,ok=good,
        avg=net.mean(1),sd=net.std(1),prior=income.mean(1),sd0=income.std(1),floor=net.min(1),
        laps=laps.mean(1),spread=laps.std(1),soc=soc.min(1),soc_avg=soc.mean(1),clr=clr.min(1),
        swing=swing.max(1),consumption=((95.4-soc)/np.maximum(1,laps)).mean(1)))
def archive():
    out=[];seen=set()
    future={expected(s,b,rep,S,SIX) for s,b in keys for rep in (1,2,3)}
    for d in ['heldout15','confirm','terminal','power','sprint']:
        for f in sorted(Path('raw',d).glob('*.json')):
            z=load(f)
            if z.get('trigger',0):continue
            s,b,i,seed=z['site'],z['b'],z['i'],z['seed']
            assert (seed,i) not in seen and seed not in future
            seen.add((seed,i))
            assert (s,b) in keys
            if 'requested' in z:assert np.allclose(np.asarray(z['requested'])[[0,2,3]],menu(s)[ARMS.index(i)])
            validate(z)
            out.append(dict(site=s,i=i,seed=seed,b=b,rough=int(b>=4),net=z['net_yuan_per_h_schemeA'],
                safe=int(z['safe_pass']),col=int(z['true_phys_collision']),clr=z['min_canopy_clr_m']))
    return pd.DataFrame(out)
def kernel(t,m):
    a=t[['h','speed','kg']].to_numpy()
    site=t.j.values
    act=gauss(a/[5,2,7])
    loc=med(norm(X[:,[0,1,4,5,8,9,10,11,14,16,19]]))[np.ix_(site,site)]
    hist=med(norm(t[['soc','soc_avg','spread','sd0','consumption','clr','swing']].values))
    common=.45*hist+.3*loc+.3*act+.8*act*loc
    if m=='sensors':return common
    vec=views(m)
    z=vec[site,t.u.values]
    base=vec[site,0]
    return common+.5*med(z[:,:,:256])+.5*med((z-base)[:,:,:256])+.4*med(z[:,:,256:])
def estimate(tbl,arch,m):
    k=kernel(tbl,m)
    initial=tbl.prior.values
    fold=[]
    for stress in [0,1]:
        # Mild and stronger gusts are observable before takeoff, seeds are not.
        z=arch[arch.rough==stress].groupby(['site','i']).agg(n=('net','size'),mean=('net','mean'),fail=('safe',lambda v:1.-v.mean()),contact=('col','mean')).reset_index()
        obs=tbl[['site','i']].merge(z,on=['site','i'],how='left',validate='one_to_one')
        n=obs.n.fillna(0).values
        ix=np.flatnonzero(n)
        residual=obs['mean'].values-initial-120*obs.fail.values-300*obs.contact.values
        # Regularized cross-action transfer with heteroskedastic noise. Gains on sparse arms are bounded.
        alpha=cho_solve(cho_factor(k[np.ix_(ix,ix)]+np.diag(.5+6/n[ix])),np.clip(residual[ix],-38.,38.))
        correction=np.clip(k[:,ix]@alpha,-18.,18.)
        w=n/(n+4)
        pred=initial+(1-w)*correction+w*np.nan_to_num(residual)
        # Uncertainty and energy margin for new or infrequently exercised actions.
        sparse=1/np.sqrt(1+n/3)
        penalty=(.14*tbl.sd0.values+.75*np.maximum(0.,20.-tbl.soc.values)
                +.8*np.maximum(0.,5.-tbl.clr.values)+.18*np.maximum(0.,tbl.kg.values-86.)**2)*sparse
        score=pred-penalty
        fold.append(pd.DataFrame(dict(site=tbl.site,i=tbl.i,stress=stress,method=m,n=n,prior=initial,
            correction=correction,value=pred,penalty=penalty,score=score)))
    return pd.concat(fold,ignore_index=True)
def fit_all(extra=True):
    d=observations(extra)
    archive_data=archive()
    t=d[d.ok].copy().reset_index(drop=True)
    assert set(S)-set(t.site)==set(HARD)
    # Do not select a historically confirmed contact. Unqualified sites retain the common defaults.
    bad=archive_data.loc[archive_data.col>0,['site','i']].drop_duplicates()
    t=t.merge(bad.assign(hit=1),on=['site','i'],how='left')
    t=t[t.hit.isna()].reset_index(drop=True)
    pred=pd.concat([estimate(t,archive_data,m) for m in VARS],ignore_index=True)
    pred['prob']=pred.groupby(['method','site','stress']).score.transform(lambda v:softmax(v.to_numpy()/1.5))
    table=pred.iloc[pred.groupby(['method','site','stress']).prob.idxmax()].copy()
    selected={(r.method,r.site,r.stress):int(r.i) for r in table.itertuples()}
    for m,val in [('Mean',t.avg),('Maximin',t.floor),('LCB',t.avg-.5*t.sd),('Normalized',t.prior-.35*t.sd0)]:
        for s,v in t.assign(value=val).groupby('site'):
            for b in (0,1):selected[m,s,b]=int(t.loc[v.value.idxmax(),'i'])
    return d,archive_data,pred,selected
if __name__=='__main__':
    d,a,p,z=fit_all()
    d.to_csv(BOUT/'calibration.csv',index=False)
    a.to_csv(BOUT/'archive.csv',index=False)
    p.to_csv(BOUT/'posterior.csv',index=False)
    print('calibrated',len(d),'mission outcomes',len(a))
    for s in S:print(s,[(z.get((m,s,0),0),z.get((m,s,1),0)) for m in ['5B_full','sensors','M1_WAM_Full17f_full','Mean']])
