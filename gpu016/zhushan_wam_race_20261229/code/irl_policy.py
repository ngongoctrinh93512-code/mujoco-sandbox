"""Known-site, offline contextual policy. All outcome sources predate the IRL tests."""
import argparse
from boost_fit import *
from irl_policy_protocol import OUT as DEST,PRIMARY,LOCK,digest,offset,REPS,expected as trial_seed
def export():
    a=observations()
    cal=corpus()
    extra=np.full((20,6,4,cal.shape[-1]),np.nan)
    for s in P:
        for b,i in itertools.product(w0,range(37,41)):
            x=load(f'raw/boost_dev/{s}_{b}_0_{i}_0_0.json')
            extra[S.index(s),b,i-37]=record(BANK['names'],x)
    allrows=np.concatenate([cal,extra],axis=2)
    assert np.isfinite(allrows[...,0]).sum()==2112
    z=allrows[a.j,:,a.u][:,w0]
    for field in ['dist','dz','span','rough','dr','first','r05','valid','maxhill']:
        a[field]=X[a.j,list(BANK['fields']).index(field)]
    for k in (4,5,7):a[str(BANK['names'][k])]=z[...,k].mean(1)
    a['hm']=np.where(a.i==0,38.71,a.h)
    a['ok']=a.ok.astype(int)
    assert np.allclose(a.avg,z[...,0].mean(1)) and np.isfinite(z).all()
    return a,allrows
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--export',action='store_true')
    ap.add_argument('--reward')
    ap.add_argument('--scale',type=float,default=1.)
    args=ap.parse_args()
    DEST.mkdir(exist_ok=True)
    d,y=export()
    if args.export:
        d.to_csv(DEST/'actions.csv',index=False)
        print('calibration',len(d),'admissible',sum(d.ok),flush=True)
        return
    if not args.reward:ap.error('--reward is required to train')
    train(d,y,args)

def reward_table(d,path):
    r=pd.read_csv(path,float_precision='round_trip')
    if 'allowed' not in r:r['allowed']=1
    if 'stress' not in r:r=pd.concat([r.assign(stress=v) for v in (0,1)],ignore_index=True)
    cols=['site','i','stress']
    r=r[cols+['irl_bonus','allowed']].copy()
    assert np.isfinite(r.irl_bonus).all() and r.allowed.isin([0,1]).all()
    full=pd.concat([d[['site','i']].assign(stress=v) for v in (0,1)],ignore_index=True)
    assert full.merge(r,on=cols,how='outer',validate='one_to_one',indicator=True)._merge.eq('both').all()
    r['allowed']=r.allowed.astype(int)
    r['irl_bonus']=r.irl_bonus.astype(float)
    return r.sort_values(cols).reset_index(drop=True)

def block_kernel(t,mode):
    # Fixed-length-scale kernels avoid fitting normalization to future responses.
    x=t[['h','speed','kg']].to_numpy()/[5.,2.,7.]
    env=t[['dist','dz','rough','first','r05','valid']].to_numpy()/[300.,85.,2.,30.,20.,.5]
    hist=t[['clr','swing','soc','spread','consumption','sd0']].to_numpy()/[8.,6.,10.,.5,10.,22.]
    ka=gauss(x); ke=gauss(env,2.); kh=gauss(hist,2.)
    common=.35*ka+.20*ke+.25*kh+.20*ke*ka
    if mode=='sensors':return common
    w=views(mode)
    a=w[t.j,t.u]
    ref=w[t.j,0]
    # Predicted future, action contrast and predicted outcome heads each form
    # a kernel. Some representations have two extra sling-risk outputs.
    z=a[:,:,:256];u=ref[:,:,:256]
    def k(v):
        v=v.reshape(len(v),-1)
        return gauss(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-8),.6)
    vk=.25*k(z)+.35*k(z-u)+.20*k(a[:,:,256:])+ .20*k(a[:,:,256:]-ref[:,:,256:])
    return .50*common+.35*vk+.15*vk*ka

def fit_value(t,y,arch,m,stress):
    # Use the observable pre-flight gust class. The three common calibration
    # draws are all historical and independent of the new wind/bundle seeds.
    yy=y[t.j,:,t.u][:,w0]
    net,passed,contact,laps,mass,dur=yy[:,:,:6].transpose(2,0,1)
    w=np.array([.25,.40,.35] if stress else [.55,.25,.20])
    nominal=t.kg.to_numpy()[:,None]*laps
    clean=net+.80*passed*(nominal-mass).clip(-10.,10.)*.16448169275842278*3600/np.maximum(dur,1.)
    init=clean@w
    a=arch[arch.rough==stress].groupby(['site','i']).agg(
        n=('net','size'),mean=('net','mean'),fail=('safe',lambda v:1.-v.mean()),
        col=('col','mean'),clr=('clr','min')).reset_index()
    b=t[['site','i']].merge(a,on=['site','i'],how='left',validate='one_to_one')
    n=b.n.fillna(0).to_numpy()
    idx=np.flatnonzero(n)
    risk=b.fail.fillna(0).to_numpy()
    delta=b['mean'].fillna(0).to_numpy()-init
    mat=block_kernel(t,m)
    # Learn both return residuals and failure risk from old deployment responses.
    # Do not extrapolate a single failure's full cost to every nearby arm.
    labels=np.stack([delta.clip(-45.,45.),risk],1)
    def solve(ix):
        g=mat[np.ix_(ix,ix)]+np.diag(.18+2./n[ix])
        return mat[:,ix]@cho_solve(cho_factor(g),labels[ix])
    pred=solve(idx)
    held=np.zeros_like(pred)
    for site in sorted(set(t.site.iloc[idx])):
        test=(t.site==site).to_numpy()
        held[test]=solve(idx[~test[idx]])[test]
    diag=b.iloc[idx].copy()
    diag['stress']=stress;diag['mode']=m
    diag['prior']=init[idx]
    diag['oof']=init[idx]+held[idx,0]
    diag['oof_risk']=held[idx,1].clip(0.,1.)
    # Posterior shrinkage between observed site-specific and learned returns.
    weight=n/(n+3.)
    value=init+weight*delta+(1.-weight)*pred[:,0].clip(-20.,20.)
    fail=weight*risk+(1.-weight)*pred[:,1].clip(0.,1.)
    # Charge reserve, clearance and uncertainty all use historical data.
    uncertainty=(.13*t.sd0+.70*(20.-t.soc).clip(lower=0.)
                 +1.0*(5.-t.clr).clip(lower=0.)+.23*(t.kg-85.).clip(lower=0.)**2)/np.sqrt(1.+n/3.)
    tab=t[['site','i','h','speed','kg','total_time_s']].copy()
    tab['method']=m;tab['stress']=stress;tab['n_prior']=n;tab['calibration']=init
    tab['value']=value;tab['failure']=fail;tab['uncertainty']=uncertainty
    tab['base_score']=value-155.*fail-uncertainty
    return tab,diag

def bounds(oof,m,r):
    # Marginal charge model is deliberately shrunk toward observed consumption.
    residual=oof.observed-oof.rule-.5*np.clip(oof[m]-oof.rule,-3.,4.)
    bands=[]
    for second in (False,True):
        x=residual[oof.k.gt(1).eq(second) & oof.b.ge(4).eq(bool(r))]
        shut=max(1.,float(x.quantile(.90)))
        trim=max(3.,float(x.quantile(.975)))
        up=max(7.+2.*r,4.+float(x.quantile(.99)))
        bands.append([shut,trim,up])
    return bands

def decide_all(d,y,reward,scale):
    import marginal_risk as mr
    arch=archive();trans=history();pairs=mr.linked()
    oof=pd.read_csv(BOUT/'energy_oof.csv')
    assert len(trans)==len(oof) and all((oof[k].values==trans[k].values).all() for k in ['seed','site','i','k','b','censored'])
    assert np.allclose(trans.observed,oof.observed)
    seeds={trial_seed(s,b,r,S,SIX) for s,b in keys for r in REPS}
    assert len(seeds)==216 and not seeds.intersection(set(arch.seed)|set(pairs.seed)|set(trans.seed))
    banned=arch.loc[arch.col.eq(1),['site','i']].drop_duplicates()
    t=d[d.ok.eq(1)].merge(banned.assign(veto=1),on=['site','i'],how='left',validate='one_to_one')
    t=t[t.veto.isna()].reset_index(drop=True)
    assert set(S)-set(t.site)==set(HARD)
    frames=[];diags=[];table=[dict(site=s,b=b,policies={}) for s,b in keys]
    catalog=d.merge(reward,on=['site','i'],how='inner',validate='one_to_many')
    for m in VARS:
        values=[];w=weights(m,trans)
        for stress in (0,1):
            p,diag=fit_value(t,y,arch,m,stress)
            diags.append(diag)
            a=p.merge(reward,on=['site','i','stress'],how='left',validate='one_to_one')
            assert a.allowed.notna().all()
            assert set(t.site)==set(a.loc[a.allowed.eq(1),'site']),('no allowed action',set(t.site)-set(a.loc[a.allowed.eq(1),'site']))
            for family in ('irl','sans_irl'):
                q=a.copy();q['family']=family
                # Hold the feasibility screen fixed for both reward variants.
                q['score']=q.base_score+(scale*q.irl_bonus if family=='irl' else 0.)
                q['prob']=0.
                ix=q.allowed.eq(1)
                q.loc[ix,'prob']=q.loc[ix].groupby('site').score.transform(lambda v:softmax(v.to_numpy()/1.5))
                q['chosen']=False;q.loc[q.groupby('site').prob.idxmax(),'chosen']=True
                frames.append(q);values.append(q[q.chosen])
        pick=pd.concat(values,ignore_index=True)
        query=sorted({(p.site,p.i,delta) for p in pick.itertuples() if p.i and p.kg>=72.
                      for delta in (-6,4) if 65.<=p.kg+delta<=90.})
        lookup={}
        if query:
            for key,f,r in zip(query,mr.fit(pairs,m,query),mr.rate(pairs,m,query),strict=True):
                lookup[key]=dict(charge=float(f[0]),sway=float(f[1]),strain=float(f[2]),retie=float(r))
        branches={}
        for p in pick.itertuples():
            # If a user-supplied feasibility screen is active, do not extrapolate
            # through a forbidden mass. Missing outcomes are never imputed.
            line=catalog[(catalog.site==p.site)&(catalog.stress==p.stress)&(catalog.h==p.h)&(catalog.speed==p.speed)].sort_values('kg')
            def branch(delta):
                a=lookup.get((p.site,p.i,delta))
                if a is None:return None
                kg=p.kg+delta
                j=line[line.kg.eq(kg)]
                guarded=catalog.loc[(catalog.site==p.site)&(catalog.stress==p.stress),'allowed'].eq(0).any()
                if guarded and (j.empty or j.allowed.min()!=1):return None
                if len(j) and (j.ok.min()!=1 or j.allowed.min()!=1):return None
                bonus=0.
                if p.family=='irl' and line.kg.min()<=kg<=line.kg.max():
                    bonus=scale*(np.interp(kg,line.kg,line.irl_bonus)-p.irl_bonus)/max(1.,float(d.loc[(d.site==p.site)&(d.i==p.i),'laps'].iloc[0]))
                return dict(a,irl_delta=float(bonus))
            branches[p.family,p.site,p.stress]=dict(initial=int(p.i),rule='irl',kg=float(p.kg),height=float(p.h),
                duration=float(p.total_time_s),hourly=float(p.value),bounds=bounds(oof,m,p.stress),
                down=branch(-6),up=branch(4))
        for row in table:
            s,b=row['site'],row['b']
            for family in ('irl','sans_irl'):
                p=branches.get((family,s,int(b>=4)))
                if p is None or p['initial']==0:cfg=dict(initial=0,rule='static')
                else:cfg=dict(p,b=b,model=compile_energy(m,s,b,p['initial'],w))
                row['policies'][family+'/'+m]=cfg
        print('trained',m,'charged alternatives',len(query),flush=True)
    return table,pd.concat(frames,ignore_index=True),pd.concat(diags,ignore_index=True)

def train(d,y,args):
    reward=reward_table(d,args.reward)
    assert np.isfinite(args.scale) and args.scale>=0.
    rows,q,diag=decide_all(d,y,reward,args.scale)
    files=['code/'+n+'.py' for n in [
        'irl_policy','irl_policy_protocol','irl_policy_runtime','irl_policy_sim','irl_policy_after','irl_policy_score',
        'boost_fit','boost_energy','boost_pairs','boost_policy','marginal_fit','marginal_risk','marginal_policy',
        'strain_policy','sprint_runtime','sprint_fit','sprint','sprint_score','score_power','heldout','bank',
        'hard_grid','recheck','fast_actions','second','extra','source_pack','power_rule','reserve','terminal_rule']]
    files+=['code/'+n+'.json' for n in ['boost_actions','height','recovery','sprint_lock','boost_lock','marginal_lock','marginal_menu']]
    local={'boost_fit','boost_energy','boost_pairs','marginal_fit','marginal_risk','sprint_fit','sprint','sprint_score',
           'score_power','source_pack','marginal_menu'}
    runtime=[f for f in files if Path(f).stem not in local]
    plan=dict(rows=rows,primary=PRIMARY,offsets=[offset(r) for r in REPS],sha={f:digest(f) for f in runtime},
              training_sha={f:digest(f) for f in files if f not in runtime},
              calibration_n=2112,archive_n=2470,transition_n=3380,paired_n=544,
              criterion='Higher battery mean scheme A hourly net, safe passes >=, physical contacts <= every comparator; failures retained.',
              endpoints=['six','twenty','shared','first'],scale=args.scale,
              reward_hash=hashlib.sha256(reward.to_csv(index=False).encode()).hexdigest(),
              inputs={m:str(np.load('encoder/'+m+'.npz')['sha']) for m in VARS if m!='sensors'})
    if LOCK.exists():assert load(LOCK)==plan,'refuse to change the lock'
    else:
        with LOCK.open('x') as f:json.dump(plan,f,allow_nan=False)
    reward.to_csv(DEST/'reward_used.csv',index=False)
    q.to_csv(DEST/'policy_values.csv',index=False)
    diag.to_csv(DEST/'leave_site_out.csv',index=False)
    q[q.chosen].to_csv(DEST/'selected.csv',index=False)
    print('locked',len(rows),digest(LOCK),flush=True)
if __name__=='__main__':main()
