"""Train three matched downstream heads. No access to current evaluation trajectories."""
from cmdp_forecast import *
import argparse,json,hashlib
from scipy.linalg import cho_factor,cho_solve
D=Path('cmdp_forecast')
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as d:return {k:d[k] for k in d.files}
def prefixed(key,d):
    return {key+'_'+n:v for n,v in d.items()}
def fit(x,y,visual=False,width=0,ridge=25.,vweight=.3):
    assert np.isfinite(x).all() and np.isfinite(y).all() and len(x)==len(y)
    loc=x.mean(0);scale=np.maximum(x.std(0),.02)
    n=x.shape[1]-256*visual
    weight=np.ones(x.shape[1])
    if visual:
        weight[n:]=np.sqrt(vweight*n/256.)
        scale[n:]=np.maximum(x[:,n:].std(0),1.e-5)
    rng=np.random.default_rng(283105)
    params=dict(loc=loc,scale=scale,weight=weight,mix=rng.normal(size=(len(loc),width))/np.sqrt(n),
                bias=rng.uniform(-1,1,size=width))
    phi=matrix(x,params)
    center=phi.mean(0);phi-=center
    gram=phi.T@phi+ridge*np.eye(phi.shape[1])
    beta=cho_solve(cho_factor(gram),phi.T@(y-y.mean(0)))
    params.update(beta=beta,intercept=y.mean(0)-center@beta)
    return params
def quantile(values,alpha=.10):
    v=np.asarray(values)
    rank=int(np.ceil((len(v)+1)*(1.-alpha)-1.e-10))
    if rank>len(v):raise ValueError(f'Need more calibration groups for a finite bound, got {len(v)}')
    return np.maximum(0.,np.sort(v,axis=0)[rank-1])
def upper_offset(res,group):
    maxima=np.stack([np.nanmax(res[group==g],axis=0) for g in np.unique(group)])
    assert np.isfinite(maxima).all()
    return quantile(maxima)
def pretrain():
    tr=load(D/'training.npz');m1=load(D/'m1_training.npz')
    assert np.array_equal(tr['idx'],m1['idx']) and len(tr['idx'])==11520
    f=state(tr['ego'],tr['act']);day=tr['day'];group=tr['group']
    train=day<7;cal=(day>=7)&(day<9);probe=day>=9
    assert not set(group[train])&set(group[cal|probe])
    assert not set(group[cal])&set(group[probe])
    target=tr['labels'].reshape(len(f),6)
    report=dict(source=digest(D/'training.npz'),m1=digest(D/'m1_training.npz'),
         splits={k:dict(windows=int(ix.sum()),groups=len(np.unique(group[ix])),days=len(np.unique(day[ix])))
            for k,ix in [('fit',train),('cal',cal),('diagnostic',probe)]})
    base=fit(f[train],target[train],width=384,ridge=20.)
    for mode,key in zip(MODES,(None,'y','m1')):
        params=prefixed('base',base)
        if key:
            v=tr[key] if key=='y' else m1['m1']
            a=np.column_stack([f,v])
            model=fit(a[train],target[train],visual=True,width=384,ridge=20.)
            params.update(prefixed('vision',model))
        else:a=f;model=base
        y=order(apply(a,model).reshape(-1,3,2))
        res=tr['labels']-y
        off=upper_offset(res[cal],group[cal])
        params['source_offset']=off
        report[mode]=dict(mae=np.mean(abs(res[probe]),axis=0).tolist(),
            diagnostic_window_coverage=np.mean(res[probe]<=off,axis=0).tolist(),
            calibration_group_q90=off.tolist())
        print('source diagnostic',mode,np.mean(abs(res[probe]),axis=0).round(3),flush=True)
        np.savez_compressed(D/(mode+'_base.npz'),**params)
    (D/'source_diagnostics.json').write_text(json.dumps(report,indent=2))

def calculate(params,x,key):
    return apply(x,{k[len(key)+1:]:a for k,a in params.items() if k.startswith(key+'_')})
def temp_forecast(params,mode):
    z=Forecast.__new__(Forecast);z.mode=mode;z.params=params
    return z
def report_row(target,pred,upper,group):
    residual=target-pred
    by=[np.all(target[group==g]<=upper[group==g]+1.e-7,axis=0) for g in np.unique(group)]
    return dict(mae=np.mean(abs(residual),axis=0).tolist(),rmse=np.mean(residual**2,axis=0).__pow__(.5).tolist(),
       empirical_cal_group_cov=np.mean(by,axis=0).tolist(),
       empirical_cal_window_cov=np.mean(target<=upper+1.e-7,axis=0).tolist())
def development(file):
    raw=load(file)
    target=np.stack([raw[k] for k in ['canopy','swing','wh']],axis=2)
    e=raw['ego'].astype(float);a=raw['act'].astype(float);power=raw['power_kw'].astype(float).reshape(-1)
    n=len(e);cal=raw['cal'].astype(bool);tr=~cal;g=raw['group']
    assert target.shape==(n,3,3) and np.isfinite(target).all() and (np.diff(target,axis=1)>=-1.e-6).all()
    assert e.shape==(n,14) and a.shape==(n,16,7)
    assert np.isfinite(e).all() and np.isfinite(a).all() and np.isfinite(power).all()
    assert len(set(g[cal]))>=9 and not set(g[cal]).intersection(g[tr])
    print('development',n,'fit',int(tr.sum()),'cal',int(cal.sum()),'groups',len(set(g[tr])),len(set(g[cal])),flush=True)
    f=state(e,a);fp=np.column_stack([f,power])
    summary=dict(input=digest(file),n=n,n_fit=int(tr.sum()),n_cal=int(cal.sum()),
        n_fit_groups=len(set(g[tr])),n_cal_groups=len(set(g[cal])),
        labels=list(NAMES),seconds=list(HORIZONS),alpha=.1,aggregation='battery maximum per horizon and output')
    vision_run=any(k in raw for k in ('y','m1'))
    if vision_run:
        frozen=load(D/'wh_dev.npz')
        for name in ('group','cal','ego','act','wh','canopy','swing','power_kw'):
            assert np.array_equal(frozen[name],raw[name]),name
    for mode,key in zip(MODES,(None,'y','m1')):
        params=load(D/(mode+'_base.npz'))
        y=view(raw.get(key),n)
        good=np.isfinite(y).all(1)&(np.linalg.norm(y,axis=1)>0)
        y=np.where(good[:,None],y,np.nan)
        fit_visual=(good&tr).sum()>=20 and (good&cal).sum()>=9
        # Same model selection logic and ridge complexity in all modes.
        base=calculate(params,f,'base')
        primary=base.copy()
        if fit_visual:primary[good]=calculate(params,np.column_stack([f[good],y[good]]),'vision')
        # Fine-tune a small residual map on known training sites only. No site,
        # timestamp, future observations or seed is passed as a feature.
        def adaptation(pr):
            raw_x=np.column_stack([f,pr])
            residual=target[:,:,:2].reshape(n,6)-pr
            return fit(raw_x[tr],residual[tr],ridge=80.)
        params.update(prefixed('adapt',adaptation(base)))
        if fit_visual:params.update(prefixed('visualadapt',adaptation(primary)))
        for k,x in [('wh',f),('whp',fp)]:
            params.update(prefixed(k,fit(x[tr],target[tr,:,2],width=64,ridge=12.)))
            if fit_visual:
                use=tr&good
                xx=np.column_stack([x[use],y[use]])
                params.update(prefixed(k+'v',fit(xx,target[use,:,2],visual=True,width=64,ridge=12.,vweight=.06)))
        model=temp_forecast(params,mode)
        p=model._means(f,y,power)
        # Calibrate all supported deployment pathways. Group by battery, take
        # the within-battery maximum for each output. Power and vision ablations
        # are either both observed at calibration or explicitly marked unsupported.
        preds=[p,model._means(f,None,power),model._means(f,None,None),model._means(f,y,None)]
        off_target=target-np.minimum.reduce(preds)
        # Empty-hook and loaded sling dynamics have different physical limits.
        # Calibrate each phase on the full set of independent batteries.
        offsets=[]
        for loaded in (False,True):
            band=cal&((e[:,2]>.5)==loaded)
            assert len(np.unique(g[band]))==len(np.unique(g[cal]))
            offsets.append(upper_offset(off_target[band],g[band]))
        offsets=np.stack(offsets)
        params['offset']=offsets
        params['has_video_cal']=np.asarray(int(fit_visual))
        testpred,test_upper=model.predict(y,e,a,power)
        assert np.allclose(testpred,p)
        assert np.all(test_upper>=testpred)
        pred,upper=model.predict(None,e,a,power)
        for j in np.linspace(0,n-1,15,dtype=int):
            u,v=model.predict(y[j],e[j],a[j],power[j])
            assert np.allclose(u,testpred[j],atol=1.e-7) and np.allclose(v,test_upper[j],atol=1.e-7)
        summary[mode]=dict(n_visual_train=int((good&tr).sum()),n_visual_cal=int((good&cal).sum()),
            adapted_video=bool(fit_visual),upper_offset=offsets.tolist(),
            calibration=report_row(target[cal],p[cal],test_upper[cal],g[cal]),
            sensor_fallback=report_row(target[cal],pred[cal],upper[cal],g[cal]))
        print(mode,'actual visual',int(good.sum()),'MAE\n',np.mean(abs(target[cal]-p[cal]),axis=0).round(3),'\nupper addition\n',offsets.round(3),flush=True)
        path=D/(mode+'.npz')
        tmp=D/(mode+'.part.npz')
        np.savez_compressed(tmp,**params)
        if mode=='sensors' and vision_run:
            saved=load(path)
            assert set(params)==set(saved)
            assert all(np.allclose(saved[k],params[k],atol=1.e-8,rtol=1.e-8) for k in saved),'sensor path changed when adding video'
            tmp.unlink()
        else:tmp.replace(path)
        summary[mode]['file']=digest(path)
    (D/'simulation_calibration.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('PASS battery splits, causal features, matching single/batch predictions.',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',action='store_true')
    ap.add_argument('--sim',type=Path)
    opt=ap.parse_args()
    if opt.source:pretrain()
    if opt.sim:development(opt.sim)
    if not (opt.source or opt.sim):ap.error('use --source or --sim <npz>')
