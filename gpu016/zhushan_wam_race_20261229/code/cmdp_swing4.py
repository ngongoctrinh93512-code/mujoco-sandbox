"""Loaded-leg peak-angle correction. No new scenario or independent-test inputs.
At runtime only ego14, planned actions, optional predicted latent, and the
existing estimator outputs are used. Training and calibration stay offline.
"""
from pathlib import Path
import json,hashlib
import numpy as np
MODES={'sensors':None,'5B_full':'y','M1_WAM_Full17f_full':'m1'}
ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'cmdp_swing4'
SRC=ROOT/'cmdp_forecast'/'wh_vision.npz'
def visual(y,n):
    if y is None:return np.full((n,256),np.nan)
    y=np.asarray(y,float)
    if y.shape[-1]<256:raise ValueError('expected visual features of length 256')
    return np.broadcast_to(y.reshape(-1,y.shape[-1])[:,:256],(n,256))
def ready(y):
    return np.isfinite(y).all(1)&(np.linalg.norm(y,axis=1)>0.)
def design(e,a,y=None):
    # Ratios, attitude and direction are observed before the command.
    theta=e[:,10]*25.;vel=e[:,4]*15.;climb=e[:,3]*10.
    pitch=e[:,9]*30.;bank=e[:,8]*30.
    demand=a[:,0,2]*12.;gap=demand-vel
    h=e[:,7]*40.;above=h-a[:,0,4]*30.
    terrain=a[:,:,3]*6.
    ratio=vel/np.maximum(2.,demand)
    # Commanded vertical changes are known for the candidate. No reference to
    # realized phase endings, future position or future velocity is permitted.
    flat=np.mean(np.abs(terrain[:,8:])<1.e-4,axis=1)
    avg=terrain.mean(1)
    g=np.column_stack([vel/4.,climb/1.5,theta/5.,gap/4.,ratio/.5,
        pitch/6.,bank/7.,np.hypot(pitch,bank)/6.,e[:,13]*150./30.,
        np.minimum(above,50.)/25.,e[:,12],np.maximum(0.,gap)/3.,
        np.minimum(0.,climb)/1.5])
    c=np.column_stack([demand/4.,a[:,0,0]*72./15.,a[:,0,4]*30./12.,
        e[:,11]*1200./150.,terrain[:,:3].mean(1)/2.,avg/2.,
        terrain.std(1)/1.5,terrain[:,-1]/2.,flat*2.,(h-30.)/50.,
        np.abs(terrain).max(1)/4.,(avg-climb)/3.,e[:,5]])
    if y is None:return g,c
    z=y/np.maximum(1.e-6,np.linalg.norm(y,axis=1,keepdims=True))
    return g,c,z
def rbf(x,p,scale):
    sq=(x*x).sum(1)[:,None]+(p*p).sum(1)-2.*(x@p.T)
    return np.exp(-.5*np.maximum(0.,sq)/scale)
def kernel(x,t,band):
    g=rbf(x[0],t[0],band*5.)
    c=rbf(x[1],t[1],band*4.)
    k=.28*g+.12*c+.60*g*c
    if len(x)==3:
        v=rbf(x[2],t[2],.30*band)
        k=.75*k+.10*v+.15*v*g
    return k

def fit(x,w,band,lam):
    from scipy.linalg import cho_factor,cho_solve
    mat=kernel(x,x,band)
    center=w.mean(0)
    b=cho_solve(cho_factor(mat+np.eye(len(w))*lam),w-center)
    return dict(b=b,bias=center,band=band,**{'x'+str(i):q for i,q in enumerate(x)})
def estimate(x,ref):
    train=tuple(ref['x'+str(i)] for i in range(len(x)))
    return ref['bias']+kernel(x,train,float(ref['band']))@ref['b']
def post(q,e,bias):
    # The maximum of a moving continuous signal over (0,h] cannot be
    # smaller than the current angle in the infinitesimal limit.
    return np.maximum.accumulate(np.maximum(q+bias,e[:,10,None]*25.),axis=1)
def by_group(x,w,group,band,lam):
    oof=np.empty_like(w)
    for g in np.unique(group):
        j=group==g
        model=fit(tuple(z[~j] for z in x),w[~j],band,lam)
        oof[j]=estimate(tuple(z[j] for z in x),model)
    return oof
def metrics(q,w):
    e=w-q
    return {k:v.tolist() for k,v in {
        'mae':np.abs(e).mean(0),'rmse':np.sqrt((e**2).mean(0)),
        'mean_under':e.mean(0),'under_p95':np.quantile(e,.95,axis=0),
        'under_p99':np.quantile(e,.99,axis=0),'under_max':e.max(0),
        'under_3deg':np.mean(e>3.,axis=0),'under_5deg':np.mean(e>5.,axis=0)}.items()}
def select(d):
    e,a,g,w=[d[k] for k in ('ego','act','group','swing')]
    assert len(set(g))==9
    x=design(e,a)
    search=[]
    for band in [.25,.5,1.,2.]:
        for lam in [.02,.07,.20]:
            z=post(by_group(x,w,g,band,lam),e,0.)
            # Penalize moderate positive prediction errors more at eight seconds.
            r=w-z
            score=np.average((abs(r)+np.maximum(r-2.,0.)**2*.40).mean(0),weights=[1.,1.,2.])
            search.append((float(score),band,lam))
    score,band,lam=min(search)
    print('train-only hyperparameters',score,band,lam,flush=True)
    return band,lam
def trainonly():
    with np.load(SRC,allow_pickle=False) as raw:
        train=~raw['cal']&(raw['ego'][:,2]>.5)
        d={k:raw[k][train].astype(float) for k in ['ego','act','y','m1','group','swing']}
    band,lam=select(d)
    report=dict(band=band,lam=lam,training_n=len(d['group']))
    models={}
    for mode,k in MODES.items():
        e=d['ego'];w=d['swing'];g=d['group']
        x=design(e,d['act'],None if k is None else d[k])
        q=by_group(x,w,g,band,lam)
        z=post(q,e,0.)
        bias=np.maximum(0.,np.quantile(w-z,[.62,.62,.70],axis=0).diagonal())
        p=post(q,e,bias)
        info=metrics(p,w)
        info['bias']=bias.tolist();report[mode]=info
        print(mode,json.dumps(info),flush=True)
        models[mode]=dict(fit(x,w,band,lam),correction=bias)
    return models,report

def point(e,a,y,base,vision=None):
    z=post(estimate(design(e,a),base),e,base['correction'])
    if vision is not None:
        ok=ready(y)
        if ok.any():
            x=design(e[ok],a[ok],y[ok])
            z[ok]=post(estimate(x,vision),e[ok],vision['correction'])
    return z
def checksum(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
class Swing:
    """Preserve dimensions, all empty-leg values, and both other forecast heads."""
    def __init__(self,mode='5B_full',root=ART):
        if mode not in MODES:raise ValueError(mode)
        self.base=load(Path(root)/'sensors.npz')
        self.model=None if mode=='sensors' else load(Path(root)/(mode+'.npz'))
        self.pad=(self.base if self.model is None else self.model)['offset']
    def predict(self,ego,act,y,mean,upper):
        e=np.asarray(ego,float);a=np.asarray(act,float)
        pred=np.asarray(mean).copy();bound=np.asarray(upper).copy()
        if pred.shape!=bound.shape or pred.shape[-2:]!=(3,3):raise ValueError('forecast shape')
        prefix=pred.shape[:-2]
        e=np.broadcast_to(e,prefix+(14,)).reshape(-1,14)
        a=np.broadcast_to(a,prefix+(16,7)).reshape(-1,16,7)
        use=e[:,2]>.5
        if use.any():
            view=visual(y,len(e))[use] if self.model is not None else None
            z=point(e[use],a[use],view,self.base,self.model)
            # Preserve prior protection for a planned operating regime that
            # lacks close support in the historical loaded-flight observations.
            g,c=design(e[use],a[use])
            far=np.max(rbf(g,self.base['x0'],5.)*rbf(c,self.base['x1'],4.),axis=1)<.02
            p=pred.reshape(-1,3,3);u=bound.reshape(-1,3,3)
            p[use,:,1]=z
            b=np.maximum.accumulate(z+self.pad,axis=1)
            b[far]=np.maximum(b[far],u[use,:,1][far])
            u[use,:,1]=b
        return pred,bound

def freeze(models,cv):
    ART.mkdir(exist_ok=True)
    meta=dict(source=checksum(SRC),code=checksum(__file__),modes=list(MODES),
              protocol='single train-group selection; upper residual maxima by calibration battery; 90% one-sided; 3/5/8 sec')
    dest=ART/'training.json'
    if dest.exists():assert json.loads(dest.read_text())['inputs']==meta
    else:dest.write_text(json.dumps(dict(inputs=meta,group_cv=cv),indent=2))
def calibrate(models):
    from cmdp_forecast import Forecast
    with np.load(SRC,allow_pickle=False) as src:
        cal=src['cal']&(src['ego'][:,2]>.5)
        assert set(src['group'][cal]).isdisjoint(src['group'][~src['cal']])
        data={k:src[k][cal] for k in src.files}
        check={k:src[k] for k in src.files}
    e,a,w,g=[data[k].astype(float) for k in ['ego','act','swing','group']]
    assert len(set(g))==9 and np.all(e[:,2]>.5)
    fallback=point(e,a,None,models['sensors'])
    report=dict(batteries=len(set(g)),windows=len(w))
    for mode,k in MODES.items():
        model=models[mode]
        y=data[k].astype(float) if k else None
        q=point(e,a,y,models['sensors'],model if k else None)
        nonconformity=w-np.minimum(q,fallback)
        maxima=np.stack([nonconformity[g==sid].max(0) for sid in np.unique(g)])
        offset=np.maximum(0.,np.sort(maxima,axis=0)[int(np.ceil(.9*(len(maxima)+1)))-1])
        model['offset']=offset
        dst=ART/(mode+'.npz')
        if dst.exists():
            stored=load(dst)
            assert set(stored)==set(model) and all(np.allclose(stored[j],v,atol=1.e-8,rtol=1.e-8) for j,v in model.items())
        else:np.savez_compressed(dst,**model)
        fore=Forecast(ROOT/'cmdp_forecast',mode)
        p,u=fore.predict(y,e,a,data['power_kw'])
        sw=Swing(mode)
        new,hi=sw.predict(e,a,y,p,u)
        assert np.allclose(new[:,:,1],q) and (hi[:,:,1]+1.e-7>=w).all()
        groups={}
        for site in np.unique(data['site']):
            ix=data['site']==site
            groups[str(site)]=dict(n=int(sum(ix)),before=metrics(p[ix,:,1],w[ix]),after=metrics(q[ix],w[ix]))
        report[mode]=dict(offset=offset.tolist(),before=metrics(p[:,:,1],w),after=metrics(q,w),
            old_width_mean=(u[:,:,1]-p[:,:,1]).mean(0).tolist(),new_width_mean=(hi[:,:,1]-q).mean(0).tolist(),
            old_upper_mean=u[:,:,1].mean(0).tolist(),new_upper_mean=hi[:,:,1].mean(0).tolist(),
            worst_battery_error_before=np.max(w-p[:,:,1],axis=0).tolist(),
            worst_battery_error_after=np.max(w-q,axis=0).tolist(),sites=groups,sha=checksum(dst))
        print(mode,'MAE',np.round(report[mode]['before']['mae'],3),'->',np.round(report[mode]['after']['mae'],3),
              'max under',np.round(np.max(w-p[:,:,1],axis=0),3),'->',np.round(np.max(w-q,axis=0),3),
              'correction',offset.round(3),flush=True)
        # Batch/scalar parity, no change on the outbound leg and no edits to
        # any non-swing forecast, including no edits to caller-owned arrays.
        ee,aa=check['ego'],check['act']
        yy=check.get(k)
        m0,u0=fore.predict(yy,ee,aa,check['power_kw'])
        m1,u1=sw.predict(ee,aa,yy,m0,u0)
        for old,new in ((m0,m1),(u0,u1)):
            assert np.array_equal(old[ee[:,2]<.5],new[ee[:,2]<.5])
            assert np.array_equal(old[:,:,[0,2]],new[:,:,[0,2]])
            assert np.isfinite(new).all() and (np.diff(new,axis=1)>=-1.e-8).all()
        assert (u1>=m1).all()
        for j in np.linspace(0,len(ee)-1,13,dtype=int):
            ps,us=sw.predict(ee[j],aa[j],None if yy is None else yy[j],m0[j],u0[j])
            assert np.allclose(ps,m1[j]) and np.allclose(us,u1[j])
        if k:
            z=y[:12].copy();z[::2]=np.nan
            pp,uu=sw.predict(e[:12],a[:12],z,p[:12],u[:12])
            assert np.allclose(pp[::2,:,1],fallback[:12:2]) and np.allclose(pp[1::2,:,1],q[1:12:2])
        z=np.repeat(e[0][None],4,axis=0)
        ps,us=sw.predict(e[0],a[:4],None if not k else y[:4],p[:4],u[:4])
        ps1,us1=sw.predict(z,a[:4],None if not k else y[:4],p[:4],u[:4])
        assert np.allclose(ps,ps1) and np.allclose(us,us1)
    f=ART/'calibration.json'
    if not f.exists():f.write_text(json.dumps(report,indent=2))
    print('PASS',len(w),len(set(g)),flush=True)

if __name__=='__main__':
    params,cv=trainonly()
    freeze(params,cv)
    calibrate(params)
