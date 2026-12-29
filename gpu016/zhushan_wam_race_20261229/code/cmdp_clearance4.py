"""Prospective auxiliary shield. Fit actual hook/bundle clearance directly.
No simulation imports at runtime. Targets enter only through fit(), and all
runtime predictions use state, planned action and an optional predicted latent.
"""
import numpy as np,json,hashlib
from pathlib import Path
from scipy.linalg import cho_factor,cho_solve
from cmdp_forecast import Forecast
from cmdp_report import csvwrite
D=Path('cmdp_geometry4')
def features(e,a,y=None):
    q=a[:,:,3]*6
    speed=a[:,0,2]*12.
    launch=e[:,4]*15.-speed
    margin=e[:,7]*40.-a[:,0,4]*30.
    ground=np.clip((e[:,7]*40.-e[:,5]*30.)*e[:,6],-15.,25.)
    main=np.column_stack([e[:,3]*2.5,e[:,4]*2,e[:,5]*2,e[:,6],
        e[:,7]*2,e[:,8],e[:,9],np.clip(e[:,10],0,2),e[:,11],e[:,12],e[:,13],
        speed/5.,a[:,0,4]*4.,launch/5.,np.clip(margin,-15.,20.)/8.,ground/6.,
        q[:,:6].mean(1)/2.5,q.mean(1)/2.5,q.std(1)/2.5,q.max(1)/4.,q.min(1)/4.,
        np.mean(np.abs(q)<1.e-5,axis=1)])
    if y is None:return main,None
    return main,y/np.maximum(1.e-6,np.linalg.norm(y,axis=1,keepdims=True))
def k(x,z):
    v=x[0];u=z[0]
    ds=np.maximum(0,(v*v).sum(1)[:,None]+(u*u).sum(1)-2*v@u.T)
    a=.6*np.exp(-ds/12)+.4*np.exp(-ds/3.)
    if x[1] is None:return a
    b=np.exp(-np.maximum(0.,1.-x[1]@z[1].T)/.22)
    return .55*a+.25*b+.20*a*b
def run(x,ref):
    key=(ref['train'],ref.get('visual'))
    return np.minimum.accumulate(k(x,key)@ref['coef']+ref['center'],axis=1)
def train(x,t):
    # Beyond 30 m the safety decision only needs a lower bound.
    target=np.minimum(30.,t)
    center=target.mean(0)
    out=dict(train=x[0],center=center,coef=cho_solve(cho_factor(k(x,x)+.08*np.eye(len(t))),target-center))
    if x[1] is not None:out['visual']=x[1]
    return out
class Clearance:
    def __init__(self,mode,root=D):
        self.ref={}
        for load in (0,1):
            with np.load(root/f'min_{mode}_{load}.npz') as f:self.ref[load]=dict(f)
    def predict(self,ego,a,y):
        e=np.asarray(ego).reshape(1,14).astype(float);r=self.ref[int(e[0,2]>.5)]
        act=np.asarray(a).reshape(-1,16,7).astype(float)
        n=len(act);e=np.broadcast_to(e,(n,14))
        z=np.broadcast_to(np.asarray(y,float),(n,256)) if 'visual' in r else None
        est=run(features(e,act,z),r)
        return est,est-r['joint']
def fit():
    src=Path('cmdp_forecast/wh_vision.npz')
    z=np.load(src);g=z['group'];l=z['ego'][:,2]>.5
    labels=np.full((len(g),3,5),np.nan)
    assigned=np.zeros(len(g),int)
    for f in sorted(D.glob('A*_*.npz')):
        with np.load(f) as r:
            idx=r['idx']
            assert np.all(g[idx]==int(r['seed']))
            assigned[idx]+=1;labels[idx]=r['labels']
    assert (assigned==1).all() and len(g)==2308 and len(set(g))==18
    assert np.isfinite(labels[:,:,0]).all() and np.all(np.diff(labels[:,:,0],axis=1)<=0)
    out=[];maxima=[]
    for load in (0,1):
        tr=(l==load)&~z['cal'];cal=(l==load)&z['cal']
        assert not set(g[tr])&set(g[cal]) and len(set(g[cal]))==9
        for m,col in [('sensors',None),('M1_WAM_Full17f_full','m1'),('5B_full','y')]:
            def x(mask):
                return features(z['ego'][mask].astype(float),z['act'][mask].astype(float),z[col][mask].astype(float) if col else None)
            model=train(x(tr),labels[tr,:,0])
            actual=labels[cal,:,0]
            q=run(x(cal),model)
            err=q-actual
            # One order statistic over maxima within each battery AND all
            # three horizons. At n=9 and 90%, the rank is nine.
            mx=[float(err[g[cal]==i].max()) for i in sorted(set(g[cal]))]
            joint=max(0.,max(mx))
            model.update(joint=joint,input_sha=hashlib.sha256(src.read_bytes()).hexdigest())
            np.savez_compressed(D/f'min_{m}_{load}.npz',**model)
            maxima.append(dict(mode=m,loaded=load,maximum_errors=mx,joint=joint))
            for j,sec in enumerate([3,5,8]):
                low=q[:,j]-joint;u=np.minimum(actual[:,j],30.)
                out.append(dict(mode=m,loaded=load,seconds=sec,n=len(q),mae=abs(q[:,j]-u).mean(),
                    bias=(q[:,j]-u).mean(),offset=joint,min_seen=actual[:,j].min(),
                    projected_low_n=int(sum(low<3)),actual_low_n=int(sum(actual[:,j]<3)),unsafe8_n=int(sum(actual[:,j]<8.)),
                    low8_hit=int(sum((actual[:,j]<8)&(low<8.))),false8=int(sum((actual[:,j]>=8)&(low<8.)))))
                assert np.all(low<=actual[:,j]+1.e-6)
            if load:
                ck=Clearance(m)
                for p in (0,12,23):
                    i=np.flatnonzero(cal)[p]
                    check,lower=ck.predict(z['ego'][i],z['act'][i],z[col][i] if col else None)
                    assert np.allclose(check[0],q[p],atol=1.e-5)
    csvwrite(D/'calibration.csv',out)
    (D/'maxima.json').write_text(json.dumps(maxima,indent=2))
    for row in out:
        if row['seconds']==8:print(row)
if __name__=='__main__':fit()

