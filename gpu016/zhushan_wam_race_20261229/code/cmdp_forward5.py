"""Train-only observation/action residual model. Labels enter fit() only.
Use the action being considered, and the one visual query made at the previous action.
No site names, progress indices, camera IDs or exact route coordinates in the features.
"""
from pathlib import Path
import numpy as np,json,hashlib
from scipy.linalg import cho_factor,cho_solve
from cmdp_clearance4 import features,k,Clearance
from cmdp_report import csvwrite
from cmdp_forecast import Forecast
D=Path('cmdp_forward5')
MODES={'5B_full':'y','M1_WAM_Full17f_full':'m1','sensors':None}
H=np.array([3.,5.,8.])
def load():
    u=dict(np.load('cmdp_forecast/wh_vision.npz'))
    u['clearance']=np.full((len(u['t']),3),np.nan)
    for f in sorted(Path('cmdp_geometry4').glob('A*_*.npz')):
        r=np.load(f)
        assert np.all(u['group'][r['idx']]==int(r['seed']))
        u['clearance'][r['idx']]=r['labels'][:,:,0]
    z=dict(np.load('cmdp_dynamic5/data.npz'))
    for key in ('m1','y'):z[key]=np.full((len(z['t']),256),np.nan,np.float32)
    for f in sorted(Path('cmdp_video5').glob('A*_*.npz')):
        r=np.load(f)
        assert r['input_sha']==hashlib.sha256((Path('cmdp_dynamic5')/f.name).read_bytes()).hexdigest()
        mask=z['group']==r['group'][0]
        assert np.array_equal(r['t'],z['t'][mask]) and np.array_equal(r['group'],z['group'][mask])
        for key in ('m1','y'):z[key][mask]=r[key]
    data={key:np.concatenate([u[key],z[key]]) for key in ('group','cal','ego','act','site','y','m1','power_kw','clearance','wh','canopy')}
    data['dyn']=np.arange(len(data['group']))>=len(u['group'])
    assert np.all(np.isfinite(np.column_stack([data[t] for t in ('clearance','y','m1','wh','canopy')])))
    assert not set(data['group'][data['cal']])&set(data['group'][~data['cal']])
    assert set(data['site'])=={'A0009_S0026','A0034_S0081','A0058_S0132'}
    assert len(set(data['group']))==36
    # Same development geometry and wind schedules, so pair them before calibration.
    data['pair']=data['group']%10000000
    assert len(set(data['pair']))==18 and not set(data['pair'][data['cal']])&set(data['pair'][~data['cal']])
    return data
def baseline(e,a,power):
    # Coarse geometric clearance prior. Estimate the altitude change under current
    # vertical velocity with a two-second decay, relative to the moving profile.
    dt=np.arange(1,17)*.5
    delta=np.cumsum(a[:,:,3]*3,axis=1)
    speed=e[:,3,None]*10.
    slope=delta[:,:4].mean(1,keepdims=True)/1.25
    current=e[:,7,None]*40
    radar=e[:,5,None]*30
    obstacle=np.clip(current-radar,0.,15.)*e[:,6,None]
    transition=2.*(1.-np.exp(-dt/2.))
    agl=current+(speed-slope)*transition
    gap=np.minimum.accumulate(agl-obstacle-12.,axis=1)[:,[5,9,15]]
    gap=np.clip(gap,0,30)
    energy=np.asarray(power).reshape(-1,1)*H/3.6
    return np.column_stack([gap,energy,np.broadcast_to(obstacle,gap.shape)])
def inputs(e,a,power,y):
    x,b=features(e,a,y)
    x=np.column_stack([x,e[:,1]*2.,e[:,0],np.asarray(power).ravel()/8.])
    return x,b
def fit_head(x,t):
    # A separate noise term for successive, overlapping 1 Hz windows.
    mean=t.mean(0)
    ans=dict(train=x[0],center=mean,coef=cho_solve(cho_factor(k(x,x)+.08*np.eye(len(t))),t-mean))
    if x[1] is not None:ans['visual']=x[1]
    return ans
def infer(x,base,r):
    K=k(x,(r['train'],r.get('visual')))
    m=K@r['coef']+r['center']+base
    g=np.minimum.accumulate(np.minimum(30,m[:,:3]),axis=1)
    w=np.maximum.accumulate(np.maximum(0,m[:,3:6]),axis=1)
    c=np.maximum.accumulate(m[:,6:9],axis=1)
    return g,w,c,K.max(1)
class Forward:
    def __init__(self,mode,root=D):
        self.models={l:dict(np.load(root/f'{mode}_{l}.npz')) for l in (0,1)}
    def predict(self,e,act,power,y):
        a=np.asarray(act,float).reshape(-1,16,7)
        e=np.broadcast_to(np.asarray(e,float).reshape(1,14),(len(a),14))
        p=np.full(len(a),power)
        r=self.models[int(e[0,2]>.5)]
        b=None if 'visual' not in r else np.broadcast_to(np.asarray(y,float),(len(a),256))
        g,w,c,s=infer(inputs(e,a,p,b),baseline(e,a,p),r)
        return dict(gap=g,lower=g-r['offset'],wh=w,obstacle=c,support=s,inside=s>=r['floor'],
                    cap_wh=w+r['wh_plus'],cap_obstacle=c+r['obstacle_plus'])
def fit():
    D.mkdir(exist_ok=True)
    z=load()
    rows=[];test=[];stats=[]
    for loadbit in [0,1]:
        sub=(z['ego'][:,2]>.5)==loadbit
        tr=sub&~z['cal'];cal=sub&z['cal']
        def fields(m):
            return [z[q][m].astype(float) for q in ('ego','act','power_kw')]
        tx=fields(tr);cx=fields(cal)
        target=np.column_stack([np.minimum(z['clearance'][tr],30.),z['wh'][tr],z['canopy'][tr]])
        for mode,col in MODES.items():
            def view(m):return None if col is None else z[col][m].astype(float)
            x=inputs(*tx,view(tr));q=inputs(*cx,view(cal))
            fit=fit_head(x,target-baseline(*tx))
            g,w,c,sim=infer(q,baseline(*cx),fit)
            groups=z['pair'][cal];dyn=z['dyn'][cal];truth=z['clearance'][cal]
            maxima=[float(np.max((g-truth)[groups==v])) for v in np.unique(groups)]
            assert len(maxima)==9
            fit['offset']=max(0.,max(maxima))
            # Joint calibration over all 3 horizons, per battery pair. Wh
            # residuals are standardized by segment duration, in Wh/second.
            fit['wh_plus']=max(0.,float(np.max((z['wh'][cal]-w)/H)))*H
            fit['obstacle_plus']=max(0.,float((z['canopy'][cal]-c).max()))
            # Domain diagnostics only. Do not treat a low affinity as evidence of safety.
            fit['floor']=float(np.quantile(sim,.05))
            low=g-fit['offset']
            np.savez_compressed(D/f'{mode}_{loadbit}.npz',**fit)
            old=Clearance(mode).ref[loadbit]
            oldg=np.minimum.accumulate(k(features(cx[0],cx[1],view(cal)),(old['train'],old.get('visual')))@old['coef']+old['center'],axis=1)
            oldm,_=Forecast(mode=mode).predict(view(cal),cx[0],cx[1],cx[2])
            assert (low<=truth+1.e-7).all()
            def mae(x,m):return float(abs(x[m]).mean())
            for s,m in [('all',dyn|~dyn),('dynamic',dyn),('static',~dyn)]:
                for j,sec in enumerate((3,5,8)):
                    t=truth[:,j];u=np.minimum(t,30)
                    rows.append(dict(mode=mode,load=loadbit,set=s,seconds=sec,n=sum(m),
                        mae=mae(g[:,j]-u,m),old_mae=mae(oldg[:,j]-u,m),
                        wh=mae(w[:,j]-z['wh'][cal,j],m),old_wh=mae(oldm[:,j,2]-z['wh'][cal,j],m),
                        obstacle=mae(c[:,j]-z['canopy'][cal,j],m),old_obstacle=mae(oldm[:,j,0]-z['canopy'][cal,j],m),
                        offset=fit['offset'],min_actual=t[m].min(),below3=sum(t[m]<3.),below8=sum(t[m]<8.),
                        alert=sum(low[m,j]<3.),false_alert=sum((low[m,j]<3.)&(t[m]>=3.)),inside=sum(sim[m]>=fit['floor'])))
            h=Forward(mode) if loadbit else None
            if h:
                for i in [0,15,-1]:
                    pred=h.predict(cx[0][i],cx[1][i],cx[2][i],None if col is None else view(cal)[i])
                    assert np.allclose(pred['lower'][0],low[i])
            stats.append(dict(mode=mode,load=loadbit,cal_maxima=maxima,n_train=int(tr.sum()),n_cal=int(cal.sum()),offset=fit['offset'],floor=fit['floor']))
            print(mode,loadbit,rows[-4],flush=True)
    csvwrite(D/'calibration.csv',rows)
    (D/'fit.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':fit()
