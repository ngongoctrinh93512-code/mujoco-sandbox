"""Short-horizon fitted action advantage on paired simulator transitions.
Labels are measured from forked, equal-state simulations. Inference requires
only public signals and forecasts. No coordinate, scenario or seed features.
"""
from pathlib import Path
import numpy as np,json
from cmdp_finance import REF_WH
from cmdp_forecast import Forecast
D=Path('cmdp_branch4')
MODES={'sensors':None,'5B_full':'y','M1_WAM_Full17f_full':'m1'}

def design(e,a,mean):
    # Natural scales limit the leverage of a single new field.
    e=np.atleast_2d(e);a=np.asarray(a).reshape(-1,16,7);mu=np.array(mean).reshape(-1,3,3)
    vv=a[:,0,2]*12
    slope=a[:,:,3]*6
    v=e[:,4]*15
    return np.column_stack([e[:,2]*2,e[:,3]*2,e[:,4]*2,e[:,5],e[:,6],np.clip(e[:,7],0,2),
         e[:,10],e[:,11],e[:,12],e[:,13],(v-vv)/5,slope[:,:6].mean(1)/3,
         slope.mean(1)/3,slope.std(1)/2,np.minimum(60.,e[:,7]*40-a[:,0,4]*30)/10.,
         mu[:,0,0]/6,(mu[:,2,0]-mu[:,0,0])/4,(mu[:,0,1]-e[:,10]*25)/20,
         mu[:,1,2]/18,(mu[:,2,2]-mu[:,1,2])/10])
def kernel(x,z):
    dist=np.maximum(0,(x*x).sum(1)[:,None]-2*x@z.T+(z*z).sum(1))
    return np.exp(-dist/12.)+.08*(x@z.T)/x.shape[1]+.08

def regress(x,y):
    center=y.mean(0)
    return dict(x=x,beta=np.linalg.solve(kernel(x,x)+np.eye(len(x))*.35,y-center),intercept=center)
def predict(x,m):
    return (kernel(x,m['x'])@m['beta']+m['intercept']).reshape(len(x),4,4)
def axes(delta):
    a,b=np.asarray(delta).T
    return np.column_stack([np.maximum(0,-a),np.maximum(0,a),np.maximum(0,-b),np.maximum(0,b)])
def impacts(obs):
    # Derivatives: ±1 m and ±1 m/s, with a ±-speed mirror only at the physical cap.
    base=obs[0];rows=[]
    for cand in obs[1:]:
        q=cand['trajectory'][-1];p=base['trajectory'][-1]
        if abs(q['dt']-5.)>.03 or abs(p['dt']-5.)>.03:raise RuntimeError('truncated pair')
        # Equivalent seconds at a common travel distance and Wh there.
        dvd=max(3.,p['dx']/5.)
        dt=(p['dx']-q['dx'])/dvd
        wh=q['wh']-p['wh']+dt*p['wh']/5.
        rows.append([dt,wh,q['sw']-p['sw'],q['warn']-p['warn']])
    if obs[4]['dv']<0:rows[3]=list(-np.array(rows[2]))
    return np.array(rows)
def train():
    groups=sorted(int(f.stem.split('_')[0]) for f in D.glob('*_0.json'))
    assert len(groups)==66
    pairs=[[json.load(open(D/f'{k}_{j}.json')) for j in range(5)] for k in groups]
    ids=np.array(groups)
    z=np.load('cmdp_forecast/wh_vision.npz')
    assert not z['cal'][ids].any()
    sites=z['site'][ids]
    assert len(set(sites))==3 and not any('DIKOU' in s for s in sites)
    for k,pair in zip(ids,pairs):
        assert all(row['idx']==k and row['seed']==int(z['group'][k]) for row in pair)
        assert np.allclose(pair[0]['act'],z['act'][k])
        assert pair[0]['error']<1.e-4
    e=z['ego'][ids];a=z['act'][ids];pw=z['power_kw'][ids]
    y=np.stack([impacts(p) for p in pairs])
    # Subgradient of the charge-overlap max. Estimate the chance of waiting
    # by coarse route duration from all nine training packs, excluding
    # low-SOC truncation. No response from the pilot enters this estimate.
    samples=[json.loads(f.read_text()) for f in sorted(Path('cmdp_dev').glob('*_[012].json'))]
    assert len(samples)==9
    overlap=np.array([[s['d'],float(s['wh']*540/REF_WH>s['seconds']+120)] for s in samples if not s['low_soc_early_land']])
    report={}
    for mode,k in MODES.items():
        mean,_=Forecast(mode=mode).predict(None if k is None else z[k][ids],e,a,pw)
        x=design(e,a,mean)
        pred=np.zeros_like(y)
        for site in sorted(set(sites)):
            sel=sites==site
            pred[sel]=predict(x[sel],regress(x[~sel],y[~sel].reshape((~sel).sum(),-1)))
        mask=np.ones(y.shape[:2],bool)
        mask[:,3]=[p[4]['dv']>0 for p in pairs]
        fit=regress(x,y.reshape(len(y),-1))
        np.savez(D/(mode+'.npz'),overlap=overlap,**fit)
        # Report only actual interventions; never score synthetic mirrors.
        report[mode]=dict(n=int(mask.sum()),mae=abs(pred-y)[mask].mean(0).tolist(),
            no_response_mae=abs(y)[mask].mean(0).tolist())
    report['baseline_wh_max_error']=max(p[0]['error'] for p in pairs)
    report['same_state_n']=len(pairs)
    report['trials']=len(pairs)*5
    print(report,flush=True)
    (D/'fit.json').write_text(json.dumps(report,indent=2))
class ActionValue:
    def __init__(self,mode):
        with np.load(D/(mode+'.npz')) as f:self.model=dict(f)
    def charge_fraction(self,d):
        sample=self.model['overlap']
        weights=np.exp(-.5*((sample[:,0]-d)/110.)**2)
        return (weights@sample[:,1]+.25)/(weights.sum()+.5)
    def evaluate(self,e,plan,mean,cmd,incumbent):
        x=design(e,plan,mean)
        y=predict(x,self.model)[0]
        response=axes(cmd-np.asarray(incumbent))@y
        # Conservative support check. Never use outcome features online.
        w=float(np.clip(kernel(x,self.model['x']).max(),0.,1.))
        return response,w
if __name__=='__main__':train()
