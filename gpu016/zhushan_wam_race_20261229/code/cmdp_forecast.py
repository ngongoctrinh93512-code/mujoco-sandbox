"""CPU-only, action-conditioned cumulative peak forecasts. No simulator imports.
The three output rows correspond to (0,3], (0,5], (0,8] seconds. Columns are
max surface-minus-coarse-DEM in m, max reconstructed swing in degrees, and
integrated simulator propulsion Wh. Missing video uses a separate sensor head.
"""
from pathlib import Path
import numpy as np

MODES=('sensors','5B_full','M1_WAM_Full17f_full')
HORIZONS=(3,5,8)
NAMES=('obstacle_m','swing_deg','energy_wh')

def state(ego,act):
    # Only earlier sensor readings, the present state and commanded action
    # sequence. Inputs follow the canonical normalized 14D/16x7 representation.
    e=ego
    plan=act.mean(1);soon=act[:,:6].mean(1)
    h=e[:,7]*40.;rad=e[:,5]*30.;load=e[:,2];ten=e[:,11]
    rise=plan[:,3]*6.;speed=plan[:,2]*12.;v=e[:,4]*15.
    aux=np.column_stack([h-rad, (h-rad)*e[:,6], (h-rad)*(v>5.),np.abs(e[:,3]),
        v**2, v**3,rise**2,speed**2,load*e[:,3],load*v,load*rise,load*speed,
        v-speed,h-plan[:,4]*30.,e[:,10]**2,e[:,10]*ten,np.hypot(e[:,8],e[:,9]),
        np.maximum(e[:,3],0.),np.minimum(e[:,3],0.),load*e[:,10],load*e[:,13]])
    return np.column_stack([e,plan,soon,aux])

def matrix(raw,params):
    q=np.clip((raw-params['loc'])/params['scale'],-4.,4.)*params['weight']
    if not params['mix'].size:return q
    return np.column_stack([q,np.tanh(q@params['mix']+params['bias'])])

def apply(raw,params):
    return matrix(raw,params)@params['beta']+params['intercept']

def order(z):
    z=np.maximum.accumulate(z,axis=1)
    z[:,:,1:]=np.maximum(0.,z[:,:,1:])
    return z

def view(y,n):
    if y is None:return np.full((n,256),np.nan)
    a=np.asarray(y,dtype=float)
    if a.shape[-1]<256:raise ValueError('Expected at least 256 predicted latent features')
    a=a.reshape(-1,a.shape[-1])[:,:256]
    return np.broadcast_to(a,(n,256))

class Forecast:
    def __init__(self,root='cmdp_forecast',mode='5B_full'):
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        with np.load(Path(root)/(mode+'.npz'),allow_pickle=False) as data:
            self.params={k:data[k] for k in data.files}

    def predict(self,y,ego,act,power_kw=None):
        e=np.asarray(ego,dtype=float);a=np.asarray(act,dtype=float)
        if e.shape[-1:]!=(14,) or a.shape[-2:]!=(16,7):raise ValueError('Need ego14 and planned action 16x7')
        shape=np.broadcast_shapes(e.shape[:-1],a.shape[:-2])
        e=np.broadcast_to(e,shape+(14,)).reshape(-1,14)
        a=np.broadcast_to(a,shape+(16,7)).reshape(-1,16,7)
        n=len(e)
        y=view(y,n) if self.mode!='sensors' else None
        if not np.isfinite(e).all() or not np.isfinite(a).all():raise ValueError('nonfinite sensor/action input')
        f=state(e,a)
        means=self._means(f,y,power_kw)
        off=self.params['offset']
        local=off[(e[:,2]>.5).astype(int)] if off.ndim==3 else off[None]
        upper=order(means+local)
        # Before matched simulator video is available, preserve the sensor
        # envelope and add the source-only estimate to any visual prediction.
        if y is not None and not self.params['has_video_cal'] and np.isfinite(y).all(1).any():
            idx=np.isfinite(y).all(1)
            floor=self._means(f,None,power_kw)+local
            upper[idx]=np.maximum(upper[idx],floor[idx])
            upper[idx,:,:2]=np.maximum(upper[idx,:,:2],means[idx,:,:2]+self.params['source_offset'][None])
            upper=order(upper)
        return means.reshape(shape+(3,3)),upper.reshape(shape+(3,3))

    def _means(self,f,y,power_kw=None):
        def run(k,x):
            return apply(x,{name[len(k)+1:]:v for name,v in self.params.items() if name.startswith(k+'_')})
        yvalid=(np.isfinite(y).all(1)&(np.linalg.norm(y,axis=1)>0)) if y is not None else np.zeros(len(f),dtype=bool)
        result=run('base',f)
        if yvalid.any():
            result[yvalid]=run('vision',np.column_stack([f[yvalid],y[yvalid]]))
        if 'adapt_beta' in self.params:
            joint=np.column_stack([f,result])
            correction=run('adapt',joint)
            if 'visualadapt_beta' in self.params and yvalid.any():
                correction[yvalid]=run('visualadapt',joint[yvalid])
            result+=correction
        power=np.full(len(f),np.nan) if power_kw is None else np.broadcast_to(np.asarray(power_kw,float).reshape(-1),(len(f),))
        energy=run('wh',f)
        if 'whv_beta' in self.params and yvalid.any():
            energy[yvalid]=run('whv',np.column_stack([f[yvalid],y[yvalid]]))
        use_power=np.isfinite(power)
        if 'whp_beta' in self.params and use_power.any():
            energy[use_power]=run('whp',np.column_stack([f[use_power],power[use_power]]))
            use=use_power&yvalid
            if 'whpv_beta' in self.params and use.any():
                energy[use]=run('whpv',np.column_stack([f[use],power[use],y[use]]))
        return order(np.concatenate([result.reshape(len(f),3,2),energy[:,:,None]],axis=2))
