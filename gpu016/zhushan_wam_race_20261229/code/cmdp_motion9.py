"""Causal adapter from a previous setpoint to a 16 x 7 predicted maneuver.
Inputs: public observation, incumbent plan, distance and current power. No scene ID,
future velocities, future commands, map other than public coarse grade, or labels.
"""
from pathlib import Path
import numpy as np
DT=np.arange(1,17,dtype=float)*.5
def decode(a):
    # x,y are measured in the camera-aligned route frame, +x along the leg.
    return np.stack([(2*a[:,:,6]-DT/8)*80,a[:,:,1]*30,a[:,:,2]*12,a[:,:,3]*6,a[:,:,4]*30],-1)
def encode(a,b):
    p=a.copy()
    p[:,:,1]=np.clip(b[:,:,1]/30,-2.,2.)
    p[:,:,2]=np.clip(b[:,:,2],0.,15.)/12
    p[:,:,3]=np.clip(b[:,:,3],-8.,8.)/6
    p[:,:,4]=np.clip(b[:,:,4],-10.,120.)/30
    p[:,:,6]=.5*np.clip(b[:,:,0]/80,-1.5,1.5)+.5*DT/8
    return p
def base(e,a,power,left):
    # Do not force the vehicle to the height reference instantaneously.
    v=e[:,4:5]*15
    vz=e[:,3:4]*10
    h=e[:,7:8]*40
    ref=a[:,0:1,2]*12
    slope=a[:,:,3]*6
    agl=a[:,0:1,4]*30
    radar=e[:,5:6]*30
    lag=np.exp(-DT/2)
    speed=ref+(v-ref)*lag
    x=ref*DT+(v-ref)*2*(1-lag)
    x=np.minimum(np.maximum(x,0),left[:,None])
    z=slope+(vz-slope)*lag
    relative=h+(vz-slope[:,:4].mean(1,keepdims=True))*2*(1-lag)
    initial=np.stack([x,np.zeros_like(x),speed,z,relative],axis=2)
    # State residuals and transmitter setpoint. No absolute time, site, XY or k.
    lock=e[:,6:7]
    pitch=e[:,9:10]
    sag=np.clip((h-radar)*lock,-20,25.)
    grade=slope.reshape(-1,4,4).mean(2)
    X=np.column_stack([e[:,1]*2,e[:,2]*2,v/6,(ref-v)/4,ref/6,vz/3,(h-35)/16,
         (h-agl)/10,lock,np.clip((radar-agl)*lock,-20,20)/8,sag/8,
         e[:,8],pitch,e[:,10],e[:,11],e[:,12],e[:,13],power/8,grade/3,
         np.clip(left[:,None]/np.maximum(ref,1.),0,12)/6])
    return initial,X
def kernel(x,z):
    ds=np.maximum(0,(x*x).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*x@z.T)
    return .55*np.exp(-ds/18)+.35*np.exp(-ds/4)+.1*x@z.T/x.shape[1]
def fit(x,residual):
    from scipy.linalg import cho_solve,cho_factor
    y=residual.reshape(len(x),-1)
    center=y.mean(0)
    beta=cho_solve(cho_factor(kernel(x,x)+.15*np.eye(len(x))),y-center)
    return dict(x=x,center=center,beta=beta)
def infer(a,left,b,x,r):
    delta=(kernel(x,r['x'])@r['beta']+r['center']).reshape(b.shape)
    guess=b+delta
    guess[:,:,0]=np.maximum.accumulate(np.clip(guess[:,:,0],0,left[:,None]),1)
    return encode(a,guess)
class Motion:
    def __init__(self,path=Path('cmdp_motion9/motion.npz')):
        with np.load(path,allow_pickle=False) as f:self.r=dict(f)
    def __call__(self,ego,incumbent,power,remaining):
        e=np.asarray(ego,float).reshape(1,14)
        left=np.maximum(0.,np.array([remaining],float))
        a=np.asarray(incumbent,float).reshape(1,16,7)
        assert np.isfinite(a).all() and np.isfinite(e).all() and np.isfinite(power)
        b,x=base(e,a,np.array([power]),left)
        out=infer(a,left,b,x,self.r)[0].astype(np.float32)
        assert np.isfinite(out).all()
        return out
