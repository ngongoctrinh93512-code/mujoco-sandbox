"""Pure observers. Inputs are causal samples only, no experiment ID or assessor data."""
import numpy as np
from scipy.ndimage import label
L=16.3
def swing(tv,L=16.3):
    # Unit vector towards the bob and relative velocity. Initially hanging at rest.
    n=np.array([0.,0.,-1.]);v=np.zeros(3)
    for a,b in zip(tv,tv[1:]):
        dt=b[0]-a[0]
        if dt<=1e-7:continue
        m=int(np.ceil(dt/.05))
        f=dt/m
        dv=(a[1:]-b[1:])/m
        dv[2]-=9.81*f
        for _ in range(m):
            v+=dv*.5
            v-=n*(n@v)
            sp=np.sqrt(v@v)
            w=sp*f/L
            s=np.sin(w);c=np.cos(w)
            n,v=n*c+v*(s/max(sp,1e-12)),v*c-n*(s*sp)
            v+=dv*.5
            v-=n*(n@v)
    angle=np.rad2deg(np.arccos(np.clip(-n[2],-1,1)))
    reach=np.rad2deg(np.arccos(np.clip(-n[2]-v@v/(2*9.81*L),-1.,1.)))
    return angle,reach,np.linalg.norm(v+tv[-1,1:])
def detect(image):
    # Slender amber component with narrower extremity (possible hook end).
    r,g,b=image.astype(float).transpose(2,0,1)
    mask=(r-g>=7)&(g-b>=7)
    groups,count=label(mask,np.ones((3,3)))
    if count==0:return None
    q=np.argmax(np.bincount(groups.ravel())[1:])+1
    y,x=np.where(groups==q)
    if len(x)<10:return None
    xy=np.c_[x,y]
    p=(xy-xy.mean(axis=0))@np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)[-1][0]
    if np.ptp(p)<7:return None
    ends=[xy[p<=p.min()+np.ptp(p)*.25],xy[p>=p.max()-np.ptp(p)*.25]]
    k=int(np.argmin([len(edge) for edge in ends]))
    x,y=xy[np.argmin(p) if k==0 else np.argmax(p)]
    return np.array([x,y])
def from_positions(tx):
    # Backward difference only, including the last available interval.
    dt=np.diff(tx[:,0])
    keep=dt>.003
    return np.c_[tx[1:,0][keep],np.diff(tx[:,1:],axis=0)[keep]/dt[keep,None]]
def infer(history,survey,images,L=16.3):
    # Caller supplies only already-received [time,x,y,z,vx,vy,vz]. Times are monotonic.
    k=survey[-1,0]
    if not (history[:,0]<=k).all():raise ValueError('future state')
    pairs=np.vstack([history[history[:,0]<k-.02],survey[-1]])
    ans={}
    ticks=np.arange(pairs[0,0],k,.25)
    sampled=pairs[np.searchsorted(pairs[:,0],ticks,side='right')-1]
    # Causal lower-rate comparison using latest samples, never linear interpolation from a later tick.
    sampled=np.vstack([sampled[sampled[:,0]<k-.02],pairs[-1]])
    for name,tv in [('v10',pairs[:,[0,4,5,6]]),('survey4',survey[:,[0,4,5,6]]),('xy10',from_positions(pairs[:,:4])),('full4',sampled[:,[0,4,5,6]])]:
        theta,risk,speed=swing(tv,L)
        ans[name+'_angle']=theta;ans[name+'_risk']=risk;ans[name+'_tip']=speed
    ans['current_speed']=np.linalg.norm(survey[-1,4:6])
    pix=detect(images[-1])
    ans['pixel_x'],ans['pixel_y']=pix if pix is not None else [np.nan]*2
    if pix is not None:
        ans['image_angle']=np.rad2deg(np.arctan(np.hypot((63.5-pix[0])/154.51,(63.5-pix[1])/154.51+.008727+.193/L)))
    return ans
