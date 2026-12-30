"""Mass-weighted DEM mixture at release. External axes forward/right, world up."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct, json, os
import numpy as np
import mujoco as mj

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CFG=json.loads((ROOT/'physics.json').read_text())
BANK=ROOT/'dem'/('preview.npz' if os.getenv('V6_PREVIEW')=='1' else 'response.npz')
RADIUS=CFG['disc_R_m']
SPEED=CFG['benchmark_v_m_s']
SPACING=CFG['benchmark_spacing_m']
M2_MU=2000./3
def limits():
    return tuple((CFG[k][0],CFG[k][-1]) for k in ('Q','rpm'))

@lru_cache(1)
def bank():
    with np.load(BANK,allow_pickle=False) as z:
        q,r,s=[np.asarray(z[k],float) for k in ('Q','rpm','samples')]
    if not (np.allclose(q,CFG['Q']) and np.allclose(r,CFG['rpm']) and s.shape[:3]==(2,len(q),len(r)) and s.shape[-1]==7 and np.isfinite(s).all() and np.all(s[...,6]>0)):
        raise ValueError('Inconsistent response bank')
    return q,r,s

def pairs(x,a):
    if not a[0]<=x<=a[-1]:
        raise ValueError(f'{x} outside [{a[0]}, {a[-1]}]')
    i=int(np.searchsorted(a,x))
    if a[i]==x:return [(i,1.)]
    w=(x-a[i-1])/(a[i]-a[i-1])
    return [(i-1,1-w),(i,w)]

def release(Q,rpm,fertilizer):
    q,r,s=bank()
    a=[];w=[]
    for i,u in pairs(Q,q):
        for j,v in pairs(rpm,r):
            p=s[CFG['materials'].index(fertilizer),i,j]
            a.append(p);w.append(np.full(len(p),u*v/len(p)))
    return np.vstack(a),np.concatenate(w)

@lru_cache(1)
def engine():
    lib=ct.CDLL(str(HERE/'flight.so'))
    fn=lib.fly
    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]+[ct.c_double]*6
    fn.restype=ct.c_int
    return fn

@lru_cache(2)
def carrier(dt):
    g=CFG['gravity_m_s2']
    # Balanced thrust, free 6-DOF carrier with no imposed rotation.
    return mj.MjModel.from_xml_string(f"""<mujoco><option timestep="{dt}" gravity="0 0 -{g}"/>
      <worldbody><body><freejoint/><geom type="cylinder" size="{RADIUS} .01" mass="1" contype="0" conaffinity="0"/></body></worldbody></mujoco>""")

def propagate(p,height,speed,rho,wind=(0.,0.),eta=1.,bounce=.12,wake=4.,dt=.002):
    p=np.ascontiguousarray(p,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=7 or not len(p) or not np.all(np.isfinite(p)) or np.min(p[:,6])<=0:
        raise ValueError('Expected finite Nx7 SI samples with positive diameter')
    if len(wind)!=2 or not np.isfinite([height,speed,rho,*wind,eta,bounce,wake,dt]).all() or not (0<height<=50 and 0<=speed<=40 and 0<eta<=4 and rho>0 and dt in [.001,.002] and 0<=bounce<1 and min(p[:,2])+height>0):
        raise ValueError('Invalid transport input')
    m=carrier(dt);d=mj.MjData(m);d.qpos[2]=height;d.qvel[0]=speed
    d.qfrc_applied[2]=m.body_mass[1]*CFG['gravity_m_s2']
    out=np.empty((len(p),5))
    steps=engine()(m._address,d._address,len(p),p.ctypes.data,out.ctypes.data,rho,*wind,eta,bounce,wake)
    if steps<=0 or not np.isfinite(out).all():
        raise RuntimeError('Carrier drift or unlanded parcels')
    return out

def kernel(height,speed,rpm,Q,fertilizer='urea',wind=(0.,0.),eta=1.,bias=0.,with_time=False):
    """Return [forward, right, mass_fraction] relative to the release point in m.
    Wind components at 10 m AGL. eta multiplies DEM horizontal speed, not rim speed.
    """
    if not np.isfinite(bias) or abs(bias)>10:raise ValueError('Invalid bias')
    p,w=release(Q,rpm,fertilizer)
    rho=CFG['density_kg_m3'][CFG['materials'].index(fertilizer)]
    out=propagate(p,height,speed,rho,wind,eta)
    w*=np.exp(bias*np.sign(out[:,1]))
    result=np.column_stack([out[:,:2],w/w.sum()])
    return np.column_stack([result,out[:,4]]) if with_time else result

def quant(x,w,levels):
    ix=np.argsort(x);u=w[ix]/w.sum()
    return np.interp(levels,np.cumsum(u)-.5*u,x[ix])

def stats(k):
    x,y,w=k.T
    q=quant(y,w,[.01,.05,.95,.99])
    return dict(width_m=q[2]-q[1],blur_m=(q[3]-q[2]+q[1]-q[0])/2,right_pct=100*w[y>0].sum(),centroid_m=y@w,advance_m=x@w)
