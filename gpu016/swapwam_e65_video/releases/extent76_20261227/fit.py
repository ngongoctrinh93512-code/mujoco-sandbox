import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
import sys,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'E73/residual'))
from residual import data,U,soc,H,eq
from gauge import Gauge
TRAIN=['2026-12-07','2026-12-22']
def impulse(t,w,tau,threshold):
    dt=np.diff(t)
    u=np.maximum(0,3.6*np.diff(w)/dt-threshold)
    # Exact recursion with nonuniform intervals, split to avoid exponential overflow.
    z=np.zeros_like(t)
    for i in range(0,len(dt),1500):
        sl=slice(i,i+1500)
        f=np.exp(np.cumsum(dt[sl])/tau)
        z[i+1:i+1+len(f)]=(z[i]+np.cumsum(-np.expm1(-dt[sl]/tau)*u[sl]*f))/f
    return z
def read(s0,t,w,spec):
    q=impulse(t,w,spec['tau'],spec['threshold'])
    v=np.maximum.accumulate(w+q*spec['alpha'])
    return np.maximum(0,soc(U(s0)-v))
def loss(samples,a):
    out=[]
    for w,x,s in samples:
        y=np.maximum.accumulate(w+a*x)
        u=(y-s)[::100]
        out.append(sum(np.mean((np.diff(u[::k]))**2) for k in (1,3))*.5)
    return np.mean(out)
def train():
    assert H(D/'protocol.md')==(D/'protocol.sha').read_text().split()[0]
    days={k:[] for k in TRAIN}
    for i,t,m,s,v,z,wh,w,h,d in data():
        if i.day in days:days[i.day].append((t,w,U(s[0])-U(s)))
    assert list(map(len,days.values()))==[54,47]
    cv=[]
    def sample(k,tau,b):
        return [(w,impulse(t,w,tau,b),s) for t,w,s in days[k]]
    def fit(a):return float(minimize_scalar(lambda v:loss(a,v),bounds=(0.,3.),method='bounded').x)
    for tau in [1,3,8,15,30]:
        for b in (0,6,10):
            x,y=[sample(k,tau,b) for k in TRAIN]
            g,h=fit(x),fit(y)
            cv.append(dict(tau=tau,threshold=b,a7=g,a22=h,mean=(loss(x,h)+loss(y,g))*.5,base=(loss(x,0)+loss(y,0))*.5))
        print('tau',tau,'done',flush=True)
    v=min(cv,key=lambda i:i['mean'])
    tau,b=v['tau'],v['threshold']
    x,y=[sample(k,tau,b) for k in TRAIN]
    alpha=fit(x+y) if v['mean']<v['base'] else 0.
    pd.DataFrame(cv).to_csv(D/'cv.csv',index=False)
    info=dict(tau=tau,threshold=b,alpha=alpha)
    (D/'frozen.json').write_text(json.dumps(info,indent=2))
    print(v,info,flush=True)
if __name__=='__main__':train()
