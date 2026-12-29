"""Offline dispatch API, one route per call, one row per historical decision."""
import numpy as np
from evaluate import policy, spec, read
def decide(line, name, soc, lap, prev2, last, kg, elapsed):
    if line not in ("short","long") or name not in ("Q","Qsoc","Qfast","Qstrict","count","soc","reserve","bc","tuned"):
        raise ValueError("unknown route or strategy")
    x=[np.asarray(v,dtype=float) for v in (soc,lap,prev2,last,kg,elapsed)]
    if any(a.ndim!=1 or a.size==0 or a.shape!=x[0].shape for a in x):
        raise ValueError("expected equal nonempty vectors")
    s,n,p,l,w,t=x
    if not np.isfinite([s,n,w,t]).all() or not ((s>=0)&(s<=100)&(n>=1)&(n==np.floor(n))&(w>=0)&(t>=0)).all():
        raise ValueError("invalid charge, lap, payload or time")
    for a in (p,l):
        if np.isinf(a).any() or np.any(np.isnan(a)!=(n==1)) or np.any(np.abs(a)>100):
            raise ValueError("expected missing history only on first delivery")
    if name=="tuned":name="cut"+str(read('tuned.json')[line])
    return policy(spec(line),line,name,*x)
if __name__=="__main__":
    x=[[80,43],[1,4],[np.nan,14],[np.nan,15],[80,85],[120,470]]
    for k in ("Q","Qsoc","Qfast","Qstrict","count","soc","reserve","bc","tuned"):
        for line in ("short","long"):
            y=decide(line,k,*x)
            assert y.dtype==np.bool_ and y.shape==(2,)
    assert decide("short","Q",*x)[1] and not decide("short","tuned",*x)[1]
    for k,a in [("typo",x),("Q",[[np.nan,60]]+x[1:]),("Q",[[99]]+x[1:]),("Q",[x[0],[2,4]]+x[2:])]:
        try:decide("short",k,*a)
        except ValueError:continue
        raise AssertionError
    print("PASS 18 route/policy pairs and invalid inputs")
