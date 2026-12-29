"""A single prior probe at each held-out site. No destination score or local action statistics.
The actuator accepts 25 m only for a locked corridor with a small inferred obstacle profile.
The heights in this file are chosen from probe telemetry alone, then checked against the simulation catalogue separately.
"""
from sprint import *
import transport as tr
import regimes as rg
from scipy.special import softmax
def low(j):
    return X[j,16]>=.98 and X[j,11]>=32. and X[j,14]<=9. and X[j,9]/X[j,8]<1.45
def configuration(j,i):
    if i in C:return A21[C.index(i)].tolist()
    assert low(j) and 29<=i<=36
    v,kg=[(12.5,74),(12.5,78),(12.5,80),(12.5,82),(12.5,84),(12.5,86),(13.5,80),(13.5,82)][i-29]
    return [25.,v,float(kg)]
def model():
    tr.init(OUT/'full.npz')
    tr.Y=train_rows(False)[T]
    assert np.isfinite(tr.Y[...,0]).sum()==1176
    tr.visual={m:future(m) for m in VARS if m!='sensors'}
    tr.A=A21;rg.A=A21
    cond=tr.scenarios(tr.TT)
    kw=load(OUT/'stratified_15.json')['params']
    plans={};diagnostics={}
    for m in VARS:
        run=rg.runs(np.arange(14),cond,m,len(C))
        score,dyn=rg.policy(run,*kw,limit=len(C))
        plans[m]=[]
        for a,j in enumerate(J):
            block=slice(a*5,(a+1)*5)
            # First select the original robust energy class; consider higher speed
            # and nearby loads only within that class.
            old=load('code/terminal.json')[a*5]['proposals']
            x=next(row for row in old if row['mode']==m)
            base=x['initial']
            q=score[block].mean(0)
            d=dyn[block].mean(0)
            if base==21:
                options=[21,27]
            elif base==22:
                options=[22,28]
            elif base==19:
                options=[19,23]
            else:
                assert base==20
                options=[20,25]
            # Faster return only when its projected value is within the training equivalence band.
            # Protect a high-load long-haul flight against the nonlinear sag penalty.
            slow,fast=[C.index(i) for i in options]
            gain=q[fast]-q[slow]
            i=options[int(gain>=-2.0 and base!=21)]
            if low(j):
                # Downshift the flight profile only on well-observed low corridors.
                if base==19:i=29
                elif base==20:
                    i=36 if i==25 and X[j,1]>0 else 32
            h,v,mass=configuration(j,i)
            ref=C.index(i if i in C else (19 if i==29 else (25 if i==36 else 20)))
            for b in range(1,6):
                dr=dyn[a*5+b-1,ref,0]+.167*(h-A21[ref,0])
                plans[m].append(dict(site=S[j],b=b,initial=i,h=h,v=v,kg=mass,drop=float(dr)))
            diagnostics.setdefault(m,[]).append([S[j],base,i,float(gain),float(q[slow]),float(q[fast])])
    return plans,diagnostics
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    p,z=model()
    f=D/'probe.json'
    if f.exists():assert p==load(f)
    else:f.write_text(json.dumps(p))
    (D/'probe_diagnostics.json').write_text(json.dumps(z))
    for m in p:print(m,[(s,u,v,round(g,2)) for s,u,v,g,*_ in z[m]])

