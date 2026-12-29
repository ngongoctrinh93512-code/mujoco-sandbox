import os
for key in ['VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,hashlib,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent;R=P.parents[1]
sys.path.insert(0,str(R/'v8/adaptive'))
import compare as c
e=c.ev
import numpy as np
W=[0,1,5,20,60]
N_WORKERS=int(os.getenv('N_WORKERS','10'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
with (R/'v6/shift/no_delivery.csv').open() as fp:
    z={float(a['seconds']):float(a['soc_before'])-float(a['soc_after']) for a in csv.DictReader(fp)}
assert len(z)==4
def topups(m):
    assert all((u==0 and n==0) or (u in z and n==1) for u,n in m['supply'][:,1:3])
    return np.array([charge+z.get(work,0.) for _,work,count,charge,*_ in m['supply']])
orig=e.transit
def trace(m,kg,d,h,soc,last,age,go,U,sc):
    out=orig(m,kg,d,h,soc,last,age,go,U,sc)
    acc[:]+=out[3]*fund[(U[4]*len(fund)).astype(int)]
    return out
e.transit=trace
def run(line,sc,tasks,s0,n,seed,policy):
    global acc,fund
    acc=np.full(n,float(s0));fund=topups(e.spec(line))
    x=e.bench(line,tasks,s0,sc,n,seed,policy)
    assert not x['unfinished'].any() and np.allclose(x['kg'],sum(r[0] for r in tasks))
    assert np.array_equal(x['flights'],len(tasks)-x['go']+x['fail']+x['retry'])
    assert np.allclose(x['cost'],x['seconds']+240*x['low'])
    x['total']=acc-x['charge']
    return x
def summary(x):
    return dict(**e.stats(x),total=x['total'].mean(),seconds=x['seconds'].mean(),pp_per_t=1000*x['total'].sum()/x['kg'].sum())
def save(f,r):
    with (P/f).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def grid(arg):
    l,s,b=arg
    cargo=e.read('train.json')[l]
    rows=[]
    for k in range(25,59):
        v=summary(run(l,s,cargo,100,4096,89407,(k,b)))
        rows.append(dict(line=l,scene=s,cut=k,beta=b,**v))
    print('grid done',l,s,b,flush=True)
    return rows
def makegrid():
    c.check()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        rows=[r for chunk in pool.map(grid,[(l,s,b) for l in c.LINES for s in c.SCENES for b in c.SLOPES]) for r in chunk]
    assert len(rows)==1224
    save('grid.csv',rows)
if __name__=='__main__':makegrid()
