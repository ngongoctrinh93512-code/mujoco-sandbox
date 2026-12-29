from pathlib import Path
import numpy as np,sys,json,csv
o=csv.writer(sys.stdout)
o.writerow(['case','d','sim_s','t20','t50pct','tlast20','soc20','z20','v20','settle','wh20'])
for p in sorted(Path('wide_results').glob('*.json')):
    v=json.loads(p.read_text())
    if not v['metrics']['finished']:continue
    a,b=v['records'][1:3]
    x=np.load(p.with_suffix('.npz'))['state']
    u=np.array(v['world']['B'])[:2]-v['world']['A'][:2];d=np.linalg.norm(u)
    t=x[:,0]-a[0]
    z=(a[5:7]-x[:,1:3])@(u/d)
    ts=[t[np.flatnonzero((t>=0)&(z>=k))[0]] for k in (20,d/2,d-20)]
    assert 0<ts[0]<ts[1]<ts[2]<b[0]-a[0]
    ix=np.flatnonzero((t>=0)&(z>=d-20))[0]
    st=np.load(p.with_suffix('.npz'))['phase']
    settle=x[np.flatnonzero(st=='SETTLE_RELEASE_A')[0],0]
    o.writerow([v['spec']['case'],d,b[0]-a[0],*np.round(ts,5),x[ix,7]-b[4],x[ix,3]-b[7],np.linalg.norm(x[ix,4:6]),b[0]-settle,b[8]-x[ix,8]])
