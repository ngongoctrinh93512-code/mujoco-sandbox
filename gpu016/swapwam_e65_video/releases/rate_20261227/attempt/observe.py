"""Same trailing 10 Hz detector for all branches. Event labels cannot generate a receipt."""
from pathlib import Path
import sys,json,os,csv
here=Path(__file__).resolve().parent
os.chdir(here.parent)
sys.path.insert(0,str(here.parent))
from anomaly.detector import Detector
import numpy as np
rows=[]
for arm in ['base','extra','quick','delay','fast']:
    folder=Path('rate/continuous') if arm=='base' else here/'recover/pilot'/arm
    x=np.load(folder/'R0731036316_archive_keep/trace.npz')['flight']
    dup=np.flatnonzero(np.diff(x[:,0])==0)
    assert np.array_equal(x[dup],x[dup+1])
    x=np.delete(x,dup,axis=0)
    times=np.arange(1,int(x[-1,0]*10)+1)*.1
    ii=np.searchsorted(x[:,0],times,side='right')-1
    assert min(ii)>=0 and min(times-x[ii,0])>=0 and max(times-x[ii,0])<=.101
    d=Detector();ev=[]
    for t,r in zip(times,x[ii]):ev.extend(d.step(t,*r[1:4],r[6],r[9]/9.81))
    local=[v for v in ev if v['kind']=='local']
    rows.append(dict(arm=arm,transport=sum(v['kind']=='transport' for v in ev),local=len(local),local_seconds=sum(v['end']-v['start'] for v in local),no_transfer_return=sum(v['kind']=='no_transfer_return' for v in ev)))
with open(here/'observer.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows)
