from pathlib import Path
import sys,numpy as np,json
from fit83 import read
from pilot83 import predict
from score83 import episode,ARMS
from batch83 import plan
import csv
train,test,expected=plan()
root=Path(sys.argv[1]);ref=Path('weights')
assert read(root/'rules83.json')==read(ref/'rules83.json')
assert read(root/'fit.json')['episodes']==read(ref/'fit.json')['episodes']
xx=[read(Path('learn')/(case+'_'+arm+'.json')) for case,arm,pol in expected]
jobs={r['case']:r for r in csv.DictReader(open('run/jobs.csv'))}
for r in xx:episode(r,jobs[r['case']],r['arm'][1:])
m=[]
if Path('test').exists():m=[read(Path('test')/(case+'_'+arm+'.json')) for case in test for arm in ARMS]
for k in ['meter','still','video']:
    a,b=[read(folder/(k+'.json')) for folder in (root,ref)]
    ds=[d for x in xx+m for d in x['decisions']]
    q=np.array([[predict(t,d['s'],d['z']) for d in ds] for t in (a,b)])
    err=float(np.abs(q[1]-q[0]).max())
    assert err<1.e-8 and np.array_equal(q[1].argmax(1),q[0].argmax(1))
    print('decision vectors',k,len(ds),'max Q error',err,flush=True)
x,y=[read(t) for t in ['cap_gpu016.json','cap_TG150-worker14.json']]
assert x['full'] and y['full'] and x['case']==y['case'] and all(abs(x[k]-y[k])<1.e-7 for k in ['wh','seconds','initial'])
assert x['config']['fraction']==1 and y['config']['fraction']==.85 and x['end']>y['end']>55
assert abs((x['initial']-x['end'])/.85-(y['initial']-y['end']))<1e-5
print('capacity test & train audit passed',flush=True)
