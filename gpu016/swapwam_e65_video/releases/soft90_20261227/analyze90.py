"""Post-run analysis, never accessed by control."""
from pathlib import Path
import sys,hashlib,json,csv
import numpy as np
from release87 import test_row
from impulse88 import inspect
from fit83 import check
def compare(p,mode,old):
    r=json.loads(p.read_text());v=test_row(p);q=inspect(p)
    v.update(ms_gt10=q['ms_gt10'],ms_gt5=q['ms_gt5'],mean100=q['maxavg_100'],mean20=q['maxavg_20'],peak_from_touch=q['time_from_touch'])
    v.update(mode=mode,score=check(r),wh=r['metrics']['wh'],seconds=r['metrics']['seconds'],edits=len(r.get('soft',[])),low=r['metrics']['low'])
    b=json.loads(old.read_text());x=np.load(p.with_suffix('.npz'))['rows'];y=np.load(old.with_suffix('.npz'))['rows']
    assert r['initial_hash']==b['initial_hash'] and r['spec']==b['spec']
    if not v['edits']:assert np.array_equal(x,y)
    else:
        i=np.searchsorted(y[:,0],r['soft'][0][1]-1e-6)
        assert y[i,1]==5 and np.array_equal(x[:i+1],y[:i+1])
    return v
rows=[]
for p in sorted(Path('soft90runs').glob('*.json')):
    i,arm=p.stem.split('_')
    m='keep' if arm=='soft90' else 'basehi88';folder='control' if arm=='soft90' else 'stress88runs'
    b=Path(folder)/(i+'_'+m+'.json')
    rows+=[compare(b,arm,b),compare(p,arm,b)]
assert len(rows)==36
with open('audit90'+sys.argv[1]+'.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),sum(v['valid'] for v in rows),sum(v['edits']>0 for v in rows))
