"""Read solved arrays. Split completion, force validation and confirmed receipt."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
from release87 import test_row
from fit83 import check
def read(p):return json.loads(p.read_bytes())
def audit(host):
    rows=[]
    for i in [v['case'] for v in read(Path('../choices.json')) if v['host']==host]:
        ref=Path('early87')/(i+'_ramp.json');q=read(ref);y=np.load(ref.with_suffix('.npz'))['rows'];s=np.where(y[:,1]==4)[0][0]
        for sign in ('lo','hi'):
            base=None
            for name in ('base','bias'):
                arm=name+sign+'88'
                p=Path('stress88runs')/(i+'_'+arm+'.json')
                r=read(p);x=np.load(p.with_suffix('.npz'))['rows']
                assert r['case']==i and r['arm']==arm
                assert q['spec']==r['spec'] and q['initial_hash']==r['initial_hash'] and q['records'][:2]==r['records'][:2]
                assert np.array_equal(y[:s+1],x[:s+1])
                a=test_row(p)
                a.update(score=check(r),wh=r['metrics']['wh'],seconds=r['metrics']['seconds'],same_pre=True,changed=False)
                if base is None:base=x
                else:
                    edits=[u for u in r['seating'] if u[5]>0]
                    a['changed']=not np.array_equal(base,x)
                    if not edits:assert not a['changed']
                    else:
                        n=np.searchsorted(x[:,0],edits[0][0]/10-1e-6)
                        assert np.array_equal(x[:n],base[:n])
                rows.append(a)
    assert len(rows)==36
    with open('stress88audit'+str(host)+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),'completed',sum(a['finished'] for a in rows),'activated',sum(a['triggered'] for a in rows),'invalid release',sum(a['released']!='' and not a['valid'] for a in rows))
if __name__=='__main__':audit(int(sys.argv[1]))
