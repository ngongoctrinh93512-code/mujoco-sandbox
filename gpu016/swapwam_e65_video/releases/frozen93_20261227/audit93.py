"""Independent solver and motion audit. Reads completed trajectory files only."""
import json,sys,hashlib,csv
from pathlib import Path
import numpy as np
from release87 import test_row
from impulse88 import inspect
from trace89 import pulse
from timegate87 import audit
from fit83 import check,read,pair
from branch86 import branch86
from itertools import combinations
def extract(p):
    a=read(p); m=a['metrics']; x=np.load(p.with_suffix('.npz'))['rows']
    r=test_row(p); q=audit(p)
    assert q['sha']==r['sha'] and r['finished']==m['finished']==q['success']==r['valid']
    phys=hashlib.sha256(x.tobytes()).hexdigest()
    q.update(phys=phys,score=check(a),release=r,slack=a.get('slack',0.),trim=max([v[5] for v in a.get('seating',[])]+[0.]))
    if m['finished']:
        w=inspect(p)
        assert q['detected']==1 and abs(w['peak']-q['peak'])<1e-6
        t=pulse(p)
        q.update(mean100=w['maxavg_100'],mean20=w['maxavg_20'],ms_gt10=w['ms_gt10'],near=t['trace'])
        assert r['low_s']>=2. and r['dwell']>=8.8 and r['last2s_max_kg']<32.
    return q
def main(host):
    ids=[z['case'] for z in read('../choices.json') if z['host']==host]
    assert len(ids)==9
    output=[]
    for i in ids:
        ref=Path('combined91runs')/(i+'_joint.json')
        base=read(ref);output.append(extract(ref))
        g={};q={}
        for k in ['video','p10','p11','p12','p13','p14']:
            p=Path('frozen93runs')/(i+'_'+k+'.json')
            r=read(p);check(r)
            assert r['spec']==base['spec'] and r['initial_hash']==base['initial_hash'] and r['records'][:2]==base['records'][:2]
            assert pair(r,base)==r['decisions'][0]['step']
            g[k]=r;q[k]=extract(p)
            output.append(q[k])
        for j,k in combinations(['p10','p11','p12','p13','p14'],2):branch86(g[j],g[k])
        selected='p'+q['video']['moves']
        assert pair(g['video'],g[selected]) is None and q['video']['phys']==q[selected]['phys']
        assert all(g['video'][k]==g[selected][k] for k in ('metrics','decisions','judge85','log','receipts','landings','records'))
        print('verified',i,selected,flush=True)
    assert len(output)==63
    Path('audit93'+str(host)+'.json').write_text(json.dumps(output,allow_nan=False,default=lambda v:v.item()))
    print('audited',len(output),'failures',sum(not q['success'] for q in output), 'minimum samples',min(len(q['near']) for q in output if q['success']))
if __name__=='__main__':main(int(sys.argv[1]))
