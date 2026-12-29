from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,hashlib,sys,json,subprocess
import numpy as np
from fit83 import check,read,pair
from branch86 import branch86
out=Path('frozen93runs')
def run(job):
    i,k=job
    arm='p1'+str(k) if k<5 else 'video'
    policy='1'+str(k) if k<5 else '../video86.json'
    p=out/(i+'_'+arm+'.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu','joint91/verify91.py',i,arm,policy,str(out)],check=True)
    r=read(p);check(r);b=read('combined91runs/'+i+'_joint.json')
    assert r['judge85']['accepted']==r['metrics']['finished']
    assert r['spec']==b['spec'] and r['initial_hash']==b['initial_hash'] and r['records'][:2]==b['records'][:2]
    assert pair(r,b)==r['decisions'][0]['step']
    if k<5:assert [a['a'] for a in r['decisions']]==[1,k]
    return r
if __name__=='__main__':
    ids=[r['case'] for r in read('../choices.json') if int(sys.argv[1])==r['host']]
    assert len(ids)==9
    todo=[(i,k)for k in [5,1,0,2,3,4] for i in ids]
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:rows=dict(zip(todo,pool.map(run,todo)))
    for i in ids:
        for j in range(5):
            for k in range(j):branch86(rows[i,j],rows[i,k])
        a=rows[i,5];assert a['decisions'][0]['a']==1
        j=a['decisions'][1]['a'];b=rows[i,j];assert pair(a,b) is None
        assert a['log']==b['log'] and a['metrics']==b['metrics'] and a['judge85']==b['judge85']
        def data(x):return np.load(out/(i+'_'+x+'.npz'))['rows']
        assert np.array_equal(data('video'),data('p1'+str(j)))
    print('verified',len(rows),'frozen',[rows[i,5]['decisions'][1]['a'] for i in ids],'failed',[(i,k) for (i,k),r in rows.items() if not r['metrics']['finished']],flush=True)
