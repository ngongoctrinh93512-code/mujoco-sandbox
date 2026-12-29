"""Finish support for all five continuation actions after the common first action."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,json,sys,os,time,subprocess
from fit83 import check,pair
from batch85 import jobs
host=int(sys.argv[1])
read=lambda f:json.loads(f.read_text())
while 'controls finished 9 errors 0' not in Path('testing.log').read_text():
    if 'controls finished ' in Path('testing.log').read_text() or 'Traceback' in Path('testing.log').read_text():raise ValueError('first inspect test results')
    time.sleep(3)
base=[(i,a) for j,(i,a,c) in enumerate(jobs()) if (j//5)%2==int(host==14) and c[0]=='1']
test=[r['case'] for r in read(Path('../choices.json')) if r['host']==host]
assert len(base)==15 and len(test)==9 and not set(i for i,a in base)&set(test)
rows=[(i,'p1'+str(b),'1'+str(b),'reach86') for i,a in base for b in range(5) if str(b)!=a[-1]]
rows+=[(i,'p1'+str(b),'1'+str(b),'later86') for i in test for b in (2,4)]
assert len(rows)==78 and len(set(rows))==78
def go(row):
    i,a,c,out=row
    p=Path(out)/(i+'_'+a+'.json')
    if not p.exists():
        subprocess.run([sys.executable,'-Bu','run/verify85.py',*row],check=True)
    q=read(p);check(q);assert q['case']==i and q['arm']==a and q['judge85']['accepted']==q['metrics']['finished']
    if out=='reach86':ref=read(Path('train85')/(i+'_'+dict(base)[i]+'.json'))
    else:ref=read(Path('tested')/(i+'_full_video.json'))
    j=pair(ref,q)
    if q['decisions']:
        assert ''.join(str(e['a']) for e in q['decisions'])==c
        assert q['decisions'][1]['z']==ref['decisions'][1]['z'] and j==ref['decisions'][1]['step']
    else:assert not q['metrics']['finished'] and j is None
    return a
print('started',host,len(rows),flush=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:
    res=list(pool.map(go,rows))
print('verified',host,len(res),flush=True)
