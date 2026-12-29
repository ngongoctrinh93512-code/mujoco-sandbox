"""Original speed for all 48 tasks, compare combined unloading logic to identical baseline."""
import os,csv,shutil,json,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fit83 import check,read
def setup():
    d=Path('joint91')
    if not d.exists():shutil.copytree('run',d,symlinks=True)
    for f in ('seat87.py','bias87.py'):shutil.copyfile(f,d/f)
    key="    a='        damping_weight = 1.0'"
    start="    s=guard84.patch(trial81.patch(s))"
    def block(orig):
        s=Path(orig,'observe81.py').read_text()
        assert s.count(start)==s.count(key)==1
        return s.split(start,1)[1].split(key,1)[0]
    raw=Path('run/observe81.py').read_text()
    assert raw.count(key)==1
    s=raw.replace(key,block('support87')+block('soft90')+block('long89')+key)
    (d/'observe81.py').write_text(s)
    old=Path('run/verify85.py').read_text();a='judge85=judge,world=';assert old.count(a)==1
    (d/'verify91.py').write_text(old.replace(a,"seating=h.env.e.seat87.log if hasattr(h.env.e,'seat87') else [],soft=getattr(meter,'edits90',[]),slack=getattr(meter,'slack',0.),"+a))
def roster(host):
    orders=list(csv.DictReader(open('run/jobs.csv')))
    existing={a['case']:int(a['host']) for a in read('../choices.json')}
    assert [a['case'] for a in orders[30:]]==list(existing)
    return [(i['case'],n>=30) for n,i in enumerate(orders) if existing.get(i['case'],16 if n%2==0 else 14)==host]
def run(i,late,arm):
    if late and arm=='keep':p=Path('control')/(i+'_keep.json')
    else:
        p=Path('combined91runs')/(i+'_'+arm+'.json')
        if not p.exists():subprocess.run([sys.executable,'-Bu','joint91/verify91.py' if arm=='joint' else 'run/verify85.py',i,arm,'00','combined91runs'],check=True)
    a=read(p);check(a);assert a['case']==i and a['arm']==arm
    return p
def compare(item):
    i,late=item
    b=run(i,late,'keep');p=run(i,late,'joint')
    a=read(p);old=read(b);x=np.load(p.with_suffix('.npz'))['rows'];y=np.load(b.with_suffix('.npz'))['rows']
    assert a['spec']==old['spec'] and a['initial_hash']==old['initial_hash'] and a['records'][:2]==old['records'][:2]
    if len(y) and (y[:,1]==4).any():
        n=int(np.where(y[:,1]==4)[0][0]);assert np.array_equal(x[:n+1],y[:n+1])
    else:
        assert np.array_equal(x,y) and a['metrics']==old['metrics']
    return i,old['metrics']['failure'],a['metrics']['failure'],a['judge85']['accepted'],a['slack']
if __name__=='__main__':
    setup();items=roster(int(sys.argv[1]));assert len(items)==24
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        results=list(pool.map(compare,items))
    print('joint',len(results),sum(r[3] for r in results),[r for r in results if r[1] or r[2] or not r[3]],flush=True)
