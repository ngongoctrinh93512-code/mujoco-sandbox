from pathlib import Path
import os,sys,json,shutil,numpy as np,subprocess
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
P=Path('restore109_double')
moves=read(Path('shift109.json'))
def setup():
    if P.exists():
        assert (P/'restore109.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('plane107_double',P,symlinks=True)
    f=P/'inputs100.json'
    orig=read(f)
    for i,v in moves.items():
        assert orig[i]['delta']==0 and not orig[i]['nav']
        orig[i]['delta']=v
    # replace the isolated copy, never write through a shared symlink
    f.unlink()
    f.write_text(json.dumps(orig,allow_nan=False))
    shutil.copyfile(__file__,P/'restore109.py')
def verify(x,y):
    check(x);check(y)
    i=x['case']
    assert x['spec']==y['spec'] and x['world']['A']==y['world']['A'] and x['world']['B'][:2]==y['world']['B'][:2]
    assert abs(x['world']['B'][2]-y['world']['B'][2]-moves[i])<.00001
    assert x['ref_A']==y['ref_A'] and all((m==n if j!=7 else abs(m-n)<=1.01e-6) for j,(m,n) in enumerate(zip(x['records'][0],y['records'][0]))) and len(x['records'][0])==len(y['records'][0])==9
    tr=x['plane107'];ps=x['pings105'];i=x['case']
    assert [a[0] for a in tr]==[p[0] for p in ps if p[1]]
    if tr:
        for slot,r,w,z,h,d in tr:
            u=np.clip((8.-r)/5.,0.,1.)
            assert abs(w-u*u*(3.-2.*u))<1.e-8 and (h is None)==(w==0.)
            assert abs(d-((1.-w)*z+w*(h or 0.)))<1.e-8 and abs(ps[slot][5]-d)<.00001

    dwell=0;prev=0.
    for t,sec,k,known,obs,gate,h,dc,value in x['rise106']:
        assert known==ps[k][4]
        if known:assert abs(obs-ps[k][6])<.00001
        dwell=dwell+1 if known and obs<gate and h>=-.5 else 0
        assert dc==dwell and prev<=value<=min(prev+.30001,6.)
        if value>prev:assert dc>=4
        prev=value
    return prev,sum(a[2]>0 for a in tr)
def one(i):
    p=Path('runs109')/(i+'_restore.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'restore','00','runs109'],check=True)
    x=read(p);y=read(Path('runs107')/(i+'_plane.json'))
    prev,n=verify(x,y)
    a=extract(p);a.update(rise=prev,blended=n)
    print('validated',i,y['metrics']['failure'],a['success'],a['failure'],round(prev,3),n,round(a['wh'],2),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[i for i,late in roster(host) if i in moves];assert 1<=len(tasks)<=8
    if len(sys.argv)>2:tasks=[tasks[0]]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:rows=list(pool.map(one,tasks))
    Path('audit109'+str(host)+('_test' if len(sys.argv)>2 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
