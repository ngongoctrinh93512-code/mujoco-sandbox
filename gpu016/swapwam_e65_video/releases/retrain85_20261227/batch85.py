"""E85 fresh exploration on the time prefix. No result of the last 18 jobs is used."""
import os,sys,csv,subprocess,json,hashlib,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from batch83 import plan
from fit83 import fit,save,read,check,pair
def jobs():
    ordered=[v['case'] for v in csv.DictReader(open('run/jobs.csv'))]
    assert len(ordered)==48
    old=plan()[0]
    rows=[]
    for j,i in enumerate(ordered[:30]):
        offset=old.index(i) if i in old else 20+(j//3)
        for a in range(5):
            code=str(a)+str((a+offset)%5)
            rows.append((i,'p'+code,code))
    assert len(set(rows))==150
    return rows
def setup():
    s=Path('run/drive83.py').read_text().replace('from bridge81 import Visual81','from env84 import Visual84').replace("Visual81(i,'base')","Visual84(i)")
    a="        tmp=path.with_suffix('.partial')"
    assert s.count(a)==1
    s=s.replace(a,'''        import numpy as np
        meter=h.env.e.audit81
        x=np.asarray(meter.rows,float).reshape(-1,30)
        assert np.isfinite(x).all()
        judge={'accepted':False,'changes':h.handoff_report(),'events':meter.trace}
        if m['finished']:
            assert [q[1] for q in a['records']]==['launch','hook','release','receipt','land']
            s=x[x[:,1]>=3]
            u=int(np.flatnonzero(s[:,24]==0)[0])
            assert u>151 and np.max(np.abs(np.diff(s[:,0])-.002))<1e-6
            b=s[u-151:u];q=s[(s[:,20]>0)&(s[:,24]==1)]
            touch=bool(len(q));v=abs(float(q[0,13])) if touch else None
            support=float(b[:,21].min()/9.81/meter.kg);tension=float(b[:,22].max()/9.81)
            accepted=touch and support>=.5 and tension<32 and all(b[:,20]>0)
            judge.update(accepted=bool(accepted),support=support,tension=tension,impact=v,peak=float(q[:,21].max()/9.81/meter.kg) if touch else None)
        a.update(judge85=judge)
        np.savez_compressed(path.with_suffix('.npz'),rows=x)
'''+a)
    Path('run/drive85.py').write_text(s)
def run():
    host=sys.argv[1]
    assert host in ('14','16')
    setup()
    items=[r for j,r in enumerate(jobs()) if (j//5)%2==int(host=='14')]
    random.Random(8501).shuffle(items)
    def go(row):
        p=Path('train85')/('_'.join(row[:2])+'.json')
        if p.exists():
            assert p.with_suffix('.npz').is_file()
            return 0
        return subprocess.call([sys.executable,'-Bu','run/drive85.py',*row,'train85'])
    print('start',host,len(items),flush=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:res=list(pool.map(go,items))
    print('rollouts',len(items),'errors',sum(bool(v) for v in res),flush=True)
    assert not any(res)
    ref={};runs=[]
    for i,a,c in items:
        q=read(Path('train85')/(i+'_'+a+'.json'))
        assert q['case']==i and q['arm']==a
        check(q);pair(ref.setdefault(i,q),q)
        assert q['metrics']['finished']==q['judge85']['accepted'],(i,a,'review delivery before fitting')
        runs.append(q)
    assert len(runs)==75 and len(ref)==15
    for kind in ['meter','still','video']:
        save(Path('half_'+kind+'.json'),fit(runs,kind))
    print('within-shard model sanity fit only',host,len(runs),flush=True)
if __name__=='__main__':run()
