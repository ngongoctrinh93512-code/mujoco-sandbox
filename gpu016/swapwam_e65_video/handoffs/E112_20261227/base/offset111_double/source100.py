"""Sensitivity to terrain and navigation priors; preserve E91 for each baseline."""
import os,sys,shutil,subprocess,json,hashlib
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
def setup(arm):
    p=Path('alt100_'+arm)
    if p.exists():
        assert (p/'source100.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('joint91',p,symlinks=True)
    file=p/'plant.py';s=file.read_text()
    for f in ('surface100.py','inputs100.json'):shutil.copyfile(f,p/f)
    key="        self.d=p['d'];self.dh=p['dh'];self.start_soc=self.soc79"
    world="        self.world79={n:np.array(meta.pop('real_'+n),float) for n in 'AB'}"
    assert s.count(key)==s.count(world)==1
    s=s.replace(world,'')
    file.write_text(s.replace(key,"        from surface100 import apply\n        apply(out,meta,self.case,p)\n"+world+"\n"+key))
    s=file.read_text()
    key='        dock.start(e,self.near,engine,self.first_wait,self.home)'
    assert s.count(key)==1
    file.write_text(s.replace(key,"""        z100=np.load(self.dir/'z_grid.npy')
        m100=e._model
        v100=m100.hfield_data.reshape(z100.shape)*m100.hfield_size[0,2]
        assert np.max(abs(z100-v100))<.0001,(self.case,z100.min(),z100.max(),np.max(abs(z100-v100)))
"""+key))
    shutil.copyfile(__file__,p/'source100.py')
def run(job):
    i,arm=job
    p=Path('runs100')/(i+'_'+arm+'.json')
    b=Path('combined91runs')/(i+'_joint.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu','alt100_'+arm+'/verify91.py',i,arm,'00','runs100'],check=True)
    r,base=read(p),read(b);check(r);check(base)
    item=read('inputs100.json')[i]
    shift=item['delta'] if arm!='nav' else 0.
    nav=bool(item['nav']) and arm!='surface'
    u,v=r['records'][0],base['records'][0]
    assert r['spec']==base['spec'] and u[:7]==v[:7] and u[8:]==v[8:] and abs(u[7]-v[7])<1e-5
    assert r['world']['A']==base['world']['A'] and r['world']['B'][:2]==base['world']['B'][:2]
    assert abs(r['world']['B'][2]-base['world']['B'][2]-shift)<.0001
    if not nav and not shift:
        x,y=[np.load(f.with_suffix('.npz'))['rows'] for f in (p,b)]
        assert np.array_equal(x,y) and r['log']==base['log'] and r['metrics']==base['metrics']
    a=extract(p);a.update(shift=shift,nav=nav)
    print('validated',i,arm,round(shift,3),nav,a['success'],round(a['wh'],3),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);tasks=[i for i,late in roster(host)]
    arms=['surface','double','nav']
    for arm in arms:setup(arm)
    jobs=[(i,k) for k in arms for i in tasks];assert len(jobs)==72
    if len(sys.argv)>2:
        items=read('inputs100.json')
        target=min([i for i in tasks if items[i]['nav']],key=lambda i:items[i]['delta'])
        fallback=next(i for i in tasks if not items[i]['delta'])
        jobs=[(target,k) for k in arms]+[(fallback,'double')]
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:rows=list(pool.map(run,jobs))
    Path('audit100'+str(host)+('_test' if len(jobs)<72 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
