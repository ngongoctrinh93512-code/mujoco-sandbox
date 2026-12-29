from pathlib import Path
import os,sys,json,shutil,numpy as np,subprocess
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
P=Path('echo105_double')
def setup():
    if P.exists():
        for name in ('run105.py','sensor104.py','echo105.py'):assert (P/name).read_bytes()==Path(name).read_bytes()
        return
    shutil.copytree('guard103_double',P,symlinks=True)
    for name in ('run105.py','sensor104.py','echo105.py'):shutil.copyfile(name,P/name)
    for name in ('plant.py','verify91.py'):assert not (P/name).is_symlink()
    file=P/'plant.py';s=file.read_text()
    a='        if before!=self.epoch:self.xy=env._get_uav_state()[0][:2].copy()'
    b='        dock.start(e,self.near,engine,self.first_wait,self.home)'
    assert s.count(a)==s.count(b)==1
    s=s.replace(a,a+'''
        if before!=self.epoch:
            self.range=self.echo105.read(env,self.xy,h,self.epoch)
            self.z=h-self.range if self.range is not None else None''')
    s=s.replace(b,b+'''
        from echo105 import Echo
        e._sense.echo105=Echo(self.case,self.home,seed)''')
    file.write_text(s)
    f=P/'verify91.py';s=f.read_text()
    assert s.count('a.update(guard103=')==1
    f.write_text(s.replace('a.update(guard103=','a.update(pings105=h.env.e._sense.echo105.stats,guard103='))
def one(i):
    p=Path('runs105')/(i+'_echo.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'echo','00','runs105'],check=True)
    x=read(p);y=read(Path('runs103')/(i+'_hold.json'))
    check(x);check(y)
    for k in ('spec','world','ref_A','initial_hash'):assert x[k]==y[k]
    assert x['records'][0]==y['records'][0]
    tr=np.array(x['pings105'])
    assert len(tr)>0 and np.all(np.diff(tr[:,0])==1) and 0<=np.min(tr[:,2])<=np.max(tr[:,2])<=5
    assert np.all((tr[:,6]>=.1)==(tr[:,4]>0)) and tr[:,6].max()<=59.3
    a=extract(p)
    a.update(samples=len(tr),history=sum(tr[:,2]>0),different=sum(tr[:,3]!=tr[:,4]),trigger=sum(tr[:,4]))
    print('validated',i,a['success'],a['failure'],a['samples'],a['history'],a['different'],round(a['wh'],2),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[i for i,late in roster(host)];assert len(tasks)==24
    if len(sys.argv)>2:
        tasks=[next(i for i in tasks if read('runs100/'+i+'_double.json')['metrics']['failure']==key) for key in ('approach_clearance','')]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:rows=list(pool.map(one,tasks))
    Path('audit105'+str(host)+('_test' if len(tasks)<24 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
