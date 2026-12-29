"""Experimental speed cap on a familiar route. No load, solver state, surface, current-track or future label."""
import csv,math,json,sys,os,time,shutil,subprocess
from pathlib import Path
def limit(requested,remaining,height,down,z20,v20):
    if not all(math.isfinite(x) for x in (requested,remaining,height,down,z20,v20)) or down<=0:raise ValueError('invalid budget')
    if remaining>=180:return requested
    minimum=max(3.5,min(6.,v20))
    over=height-z20
    cap=max(minimum,(remaining-20.)*down/max(1.,over)) if over>0 else requested
    if remaining<20:cap=minimum
    blend=max(0.,min(1.,(180.-remaining)/30.))
    return requested-blend*max(0.,requested-cap)
def read_prior(p):
    old={r['rid']:(float(r['zL']),float(r['vxy20'])) for r in csv.DictReader(open(p)) if float(r['lead_s'])>0}
    assert len(old)==48
    return old
def setup():
    d=Path('cap85')
    if not d.exists():shutil.copytree('run',d,symlinks=True)
    shutil.copyfile(__file__,d/'budget85.py')
    shutil.copyfile('../L_priors.csv',d/'L_priors.csv')
    f=d/'plant.py';s=Path('run/plant.py').read_text()
    a='        e.set_live_params(v_cruise_ms=float(v))'
    assert s.count(a)==1 and s.count('self._spawn()')>=1
    s=s.replace('        self._spawn()',"""        from budget85 import read_prior
        self._anchor85=read_prior(P/'L_priors.csv')[self.case];self._edits85=[]
        self._spawn()""",1)
    s=s.replace(a,"""        if leg==1:
            from budget85 import limit
            cmd85=float(v)
            v=limit(cmd85,float(pos[0]),float(pos[2]-self.home[2]),float(self.params['loaded']['down']),*self._anchor85)
            if v<cmd85-1e-5:self._edits85.append([e._t_s,cmd85,v,float(pos[0]),float(pos[2]-self.home[2])])
"""+a)
    f.write_text(s)
    f=d/'verify85.py';f.write_text(Path('run/verify85.py').read_text().replace('a.update(judge85=judge,world=', 'a.update(edits=h.env._edits85,judge85=judge,world='))
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    assert limit(10.,185.,150.,4.,36.,4.8)==10. and limit(10.,100.,116.,4.,36.,4.8)==4.8
    setup()
    jobs=[r['case'] for r in json.load(open('../choices.json')) if r['host']==int(sys.argv[1])]
    assert len(jobs)==9
    while 'controls finished 18 errors 0' not in Path('control85.log').read_text():
        if 'controls finished ' in Path('control85.log').read_text():raise ValueError('control error')
        time.sleep(4)
    def go(i):
        if Path('budget',i+'_budget.json').exists():return 0
        return subprocess.call([sys.executable,'-Bu','cap85/verify85.py',i,'budget','00','budget'])
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:res=list(pool.map(go,jobs))
    print('budget',len(res),'errors',sum(bool(v) for v in res))
    assert not any(res)
