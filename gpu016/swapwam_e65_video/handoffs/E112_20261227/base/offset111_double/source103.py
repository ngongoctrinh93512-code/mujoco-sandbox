"""Protect the approach while the hook is still swinging. Only an E100 private copy is changed."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,hashlib,shutil,subprocess
import numpy as np
from joint91 import roster
from audit93 import extract
from fit83 import check,read
P=Path('guard103_double')
def setup():
    if P.exists():
        assert (P/'source103.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('alt100_double',P,symlinks=True)
    for name in ('plant.py','verify91.py'):assert not (P/name).is_symlink()
    plant=P/'plant.py';src=plant.read_text()
    anchor='    s=observe81.patch(optics79.patch(s))'
    assert src.count(anchor)==1
    patch="""
    put('            z_target = (1.0 - blend) * z_corr + blend * z_hover_B','''            z_target = (1.0 - blend) * z_corr + blend * z_hover_B
            if not self.returning and not self._is_loaded and self.obs79.sights["B"].lock is not None and blend>0.:
                z_target+=margin103(self,hook_tip_pos-hook_top_pos,hook_tip_vel-hook_top_vel,0)*blend''')
    put('                target_pos = np.array([estimate_attach[0], estimate_attach[1], z_app], dtype=np.float64)','''                z_app+=margin103(self,swing_arm,swing_speed,1)
                target_pos = np.array([estimate_attach[0], estimate_attach[1], z_app], dtype=np.float64)''')
    engine.margin103=margin103
"""
    src=src.replace(anchor,anchor+patch)
    fun="""
def margin103(e,r,v,stage):
    t=e._t_s
    if not hasattr(e,'m103'):e.m103=0.;e.trace103=[];e.next103=0.
    if t+1e-7>=e.next103:
        amp=float(np.sqrt(r[:2]@r[:2]+(float(e._config.sling_length_m)/9.81)*(v[:2]@v[:2])))
        want=min(3.,max(0.,.6*(amp-5.)))
        e.m103=max(e.m103-.10,min(e.m103+.3,want))
        e.trace103.append([t,stage,amp,e.m103])
        e.next103=t+.1
    return e.m103
"""
    plant.write_text(src.replace('def install():',fun+'\ndef install():'))
    verify=P/'verify91.py';q=verify.read_text()
    assert q.count('a.update(seating=')==1
    verify.write_text(q.replace('a.update(seating=',"a.update(guard103=getattr(h.env.e,'trace103',[]),light103=h.env.e.light_clear,approach103=h.env.e.contact70,seating="))
    shutil.copyfile(__file__,P/'source103.py')
def one(i):
    p=Path('runs103')/(i+'_hold.json')
    b=Path('runs100')/(i+'_double.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'hold','00','runs103'],check=True)
    x,y=read(p),read(b);check(x);check(y)
    for k in ('spec','world','ref_A','initial_hash'):assert x[k]==y[k]
    tr=x['guard103']
    last=0.;ts=-1.
    for t,k,amp,val in tr:
        assert t-ts>=.09999 and 0<=val<=3. and abs(val-max(last-.1,min(last+.3,.6*max(0.,amp-5.),3.)))<1.e-6
        ts=t;last=val
    times=[r[0] for r in tr if r[-1]>0.]
    if not times:
        assert x['log']==y['log'] and x['metrics']==y['metrics']
    else:
        n=int(times[0]*4)
        assert x['log'][:n]==y['log'][:n]
    q=extract(p);q.update(trigger=len(times),peak_extra=max([0.]+[z[-1] for z in tr]))
    print('verified103',i,len(times),y['metrics']['failure'],x['metrics']['failure'],q['success'],round(q['wh'],2),flush=True)
    return q
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[i for i,late in roster(host)];assert len(tasks)==24
    if len(sys.argv)>2:
        good=next(i for i in tasks if read('runs100/'+i+'_double.json')['metrics']['finished'])
        bad=next(i for i in tasks if read('runs100/'+i+'_double.json')['metrics']['failure']=='approach_clearance')
        tasks=[bad,good]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:rows=list(pool.map(one,tasks))
    Path('audit103'+str(host)+('_test' if len(tasks)<24 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
