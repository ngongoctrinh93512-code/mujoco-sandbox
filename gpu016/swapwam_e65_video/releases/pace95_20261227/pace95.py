"""Test approach speed pacing in a private copy of E91. Only current position and old endpoint."""
from pathlib import Path
import json,os,sys,subprocess,shutil,csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from joint91 import roster
from fit83 import check,read
from audit93 import extract
def setup():
    p=Path('paced95')
    if p.exists():
        assert (p/'source95.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('joint91',p,symlinks=True)
    file=p/'trial81.py';s=file.read_text()
    tag="            if self.audit81.profile=='pace':"
    assert s.count(tag)==1
    s=s.replace(tag,'''            if self.audit81.profile=='guard84':
                gap95=float(np.linalg.norm(uav_pos[:2]-self._pad_A_pos[:2]))
                if gap95<225.:
                    excess95=float(uav_pos[2]-self._pad_A_pos[2])-float(self._config.sling_length_m)-3.
                    if excess95>1.:
                        cap95=max(3.5,v_dn*max(5.,gap95)/excess95)
                        if v_xy_ca>cap95:
                            new95=v_xy_ca-min(1.,(225.-gap95)/60.)*(v_xy_ca-cap95)
                            trace95=self.audit81.trace81
                            if not trace95 or self._t_s-trace95[-1][0]>=.09999:
                                trace95.append([self._t_s,gap95,excess95,v_xy_ca,new95])
                            v_xy_ca=new95
'''+tag)
    file.write_text(s)
    file=p/'verify91.py';s=file.read_text();tag='a.update(seating=';assert s.count(tag)==1
    file.write_text(s.replace(tag,'a.update(trace95=meter.trace81,seating='))
    shutil.copyfile(__file__,p/'source95.py')
def one(task):
    case,pol=task
    b=Path('combined91runs')/(case+'_joint.json') if pol=='00' else Path('frozen93runs')/(case+'_p11.json')
    a=Path('runs95')/(case+'_pace'+pol+'.json')
    if not a.exists():subprocess.run([sys.executable,'-Bu','paced95/verify91.py',case,'pace'+pol,pol,'runs95'],check=True)
    r=read(a);old=read(b)
    check(r);check(old)
    for k in ['spec','initial_hash']:assert r[k]==old[k]
    assert r['records'][:2]==old['records'][:2]
    x,y=[np.load(j.with_suffix('.npz'))['rows'] for j in [a,b]]
    q=extract(a);t=r['trace95'];q['throttle']=len(t)
    if not t:
        assert np.array_equal(x,y) and r['log']==old['log'] and r['metrics']==old['metrics']
    else:
        pre=x[x[:,0]<t[0][0]-1.e-6]
        assert len(pre)>5 and np.array_equal(pre,y[:len(pre)])
        assert all(0<=g<225 and 3.5-1.e-8<=z<v for _,g,h,v,z in t)
        q['start']=t[0][1];q['prefix']=len(pre)
    print('validated',case,pol,len(t),q['success'],round(q['wh'],3),flush=True)
    return q
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[(i,pol) for pol in ('00','11') for i,late in roster(host) if late or pol=='00']
    assert len(tasks)==33
    if len(sys.argv)>2:tasks=[tasks[0],tasks[-1]]
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:ls=list(pool.map(one,tasks))
    Path('audit95'+str(host)+('_test' if len(tasks)<3 else '')+'.json').write_text(json.dumps(ls,default=lambda x:x.item(),allow_nan=False))
    print('verified',len(ls),sum(i['success'] for i in ls),flush=True)
