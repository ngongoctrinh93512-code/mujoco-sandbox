"""Private E91 branch testing vertical look-ahead on the historical route under sensor limits."""
from pathlib import Path
import json,os,sys,subprocess,shutil,csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from joint91 import roster
from fit83 import check,read
from audit93 import extract
def setup():
    p=Path('ahead96')
    if p.exists():
        assert (p/'source96.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('joint91',p,symlinks=True)
    file=p/'trial81.py';s=file.read_text()
    tag='            self._history_floor = z_hist'
    mark='    a=\'            self._ref_pos'
    assert s.count(mark)==1
    extra='''    ref96='            self._history_floor = z_hist'
    assert s.count(ref96)==1
    s=s.replace(ref96,"""            if known and u>.2 and observed_range>self._config.sling_length_m+8.5:
                z96=float(np.interp(descent_s+2.25*descent_v,self._loaded_s,self._loaded_z))
                z96+=self.align_z*np.clip(10.*(1.-u),0.,1.)
                floor96=max(z_target+2.,z_hist-6.)
                if max(z96,floor96)<z_hist-1.e-6:
                    new96=max(z96,floor96)
                    trace96=self.audit81.trace81
                    if not trace96 or self._t_s-trace96[-1][0]>=.09999:
                        trace96.append([self._t_s,observed_range,z_target,z_hist,new96])
                    z_hist=new96
"""+ref96)
'''
    s=s.replace(mark,extra+mark)
    file.write_text(s)
    file=p/'verify91.py';s=file.read_text();tag='a.update(seating=';assert s.count(tag)==1
    file.write_text(s.replace(tag,'a.update(trace96=meter.trace81,seating='))
    shutil.copyfile(__file__,p/'source96.py')
def one(task):
    case,pol=task
    b=Path('combined91runs')/(case+'_joint.json') if pol=='00' else Path('frozen93runs')/(case+'_p11.json')
    a=Path('runs96')/(case+'_lead'+pol+'.json')
    if not a.exists():subprocess.run([sys.executable,'-Bu','ahead96/verify91.py',case,'lead'+pol,pol,'runs96'],check=True)
    r=read(a);old=read(b)
    check(r);check(old)
    for k in ['spec','initial_hash']:assert r[k]==old[k]
    assert r['records'][:2]==old['records'][:2]
    x,y=[np.load(j.with_suffix('.npz'))['rows'] for j in [a,b]]
    q=extract(a);t=r['trace96'];q['throttle']=len(t)
    if not t:
        assert np.array_equal(x,y) and r['log']==old['log'] and r['metrics']==old['metrics']
    else:
        pre=x[x[:,0]<t[0][0]-1.e-6]
        assert len(pre)>5 and np.array_equal(pre,y[:len(pre)])
        assert all(g>24.79 and z>=h+2.-1.e-8 and 0<v-z<=6.000001 for _,g,h,v,z in t)
        q['start']=t[0][1];q['prefix']=len(pre)
    print('validated',case,pol,len(t),q['success'],round(q['wh'],3),flush=True)
    return q
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[(i,pol) for pol in ('00',) for i,late in roster(host) if late or pol=='00']
    assert len(tasks)==24
    if len(sys.argv)>2:tasks=[tasks[0],tasks[-1]]
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:ls=list(pool.map(one,tasks))
    Path('audit96'+str(host)+('_test' if len(tasks)<3 else '')+'.json').write_text(json.dumps(ls,default=lambda x:x.item(),allow_nan=False))
    print('verified',len(ls),sum(i['success'] for i in ls),flush=True)
