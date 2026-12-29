"""Retain a share of measured weight during high downward speed. Offline physics only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,shutil,subprocess
import numpy as np
from fit83 import check,read
def setup(arm,orig):
    d=Path(arm)
    if not d.exists():shutil.copytree(orig,d,symlinks=True)
    s=Path(orig,'observe81.py').read_text()
    a="    a='        damping_weight = 1.0'"
    assert s.count(a)==1
    s=s.replace(a,"""    a='                ramp_dn = min(1.0, self._phase_t / 0.6)'
    assert s.count(a)==1
    s=s.replace(a,a+'''
                if self._is_loaded:
                    g90=self.audit81
                    tick90=int((self._t_s+1.e-7)*10)
                    if getattr(g90,'last90',None)!=tick90:
                        g90.last90=tick90
                        ratio90=max(0.,min(1.,self._last_tension_N/(9.81*self._m_payload_kg)))
                        moving90=max(0.,min(1.,(-float(uav_vel[2])-.25)/.55))
                        keep90=min(.75,ratio90*.85)*moving90
                        prior90=getattr(g90,'retain90',0.)
                        g90.retain90=max(prior90-.15,min(prior90+.20,keep90))
                    if ramp_dn>1.-g90.retain90:
                        if not hasattr(g90,'edits90'):g90.edits90=[]
                        if not g90.edits90 or tick90>g90.edits90[-1][0]:
                            g90.edits90.append([tick90,self._t_s,ramp_dn,g90.retain90,self._last_tension_N/9.81,float(uav_vel[2])])
                        ramp_dn=1.-g90.retain90''')
"""+a)
    (d/'observe81.py').write_text(s)
    s=Path(orig,'verify87.py' if orig=='basehi88' else 'verify85.py').read_text()
    a='judge85=judge,world=';assert s.count(a)==1
    (d/'verify90.py').write_text(s.replace(a,"soft=getattr(meter,'edits90',[]),"+a))
def go(job):
    i,arm=job
    p=Path('soft90runs')/(i+'_'+arm+'.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',arm+'/verify90.py',i,arm,'00','soft90runs'],check=True)
    r=read(p);check(r)
    b=Path('control')/(i+'_keep.json') if arm=='soft90' else Path('stress88runs')/(i+'_basehi88.json')
    old=read(b)
    assert r['spec']==old['spec'] and r['initial_hash']==old['initial_hash'] and r['records'][:2]==old['records'][:2]
    x=np.load(p.with_suffix('.npz'))['rows'];y=np.load(b.with_suffix('.npz'))['rows']
    if not r['soft']:assert np.array_equal(x,y)
    else:
        t=r['soft'][0][1]
        j=np.searchsorted(y[:,0],t-1.e-6)
        assert y[j,1]==5 and np.array_equal(x[:j+1],y[:j+1])
    return i,arm,len(r['soft']),r['metrics']['failure'],r['judge85']['accepted']
if __name__=='__main__':
    jobs=[]
    for arm,orig in [('soft90','run'),('high90','basehi88')]:
        setup(arm,orig)
        jobs.extend((q['case'],arm) for q in read('../choices.json') if q['host']==int(sys.argv[1]))
    assert len(jobs)==18
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:res=list(pool.map(go,jobs))
    print('checked',len(res),'modified',sum(bool(q[2])for q in res),'failures',[q for q in res if not q[-1]])
