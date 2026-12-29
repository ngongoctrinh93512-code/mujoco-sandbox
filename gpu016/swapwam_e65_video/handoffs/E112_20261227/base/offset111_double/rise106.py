from pathlib import Path
import os,sys,json,shutil,numpy as np,subprocess
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
P=Path('rise106_double')
def setup():
    if P.exists():
        assert (P/'rise106.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('echo105_double',P,symlinks=True)
    for name in ('plant.py','verify91.py'):assert not (P/name).is_symlink()
    f=P/'plant.py';s=f.read_text()
    anchor='    scope={}'
    assert s.count(anchor)==1
    patch="""
    put('            vz_cap = min(v_up, 1.0 + 1.8 * min(1.0, self._phase_t / 1.0))','''            if not hasattr(self,'rise106'):
                self.rise106=0.;self.miss106=0.;self.tick106=-1;self.trace106=[]
            if self._sense.epoch!=self.tick106:
                self.tick106=self._sense.epoch
                below106=known and observed_range<h_in-.5
                ready106=float(uav_pos[2])>=z_lift-.50
                self.miss106=self.miss106+1 if below106 and ready106 else 0
                if self.miss106>=4:
                    needed106=max(0.,float(uav_pos[2])-z_lift+h_in+.25-observed_range)
                    self.rise106=min(6.,self.rise106+min(.30,max(0.,needed106-self.rise106)))
                self.trace106.append([self._t_s,self._phase_t,self.tick106,int(known),float(observed_range) if known else None,h_in-.5,float(uav_pos[2])-z_lift,self.miss106,self.rise106])
            if self._phase_t>=18.:
                self._failure_reason="lift_range_unconfirmed"
                truncated=True
                break
            z_lift+=self.rise106
            vz_cap = min(v_up, 1.0 + 1.8 * min(1.0, self._phase_t / 1.0))''')
    put('if pad_bundle_agl >= 5.0 and observed_range >= h_in - 0.5 and','if known and pad_bundle_agl >= 5.0 and observed_range >= h_in - 0.5 and')
"""
    f.write_text(s.replace(anchor,patch+anchor))
    f=P/'verify91.py';s=f.read_text();a='a.update(pings105='
    assert s.count(a)==1
    f.write_text(s.replace(a,"a.update(rise106=getattr(h.env.e,'trace106',[]),pings105="))
    shutil.copyfile(__file__,P/'rise106.py')
def one(i):
    p=Path('runs106')/(i+'_rise.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'rise','00','runs106'],check=True)
    x=read(p);y=read(Path('runs105')/(i+'_echo.json'))
    check(x);check(y)
    for k in ('spec','world','ref_A','initial_hash','guard103','approach103','light103'):assert x[k]==y[k],(i,k)
    assert x['records'][:2]==y['records'][:2]
    tr=x['rise106'];dwell=0;prev=0.;start=None
    for t,sec,k,known,obs,gate,h,d,value in tr:
        assert known==x['pings105'][k][4]
        if known:assert abs(obs-x['pings105'][k][6])<.00001
        dwell=dwell+1 if known and obs<gate and h>=-.5 else 0
        assert d==dwell and prev<=value<=min(prev+.30001,6.)
        if value>prev:assert d>=4
        if start is None and (not known or value>0):start=t
        prev=value
    if start is None and x['metrics']['failure']!='lift_range_unconfirmed':
        assert x['log']==y['log'] and x['metrics']==y['metrics']
    if start is not None:
        n=int(start*4)
        assert x['log'][:n]==y['log'][:n]
    a=extract(p);a.update(rise=prev,first=start,missing=sum(1 for r in tr if not r[3]))
    print('validated',i,y['metrics']['failure'],a['success'],a['failure'],round(prev,3),a['missing'],round(a['wh'],2),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[i for i,late in roster(host)];assert len(tasks)==24
    if len(sys.argv)>2:tasks=[tasks[0]]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:rows=list(pool.map(one,tasks))
    Path('audit106'+str(host)+('_test' if len(tasks)<24 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
