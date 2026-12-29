"""Branch before the second approach. Each alternative inherits the same process state via POSIX fork."""
from pathlib import Path
import os,json,sys,csv,hashlib,time,traceback
import numpy as np
from fix_env import Shift
from test_fix import act
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
rid=sys.argv[1]
home=json.loads(Path('homes.json').read_text())[rid]
assert home['home']=='A'
env=Shift(rid,home='A',first_wait=home['first_wait'],orders=3,known=True,camera=False,capture=True)
out=Path('../out')/rid;out.mkdir()
def roll():
    for _ in range(5000):
        global o
        a=act(o,'keep',{})
        o,_,term,cut,_=env.step(a)
        assert not cut
        if term:return
        yield env.e
def trial(tag,k):
    e=env.e
    assert e._lap_idx==2 and e._phase=='CRUISE_TO_B'
    e.probe_gains=k;e.probe=[]
    for e in roll():
        if e._is_loaded:break
    a=e.approaches[-1];assert a[0]==2 and len(e.probe)>0
    trace=np.asarray(e.probe)
    assert np.isfinite(trace).all()
    flags=e.contact70[2]
    data=dict(case=rid,tag=tag,gains=k,record=a,loaded=bool(e._is_loaded),failure=env.book.failure,
       seconds=env.book.seconds,wh=env.book.wh,contact=flags,first=trace[0,:18].tolist(),entry_time=a[1],
       hash=prefix)
    np.savez_compressed(out/(tag+'.npz'),curve=trace)
    (out/(tag+'.json')).write_text(json.dumps(data,default=lambda v:v.item(),allow_nan=False))
    print('RESULT',rid,tag,data['loaded'],round(a[5]-a[1],2),round(a[6],3),flush=True)
try:
    o,_=env.reset(seed=42)
    for e in roll():
        if e._lap_idx==2 and e._phase=='CRUISE_TO_B' and np.linalg.norm(e._get_uav_state()[0][:2]-e._pad_B_pos[:2])<15.:break
    assert e._lap_idx==2 and e._phase=='CRUISE_TO_B'
    prefix=hashlib.sha256(np.array([r[:10] for r in env.steps],float).tobytes()).hexdigest()
    print('BRANCH',rid,env.book.seconds,flush=True)
    for tag,k in [('ref',(10.,-1.8)),('gain',(14.,-1.8)),('minus',(10.,-5.4)),('plus',(10.,1.8))]:
        pid=os.fork()
        if not pid:
            try:trial(tag,k)
            except BaseException:
                traceback.print_exc();os._exit(1)
            os._exit(0)
        assert os.waitpid(pid,0)[1]==0
    print('DONE',rid,flush=True)
finally:env.close()

