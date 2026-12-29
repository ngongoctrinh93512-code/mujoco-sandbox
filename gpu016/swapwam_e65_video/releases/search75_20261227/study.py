"""Third job, identical prior legs, process forks taken before any render."""
import os,sys,json,traceback,time
from pathlib import Path
import numpy as np
from fix_env import Shift
from test_fix import act
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
rid='R3389476488'
env=Shift(rid,home='A',first_wait=2.,orders=3,known=True,camera=False,capture=True)
modes=[('old','route'),('old','minus'),('right','known'),('right','minus'),('right','plus'),('right','static'),('right','dark'),('left','minus'),('left','plus'),('left','known')]
out=Path('out');out.mkdir()
def step():
    global o
    o,_,term,cut,_=env.step(act(o,'keep',{}));assert not cut
    return term
def trial(where,rule):
    name=where+'_'+rule;env.setting=(where,rule)
    for j in range(2500):
        if step():break
        if j%250==0:print(name,j,env.e._phase,round(env.e._t_s,2),flush=True)
    assert env.finished
    e=env.e;s=e.survey;m=env.book.metrics()
    data=dict(name=name,metrics=m,records=env.records,receipts=env.receipts,landing=env.landings,approaches=e.approaches,scene=e.scene75,light=e.light_clear,heavy=e.heavy70,touch=e.contact70,
     pos=e._data.xpos[e._bundle_body_id].tolist(),log=s.log if s else [],last=e._soc_pct,shift=e.shifts)
    np.savez_compressed(out/(name+'.npz'),flight=[r[:10] for r in env.steps],images=s.images if s else [])
    (out/(name+'.json')).write_text(json.dumps(data,default=lambda v:v.item(),allow_nan=False))
    print('END',name,m['failure'] or 'ok',m['delivered'],round(m['seconds'],2),round(e._soc_pct,2),e.scene75.get('confirm'),flush=True)
try:
    o,_=env.reset(seed=42)
    for i in range(2500):
        assert not step(),env.book.metrics()
        if env.pending and env.book.delivered==2:break
        if i%250==0:print('PRE',i,env.e._phase,env.e._t_s,flush=True)
    assert env.pending and env.book.delivered==2
    print('BRANCH',env.book.metrics(),flush=True)
    children=[]
    for where,rule in modes:
        while len(children)>=max(1,int(os.environ.get('N_WORKERS','10'))):
            pid,r=os.wait();children.remove(pid);assert r==0
        pid=os.fork()
        if not pid:
            try:trial(where,rule);env.close()
            except BaseException:
                traceback.print_exc();os._exit(1)
            os._exit(0)
        children.append(pid)
    codes=[os.waitpid(pid,0)[1] for pid in children]
    assert not any(codes),codes
    print('DONE',len(codes),flush=True)
finally:env.close()
