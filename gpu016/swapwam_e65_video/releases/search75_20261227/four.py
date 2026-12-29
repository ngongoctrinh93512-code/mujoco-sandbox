"""Conditional replay of the fourth leg. Reinitialize displayed charge once. Never reuse this in policy scoring."""
import json,sys,numpy as np,os,time
from pathlib import Path
from fix_env import Shift
from test_fix import act
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
rid=sys.argv[1];folder=Path('../four')/rid;folder.mkdir()
obs=json.loads(Path('../four_inputs.json').read_text())[rid]
e=Shift(rid,orders=4,known=True,camera=False,home='A',first_wait=2.,capture=True)
def step():
    global o
    o,_,term,tr,_=e.step(act(o,'keep',{}));assert not tr
    return term
try:
    o,_=e.reset(seed=42)
    for i in range(4000):
        if i%400==0:print('PROGRESS',i,e.e._t_s,e.book.delivered,flush=True)
        assert not step()
        if e.pending and e.book.delivered==3:break
    assert e.pending and e.book.delivered==3 and e.mask()[8]
    a=e.e;p=a._propulsion;before=a._soc_pct
    assert before==p.soc_pct and abs(e.book.wh-p.energy_Wh)<1.e-7
    point=[a._t_s,float(before),obs[0],obs[1],e.book.wh]
    a._soc_pct=p.soc_pct=obs[1];p.soc=obs[1]/100.
    assert abs(e.book.wh-p.energy_Wh)<1.e-7
    o=e.observation()
    assert o['mask'][8] and abs(o['instruments'][6]-obs[1])<1.e-5
    for k in range(2000):
        if step():break
    assert e.finished
    result=dict(case=rid,seed=42,point=point,end=a._soc_pct,metrics=e.book.metrics(),records=e.records,receipts=e.receipts,landing=e.landings,contact=a.contact70,light=a.light_clear,heavy=a.heavy70)
    np.savez_compressed(folder/'trace.npz',flight=[r[:10] for r in e.steps])
    (folder/'result.json').write_text(json.dumps(result,default=lambda v:v.item(),allow_nan=False))
    print('DONE',rid,e.book.delivered,e.book.failure,a._soc_pct,flush=True)
finally:e.close()
