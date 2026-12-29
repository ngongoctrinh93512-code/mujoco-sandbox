"""Diagnostic, no training. Run one isolated task and save action/observation digests."""
from target import digest
from shift69 import Shift69
from rules import act
from pack_rule import action
from pathlib import Path
from contract import audit
import sys,json,hashlib
case,method,mode=sys.argv[1:4]
assert mode in ('familiar','coarse')
known=mode=='familiar'
p=Path('runs',case+'_'+mode+'_'+method+'.json')
assert not p.exists()
t=Shift69(case,orders=4 if known else 6,known=known,view='no_render',event_order=4 if known else 0)
try:
    o,_=t.reset(seed=42 if known else 4298)
    log=[];g=hashlib.sha256()
    for i in range(10000):
        assert t.observation_space.contains(o)
        g.update(digest(o).encode())
        a=action(o) if method=='pack' else act(o,method)
        if o['mask'][8] or o['mask'][12]:log.append([i,g.hexdigest(),a,float(o['instruments'][6])])
        o,r,d,tr,info=t.step(a)
        if i%500==0:print(case,method,i,flush=True)
        assert not tr and not info
        if d:break
    report=t.audit();audit(report);report.update(arm=method,log=log)
    with p.open('x') as f:json.dump(report,f,default=lambda x:x.item())
    print('PASS',case,mode,method,report['metrics']['failure'] or 'ok',flush=True)
finally:t.close()

