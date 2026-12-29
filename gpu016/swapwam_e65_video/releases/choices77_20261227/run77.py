import os,json,sys,hashlib,numpy as np
from pathlib import Path
from shift77 import Shift77
from fair71 import choose
from benchmark70 import trace
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def cases():
 for rope in (16.3,12.):
    for kg in (92.44,70.70):
        for controller in ('minus','plus'):
            for pace in (4.5,6.,3.):
                for shaping in (False,True):
                    yield dict(where='right',controller=controller,pace=pace,rope=rope,kg=kg,shaping=shaping)
def run(i,c,folder):
 out=folder/('%02d.json'%i)
 assert not out.exists()
 e=Shift77(**c)
 try:
    a=trace(e,lambda o:choose(o,'keep'),4298)
    z=e.e;q=z.survey
    a['score']=e.report75(a)
    a['raw']=dict(light=z.light_clear,heavy=z.heavy70,approaches=z.approaches,stop=z._soc_pct,visual=q.log,frames=[hashlib.sha256(x.tobytes()).hexdigest() for x in q.images],delay=len(q.delay) if hasattr(q,'delay') else None)
    with out.open('x') as f:json.dump(a,f,default=lambda x:x.item(),allow_nan=False)
    m=a['metrics'];print('DONE',i,m['failure'] or 'ok',round(m['seconds'],3),round(m['wh'],3),flush=True)
 finally:e.close()
if __name__=='__main__':
 i=int(sys.argv[1]);run(i,list(cases())[i],Path('out'))
