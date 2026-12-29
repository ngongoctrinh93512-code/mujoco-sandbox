"""Single first-load calibration. Never read the flight being scored."""
from pathlib import Path
import hashlib,json,sys,os
from guide78 import Guide,ARMS
from shift73 import Shift73
from fair71 import choose
from benchmark70 import trace
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
class Shift78(Shift73):
    def __init__(self,case,arm,hist,kg):
        self.arm=arm;self.hist=hist;self.k78=kg
        super().__init__(case,orders=1,view='no_render')
    def _planned_loads(self):return [self.k78]
    def _spawn(self):
        super()._spawn()
        self.e.g78=self.guide=Guide(self.arm,self.hist,True)
        self.e.cap78=self.caps['loaded']
        self.idx78=0
    def _commands(self):
        super()._commands()
        e=self.e;g=self.guide
        if e._is_loaded:
            if self.idx78%2==0:
                pos,_,vel,_=e._get_uav_state()
                g.observe(e._t_s,pos,vel)
            self.idx78+=1
        elif g.start is not None and not g.cancelled:g.cancel()
def run(case,arm,kg):
    out=Path('out')/(case+'_'+arm+'.json')
    assert not out.exists() and 5<=kg<=93.4
    hist=Path('history')/(case+'.json')
    donor=json.loads(hist.read_text())
    env=Shift78(case,arm,donor,kg)
    try:
        a=trace(env,lambda o:choose(o,'keep'),42)
        g=env.guide;x=env.e
        a.update(arm=arm,score=env.report73(a),kg78=kg,source=hashlib.sha256(hist.read_bytes()).hexdigest(),
            gate=g.gate,hook=g.start,cancelled=g.cancelled,obs=g.obs,refs=g.refs,
            heavy=x.heavy70,light=x.light_clear,approach=x.contact70,stop=x._soc_pct)
        with out.open('x') as f:json.dump(a,f,default=lambda z:z.item(),allow_nan=False)
        m=a['metrics'];print('DONE',case,arm,m['failure'] or 'ok',g.gate,round(m['seconds'],4),round(m['wh'],3),flush=True)
    finally:env.close()
if __name__=='__main__':run(sys.argv[1],sys.argv[2],float(sys.argv[3]))
