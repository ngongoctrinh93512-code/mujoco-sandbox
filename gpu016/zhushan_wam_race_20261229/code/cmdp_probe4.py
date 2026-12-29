"""Out-of-route diagnostic. Replay v4 once, retain causal inputs, and query
auxiliary clearance heads on that identical recorded trajectory offline."""
import sys,json
import numpy as np
from pathlib import Path
from cmdp_states import canonical,ego14
D=Path('cmdp_probe4')
site='DIKOU_XIELONGGANG'
stem=site+'_5B_full.json'
def record():
    import cmdp_joint4 as base
    D.mkdir(exist_ok=True)
    base.OUT=D
    raw=json.loads((Path('cmdp_joint4')/stem).read_text())
    ref=iter([c for l in raw['legs'] for c in l['commands']])
    data=[]
    class Replay:
        def __init__(self,site,mode,d,dz,h,v,terrain):
            self.d=d;self.h=h;self.terrain=terrain
        def decide(self,history,loaded,mass,prev):
            row=history[-1]
            c=next(ref)
            assert c['t']==row[0] and c['loaded']==loaded and c['mass']==mass
            eg=ego14(row,dict(mass=mass,loaded=loaded,rad0=history[max(0,len(history)-161)][6],
                ten_std=np.std([history[max(0,len(history)-1-j*10)][12] for j in range(5)])))
            a=canonical(self.d,row[1],self.terrain,loaded,mass,self.h+prev[0],prev[1])
            data.append((row[0],eg,a,c['bin']))
            return (c['dh'],c['v']),c.copy()
    base.Controller=Replay
    assert not (D/stem).exists()
    base.execute((site,'5B_full'))
    repeated=json.loads((D/stem).read_text())
    for k in raw:
        if k!='wall':assert raw[k]==repeated[k],k
    assert next(ref,None) is None
    np.savez_compressed(D/'inputs.npz',**{k:np.array(z) for k,z in zip(['t','ego','a','bin'],zip(*data))})
    print('EXACT',len(data),flush=True)
def query():
    import cmdp_vision
    z=np.load(D/'inputs.npz')
    for mode in ['5B_full','M1_WAM_Full17f_full']:
        y=cmdp_vision.query_batch(mode,site,np.where(z['ego'][:,2]>.5,'back','out'),z['bin'],z['ego'],z['a'])
        np.savez_compressed(D/(mode+'.npz'),y=y)
        print(mode,y.shape,flush=True)
if __name__=='__main__':{'record':record,'query':query}[sys.argv[1]]()
