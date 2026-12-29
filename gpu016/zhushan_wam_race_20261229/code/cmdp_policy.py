"""Causal 1 Hz policy. No simulator, truth-label or pilot site table imports."""
import json,time
from pathlib import Path
import numpy as np
from cmdp_states import ego14,canonical,bin_for
from cmdp_actor import MOVES,features
from cmdp_vision import query
from cmdp_forecast import Forecast
from cmdp_finance import REF_WH
def clip(a,lo,hi):return min(hi,max(lo,a))

class Controller:
    def __init__(self,site,mode,d,dz,h,v,terrain):
        self.site=site;self.mode=mode;self.d=d;self.dz=dz;self.h=h;self.v=v;self.terrain=terrain
        self.clips=json.load(open('code/cmdp_frames.json'))[site]
        self.head=Forecast(mode=mode)
        if mode!='sensors':assert self.head.params['has_video_cal']
        with np.load('cmdp_forecast/actor.npz') as actor:self.coef=actor['coef'];self.price=float(actor['price'])
    def decide(self,history,loaded,mass,prev):
        start=time.perf_counter()
        row=history[-1];t,x,z,soc,vz,v,rad,lock,dem,roll,pitch,sw,ten,power=row
        dh,last=prev;d=self.d;sign=-1 if loaded else 1
        leg='back' if loaded else 'out';b=self.v if loaded else 13.7
        trav=clip(d-x if loaded else x,0.,d);left=d-trav
        idx=bin_for(self.clips[leg],trav)
        ego=ego14(row,dict(mass=mass,loaded=loaded,rad0=history[max(0,len(history)-161)][6],
            ten_std=np.std([history[max(0,len(history)-1-j*10)][12] for j in range(5)])))
        # A single forward call at the incumbent command. The local heads reuse
        # this embedding within the 1-second trust region only.
        a=canonical(d,x,self.terrain,loaded,mass,self.h+dh,last)
        y=None if self.mode=='sensors' else query(self.mode,self.site,leg,idx,ego,a)
        gpu_s=time.perf_counter()-start
        grade=float(a[:,3].mean()*6/last)
        target=features(ego[None],np.array([left]),np.array([grade]),np.array([b]))[0]@self.coef
        limits=(4.,min(13.7,b+2.))
        # Decelerate in the approach corridor. Preserve the stock terminal autopilot.
        approach=left<max(b*3.,28.)
        windrate=(rad-history[-21][6]) if len(history)>20 and history[-21][7] and lock else 0.
        alert=loaded and (ten>=980.665 or sw>17.)
        cap=limits[1]
        if approach:cap=min(cap,max(4.,(max(0,left)*4.+16.)**.5))
        if alert:cap=min(cap,max(4.,last-1.))
        if abs(grade)>.32 and grade>0:cap=min(cap,max(b-1.,3.5/grade))
        cap=clip(cap,last-1.,last+1.)
        vv=sorted(set(clip(u,4.,cap) for u in (last-1,last,last+1)))
        hh=sorted(set(clip(u,-2.,5.) for u in (dh-1,dh,dh+1)))
        cmd=np.array([(r,u) for r in hh for u in vv])
        acts=np.stack([canonical(d,x,self.terrain,loaded,mass,self.h+r,u) for r,u in cmd])
        m,hi=self.head.predict(y,ego,acts,power)
        # Constraint screening is separate from economic ranking. In approach
        # only evaluate horizons still in cruise, never assume an extra 8 s.
        horiz=np.array([3.,5.,8.])
        horizon=horiz[None,:]*cmd[:,1,None]<=left+1.
        horizon[:,0]=True
        obstacle=np.where(horizon,hi[:,:,0],-np.inf).max(1)
        swing=np.where(horizon,hi[:,:,1],-np.inf).max(1)
        # 12 m line + .55 m load attachment + 3 m minimum.
        needed=obstacle+15.55-self.h-2*int(loaded)
        if not lock or rad<20 or windrate< -2.:needed=np.maximum(needed,0.)
        if lock and rad+min(0.,windrate)*2<18:needed=np.maximum(needed,dh+1.)
        height_ok=cmd[:,0]>=needed
        sway_ok=(swing<28.) if loaded else np.ones(len(cmd),bool)
        energy_ok=(soc-15.)*20.>hi[:,2,2]
        feasible=height_ok&sway_ok&energy_ok
        lattice=((np.clip(np.rint(cmd[:,0]),-2,2)+2)*5+np.clip(np.rint(cmd[:,1]-b),-2,2)+2).astype(int)
        # Incremental charge-time opportunity cost at a common travel distance.
        dt=last/cmd[:,1]
        cost=m[:,1,2]/5*dt*540/REF_WH
        q=target[lattice]-self.price*np.maximum(dt,cost)
        if feasible.any():
            j=int(np.argmax(np.where(feasible,q,-np.inf)))
        else:
            # Explicit infeasibility log, no fabricated certificate or safety bonus.
            j=int(np.lexsort((cmd[:,1],-cmd[:,0]))[0] if not height_ok.any() else
                  np.lexsort((abs(cmd[:,0]-dh),cmd[:,1],~height_ok))[0])
        r,u=map(float,cmd[j])
        assert abs(r-dh)<=1.00001 and abs(u-last)<=1.00001
        return (r,u),dict(t=t,loaded=loaded,mass=mass,remaining=left,bin=idx,clip_lag_m=trav-self.clips[leg][idx],
            soc=soc,rad=rad,locked=lock,vz=vz,vxy=v,grade=grade,sw=sw,ten=ten,power=power,
            dh=r,v=u,mean=m[j].tolist(),upper=hi[j].tolist(),required=float(needed[j]),
            feasible=int(feasible.sum()),approach=approach,query_s=gpu_s,latency_s=time.perf_counter()-start)
