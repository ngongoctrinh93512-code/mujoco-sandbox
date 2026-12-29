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
        self.head=Forecast(mode='5B_full' if mode=='latent_mean' else mode)
        if mode=='latent_mean':
            with np.load('cmdp_forecast/mean_train.npz') as z:self.fixed=dict(z)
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
        y=None if self.mode=='sensors' else (self.fixed[leg] if self.mode=="latent_mean" else query(self.mode,self.site,leg,idx,ego,a))
        gpu_s=time.perf_counter()-start
        grade=float(a[:,3].mean()*6/last)
        target=features(ego[None],np.array([left]),np.array([grade]),np.array([b]))[0]@self.coef
        # The predictor estimates top above bare DEM. The autopilot regulates
        # height above the radar return, which can already include canopy.
        mean,upper=self.head.predict(y,ego,a,power)
        steps=np.array([3.,5.,8.])
        active=steps*max(v,3.)<=left+4
        active[0]=True
        gap=max(0.,min(15.,z-dem-rad)) if lock else 0.
        # Forward reachability from the coarse profile, including climb lag.
        tx,tz=np.asarray(self.terrain).T
        future=np.interp(x+sign*np.minimum(left,steps*last),tx,tz)
        slope=(future-dem)/np.maximum(.1,np.minimum(left,steps*last))
        uphill=float(max(0.,slope.max()))
        downhill=float(max(0.,-slope.min()))
        uncertain_drop=loaded and (self.dz>120. and self.dz/d>.15)
        approach=left<max(24.,2.6*b)
        cur=self.h+2*int(loaded)
        # Do not double-count the radar surface or demand the full 8-second
        # lift instantly. Allow 0.75 m per later decision until the hazard.
        forecast_floor=upper[:,0]+15.55-cur-gap-.75*(steps-1.)
        req=float(max(forecast_floor[active]))
        if not loaded:
            # Uphill forewarning against a convex shoulder, including gaps
            # in the 11-knot coarse reference. Larger lookahead for long legs.
            rise=np.maximum(future-dem-3.4*steps,0.)
            buffer=float(np.clip(np.max(rise)/3.,0,7))
            req=max(req,buffer if buffer>0 else -1.5)
            if self.dz/d>.18:
                req=max(req,min(7.,uphill*11+max(0.,d/12.-55)*.18))
        if lock and rad<22. and not approach:req=max(req,dh+1.)
        if not lock:req=max(0.,req)
        # For downhill flight reserve descent authority before crossing 60 m.
        if loaded and downhill>.15 and lock and rad>cur+2.:
            req=max(-5.,float(max(upper[active,0]))+15.55-cur-max(0.,z-dem-cur))
        if loaded and not uncertain_drop and downhill>.20:req=max(req,-.5)
        if uncertain_drop and lock and downhill>.15 and rad>43.:
            # Recover descent authority while radar is still available.
            req=max(-9.,min(req,cur+1.-rad),float(max(upper[active,0]))+15.55-(z-dem)+dh)
        floor=clip(req,-9. if uncertain_drop else (-2. if loaded else -1.5),8.)
        if approach and (not loaded and uphill<.1 or loaded and not uncertain_drop):
            floor=max(0.,floor)
        cap=min(13.7,b+2.)
        if loaded and uncertain_drop and downhill>.12:
            cap=min(cap,max(4.,2.6/downhill))
            if lock and rad>45.:cap=min(cap,4.)
            if lock and rad>52.:cap=min(cap,3.)
        if loaded and not uncertain_drop:
            cap=min(cap,b)
            if trav<20.:cap=min(cap,b-1.)
            # Restrict high-frequency changes near lift-off and the braking corridor.
            if trav<25. or approach:floor=clip(floor,-.5,.5)
            floor=clip(floor,dh-.4,dh+.4)
        if loaded and self.dz/d>.32:cap=min(cap,b)
        if loaded and (sw>16. or ten>980.665 or upper[0,1]>=28.):cap=min(cap,max(5.,b-1.))
        if approach:cap=min(cap,np.sqrt(max(0.,left)*5.+25.))
        if lock and rad<21.:cap=min(cap,max(4.,last-1.))
        if not loaded and uphill>.22 and z-dem<cur+floor-2.:
            cap=min(cap,max(5.,3.7/uphill))
        vmax=clip(cap,last-1.,last+(.4 if loaded else 1.))
        vmin=min(vmax,max(4.,last-1.,b-1.))
        # Minimum-energy vertical target from the shield. Move up or down
        # within the per-second slew rate and allow a small tracking band.
        lo=clip(floor,dh-1.,dh+1.)
        hs=sorted({lo,clip(max(lo,0.),lo,min(lo+.5,dh+1.))})
        vv=sorted(set(clip(u,vmin,vmax) for u in (last-1,last,last+1,vmax)))
        cmd=np.array([(r,u) for r in hs for u in vv])
        acts=np.stack([canonical(d,x,self.terrain,loaded,mass,self.h+r,u) for r,u in cmd])
        m,hi=self.head.predict(y,ego,acts,power)
        feasible=(cmd[:,0]>=req-1.e-5)&((soc-15.)*20.>hi[:,2,2])
        if loaded:feasible&=hi[:,0,1]<28.
        lattice=((np.clip(np.rint(cmd[:,0]),-2,2)+2)*5+np.clip(np.rint(cmd[:,1]-b),-2,2)+2).astype(int)
        dt=last/cmd[:,1]
        cost=m[:,1,2]/5*dt*540/REF_WH
        q=target[lattice]-self.price*np.maximum(dt,cost)
        if feasible.any():j=int(np.argmax(np.where(feasible,q,-np.inf)))
        else:
            # Recovery: climb first. Reduce speed only under a local warning,
            # not each time the outer horizon is temporarily unreachable.
            j=int(np.argmin(cmd[:,1]) if loaded and upper[0,1]>28 else np.argmax(cmd[:,1]))
        r,u=map(float,cmd[j])
        assert abs(r-dh)<=1.00001 and abs(u-last)<=1.00001
        return (r,u),dict(t=t,loaded=loaded,mass=mass,remaining=left,bin=idx,clip_lag_m=trav-self.clips[leg][idx],
            soc=soc,rad=rad,locked=lock,vz=vz,vxy=v,grade=grade,sw=sw,ten=ten,power=power,
            dh=r,v=u,mean=m[j].tolist(),upper=hi[j].tolist(),required=float(req),dem_relative=z-dem,
            feasible=int(feasible.sum()),approach=approach,query_s=gpu_s,latency_s=time.perf_counter()-start)
