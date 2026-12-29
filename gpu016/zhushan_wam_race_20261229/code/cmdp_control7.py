"""Causal 1 Hz policy. No simulator, truth-label or pilot site table imports."""
import json,time
from pathlib import Path
import numpy as np
from cmdp_states import ego14,canonical,bin_for
from cmdp_actor import MOVES,features
from cmdp_vision import query
from cmdp_forecast import Forecast
from cmdp_finance import REF_WH
from cmdp_swing4 import Swing
from cmdp_value4 import ActionValue
from cmdp_adv7 import Advantage
from cmdp_forward5 import Forward
def clip(a,lo,hi):return min(hi,max(lo,a))

class Controller:
    def __init__(self,site,mode,d,dz,h,v,terrain):
        self.site=site;self.mode=mode;self.d=d;self.dz=dz;self.h=h;self.v=v;self.terrain=terrain
        self.clips=json.load(open('code/cmdp_frames.json'))[site]
        name='5B_full' if mode in ('latent_mean','5B_entry') else mode
        self.head=Forecast(mode=name)
        self.swing=Swing(name)
        self.value=ActionValue(name)
        self.forward=Forward(name)
        self.brake=True
        self.adv=Advantage(name)
        self.charge=self.value.charge_fraction(d)
        if mode=='5B_entry':self.clips={k:[0.] for k in self.clips}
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
        y=None if self.mode=='sensors' else (self.fixed[leg] if self.mode=="latent_mean" else query(self.head.mode,self.site,leg,idx,ego,a))
        gpu_s=time.perf_counter()-start
        grade=float(a[:,3].mean()*6/last)
        target=features(ego[None],np.array([left]),np.array([grade]),np.array([b]))[0]@self.coef
        # The predictor estimates top above bare DEM. The autopilot regulates
        # height above the radar return, which can already include canopy.
        mean,upper=self.head.predict(y,ego,a,power)
        prior_mean=mean.copy()
        mean,upper=self.swing.predict(ego,a,y,mean,upper)
        # Estimate support only at the incumbent command, before considering
        # alternatives. No action may win by moving outside the fit domain.
        forecast=self.forward.predict(ego,a,power,y)
        inside=bool(forecast['inside'][0])
        if inside:
            mean[:,0]=forecast['obstacle'][0]
            upper[:,0]=forecast['cap_obstacle'][0]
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
        uncertain_drop=loaded and (self.dz/d>.15)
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
        # Look ahead several seconds. Recede toward the floor where current
        # clearance supports it. Keep the existing uphill climb envelope.
        if not loaded and lock and not approach:
            future_top=float(max(mean[active,0]))
            lead=max(0.,future_top-float(mean[0,0]))
            reserve=float((z-dem)-max(upper[active,0])-15.55)
            if lead>1. and reserve<2.:
                req=max(req,dh+min(1.,lead/4.))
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
        # Conservative 3/5/8 s guard for in-domain low-altitude windows.
        # A shorter imminent hazard takes priority over the receding horizon.
        gap_alert=inside and not approach and bool(np.min(forecast['lower'][0,active])<3.)
        if gap_alert:
            if forecast['lower'][0,0]<3.:
                floor=max(floor,min(8.,dh+1.))
            else:
                floor=max(floor,dh)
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
        if uncertain_drop:
            if downhill>.12 or self.dz/d>.30:
                cap=min(cap,max(3.,2.0/max(.05,downhill,self.dz/d)))
            if lock and rad>cur+5.:cap=min(cap,4.)
            if lock and rad>cur+9.:cap=min(cap,3.)

        if loaded and (sw>16. or ten>980.665 or upper[0,1]>=28.):cap=min(cap,max(5.,b-1.))
        if approach:cap=min(cap,np.sqrt(max(0.,left)*5.+25.))
        if lock and rad<21.:cap=min(cap,max(4.,last-1.))
        if not loaded and uphill>.22 and z-dem<cur+floor-2.:
            cap=min(cap,max(5.,3.7/uphill))
        if loaded and mass<65. and trav<45.:
            cap=min(cap,b,4.5+.06*trav)

        if loaded and lock and left<max(40.,6*b):
            cap=min(cap,max(3.,left/8.))

        if uncertain_drop and self.dz/d>.30:
            if trav<60. or rad>43.:cap=min(cap,2.5)
        if uncertain_drop and left<55. and lock and rad>cur:
            cap=min(cap,2.25)

        if uncertain_drop and lock and left<80. and rad>cur and vz>-3.5:
            cap=min(cap,2.25)
            if rad>cur+3. and not gap_alert:
                floor=max(-13.,min(floor,dh-1.))
        # Braking corridor to reduce entry kinetic energy and pendulum
        # excitation. No new descent permission, respect all original caps.
        if self.brake and loaded and lock and not uncertain_drop:
            vlim=np.sqrt(3.**2+2.*.80*max(0.,left-10.))
            cap=min(cap,vlim)
        med=float(np.median([q[12] for q in history[-12:]]))
        if loaded and len(history)>=12 and med>=.95*980.665:cap=min(cap,last)
        vmax=clip(cap,last-1.,last+(.4 if loaded else 1.))
        vmin=min(vmax,max(4.,last-1.,b-1.))
        # Minimum-energy vertical target from the shield. Move up or down
        # within the per-second slew rate and allow a small tracking band.

        if uncertain_drop and self.dz/d>.30 and left>=45. and lock:
            # Keep radar authority on the downhill side. Retain a minimum
            # reference while the attached load is still close to lift-off.
            if trav<max(60.,6*b) and rad<50.:
                barrier=clip(float(np.max(upper[active,0]))+18.55,34.,40.)-cur
                floor=min(8.,max(floor,barrier))
            if rad<cur and vz<-1.:floor=min(8.,max(floor,dh+1.))
        lo=clip(floor,dh-1.,dh+1.)
        # Include the incumbent when feasible and a small extra lift. Reduced
        # vertical authority around loaded launch and settling limits sway.
        top=dh+(.4 if loaded and not uncertain_drop else 1.)
        hs=sorted({lo,clip(dh,lo,top),min(lo+.5,top)})
        if loaded and (trav<25. or approach):hs=[lo]
        if uncertain_drop and not approach and trav>=25. and downhill>.15:
            hs=sorted(set(hs+[min(8.,top)]))
            if lock and rad<cur+2. and vz < -1.:
                stop=min(8.,dh+min(1.,-vz*.4))
                hs=sorted({max(u,stop) for u in hs})
        hs=sorted({clip(u, -13.,8.) for u in hs})
        vv=sorted(set(clip(u,vmin,vmax) for u in (last-1,last,last+1,vmax)))
        cmd=np.array([(r,u) for r in hs for u in vv])
        acts=np.stack([canonical(d,x,self.terrain,loaded,mass,self.h+r,u) for r,u in cmd])
        m,hi=self.head.predict(y,ego,acts,power)
        m,hi=self.swing.predict(ego,acts,y,m,hi)
        aux=self.forward.predict(ego,acts,power,y)
        if inside:
            # One prediction model for every local action. Large Wh uncertainty
            # stays in the safety screen and does not inflate the point cost.
            m[:,:,0]=aux['obstacle'];hi[:,:,0]=aux['cap_obstacle']
            m[:,:,2]=aux['wh'];hi[:,:,2]=aux['cap_wh']
        # Individual command check, including the difference between its
        # own forward surface bound and the incumbent estimate.
        needed=np.maximum(req,np.max(hi[:,active,0]+15.55-cur-gap-.75*(steps[active]-1.),axis=1))
        if loaded and downhill>.15 and lock and rad>cur+2.:
            needed=np.maximum(req,np.max(hi[:,active,0],axis=1)+15.55-(z-dem)+dh)
        feasible=(cmd[:,0]>=needed-1.e-5)&((soc-15.)*20.>hi[:,2,2])
        if loaded:
            feasible&=np.max(hi[:,active,1],axis=1)<28.
            if ten>=980.665 or sw>16.:feasible&=cmd[:,1]<=last+1.e-6
        if inside and not approach:
            # Candidate-specific bound at the earliest reachable hazard.
            # Allow later height correction of up to 0.75 m per decision.
            low=aux['lower'][:,active]+.75*(steps[active]-1.)
            feasible&=np.min(low,axis=1)>=3.
        lattice=((np.clip(np.rint(cmd[:,0]),-2,2)+2)*5+np.clip(np.rint(cmd[:,1]-b),-2,2)+2).astype(int)
        dt=last/cmd[:,1]
        cost=m[:,1,2]/5*dt*540/REF_WH
        # Both offline value and local response are in marginal yuan per
        # nominal second. A hard action mask is never added to the return.
        effects,trust=self.value.evaluate(ego,a,prior_mean,cmd,prev)
        time_cost=(1.-self.charge)*effects[:,0]
        charge_cost=self.charge*effects[:,1]*540/REF_WH
        model_delta=-(time_cost+charge_cost)*self.price/5.
        original=target[lattice]-self.price*np.maximum(dt,cost)
        q=trust*model_delta+(1.-trust)*(original-original.mean())
        # Paired differences in swing and tension did not generalize better
        # than zero-change. Keep them diagnostic only, use the peak shield.
        # Learn from paired HOLD interventions. Clip the trust region to
        # trained support; hard masks and emergency recovery keep priority.
        human=(bool(loaded),trav/d,d,self.dz,v,vz)
        improved,gate=self.adv.score(ego,a,power,y,cmd,prev,human,self.charge,self.price)
        # Single-axis branches don't identify effects on simultaneous changes.
        # Keep the original chooser whenever a combination may win.
        if not lock or dh<-9. or last<3. or approach or gap_alert or np.any(
            np.all(np.abs(cmd[feasible]-prev)>1.e-5,axis=1)):gate=0.
        q=(1.-gate)*q+gate*improved
        if feasible.any():j=int(np.argmax(np.where(feasible,q,-np.inf)))
        else:
            # Recovery: climb first. Reduce speed only under a local warning,
            # not each time the outer horizon is temporarily unreachable.
            slow=loaded and (upper[0,1]>=28. or ten>=980.665 or sw>16.)
            # When the entire height set lies below the estimated floor,
            # prioritize recovering vertical authority under the rate limit.
            if gap_alert or np.all(cmd[:,0]<needed-1.e-5):
                j=int(np.lexsort((cmd[:,1] if slow else -cmd[:,1],-cmd[:,0]))[0])
            else:
                j=int(np.lexsort((-cmd[:,0] if not loaded else abs(cmd[:,0]-dh),
                                  cmd[:,1] if slow else -cmd[:,1]))[0])
        r,u=map(float,cmd[j])
        assert abs(r-dh)<=1.00001 and abs(u-last)<=1.00001
        return (r,u),dict(t=t,loaded=loaded,mass=mass,remaining=left,bin=idx,clip_lag_m=trav-self.clips[leg][idx],
            soc=soc,rad=rad,locked=lock,vz=vz,vxy=v,grade=grade,sw=sw,ten=ten,power=power,
            dh=r,v=u,mean=m[j].tolist(),upper=hi[j].tolist(),required=float(needed[j]),dem_relative=z-dem,
            response=effects[j].tolist(),n_actions=len(cmd),weight=trust,charge=self.charge,adv_yuan=float(model_delta[j]),
            in_domain=inside,similarity=float(forecast['support'][0]),gap_alert=gap_alert,
            gap_next=aux['gap'][j].tolist(),lower_next=aux['lower'][j].tolist(),
            median12=med,gate7=gate,feasible=int(feasible.sum()),approach=approach,query_s=gpu_s,latency_s=time.perf_counter()-start)
