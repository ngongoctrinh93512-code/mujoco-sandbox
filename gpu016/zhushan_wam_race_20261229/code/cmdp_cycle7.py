"""Causal receding-horizon integer dispatch, public completed-lap observations only.
V6 reserve is a lower bound. End-of-lap pricing and safety are separate."""
import math
import numpy as np
from scipy.special import ndtri
from cmdp_finance import rate
from cmdp_resource2 import scale,energy,inverse
from cmdp_retime6 import Aligned
from cmdp_landing7.landing import budget

def sag(q,soc):
    low=np.clip((55.-soc)/40.,0.,1.)
    return 1.+.06*low**1.3+.48*(np.maximum(q-80.,0.)/14.)**1.6*(1.+.65*low)
def load(q,soc):
    return ((54.9+q)/135.)**1.5*sag(q,soc)

def distribution(e0,dw,dt,start,lift,end,flown,retie,first,commands,sigma,legacy_wh,legacy_s,old):
    """Stage first, then residual correction from the action conditioned model.
    The 2.5% tails of a commanded load include no realized next-load data."""
    if not (0<e0<dw and start>lift>end and 0<flown<=115 and dt>0 and 0<sigma<=15):
        raise ValueError('incomplete meter')
    u=(np.arange(201)+.5)/201
    empty=(e0-(11.5 if first else 0.))/sag(0.,(start+lift)/2.)
    empty*=sag(0.,end-empty/38.)
    lad=(dw-e0-23.2*int(retie))/load(flown,.5*(lift+end))
    if empty<=0 or lad<=0:raise ValueError('invalid energy')
    cmd=np.asarray(commands,float)[:,None]
    q=np.clip(cmd+sigma*ndtri(u)[None,:],45.,115.)
    mid=end-(empty+.5*(dw-e0))/19.
    live=lad*load(q,mid)
    live=lad*load(q,end-(empty+.5*live)/19.)
    physical=empty+live
    fixed=legacy_wh*scale(old,cmd)
    # Fixed 1/8 shrinkage. Avoid a high-gain switch when below the SOC knee.
    blended=(7.*physical+fixed)/8.
    seconds=(7.*(dt-45.*int(retie)-6.*int(first))+legacy_s)/8.
    return dict(physical=physical[:,100],median=blended[:,100],mean=blended.mean(1),
        std=blended.std(1),p95=np.maximum(physical[:,190],blended[:,190]),seconds=float(seconds))

class Resource(Aligned):
    def __init__(self,*args,spread=3.5):
        super().__init__(*args)
        self.spread=float(spread)
        self.lift=None
    def observe_meter(self,phase,t,ten,soc):
        self.observe(phase,t,ten)
        if phase=='LIFT_OFF_B' and self.lift is None:self.lift=float(soc)
    def settle_lap(self,o,mass,forecast):
        prev=self.prev;lift=self.lift
        self.lift=None
        b=super().settle_lap(o,mass,forecast)
        if not b['receipt']:return b
        t,wh,soc=self.prev;dt=t-prev[0];dw=wh-prev[1];m=self.model
        old_wh=b['land_wh'];old_s=b['land_s']
        reserve=max(old_wh,17.)
        land,close,source=budget(t-self.extra,forecast,True,old_wh,old_s)
        fit=energy(soc,m);available=fit-energy(16.,m)-reserve
        score=rate(self.kg,t+close,wh+land,'bottleneck')
        meta={k:b[k] for k in ('receipt','unload_ratio','measured_kg','putdown','raw_tension','clock_offset',
             'credited_kg','lap','measured_sw','peak_tension','prior_continue','prior_weight')}
        meta.update(available_wh=available,land_wh=land,land_s=close,landing=source,future_reserve=reserve,
            prior_action=b['action'],prior_payload=b['payload_kg'],prior_wh=b['next_wh'],prior_s=b['next_s'],
            spread=self.spread,lift=lift,feasible_plans=0)
        ans=dict(action='swap_battery',payload_kg=mass,extra=0,p_safe=None,
            soc_lower=inverse(fit-land,m),bottleneck=score,reason='resource_bound')
        sw=b['measured_sw'];ten=b['peak_tension']
        if sw>=28 or lift is None or self.lap>=10 or available<=0:
            return dict(ans,**meta)
        # The charge reserve always covers a future, potentially higher approach.
        # Only a current, confirmed stop uses the smaller conditional budget.
        menu=sorted(set([mass]+list(map(float,range(74,86)))))
        menu=[p for p in menu if self.initial-10<=p<=min(85.,self.initial+4)
              and (ten<=1050 or p<=mass) and sw*max(1.,p/mass)<28.]
        if not menu:return dict(ans,**meta)
        e0=energy(prev[2],m)-energy(lift,m)
        try:
            forecast7=distribution(e0,dw,dt,prev[2],lift,soc,b['measured_kg'],b['putdown'],
                self.lap==1,menu,self.spread,b['next_wh'],b['next_s'],mass)
        except ValueError:
            ans['reason']='invalid_meter'
            return dict(ans,**meta)
        f=forecast7;mu=f['mean'];sd=f['std'];safe=f['p95']
        meta.update(menu=menu,wh_mean=mu.tolist(),wh95=safe.tolist(),next_s=f['seconds'])
        for n in range(1,min(8,10-self.lap)+1):
            if n*min(mu)>available:break
            for i,p in enumerate(menu):
                if safe[i]>available:continue
                emergency=max([r['wh']*scale(r['anchor_kg'],p) for r in self.low if self.dz/self.d>=.75*r['grade']]+[0.])
                for j in (range(len(menu)) if n>1 else [i]):
                    q=menu[j]
                    factor=scale(mass,p)+(n-1)*scale(mass,q)
                    legacy=b['next_wh']*factor
                    high=legacy*(1.+m['cal'][str(min(3,n))])
                    for slope,limit,cost in m['censored']:
                        if self.dz/self.d>=.75*slope and max(mass,p,q)>=limit-2:high=max(high,cost*factor)
                    use=mu[i]+(n-1)*mu[j]
                    sig=math.sqrt(sd[i]**2+(n-1)*sd[j]**2)
                    high=max(high,emergency,safe[i],use+1.645*sig)
                    if high>available:continue
                    noise=max(m['sig']*b['next_wh']*math.sqrt(n),1.5*m['low'],sig)
                    z=(fit-energy(15.,m)-reserve-max(use,legacy))/noise
                    ps=.5*math.erfc(-z/math.sqrt(2))
                    ps*=(.5*math.erfc((sw*max(1.,p/mass,q/mass)-30.)/(3*math.sqrt(2))))**n
                    if ps<.94:continue
                    meta['feasible_plans']+=1
                    # Predict a future landing using the legacy cost, never apply
                    # this lap's measured support to an unflown landing.
                    tt=t+old_s+n*f['seconds'];ee=wh+reserve+use
                    total=self.kg+p+(n-1)*q
                    val=rate(total,tt,ee,'bottleneck')
                    if val>score:
                        score=val
                        ans=dict(action='continue',payload_kg=p,tail_kg=q,extra=n,reason='integer_horizon',
                            bottleneck=val,p_safe=ps,soc_lower=inverse(fit-reserve-high,m),
                            required_wh=high,emergency_wh=emergency,legacy_high=legacy*(1.+m['cal'][str(min(3,n))]),
                            planned_wh=ee,planned_s=tt,planned_kg=total)
        if meta['feasible_plans'] and not ans['extra']:ans['reason']='stop_optimal'
        return dict(ans,**meta)

