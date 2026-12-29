"""One-lap emergency reserve learned only from on-policy training trajectories.
Apply on top of the unchanged v2 point forecast, integer menu and battery budget.
"""
from cmdp_resource2 import Resource as Base,scale,energy,inverse,features,estimate,rate,finish_prior
import math
import json,hashlib,numpy as np
from pathlib import Path
D=Path('cmdp_reserve5')
def train():
    D.mkdir(exist_ok=True)
    rows=[]
    for f in sorted(Path('cmdp_dynamic5').glob('A*_[012].json')):
        r=json.loads(f.read_text())
        assert r['k']<3 and r['site'] in ('A0009_S0026','A0034_S0081','A0058_S0132')
        if not r['low_soc_early_land']:continue
        q=r['decisions']
        assert len(q)>=2
        rows.append(dict(grade=r['dz']/r['d'],anchor_kg=q[-2]['plan']['payload_kg'],wh=q[-1]['wh']-q[-2]['wh'],
                         source=hashlib.sha256(f.read_bytes()).hexdigest()))
    assert rows
    (D/'observed.json').write_text(json.dumps(rows,indent=2))
class Resource(Base):
    def __init__(self,*args):
        super().__init__(*args)
        self.low=json.loads((D/'observed.json').read_text())
    def plan(self,t,wh,soc,mass,forecast):
        t,wh,soc,mass=map(float,(t,wh,soc,mass))
        oldt,oldwh,oldsoc=self.prev
        if not(t>oldt and wh>oldwh and 0<=soc<=100 and 0<mass<=150 and forecast):
            return dict(action='swap_battery',payload_kg=mass,reason='invalid')
        self.lap+=1
        lap=self.lap
        self.kg+=mass
        self.prev=(t,wh,soc)
        m=self.model
        dt=t-oldt;dw=wh-oldwh
        x,sw,ten=features(self.d,self.dz,self.v,self.h,mass,lap,dt,dw,forecast)
        e,sec=map(float,estimate(m,x,self.d,dt,dw,lap))
        e=max(e,dw*.80)
        dz=abs(self.dz)
        land=max(10.,float(np.interp(dz,m['axis'],m['land_wh'])),.59*dz)+m['land_error']
        close=max(7.,float(np.interp(dz,m['axis'],m['land_s'])),.36*dz)
        field=finish_prior(self.prior,self.d,self.dz,soc,oldsoc-soc)
        yu=finish_prior(self.prior,self.d,self.dz,soc,oldsoc-soc,source='A0068')
        pref=(field['p_continue']-.5)*field['weight']+.2*(yu['p_continue']-.5)*yu['weight']
        fit=energy(soc,m)
        available=fit-energy(16.,m)-land
        score=rate(self.kg,t+close,wh+land,'bottleneck')
        ans=dict(action='swap_battery',payload_kg=mass,extra=0,p_safe=None,
                 soc_lower=inverse(fit-land,m),bottleneck=score,primary=rate(self.kg,t+close,wh+land))
        meta=dict(lap=lap,land_s=close,land_wh=land,next_wh=e,next_s=sec,
            measured_sw=sw,peak_tension=ten,prior_continue=field['p_continue'],prior_weight=field['weight'],
            available_wh=available)
        if sw>=28 or available<=0 or lap>=10:return dict(ans,**meta,reason='guard')
        # Two-level integer search. The subsequent mass is a planning assumption
        # only, and is replaced with a new decision at the next completed lap.
        menu=sorted(set([mass]+[float(j) for j in range(m['min_mass'],m['max_mass']+1)]))
        menu=[p for p in menu if p<=self.initial+4 and p>=self.initial-10 and p<=85.
              and (ten<=1050 or p<=mass) and sw*max(1.,p/mass)<28.]
        feasible=0
        for n in range(1,min(8,10-lap)+1):
            err=m['cal'][str(min(3,n))]
            for first in menu:
                for tail in (menu if n>1 else [first]):
                    amount=first+(n-1)*tail
                    factor=scale(mass,first)+(n-1)*scale(mass,tail)
                    use=e*factor
                    high=use*(1.+err)
                    for slope,limit,cost in m['censored']:
                        if self.dz/self.d>=.75*slope and max(mass,first,tail)>=limit-2:
                            high=max(high,cost*factor)
                    # A failed landing after delivery is also informative.
                    # Bound the next actual trip (not every later planned trip).
                    observed=max([r['wh']*scale(r['anchor_kg'],first)
                         for r in self.low if self.dz/self.d>=.75*r['grade']]+[0.])
                    high=max(high,observed)
                    if high>available:continue
                    sigma=max(m['sig']*e*math.sqrt(n),1.5*m['low'])
                    z=(fit-energy(15.,m)-land-use)/sigma
                    p=.5*math.erfc(-z/math.sqrt(2.))
                    p*=(.5*math.erfc((sw*max(1.,first/mass,tail/mass)-30.)/(3*math.sqrt(2))))**n
                    if p<.94:continue
                    feasible+=1
                    tt=t+close+n*sec;ee=wh+land+use
                    val=rate(self.kg+amount,tt,ee,'bottleneck')
                    if val>score or (val==score and ((ans['extra']==0 and pref>0)
                       or (ans['extra']==n and first<ans['payload_kg']))):
                        score=val
                        ans=dict(action='continue',payload_kg=first,tail_kg=tail,extra=n,
                            primary=rate(self.kg+amount,tt,ee),bottleneck=val,p_safe=p,
                            soc_lower=inverse(fit-land-high,m),required_wh=high,emergency_wh=observed,
                            planned_wh=ee,planned_s=tt,planned_kg=self.kg+amount)
        return dict(ans,**meta,feasible_plans=feasible,
            reason='integer_horizon' if ans['extra'] else ('stop_optimal' if feasible else 'resource_bound'))

if __name__=='__main__':train()
