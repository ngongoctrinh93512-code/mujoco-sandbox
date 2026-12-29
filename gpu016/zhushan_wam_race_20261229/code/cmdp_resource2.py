"""Resource planning using a piecewise SOC budget and joint remaining-lap calibration.
Inputs at runtime are past completed laps and action-conditioned forecasts only.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np, math, json
from cmdp_finance import rate
from cmdp_resource import features, SITES, ROOT
from hz_human_prior import finish_prior
DEST=ROOT/'cmdp_resource2'

@lru_cache(maxsize=1)
def load():
    return json.loads((DEST/'model.json').read_text()),json.loads((ROOT/'hz_human/prior.json').read_text())

def energy(soc,m):
    return m['low']*min(soc,m['knot'])+m['high']*max(soc-m['knot'],0.)
def inverse(wh,m):
    b=m['low']*m['knot']
    return min(wh,b)/m['low']+max(0.,wh-b)/m['high']
def scale(old,new):
    return .55+.45*((54.9+new)/(54.9+old))**1.5

def estimate(m,x,d,dt,dw,lap):
    # Ratio of routine to startup duration/energy. Move residual prediction
    # partially towards a geometric reference, never use any pilot response.
    base=np.array([np.interp(d,m['dist'],m[k]) for k in ['ref_e','ref_s']])
    draw=np.array([dw,dt])
    prior=draw.copy()
    if lap==1:
        prior-=np.array([np.interp(d,m['dist'],m[k]) for k in ['start_e','start_s']])
    pred=prior*(1+np.clip(x@np.asarray(m['beta']),-.15,.15))
    delta=np.clip(base-pred,-.15*pred,.15*pred)
    return np.maximum(.65*draw,pred+.25*delta)

class Resource:
    def __init__(self,d,dz,v,h,initial_mass):
        self.d,self.dz,self.v,self.h,self.initial=map(float,(d,dz,v,h,initial_mass))
        self.model,self.prior=load()
        self.prev=(0.,0.,97.)
        self.kg=0.;self.lap=0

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
                            soc_lower=inverse(fit-land-high,m),required_wh=high,
                            planned_wh=ee,planned_s=tt,planned_kg=self.kg+amount)
        return dict(ans,**meta,feasible_plans=feasible,
            reason='integer_horizon' if ans['extra'] else ('stop_optimal' if feasible else 'resource_bound'))

def train():
    import csv
    from cmdp_forecast import Forecast
    z=np.load(ROOT/'cmdp_forecast/wh_dev.npz',allow_pickle=False)
    src=Forecast(str(ROOT/'cmdp_forecast'),'sensors')
    mean,upper=src.predict(None,z['ego'],z['act'],z['power_kw'])
    records=[json.loads((ROOT/'cmdp_dev'/f'{s}_{k}.json').read_text()) for s in SITES for k in range(6)]
    assert {x['seed'] for x in records}==set(z['group']) and len(records)==18
    train=[];cal=[];land=[];checks=[];socs=[];base=[];censored=[]
    for q in records:
        held=q['k']>=3
        d=q['d'];dz=float(q['legs'][0]['samples'][-1][8]-q['legs'][0]['samples'][0][8])
        t0=w0=0.;s0=97.
        for j,(t,wh,soc,a) in enumerate(q['decision']):
            ix=np.flatnonzero((z['group']==q['seed'])&(z['lap']==j))
            assert np.all(z['cal'][ix]==held)
            prefix=[]
            for i in ix:
                seq=np.asarray(q['legs'][j*2+int(z['leg'][i]=='back')]['samples'])
                row=seq[np.argmin(abs(seq[:,0]-z['t'][i]))]
                assert abs(row[0]-z['t'][i])<.001 and row[0]<=t
                prefix.append(dict(loaded=z['leg'][i]=='back',mean=mean[i],upper=upper[i],sw=row[11],ten=row[12],power=row[15],v=q['v']))
            dt=t-t0;dw=wh-w0
            x,_,_=features(d,dz,q['v'],q['h'],q['m'],j+1,dt,dw,prefix)
            if not held:
                socs.append((soc,wh))
                if j>0:base.append([d,dw,dt])
            if j+1<len(q['decision']):
                tn,wn,sn,_=q['decision'][j+1]
                (cal if held else train).append((x,d,dt,dw,j+1,wn-wh,tn-t,q,j))
            checks.append((q,j,dz,prefix))
            t0,w0,s0=t,wh,soc
        if q['safe_pass']:
            land.append((q['site'],held,abs(dz),q['wh']-w0,q['seconds']-t0))
        if not held and q['low_soc_early_land']:censored.append([dz/d,q['m'],q['wh']-w0])
    # Fit continuous two-slope discharge at unknown break using training data only.
    a,b=np.array(socs).T
    fits=[]
    for knot in np.arange(30.,71.,.25):
        design=np.column_stack([np.maximum(knot-a,0.),97-np.maximum(a,knot)])
        beta=np.linalg.lstsq(design,b,rcond=None)[0]
        fits.append((float(np.mean(abs(design@beta-b))),float(knot),*map(float,beta)))
    loss,knot,low,high=min(fits)
    anchors=np.array([np.median([[r[2],r[3],r[4]] for r in land if r[0]==s and not r[1]],axis=0) for s in SITES])
    dists=sorted(set(q[0] for q in base))
    regular=[np.median([r[1:] for r in base if r[0]==d],axis=0) for d in dists]
    starts=[np.median([[dw-wn,dt-tn] for x,ds,dt,dw,l,wn,tn,q,j in train if ds==d and l==1],axis=0) for d in dists]
    limits=[q['m'] for q in records if q['k']<3]
    m=dict(knot=knot,low=low,high=high,soc_fit_wh_mae=loss,axis=anchors[:,0].tolist(),
      land_wh=anchors[:,1].tolist(),land_s=anchors[:,2].tolist(),dist=dists,censored=censored,
      min_mass=int(min(limits)),max_mass=int(max(limits)),n_train=len(train),n_cal=len(cal))
    for tag,seq in [('start',starts),('ref',regular)]:
        m[tag+'_e'],m[tag+'_s']=np.array(seq).T.tolist()
    X=[];Y=[]
    for x,d,dt,dw,l,wn,tn,q,j in train:
        cut=np.array([np.interp(d,dists,m[k]) for k in ['start_e','start_s']]) if l==1 else 0.
        X.append(x)
        Y.append(np.array([wn,tn])/(np.array([dw,dt])-cut)-1.)
    X=np.array(X)
    m['beta']=np.linalg.solve(X.T@X+12.*np.eye(X.shape[1]),X.T@np.asarray(Y)).tolist()
    errs={1:[],2:[],3:[]}
    mae=[]
    for x,d,dt,dw,l,wn,tn,q,j in cal:
        e,s=estimate(m,x,d,dt,dw,l);e=max(.8*dw,e)
        mae.append([abs(e-wn),abs(s-tn)])
        for n,(_,whole,_,_) in enumerate(q['decision'][j+1:],1):
            errs[n].append((whole-q['decision'][j][1])/(n*e)-1.)
    m['cal_wh_mae'],m['cal_s_mae']=np.mean(mae,0).tolist()
    m['sig']=max(.08,float(np.std(errs[1])))
    m['counts']={str(k):len(v) for k,v in errs.items()}
    m['cal']={str(n):max(.08,float(max(values)),.08/math.sqrt(n)) for n,values in errs.items()}
    m['land_error']=max(3.,max(w-np.interp(dz,m['axis'],m['land_wh']) for _,held,dz,w,_ in land if held))
    DEST.mkdir(exist_ok=True)
    (DEST/'model.json').write_text(json.dumps(m,indent=2,allow_nan=False))
    rows=[]
    load.cache_clear()
    for q,j,dz,prefix in checks:
        if not j:r=Resource(q['d'],dz,q['v'],q['h'],q['m'])
        t,wh,soc,old=q['decision'][j]
        result=r.plan(t,wh,soc,q['m'],prefix)
        json.dumps(result,allow_nan=False)
        if result['extra']:
            assert result['soc_lower']>=16.-1.e-8 and result['p_safe']>=.94
            assert result['bottleneck']==rate(result['planned_kg'],result['planned_s'],result['planned_wh'],'bottleneck')
        rows.append(dict(site=q['site'],k=q['k'],lap=j+1,soc=soc,old=old,
          **{k:result.get(k) for k in ['action','payload_kg','tail_kg','extra','next_wh','next_s',
          'soc_lower','p_safe','reason','available_wh','feasible_plans','required_wh']},
          forced_end=int(q['low_soc_early_land'] and j+1==len(q['decision']))))
    with (DEST/'observed.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    print({k:v for k,v in m.items() if k!='beta'},flush=True)
if __name__=='__main__':train()
