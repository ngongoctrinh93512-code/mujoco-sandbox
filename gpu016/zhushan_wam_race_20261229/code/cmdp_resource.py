"""Causal integer-horizon resource planner. Development data never read at inference."""
import math,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from cmdp_finance import rate
from hz_human_prior import finish_prior
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'cmdp_resource'
SITES=['A0009_S0026','A0034_S0081','A0058_S0132']
@lru_cache(maxsize=1)
def load():
    return json.loads((DEST/'model.json').read_text()),json.loads((ROOT/'hz_human/prior.json').read_text())

def summary(f):
    if not f:return np.zeros(5),0.,0.
    m=np.array([x['mean'] for x in f],float)
    u=np.array([x['upper'] for x in f],float)
    if not (np.isfinite(m).all() and np.isfinite(u).all()):raise ValueError('bad forecast')
    # Forecast energy in Wh over each horizon, not a sum of overlapping intervals.
    watts=(m[:,:,2]*np.array([1.2,.72,.45])).mean(1)
    tail=(u[:,:,2]*np.array([1.2,.72,.45])).mean(1)
    sw=max((float(x['sw']) for x in f if x['loaded']),default=0.)
    tension=max((float(x['ten']) for x in f if x['loaded']),default=0.)
    z=np.array([(watts.mean()-12)/4,(np.mean(tail-watts)-5)/3,
        (np.percentile(u[:,2,0],90)-23)/5,(np.median(m[:,2,1])-20)/25,
        (np.mean([x['power'] for x in f])-12)/5])
    return np.clip(z,-2,2),sw,tension

def features(d,dz,v,h,mass,lap,t,wh,forecast):
    z,sw,ten=summary(forecast)
    x=[1.,d/350.,dz/120.,(v-10)/5,(h-34)/5,(mass-80)/6,int(lap==1),
       (wh/t*3.6-12)/4.,(sw-20)/7,(ten-900)/200,*z]
    return np.clip(x,-3.,3.),sw,ten

def predict(model,x,t,wh):
    ratio=np.array(x)@np.array(model['beta'])
    return wh*float(np.clip(1+ratio[0],.8,1.25)),t*float(np.clip(1+ratio[1],.68,1.18))

class Resource:
    def __init__(self,d,dz,v,h,initial_mass):
        self.d,self.dz,self.v,self.h,self.initial=map(float,(d,dz,v,h,initial_mass))
        self.model,self.prior=load()
        self.hist=[];self.prev=(0.,0.,97.);self.kg=0.
    def plan(self,t,wh,soc,mass,forecast):
        t,wh,soc,mass=map(float,(t,wh,soc,mass))
        oldt,oldwh,oldsoc=self.prev
        same=dict(action='swap_battery',payload_kg=mass)
        if not (t>oldt and wh>oldwh and 0<=soc<=100 and 0<mass<=150 and forecast):
            return dict(**same,reason='missing_or_invalid')
        dt=t-oldt;dw=wh-oldwh;spent=oldsoc-soc
        lap=len(self.hist)+1
        x,sw,ten=features(self.d,self.dz,self.v,self.h,mass,lap,dt,dw,forecast)
        self.prev=(t,wh,soc);self.hist.append(dw);self.kg+=mass
        m=self.model
        e,sec=predict(m,x,dt,dw)
        e=.80*e+.20*np.mean(self.hist)
        # Landing after a completed delivery remains outside the lap record.
        dz=abs(self.dz)
        land_wh=max(10.,float(np.interp(dz,m['axis'],m['land_wh'])),.59*dz)+m['land_error']
        land_s=max(7.,float(np.interp(dz,m['axis'],m['land_s'])),.36*dz)
        # Empirical terminal SOC derivative, conservative for the low band.
        whpp=m['whpp']
        field=finish_prior(self.prior,self.d,self.dz,soc,spent)
        yu=finish_prior(self.prior,self.d,self.dz,soc,spent,source='A0068')
        prior=(field['p_continue']-.5)*field['weight']+.2*(yu['p_continue']-.5)*yu['weight']
        def value(k,tt,ee):
            r=rate(k,tt,ee)
            b=rate(k,tt,ee,'bottleneck')
            return b,r,b
        best,r0,b0=value(self.kg,t+land_s,wh+land_wh)
        answer=dict(**same,reason='stop_optimal',extra=0,primary=r0,bottleneck=b0,p_safe=None,
            soc_lower=soc-land_wh/whpp)
        common=dict(next_wh=float(e),next_s=float(sec),land_wh=land_wh,land_s=land_s,lap=lap,
                    measured_sw=sw,peak_tension=ten,prior_continue=field['p_continue'],prior_weight=field['weight'])
        if sw>=28 or soc<=15+land_wh/whpp or lap>=10:
            return dict(answer,**common,reason_override='guard')
        for kg in sorted(set([mass,max(68.,mass-8),max(68.,mass-4),min(85.,mass+2)])):
            if kg>85 or kg<68 or kg>self.initial+4 or kg<self.initial-10:continue
            # First-order hover power correction, limited to the loaded part.
            scale=.55+.45*((54.9+kg)/(54.9+mass))**1.5
            need=e*scale
            upper=max(e*(1+m['q']),np.mean(self.hist)*1.035)*scale
            # A forced landing censors required Wh. Do not treat it as a cheap lap.
            for slope,observed_mass,partial in m['censored']:
                if self.dz/self.d>=.75*slope and mass>=observed_mass-2.:
                    upper=max(upper,partial*scale)
            # Predicted one-lap time includes all preceding handling. Do not add it again.
            pred_sw=sw*max(1.,kg/mass)
            if pred_sw>=28. or (ten>1050 and kg>mass):continue
            for n in range(1,min(8,10-lap)+1):
                rem=soc-(n*upper+land_wh)/whpp
                if rem<16.:break
                # Probability proxy for SOC under-dispersion and swing under repeated laps.
                z=(soc-15.-(n*need+land_wh)/whpp)/max(1.5,m['sigma']*need*math.sqrt(n)/whpp)
                p_soc=.5*math.erfc(-z/math.sqrt(2.))
                p_swing=.5*math.erfc((pred_sw-30.)/(3.*math.sqrt(2.)))
                p=p_soc*p_swing**n
                if p<.94:continue
                v,r,b=value(self.kg+n*kg,t+n*sec+land_s,wh+n*need+land_wh)
                # Only exact economic ties may use the empirical continuation preference.
                if v>best or (v==best and prior>0. and answer['action']=='swap_battery'):
                    best=v
                    answer=dict(action='continue',payload_kg=float(kg),reason='integer_horizon',extra=n,
                       primary=float(r),bottleneck=float(b),p_safe=float(p),soc_lower=float(rem))
        return dict(answer,**common)

def fit():
    import csv
    from cmdp_forecast import Forecast
    z=np.load(ROOT/'cmdp_forecast/wh_dev.npz',allow_pickle=False)
    src=Forecast(str(ROOT/'cmdp_forecast'),'sensors')
    mean,upper=src.predict(None,z['ego'],z['act'],z['power_kw'])
    records=[json.loads((ROOT/'cmdp_dev'/f'{s}_{k}.json').read_text()) for s in SITES for k in range(6)]
    assert {x['seed'] for x in records}==set(z['group']) and len(records)==18
    train=[];cal=[];land=[];derivs=[];checks=[]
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
            if not held and soc<50 and s0>soc:derivs.append(dw/(s0-soc))
            if j+1<len(q['decision']):
                tn,wn,sn,_=q['decision'][j+1]
                (cal if held else train).append((x,dw,dt,wn-wh,tn-t))
            checks.append((q,j,dz,prefix))
            t0,w0,s0=t,wh,soc
        if q['safe_pass']:
            land.append((q['site'],held,abs(dz),q['wh']-w0,q['seconds']-t0))
    X=np.stack([r[0] for r in train])
    y=np.array([[a/b-1,c/d-1] for _,b,d,a,c in train])
    beta=np.linalg.solve(X.T@X+12*np.eye(X.shape[1]),X.T@y)
    anchors=np.array([np.median([[r[2],r[3],r[4]] for r in land if r[0]==s and not r[1]],axis=0) for s in SITES])
    censored=[[float(q['legs'][0]['samples'][-1][8]-q['legs'][0]['samples'][0][8])/q['d'],q['m'],
               q['wh']-q['decision'][-1][1]] for q in records if q['k']<3 and q['low_soc_early_land'] and q['decision']]
    model=dict(censored=censored,beta=beta.tolist(),axis=anchors[:,0].tolist(),land_wh=anchors[:,1].tolist(),
               land_s=anchors[:,2].tolist(),whpp=min(17.5,min(derivs)))
    errs=[]
    for x,w,t,wn,tn in cal:
        e,s=predict(model,x,t,w)
        errs.append((wn/e-1,wn-e,tn-s))
    errors=np.array(errs)
    model.update(q=float(max(.08,np.quantile(errors[:,0],.9))),sigma=float(max(.08,errors[:,0].std())),
        land_error=float(max(3.,max(w-np.interp(dz,model['axis'],model['land_wh']) for _,held,dz,w,_ in land if held))),
        n_train=len(train),n_cal=len(cal),cal_wh_mae=float(abs(errors[:,1]).mean()),cal_s_mae=float(abs(errors[:,2]).mean()))
    DEST.mkdir(exist_ok=True)
    (DEST/'model.json').write_text(json.dumps(model,allow_nan=False,indent=2))
    load.cache_clear()
    rows=[]
    for q,j,dz,prefix in checks:
        if j==0:r=Resource(q['d'],dz,q['v'],q['h'],q['m'])
        t,wh,soc,a=q['decision'][j]
        res=r.plan(t,wh,soc,q['m'],prefix)
        json.dumps(res,allow_nan=False)
        rows.append(dict(site=q['site'],k=q['k'],lap=j+1,logged=a,action=res['action'],mass=res['payload_kg'],
              next_wh=res['next_wh'],next_s=res['next_s'],soc_lower=res['soc_lower'],p_safe=res['p_safe'],
              extra=res['extra'],soc=soc,forced_end=bool(q['low_soc_early_land'] and j+1==len(q['decision']))))
    with (DEST/'observed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print({k:v for k,v in model.items() if k!='beta'},flush=True)
    print(len(rows),[r for r in rows if r['forced_end']],flush=True)

if __name__=='__main__':fit()
