"""Support restricted start decision for paired preflight planning.
Integrate load uncertainty for two trips with a re-optimized continuation.
No seed, site id or realized load at deployment."""
from pathlib import Path
import numpy as np,json
from scipy.special import ndtri
from cmdp_cycle7 import load
from cmdp_resource2 import energy,load as model
from cmdp_finance import BASE,REF_WH
from cmdp_report import csvwrite
D=Path('cmdp_start7')
def prepare(records):
    m,_=model()
    legs=[]
    for r in records:
        soc=97.;old=0.;sec=0.
        assert r['k']<3 and r['arm']=='lead' and r['dz']/r['d']>.30 and r['initial'][2]==78
        for i,q in enumerate(r['decisions']):
            lift=[x[2] for x in r['stages'] if x[0]=='LIFT_OFF_B'][i]
            assert q['plan']['receipt'] and not q['plan']['putdown']
            empty=energy(soc,m)-energy(lift,m)
            loaded=(q['wh']-old-empty)/load(q['plan']['measured_kg'],.5*(q['soc']+lift))
            legs.append([empty,loaded,q['t']-sec])
            soc=q['soc'];old=q['wh'];sec=q['t']
    assert len(legs)==2*len(records)
    z=np.array(legs).reshape(-1,2,3)
    return dict(first=z[:,0].tolist(),second=z[:,1].tolist(),
            reserve=max(r['decisions'][0]['plan']['land_wh'] for r in records),
            distance=float(np.mean([r['d'] for r in records])),grade=float(np.mean([r['dz']/r['d'] for r in records])))
def options(spec,sigma=3.5):
    # Every pair of independent Gaussian load bins and every training block.
    m,_=model();capacity=energy(97.,m)-energy(16.,m)-spec['reserve']
    shock=sigma*ndtri((np.arange(101)+.5)/101.)
    f=np.array(spec['first']);s=np.array(spec['second'])
    rows=[]
    for cmd in [74.,78.,82.]:
        kg=np.clip(cmd+shock,45,115)
        now=f[:,0:1]+f[:,1:2]*load(kg,80.)
        remaining=capacity-now
        menu=np.arange(74.,min(85.,cmd+4)+1)
        second=np.clip(menu[:,None]+shock,45.,115.)
        cost=s[:,0,None,None]+s[:,1,None,None]*load(second,36.)
        # Recompute on the first completed bundle, holding its conditions fixed.
        # Use the last feasible command, with reward reported over all branches.
        idx=(cost[:,:,95][:,None,:]<=remaining[:,:,None]).sum(2)-1
        selected=np.maximum(idx,0);ok=idx>=0
        wh2=cost[np.arange(len(f))[:,None],selected]
        sec=f[:,2,None]+s[:,2,None]*ok+10.+BASE.swap_s
        total=now[:,:,None]+wh2*ok[:,:,None]+17.
        cycle=np.maximum(sec[:,:,None],total*BASE.recharge_s/REF_WH)
        payload=kg[None,:,None]+second[selected]*ok[:,:,None]
        profit=payload*BASE.fare_t/1000.-BASE.wear-BASE.fuel-cycle*BASE.wage_h/3600.
        rows.append(dict(cmd=cmd,continue_rate=float(ok.mean()),expected_mass=float(payload.mean()),
            energy_overflow=float((total>capacity+17.).mean()),rate=float(profit.sum()/cycle.sum()*3600)))
    return rows
def decide(spec,d,dz,nominal,sigma=3.5):
    if d<=0 or abs(d-spec['distance'])>10 or abs(dz/d-spec['grade'])>.03 or nominal!=82.:
        return nominal
    rows=options(spec,sigma)
    # No extrapolated fall-through when no tested start meets the design bound.
    feasible=[r for r in rows if r['energy_overflow']<=.05]
    return max(feasible,key=lambda r:r['rate'])['cmd'] if feasible else nominal
def fit():
    D.mkdir(exist_ok=True)
    refs=[json.loads(p.read_text()) for p in sorted(Path('cmdp_phase7').glob('A0034*lead*json'))]
    assert [r['k'] for r in refs]==[0,1,2]
    rows=[]
    for held in [-1,0,1,2]:
        spec=prepare([r for r in refs if r['k']!=held])
        if held==-1:(D/'fit.json').write_text(json.dumps(spec,indent=2))
        for sigma in [3.5,7.]:
            v=decide(spec,spec['distance'],spec['grade']*spec['distance'],82.,sigma)
            for row in options(spec,sigma):
                rows.append(dict(held=held,sigma=sigma,chosen=int(v==row['cmd']),**row))
    csvwrite(D/'decisions.csv',rows)
    for x in rows:
        if x['held']==-1 or x['chosen']:print(x)
if __name__=='__main__':fit()
