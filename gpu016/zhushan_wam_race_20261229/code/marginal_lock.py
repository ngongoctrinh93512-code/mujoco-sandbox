"""Secondary hypothesis, same initial choice as each boost controller. Forecast the effect of changing mass.
No reference, trial or fresh response is read while fitting or committing policies.
"""
from marginal_risk import *
from marginal_policy import choose
from boost_lock import build as rebuild_boost
from boost_protocol import expected,offset,CRITERION,ENDPOINTS
import copy
PRIMARY='marginal/5B_full'
def initialize(launch,tab,train,methods=VARS):
    plan=[dict(site=s,b=b,policies={}) for s,b in keys]
    pred=[]
    oof=pd.read_csv(BOUT/'energy_oof.csv')
    for m in methods:
        error=oof.observed-oof.rule-.5*np.clip(oof[m]-oof.rule,-3.,4.)
        # Empirical upper tail of the old out-of-site residuals, not a coverage guarantee.
        tail={(rough,first):float(error[(oof.b.ge(4)==rough)&(oof.k.eq(1)==first)].quantile(.98))
              for rough in [False,True] for first in [True,False]}
        conditions={}
        query=set()
        for j,row in enumerate(launch['rows']):
            s,b=row['site'],row['b']
            assert (s,b)==keys[j]
            cfg=copy.deepcopy(row['policies']['boost/'+m])
            i=cfg['initial']
            if s in HARD:
                assert not i
                plan[j]['policies']['marginal/'+m]=dict(initial=0,rule='static')
                continue
            est=tab[(tab.site==s)&(tab.i==i)&(tab.method==m)&(tab.stress==int(b>=4))]
            assert len(est)==1
            info={key:cfg[key] for key in ['initial','kg','height','b','model']}
            info.update(tail=[tail[b>=4,True],tail[b>=4,False]],hourly=float(est.value.iloc[0]),rule='marginal',alternatives=[])
            conditions[j]=info
            for d in (-6,4,8):
                if 65<=info['kg']+d<=90 and (d!=8 or b<4):
                    query.add((s,i,d))
        q=sorted(query)
        pred0=fit(train,m,q)
        pred1=rate(train,m,q)
        lookup={}
        for (s,i,d),(charge,sway,strain),retie in zip(q,pred0,pred1,strict=True):
            # An extra eight kilograms is an explicit extrapolation beyond matched training support.
            # Require a conservative minimum energy cost and elevated overload cost for that option.
            a=dict(d=int(d),charge=float(max(charge,.43*d) if d==8 else charge),
                   sway=float(sway),strain=float(strain),retie=float(max(.04,retie) if d==8 else retie))
            lookup[s,i,d]=a
            pred.append(dict(site=s,i=i,method=m,**a))
        for j,p in conditions.items():
            s=plan[j]['site']
            p['alternatives']=[lookup[s,p['initial'],d] for d in (-6,4,8)
                if (s,p['initial'],d) in lookup and (d!=8 or p['b']<4)]
            plan[j]['policies']['marginal/'+m]=p
    return plan,pd.DataFrame(pred)
def build():
    launch=load('code/boost_lock.json')
    assert launch==rebuild_boost()
    t=linked()
    assert not set(t.seed)&{expected(s,b,r,S,SIX) for s,b in keys for r in (1,2,3)}
    plan,forecast=initialize(launch,pd.read_csv(BOUT/'posterior.csv'),t)
    files=['code/marginal_'+name+'.py' for name in ['menu','fit','risk','policy','lock','inputs','video','sim']]
    files+=['code/marginal_menu.json','code/boost_lock.json','code/boost_policy.py','code/boost_sim.py','code/boost_protocol.py']
    return dict(rows=plan,primary=PRIMARY,pairs=len(t),modes=VARS,seeds=[offset(r) for r in (1,2,3)],
        criterion=CRITERION,endpoints=list(ENDPOINTS),note='secondary matched experiment. boost primary preserved. Only +8 kg lies outside the paired delta range.',
        sha={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}),forecast
if __name__=='__main__':
    OUTM.mkdir(exist_ok=True)
    plan,forecasts=build()
    dst=Path('code/marginal_lock.json')
    if dst.exists():assert load(dst)==plan
    else:dst.write_text(json.dumps(plan,allow_nan=False))
    forecasts.to_csv(OUTM/'estimates.csv',index=False)
    print('secondary frozen',plan['primary'],len(plan['rows']),len(forecasts),hashlib.sha256(dst.read_bytes()).hexdigest())
