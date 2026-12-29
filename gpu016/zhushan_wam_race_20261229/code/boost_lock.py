"""Freeze before reading the new trials. Build policy from prior and calibration data only."""
from boost_fit import *
from boost_protocol import PRIMARY,ENDPOINTS,CRITERION,offset
def policy(m,s,b,i,weights,gate):
    q=dict(initial=int(i),rule='static')
    if i==0:return q
    h,v,kg=menu(s)[ARMS.index(i)]
    return dict(q,rule='boost',b=b,kg=float(kg),height=float(h),risk=risk_of(m,s,i),model=compile_energy(m,s,b,i,weights),gate=gate)
def build(extra=True):
    d,a,p,z=fit_all(extra)
    data=history()
    _,gate,df=learn()
    assert gate==load(BOUT/'final_gate.json')
    trained={m:weights(m,data) for m in VARS}
    rows=[]
    previous=load('code/sprint_lock.json')
    for ix,(s,b) in enumerate(keys):
        other=previous['rows'][ix]
        assert (s,b)==(other['site'],other['b'])
        pol={}
        for m in VARS+['Mean','LCB','Maximin','Normalized']:
            i=z.get((m,s,int(b>=4)),0)
            assert bool(i)==(s not in HARD)
            pol['boost_static/'+m]=dict(initial=int(i),rule='static')
            if m in VARS:
                pol['boost/'+m]=policy(m,s,b,i,trained[m],gate)
        assert not other['policies'].keys()&pol.keys()
        rows.append(dict(site=s,b=b,policies=pol))
    files=['code/boost_'+n+'.py' for n in ['actions','energy','pairs','fit','policy','protocol','lock','sim','blind','dev','inputs','video','pad']]
    files+=['code/'+n+'.json' for n in ['boost_actions','sprint_lock','height','recovery']]
    files+=['code/'+n+'.py' for n in ['sprint_sim','sprint_runtime','bank','heldout','recheck','fast_actions','second','extra','sprint_fit','sprint','source_pack']]
    return dict(rows=rows,reps=3,seed_offsets=[offset(r) for r in range(1,4)],primary=PRIMARY,legacy_reps=[1],
        endpoints=list(ENDPOINTS),criterion=CRITERION,incumbent='code/sprint_lock.json',postcheck='code/recovery.json',
        calibration_n=2112 if extra else 1920,prior_response_n=len(a),transition_n=len(data),gate=gate,
        sha={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files})
if __name__=='__main__':
    plan=build()
    f=Path('code/boost_lock.json')
    if f.exists():assert plan==load(f)
    else:f.write_text(json.dumps(plan,allow_nan=False))
    print('frozen',len(plan['rows']),'sha256',hashlib.sha256(f.read_bytes()).hexdigest())
