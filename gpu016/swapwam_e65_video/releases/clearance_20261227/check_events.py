from pathlib import Path
import numpy as np,pandas as pd,json,sys
sys.path[:0]=['../E66','return']
from score import get,check,intervals
from return_audit import low_signal
from attempt_contract import settle,verify_cases
levels=pd.read_csv('../E66/all96/levels.csv').query('lap==1').set_index('rid')
signals=pd.read_csv('return/real.csv').query('day=="2026-12-08"').set_index(['rid','lap'])
def handoff(r,x,branch):
    rid=r['case'];t=x[:,0];dist=np.hypot(x[:,1]-r['config']['d'],x[:,2])
    spans=intervals(x,*levels.loc[rid,["level_hi","level_lo"]].values)
    first=True
    for event in r['mass_log']:
        if event['action']=='return':pre=event;continue
        lap=pre['lap'];last=lap==r['orders']
        assert pre['mass']==13.42 and event['action']=='support' and event['mass']==0 and event['stable']>=100 and event['speed']<=.5
        f=event['first']
        assert f[0]<event['t'] and event['t']-f[0]>=.1979
        if last and not r['metrics']['finished']:continue
        if not last and lap>=len(spans):continue
        end=t[-1] if last else t[spans[lap][0]]
        if not last and branch.startswith('timed'):assert end-f[0]>=16.899
        ix=np.flatnonzero((t>=pre['t'])&(t<end))
        lo=low_signal(x[ix,9]/9.81,dist[ix])
        real=signals.loc[rid,lap]
        yield dict(branch=branch,rid=rid,lap=lap,last=last,orders=r['orders'],rack=r['rack'],first_speed=f[2],error=f[1],z=f[-1],touch=f[0]-pre['t'],settle=event['t']-f[0],speed=event['speed'],switch_lead=end-event['t'],signal=bool(lo),force_lead=end-t[ix[lo[0]]] if lo else None,real_lead=real.remaining if last==real['last'] else None,actual_hit=real.hit if last==real['last'] else None)
if __name__=='__main__':
    out={};attempts=[];handoffs=[];pilots=[]
    for tag in ['dispatch','recover','stand','timed']:
        d=Path(tag);check(d,'pilot/frozen.sha')
        for p in sorted((d/'pilot').glob('*/*/result.json')):
            r=get(p);m=r['metrics'];x=np.load(p.with_name('trace.npz'))['flight'];key=tag+'/'+p.parts[2]
            assert np.isfinite(x).all() and np.all(np.diff(x[:,8])>=-1e-7) and abs(x[-1,8]-m['wh'])<1e-6
            assert abs(x[-1,0]-m['seconds'])<1e-6 and r['seed']==42
            if tag in ('stand','timed'):
                assert m['finished'] and m['orders']==m['delivered']==len(r['receipts']) and r['remaining_mass']==0
                h=list(handoff(r,x,key));assert len(h)==m['orders']
                handoffs.extend(h)
                pilots.append(dict(branch=key,rid=r['case'],orders=m['orders'],sec=m['seconds'],wh=m['wh'],end=x[-1,7],empty_contact=r['empty_contact']))
                continue
            a=r['attempt'];logs=a.get('log',[]);loads=get(Path('strict/scenario/R0731036316.json'))['loads']
            if m['orders']==3:loads=loads+[73.94]
            z=dict(manifest=loads,metrics=m,records=[e[:5]+[e[-1]] for e in r['records']],receipts=r['receipts'],landing=r['landing'],end=float(x[-1,7]),stages=[l['s'] for l in logs],return_path=[l[0] for l in a.get('return_log',[])],stable=a.get('stable'),off=not logs[-1]['loaded'] if logs else False,attempt_kg=logs[-1]['kg'] if logs else 0)
            if logs:assert all(abs(l['delivered']-m['kg'])<1e-6 for l in logs)
            out[key]=z
            attempts.append(dict(arm=key,orders=len(loads),**settle(loads,z),kg=m['kg'],reason=m['failure'],end=z['end'],duration=logs[-1]['t']-logs[0]['t'] if logs else None,drop=logs[0]['soc']-logs[-1]['soc'] if logs else None))
    verify_cases(out)
    Path('attempts.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    assert len(pilots)==14 and len(handoffs)==24
    for rows,key in [(pilots,'pilot'),(handoffs,'transfers'),(attempts,'attempts')]:pd.DataFrame(rows).to_csv(key+'.csv',index=False)
    print(pd.DataFrame(attempts)[['arm','signed','seconds','wh','end','drop']].round(2).to_string(index=False))
    print(pd.DataFrame(handoffs).query('last==False').groupby('branch')[['first_speed','z','switch_lead','signal','force_lead','real_lead']].median().round(3).to_string())

