"""Conditional third attempt with a 3x2 paired replay. Do not count returning without delivery as task completion."""
from pathlib import Path
import json,sys,numpy as np,pandas as pd,os
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'../E70')
from attempt_contract import settle
from advisory import observe
assert __debug__
j=json.loads(Path('../E73/attempt/cases.json').read_text())
p0=Path('../E73/attempt/recover/pilot')
rows=[];cases={}
for pair,slow,fast in [('brief','quick','short_fast'),('regular','long_slow','fast'),('delayed','delay','long_fast')]:
    v=[]
    for k,tag in enumerate([slow,fast]):
        path=next(((p0 if tag in j else Path('cross'))/tag).glob('*/result.json'))
        a=json.loads(path.read_text());m=a['metrics'];b=a['attempt']
        x=np.load(path.with_name('trace.npz'))['flight'];s=b['log']
        assert a['case']=='R0731036316' and a['seed']==42 and b['fast']==bool(k)
        assert b['pause']==(3 if pair=='brief' else 37.2) and b['delay']==(26.6 if pair=='delayed' else 0.)
        assert np.isfinite(x).all() and abs(x[-1,0]-m['seconds'])<1e-6 and abs(x[-1,8]-m['wh'])<1.e-6
        assert np.all(np.diff(x[:,8])>=-1e-7) and b['clearance']>=.5
        z=dict(manifest=j['fast']['manifest'],metrics=m,records=[e[:5]+[e[-1]] for e in a['records']],receipts=a['receipts'],landing=a['landing'],end=float(x[-1,7]),stages=[l['s'] for l in s],return_path=[l[0] for l in b['return_log']],stable=b['stable'],off=not s[-1]['loaded'],attempt_kg=s[-1]['kg'])
        assert z['records'][:7]==j['fast']['records'][:7]
        r=settle(z['manifest'],z)
        assert r['signed']==2 and not r['complete'] and not r['comparable']
        z.update(pair=pair,fast=bool(k),pause=b['pause'],delay=b['delay'],clearance=b['clearance'])
        cases[tag]=z
        ft=b['return_log'][1][1];land=b['return_log'][-1][1]
        row=dict(pair=pair,arm=tag,fast=bool(k),pause=b['pause'],delay=b['delay'],signed=r['signed'],landed=r['landed'],failure=m['failure'],seconds=m['seconds'],wh=m['wh'],end=z['end'],height=np.interp(land,x[:,0],x[:,3])-a['position'][2],skid_height=a['last_skids'][-1],contacts=a['last_skids'][3],clearance=b['clearance'],**observe(a,x))
        v.append((x,ft,row))
    l,h=v;n=min(len(l[0]),len(h[0]))
    i=np.flatnonzero(np.any(l[0][:n]!=h[0][:n],axis=1))[0]
    assert l[1]==h[1] and l[0][i,0]>l[1] and i>3000
    for x,t,r in v:
        r.update(shared_frames=i,first_delta=x[i,0]-t)
        rows.append(r)
pd.DataFrame(rows).to_csv('cross.csv',index=False,float_format='%.8f')
Path('cross.json').write_text(json.dumps(cases,allow_nan=False,indent=1))
print(pd.DataFrame(rows)[['arm','landed','seconds','end','height','first','cross','hit','window','first_delta']].round(2).to_string(index=False))

