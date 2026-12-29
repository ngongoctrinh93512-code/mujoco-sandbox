"""Independent prefix / contact / exchange checks. Joint is immutable."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
def load(folder):
    return json.loads((folder/'result.json').read_text()),np.load(folder/'trace.npz')['flight']
s=pd.read_csv('sorties.csv');rows=[];mass=[]
for base,test in [('../E68/joint','carry'),('rig','both'),('ridge','settle')]:
    for p in sorted(Path(test,'continuous').glob('*_archive_keep')):
        q=Path(base,'continuous',p.name)
        if not (p/'result.json').exists() or not (q/'result.json').exists():continue
        a,x=load(q);b,y=load(p)
        for f in ('config','home','case','policy','seed','camera','position','orders','known'):assert a[f]==b[f],(base,test,f)
        if test=='settle':
            ta=a['approaches'][0][1];tb=b['approaches'][0][1]
        else:
            ta=a['receipts'][0][0];tb=b['receipts'][0][0]
            assert a['receipts'][0]==b['receipts'][0]
        assert ta==tb
        prefix=x[x[:,0]<ta];assert np.array_equal(prefix,y[y[:,0]<tb])
        rows.append(dict(base=Path(base).name,test=test,rid=a['case'],seconds=ta,frames=len(prefix)))
for test in ('carry','both','descent'):
    for p in sorted(Path(test,'continuous').glob('R*/result.json')):
        a=json.loads(p.read_text())
        z=[r for r in a['mass_log'] if r['action']=='land'];assert len(z)<=1
        m=a['metrics'];b=z[0] if z else {}
        bad=bool(z and (b['speed']>.5 or b['offset']>2.5))
        mass.append(dict(arm=test,rid=a['case'],finished=m['finished'],remaining=a['remaining_mass'],clearance=a['return_clearance'],contact=bool(z),fast_or_far=bad,speed=b.get('speed'),offset=b.get('offset')))
r=pd.DataFrame(rows);m=pd.DataFrame(mass)
if '--final' in sys.argv:
    assert r.groupby('test').size().to_dict()==dict(carry=43,both=43,settle=53)
    assert len(m)==129
r.to_csv('identical.csv',index=False);m.to_csv('handoffs.csv',index=False)
print(r.groupby('test').frames.agg(['sum','size']))
print(m.groupby('arm').agg(finished=('finished','sum'),remaining_kg=('remaining','sum'),contact=('contact','sum'),invalid=('fast_or_far','sum'),max_speed=('speed','max'),min_clear=('clearance','min')).round(3))
for a,b in [('rig','monitor')]:
    p=Path('R4511853386_archive_keep');r1,x=load(Path(a,'continuous',p));r2,y=load(Path(b,'probe',p))
    assert np.array_equal(x,y) and r1['metrics']==r2['metrics']
out=[]
for p in sorted(Path('gentle/trial').glob('R*')):
    a,x=load(p)
    z=a['mass_log'][-1];assert z['action']=='land' and z['ticks']>=100 and z['speed']<=.5 and z['offset']<=2.5 and a['remaining_mass']==0 and a['metrics']['finished']
    out.append(dict(arm='gentle',rid=a['case'],contact=z['first'][-1],release_speed=z['speed'],offset=z['offset'],elapsed=z['elapsed'],ticks=z['ticks'],wh=a['metrics']['wh'],seconds=a['metrics']['seconds']))
    if (Path('both/trial')/p.name).exists():
        r,y=load(Path('both/trial')/p.name)
        assert np.array_equal(x[x[:,0]<a['points'][-1][0]],y[y[:,0]<r['points'][-1][0]])
        e=r['mass_log'][-1]
        out.append(dict(arm='both',rid=a['case'],contact=e['speed'],release_speed=e['speed'],offset=e['offset'],elapsed=None,ticks=None,wh=r['metrics']['wh'],seconds=r['metrics']['seconds']))
pd.DataFrame(out).to_csv('gentle.csv',index=False)
shapes=[]
for p in sorted(Path('shapes').glob('*_R*.json')):
    arm,rid=p.stem.split('_');x=json.loads(p.read_text());u=[q for q in x if q['phase']=='DESCEND_HOOK_B']
    shapes.append(dict(rid=rid,arm=arm,hook=x[-1]['phase']=='LIFT_OFF_B',samples=len(u),contact=sum(bool(q['contact']) for q in u),max_bend=max(q['angle'] for q in u),offset=np.linalg.norm(x[-1]['chain'][-1][:2]),t=x[-1]['t']))
pd.DataFrame(shapes).to_csv('shapes.csv',index=False)

