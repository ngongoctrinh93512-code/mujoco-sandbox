"""Validate a known unproductive third trip under E73. No future delivery credit."""
import sys,json,csv,math,os,hashlib
from pathlib import Path
from copy import deepcopy
import numpy as np
here=Path(__file__).resolve().parent
os.chdir(here)
assert __debug__
p=here.parent.parent/'E70'
if not (p/'attempt_contract.py').exists():p=Path('/data/swapwam_e65_video/releases/clearance_20261227')
sys.path.insert(0,str(p))
from attempt_contract import settle
def read(f):return json.loads(Path(f).read_text())
def extract():
    folder=Path('recover')
    for manifest in ['frozen.sha','results.sha']:
        for line in (folder/manifest).read_text().splitlines():
            h,f=line.split(None,1)
            assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==h,f
    archive='R0731036316_archive_keep'
    base=Path('../rate/continuous')/archive
    src=read(base/'result.json')
    root=folder/'pilot'
    out={}
    loads=read(folder/'scenario/R0731036316.json')['loads'][:2]
    old=np.load(base/'trace.npz')['flight']
    end=src['records'][6][0]
    assert src['records'][6][1]=='receipt'
    for name in ['base','extra','quick','delay','fast']:
        d=base if name=='base' else root/name/archive
        a=read(d/'result.json');x=np.load(d/'trace.npz')['flight']
        assert a['seed']==42 and a['case']==src['case']
        for y,b in zip(a['records'][:7],src['records'][:7]):
            assert y[1:4]==b[1:4] and np.allclose(y[:1]+y[4:],b[:1]+b[4:],atol=1e-6,rtol=0)
        assert np.allclose(old[old[:,0]<=end+1e-6],x[x[:,0]<=end+1e-6],atol=1e-6,rtol=0)
        m=a['metrics'];u=a.get('attempt',{});log=u.get('log',[])
        assert np.isfinite(x).all() and np.all(np.diff(x[:,8])>=-1e-7) and abs(x[-1,8]-m['wh'])<1e-6 and abs(x[-1,0]-m['seconds'])<1e-6
        z=dict(manifest=loads+([73.94] if name!='base' else []),metrics=m,records=[e[:5]+[e[-1]] for e in a['records']],receipts=a['receipts'],landing=a['landing'],end=float(x[-1,7]),stages=[l['s'] for l in log],return_path=[l[0] for l in u.get('return_log',[])],stable=u.get('stable'),off=not log[-1]['loaded'] if log else False,attempt_kg=log[-1]['kg'] if log else 0)
        if log:
            assert all(abs(l['delivered']-m['kg'])<1e-6 for l in log)
            assert u['clearance']>=.5
            z.update(duration=log[-1]['t']-log[0]['t'],drop=log[0]['soc']-log[-1]['soc'],clearance=u['clearance'])
        out[name]=z
    Path('cases.json').write_text(json.dumps(out,indent=2,allow_nan=False))
def audit(data):
    assert set(data)=={'base','extra','quick','delay','fast'}
    ref=data['base']
    assert ref['manifest']==data['extra']['manifest'][:2]
    ans=[]
    for k,z in data.items():
        for y,b in zip(z['records'][:7],ref['records'][:7]):
            assert y[1:4]==b[1:4] and np.allclose(y[:1]+y[4:],b[:1]+b[4:],atol=1e-6,rtol=0)
        if k!='base':assert z['records'][:7]==data['extra']['records'][:7]
        if k!='base':assert z['manifest']==data['extra']['manifest']
        s=settle(z['manifest'],z)
        if k not in ('base','extra'):
            assert s['signed']==2 and not s['complete'] and not s['comparable'] and z['clearance']>=.5
        ans.append(dict(arm=k,signed=s['signed'],returned=s['landed'],complete=s['complete'],seconds=s['seconds'],wh=s['wh'],end=z['end'],time_error=s['seconds']-545.2,pp_error=z['end']-16,local_seconds=z.get('duration'),local_pp=z.get('drop')))
    return ans
if __name__=='__main__':
    if '--extract' in sys.argv:extract()
    data=read('cases.json');rows=audit(data)
    if '--extract' in sys.argv:
        with open('result.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    check=list(csv.DictReader(open('result.csv')))
    assert len(check)==len(rows)
    for x,y in zip(check,rows):
        for k,v in y.items():
            if type(v)==float:assert abs(v-float(x[k]))<1.e-6
            else:assert x[k]==('' if v is None else str(v))
    for edit in [lambda x:x['metrics'].update(finished=True),lambda x:x.update(stable=99),lambda x:x['records'].pop(-2),lambda x:x.update(off=False)]:
        q=deepcopy(data);edit(q['delay'])
        try:audit(q)
        except (AssertionError,ValueError):continue
        raise AssertionError('invalid delivery')
    print('PASS',len(check),'conditions and four negative controls')
