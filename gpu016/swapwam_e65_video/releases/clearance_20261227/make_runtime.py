"""Export executable retrospective branches separately from held outcomes. No native trajectory, GPS or media."""
from pathlib import Path
import csv,json,shutil,hashlib
out=Path('runtime')
out.mkdir(exist_ok=True)
def put(f,v):f.write_text(json.dumps(v,allow_nan=False,sort_keys=True,ensure_ascii=False))
def read(f):return json.loads(f.read_text())
old=Path('../E66/policy')
base=Path('guided')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for tag in ('guided','strict','paced','align','gentle','timed','damped','speed'):
    p=Path(tag);d=out/tag;d.mkdir(exist_ok=True)
    for name in ['change.py','dock.py','fix_env.py','limited.py','objective.py','rig.py','test_fix.py','topology.py','touch_fix.py','homes.json','missing.py.txt']:
        assert sha(p/name)+'  '+name in (p/'frozen.sha').read_text().splitlines()
        shutil.copyfile(p/name,d/name)
    for name in ['inputs.sha','homes.json']:assert (p/name).read_bytes()==(base/name).read_bytes()
    assert (p/'scenario').resolve()==(base/'scenario').resolve()
    rows=list(csv.DictReader((p/'audit.csv').open()))
    if tag in ('align','gentle','speed'):
        allowed={p.parent.name.split('_')[0] for p in (p/'continuous').glob('*/result.json')}
        assert len(allowed)==10
        rows=[v for v in rows if v['rid'] in allowed]
    put(d/'jobs.json',{r['rid']:int(r['orders']) for r in rows if r['over100']=='False'})
paths={}
for v in (base/'inputs.sha').read_text().splitlines():
    h,f=v.split(None,1)
    assert sha(base/f)==h
    if f.startswith('scenario/'):
        target=out/f;target.parent.mkdir(exist_ok=True)
        a=read(base/f)
        assert a.keys()=={'hold','loads','caps','params'}
        a['params']={k:{field:u[field] for field in ('vmean','up','down','h_target')} for k,u in a['params'].items()}
        put(target,a)
    else:
        if f.startswith('cases/') or f.endswith('inputs.json'):
            keys=('d_m','soc_start') if f.endswith('inputs.json') else ('light_xy','height_profile','loaded_z','loaded_xy','loaded_speed')
            assert all(read(old/f)[k]==read(base/f)[k] for k in keys)
        else:assert sha(old/f)==h
        paths[f]=sha(old/f)
put(out/'sources.json',paths)
print('verified',len(paths))

