from pathlib import Path
import numpy as np,json,shutil,tempfile,csv
from surface100 import shift
D=Path('../E79/history');j=lambda p:json.loads(p.read_text())
def tab(p):return {k['rid']:k for k in csv.DictReader(open(D/(p+'.csv')))}
ranges=tab('range_coverage');out={}
prior={r['case']:r for r in csv.DictReader(open('../E99/prediction99.csv'))}
for i,h in tab('history').items():
    row=ranges[i]
    assert h['L']==prior[i]['source'] and float(h['lead_L'])>0
    p=j(D/'plan'/(i+'.json'));d=p['d']
    delta=float(row['dh'])-p['dh'] if row['dh'] else 0.
    nav={}
    if row['available']=='True':
        alt=j(D/'range_plan'/(i+'.json'))
        assert abs(d-alt['d'])<1.e-8 and abs(alt['dh']-p['dh']-delta)<1.e-5
        for k in ['speed','light_y','heavy_y','first']:assert alt[k]==p[k]
        nav={k:alt[k] for k in ['dh','light_z','heavy_z','origin']}
    out[i]=dict(delta=delta,d=d,nav=nav)
    base=Path('../E79/scene/world')/i
    with tempfile.TemporaryDirectory(prefix='e65flight_') as td:
        for f in ('z_grid.npy','hfield.bin'):shutil.copyfile(base/f,Path(td)/f)
        shift(Path(td),j(base/'scene_meta.json'),out[i])
assert len(out)==48 and sum(bool(r['nav']) for r in out.values())==34 and sum(bool(r['delta']) for r in out.values())==40
Path('inputs100.json').write_text(json.dumps(out,allow_nan=False))
print('48 checked')
