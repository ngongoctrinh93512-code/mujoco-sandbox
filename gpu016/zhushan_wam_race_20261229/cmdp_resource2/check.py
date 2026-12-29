"""Pure accounting and replay assertions. Diagnostic section consumes only logged pilot decisions."""
from pathlib import Path
import sys,csv,json,math,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'code'))
from cmdp_resource2 import Resource,energy,inverse,load
from cmdp_finance import rate
m,_=load()
for p in range(101):
    assert abs(inverse(energy(p,m),m)-p)<1e-9
def event(sw=18.,soc=72.):
    forecast=[dict(loaded=True,mean=[[12.,18.,14.],[14.,20.,25.],[16.,21.,41.]],
        upper=[[20.,32.,19.],[21.,41.,34.],[22.,45.,50.]],sw=sw,ten=950.,power=16.,v=10.)]
    return Resource(350.,105.,10.,35.,82.).plan(146.,500.,soc,82.,forecast)
assert event(28.)['action']=='swap_battery'
assert event(18.,17.)['action']=='swap_battery'
r=event()
assert r['action']=='continue' and r['soc_lower']>=16.
assert r['bottleneck']==rate(r['planned_kg'],r['planned_s'],r['planned_wh'],'bottleneck')
rows=list(csv.DictReader((D/'observed.csv').open()))
assert len(rows)==43
for r in rows:
    if r['action']=='continue':
        assert float(r['p_safe'])>=.94 and float(r['soc_lower'])>=16
        assert float(r['available_wh'])>=float(r['required_wh'])
    if r['forced_end']=='1':assert r['action']=='swap_battery'
four=[r for r in rows if r['lap']=='3' and r['old']=='continue']
print('logged fourth',len(four),'retained',sum(r['action']=='continue' for r in four))
print('logged dispatches',sum(r['old']=='continue' for r in rows),'accepted',sum(r['action']=='continue' for r in rows))
# After the model is fitted and locked. Never use a pilot response as a training feature.
if '--diagnose' in sys.argv:
    before=hashlib.sha256((D/'model.json').read_bytes()).hexdigest()
    result=[]
    for p in sorted((D.parent/'cmdp_pilot').glob('A0009_S0026_*.json')):
        src=json.loads(p.read_text())
        for i,r in enumerate(src['decisions'][:3],1):
            result.append(dict(mode=src['mode'],lap=i,t=r['t'],wh=r['wh'],soc=r['soc'],stock=r['stock'],chosen=r['chosen'],
                               budget_before_landing_wh=energy(r['soc'],m)-energy(16.,m)))
    assert len(result)==12
    with (D/'pilot_prefix.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    assert hashlib.sha256((D/'model.json').read_bytes()).hexdigest()==before
print('PASS')
