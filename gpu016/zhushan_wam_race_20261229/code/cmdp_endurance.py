"""Same cmdp_guard sensors policy. Only starting kg and loaded cruise reference differ."""
from pathlib import Path
import os,json,hashlib,sys,concurrent.futures
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HIP_VISIBLE_DEVICES']=''
os.environ['IX_VISIBLE_DEVICES']=''
ROOT=Path('cmdp_endurance')
SITES=('A0058_S0132','DIKOU_XIELONGGANG')
BASE=[(None,12.5),(68.,11.),(60.,12.),(50.,11.)]
# Exploratory follow-up. Restrict commands to 8 m/s to probe swing; choose
# two masses per site using only the first-stage energy and safety margins.
GRID={SITES[0]:BASE+[(55.,8.),(50.,8.)], SITES[1]:BASE+[(42.,8.),(38.,8.)]}
HASH={'cmdp_guard.py':'64c9cae0f5b915bcf1880f773170462dcbe7addec904f9251f5de959b86af3d3',
      'cmdp_resource2.py':'1e00767061bb87f7ae8fd5fd281e7adc00e7e4e22131f38b399a2b78eedb6b02',
      'cmdp_policy3.py':'554cf593b74d1351b93f312773cb0284e46f9c996735781134765b02ac959b26'}
def trial(job):
    site,i=job
    import cmdp_guard as guard
    folder=ROOT/f'case{i}'
    folder.mkdir(exist_ok=True,parents=True)
    guard.OUT=folder
    kg,v=GRID[site][i]
    baseline=json.loads((Path('cmdp_guard')/(site+'_sensors.json')).read_text())
    h,_,old_kg=baseline['initial']
    guard.SITES[site]=(h,v,old_kg if kg is None else kg)
    name=guard.execute((site,'sensors'))
    d=json.loads((folder/name).read_text())
    assert d['conditions']==baseline['conditions'] and d['physics']==baseline['physics']
    assert d['seed']==baseline['seed'] and d['initial'][0]==h
    assert d['control_hz']==20 and d['substeps']==25
    p=d['decisions'][0]['plan'] if d['decisions'] else {}
    print(site,i,d['initial'],d['laps'],d['safe_pass'],d['end_soc_pct'],d['clearance'],d['swing'],d['finance']['bottleneck']['rate'],p.get('available_wh'),p.get('next_wh'),flush=True)
    return name
def run():
    for f,h in HASH.items():assert hashlib.sha256((Path('code')/f).read_bytes()).hexdigest()==h
    todo=[(s,i) for s in SITES for i in range(len(GRID[s])) if not (ROOT/f'case{i}'/(s+'_sensors.json')).exists()]
    assert sum(map(len,GRID.values()))<=12
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4,int(os.environ.get('N_WORKERS','4')))) as pool:
        for f in concurrent.futures.as_completed([pool.submit(trial,j) for j in todo]):f.result()
    print('DONE',flush=True)
if __name__=='__main__':run()
