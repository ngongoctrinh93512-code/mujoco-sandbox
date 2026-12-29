"""Compact outputs for landing, speed, visual alignment, and per-input provenance."""
from bank import *
import csv,platform
def reduce(a):
    tr=a['trace']
    land=[r for r in tr if r[1]=='LAND_A']
    return dict(kg=a['raw_kg'],net=a['net_yuan_per_h_schemeA'],elapsed=a['total_time_s'],passed=a['safe_pass'],
          soc=a['end_soc_pct'],reason=a['failure_reason'],viol=a['violations'],
          landing_s=land[-1][0]-land[0][0] if land else None,soc_at_start=land[0][7] if land else None,
          radar_end=land[-1][5] if land else None)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    def write(name,rows):
        with open('results/'+name+'.csv','w') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    rec=[]
    for f in sorted(Path('results/echo').glob('*.json')):
        d=json.load(open(f))
        for spec,p in [('echo',f),('base',Path('results/bank')/f.name)]:
            if not p.is_file():continue
            a=json.load(open(p));rec.append(dict(site=d['site'],b=d['b'],i=d['i'],spec=spec,bias=d['start_residual'],**reduce(a)))
    write('landing',rec)
    summary=[]
    for s in DEV+TEST:
        r=json.load(open(f'results/bank/{s}_0_0.json'))
        env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**case(s,0))
        env.reset(seed=case(s,0)['seed'])
        v=json.load(open(f'render/{s}/verify.json'))
        delta=r['trace'][0][4]-env._pad_A_pos[2]-r['trace'][0][5]
        summary.append(dict(site=s,bias=delta,diff_A=v['pad_A_raycast_z']-env._pad_A_pos[2],
            diff_B=v['pad_B_raycast_z']-r['pad'][2],**reduce(r)))
    write('probe',summary)
    base=Path(os.environ['BASE'])
    files=[x for x in (base/'src').glob('*.py')]+[Path(eg.__file__),SCENES_20_DIR/'manifest_20sites.json']
    files+=list((base/'data/full_545_v26').glob('full_v26_*json*'))
    files+=list((base/'src/scene_builder_pkg').glob('*.py'))
    files+=list((base/'out/dit5b_545full').glob('*.pt'))
    src={str(f):digest(f) for f in files if f.is_file()}
    raw=sorted(Path('results/bank').glob('*.json'))+sorted(Path('results/echo').glob('*.json'))+sorted(Path('results/fresh').glob('*.json'))
    assert len(raw)==976
    weights={str(p):digest(p) for p in Path('encoder').glob('*.pt')}
    import mujoco,pandas
    Path('results/provenance.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,mujoco=mujoco.__version__,pandas=pandas.__version__,sources=src,weights=weights,raw={str(f):digest(f) for f in raw}),indent=1))
    print(len(raw),len(rec),'verified')
if __name__=='__main__':main()
