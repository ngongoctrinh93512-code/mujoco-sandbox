"""Collect modern development sensors for exactly the 18 prior conditions.
No GPU, no blind requests, no new roster. Score simulator feedback separately.
"""
from pathlib import Path
import os,json,numpy as np,hashlib,time,concurrent.futures as cf
D=Path(os.getenv('MODERN_DIR','cmdp_collect9'))
def check():
    for line in (D/'inputs.sha256').read_text().splitlines():
        h,f=line.split()
        p=Path(__file__) if f=='code/cmdp_collect9.py' else Path(f)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h,f
    files=sorted(Path('cmdp_dynamic5').glob('A*_?.json'))
    assert len(files)==18
    return files
def record(file):
    from cmdp_states import ego14,canonical
    dev=json.loads(file.read_text())
    site=dev['site'];k=dev['k']
    assert site in ['A0009_S0026','A0034_S0081','A0058_S0132'] and k in range(6)
    assert dev['conditions']['seed']==dev['seed'] and dev['seed']>90000000
    assert not dev['conditions']['god_view_lookahead']
    # Reuse the V7 sensor-only controller and receipt rules. Lock exact historical
    # starting setpoints (instead of the four-site common contest dispatch).
    raw=Path('code/cmdp_sim7.py').read_text()
    def change(before,after):
        nonlocal raw
        assert raw.count(before)==1
        raw=raw.replace(before,after)
    change("file=OUT/f'{site}_{mode}.json'","file=dest")
    change(raw[raw.index('    seed=9010201'):raw.index('    env=make_env')],"    seed=dev['seed'];kw=dev['conditions']\n")
    change('h,v,m=SITES[site]','h,v,m=dev["initial"]')
    change("    m=decide(json.loads(Path('cmdp_start7/fit.json').read_text()),d,dz,m)","    assert dev['physics']==SHA")
    change("    out=dict(use_meter","    out=dict(k=dev['k'],use_meter")
    change("            goal,log=planner.decide(history,loaded,mass,goal)",'''
            e=ego14(history[-1],dict(mass=mass,loaded=loaded,rad0=history[max(0,len(history)-161)][6],
                ten_std=np.std([history[max(0,len(history)-1-j*10)][12] for j in range(5)])))
            prev=canonical(d,x,terrain,loaded,mass,h+goal[0],goal[1])
            goal,log=planner.decide(history,loaded,mass,goal)
            issued=canonical(d,x,terrain,loaded,mass,h+goal[0],goal[1])
            public.append((len(sequence),t,e,prev,issued,log['bin'],len(legs),int(o['lap']),float(o['power_kw']),float(log['remaining'])))
''')
    change('        u=ramp.at(t);actual=', '''        # Post-command read-only instruments and scores. Neither buffer feeds the controller.
        sequence.append([t,len(legs)-1,x,y,alt-sample_coarse_30m_bare_dem(env,x,y),
            row[5],row[4],row[6],row[7],row[12],row[11],row[3],row[13]])
        labels.append([env._total_energy_wh,env._last_canopy_clearance_m,o['swing_deg'],o['tension_N'],
            env._ground_z(x,y)+env._effective_canopy_h(x,y)-sample_coarse_30m_bare_dem(env,x,y),
            env._n_tension_over_rated])
        u=ramp.at(t);actual=''')
    dest=D/file.name
    assert not dest.exists()
    public=[];sequence=[];labels=[]
    namespace=dict(dev=dev,dest=dest,public=public,sequence=sequence,labels=labels,ego14=ego14,canonical=canonical)
    exec(compile(raw,'<motion9_v7_collect>','exec'),namespace)
    namespace['execute']((site,'sensors'))
    r=json.loads(dest.read_text())
    assert all(r[key]==dev[key] for key in ('seed','conditions','physics','d','dz','initial'))
    rows=np.asarray(sequence,float);targets=np.asarray(labels,float)
    assert np.isfinite(rows).all() and np.isfinite(targets).all()
    fields=dict(zip(('row','t','ego','previous','act','bin_id','leg_id','lap','power_kw','left'),map(np.stack,zip(*public))))
    assert np.all(rows[fields['row'],0]==fields['t'])
    assert len(public)==sum(len(l['commands']) for l in r['legs'])
    np.savez_compressed(dest.with_suffix('.npz'),**fields,rows=rows,group=r['seed'])
    np.savez_compressed(dest.with_suffix('.scores.npz'),targets=targets)
    return file.stem,len(public),r['laps'],sum(o['contact'] for o in r['release']),r['true_phys_collision']
if __name__=='__main__':
    files=check()
    start=time.monotonic()
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as pool:
        for i,q in enumerate(cf.as_completed(pool.submit(record,f) for f in files),1):
            print(i,q.result(),round(time.monotonic()-start,1),flush=True)
    print('DONE',flush=True)
