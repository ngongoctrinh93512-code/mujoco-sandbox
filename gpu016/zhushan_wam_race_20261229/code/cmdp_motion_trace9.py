"""Replay the 18 archived training flights without changing controls.
Capture onboard 2 Hz states, for supervised motion labels only.
"""
from pathlib import Path
import os,json,numpy as np,hashlib,time,concurrent.futures as cf
D=Path(os.getenv('TRACE_DIR','cmdp_motion9'))
def validate():
    for line in (D/'inputs.sha256').read_text().splitlines():
        h,f=line.split()
        p=Path(__file__) if f=='code/cmdp_motion_trace9.py' else Path(f)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h,f
    files=sorted(Path('cmdp_dynamic5').glob('A*_?.json'))
    assert len(files)==18
    return files
def replay(p):
    import cmdp_drop6 as run
    from cmdp_split import make_env
    dst=D/(p.stem+'.npz')
    assert not dst.exists()
    recorded=[];ref=json.loads(p.read_text())
    assert ref['site'] in ['A0009_S0026','A0034_S0081','A0058_S0132'] and ref['mode']=='sensors'
    assert ref['physics']==run.SHA and ref['control_hz']==20 and ref['substeps']==25
    def factory(**kw):
        env=make_env(**kw)
        episode=env.run_episode
        def wrap(policy,*args,**opts):
            step=policy.step_control
            leg=-1;tick=0;last=None
            def observe(o):
                nonlocal leg,tick,last
                phase=o['phase']
                if phase in (run.GO,run.BACK):
                    if phase!=last:leg+=1;tick=0
                    if tick%10==0:
                        t=o['t_s'];x,y,h=o['uav_pos'];vx,vy,vz=o['uav_vel']
                        assert abs(ref['legs'][leg]['entry']+tick*.05-t)<1e-5
                        dem=run.sample_coarse_30m_bare_dem(env,float(x),float(y))
                        recorded.append((t,leg,x,y,h-dem,np.hypot(vx,vy),vz,o['radar_obs_m'],
                            o['radar_locked'],o['tension_N'],o['swing_deg'],o['soc_pct'],o['power_kw']))
                    tick+=1
                last=phase
                return step(o)
            policy.step_control=observe
            return episode(policy,*args,**opts)
        env.run_episode=wrap
        return env
    run.make_env=factory
    run.D=D
    _,n,_=run.job(p)
    a=np.array(recorded,dtype=np.float64)
    assert np.isfinite(a).all()
    assert len(np.unique(a[:,1]))==len(ref['legs'])
    np.savez_compressed(dst,rows=a,group=ref['seed'])
    return (p.stem,len(a),n)
if __name__=='__main__':
    files=validate()
    start=time.monotonic()
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as pool:
        for i,q in enumerate(cf.as_completed(pool.submit(replay,f) for f in files),1):
            print(i,q.result(),round(time.monotonic()-start,1),flush=True)
    print('DONE',flush=True)
