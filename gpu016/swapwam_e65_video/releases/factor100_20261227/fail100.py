"""Replay an already closed failed scene, require exact equality before reporting the event."""
from pathlib import Path
import json,sys,os,subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
def replay(p):
    a=json.loads(p.read_text());arm=a['arm']
    assert arm in ('surface','nav','double') and not a['metrics']['finished']
    sys.path.insert(0,str(Path('alt100_'+arm).resolve()))
    from env84 import Visual84
    from pilot83 import Pilot
    from target import digest
    import zhushan_env.env_gym as engine
    assert engine.COLLISION_CLEARANCE_M==.5
    h=Visual84(a['case']);pilot=Pilot([0,0]);traj=[]
    try:
        o,info=h.reset(seed=42)
        for j,expected in enumerate(a['log']):
            cmd=pilot.step(o)
            assert [j,digest(o),cmd,float(o['instruments'][6])]==expected
            o,r,done,trunc,info=h.step(cmd)
            e=h.env.e
            if done:break
        assert done and not trunc and j+1==len(a['log'])
        out=h.env.audit()
        assert out['metrics']==a['metrics']
        pos,_,vel,_=e._get_uav_state()
        tip,v=e._get_site_pos_vel(e._hook_tip_id,e._hook_body_id)
        world=h.env.world79['B']
        light=e.light_clear.get(1)
        approach=e.contact70.get(1)
        sight=h.env.optic.sights['B']
        z=e._ground_z(*tip[:2])
        agl=tip[2]-z
        failure=a['metrics']['failure']
        if failure=='return_clearance':assert light[0]<.5 or light[3]>0
        if failure=='approach_clearance':assert approach[4]>0 or approach[1]>0
        if failure=='unconfirmed_B':assert sight.lock is None
        c=dict(case=a['case'],arm=arm,sha=hashlib.sha256(p.read_bytes()).hexdigest(),failure=failure,phase=e._phase,substage=getattr(e,'_hook_substage',''),t=e._t_s,loaded=e._is_loaded,cruise_min=light[0] if light else None,approach_min=approach[3] if approach else None,contact=bool((light and light[3]>0) or (approach and approach[1]>0)),end_hook=agl,tip_xy=float(np.linalg.norm(tip[:2]-world[:2])),body_xy=float(np.linalg.norm(pos[:2]-world[:2])),tip_vz=v[2],vz=vel[2],sight=bool(sight.lock is not None),frames=len(sight.log),lock_xy=float(np.linalg.norm(e._pad_B_pos[:2]-world[:2])),target_error=e._pad_B_pos[2]-world[2],local_rise=z-world[2],endpoint_dz=tip[2]-world[2],dz_lag=pos[2]-tip[2])
        assert abs(c['endpoint_dz']-c['local_rise']-c['end_hook'])<1.e-7
        (Path('fail100')/p.name).write_text(json.dumps(c,default=lambda x:x.item(),allow_nan=False))
        print(c['case'],arm,failure,round(agl,3),round(c['tip_xy'],2),c['sight'],flush=True)
    finally:h.close()
def run(p):
    if (Path('fail100')/p.name).exists():
        assert json.loads((Path('fail100')/p.name).read_text())['sha']==hashlib.sha256(p.read_bytes()).hexdigest()
    else:subprocess.run([sys.executable,'-Bu',__file__,'one',str(p)],check=True)
if __name__=='__main__':
    if sys.argv[1]=='one':replay(Path(sys.argv[2]))
    else:
        host=sys.argv[1];rows=json.load(open('audit100'+host+'.json'));assert len(rows)==72
        tasks=[Path('runs100')/r['path'] for r in rows if not r['success']]
        Path('fail100').mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:list(pool.map(run,tasks))
        print('failed replays fully reproduced',len(tasks),flush=True)
