"""Render each distinct quantized RGB pose once off-line on CPU. No depth passes."""
from cmdp_render import root,old,blender,pkg,make_env,sample_coarse_30m_bare_dem
from cmdp_camera_path6 import D
from pathlib import Path
import numpy as np,json,subprocess as sp,concurrent.futures as cf,hashlib,time,os
def jobs():
    req=json.loads((D/'keys.json').read_text())
    jobs=[]
    for s in sorted(set(v[0] for v in req)):
        assert s in ('A0009_S0026','A0034_S0081','A0058_S0132')
        env=make_env(site=s,seed=91201,start_soc_pct=97.,wind_ms=2.6,wind_dir_deg=45.,gust_amp_ms=.7,alt_limit_regime="empirical_t100s_2026_gen3")
        env.reset(seed=91201)
        data=[]
        for i,(site,leg,index,b) in enumerate(req):
            if site!=s:continue
            loaded=leg=='back'
            x=env.d_m-5*index if loaded else 5*index
            z=sample_coarse_30m_bare_dem(env,x,0.)+b*5.
            data.append((i,dict(uav_pos=[x,0.,float(z)],is_loaded=loaded,yaw_deg=180. if loaded else 0.)))
        for j in range(0,len(data),25):jobs.append((s,data[j:j+25]))
        env.close()
    return jobs
def render(job):
    s,data=job
    target=root/'panorama'/'pose6'/str(data[0][0])
    target.mkdir(parents=True,exist_ok=True)
    traj=[dict(t_s=k*.5,**v) for k,(i,v) in enumerate(data)]
    saved=target/'traj.json'
    if saved.exists():assert json.loads(saved.read_text())['trajectory']==traj
    saved.write_text(json.dumps(dict(trajectory=traj),allow_nan=False))
    blend=old/'render'/s/'scene.blend'
    done=target/'done.json'
    if not done.exists():
        cmd=[blender,'-b','--factory-startup','-t','2','--python-exit-code','41','-P',root/'code/transfer_blender.py',
              '-P',root/'code/cmdp_bmp6.py','-P',pkg/'render_trajectory_v26.py','--','--blend',blend,
              '--traj-json',saved,'--out-mp4',target/'unused.mp4','--out-report',target/'view.json',
              '--width','320','--height','160','--fps','2','--pitch-deg','-25','--heading-mode','explicit_yaw',
              '--engine','CYCLES','--device','CPU','--samples','3','--threads','2','--codec','libx264','--no-payload','--no-airframe']
        with (target/'blender.log').open('w') as log:
            sp.run(cmd,stdout=log,stderr=sp.STDOUT,check=True,env={**os.environ,'POSE_DIR':str(target),'PYTHONPATH':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'})
        rows=[]
        for j,(i,v) in enumerate(data):
            f=target/f'{j}.bmp'
            raw=f.read_bytes()
            assert raw[:2]==b'BM' and len(raw)>=320*160*3
            rows.append([i,str(f.relative_to(root)),hashlib.sha256(raw).hexdigest(),v])
        done.write_text(json.dumps(rows))
    return json.loads(done.read_text())
if __name__=='__main__':
    tasks=jobs();start=time.time()
    print('render',len(tasks),flush=True)
    rows=[]
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as pool:
        for n,q in enumerate(cf.as_completed([pool.submit(render,j) for j in tasks])):
            rows+=q.result()
            print(n+1,len(tasks),len(rows),round(time.time()-start,1),flush=True)
    assert sorted(q[0] for q in rows)==list(range(len(json.loads((D/'keys.json').read_text()))))
    (D/'manifest.json').write_text(json.dumps(sorted(rows)))
    print('DONE',flush=True)
