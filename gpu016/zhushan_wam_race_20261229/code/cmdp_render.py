"""Standardized camera observations at fixed public route positions. Only past positions in each clip."""
import sys,os,json,subprocess as sp,concurrent.futures as cf
from pathlib import Path
import numpy as np
from bank import DEV,TEST,SCENES_20_DIR,MENU
from canonical_io_v26 import action_to_tokens_16x7_canonical
pkg=Path(os.environ['BASE'])/'src/scene_builder_pkg'
sys.path.insert(0,str(pkg))
from terrain_v26 import build_terrain_v26_grids
root=Path.cwd()
old=Path('/data/zhushan_policy_20261229')
from second import EXTRA,NEW,ALL
blender=old/'tools/blender-4.5.9-linux-x64/blender'
from cmdp_split import PILOT,make_env
from bank import sample_coarse_30m_bare_dem
SITES=['A0009_S0026','A0034_S0081','A0058_S0132',PILOT]
def prepare():
    out={};jobs=[]
    for s in SITES:
        env=make_env(site=s,seed=91201,start_soc_pct=97.,wind_ms=2.6,wind_dir_deg=45.,gust_amp_ms=.7,alt_limit_regime="empirical_t100s_2026_gen3")
        env.reset(seed=91201);d=float(env.d_m)
        out[s]={}
        for leg in ['out','back']:
            loaded=leg=='back'
            positions=list(map(float,np.arange(0,d-10.,40.)))
            out[s][leg]=positions
            for j,x0 in enumerate(positions):
                traj=[]
                for k in range(17):
                    p=max(0.,x0-5.*(16-k));x=d-p if loaded else p
                    z=sample_coarse_30m_bare_dem(env,x,0.)+(37 if loaded else 35)
                    traj.append(dict(t_s=k/2.,uav_pos=[x,0.,float(z)],is_loaded=loaded,yaw_deg=180. if loaded else 0.))
                jobs.append((s,leg,j,traj))
        env.close()
    dst=Path("code/cmdp_frames.json")
    if dst.exists():assert json.loads(dst.read_text())==out
    else:dst.write_text(json.dumps(out))
    return sorted(jobs,key=lambda a:(a[2],a[1]))
def render(j):
    site,leg,idx,traj=j
    dest=root/'panorama'/'cmdp'/site/f'{leg}_{idx}'
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'traj.json').write_text(json.dumps(dict(trajectory=traj),allow_nan=False))
    blend=(old/'render' if site!=PILOT else root/'cmdp_split')/site/'scene.blend'
    if not (dest/'done').exists():
        cmd=[blender,'-b','--factory-startup','-t','2','--python-exit-code','41','-P',root/'code/transfer_blender.py','-P',
              pkg/'render_trajectory_v26.py','--','--blend',blend,'--traj-json',dest/'traj.json','--out-mp4',dest/'view.mp4',
             '--out-report',dest/'view.json','--width','320','--height','160','--fps','2','--pitch-deg','-25',
             '--heading-mode','explicit_yaw','--engine','CYCLES','--device','CPU','--samples','3','--threads','2',
             '--codec','libx264','--no-payload','--no-airframe']
        with (dest/'blender.log').open('w') as log:
            sp.run(cmd,stdout=log,stderr=sp.STDOUT,check=True,env={**os.environ,'PYTHONPATH':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'})
        info=sp.check_output(['ffprobe','-loglevel','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate','-of','csv=p=0',dest/'view.mp4'],text=True).strip()
        assert info=='2/1,17'
        (dest/'done').write_text(info)
    return site,leg,idx
if __name__=='__main__':
    jobs=prepare()
    print(len(jobs),flush=True)
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv("N_WORKERS","10"))) as pool:
        for i,k in enumerate(pool.map(render,jobs),1):print(i,k,flush=True)
    print('DONE',len(jobs),flush=True)
