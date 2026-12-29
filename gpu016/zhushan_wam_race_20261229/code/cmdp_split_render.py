"""Evaluator-only scene build or rendering of an already observed trajectory prefix.
Only view.mp4 is an input to the encoder. All other files are evaluator-private.
"""
import hashlib,json,os,subprocess as sp,sys
from pathlib import Path
import numpy as np
from cmdp_split import PILOT,scene_dir,make_env

root=Path.cwd()
dest=root/'cmdp_split'/PILOT
pkg=Path(os.environ['BASE'])/'src/scene_builder_pkg'
blender=Path('/data/zhushan_policy_20261229/tools/blender-4.5.9-linux-x64/blender')
sys.path.insert(0,str(pkg))


def run(task,argv):
    threads=str(int(os.environ.get('BLENDER_THREADS','3')))
    args=[blender,'-b','--factory-startup','-t',threads,'--python-exit-code','41','-P',
        root/'code/transfer_blender.py','-P',pkg/(task+'.py'),'--']+argv
    with (dest/(task+'.log')).open('w') as log:
        sp.run(args,stdout=log,stderr=sp.STDOUT,check=True,env={**os.environ,'PYTHONPATH':'',
              'OMP_NUM_THREADS':threads,'OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''})


def build():
    from terrain_v26 import build_terrain_v26_grids
    src=scene_dir(PILOT)
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'verify.json').exists():
        z=build_terrain_v26_grids(src,out_npz=dest/'terrain.npz')
        assert z['site_id']==PILOT
        print('terrain ready',flush=True)
        run('scene_builder_v26',['--scene-dir',src,'--terrain-npz',dest/'terrain.npz',
              '--out-blend',dest/'scene.blend','--out-verify-json',dest/'verify.json'])
    s=json.loads((dest/'verify.json').read_text())
    assert s['site_id']==PILOT and (dest/'scene.blend').stat().st_size>1_000_000
    print('blend ready',s['blend_size_mb'],flush=True)


def smoke():
    from train_p1_rl_from_bc_wam import build_continuous_waypoints_from_policy
    kw=dict(site=PILOT,seed=17491,start_soc_pct=97.,wind_ms=2.6,wind_dir_deg=45.,gust_amp_ms=.7,
            alt_limit_regime='empirical_t100s_2026_gen3')
    env=make_env(**kw)
    env.reset(seed=kw['seed'])
    w,_=build_continuous_waypoints_from_policy(env,float(env.d_m),31.,0.)
    assert np.isfinite(w).all() and len(w)==11 and abs(env._dt-.002)<1e-10
    print('onboard reset and coarse-only plan passed',len(w),flush=True)


def render():
    raw=(dest/'traj.json').read_bytes()
    traj=json.loads(raw)['trajectory']
    assert len(traj)==17 and np.allclose(np.diff([q['t_s'] for q in traj]),.5,rtol=0.,atol=.001)
    assert all(len(q['uav_pos'])==3 and np.isfinite([*q['uav_pos'],q['yaw_deg'],q['t_s']]).all() for q in traj)
    digest=hashlib.sha256(raw).hexdigest()
    if (dest/'done').exists():
        assert (dest/'done').read_text().strip()==digest
    else:
        run('render_trajectory_v26',['--blend',dest/'scene.blend','--traj-json',dest/'traj.json',
            '--out-mp4',dest/'view.mp4','--out-report',dest/'view.json','--width','320','--height','160',
            '--fps','2','--pitch-deg','-25','--heading-mode','explicit_yaw','--engine','CYCLES',
            '--device','CPU','--samples','3','--threads',str(int(os.environ.get('BLENDER_THREADS','3'))),
            '--codec','libx264','--no-payload','--no-airframe'])
    info=sp.check_output(['ffprobe','-loglevel','error','-select_streams','v:0','-show_entries',
        'stream=nb_frames,r_frame_rate,width,height','-of','json',dest/'view.mp4'],text=True)
    s=json.loads(info)['streams'][0]
    assert (s['width'],s['height'],s['r_frame_rate'],int(s['nb_frames']))==(320,160,'2/1',17)
    assert hashlib.sha256((dest/'traj.json').read_bytes()).hexdigest()==digest
    (dest/'done').write_text(digest+'\n')
    print('17 frames verified',digest,flush=True)


if __name__=='__main__':
    for task in sys.argv[1:]:
        {'build':build,'smoke':smoke,'render':render}[task]()
