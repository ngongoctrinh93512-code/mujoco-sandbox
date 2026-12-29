"""Render 17 samples at 2 Hz of a gimbal looking down the return corridor.
Inputs contain only battery zero telemetry. No privileged surface goes to the policy."""
import sys,os,json,subprocess as sp,concurrent.futures as cf
from pathlib import Path
import numpy as np
from bank import DEV,TEST,SCENES_20_DIR,MENU
from canonical_io_v26 import action_to_tokens_16x7_canonical
pkg=Path(os.environ['BASE'])/'src/scene_builder_pkg'
sys.path.insert(0,str(pkg))
from terrain_v26 import build_terrain_v26_grids
root=Path.cwd()
blender=root/'tools/blender-4.5.9-linux-x64/blender'
def features(a):
    # 5 Hz measured positions. Select first loaded return, 8 s ending nearest the two-thirds mark.
    rows=[]
    for r in a['trace']:
        if r[1]=='CLIMB_CRUISE_TO_A': rows.append(r[:1]+r[2:])
        elif rows: break
    dat=np.asarray(rows)
    assert len(dat)>=41 and np.diff(dat[:,0]).max()<.21
    d=a['d']
    t=dat[max(40,np.argmin(abs(dat[:,1]-.67*d))),0]
    ticks=t+np.arange(-16,1)*.5
    z=np.stack([np.interp(ticks,dat[:,0],col) for col in dat.T],1)
    traj=[dict(t_s=float(r[0]),uav_pos=r[1:4].tolist(),is_loaded=True,yaw_deg=180.) for r in z]
    _,x,y,alt,rad,lock,soc,sw,ten,yaw=z[-1]
    v=(z[-1,1:4]-z[-2,1:4])*2
    prof=np.array(a['prof'])
    def dem(x):return np.interp(x,np.linspace(0,d,len(prof)),prof)
    # Nominal mass, no access to actual random payload or hidden obstacle height.
    state=[soc/100,.78,1,*list(v/[15,15,10]),np.linalg.norm(v[:2])/15,(alt-prof[0])/60,
           np.clip(rad,0,60)/30,float(lock>.5),(alt-dem(x))/40,0.,0.,0.,-1.,sw/25,ten/1200,
           np.clip(rad-z[0,4],-30,30)/30,np.std(z[-5:,8])/150,0.]
    assert len(state)==20
    acts=[]
    for h,hm,s,k in MENU:
        # Counterfactual cruising plans conditioned on this corridor segment, not the recorded future.
        span=max(x,8*s)
        zs=dem(x-np.linspace(0,span,13))+h
        ar=action_to_tokens_16x7_canonical(dict(kg=k,ys=np.zeros(13),vs=np.full(13,s),hs=np.full(13,h),zs_world=zs),dist_m=span)
        acts.append(ar.tolist())
    return traj,dict(state20=state,acts=acts,t0=float(t),x0=float(x))
def render(site):
    a=json.loads(Path('results/bank',site+'_0_0.json').read_text())
    traj,req=features(a)
    dest=root/'render'/site;dest.mkdir(parents=True,exist_ok=True)
    (dest/'traj.json').write_text(json.dumps(dict(trajectory=traj)))
    (dest/'req.json').write_text(json.dumps(req,allow_nan=False))
    if (dest/'done').exists():return site
    build_terrain_v26_grids(SCENES_20_DIR/site,out_npz=dest/'terrain.npz')
    boot=[str(blender),'-b','--factory-startup','-t','3','--python-exit-code','41','-P',str(root/'code/blender_runtime.py'),'-P']
    with (dest/'blender.log').open('w') as log:
        def go(script,args):
            sp.run(boot+[str(pkg/script),'--']+list(map(str,args)),stdout=log,stderr=sp.STDOUT,check=True,
                env={**os.environ,'PYTHONPATH':'','OMP_NUM_THREADS':'3','OPENBLAS_NUM_THREADS':'1'})
        if not (dest/'verify.json').is_file():
            go('scene_builder_v26.py',['--scene-dir',SCENES_20_DIR/site,'--terrain-npz',dest/'terrain.npz',
               '--out-blend',dest/'scene.blend','--out-verify-json',dest/'verify.json'])
        go('render_trajectory_v26.py',['--blend',dest/'scene.blend','--traj-json',dest/'traj.json',
          '--out-mp4',dest/'view.mp4','--out-report',dest/'view.json','--width',320,'--height',160,
          '--fps',2,'--pitch-deg',-25,'--heading-mode','explicit_yaw','--engine','CYCLES','--device','CPU',
          '--samples',3,'--threads',3,'--codec','libx264','--no-payload','--no-airframe'])
    check=sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate','-of','csv=p=0',dest/'view.mp4'],text=True).strip()
    assert check=='2/1,17',check
    (dest/'done').write_text(check)
    print(site,'verified',check,flush=True)
    return site
if __name__=='__main__':
    sites=dict(dev=DEV,test=TEST,both=DEV+TEST,smoke=DEV[:1])[sys.argv[1]]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('RENDER_WORKERS','3'))) as ex:
        print(list(ex.map(render,sites)),flush=True)
