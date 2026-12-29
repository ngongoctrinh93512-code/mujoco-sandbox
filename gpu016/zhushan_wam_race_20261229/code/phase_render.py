"""Render 17 samples at 2 Hz of a gimbal looking down the empty outbound corridor.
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
old=Path('/data/zhushan_policy_20261229')
from second import EXTRA,NEW,ALL
blender=old/'tools/blender-4.5.9-linux-x64/blender'
def features(a,frac):
    # 5 Hz measured positions. Select first empty outbound, 8 s ending nearest a prespecified location.
    rows=[]
    for r in a['trace']:
        if r[1]=='CRUISE_TO_B': rows.append(r[:1]+r[2:])
        elif rows: break
    dat=np.asarray(rows)
    assert len(dat)>=41 and np.diff(dat[:,0]).max()<.21
    d=a['d']
    t=dat[max(40,np.argmin(abs(dat[:,1]-frac*d))),0]
    ticks=t+np.arange(-16,1)*.5
    z=np.stack([np.interp(ticks,dat[:,0],col) for col in dat.T],1)
    traj=[dict(t_s=float(r[0]),uav_pos=r[1:4].tolist(),is_loaded=False,yaw_deg=0.) for r in z]
    _,x,y,alt,rad,lock,soc,sw,ten,yaw=z[-1]
    v=(z[-1,1:4]-z[-2,1:4])*2
    prof=np.array(a['prof'])
    def dem(x):return np.interp(x,np.linspace(0,d,len(prof)),prof)
    # Nominal mass, no access to actual random payload or hidden obstacle height.
    state=[soc/100,0.,0.,*list(v/[15,15,10]),np.linalg.norm(v[:2])/15,(alt-prof[0])/60,
           np.clip(rad,0,60)/30,float(lock>.5),(alt-dem(x))/40,0.,0.,0.,1.,sw/25,ten/1200,
           np.clip(rad-z[0,4],-30,30)/30,np.std(z[-5:,8])/150,0.]
    assert len(state)==20
    acts=[]
    plans=json.loads(Path('code/phase_menu.json').read_text())
    for i,h,hm,hb,hmb,s,vb,k in plans.get(a['site'],plans[sorted(plans)[0]])[:4]:
        span=max(d-x,8*s)
        zs=dem(x+np.linspace(0,span,13))+h
        ar=action_to_tokens_16x7_canonical(dict(kg=0.,ys=np.zeros(13),vs=np.full(13,s),hs=np.full(13,h),zs_world=zs),dist_m=span)
        # Generic encoder sets loaded=1 on all non-swap actions, including kg=0.
        ar[:,5]=0.
        assert np.all(ar[:,[0,5]]==0.) and np.allclose(ar[:,2],s/12.)
        acts.append(ar.tolist())
    return traj,dict(state20=state,acts=acts,t0=float(t),x0=float(x))
def render(j):
    site,name,frac=j
    a=json.load(open(old/'results/bank'/(site+'_0_0.json')))
    traj,req=features(a,frac)
    dest=root/'panorama'/('out_'+name)/site
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'traj.json').write_text(json.dumps(dict(trajectory=traj),allow_nan=False))
    (dest/'req.json').write_text(json.dumps(req,allow_nan=False))
    blend=old/'render'/site/'scene.blend'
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
    return site,name,req['x0']/a['d']
if __name__=='__main__':
    jobs=[(s,w,f) for w,f in [('start',.10),('center',.5),('finish',.66)] for s in ALL]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for i,k in enumerate(pool.map(render,jobs),1):print(i,k,flush=True)
