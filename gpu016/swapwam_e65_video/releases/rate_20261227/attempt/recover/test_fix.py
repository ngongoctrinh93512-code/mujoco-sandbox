"""Run a named diagnostic policy on the same pilot interface. No access to judge internals from policy."""
import argparse,sys,time,json,numpy as np
from pathlib import Path
from fix_env import Shift,ACTIONS

def act(obs,strategy,log):
    mask=obs['mask']
    if mask[12]:return 12
    if mask[8]:
        if strategy=='swap':return 11 if mask[11] else 10
        if strategy in ('save','image','repeat','side') and mask[9]:return 9
        return 8
    if not mask[1]:return 0
    if strategy=='side' and not log['manual'] and obs['phase']==6:
        log['manual']=1
        return 3
    if strategy in ('image','repeat') and obs['frame_mask'].all():
        front=obs['rgb'][:,:,:128]
        older=front[-1] if strategy=='repeat' else front[-5]
        delta=float(np.abs(front[-1].astype(float)-older).mean())
        log['seen']+=1
        if delta>5. and not log['manual']:
            log['manual']=1;log['hold']=16
            return 1
        if log.get('hold',0):
            log['hold']-=1
            if log['hold']==0 and mask[7]:return 7
    return 0

def play(case,strategy,known,out,orders,seed=42,ridge=False,limit=250.,camera=False):
    camera=camera or strategy in ('image','repeat')
    name=f"{case}_{'archive' if known else 'coarse'}_{strategy}"+('_ridge' if ridge else '')
    folder=Path(out)/name;folder.mkdir(exist_ok=False,parents=True)
    cfg=json.loads((Path(__file__).parent/'homes.json').read_text())[case]
    e=Shift(case,home=cfg['home'],first_wait=cfg['first_wait'],orders=orders,known=known,camera=camera,ridge=ridge,limit=limit,capture=True)
    log=dict(seen=0,manual=0)
    t=time.time();vals=[];masks=[];pics=[];records=[]
    print('START',name,flush=True)
    try:
        obs,info=e.reset(seed=seed)
        assert not info and e.observation_space.contains(obs)
        job=dict(caps=e.caps,params=e.params,hold=e.hold,d=e.d,rise=e.coarse,soc=e.start_soc)
        cost=e.book.cost()
        for i in range(10000):
            assert all(np.isfinite(obs[k]).all() for k in ('candidate','route','instruments','memory'))
            a=act(obs,strategy,log)
            assert obs['mask'][a]
            if camera and (i%40==0 or a):pics.append(obs['rgb'][-1].copy())
            if i==0 or obs['phase']==10:records.append(dict(step=i,route=obs['route'].tolist(),candidate=obs['candidate'].tolist()))
            x=obs['instruments'];m=obs['memory'];phase=obs['phase'];prev_home=obs["home"];masks.append(obs['mask'].copy())
            obs,r,term,cut,info=e.step(a)
            assert not cut and e.observation_space.contains(obs)
            vals.append((i,a,r,phase,*x,*m,*prev_home))
            if i%250==249:print('STEP',name,i+1,round(time.time()-t,2),e.e._phase,e.e._land_substage,e.e._dock_log,flush=True)
            if term:break
            assert not info
        else:raise AssertionError("no terminal")
        assert info['delivered']==len(e.receipts) and not obs['mask'].any()
        assert abs(cost-info['cost']-sum(row[2] for row in vals))<1e-7
        if camera:np.savez_compressed(folder/'pictures.npz',rgb=pics)
        result=dict(attempt={k:v for k,v in vars(e.e.local).items() if k not in ("pos","top")},shifts=e.e.shifts,approach_contact=e.e.contact70,heavy_clear=e.e.heavy70,light_clear=e.e.light_clear,mass_log=e.e.mass_log,length=e.e._config.sling_length_m,remaining_mass=e.e.return_mass,return_clearance=e.e.return_clr,approaches=e.e.approaches,peaks=e.e.peaks,first_trim=e.e.first_trim,max_share=e.e.max_share,landing=e.landings,last_skids=e.e._dock_log,position=e.home.tolist(),points=e.points,records=e.records,home=cfg,case=case,known=known,orders=orders,seed=seed,ridge=ridge,camera=camera,policy=strategy,observations=log,config=job,metrics=info,receipts=e.receipts,events=e.events,return_sum=cost-info['cost'],last_contact=getattr(e.e,'_drop_evidence',None))
        np.savez_compressed(folder/'trace.npz',obs=vals,mask=masks,heading=e.e.heading73,flight=[row[:10]+[row[-1]] for row in e.steps])
        (folder/'recorded.json').write_text(json.dumps(records))
        (folder/'result.json').write_text(json.dumps(result,indent=2,default=lambda v:v.item()))
        print('END',name,info,flush=True)
    finally:e.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case');p.add_argument('policy',choices=['keep','save','swap','image','repeat','side'])
    p.add_argument('--archive',action='store_true');p.add_argument('--ridge',action='store_true')
    p.add_argument('--camera',action='store_true');p.add_argument('--orders',type=int,default=2);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=float,default=250.);p.add_argument('--out',default='bench')
    a=p.parse_args()
    play(a.case,a.policy,a.archive,a.out,a.orders,a.seed,a.ridge,a.limit,a.camera)

