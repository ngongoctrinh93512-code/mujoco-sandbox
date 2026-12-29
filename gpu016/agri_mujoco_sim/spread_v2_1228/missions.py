"""Matched multi-sortie jobs. One job = full plot, all passes and home legs."""
import math, os, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import shapely
import pandas as pd
from core.field_scenes import build_pucheng_p08882283_scene
from core.wind_downwash import WindConfig
from fertilizer.policies import UniformSpreadPolicy, BundAwarePredictivePolicy, generate_lawnmower_route
from fertilizer.ballistic_kernel import GranuleConfig
from response import SpreadV2
from inventory import OUT,N_WORKERS

class EdgeRPM(UniformSpreadPolicy):
    """Use the planned boundary and local motion only. No simulated deposit feedback."""
    def __init__(self,swath,low):
        super().__init__(20.,swath)
        self.low=low
    def act(self,obs_dict):
        a=super().act(obs_dict)
        d=obs_dict['pred_dist_to_bund_m'] if obs_dict['pred_in_crop'] else 0.
        near=np.clip((8.-d)/5.,0.,1.)
        rpm=1102.-(1102.-self.low)*near
        a[3]=(rpm-400.)/900.
        return a

def run(arg):
    backend,tag,seed,wind,direction=arg
    sc=build_pucheng_p08882283_scene()
    sw=6.4; height=4.; speed=7.47; init=75.
    route=generate_lawnmower_route(sc,sw,height)
    count=(len(route)-2)//2
    pol=(UniformSpreadPolicy(20.,sw) if tag=='uniform' else BundAwarePredictivePolicy(20.,sw) if tag=='gate' else EdgeRPM(sw,float(tag)))
    env=SpreadV2(scene=sc,backend=backend,init_payload_kg=init,grid_cell_m=.5,swath_m=sw,work_height_m=height,
                 cruise_speed_ms=speed,wind_cfg=WindConfig(wind_speed_ms=wind,wind_dir_deg=direction,gust_amp_ms=.25),
                 granule_cfg=GranuleConfig(parcels_per_step=240),max_steps=1800)
    grid=env.grid; summed=np.zeros_like(grid.mass_grid_kg)
    spent=outside=energy=duration=air=expired=0.
    segments=[]; active=[]; log=[]; legs=[]
    for j,start in enumerate(range(0,count,4)):
        wps=[route[0]]+route[1+2*start:1+2*min(count,start+4)]+[route[-1]]
        _,info=env.reset(seed=seed+100*j,options={'waypoints':wps})
        pol.reset(sc,info)
        while True:
            before=env._last_obs_dict
            # The policy gets no grid, realized coverage, weather truth or future path.
            obs={key:before[key] for key in ('seg_kind','vxy_ms','max_rate_kg_s','pred_dist_to_bund_m','pred_in_crop')}
            a=pol.act(obs)
            _,_,done,trunc,info=env.step(a)
            p0=before['pos'][:2]; p1=info['pos'][:2]
            seg=shapely.LineString([p0,p1])
            segments.append(seg)
            if info['step_discharged_kg']>1e-5: active.append(seg)
            log.append((j,info['t_s'],before['seg_kind'],*info['pos'],info['vxy_ms'],a[2]*env.feed_cfg.max_rate_kg_s,
                        env.feed.flow_kg_s,400.+900.*a[3],info['disc_rpm'],info['remain_kg'],info['energy_wh'],info['step_discharged_kg']))
            if done or trunc: break
        ok=(env._wp_idx>=len(wps) and not trunc and env.feed.remain_kg>.001 and env.battery.soc_pct>10)
        legs.append(dict(sortie=j,passes=(len(wps)-2)//2,complete=bool(ok),remaining=env.feed.remain_kg,time_s=env._t_s))
        summed+=grid.mass_grid_kg
        outside+=grid.out_of_bounds_mass_kg
        spent+=env.feed.discharged_total_kg
        air+=env.cloud.airborne_mass_kg; expired+=env.cloud.total_expired_kg
        energy+=env.battery.energy_wh; duration+=env._t_s
    grid.mass_grid_kg[:]=summed
    grid.out_of_bounds_mass_kg=outside
    err=abs(spent-summed.sum()-outside-air-expired)
    if err>1e-5: raise ArithmeticError(err)
    # One union across sorties. Paths describe geometry, not granular deposition.
    def footprint(items):
        return shapely.union_all(shapely.buffer(np.asarray(items,dtype=object),sw/2))
    u=footprint(active); full=footprint(segments)
    vals=grid.density_kg_per_mu()[grid.crop_mask]
    key=f'{backend}_{tag}_{seed}'
    pd.DataFrame(log,columns='leg t_s segment x y z speed cmd_kg_s flow_kg_s cmd_rpm rpm remain_kg energy_wh dm_kg'.split()).to_csv(OUT/(key+'.csv.gz'),index=False)
    np.savez_compressed(OUT/(key+'.npz'),kg=summed,crop=grid.crop_mask,bund=grid.bund_mask)
    return dict(backend=backend,policy=tag,seed=seed,wind=wind,direction=direction,complete=all(x['complete'] for x in legs),
                legs=json.dumps(legs),passes=count,kg=spent,energy_wh=energy,duration=duration,balance_error=err,
                air_kg=air,expired_kg=expired,union_cover=100*u.intersection(sc.crop_geom).area/sc.crop_geom.area,
                union_bund=100*u.intersection(sc.bund_geom).area/u.area,route_cover=100*full.intersection(sc.crop_geom).area/sc.crop_geom.area,
                below_half_pct=100*np.mean(vals<10.),over_150_pct=100*np.mean(vals>30.),**grid.summarize(20.))

if __name__=='__main__':
    backend=sys.argv[1]
    weather=[(11,0.,0.),(12,2.,0.),(13,3.,90.)] if backend=='reduced' else [(41,0.,0.),(42,1.5,0.),(43,3.,90.),(44,2.,180.),(45,2.5,270.)]
    tasks=[(backend,tag,*w) for w in weather for tag in sys.argv[2:]]
    result=[]
    with ProcessPoolExecutor(N_WORKERS) as pool:
        for x in pool.map(run,tasks):
            result.append(x)
            print(x['policy'],x['seed'],x['complete'],x['kg'],x['crop_mass_kg'],x['off_target_pct'],x['below_half_pct'],flush=True)
    f=pd.DataFrame(result); f.to_csv(OUT/(backend+'.csv'),index=False)
    print(f.groupby('policy')['kg crop_mass_kg bund_mass_kg outside_mass_kg off_target_pct crop_coverage_pct below_half_pct over_150_pct dosage_rmse_kg_per_mu union_cover energy_wh duration'.split()].mean().round(3).to_string())
