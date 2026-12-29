"""Evaluation only. No trajectory files are imported by the batch caller."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from scipy.spatial.transform import Rotation
from src.terrain import TerrainQuery
from .batch import V3,ROOT,SITE
sys.path.insert(0,str(Path('forecast').resolve()))
from evaluate_routes import paired
from tracks import arc
def gaps(tq,t):
    # Capsule hull proxy. Sample 9 points on the bamboo axis at 10Hz.
    # Not a continuous collision test. Attitude is stored one solver step later.
    m=t['phase']=='CLIMB_CRUISE_TO_A';e=t['phase']=='CRUISE_TO_B'
    pos=t['uav_pos'];hook=t['hook'][e]; b=t['bundle_pos'][m]
    in_grid=lambda p: bool(((p[...,0]>=tq.x_min)&(p[...,0]<=tq.x_max)&(p[...,1]>=tq.y_min)&(p[...,1]<=tq.y_max)).all())
    def gap(p):return (p[...,2]-tq.get_elevation(p[...,0],p[...,1])).min()
    if not m.any() or not e.any():return dict(in_grid=in_grid(pos),hull_min_m=np.nan,hook_min_m=np.nan)
    axis=Rotation.from_quat(t['bundle_quat'][m][:,[1,2,3,0]]).as_matrix()[:,:,0]
    hull=b[:,None,:]+axis[:,None,:]*np.linspace(-2.16,2.16,9)[None,:,None]
    return dict(in_grid=(in_grid(pos) and in_grid(hull) and in_grid(hook)),hull_min_m=gap(hull)-.26,hook_min_m=gap(hook))
def process(f):
    a=json.loads(f.read_text());id=f.stem;tag=f.parent.name
    with np.load(f.with_suffix('.npz')) as z:
        t={k:z[k] for k in z.files if k in ['phase','agl','uav_pos','uav_vel','bundle_quat','bundle_pos','hook','loaded']}
    tq=TerrainQuery((Path('terrain') if id.startswith('C') else V3)/'scenes'/id/'scene_meta.json')
    h=t['agl'];status=a['success'];L=a['phase_ledger'];e=a['total_energy_Wh'];v=t['uav_vel']
    row=dict(record_id=id,tag=tag,policy=a['policy'],completed=status,reason=a['failure_reason'],kg=a['kg'],wind=a['wind'],
            distance_m=tq.pad_B[0],dz_m=tq.pad_B[2]-tq.pad_A[2],duration_s=a['cycle_time_s'],Wh=e,
            takeoff_Wh=sum(p['energy_Wh'] for p in L if p['phase']=='TAKEOFF_A'),
            landing_Wh=sum(p['energy_Wh'] for p in L if p['phase']=='LAND_A'),up_max=v[:,2].max(),down_max=-v[:,2].min(),
            pp=e/21.525,full_cycles_90pct=int(1937.25/e) if status else None,agl_max_m=h.max(),frac_over30=np.mean(h>30),
            frac_over40=np.mean(h>40),swing_deg=a['loaded_max_swing_deg'],release_m=a['delivery_error_m'] if status else None,
            **gaps(tq,t))
    row['bare_check']=bool(status and row['in_grid'] and min(row['hook_min_m'],row['hull_min_m'])>0 and row['release_m']<=3)
    row['bare30_check']=bool(row['bare_check'] and h.max()<=30)
    row['bare40_check']=bool(row['bare_check'] and h.max()<=40)
    if not status or not id.startswith('R'):return row,None
    # Use the complete mission including manoeuvres; split at pickup.
    i=int(np.flatnonzero(t['loaded'])[0]);p=t['uav_pos'][:,:2]
    return row,np.stack([arc(p[:i+1]),arc(p[i:])])
def main():
    files=sorted((ROOT/'runs').glob('*/*.json'))
    import multiprocessing as mp
    paths={}
    with mp.Pool(4) as pool:
        rows=[]
        for row,path in pool.imap(process,files):
            rows.append(row)
            if path is not None:paths[row['record_id'],row['tag']]=path
    tab=pd.DataFrame(rows);tab.to_csv(ROOT/'runs.csv',index=False)
    road=tab[tab.record_id.str.startswith('C')].copy()
    road.merge(pd.read_csv('terrain/site_candidates.csv')[['record_id','east_m','north_m','road_class','slope_A_deg']]).to_csv(ROOT/'roads.csv',index=False)
    print(road.groupby('record_id')[['completed','bare_check','bare30_check','bare40_check']].sum())
    ids=pd.read_csv(V3/'confirm_ids.csv').record_id
    scores=[];group=[]
    for rid in list(ids)+[SITE]:
        subset=tab[(tab.record_id==rid)&tab.tag.str.startswith(('first','bare30'))]
        if not len(subset):continue
        truth=np.load(V3/'refs'/(rid+'.npz'))['legs'][1:]
        with np.load(V3/'final/main'/(rid+'.npz')) as t:
            i=int(np.flatnonzero(t['loaded'])[0]);p=t['uav_pos'][:,:2]
            pred=[np.stack([arc(p[:i+1]),arc(p[i:])])]
        labels=['straight'];status=[]
        for a in subset.itertuples():
            if (rid,a.tag) in paths:labels.append(a.tag);pred.append(paths[rid,a.tag]);status.append(a)
        s=paired(pred,truth)
        for j,label in enumerate(labels):
            for k in range(len(truth)):
                scores.append(dict(record_id=rid,tag=label,lap=2+k,**{a:b[j,k] for a,b in s.items()}))
        def cover(tags):
            k=[j for j,l in enumerate(labels) if l in tags]
            return float((s['p90'][k].min(0)<=10).mean()) if k else 0.
        first=[a for a in status if a.tag.startswith('first')]
        group.append(dict(record_id=rid,future=len(truth),n=sum(subset.tag.str.startswith('first')),complete=len(first),
            straight_hit=cover(['straight']),first_hit=cover(['first0']),set_hit=cover([a.tag for a in first]),
            screened_hit=cover([a.tag for a in first if a.bare_check]),strict_hit=cover([a.tag for a in first if a.bare30_check]),
            bare_set_hit=cover([a.tag for a in status if a.tag.startswith('bare30') and a.bare30_check]),
            bare_complete=sum(1 for a in status if a.tag.startswith('bare30') and a.bare30_check),
            bare_hit=cover([a.tag for a in status if a.tag=='bare30_0' and a.bare30_check]),
            **{l+'_cte':float(np.median(s['cte'][j])) for j,l in enumerate(labels)}))
    df=pd.DataFrame(group);df.to_csv(ROOT/'closed.csv',index=False)
    pd.DataFrame(scores).to_csv(ROOT/'closed_laps.csv.gz',index=False)
    q=df[df.record_id!=SITE]
    out={}
    for key in ['first0','bare30_0']:
        c=q.dropna(subset=[key+'_cte']);b=tab[(tab.tag==key)&tab.record_id.isin(ids)];ok=b[b.completed]
        out[key]=dict(n=len(b),usable=len(c),paired_straight=c.straight_cte.median(),cte=c[key+'_cte'].median(),pass30=int(b.bare30_check.sum()),pass40=int(b.bare40_check.sum()),agl_median=ok.agl_max_m.median(),over30=int((ok.agl_max_m>30).sum()),failures=b[~b.completed].reason.value_counts().to_dict())
    b=tab[tab.tag.str.startswith('first')&tab.record_id.isin(ids)]
    out['set']=dict(n=len(b),completed=int(b.completed.sum()),n_five_complete=int((q.complete==5).sum()),sites=len(q),future=int(q.future.sum()),**q.filter(regex='_hit$').mean().to_dict())
    b=tab[tab.tag.str.startswith('bare30')&tab.record_id.isin(ids)]
    out['bare_set']=dict(n=len(b),completed=int(b.completed.sum()),passed=int(b.bare30_check.sum()),n_five_passed=int((q.bare_complete==5).sum()),failures=b[~b.completed].reason.value_counts().to_dict())
    rng=np.random.default_rng(712)
    idx=rng.integers(0,len(q),(5000,len(q)))
    v=q.bare_set_hit.to_numpy()[idx]
    delta=v.mean(1)-q.bare_hit.to_numpy()[idx].mean(1)
    out['bootstrap']={'coverage_ci':np.quantile(v.mean(1),[.025,.975]).tolist(),
        'set_minus_single_ci':np.quantile(delta,[.025,.975]).tolist(),
        'cte_diff_ci':np.quantile(np.median(q.bare30_0_cte.to_numpy()[idx],axis=1)-np.median(q.straight_cte.to_numpy()[idx],axis=1),[.025,.975]).tolist()}
    print(out)
    (ROOT/'closed.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
