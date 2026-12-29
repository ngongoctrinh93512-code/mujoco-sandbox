"""Telemetry audit. No coordinates, record IDs, operator hashes or raw tracks are exported."""
from pathlib import Path
import pandas as pd,numpy as np,json,os
from pyproj import Geod
from scipy.ndimage import binary_closing
from concurrent.futures import ProcessPoolExecutor
from bank import SCENES_20_DIR,DEV,TEST
SRC=Path('/data/dji_agras_db_20261219/tables')
g=Geod(ellps="WGS84")
sites=json.loads((SCENES_20_DIR/'manifest_20sites.json').read_text())['sites']
pts={s['site_id']:(s['base_lon'],s['base_lat'],s['far_lon'],s['far_lat']) for s in sites}
def worker(gr):
    path,sub=gr
    d=pd.read_parquet(SRC/path,columns=['rid','t_s','lon','lat','vxy','load_kg','soc_pct','rel_h_m'],
        filters=[('rid','in',sub.rid.tolist())],use_threads=False)
    records=[]
    for rid,df in d.groupby('rid'):
        m=sub.loc[sub.rid==rid].iloc[0]; site=m.site_id
        df=df.sort_values('t_s')
        t,lon,lat,v,mass,soc,h=[df[k].to_numpy(float) for k in ['t_s','lon','lat','vxy','load_kg','soc_pct','rel_h_m']]
        la,pa,lb,pb=pts[site]
        def dist(l,p):return g.inv(np.full(len(lon),l),np.full(len(lon),p),lon,lat)[2]
        da=dist(la,pa); db=dist(lb,pb)
        hi=binary_closing(mass>=20,structure=np.ones(11))
        i0=np.flatnonzero(np.diff(np.r_[0,hi].astype(int))==1)
        i1=np.flatnonzero(np.diff(np.r_[hi,0].astype(int))==-1)
        legs=[]
        for i,j in zip(i0,i1):
            if t[j]-t[i]<4:continue
            sl=slice(i,j+1)
            if np.nanmax(da[sl])-np.nanmin(da[sl])<.45*m.scene_dist_m:continue
            airborne=(v[sl]>2)&(mass[sl]>=20)
            if airborne.sum()<20:continue
            legs.append([np.nanmin(db[sl]),np.nanmin(da[sl]),np.nanmedian(mass[sl][airborne]),np.nanpercentile(v[sl][airborne],70),np.nanmedian(db[i:i+20]),np.nanmedian(da[j-19:j+1])])
        if not legs:continue
        nearb,neara,kg,spd,pick,drop=np.median(legs,0)
        dur=t[-1]-t[0]
        if dur<60 or not np.all(np.isfinite([nearb,neara,kg,spd])):continue
        records.append(dict(rid=rid,site=site,distA=float(m.dist_A_m),nearB=nearb,nearA=neara,pick=pick,drop=drop,v70=spd,kg=kg,nlegs=len(legs),
             joint=float(np.median([max(x[0:2]) for x in legs])),direct=float(np.median([max(x[4:6]) for x in legs])),
             wall=dur,socdrop=float(m.soc_start-m.soc_end),rate=3600*sum(x[2] for x in legs)/(dur+120),
             gap=float(np.max(np.diff(t))),indexed=int(m.n_load_laps)))
    return records
def main():
    idx=pd.read_parquet(SCENES_20_DIR.parent/'datasets/real_10hz_scenes20_index.parquet')
    assert not idx.rid.duplicated().any()
    target=idx[(idx.drone_type=='T100S')&(idx.rtk_fix_frac>=.90)&(idx.n_load_laps>=2)&(idx.soc_start>=90)&(idx.dist_A_m<=30)]
    print('index',len(idx),'eligible',len(target),flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as ex:
        for j,batch in enumerate(ex.map(worker,target.groupby('parquet_shard'))):
            rows+=batch;print(j,len(rows),flush=True)
    df=pd.DataFrame(rows)
    a=df[(df.gap<=1)&(df.nlegs>=2)]
    counts=dict(index=len(idx),eligible=len(target),reconstructed=len(df),clean=len(a),
        agreement=float((a.nlegs==a.indexed).mean()),**{'within'+str(k):int(((a.nearB<=k)&(a.nearA<=k)).sum()) for k in [15,30,60]})
    print(counts)
    Path('results/field_flow.json').write_text(json.dumps(counts,indent=2))
    a.drop(columns='rid').round(4).sort_values(['site','wall','kg']).to_csv('results/field.csv',index=False)
    ep=pd.DataFrame(json.load(open(Path(os.environ['BASE'])/'out/p0_real_pilot_replay/real_pilot_replay_p0.json'))['episodes'])
    check=ep[['rid','site_id','safe_pass','true_phys_collision','real_pilot_kg']].merge(idx,on=['rid','site_id'],validate='many_to_one')
    keys=check.rid.unique()
    replay=pd.DataFrame([r for pair in idx[idx.rid.isin(keys)].groupby('parquet_shard') for r in worker(pair)])
    check=check.merge(replay,on='rid',how='left',validate='many_to_one')
    check['typical30']=(check.nearB<=30)&(check.nearA<=30)
    check['ends30']=(check.pick<=30)&(check['drop']<=30)
    check['in_sample']=check.rid.isin(a.rid)
    check['in_train']=check.rid.isin(set(json.loads(line)['rid'] for line in open(Path(os.environ['BASE'])/'data/full_545_v26/full_v26_windows.jsonl') if json.loads(line)['split']=='train'))
    print('replay IDs',len(keys),'episodes',len(ep),'suitable',check.typical30.sum(),'directed',check.ends30.sum())
    print(check.groupby('site_id')[['in_sample','typical30','ends30','safe_pass','true_phys_collision','in_train']].sum().to_string())
    print('directed',[(k, int(((a.pick<=k)&(a['drop']<=k)).sum())) for k in [15,30,60]])
    check[['site_id','safe_pass','true_phys_collision','dist_A_m','nearA','nearB','pick','drop','gap','nlegs','joint','direct','typical30','ends30','in_sample','in_train']].round(4).to_csv('results/replay.csv',index=False)
if __name__=='__main__':main()
