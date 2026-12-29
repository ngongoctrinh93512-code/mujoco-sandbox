"""Evaluator only. Aggregate identity/space provenance without reading scores."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
from pyproj import Geod
from cmdp_split import BASE,PILOT,REGION,SHA,scene_dir

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def main():
    g=Geod(ellps='WGS84')
    p=scene_dir(PILOT)
    world=json.loads((p/'scene_meta.json').read_text())
    meta=json.loads((p/'radar_surface_meta.json').read_text())
    assert meta['site_id']==PILOT and meta['data_coverage']['n_flights_total_used']==0
    pa,pb=world['lon_lat_A'],world['lon_lat_B']
    cx,cy=g.npts(*pa,*pb,1)[0]
    radius=max(g.inv(cx,cy,*q)[2] for q in (pa,pb))
    def dist(x,y):
        x=np.asarray(x,float);y=np.asarray(y,float)
        return g.inv(np.full(x.shape,cx),np.full(y.shape,cy),x,y)[2]
    old=[json.loads(f.read_text()) for f in sorted(BASE.glob('A????_S????/scene_meta.json'))]
    assert len(old)==20
    corners=[q[k] for q in old for k in ('lon_lat_A','lon_lat_B')]
    old_d=dist(*np.array(corners).T).min()
    root=Path('/data/wam_v26_gpu016')
    assert sha(root/'zhushan_env_iso/zhushan_env/env_gym.py')==SHA
    m=root/'data/full_545_v26/full_v26_manifest.json'
    provenance=json.loads((m.parent/'full_545_provenance.json').read_text())
    assert sha(m)==provenance['full_v26_manifest_sha256']
    flights=pd.DataFrame(json.loads(m.read_text())['flights'])
    assert len(flights)==545 and flights.rid.is_unique
    rad=Path('/data/dji_agras_db_20261219/downward_radar_agl')
    db=pd.read_parquet(rad.parent/'tables/flights_index.parquet',columns=['rid','prov','enu_max_r_m','f10_max_r_m'])
    i=pd.read_parquet(rad/'lift_radar_agl_index.parquet',columns=['rid','takeoff_lon','takeoff_lat']).merge(db,on='rid',validate='1:1')
    overlay=pd.read_parquet(rad/'scenes20_10hz_radar_agl.parquet',columns=['rid','site_id']).drop_duplicates()
    k=overlay[overlay.rid.isin(flights.rid)]
    assert len(k)==532 and set(k.site_id)=={'A0048_S0035'}
    nation=pd.read_parquet('work_irl/nation.parquet',columns=['rid','dist'])
    hz=pd.read_parquet('hz_human/_geometry.parquet',columns=['rid','account_fe','validation'])
    seen=[]
    for label,x in [('wam545',flights),('other_t100s',nation),('hz_non_yu',hz[hz.account_fe.ne(-1)])]:
        t=x.merge(i,on='rid',validate='1:1')
        assert len(t)==len(x)
        d=dist(t.takeoff_lon,t.takeoff_lat)
        miss=~np.isfinite(d)
        if miss.any():
            assert label=='other_t100s' and miss.sum()==2 and t.loc[miss,'dist'].isna().all()
            assert t.loc[miss,'prov'].eq('四川').all() and not t[miss].rid.isin(hz.rid).any()
        r=t[['enu_max_r_m','f10_max_r_m']].max(axis=1).to_numpy()
        assert np.isfinite(r).all()
        conservative=np.nanmin(d-r-radius)
        assert conservative>5000
        seen.append(dict(sample=label,n=len(t),missing=int(miss.sum()),
                    min_start_to_center_m=round(float(np.nanmin(d)),1),
                    min_estimated_separation_m=round(float(conservative),1)))
    y=pd.read_parquet(rad/'pilot_A0068_2026_lift_10hz_native_f12_f14.parquet',columns=['rid','lon','lat'])
    assert y.rid.nunique()==658
    valid=y.lon.between(70,140)&y.lat.between(15,55)
    assert y[valid].rid.nunique()==658
    d=dist(y.loc[valid,'lon'],y.loc[valid,'lat'])
    assert d.min()-radius>5000
    seen.append(dict(sample='yu_all',n=658,valid_fixes=int(valid.sum()),
                     min_observed_fix_to_corridor_lower_bound_m=round(float(d.min()-radius),1)))
    assets={f.name:sha(f) for f in sorted(p.glob('*')) if f.is_file() and not f.name.startswith('.')}
    dest=Path('cmdp_split')/PILOT
    render=json.loads((dest/'verify.json').read_text())
    for key in ('A','B'):
        assert abs(render['pad_'+key+'_raycast_z']-render['pad_'+key+'_expected_z'])<.01
    assert render['site_id']==PILOT
    result=dict(pilot=PILOT,physics_sha256=SHA,assets_sha256=assets,manifest_sha256=sha(m),
              wam_train=int((flights.split=='train').sum()),wam_validation=int((flights.split=='val').sum()),
              wam_overlay_rows=len(k),wam_extra_rows=len(flights)-len(k),n_prior_sites=len(old),
              nearest_prior_site_endpoint_m=round(float(old_d),1),coverage=seen,
              reserve_sites=sorted(q.name for q in REGION.iterdir() if q.is_dir() and q.name!=PILOT),
              blend_sha256=sha(dest/'scene.blend'),raycast_check='pass',clip_adapter_only=True)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
