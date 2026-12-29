import sys
from pathlib import Path
sys.path.insert(0,'std')
import json,numpy as np,pandas as pd,rasterio
from wire import parse
from extract import sub,val
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
L=Path('/data/zh_dji_session41')
x=pd.read_csv('sample.csv').set_index('code')
quality=pd.read_csv('quality.csv').set_index('code')
out={};stats=[]; (Path('tracks')).mkdir(exist_ok=True)
def make(c,ds):
 p=L/'raw'/(c+'.bin') if c!='ref' else L/'sample.bin'
 s=L/'raw'/(c+'.std') if c!='ref' else L/'sample_std_detail_url.bin'
 a=np.array([[val(sub(parse(r),2),k) for k in [1,2]] for r in parse(p.read_bytes())[2]])
 z=np.array([val(sub(parse(r),1),28) for r in parse(s.read_bytes())[1][:len(a)]])
 idx=~pd.Series(z.round(3)).duplicated(keep='last')
 d=pd.read_csv('observed/'+c+'.csv')
 assert np.allclose(d.t_s,z[idx],atol=.001)
 a=a[idx]
 delta=(a-a[0])*[111319*np.cos(np.deg2rad(a[0,1])),110900]
 d['distance_m']=np.linalg.norm(delta,axis=1)
 d['dsm_proxy_m']=np.nan
 if c!='ref':
    u,v=(~ds.transform)*(a[:,0],a[:,1]);u-=.5;v-=.5
    left=int(u.min())-2;top=int(v.min())-2
    w=int(u.max())-left+4;h=int(v.max())-top+4
    dem=ds.read(1,window=Window(left,top,w,h),masked=True).astype(float)
    assert np.isfinite(dem).all() and not np.ma.getmaskarray(dem).any() and dem.min()>0
    ground=map_coordinates(dem,[v-top,u-left],order=1,mode='constant',cval=np.nan)
    d['dsm_proxy_m']=d.height_m-d.height_m.iloc[0]+ground[0]-ground
    with np.load('align/runs/'+c+'/telemetry.npz') as sim:
        xy=sim['uav_pos']
        ts=sim['t']
        for k,y in zip(['height','speed','vz','distance','soc'],[xy[:,2]-xy[0,2],np.linalg.norm(sim['uav_vel'][:,:2],axis=1),sim['uav_vel'][:,2],np.linalg.norm(xy[:,:2]-xy[0,:2],axis=1),sim['soc']*100]):
            d['sim_'+k]=np.interp(d.t_s,ts,y,left=np.nan,right=np.nan)
    use=d.down_channel_m.notna()&(d.speed_ms>1)
    diff=(d.down_channel_m-d.dsm_proxy_m)[use]
    stats.append(dict(code=c,model=quality.loc[c,'model'],n=len(diff),candidate_minus_dsm_med=diff.median(),candidate_minus_dsm_abs_med=diff.abs().median(),dsm_negative_frac=(d.dsm_proxy_m<0).mean(),down_over100=(d.down_channel_m>100).sum(),down_missing=d.down_channel_m.isna().sum(),gps_unstable=(np.diff(d.distance_m)>20).sum()))
 d['second']=np.floor(d.t_s).astype(int)
 f=d.groupby('second').head(1).set_index('second').reindex(range(int(d.t_s.max())+1))
 f.to_csv('tracks/'+c+'.csv',float_format='%.3f')
 cols=['height_m','sim_height','speed_ms','sim_speed','vz_ms','sim_vz','distance_m','sim_distance','soc_pct','sim_soc','down_channel_m','dsm_proxy_m']
 data=json.loads(f.reindex(columns=cols).round(2).to_json(orient='values'))
 q=quality.loc[c]
 out[c]=dict(model=q.model,laps=int(q.lap),kg=round(q.kg,1),obs=q.clock_s,sim=None if c=='ref' else round(ts[-1],1),points=data)
with rasterio.open('/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt') as ds:
 for c in quality.index:make(c,ds)
a=pd.DataFrame(stats);a.to_csv('channels.csv',index=False,float_format='%.3f')
print(a.groupby('model').median(numeric_only=True).T.round(2))
print('over100',a.down_over100.sum(),'count',len(out));Path('viewer.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
