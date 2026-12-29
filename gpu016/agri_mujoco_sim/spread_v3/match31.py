"""Re-read telemetry from the source, matching raw record id and timestamp."""
from pathlib import Path
import pandas as pd, numpy as np, pyarrow.parquet as pq,json,os
from concurrent.futures import ThreadPoolExecutor
r=Path(__file__).resolve().parent
db=Path('/data/dji_agras_db_20261219/tables')
idx=pd.read_parquet(r/'out/jl1_matched_spread_flights.parquet').set_index('fid')
def verify(m):
 f=json.load(open(r/'scenes31'/m['scene_id']/'real_flights.json'))
 rows=[]
 for q in f:
    k=idx.loc[q['fid']]
    keys='t_s radar_alt_m vxy spread_on spread_rate spread_valve disc_rpm hopper_g soc_pct swath_m mode'.split()
    a=pq.read_table(db/k.parquet_shard,filters=[('rid','=',k.rid)],columns=keys+['lat','lon'],use_threads=False).to_pandas()
    a=a[(a.lat>18)&(a.lon>73)].sort_values('t_s')
    z=np.array([v for seg in q['segments'] for v in seg],float)
    t=(a.t_s.to_numpy(float)-float(a.t_s.iloc[0]))
    loc=np.searchsorted(t,z[:,0]-.002)
    assert np.allclose(t[loc],z[:,0],atol=.001)
    b=a.iloc[loc][keys[1:]].to_numpy(float)
    b[:,5:7]/=1000
    b[:,2]=b[:,2]==1
    assert np.allclose(b,z[:,3:],rtol=0,atol=.000051,equal_nan=True)
    rows.append([m['scene_id'],q['fid'],q['mode'],len(z),np.sum(z[:,5]==1),np.sum(np.isnan(z[:,9])),np.sum(np.isnan(z[:,8])&(z[:,5]==1))])
 return rows
if __name__=='__main__':
 out=[]
 with ThreadPoolExecutor(int(os.environ.get('N_WORKERS','10'))) as p:
    for part in p.map(verify,json.load(open(r/'scenes31/index.json'))):
        out.extend(part);print(len(out),flush=True)
 t=pd.DataFrame(out,columns='scene fid mode frames on missing_weight missing_on_flow'.split())
 t.to_csv(r/'out/reference31.csv',index=False)
 print(t.groupby('mode').agg({'fid':'nunique','frames':'sum','on':'sum','missing_weight':'sum','missing_on_flow':'sum'}))
