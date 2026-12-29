from spatial import *
def flight(fid):
 for db in SOURCES:
  a=pd.read_parquet(db/'flights_index.parquet',filters=[('op_bucket','=','spread')])
  sub=a[a.rid.map(lambda x:hashlib.sha256(x.encode()).hexdigest()[:16]==fid)]
  if len(sub):
   r=sub.iloc[0]
   files=[db/'trajectories_spread'/Path(r.parquet_shard).name] if 'parquet_shard' in a else list((db/'trajectories_spread').glob('*.parquet'))
   for f in files:
    g=pd.read_parquet(f,filters=[('rid','=',r.rid)])
    if len(g):return g
 raise ValueError(fid)
if __name__=='__main__':
 g=flight('8689f6ed145a444a')
 print(g[['t_s','local_x_m','local_y_m','spread_on','vxy','swath_m','disc_rpm','mode']].iloc[::80].to_string(index=False))
 print(g['mode'].value_counts(),g[['local_x_m','local_y_m']].describe())
 print(np.flatnonzero(np.diff(g.spread_on.to_numpy()))/10)
