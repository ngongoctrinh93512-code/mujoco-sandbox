"""Independent auger proxy versus hopper drawdown on same flights."""
from spatial import *
def calc(path):
    x=pq.read_table(path,columns=['rid','t_s','spread_on','spread_valve','disc_rpm'],use_threads=False).to_pandas()
    idx=x.rid.to_numpy();dt=np.diff(x.t_s.to_numpy(float),prepend=0)
    dt[np.r_[True,idx[1:]!=idx[:-1]]]=0
    x['rot']=x.spread_valve.fillna(0)*dt
    x['reported']=x.spread_valve.notna() & x.spread_on.eq(1)
    x['mass']=x.disc_rpm.fillna(0)*dt/1000
    return x.groupby('rid').agg({'rot':'sum','mass':'sum','reported':'sum','spread_on':'sum'})
if __name__=='__main__':
    paths=sorted((SOURCES[0]/'trajectories_spread').glob('*.parquet'))
    with ProcessPoolExecutor(N) as pool:
        raw=pd.concat(pool.map(calc,paths)).reset_index()
    raw['fid']=raw.rid.map(lambda v:hashlib.sha256(v.encode()).hexdigest()[:16])
    a=pd.read_csv('out/flight_mass.csv',dtype={'fid':str,'account':str}).merge(raw,on='fid',validate='1:1')
    assert (abs(a.mass-a.raw)<1e-6).all()
    s=a[(a.reported>=.9*a.spread_on)&(a.rot>0)].copy()
    s['k']=s.delta/s.rot
    rows=[]
    for model,m in s.groupby('drone_type'):
        pred=m.fold.map({f:m[m.fold!=f].k.median() for f in m.fold.unique()})
        old={'T100S':.010439,'T70P':.012278,'T60':.005225}[model]
        rows.append(dict(model=model,n=len(m),k=m.k.median(),lo=m.k.quantile(.25),hi=m.k.quantile(.75),
            old_mae=abs(m.delta-m.rot*old).mean(),new_mae=abs(m.delta-m.rot*pred).mean(),flow_mae=m.oof.mean()))
    r=pd.DataFrame(rows);r.to_csv('out/auger.csv',index=False);print(r.to_string())
