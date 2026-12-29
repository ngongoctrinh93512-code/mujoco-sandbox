"""Independent native-clock labels, date exclusion, truncated-prefix and nearest-donor check."""
from rebuild import *
assert __debug__
f=B/'inputs/yu.parquet'
assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((B/'E68/independent/approved_source.json').read_text())['sha256']
data=pd.read_parquet(f,columns='work_date rid t_s local_x_m local_y_m vxy vup soc_pct load_kg'.split()).sort_values(['work_date','rid','t_s'])
groups={k:g for k,g in data.groupby('rid')}
def series(rid,delay=0):
    g=groups[rid]
    x=g['t_s local_x_m local_y_m vxy vup soc_pct load_kg'.split()].to_numpy(float).T[:,delay:].copy()
    x[0]-=x[0,0]
    return x
def one(x,t):
    i=t*10
    _,xx,yy,v,u,s,m=x[:,:i+1]
    last=m[max(0,i-5):i+1];vail=last[np.isfinite(last)]
    loaded=len(vail)>0 and vail[-1]>=30
    r=np.hypot(xx-xx[0],yy-yy[0]);k=min(t,4)
    return np.asarray([s[i]/12.,3*loaded,max(0,s[max(0,i-200)]-s[i])/3,r[i]/45,(r[i]-r[i-10*k])/max(1,k)/5,v[i]/6.,u[i]/3])
def lookup(lib,obs):
    candidates=[]
    for n,(i,j) in enumerate(zip(lib.idx,[*lib.idx[1:],len(lib.x)])):
        ds=np.linalg.norm(lib.x[i:j]-obs,axis=1)
        r=ds.argmin()
        candidates.append((ds[r],n,lib.y[i+r]))
    a=sorted(i[2] for i in sorted(candidates)[:15])
    return [a[7],.8*a[11]+.2*a[12]]
p=pd.read_csv('population.csv').set_index('rid')
assert p.index.is_unique and set(p.index)==set(groups)
q=pd.read_csv('origins.csv')
for day,g in q.groupby('target_day'):
    old=p[(p.day<day)&p.why.isin(['cold','use'])].reset_index().sort_values(['day','rid'])
    assert g.source.tolist()==old.rid.tolist()[-60:] and min(g.rows)>0 and (g.source_day<day).all()
assert set(q.target_day)==set(p[p.why.eq('use')].day)
extra=pd.read_csv('added.csv').set_index('rid')
assert not set(extra.index)&set(q.source)
assert (extra.latest<extra.day).all()
fit=json.loads(Path('fit.json').read_text())
libs={line:Library(line) for line in fit}
for line,ids in fit.items():
    lib=libs[line]
    for rid,i,j in zip(ids,lib.idx,[*lib.idx[1:],len(lib.x)]):
        assert p.loc[rid,'day']==days[line][0]
        a=series(rid)
        for t in [0,(j-i)//2,j-i-1]:
            assert np.allclose(one(a,t),lib.x[i+t])
            assert lib.y[i+t]==a[5,t*10]-a[5,t*10:t*10+601].min()
for name,n in [('pred',96),('steps_forward',441),('steps_extra',44)]:
    a=pd.read_csv(name+'.csv');assert a.rid.nunique()==n
    if name=='steps_forward':assert set(a.rid)==set(p.index[p.why.eq('use')])
    if name=='steps_extra':assert set(a.rid)==set(extra.index)
    for rid,g in a.groupby('rid'):
        delay=int(round(10*extra.loc[rid,'delay'])) if name=='steps_extra' else 0
        x=series(rid,delay)
        t,s=x[0],x[5]
        assert not np.isnan(s).any()
        assert np.array_equal(g.sec,np.arange(len(t[::10])))
        assert np.array_equal(g.soc,s[::10])
        assert np.array_equal(g.target,[s[j:j+601].min() for j in range(0,len(t),10)])
        low=np.flatnonzero(s<20.)
        assert np.allclose(g.cross,low[0]/10. if len(low) else np.nan,equal_nan=True)
        if name!='pred':continue
        line=g.iloc[0].line;lib=libs[line]
        assert p.loc[rid,'day']==days[line][1] and rid not in fit[line]
        for k in [1,len(g)//2,len(g)-1]:
            v=one(x,k)
            assert np.allclose(v,states(x[:,:10*k+1])[-1])
            assert np.allclose(g.iloc[k].soc-np.array(lookup(lib,v)),g.iloc[k][['median','q80']].to_numpy(float))
    print(name,n,len(a),'labels passed',flush=True)
print('all passed',flush=True)

