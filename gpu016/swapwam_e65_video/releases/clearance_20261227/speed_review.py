from check_events import *
from score import score
D=Path('../E66/all96')
check(D,'inputs.sha')
cases=pd.read_csv('damped/audit.csv')
t=pd.read_csv(D/'targets.csv').merge(pd.read_csv(D/'levels.csv'),on=['rid','lap'],validate='1:1')
data=[];ph=[];signals=[]
for tag in ('speed','damped'):
    check(Path(tag),'frozen.sha');check(Path(tag),'inputs.sha')
    assert Path(tag,'audit.csv').read_bytes()==Path('damped/audit.csv').read_bytes()
for a in cases.itertuples():
    if not (Path('speed/continuous')/(a.rid+'_archive_keep')/'result.json').exists():continue
    b=t[t.rid==a.rid].sort_values('lap')
    for tag in ('damped','speed'):
        p=Path(tag)/'continuous'/(a.rid+'_archive_keep')
        r=get(p/'result.json');x=np.load(p/'trace.npz')['flight']
        z,h=score('fixed',p,b,a)
        if tag=='damped':
            y=x;v=r['config'];cut=r['records'][1][0]
        else:
            assert r['config']==v and not np.array_equal(x,y)
            assert np.array_equal(y[y[:,0]<=cut],x[x[:,0]<=cut])
        assert abs(r['config']['caps']['loaded']-9.506975)<1e-5
        z['arm']=tag
        data.append(z)
        for q in h:q['arm']=tag;ph.append(q)
        signals.extend(handoff(r,x,tag))
u=pd.DataFrame(data);v=pd.DataFrame(ph)
if '--final' in sys.argv:assert len(u)==20
u.to_csv('speed_cases.csv',index=False);v.to_csv('speed_phases.csv',index=False)
pd.DataFrame(signals).to_csv('speed_signals.csv',index=False)
print(u.groupby('arm').agg(n=('rid','size'),done=('completed','sum'),delivered=('delivered','sum'),orders=('orders','sum'),low=('sim_low','sum'),real=('real_low','sum')))
print(u[~u.completed].groupby(['arm','reason']).size())
ids=u[u.completed].groupby('rid').size()
print(u[u.rid.isin(ids[ids==2].index)].groupby('arm')[['kg','seconds','wh','last_soc','real_end']].sum().round(2))
for stage in ['loaded','empty','next_decision']:
    q=v[v.stage==stage];ids=q.groupby(['rid','lap']).size()
    print(stage,q[q.set_index(['rid','lap']).index.isin(ids[ids==2].index)].groupby('arm')[['sim_t','real_t','sim_pp','real_pp','dt','dp']].mean().round(2))

