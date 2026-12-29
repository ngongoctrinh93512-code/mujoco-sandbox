from check_events import *
from score import score
import itertools
D=Path('../E66/all96')
B=Path('../E69/both')
cases=pd.read_csv(B/'audit.csv')
assert len(cases)==43 and cases.orders.sum()==190 and cases.rid.nunique()==43
check(D,'inputs.sha')
t=pd.read_csv(D/'targets.csv').merge(pd.read_csv(D/'levels.csv'),on=['rid','lap'],validate='1:1')
flights=[];events=[];stages=[]
for tag in ['timed','damped']:
    d=Path(tag);check(d,'frozen.sha');check(d,'inputs.sha')
    for n in ['audit.csv','inputs.sha','homes.json']:assert (d/n).read_bytes()==(B/n).read_bytes()
    for a in cases.itertuples():
        p=d/'continuous'/(a.rid+'_archive_keep')
        if not (p/'result.json').exists():
            assert '--final' not in sys.argv
            continue
        g=t[t.rid==a.rid].sort_values('lap')
        r=get(p/'result.json');x=np.load(p/'trace.npz')['flight']
        assert r['length']==8 and r['rack']==1.9
        z,h=score('fixed',p,g,a);z['arm']=tag
        for y in h:y['arm']=tag;stages.append(y)
        ev=list(handoff(r,x,tag));events+=ev
        if z['completed']:assert len(ev)==a.orders and not r['remaining_mass']
        tr=r['transfer'] or {}
        z.update(support=sum(u['action']=='support' for u in r['mass_log']),post_contact=r['empty_contact'],descending=tr.get('lower'),contacted=bool(tr.get('first')),stable=tr.get('stable'),clearance=r['return_clearance'])
        flights.append(z)
def save(df,name):
    df.to_csv('short_'+name+'.csv',index=False,float_format='%.9f')
def add(rows,src):
    base=pd.read_csv('../E69/'+src+'.csv')
    return pd.concat([pd.DataFrame(rows),base[base.arm.isin(['rig','both'])&(base.route=='short')]],ignore_index=True)
f=add(flights,'sorties');e=pd.DataFrame(events);s=add(stages,'phases')
save(f,'sorties');save(e,'signals');save(s,'phases')
def metrics(b):
    q=b[b.completed];v=q.end_error.abs();tag=b.arm.iloc[0]
    j=s[(s.arm==tag)&s.rid.isin(b.rid)&(s.stage=='next_decision')]
    return dict(arm=tag,n=len(b),done=len(q),orders=b.orders.sum(),delivered=b.delivered.sum(),low=q.real_low.sum(),miss=(q.real_low&~q.sim_low).sum(),fp=(~q.real_low&q.sim_low).sum(),unknown=b.real_low.sum()-q.real_low.sum(),mae=v.mean(),p90=v.quantile(.9),bias=q.end_error.mean(),wape=100*q.dt.abs().sum()/q.real_seconds.sum() if len(q) else np.nan,wh=q.wh.sum(),kg=q.kg.sum(),sec=q.seconds.sum(),next_n=len(j),next_expected=b.orders.sum()-len(b),next_mae=j.dp.abs().mean(),failures=json.dumps(b[~b.completed].reason.value_counts().to_dict()))
stats=[]
for name,q in [('all',f),('within100',f[~f.over100])]:
    for _,b in q.groupby('arm'):stats.append(dict(group=name,**metrics(b)))
for tags in itertools.combinations(sorted(f.arm.unique()),2):
    q=f[f.completed&f.arm.isin(tags)]
    idx=q.groupby('rid').size();q=q[q.rid.isin(idx[idx==2].index)]
    if not len(q):continue
    assert q.groupby('rid').kg.apply(lambda x:x.max()-x.min()).max()<1e-5
    for _,b in q.groupby('arm'):stats.append(dict(group='+'.join(tags),**metrics(b)))
v=pd.DataFrame(stats);save(v,'coverage')
print(v[v.group=='all'][['arm','n','done','delivered','low','miss','unknown','mae','p90','wape','next_mae','failures']].round(2).to_string(index=False))
if len(e):
    print(e.groupby(['branch','last']).agg(n=('rid','size'),signal=('signal','sum'),hit=('actual_hit','sum'),sim=('force_lead','median'),real=('real_lead','median'),first_v=('first_speed','median')).round(3))

