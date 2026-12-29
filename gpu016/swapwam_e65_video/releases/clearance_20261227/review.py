"""Re-score immutable physics traces. Never condition flight control on these target data."""
from pathlib import Path
import pandas as pd,numpy as np,sys,json,os,itertools,hashlib
P=Path(__file__).resolve().parent
os.chdir(P)
B=P.parent/'E69';D=P.parent/'E66/all96'
sys.path.insert(0,str(D.parent))
from score import score,check,get
final='--final' in sys.argv
def save(x,n):
    pd.DataFrame(x).to_csv(n+'.csv',index=False,float_format='%.9f')
def read(folder):
    return get(folder/'result.json'),np.load(folder/'trace.npz')['flight']
def legs(a,x,za):
    d=a['config']['d'];ev={(z[1],z[3]):z for z in a['records']}
    for j in range(1,a['orders']+1):
        if j>1 and ('receipt',j-1) not in ev:break
        t0=0 if j==1 else ev['release',j-1][0]
        t1=ev['hook',j][0] if ('hook',j) in ev else x[-1,0]
        u=x[(x[:,0]>=t0-1e-5)&(x[:,0]<=t1+.001)]
        y=np.c_[u[:,0]-t0,u[:,2],u[:,3]-za,np.hypot(u[:,4],u[:,5]),u[:,6]]
        for step in range(10,96,5):
            goal=d*step/100
            ix=np.flatnonzero(u[:,1]>=goal)
            if len(ix) and ix[0]>0:
                k=ix[0];w=(goal-u[k-1,1])/(u[k,1]-u[k-1,1])
                yield dict(lap=j,loc=step,**dict(zip(['elapsed','y','h','v','vz'],y[k-1]*(1-w)+w*y[k])))
def prefix(tag,d,f,r,x):
    if tag=='strict' or (tag=='paced' and (B/'pace/continuous'/f.name).is_dir()):
        old,y=read(B/('settle' if tag=='strict' else 'pace')/'continuous'/f.name)
        if tag=='strict' and r['metrics']['failure']=='return_clearance':
            faults=[int(i) for i,l in old['light_clear'].items() if l[2] or l[3]]
            assert faults and min(faults)==len(r['light_clear'])
            pre=x[:-1];assert np.array_equal(pre,y[:len(pre)])
        else:
            assert np.array_equal(x,y) and r['metrics']==old['metrics'],(tag,r['case'])
            pre=x
        return len(pre)
    return 0
def summary(a,p):
    z=a[a.completed];v=z.end_error.abs();s=z.real_low;b=z.sim_low
    return dict(n=len(a),done=len(z),orders=a.orders.sum(),delivered=a.delivered.sum(),low=s.sum(),miss=(s&~b).sum(),fp=(~s&b).sum(),unknown=a.real_low.sum()-s.sum(),mae=v.mean(),p90=v.quantile(.90),bias=z.end_error.mean(),wape=100*z.dt.abs().sum()/z.real_seconds.sum() if len(z) else np.nan,wh=z.wh.sum(),kg=z.kg.sum(),sec=z.seconds.sum(),next_n=len(p),next_expected=a.orders.sum()-len(a),next_mae=p.dp.abs().mean(),desc_touch=a.desc_touch.sum(),loaded_low=a.loaded_low.sum(),failures=json.dumps(a[~a.completed].reason.value_counts().to_dict()))
check(D,'inputs.sha')
t=pd.read_csv(D/'targets.csv').merge(pd.read_csv(D/'levels.csv'),on=['rid','lap'],validate='1:1')
cases=pd.read_csv('strict/audit.csv')
assert len(cases)==53 and cases.orders.sum()==151 and cases.rid.nunique()==53
probes=set(pd.read_csv(B/'pace/audit.csv').rid)
flights=[];stages=[];contacts=[];points=[]
arms=['strict','paced','guided']
for tag in arms:
    d=Path(tag);check(d,'frozen.sha');check(d,'inputs.sha')
    for n in ['audit.csv','inputs.sha','homes.json']:
        assert (d/n).read_bytes()==(B/'settle'/n).read_bytes()
    for a in cases.itertuples():
        p=d/'continuous'/(a.rid+'_archive_keep')
        if not (p/'result.json').exists():
            assert not final,(tag,a.rid)
            continue
        g=t[t.rid==a.rid].sort_values('lap')
        z,h=score('fixed',p,g,a);r,x=read(p)
        assert r['length']==16.3
        k=dict(arm=tag,rid=a.rid,chosen=a.rid in probes)
        f=prefix(tag,d,p,r,x)
        clear=r['light_clear'];approach=r['approach_contact'];heavy=r['heavy_clear']
        foul=[int(i) for i,l in clear.items() if l[2]>0 or l[3]>0]
        assert len(foul)<=1 and bool(foul)==(z['reason']=='return_clearance')
        assert not foul or foul[0]==z['delivered']+1
        if z['completed']:assert len(clear)==len(heavy)==len(approach)==a.orders
        for j,l in clear.items():
            app=approach.get(j,[None]*7);hv=heavy.get(j,[None]*4)
            contacts.append(dict(**k,lap=int(j),min_clear=l[0],below=l[2],contact=l[3],at=l[6],approach_s=app[0],tip_ground_s=app[1],max_tip_speed=app[2],min_tip_height=app[3],near_ground_s=app[4],tip_offset=app[5],first_touch=app[6],heavy_s=hv[0],min_heavy=hv[1],heavy_below=hv[3]))
        z.update(k);z.update(ref_frames=f,desc_touch=any(v[1]>0 for v in approach.values()),loaded_low=any(v[3]>0 for v in heavy.values()))
        flights.append(z)
        for y in h:y.update(k);stages.append(y)
        za=get(d/'static'/a.rid/'scene_meta.json')['pad_A'][2]
        for y in legs(r,x,za):points.append(dict(**k,**y))
a=pd.DataFrame(flights);p=pd.DataFrame(stages);c=pd.DataFrame(contacts)
save(a,'sorties');save(p,'phases');save(c,'contacts')
p=p[p.stage=='next_decision']
u=pd.read_csv('profile/points.csv').query("kind=='progress' and arm=='real'")
keys=['rid','lap','loc'];measure=['elapsed','h','y','v','vz']
v=pd.DataFrame(points).merge(u[keys+measure],on=keys,suffixes=('','_real'),validate='m:1')
for k in measure:v[k+'_err']=v[k]-v[k+'_real']
assert len(v)==len(points)
save(v,'profile_pairs')
coverage=[];pairs=[];bands=[]
for name,sub in [('all',a),('prior6',a[a.chosen]),('other47',a[~a.chosen]),('within100',a[~a.over100])]:
    for tag,b in sub.groupby('arm'):
        coverage.append(dict(group=name,arm=tag,**summary(b,p[(p.arm==tag)&p.rid.isin(b.rid)])))
for tags in [*itertools.combinations(arms,2),tuple(arms)]:
    b=a[a.arm.isin(tags)];idx=b.groupby('rid').size();matched=idx[idx==len(tags)].index
    ok=b[b.completed].groupby('rid').size();done=ok[ok==len(tags)].index
    if not len(done):continue
    assert b[b.rid.isin(done)].groupby('rid').kg.apply(lambda x:x.max()-x.min()).max()<1e-5
    for arm in tags:
        q=b[(b.arm==arm)&b.rid.isin(done)]
        pairs.append(dict(arms='+'.join(tags),common=len(matched),arm=arm,**summary(q,p[(p.arm==arm)&p.rid.isin(done)])))
        w=v[(v.arm==arm)&v.rid.isin(done)]
        assert len(w)==q.orders.sum()*18
        for lo,hi in [(10,95),(10,25),(30,45),(50,65),(70,85),(90,95)]:
            r=w[w['loc'].between(lo,hi)]
            bands.append(dict(arms='+'.join(tags),arm=arm,start=lo,stop=hi,n=len(r),flights=len(q),**{k+'_mae':r[k+'_err'].abs().mean() for k in measure},**{k+'_bias':r[k+'_err'].mean() for k in measure}))
q=pd.DataFrame(coverage)
for out,label in [(q,'coverage'),(pairs,'paired'),(bands,'profiles')]:save(out,label)
print(q.query("group=='all'")[['arm','n','done','delivered','low','miss','fp','mae','p90','wape','next_mae','desc_touch','failures']].round(2).to_string(index=False))

