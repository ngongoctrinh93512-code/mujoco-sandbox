"""Matched trajectory checks. Evaluate every available outcome, including terminals without a valid landing."""
from motions import *
from score import score,check
D=Path('../E66/all96');B=Path('../E70')
check(D,'inputs.sha')
gold=pd.read_csv(D/'targets.csv').merge(pd.read_csv(D/'levels.csv'),on=['rid','lap'],validate='1:1')
A=Path('../E71')
sets={'syncz':('speed',43),'crest':('guided',53)}
strict='--final' in sys.argv
def save(rows,key):
    pd.DataFrame(rows).to_csv(key+'.csv',index=False,float_format='%.9f')
def read(p):return get(p/'result.json'),np.load(p/'trace.npz')['flight']
def seen(d):
    return {p.parent.name.split('_')[0] for p in Path(d,'continuous').glob('*/result.json')}
def metrics(f,p):
    w=f[f.completed];v=w.end_error.abs();b=w.real_low;q=w.sim_low
    j=p[(p.stage=='next_decision')&p.rid.isin(f.rid)]
    return dict(n=len(f),done=len(w),orders=f.orders.sum(),delivered=f.delivered.sum(),low=b.sum(),miss=(b&~q).sum(),fp=(~b&q).sum(),unknown=f.real_low.sum()-b.sum(),mae=v.mean(),p90=v.quantile(.90),bias=w.end_error.mean(),wape=100*w.dt.abs().sum()/w.real_seconds.sum() if len(w) else np.nan,wh=w.wh.sum(),kg=w.kg.sum(),seconds=w.seconds.sum(),next_n=len(j),next_expected=f.orders.sum()-len(f),next_mae=j.dp.abs().mean(),failures=json.dumps(f[~f.completed].reason.value_counts().to_dict()))
def main():
    flights=[];phases=[];contacts=[];support=[];stats=[];pairs=[];matched=[];done=set()
    for tag,(src,n) in sets.items():
        d=Path(tag);b=B/src
        for folder in [b,d]:
            check(folder,'frozen.sha');check(folder,'inputs.sha')
            for k in ['homes.json','inputs.sha','audit.csv']:assert (b/k).read_bytes()==(folder/k).read_bytes()
        prior=set()
        if tag in sets:
            check(A/tag,'frozen.sha')
            for f in d.glob('*.py'):
                if f.name!='launch.py':assert (A/tag/f.name).read_bytes()==f.read_bytes(),f
            prior=seen(A/tag);assert len(prior)==10 and not (prior&seen(d))
        todo=prior|seen(d)
        if tag=='syncz':check(A/src,'frozen.sha');check(A/src,'inputs.sha')
        if strict:assert len(todo)==n
        for a in pd.read_csv(b/'audit.csv').itertuples():
            rid=a.rid
            if rid not in todo:continue
            rdir=rid+'_archive_keep'
            tr=gold[gold.rid==rid].sort_values('lap')
            folder=A/tag if rid in prior else d
            b=A/src if tag=='syncz' and rid in seen(A/src) else B/src
            old,y=read(b/'continuous'/rdir)
            r,x=read(folder/'continuous'/rdir)
            assert old['config']==r['config'] and old['records'][0]==r['records'][0]
            cutoff=old['receipts'][0][0] if tag=='gentle' else old['records'][1][0]
            pre=y[y[:,0]<=cutoff]
            assert np.array_equal(pre,x[x[:,0]<=cutoff]) and len(pre)>10,(tag,rid)
            for arm,path,z,h in [(src,b,old,y),(tag,folder,r,x)]:
                if (arm,rid) in done:continue
                done.add((arm,rid))
                q,st=score('fixed',path/'continuous'/rdir,tr,a)
                q.update(arm=arm,prior=rid in prior,pre=len(pre) if arm==tag else None,same=np.array_equal(y,x) if arm==tag else None)
                for u in st:u['arm']=arm
                phases+=st
                assert r['length']==old['length']==(8 if a.route=='short' else 16.3)
                if a.route=='long':
                    if arm in ('rise','crest'):
                        assert len(z['shifts'])==sum(v[1]=='hook' for v in z['records'])
                        assert all(v[2]>0 for v in z['shifts'])
                    foul=[l for l in z['light_clear'].values() if l[2] or l[3]]
                    assert len(foul)==int(q['reason']=='return_clearance')
                    q['min_clear']=min(l[0] for l in z['light_clear'].values())
                    q['touch']=any(l[1]>0 for l in z['approach_contact'].values())
                    q['heavy_low']=any(l[3]>0 for l in z['heavy_clear'].values())
                    ev={(w[1],w[3]):w for w in z['records']}
                    for rec in z['approaches']:
                        k,t,theta,v,dist,tf,xy,dz,vend,peak=rec
                        hooked=('hook',int(k)) in ev
                        if hooked:assert xy<.30 and dz<.5 and vend<.8
                        contacts.append(dict(arm=arm,rid=rid,lap=k,hooked=hooked,entry=theta,v0=v,offset=dist,seconds=tf-t,peak=peak,final_xy=xy,final_z=dz,final_v=vend))
                else:
                    assert z['rack']==1.9
                    for event in z['mass_log']:
                        if event['action']!='support':continue
                        assert event['stable']>=100 and event['speed']<=.5 and event['mass']==0
                        support.append(dict(arm=arm,rid=rid,lap=event['lap'],first=event['first'][2],settled=event['speed'],elapsed=event['t']-event['start']))
                flights.append(q)
    f=pd.DataFrame(flights);p=pd.DataFrame(phases)
    ref=pd.read_csv(A/'flights.csv')
    for j in f[f.arm.isin(['speed','guided']) | f.prior].itertuples():
        rec=ref[(ref.rid==j.rid)&(ref.arm==j.arm)].iloc[0]
        assert rec.completed==j.completed and rec.delivered==j.delivered
        for k in ['wh','kg','seconds','last_soc']:assert abs(rec[k]-getattr(j,k))<1.e-6
    print('checked E71 references',flush=True)
    save(f,'flights');save(p,'phases');save(contacts,'alignment');save(support,'support')
    for tag,(src,n) in sets.items():
        q=f[f.arm==tag]
        if not len(q):continue
        u=f[(f.arm==src)&f.rid.isin(q.rid)]
        assert len(q)==len(u)
        ok=set(q[q.completed].rid)&set(u[u.completed].rid)
        for label,ids in [('all',set(q.rid)),('new',set(q[~q.prior].rid)),('prior',set(q[q.prior].rid)),('common',ok),('within100',set(q[~q.over100].rid))]:
            if not ids:continue
            for arm,s in [(src,u),(tag,q)]:
                stats.append(dict(test=tag,group=label,arm=arm,**metrics(s[s.rid.isin(ids)],p[p.arm==arm])))
        for rid in sorted(set(q.rid)):
            a=u[u.rid==rid].iloc[0];b=q[q.rid==rid].iloc[0]
            assert (a.orders,a.real_end)==(b.orders,b.real_end)
            if rid in ok:assert abs(a.kg-b.kg)<1e-5
            pairs.append(dict(test=tag,rid=rid,prior=b.prior,base_done=a.completed,new_done=b.completed,common=rid in ok,base_reason=a.reason,reason=b.reason,dwh=b.wh-a.wh if rid in ok else None,dseconds=b.seconds-a.seconds if rid in ok else None,mae_gain=abs(a.end_error)-abs(b.end_error) if rid in ok else None))
        ids=['rid','lap','stage']
        both=p[p.arm==src].merge(p[p.arm==tag],on=ids,suffixes=('_base','_test'),validate='1:1')
        for group,d in [('all',both),('new',both[both.rid.isin(q[~q.prior].rid)]),('common',both[both.rid.isin(ok)])]:
            for stage,v in d.groupby('stage'):
                for pref in ['base','test']:
                    matched.append(dict(test=tag,group=group,stage=stage,n=len(v),arm=src if pref=='base' else tag,dt=v['dt_'+pref].mean(),dp=v['dp_'+pref].mean(),mae_t=v['dt_'+pref].abs().mean(),mae_pp=v['dp_'+pref].abs().mean()))
    a=pd.DataFrame(stats)
    save(a,'summary');save(pairs,'pairs');save(matched,'matched')
    print(a.query("group=='all'")[['test','arm','n','done','orders','delivered','low','miss','unknown','mae','p90','next_mae','wape','failures']].round(2).to_string(index=False))
if __name__=='__main__':main()

