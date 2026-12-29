"""All accounting external to policy, checks identical manifests/receipts/masses/rewards and pairing."""
from pathlib import Path
import pandas as pd,numpy as np,sys,json,os
from itertools import combinations
P=Path(__file__).resolve().parent
os.chdir(P)
sys.path.insert(0,str(P.parent/'E66'))
from score import check,get,score,intervals
D=P.parent/'E66/all96';J=P.parent/'E68/joint'
def save(a,name):
    a.to_csv(name+'.csv',index=False,float_format='%.9f')
def extract(f,d,p,H):
    r=get(p/'result.json');m=r['metrics'];x=np.load(p/'trace.npz')['flight']
    spec=get(d/'static'/r['case']/'scene_meta.json')
    zA=spec['pad_A'][2];zB=spec['pad_B'][2]
    length=r.get('length',12.)
    assert length==(12. if f in ('joint','carry') else 8. if H.route.iloc[0]=='short' else 16.3)
    key=dict(arm=f,rid=r['case'],route=H.route.iloc[0])
    h=H.iloc[0];spans=intervals(x,h.level_hi,h.level_lo)
    if f in ('carry','both','descent','gentle'):
        msg=r['mass_log']
        assert sum(z['action']=='return' for z in msg)==m['delivered']
        times=[z['t'] for z in msg]
        assert all(a<b for a,b in zip(times,times[1:]))
        for j,z in enumerate(msg):
            assert z['action']==('return' if j%2==0 else ('land' if z['phase']=='LAND_A' else 'exchange'))
            if z['action']=='return':
                assert abs(z['t']-r['receipts'][j//2][0])<.003
                assert z['mass']==13.42
            if z['action']=='exchange':assert z['speed']<.8 and z['mass']==0
            assert abs(z['kg']-z['mass']-1.2)<1e-6
        assert r['remaining_mass']==(13.42 if len(msg)%2 else 0)
    approaches={z[0]:z for z in r.get('approaches',[])}
    gates=[];out=[]
    records={(v[1],v[3]):v for v in r['records']}
    for j,row in enumerate(H.itertuples(),1):
        rec=dict(**key,lap=j,first=j==1,delivered=j<=m['delivered'],length=length,complete=m['finished'])
        if j in approaches:
            ap=approaches[j];rec.update(entry_t=ap[1],initial_swing=ap[2],initial_tip_v=ap[3],initial_xy=ap[4],tip_xy=ap[6],tip_z=ap[7],tip_v=ap[8],max_swing=ap[9])
        if ('hook',j) in records:
            v=records['hook',j]
            assert rec['tip_xy']<.30 and rec['tip_z']<.50 and rec['tip_v']<.80
            rec.update(hook_s=v[0],hook_agl=v[7]-zB)
        if ('release',j) in records:rec.update(release_s=records['release',j][0],release_agl=records['release',j][7]-zA)
        if j<=min(len(spans),m['delivered']):
            b,e=spans[j-1]
            assert records['hook',j][0]-.11<=x[b,0]<x[e,0]<=records['receipt',j][0]+.11,(key,j,x[b,0],x[e,0])
            rec.update(loading_lag=x[b,0]-records['hook',j][0],release_lag=records['release',j][0]-x[e,0])
            rec.update(hook_agl_force=x[b,3]-zB,drop_agl_force=x[e,3]-zA,hook_force_t=x[b,0],release_force_t=x[e,0])
            # Terminal gate distances relative to that leg's release, consistent with real telemetry.
            y=x[b:e+1];dist=np.linalg.norm(y[:,1:3]-y[-1,1:3],axis=1)
            for radius in [20,5]:
                w=np.flatnonzero(dist<=radius)
                if len(w):
                    u=y[w[0]];rec['sec'+str(radius)]=y[-1,0]-u[0];rec['h'+str(radius)]=u[3]-y[-1,3];rec['pp'+str(radius)]=u[7]-y[-1,7]
            if 'sec20' in rec and 'sec5' in rec:rec['sec_outer']=rec['sec20']-rec['sec5']
            m0=e
            m1=spans[j][0] if j<len(spans) else len(x)-1
            if m1>m0 and (j<len(spans) or m['finished']):
                v=x[m0:m1+1];a=v[:,1]/spec['pad_B'][0]
                moving=(a>=.25)&(a<=.75)&(np.linalg.norm(v[:,4:6],axis=1)>=2.)
                if moving.any():rec['mid_force']=np.median(v[moving,9])/9.81
        out.append(rec)
    return out,[dict(**key,**v) for v in r.get('mass_log',[])],[dict(**key,lap=k,min_clr=v[0],below_1m=v[1],below_gate=v[2],contact_s=v[3],contact_speed=v[4],offset=v[5],last_contact=v[6]) for k,v in r.get('light_clear',{}).items()]
def status(a,b):
    g=a[a.completed]
    e=g.end_error
    n=b[b.rid.isin(a.rid)&(b.stage=='next_decision')]
    s=g.real_low;p=g.sim_low
    return dict(n=len(a),done=len(g),orders=a.orders.sum(),delivered=a.delivered.sum(),low_unscored=a.real_low.sum()-s.sum(),low=s.sum(),miss=(s&~p).sum(),fp=(~s&p).sum(),mae=e.abs().mean(),p90=e.abs().quantile(.9),bias=e.mean(),wape=100*g.dt.abs().sum()/g.real_seconds.sum() if len(g) else None,next_n=len(n),next_expected=(a.orders-1).sum(),next_mae=n.dp.abs().mean(),wh=g.wh.sum(),kg=g.kg.sum(),seconds=g.seconds.sum(),failures=json.dumps(a[~a.completed].reason.value_counts().to_dict()))
def run():
    assert __debug__
    check(D,'inputs.sha')
    q=pd.read_csv(D/'audit.csv');t=pd.read_csv(D/'targets.csv').merge(pd.read_csv(D/'levels.csv'),on=['rid','lap'],validate='1:1')
    groups=[('joint',J,96),('rig',P/'rig',96),('carry',P/'carry',43),('both',P/'both',43),('descent',P/'descent',43)]
    for name,n in [('ridge',53),('settle',53),('pace',6),('level',53),('gentle',43)]:
        if Path(name,'frozen.sha').is_file():groups.append((name,P/name,n))
    a=[];b=[];c=[];v=[];l=[]
    for f,d,N in groups:
        check(d,'frozen.sha')
        assert (d/'inputs.sha').read_bytes()==(D/'inputs.sha').read_bytes()
        assert (d/'homes.json').read_bytes()==(J/'homes.json').read_bytes()
        check(d,'inputs.sha')
        jobs=pd.read_csv(d/'audit.csv')
        if f=='pace':
            assert N==len(jobs) and set(jobs.rid)==set('R0995306245 R1046552264 R3722238629 R0299435788 R4511853386 R0116644224'.split())
        else:assert len(jobs)==N and set(jobs.rid)==set(q[q.route==('short' if N==43 else 'long')].rid if N<96 else q.rid)
        count=0
        for u in jobs.itertuples():
            p=d/'continuous'/(u.rid+'_archive_keep')
            if not (p/'result.json').exists():continue
            g=t[t.rid==u.rid].sort_values('lap')
            r,h=score('fixed',p,g,u)
            for z in [r,*h]:z['arm']=f
            a.append(r);b.extend(h)
            w,y,z=extract(f,d,p,g)
            c.extend(w);v.extend(y);l.extend(z);count+=1
        if '--final' in sys.argv:assert count==N,(f,count,N)
    a=pd.DataFrame(a);b=pd.DataFrame(b);c=pd.DataFrame(c)
    assert len(a)==len(a.drop_duplicates(['arm','rid']))
    if len(v):save(pd.DataFrame(v),'exchange')
    if len(l):save(pd.DataFrame(l),'clearance')
    q=pd.read_csv('rate/terminal.csv')
    ref=q[q.radius==20][['rid','lap','real_start_h','real_sec']].merge(q[q.radius==5][['rid','lap','real_sec']],on=['rid','lap'],suffixes=('_20','_5'),validate='1:1')
    ref['real_outer']=ref.real_sec_20-ref.real_sec_5
    ref=ref.merge(pd.read_csv('native/endpoints.csv')[['rid','lap','hook_radar','drop_radar']],on=['rid','lap'],validate='1:1').merge(pd.read_csv('native/returns.csv')[['rid','lap','mid_q','crossed']],on=['rid','lap'],validate='1:1')
    c=c.merge(ref,on=['rid','lap'],validate='m:1',how='left')
    cover=[];pairs=[];gates=[];changes=[]
    for (line,f),x in a.groupby(['route','arm']):
        cover.append(dict(route=line,arm=f,**status(x,b[b.arm==f])))
    for line,x in a.groupby('route'):
        for tag,base in [('rig','joint'),('carry','joint'),('both','rig'),('both','carry'),('both','joint'),('descent','both'),('descent','joint'),('ridge','rig'),('ridge','joint'),('settle','ridge'),('settle','joint'),('pace','settle'),('level','ridge'),('gentle','both')]:
            rows=x[x.arm==base].merge(x[x.arm==tag],on=['rid','orders','real_end','real_seconds'],suffixes=('_a','_b'),validate='1:1')
            if not len(rows):continue
            k=dict(route=line,base=base,test=tag)
            for j in rows.itertuples():
                changes.append(dict(**k,rid=j.rid,base_status=j.reason_a or 'ok',test_status=j.reason_b or 'ok',new=j.completed_b and not j.completed_a,lost=j.completed_a and not j.completed_b))
            ok=rows[rows.completed_a&rows.completed_b]
            assert np.allclose(ok.kg_a,ok.kg_b)
            for f in [base,tag]:
                h=x[(x.arm==f)&x.rid.isin(ok.rid)]
                pairs.append(dict(**k,arm=f,matched=len(rows),**status(h,b[b.arm==f])))
            for col,target in [('sec_outer','real_outer'),('sec5','real_sec_5'),('h20','real_start_h'),('hook_agl_force','hook_radar'),('drop_agl_force','drop_radar'),('mid_force','mid_q')]:
                w=c[c.route==line]
                right=w[w.arm==tag][['rid','lap',col,target,'crossed']];y=w[w.arm==base][['rid','lap',col]].merge(right,on=['rid','lap'],suffixes=('_old','_new'),validate='1:1').dropna(subset=[col+'_old',col+'_new',target])
                if col=='mid_force':y=y[y.crossed==True]
                if not len(y):continue
                z=y[target];old=y[col+'_old'];new=y[col+'_new']
                gates.append(dict(**k,metric=col,n=len(y),real=z.mean(),old=old.mean(),new=new.mean(),mae_old=(old-z).abs().mean(),mae_new=(new-z).abs().mean()))
    save(a,'sorties');save(b,'phases');save(c,'events')
    for title,values in [('paired',pairs),('gates',gates),('coverage',cover),('changes',changes)]:save(pd.DataFrame(values),title)
    print(pd.DataFrame(cover)[['route','arm','n','done','delivered','low','miss','fp','mae','p90','wape','next_mae']].round(2).to_string(index=False))
if __name__=='__main__':run()
