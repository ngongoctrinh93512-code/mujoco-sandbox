"""E106 lift vs E105 measurement-only change and E103 reference. Never remove failures from delivered rates."""
from pathlib import Path
import os,numpy as np,csv,json,hashlib
from gates103 import gates
def root(i):return Path(os.getenv('E'+str(i),'../E'+str(i)))
def read(p):return json.loads(p.read_bytes())
def tab(p):return list(csv.DictReader(open(p)))
def save(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
ids=[r['case'] for r in tab(root(85)/'base/run/jobs.csv')]
empty={r['case']:r for r in tab('actual103.csv')}
loaded={r['case']:r for r in tab(root(85)/'truth81.csv')}
start={r['case']:r for r in tab(root(99)/'prediction99.csv')}
pre={(r['case'],r['arm']):r for r in tab(root(103)/'cases103.csv')}
pre.update({(r['case'],r['arm']):r for r in tab(root(105)/'cases105.csv')})
arms=['joint','hold','echo','rise']
data={};d={};kin={}
for host in ('14','16'):
    for q in read(Path('base/kin106'+host+'.json')):kin[q['case']]=q
    for path,arm in [(root(95)/('base/baseline95'+host+'.json'),'joint'),(root(103)/('base/audit103'+host+'.json'),'hold'),(root(105)/('base/audit105'+host+'.json'),'echo'),(Path('base/audit106'+host+'.json'),'rise')]:
        for q in read(path):
            if q['arm']==arm:data[q['case'],arm]=q
assert len(data)==len(ids)*4==192
audit=[]
for j,i in enumerate(ids):
    paths=[root(91)/'base/combined91runs',root(103)/'base/runs103',root(105)/'base/runs105',Path('base/runs106')]
    for arm,folder in zip(arms,paths):
        q=data[i,arm];p=folder/q['path'];a=read(p)
        assert q['sha']==hashlib.sha256(p.read_bytes()).hexdigest()==q['release']['sha']
        assert a['case']==i and a['arm']==arm
        assert q['success']==a['metrics']['finished']==a['judge85']['accepted']==q['release']['valid']
        out=dict(case=i,arm=arm,group='early' if j<30 else 'late',ok=int(q['success']),low=int(q['low']),failure=q['failure'],score=q['score'])
        if arm=='echo':source=a
        if arm=='rise':
            assert source['records'][:2]==a['records'][:2]
            tr=a['rise106'];dwell=0;prev=0.;first=None
            for t,sec,k,known,obs,gate,h,dc,value in tr:
                assert known==a['pings105'][k][4]
                if known:assert abs(obs-a['pings105'][k][6])<.00001
                dwell=dwell+1 if known and obs<gate and h>=-.5 else 0
                assert dc==dwell and prev<=value<=min(prev+.30001,6.)
                if value>prev:assert dc>=4
                if first is None and (not known or value>0):first=t
                prev=value
            assert first==q['first'] and prev==q['rise'] and q['missing']==sum(1 for row in tr if not row[3])
            identical=source['metrics']==a['metrics'] and source['log']==a['log']
            if first is None and q['failure']!='lift_range_unconfirmed':assert identical
            if first is not None:assert a['log'][:int(first*4)]==source['log'][:int(first*4)]
            for key in ('guard103','approach103','light103'):assert source[key]==a[key]
            for key in ('initial_hash','spec','world','ref_A'):assert source[key]==a[key]
            pulses=np.array(a['pings105'])
            assert np.all(np.diff(pulses[:,0])==1) and pulses[0,0]==0
            assert (pulses[:,2]>=0).all() and (pulses[:,2]<=5).all()
            assert (pulses[:,6]>=0).all() and (pulses[:,6]<=59.3).all()
            assert np.all((pulses[:,6]>=.1)==(pulses[:,4]>0))
            q.update(samples=len(pulses),history=sum(pulses[:,2]>0),different=sum(pulses[:,3]!=pulses[:,4]))
            assert len(pulses)==q['samples'] and sum(pulses[:,2]>0)==q['history'] and sum(pulses[:,3]!=pulses[:,4])==q['different']
            light=a['light103'].get('1');approach=a['approach103'].get('1')
            if q['success']:
                assert light[0]>=.5 and light[3]==0 and approach[3]>=.5 and approach[1]==0
                assert kin[i]['phys']==q['phys']
            audit.append(dict(case=i,rise=prev,missing=q['missing'],first=first,identical=identical,original=source['metrics']['failure'] or 'ok',current=q['failure'] or 'ok',pulses=q['samples'],history=q['history'],old_read=sum(pulses[:,3]),new_read=sum(pulses[:,4]),changed=q['different'],cruise_min=light[0] if light else None,approach_min=approach[3] if approach else None,contact=bool((light and light[3]) or (approach and approach[1]))))
        if q['success']:
            m=q['release']
            assert q['moves']=='00' and q['detected']==1 and m['receipt'] and m['landed'] and m['contact_ticks']==151 and m['final_min_support']>=.5 and m['low_s']>=2. and m['last2s_max_kg']<32 and m['dwell']>=8.8
            for key in 'seconds wh before_wh loaded_wh mean100 max_angle clear_sample pp duration'.split():out[key]=q[key]
            out['hook_s']=a['records'][1][0]
            out['hook_mae']=abs(kin[i]['start_z']-float(start[i]['actual'])) if arm=='rise' else float(pre[i,arm]['hook_mae'])
            if i in loaded:
                truth=loaded[i]
                for name in ['z','v','vz']:
                    out[name+'_mae']=np.mean([abs(q[name+str(k)]-float(truth[name+str(k)])) for k in (140,100,60,20,5)])
                out['z20_mae']=abs(q['z20']-float(truth['z20']))
                out['pp_mae']=abs(q['pp']-float(truth['pp']))
                out['duration_mae']=abs(q['duration']-(float(truth['d'])-float(truth['h'])))
            track=np.array(a['track'])
            end=a['records'][2][0]-q['after_low']-q['duration']
            assert abs(end-a['records'][1][0])<2.1
            approach=gates(track[:,0],track[:,1:3],track[:,3],np.linalg.norm(track[:,4:6],axis=1),track[:,6],a['world']['B'][:2],end)
            assert len(approach)==25,(i,arm,approach)
            for k in ['duration','t5','v20','v5','z20','z5','vz20']:
                out['empty_'+k]=approach[k]
                out['empty_'+k+'_mae']=abs(approach[k]-float(empty[i][k]))
        d[i,arm]=out
save('cases106.csv',list(d.values()));save('checks106.csv',audit)
rows=[]
for group,g in [('all',ids),('early',ids[:30]),('late',ids[30:]),('previously_interrupted',[i for i in ids if pre[i,'double']['failure']=='approach_clearance'])]:
    for l,r in [('rise','echo'),('rise','hold'),('rise','joint')]:
        for key in d[next(i for i in ids if d[i,'rise']['ok'] and i in loaded),'rise']:
            if key in ['group','case','failure','arm']:continue
            shared=[i for i in g if key in d[i,l] and key in d[i,r]]
            if not shared:continue
            x,y=[np.array([d[i,k][key] for i in shared],float) for k in [l,r]]
            v=x-y;n=len(v);rng=np.random.default_rng(103)
            ix=(rng.integers(n,size=(10000,(n+2)//3,1))+np.arange(3)).reshape(10000,-1)[:,:n]%n
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
            rows.append(dict(group=group,left=l,right=r,key=key,n=n,left_mean=x.mean(),right_mean=y.mean(),delta=v.mean(),lo=lo,hi=hi,less=sum(v< -1.e-6),more=sum(v>1.e-6)))
save('paired106.csv',rows)
from collections import Counter
print(Counter((a['original'],a['current']) for a in audit))
for a in rows:
    if a['group']=='all' and a['key'] in ('wh','seconds','pp_mae','hook_mae','z_mae','z20_mae','duration_mae','empty_t5_mae','empty_duration_mae'):
        print(a['right'],a['key'],a['n'],*[round(float(a[n]),3) for n in ('right_mean','left_mean','delta','lo','hi')])
ref={r['case']:r for r in tab('real106.csv')}
assert ref.keys()==loaded.keys()
dep=[]
for i in ids:
    if i not in ref or not data[i,'rise']['success']:continue
    for g in (2,5,10,20,40,80):
        r=dict(case=i,gate=g,mode=ref[i]['mode'],rise=data[i,'rise']['rise'],group=d[i,'rise']['group'])
        for j,k in enumerate('tvz'):
            r['actual_'+k]=float(ref[i][k+str(g)])
            for arm in ('hold','rise'):
                r[arm+'_'+k]=data[i,arm]['early'][str(g)][j]
                r[arm+'_'+k+'_ae']=abs(r[arm+'_'+k]-r['actual_'+k])
        dep.append(r)
save('depart106.csv',dep)
for g in (5,20,40):
    for subset in ('all','rise','late'):
        v=[r for r in dep if r['gate']==g and (subset=='all' or subset=='rise' and r['rise']>0 or subset==r['group'])]
        if not v:continue
        print('gate',g,subset,len(v),'actual hold rise AEs',*[round(np.mean([r[k] for r in v]),2) for k in ('actual_t','hold_t','rise_t','hold_t_ae','rise_t_ae','actual_z','hold_z','rise_z','hold_z_ae','rise_z_ae','actual_v','hold_v','rise_v')])
