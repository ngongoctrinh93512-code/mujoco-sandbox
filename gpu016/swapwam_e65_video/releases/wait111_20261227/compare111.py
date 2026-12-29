"""E111 wait height vs E110 and E103 reference. Never remove failures from delivered rates."""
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
pre.update({(r['case'],r['arm']):r for r in tab(root(110)/'cases110.csv')})
arms=['joint','hold','rise','plane','soft','pace','wait']
data={};d={};kin={}
for host in ('14','16'):
    for q in read(Path('base/kin111'+host+'.json')):kin[q['case']]=q
    for path,arm in [(root(95)/('base/baseline95'+host+'.json'),'joint'),(root(103)/('base/audit103'+host+'.json'),'hold'),(root(106)/('base/audit106'+host+'.json'),'rise'),(root(107)/('base/audit107'+host+'.json'),'plane'),(root(108)/('base/audit108'+host+'.json'),'soft'),(root(110)/('base/audit110'+host+'.json'),'pace'),(Path('base/audit111'+host+'.json'),'wait')]:
        for q in read(path):
            if q['arm']==arm:data[q['case'],arm]=q
assert len(data)==len(ids)*7==336
audit=[]
for j,i in enumerate(ids):
    paths=[root(91)/'base/combined91runs',root(103)/'base/runs103',root(106)/'base/runs106',root(107)/'base/runs107',root(108)/'base/runs108',root(110)/'base/runs110',Path('base/runs111')]
    for arm,folder in zip(arms,paths):
        q=data[i,arm];p=folder/q['path'];a=read(p)
        assert q['sha']==hashlib.sha256(p.read_bytes()).hexdigest()==q['release']['sha']
        assert a['case']==i and a['arm']==arm
        assert q['success']==a['metrics']['finished']==a['judge85']['accepted']==q['release']['valid']
        out=dict(case=i,arm=arm,group='early' if j<30 else 'late',ok=int(q['success']),low=int(q['low']),failure=q['failure'],score=q['score'])
        if arm=='pace':source=a
        if arm=='wait':
            assert source['records'][:2]==a['records'][:2]
            for k in ('spec','world','ref_A','initial_hash','guard103','approach103','light103'):assert a[k]==source[k]
            assert a['rise106']==source['rise106']
            assert source['edits110']==a['edits110'] and source['heavy']==a['heavy']
            ops=a['guard111']
            for t,gap,delta in ops:assert gap>=1.4 and delta>0
            if ops:
                k=int(ops[0][0]*4)
                assert source['log'][:k]==a['log'][:k]
            else:assert source['metrics']==a['metrics'] and source['log']==a['log']
            if q['success']:
                assert q['before_ticks']>1 and q['first_stage'] in (3,4,5)
                assert data[i,'pace']['early']==q['early']
                assert q['cruise_contacts']==0
            tr=a['plane107'];ps=a['pings105']
            assert [r[0] for r in tr]==[p[0] for p in ps if p[1]]
            if tr:
                t0=int(a['rise106'][0][0]*5)
                assert ps[:t0]==source['pings105'][:t0] and a['log'][:int(.8*t0)]==source['log'][:int(.8*t0)]
                for slot,r,w,z,h,v in tr:
                    u=max(0.,min(1.,(8.-r)/5.))
                    assert abs(w-u*u*(3.-2.*u))<1.e-8 and (h is None)==(w==0.)
                    assert abs(v-((1.-w)*z+w*(h or 0.)))<1.e-8 and abs(ps[slot][5]-v)<.00001
            else:assert a['metrics']==source['metrics'] and a['log']==source['log']
            assert q['blended']==sum(r[2]>0 for r in tr)
            dwell=0;prev=0.
            for t,sec,k,known,obs,gate,h,dc,value in a['rise106']:
                assert known==ps[k][4]
                if known:assert abs(obs-ps[k][6])<.00001
                dwell=dwell+1 if known and obs<gate and h>=-.5 else 0
                assert dc==dwell and prev<=value<=min(prev+.30001,6.)
                if value>prev:assert dc>=4
                prev=value
            assert q['rise']==prev
            pulses=np.array(ps)
            assert np.all(np.diff(pulses[:,0])==1) and pulses[0,0]==0
            assert (pulses[:,2]>=0).all() and (pulses[:,2]<=5).all()
            assert (pulses[:,6]>=0).all() and (pulses[:,6]<=59.3).all()
            assert np.all((pulses[:,6]>=.1)==(pulses[:,4]>0))
            light=a['light103'].get('1');approach=a['approach103'].get('1')
            if q['success']:
                assert light[0]>=.5 and light[3]==0 and approach[3]>=.5 and approach[1]==0
                assert kin[i]['phys']==q['phys']
            audit.append(dict(case=i,edits=len(ops),start=ops[0][0] if ops else None,last=ops[-1][0] if ops else None,peak_delta=max([a[2] for a in ops] or [0.]),stage=q.get('first_stage'),impact=q.get('impact'),wait=q.get('wait_time'),before_ticks=q.get('before_ticks'),rise=prev,blended=q['blended'],original=source['metrics']['failure'] or 'ok',current=q['failure'] or 'ok',pulses=len(ps),cruise_min=light[0] if light else None,approach_min=approach[3] if approach else None,contact=bool((light and light[3]) or (approach and approach[1]))))
        if q['success']:
            m=q['release']
            assert q['moves']=='00' and q['detected']==1 and m['receipt'] and m['landed'] and m['contact_ticks']==151 and m['final_min_support']>=.5 and m['low_s']>=2. and m['last2s_max_kg']<32 and m['dwell']>=8.8
            for key in 'seconds wh before_wh loaded_wh mean100 max_angle clear_sample pp duration'.split():out[key]=q[key]
            heavy=a['heavy']['1']
            out.update(heavy_min=heavy[1],under_one=heavy[2],under_limit=heavy[3],impact=m['impact'],peak_support_ratio=m['peak_support_ratio'])
            out['hook_s']=a['records'][1][0]
            out['hook_mae']=abs(kin[i]['start_z']-float(start[i]['actual'])) if arm=='wait' else float(pre[i,arm]['hook_mae'])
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
save('cases111.csv',list(d.values()));save('checks111.csv',audit)
rows=[]
for group,g in [('all',ids),('prior_wait',[r['case'] for r in tab('touch111.csv') if r['n']=='110' and r['stage']=='3']),('affected',[a['case'] for a in audit if a['edits']]),('early',ids[:30]),('late',ids[30:]),('previously_interrupted',[i for i in ids if pre[i,'double']['failure']=='approach_clearance'])]:
    for l,r in [('wait','pace'),('wait','plane'),('wait','hold'),('wait','joint')]:
        for key in d[next(i for i in ids if d[i,'wait']['ok'] and i in loaded),'wait']:
            if key in ['group','case','failure','arm']:continue
            shared=[i for i in g if key in d[i,l] and key in d[i,r]]
            if not shared:continue
            x,y=[np.array([d[i,k][key] for i in shared],float) for k in [l,r]]
            v=x-y;n=len(v);rng=np.random.default_rng(103)
            ix=(rng.integers(n,size=(10000,(n+2)//3,1))+np.arange(3)).reshape(10000,-1)[:,:n]%n
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
            rows.append(dict(group=group,left=l,right=r,key=key,n=n,left_mean=x.mean(),right_mean=y.mean(),delta=v.mean(),lo=lo,hi=hi,less=sum(v< -1.e-6),more=sum(v>1.e-6)))
save('paired111.csv',rows)
from collections import Counter
print(Counter((a['original'],a['current']) for a in audit))
for a in rows:
    if a['group']=='all' and a['key'] in ('wh','seconds','pp_mae','hook_mae','z_mae','z20_mae','duration_mae','empty_t5_mae','empty_duration_mae'):
        print(a['right'],a['key'],a['n'],*[round(float(a[n]),3) for n in ('right_mean','left_mean','delta','lo','hi')])
ref={r['case']:r for r in tab('real106.csv')}
assert ref.keys()==loaded.keys()
dep=[]
for i in ids:
    if i not in ref or not all(data[i,h]['success'] for h in arms):continue
    for g in (2,5,10,20,40,80):
        r=dict(case=i,gate=g,mode=ref[i]['mode'],rise=data[i,'rise']['rise'],group=d[i,'rise']['group'])
        for j,k in enumerate('tvz'):
            r['actual_'+k]=float(ref[i][k+str(g)])
            for arm in arms:
                r[arm+'_'+k]=data[i,arm]['early'][str(g)][j]
                r[arm+'_'+k+'_ae']=abs(r[arm+'_'+k]-r['actual_'+k])
        dep.append(r)
save('depart111.csv',dep)
