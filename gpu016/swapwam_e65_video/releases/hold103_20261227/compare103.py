"""E103 baseline vs elevated hover. Never remove failures from delivered rates."""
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
pre={(r['case'],r['arm']):r for r in tab(root(100)/'cases100.csv')}
arms=['joint','double','hold']
data={};d={};kin={}
for host in ('14','16'):
    for q in read(Path('base/kin103'+host+'.json')):kin[q['case']]=q
    for path,arm in [(root(95)/('base/baseline95'+host+'.json'),'joint'),(root(100)/('base/audit100'+host+'.json'),'double'),(Path('base/audit103'+host+'.json'),'hold')]:
        for q in read(path):
            if q['arm']==arm:data[q['case'],arm]=q
assert len(data)==len(ids)*3==144
audit=[]
for j,i in enumerate(ids):
    paths=[root(91)/'base/combined91runs',root(100)/'base/runs100',Path('base/runs103')]
    for arm,folder in zip(arms,paths):
        q=data[i,arm];p=folder/q['path'];a=read(p)
        assert q['sha']==hashlib.sha256(p.read_bytes()).hexdigest()==q['release']['sha']
        assert a['case']==i and a['arm']==arm
        assert q['success']==a['metrics']['finished']==a['judge85']['accepted']==q['release']['valid']
        out=dict(case=i,arm=arm,group='early' if j<30 else 'late',ok=int(q['success']),low=int(q['low']),failure=q['failure'],score=q['score'])
        if arm=='double':source=a
        if arm=='hold':
            for key in ('initial_hash','spec','world','ref_A'):assert source[key]==a[key]
            tr=a['guard103'];prev=0.;told=-1;first=None
            for t,k,amp,val in tr:
                assert t-told>=.09999 and k in (0,1) and 0<=val<=3.
                assert abs(val-max(prev-.1,min(prev+.3,.6*max(0.,amp-5.),3.)))<1.e-6
                prev=val;told=t
                if first is None and val>0.:first=t
            if first is None:assert source['metrics']==a['metrics'] and source['log']==a['log']
            else:
                l=int(first*4);assert source['log'][:l]==a['log'][:l]
            light=a['light103'].get('1');approach=a['approach103'].get('1')
            if q['success']:
                assert light[0]>=.5 and light[3]==0 and approach[3]>=.5 and approach[1]==0
                assert kin[i]['phys']==q['phys']
            audit.append(dict(case=i,original=source['metrics']['failure'] or 'ok',current=q['failure'] or 'ok',first=first,changed=q['trigger'],max_extra=q['peak_extra'],max_amp=max([0.]+[s[2] for s in tr]),cruise_min=light[0] if light else None,approach_min=approach[3] if approach else None,contact=bool((light and light[3]) or (approach and approach[1]))))
        if q['success']:
            m=q['release']
            assert q['moves']=='00' and q['detected']==1 and m['receipt'] and m['landed'] and m['contact_ticks']==151 and m['final_min_support']>=.5 and m['low_s']>=2. and m['last2s_max_kg']<32 and m['dwell']>=8.8
            for key in 'seconds wh before_wh loaded_wh mean100 max_angle clear_sample pp duration'.split():out[key]=q[key]
            out['hook_s']=a['records'][1][0]
            out['hook_mae']=abs(kin[i]['start_z']-float(start[i]['actual'])) if arm=='hold' else float(pre[i,arm]['hook_mae'])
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
save('cases103.csv',list(d.values()));save('checks103.csv',audit)
rows=[]
for group,g in [('all',ids),('early',ids[:30]),('late',ids[30:]),('restored',[i for i in ids if d[i,'double']['failure']=='approach_clearance'])]:
    for l,r in [('hold','double'),('hold','joint')]:
        for key in d[next(i for i in ids if d[i,'hold']['ok'] and i in loaded),'hold']:
            if key in ['group','case','failure','arm']:continue
            shared=[i for i in g if key in d[i,l] and key in d[i,r]]
            if not shared:continue
            x,y=[np.array([d[i,k][key] for i in shared],float) for k in [l,r]]
            v=x-y;n=len(v);rng=np.random.default_rng(103)
            ix=(rng.integers(n,size=(10000,(n+2)//3,1))+np.arange(3)).reshape(10000,-1)[:,:n]%n
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
            rows.append(dict(group=group,left=l,right=r,key=key,n=n,left_mean=x.mean(),right_mean=y.mean(),delta=v.mean(),lo=lo,hi=hi,less=sum(v< -1.e-6),more=sum(v>1.e-6)))
save('paired103.csv',rows)
from collections import Counter
print(Counter((a['original'],a['current']) for a in audit))
for a in rows:
    if a['group']=='all' and a['key'] in ('wh','seconds','pp_mae','hook_mae','z_mae','z20_mae','duration_mae','empty_t5_mae','empty_duration_mae'):
        print(a['right'],a['key'],a['n'],*[round(float(a[n]),3) for n in ('right_mean','left_mean','delta','lo','hi')])
