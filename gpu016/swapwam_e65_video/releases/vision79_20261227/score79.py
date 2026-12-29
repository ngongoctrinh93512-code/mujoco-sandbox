from pathlib import Path
import json,csv,sys
import numpy as np
from collections import Counter
def load(p):return json.loads(Path(p).read_text())
def table(rows):
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
jobs={v['case']:v for v in csv.DictReader(open('jobs.csv'))}
real=load('judge79.json')
assert len(jobs)==48 and set(jobs)==set(real)
arr=[];pairs={}
clean='--base-only' not in sys.argv
checks=0
for i,j in jobs.items():
    base=load('raw_data/'+i+'_prior.json')
    group='pilot' if i[:4] in ('R338','R446','R092','R472') else 'rest'
    pairs[i]={}
    variants=[('prior','raw_data','prior'),('sites','raw_data','tags')]
    if clean:variants.append(('clean','clean_data','tags'))
    for name,folder,arm in variants:
        a=load(folder+'/'+i+'_'+arm+'.json')
        m=a['metrics'];s=a['spec'];events=a['records']
        assert a['arm']==arm and a['initial_hash']==base['initial_hash'] and base['spec']==s
        assert a['world']==base['world'] and a['nav']==base['nav'] and a['start']==base['start']
        assert s['case']==i and s['kg']==[float(j['kg'])] and s['seed']==42 and not s['wind'] and s['initial_soc']==float(j['soc'])
        assert not m['swaps'] and not a['updates'] and not m['interventions']
        assert np.allclose(a['init'],[0,0,.35]) and bool(m['failure'])!=m['finished']
        ret=m['delivered']-4*bool(m['failure'])-2*m['low']-.5*m['seconds']/(120+m['seconds'])-.5*m['wh']/(400+m['wh'])
        assert abs(ret-a['score']['undiscounted_return'])<1.e-7
        if group=='pilot' and name!='prior':
            z=load(folder+'/'+i+'_blank.json')
            assert all(z[k]==base[k] for k in ['spec','initial_hash','hashes_digest','metrics','records','score'])
            assert not any(v['lock'] for v in z['sight'].values())
            checks+=1
        if a['first_diff'] is not None:assert .25*a['first_diff']+1.e-5>=a['before']
        if a['before']==1e6:assert a['hashes_digest']==base['hashes_digest'] and m==base['metrics']
        ok=int(m['finished'] and not m['low'])
        r=dict(case=i,arm=name,group=group,hook=int(any(e[1]=='hook' for e in events)),signed=m['delivered'],ok=ok,why=m['failure'],seconds=m['seconds'],wh=m['wh'],low=m['low'],net=ret,kg=float(j['kg']))
        for n in 'BA':
            v=a['sight'][n];q=v['log'];valid=[l for l in q if l[4] is not None]
            t=np.array(a['world'][n]);err=np.array(a['nav']['AB'.index(n)])-t
            r[n+'_prior']=np.linalg.norm(err[:2]);r[n+'_dz']=err[2]
            r[n+'_frames']=len(q);r[n+'_lock']=int(v['lock'] is not None)
            r[n+'_xy']=r[n+'_z']=r[n+'_time']=None
            if q:assert all(l[0]-k[0]>=.25-1.e-6 for k,l in zip(q,q[1:]))
            if v['lock']:
                assert arm=='tags' and len(valid)>=3 and valid[-1][0]-valid[-3][0]<=1.25
                mat=np.array([l[4] for l in valid[-3:]])
                assert np.max(np.ptp(mat,axis=0))<.7 and np.allclose(np.median(mat,0),v['lock'])
                r[n+'_xy']=np.linalg.norm(v['lock'][:2]-t[:2]);r[n+'_z']=abs(v['lock'][2]-t[2]);r[n+'_time']=q[-1][0]
        r.update(dict.fromkeys('time_error pp_error load_t load_pp gate_error xyz20 speed20'.split()))
        if r['hook']:
            h=a['approaches'][-1]
            assert h[6]<.30 and h[7]<.50 and h[8]<.80
        if m['finished']:
            assert [e[1] for e in events]==['launch','hook','release','receipt','land']
            assert len(a['receipts'])==len(a['landings'])==m['delivered']==1
            h,b=a['receipts'][0],a['landings'][0]
            assert h[1]<=2.5 and h[2]<=.5 and h[3] and h[4] and h[5]>=100
            assert b[1]<=1.5 and b[2]<=.25 and b[3]==2 and b[4]>=100
            assert not a['contact']['1'][1] and not a['contact']['1'][4] and not a['light']['1'][3]
            ref=real[i];u,v=events[1:3];dt=v[0]-u[0];pp=u[4]-v[4]
            z=np.array(a['segment'])-ref['real_20']
            r.update(time_error=dt-ref['real_t'],pp_error=pp-ref['real_pp'],load_t=dt,load_pp=pp,gate_error=a['gate_t']-ref['real_gate'],xyz20=np.linalg.norm(z[:,:3],axis=1).mean(),speed20=np.abs(z[:,3]).mean())
        arr.append(r);pairs[i][name]=r
if clean:
    z=load('clean_data/R3389476488_tags_mass.json');a=load('clean_data/R3389476488_tags.json')
    assert z['spec']['kg']==[55.] and z['initial_hash']==a['initial_hash']
    assert z['records'][1][1]=='hook' and z['first_diff'] is not None and z['first_diff']*.25+1.e-5>=z['records'][1][0]
    print('preload',z['records'][1][0],z['first_diff']*.25,file=sys.stderr)
assert checks==(8 if clean else 4)
def mean(rows,k):
    v=[r[k] for r in rows if r[k] is not None];return round(np.mean(v),4) if v else None
for name,*_ in variants:
    rs=[r for r in arr if r['arm']==name]
    subset=[r for r in rs if r['ok']]
    print(name,len(rs),Counter(r['why'] for r in rs),'hooks,sign,ok,lockB,A',[sum(r[k] for r in rs) for k in ('hook','signed','ok','B_lock','A_lock')],file=sys.stderr)
    print('means',[(k,mean(subset,k)) for k in ('load_t','time_error','load_pp','pp_error','xyz20','speed20')],file=sys.stderr)
    if name=='prior':continue
    common=[r for r in subset if pairs[r['case']]['prior']['ok']]
    print('common',len(common),'differences',[(k,round(sum(r[k]-pairs[r['case']]['prior'][k] for r in common)/max(1,len(common)),3)) for k in ('wh','seconds')],file=sys.stderr)
for r in arr:
    for k,v in r.items():
        if isinstance(v,(float,np.floating)):r[k]=round(float(v),6)
table(arr)
