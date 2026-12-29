"""Offline fitted action values on paired MuJoCo episodes. Terminal failures retained."""
import json,sys,os,hashlib
from pathlib import Path
import numpy as np
from batch83 import plan
from pilot83 import predict
def read(p):return json.loads(Path(p).read_text())
def check(r):
    m=r['metrics'];d=r['decisions']
    assert bool(m['finished'])==bool(not m['failure'] and m['delivered']==1) and not m['swaps']
    u=m['delivered']-4*bool(m['failure'])-2*m['low']-.5*m['seconds']/(m['seconds']+120)-.5*m['wh']/(m['wh']+400)
    assert abs(u-r['score']['undiscounted_return'])<1e-7
    assert len(d)==2 or not m['finished']
    for k,e in enumerate(d):
        assert e['s']==k and e['image_time']<=e['clock'] and len(e['z'])==23
    assert len(r['log'])==r['steps']
    return u
def pair(x,y):
    assert x['spec']==y['spec'] and x['initial_hash']==y['initial_hash']
    for u,v in zip(x['log'],y['log']):
        assert u[:2]==v[:2] and u[3]==v[3]
        if u[2]!=v[2]:return u[0]
    assert x['log']==y['log'] and x['metrics']==y['metrics'] and x['records']==y['records']
    return None
def exploration_pair(x,y):
    # Identical consumed controller inputs are required across renderers. Full raw
    # observation identity remains mandatory for same-host runs and ALL tests.
    assert x['spec']==y['spec'] and x['initial_hash']==y['initial_hash']
    change=next((u[0] for u,v in zip(x['log'],y['log']) if u[2]!=v[2]),None)
    end=min(len(x['log']),len(y['log'])) if change is None else change+1
    prefix=lambda r:[{k:v for k,v in d.items() if k not in ('a','prior')} for d in r['decisions'] if d['step']<end]
    assert prefix(x)==prefix(y),(x['case'],'decision inputs')
    assert x['track'][:(end+3)//4]==y['track'][:(end+3)//4]
    assert [v[3] for v in x['log'][:end]]==[v[3] for v in y['log'][:end]]
    assert len(x['records'][:2])==len(y['records'][:2])
    same=lambda u,v:np.allclose(u,v,rtol=0,atol=1e-9)
    for u,v in zip(x['records'][:2],y['records'][:2]):
        assert u[1]==v[1] and same(u[:1]+u[2:],v[:1]+v[2:])
    assert same([d['prior'] for d in x['decisions'] if d['step']<end],[d['prior'] for d in y['decisions'] if d['step']<end])
    if change is None:
        assert len(x['log'])==len(y['log'])
        for k,u in x['metrics'].items():
            v=y['metrics'][k]; assert (same(u,v) if isinstance(u,float) else u==v)
    return sum(u[1]!=v[1] for u,v in zip(x['log'][:end],y['log'][:end]))
def ridge(z,a,y,kind):
    # Shared state value + regularised per-action intercept and interactions.
    n,p=z.shape
    enabled={'video':23,'still':18,'meter':14}[kind]
    cen=z.mean(0);sd=np.maximum(z.std(0),.025)
    x=np.clip((z-cen)/sd,-3,3);x[:,enabled:]=0
    x=np.c_[np.ones(n),x]
    multi=(x[:,None,:]*np.eye(5)[a,:,None]).reshape(n,-1)
    X=np.c_[x,multi];pen=np.r_[0.,np.full(p,4.),np.tile(np.r_[1.,np.full(p,48.)],5)]
    beta=np.linalg.solve(X.T@X+np.diag(pen),X.T@y)
    coef=beta[:p+1]+beta[p+1:].reshape(5,-1)
    assert np.isfinite(coef).all() and not np.any(coef[:,enabled+1:])
    return dict(center=cen.tolist(),scale=sd.tolist(),coef=coef.tolist(),n=n,counts=np.bincount(a,minlength=5).tolist())
def fit(runs,kind):
    model={'variant':kind}
    for s in [1,0]:
        z=[];a=[];y=[]
        for r in runs:
            d=r['decisions']
            if len(d)<=s:continue
            e=d[s];z.append(e['z']);a.append(e['a'])
            target=r['score']['undiscounted_return']
            if s==0 and len(d)==2:
                target=d[1]['prior']+float(max(predict(model,1,d[1]['z'])))
            y.append(target-e['prior'])
        assert len(set(a))==5
        model[str(s)]=ridge(np.array(z),np.array(a),np.array(y),kind)
    return model
def save(p,x):
    p.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
def train(dest):
    train,test,expected=plan();assert not(set(test)&set(train))
    runs=[];refs={};globalrefs={};diff=[];log=[];arms=[[] for _ in range(5)]
    for i,arm,pol in expected:
        p=Path('learn')/(i+'_'+arm+'.json')
        r=read(p);assert r['case']==i and r['arm']==arm
        assert all(e['a']==int(pol[k]) for k,e in enumerate(r['decisions']))
        u=check(r)
        pair(refs.setdefault((i,len(log)%2),r),r)
        diff.append(exploration_pair(globalrefs.setdefault(i,r),r))
        runs.append(r)
        arms[int(pol[0])].append(u)
        log.append([p.name,hashlib.sha256(p.read_bytes()).hexdigest(),u,len(r['decisions'])])
    assert len(globalrefs)==32 and len(log)==160
    dest.mkdir(exist_ok=False)
    models={k:fit(runs,k) for k in ['video','still','meter']}
    for k,m in models.items():save(dest/(k+'.json'),m)
    # Balanced marginal rule across both phases, only trained on exploration episodes.
    values=[[np.mean([r['score']['undiscounted_return'] for r in runs if int(r['arm'][s+1])==i]) for i in range(5)] for s in [0,1]]
    rule=''.join(str(np.argmax(x)) for x in values)
    save(dest/'rules83.json',dict(keep='00',fast='11',tuned=rule,video='video.json',still='still.json',meter='meter.json'))
    summary=dict(raw_prefix_divergences=diff,train=train,holdout=test,exploration=len(log),fail=sum(not r['metrics']['finished'] for r in runs),marginal=values,tuned=rule,episodes=log)
    save(dest/'fit.json',summary)
    print('episodes',len(log),'failures',summary['fail'],'tuned',rule,'counts',models['video']['0']['counts'],models['video']['1']['counts'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]))
