"""Paired outcomes, common-success accounting and checks of direct versus selected trajectories."""
from pathlib import Path
import sys,csv,json,hashlib
import numpy as np
sys.path.insert(0,str(Path('base').resolve()))
from fit83 import read,pair,check
from evaluate85 import choose
def dump(name,r):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x)))
        w.writeheader();w.writerows(r)
def inputs(name):return [q for h in ('14','16') for q in read('base/'+name+h+'.json')]
truth={z['case']:z for z in csv.DictReader(open('truth81.csv'))}
memo={}
def evaluate(q):
    if q['sha'] not in memo:memo[q['sha']]=calc(q)
    return memo[q['sha']]
def calc(q):
    fields=['seconds','wh','impact','peak','support','tension','wait','desc','arrival','arrival_wh','arrival_z','arrive_angle','clear_sample','max_angle','loaded_wh','after_low']
    if not q['success']:return {}
    m={k:q[k] for k in fields}
    m['after_wh']=q['wh']-q['arrival_wh']
    if q['detected']!=1:return m
    actual=truth[q['case']]
    for k in ['duration','pp',*(n+str(l) for n in ['z','v','vz','t','pp'] for l in (140,100,60,20,5))]:
        expected=(float(actual['d'])-float(actual['h'])) if k=='duration' else float(actual[k])
        m[k]=q[k];m[k+'_bias']=q[k]-expected;m[k+'_mae']=abs(m[k+'_bias'])
    m['speed_mae']=np.mean([m['v'+str(l)+'_mae'] for l in (140,100,60,20,5)])
    m['height_mae']=np.mean([m['z'+str(l)+'_mae'] for l in (140,100,60,20,5)])
    m['elapsed140_20']=q['t140']-q['t20']
    m['elapsed140_20_mae']=abs(m['elapsed140_20']-float(actual['t140'])+float(actual['t20']))
    return m
def analyse(panel,groups,pairs):
    summary=[];individual=[];comparisons=[];deltas=[]
    for name,group in groups.items():
        n=len(group);assert n==18
        valid=[r for r in group.values() if r['success'] and r['detected']==1]
        a=dict(arm=name,tasks=n,finished=sum(r['success'] for r in group.values()),paired_gates=len(valid),low=sum(r['low'] for r in group.values()))
        for i,r in group.items():
            individual.append(dict(method=name,case=i,src=r['arm'],code=r['moves'],finished=r['success'],failure=r['failure'],**evaluate(r)))
        for key in evaluate(valid[0]):
            v=[evaluate(r)[key] for r in group.values() if key in evaluate(r)]
            a[key]=np.mean(v)
        summary.append(a)
        print(name,len(valid),*(round(a[k],3) for k in ('wh','seconds','height_mae','speed_mae','z20_mae','t20_mae','duration_mae','impact','peak','pp_mae')))
    for l,r in pairs:
        A,B=groups[l],groups[r];assert set(A)==set(B)
        idx=[i for i in A if A[i]['success'] and B[i]['success']]
        for i in A:
            assert A[i]['initial']==B[i]['initial'] and A[i]['kg']==B[i]['kg']
        for i in idx:
            x,y=evaluate(A[i]),evaluate(B[i])
            deltas.append(dict(left=l,right=r,case=i,**{k:x[k]-y[k] for k in x if k in y}))
        for k in ('wh','seconds','loaded_wh','impact','peak','desc','arrival','arrival_wh','after_wh','max_angle','height_mae','speed_mae','duration_mae','elapsed140_20_mae','t20_mae','t5_mae','z20_mae','v20_mae','pp_mae','pp20_mae'):
            keys=[i for i in idx if k in evaluate(A[i]) and k in evaluate(B[i])]
            va=np.array([evaluate(A[i])[k] for i in keys]);vb=np.array([evaluate(B[i])[k] for i in keys])
            v=va-vb;n=len(v)
            rng=np.random.default_rng(8511)
            boot=rng.integers(n,size=(20000,n))
            block=((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
            lo,hi=np.quantile(v[boot].mean(1),[.025,.975]);blo,bhi=np.quantile(v[block].mean(1),[.025,.975])
            z=dict(left=l,right=r,key=k,n=n,mean=v.mean(),lower=lo,upper=hi,blocklo=blo,blockhi=bhi,better=int(sum(v< -1e-7)),worse=int(sum(v>1e-7)),pct=100*v.sum()/vb.sum() if vb.sum()!=0 else None,omit575=np.mean([q for i,q in zip(keys,v) if not i.startswith('R575')]))
            comparisons.append(z)
    for k,data in [('summary',summary),('paired',comparisons),('cases',individual),('delta',deltas)]:dump(panel+'_'+k,data)
def run(stage):
    rows=read('selected.json') if Path('selected.json').exists() else read('choices.json')
    ids=[r['case'] for r in rows]
    allq=inputs('prior')+inputs('control')
    if stage in ('all','budget'):allq+=inputs('budget')
    if stage=='all':allq+=inputs('tested')
    by={(q['case'],q['arm']):q for q in allq}
    assert len(by)==len(allq)
    for q in allq:
        i=q['case'];key=q['arm']
        file=Path('inputs')/q['path'] if key in ['fast','bend'] else Path('base')/('control' if key in ['latest','keep'] else 'budget' if key=='budget' else 'tested')/q['path']
        if key not in ['fast','bend']:assert hashlib.sha256(file.read_bytes()).hexdigest()==q['sha']
        a=read(file);check(a)
        assert i==a['case'] and a['metrics']['finished']==q['success'] and q['wh']==a['metrics']['wh'] and q['seconds']==a['metrics']['seconds']
        if key in ['keep','latest','budget']:
            b=read(Path('base/control')/(i+'_keep.json'))
            assert q['moves']=='00' and b['world']==a['world'] and b['records'][:2]==a['records'][:2] and b['spec']==a['spec']
            if key=='budget':
                assert b['initial_hash']==a['initial_hash']
                t=next((float(v[0]) for v in a['edits']),1.e9)
                assert all(v==w for v,w in zip(a['log'],b['log']) if v[0]*.25<t-1.e-6)
    fixed={k:{i:by[i,k] for i in ids} for k in ['keep','latest','fast','bend']+(['budget'] if stage!='control' else [])}
    tests=[('latest','keep')]+([('budget','keep')] if stage!='control' else [])
    analyse('approach85',fixed,tests)
    if stage!='all':return
    groups={k:dict(fixed[k]) for k in ['keep','fast','bend']}
    models={p.stem:read(p) for p in sorted(Path('weights').glob('*_*.json'))}
    assignment=[]
    for item in rows:
        i=item['case'];obs=read(Path('inputs')/(i+'_fast.json'))
        pool={v:by[i,k] for k,v in [('keep','00'),('fast','11'),('bend','13')]}
        direct={}
        for p in Path('base/tested').glob(i+'_*.json'):
            a=read(p);q=by[i,a['arm']];k=q['moves'];assert q['success']
            assert [choose(models[a['arm']],d) for d in a['decisions']]==list(k) if a['arm'] in models else k==item['tuned']
            direct[a['arm']]=q
            pair(obs,a)
            if k in pool:
                other=pool[k];b=read((Path('inputs') if other['arm'] in ('fast','bend') else Path('base/control') if other['arm']=='keep' else Path('base/tested'))/other['path'])
                assert pair(b,a) is None and a['track']==b['track']
            else:pool[k]=q
        assert 'full_video' in direct
        line={'case':i}
        for name in [*models,'previous','tuned']:
            code=item[name]
            q=direct[name] if name in direct else pool[code]
            if '?' not in code:assert q['moves']==code
            if name in models and name not in direct:
                src=(Path('inputs') if q['arm'] in ('fast','bend') else Path('base/control') if q['arm']=='keep' else Path('base/tested'))/q['path']
                o=read(src)
                assert ''.join(choose(models[name],d) for d in o['decisions'])==q['moves']
            groups.setdefault(name,{})[i]=q;line[name]=q['moves']
        assignment.append(line)
    dump('actions85',assignment)
    analyse('learning85',groups,[('full_video',r) for r in ('keep','fast','bend','tuned','full_meter','full_still','previous','matched_video')]+[('matched_video','previous'),('full_meter','fast'),('full_still','fast')])
if __name__=='__main__':run(sys.argv[1])
