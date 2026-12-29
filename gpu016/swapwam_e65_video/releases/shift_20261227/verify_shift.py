"""Offline, portable regression and paired summary. Run with python -Bu. Never trains."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from objective import Account
from gate import report
P=Path(__file__).resolve().parent
def get(f):return json.loads(f.read_text())
def check_sha(f):
    for line in f.read_text().splitlines():
        h,path=line.split(None,1)
        assert hashlib.sha256((P/path).read_bytes()).hexdigest()==h,path
def checks():
    assert __debug__
    for f in ('bench/source.sha','pairs/scenes.sha'):check_sha(P/f)
    for n in (1,2,5,100):
        slow=Account(n,seconds=1e8,delivered=n)
        assert slow.cost()<Account(n,delivered=n,low=1).cost()
        slow.low=n
        assert slow.cost()<Account(n,delivered=n-1).cost()
        slow.delivered=0
        assert slow.cost()<Account(n,delivered=n,failure='crash').cost()
    assert not report()['training_ready']
    for k,v in report()['E64_v7_local_conditional_only'].items():
        for f,x in v.items():assert np.isclose(x,get(P/'gate.json')['E64_v7_local_conditional_only'][k][f])
    differing=[]
    for f in sorted((P/'scenario').glob('*.json')):
        rid=f.stem
        u=np.load(P/f'pickup/base_{rid}/lift.npz')['x']
        b=np.load(P/f'geometry/close_{rid}/lift.npz')
        assert u.shape==b['x'].shape==(1000,6)
        h=b['h'][-1]
        assert h[2]<.3 and h[3]<.5 and h[6]<.8
        if not np.array_equal(u,b['x']):differing.append(rid)
    assert differing==['R4511853386']
    peaks=[]
    for mode in ['base','wait','close']:
        a=np.load(P/f'align/{mode}_R4511853386/lift.npz')
        peaks.append(a['x'][:,3].max())
    assert np.allclose(peaks,[2936.939,3530.788,1858.632],atol=.002)
def run(partial=False):
    checks()
    D={};rows=[]
    for group in ('bench','smoketest','extra','pairs'):
        for file in sorted((P/group).glob('R*/result.json')):
            r=get(file);p=file.parent;name=p.name
            data=np.load(p/'trace.npz');x=data['obs'];m=data['mask'];z=data['flight']
            track=get(p/'recorded.json')
            job=get(P/'scenario'/(r['case']+'.json'))
            assert all(job[k]==r['config'][k] for k in ('params','hold','caps'))
            d=r['metrics'];a=Account(**{k:d[k] for k in Account.__dataclass_fields__})
            assert np.isclose(a.cost(),d['cost'],rtol=1.e-12)
            assert np.isclose(x[:,2].sum(),Account(r['orders']).cost()-a.cost(),atol=1.e-8)
            assert np.isclose(x[:,2].sum(),r['return_sum'],atol=1.e-8)
            assert x.shape[1]==28 and np.isfinite(x).all() and np.isfinite(z).all()
            assert np.all(m[np.arange(len(x)),x[:,1].astype(int)]==1)
            assert np.all(x[x[:,12]==0,11]==0) and np.all(x[x[:,14]==0,13]==0)
            load=x[:,12]>0
            assert np.allclose(x[load,11],np.asarray(job['loads'])[x[load,19].astype(int)])
            assert np.all(x[x[:,19]==0,24:]==0)
            assert np.isclose(a.kg,sum(job['loads'][:a.delivered]),atol=1.e-5)
            assert len(r['receipts'])==a.delivered==sum(x[:,3]==10)
            for t,xy,v,c,free,n in r['receipts']:assert xy<=2.5 and v<=.5 and c and free and n>=100
            assert len(track)==a.delivered+1 and not np.any(track[0]['candidate'])
            assert d['finished']==(a.delivered==a.orders and not a.failure)
            if d['finished']:assert r['events'][-1][1]=='land'
            if r['camera']:
                frames=np.load(p/'pictures.npz')['rgb']
                assert frames.shape[1:]==(128,256,3) and frames.dtype==np.uint8 and np.any(frames[-1]!=frames[0])
            if a.swaps:assert len(np.unique(z[:,-1]))==a.swaps+1 and x[x[:,19]>0,25].max()>=1
            if group=='smoketest':assert a.failure=='timeout' and not a.delivered
            if r['ridge']:assert a.failure and not a.delivered
            D[group,name]=(r,x,track)
            rows.append(dict(group=group,run=name,**d))
    def lookup(name):
        return D[('bench' if ('bench',name) in D else 'pairs'),name]
    base='R7875193180_archive_'
    im,ix,_=lookup(base+'image');rep,rx,_=lookup(base+'repeat')
    assert im['metrics']['interventions']==1 and rep['metrics']['interventions']==0
    assert np.array_equal(rx,D['extra',base+'keep'][1])
    j=np.flatnonzero(ix[:,1]==1)[0]
    assert np.array_equal(ix[:j],rx[:j])
    assert D['extra',base+'swap'][0]['metrics']['swaps']==1
    side=D['extra',base+'side'][1];original=lookup(base+'save')[1]
    j=np.flatnonzero(side[:,1]==3)[0];assert np.array_equal(side[:j],original[:j])
    assert side[j+20,5]<original[j+20,5]
    pairs=[]
    for f in sorted((P/'scenario').glob('*.json')):
        rid=f.stem
        for init in ('archive','coarse'):
            key=rid+'_'+init+'_'
            if not any((g,key+'save') in D for g in ('bench','pairs')):continue
            a,x,ta=lookup(key+'keep');b,y,tb=lookup(key+'save')
            assert all(a[k]==b[k] for k in ('seed','orders','known','ridge','case','config','camera'))
            phase=np.flatnonzero(x[:,3]==10)
            j=phase[0] if len(phase) else len(x)
            assert np.array_equal(x[:j],y[:j]) and ta[:2]==tb[:2],key
            if len(phase):
                assert x[j,1]==8 and y[j,1] in (8,9)
                if len(tb)>2:assert tb[2]['route']==tb[1]['candidate' if y[j,1]==9 else 'route']
                if len(ta)>2:assert ta[2]['route']==ta[1]['route']
            u,v=a['metrics'],b['metrics']
            same=bool(u['finished'] and v['finished'] and abs(u['kg']-v['kg'])<1e-5)
            line='short' if a['config']['d']<250 else 'long'
            pairs.append(dict(case=rid,line=line,init=init,saved=int(any(y[:,1]==9)),both_finished=same,
                keep_failure=u['failure'],save_failure=v['failure'],keep_kg=u['kg'],save_kg=v['kg'],
                keep_wh=u['wh'],save_wh=v['wh'],keep_s=u['seconds'],save_s=v['seconds'],
                delta_wh=v['wh']-u['wh'] if same else '',delta_s=v['seconds']-u['seconds'] if same else '',
                delta_cost=v['cost']-u['cost']))
    if not partial:
        assert len(rows)==44 and len(pairs)==18
        for filename,table in [('runs.csv',rows),('paired.csv',pairs)]:
            if '--write' in sys.argv:
                with (P/filename).open('w',newline='') as h:
                    w=csv.DictWriter(h,fieldnames=table[0]);w.writeheader();w.writerows(table)
            with (P/filename).open() as h:
                old=list(csv.DictReader(h))
            assert len(old)==len(table)
            for a,b in zip(old,table):
                for k,v in b.items():
                    if isinstance(v,float):assert np.isclose(float(a[k]),v,atol=1e-9)
                    else:assert a[k]==('' if v is None else str(v))
    print('PASS runs',len(D),'pairs',len(pairs),'order, contact, mask, memory, camera, lift, costs, gate')
    for line in ('short','long'):
        t=[r for r in pairs if r['line']==line and r['init']=='archive']
        good=[r for r in t if r['both_finished']]
        print(line,len(t),'saved',sum(r['saved'] for r in t),'matched',len(good),'wins',sum(r['delta_cost']<0 for r in t),
              'failures',[(r['case'],r['keep_failure'],r['save_failure']) for r in t if not r['both_finished']])
        print({k:round(sum(r[k] for r in good),4) for k in ['keep_wh','save_wh','delta_wh','delta_s']})
if __name__=='__main__':run('--partial' in sys.argv)

