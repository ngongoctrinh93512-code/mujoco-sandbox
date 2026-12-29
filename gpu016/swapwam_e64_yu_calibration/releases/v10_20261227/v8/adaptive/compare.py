"""Frozen E64-v8 closed-loop comparator. Only writes in adaptive/."""
import os,sys,csv,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
R=D.parent/'rl'
sys.path.insert(0,str(R))
import learn
import evaluate as ev
import numpy as np
N_WORKERS=int(os.getenv('N_WORKERS',10))
SLOPES=[0.,-.25,.25,-.50,.50,-.75,.75,-1.,1.]
LINES=['short','long']
SCENES=['iid','persistent']
REPS=np.array([0.,-5.,-1.,2.,5.])
old_policy=ev.policy
def policy(m,line,name,soc,lap,prev2,last,kg,elapsed):
    if isinstance(name,tuple):
        k,b=name
        return np.rint(soc)>=k+b*REPS[ev.state(m,soc,last)//101]
    if isinstance(name,list):
        return np.take(name,ev.state(m,soc,last))>0
    return old_policy(m,line,name,soc,lap,prev2,last,kg,elapsed)
ev.policy=policy
def save(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check():
    for f,h in ev.read('lock.json').items(): assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h
def fit(arg):
    line,sc,b=arg
    a=ev.read('train.json')[line]
    rows=[]
    for k in range(25,59):
        score=ev.stats(ev.bench(line,a,100,sc,256,48714,(k,b)))
        assert not score['incomplete']
        rows.append(dict(line=line,scene=sc,cut=k,beta=b,**score))
    print('fit',line,sc,b,flush=True)
    return rows
def learn505(line,sc):
    # Both scenes use the frozen learner's 505-state observation layout.
    # In iid, change only the sampled transition law back to iid.
    original=learn.transit
    if sc=='iid':
        learn.transit=lambda *args:original(*args[:-1],'iid')
    try:
        out=learn.learn(line,'persistent',9451+LINES.index(line))['240']
    finally:
        learn.transit=original
    if sc=='persistent':
        assert out['actions']==ev.TABLES[line+'_persistent']['240']['actions']
    x=np.array(out['actions']).reshape(5,101)
    assert np.all(np.diff(x,axis=1)>=0)
    print('Q',line,sc,x.argmax(axis=1),flush=True)
    return out['actions']
def tune():
    check()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        rows=[r for chunk in ex.map(fit,[(l,s,b) for l in LINES for s in SCENES for b in SLOPES]) for r in chunk]
    save('grid.csv',rows)
    out={}
    for line in LINES:
        for sc in SCENES:
            z=[r for r in rows if r['line']==line and r['scene']==sc]
            def best(candidates):
                r=min(candidates,key=lambda w:(w['cost'],abs(w['beta']),-w['cut'],w['beta']))
                return r['cut'],r['beta']
            cut=best([r for r in z if r['beta']==0])
            if sc=='iid':assert cut[0]==ev.read('tuned.json')[line]
            linear=best(z)
            print('locked',line,sc,cut,linear,flush=True)
            out[line+'_'+sc]=dict(cut=cut,linear=linear,Q=learn505(line,sc))
    (D/'policies.json').write_text(json.dumps(out))
    (D/'fit.sha256').write_text(''.join(hashlib.sha256((D/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['compare.py','grid.csv','policies.json','../rl/lock.json']))
def test():
    check()
    for row in (D/'fit.sha256').read_text().splitlines():
        h,f=row.split()
        assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h
    lock=json.loads((D/'policies.json').read_text())
    scores=[];pairs=[]
    for line,j in ev.read('jobs.json').items():
        for sc in SCENES:
            trials={};k=line+'_'+sc
            for key,a in lock[k].items():
                kind=a if key=='Q' else tuple(a)
                x=ev.bench(line,j['cargo'],j['initial'],sc,1024,7417,kind)
                assert not x['unfinished'].any()
                assert np.allclose(x['kg'],sum(t[0] for t in j['cargo']))
                assert np.allclose(x['cost'],x['seconds']+240*x['low'])
                assert np.all(x['flights']==len(j['cargo'])-x['go']+x['fail']+x['retry'])
                if (key,sc) in [('cut','iid'),('Q','persistent')]:
                    with np.load(R/(k+'.npz')) as old:
                        for f in x:assert np.array_equal(x[f],old[('tuned' if key=='cut' else key)+'_'+f])
                trials[key]=x
                score=ev.stats(x)
                scores.append(dict(line=line,scene=sc,policy=key,**score))
                print(k,key,'rate cost low negday',*[round(score[g],3) for g in ('rate','cost','low','negday')],flush=True)
            boots=np.random.default_rng(836).integers(1024,size=(1500,1024))
            for ref in ['linear','cut']:
                a,b=trials['Q'],trials[ref]
                def rate(x):
                    return 3600*x['kg'][boots].mean(axis=1)/x['seconds'][boots].mean(axis=1)
                for metric,diff in [('rate',rate(a)-rate(b)),('cost',(a['cost']-b['cost'])[boots].mean(axis=1))]:
                    pairs.append(dict(line=line,scene=sc,ref=ref,metric=metric,delta=ev.stats(a)[metric]-ev.stats(b)[metric],lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    save('scores.csv',scores);save('paired.csv',pairs)
    print('PASS 1224 candidates, 12288 shifts. Same observed charge, same five last-draw bins. Frozen iid cut and persistent Q reproduced.',flush=True)
if __name__=='__main__':
    if 'fit' in sys.argv:tune()
    if 'test' in sys.argv:test()
