"""Independent tuning seed, 16x as many shifts; same frozen test and policy classes."""
import compare as c
from concurrent.futures import ProcessPoolExecutor
import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
N=4096
SEED=89407
def refit(arg):
    line,sc,b=arg
    a=c.ev.read('train.json')[line]
    rows=[]
    for k in range(25,59):
        score=c.ev.stats(c.ev.bench(line,a,100,sc,N,SEED,(k,b)))
        assert not score['incomplete']
        rows.append(dict(line=line,scene=sc,cut=k,beta=b,**score))
    print('fit',line,sc,b,flush=True)
    return rows
def run():
    c.check()
    with ProcessPoolExecutor(max_workers=c.N_WORKERS) as ex:
        rows=[r for chunk in ex.map(refit,[(l,s,b) for l in c.LINES for s in c.SCENES for b in c.SLOPES]) for r in chunk]
    c.save('stability_grid.csv',rows)
    out=json.loads((D/'policies.json').read_text())
    for line in c.LINES:
        for sc in c.SCENES:
            z=[r for r in rows if r['line']==line and r['scene']==sc]
            def best(candidates):
                r=min(candidates,key=lambda w:(w['cost'],abs(w['beta']),-w['cut'],w['beta']))
                return r['cut'],r['beta']
            cut=best([r for r in z if r['beta']==0])
            linear=best(z)
            print('refit',line,sc,cut,linear,flush=True)
            out[line+'_'+sc].update(cut=cut,linear=linear)
    (D/'stability_policies.json').write_text(json.dumps(out))
    (D/'stability.sha256').write_text(''.join(hashlib.sha256((D/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['compare.py','stability.py','stability_grid.csv','stability_policies.json','../rl/lock.json']))
    for row in (D/'stability.sha256').read_text().splitlines():
        h,f=row.split()
        assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h
    scores=[];pairs=[]
    np=c.np
    for line,j in c.ev.read('jobs.json').items():
        for sc in c.SCENES:
            trials={};k=line+'_'+sc
            for key,a in out[k].items():
                kind=a if key=='Q' else tuple(a)
                x=c.ev.bench(line,j['cargo'],j['initial'],sc,1024,7417,kind)
                assert not x['unfinished'].any()
                assert np.allclose(x['kg'],sum(t[0] for t in j['cargo']))
                assert np.allclose(x['cost'],x['seconds']+240*x['low'])
                assert np.all(x['flights']==len(j['cargo'])-x['go']+x['fail']+x['retry'])
                trials[key]=x
                score=c.ev.stats(x)
                scores.append(dict(line=line,scene=sc,policy=key,**score))
                print(k,key,'rate cost low negday',*[round(score[g],3) for g in ('rate','cost','low','negday')],flush=True)
            boots=np.random.default_rng(836).integers(1024,size=(1500,1024))
            for ref in ['linear','cut']:
                a,b=trials['Q'],trials[ref]
                def rate(x):
                    return 3600*x['kg'][boots].mean(axis=1)/x['seconds'][boots].mean(axis=1)
                for metric,diff in [('rate',rate(a)-rate(b)),('cost',(a['cost']-b['cost'])[boots].mean(axis=1))]:
                    pairs.append(dict(line=line,scene=sc,ref=ref,metric=metric,delta=c.ev.stats(a)[metric]-c.ev.stats(b)[metric],lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    c.save('stability_scores.csv',scores);c.save('stability_paired.csv',pairs)
    print('PASS stability 1224 candidates 4096 training shifts each',flush=True)
if __name__=='__main__':run()
