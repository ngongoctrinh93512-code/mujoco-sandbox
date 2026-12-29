from env import *
import sys,hashlib,csv
sys.path.insert(0,str(P.parent/'bc'))
import bc
TABLES=read('q.json')
def policy(m,line,name,soc,lap,prev2,last,kg,elapsed):
    b=m['policy'];s=np.rint(soc)
    if name=='count':return lap<b['cap']
    if name=='soc':return s>=b['soc_cut']
    if name=='reserve':return s>=b['adapt_reserve']+b['tail']+np.where(np.isnan(prev2),b['cycle'],prev2)
    if name=='bc':return bc.predict(line,s,lap,prev2,kg,elapsed)>0
    if name.startswith('cut'):return s>=int(name[3:])
    q=TABLES[line+('_iid' if name=='Qsoc' else '_persistent')][{'Qfast':'0','Qstrict':'720'}.get(name,'240')]
    return np.take(q['actions'],state(m,s,last)%q['states'])>0
def bench(line,tasks,start,sc,n,seed,kind):
    m=spec(line);rng=np.random.default_rng(seed);N=len(tasks)
    def vec(x=0.):return np.full(n,float(x))
    lapse=vec();soc=vec(start);lap=vec(1);time=vec();age=vec();sum_soc=vec()
    risk=vec();debt=vec();fail=vec();mass=vec();flights=vec();zero=vec();moves=vec();outside=vec();attempts=vec();rerun=vec();low0=vec()
    prev2=last=vec(np.nan);alive=np.ones(n,bool)
    tm,ep=segment(m,'first',*tasks[0],soc,rng.random(n),age,last,sc)
    time+=tm;lapse+=tm;soc-=ep
    assert (soc>=0).all()
    mass+=tasks[0][0]
    for i,(kg,d,h) in enumerate(tasks[:-1]):
        U=rng.random((6,n))
        go=policy(m,line,kind,soc,lap,prev2,last,vec(kg),lapse)
        moves+=alive&go;attempts+=alive
        outside+=alive&go&(soc<m['bounds']['cycle'][0][3])
        dt,after,lp,reset,neg,low,bad,extra,fin,ft,lost=transit(m,*tasks[i+1],soc,last,age,go,U,sc)
        end=reset&alive
        time+=dt*alive;flights+=end;age+=end;sum_soc+=fin*end
        risk+=low&alive;fail+=bad&alive;zero+=extra*alive
        debt+=neg&alive;rerun+=lost&alive
        crash=alive&(after<0)
        debt+=crash;risk+=crash;flights+=crash;sum_soc+=crash*after;time+=1800*crash
        alive&=~crash
        mass+=tasks[i+1][0]*alive
        lapse=np.where(reset,ft,lapse+dt);lap=np.where(reset,1,lap+1)
        # displayed charge and last two completed continuation drops
        drawpp=np.where(reset,np.nan,np.rint(soc)-np.rint(after))
        prev2=np.where(np.isnan(last),drawpp,(last+drawpp)*.5)
        last=drawpp;soc=after
    dt,ep=draw(m['stop'],rng.random(n));end=soc-ep*(1.10 if sc=='draw110' else 1.)
    time+=(dt+1800*(end<0))*alive;debt+=(end<0)&alive;risk+=(end<20)&alive;flights+=alive;sum_soc+=end*alive
    assert np.allclose(mass[alive],sum(a[0] for a in tasks)) and (flights>=1).all()
    return dict(seconds=time,kg=mass,low=risk,negative=debt,unfinished=~alive,fail=fail,retry=rerun,flights=flights,zero=zero,go=moves,ood=outside,charge=sum_soc,cost=time+240*risk)
def stats(x):
    return dict(rate=3600*x['kg'].sum()/x['seconds'].sum(),cost=x['cost'].mean(),flights=x['flights'].mean(),low=100*x['low'].sum()/x['flights'].sum(),negday=100*(x['negative']>0).mean(),soc=x['charge'].sum()/x['flights'].sum(),incomplete=int(x['unfinished'].sum()),failed=x['fail'].mean(),unsupported=x['ood'].mean(),kg=x['kg'].mean())
def save(name,rows):
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tune():
    rows=[];out={}
    for line,a in read('train.json').items():
        losses=[]
        for k in range(25,59):
            score=stats(bench(line,a,100,'iid',256,48714,'cut'+str(k)))
            rows.append(dict(line=line,cut=k,**score));losses.append([score['cost'],-k])
        out[line]=-min(losses)[1];print('fit only',line,out[line],flush=True)
    save('tune.csv',rows);(P/'tuned.json').write_text(json.dumps(out))
    files=['plan.md','env.py','learn.py','train.json','spec.json','evaluate.py','q.json','tuned.json','../bc/bc.py','../bc/frozen.json']
    (P/'lock.json').write_text(json.dumps({f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in files},indent=2))
def test():
    for f,h in read('lock.json').items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h
    rows=[];tuned=read('tuned.json');pairs=[]
    for line,j in read('jobs.json').items():
        for sc in ['iid','routine','draw110','persistent']:
            trials={}
            for k in ['count','soc','reserve','bc','tuned','Qsoc','Q','Qfast','Qstrict']:
                kind='cut'+str(tuned[line]) if k=='tuned' else k
                x=bench(line,j['cargo'],j['initial'],sc,1024,7417,kind);trials[k]=x
                rows.append(dict(line=line,scene=sc,kind=k,**stats(x)))
            print(line,sc,'ready',flush=True)
            np.savez_compressed(P/(line+'_'+sc+'.npz'),**{k+'_'+f:v for k,x in trials.items() for f,v in x.items()})
            rng=np.random.default_rng(836);boots=rng.integers(1024,size=(1500,1024))
            for ref in ['tuned','reserve','bc','Qsoc']:
                a=trials['Q'];b=trials[ref]
                rate=lambda u:3600*u['kg'][boots].mean(axis=1)/u['seconds'][boots].mean(axis=1)
                for metric,diff in [('rate',rate(a)-rate(b)),('cost',(a['cost']-b['cost'])[boots].mean(axis=1))]:
                    pairs.append(dict(line=line,scene=sc,ref=ref,metric=metric,delta=stats(a)[metric]-stats(b)[metric],lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    save('scores.csv',rows);save('paired.csv',pairs)
if __name__=='__main__':
    if 'tune' in sys.argv:tune()
    if 'test' in sys.argv:test()
