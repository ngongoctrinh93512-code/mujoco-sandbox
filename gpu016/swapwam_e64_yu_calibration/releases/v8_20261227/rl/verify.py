from evaluate import *
import itertools
for k,v in read('replicas.json').items():
    print(k,[[int(np.flatnonzero(r)[0]) for r in np.array(rep).reshape(-1,101)] for rep in v])
    assert len(v)==4
    assert all(not (np.diff(np.array(w).reshape(-1,101))<0).any() for w in v)
for f,h in read('lock.json').items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h
for line,j in read('jobs.json').items():
    m=spec(line);terms=np.array([[0.,0.,0.,0.,0.,0.]]).T
    U=np.zeros((6,3));U[0]=[.99,0,.99]
    m['supply']=np.array([[50.,8.,1.,100.,0.,1.]])
    m['noise']={'first':np.zeros((1,2)),'cycle':np.zeros((1,2))}
    m['fail']=np.array([[75.,16.]]);m['stop']=np.array([[33.,4.]])
    m['first']=np.column_stack([[60.,15.],np.zeros((2,5))]);m['cycle']=np.column_stack([[98.,22.],np.zeros((2,5))])
    x=transit(m,80,150,50,np.array([50.,50.,10.]),np.full(3,np.nan),np.ones(3),np.array([False,True,True]),U,'iid')
    assert np.allclose(x[0],[33+58+60,75+58+60,98+58+60+1800])
    assert np.allclose(x[1],[85,85,85]) and np.array_equal(x[4],[False,False,True]) and np.array_equal(x[6],[False,True,False])
    assert np.array_equal(x[-1],[False,False,True])
    # independent reference calculation for first and final accounting
    tasks=j['cargo'];a=bench(line,tasks[:1],100,'iid',20,13,'Q')
    rng=np.random.default_rng(13);m=spec(line)
    tm,pp=segment(m,'first',*tasks[0],np.full(20,100),rng.random(20),np.zeros(20),np.full(20,np.nan),'iid')
    t0,d0=draw(m['stop'],rng.random(20))
    assert np.allclose(a['seconds'],tm+t0) and np.allclose(a['charge'],100-pp-d0)
    for scene in ['iid','routine','draw110','persistent']:
        ref=np.load(P/(line+'_'+scene+'.npz'))
        for kind in ['Q','count','Qsoc','tuned','soc','reserve','Qfast','Qstrict','bc']:
            for k in ['seconds','kg','low','flights','go','cost','negative']:
                w=ref[kind+'_'+k];assert np.isfinite(w).all() and len(w)==1024
            assert np.allclose(ref[kind+'_kg'],sum(r[0] for r in tasks))
            assert np.allclose(ref[kind+'_cost'],ref[kind+'_seconds']+240*ref[kind+'_low'])
            assert np.all(ref[kind+'_flights']==len(tasks)-ref[kind+'_go']+ref[kind+'_fail']+ref[kind+'_retry'])
        z=bench(line,tasks,j['initial'],scene,1024,7417,'Q')
        for k,y in z.items():assert np.allclose(ref['Q_'+k],y)
print('PASS 73728 shifts incl failures, end accounting, action counts, energy depletion, no double freight, paired replay')
