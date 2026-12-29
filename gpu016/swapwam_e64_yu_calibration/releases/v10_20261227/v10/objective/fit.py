from sweep import *
def learn(l,s):
    m=e.spec(l);n=505;sz=2048
    rng=np.random.default_rng(9451+c.LINES.index(l))
    train=np.array(e.read('train.json')[l])
    q,d,h=train[rng.integers(0,len(train),size=sz)].T
    soc=np.arange(n)[:,None]%101
    last=np.r_[np.nan,m['typ']+np.array([-5.,-1.,2.,5.])][np.arange(n)[:,None]//101]
    U=rng.random((6,sz));age=rng.integers(0,45,size=sz)
    funds=topups(m);new=funds[(U[4]*len(funds)).astype(int)]
    trans=[];base=[];energy=[]
    for go in [False,True]:
        dt,after,lp,reset,neg,low,fail,zero,fin,ft,lost=orig(m,q,d,h,soc,last,age,np.full((n,1),go),U,s)
        assert np.min(after)>=0
        idx=e.state(m,after,lp)
        T=np.bincount((np.arange(n)[:,None]*n+idx).ravel(),minlength=n*n).reshape(n,n)/sz
        assert np.allclose(T.sum(axis=1),1)
        demand=soc-after+reset*(new-fin)
        assert demand.min()>0
        trans.append(T);base.append(dt.mean(axis=1)+240*low.mean(axis=1));energy.append(demand.mean(axis=1))
    T=np.stack(trans)
    out={}
    for w in W:
        V=np.zeros(n);cost=np.stack(base)+w*np.stack(energy)
        for i in range(2000):
            Q=cost+T@V;v=Q.min(axis=0);v-=v[80]
            if np.max(abs(v-V))<1e-7:break
            V=v
        assert i<1999
        out[w]=(Q[0]>Q[1]).astype(int).tolist()
    return out
if __name__=='__main__':
    c.check()
    with (P/'grid.csv').open() as f:rows=list(csv.DictReader(f))
    old=json.loads((R/'v8/adaptive/stability_policies.json').read_text())
    params={};audit=[]
    for l in c.LINES:
        for s in c.SCENES:
            g=[a for a in rows if a['line']==l and a['scene']==s]
            assert len(g)==306
            k=l+'_'+s;params[k]={}
            actions=learn(l,s)
            for w in W:
                a=min(g,key=lambda r:(float(r['cost'])+w*float(r['total']),abs(float(r['beta'])),-int(r['cut']),float(r['beta'])))
                lin=[int(a['cut']),float(a['beta'])]
                params[k][w]=dict(linear=lin,Q=actions[w])
                t=np.array(actions[w]).reshape(5,101)
                audit.append(dict(line=l,scene=s,w=w,cut=lin[0],beta=lin[1],thresholds=t.argmax(1).tolist(),reversals=int((np.diff(t,axis=1)<0).sum())))
            assert all(params[k][0][i]==old[k][i] for i in ['linear','Q'])
            print('learned',k,flush=True)
    save('actions.csv',audit)
    (P/'policies.json').write_text(json.dumps(params))
    (P/'fit.lock').write_text(json.dumps({x:sha(P/x) for x in ('sweep.py','fit.py','plan.md','grid.csv','policies.json','../../v8/adaptive/compare.py','../../v8/rl/lock.json','../../v6/shift/no_delivery.csv')},indent=2))
