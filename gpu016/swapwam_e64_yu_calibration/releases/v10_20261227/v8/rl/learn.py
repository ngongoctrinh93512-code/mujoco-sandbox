import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from env import *
def learn(line,scene,seed,sz=2048):
    m=spec(line);rng=np.random.default_rng(seed);a=np.array(read('train.json')[line])
    n=505 if scene=='persistent' else 101
    g=rng.integers(0,len(a),size=sz)
    kg,d,h=a[g].T
    soc=np.arange(n)[:,None]%101
    last=np.r_[np.nan,m['typ']+np.array([-5.,-1.,2.,5.])][np.arange(n)[:,None]//101]
    U=rng.random((6,sz));age=rng.integers(0,45,size=sz)
    pay=[];risk=[];trans=[]
    for action in [False,True]:
        out=transit(m,kg,d,h,soc,last,age,np.full((n,1),action),U,scene)
        t,sp,lp,reset,neg,low=out[:6]
        assert np.min(sp)>=0
        idx=state(m,sp,lp)%n
        T=np.bincount((np.arange(n)[:,None]*n+idx).ravel(),minlength=n*n).reshape(n,n)/sz
        assert np.allclose(T.sum(axis=1),1)
        trans.append(T);pay.append(t.mean(axis=1));risk.append(low.mean(axis=1))
    trans=np.stack(trans);pay=np.stack(pay);risk=np.stack(risk)
    result={}
    for penalty in [0,240,720]:
        V=np.zeros(n);cost=pay+penalty*risk
        for i in range(2000):
            q=cost+trans@V
            a=q.min(axis=0);gain=a[80]
            new=a-gain
            if np.max(abs(new-V))<1e-7:break
            V=new
        assert i<1999
        # Positive denotes time-equivalent advantage of continuing.
        advantage=q[0]-q[1]
        action=(advantage>0)
        result[str(penalty)]=dict(advantage=advantage.round(6).tolist(),actions=action.astype(int).tolist(),gain=gain,it=i+1,states=n,draws=sz)
    return result
def main():
    out={};runs={}
    for ix,line in enumerate(['short','long']):
        for scene in ['iid','persistent']:
            k=line+'_'+scene
            out[k]=learn(line,scene,9451+ix)
            rep=[out[k]]+[learn(line,scene,seed) for seed in [144,716,2051]]
            runs[k]=[r['240']['actions'] for r in rep]
            for penalty,p in out[k].items():
                x=np.array(p['actions']).reshape(-1,101)
                print(line,scene,penalty,'iterations',p['it'],'thresholds',[np.where(u)[0].min() if u.any() else None for u in x],'reversals',int((np.diff(x)<0).sum()),flush=True)
    (P/'q.json').write_text(json.dumps(out));(P/'replicas.json').write_text(json.dumps(runs))
if __name__=='__main__':main()
