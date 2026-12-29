"""Predict additional charge consumed on the next lap from a causal prefix.
The diagnostic leave-one-site-out fit also removes that site's command/response pairs.
All sensor and WAM baselines use the same estimators. No current trial is loaded.
"""
from sprint_fit import *
from boost_actions import derive
from hard_grid import HARD
from functools import lru_cache
from boost_protocol import expected
BOUT=Path('boost')
ARMS=ALL_IDS+list(range(37,41))
P=load('code/boost_actions.json')
def menu(s):
    t=actions(s)
    return np.vstack([t,np.array(P.get(s,[FAST[0]]*4))[:,[0,2,3]]])
@lru_cache(None)
def views(m):
    assert P==derive()
    if m=='sensors':return None
    u=embed(m)
    ext=np.zeros((20,4,3,u.shape[-1]))
    for k,v in enumerate(['start','center','finish']):
        for p in (0,1):
            with np.load(f'encoder/boost_{v}_{p}_{m}.npz') as z:
                assert str(z['sha'])==str(np.load('encoder/'+m+'.npz')['sha'])
                assert list(z['arms'])==[37,38,39,40] and list(z['sites'])==S[p::2]
                ext[p::2,:,k]=z['x']
    assert np.isfinite(ext).all() and (np.std(ext[:,:,:,:256],axis=1).mean((1,2))>0).all()
    for j,s in enumerate(S):
        if s not in P:ext[j]=0.
    return np.concatenate([u,ext],1)

def prefix(hs):
    a=hs[-1];drops=[h['drop'] for h in hs]
    return [drops[0],drops[-1],sum(drops)/len(drops),max(drops),a['soc'],max(0.,55.-a['soc']),a['swing'],a['ratio'],len(hs),float(len(hs)==1)]

def history():
    q=[];seen=set()
    future={expected(s,b,r,S,SIX) for s,b in keys for r in (1,2,3)}
    for sub in ['terminal','power','sprint']:
        for f in sorted(Path('raw',sub).glob('*.json')):
            a=load(f)
            if a['trigger'] or a['site'] in HARD:continue
            s,b,i,seed=a['site'],a['b'],a['i'],a['seed']
            assert seed not in future and (seed,i) not in seen
            seen.add((seed,i))
            hist=a['history']
            for k,r in enumerate(hist,1):
                if r['base']!='continue':break
                if k==len(hist):
                    if not a['low_soc_early_land']:continue
                    # A forced landing gives only a lower bound on energy demand.
                    y=r['soc']-a['end_soc_pct']
                else:
                    y=hist[k]['drop']
                if y<=0.:continue
                z=prefix(hist[:k])
                q.append(dict(site=s,b=b,i=i,seed=seed,k=k,observed=y,censored=k==len(hist),
                    prev=max(h['drop'] for h in hist[:k]),**{'f%d'%j:x for j,x in enumerate(z)}))
    return pd.DataFrame(q)
def attr(s,b,i):
    j=S.index(s)
    h,v,kg=menu(s)[ARMS.index(i)]
    x=X[j]
    return [x[0],x[1],x[4],x[5],x[8],x[9]/x[8],x[10],x[11],x[14],x[16],h,v,kg,kg**2,x[0]*kg,x[1]*kg,float(b>=4)]
@lru_cache(None)
def vectors(m,s,i):
    if m=='sensors':return np.zeros(0)
    z=views(m)[S.index(s)];a=z[ARMS.index(i)]
    # Treat the pooled visual state, action change and predicted hazards as separate channels.
    return np.concatenate([a[:,:256].mean(0),(a-z[0])[:,:256].mean(0),a[:,256:].mean(0)])
def block(frame,m):
    meta=list(zip(frame.site,frame.b,frame.i))
    z=np.array([attr(s,b,i) for s,b,i in meta])
    dyn=frame[['f%d'%k for k in range(10)]].values
    visual=np.stack([vectors(m,s,i) for s,b,i in meta])
    return np.column_stack([dyn,z,visual])
def solve(x,y):
    mu=x.mean(0);sig=x.std(0).clip(.0001)
    # Penalize each high-dimensional channel as a block to prevent spurious small-sample interpolation.
    sig[27:283]*=np.sqrt(256.)
    sig[283:539]*=np.sqrt(256.)
    sig[539:]*=np.sqrt(max(1,len(sig)-539))
    z=(x-mu)/sig
    w=cho_solve(cho_factor(z.T@z+np.eye(z.shape[1])*8),z.T@(y-y.mean()))/sig
    return w,y.mean()-mu@w
def weights(m,data):
    x=block(data,m);y=data.observed.values
    return solve(x,y)
def compile_energy(m,s,b,i,model):
    w,base=model
    x=np.r_[attr(s,b,i),vectors(m,s,i)]
    return [float(base+x@w[10:])]+w[:10].tolist()
def predict(hs,coeff):
    return coeff[0]+sum(v*w for v,w in zip(prefix(hs),coeff[1:]))
def study():
    BOUT.mkdir(exist_ok=True)
    data=history();y=data.observed.values
    print(len(data),'continuations',data.site.nunique(),'sites',data.censored.sum(),'censored')
    pred=data[['site','b','i','seed','k','observed','censored']].copy()
    pred['rule']=data.prev*np.where(data.f4<=55,1.14,1.06)+np.array([.03*max(0,menu(s)[ARMS.index(i),0]-30) for s,i in zip(data.site,data.i)])
    for m in VARS:
        x=block(data,m)
        oof=np.full(len(y),np.nan)
        for s in sorted(set(data.site)):
            test=(data.site==s).values
            w,t=solve(x[~test],y[~test])
            oof[test]=x[test]@w+t
        assert np.isfinite(oof).all()
        pred[m]=oof
    pred.to_csv(BOUT/'energy_oof.csv',index=False)
    res=[]
    for k in ['rule']+VARS:
        e=(pred[k]-y).values
        e[pred.censored.values]=np.minimum(0.,e[pred.censored.values])
        res.append(dict(mode=k,n=len(e),mae=abs(e).mean(),rmse=np.sqrt((e*e).mean()),under5=(e<-5).sum(),under10=(e<-10).sum()))
    stats=pd.DataFrame(res)
    stats.to_csv(BOUT/'energy_stats.csv',index=False)
    print(stats.round(3).to_string(index=False))
if __name__=='__main__':study()
