"""One matched history for each candidate. No new evaluation directory is read by this module."""
from source_pack import *
from fast_actions import FAST,IDS
import itertools
D=Path('sprint')
C=arms+IDS
A21=np.vstack([A,np.array(FAST)[:,[0,2,3]]])
BANK=np.load(OUT/'full.npz')
S=list(map(str,BANK['sites']))
X=BANK['X']
T=BANK['train']
J=BANK['target']
assert [S[j] for j in J]==SIX
keys=[(s,b) for s in S for b in range(1,6 if s in SIX else 4)]
assert len(keys)==72
def order(s,b):
    j=SIX.index(s) if s in SIX else 10+S.index(s)
    return [2.6,[45,135,225,315,90][(j+b-1)%5],1.26 if b>=4 else .7,7.0 if b>=4 else 3.5]
def future(m):
    if m=='sensors':return None
    older=BANK[m];x=np.zeros((20,6,3,older.shape[-1]),dtype=float)
    for v,view in enumerate(['start','center','finish']):
        for part in (0,1):
            with np.load(f'encoder/fast_{view}_{part}_{m}.npz') as z:
                assert str(z['sha'])==str(np.load('encoder/'+m+'.npz')['sha'])
                assert list(z['sites'])==S[part::2] and list(z['arms'])==IDS
                x[part::2,:,v]=z['x']
    assert np.isfinite(x).all() and x.std()>0.
    return np.concatenate((older,x),1)
def train_rows(targets=True):
    """Source-only mode never opens pilot/refine, nor a fast_train file belonging to a target."""
    cols=list(BANK['names'])
    y=np.full((20,6,len(C),len(cols)),np.nan)
    y[T,:,:15]=BANK['Y']
    if targets:
        legacy={}
        for k in ('dev6','test6'):legacy.update(load('results/'+k+'.json')['sites'])
        for j,s in enumerate(S):
            if j not in J: continue
            for w in range(6):
                for u in range(7):
                    r=legacy[s]['rows'][w][u]
                    assert r['seed']==7291000+100*j+w and r['i']==C[u] and r['b']==w
                    y[j,w,u]=record(cols,r)
    for j,w,u in itertools.product(range(20),[0,3,4],range(7,21)):
        s=S[j]
        if j in J and not targets:continue
        if j in T and u<15:continue
        folder='fast_train' if u>=15 else ('refine' if u>=11 else 'pilot')
        r=load(f'raw/{folder}/{s}_{w}_{C[u]}.json')
        assert r['site']==s and r['b']==w and r['seed']==7291000+100*j+w and r['i']==C[u]
        assert list(np.array(r['requested'])[[0,2,3]])==list(A21[u])
        assert all(v==A21[u,1] for v in r['loaded_commands'])
        y[j,w,u]=record(cols,r)
    assert np.isfinite(y[...,0]).sum()==(1680 if targets else 1176)
    return y
def record(cols,r):
    return [r[z] for z in cols[:-2]]+['tension' in r['failure_reason'],'alt_ceiling' in r['failure_reason']]
def show():
    import pandas as pd
    D.mkdir(exist_ok=True)
    y=train_rows()
    assert np.array_equal(train_rows(False)[T],y[T],equal_nan=True)
    for m in VARS:
        z=future(m)
        if z is not None:print(m,z.shape)
    print(list(BANK['names']))
    table=[]
    for s in S:
        for i,q in enumerate(C):
            x=y[S.index(s),[0,3,4],i]
            table.append(dict(site=s,i=q,net=x[:,0].mean(),safe=int(x[:,1].sum()),laps=x[:,3].mean(),soc=x[:,6].min(),clr=x[:,8].min(),swing=x[:,9].max(),t=x[:,5].mean()))
    df=pd.DataFrame(table);df.to_csv(D/'calibration.csv',index=False)
    for s in SIX:
        print(df[(df.site==s)&(df.i>=19)].round(2).to_string(index=False))
if __name__=='__main__':show()
