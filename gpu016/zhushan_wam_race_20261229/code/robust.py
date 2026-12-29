"""Re-fit on calibration only, comparing common-seed risk-adjusted payoffs.
Temporal supervision and independent evaluation response files are never loaded here.
"""
import fit_world as fw
from fit_world import *
from lock import MODES
from extended_fit import A,load_pilot
NEW=[(31.,31.,12.5,k) for k in (74.,82.,86.)]+[(35.,35.,12.5,82.)]
AA=A+[19,20,21,22]
MM=np.vstack([M,NEW])
def hist():
    data=np.full((N,len(AA),6,len(TAGS)),np.nan)
    data[:,:len(A)]=load_pilot()
    for s,b,i in itertools.product(SIX,[0,3,4],range(19,23)):
        r=json.load(open('raw/refine/%s_%d_%d.json'%(s,b,i)))
        assert r['seed']==7291000+100*S.index(s)+b and list(MM[i])==r['requested']
        assert r['site']==s and r['b']==b and r['i']==i
        assert all(v==MM[i,2] for v in r['loaded_commands'])
        data[S.index(s),AA.index(i),b]=[r[k] for k in TAGS]
    assert np.isfinite(data[...,0]).sum()==984
    return data
def rep(m):
    if m=='sensors':return None
    old=features(m);new=features('new_'+m)
    assert old.shape[0]==new.shape[0] and old.shape[-1]==new.shape[-1]
    return np.concatenate([old,new],axis=1)
def fit(m,data,conditions):
    # Same independent condition weights as all competitors. No individual outcome calibration on the new draws.
    x=rep(m)
    original=fw.features
    try:
        fw.M=MM
        fw.features=lambda mode:x
        scene=fw.scene_kernel(m,len(MM),vs=4.)
    finally:fw.M=M;fw.features=original
    seen,a,b=np.where(np.isfinite(data[...,0]))
    i=seen*len(MM)+np.array(AA)[a];y=data[seen,a,b]
    l=scene[np.ix_(i,i)]*(1+.1*kwind(W0[b],W0[b]))
    beta=cho_solve(cho_factor(l+np.eye(len(i))*.1),y-y.mean(0))
    idx=np.array([j for j,b,w in conditions]);q=np.repeat([w for j,b,w in conditions],len(AA),axis=0)
    js=(idx[:,None]*len(MM)+np.array(AA)).ravel()
    r=scene[np.ix_(js,i)]*(1+.1*kwind(q,W0[b]))
    p=(r@beta+y.mean(0)).reshape(len(idx),len(AA),-1)
    # Interpolate only between Pareto-credible alternatives.
    out=[]
    for t,(j,b,w) in enumerate(conditions):
        k=len(AA) if S[j] in SIX else 7
        h=data[j,:k];safe=(np.nanmin(h[...,2],1)==1)&(np.nanmin(h[...,4],1)>=3.5)
        if not safe.any():out.append(0);continue
        # All actions share the 3 calibration draws below.
        common=h[:,[0,3,4],0]
        pay=h[:,:,0]
        anchor=.5*(common.mean(1)-.5*common.std(1))+.5*(np.nanmean(pay,1)-.5*np.nanstd(pay,1))
        v=p[t,:k]
        q=v[:,0]-120*(1.-v[:,2].clip(0,1))-300*v[:,3].clip(0,1)
        # Conservatively trust the whole-battery prediction. No large switches from predicted benefits.
        advantage=(q[None,:]-q[:,None]).clip(-16,16)
        ix=int(np.where(safe,anchor,-np.inf).argmax())
        score=anchor+.28*advantage[ix]
        out.append(AA[int(np.where(safe,score,-np.inf).argmax())])
    return out
def plan():
    p=hist();conditions=new_conditions()
    keys=[(S[j],b) for j,b,w in conditions]
    actions={m:fit(m,p,conditions) for m in MODES}
    # Classic and enhanced empirical reference rules
    for k in ['Mean','LCB','Maximin','MatchedLCB']:
        a=[]
        for j,b,w in conditions:
            h=p[j,:len(AA) if S[j] in SIX else 7]
            pay=h[:,:,0];common=pay[:,[0,3,4]]
            base=np.nanmean(pay,1)-.5*np.nanstd(pay,1)
            v={'Mean':np.nanmean(pay,1),'LCB':base,'Maximin':np.nanmin(pay,1),
               'MatchedLCB':.5*base+.5*(common.mean(1)-.5*common.std(1))}[k]
            if k=='MatchedLCB':
                ok=(np.nanmin(h[...,2],1)==1)&(np.nanmin(h[...,4],1)>=3.5)
                if not ok.any():ok[0]=True
                v[~ok]=-np.inf
            a.append(AA[int(v.argmax())])
        actions[k]=a
    ex=json.load(open('code/extension_locked.json'))
    seven=json.load(open('fit/locked.json'))['actions']
    for k in ['5B_full','LCB','M3_RGB1f_full','sensors','Mean','M1_WAM_Full17f_full']:
        v={tuple(c):a for c,a in zip(ex['keys'],ex['actions'][k])}
        actions['prev_'+k]=[v.get(t,seven[k][j]) for j,t in enumerate(keys)]
    for k,a in actions.items():
        print(k,' '.join(','.join(map(str,[u for (s,b),u in zip(keys,a) if s==z])) for z in SIX),
            sum(v!=u for u,v in zip(a,actions['5B_full'])))
    jobs=sorted(set((s,b,i) for a in actions.values() for (s,b),i in zip(keys,a)))
    print('batteries',len(jobs))
    Path('code/confirm.json').write_text(json.dumps(dict(jobs=jobs,keys=keys,policies=actions),indent=1))
if __name__=='__main__':plan()

