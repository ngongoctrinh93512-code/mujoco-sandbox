"""One-step post-delivery forecast, using the prefix through current receipt.
Fit on completed deliveries only. Keep failed attempts in prospective risk
scoring. No observation of the future load perturbation or its true scale.
"""
from pathlib import Path
import json,sys,math
import numpy as np
from scipy.special import ndtri
from cmdp_resource2 import load as battery,energy,scale
from cmdp_cycle7 import load,sag
from cmdp_predict9 import data,S
from cmdp_report import csvwrite
D=Path('cmdp_recourse10')
U=(np.arange(201)+.5)/201

def observations(z):
    m,_=battery()
    samples=[];targets=[]
    for f in sorted(S.glob('A*_?.json')):
        a=json.loads(f.read_text())
        lift=[o[2] for o in a['stages'] if o[0]=='LIFT_OFF_B']
        for i,r in enumerate(a['decisions']):
            if r['chosen']!='continue':continue
            b=r['plan']
            assert b['receipt'] and a['release'][i]['contact'] and not b['putdown']
            prev=a['decisions'][i-1] if i else dict(t=0.,wh=0.,soc=97.)
            ix=np.flatnonzero((z['group']==a['seed']) & (z['lap']==i+1))
            assert np.all(z['t'][ix]>=prev['t']) and np.all(z['t'][ix]+8<=r['t'])
            assert set(z['leg'][ix])=={'back','out'}
            e=z['ego'][ix].astype(float)
            dt=r['t']-prev['t'];dw=r['wh']-prev['wh']
            cmd=b['payload_kg']
            x=np.r_[a['d']/350.,a['dz']/140.,b['measured_sw']/16.,r['soc']/60.,
                    cmd/75.,b['measured_kg']/75.,dt/180.,dw/700.,
                    e[:,3].std(),e[:,6].mean(),e[:,11].mean()]
            e0=energy(prev['soc'],m)-energy(lift[i],m)
            empty=(e0-11.5*(i==0))/sag(0.,(prev['soc']+lift[i])/2.)
            empty*=sag(0.,r['soc']-empty/38.)
            coeff=(dw-e0)/load(b['measured_kg'],.5*(lift[i]+r['soc']))
            assert empty>0 and coeff>0
            if a['use_meter']:old=b['wh_mean'][b['menu'].index(cmd)]
            else:
                assert b['extra']==1 and i==0
                old=b['next_wh']*scale(a['initial'][2],cmd)
            samples.append(dict(seed=a['seed'],site=a['site'],k=a['k'],lap=i+1,
                cmd=cmd,idx=ix,x=x,available=b['available_wh'],soc=r['soc'],empty=empty,
                coeff=coeff,loaded=dw-e0,seconds=dt-6*(i==0),old=old,old_s=b['next_s'],
                old_p=b['p_safe'],old_upper=b['required_wh'],old_n=b['extra']))
            # Raw outcome goes only into the target table. Compute energy budget
            # success independently of whether the rest of this pack succeeds.
            if i+1<len(a['decisions']):
                n=a['decisions'][i+1];event=a['release'][i+1]
                assert n['plan']['receipt'] and event['contact']
                wh=n['wh']-r['wh']
                targets.append([event['kg'],wh,n['t']-r['t'],int(wh<=b['available_wh']),1.])
            else:
                assert a['low_soc_early_land'] and not a['success']
                targets.append([np.nan,np.nan,np.nan,0.,0.])
    y=np.asarray(targets)
    assert len(y)==22 and y[:,4].sum()==21
    return samples,y

def profile(s,kg):
    mid=s['soc']-(s['empty']+.5*s['loaded'])/19.
    live=s['coeff']*load(kg,mid)
    return s['empty']+s['coeff']*load(kg,s['soc']-(s['empty']+.5*live)/19.)

def context(z,lookup,emb,fold,sub):
    keep=lookup['fold']==fold
    pos=np.full(len(z['group']),-1,int)
    pos[lookup['idx'][keep]]=lookup['inverse'][keep]
    for r in sub:
        ix=r['idx']
        assert np.all(pos[ix]>=0) and np.array_equal(lookup['original'][pos[ix]],ix)
        feats={}
        for tag,arrays in emb.items():
            for label,key in [('5B','y'),('M1','m1')]:
                f=arrays[key][ix if tag=='command' else pos[ix]].astype(float)
                f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1.e-9)
                moments=[]
                for leg in ['out','back']:
                    a=f[z['leg'][ix]==leg]
                    moments.extend([a.mean(0),a.std(0)])
                feats[tag+'_'+label]=np.concatenate(moments)
        r['visual']=feats

def forecast(s,src,t,mode,sigma):
    draws=profile(s,np.clip(s['cmd']+sigma*ndtri(U),45.,115.))
    if mode=='physical':
        return draws[100],draws.mean(),np.quantile(draws,.95),s['seconds'],np.mean(draws<=s['available'])
    assert np.isfinite(t).all() and len(src)==len(t) and all(q['seed']!=s['seed'] and q['k']<2 for q in src)
    def dist(get):
        mat=np.stack([get(q) for q in src])
        return np.sum((mat-get(s))**2,1)/max(1.e-7,np.mean(np.sum((mat-mat.mean(0))**2,1)))
    distance=dist(lambda q:q['x'])
    if mode!='sensors':distance=.5*(distance+dist(lambda q:q['visual'][mode]))
    ids=np.array([q['seed'] for q in src])
    prior=np.array([1./(ids==g).sum() for g in ids])
    w=prior*np.exp(-.5*(distance-distance.min()))
    w=.75*w/w.sum()+.25*prior/prior.sum()
    wh=draws[None,:]+(t[:,1]-np.array([profile(r,k) for r,k in zip(src,t[:,0])]))[:,None]
    wt=np.broadcast_to(w[:,None]/len(draws),wh.shape)
    order=np.argsort(wh.ravel());cdf=np.cumsum(wt.ravel()[order])
    q=lambda p:wh.ravel()[order[np.searchsorted(cdf,p)]]
    sec=s['seconds']+w@(t[:,2]-np.array([r['seconds'] for r in src]))
    return q(.5),np.sum(wh*wt),q(.95),sec,np.sum(wt[wh<=s['available']])

def run(use_gpu):
    z,_,lookup,_,emb=data(use_gpu)
    obs,y=observations(z)
    rows=[];summary=[]
    for fold in sorted(set(lookup['fold'])):
        split='pack' if fold=='pack' else 'route'
        fit=np.array([r['site']!=fold and r['k']<2 for r in obs])
        cal=np.array([r['site']!=fold and r['k']==2 for r in obs])
        score=np.array([r['k']>=3 and (split=='pack' or r['site']==fold) for r in obs])
        if not score.any():continue
        assert not np.any((fit|cal)&score)
        src=[r for r,b in zip(obs,fit) if b]
        context(z,lookup,emb,fold,[r for r,b in zip(obs,fit|cal|score) if b])
        modes=['physical','sensors',*src[0]['visual']]
        train=y.copy();train[~fit]=np.nan
        for sig in [3.5,7.]:
            for mode in modes:
                pr={i:forecast(obs[i],src,train[fit],mode,sig) for i in np.flatnonzero(cal|score)}
                margin=max([0.]+[y[j,1]-pr[j][2] for j in np.flatnonzero(cal)])
                for i in np.flatnonzero(score):
                    s=obs[i];point,mean,upper,sec,p=pr[i]
                    assert math.isfinite(p) and -1e-8<=p<=1.00000001
                    upper+=margin
                    rows.append(dict(split=split,site=s['site'],seed=s['seed'],lap=s['lap'],mode=mode,
                        sigma=sig,n_fit=int(fit.sum()),n_cal=int(cal.sum()),cmd=s['cmd'],available=s['available'],
                        legacy_wh=s['old'],legacy_s=s['old_s'],legacy_score=s['old_p'],
                        median_wh=point,mean_wh=mean,upper_wh=upper,margin=margin,p_budget=p,seconds=sec,
                        permit=int(upper<=s['available'] and p>=.94),finished=int(y[i,4]),pass_budget=int(y[i,3]),
                        wh=y[i,1] if y[i,4] else None,duration=y[i,2] if y[i,4] else None))
    for split,sig,mode in sorted(set((r['split'],r['sigma'],r['mode']) for r in rows)):
        x=[r for r in rows if (r['split'],r['sigma'],r['mode'])==(split,sig,mode)]
        ok=[r for r in x if r['finished']]
        assert len(x)==11 and len(ok)==10 and len(set((r['seed'],r['lap']) for r in x))==11
        def err(a,b):return np.mean([abs(r[a]-r[b]) for r in ok])
        summary.append(dict(split=split,sigma=sig,mode=mode,attempts=len(x),packs=len(set(r['seed'] for r in x)),
            legacy_wh_mae=err('legacy_wh','wh'),mean_mae=err('mean_wh','wh'),median_mae=err('median_wh','wh'),
            legacy_sec_mae=err('legacy_s','duration'),sec_mae=err('seconds','duration'),
            missed=sum(r['wh']>r['upper_wh'] for r in ok),
            brier=np.mean([(r['p_budget']-r['pass_budget'])**2 for r in x]),
            accepted_failures=sum(r['permit']*(1-r['pass_budget']) for r in x),
            denied_successes=sum((1-r['permit'])*r['pass_budget'] for r in x)))
        print(summary[-1],flush=True)
    D.mkdir(exist_ok=True)
    prefix='visual' if use_gpu else 'cpu'
    csvwrite(D/(prefix+'_attempts.csv'),rows)
    csvwrite(D/(prefix+'_summary.csv'),summary)
if __name__=='__main__':
    assert sys.argv[1:] in (['cpu'],['all'])
    run(sys.argv[1]=='all')

