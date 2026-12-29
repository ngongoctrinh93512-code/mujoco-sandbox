"""Train-only KL-regularized backward improvement on a replayed time grid.
State = measured context and current command lattice index. Dynamics for the
context are replayed (exogenous); dynamics for the actuator are controlled.
Costs use a first-order time/charge budget of the hourly return, no safety costs.
"""
import json,glob
import numpy as np
from cmdp_forecast import Forecast
from cmdp_finance import REF_WH,aggregate
from hz_human_prior import prior
from hz_human import reference
from pathlib import Path
MOVES=np.array([(h,v) for h in range(-2,3) for v in range(-2,3)],float)
EDGES=(abs(MOVES[:,None]-MOVES).max(-1)<=1)
def features(e,left,grade,base):
    return np.column_stack([np.ones(len(e)),e[:,2],np.minimum(left/60.,1.),np.clip(grade,-.65,.65),
        base/14.,e[:,3],e[:,4],e[:,5],e[:,6],e[:,7],e[:,10],e[:,11],e[:,12],e[:,13],
        np.clip((left-30.)/30.,-1.,1.)*e[:,2],grade*e[:,2]])
def fit():
    f=Forecast(mode='sensors')
    expert=json.load(open('hz_human/policy.json'));peer=json.load(open('hz_human/prior.json'))
    data=[json.load(open(a)) for a in sorted(glob.glob('cmdp_dev/*_[012].json'))]
    assert len(data)==9
    economy=aggregate([(r['raw_kg'],r['seconds'],r['wh']) for r in data],'bottleneck')
    price=(economy['rate']+40.005397789686)/3600.
    assert price>0
    z=np.load('cmdp_forecast/wh_dev.npz')
    G=[];X=[];Y=[];hist=[]
    for r in data:
        d=r['d'];dz=r['legs'][1]['samples'][0][8]-r['legs'][0]['samples'][0][8]
        for j,leg in enumerate(r['legs']):
            loaded=leg['loaded'];b=r['v'] if loaded else 13.7
            mask=(z['group']==r['seed'])&(z['lap']==j//2)&(z['leg']==('back' if loaded else 'out'))
            assert not z['cal'][mask].any()
            e=z['ego'][mask];n=len(e)
            if not n:continue
            a=z['act'][mask];pw=z['power_kw'][mask]
            samples=np.array(leg['samples'])[::10][:n]
            assert np.allclose(samples[:,0],z['t'][mask])
            left=np.maximum(0,samples[:,1] if loaded else d-samples[:,1])
            grade=a[:,:,3].mean(1)*6/b
            xx=features(e,left,grade,np.full(n,b))
            v=np.clip(b+MOVES[:,1],4,13.7)
            act=np.repeat(a[:,None],25,axis=1);act[:,:,:,4]+=MOVES[None,:,0,None]/30
            act[:,:,:,2]=v[None,:,None]/12
            act[:,:,:,3]*=v[None,:,None]/b
            mean,hi=f.predict(None,e[:,None,:],act,np.repeat(pw,25))
            allow=(hi[:,:,0,0]+16.<=r['h']+MOVES[:,0]+2*int(loaded))&(b+MOVES[:,1]<=13.7)
            if loaded:allow&=(hi[:,:,0,1]<28.)
            # Fixed-distance travel time and Wh for the next nominal second.
            dt=1+np.minimum(1.,samples[:,5,None]/b)*(b/v-1.)
            wh=mean[:,:,1,2]/5.*dt
            # Active constraint of max(discharge time + swap, single-port charge time).
            charge=r['wh']*540/REF_WH>r['seconds']+120
            reward=-price*(wh*540/REF_WH if charge else dt)
            logits=[]
            for i,row in enumerate(samples):
                args=(loaded,1-left[i]/d,d,dz,row[5],row[4])
                demo=reference(expert,*args)
                yu=prior(peer,*args,source='A0068');other=prior(peer,*args)
                speed=row[5]+demo['dv'];w=demo['weight']
                log=-w*((v-speed)**2/6.+(MOVES[:,0]/2+row[4]-demo['vz'])**2/5.)
                for p in (yu,other):
                    log-=p['weight']*((v-p['speed'])**2/12.+(MOVES[:,0]/2+row[4]-p['vz'])**2/8.)
                logits.append(log)
            G.append((xx,np.array(logits),reward,allow))
    for lam in (.08,.025,.006,.001,.00005):
        X=[];Y=[]
        for xx,log,reward,allow in G:
            future=np.zeros(25);targets=[]
            for t in reversed(range(len(xx))):
                q=reward[t]+future
                ok=EDGES&allow[t][None,:]
                # If no feasible successor, revert to a one-step climb and slow fallback.
                idx=np.flatnonzero(~ok.any(1))
                ok[idx,np.argmax(np.where(EDGES[idx],MOVES[:,0]*3-MOVES[:,1],-np.inf),axis=1)]=True
                def lse(x):
                    m=x.max(1,keepdims=True)
                    return (m[:,0]+np.log(np.exp(x-m).sum(1)))
                base=np.where(ok,log[t],-np.inf)
                future=lam*(lse(base+q/lam)-lse(base))
                targets.append(q-q[12])
            X.extend(xx);Y.extend(targets[::-1])
        x=np.array(X);y=np.array(Y)
        if not hist:coef=np.zeros((x.shape[1],25))
        target=np.linalg.solve(x.T@x+4*np.eye(x.shape[1]),x.T@y)
        coef=.25*coef+.75*target
        hist.append(dict(lambda_irl=lam,n=len(x),mae=float(np.mean(abs(x@coef-y)))))
        print(hist[-1],flush=True)
    np.savez('cmdp_forecast/actor.npz',coef=coef,price=price)
    Path('cmdp_forecast/actor.json').write_text(json.dumps(dict(steps=hist,train_seeds=[r['seed'] for r in data],yuan_per_s=price),indent=2))
if __name__=='__main__':fit()
