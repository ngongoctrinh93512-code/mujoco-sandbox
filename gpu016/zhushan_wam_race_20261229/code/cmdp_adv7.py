"""Local offline policy improvement from matched five-second perturbations.
Actions are compared to keeping the previous target. No deployment labels."""
import numpy as np,json
from pathlib import Path
from cmdp_forward5 import inputs,k,load,MODES
from hz_human import reference
from hz_human_prior import prior
from cmdp_finance import BASE,REF_WH
from cmdp_report import csvwrite
D=Path('cmdp_adv7')
STEPS=np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]])
LAM=[.08,.025,.006,.001,.00005]
def expert(ex,pe,human,delta,prev):
    z=reference(ex,*human)
    v=delta[:,1]+prev[1];vz=human[-1]+delta[:,0]*.5
    score=-z['weight']*((v-human[-2]-z['dv'])**2/6.+(vz-z['vz'])**2/5.)
    for src in ['A0068','national']:
        b=prior(pe,*human,source=src)
        score-=b['weight']*((v-b['speed'])**2/12.+(vz-b['vz'])**2/8.)
    return score
def fit():
    from cmdp_value6 import outcome,solve
    ex=json.loads(Path('hz_human/policy.json').read_text())
    pe=json.loads(Path('hz_human/prior.json').read_text())
    D.mkdir(exist_ok=True)
    z=dict(np.load('cmdp_dynamic5/data.npz'));w=load()
    rec=[];packs={}
    for f in sorted(Path('cmdp_branch6').glob('[0-9]*.json')):
        r=json.loads(f.read_text())
        if r['k']>2:continue
        i=r['idx'];b=np.array(r['previous']);g=r['seed']
        assert z['group'][i]==g and not z['cal'][i] and not r['held']
        if g not in packs:packs[g]=json.loads(Path('cmdp_dynamic5',r['site']+'_'+str(r['k'])+'.json').read_text())
        p=packs[g]
        c=next(c for l in p['legs'] for c in l['commands'] if c['t']==r['t'])
        assert r['t']==z['t'][i]
        a=r['actions'];act=np.array([u['command'] for u in a])
        eq=np.linalg.norm(act[None,:,:]-b-STEPS[:,None,:],axis=2)<1.e-7
        assert eq[0].sum()==1 and eq.sum(1).max()==1
        hold=a[eq[0].argmax()];target=np.full((5,7),np.nan)
        for j in np.where(eq.any(1))[0]:target[j]=outcome(a[eq[j].argmax()],hold,r['loaded'])
        human=(r['loaded'],1.-c['remaining']/p['d'],p['d'],p['dz'],c['vxy'],c['vz'])
        rec.append((i,r['k'],target,expert(ex,pe,human,STEPS,b)))
    idx,fold,Y,ref=map(np.stack,zip(*rec))
    fit=fold<2;cal=~fit
    assert sum(fit)==192 and sum(cal)==96
    e=z['ego'][idx].astype(float);a=z['previous'][idx].astype(float)
    rows=[]
    for mode,col in MODES.items():
        y=None if col is None else w[col][-len(z['t']):][idx].astype(float)
        x=inputs(e,a,z['power_kw'][idx],y)
        K=k(x,x);pred=np.zeros((len(idx),5,2));coeff=np.zeros((len(idx),4,2))
        inter=np.zeros((4,2));eligible=np.isfinite(Y[:,:,0])
        for j in range(4):
            tr=fit&eligible[:,j+1]
            if tr.sum()<10:eligible[:,j+1]=False;continue
            coeff[tr,j],inter[j]=solve(K[tr][:,tr],Y[tr,j+1,:2])
            pred[:,j+1]=K@coeff[:,j]+inter[j]
        support=[]
        for l in (0,1):
            sub=e[:,2]==l
            support.append(np.quantile(K[cal&sub][:,fit&sub].max(1),.05))
        args=dict(train=x[0][fit],loaded=e[fit,2],coef=coeff[fit].reshape(sum(fit),8),bias=inter.ravel(),
            support=support,n_train=sum(fit),n_cal=sum(cal))
        if y is not None:args['vision']=x[1][fit]
        np.savez_compressed(D/(mode+'.npz'),**args)
        # Exact entropy-regularized improvement at each training start.
        # Only used to audit the schedule. Candidate masking is done live.
        with np.load('cmdp_forecast/actor.npz') as actor:price=float(actor['price'])
        assert price>0
        from cmdp_value4 import ActionValue
        orig=ActionValue(mode)
        waits=np.array([orig.charge_fraction(packs[g]['d']) for g in z['group'][idx]])[:,None]
        v=-price*((1-waits)*pred[:,:,0]+waits*pred[:,:,1]*540./REF_WH)
        mask=eligible&fit[:,None]&(Y[:,:,6]==0)&(Y[:,:,5]<=Y[:,0:1,5])
        sel=mask.any(1)
        def prob(logits):
            a=np.where(mask[sel],logits[sel],-np.inf)
            q=np.exp(a-a.max(1,keepdims=True));return q/q.sum(1,keepdims=True)
        demo=prob(ref)
        for lam in LAM:
            policy=prob(ref+v/lam)
            kl=np.sum(policy*np.log((policy+1.e-15)/(demo+1.e-15)),axis=1)
            rows.append(dict(mode=mode,lam=lam,n=sum(sel),price=price,mean_kl=kl.mean(),
                expected_advantage=(v[sel]*policy).sum(1).mean(),changed=sum(policy.argmax(1)!=demo.argmax(1))))
        online=Advantage(mode)
        for i in np.where(cal)[0][::5]:
            effects,trust=online.effect(e[i],a[i],z['power_kw'][idx[i]],None if y is None else y[i],STEPS)
            assert np.allclose(effects,pred[i])
        print(mode,support,rows[-1],flush=True)
    csvwrite(D/'annealing.csv',rows)
class Advantage:
    def __init__(self,mode):
        with np.load(D/(mode+'.npz')) as f:self.model=dict(f)
        self.ex=json.loads(Path('hz_human/policy.json').read_text())
        self.pe=json.loads(Path('hz_human/prior.json').read_text())
    def effect(self,e,a,power,y,delta):
        r=self.model
        x=inputs(np.asarray(e,float)[None],np.asarray(a,float)[None],np.array([power]),
            np.asarray(y,float).reshape(1,-1) if 'vision' in r else None)
        sim=k(x,(r['train'],r.get('vision')))[0]
        l=int(e[2]);s=sim[r['loaded']==l].max()
        margin=float((s-r['support'][l])/max(1.e-6,1.-r['support'][l]))
        raw=(sim@r['coef']+r['bias']).reshape(4,2)
        # Piecewise linear approximation only within ±1 on each axis.
        return np.maximum(delta@STEPS[1:].T,0.)@raw,float(np.clip(margin,0.,1.))
    def score(self,e,a,power,y,cmd,prev,human,charge,price):
        effects,w=self.effect(e,a,power,y,cmd-prev)
        logp=expert(self.ex,self.pe,human,cmd-prev,prev)
        value=-price*((1-charge)*effects[:,0]+charge*effects[:,1]*540./REF_WH)
        return value+LAM[-1]*logp,w
if __name__=='__main__':fit()
