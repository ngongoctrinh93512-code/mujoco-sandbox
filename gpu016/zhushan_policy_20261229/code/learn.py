"""Finite horizon, full-information simulator learner. Only the selected predecessor is observed online."""
import json,itertools
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
def read(name):
    return json.loads(Path('results/'+name+'.json').read_text())
data=read('dev')
D=data['sites']
M=np.array(data['menu'])[:,[0,2,3]]
arms=len(M)
def sensors(r):
    return [np.clip((r['max_swing_deg']-20)/8,-2,2),np.clip((r['end_soc_pct']-30)/20,-2,2),
            np.clip((r['energy_wh']/max(1,r['laps'])-475)/200,-2,2)]
def state(z,b,last,mode='dit5b',mask=True,prior=True,memory=True,compact=False,guard=False):
    """No rewards, clearance labels, site ID, or privileged surface features."""
    p=z['probe'];en=z['enc']
    if prior:
        a=en['bc']
        target=np.clip([a['h_cop30_m'],a['vxy_mps'],a['load_kg']],M.min(0),M.max(0))
        base=-.5*(((M-target)/[5,1.5,7])**2).sum(1)
    else:base=np.zeros(arms)
    rad=p['rad'][2]
    h,s,k=M.T
    H=np.array(en[mode]['H']) if mode else np.full(arms,5.)
    # Nested menu. Anchor and high plans always available.
    if mask:
        block=(h<40)&((h<17+rad)|(h<24+H))
        base[block]=-1e6
    init=sensors(z['rows'][0][0])
    dyn=sensors(last) if memory else init
    features=np.array([1,(p['d']-300)/150,p['gain']/80,(rad-12)/10,1 if b in (1,3,4) else -1,*init,*dyn]) 
    features=np.clip(features,-2,2)
    # shared weights for the physical control variables + weaker arm-specific residuals
    action=np.column_stack([(h-35)/6,(k-77)/5,.5*np.eye(arms)])
    x=(features[None,:,None]*action[:,None,:]).reshape(arms,-1)
    x=np.column_stack([x,(H-5)/5,(H-5)*(h-35)/30,(H-5)*(k-77)/25])
    if compact:
        # Restrict interactions to smooth slopes, phase-specific risk and the estimated number of extra laps.
        # A near-marginal lap is sensitive to the mass change. Revert to the probe in that zone.
        x=np.column_stack([np.eye(arms),.25*features[None,1:]*((k-77)/5)[:,None],
            .25*features[None,1:]*((h-35)/6)[:,None],.25*(H-5)/5])
    if guard:
        r=z['rows'][0][0]
        soc=r['end_soc_pct']; cost=(97-soc)/max(1,r['laps'])
        if (soc<20 or soc-1.06*cost>=15 or rad>16 or r['max_swing_deg']>=26 or last['max_swing_deg']>=26):
            base[1:]=-1e6
    return base,x
def lattice(z,**kw):
    states=[state(z,b,r,**kw) for b in [1,2,3] for r in z['rows'][b-1]]
    B,X=[np.stack(a).reshape(3,arms,*a[0].shape) for a in zip(*states)]
    return B,X
def utility(r):
    return (r['net_yuan_per_h_schemeA']/60+1.-2.*(not r['safe_pass'])-5.*r['true_phys_collision'])
def arrays(z,**kw):
    R=np.array([[utility(r) for r in b] for b in z['rows'][1:4]])
    C=np.array([[float(r['safe_pass']) for r in b] for b in z['rows'][1:4]])
    return *lattice(z,**kw),R,C
def loss(w,pack,l2):
    B,X,R,C=pack
    P=softmax(B+np.einsum('stpaf,f->stpa',X,w),-1)
    adv=np.empty_like(P)
    V=np.zeros((len(B),arms))
    for t in [2,1,0]:
        Q=R[:,t]+C[:,t]*V
        V=np.einsum('spa,sa->sp',P[:,t],Q)
        adv[:,t]=Q[:,None,:]-V[:,:,None]
    rho=np.zeros_like(V);rho[:,0]=1.
    g=np.zeros_like(w)
    for t in range(3):
        occ=P[:,t]*rho[:,:,None]
        g+=np.einsum('spa,spaf->f',occ*adv[:,t],X[:,t])
        rho=occ.sum(1)*C[:,t]
    return -V[:,0].mean()+l2*w@w/2,-g/len(B)+l2*w
def train(train,l2=.08,**kw):
    pack=[np.stack(a) for a in zip(*(arrays(z,**kw) for z in train.values()))]
    w=np.zeros(pack[1].shape[-1])
    hist=[loss(w,pack,l2)[0]]
    r=minimize(loss,w,args=(pack,l2),method='L-BFGS-B',jac=True,
          callback=lambda x:hist.append(loss(x,pack,l2)[0]),options={'ftol':1e-12,'gtol':1e-7,'maxiter':300})
    assert r.success and np.max(abs(r.jac))<1e-4
    return dict(w=r.x.tolist(),hist=hist,kw=kw,l2=l2)
def act(z,b,last,pol):
    if 'fixed' in pol:return pol['fixed']
    if 'rule' in pol:
        bias,_=state(z,b,last,mask=False,prior=False,guard=True,mode=None)
        return 4 if bias[4]==0 else 0
    if 'rank' in pol:return int(np.argmax(z['enc'][pol['rank']]['q']))
    bias,x=state(z,b,last,**pol['kw'])
    return int((bias+(x@pol['w'] if 'w' in pol else 0)).argmax())
def play(z,pol,steps=(1,2,3)):
    last=z['rows'][0][0]
    out=[]
    for b in steps:
        i=act(z,b,last,pol)
        last=z['rows'][b][i]
        out.append(last)
    return out
def fixed(train):
    return int(np.argmax(np.mean([[utility(r) for r in row] for z in train.values() for row in z['rows'][1:4]],axis=0)))
def metrics(rows):
    return [sum(r['safe_pass'] for r in rows),sum(r['true_phys_collision'] for r in rows),
       np.mean([r['net_yuan_per_h_schemeA'] for r in rows]),np.mean([utility(r) for r in rows])]
def check(**kw):
    pack=[np.stack(v) for v in zip(*(arrays(z,**kw) for z in D.values()))]
    rng=np.random.default_rng(1703);w=rng.normal(size=pack[1].shape[-1])*.12
    f,g=loss(w,pack,.08)
    errors=[]
    for h in rng.normal(size=(16,len(w))):
        delta=(loss(w+1e-6*h,pack,.08)[0]-loss(w-1e-6*h,pack,.08)[0])/2e-6
        errors.append(abs(delta-g@h))
    assert max(errors)<1.e-6
    B,X,R,C=pack;P=softmax(B+X@w,-1)
    val=0
    for i,j,k in itertools.product(range(7),repeat=3):
        val+=np.mean(P[:,0,0,i]*P[:,1,i,j]*P[:,2,j,k]*(R[:,0,i]+C[:,0,i]*(R[:,1,j]+C[:,1,j]*R[:,2,k])))
    assert abs(f+val-.04*w@w)<1.e-10
    print('DP enumeration and gradient OK',max(errors))
if __name__=='__main__':
    check()
    print('fixed choice',fixed(D))
    for i in range(7):
        print('fixed',i,np.round(metrics([r for z in D.values() for r in play(z,dict(fixed=i))]),3))
    for kw in [dict(),dict(mask=False),dict(mode=None,prior=False),dict(prior=False),dict(memory=False)]:
        for l2 in [.02,.08,.32]:
            rows=[]
            for s,z in D.items():
                tr={k:v for k,v in D.items() if k!=s}
                rows.extend(play(z,train(tr,l2,**kw)))
            print('LOSO',kw,l2,np.round(metrics(rows),3),''.join(str(r['i']) for r in rows))
    pol=train(D)
    print('full train',np.round(pol['hist'][::3],3),[tuple(r['i'] for r in play(z,pol)) for z in D.values()])
