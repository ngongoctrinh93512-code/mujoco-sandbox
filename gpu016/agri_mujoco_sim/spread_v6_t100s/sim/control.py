"""DEM-bank → feedforward and masked one-step PPO across 15 read-only legacy masks."""
from kernel import *
from itertools import product
from scipy.signal import fftconvolve
from scipy.ndimage import label
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import pandas as pd, hashlib, argparse
PRE= BANK.name=='preview.npz'
OUT=HERE/'preview' if PRE else HERE
N_WORKERS=int(os.getenv('N_WORKERS','10'))
IDS=[i for i in range(1,17) if i!=10]
TRAIN=[4,8,12] # pre-existing V4 split
DX=.5
PAD=90
LAGPATH=ROOT/'telemetry/model.json'
def getlag():
    if LAGPATH.exists():
        a=json.loads(LAGPATH.read_text())
        return tuple((float(a[k]['dead_time_s']),float(a[k]['tau_s'])) for k in ('rise_flow','fall_flow'))
    if PRE:return ((.1,.25),(.1,.25))
    raise FileNotFoundError(f'{LAGPATH} missing')
def overlap_cv(y,w):
    # Alternating headings, no track offsets. Period = two spacings.
    def cv(n):
        a=np.floor(y/.25+.5).astype(int)
        u=np.bincount(np.r_[a,n-a]%(2*n),weights=np.tile(w,2),minlength=2*n)
        return u.std()/u.mean()
    n=1
    while n<120 and cv(n+1)<=.30:n+=1
    return dict(cv30_spacing_m=n*.25,cv_at_5m=cv(round(SPACING/.25)))
def width(row):
    f,d,h,r,p=row
    Q=d*SPEED*p/M2_MU
    k=kernel(h,SPEED,r,Q,f)
    x,y,w=k.T
    # Odd, zero-centred bin grid. Never normalise away missing mass.
    n=int(np.ceil(np.abs(k[:,:2]).max()/DX))+1
    if n>=PAD-3:raise ValueError('Expand domain for deposition')
    e=DX*(np.arange(-n,n+2)-.5)
    a=np.histogram2d(y,x,[e,e],weights=w)[0]
    assert abs(a.sum()-1)<1e-10
    hrow=dict(fertilizer=f,kg_mu=d,Q=Q,rpm=r,height=h,speed=SPEED,pitch_m=p,**stats(k),**overlap_cv(y,w))
    return row,(hrow,a)
@lru_cache(32)
def field(i):
    f=HERE/'masks'/f'S{i:02d}'/'grid.npz'
    assert json.loads((f.parent/'meta.json').read_text())['cell_m']==DX
    with np.load(f) as a:
        lab,_=label(a['in_field']);z=lab==np.argmax(np.bincount(lab.ravel())[1:])+1
        y,x=np.where(z)
        m=np.where(z,a['scene_class'],0)[y.min():y.max()+1,x.min():x.max()+1]
    if m.shape[0]>m.shape[1]:m=m.T
    return m.copy(),f
def spans(z):
    return np.flatnonzero(np.diff(np.r_[0,z,0])).reshape(-1,2)
def command(seg,n,base,sx,margin,lag):
    # Position x along the flown lane. Delay and first order response on each edge.
    x=(np.arange(n)+.5)*DX
    (da,ta),(db,tb)=lag
    onlead=0 if base else sx+SPEED*(da+ta)-margin
    offlead=0 if base else sx+SPEED*(db+tb)+margin
    groups=[]
    for L,U in seg:
        if groups and (base or (L-groups[-1][1])*DX<max(2.,onlead-offlead+SPEED*.35)):
            groups[-1][1]=U
        else:groups.append([L,U])
    line=np.zeros(n);sec=0
    for L,U in groups:
        t0=L*DX-onlead;t1=U*DX-offlead
        if t1<=t0:continue
        ta0=np.maximum(0,(x-t0)/SPEED-da)
        tb0=np.maximum(0,(x-t1)/SPEED-db)
        v=(1-np.exp(-np.maximum(0,ta0-tb0)/max(.001,ta)))*np.exp(-tb0/max(.001,tb))
        line=np.maximum(line,v)
        sec+=(t1-t0)/SPEED
    return line,sec

def simulate(i,row,act,along,margin,lag,retime=False,save=False):
    f,d,h,r,p=row
    desc,k=KERNELS[row]
    m,_=field(i)
    if along:m=m.T
    base=act==0
    ny,nx=m.shape
    z=np.pad(m,PAD);c=z==1;b=z==2
    count=max(1,round(ny*DX/p))
    lanes=(ny-1)/2+(np.arange(count)-(count-1)/2)*p/DX+PAD
    emitted=np.zeros((2,*z.shape));cmd_s=0
    for j,cy in enumerate(lanes):
        sign=(-1)**j
        sl=z[int(np.ceil(cy-p/2/DX)):int(np.ceil(cy+p/2/DX)),::sign]
        runs=spans((sl>0 if base else sl==1).any(axis=0))
        if not len(runs):continue
        line,secs=command(runs,z.shape[1],base,desc['advance_m'],margin,lag)
        cmd_s+=secs
        # Forward +x means right points toward increasing row; on return reflect both axes.
        y=cy if base else cy-sign*desc['centroid_m']/DX
        if retime:
            # Keep gates, Q, margin, duration, lane orientation and mass. Remove only the
            # along-track common advance and lateral compensation, with 0.5 m x resolution.
            y=cy
            shift=round((desc['advance_m']+SPEED*np.mean([sum(v) for v in lag]))/DX)
            if abs(shift)>PAD//2:raise ValueError('Padding insufficient')
            if np.abs(line[-shift:] if shift>0 else line[:-shift]).sum()>1e-5:raise ValueError('Replay wrap')
            line=np.roll(line,shift)
        a=int(np.floor(y));frac=y-a
        src=line[::sign]*desc['Q']*DX/SPEED
        emitted[j%2,a]+=(1-frac)*src;emitted[j%2,a+1]+=frac*src
    total=emitted.sum()
    if total<=0:raise ValueError((i,row,act))
    hit=np.maximum(0,fftconvolve(emitted[0],k,mode='same')+fftconvolve(emitted[1],k[::-1,::-1],mode='same'))
    err=abs(hit.sum()-total)
    if save:
        if along:z,hit,emitted=z.T,hit.T,emitted.transpose(0,2,1)
        return z,hit/(d*DX**2/M2_MU),emitted.sum(0)
    ratios=hit[c]/(d*DX**2/M2_MU)
    cv=ratios.std()/max(ratios.mean(),1e-10)
    over=(ratios>1.5).mean();under=(ratios<.5).mean()
    safe=over<CFG['max_over150'] and r>=CFG['min_disc_rpm'] and SPEED<=CFG['max_obstacle_speed_m_s'] and err<1e-6
    waste=1-hit[c].sum()/total
    cost=100*(waste+.95*under+.5*cv+.75*abs(1-ratios.mean())+2*over+.15*cmd_s*100/(c.sum()*DX**2))
    return {**desc,'scene':i,'train':int(i in TRAIN),'action':act,'along':int(along),'margin_m':margin,
        'kg':total,'cmd_s':cmd_s,'crop_m2':c.sum()*DX**2,'bund_area_pct':100*b.sum()/(z>0).sum(),
        'waste_pct':100*waste,'bund_pct':100*hit[b].sum()/total,'under50_pct':100*under,'over150_pct':100*over,
        'mean_ratio':ratios.mean(),'cv':cv,'mass_error_kg':err,'safe':int(safe),'cost':cost}

def cases(job):
    i,f,d,h,lag=job
    candidates=[(900,SPACING,False,0.)]
    candidates+=[(r,p,a,m) for r,p in [(700,SPACING),(900,SPACING),(1100,SPACING),(900,3.75),(700,3.75)] for a in [False,True] for m in [0.,.65]]
    return [simulate(i,(f,d,h,r,p),act,a,m,lag) for act,(r,p,a,m) in enumerate(candidates)]
def softmax(X,W):
    z=X@W
    y=np.exp(z-z.max(1,keepdims=True))
    return y/y.sum(1,keepdims=True)
def train(df):
    # One-step contextual PPO. No test scores in gradient, whitening or action selection
    # except the hard infeasibility screen at execution time.
    obs=df[df.action==0]
    train=obs.train.to_numpy()==1
    X=np.column_stack((np.log(obs.crop_m2),obs.bund_area_pct,obs.height,obs.kg_mu,obs.fertilizer=='compound'))
    mean=X[train].mean(0);sd=np.maximum(1e-6,X[train].std(0))
    X=np.c_[np.ones(len(X)),(X-mean)/sd]
    n=int(df.action.max())
    rewards=-df[df.action!=0].cost.to_numpy().reshape(-1,n)
    valid=df[df.action!=0].safe.to_numpy().reshape(-1,n)>0
    if not valid.any(1).all():
        raise RuntimeError('No feasible policy for a scene. Reject dispatch.')
    R=np.where(valid[train],rewards[train],-500.)
    R=(R-R.mean(1,keepdims=True))/(R.std(1,keepdims=True)+1e-5)
    T=X[train]
    ff=np.argmax(R.mean(0))
    W=np.zeros((T.shape[1],n));V=np.zeros(T.shape[1])
    rng=np.random.default_rng(1230);history=[]
    for epoch in range(180):
        ix=rng.integers(len(T),size=512);S=T[ix]
        prob=softmax(S,W)
        a=(rng.random((len(ix),1))>np.cumsum(prob,1)).sum(1)
        old=prob[np.arange(len(ix)),a]
        rew=R[ix,a]
        adv=rew-S@V
        adv=(adv-adv.mean())/(adv.std()+1e-6)
        for _ in range(6):
            curr=softmax(S,W)
            ratio=curr[np.arange(len(ix)),a]/old
            grad=adv*ratio*np.where(adv>0,ratio<=1.2,ratio>=.8)
            W+=.095*S.T@((np.eye(n)[a]-curr)*grad[:,None])/len(ix)
            V+=.07*S.T@(rew-S@V)/len(ix)
        history.append(dict(epoch=epoch,train_reward=rew.mean(),train_expected=(softmax(T,W)*R).sum(1).mean()))
    np.savez(OUT/'ppo.npz',actor=W,critic=V,ff_action=ff+1,mean=mean,sd=sd,ff_score=R.mean(0))
    pd.DataFrame(history).to_csv(OUT/'training.csv',index=False)
    policies=[]
    for name,score in [('base',None),('feedforward',np.tile(R.mean(0),(len(X),1))),('ppo',softmax(X,W))]:
        j=np.zeros(len(X),int) if score is None else np.argmax(np.where(valid,score,-np.inf),1)+1
        p=df.iloc[np.arange(len(X))*(n+1)+j].copy()
        p['policy']=name;p['shielded']=0 if score is None else (j!=np.argmax(score,1)+1).astype(int)
        policies.append(p)
    total=pd.concat(policies,ignore_index=True)
    total.to_csv(OUT/'results.csv',index=False)
    detail=total[['scene','train','policy','fertilizer','kg_mu','height','cost']].copy()
    detail['outside']=total.waste_pct
    detail['under']=.95*total.under50_pct
    detail['uneven']=50*total.cv
    detail['dose_deviation']=75*abs(1-total.mean_ratio)
    detail['over']=2*total.over150_pct
    detail['command_duration']=1500*total.cmd_s/total.crop_m2
    assert np.allclose(detail.iloc[:,-6:].sum(axis=1),total.cost)
    detail.to_csv(OUT/'costs.csv',index=False)
    comparisons=[]
    lag=getlag()
    for z in policies[-1].itertuples():
        row=z.fertilizer,z.kg_mu,z.height,z.rpm,z.pitch_m
        ref=simulate(z.scene,row,z.action,z.along,z.margin_m,lag,retime=True)
        assert abs(ref['kg']-z.kg)<1e-8
        comparisons.append({**{k:ref[k] for k in ['scene','train','fertilizer','kg_mu','height','rpm','action','kg']},
            **{f'{k}_no_shift':ref[k] for k in ['waste_pct','under50_pct','over150_pct','mean_ratio']},
            **{f'{k}_ppo_minus_no_shift':getattr(z,k)-ref[k] for k in ['waste_pct','under50_pct','over150_pct','mean_ratio']}})
    pd.DataFrame(comparisons).to_csv(OUT/'matched.csv',index=False)
    print(pd.concat(policies).groupby(['policy','train'])[['waste_pct','under50_pct','over150_pct','mean_ratio','cv','safe','cost']].mean().to_string())
def main():
    global KERNELS
    OUT.mkdir(exist_ok=True)
    parser=argparse.ArgumentParser();parser.add_argument('--width-only',action='store_true')
    width_only=parser.parse_args().width_only
    lag=None if width_only else getlag()
    rows=list(product(CFG['materials'],CFG['dose_kg_mu'],CFG['height_m'],CFG['rpm'],[SPACING,3.75]))
    rows=[z for z in rows if z[4]==SPACING or z[3] in (700,900)]
    for i in IDS:field(i)
    jobs=list(product(IDS,CFG['materials'],CFG['dose_kg_mu'],CFG['height_m'],[lag]))
    with ProcessPoolExecutor(N_WORKERS,mp_context=get_context('fork')) as ex:
        KERNELS=dict(ex.map(width,rows))
    widths=pd.DataFrame([v[0] for k,v in KERNELS.items() if k[-1]==SPACING])
    widths.to_csv(OUT/'width.csv',index=False)
    print('widths',len(widths),flush=True)
    if width_only:return
    with ProcessPoolExecutor(N_WORKERS,mp_context=get_context('fork')) as ex:
        data=[]
        for i,batch in enumerate(ex.map(cases,jobs)):
            data.extend(batch)
            if (i+1)%15==0:print('simulated',i+1,'/',len(jobs),flush=True)
    df=pd.DataFrame(data)
    df.to_csv(OUT/'candidates.csv',index=False)
    print(df.groupby('action')[['safe','cost']].mean().to_string())
    train(df)
    gallery=pd.read_csv(OUT/'results.csv').query("scene==9 and fertilizer=='compound'")
    layers={}
    for z in gallery.itertuples():
        m,v,src=simulate(z.scene,(z.fertilizer,z.kg_mu,z.height,z.rpm,z.pitch_m),z.action,z.along,z.margin_m,lag,save=True)
        assert abs(v[m==1].mean()-z.mean_ratio)<1e-9
        layers['mask']=m
        key=f'{z.policy}_{z.kg_mu}_{z.height:g}'
        layers['dose_'+key]=v.astype('f4')
        layers['src_'+key]=src.astype('f4')
    np.savez_compressed(OUT/'S09.npz',**layers)
    hashes={str(x.relative_to(ROOT.parent)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [BANK,ROOT/'physics.json',HERE/'kernel.py',HERE/'flight.cpp']+([LAGPATH] if LAGPATH.exists() else [])+[field(i)[1] for i in IDS]}
    (OUT/'inputs.json').write_text(json.dumps(dict(lag=lag,preview=PRE,hashes=hashes),indent=2))
if __name__=='__main__':main()
