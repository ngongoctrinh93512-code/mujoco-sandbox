"""Shared evaluation for motion-conditioned predictions. No raw geolocation features.
Run the sensor controls before and after receiving the queued 5B/M1 embeddings.
"""
import numpy as np
from scipy.linalg import cho_solve,cho_factor
from pathlib import Path
import json,hashlib,sys,os
from cmdp_forward5 import baseline,inputs,k
from cmdp_report import csvwrite
from cmdp_motion9 import decode
D=Path('cmdp_stack9');S=Path('cmdp_collect9')
H=(3,5,8)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(use_gpu):
    z=dict(np.load(S/'data.npz'))
    targets=dict(np.load(S/'labels.npz'))
    assert all(np.array_equal(z[k],targets[k]) for k in ('t','group'))
    root=D/'host' if (D/'host').is_dir() else D
    for row in (root/'stream.sha256').read_text().splitlines():
        h,path=row.split()
        p=Path(path)
        if p.name in ('lookup.npz','queries.npz'):p=root/p.name
        assert sha(p)==h,p
    acts=dict(np.load(root/'queries.npz'))
    lookup=dict(np.load(root/'lookup.npz'))
    emb={}
    if use_gpu:
        for name,path in [('command',S/'data.npz'),('motion',root/'queries.npz')]:
            v=dict(np.load(D/(name+'_features.npz')))
            assert v['inputs']==sha(path)
            n=len(z['t']) if name=='command' else len(acts['ego'])
            for label in ('y','m1'):
                assert v[label].shape==(n,256) and np.isfinite(v[label]).all()
            emb[name]=v
    return z,targets,lookup,acts,emb
def forecast(x,tr,dst,base,y):
    def rows(ix):return tuple(a[ix] if a is not None else None for a in x)
    t=rows(tr);u=rows(dst)
    res=y[tr]-base[tr]
    center=res.mean(0)
    coef=cho_solve(cho_factor(k(t,t)+.08*np.eye(len(res))),res-center)
    p=base[dst]+k(u,t)@coef+center
    p[:,:3]=np.minimum.accumulate(np.minimum(p[:,:3],30.),1)
    for j in range(3,12,3):p[:,j:j+3]=np.maximum.accumulate(np.maximum(p[:,j:j+3],0.),1)
    return p
def run(use_gpu):
    z,targets,lookup,acts,emb=data(use_gpu)
    y=np.column_stack([np.minimum(targets['clearance'],30),targets['wh'],targets['canopy'],targets['swing']])
    floors=[];preds={}
    for held in np.unique(lookup['fold']):
        pick=lookup['fold']==held;idx=lookup['idx'][pick];j=lookup['inverse'][pick]
        assert np.array_equal(lookup['original'][j],idx)
        assert len(set(idx))==len(idx)
        fold=z['k'][idx];site=z['site'][idx]
        split='pack' if held=='pack' else 'route'
        if split=='route':assert not np.any((site==held)&(fold<3)) and np.all(site[fold>=3]==held)
        e=z['ego'][idx].astype(float);a=z['previous'][idx].astype(float);p=z['power_kw'][idx]
        b=baseline(e,a,p)
        b=np.column_stack([b,np.repeat(e[:,10:11]*25,3,axis=1)])
        tokens=decode(acts['motion'][j].astype(float))
        # Sampled five-column kinematics. Changes in coarse relative height,
        # measured-velocity lead and projected displacement are common to both WAMs.
        u=tokens[:,[5,9,15],:]
        extra=np.column_stack([(u[:,:,4]-e[:,7:8]*40)/10,u[:,:,0]/60,
                               (u[:,:,2]-e[:,4:5]*15)/5,u[:,:,3]/4])
        raw=inputs(e,a,p,None)[0]
        cond=np.column_stack([raw,extra])
        designs={'command_sensor':(raw,None),'motion_sensor':(cond,None)}
        for tag,v in emb.items():
            for label,col in [('5B','y'),('M1','m1')]:
                features=v[col][idx if tag=='command' else j].astype(float)
                visual=features/np.maximum(1e-6,np.linalg.norm(features,axis=1,keepdims=True))
                designs[tag+'_'+label]=(raw if tag=='command' else cond,visual)
                # Isolate the embedding from the shared kinematic feature change.
                designs[tag+'_cross_'+label]=(cond if tag=='command' else raw,visual)
        for loaded in (0,1):
            sub=e[:,2]==loaded
            tr=sub&(fold<2);cal=sub&(fold==2);te=sub&(fold>=3);dst=te|cal
            masked=y[idx].copy()
            masked[~tr]=np.nan
            assert not set(z['group'][idx][tr])&set(z['group'][idx][dst])
            for name,x in designs.items():
                q=forecast(x,tr,dst,b,masked)
                assert np.isfinite(q).all()
                # Single adverse direction per target, one simultaneous offset over
                # the three horizons from each calibration pack's maximum miss.
                signs=np.repeat([1,-1,-1,-1],3)
                scores=(q[cal[dst]]-y[idx[cal]])*signs
                off=np.maximum(0,scores.reshape(-1,4,3).max((0,2)))
                point=q[te[dst]]
                bound=point-signs*np.repeat(off,3)
                key=(split,name)
                if key not in preds:preds[key]=np.full((len(y),24),np.nan)
                assert np.isnan(preds[key][idx[te]]).all()
                preds[key][idx[te]]=np.column_stack([point,bound])
                floors.append(dict(split=split,held=held,model=name,loaded=loaded,n_train=tr.sum(),
                    n_cal=cal.sum(),n_test=te.sum(),gap=off[0],wh=off[1],obstacle=off[2],swing=off[3]))
    # Only now compare with assessment labels.
    scores=[];detail=[]
    for (split,mode),obs in sorted(preds.items()):
        assert np.array_equal(np.isfinite(obs).all(1),z['k']>=3)
        for group in ['pooled',*sorted(set(z['site']))]:
            mask=(z['k']>=3)&((group=='pooled')|(z['site']==group))
            for i,key in enumerate(['gap','wh','obstacle','swing']):
                m=mask&(z['ego'][:,2]==1) if key=='swing' else mask
                for h,seconds in enumerate(H):
                    j=3*i+h
                    error=obs[m,j]-y[m,j];adverse=(obs[m,j+12]-y[m,j])*(1 if i==0 else -1)
                    scores.append(dict(split=split,site=group,model=mode,target=key,sec=seconds,n=int(m.sum()),
                         mae=np.abs(error).mean(),p95=np.quantile(abs(error),.95),coverage=(adverse<=1e-7).mean(),
                         worst_shortfall=max(0,adverse.max()),avg_width=np.abs(obs[m,j+12]-obs[m,j]).mean()))
        for g in np.unique(z['group'][z['k']>=3]):
            mask=z['group']==g
            detail.append(dict(split=split,model=mode,group=g,n=mask.sum(),gap=np.abs(obs[mask,2]-y[mask,2]).mean(),
                wh=np.abs(obs[mask,5]-y[mask,5]).mean(),obstacle=np.abs(obs[mask,8]-y[mask,8]).mean(),
                unsafe_labels=int((y[mask,2]<3).sum()),alert=int((obs[mask,14]<3).sum()),
                missed=int(((obs[mask,14]>=3)&(y[mask,2]<3)).sum())))
    for r in scores:
        if r['sec']==8 and r['site']=='pooled' and r['split']=='route':
            print(r['model'],r['target'],round(r['mae'],3),round(r['coverage'],3),flush=True)
    for name,rows in [('metrics',scores),('offsets',floors),('detail',detail)]:
        csvwrite(D/(('all_' if use_gpu else 'cpu_')+name+'.csv'),rows)
if __name__=='__main__':
    assert sys.argv[1:] in (['cpu'],['all'])
    run(sys.argv[1]=='all')
