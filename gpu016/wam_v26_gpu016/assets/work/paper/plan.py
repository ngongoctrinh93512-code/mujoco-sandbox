"""Fixed-panel flight variant. Freeze a proposal BEFORE any new MuJoCo calls.

OpenVLA is a frozen terrain/route encoder. GRU predictions come from two
historical prefixes per site, not stochastic video samples. The empirical
design is a proposal only. Strict evidence can separately recommend abstention.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import heads
import solver

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'gpu'), str(ROOT/'round2/e2')]
import state_bench
import run_e2

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def normalize(a):
    dims = tuple(range(a.ndim - 1))
    m = a.mean(dims)
    s = a.std(dims)
    s[s < 1e-5] = 1.
    return (a-m)/s, m, s

def inputs():
    sites, x, history, _ = state_bench.data()
    n = len(sites)
    s2, soc, labels = run_e2.load()
    if sites != s2:
        raise ValueError('site order')
    state = np.load(ROOT/'gpu/out/state.npz', allow_pickle=False)
    vla = np.load(ROOT/'gpu/out/language_gpu.npz', allow_pickle=False)
    assert sites == state['sites'].tolist() and vla['offsets'].tolist() == run_e2.OFF
    emb = vla['features'][[vla['sites'].tolist().index(s) for s in sites]].astype(float)
    # Fixed-panel PCA, using no outcomes. New sites require a separate split and refit.
    cen = emb.mean((0,1))
    _, _, rot = np.linalg.svd((emb-cen).reshape(3*n,-1), full_matrices=False)
    proj = (emb-cen) @ rot[:8].T
    raw = np.concatenate([x.reshape(n,2,3,-1)[:,0], history.reshape(n,2,3,6,8).mean(1)[:,:,-1],proj], -1)
    x, xm, xs = normalize(raw)
    y, ym, ys = normalize(state['gpu'].astype(float).transpose(0,2,1,3,4).reshape(n,3,2,20))
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return sites, soc, labels, x, y, dict(xm=xm,xs=xs,ym=ym,ys=ys,center=cen,rot=rot[:8],x=x,predicted=y)

def summarize(res):
    return {k:v for k,v in res.items() if not isinstance(v,np.ndarray)}

def main(out):
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    if (out/'frozen.npz').exists() or (out/'audit.jsonl').exists():
        raise FileExistsError('use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(29125)
    rng = np.random.default_rng(29125)
    dev = 'cuda:0'
    sites,soc,labels,xarr,yarr,pre = inputs()
    n,m,d = xarr.shape
    mask = np.ones((n,m),bool)
    pi0 = np.tile(run_e2.P0,(n,1))
    mu = np.full(n,1/n)
    train = np.stack([labels(1501),labels(1502)])
    cal = labels(1503)
    T, keys = solver.dictionary(mask)
    M, _ = solver.dictionary(mask, swaps=False, pairs=[(1,0),(2,0)])
    q = M.shape[0]
    x,y = [torch.tensor(z,dtype=torch.float32,device=dev) for z in [xarr,yarr]]
    ret = heads.ReturnHead(d,20).to(dev)
    direct = heads.DirectCritic(d,20).to(dev)
    print('GPU',torch.cuda.get_device_name(0),'sites',n,'atoms',len(keys),flush=True)
    l0 = heads.fit_return(direct,x,train.mean(0),epochs=80)
    l1 = heads.fit_return(ret,x,train.mean(0),future=y,epochs=80)
    idx = rng.integers(q,size=(128,2))
    empirical = np.stack([M@z.ravel() for z in train])
    design = dict(M=M.toarray().reshape(q,n,m),v=np.full(q,.1/n),p=np.full(q,1/q),indices=idx,
                  z=empirical[rng.integers(2,size=idx.shape),idx])
    l2 = heads.fit_return(ret,x,train.mean(0),future=y,epochs=30,lr=.001,design=design,lambda_var=25.)
    def checkpoint(name,model,*args):
        p = out/(name+'.pt')
        heads.save_head(model,p)
        with torch.no_grad():
            pred = heads.load_head(p,dev)(*args)
            torch.testing.assert_close(pred,model(*args))
            return pred.cpu().numpy().astype(float)
    direct_q = checkpoint('direct',direct,x)
    future_q = checkpoint('return',ret,x,y)
    b = T@future_q.ravel()
    h = M@cal.ravel()
    s = np.sqrt(np.mean([(T@z.ravel()-b)**2 for z in train],axis=0)+.01)
    N, delta, omega, tau = 128, .05, .45, .2
    strict = solver.solve(pi0,mu,M,h,run_e2.STRICT,T,b,None,N,delta,omega,tau)
    proposal = solver.solve(pi0,mu,M,h,.25,T,b,s,N,delta,omega,tau)
    print('strict',summarize(strict),'empirical',summarize(proposal),flush=True)
    if proposal['abstain']:
        raise RuntimeError('no empirical proposal, baseline retained')
    sel = heads.Selector(d,m).to(dev)
    ls = heads.fit_selector(sel,x,proposal['pi'],mask,epochs=300,lr=.008,mu=mu)
    pi = checkpoint('selector',sel,x,mask)
    pi /= pi.sum(1,keepdims=True)
    fit = solver.rebuild(pi,pi0,mu,T,b,s,N,delta,omega,M,h,.25,tau)
    if fit['abstain']:
        raise RuntimeError('fitted policy failed proposal screening, baseline retained')
    draw_seed = 12307231
    indices = solver.sample(fit['p'],N,draw_seed)
    seeds = np.random.default_rng(923451760).integers(2000000,1800000000,size=N)
    assert len(set(seeds)) == N
    count = sum(2 if keys[k][1]<0 else 4 for k in indices)
    np.savez(out/'features.npz',**pre,sites=sites,offsets=run_e2.OFF,mask=mask,
             direct=direct_q,future=future_q,teacher=proposal['pi'])
    frozen = out/'frozen.npz'
    np.savez(frozen,sites=sites,offsets=run_e2.OFF,soc=soc,keys=keys,pi=fit['pi'],pi0=pi0,mu=mu,
             D=fit['D'],b=b,v=fit['v'],p=fit['p'],indices=indices,seeds=seeds,delta=delta,draw_seed=draw_seed)
    meta = dict(device=torch.cuda.get_device_name(0),scope='fixed 19 sites, constructed low SOC, binary completion and safety; no net profit or unseen terrain claim',
                models='OpenVLA terrain embedding, cached GPU state predictions, trained heads; no OpenWAM video weights',
                development='1501,1502 training; 1503 heuristic proposal; 0.25 radius and residual moments lack coverage guarantee',
                strict=summarize(strict),proposal=summarize(proposal),distilled=summarize(fit),
                losses=dict(direct=l0[-1],future=l1[-1],variance_regularized=l2[-1],selector_kl=ls[-1]),
                delta=delta,omega=omega,tau=tau,draws=N,branches=count,swap_draws=(count-2*N)//2,
                acceptance='one fresh one-sided empirical Bernstein audit, default pi0 until passed; simulator only',
                sha256={p.name:sha(p) for p in [frozen,out/'features.npz',*out.glob('*.pt'),Path(__file__),
                       ROOT/'gpu/out/state.npz',ROOT/'gpu/out/language_gpu.npz',ROOT/'results/edge.jsonl']})
    (out/'plan.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('locked',meta['sha256']['frozen.npz'],count,'branches',meta['losses'],flush=True)

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('/out/flight'))
    main(ap.parse_args().out)
