"""Retrospective feature ablation. Does not read any new audit samples.

Compare fixed-width, equally trained readouts using progressively more
predicted state information. Test records were used in earlier research, so
this is exploratory and cannot select or certify a new policy.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
import heads
from plan import ROOT, run_e2, sha
sys.path.insert(0,str(ROOT/'flight'))
from compare import ok

def variants(f):
    pred=f['predicted']
    raw=pred*f['ys']+f['ym']
    partial={}
    for name in ('no_future','energy_order','terminal_energy','final_state','trajectory'):
        z=np.zeros_like(pred)
        if name=='energy_order':
            z[..., -1]=(raw[..., -1]<raw[:,0:1,:, -1]).astype(float)
        if name=='terminal_energy': z[..., -1:]=pred[..., -1:]
        if name=='final_state': z[..., -5:]=pred[..., -5:]
        if name=='trajectory': z=pred.copy()
        partial[name]=z
    return partial

def main():
    root=Path('/out/flight')
    train=root/'features.npz'
    freeze=json.loads((root/'plan.json').read_text())
    assert sha(train)==freeze['sha256']['features.npz']
    assert torch.cuda.is_available()
    dev='cuda:0'
    f=np.load(train,allow_pickle=False)
    sites,_,labels=run_e2.load()
    assert f['sites'].tolist()==sites and f['offsets'].tolist()==run_e2.OFF
    x=torch.tensor(f['x'],device=dev,dtype=torch.float32)
    t=(labels(1501)+labels(1502))/2
    test=ROOT/'round2/e4/test.jsonl'
    rows=[json.loads(r) for r in test.read_text().splitlines()[1:]]
    scores={(r['site'],r['seed'],r['offset']):int(ok(r)) for r in rows}
    assert len(rows)==len(scores)==114
    truth=np.array([[[scores[s,65000+100*j+i,a] for a in run_e2.OFF] for i,s in enumerate(sites)] for j in range(2)])
    report=dict(scope='exploratory re-analysis of earlier site-matched test data, no new audit data',
                label='binary completion + no violation + minimum canopy clearance >= 3 m',
                test_sha=sha(test),feature_sha=sha(train),device=torch.cuda.get_device_name(0),
                common='frozen OpenVLA PCA + site/history/route inputs, identical trainable parameter count, 80 epochs BCE',
                histories='two prerecorded input prefixes per site, each with its own forecast; same across conditions',
                trials=int(np.prod(truth.shape[:2])),both_seeds_same_sites=True,feasible=int(truth.max(-1).sum()),
                straight=int(truth[...,0].sum()),models={})
    for name,z in variants(f).items():
        future=torch.tensor(z,dtype=torch.float32,device=dev)
        stats=[]
        for seed in range(500,505):
            torch.manual_seed(seed)
            model=heads.ReturnHead(x.shape[-1],20).to(dev)
            heads.fit_return(model,x,t,future=future,epochs=80)
            with torch.no_grad():
                pr=model(x,future).cpu().numpy()
            ix=pr.argmax(-1)
            stats.append(dict(seed=seed,success=int(truth[:,np.arange(len(sites)),ix].sum()),
                              brier=float(((truth-pr)**2).mean()),
                              changes_vs_straight=int(np.count_nonzero(ix))))
        report['models'][name]=dict(repeats=stats,mean_success=float(np.mean([s['success'] for s in stats])),
                                     mean_brier=float(np.mean([s['brier'] for s in stats])))
        print(name,report['models'][name]['mean_success'],report['models'][name]['mean_brier'],flush=True)
    (root/'information.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
