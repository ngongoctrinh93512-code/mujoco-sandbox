"""E5 locked predictions. No test outcomes, audit records, or scoring.

python -B e5_heads.py
Reuses plan.inputs() via its frozen features.npz. The only supervision
is the mean binary gate of the historical 1501 and 1502 observations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import heads
from plan import ROOT, run_e2, sha

SEEDS = list(range(500,505))
CHANNELS = ['time','horizontal','altitude','swing','energy']
NOISE_SEED, DRAWS, LEVELS = 652032, 200, (0.5,1,2)


def variants(pred, raw, ys):
    """Retain common 20-wide slots, with a terminal *contrast* for terminal_energy."""
    delta = raw[..., -1] - raw[:,0:1,:, -1]
    for key in ('no_future','energy_order','terminal_energy','final_state','trajectory'):
        y = np.zeros_like(pred)
        if key == 'energy_order':
            y[..., -1] = delta < 0
        elif key == 'terminal_energy':
            y[..., -1] = delta / ys[-1]
        elif key == 'final_state':
            y[..., -5:] = pred[..., -5:]
        elif key == 'trajectory':
            y = pred.copy()
        yield key, y


@torch.no_grad()
def ensemble(models, x, y):
    return torch.stack([m(x,y) for m in models],0).mean(0)


@torch.no_grad()
def noisy_choices(models, x, raw, ym, ys):
    """Common iid disturbances for paired variants, levels and ensemble members."""
    rng = np.random.default_rng(NOISE_SEED)
    n,a,d = x.shape
    xx = x[None].expand(DRAWS,n,a,d).reshape(DRAWS*n,a,d)
    result = {}
    for j,name in enumerate(CHANNELS):
        normal = rng.standard_normal((DRAWS,n,a,2,4))
        result[name] = {}
        for scale in LEVELS:
            pert = np.broadcast_to(raw,(DRAWS,)+raw.shape).copy()
            pert[...,j::5] += normal * (scale * ys[j::5])
            y = torch.as_tensor((pert-ym)/ys, dtype=x.dtype,device=x.device)
            scores = ensemble(models,xx,y.reshape(DRAWS*n,a,2,20)).reshape(DRAWS,n,a)
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite perturbed action scores')
            which = scores.argmax(-1).cpu().numpy()
            freq = (which[...,None] == np.arange(a)).mean(0)
            assert freq.shape == (n,a) and np.allclose(freq.sum(1),1.)
            result[name][str(scale)] = freq.tolist()
    return result


def main(features, out):
    if out.exists():
        raise FileExistsError(f'Already locked: {out}')
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required')
    dev = 'cuda:0'
    rec = json.loads(features.with_name('plan.json').read_text())
    sha_f = sha(features)
    label_path = ROOT/'results'/'edge.jsonl'
    sha_l = sha(label_path)
    if rec['sha256']['features.npz'] != sha_f or rec['sha256']['edge.jsonl'] != sha_l:
        raise ValueError('Cached predictor inputs or development labels changed after plan.py')
    sites, _, get_y = run_e2.load()
    with np.load(features, allow_pickle=False) as f:
        offsets = f['offsets'].tolist()
        assert sites == f['sites'].tolist() and offsets == [0,-30,30]
        assert f['mask'].all()
        xarr, pred, ym, ys = (f[k].astype(float) for k in ('x','predicted','ym','ys'))
    n,a,d = xarr.shape
    assert (n,a) == (19,3) and d > 8 and pred.shape == (n,a,2,20)
    assert ym.shape == ys.shape == (20,) and (ys > 0).all()
    raw = pred*ys + ym
    assert np.isfinite(raw).all() and np.isfinite(xarr).all()
    target = (get_y(1501) + get_y(1502)) / 2
    config = dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
        development_labels=[1501,1502],histories=2,hidden=64,seeds=SEEDS,
        x_dim=d,future_dim=20,epochs=80,lr=.003,optimizer='Adam, full batch BCE',
        choice='average two prefix probabilities, average five heads, argmax in offsets order',
        no_vla='last eight normalized PCA inputs set to zero, other features unchanged',
        energy_order='indicator of lower predicted terminal use relative to straight per history',
        terminal_energy='signed terminal Wh difference versus straight per history divided by ys[-1]',
        channels=CHANNELS,units=['s','lateral m','relative height m','deg','Wh minus available capacity'],
        noise_seed=NOISE_SEED,draws=DRAWS,levels=list(LEVELS),
        noise='One channel across four marks, independent Gaussian draws per site/action/prefix/mark. Same noise across levels, heads and VLA arms. Raw units before normalization.',
        scale='ys from frozen historical predictions, population SD by mark/channel with plan.py low-spread fallback',
        ys=ys.reshape(4,5).tolist(),ym=ym.reshape(4,5).tolist(),
        sha256={'features.npz':sha_f,'edge.jsonl':sha_l,'heads.py':sha(Path(heads.__file__)),'e5_heads.py':sha(Path(__file__))})
    report = dict(sites=sites, offsets=offsets, config=config, models={}, noise={})
    params = set()
    for tag in ('no_vla','vla'):
        x = torch.tensor(xarr,dtype=torch.float32,device=dev)
        if tag == 'no_vla':
            x[..., -8:] = 0.
        for name,z in variants(pred,raw,ys):
            future = torch.tensor(z,dtype=x.dtype,device=dev)
            key = tag+'/'+name
            models, losses = [], []
            for seed in SEEDS:
                torch.manual_seed(seed)
                m = heads.ReturnHead(d,20,hidden=64).to(dev)
                params.add(sum(p.numel() for p in m.parameters()))
                log = heads.fit_return(m,x,target,future=future,epochs=80,lr=.003,seed=seed)
                models.append(m.eval())
                losses.append(log[-1])
            scores = ensemble(models,x,future).cpu().numpy()
            assert scores.shape == (n,a) and ((scores>=0)&(scores<=1)).all()
            choice = scores.argmax(1)
            report['models'][key] = dict(scores=scores.tolist(),choice=choice.tolist(),
                chosen_offset=np.asarray(offsets)[choice].tolist(),train_bce=losses)
            print('fitted',key,'train BCE',float(np.mean(losses)),flush=True)
            if name == 'trajectory':
                report['noise'][key] = noisy_choices(models,x,raw,ym,ys)
    assert len(report['models']) == 10 and len(report['noise']) == 2 and len(params) == 1
    config['parameters_per_head'] = params.pop()
    payload = json.dumps(report,indent=2,allow_nan=False)+'\n'
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as stream:
        stream.write(payload)
    print('locked',out,sha(out),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=Path('/out/flight/features.npz'))
    parser.add_argument('--out', type=Path, default=Path('/out/e5/heads.json'))
    args = parser.parse_args()
    main(args.features,args.out)
