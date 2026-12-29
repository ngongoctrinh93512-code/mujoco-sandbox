"""Read-only route selection on the exact frozen fixed panel. No flight control."""
import argparse
import json
from pathlib import Path
import numpy as np
from rollout import DEFAULT,locked,replay,require,sha

def choose(frozen,site,seed):
    f,plan,head=locked(frozen)
    root=frozen.parent
    summary=json.loads((root/'plan.json').read_text())
    require(sha(frozen)==summary['sha256']['frozen.npz'],'frozen policy changed')
    sites=f['sites'].tolist()
    require(site in sites,'not a validated site in the fixed panel')
    i=sites.index(site)
    status='pending_audit'
    snapshot=root/'audit.json'
    if snapshot.exists():
        from audit_flight import evaluate
        audit=json.loads(snapshot.read_text())
        require(audit['frozen_sha256']==sha(frozen) and audit['audit_sha256']==sha(root/'audit.jsonl'),
                'mismatched audit files')
        with (root/'audit.jsonl').open('rb') as fp:
            rows,_,_=replay(fp,plan,head)
        check=evaluate(f,rows)
        require(check['passed']==audit['passed'] and abs(check['lcb']-audit['lcb'])<1.e-10,'audit replay mismatch')
        status='passed' if check['passed'] else 'retained_baseline'
    use_candidate=status=='passed'
    probs=f['pi' if use_candidate else 'pi0'][i]
    selected=np.random.default_rng(seed).choice(f['offsets'],p=probs)
    return dict(site=site,initial_soc_pct=float(f['soc'][i]),status=status,
                distribution='audited' if use_candidate else 'baseline',offsets_m=f['offsets'].tolist(),
                probabilities=probs.tolist(),draw_seed=seed,simulated_offset_m=int(selected),
                scope='offline single-trip simulation at frozen initial SOC only')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('site')
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--frozen',type=Path,default=DEFAULT)
    args=ap.parse_args()
    print(json.dumps(choose(args.frozen,args.site,args.seed),indent=2))
