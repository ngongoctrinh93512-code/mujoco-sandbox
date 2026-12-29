"""Score a sealed audit with the frozen solver. Needs NumPy and SciPy, no MuJoCo."""
import sys
sys.dont_write_bytecode=True
import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np
if __package__:
    from .rollout import DEFAULT,locked,replay,require,sha
    from . import solver
else:
    from rollout import DEFAULT,locked,replay,require,sha
    import solver
from compare import ok


def evaluate(f,rows):
    n=len(f['sites'])
    T,keys=solver.dictionary(np.ones((n,3),bool))
    require(np.array_equal(keys,f['keys']),'dictionary mismatch')
    idx=f['indices']
    if 'draw_seed' in f:
        require(np.array_equal(solver.sample(f['p'],len(idx),int(f['draw_seed'].item())),idx),
                'unexpected draws')
    true_D=f['mu'][:,None]*(f['pi']-f['pi0'])
    require(np.max(abs(true_D-f['D'].reshape(n,3)))<1.e-8,'policy does not match D')
    reconstruction=float(np.max(abs(T.T@f['v']-true_D.ravel())))
    require(reconstruction<1e-8,'executable decomposition does not match policy')
    d=np.asarray(abs(T).sum(1)).ravel()/2.
    require(np.all(abs(f['b'])<=d+1e-12),'frozen centers not clipped')
    z=np.empty(len(idx))
    cursor=0
    for i,k in enumerate(idx):
        count=int(2*d[k])
        group=rows[cursor:cursor+count]
        cursor+=count
        require(len(group)==count,'incomplete group')
        atom=np.zeros(n*3)
        z[i]=0
        for row in group:
            require(row['group']==i and row['atom']==k and row['seed']==f['seeds'][i],
                    'atom or branch seed mismatch')
            require(row['has_real_chm'] and row['inject'] is not None and
                    abs(row['ts']-.002)<1.e-9,'unverified branch configuration')
            require(all(math.isfinite(row[x]) for x in ['total_flight_s','total_energy_Wh',
                                                          'elapsed','min_canopy_clearance_m']),
                    'nonfinite simulator output')
            j=list(f['sites']).index(row['site'])
            a=list(f['offsets']).index(row['offset'])
            atom[3*j+a]+=row['sign']
            z[i]+=row['sign']*int(ok(row))
        require(np.array_equal(atom,T[int(k)].toarray().ravel()),'incorrect swap signs')
    require(cursor==len(rows),'unexpected extra observations')
    delta=float(f['delta'].item())
    a=solver.audit(f['v'],f['p'],f['b'],T,idx,z,delta=delta,D=true_D)
    # Only summary statistics. Branch data never enter any training path.
    a.pop('X')
    a.update(delta=delta,decision='accept_proposal' if a['passed'] else 'retain_baseline',
             scope='Single frozen update, conditional simulator gains on the fixed panel only',
             n_branches=len(rows),n_pairs=int((d[idx]==1).sum()),n_swaps=int((d[idx]==2).sum()),
             n_unique_atoms=int(len(set(idx))),n_active_atoms=int(np.count_nonzero(f['v'])),
             n_pass_branches=sum(ok(r) for r in rows),signed_outcomes=dict(Counter(map(int,z))),
             draw_seed_replayed='draw_seed' in f,reconstruction_linf=reconstruction,
             total_flight_s=sum(r['total_flight_s'] for r in rows),
             physics_steps=sum(round(r['total_flight_s']/r['ts']) for r in rows),
             branch_wall_sum_s=sum(r['elapsed'] for r in rows))
    return a


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frozen',type=Path,default=DEFAULT)
    args=ap.parse_args()
    raw=args.frozen.with_name('audit.jsonl')
    dst=raw.with_suffix('.json')
    f,plan,head=locked(args.frozen)
    before=sha(raw)
    with raw.open('rb') as fp:
        rows,_,_=replay(fp,plan,head)
    result=evaluate(f,rows)
    require(before==sha(raw) and head==locked(args.frozen)[2],'audit inputs changed')
    result.update(frozen_sha256=head['frozen_sha256'],audit_sha256=before,
                  sim_sha256=head['sim_sha256'],source_sha256=head['source_sha256'],
                  scorer_sha256=sha(Path(__file__)))
    data=json.dumps(result,indent=2,allow_nan=False,sort_keys=True)+'\n'
    if dst.exists():
        require(dst.read_text()==data,'refusing to overwrite a different audit summary')
    else:
        with dst.open('x') as out:
            out.write(data)
    print(data,flush=True)


if __name__=='__main__':
    main()
