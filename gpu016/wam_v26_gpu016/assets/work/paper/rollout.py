"""Collect only the pre-drawn MuJoCo branches. Run in zhushan_env with -B."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['GDAL_PAM_ENABLED']='NO'
import argparse,fcntl,hashlib,json,math,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DEFAULT=HERE/'out/flight/frozen.npz'
SIM='23508ff68bcfb83675a01fd6cc273e5e5e480c626afc2f3d38b833233fef03cd'
sys.path.insert(0,str(ROOT/'round2/e4'))
sys.path.insert(0,str(ROOT/'flight'))


def require(cond,message):
    if not cond:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_plan(f):
    sites=list(map(str,f['sites']))
    n=len(sites)
    require(n and len(set(sites))==n and all(Path(s).name==s and s not in ('','.','..')
                                             for s in sites),'invalid site list')
    require(f['offsets'].tolist()==[0,-30,30],'offset order')
    soc=f['soc']
    require(soc.shape==(n,) and np.all((soc>0)&(soc<=100)),'SOC shape/range')
    pairs=[(1,0),(2,0),(2,1)]
    keys=[(i,-1,a,b) for i in range(n) for a,b in pairs]
    keys.extend((i,h,a,b) for i in range(n) for h in range(i+1,n) for a,b in pairs)
    require(np.array_equal(f['keys'],keys),'unexpected atom order')
    idx,sd=f['indices'],f['seeds']
    p,v=f['p'],f['v']
    require(idx.ndim==1 and sd.shape==idx.shape and len(idx)>=2 and
            idx.dtype.kind in 'iu' and sd.dtype.kind in 'iu','indices or seeds')
    require(np.all((idx>=0)&(idx<len(keys))) and len(set(sd))==len(sd) and np.all(sd>=0),
            'bad atom range or repeated group seed')
    require(p.shape==v.shape==(len(keys),) and np.all(p>=0) and abs(p.sum()-1)<1e-9 and
            np.isfinite(v).all() and np.any(v!=0) and np.all(p[v!=0]>0) and np.all(p[idx]>0),
            'inactive draw or abstention')
    if 'draw_seed' in f:
        replay=np.random.default_rng(int(f['draw_seed'].item())).choice(len(p),size=len(idx),p=p/p.sum())
        require(np.array_equal(replay,idx),'sampling replay mismatch')
    t=f['pi'].shape
    require(t==(n,3) and f['mu'].shape==(n,) and f['D'].size==n*3 and
            f['pi0'].shape in ((3,),(n,3),(1,3)),'policy shape')
    pi0=np.broadcast_to(f['pi0'],t)
    require(np.all(pi0>0) and np.all(f['pi']>=0) and np.all(f['mu']>0) and
            abs(f['mu'].sum()-1)<2e-7 and all(np.max(abs(x.sum(1)-1))<2e-7
            for x in (pi0,f['pi'])),'invalid probabilities')
    reconstructed=np.zeros(t)
    for (i,h,a,b),val in zip(keys,v):
        reconstructed[i,a]+=val
        reconstructed[i,b]-=val
        if h>=0:
            reconstructed[h,a]-=val
            reconstructed[h,b]+=val
    require(np.max(abs(reconstructed-f['D'].reshape(t)))<1e-8 and
            np.max(abs(reconstructed-(f['pi']-pi0)*f['mu'][:,None]))<1e-8,
            'policy change reconstruction')
    require(f['b'].shape==p.shape and np.isfinite(f['b']).all() and
            0<float(f['delta'].item())<1,'invalid centers or risk')
    plan=[]
    for group,(k,seed) in enumerate(zip(idx,sd)):
        i,h,a,b=keys[k]
        cells=[(i,a,1),(i,b,-1)]
        if h>=0:
            cells.extend([(h,a,-1),(h,b,1)])
        for j,c,sign in cells:
            plan.append(dict(row=len(plan),group=group,atom=int(k),sign=sign,
                             site=sites[j],seed=int(seed),offset=int(f['offsets'][c]),
                             initial_pct=float(soc[j])))
    return plan


def locked(path):
    digest=sha(path)
    with np.load(path,allow_pickle=False) as blob:
        f={k:blob[k] for k in ('sites','offsets','soc','keys','pi','pi0','mu','D','b',
                               'v','p','indices','seeds','delta','draw_seed') if k in blob}
    require(sha(path)==digest,'freeze changed during load')
    plan=make_plan(f)
    deps=['paper/rollout.py','paper/solver.py','flight/compare.py','flight/zhushan_branch.py',
          'round2/e4/branches.py']
    head=dict(format='swap-audit-v1',frozen_sha256=digest,sim_sha256=SIM,
              source_sha256={s:sha(ROOT/s) for s in deps},groups=len(f['indices']),n=len(plan))
    return f,plan,head


def line(row):
    return (json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def replay(fp,plan,head,repair=False):
    """Replay a strict prefix. Only an unterminated final write may be discarded."""
    fp.seek(0)
    digest=hashlib.sha256()
    rec=[]
    sealed=False
    while True:
        pos=fp.tell()
        raw=fp.readline()
        if not raw:
            break
        if not raw.endswith(b'\n'):
            require(repair and not sealed,'truncated audit')
            fp.seek(pos)
            fp.truncate()
            break
        row=json.loads(raw)
        require(not sealed,'data after end of audit')
        if not pos:
            require(row==head,'header mismatch, changed frozen inputs or sources')
        elif len(rec)==len(plan):
            require(row=={'complete_sha256':digest.hexdigest()},'audit checksum mismatch')
            sealed=True
            continue
        else:
            want=plan[len(rec)]
            require(all(row[k]==x for k,x in want.items()),'wrong branch order, group or seed')
            saved=row.pop('sha256')
            require(hashlib.sha256(line(row)).hexdigest()==saved,'branch checksum mismatch')
            rec.append(row)
        digest.update(raw)
    if not repair:
        require(sealed and len(rec)==len(plan),'incomplete audit, resume rollout')
    return rec,digest,sealed


def run_one(row):
    from branches import job
    args=tuple(row[k] for k in ('group','site','seed','offset','initial_pct'))
    r=job(args)
    require(all(r[k]==row[k] for k in ('group','site','seed','offset','initial_pct')),
            'unexpected simulator output')
    keys=['success','safety_passed','safety_violations','failure_reason','n_laps_completed',
          'min_canopy_clearance_m','has_real_chm','n_violations','inject','ts','elapsed',
          'total_flight_s','total_energy_Wh']
    value=dict(row,lap=bool(r['lap']),**{k:r[k] for k in keys})
    require(value['has_real_chm'] and value['inject'] is not None and
            abs(value['ts']-.002)<1.e-9,'unexpected simulator configuration')
    return json.loads(json.dumps(value,default=float,allow_nan=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=20)
    ap.add_argument('--frozen',type=Path,default=DEFAULT)
    args=ap.parse_args()
    require(args.workers>0,'workers must be positive')
    require(sha(Path('env_gym.py'))==SIM,'run from the pinned zhushan_env root')
    f,plan,head=locked(args.frozen)
    start=time.monotonic()
    path=args.frozen.with_name('audit.jsonl')
    with path.open('a+b') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rec,digest,sealed=replay(fp,plan,head,repair=True)
        print('locked',head['frozen_sha256'],'resume',len(rec),'of',len(plan),flush=True)
        if sealed:
            return
        def append(row):
            raw=line(row)
            fp.write(raw)
            fp.flush()
            os.fsync(fp.fileno())
            digest.update(raw)
        if not fp.tell():
            append(head)
        if len(rec)<len(plan):
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for count,row in enumerate(pool.map(run_one,plan[len(rec):]),len(rec)+1):
                    row['sha256']=hashlib.sha256(line(row)).hexdigest()
                    append(row)
                    if count%10==0 or count==len(plan):
                        print('saved',count,'of',len(plan),'wall_s',round(time.monotonic()-start,2),flush=True)
        require(locked(args.frozen)[2]==head and sha(Path('env_gym.py'))==SIM,
                'source or freeze changed during rollout')
        append(dict(complete_sha256=digest.hexdigest()))
    print('complete',sha(path),flush=True)


if __name__=='__main__':
    main()
