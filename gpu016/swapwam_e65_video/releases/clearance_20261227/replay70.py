"""Read-only archive check. Each simulator runs in a separate process inside a fresh temp directory."""
from pathlib import Path
import hashlib,os,sys,subprocess,csv,json,tempfile,shutil
HERE=Path(__file__).resolve().parent
ROOT=HERE/'runtime'
BASE=Path(os.getenv('BASE66','/data/swapwam_e65_video/releases/mission_20261227/policy')).resolve()
def read(p):return json.loads(p.read_text())
def verify():
    for name,sha in read(ROOT/'sources.json').items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=sha:raise RuntimeError(name)
def replay(arm,rid):
    if arm not in ('guided','strict','paced','align','gentle','timed','damped','speed'):raise ValueError('arm')
    src=ROOT/arm
    n=read(src/'jobs.json')[rid]
    records=list(csv.DictReader((HERE/('speed_cases.csv' if arm=='speed' else 'short_sorties.csv' if arm in ('timed','damped') else 'align_cases.csv' if arm in ('align','gentle') else 'sorties.csv')).open()))
    ref,=[r for r in records if r['arm']==arm and r['rid']==rid]
    if int(ref['orders'])!=n:raise ValueError('manifest')
    with tempfile.TemporaryDirectory(prefix='e70_replay_') as folder:
        d=Path(folder)
        for p in src.iterdir():shutil.copyfile(p,d/p.name)
        for sub in ['static','cases']:(d/sub).symlink_to(BASE/sub)
        (d/'scenario').symlink_to(ROOT/'scenario')
        env=dict(os.environ,STAND='1.9',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,'-Bu','test_fix.py',rid,'keep','--archive','--orders',str(n)],cwd=d,check=True,env=env)
        rec=read(d/'bench'/(rid+'_archive_keep')/'result.json')
        m=rec['metrics']
        if m['failure']!=ref['reason'] or m['delivered']!=int(ref['delivered']):raise ValueError('outcome')
        for name in ['seconds','wh','kg']:
            if abs(m[name]-float(ref[name]))>1e-5:raise ValueError(name)
        print('reproduced',arm,rid,n,'orders',m['delivered'],'delivered')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('disable -O')
    verify()
    if sys.argv[1:]==['check']:print('E66 references match')
    else:replay(*sys.argv[1:])

