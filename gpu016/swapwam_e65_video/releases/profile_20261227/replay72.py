"""Reproduce one previously evaluated physical mission under the frozen E70 inputs."""
from pathlib import Path
import hashlib,json,os,sys,tempfile,subprocess,shutil,csv
B=Path('/data/swapwam_e65_video/releases/clearance_20261227')
R=Path(__file__).resolve().parent
sys.path.insert(0,str(B))
from replay70 import verify,read,BASE
assert __debug__
def run(tag,rid):
    verify()
    p=B.parent/'motion_20261227'/'runtime'/tag
    if tag not in ('crest','syncz'):raise ValueError(tag)
    ref,=[r for r in csv.DictReader((R/'flights.csv').open()) if r['rid']==rid and r['arm']==tag]
    if ref['over100']!='False':raise ValueError('diagnostic stress record excluded')
    with tempfile.TemporaryDirectory(prefix='e71replay_') as tmp:
        d=Path(tmp)
        for f in p.iterdir():shutil.copyfile(f,d/f.name)
        for sub in ['static','cases']:(d/sub).symlink_to(BASE/sub)
        (d/'scenario').symlink_to(B/'runtime/scenario')
        env=dict(os.environ,STAND='1.9',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,'-Bu','test_fix.py',rid,'keep','--archive','--orders',ref['orders']],cwd=d,check=True,env=env)
        v=read(d/'bench'/(rid+'_archive_keep')/'result.json')['metrics']
        assert v['failure']==ref['reason'] and v['delivered']==int(ref['delivered'])
        assert all(abs(v[k]-float(ref[k]))<1e-5 for k in ['seconds','wh','kg'])
        print('reproduced',tag,rid,ref['orders'],v['delivered'])
if __name__=='__main__':
    if sys.argv[1:]==['check']:verify();print('E66 files matched')
    else:run(*sys.argv[1:])

