"""Independent matched repeats on later tasks, after training rollouts finish. Never touch the training or shared module."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,time,subprocess,shutil
host=sys.argv[1]
out=Path('recent85')
if not out.exists():
    shutil.copytree('run',out,symlinks=True)
    assert (out/'plan').is_symlink()
    (out/'plan').unlink()
    (out/'plan').symlink_to(Path('../fresh').resolve())
for name in ('recent85','run'):
    p=Path(name)/'drive85.py'
    src=p.read_text().replace("a.update(judge85=judge)","a.update(judge85=judge,world=h.env.world79,ref_A=h.env.za,heavy=h.env.e.heavy70)")
    (p.parent/'verify85.py').write_text(src)
rows=json.load(open('../choices.json'))
def one(v):
    i,name,policy,package,folder=v
    if (Path(folder)/(i+'_'+name+'.json')).exists():return 0
    return subprocess.call([sys.executable,'-Bu',package+'/verify85.py',i,name,policy,folder])
if len(sys.argv)==2:
    items=[(r['case'],k,'00','run' if k=='keep' else 'recent85','control') for r in rows if r['host']==int(host) for k in ('keep','latest')]
    assert len(items)==18
    while 'rollouts 75 errors 0' not in Path('run85.log').read_text():
        if 'rollouts 75 errors' in Path('run85.log').read_text():sys.exit(1)
        time.sleep(5)
else:
    items=[tuple(v) for v in json.load(open(sys.argv[2])) if v[0] in [r['case'] for r in rows if r['host']==int(host)]]
print('controls',len(items),flush=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:res=list(pool.map(one,items))
print('controls finished',len(res),'errors',sum(bool(v) for v in res),flush=True)
assert not any(res)
