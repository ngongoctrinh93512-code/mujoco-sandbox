import os,subprocess,json,time,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
N_WORKERS=int(os.environ.get('N_WORKERS','10'))
assert 1<=N_WORKERS<=10
d=Path('runs');d.mkdir()
def work(item):
    tag,(rid,n,*conf)=item
    while os.getloadavg()[0]>40 and float(Path('/proc/pressure/cpu').read_text().split()[1][6:])>=1:time.sleep(15)
    print('RUN',tag,time.ctime(),flush=True)
    with (d/(tag+'.log')).open('xb') as f:
        proc=subprocess.run([sys.executable,'-Bu','test_fix.py',rid,'keep','--archive','--orders',str(n),'--out','runs/'+tag],env=dict(os.environ,TEST74=json.dumps(conf)),stdout=f,stderr=subprocess.STDOUT)
    print('EXIT',tag,proc.returncode,time.ctime(),flush=True)
    return proc.returncode
with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
    codes=list(pool.map(work,json.loads(Path('jobs.json').read_text()).items()))
assert not any(codes)
print('DONE',len(codes),flush=True)
