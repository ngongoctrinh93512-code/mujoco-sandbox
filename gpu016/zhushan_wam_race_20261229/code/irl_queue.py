"""Resume the locked comparison after existing jobs finish. Linux pidfds avoid polling."""
import os,select,subprocess,sys,time
from pathlib import Path
def wait(label):
    f=Path('irl_'+label+'.pid')
    if not f.exists():return
    try:fd=os.pidfd_open(int(f.read_text().strip()))
    except ProcessLookupError:return
    try:select.select([fd],[],[])
    finally:os.close(fd)
def finished(label):
    p=Path('irl_'+label+'.log')
    return p.is_file() and p.read_text().strip().splitlines()[-1].startswith('DONE ')
def call(script,label,args,cpu):
    print('stage',label,time.asctime(),flush=True)
    cmd=[sys.executable,'-Bu','code/irl_policy_'+script+'.py',*args]
    with open('irl_'+label+'.log','w') as out:
        x=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,N_WORKERS=str(cpu)))
        Path('irl_'+label+'.pid').write_text(str(x.pid))
        if x.wait()!=0 or not finished(label):raise RuntimeError(label)
    print(label,'complete',time.asctime(),flush=True)
if __name__=='__main__':
    from irl_policy_protocol import rows
    assert len(rows(True))==72
    if not finished('novel'):call('after','novel',['--novel'],30)
    wait('blind')
    if not finished('blind'):call('sim','blind',['--blind'],94)
    if not finished('reuse'):call('after','reuse',['--reuse'],94)
    print('Validated queue complete',time.asctime(),flush=True)
