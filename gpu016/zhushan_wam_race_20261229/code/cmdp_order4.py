"""Exposure-limited paired diagnostic for postponing discretionary de-loading.
For each (lap count, total kg) keep only feasible schedules. Allocate capacity
earlier when possible. Compare their actual projected net rates across totals.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib,os,json
D=Path('cmdp_order4')
def planner():
    path=Path('code/cmdp_resource2.py')
    src=path.read_bytes()
    assert hashlib.sha256(src).hexdigest()=='1e00767061bb87f7ae8fd5fd281e7adc00e7e4e22131f38b399a2b78eedb6b02'
    s=src.decode()
    # Menus and safety tests are identical. Store the original predictions.
    old='            for first in menu:'
    new='''            allocated=set()
            for first in reversed(menu):'''
    mark='                    feasible+=1'
    replace='''                    feasible+=1
                    if amount in allocated:continue
                    allocated.add(amount)'''
    assert s.count(old)==1 and s.count(mark)==1
    ns={'__file__':str(path),'__name__':'reorder'}
    exec(compile(s.replace(old,new).replace(mark,replace),'<order>','exec'),ns)
    return ns['Resource']
def job(mode):
    import cmdp_joint4 as base
    base.Resource=planner()
    base.OUT=D
    return base.execute(('A0009_S0026',mode))
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    with ProcessPoolExecutor(min(2,int(os.getenv('N_WORKERS','10')))) as p:
        for r in as_completed([p.submit(job,m) for m in ('sensors','latent_mean')]):
            print(r.result(),flush=True)
    print('DONE')
