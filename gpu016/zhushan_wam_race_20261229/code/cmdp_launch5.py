"""Small training-only retest of loaded launch envelopes for light payloads."""
import os,hashlib
from pathlib import Path
import concurrent.futures as cf
import time,inspect
def policy(variant):
    from cmdp_recovery4 import controller
    import cmdp_recovery4
    assert hashlib.sha256(Path(cmdp_recovery4.__file__).read_bytes()).hexdigest()=='dfb2571ee62ce978563f401cc45118a1988d4fc7598d199580a2bd0641189a71'
    guard='''        if loaded and mass<65. and trav<45.:
            cap=min(cap,launch_cap)
'''
    if variant=='limit':
        guard=guard.replace('launch_cap','b-1.')
    elif variant=='slow':
        guard=guard.replace('launch_cap','min(b,4.5+.06*trav)')
    else:raise ValueError(variant)
    def code(file):
        source=Path(file).read_text()
        start=source.index('    d={}')
        return source[:start]+"""    find='        vmax=clip(cap'
    assert s.count(find)==1
    s=s.replace(find,guard+find)
"""+source[start:]
    ns={'guard':guard,'__name__':'study'}
    exec(compile(code(cmdp_recovery4.__file__),'<launch>','exec'),ns)
    return ns['controller']('brake')
def task(job):
    from cmdp_dynamic5 import execute
    v,i=job
    import cmdp_dynamic5 as sim
    sim.Controller=policy(v)
    sim.OUT=Path('cmdp_launch5')/v
    sim.OUT.mkdir(exist_ok=True,parents=True)
    return v,execute(('A0058_S0132',i))
if __name__=='__main__':
    start=time.time()
    jobs=[(v,k) for v in ['limit','slow'] for k in [0,2]]
    with cf.ProcessPoolExecutor(min(4,int(os.getenv('N_WORKERS','10')))) as pool:
        for f in cf.as_completed([pool.submit(task,j) for j in jobs]):
            print(f.result(),time.time()-start,flush=True)
    print('DONE')
