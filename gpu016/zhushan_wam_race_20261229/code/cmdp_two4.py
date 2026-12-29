"""Independent transfer test of the 55 kg/8 m/s common initial dispatch.
No additional parameters fitted for this diagnostic. Same seed as main pilot.
"""
import os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import cmdp_vision as vision
SITE='A0058_S0132'
def task(mode,card):
    if card is not None:vision.CARDS=(card,)
    import cmdp_joint4 as base
    base.OUT=Path('cmdp_two4')
    base.SITES[SITE]=(36.,8.,55.)
    name=base.execute((SITE,mode))
    print('finished',mode,name,flush=True)
if __name__=='__main__':
    Path('cmdp_two4').mkdir(exist_ok=True)
    if sys.argv[1]=='cpu':
        jobs=[(m,None) for m in ['static','sensors','latent_mean']]
    else:
        assert sys.argv[1]=='gpu' and vision.CARDS==(13,14,15)
        started=time.monotonic()
        while not all(v.get('ok') for v in vision.status().values()):
            if time.monotonic()-started>240:raise RuntimeError('service startup')
            time.sleep(3)
        jobs=list(zip(['5B_full','5B_entry','M1_WAM_Full17f_full'],vision.CARDS))
    with ProcessPoolExecutor(len(jobs)) as pool:
        for f in as_completed([pool.submit(task,*args) for args in jobs]):f.result()
    print('DONE',flush=True)
