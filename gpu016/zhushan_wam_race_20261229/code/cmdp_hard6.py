"""Pre-specified first load grid, no changes to V6 reserve thresholds or menu."""
from cmdp_dispatch6 import execute
import concurrent.futures as cf
from pathlib import Path
import os
if __name__=='__main__':
    Path('cmdp_hard6').mkdir(exist_ok=True)
    jobs=[("A0058_S0132",k,"lead",m) for m in (50,55,65,78) for k in (0,1,2)]
    with cf.ProcessPoolExecutor(int(os.getenv('N_WORKERS','10'))) as pool:
        for i,q in enumerate(cf.as_completed([pool.submit(execute,j) for j in jobs])):
            print(i+1,len(jobs),q.result(),flush=True)
    print('DONE',flush=True)
