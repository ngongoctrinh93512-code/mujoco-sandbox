"""Run frozen WAM on held-development route-out predictions. No labels."""
from pathlib import Path
import time,hashlib,json
import numpy as np
import cmdp_vision as cv
D=Path('cmdp_track5')
if __name__=='__main__':
    start=time.time()
    while not all(v.get('ok') for v in cv.status().values()):
        if time.time()-start>200:raise RuntimeError('startup')
        time.sleep(3)
    p=D/'inputs.npz'
    z=dict(np.load(p))
    assert set(z['site'])=={'A0009_S0026','A0034_S0081','A0058_S0132'} and len(z['site'])==1462
    assert set(z)=={'site','leg','bin_id','ego','route_out','seen'}
    for m,key in zip(cv.MODES,['y','m1']):
        x=cv.query_batch(m,z['site'],z['leg'],z['bin_id'],z['ego'],z['route_out'])
        np.savez_compressed(D/(key+'.npz'),predicted=x,source=hashlib.sha256(p.read_bytes()).hexdigest())
        print(m,len(x),time.time()-start,flush=True)
    print('DONE')
