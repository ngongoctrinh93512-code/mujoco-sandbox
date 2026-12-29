"""Extract causal incumbent-command latents from completed development packs."""
import os,json,time,hashlib,sys
from pathlib import Path
import numpy as np
import cmdp_vision as cv
src=Path('cmdp_dynamic5')
out=Path('cmdp_video5')
sites=['A0058_S0132','A0034_S0081','A0009_S0026']
def encode(p):
    raw=json.loads(p.read_text())
    assert raw['site'] in sites and raw['seed']>90000000 and raw['k'] in range(6)
    f=p.with_suffix('.npz')
    dest=out/f.name
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    if dest.exists():
        with np.load(dest) as r:assert str(r['input_sha'])==sha
        return
    z=np.load(f)
    assert set(z['group'])=={raw['seed']} and list(set(z['site']))==[raw['site']]
    t=time.time()
    d={}
    for mode,k in zip(cv.MODES,('y','m1')):
        d[k]=cv.query_batch(mode,z['site'],z['leg'],z['bin_id'],z['ego'],z['previous'])
        assert d[k].shape==(len(z['t']),256)
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,**d,input_sha=sha,group=z['group'],t=z['t'])
    tmp.replace(dest)
    print(p.stem,len(z['t']),round(time.time()-t,2),flush=True)
if __name__=='__main__':
    assert cv.CARDS==(13,14,15)
    out.mkdir(exist_ok=True)
    start=time.time()
    while not all(v.get('ok') for v in cv.status().values()):
        if time.time()-start>210:raise RuntimeError('startup')
        time.sleep(3)
    # Process only atomically published pack files. Block for remaining producer
    # on inotify events. No inference requests until the source exists.
    import ctypes,select
    lib=ctypes.CDLL(None)
    fd=lib.inotify_init()
    assert fd>=0 and lib.inotify_add_watch(fd,bytes(src),128|8)>=0
    pending=set(src/f'{s}_{k}.json' for k in range(6) for s in sites)
    while pending:
        ready=sorted(p for p in pending if p.exists())
        if not ready:
            assert select.select([fd],[],[],140)[0],'input timeout'
            os.read(fd,65536)
            continue
        for p in ready:
            encode(p);pending.remove(p)
    print('DONE',time.time()-start,flush=True)
