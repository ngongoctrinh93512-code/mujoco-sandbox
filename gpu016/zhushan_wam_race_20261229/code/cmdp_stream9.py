"""Isolated 5B/M1 development feature job, dependent on completed V7 service.
Run stream after service startup; input whitelist includes no scoring variables.
"""
import os,time,json,ctypes,select,hashlib,sys
from pathlib import Path
import numpy as np
import cmdp_vision as cv
D=Path('cmdp_stack9');Q=Path('cmdp_collect9');R=Path('cmdp_race7')
SITES={'A0009_S0026','A0034_S0081','A0058_S0132'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    assert cv.CARDS==(13,14,15) and cv.MODES==('5B_full','M1_WAM_Full17f_full')
    for line in (D/'stream.sha256').read_text().splitlines():
        h,path=line.split()
        assert sha(path)==h,path
    with np.load(D/'queries.npz') as f:cur=dict(f)
    with np.load(Q/'data.npz') as f:raw={m:f[m] for m in ['site','leg','bin_id','ego','previous','group','t']}
    with np.load(D/'lookup.npz') as f:lookup=dict(f)
    assert set(cur)=={'site','leg','bin_id','ego','motion'}
    assert set(cur['site'])==set(raw['site'])==SITES
    assert len(set(raw['group']))==18
    assert len(raw['t'])==2921 and len(cur['motion'])==7339
    assert set(lookup['fold'])==SITES|{'pack'}
    for name in ['site','leg','bin_id','ego']:
        assert np.array_equal(cur[name],raw[name][lookup['original']])
    a=cur['motion'];assert a.shape==(7339,16,7) and np.isfinite(a).all()
    assert np.array_equal(a[:,:,[0,1,5]],raw['previous'][lookup['original']][:,:,[0,1,5]])
    return cur,raw
def after():
    # A one-shot wait for the service status export. No intervention in V7.
    verify()
    p=R/'service.json'
    lib=ctypes.CDLL(None)
    fd=lib.inotify_init()
    assert fd>=0 and lib.inotify_add_watch(fd,bytes(R),8|128)>=0
    until=time.monotonic()+6*3600
    while not p.is_file() or p.stat().st_size==0:
        delay=until-time.monotonic()
        if delay<=0 or not select.select([fd],[],[],delay)[0]:raise TimeoutError('no V7 service completion')
        os.read(fd,65536)
    os.close(fd)
    # V7 closes its workers in the exit trap after exporting status.
    time.sleep(60)
    v=json.loads(p.read_text())
    assert set(v)=={'13','14','15'} and all(x['ok'] and not x['missing'] and not x['queued'] for x in v.values())
    assert len(set(x['digest'] for x in v.values()))==1
    assert (R/'gpu.log').read_text().strip().endswith('DONE')
    for site in SITES|{'DIKOU_XIELONGGANG'}:
        for mode in [*cv.MODES,'5B_entry','sensors','latent_mean','static']:
            assert (R/(site+'_'+mode+'.json')).is_file()
    verify()
    with (D/'start.claim').open('x') as f:f.write(str(os.getpid()))
    print('V7_COMPLETE',time.ctime(),flush=True)

def stream():
    cur,raw=verify()
    prior=json.loads((R/'service.json').read_text())
    start=time.monotonic()
    while True:
        status=cv.status()
        if all(x.get('ok',False) for x in status.values()):break
        if time.monotonic()-start>500:raise TimeoutError('vision startup')
        time.sleep(3)
    assert all(x['missing']==0 and x['digest']==prior[str(g)]['digest'] for g,x in status.items())
    out={'command':(raw,'previous'),'motion':(cur,'motion')}
    for tag,(src,col) in out.items():
        f=D/(tag+'_features.npz')
        assert not f.exists()
        n=len(src['ego']);res={}
        for mode,key in zip(cv.MODES,['y','m1']):
            pieces=[]
            for i in range(0,n,192):
                w=slice(i,i+192)
                latent=cv.query_batch(mode,src['site'][w],src['leg'][w],src['bin_id'][w],src['ego'][w],src[col][w])
                pieces.append(latent)
                print(tag,key,min(n,i+192),n,round(time.monotonic()-start,2),flush=True)
            z=np.concatenate(pieces)
            assert z.shape==(n,256) and np.isfinite(z).all()
            res[key]=z
        tmp=f.with_suffix('.part.npz')
        np.savez_compressed(tmp,**res,inputs=sha(D/'queries.npz' if tag=='motion' else Q/'data.npz'))
        tmp.replace(f)
    print('DONE',flush=True)
if __name__=='__main__':
    {'after':after,'stream':stream,'verify':verify}[sys.argv[1]]()
