"""Host-side synchronous client. Only a model, a standard camera buffer index
and 14+112 finite floats per observation cross the socket. No pickling.
"""
import json,os,socket,struct,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

MODES=('5B_full','M1_WAM_Full17f_full')
DIR=Path(__file__).resolve().parent.parent/'encoder'/'cmdp_vision'
CHUNK=int(os.getenv('CMDP_CHUNK','8'))
TIMEOUT=float(os.getenv('CMDP_TIMEOUT','240'))
CARDS=tuple(int(g) for g in os.getenv('CMDP_CARDS','13 14 15').replace(',',' ').split())
if not CARDS or not set(CARDS)<={13,14,15} or not 1<=CHUNK<=32:
    raise ValueError('CMDP_CARDS must be a subset of 13,14,15 and CMDP_CHUNK in 1..32')


def sockpath(g):
    return str(DIR/f'worker{g}.sock')


def read_exact(s,n):
    b=bytearray(n);v=memoryview(b)
    while v:
        k=s.recv_into(v)
        if not k:raise EOFError('vision worker closed a partial response')
        v=v[k:]
    return b


def header(s):
    n=struct.unpack('!I',read_exact(s,4))[0]
    if not 1<=n<=16384:raise ValueError('bad header')
    return json.loads(read_exact(s,n))


def pack(info):
    b=json.dumps(info,allow_nan=False,separators=(',',':')).encode()
    return struct.pack('!I',len(b))+b


def _request(g,info,payload=b''):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(TIMEOUT)
        s.connect(sockpath(g))
        s.sendall(pack(info)+payload)
        meta=header(s)
        if not meta.get('ok'):raise RuntimeError(meta.get('error','vision worker failed'))
        if info.get('op')=='status':return meta
        n=len(info['keys'])
        if meta['shape']!=[n,256]:raise ValueError('wrong output shape')
        r=np.frombuffer(read_exact(s,n*256*4),dtype='<f4').reshape(n,256).copy()
        if not np.isfinite(r).all():raise ValueError('nonfinite future features')
        return r


def status():
    out={}
    for g in CARDS:
        try:out[g]=_request(g,{'op':'status'})
        except (OSError,EOFError) as e:out[g]={'ok':False,'error':str(e)}
    return out


def _send(job):
    mode,keys,vals,order=job
    for g in order:
        try:
            return _request(g,dict(op='predict',mode=mode,keys=keys),vals.tobytes())
        except (FileNotFoundError,ConnectionRefusedError):
            continue
    raise ConnectionError('No ready CMDP vision worker on '+str(order))


def query_batch(mode,site,leg,bin_id,ego14,act16):
    """Return float32 [N,256]. One mode per batch. Scalars or 1-D vectors for
    site, leg and bin_id. Accept broadcast arrays [14] and [16,7] or batches.
    Rows may use different clips and remain in their original order.
    """
    if mode not in MODES:raise ValueError('unknown model')
    e=np.asarray(ego14,dtype='<f4');a=np.asarray(act16,dtype='<f4')
    if e.ndim not in (1,2) or e.shape[-1]!=14 or a.ndim not in (2,3) or a.shape[-2:]!=(16,7):
        raise ValueError('expected [N,14], [N,16,7]')
    e=e.reshape(-1,14);a=a.reshape(-1,112)
    cols=[np.atleast_1d(x) for x in (site,leg,bin_id)]
    if any(t.ndim!=1 for t in cols) or not np.issubdtype(cols[2].dtype,np.integer):
        raise ValueError('one integer clip index per row')
    n=max(map(len,[e,a,*cols]))
    ids,legs,bins=(np.broadcast_to(t,(n,)).tolist() for t in cols)
    if any(x not in ('out','back') for x in legs) or any(i<0 for i in bins):
        raise ValueError('invalid leg or clip index')
    keys=list(zip(ids,legs,bins))
    rows=np.empty((n,126),dtype='<f4');rows[:,:14]=e;rows[:,14:]=a
    if not np.isfinite(rows).all():raise ValueError('nonfinite command')
    # Stateless rotation works in forked CPU rollout workers. No shared sockets.
    start=(time.monotonic_ns()+os.getpid())%len(CARDS)
    jobs=[]
    for k in range(0,n,CHUNK):
        j=(start+len(jobs))%len(CARDS)
        jobs.append((mode,keys[k:k+CHUNK],rows[k:k+CHUNK],CARDS[j:]+CARDS[:j]))
    if len(jobs)==1:return _send(jobs[0])
    with ThreadPoolExecutor(max_workers=len(CARDS)) as pool:
        return np.concatenate(list(pool.map(_send,jobs)))


def query(mode,site,leg,bin_id,ego14,act16):
    """Return one float32 vector of length 256."""
    x=query_batch(mode,site,leg,bin_id,ego14,act16)
    if x.shape!=(1,256):raise ValueError('use query_batch for more than one row')
    return x[0]


if __name__=='__main__':
    print(json.dumps(status(),indent=2))
