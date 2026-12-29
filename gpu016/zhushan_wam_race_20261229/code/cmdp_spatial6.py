"""Offline client for the expanded output. Reads development inputs only."""
import time,socket,hashlib,json
from pathlib import Path
import numpy as np
import cmdp_vision as v
D=Path('cmdp_spatial6')
def request(g,info,payload=b''):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(v.TIMEOUT)
        s.connect(v.sockpath(g))
        s.sendall(v.pack(info)+payload)
        meta=v.header(s)
        if not meta.get('ok'):raise RuntimeError(meta)
        if info['op']=='status':return meta
        n=len(info['keys'])
        assert meta['shape']==[n,1216]
        return np.frombuffer(v.read_exact(s,n*1216*4),dtype='<f4').reshape(n,1216).copy()
def main():
    v._request=request
    start=time.monotonic()
    while not all(c['ok'] for c in v.status().values()):
        assert time.monotonic()-start<240.
        time.sleep(3)
    for kind,src,ac in [('dynamic','cmdp_dynamic5/data.npz','previous'),('static','cmdp_forecast/wh_vision.npz','act')]:
        p=Path(src)
        with np.load(p) as z:
            fields=[z[k] for k in ('site','leg','bin_id','ego',ac)]
            assert set(fields[0])=={'A0009_S0026','A0034_S0081','A0058_S0132'}
            dest=D/(kind+'.npz')
            assert not dest.exists()
            data=dict(group=z['group'],t=z['t'],sha=hashlib.sha256(p.read_bytes()).hexdigest())
        for name,mode in zip(('m1','y'),reversed(v.MODES)):
            chunks=[]
            for i in range(0,len(fields[0]),384):
                x=v.query_batch(mode,*(f[i:i+384] for f in fields))
                chunks.append(x)
                print(kind,name,i,len(x),round(time.monotonic()-start,1),flush=True)
            a=np.concatenate(chunks)
            assert np.isfinite(a).all()
            data[name]=a[:,:256]
            data[name+'_local']=a[:,256:].reshape(-1,48,5,4).astype(np.float16)
        assert np.array_equal(data['m1_local'][:,:,0],data['y_local'][:,:,0])
        tmp=dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,**data)
        tmp.replace(dest)
    print('DONE',round(time.monotonic()-start,1))
if __name__=='__main__':main()
