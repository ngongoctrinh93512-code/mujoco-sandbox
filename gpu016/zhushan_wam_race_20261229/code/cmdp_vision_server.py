"""Sealed two-model online inference; serving code never reads response labels."""
import os,sys,time,json,queue,hashlib,threading,socketserver,traceback,fcntl
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import Future
import numpy as np
from cmdp_vision import DIR,MODES,sockpath,pack,header,read_exact

DIGEST={'5B_full':'ac69803b96c82b35d7c5c4f6c76318819f00230e9e1b0afc7ffd2ef74e9c7a92',
        'M1_WAM_Full17f_full':'463a8ff2eb3c03bf59fba4d35a88e3192f23867026ca32f5bcd75c411fe22bfa'}
LIMIT=int(os.getenv('CMDP_GPU_BATCH','8'))
WAIT=float(os.getenv('CMDP_BATCH_MS','3'))*.001
DEVICE='cuda:0'
DATA=DIR/'vae'
if not 1<=LIMIT<=32 or not 0<=WAIT<=.1:raise ValueError('bad batch parameters')


def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        return h.hexdigest()


def clips():
    frames=Path('code/cmdp_frames.json')
    payload=frames.read_bytes()
    manifest=json.loads(payload)
    available={}
    missing=[]
    digest=hashlib.sha256(payload)
    for s,legs in sorted(manifest.items()):
        assert s.replace('_','').isalnum() and set(legs)=={'out','back'}
        for leg,positions in sorted(legs.items()):
            assert positions and np.isfinite(positions).all() and (np.diff(positions)>0).all()
            for j in range(len(positions)):
                loc=Path('panorama/cmdp')/s/f'{leg}_{j}'
                p=loc/'view.mp4'
                if not (loc/'done').is_file() or not p.is_file():
                    missing.append((s,leg,j))
                    continue
                assert (loc/'done').read_text().strip()=='2/1,17'
                h=sha(p)
                digest.update(repr((s,leg,j,h)).encode())
                available[s,leg,j]=(p,h)
    if missing and os.getenv('CMDP_PARTIAL')!='1':
        raise RuntimeError(f'unfinished clips: {len(missing)}; first {missing[:2]}')
    if not available:raise RuntimeError('no completed clips')
    return available,digest.hexdigest(),len(missing)


def encode(files,card):
    import torch
    from vae_encode_v26 import CleanWanVAE
    from score_stage2_18clips_gpu import load_clip_latents
    DATA.mkdir(parents=True,exist_ok=True)
    ck=sha(Path('/wam/src/vae_encode_v26.py'))+sha(Path('/wam/src/score_stage2_18clips_gpu.py'))
    cache={}
    vae=None
    entries=list(files.items())
    start=(card-13)*len(entries)//3
    entries=entries[start:]+entries[:start]
    built=0
    for j,(key,(p,h)) in enumerate(entries,1):
        name=hashlib.sha256((ck+h).encode()).hexdigest()
        f=DATA/(name+'.npz')
        with f.with_suffix('.lock').open('a') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            if not f.is_file():
                if vae is None:vae=CleanWanVAE(device=DEVICE,dtype=torch.bfloat16)
                x,r,n=load_clip_latents(vae,str(p))
                assert n==17 and sha(p)==h
                tmp=f.with_suffix(f'.{card}.tmp')
                with tmp.open('wb') as stream:
                    np.savez(stream,h=x.float().cpu().numpy(),r=r.float().cpu().numpy(),clip=h)
                tmp.replace(f);built+=1
        with np.load(f,allow_pickle=False) as z:
            assert str(z['clip'])==h
            x,r=z['h'],z['r']
        assert x.shape==(1,48,5,8,16) and r.shape==(1,48,1,8,16)
        assert np.isfinite(x).all() and np.isfinite(r).all()
        cache[key]=tuple(torch.from_numpy(v).to(device=DEVICE,dtype=torch.bfloat16) for v in (x,r))
        if j==1 or j%10==0 or j==len(entries):
            print('vae',card,j,len(entries),'new',built,flush=True)
    del vae
    torch.cuda.empty_cache()
    return cache


def models():
    import torch
    from train_eval_stage1_v26_v3 import UnseenObstacleWAM
    from wam_dit5b_v26 import Wan5BWorldActionModel,DEFAULT_WAN5B_DIR
    root=Path('/wam/out')
    result={}
    for name in reversed(MODES):
        big=name=='5B_full'
        p=(root/'dit5b_545full/wam_dit5b_lora.pt' if big else
           root/'stage2_545_ladder/seed_2601/M1_WAM_Full17f/state.pt')
        assert sha(p)==DIGEST[name],p
        ck=torch.load(p,map_location='cpu',weights_only=False)
        if big:
            m=Wan5BWorldActionModel(model_dir=Path(DEFAULT_WAN5B_DIR),device=DEVICE,dtype=torch.bfloat16,
                lora_r=int(ck['lora_r']),lora_alpha=float(ck['lora_alpha']),
                include_ffn_lora=ck.get('include_ffn_lora',False),grad_checkpoint=False,ode_steps_eval=2)
            m.load_trainable_state_dict(ck['trainable_state_dict'])
        else:
            m=UnseenObstacleWAM(arm='M1_WAM_Full17f',device=DEVICE)
            m.load_state_dict(ck['state_dict'],strict=True)
        result[name]=m.eval()
        del ck
        print('loaded',name,DIGEST[name],flush=True)
    return result


def predict(m,cache,keys,x):
    import torch
    with torch.no_grad():
        h,r=(torch.cat([cache[k][i] for k in keys],dim=0) for i in (0,1))
        state=torch.from_numpy(x[:,:14].copy()).to(DEVICE)
        act=torch.from_numpy(x[:,14:].copy()).reshape(-1,16,7).to(DEVICE)
        _,emb=m.predict_future(r,h,True,state,act)
        out=emb.float().contiguous().cpu().numpy()
        assert out.shape==(len(keys),256) and np.isfinite(out).all()
        return out


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        s=self.request;s.settimeout(240)
        state=self.server.ctx
        try:
            msg=header(s)
            if msg['op']=='status':
                s.sendall(pack(dict(ok=True,**state.meta,queued=state.jobs.qsize())))
                return
            if msg['op']!='predict' or msg['mode'] not in MODES:
                raise ValueError('unknown operation or model')
            keys=[tuple(v) for v in msg['keys']];n=len(keys)
            if not 1<=n<=32:raise ValueError('invalid batch size')
            for k in keys:
                if k not in state.cache:raise ValueError('unavailable observation '+str(k))
            x=np.frombuffer(read_exact(s,4*126*n),dtype='<f4').reshape(n,126)
            if not np.isfinite(x).all():raise ValueError('nonfinite inputs')
            parts=[]
            for i in range(0,n,LIMIT):
                p=Future()
                state.jobs.put((msg['mode'],keys[i:i+LIMIT],x[i:i+LIMIT],p),timeout=120)
                parts.append(p)
            y=np.concatenate([p.result(timeout=220) for p in parts])
            s.sendall(pack(dict(ok=True,shape=list(y.shape)))+y.astype('<f4',copy=False).tobytes())
        except Exception as exc:
            try:s.sendall(pack(dict(ok=False,error=str(exc)[:500] or type(exc).__name__)))
            except OSError:pass


class Server(socketserver.ThreadingUnixStreamServer):
    request_queue_size=128
    daemon_threads=True


def process(ctx,models):
    idle=float(os.getenv("CMDP_IDLE_SECONDS","300"))
    if not 0<idle<=900:raise ValueError("invalid idle timeout")
    carry=None
    while True:
        try:job=carry or ctx.jobs.get(timeout=idle)
        except queue.Empty:
            print("IDLE EXIT",idle,flush=True)
            return
        carry=None
        batch=[job];mode,keys,x,_=job
        n=len(keys)
        end=time.monotonic()+WAIT
        while n<LIMIT:
            try:extra=ctx.jobs.get(timeout=max(0.,end-time.monotonic()))
            except queue.Empty:break
            if extra[0]!=mode or n+len(extra[1])>LIMIT:
                carry=extra
                break
            n+=len(extra[1])
            batch.append(extra)
        try:
            start=time.monotonic()
            y=predict(models[mode],ctx.cache,[k for _,keys,_,_ in batch for k in keys],
                      np.concatenate([x for _,_,x,_ in batch]))
            elapsed=time.monotonic()-start
            a=ctx.meta['timing'][mode]
            a['batches']+=1;a['rows']+=n;a['gpu_and_copy_s']+=elapsed
            if a['batches']==1 or a['batches']%100==0:
                print('timing',mode,a,flush=True)
            j=0
            for _,k,_,p in batch:
                p.set_result(y[j:j+len(k)])
                j+=len(k)
        except Exception as exc:
            traceback.print_exc()
            for _,_,_,p in batch:
                if not p.done():p.set_exception(exc)


def main(card):
    assert card in (13,14,15) and os.environ.get('CUDA_VISIBLE_DEVICES')==str(card)
    import torch
    assert torch.cuda.device_count()==1
    torch.manual_seed(2919)
    t=time.monotonic()
    available,digest,missing=clips()
    print(card,'clips',len(available),'missing',missing,'digest',digest,flush=True)
    cache=encode(available,card)
    nets=models()
    # Warm both backends using a zero buffer, never a future trial input.
    key=next(iter(cache))
    zero={key:tuple(torch.zeros_like(q) for q in cache[key])}
    for mode,m in nets.items():predict(m,zero,[key],np.zeros((1,126),np.float32))
    meta=dict(card=card,modes=list(MODES),clips=len(cache),missing=missing,digest=digest,
             load_s=round(time.monotonic()-t,2),timing={k:dict(batches=0,rows=0,gpu_and_copy_s=0.) for k in MODES})
    ctx=SimpleNamespace(jobs=queue.Queue(maxsize=512),meta=meta,cache=cache)
    path=Path(sockpath(card))
    if path.is_socket():path.unlink()
    try:
        with Server(str(path),Handler) as server:
            server.ctx=ctx
            path.chmod(0o600)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            print('READY',meta,flush=True)
            process(ctx,nets)
    finally:
        if path.is_socket():path.unlink()


if __name__=='__main__':
    main(int(sys.argv[1]))
