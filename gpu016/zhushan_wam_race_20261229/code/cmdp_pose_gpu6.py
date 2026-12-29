"""Isolated training-pose RGB inference. Reads no branch or forecast targets."""
from pathlib import Path
import time,os,sys,hashlib,json
import numpy as np
D=Path('cmdp_pose6')
def prepare():
    with np.load(D/'input.npz') as z:
        assert z['sha']==hashlib.sha256(Path('cmdp_dynamic5/data.npz').read_bytes()).hexdigest()
        group=z['group'];t=z['t'];ids=z['clip']
    with np.load('cmdp_dynamic5/data.npz') as src:
        assert np.array_equal(group,src['group']) and np.array_equal(t,src['t'])
        x=np.column_stack([src['ego'],src['previous'].reshape(-1,112)]).astype(np.float32)
        assert np.isfinite(x).all() and x.shape==(2679,126)
    np.savez_compressed(D/'observation.npz',ids=ids,x=x)
def main(card):
    assert card in (13,14,15) and os.environ['CUDA_VISIBLE_DEVICES']==str(card)
    import cv2,torch
    from vae_encode_v26 import CleanWanVAE,preprocess_frame_bgr
    from cmdp_vision_server import models
    from cmdp_spatial_server6 import predict
    assert torch.cuda.device_count()==1
    torch.manual_seed(2919)
    cv2.setNumThreads(1)
    start=time.monotonic()
    obs=np.load(D/'observation.npz')
    images=[]
    for i,path,sha,_ in json.load(open(D/'manifest.json')):
        assert i==len(images) and hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
        images.append(preprocess_frame_bgr(cv2.imread(path)))
    images=torch.from_numpy(np.stack(images))
    keys,ix=np.unique(obs['ids'],axis=0,return_inverse=True)
    ix=ix.reshape(-1)
    my=np.arange(card-13,len(keys),3)
    vae=CleanWanVAE(device='cuda:0',dtype=torch.bfloat16)
    cache={}
    elapsed=[]
    for i in range(0,len(my),6):
        sub=my[i:i+6]
        t=time.monotonic()
        rgb=images[torch.from_numpy(keys[sub].astype(np.int64))].float()/255.
        h=vae.encode(rgb);r=vae.encode(rgb[:,-1:])
        assert h.shape==(len(sub),48,5,8,16) and r.shape==(len(sub),48,1,8,16)
        for j,k in enumerate(sub):cache[k]=(h[j:j+1],r[j:j+1])
        torch.cuda.synchronize()
        elapsed.append(time.monotonic()-t)
        if i%120==0:print('vae',i,len(my),round(time.monotonic()-start,2),flush=True)
    del vae
    torch.cuda.empty_cache()
    nets=models()
    ids=np.flatnonzero(ix%3==card-13)
    x=obs['x']
    result=dict(idx=ids,vae_batch_s=elapsed)
    for m,c in [('M1_WAM_Full17f_full','m1'),('5B_full','y')]:
        pred=[];cost=[]
        for j in range(0,len(ids),8):
            t=time.monotonic()
            sub=ids[j:j+8]
            pred.append(predict(nets[m],cache,ix[sub],x[sub]))
            cost.append(time.monotonic()-t)
            if j%160==0:print(c,j,len(ids),round(time.monotonic()-start,2),flush=True)
        a=np.concatenate(pred)
        result[c]=a[:,:256]
        result[c+'_local']=a[:,256:].reshape(-1,48,5,4).astype(np.float16)
        result[c+'_batch_s']=cost
    assert np.array_equal(result['m1_local'][:,:,0],result['y_local'][:,:,0])
    tmp=D/f'card{card}.part.npz'
    np.savez_compressed(tmp,**result)
    tmp.replace(D/f'card{card}.npz')
    print('DONE',card,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:main(int(sys.argv[1]))
