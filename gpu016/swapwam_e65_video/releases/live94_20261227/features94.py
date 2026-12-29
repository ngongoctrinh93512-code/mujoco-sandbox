"""Pixel summaries, no simulation geometry, masks from RGB only."""
import numpy as np,hashlib,sys,json
from pathlib import Path
def pix(rgb):
    assert rgb.shape==(128,256,3) and rgb.dtype==np.uint8
    f=rgb[:,:128,:].reshape(2,64,2,64,3).mean((1,3,4))/255.
    x=rgb[:,128:,:].astype(np.int16)
    # Empirical chroma contrast of the suspended object in the synthetic view.
    r,c=np.where((x[:,:,0]-x[:,:,2])>18)
    if len(r)<12:return np.r_[np.zeros(7),f.ravel()]
    u=c.mean()-63.5;v=r.mean()-63.5
    return np.r_[u,v,np.hypot(u,v),np.std(c),np.std(r),len(c),1.,f.ravel()]
def run(host):
    allrows=[];labels=[];manifest=[]
    for p in sorted(Path('clips94').glob('*.json')):
        a=json.loads(p.read_bytes());i=p.stem
        assert i==a['case'] and a['source']==hashlib.sha256(Path('combined91runs',i+'_joint.json').read_bytes()).hexdigest()
        manifest.append([i,a['source'],len(a['times']),a['steps'],len(set(a['hashes'])),a['metrics']['failure']])
        if not a['times']:continue
        d=np.load(p.with_suffix('.npz'));assert set(d.files)=={'rgb','instruments','t'}
        t=d['t'];rgb=d['rgb'];meter=d['instruments']
        assert np.array_equal(t,a['times']) and np.allclose(np.diff(t),.25) and meter.shape==(len(t),20)
        assert [hashlib.sha256(frame.tobytes()).hexdigest() for frame in rgb]==a['hashes']
        vis=np.array([pix(img) for img in rgb])
        idx=np.zeros(len(t),int)
        for m,(j,k,ts,n) in enumerate(a['events'],1):
            assert t[j]==ts and n==9 and 8<=j<len(t)-4
            idx[j]=m
        allrows.append((np.repeat(i,len(t)),t,meter,vis,idx))
        label=np.load(str(p.with_suffix(''))+'_judge.npz')['swing']
        assert len(label)==len(t) and np.isfinite(label).all()
        labels.append(label)
    assert len(manifest)==24
    x={k:np.concatenate(arr) for k,arr in zip(['case','t','meter','pix','event'],zip(*allrows))}
    np.savez_compressed('features94'+host+'.npz',**x)
    np.savez_compressed('labels94'+host+'.npz',swing=np.concatenate(labels))
    Path('manifest94'+host+'.json').write_text(json.dumps(manifest))
    print(host,len(labels),len(x['t']),'visible',np.mean(x['pix'][:,6]),'range',np.percentile(x['pix'][:,5],[0,5,50,95,100]))
if __name__=='__main__':run(sys.argv[1])
