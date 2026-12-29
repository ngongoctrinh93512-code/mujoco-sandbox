"""Audit map repetition, check archived targets and construct location-only controls."""
from build_pilot50_dataset import FLIGHTS_DIR
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np,json,os
from scipy.spatial import cKDTree
root=Path(os.environ['BASE'])/'data/full_545_v26'
Y=json.load(open(root/'full_v26_obs_targets.json'))
def parse(arg):
    rid,ws=arg
    r=pd.read_parquet(FLIGHTS_DIR/rid/'frames_10hz.parquet',columns=['raw_x_m','raw_y_m','terr_z_top_v26_m','terr_z_cop30_m','rec_is_loaded','rec_yaw_deg','meas_vxy_mps','applied_dz_m'],use_threads=False)
    x,y,h,c,l,a,v,dz=[r[k].to_numpy(float) for k in r]
    delta=h-c
    vX=np.cos(np.deg2rad(a))*v;vY=np.sin(np.deg2rad(a))*v
    ans=[]
    for wid,t in sorted(ws):
        z=Y[wid]['max_obs_m']
        ans.append([x[t],y[t],x[t]-x[t-20],y[t]-y[t-20],x[t]-x[t-50],y[t]-y[t-50],l[t],z,
            np.max(delta[t+1:t+81]),np.max(delta[t+5:t+81:5]),np.max(abs(dz[t-80:t+1])),t,
            np.min(x[t-80:t+81]),np.max(x[t-80:t+81]),np.min(y[t-80:t+81]),np.max(y[t-80:t+81])])
    return ans
def main():
    meta={}
    split={}
    for row in open(root/'full_v26_windows.jsonl'):
        a=json.loads(row)
        meta.setdefault(a['rid'],[]).append((a['wid'],a['t0_idx']))
        split[a['rid']]=a['split']
    groups={'train':[],'val':[]}
    with ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for n,(rid,block) in enumerate(zip(sorted(meta),pool.map(parse,sorted(meta.items())))):
            groups[split[rid]]+=block
            if n%100==0:print('read',n,flush=True)
    tr,val=[np.array(groups[k]) for k in ['train','val']]
    allrows=np.vstack((tr,val))
    assert allrows.shape==(41888,16)
    print('label diffs',[(abs(allrows[:,j]-allrows[:,7])>.001).sum() for j in [8,9]])
    print('position ranges',np.round(np.percentile(val[:,:2],[0,10,25,50,75,90,100],0),2))
    print('dz',np.percentile(val[:,10],[50,75,90,95,99,100]))
    preds={}
    for name,k in [('place',2),('track',7)]:
        A=tr[:,:k].copy();B=val[:,:k].copy()
        if k==7:
            A[:,6]*=20; B[:,6]*=20
        dist,idx=cKDTree(A).query(B,k=8)
        preds[name]=np.median(tr[idx,7],axis=1)
        if k==2:preds['distance']=dist[:,0]
    print('nearest',np.percentile(preds['distance'],[25,50,75,90,95,99,100]))
    for j in [0,1]:
        for p in [15,30,70,85]:
            cut=np.percentile(val[:,j],p)
            tr_keep=(tr[:,12+j*2]>cut+15 if p<50 else tr[:,13+j*2]<cut-15)
            va_keep=(val[:,13+j*2]<cut if p<50 else val[:,12+j*2]>cut)
            print(j,p,round(cut,3),tr_keep.sum(),va_keep.sum(),flush=True)
    np.savez('results/local_routes.npz',tr=tr,val=val)
    pd.DataFrame(dict(h=val[:,7],time=val[:,11],dz=val[:,10],**preds)).to_csv('results/route.csv',index=False)
    stats=dict(n=len(allrows),over_millimetre=int((abs(allrows[:,8]-allrows[:,7])>.001).sum()),max_m=float(abs(allrows[:,8]-allrows[:,7]).max()))
    Path('results/route.json').write_text(json.dumps(stats))
if __name__=='__main__':main()
