"""Extract training windows only from the 545-window corpus. Server local."""
from pathlib import Path
from collections import defaultdict
import os,json,numpy as np,concurrent.futures as cf,hashlib
import pyarrow.parquet as pq
ROOT=Path('/data/wam_v26_gpu016/data/full_545_v26')
FRAMES=Path('/data/openwam_A0048_v26_1080p10hz/flights')
OUT=Path('cmdp_forecast')
ENC=Path('encoder')
EGO_IDX=[0,1,2,5,6,8,9,10,11,12,15,16,17,18]
def source():
    # Source JSONL contains train/validation metadata. Admit training rows only.
    with (ROOT/'full_v26_windows.jsonl').open() as f:
        rows=sorted([r for r in map(json.loads,f) if r['split']=='train'],key=lambda x:x['wid'])
    assert len(rows)==34466 and all(r['work_date']<'2026-12-01' for r in rows)
    # Only the stratified training prefix was selected before the validation append.
    idx=np.sort(np.random.default_rng(7619).choice(len(rows),11520,replace=False))
    return [rows[i] for i in idx],idx
def label(job):
    rid,rows=job
    cols=['frame_idx','terr_z_top_v26_m','terr_z_cop30_m','rec_swing_deg','anom_data_gap','anom_ground_clip']
    frame=pq.read_table(FRAMES/rid/'frames_10hz.parquet',columns=cols,use_threads=False)
    ix,top,dem,swing,bad,ground=[frame[k].to_numpy() for k in cols]
    ts=np.asarray([r['t0_idx'] for j,r in rows],dtype=int)
    ahead=ts[:,None]+np.arange(1,81)
    assert np.max(ahead)<len(ix)
    assert not np.any(ground[ahead]) and not np.any(bad[ahead])
    vals=np.stack([top-dem,swing],1)[ahead]
    assert np.isfinite(vals).all()
    y=np.stack([vals[:,:h].max(axis=1) for h in [30,50,80]],axis=1)
    assert np.allclose(y[:,2,1],[r['fut_max_swing_deg'] for j,r in rows],atol=.0006)
    return [j for j,r in rows],y
def main():
    OUT.mkdir(exist_ok=True);rows,idx=source()
    n=len(rows)
    with np.load(ENC/'temporal_inputs.npz') as t:
        assert np.array_equal(idx,t['use'][:n])
        at=t['actions'][:n];dates=t['day'][:n];groups=t['group'][:n]
        times=t['time'][:n];ref=t['y'][:n]
    assert np.array_equal(times,[r['t0_idx'] for r in rows])
    assert np.array_equal(np.unique([r['work_date'] for r in rows],return_inverse=True)[1],dates)
    assert len(np.unique(groups))==438 and len(np.unique(dates))==11
    task=defaultdict(list)
    for j,r in enumerate(rows):task[r['rid']].append((j,r))
    assert len(task)==438
    for ids in task.values():assert len(set(groups[i] for i,r in ids))==1
    y5=np.full((n,256),np.nan,np.float32);ego=np.full((n,14),np.nan,np.float32)
    for part in range(4):
        with np.load(ENC/f'date_{part}.npz') as h:
            j=h['i'];keep=np.flatnonzero(j<n)
            y5[j[keep]]=h['x'][keep,:256];ego[j[keep]]=h['ego'][keep]
    assert np.isfinite(y5).all() and np.isfinite(ego).all() and np.isfinite(at).all()
    assert np.allclose(ego,np.array([r['state20'] for r in rows])[:,EGO_IDX])
    z=np.full((n,3,2),np.nan,float)
    print('training only',n,len(task),flush=True)
    with cf.ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS',10))) as pool:
        for ct,(ix,target) in enumerate(pool.map(label,task.items()),1):
            z[ix]=target
            if ct%100==0:print('flights',ct,flush=True)
    assert np.isfinite(z).all() and np.allclose(z[:,2,0],ref,atol=.0006)
    out=OUT/'training.npz'
    np.savez_compressed(out,ego=ego,y=y5,act=at,day=dates,group=groups,labels=z,idx=idx)
    print('saved server training only',n,np.quantile(z,[0,.5,.95,1],axis=0),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
