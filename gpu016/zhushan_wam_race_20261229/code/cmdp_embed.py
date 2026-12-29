from cmdp_vision import *
if __name__=='__main__':
    folder=Path('cmdp_forecast')
    with np.load(folder/'wh_dev.npz') as f: data=dict(f)
    n=len(data['t']); assert n==2308
    for key,mode in zip(('y','m1'),MODES):
        t=time.time();rows=[]
        for i in range(0,n,192):
            a=query_batch(mode,*(data[k][i:i+192] for k in ('site','leg','bin_id','ego','act')))
            rows.append(a);print(mode,i+len(a),time.time()-t,flush=True)
        data[key]=np.concatenate(rows)
        assert data[key].shape==(n,256)
        np.save(folder/(key+'_tmp.npy'),data[key])
    np.savez_compressed(folder/'wh_vision.part.npz',**data)
    (folder/'wh_vision.part.npz').rename(folder/'wh_vision.npz')
    print('DONE')
