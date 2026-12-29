"""Validate local NumPy deployment, prefix-only input paths and calibration mechanics."""
from cmdp_forecast_train import *
def check(file,mode):
    data=load(file);f=Forecast(D,mode)
    e,a,p=[data[k] for k in ('ego','act','power_kw')]
    y=data.get({'sensors':'','5B_full':'y','M1_WAM_Full17f_full':'m1'}[mode])
    missing=np.full((len(e),256),np.nan)
    base=Forecast(D,'sensors')
    ref,_=base.predict(None,e,a,p)
    fallback,hi=f.predict(missing,e,a,p)
    assert np.allclose(ref,fallback)
    means,uppers=f.predict(y,e,a,p)
    assert means.shape==uppers.shape==(len(e),3,3)
    assert np.isfinite(means+uppers).all()
    assert (uppers>=means).all() and (np.diff(uppers,axis=1)>=0).all()
    assert (np.diff(means,axis=1)>=0).all() and means[:,:,1:].min()>=0
    # Same observation, different batch grouping and prefix lengths. Runtime
    # never consumes calibration labels, absolute time, site or rollout seed.
    pick=np.linspace(0,len(e)-1,21,dtype=int)
    for ix in pick:
        q,u=f.predict(None if y is None else y[ix],e[ix],a[ix],p[ix])
        assert np.allclose(q,means[ix],atol=1.e-6) and np.allclose(u,uppers[ix],atol=1.e-6)
    shift=np.mean(abs(means-ref),axis=0)
    if y is not None and f.params['has_video_cal']:
        assert np.max(shift)>1.e-5
        mixed=np.asarray(y[:20],float).copy()
        mixed[::2]=np.nan
        q,u=f.predict(mixed,e[:20],a[:20],p[:20])
        assert np.allclose(q[::2],fallback[:20:2]) and np.allclose(q[1::2],means[1:20:2])
    r=np.stack([data[k] for k in ('canopy','swing','wh')],axis=2)
    g=data['group'];cal=data['cal'].astype(bool)
    assert not set(g[cal])&set(g[~cal])
    # Recompute every upper allowance from raw rows. With nine calibration
    # batteries and alpha=0.10 it must equal the largest positive shortfall.
    forecasts=[f.predict(z,e,a,pow_in)[0] for z in [y,None] for pow_in in [p,None]]
    deficit=r-np.minimum.reduce(forecasts)
    for leg in [0,1]:
        use=cal&(e[:,2]==leg)
        assert len(np.unique(g[use]))==9
        assert np.allclose(np.maximum(0.,deficit[use].max(axis=0)),f.params['offset'][leg])
        assert np.all(uppers[use]+1.e-6>=r[use])
    print(mode,len(e),'cal',cal.sum(),'mean visual change',shift.round(3),flush=True)
    return dict(file=digest(D/(mode+'.npz')),visual_ma_change=shift.tolist(),
        cal_mae=np.mean(abs(means[cal]-r[cal]),axis=0).tolist())
if __name__=='__main__':
    vision=(D/'wh_vision.npz').is_file()
    source=D/('wh_vision.npz' if vision else 'wh_dev.npz')
    out={m:check(source,m) for m in (MODES if vision else ['sensors'])}
    print('PASS single, batch, missing vision, trajectory maxima, nine independent group IDs per phase')
