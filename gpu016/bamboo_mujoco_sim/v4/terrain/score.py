"""Freeze B-only sets first; compare to withheld A including omissions."""
from candidates import HERE, V3, SITE, xy, geo, generate, np, pd, json
from multiprocessing import Pool
import traceback
from scipy.spatial import cKDTree
from scipy.stats import binomtest

def gen(row):
    rid,lon,lat=row
    info=dict(record_id=rid)
    try:
        a,lab,seen,coverage,used=generate(lon,lat)
        info.update(candidates=len(a),coverage=coverage,blocks='|'.join(used))
        a.to_csv(HERE/'sets'/(rid+'.csv'),index=False)
        np.savez_compressed(HERE/'sets'/(rid+'.npz'),lab=lab,seen=seen)
        info['error']=''
    except Exception:
        info.update(candidates=0,error=traceback.format_exc())
    return info

def score(info,row):
    rid=row.record_id
    ax,ay=xy(row.base_lon,row.base_lat)
    x,y=xy(row.far_lon,row.far_lat)
    _,sl,b=geo([ax],[ay])
    info.update(A_slope_deg=sl[0],A_bamboo=b[0],A_east=ax-x,A_north=ay-y)
    if info['error']:return info
    with np.load(HERE/'sets'/(rid+'.npz')) as g:
        lab,seen=g['lab'],g['seen']
    m=lab.shape[0]//2
    r,c=int(m-(ay-y)),int(m+ax-x)
    info['seen_at_A']=int(seen[r,c])
    rr,cc=np.nonzero(lab)
    if len(rr):
        d=np.hypot(cc+.5-m-(ax-x),m-rr-.5-(ay-y))
        j=np.argmin(d)
        info['nearest_road_m']=d[j]
        info['nearest_class']=int(lab[rr[j],cc[j]])
    if not info['candidates']:return info
    a=pd.read_csv(HERE/'sets'/(rid+'.csv'))
    delta=np.hypot(a.east_m-(ax-x),a.north_m-(ay-y))
    info['nearest_candidate_m']=delta.min()
    for t in [10,15,20,25,30]:
        keep=a.slope_A_deg<=t
        info[f'under{t}_count']=int(keep.sum())
        info[f'under{t}_nearest_m']=delta[keep].min()
    # Placebo: rotate A by all non-zero multiples of 15° at identical B-distance.
    theta=np.arange(1,24)*np.pi/12
    p=(ax-x+1j*(ay-y))*np.exp(1j*theta)
    rotated=cKDTree(a[['east_m','north_m']].values).query(np.stack([p.real,p.imag],axis=1))[0]
    for t in (10,25,50):info[f'rot_hit{t}']=(rotated<=t).mean()
    return info

def summarize(f):
    out=dict(n=len(f),error=int((f.error!='').sum()),empty=int((f.candidates==0).sum()),
             seen_A=int(f.seen_at_A.sum()),median_domain_coverage=float(f.coverage.median()),
             median_set_size=float(f.candidates.median()),median_nearest_road_m=float(f.nearest_road_m.median()),
             median_nearest_candidate_m=float(f.nearest_candidate_m.median()))
    for t in [10,25,50]:
        hits=int((f.nearest_candidate_m<=t).sum())
        ci=binomtest(hits,len(f)).proportion_ci()
        out[f'hit{t}']=dict(road=int((f.nearest_road_m<=t).sum()),candidate=hits,
                            ci95=[float(ci.low),float(ci.high)],rotation_mean=float(f[f'rot_hit{t}'].fillna(0).mean()))
    for t in [10,15,20,25,30]:
        out[f'slope{t}']=dict(real_A_over=int((f.A_slope_deg>t).sum()),within25=int((f[f'under{t}_nearest_m']<=25).sum()))
    return out

if __name__=='__main__':
    ids=[SITE]+pd.read_csv(V3/'confirm_ids.csv').record_id.to_list()
    source=V3/'validation_jobs.csv'
    f=pd.read_csv(source,usecols=['record_id','far_lon','far_lat']).set_index('record_id').loc[ids]
    (HERE/'sets').mkdir(exist_ok=True)
    with Pool(8) as pool:info=pool.map(gen,f[['far_lon','far_lat']].itertuples(name=None))
    pd.DataFrame(info).to_csv(HERE/'generation_log.csv',index=False)
    rows=pd.read_csv(source).set_index('record_id').loc[ids].reset_index().itertuples(index=False)
    d=pd.DataFrame([score(i,r) for i,r in zip(info,rows)])
    d.to_csv(HERE/'score.csv',index=False)
    print(d.iloc[0].to_dict())
    print(d.loc[d.error!='','error'].tolist()[:1])
    s=summarize(d.iloc[1:])
    print(s)
    (HERE/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False))
