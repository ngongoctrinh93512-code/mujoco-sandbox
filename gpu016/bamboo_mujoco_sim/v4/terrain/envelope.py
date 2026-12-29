"""Necessary vertical-interval test on discretized straight segments, no flight recommendation."""
from candidates import HERE, SITE, V3, xy, geo, np, pd, json

def feasible(z,bam,ds,agl_cap,v,extra):
    # Intervals represent possible absolute body elevations on a fixed-speed
    # traverse. End heights are free within the band. No acceleration checks.
    lo=z+17.5+extra*(bam==1)
    hi=z+agl_cap
    dzup=7.5*ds/v
    dzdown=4.0*ds/v
    ok=True
    for a,b in ((lo,hi),(lo[::-1],hi[::-1])):
        l=a[0];u=b[0]
        ok&=u>=l
        for m,n in zip(a[1:],b[1:]):
            l=np.maximum(m,l-dzdown)
            u=np.minimum(n,u+dzup)
            ok&=u>=l
    return ok

def evaluate(rows):
    bx,by=xy(rows.far_lon.to_numpy(),rows.far_lat.to_numpy())
    ax,ay=xy(rows.base_lon.to_numpy(),rows.base_lat.to_numpy())
    # Fixed resolution ~2 m or finer. Exclude endpoint operations within 30 m.
    f=np.linspace(0,1,401)[:,None]
    x=ax[None,:]+f*(bx-ax);y=ay[None,:]+f*(by-ay)
    ds=rows.range_m.values/400
    dis=np.minimum(f,1-f)*rows.range_m.values
    valid=dis>=30
    z,s,bam=geo(x,y)
    z[~valid]=-np.inf
    # Expand out-of-window bands instead of enforcing a body height at the pads.
    # For computations clamp to nearest interior station. Clamping adds no
    # restriction because endpoint height and slope are free in each band.
    risks=[]
    for j in range(len(rows)):
        ok=np.flatnonzero(valid[:,j])
        if not len(ok):raise ValueError('no cruise sample')
        for arr in [z,bam]:
            arr[:ok[0],j]=arr[ok[0],j]
            arr[ok[-1]+1:,j]=arr[ok[-1],j]
        risks.append((bam[ok,j]==1).mean())
    assert np.isfinite(z).all()
    out=rows[['record_id','range_m']].copy()
    out['bamboo_fraction']=risks
    out['bamboo_unknown']=np.any(bam==255,axis=0)
    for cap in [30,40,55]:
        for v in [6,12.5]:
            for h in [0,10,20]:
                yes=feasible(z,bam,ds,cap,v,h)
                out[f'cap{cap}_v{v}_b{h}']=np.where(out.bamboo_unknown&(h>0),'unknown',np.where(yes,'possible','conflict'))
    return out

def tests():
    z=np.array([[0.,0.,0.],[10.,35.,0.]])
    b=np.array([[0,0,1],[1,1,1]])
    ds=np.array([1.,1.,1.])
    assert feasible(z,b,ds,40,10,0).tolist()==[True,False,True]
    assert feasible(z,b,ds,30,10,20).tolist()==[False,False,False]
    assert feasible(z,b,ds,40,.1,0).all()
    z=np.array([[0.],[23.]])
    assert not feasible(z,np.zeros_like(z),np.array([1.]),40,10,0).any() # return descent rate binds
    assert feasible(z,np.zeros_like(z),np.array([1.]),40,8,0).all() # equality
if __name__=='__main__':
    tests()
    rows=pd.read_csv(HERE/'site_candidates.csv')
    out=evaluate(rows)
    out.index.name='candidate_index'
    out.to_csv(HERE/'site_envelope.csv')
    ids=[SITE]+pd.read_csv(V3/'confirm_ids.csv').record_id.to_list()
    known=pd.read_csv(V3/'validation_jobs.csv').set_index('record_id').loc[ids].reset_index()
    # Small chunks to bound geographic window sizes.
    k=pd.concat([evaluate(known.iloc[i:i+4]) for i in range(0,len(known),4)])
    k.to_csv(HERE/'observed_endpoint_envelope.csv',index=False)
    for label,p in [('site',out),('confirm',k.iloc[1:])]:
        tab=p.filter(like='cap').apply(pd.Series.value_counts).fillna(0).astype(int).T
        print(label,tab)
    print(out[out.record_id.notna()].to_string(index=False))
