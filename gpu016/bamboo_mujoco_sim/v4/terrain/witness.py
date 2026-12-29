"""Certificate of conflicting station pair under equal constant speeds in both directions."""
from candidates import HERE, xy, geo, pd, np

def witness(rows,speed=6):
    bx,by=xy(rows.far_lon.to_numpy(),rows.far_lat.to_numpy())
    ax,ay=xy(rows.base_lon.to_numpy(),rows.base_lat.to_numpy())
    d=rows.range_m.values[None,:]*np.linspace(0.,1.,401)[:,None]
    f=d/rows.range_m.values
    z,_,_=geo(ax+f*(bx-ax),ay+f*(by-ay))
    out=[]
    for j in range(len(rows)):
        r=rows.iloc[j]
        idx=np.flatnonzero(np.minimum(d[:,j],r.range_m-d[:,j])>=30)
        h=z[idx,j]
        station=d[idx,j]
        # A high i must be able to descend to a low j in one of the two directions.
        # The descent bound 4 m/s is tighter than the reverse climb bound 7.5 m/s.
        required=h[:,None]+17.5-h[None,:]-(4./speed)*np.abs(station[:,None]-station[None,:])
        a,b=np.unravel_index(np.argmax(required),required.shape)
        out.append(dict(candidate_index=j,record_id=r.record_id,
                    high_s_m=station[a],high_z_m=h[a],low_s_m=station[b],low_z_m=h[b],
                    limit_needed_m=required[a,b],excess_over_40_m=max(0,required[a,b]-40),
                    conflict_direction=('outbound' if a<b else 'return') if required[a,b]>40 else 'none'))
    return pd.DataFrame(out)

if __name__=='__main__':
    rows=pd.read_csv(HERE/'site_candidates.csv')
    label=pd.read_csv(HERE/'site_envelope.csv')
    for v in [6,12.5]:
        w=witness(rows,v)
        for cap in [30,40,55]:
            assert np.array_equal(w.limit_needed_m.values>cap,label[f'cap{cap}_v{v}_b0'].values=='conflict')
        if v==6:
            w.to_csv(HERE/'site_conflicts.csv',index=False)
            print(w[w.record_id.notna()].to_string(index=False))
