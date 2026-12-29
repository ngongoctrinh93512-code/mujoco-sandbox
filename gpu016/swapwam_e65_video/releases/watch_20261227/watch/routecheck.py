from memory72 import *
from rebuild import raw
import pandas as pd
d=pd.read_csv('../human/segments.csv').merge(pd.read_csv('../../E64/v4/mode/targets.csv')[['rid','lap','phase','begin_i','end_i']],on=['rid','lap','phase'],validate='1:1')
assert len(d)==1145
ref=pd.read_csv('../human/forecasts.csv').set_index(['id','method'])
labels=pd.read_csv('../human/targets.csv').set_index('id')
r=pd.read_parquet('../../inputs/yu.parquet',columns='rid local_x_m local_y_m rel_h_m vxy t_s work_date'.split(),filters=[('work_date','in',list(d.day.unique()))])
arr={k:g.sort_values('t_s')[['t_s','local_x_m','local_y_m','rel_h_m','vxy']].to_numpy(float) for k,g in r.groupby('rid')}
rows=[]
for line,g in d.groupby('line'):
    c=Corridor({'636':'long','short':'short'}[line])
    for j in g.sort_values('start').itertuples():
        a=arr[j.rid][j.begin_i:j.end_i+1]
        shared=c.t==a[0,0]+j.launch
        if shared:c.begin_at_boundary(j.phase)
        else:c.begin(j.phase)
        origin=c.reference();shift=None
        for t,x,y,h,v in a:
            if shared and t==a[0,0]:
                assert np.allclose(c.last_point,(x,y,h,v))

                continue
            c.feed(t+j.launch,x,y,h,v)
            if c.samples and shift is None and origin is not None:
                assert len(c.samples)==1 and t+j.launch<j.scored
                shift=c.reference(True)
        target=labels.loc[j.id].sort_values('gate')[['height','speed']].to_numpy()
        assert np.max(abs(target-np.asarray(c.samples[1:])))<1.e-5
        if origin is not None:
            assert shift is not None
            for name,b in [('last',origin),('last_shift20' if j.phase=='heavy' else 'last',shift)]:
                err=np.mean(np.abs(b-target),axis=0)
                assert np.allclose(err,ref.loc[(j.id,name),['maeh','maev']].to_numpy(float),atol=1.e-5,rtol=0),(j.id,name,err)
            rows.append([j.day,j.phase,j.id,*np.mean(np.abs(origin-target),axis=0),*err])
        c.close(True)
assert len(rows)==1141
out=pd.DataFrame(rows,columns='day phase id raw_h raw_v updated_h updated_v'.split())
out.to_csv('stream.csv',index=False)
print(out.groupby(['day','phase']).mean().round(3).to_string())
