"""Independent, read-only regression checks, including original v3 CTE parity."""
import numpy as np
import pandas as pd
from routes import *
from tracks import score
from evaluate_routes import paired

def check():
    d=records()
    z=pd.read_csv(ROOT/'by_lap.csv.gz')
    zz=pd.read_csv(ROOT/'enhanced'/'by_lap.csv.gz')
    assert not z.duplicated(['record_id','lap']).any()
    assert len(z.merge(zz,on=['record_id','lap'],validate='1:1'))==len(z)==len(zz)==8943
    assert (z.cut<=z.first_end).all()
    assert (z.pure_cut.dropna()<=z.loc[z.pure_cut.notna(),'first_end']).all()
    for table in [z,zz]:
        assert np.all(table.best_p90<=table.main_p90)
        assert np.all(table.best_cte<=table.main_cte)
        assert (table.main_covered<=table.best_covered).all()
    settings=json.loads((ROOT/'enhanced'/'params.json').read_text())
    p=json.loads((V/'prior.json').read_text())
    sample=z.sample(20,random_state=883)
    for row in sample.itertuples():
        rid=row.record_id
        with np.load(V/'refs'/(rid+'.npz')) as x:
            truth=x['legs'][row.lap-1];xy=x['xy']
        span=float(d.loc[d.record_id==rid,'span'].iloc[0])
        b,e=causal_prefix(xy,span)
        # Poison future observations with extreme fictitious coordinates.
        xy[e+1:]=[1e6,-1e6]
        assert (b,e)==causal_prefix(xy,span)
        f=inputs(xy[:e+1],b,span,p.get(rid))
        for path,kw in [(ROOT,{}),(ROOT/'enhanced',settings['enhanced'])]:
            with np.load(path/'routes'/(rid+'.npz')) as bank:
                routes=bank['routes']
                assert routes.shape==(5,2,51,2)
                assert np.array_equal(routes,predict(f,ensemble=True,**kw))
                assert np.all(np.diff(routes[:,0,:,0])>0)
                assert np.all(np.diff(routes[:,1,:,0])<0)
                assert np.allclose(routes[:,:,0],routes[:,::-1,-1])
                assert np.allclose(routes[:,0,0],[0,0])
                assert np.allclose(routes[:,0,-1],[span,0])
                actual=score(np.stack([arc(a) for a in routes[0]]),truth[None])['cte']
                expected=row.main_cte if path==ROOT else zz.loc[(zz.record_id==rid)&(zz.lap==row.lap),'main_cte'].iloc[0]
                assert np.isclose(actual,expected,rtol=1.e-7)
    print('PASS 8943 future trips, 20 paired controls x 2 models; fixed endpoint, prefix invariance, v3 score parity')
if __name__=='__main__':check()
