"""No raw recordings required."""
from pathlib import Path
import os, hashlib
import pandas as pd
import numpy as np
from channel import MovingChannel,recent,stats,key
os.chdir(Path(__file__).resolve().parent)
for line in Path('freeze.sha').read_text().splitlines():
    sha,file=line.split()
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha
params=np.load('frozen.npz',allow_pickle=False)
assert set(params.files)=={'2026-12-07','2026-12-22'}
for day in params.files:
    table=params[day]
    assert (table>0).all() and (table<1).all() and table.shape==(3,90)
    m=MovingChannel(table)
    assert m.sample(107.,8.,-3.,.99999999)
    assert m.state==0 and not m.sample(107.,8.,-3.,0.) and m.state==1
    m.reset()
    assert m.state==2
    try:m.sample(0.,1.999,0.,.5)
    except ValueError:pass
    else:raise AssertionError('low speed must not be modeled')
    z=key(110.,10.,-1.)
    s=stats(np.array([1]),np.array([z]),np.array([True]))
    a=recent(table,[s])
    assert a[1,z]>table[1,z] and (a!=table).sum()==1
    assert np.array_equal(recent(table,[s]*4),recent(table,[s]*3))
    assert np.array_equal(table,params[day])
days=pd.read_csv('days.csv').set_index('day')
source=pd.read_csv('sources.csv')
assert days.missing.tolist()==[20,9,8444,19657]
assert (source.groupby('day').n.sum()==days.moving).all()
assert (source[source.missing].groupby('day').n.sum()==days.missing).all()
bands=pd.read_csv('bands.csv')
for (day,arm,keyname),group in bands.groupby(['day','arm','field']):
    assert group.n.sum()==days.loc[day,'moving']
    assert group.missing.sum()==days.loc[day,'missing']
    assert np.allclose(group.actual,group.missing/group.n,atol=1e-7)
    if arm!='actual':
        sm=pd.read_csv('summary.csv').set_index(['day','arm'])
        truth=group.actual;pred=group.fitted
        assert abs(np.average(pred,weights=group.n)-sm.loc[(day,arm),'rate'])<2e-8
        assert abs(np.average(abs(pred-truth),weights=group.n if keyname!='flight' else None)-sm.loc[(day,arm),keyname+'_mae'])<2e-8
print('PASS 4 days / 2 calibration tables / source and band totals / 3-flight cutoff / moving-only interface')
