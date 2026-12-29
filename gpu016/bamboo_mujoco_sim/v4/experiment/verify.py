import json, numpy as np, pandas as pd
from pathlib import Path
from .batch import ROOT,SITE,V3
d=pd.read_csv(ROOT/'runs.csv');a=pd.read_csv(ROOT/'audit.csv')
f=pd.read_csv(ROOT/'closed.csv').query('record_id!=@SITE')
assert len(a)==2633 and (a.battery_audit=='sentinel').sum()==134
assert len(f)==67 and f.future.sum()==285
assert np.all(f.n==5)
assert not d.duplicated(['tag','record_id']).any()
sub=d[d.record_id.isin(f.record_id)]
assert len(sub[sub.tag.str.startswith('bare30')])==335
assert len(sub[sub.tag.str.startswith('first')])==335
road=pd.read_csv(ROOT/'roads.csv')
assert len(road)==60 and road.record_id.nunique()==6
assert len(pd.read_csv(ROOT/'joint.csv'))==14
x=pd.read_csv(ROOT/'height_bounds.csv')
assert len(x)==68*12
assert not (d.bare30_check & (~d.completed | (d.agl_max_m>30))).any()
assert np.allclose(np.load(ROOT/'smoke_01/telemetry.npz')['uav_pos'],np.load(ROOT/'runs/bare30_0'/f'{SITE}.npz')['uav_pos'])
assert json.load(open('continuous/summary.json'))['groups']['confirm']['tasks']==82
print('PASS: inputs, sentinel exclusion, paired routes, budgets, trials, trajectory reproduction, batch counts')
