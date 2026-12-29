import math,sys,json,os
from pathlib import Path
import pandas as pd
import numpy as np
import live_16 as live
from response import GateFeed, SpreadV2
from replay import estimate
from fertilizer.auger_feed import FeedConfig,AugerFeedDynamics
from inventory import OUT
p=json.load(open(OUT/'profiles.json'))
for model in ('T100S','T70P'):
 g=GateFeed(FeedConfig.from_airframe(model,5.),p[model])
 rng=np.random.default_rng(181)
 for q in rng.choice([0.,0.,1.5,2.3,0.,4.],1000):
  r=g.step(.1,q,1100)
  assert 0<=r['remain_kg']<=5 and abs(5-r['remain_kg']-g.discharged_total_kg)<1e-9
 assert g.remain_kg==0
 g.reset(55.)
 assert g.flow_kg_s==g.disc_rpm==g.discharged_total_kg==0
 assert g.step(.1,2.,1100)['discharged_kg']==0
print('feed, exhaustion and reset PASS')
e=SpreadV2(airframe='T70P')
f=AugerFeedDynamics(FeedConfig.from_airframe('T70P'))
e.feed.flow_kg_s=f.flow_kg_s=1.
for _ in range(20):assert e.feed.step(.1,0,1100)['flow_kg_s']==f.step(.1,0,1100)['flow_kg_s']
print('T70P legacy tail PASS')
t=np.arange(500)*.1
q=np.abs(np.sin(t))
a=estimate(t,q,1.07,55)
q[200:]=5
assert np.array_equal(a[:200],estimate(t,q,1.07,55)[:200])
print('flow prefix invariant PASS')
s=live.Session({'n':5,'h':4})
s.on=True
for k in range(25):r=s.step([0,7,4,100,1100,0,0])
assert abs(r['t']-2.5)<1e-7 and r['remain']<71 and r['airborne']>0
s.on=False
for k in range(20):r=s.step([0,0,4,100,1100,0,0])
assert not r['airborne'] and r['err']<1e-6 and r['tilt']<30
print('live 500 Hz clock and mass PASS')
for file in ['mujoco.csv','refine_mujoco_1100.csv','refine_mujoco_1101.csv']:
 d=pd.read_csv(OUT/file)
 assert d.complete.all() and d.balance_error.max()<1e-6 and d.passes.eq(13).all()
 assert all(len(json.loads(x))==4 for x in d.legs)
print('all plotted MuJoCo missions complete PASS')
d=pd.read_csv(OUT/'aircraft.csv')
assert d.device.is_unique and len(d)==135 and d.decisions.sum()==12794259
print('machine totals PASS')
