"""Re-check exported policy against independently reloaded candidate grid and hard masks."""
from control import *
if PRE:raise ValueError('Synthetic bank not accepted')
with np.load(BANK) as z:
    assert not z['synthetic_interface']
    assert list(z['materials'])==CFG['materials']
    assert np.isclose(np.hypot(z['samples'][...,0],z['samples'][...,1]),RADIUS,atol=.00025).all()
    assert np.isin(np.round(z['samples'][...,6]*1000,3),CFG['size_mm']).all()
a=json.loads((HERE/'inputs.json').read_text());b=json.loads((HERE/'replayed/inputs.json').read_text())
assert not a['preview'] and not b['preview'] and a['hashes'][str(BANK.relative_to(ROOT.parent))]==b['DEM_sha256']
for k,v in a['hashes'].items():assert hashlib.sha256((ROOT.parent/k).read_bytes()).hexdigest()==v
d=pd.read_csv(HERE/'results.csv');c=pd.read_csv(HERE/'candidates.csv')
w=pd.read_csv(HERE/'width.csv');r=pd.read_csv(HERE/'replayed/summary.csv')
cols=['scene','fertilizer','kg_mu','height']
assert len(d)==540 and not d.duplicated(cols+['policy']).any()
assert len(c)==3780 and not c.duplicated(cols+['action']).any()
assert len(w)==48 and not w.duplicated(['height','fertilizer','rpm','kg_mu']).any()
assert len(r)==8 and min(r[r.trace.str.endswith('_supported')].supported_pct)>95
assert max(r.mass_error_kg.max(),c.mass_error_kg.max())<1e-6
assert not c.isnull().to_numpy().any()
assert ((c.over150_pct<100*CFG['max_over150']) & (c.rpm>=CFG['min_disc_rpm']) & (c.speed<=CFG['max_obstacle_speed_m_s'])).eq(c.safe).all()
e=d[d.policy!='base']
assert e.safe.min()==1 and d.train.eq(d.scene.isin(TRAIN)).all()
o=c[c.action==0]
with np.load(HERE/'ppo.npz') as policy:
    mask=c[c.action!=0].safe.to_numpy().reshape(len(o),-1)>0
    X=np.column_stack((np.log(o.crop_m2),o.bund_area_pct,o.height,o.kg_mu,o.fertilizer=='compound'))
    X=np.c_[np.ones(len(o)),(X-policy['mean'])/policy['sd']]
    for label,score in [('ppo',X@policy['actor']),('feedforward',policy['ff_score'])]:
        selected=np.argmax(np.where(mask,score,-np.inf),axis=1)+1
        assert np.array_equal(selected,d[d.policy==label].action)
result=dict(state='PRE-FIELD_READY',schema='sim-1',cases=len(o),max_policy_over150_pct=e.over150_pct.max(),
    mass_error_kg=max(c.mass_error_kg.max(),r.mass_error_kg.max()),min_rpm=float(e.rpm.min()),max_speed=float(e.speed.max()),
    held_out=d[d.train==0].groupby('policy')[['waste_pct','under50_pct','over150_pct','mean_ratio','cv','cost']].mean().to_dict('index'),
    height_checks=pd.read_csv(HERE/'height_checks.csv').filter(regex='monotone|saturating').sum().to_dict())
(HERE/'checks.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
