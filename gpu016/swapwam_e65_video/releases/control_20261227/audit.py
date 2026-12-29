"""Read-only verification of released results, with ephemeral scoring outputs."""
from pathlib import Path
import hashlib,json,os,tempfile,shutil,subprocess,sys
import numpy as np,pandas as pd
if not __debug__:raise RuntimeError('Please run without -O')
here=Path(__file__).resolve().parent
c=here/'control'
for row in (here/'SHA256SUMS').read_text().splitlines():
    h,p=row.split('  ',1)
    assert hashlib.sha256((here/p).read_bytes()).hexdigest()==h,p
for name in ['inputs.sha','unknown.sha','rows.sha','missing.sha']:
    for row in (c/name).read_text().splitlines():
        h,f=row.split()
        if f.endswith('/control.npz'): continue
        assert hashlib.sha256((c/f).read_bytes()).hexdigest()==h,f
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
subprocess.run([sys.executable,'-Bu',str(here/'sensor/verify.py')],check=True,env=env)
with tempfile.TemporaryDirectory(dir=here) as td:
    td=Path(td)
    for f in c.iterdir():
        if f.name=='compare.py':shutil.copyfile(f,td/f.name)
        elif f.name not in ['scores_final.csv','means_final.csv']:(td/f.name).symlink_to(f)
    subprocess.run([sys.executable,'-Bu',str(td/'compare.py')],check=True,env=env)
    for f in ['scores_final.csv','means_final.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(c/f),pd.read_csv(td/f),rtol=1.e-7,atol=1.e-7)
results=pd.read_csv(c/'scores_final.csv')
assert results.groupby(['version','route','leg']).size().eq(8).all()
assert len(results)==96 and results.rid.nunique()==16
for row in results.query("leg=='loaded'").itertuples():
    q=c/row.version/row.rid
    f=pd.read_csv(q/'sim.csv')
    assert np.isclose(f.cable_tension_N.max(),row.peak_N)
    assert np.isclose(f.energy_wh.iloc[-1],row.all_wh)
    if row.version!='prior':
        assert f.range_valid.equals(f.range_m.notna())
        assert f.loc[f.range_valid,'range_m'].between(.1,59.3).all()
        assert json.loads((q/'summary.json').read_text())['violations']==0
r=pd.read_csv(c/'hidden.csv')
assert len(r)==4 and set(r.version)=={'full','local'} and not r.duplicated(['rid','version']).any()
prefix=np.load(c/'prefix_deltas.npz',allow_pickle=False)
for row in r.itertuples():
    x=prefix[row.version+'_'+row.rid]
    assert x.shape==(row.tested+1,9)
    assert np.allclose(np.diff(x[:,0]),.002) and np.isfinite(x).all()
    assert np.all(x[:-1,1:3]<=row.edge-12) and max(x[-1,1:3])>row.edge-12
    assert (x[:,3:]>=0).all()
    for i,k in enumerate(['state','range','target','ref','controller','force'],3):
        y=x[:-1,i]
        assert np.isclose(y.max(),getattr(row,k+'_max'))
        f=np.flatnonzero(y>1.e-8)
        assert np.isclose(x[f[0],0] if len(f) else np.nan,getattr(row,k+'_first'),equal_nan=True)
        if k=='target' and len(f):
            assert not x[f[0],3:5].any() and np.isclose(row.edge-x[f[0],1],row.ahead)
    if row.version=='local':assert not x[:-1,3:].any()
    else:assert row.target_first<row.state_first and row.target_first<row.range_first
    summary=json.loads((c/(row.version+'_ridge')/row.rid/'summary.json').read_text())
    assert row.success==summary['success'] and (row.reason if pd.notna(row.reason) else '')==summary['failure']
    assert bool(summary['violations'])==(row.rid=='R7875193180')
assert r.query("version=='local'").tested.sum()==22083
cam=pd.read_csv(c/'camera.csv')
assert len(cam)==8 and not cam.duplicated(['rid','shield','view']).any()
for row in cam.itertuples():
    f=np.load(c/('clip_'+row.rid+'_'+str(int(row.shield))+'.npz'),allow_pickle=False)
    assert np.allclose(np.diff(f['t']),.25) and np.isclose(f['t'][-1],r[(r.rid==row.rid)&(r.version=='full')].target_first.iloc[0])
    assert f['left'].shape==f['right'].shape==(17,128,256,3)
    cut=slice(0,128) if row.view=='forward' else slice(128,256)
    diff=np.any(f['left'][:,:,cut]!=f['right'][:,:,cut],axis=3).sum((1,2))
    assert diff.sum()==row.changed_total and diff[-1]==row.changed_last and np.count_nonzero(diff)==row.changed_frames
    assert row.changed_frames==(17 if not row.shield and row.view=='forward' else 0)
print('PASS 16 matched tasks x 3 controllers / 96 segments / 4 prefix difference traces / 4 paired camera clips')
