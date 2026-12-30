"""Capture exactly the 15 raster inputs, not trajectories or identifying metadata."""
from control import *
target=HERE/'masks';target.mkdir(exist_ok=False)
index=[]
for i in IDS:
    f=next((ROOT.parent/'spread_v3/scenes31').glob(f'S{i:02d}_*/grid.npz'))
    meta=json.loads((f.parent/'meta.json').read_text())
    p=target/f'S{i:02d}';p.mkdir()
    assert meta['cell_m']==DX
    b=f.read_bytes()
    with np.load(f) as a:
        assert set(a.files)=={'scene_class','in_field'}
    (p/'grid.npz').write_bytes(b)
    (p/'meta.json').write_text(json.dumps(dict(cell_m=meta['cell_m'])))
    index.append(dict(id=i,source=str(f),source_scene_airframe=meta['airframe'],cell_m=DX,sha256=hashlib.sha256(b).hexdigest()))
pd.DataFrame(index).to_csv(target/'index.csv',index=False)
