"""Extend only the isolated R338 scene at reset, before any pad changes or XML generation."""
from pathlib import Path
import hashlib,json,struct
import numpy as np

OLD={'scene_meta.json':'d13a52ee5f1b0ac530fb04b50086fc96280f991e37cc8b197302a01ecde99da1',
     'z_grid.npy':'b365c2db1114db3d6ec6180ed072cea51c6d9c336848f5431e64092b61428505',
     'hfield.bin':'36cebf012bb84e07fded1930b14066c7452a84673bda1c204ba1800206b46ec4'}
SIDE='41113e0fab7a56dae1fff371426b4cca6492449cd1fa59073515fdc0188617b5'
def _require(cond,why):
    if not cond:raise ValueError('extent76: '+why)
def _sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def _bytes(z,span):
    return struct.pack('<ii',*z.shape)+(z/span).astype('<f4').tobytes()
def validate(out,meta):
    p=Path(out)
    _require(json.loads((p/'scene_meta.json').read_text())==meta,'metadata diverged')
    _require((meta['scene_id'],meta['x_min'],meta['x_max'],meta['y_min'],meta['y_max'],meta['dx'],meta['dy'],meta['nx'],meta['ny'])==
             ('R3389476488',-40,465,-80,80,1,1,506,161),'bounds')
    z=np.load(p/'z_grid.npy',allow_pickle=False)
    _require(z.shape==(meta['ny'],meta['nx']) and z.dtype==np.dtype('<f4'),'invalid grid')
    _require(np.isfinite(z).all() and z.min()>=0 and z.max()<=meta['z_span'],'grid scale')
    _require(_bytes(z,meta['z_span'])==(p/'hfield.bin').read_bytes(),'binary grid mismatch')
    return True
def apply(out,meta):
    p=Path(out)
    _require(p.name.startswith('e65flight_') and not p.is_symlink() and not (p/'inputs.json').exists(),'expected temporary reset scene')
    _require(not (p/'terrain.xml').exists(),'must run before terrain.xml')
    for name,digest in OLD.items():
        f=p/name
        _require(f.is_file() and not f.is_symlink() and f.stat().st_nlink==1 and _sha(f)==digest,'not a clean input: '+name)
    _require(json.loads((p/'scene_meta.json').read_text())==meta,'source metadata changed')
    f=Path(__file__).with_name('east32.npy')
    _require(_sha(f)==SIDE,'invalid sidecar')
    add=np.load(f,allow_pickle=False)
    old=np.load(p/'z_grid.npy',allow_pickle=False)
    _require(add.shape==(161,32) and add.dtype==np.dtype('<f4') and old.shape==(161,474),'shape')
    z=np.concatenate([old,add],axis=1)
    _require(np.isfinite(z).all() and z.min()==0. and np.array_equal(old,z[:,:474]),'original changed')
    new=dict(meta,nx=z.shape[1],x_max=meta['x_min']+(z.shape[1]-1)*meta['dx'],z_span=float(z.max()))
    _require(new['z_span']==226.55206298828125,'z_span')
    np.save(p/'z_grid.npy',z,allow_pickle=False)
    (p/'hfield.bin').write_bytes(_bytes(z,new['z_span']))
    (p/'scene_meta.json').write_text(json.dumps(new,allow_nan=False))
    meta.update(new)
    validate(p,meta)
    return meta
