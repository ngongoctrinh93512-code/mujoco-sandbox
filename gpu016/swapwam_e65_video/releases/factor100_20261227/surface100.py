from pathlib import Path
import numpy as np,json,struct,os
def shift(out,meta,params):
    delta=params['delta'];d=params['d']
    if not delta:return
    assert out.name.startswith('e65flight_') and not out.is_symlink()
    for f in ('z_grid.npy','hfield.bin'):
        assert not (out/f).is_symlink() and (out/f).stat().st_nlink==1
    original=np.load(out/'z_grid.npy')
    x=meta['x_min']+np.arange(meta['nx'])*meta['dx']
    y=meta['y_min']+np.arange(meta['ny'])*meta['dy']
    t=np.clip((x-d+160.)/100.,0.,1.)
    z=(original+delta*(3*t**2-2*t**3)).astype('<f4')
    assert 0<=z.min() and z.max()<=meta['z_span']+.001 and np.array_equal(z[:,t==0],original[:,t==0])
    for k,v in [('real_A',0.),('real_B',delta)]:
        a,b,c=meta[k]
        m=(y[:,None]-b)**2+(x-a)**2<=9.
        assert m.sum()>15 and abs(z[m].astype(float)-c-v).max()<.0001
        meta[k][2]+=v
    meta['pad_B'][2]+=delta
    # MuJoCo maps every height field to its own min and max on load.
    assert z.min()==0.
    meta['z_span']=float(z.max())
    np.save(out/'z_grid.npy',z)
    (out/'hfield.bin').write_bytes(struct.pack('<ii',*z.shape)+(z/meta['z_span']).astype('<f4').tobytes())
def apply(out,meta,case,p):
    root=Path(__file__).resolve().parent
    item=json.loads((root/'inputs100.json').read_text())[case]
    mode=root.name.split('_')[-1]
    assert mode in ('surface','nav','double')
    if mode!='nav':shift(out,meta,item)
    if mode!='surface':p.update(item['nav'])

