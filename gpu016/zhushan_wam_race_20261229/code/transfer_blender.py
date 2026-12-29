"""Portable read-only TerrainV26 reader for Blender's Python (NumPy only).
Grid creation runs separately with the original SciPy filters."""
import numpy as np,sys,types,os
from pathlib import Path

def linear(a, coords, order, mode, prefilter):
    assert order==1 and mode=='nearest' and not prefilter
    y,x=coords
    iy,ix=y.astype(int),x.astype(int)
    jy,jx=np.minimum(iy+1,a.shape[0]-1),np.minimum(ix+1,a.shape[1]-1)
    v,u=y-iy,x-ix
    return (1-v)*((1-u)*a[iy,ix]+u*a[iy,jx])+v*((1-u)*a[jy,ix]+u*a[jy,jx])

if __name__=='__main__':
    pkg=Path(os.environ['BASE'])/'src/scene_builder_pkg'
    src=(pkg/'terrain_v26.py').read_text()
    cut='from scipy.ndimage import gaussian_filter, map_coordinates'
    assert src.count(cut)==1
    t=types.ModuleType('terrain_v26')
    t.map_coordinates=linear
    t.__file__=str(pkg/'terrain_v26.py')
    sys.modules[t.__name__]=t
    exec(compile(src.replace(cut,''),t.__file__,'exec'),t.__dict__)
    import bpy
    @bpy.app.handlers.persistent
    def cpu_only(_):
        for scene in bpy.data.scenes:
            if hasattr(scene.render,'compositor_device'):
                scene.render.compositor_device='CPU'
            scene.render.use_compositing=False
    bpy.app.handlers.load_post.append(cpu_only)
