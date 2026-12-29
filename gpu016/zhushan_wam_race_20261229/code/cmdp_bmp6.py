"""Blender hook to preserve RGB before temporally predictive compression."""
from pathlib import Path
import bpy,os
@bpy.app.handlers.persistent
def prepare(scene):
    for s in bpy.data.scenes:
        s.render.use_motion_blur=False
        s.render.use_compositing=False
        if hasattr(s.render,'compositor_device'):s.render.compositor_device='CPU'
@bpy.app.handlers.persistent
def save(scene,depsgraph=None):
    i=int(scene.frame_current)-1
    assert i>=0 and not scene.render.use_motion_blur
    p=Path(scene.render.frame_path(frame=scene.frame_current))
    raw=p.read_bytes()
    assert raw[:2]==b'BM'
    (Path(os.environ['POSE_DIR'])/f'{i}.bmp').write_bytes(raw)
bpy.app.handlers.load_post.append(prepare)
bpy.app.handlers.render_write.append(save)
