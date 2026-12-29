"""Synthetic optical landmarks in an actual MuJoCo nadir frame. This file separates world rendering and recognition."""
import numpy as np
import mujoco as mj
from scipy import ndimage
import hashlib
SIDE=320
F=.5*SIDE/np.tan(np.deg2rad(22.5))
GAP=3.6
RAISE=.20
class Camera:
    def __init__(self):
        self.renderer=None;self.size=None
    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None
    def sense(self,e,pos,centers,enabled):
        # ONLY renderer uses the physical locations. Use the scene depth buffer, not a 2D overlay.
        size=SIDE if self.key=='B' else SIDE*2
        if self.size!=size or self.renderer is None:
            self.close()
            self.size=size
            e._model.vis.global_.fovy=float(2*np.rad2deg(np.arctan(size*.5/F)))
            self.renderer=mj.Renderer(e._model,height=size,width=size)
        ren=self.renderer
        cam=mj.MjvCamera();mj.mjv_defaultFreeCamera(e._model,cam)
        cam.distance=10.;cam.elevation=-90.;cam.azimuth=0.
        cam.lookat[:]=pos+[0.,0.,-10.45]
        # Sites are decorative only. Hide all sites while preserving all physical geometries.
        opt=mj.MjvOption();mj.mjv_defaultOption(opt);opt.sitegroup[:]=0
        ren.update_scene(e._data,camera=cam,scene_option=opt)
        scene=ren.scene
        for name,p in centers.items():
            if name not in enabled:continue
            for x in (-1.,1.):
                for y in (-1.,1.):
                    assert scene.ngeom<scene.maxgeom
                    geom=scene.geoms[scene.ngeom]
                    loc=p+np.array([x*GAP/2,y*GAP/2,RAISE])
                    color=[1.,0.,1.,1.] if name=='B' else [0.,1.,1.,1.]
                    mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_BOX,np.array([.17,.17,.012]),loc,np.eye(3).ravel(),np.array(color,dtype=np.float32))
                    geom.emission=1.
                    scene.ngeom+=1
        return ren.render().copy()
def detect(rgb,pos,name):
    size=SIDE if name=='B' else SIDE*2
    if rgb.shape!=(size,size,3) or rgb.dtype!=np.uint8 or name not in ('A','B'):raise ValueError('invalid view')
    a,b,c=rgb.astype(np.int16).transpose(2,0,1)
    if name=='A':a,b=b,a
    mask=(a-b>70)&(c-b>70)
    labels,n=ndimage.label(mask)
    hits=[]
    for i,sl in enumerate(ndimage.find_objects(labels),1):
        h,w=sl
        if h.start<1 or w.start<1 or h.stop>=size-1 or w.stop>=size-1:continue
        y,x=np.where(labels[sl]==i)
        if len(x)<4 or max(np.ptp(x),np.ptp(y))>26:continue
        hits.append([h.start+y.mean()+.5,w.start+x.mean()+.5])
    if len(hits)!=4:return None
    q=np.array(hits)
    span=np.ptp(q,axis=0)
    if min(span)<15 or abs(span[0]-span[1])>2.5:return None
    center=q.mean(0)
    if len(set(map(tuple,np.sign(q-center))))!=4 or np.max(np.abs(abs(q-center)-span*.5))>1.5:return None
    scale=GAP/np.mean(span)
    zcam=pos[2]-.45
    return np.r_[pos[:2]+(size*.5-center)*scale,zcam-F*scale-RAISE]
class Sight:
    def __init__(self):
        self.next=-1.;self.log=[];self.shots=[];self.lock=None;self.window=[];self.rgb=[]
    def observe(self,t,pos,rgb,name):
        p=detect(rgb,pos,name)
        self.log.append([t,*pos,None if p is None else p.tolist(),hashlib.sha256(rgb.tobytes()).hexdigest()])
        self.next=t+.25
        if len(self.rgb)<1 or (p is not None and len(self.window)<3):self.rgb.append(rgb)
        if p is None:return
        self.shots.append((t,p))
        self.window=[q for stamp,q in self.shots if t-stamp<=1.25]
        if len(self.window)>=3 and np.max(np.ptp(self.window[-3:],axis=0))<.7:
            self.lock=np.median(self.window[-3:],axis=0)

