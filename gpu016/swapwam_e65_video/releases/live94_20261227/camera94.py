"""Synthetic FPV and nadir. No map, waypoint, tag, segmentation, contact or future signal for the reader."""
import numpy as np
import mujoco as mj
from collections import deque
from gymnasium import spaces
import gymnasium as gym
from env84 import Visual84
N=9
SIDE=128
class Gimbal:
    def __init__(self):self.ren=None
    def frame(self,e):
        if self.ren is None:
            self.ren=mj.Renderer(e._model,height=SIDE,width=SIDE)
            self.opt=mj.MjvOption();mj.mjv_defaultOption(self.opt)
            self.opt.sitegroup[:]=0
        u=np.asarray(e._data.xpos[e._uav_body_id],float)
        # Stabilized along the return direction in the historical launch coordinate system.
        # The true pad and active tracker are never queried for this orientation.
        def image(pitch,shift):
            cam=mj.MjvCamera();mj.mjv_defaultFreeCamera(e._model,cam)
            cam.elevation=pitch;cam.azimuth=180.;cam.distance=10.
            a=np.deg2rad(pitch)
            cam.lookat[:]=u+np.array(shift)+10.*np.array([-np.cos(a),0.,np.sin(a)])
            self.ren.update_scene(e._data,camera=cam,scene_option=self.opt)
            for lens in self.ren.scene.camera:
                f=lens.frustum_near*np.tan(np.deg2rad(36.))
                lens.frustum_top=f;lens.frustum_bottom=-f
            return self.ren.render().copy()
        return np.concatenate([image(-26.,[-.55,0.,-.56]),image(-89.9,[0.,0.,-.55])],axis=1)
    def close(self):
        if self.ren is not None:self.ren.close();self.ren=None
def split(o,mode):
    if mode not in ('meter','still','video'):raise ValueError(mode)
    if mode=='video':return o
    rgb=o['live_rgb'];valid=o['live_mask'].astype(bool)
    pix=np.zeros_like(rgb)
    if mode=='still' and valid.any():pix[valid]=rgb[-1]
    return {**o,'live_rgb':pix}
class Live94(gym.Wrapper):
    def __init__(self,case,mode='video'):
        super().__init__(Visual84(case))
        self.mode=mode;self.gimbal=Gimbal();self.recent=deque(maxlen=N)
        d=dict(self.env.observation_space.spaces)
        self.observation_space=spaces.Dict({**d,'live_rgb':spaces.Box(0,255,(N,SIDE,2*SIDE,3),np.uint8),
            'live_mask':spaces.MultiBinary(N),'live_age':spaces.Box(0,2.01,(N,),np.float32)})
    def convert(self,o):
        ts=float(o['clocks'][1])
        if int(o['phase'])==6:
            e=self.env.env.e
            assert abs(ts-e._t_s)<2.e-5
            if self.recent and not 0<ts-self.recent[-1][0]<=.2501:self.recent.clear()
            self.recent.append((ts,self.gimbal.frame(e)))
        else:self.recent.clear()
        pic=np.zeros((N,SIDE,2*SIDE,3),np.uint8);age=np.zeros(N,np.float32);valid=np.zeros(N,np.int8)
        for j,(t,frame) in enumerate(reversed(self.recent),1):
            assert 0<=ts-t<2.01
            pic[-j]=frame;age[-j]=ts-t;valid[-j]=1
        return split(dict(o,live_rgb=pic,live_mask=valid,live_age=age),self.mode)
    def reset(self,**kw):
        self.recent.clear();self.gimbal.close()
        o,info=self.env.reset(**kw)
        return self.convert(o),info
    def step(self,action):
        o,r,d,t,info=self.env.step(action)
        return self.convert(o),r,d,t,info
    def close(self):
        self.gimbal.close();self.env.close()
