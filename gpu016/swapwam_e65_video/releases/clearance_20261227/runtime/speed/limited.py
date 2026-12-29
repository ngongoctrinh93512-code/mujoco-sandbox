"""Experimental observation adapter. No engine, route oracle or future sample argument."""
from collections import deque
import numpy as np
from scipy.spatial import cKDTree

class LocalHistory:
    def __init__(self):
        self.past=deque(maxlen=5)
        self.frames=deque(maxlen=17)
        self.end=-np.inf
    def finish(self,stop,xy,h,r):
        if not (np.isfinite(stop) and stop>self.end and (not self.frames or stop>=self.frames[-1][0])):raise ValueError("noncausal finish")
        if xy.shape!=(len(r),2) or r.shape!=h.shape or h.ndim!=1:raise ValueError("shape")
        if not (np.isfinite(h-r).all() and np.all((r>=.1)&(r<=59.3))):raise ValueError("invalid prefiltered range")
        self.past.append((cKDTree(xy,copy_data=True),np.array(h-r,copy=True)))
        self.end=stop
        self.frames.clear()
    def video(self,clock,stamp,rgb):
        if not (np.isfinite(clock) and self.end<stamp<=clock and (not self.frames or stamp>self.frames[-1][0])):raise ValueError("frame time")
        if rgb.dtype!=np.uint8 or rgb.shape!=(128,256,3):raise ValueError("raw frame")
        self.frames.append((stamp,rgb.copy()))
    def clip(self,clock):
        if not np.isfinite(clock):raise ValueError("clock")
        if not self.frames:return None
        stamps=np.array([s for s,v in self.frames])
        if stamps[-1]>clock:raise ValueError("future frame")
        if len(stamps)<17 or clock-stamps[-1]>.25 or not np.allclose(np.diff(stamps),.25,atol=.025):return None
        return np.stack([v for s,v in self.frames])
    def read(self,clock,xy,h):
        if not np.isfinite(clock) or clock<=self.end:raise ValueError("future pass")
        if xy.shape!=(len(h),2) or not np.isfinite(h).all():raise ValueError("position")
        b=np.full((len(h),5),np.nan)
        for i,(tree,z) in enumerate(self.past):
            dist,ind=tree.query(xy)
            good=dist<=3
            b[good,i]=z[ind[good]]
        n=np.isfinite(b).sum(1)
        hat=np.full(len(h),np.nan);spread=hat.copy()
        supported=n>0
        if supported.any():
            vals=b[supported]
            hat[supported]=h[supported]-np.nanmedian(vals,axis=1)
            spread[supported]=np.nanmax(vals,axis=1)-np.nanmin(vals,axis=1)
        consistent=(n>=3)&(spread<=2)
        return hat,n,spread,consistent
