"""No map or target coordinates. Streaming observer for movement around the last known pickup."""
import sys
from pathlib import Path
from math import hypot, isfinite
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'E73/anomaly'))
from detector import Detector

class Sites:
    def __init__(self):
        self.engine=Detector()
        self.anchor=self.idle=None
        self.history={}
        self.sent=False
        self.axis=None
        self.previous=None
    def step(self,t,x,y,z,vxy,vup,q):
        self.history[t]=(x,y,z)
        if self.previous is not None and t-self.previous>.2:self.idle=None
        self.previous=t
        messages=[]
        def compare(p,kind):
            a,b,c=self.anchor
            d=hypot(p[0]-a,p[1]-b)
            if 10<=d<=50:
                messages.append(dict(kind=kind,issued=t,radius=d,dz=(p[2]-c if isfinite(p[2]-c) else None),prior=self.when))
        if self.anchor is not None:
            dist=hypot(x-self.anchor[0],y-self.anchor[1])
            if self.axis is not None:
                a,b,u,v=self.axis
                progress=(x-a)*u+(y-b)*v
                self.best=max(self.best,progress)
                if dist<=35:self.reached=True
                if dist<=50 and self.reached and not self.back and self.best-progress>=10 and 0<=q<=32:
                    messages.append(dict(kind='reverse',issued=t,radius=dist,dz=(z-self.anchor[2] if isfinite(z-self.anchor[2]) else None),prior=self.when))
                    self.back=True
            if not self.sent and 10<=dist<=35 and 0<=vxy<=1.5 and abs(vup)<=1.2 and 0<=q<=32:
                if self.idle is None:self.idle=t
                if t-self.idle>=1.4999:
                    compare((x,y,z),'slow')
                    self.sent=True
            else:self.idle=None
        for event in self.engine.step(t,x,y,z,vup,q):
            k=event['kind']
            if k not in ('high','moving_loaded','transport'):continue
            if k=='high':self.axis=None
            point=self.history[event['start']]
            if self.anchor is not None:compare(point,k)
            if k=='transport':
                self.anchor=point
                self.when=t
                n=hypot(point[0]-x,point[1]-y)
                self.axis=(x,y,(point[0]-x)/n,(point[1]-y)/n) if n>50 else None
                self.best=0
                self.reached=self.back=False
                self.sent=False
                self.idle=None
                self.history={t:(x,y,z)}
        return messages
