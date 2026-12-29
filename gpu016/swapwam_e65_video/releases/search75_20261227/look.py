"""Search over a previously visited pickup. Only an RGB frame, clock, pose and previous pad are passed here."""
import numpy as np
def estimate(rgb):
    if rgb.shape!=(128,128,3) or rgb.dtype!=np.uint8:raise ValueError('frame')
    r,g,b=rgb.astype(float).transpose(2,0,1)
    y,x=np.where((r-g>50)&(b-g>50))
    if len(x)<8:return None
    span=1+int(np.ptp(y))
    if span<8 or span>72 or np.ptp(x)>10 or min(x)<2 or min(y)<2 or max(y)>125 or max(x)>125:return None
    # Known length of the marked bundle in this controlled experiment.
    scale=4.5/span
    return np.array([(63.5-(y.max()+y.min())/2)*scale+.193+.008727*scale*154.51,(63.5-x.mean())*scale,scale*154.51+.95])
class Look:
    def __init__(self,prev,side):
        self.prev=prev.copy();self.next=0.;self.index=-1;self.lock=False
        self.plan=np.array([[0,0,49],[20,side*20,49],[20,-side*20,49],[-20,-side*20,49],[-20,side*20,49],[0,0,49]],float)+prev
        self.log=[];self.seen=[];self.target=self.plan[0].copy();self.expired=False;self.images=[]
    def sense(self,t,x,v,rgb):
        self.next=t+.25
        if not self.log:self.start=t
        p=estimate(rgb)
        self.images.append(rgb.copy())
        if p is not None:
            pt=x[:2]+p[:2]
            self.seen.append((t,pt.copy()))
            pts=[q for u,q in self.seen if t-u<=1.01]
            if len(pts)>=2 and np.linalg.norm(pts[-1]-pts[-2])<3:
                self.target[:2]=np.median(pts,axis=0)
                self.index=-2
                if len(pts)>=3 and np.linalg.norm(p[:2])<.9 and np.linalg.norm(v[:2])<.8:
                    self.lock=True
        if self.index==-1 and np.linalg.norm(x-self.plan[0])<1.6:self.index=0
        if self.index>=0 and np.linalg.norm(x-self.target)<2:
            if self.index+1<len(self.plan):
                self.index+=1;self.target=self.plan[self.index].copy()
            else:self.expired=True
        if t-self.start>65.:self.expired=True
        self.log.append([t,*x,*v,self.index,*self.target,int(self.lock),*(p.tolist() if p is not None else [None]*3)])

