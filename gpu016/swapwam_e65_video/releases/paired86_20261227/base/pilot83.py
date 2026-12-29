"""Two-stage finite-horizon policy. No engine state is passed to this module."""
import numpy as np
OPTIONS=((0.,0.,0.),(1.,0.,0.),(-1.,0.,0.),(0.,1.5,2.),(0.,-1.5,2.))
def action(x,mask,target):
    for j,(now,want) in enumerate(zip(x[16:19],OPTIONS[target])):
        if abs(now-want)>.01:
            k=[[1,2],[4,3],[6,5]][j][int(want>now)]
            assert mask[k],(x,target,k)
            return k
    return 0
def frames(o):
    # Centroid, spread, and change of fiducial appearance from observed pixels only.
    v=[]
    for j in np.flatnonzero((o['tag_kind']==1)&(o['tag_mask']==1)):
        im=o['tag_rgb'][j,160:480,160:480].astype(np.int16)
        y,x=np.where((im[:,:,0]-im[:,:,1]>70)&(im[:,:,2]-im[:,:,1]>70))
        if len(y)>=12:v.append(np.array([x.mean()-159.5,y.mean()-159.5,np.std(x),np.std(y)]))
    return np.r_[v[-1],v[-1]-v[0],len(v)] if v else None
def predict(model,s,z):
    m=model[str(s)]
    x=np.clip((np.array(z)-m['center'])/np.array(m['scale']),-3,3)
    return np.asarray(m['coef'])@np.r_[1.,x]
class Pilot:
    def __init__(self,policy):
        self.policy=policy;self.vision=np.zeros(9);self.events=[];self.samples=[];self.img_time=-1
    def step(self,o):
        if o['mask'][12]:return 12
        if o['tag_kind'][-1]==1 and o['tag_age'][-1]<.2:
            v=frames(o)
            if v is not None and v[-1]>=2:self.vision=v;self.img_time=float(o['clocks'][1])
        x=o['instruments']
        if o['phase']!=6 or not o['mask'][0]:return 0
        self.samples.append(float(x[7]))
        s=len(self.events);p=1-float(x[0])/float(x[11])
        if s<2 and p>=(.10,.55)[s]:
            z=np.r_[x[1:7],np.median(self.samples[-12:]),x[9:11],x[11:13],x[16:19],self.vision].astype(float).tolist()
            a=int(np.argmax(predict(self.policy,s,z))) if isinstance(self.policy,dict) else int(self.policy[s])
            self.events.append(dict(s=s,z=z,a=a,progress=p,clock=float(o['clocks'][1]),image_time=self.img_time))
        return action(x,o['mask'],self.events[-1]['a']) if self.events else 0
