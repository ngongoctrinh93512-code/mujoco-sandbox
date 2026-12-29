"""A causal packet observer. All positions in the same local metre frame.
E73 Detector is imported as a dependency; the caller sets its module path."""
from math import isfinite,atan2,degrees,hypot,nan
from detector import Detector
def dist(a,b):return hypot(a[0]-b[0],a[1]-b[1])
def angle(a,b):return abs((a-b+180)%360-180)
def profile(origin,target,samples):
    """Only called after the prior journey is complete."""
    m=Trace(origin,target,{},None)
    for i,p in samples:m.step(i,p)
    return m.out
class Trace:
    def __init__(self,origin,target,old,kind):
        self.source=origin;self.target=target;self.old=old;self.kind=kind
        self.L=dist(target,origin);self.u=((target[0]-origin[0])/self.L,(target[1]-origin[1])/self.L) if self.L>=60 else None
        self.out={};self.mind=float('inf');self.h={}
    def snap(self,i,p,gate,lateral,progress,d):
        x,y,h,speed,direction,echo,mode=p;old=self.old.get(gate,{})
        z=dict(i=i,d=d,progress=progress,lateral=lateral,h=h,speed=speed,direction=direction,echo=echo,mode=mode)
        for k in ['lateral','h','speed','direction','echo','mode']:
            a,b=z[k],old.get(k,nan)
            z['delta_'+k]=angle(a,b) if k=='direction' else abs(a-b)
        self.out[gate]=z
    def step(self,i,p):
        if self.u is None:return
        u,v=self.u;x=p[0]-self.source[0];y=p[1]-self.source[1]
        progress=(x*u+y*v)/self.L;lateral=u*y-v*x;d=dist(p,self.target)
        self.h[i]=p[4]
        if self.kind=='hook' and 'exit20' not in self.out and hypot(x,y)>=20:
            self.snap(i,p,'exit20',lateral,progress,d)
            previous=self.old.get('q25',{}).get('mode',nan)
            self.out['exit20'].update(previous_q25_mode=previous,review=bool(previous==4 and p[6]==1))
        for gate,q in [('q25',.25),('q50',.50),('q75',.75)]:
            if gate not in self.out and progress>=q:self.snap(i,p,gate,lateral,progress,d)
        if d<=40 and 'circle' not in self.out:self.snap(i,p,'circle',lateral,progress,d)
        if 'circle' in self.out:
            self.mind=min(self.mind,d)
            if d-self.mind>=10 and 'outward' not in self.out:self.snap(i,p,'outward',lateral,progress,d)
            if i-20>=self.out['circle']['i'] and angle(p[4],self.h.get(i-20,nan))>=90 and 'turn' not in self.out:
                self.snap(i,p,'turn',lateral,progress,d)
class Blind:
    def __init__(self,rid,old=None):
        self.rid=rid;self.old=old;self.det=Detector();self.buf=[];self.hook=self.drop=None;self.since=0
        self.echo=-99;self.e=nan;self.curr=0;self.issued=[];self.done=[];self.failed=[]
    def begin(self,which,origin):
        if not self.old:return None
        return Trace(origin,self.old[which],self.old[which+'_profile'],which)
    def step(self,x,y,h,speed,vup,load,rad,src,mode):
        first_message=len(self.issued)
        i=len(self.buf);direction=nan
        if i>=10 and dist((x,y),self.buf[i-10])>=2:
            direction=degrees(atan2(y-self.buf[i-10][1],x-self.buf[i-10][0]))
        if src==6 and .1<=rad<=59.3:self.echo=i;self.e=rad
        p=(x,y,h,speed,direction,self.e if i-self.echo<=10 else nan,mode)
        self.buf.append(p)
        if i==0:self.hook=self.begin('hook',p)
        ev=self.det.step(i/10,x,y,h,vup,load)
        for e in ev:
            if e['kind']=='moving_loaded':
                self.loaded_since=i
                self.drop=self.begin('drop',self.buf[round(10*e['start'])])
            elif e['kind'] in ('gap','uncertain') and self.drop is not None:
                self.failed.append((i,'drop',self.drop.out));self.drop=None
        for m in [self.hook if self.drop is None else self.drop]:
            if m is None:continue
            if m.kind=='hook' and not (self.det.active is None and 0<=load<=32):continue
            if m.kind=='drop' and not load>=40:continue
            before=len(m.out);m.step(i,p)
            if len(m.out)>before:
                for key,item in m.out.items():
                    if item['i']==i:self.issued.append((i,self.curr+1,m.kind,key,item))
        for e in ev:
            if e['kind']!='transport':continue
            j=round(10*e['start']);k=round(10*e['end']);self.curr+=1
            self.done.append(dict(lap=self.curr,j=j,k=k,issued=i,hook=self.hook,drop=self.drop,old=self.old))
            def completed(which,a,b):
                return profile(self.buf[a],self.buf[b],((ix,self.buf[ix]) for ix in range(a if which=='hook' else self.loaded_since,b+1)))
            self.old=dict(rid=self.rid,lap=self.curr,hook=self.buf[j],drop=self.buf[k],hook_profile=completed('hook',self.since,j),drop_profile=completed('drop',j,k))
            self.since=i;self.hook=self.begin('hook',p);self.drop=None

        return tuple(self.issued[first_message:])
