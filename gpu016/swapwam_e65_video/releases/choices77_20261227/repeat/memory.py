"""Causal selection with an append-only bank. No outcome, phase label, route endpoint or future timestamp input."""
from pathlib import Path
import sys
import numpy as np
from pyproj import Geod
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(R/'E73/anomaly'))
from detector import Detector
G=Geod(ellps='WGS84')
def gates(line):
    return np.r_[20.,np.arange(40,101,10) if line=='short' else np.arange(80,261,30)]
def profile(samples,line,origin):
    # columns x y z speed climb t lon lat mode
    a=samples[:,:6].copy()
    a[:,:3]-=a[0,:3];a[:,5]-=origin
    r=np.maximum.accumulate(np.hypot(a[:,0],a[:,1]))
    goal=gates(line)
    if r[-1]<goal[-1]:return None
    i=np.searchsorted(r,goal)
    # The raw radius immediately before a crossing can be lower than the running maximum.
    p=np.hypot(a[i-1,0],a[i-1,1]);q=np.hypot(a[i,0],a[i,1])
    w=((goal-p)/(q-p))[:,None]
    nodes=a[i-1]+w*(a[i]-a[i-1])
    seconds=np.arange(1,21 if line=='short' else 36)
    if a[-1,5]<seconds[-1] or not np.isfinite(nodes).all():return None
    clock=np.stack([np.interp(seconds,a[:,5],a[:,j]) for j in range(5)],axis=1)
    if not np.isfinite(clock).all():return None
    return nodes,clock

def latest(bank,lon,lat,radius=10):
    if not bank:return []
    x=np.array([r['lon'] for r in bank]);y=np.array([r['lat'] for r in bank])
    d=G.inv(x,y,np.full_like(x,lon),np.full_like(y,lat))[2]
    return [(bank[i],float(d[i])) for i in np.flatnonzero(d<=radius)]

def average(items):
    return tuple(np.median(np.stack(block),axis=0) for block in zip(*items))

class Replay:
    def __init__(self,line,bank,rid,epoch):
        self.line,self.bank,self.rid,self.epoch=line,bank,rid,epoch
        self.detector=Detector()
        self.samples=[]
        self.attempts=[];self.complete=[]
        self.pending=None
    def feed(self,x,y,z,v,up,t,lon,lat,mode,kg):
        t=round(t,3)
        self.samples.append([x,y,z,v,up,t,lon,lat,int(mode)])
        for event in self.detector.step(t,x,y,z,up,kg):
            kind=event['kind']
            if kind=='high':
                i=round(event['start']*10)
                x0,y0,z0,_,_,_,a,b,_=self.samples[i]
                near=latest(self.bank,a,b)
                info=dict(key=self.rid+'.'+str(event['seq']),rid=self.rid,high=t,start=event['start'],
                          available=len(near),mode=int(mode))
                choices={}
                if near:
                    prev,dist=near[-1]
                    info['radius']=dist
                    choices['last']=[prev]
                    other=[r for r,_ in near if r['rid']!=self.rid]
                    if other:choices['prior_sortie']=other[-1:]
                    choices['median3']=[r for r,_ in near[-3:]]
                    same=[r for r,_ in near[-5:] if r['mode']==mode]
                    choices['mode']=[same[-1] if same else prev]
                self.pending=dict(info=info,choices=choices,near=near[-5:],i=i,a=a,b=b)
                self.attempts.append(info)
            if kind in ('local','transport','gap','uncertain'):
                p=self.pending
                assert p and p['info']['key']==self.rid+'.'+str(event['seq'])
                self.pending=None
                info=p['info'];info['outcome']=kind
                if kind!='transport':continue
                u=profile(np.array(self.samples[p['i']:round(event['end']*10)+1]),self.line,info['high'])
                info['valid']=u is not None
                if u is None:continue
                record=dict(key=info['key'],rid=self.rid,mode=info['mode'],lon=p['a'],lat=p['b'],
                            confirmed=self.epoch+round(t*1000),prediction=u)
                self.complete.append((p,record))
                self.bank.append(record)
        p=self.pending
        if p and p['near'] and 'gate' not in p['info']:
            x0,y0,z0=self.samples[p['i']][:3]
            if np.hypot(x-x0,y-y0)>=20:
                rows=np.array(self.samples[p['i']:])
                r=np.hypot(rows[:,0]-x0,rows[:,1]-y0)
                i=np.argmax(r>=20)
                point=rows[i-1,:4]+(rows[i,:4]-rows[i-1,:4])*(20-r[i-1])/(r[i]-r[i-1])
                point[:3]-=[x0,y0,z0]
                if not np.isfinite(point).all():return
                p['info']['gate']=t
                def metric(r):
                    diff=(r[0]['prediction'][0][0,:4]-point)/[5.,5.,5.,1.5]
                    return diff@diff
                p['choices']['closest20']=[min(p['near'][::-1],key=metric)[0]]
                p['choices']['height20']=p['choices']['last']
                p['offset']=point[2]-p['choices']['last'][0]['prediction'][0][0,2]
