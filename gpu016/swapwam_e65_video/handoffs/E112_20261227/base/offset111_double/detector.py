"""Streaming 10 Hz detector. No file access, terminal hook, future packets or counters."""
from math import hypot, isfinite

def distance(a,b):
    return hypot(a[0]-b[0],a[1]-b[1])

class Detector:
    def __init__(self, transport=60, local=35, far=90, near=45):
        if not (0 < local < transport and 0 < near < far):
            raise ValueError('inconsistent thresholds')
        self.transport,self.local,self.far,self.near=transport,local,far,near
        self.t=self.last=None
        self.home=self.anchors=self.active=self.away=None
        self.unknown=[]
        self.serial=0

    def site(self,p):
        if self.anchors is None:return 'unknown'
        x,y=(distance(p,n) for n in self.anchors)
        if min(x,y)>self.local or abs(x-y)<5:return 'unknown'
        return 'pickup' if x<y else 'drop'

    def emit(self,kind,**kwargs):
        self.output.append(dict(kind=kind,issued=self.t,**kwargs))

    def close(self,interrupted):
        a=self.active
        self.active=None
        if not a['ready']:return
        start,p,low=a['start'],a['p'],a['low']
        net=distance(p,a['at_low']) if low is not None else None
        end=self.t if interrupted else low
        if interrupted:kind='gap'
        elif a['crossed'] and net>=self.transport:kind='transport'
        elif a['offset']<=self.local and net<=self.local:kind='local'
        else:kind='uncertain'
        site=self.site(p) if kind=='local' else 'na'
        strong=(a['up']>=10 and a['down']>=10 and a['fall']>=2 and
                a['high']>=.7*round((end-start)*10))
        self.emit(kind,seq=a['seq'],start=start,end=end,net=net,max_offset=a['offset'],
                  site=site,strong=strong,high_frames=a['high'],fall=a['fall'],
                  high_seconds=.1*a['high'],home_start=distance(p,self.home))
        if self.away is not None:
            if kind=='transport':self.away['transfers']+=1
            if kind=='local' and distance(p,self.home)>=self.far:
                self.away['remote']=a['seq']
                self.away.update(low=0,near_zero=0,ring=0)
            if kind in ('gap','uncertain'):self.away['doubt']=True
        if kind=='transport':
            self.anchors=(p,a['at_low'])
            for seq,q in self.unknown:
                self.emit('site_update',seq=seq,site=self.site(q))
            self.unknown.clear()
        if site=='unknown' and self.anchors is None:self.unknown.append((a['seq'],p))

    def step(self,t,x,y,z,vup,q):
        """One packet. Time s, local metres, up-positive m/s, indicated kg. Only issued is actionable."""
        if not (isfinite(t) and isfinite(x) and isfinite(y)) or self.t is not None and t<=self.t:
            raise ValueError('clock or position')
        self.output=[]
        p=x,y
        if self.home is None:self.home=p
        self.t=t
        radius=distance(p,self.home)
        if self.away is None and radius>=self.far:
            self.away=dict(start=t,remote=0,low=0,transfers=0,doubt=False)
        valid=isfinite(q) and q>=0
        if self.last is not None and t-self.last>.5001:
            if self.active:self.close(True)
            if self.away:self.away['doubt']=True
        if valid:
            self.last=t
            self.observe(p,z,vup,q)
        if self.away:
            w=self.away
            if w['remote'] and self.near<=radius<=self.far:
                w['ring']+=1
                w['low']+=int(valid and q<=32)
                w['near_zero']+=int(valid and q<=5)
            if radius<=self.near:
                candidate=w['remote']>0 and not w['transfers'] and w['low']>=10 and not w['doubt'] and not self.active
                if candidate:
                    self.emit('return_review',seq=w['remote'],start=w['start'],near_zero=w['near_zero'],ring=w['ring'])
                    candidate=w['near_zero']>=10 and w['near_zero']>=.8*w['ring']
                self.emit('no_transfer_return' if candidate else 'home_entry',seq=w['remote'],
                          start=w['start'],transfers=w['transfers'],low_frames=w['low'],doubt=w['doubt'])
                self.away=None
        return tuple(self.output)

    def observe(self,p,z,vup,q):
        t=self.t
        if self.active is None:
            if q<40:return
            self.serial+=1
            self.active=dict(seq=self.serial,p=p,start=t,low=None,high=0,ready=False,offset=0.,
                crossed=False,up=0,down=0,floor=float('inf'),peak=-float('inf'),fall=0.,
                long=False,motion=False,hold=False)
        a=self.active
        if q<=32 or (a['low'] is not None and q<40):
            if a['low'] is None:
                a.update(low=t,at_low=p)
                if a['ready']:self.emit('low_candidate',seq=a['seq'],start=a['start'])
            if t-a['low']>=1.9999:self.close(False)
            return
        if a['low'] is not None and a['ready']:
            self.emit('low_rebound',seq=a['seq'],start=a['start'])
        a['low']=None
        d=distance(p,a['p'])
        a['offset']=max(a['offset'],d)
        if q>=40:
            a['high']+=1
            if isfinite(z):
                a['floor']=min(a['floor'],z)
                if z-a['floor']>=2:a['peak']=max(a['peak'],z)
                a['fall']=max(a['fall'],a['peak']-z)
            if isfinite(vup):
                a['up']+=int(vup>=.5)
                a['down']+=int(vup<=-.5)
        if t-a['start']<1.8999 or a['high']<12:return
        if not a['ready']:
            self.emit('high',seq=a['seq'],start=a['start'],site=self.site(a['p']))
            a['ready']=True
        if d>=self.transport and q>=40 and not a['crossed']:
            self.emit('moving_loaded',seq=a['seq'],start=a['start'])
            a['crossed']=True
        if a['offset']<=self.local:
            if t-a['start']>=7.9999 and not a['long']:
                self.emit('extended',seq=a['seq'],start=a['start'],site=self.site(a['p']))
                a['long']=True
            if (not a['hold'] and a['offset']<=25 and t-a['start']>=19.9999 and
                    a['high']>=.7*(1+round((t-a['start'])*10))):
                self.emit('slow_hold',seq=a['seq'],start=a['start'],site=self.site(a['p']))
                a['hold']=True
            if (not a['motion'] and a['up']>=10 and a['down']>=10 and a['fall']>=2 and
                    a['high']>=.7*(1+round((t-a['start'])*10))):
                self.emit('rise_fall',seq=a['seq'],start=a['start'],site=self.site(a['p']))
                a['motion']=True
