"""Streaming measurement only. No ground truth, reward updates, order IDs or solver contacts."""
import numpy as np
from detector import Detector
class LoadStream:
    def __init__(self):
        self.det=Detector()
        self.events=[]
        self.last=None;self.valid=False;self.q=0.;self.high=False;self.moving=False
        self.low=False;self.rebounds=0;self.confirmed=False
    def packet(self,t,x,y,z,vz,kg):
        if self.last is not None and t<=self.last:raise ValueError('nonmonotone')
        if not all(np.isfinite(v) for v in (t,x,y)):raise ValueError('position')
        self.valid=bool(np.isfinite(kg) and kg>=0)
        self.q=float(kg) if self.valid else 0.
        self.last=t
        packets=self.det.step(t,x,y,z,vz,kg)
        for e in packets:
            self.events.append(e)
            k=e['kind']
            if k=='high':self.high=True;self.moving=False;self.low=False
            if k=='moving_loaded':self.moving=True
            if k=='low_candidate':self.low=True
            if k=='low_rebound':self.low=False;self.rebounds+=1
            if k=='transport':self.confirmed=True
            if k in ('transport','uncertain','gap','local'):self.high=self.moving=self.low=False
        return packets
    def features(self,now):
        if self.last is None:return np.zeros(8,np.float32)
        if now<self.last-2.e-5:raise ValueError('future')
        age=max(0.,now-self.last)
        valid=self.valid and age<=.15
        return np.asarray([valid,self.q if valid else 0.,age,self.high,self.moving,self.low,self.rebounds,self.confirmed],np.float32)
