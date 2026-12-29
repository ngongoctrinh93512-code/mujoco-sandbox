from fit import vf,pf
import numpy as np
class ElectroThermal:
 def __init__(self,b,init_soc_pct=95.):
  self.b=b;self.reset(init_soc_pct)
 def reset(self,init_soc_pct=95.,temp=40.):
  self.soc_pct=init_soc_pct;self.C=temp;self.energy_wh=self.inst_power_kw=0.
 def voltage(self,s,i,t):return np.dot(self.b['volt'],vf(s,i,t))
 def step(self,dt,m,v,u,is_active):
  b=self.b
  self.inst_power_kw=max(2.,np.dot(b['power'],pf(m,v,u,is_active)))*getattr(self,'spin',1.)
  self.I=self.inst_power_kw*1000/54
  for _ in range(4):
   self.V=self.voltage(self.soc_pct,self.I,self.C)
   self.I=self.inst_power_kw*1000/max(38,self.V)
  h,k=b['thermal'];self.C+=dt*(h*(self.I/100)**2-k*(self.C-25))
  wh=self.inst_power_kw*dt/3.6;self.energy_wh+=wh
  drop=wh/b['wh_pct'];self.soc_pct=max(0.,self.soc_pct-drop)
  return dict(dsoc_pct=drop)
