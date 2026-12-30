"""Bring the existing terminal screw flux and provisional DS125L shape into the new workspace. No flight spacing enters."""
import json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent; g=json.load(open(D.parent/'physics.json'))
old=D.parents[1]/'spread_dem_v5_20261230/hardware_v6/main'
Q=g['Q']; RPM=g['rpm']; rng=np.random.default_rng(240)
arr=np.zeros((2,len(Q),len(RPM),1024,7))
for a in [40,80,120]:
 data=np.vstack([np.loadtxt(p) for p in sorted(old.glob(f'{a}_*_-1.dat'))])
 np.savetxt(D/f'screw{a}.txt',data[:,[4,3,7,6,5]],fmt='%.7g')
 for n in (600,900,1200):
  x=np.vstack([np.loadtxt(p) for p in sorted(old.glob(f'{a}_*_{n}.dat'))])
  for j,r in enumerate(RPM):
   if n!=min([600,900,1200],key=lambda t:abs(t-r)):continue
   for i,q in enumerate(Q):
    if a!=(40 if q<=.9 else (80 if q<=1.35 else 120)):continue
    for k in range(2):
     a0=x[rng.integers(0,len(x),1024),2:8]
     a0[:,3:]*=r/n
     arr[k,i,j,:,:6]=a0
     ds=np.array(g['size_mm'])*.001;w=ds**3*g['number_fraction'][k]
     arr[k,i,j,:,6]=rng.choice(ds,1024,p=w/w.sum())
np.savez(D/'preview.npz',Q=Q,rpm=RPM,samples=arr,synthetic_interface=True)
