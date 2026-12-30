"""Check unilateral normal rebound in the wall frame, then compare rotor runs."""
from .test_rail import ROOT, M, CASES
import csv
import json
import math
import numpy as np


def theory(k,c):
    z=c/(2*math.sqrt(k*M))
    t=2*math.acos(z)/math.sqrt((k/M)*(1-z*z))
    return math.exp(-c*t/(2*M)),t


def single(k,c,dt,phase,incoming=5.):
    # Positive v compresses the spring. First force evaluation after contact.
    overlap=incoming*dt*phase
    v=incoming
    peak=0.
    for step in range(10000):
        f=max(0.,k*overlap+c*v) if overlap>0. else 0.
        peak=max(peak,overlap)
        if f==0. and v<0.:
            return -v/incoming,peak
        v-=f*dt/M
        overlap+=dt*v
    raise RuntimeError('Contact failed to separate')


def save(file,rows):
    with (ROOT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def micro():
    rows=[]
    for name,(k,c) in CASES.items():
        e,t=theory(k,c)
        for us in (3.5,2.,1.,.5,.05):
            s=np.array([single(k,c,us*1e-6,i/100) for i in range(1,101)])
            lo,hi=s[:,0].min(),s[:,0].max()
            if us==.05:
                assert max(abs(lo-e),abs(hi-e))<.003
            rows.append(dict(case=name,k_N_m=k,c_Ns_m=c,e_theory=e,positive_force_us=t*1e6,
                             dt_us=us,e_min=lo,e_mean=s[:,0].mean(),e_max=hi,
                             max_overlap_um_at_5ms=1e6*s[:,1].max()))
    save('single.csv',rows)
    for row in rows:
        if row['dt_us']==2 or (row['case']=='both' and row['dt_us']==3.5):
            print(row)


def rotor():
    rows=[]
    for name,(k,c) in CASES.items():
        for i in range(3):
            path=ROOT.parent/'runs'/f'v6_{i}_2us_on.npz' if name=='base' else ROOT/f'{name}_{i}.npz'
            with np.load(path) as z:
                a=z['events']
                s=json.loads(str(z['stats']))
                if name!='base':
                    assert float(z['kn'])==k and float(z['cn'])==c
            v=np.linalg.norm(a[:,7:],axis=1)
            rows.append(dict(case=name,phase=i,n_exit=len(a),mean_ms=v.mean(),p95_ms=np.percentile(v,95),
                        below5_pct=100*(v<5).mean(),net_rail_J_kg=s['net_vane_J_kg'],
                        upward=len(s['top_ids']),retained=len(s['retained_ids']),repositioned=s['repositioned']))
        print(name,[(r['phase'],round(r['mean_ms'],5)) for r in rows[-3:]],{j:round(np.mean([r[j] for r in rows[-3:]]),5) for j in ['mean_ms','p95_ms','below5_pct','net_rail_J_kg']})
    save('rotor.csv',rows)


if __name__=='__main__':
    micro()
    rotor()
