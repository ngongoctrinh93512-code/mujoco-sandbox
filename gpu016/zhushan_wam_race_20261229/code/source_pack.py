"""Build transport data, with labels outside the six benchmark sites only."""
from pathlib import Path
import numpy as np,json
import hashlib
OUT=Path('transfer')
SIX='A0034_S0148 A0048_S0015 A0058_S0019 A0061_S0057 A0009_S0026 A0055_S0021'.split()
arms=[0,1,2,3,4,5,6,7,9,8,12,19,20,21,22]
VARS=['5B_full','sensors','M3_RGB1f_full','M1_WAM_Full17f_full','5B_single','5B_zero','5B_swap']
W=np.array([[2.6,45,.7,3.5],[2.6,135,1.26,7.],[2.6,225,.7,3.5],[2.6,315,1.26,7.],[3.6,90,1.4,7.],[2.,270,.5,3.]])
A=np.array([[40.21,9,78],[29,8.5,72],[29,10.5,82],[35,8.5,72],[35,10.5,82],[40,8.5,72],[40,10.5,82],
            [35,10.5,76],[31,10.5,76],[35,11.5,80],[31,11.5,80],[31,12.5,74],[31,12.5,82],[31,12.5,86],[35,12.5,82]])
def load(path):return json.load(open(path))
def prep(mode):
    sites=sorted(load('encoder/probe14.json'));train=[s for s in sites if s not in SIX]
    assert len(sites)==20 and len(train)==14
    prof=load('encoder/probe14.json')
    fields=['dist','dz','span','rough','dr','first','clock','num','vload','tpeak','swing','rmin','r05','r50','maxob','p90ob','valid','retlock','tail','maxhill']
    x=np.array([[prof[s][k] for k in fields] for s in sites])
    # Remove target sites before reading any historical rewards into the training tensor.
    hist={}
    for f in ['dev6','test6']:
        hist.update({s:r['rows'] for s,r in load('results/'+f+'.json')['sites'].items() if s in train})
    assert set(hist)==set(train) and not set(hist)&set(SIX)
    names=['net_yuan_per_h_schemeA','safe_pass','true_phys_collision','laps','raw_kg','total_time_s','end_soc_pct','energy_wh','min_canopy_clr_m','max_swing_deg','swing_violation','low_soc_early_land']
    y=np.full((len(train),6,len(A),len(names)+2),np.nan)
    for k,s in enumerate(train):
        for b in range(6):
            for ai,a in enumerate(arms):
                if ai<7:r=hist[s][b][ai]
                elif b not in [0,3,4] or mode=='small':continue
                else:
                    r=load(f'raw/source14/{s}_{b}_{a}.json')
                    assert r['site']==s and np.allclose(np.asarray(r['requested'])[[0,2,3]],A[ai])
                assert r['seed']==7291000+100*sites.index(s)+b and r['i']==a and r['b']==b
                y[k,b,ai]=[r[z] for z in names]+['tension' in r['failure_reason'],'alt_ceiling' in r['failure_reason']]
    T=[sites.index(s) for s in train];J=[sites.index(s) for s in SIX]
    assert np.isfinite(y[...,0]).sum()==(588 if mode=='small' else 924)
    data=dict(X=x,fields=fields,names=names+['tension','ceiling'],Y=y,train=T,target=J,sites=sites,wind=W,A=A,arms=arms)
    for m in VARS:
        if m=='sensors':continue
        u,v=[np.load('encoder/'+pre+m+'.npz') for pre in ('','new_')]
        assert list(u['sites'])==list(v['sites'])==sites and str(u['sha'])==str(v['sha'])
        center=np.concatenate([u['x'],v['x']],1)[:,arms]
        stack=[]
        for view in ['start','center','finish']:
            if view=='center':stack.append(center);continue
            z=np.zeros_like(center)
            for p in [0,1]:
                f=np.load(f'encoder/pan_{view}_{p}_{m}.npz')
                assert list(f['sites'])==sites[p::2] and list(f['arms'])==arms and str(f['sha'])==str(u['sha'])
                z[p::2]=f['x']
            assert np.isfinite(z).all()
            stack.append(z)
        data[m]=np.stack(stack,2)
    print('source only',y.shape,np.isfinite(y[...,0]).sum())
    np.savez_compressed(OUT/(mode+'.npz'),**data)
if __name__=='__main__':
    import sys
    prep(sys.argv[1])
