"""Operating observations from one pre-existing P0 reference battery, no target labels."""
from pathlib import Path
import json,numpy as np
root=Path('/data/zhushan_policy_20261229/results/bank')
def extract(file):
    r=json.load(open(file))
    assert r['b']==r['i']==0
    L=r['trace'];p=np.array([a[1] for a in L])
    ts,x,y,h,rad,lock,soc,swing,tension,yaw=np.array([[a[0],*a[2:]] for a in L]).T
    d=r['d'];dem=np.interp(x,np.linspace(0,d,51),r['prof'])
    route=(x>.08*d)&(x<.92*d)&(lock>.5)
    ret=(p=='CLIMB_CRUISE_TO_A')
    assert np.sum(ret)>0
    radar=ret&route
    retlock=int(radar.any())
    if not retlock:radar=route&(p=="CRUISE_TO_B")
    assert radar.any()
    ix=np.where((p[:-1]=='SETTLE_RELEASE_A')&(p[1:]!='SETTLE_RELEASE_A'))[0]
    if not len(ix):ix=np.array([len(p)-1])
    drops=-np.diff(np.r_[97.,soc[ix]])
    times=np.diff(np.r_[0.,ts[ix]])
    q=tension[ret&(tension>400)]/9.80665
    return dict(dist=d,dz=r['prof'][-1]-r['prof'][0],span=np.ptp(r['prof']),rough=np.std(np.diff(r['prof'])),
        dr=drops.mean(),first=drops[0],clock=times.mean(),num=len(ix),vload=np.median(q),tpeak=np.max(q),
        swing=np.max(swing[ret]),rmin=np.min(rad[radar]),r05=np.quantile(rad[radar],.05),r50=np.median(rad[radar]),
        maxob=np.max((h-rad-dem)[radar]),p90ob=np.quantile((h-rad-dem)[radar],.9),
        valid=np.mean(lock[ret]),retlock=retlock,tail=soc[-1],maxhill=np.max(dem)-dem[0],n=len(p))
z={f.stem[:-4]:extract(f) for f in sorted(root.glob('A????_S????_0_0.json'))}
assert len(z)==20
Path('encoder/probe14.json').write_text(json.dumps(z,allow_nan=False,default=float))
print('profiles',len(z))

