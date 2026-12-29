"""Verify stand-alone interface with truncated prefixes; imports no controller."""
import numpy as np,pandas as pd
from pathlib import Path
from clock20 import Clock20
D=Path(__file__).resolve().parent
R=D.parents[1]

def tests():
    donor=[(i*.1,i*.5,0.,0.,5.)for i in range(101)]
    assert Clock20().preview().status=='no_donor'
    assert Clock20(donor).preview().status=='unconfirmed_donor'
    rule=lambda a:Clock20(a,completed=True)
    assert rule(donor[:20]).preview().status=='no_donor_crossing'
    assert rule(donor[:5]+donor[7:]).preview().status=='donor_clock'
    assert rule(donor+[(10.1,51,0,0,-1)]).preview().status=='bad_donor'
    assert rule(donor).observe(0,22,0,0).status=='missed_start'
    r=rule(donor)
    assert r.observe(0,0,0,0).status=='waiting'
    assert r.observe(.3,0,0,0).status=='clock_gap' and not r.observe(.4,0,0,0).available
    r=rule(donor)
    assert r.observe(0,float('nan'),0,0).status=='bad_observation'
    r=rule(donor)
    for i in range(51):ref=r.observe(i*.1,i*.4,0,0)
    assert ref.available and ref.source_t==4 and r.preview(20).status=='exhausted'
    assert r.preview(-1).status=='bad_horizon' and abs(r.preview(.05).x-20.25)<1e-6
    assert r.observe(5.1,19,0,0).available and abs(r.observe(5.2,20,0,0).source_t-4.2)<1e-6
    r.cancel()
    assert not r.preview().available and not r.observe(5.3,21,0,0).available

def predict20(past,prefix):
    """Only the donor and actual prefix. No current-future, labels, outcome or trajectory ID."""
    obj=Clock20(((i/10,*r)for i,r in enumerate(past)),completed=True)
    for i,(x,y,z,_) in enumerate(prefix):
        ref=obj.observe(i/10,x,y,z)
        if i+1<len(prefix):assert ref.status=='waiting',ref
    assert ref.available,ref
    ahead=[obj.preview(j) for j in range(1,21)]
    assert all(r.available for r in ahead)
    return np.array([(r.x,r.y,r.z,r.vxy)for r in ahead])

def run():
    tests()
    f=pd.read_parquet(R/'inputs/yu.parquet',columns='rid t_s local_x_m local_y_m rel_h_m vxy'.split(),filters=[('work_date','>=','2026-12-01')])
    g={k:v.sort_values('t_s')[['local_x_m','local_y_m','rel_h_m','vxy']].to_numpy(float) for k,v in f.groupby('rid')}
    a=pd.read_csv(D/'attempts.csv')
    z=pd.read_csv(R/'E73/anomaly/events.csv')
    z=z[(z.day>='2026-12')&(z.kind=='transport')].copy()
    z['key']=z.rid+'.'+z.seq.astype(str)
    a=a.merge(z[['key','end','issued']],on='key',validate='1:1').set_index('key')
    epoch=pd.read_csv(R/'inputs/start.csv').set_index('rid').start_ts_ms
    p=pd.read_csv(D/'predictions.csv').query("method=='last'")
    rows=[]
    def relative(r,stop):
        source=g[r.rid]
        x=source[round(10*r.high):stop].copy()
        x[:,:3]-=source[round(10*r.start),:3]
        return x
    for r in p.itertuples():
        src=a.loc[r.latest];tar=a.loc[r.key]
        assert epoch[src.rid]+1000*src.issued<epoch[tar.rid]+1000*tar.high
        past=relative(src,round(10*src.end)+1)
        end=round(10*tar.gate)+1
        prefix=relative(tar,end)
        before=len(prefix)-1
        ref=predict20(past,prefix)
        # Only now read the actual subsequent positions to evaluate both references.
        truth=relative(tar,end+200)[before+10:before+201:10]
        old=past[before+10:before+201:10]
        assert old.shape==ref.shape==truth.shape==(20,4)
        rec=dict(day=r.day,key=r.key,donor=r.latest,prefix_frames=len(prefix))
        for name,y in [('original',old),('aligned',ref)]:
            rec[name+'_xyz']=np.linalg.norm(y[:,:3]-truth[:,:3],axis=1).mean()
            rec[name+'_speed']=abs(y[:,3]-truth[:,3]).mean()
        rows.append(rec)
    u=pd.DataFrame(rows).set_index('key').sort_index()
    v=pd.read_csv(D/'retime.csv').set_index('key').sort_index()
    assert len(u)==661 and u.index.equals(v.index)
    for k in ['original_xyz','original_speed','aligned_xyz','aligned_speed']:
        assert max(abs(u[k]-v[k]))<=.0000051
    u.to_csv(D/'checked20.csv',float_format='%.6f')
    print(u.groupby('day')[['original_xyz','aligned_xyz','original_speed','aligned_speed']].mean().round(4))
    print('PASS 661 prefixes at 20 m, 13220 withheld target seconds and guard tests.')
if __name__=='__main__':run()
