"""Additional retrospective comparison after initial spatial-versus-clock discrepancy."""
from memory import D,R
import pandas as pd,numpy as np
def benchmark(history,donor_gate_i,current_gate_i):
    # history contains the previous completed leg starting at its high-confirmation sample.
    # The only target input is how long the target has already taken to reach 20 m.
    ix=np.arange(10,201,10)
    raw=np.minimum(current_gate_i+ix,len(history)-1)
    shifted=donor_gate_i+ix
    assert shifted[-1]<len(history)
    return history[raw],history[shifted],bool(current_gate_i+200>=len(history))

def main():
    f=pd.read_parquet(R/'inputs/yu.parquet',columns='rid t_s local_x_m local_y_m rel_h_m vxy'.split(),filters=[('work_date','>=','2026-12-01')])
    g={k:v.sort_values('t_s')[['local_x_m','local_y_m','rel_h_m','vxy']].to_numpy(float) for k,v in f.groupby('rid')}
    a=pd.read_csv(D/'attempts.csv')
    z=pd.read_csv(R/'E73/anomaly/events.csv')
    z=z[(z.day>='2026-12')&(z.kind=='transport')].copy()
    z['key']=z.rid+'.'+z.seq.astype(str)
    a=a.merge(z[['key','end']],on='key',validate='1:1')
    segments={}
    for r in a.itertuples():
        x=g[r.rid][round(r.start*10):round(r.end*10)+1].copy()
        x[:,:3]-=x[0,:3]
        j=round((r.high-r.start)*10)
        x=x[j:]
        gate=np.flatnonzero(np.hypot(x[:,0],x[:,1])>=20)[0]
        if np.isfinite(r.gate):assert abs(gate/10+r.high-r.gate)<.001
        segments[r.key]=(x,gate)
    x=pd.read_csv(D/'recent.csv')
    rows=[]
    for r in x.itertuples():
        past,j=segments[r.latest]
        actual,i=segments[r.key]
        original,aligned,clip=benchmark(past,j,i)
        true=actual[i+10:i+201:10]
        item=dict(day=r.day,key=r.key,transition=r.transition,stage=r.stage,clip=clip,delta_clock=(i-j)/10)
        for k,points in [('original',original),('aligned',aligned)]:
            d=points-true
            item[k+'_xyz']=np.linalg.norm(d[:,:3],axis=1).mean()
            item[k+'_speed']=abs(d[:,3]).mean()
        rows.append(item)
    q=pd.DataFrame(rows)
    q.to_csv(D/'retime.csv',index=False,float_format='%.5f')
    print(q.groupby('day')[['clip','original_xyz','aligned_xyz','original_speed','aligned_speed']].mean().round(3))
    print(q.groupby(['day','transition'])[['original_xyz','aligned_xyz','original_speed','aligned_speed']].mean().round(3))
    print('clipped',q['clip'].sum())
if __name__=='__main__':main()
