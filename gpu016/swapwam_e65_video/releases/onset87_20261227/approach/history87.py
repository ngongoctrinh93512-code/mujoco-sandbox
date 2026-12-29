"""Independent as-of acquisition. One prior per case, never using current-flight data."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib
from ramp87 import S
D=Path(__file__).resolve().parent;R=D.parents[1]
def get_prior(rid,cut,source,start,event,history):
    lead=cut-start-history[-1,0]
    assert lead>0 and start+event.issued<cut and event.rid!=rid and event.rid==source.split('.')[0]
    i,j=round(event.start*10),round(event.end*10)
    u=history[i,1:3]-history[j,1:3]
    p=(history[i,1:3]-history[i:j+1,1:3])@(u/np.linalg.norm(u))
    y=dict(rid=rid,L=source,lead_s=lead)
    for m in S:
        n=np.flatnonzero(p>=m)[0];assert n>=1
        y[f'v{m}']=np.interp(m,p[n-1:n+1],history[i+n-1:i+n+1,3])
    return y
def main():
    roster=pd.read_csv(R/'E79/jobs.csv').case.tolist()
    e=pd.read_csv(R/'E73/anomaly/events.csv').query("kind=='transport'").copy()
    e.index=e.rid+'.'+e.seq.astype(str)
    t=pd.read_csv(R/'inputs/start.csv').set_index('rid').start_ts_ms/1000
    donors=pd.read_csv(R/'E79/history/history.csv').set_index('rid')
    cols='t_s local_x_m local_y_m vxy'.split()
    raw=pd.read_parquet(R/'inputs/yu.parquet',columns=['rid']+cols,filters=[('rid','in',list(set(donors.L.str.split('.').str[0])))],use_threads=False)
    data={r:g.sort_values('t_s')[cols].to_numpy(float) for r,g in raw.groupby('rid')}
    rows=[]
    for k in roster:
        z=donors.loc[k];r=e.loc[z.L]
        y=get_prior(k,t[k],z.L,t[r.rid],r,data[r.rid])
        assert abs(y['lead_s']-z.lead_L)<.001
        rows.append(y)
    p=D/'L_ramp87.csv';pd.DataFrame(rows).to_csv(p,index=False,float_format='%.9f')
    print(len(rows),min(x['lead_s'] for x in rows),hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
