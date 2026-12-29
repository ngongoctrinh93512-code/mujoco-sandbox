from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
D=Path(__file__).resolve().parent
R=D.parents[1];E=R/'E85'
arms=['keep','budget','full_video']
legs=pd.read_csv(E/'approach85_cases.csv')
learn=pd.read_csv(E/'learning85_cases.csv')
assert len(legs)==90

cases=pd.concat([legs[legs.method.isin(arms)],learn[learn.method=='full_video']],ignore_index=True)
truth=pd.read_csv(E/'truth81.csv').set_index('case')
hist=pd.read_csv(E/'approach/flights.csv').set_index('rid')
events=pd.read_csv(R/'E73/anomaly/events.csv').query("kind=='transport'").copy()
events.index=events.rid+'.'+events.seq.astype(str)
starts=pd.read_csv(R/'inputs/start.csv').set_index('rid').start_ts_ms/1000
raw=R/'inputs/yu.parquet'
assert hashlib.sha256(raw.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
ids=set(hist.index)|set(hist.L.str.split('.').str[0])
cols='t_s local_x_m local_y_m rel_h_m vxy vup load_kg'.split()
f=pd.read_parquet(raw,columns=['rid']+cols,filters=[('rid','in',list(ids))],use_threads=False)
raw={r:g.sort_values('t_s')[cols].to_numpy(float) for r,g in f.groupby('rid')}
gates=['start','m2','m5','m10','m20','m40','m80','m140','m200','r180','r140','r20','end']
def calc(tr,origin,axis,start,end,r140,r20,interp=True):
    delta=np.linalg.norm(axis)
    progress=(origin-tr[:,1:3])@(axis/delta)
    def time(q):
        i=np.flatnonzero((tr[:,0]>start)&(progress>=q))[0]
        if not interp:return tr[i,0]
        assert progress[i-1]<q
        return np.interp(q,progress[i-1:i+1],tr[i-1:i+1,0])
    stamps=[start]+[time(k) for k in [2,5,10,20,40,80,140,200,delta-180]]+[r140,r20,end]
    assert min(np.diff(stamps))>=0
    assert abs(time(delta-140)-r140)<(0.18 if interp else 1.01)
    z0=np.interp(start,tr[:,0],tr[:,3])
    z=np.interp(stamps,tr[:,0],tr[:,3])-z0;v=np.interp(stamps,tr[:,0],tr[:,4])
    return np.array(stamps)-start,z,v,delta
def real(k,smooth=True):
    a=truth.loc[k];tr=raw[k]
    i=round(a.h*10);axis=tr[round(a.h0*10),1:3]-tr[round(a.d0*10),1:3]
    return calc(tr,tr[i,1:3],axis,a.h,a.d,a.d-a.t140,a.d-a.t20,smooth)
def sim(a,smooth=True):
    path={'full_video':'tested','budget':'budget','keep':'control'}[a.method]
    data=json.loads((E/f'base/{path}/{a.case}_{a.method}.json').read_text())
    y=np.array(data['track']);t=np.c_[y[:,:4],np.linalg.norm(y[:,4:6],axis=1)]
    end=data['judge85']['events'][-1][0]-a.after_low
    start=end-a.duration
    assert abs(round(start*10)-start*10)<1.e-4 and abs(round(end*10)-end*10)<1.e-4
    axis=np.array(data['world']['B'][:2])-data['world']['A'][:2]
    return calc(t,data['records'][1][5:7],axis,start,end,end-a.t140,end-a.t20,smooth)
rows=[]
for a in cases.itertuples():
    for mode in [True,False]:
        t,z,v,d=real(a.case,mode)
        s,h,w,n=sim(a,mode)
        assert abs(s[-1]-t[-1]-a.duration_bias)<1e-5
        assert abs(s[-1]-s[10]-t[-1]+t[10]-a.t140_bias)<1e-5
        for i,g in enumerate(gates):
            rows.append(dict(case=a.case,arm=a.method,smooth=mode,gate=g,t_real=t[i],t_sim=s[i],dt=s[i]-t[i],
            segment_real=t[i]-t[max(0,i-1)],segment_sim=s[i]-s[max(0,i-1)],bias=(s[i]-s[max(0,i-1)])-(t[i]-t[max(0,i-1)]),
            dz=h[i]-z[i],z_real=z[i],z_sim=h[i],v_real=v[i],v_sim=w[i],dv=w[i]-v[i],d=d,n=n))
o=pd.DataFrame(rows)
o.to_csv(D/'stages.csv',index=False,float_format='%.6f')
x=o.groupby(['arm','smooth','gate'],sort=False).mean(numeric_only=True).reset_index()
x.to_csv(D/'means.csv',index=False,float_format='%.6f')
print(x.query("smooth and arm=='budget'").round(2).to_string(index=False))
print(x[x.smooth].pivot(index='gate',columns='arm',values='dt').loc[gates].round(2))

from ramp87 import S,request
def save(rows,p):
    df=pd.DataFrame(rows)
    df.to_csv(D/p,index=False,float_format='%.6f')
    return df
L=pd.read_csv(D/'L_ramp87.csv').set_index('rid')
old=pd.read_csv(R/'E78/donor/launch_inputs.csv').set_index('rid')
speed=[];checks=[]
for k,h in hist.iterrows():
    e=events[events.rid==k].sort_values('start').iloc[0]
    a=raw[k];i=round(10*e.start);j=round(10*e.end)
    unit=old.loc[k,['ux_e','ux_n']].to_numpy(float)
    assert abs(np.linalg.norm(unit)-1)<1e-5
    pos=(a[i,1:3]-a[i:j+1,1:3])@unit
    plan=json.loads((R/f'E79/history/plan/{k}.json').read_text())
    prior=L.loc[k];assert prior.L==h.L and prior.lead_s>0
    vec=[prior['v'+str(g)] for g in S]
    for m,donor in zip(S,vec):
        q=np.flatnonzero(pos>=m)[0]
        assert q>0
        vrt=np.interp(m,pos[q-1:q+1],a[i+q-1:i+q+1,4])
        vplan=np.interp(m/plan['d'],np.arange(1,10)/10,plan['speed'])
        speed.append(dict(case=k,fold=h.fold,metre=m,real=vrt,L=donor,template=vplan,L_mae=abs(donor-vrt),template_mae=abs(vplan-vrt)))
    if h.fold!='later':continue
    p=json.loads((E/f'base/budget/{k}_budget.json').read_text());w=np.array(p['track'])
    hook=p['records'][1];s=hook[5]-w[:,1]
    for m,donor in zip(S,vec):
        b=np.flatnonzero((w[:,0]>hook[0])&(s>=m))[0]
        v=np.interp(m,s[b-1:b+1],np.linalg.norm(w[b-1:b+1,4:6],axis=1))
        vrt=next(row['real'] for row in speed if row['case']==k and row['metre']==m)
        vplan=np.interp((m+.55*v)/plan['d'],np.arange(1,10)/10,plan['speed'])
        cap=float(pd.read_csv(R/'E79/history/history.csv').set_index('rid').loc[k].cap)
        delta=request(vplan,cap,m,v,vec)-vplan
        assert -1e-8<=delta<=1.00001 and vplan+delta<=cap+.00001
        checks.append(dict(case=k,metre=m,v_sim=v,v_real=vrt,v_L=donor,diff_L=donor-v,diff_real=vrt-v,request_change=delta,
                        changed=delta>1e-7,slower=v<vrt,right=(delta>1e-7 and v<vrt),wrong=(delta>1e-7 and v>=vrt)))
    for s0 in [-30,0,3,120,400]:assert request(9,12,s0,0,vec)==9
    assert request(9,12,20,0,None)==9 and request(9,12,20,100,vec)==9
agg=save(speed,'history_compare.csv')
save(agg.groupby(['fold','metre'],as_index=False).mean(numeric_only=True),'history_score.csv')
c=save(checks,'request_audit.csv')
print(c.groupby('metre').agg({'v_sim':'mean','v_real':'mean','v_L':'mean','request_change':'mean','changed':'sum','slower':'sum','right':'sum','wrong':'sum'}).round(3))
spans=[('start','m2'),('m2','m10'),('m10','m40'),('m40','m80'),('m80','m200'),('m200','r180'),('r180','r140'),('start','r140'),('r140','r20'),('r20','end'),('start','end'),('m10','m80'),('m2','m80')]
summary=[]
for arm,x in o.groupby('arm'):
    for begin,stop in spans:
        def interval(g):return g[g.gate==stop].set_index('case').drop(columns='gate')-g[g.gate==begin].set_index('case').drop(columns='gate')
        a=interval(x[x.smooth][['gate','case','t_real','t_sim','dt']]);b=interval(x[~x.smooth][['gate','case','dt']])
        u=a.dt;keep=u.drop('R6148041709')
        summary.append(dict(arm=arm,begin=begin,stop=stop,real=a.t_real.mean(),sim=a.t_sim.mean(),bias=u.mean(),med=u.median(),
         mae=u.abs().mean(),n=len(u),slower=(u>1e-6).sum(),except614=keep.mean(),except575=u.drop('R5756027654').mean(),mean_no_interp=b.dt.mean()))
q=save(summary,'intervals.csv')
print(q[q.arm=='budget'].round(3).to_string(index=False))

# Decimation check: all 10 possible second-grid origins on real 10 Hz records.
def crossing(u,p,m):
    ii=np.flatnonzero(p>=m)[0];assert ii>0
    return np.interp(m,p[ii-1:ii+1],u[ii-1:ii+1])
sample=[]
for k in hist[hist.fold=='later'].index:
    q=truth.loc[k];z=raw[k];i=round(q.h*10)
    axis=z[round(q.h0*10),1:3]-z[round(q.d0*10),1:3]
    u=z[i-10:round(q.d*10),0];p=(z[i,1:3]-z[i-10:round(q.d*10),1:3])@(axis/np.linalg.norm(axis))
    for a in range(10):
        for m in [2,10]:
            y=lambda step:crossing(u[step],p[step],80)-crossing(u[step],p[step],m)
            b=y(slice(a,None,10))-y(slice(None))
            sample.append(dict(case=k,offset=a,from_m=m,to_m=80,bias=b,absolute=abs(b)))
r=save(sample,'sampling.csv')
print(r.groupby('from_m')[['bias','absolute']].agg(['mean','min','max']))
assert len(r)==360 and len(o)==54*13*2
# R614 high-load pause, exact range, no judgement about pilot intentions.
k='R6148041709';t0=truth.loc[k].h
u=raw[k][round((t0+2)*10):round((t0+12)*10)+1]
print('R614 seconds 2 to 12, min/max of altitude,speed,vertical,load',u[:,3:].min(axis=0),u[:,3:].max(axis=0))

