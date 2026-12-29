"""Separate field-only phase and continuation priors. No ground-truth swing or profit labels."""
import math,json,os,sys
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
OUT=Path('hz_human')
N_WORKERS=min(4,int(os.environ.get('N_WORKERS','4')))
def sourcekey(source):
    if source in ('A0068','yu'):return 'A0068'
    if source=='national':return 'national'
    raise ValueError('source must be national or A0068')

def events(f,g):
    t,x,y,v,h,kg,s=f[['t_s','local_x_m','local_y_m','vxy','rel_h_m','load_kg','soc_pct']].to_numpy(float).T
    if len(t)<90 or (np.diff(t)<=0).any() or not np.isfinite(s).any():return []
    x-=x[0];y-=y[0]
    d=g.dist
    p=(x*g.bx+y*g.by)/(d*d)
    r=np.hypot(x,y)
    # Event requires contemporaneous low load after a known loaded inbound pass.
    # A completed flight may end without an observed landing. Such tails are censored.
    approach=np.flatnonzero((p>=.40)&(p<=.75)&(kg>=30)&(v>1.))
    home=np.flatnonzero((r<=min(35.,.25*d))&(kg<=15)&(v<=3.))
    leave=np.flatnonzero((p>=.35)&(kg<=20)&(v>=2))
    if not (len(approach) and len(home) and len(leave)):return []
    def after(ix,i):
        j=np.searchsorted(ix,i)
        return ix[j] if j<len(ix) else len(t)
    soc=np.flatnonzero(np.isfinite(s))
    def observed(i):
        j=np.searchsorted(soc,i,side='right')-1
        return s[soc[j]] if j>=0 and t[i]-t[soc[j]]<=2. else np.nan
    start=s[soc[0]] if t[soc[0]]<=8. else np.nan
    terminal=(r[-1]<25 and np.nanmedian(v[t>=t[-1]-2])<1 and np.any((t>=t[-1]-12)&(np.abs(h)<=5)))
    rows=[];k=0
    while k<len(t):
        e=after(leave,k)
        if e==len(t):break
        a=after(approach,e+1)
        if a==len(t):break
        b=after(home,a+1)
        if b==len(t):break
        q=observed(b)
        spent=start-q
        start=q
        next_e=after(leave,b+1)
        if next_e<len(t) and t[next_e]-t[b]<=180:
            label=1
        elif next_e==len(t) and t[-1]-t[b]>=3 and terminal:
            label=0
        else:label=-1
        rows.append([g.seq,t[b],d,g.dz,q,spent,label])
        k=b+1
    return rows

def read_job(job):
    path,g=job
    cols='rid t_s local_x_m local_y_m vxy rel_h_m load_kg soc_pct'.split()
    q=pd.read_parquet(path,columns=cols,filters=[('rid','in',list(g))],use_threads=False)
    out=[]
    for rid,f in q.groupby('rid',sort=False):
        out.extend(events(f,g[rid]))
    return out

def build_events():
    a=pd.read_parquet(OUT/'_geometry.parquet')
    jobs=[]
    for k,q in a.groupby('file'):
        lookup={r.rid:SimpleNamespace(dist=r.dist,bx=r.bx,by=r.by,dz=r.dz,seq=r.seq) for r in q.itertuples()}
        jobs.append((k,lookup))
    rows=[]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for i,v in enumerate(pool.map(read_job,jobs),1):
            rows.extend(v)
            if i%20==0 or i==len(jobs):print('event batches',i,len(jobs),len(rows),flush=True)
    f=pd.DataFrame(rows,columns=['seq','clock','dist','dz','soc','spent','again'])
    f.to_parquet(OUT/'_events.parquet',index=False)
    print('observed events',f.again.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    import numpy as np,pandas as pd
    os.umask(0o077)
    if '--events' in sys.argv:build_events()

SLOPE=(-.15,.15)
DIST=(220.,450.,750.)
PHASE=(.2,.65,.8,.9)
SLACK=(5.,15.,25.,35.,45.)
def idx(x,levels):
    return sum(int(x>=z) for z in levels)
def key(parts):
    return '/'.join(map(str,parts))
def prior(model,loaded,progress,dist,dz,speed,vup,soc=None,source='national'):
    """Stage speed and subsequent two-second mean Vz quantiles. No swing channel."""
    zero=dict(n=0,days=0,weight=0.,speed=0.,speed_lo=0.,speed_hi=0.,vz=0.,vz_lo=0.,vz_hi=0.)
    if (not all(math.isfinite(a) for a in (progress,dist,dz,speed,vup)) or not .03<=progress<=.97
        or not 60<=dist<=3200 or not 1<=speed<=15 or abs(dz)>.9*dist or not -8<=vup<=6):return zero
    k=key((sourcekey(source),int(bool(loaded)),idx(dist,DIST),idx(dz/dist,SLOPE),idx(progress,PHASE)))
    return model['phase'].get(k,zero).copy()
def finish_prior(model,dist,dz,soc,spent,source='national'):
    """Chance of a further same-record departure within 180 s, given remaining SOC and past cost."""
    zero=dict(n=0,days=0,weight=0.,p_continue=.5)
    if (not all(a is not None and math.isfinite(a) for a in (dist,dz,soc,spent)) or not 60<=dist<=3200 or
          not 0<soc<=100 or not 1<=spent<=90 or soc+spent>101 or abs(dz)>.9*dist):return zero
    k=key((sourcekey(source),idx(dist,DIST),idx(dz/dist,SLOPE),idx(soc-spent,SLACK)))
    return model['finish'].get(k,zero).copy()

def annotate(d,meta):
    d=d.merge(meta,on='seq',validate='m:1')
    d['source']=np.where(d.account_fe.eq(-1),'A0068','national')
    d['distance']=np.searchsorted(DIST,d.dist,side='right')
    d['grade']=np.searchsorted(SLOPE,d.dz/d.dist,side='right')
    return d

def sample_stats(g,task):
    # One vote per account-day in a cell, reduced support when repeated observations dominate.
    groups=g.groupby(['account_fe','work_date']).seq.transform('size').values
    w=1./groups;w=w/w.sum()
    n=len(g);days=g.work_date.nunique();accounts=g.account_fe.nunique()
    scale=min(1,days/5)*min(1,n/(150 if task=='phase' else 25))
    if not g.account_fe.iat[0]==-1:scale*=min(1,accounts/3)
    if g.seq.nunique()<2:scale=0
    out=dict(n=n,days=days,accounts=accounts,weight=round(scale,5))
    if task=='phase':
        for src,name in [('speed','speed'),('vz2','vz')]:
            data=g[src].values
            order=np.argsort(data)
            a=data[order[np.searchsorted(w[order].cumsum(),[.1,.5,.9])]]
            for post,q in zip(('_lo','','_hi'),a):out[name+post]=round(float(q),6)
    else:
        out.update(p_continue=round(float(w@g.again.values),6))
    return out

def fit():
    meta=pd.read_parquet(OUT/'_index.parquet')
    assert not set(meta.loc[meta.validation,'work_date'])&set(meta.loc[~meta.validation,'work_date'])
    z=annotate(pd.read_parquet(OUT/'_ticks.parquet',columns=['seq','loaded','progress','dist','dz','speed','vz2']),meta)
    z['loaded']=z.loaded.astype(int)
    z['stage']=np.searchsorted(PHASE,z.progress,side='right')
    f=annotate(pd.read_parquet(OUT/'_events.parquet'),meta)
    f['ok']=f.again.ge(0)&f.spent.between(1,90)&f.soc.between(1,100)&(f.soc+f.spent<=101)
    count=f.groupby(['source','validation']).agg(observed=('seq','size'),usable=('ok','sum'),no_soc=('soc',lambda a:a.isna().sum()),censored=('again',lambda a:(a<0).sum()))
    count.to_csv(OUT/'events_count.csv')
    print(count,flush=True)
    f=f[f.ok].copy()
    f['reserve']=np.searchsorted(SLACK,f.soc-f.spent,side='right')
    model={'phase':{},'finish':{},'bins':{'dist':DIST,'grade':SLOPE,'progress':PHASE,'reserve':SLACK}}
    report=[]
    for task,d,cols in [('phase',z,['source','loaded','distance','grade','stage']),('finish',f,['source','distance','grade','reserve'])]:
        for k,t in d[~d.validation].groupby(cols):
            model[task][key(k)]=sample_stats(t,task)
        print(task,len(model[task]),flush=True)
        merged=d[d.validation].merge(pd.DataFrame([{**dict(zip(cols,k)),**model[task][key(k)]} for k in d[~d.validation].groupby(cols).groups]),on=cols,how='left',suffixes=('','_fit'))
        for src,g in merged.groupby('source'):
            a=g[g.weight>0]
            if task=='phase':
                report.append(dict(source=src,task=task,eligible=len(g),covered=len(a),days=a.work_date.nunique(),
                   mae_speed=(a.speed-a.speed_fit).abs().mean(),mae_vz=(a.vz2-a.vz).abs().mean()))
            else:
                report.append(dict(source=src,task=task,eligible=len(g),covered=len(a),days=a.work_date.nunique(),
                    brier=((a.p_continue-a.again)**2).mean(),observed=a.again.mean(),predicted=a.p_continue.mean()))
    checks=pd.DataFrame(report)
    print(checks.to_string(index=False),flush=True)
    checks.to_csv(OUT/'prior_validation.csv',index=False)
    summaries=[]
    for a,g in f.groupby(['source','validation','reserve']):
        summaries.append(dict(source=a[0],validation=a[1],reserve=a[2],flights=g.seq.nunique(),unweighted=g.again.mean(),
                              **sample_stats(g,'finish')))
    pd.DataFrame(summaries).to_csv(OUT/'reserve.csv',index=False)
    approach=[]
    for a,g in z[~z.validation].groupby(['source','loaded','stage']):
        approach.append(dict(source=a[0],loaded=a[1],stage=a[2],flights=g.seq.nunique(),**sample_stats(g,'phase')))
    pd.DataFrame(approach).to_csv(OUT/'stages.csv',index=False)
    tmp=OUT/'prior.part'
    tmp.write_text(json.dumps(model,allow_nan=False,sort_keys=True,separators=(',',':')))
    tmp.replace(OUT/'prior.json')

if __name__=='__main__' and '--fit' in sys.argv:fit()
