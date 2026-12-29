"""Real telemetry feature generation and locked 60-second replay."""
import os,sys,hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from reserve72 import *
import pandas as pd
from scipy.ndimage import minimum_filter1d
os.chdir(Path(__file__).resolve().parent)
B=Path('../..')
days=dict(short=['2026-12-07','2026-12-08'],long=['2026-12-22','2026-12-25'])
lines={d:k for k,p in days.items() for d in p}
workers=int(os.environ.get('N_WORKERS','10'))
def raw():
    f=B/'inputs/yu.parquet'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((B/'E68/independent/approved_source.json').read_text())['sha256']
    data=pd.read_parquet(f,columns='work_date rid t_s local_x_m local_y_m vxy vup soc_pct load_kg'.split(),filters=[('work_date','in',list(lines))])
    assert len(data)==899946 and data.rid.nunique()==201
    return data.sort_values(['rid','t_s'])
def states(a):
    t,x,y,v,u,s,m=a
    loaded=False;z=Sensors();xx=[];n=0
    for j,k in enumerate(m):
        if np.isfinite(k):loaded=k>=30;n=0
        else:
            n+=1
            if n>5:loaded=False
        if j%10==0:xx.append(z.read(s[j],x[j],y[j],v[j],u[j],loaded))
    return np.array(xx)
def unpack(pair):
    rid,g=pair
    day=g.work_date.iloc[0];line=lines[day]
    a=g['t_s local_x_m local_y_m vxy vup soc_pct load_kg'.split()].to_numpy(float).T
    t,x,y,v,u,s,m=a
    assert np.max(np.abs(t-np.arange(len(t))*.1))<.001
    features=states(a);assert np.isfinite(features).all()
    end=minimum_filter1d(s,601,origin=-300,mode='nearest')[::10]
    for k in [0,len(end)//2,len(end)-1]:
        assert end[k]==np.min(s[10*k:10*k+601])
    ix=np.flatnonzero(s<20.)
    return dict(rid=rid,line=line,day=day,x=features,s=s[::10],target=end,cross=ix[0]/10 if len(ix) else np.nan,final=s[-1],length=(len(t)-1)/10)
def fit(recs,line):
    v=[r for r in recs if r['day']==days[line][0]]
    assert len(v)==dict(short=57,long=48)[line]
    xx=[];yy=[];labels=[]
    for r in v:
        stop=r['cross'] if math.isfinite(r['cross']) else np.inf
        keep=np.arange(len(r['s']))<stop
        x=r['x'][keep];y=(r['s']-r['target'])[keep]
        assert len(x)>0 and min(y)>=0
        xx.append(x);yy.append(y);labels.append(r['rid'])
    np.savez_compressed(line+'.npz',x=np.vstack(xx),y=np.concatenate(yy),idx=np.cumsum([0]+list(map(len,xx[:-1]))))
    return labels
def infer(r,lib):
    x=r['x'];s=r['s']
    med,q80=lib.predict(x).T
    blind,tail=lib.predict(x,3).T
    return dict(rate=s-x[:,2]*9.,median=s-med,q80=s-q80,blind=s-blind,blind80=s-tail)
def test(r):
    pred=infer(r,libs[r['line']])
    return pd.DataFrame(dict(rid=r['rid'],line=r['line'],sec=np.arange(len(r['s'])),soc=r['s'],**pred,target=r['target'],cross=r['cross'],final=r['final'],length=r['length']))
if __name__=='__main__':
    assert __debug__
    src=raw();data=list(map(unpack,src.groupby('rid')))
    print('rebuilt',len(data),flush=True)
    frozen={line:fit(data,line) for line in days}
    sims=[r for r in data if r['day']==days[r['line']][1]]
    assert len(sims)==96 and not (set(sum(frozen.values(),[]))&{r['rid'] for r in sims})
    libs={line:Library(line) for line in days}
    Path('fit.json').write_text(json.dumps(frozen,indent=2))
    with ThreadPoolExecutor(workers) as pool:
        rows=[]
        for i,a in enumerate(pool.map(test,sims),1):
            rows.append(a)
            if i%10==0:print(i,flush=True)
    a=pd.concat(rows,ignore_index=True)
    a.to_csv('pred.csv',index=False,float_format='%.7f')
    print('complete',len(a))

