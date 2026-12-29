"""Per-flight paired audit of 10 Hz samples; pandas not required."""
import numpy as np,csv,os,sys
from pathlib import Path
from collections import defaultdict
def root(n):return Path(os.getenv('E'+str(n),'../E'+str(n)))
def read(f):return list(csv.DictReader(open(f)))
def save(f,rr):
    with open(f,'w',newline='') as b:
        w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
run=int(sys.argv[1]);assert run==109
ds={};cases=read('cases%d.csv'%run)
flights={r['case']:r['group'] for r in cases if r['arm']=='hold'}
old=[r['case'] for r in cases if r['arm']=='rise' and float(r.get('ok',0))]
risks={r['case'] for r in read('depart%d.csv'%run) if float(r['rise'])>0}
assert len(risks)==3
def parse(rows,arm,actual=False):
    vals=defaultdict(list)
    for r in rows:
        if not actual:assert r['arm']==arm
        a=vals[r['case']];assert int(r['tick'])==len(a)
        a.append([float(r[k]) if r.get(k) else np.nan for k in ['s','z','v','vz','kg','range_m','source','stage','clear','wh','swing','loaded']])
    for i,u in vals.items():
        z=np.array(u)
        assert z.shape==(121,12) and np.isfinite(z[:,:4]).all()
        if not actual:assert np.isfinite(z[:,7:11]).all() and z[0,9]==0 and z[0,1]==0
    ds[arm]={i:np.asarray(v) for i,v in vals.items()}
parse(read('actual107.csv'),'actual',True)
arms=['hold','rise','plane']+(['restore'] if run==109 else [])
for n,arm in zip([103,106,107,109],arms):
    p=Path('base') if run==107 or n==109 else root(107)/'base'
    parse(sum([read(p/('trace%d_%d.csv'%(n,id))) for id in (14,16)],[]),arm)
    if arm=='restore':
        for i in [r['case'] for r in cases if r['arm']=='restore' and int(r['reused']) and int(r['ok'])]:
            assert i not in ds[arm]
            ds[arm][i]=ds['plane'][i]
    assert set(ds[arm])=={r['case'] for r in cases if r['arm']==arm and r['ok']=='1'}
ids=[i for i in flights if all(i in m for m in ds.values())]
assert len(ids)==len(set(ids))
rr=[];tt=[]
for i in ids:
    y=ds['actual'][i]
    for arm in arms:
        x=ds[arm][i]
        for key,a,b in [('initial',0,31),('climb',31,61),('departure',61,121),('total',0,121),('sensor',0,8)]:
            r=dict(case=i,group=flights[i],risk=int(i in risks),arm=arm,window=key)
            u,v=x[a:b],y[a:b]
            for j,k in enumerate(['s','z','v','vz','kg']):
                ok=np.isfinite(u[:,j]+v[:,j]);l,h=u[ok,j],v[ok,j]
                if ok.any():
                    r[k+'_n']=len(l);r[k+'_mae']=abs(l-h).mean();r[k+'_bias']=(l-h).mean()
            if arm!='hold':
                good=np.isfinite(v[:,5]);available=np.isfinite(u[:,5]);pair=good&available
                if pair.any():
                    r['radar_mae']=abs(u[pair,5]-v[pair,5]).mean()
                    r['radar_bias']=(u[pair,5]-v[pair,5]).mean()
                r.update(packets=int(sum(v[:,6]>=0)),good=int(sum(good)),matched=int(sum(pair)),fp=int(sum((v[:,6]>=0)&~good&available)),fn=int(sum(good&~available)))
            r.update(clear_min=min(u[:,8]),swing_max=max(u[:,10]),watt_hour=u[-1,9]-u[0,9],tension_peak=max(u[:,4]))
            rr.append(r)
    for arm in ['actual']+arms:
        x=ds[arm][i]
        for j in (0,10,20,30,40,50,60,80,100,120):
            t=dict(case=i,arm=arm,group=flights[i],sec=j//10)
            for h,k in enumerate(['s','z','v','vz','kg']):
                if np.isfinite(x[j,h]):t[k]=x[j,h]
            tt.append(t)
save('windows%d.csv'%run,rr);save('seconds%d.csv'%run,tt)
detail=[]
by={(r['case'],r['arm'],r['window']):r for r in rr}
base=arms[-2];now=arms[-1]
for group,sub in [('all',ids),('changed',[i for i in ids if i in [r['case'] for r in read('estimates109.csv')]]),('early',[i for i in ids if flights[i]=='early']),('late',[i for i in ids if flights[i]=='late']),('risk',[i for i in ids if i in risks])]:
    for w in ['initial','climb','departure','total','sensor']:
        for k in ['s_mae','z_mae','v_mae','vz_mae','kg_mae','radar_mae','radar_bias','swing_max','tension_peak','watt_hour']:
            if w=='sensor' and not k.startswith('radar'):continue
            both=[i for i in sub if all(k in by[i,p,w] for p in [base,now])]
            m=len(both)
            if not m:continue
            x,y=[np.array([by[i,p,w][k] for i in both]) for p in [now,base]]
            d=x-y
            row=dict(group=group,window=w,key=k,n=m,base=base,now=now,prior=y.mean(),current=x.mean(),delta=d.mean(),less=int(sum(d< -1.e-6)),more=int(sum(d>1.e-6)))
            if m>=12:
                ix=(np.random.default_rng(107).integers(m,size=(3000,(m+2)//3,1))+np.arange(3)).reshape(3000,-1)[:,:m]%m
                row['lo'],row['hi']=np.quantile(d[ix].mean(1),[.025,.975])
            detail.append(row)
            if group=='all' and (k in ['z_mae','v_mae','vz_mae','radar_mae'] or w=='initial' and k in ['tension_peak','kg_mae']):print(w,k,m,round(y.mean(),3),round(x.mean(),3))
save('intervals%d.csv'%run,detail)
print('confirmed',len(ids),len(rr),len(tt))
