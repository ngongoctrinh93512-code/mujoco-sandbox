import numpy as np,pandas as pd,json
from scipy.optimize import least_squares,nnls
from pathlib import Path
def raw(r):return pd.read_parquet('cache/'+r+'.parquet')
def split():
 s=pd.read_csv('pairs.csv')
 d=s.query('valid>.98 and rc>0 and on>=50 and vel_match>.98 and fix>.9 and head>5 and head<110 and flow>4 and dm>0')
 h=pd.concat([d[d.H.between(a,b)].sample(10,random_state=1230) for a,b in [(3,5),(10,15)]])
 s['split']=s.rid.isin(h.rid).map({True:'holdout',False:'train'})
 if Path('split.csv').exists():assert pd.read_csv('split.csv').equals(s[['rid','split']])
 else:s[['rid','split']].to_csv('split.csv',index=False)
 return s
def vf(s,i,t):
 x=(s-50)/50;y=(t-45)/25;z=i/100
 return [x*0+1,x,x*x,x**3,x**4,y,x*y,z,z*x,z*x*x,z*y,z**2]
def pf(m,v,u,on):
 a=m/100
 return [a*0+1,a**1.5,a*v,a*v*v,u*a,np.abs(u)*a,on*1.]
def reg(X,y):
 A=np.stack(X,axis=1);x=np.linalg.lstsq(A,y,rcond=None)[0]
 for _ in range(3):
  err=np.abs(A@x-y);w=np.minimum(1.,1.5*np.median(err)/(err+1e-7))**.5
  x=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
 return x.tolist()
def fit():
 s=split();s=s.query("split=='train' and valid>.98 and vel_match>.97 and rc>0")
 e=[];ds=[];heat=[];mf=[];wh=[]
 for r in s.itertuples():
  d=raw(r.rid);d['m']=d.g.ffill().fillna(0)/1000+55.7
  ok=d.V.between(40,65)&d.soc.between(1,100)&d.I.between(0,850)&d.C.between(0,85)
  z=d[ok];ds.append(z)
  if len(z)<30:continue
  dr=z.soc.iloc[0]-z.soc.iloc[-1]
  if dr>=10:wh.append((z.V*z.I).sum()/36000/dr)
  for j in range(0,len(z)-100,100):
   a=z.iloc[j:j+101];heat.append([((a.I/100)**2).mean(),-(a.C.mean()-25),(a.C.iloc[-1]-a.C.iloc[0])/10])
  if 3<r.dm<110 and r.flow>3 and d.g.notna().mean()>.7:
   mf.append([r.work_date,r.dm/r.flow,r.dm*10/d.auger.sum(),r.dm,r.flow])
  for k in np.flatnonzero(d.gate.diff().fillna(0).values):
   if k<15 or k+25>=len(d):continue
   up=d.gate[k]==1
   if d.gate[k-12:k].nunique()!=1 or d.gate[k:k+20].nunique()!=1:continue
   a=d.iloc[k-10:k+21]
   if a.I.count()<28 or a.lx.count()<24:continue
   di=a.I.diff().abs();rc=a[['lx','ly','rx','ry']].diff().abs().sum(axis=1)
   for col in ['flow','auger','rpm']:
    x=a[col].to_numpy(float);base=np.median(x[:6]);end=np.median(x[-5:])
    if (end-base)*(1 if up else -1)<dict(flow=100,auger=10,rpm=80)[col]:continue
    e.append([r.rid,k,'rise' if up else 'fall','disc' if col=='rpm' else col,float(di.max()),(di.idxmax()-k)*.1,float(rc.max()),(rc.idxmax()-k)*.1,*((x-base)/(end-base))])
 a=pd.DataFrame(e,columns=['rid','frame','edge','channel','I_jump','I_time','stick_jump','stick_time']+list(range(-10,21)));a.to_csv('edge_audit.csv',index=False)
 p={}
 for (edge,c),g in a.groupby(['edge','channel']):
  w=(1+np.minimum(g.I_jump.to_numpy()/50,1)*np.exp(-abs(g.I_time.to_numpy())/.4))/(1+g.stick_jump.to_numpy()/500)
  y=g[list(range(21))].to_numpy()
  def err(x):
   t=np.arange(21)*.1+.05
   return ((1-np.exp(-np.maximum(t-x[0],0)/x[1])-y)*w[:,None]**.5).ravel()
  opt=least_squares(err,[.08,.25],bounds=([0,.02],[1.5,4]),loss='soft_l1',f_scale=.12)
  p[edge+'_'+c]=dict(dead_time_s=opt.x[0],tau_s=opt.x[1],events=len(g),median_abs=np.median(abs(err(opt.x))))
 m=pd.DataFrame(mf,columns=['day','scale','aug','dm','proxy']);m=m[m.scale.between(.35,1.8)]
 p.update(k_flow_scale=m.scale.median(),k_auger_kg_s_per_rpm=m.aug.median(),day_scale=m.groupby('day').scale.median().to_dict())
 print(p)
 z=pd.concat(ds,ignore_index=True);print('training frames',len(z),flush=True)
 volt=reg(vf(z.soc.values,z.I.values,z.C.values),z.V.values)
 u=z[(z.H>1)&(z.speed<16)&(z.I>25)&(abs(z.vd)<6)]
 power=reg(pf(u.m.values,u.speed.values,-u.vd.values,u.gate.values),(u.V*u.I/1000).values)
 t=np.array(heat);th=nnls(t[:,:2],t[:,2])[0]
 b=dict(volt=volt,power=power,thermal=th.tolist(),wh_pct=float(np.median(wh)),frames=len(z),flights=len(ds))
 print(b)
 cfg=dict(T100S_auto=p,battery=b,ballistic_v4=dict(disc_R_m=.115,eta=.56),max_tilt_deg=32.,v_max_ms=14.5)
 Path('t100s_params_v4.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':fit()
