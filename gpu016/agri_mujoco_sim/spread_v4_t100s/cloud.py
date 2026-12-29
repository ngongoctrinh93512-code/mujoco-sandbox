import ctypes as c,numpy as np, pandas as pd,os,json
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from scipy.special import ndtri
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).parent
@lru_cache(None)
def _transport():
 # The 500 Hz MuJoCo path only calls prior(), not this optional Linux kernel.
 lib=c.CDLL(str(D/'transport.so'));lib.transport.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_double];lib.transport.restype=None
 return lib.transport
@lru_cache(None)
def draws(n,paired=False):
 u=qmc.Sobol(5 if paired else 4,scramble=True,seed=1230).random_base2(int(np.ceil(np.log2(n))))[:n]
 return u[:,0]*2*np.pi,*ndtri(u[:,1:4].clip(.0001,.9999)).T
def prior(H,rpm):
 p=json.loads((D/"t100s_params_v4.json").read_text())["ballistic_v4"]["eta_coeff"]
 return np.clip(p[0]+p[1]*(np.asarray(rpm)-900)/300+p[2]*np.log(np.maximum(H,2)/4),.26,.62)
def cloud(H,v,rpm,wx=0.,wy=0.,eta=None,mm=2.5,rho=1600.,dw=1.,n=4096,pitch=None,roll=0.,yaw=0.,stop=6.,dt=.02,up=0.,mass=115.7,paired=False):
 phi,q,el,d=draws(n,paired);co=np.cos(phi);si=np.sin(phi);alpha=np.deg2rad(5*el)
 if eta is None:eta=prior(H,rpm)
 H=np.maximum(.15,np.asarray(H)-.465)
 speed=eta*rpm*np.pi/30*.115*(1+.18*q).clip(.15,2)
 if pitch is None:pitch=np.minimum(.55*np.asarray(v),12.)
 rot=Rotation.from_euler('xyz',np.stack(np.broadcast_arrays(roll,pitch,yaw),axis=-1),degrees=True)
 r=rot.apply(np.stack([co,si,co*0],1)*.115)
 w=rot.apply(np.stack([co*np.cos(alpha),si*np.cos(alpha),np.sin(alpha)],1)*speed[:,None])
 upaxis=rot.apply([0.,0.,1.]);x,y,z=upaxis.T
 a=np.ascontiguousarray(np.column_stack(np.broadcast_arrays(H,v,wx,wy,mm*.001*(1+.1*d),rho,dw,*r.T,*w.T,x/z,y/z,stop,up,mass)),dtype='d')
 out=np.empty((n,6));_transport()(n,a.ctypes.data,out.ctypes.data,dt)
 return out.T
def cvwidth(y):
 hist=np.histogram(y,np.arange(-32.125,32.126,.25))[0];hist=gaussian_filter1d(hist.astype(float),.65)
 for k in range(80,6,-1):
  a=np.bincount(np.arange(len(hist))%k,weights=hist)
  if a.std()<=.25*a.mean():return k*.25
 return 0.
def node(a):
 H,v,r=a;x,y,t,*_=cloud(H,v,r,n=4096)
 return H,v,r,cvwidth(y),np.ptp(np.quantile(y,[.05,.95])),np.mean(x),np.median(t),np.quantile(t,.95)
def audit():
 from scipy.interpolate import RegularGridInterpolator
 g=pd.read_csv('grid.csv')
 it=RegularGridInterpolator([g[i].unique() for i in ['H','v','rpm']],g.cv25.to_numpy().reshape(29,11,8),bounds_error=False,fill_value=np.nan)
 d=pd.read_parquet('../spread_v3/out/channel_audit_flights.parquet').query("drone_type=='T100S'").copy()
 d['v4']=it(d[['med_radar_h','med_vxy','med_disc_rpm']].values);d['band']=pd.cut(d.med_radar_h,[-1,1.99999,3.99999,5.99999,7.99999,9.99999,14.99999,16,100],labels=['<2','2-4','4-6','6-8','8-10','10-15','15-16','>16'])
 d['rpm_bin']=100*np.round(d.med_disc_rpm/100);d['delta']=d.v4-d.pass_dist_m
 d[['fid','band','rpm_bin','med_radar_h','med_vxy','med_disc_rpm','pass_dist_m','med_swath','v4','delta']].to_csv('historical.csv',index=False)
 d.groupby(['band','rpm_bin'],observed=True).agg(n=('fid','size'),grid_n=('v4','count'),paired=('delta','count'),bias=('delta','median'),obs=('pass_dist_m','median'),model=('v4','median')).to_csv('bands.csv')
 z=pd.read_csv('../spread_v3/out/step1_ballistic_calibrated_vs_emp.csv').query("mode_grp=='auto' and 600<=rpm_bin<=1100").copy()
 rows=[]
 for a in z.itertuples():
  s=d[(d.rpm_bin==a.rpm_bin)&(d.mode_grp=='auto')&d.pass_dist_m.between(2.5,11.5)&d.med_radar_h.between(2,9.5)]
  b=it([[a.med_H,7,a.med_rpm]])[0];c=it([[s.med_radar_h.median(),s.med_vxy.median(),s.med_disc_rpm.median()]])[0] if len(s) else np.nan
  rows.append([a.rpm_bin,a.obs_dist,a.phys_swath_v3,a.err_m,b,b-a.obs_dist,len(s),s.pass_dist_m.median(),c,c-s.pass_dist_m.median()])
 r=pd.DataFrame(rows,columns='rpm old_pass old_cv old_err v4_at_old v4_err_old n_T100S pass_T100S v4_T100S err_T100S'.split());r.to_csv('width.csv',index=False);print(r.round(3).to_string(index=False));print(len(d),d.v4.count(),len(d[d.med_radar_h>=8]),d[d.med_radar_h>=8].v4.count())
if __name__=='__main__':
 import itertools
 with ProcessPoolExecutor(int(os.getenv('N_WORKERS',10))) as pool:
  rows=[]
  for a in pool.map(node,itertools.product(np.arange(2.,16.1,.5),range(3,14),range(500,1201,100)),chunksize=5):
   rows.append(a)
   if len(rows)%200==0:print(len(rows))
 pd.DataFrame(rows,columns='H v rpm cv25 w90 dx t50 t95'.split()).to_csv('grid.csv',index=False);audit()
