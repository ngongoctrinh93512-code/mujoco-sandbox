from tracks import *
from scipy.stats import binomtest
import multiprocessing as mp
def process(arg):
 tag,rid=arg;stem=Path(tag)/rid
 item=json.loads(stem.with_suffix('.json').read_text())
 if tag!='final/main':return item
 a=np.load(stem.with_suffix('.npz'))
 item['hook_gap']=float(a['capture_gap'].max());item['peak_tilt']=float(a['tilt'].max())
 item['peak_speed']=float(np.linalg.norm(a['uav_vel'][:,:2],axis=1).max())
 for k in np.unique(a['phase']):item['seconds_'+k]=float(np.sum(a['phase']==k)/10.)
 if not item['success']:return item
 pred=physical(stem.with_suffix('.npz'))
 phase=a['phase'];p=a['uav_pos'][:,:2]
 item['distance']=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
 ref=Path('refs')/(rid+'.npz')
 if ref.exists():
  legs=np.load(ref)['legs']
  item.update(score(pred,legs))
 item['pp']=item['total_energy_Wh']/21.525
 return item
def data(name,ids):
 paths=[(name,i) for i in ids if (Path(name)/(i+'.json')).exists()]
 if not paths:return pd.DataFrame(columns=['record_id'])
 with mp.Pool(6) as pool:res=pool.map(process,paths)
 return pd.DataFrame(res).rename(columns={'scene_id':'record_id'})
def boot(x):
 # Each full-physics test row corresponds to a distinct site.
 x=np.asarray(x);x=x[np.isfinite(x)];rng=np.random.default_rng(20261214)
 return [float(np.mean(x)),*np.quantile(rng.choice(x,(5000,len(x)),replace=True).mean(axis=1),[.025,.975]).tolist()]
def evaluate():
 q=pd.read_csv('truth.csv').merge(pd.read_csv('audit.csv'),validate='1:1').merge(pd.read_csv('internal.csv')[['record_id','simple','reduced','reduced_pp','real','real_pp']],validate='1:1')
 allq=q[q.split.isin(['geometry','test'])]
 assert allq.site_id.nunique()>=400 and q[q.split=='test'].site_id.nunique()==256
 q.loc[q.record_id.isin(pd.read_csv('confirm_ids.csv').record_id),'split']='confirm'
 ids=list(pd.read_csv('validation_jobs.csv').record_id)
 for p in ['main','stable/main','final/main','final/fine','final/pid']:
  a=data(p,ids)
  if p=='final/main':q=q.merge(a,how='left',on='record_id',validate='1:1')
  else:
   tag={'main':'original','final/fine':'fine','final/pid':'pid','stable/main':'intermediate'}[p]
   q=q.merge(a.rename(columns={k:tag+'_'+k for k in a.columns if k!='record_id'}),on='record_id',how='left',validate='1:1')
 q['time_error']=q.cycle_time_s-q.real
 q['battery_error']=q.pp-q.real_pp
 q['dist_ape']=(q.distance*q.platform_laps/q.trajectory_length_m-1).abs()*100
 q.to_csv('results.csv',index=False)
 print('Raw KML',len(q),'npoints',q.npts.sum(),'when',q.when.sum(),'Z nonzero',q.z_nonzero.sum(),'length discrepancy',abs(q.length_ratio-1).max())
 print('New',len(allq),'n sites',allq.site_id.nunique(),'available laps',(allq.detected>0).sum(),'exact agreement',sum(allq.detected==allq.platform_laps))
 print('Line geometry',allq[['line_cte','line_p90','line_frechet']].median())
 print('Test jobs',q.success.notna().sum())
 report={}
 for name in ['confirm','test','dev','day']:
  g=q[q.split==name];s=g[g.success==True];bat=s[s.real_pp.notna()];b=bat[bat.real_pp>0]
  if not len(s):continue
  print(name,len(g),len(s),g.failure_reason.value_counts(),g.original_failure_reason.value_counts())
  ci=binomtest(len(s),len(g[g.platform_laps>0])).proportion_ci()
  info={'n':len(s),'completion_ci':[ci.low,ci.high],'ray_max':g.ray.max(),'time_mae':boot(s.time_error.abs()),'time_mdape':100*(s.time_error/s.real).abs().median(),'time_p90':s.time_error.abs().quantile(.9),'time_bias':s.time_error.mean(),'time_r':s.real.corr(s.cycle_time_s),'distance_mdape':s.dist_ape.median(),'battery_N':len(bat),'battery_mae':boot(bat.battery_error.abs()) if len(bat) else [],'battery_mdape':100*(b.battery_error/b.real_pp).abs().median(),'battery_positive':len(b),'simple_mae':(s.simple-s.real).abs().mean(),'reduced_mae':(s.reduced-s.real).abs().mean(),'mae_delta_vs_simple':boot(s.time_error.abs()-(s.simple-s.real).abs()),'cte_delta_vs_line':boot(s.cte-s.line_cte),'delivery_p90':s.delivery_error_m.quantile(.9),'under3m':int((s.delivery_error_m<=3).sum()),'q90_of_cte':s.cte.quantile(.9),'max_gap':s.hook_gap.max()}
  info.update(s[['cte','p90','frechet','along','empty','loaded','line_cte','line_p90','line_frechet','delivery_error_m','max_tension_N']].median().to_dict())
  info['n_geometry']=int(s.cte.notna().sum())
  info['time_medae']=s.time_error.abs().median()
  info['time_mdape_all_simple']=100*((g.simple-g.real)/g.real).abs().median()
  info['energy_bias_pp']=s.battery_error.mean()
  info['within_3m_delivery']=int((s.delivery_error_m<=3).sum())
  info['battery_mae_positive']=b.battery_error.abs().mean()
  info['time_pass_15s']=int((s.time_error.abs()<=15).sum())
  info['joint_pass']=int(((s.time_error.abs()<=15)&(s.cte<=5)&(s.delivery_error_m<=3)).sum())
  info['flight_s_sum']=s.flight_s.sum()
  info['sim_s_sum']=(s.cycle_time_s*s.platform_laps).sum()
  info['line_frechet_delta']=boot(s.frechet-s.line_frechet)
  info['n_eligible']=int((g.platform_laps>0).sum())
  info['n_evaluated']=int(g.success.notna().sum())
  info['failure_counts']=g[g.success==False].failure_reason.value_counts().to_dict()
  report[name]=info;print(json.dumps(info,indent=2))
  if name=='day':print('paired daily sums obs,sim,kg,laps',s.flight_s.sum(),(s.cycle_time_s*s.platform_laps).sum(),s.net_payload_kg.sum(),s.platform_laps.sum())
  if name in ['test','confirm']:
   for _,h in s.groupby(pd.cut(s.range_m,[0,150,350,np.inf]),observed=True):
    print('distance',_,len(h),h.cte.median(),h.time_error.abs().mean(),h.battery_error.abs().mean())
   print('aircraft overlap with dev',len(set(g.aircraft_fe)&set(q[q.split=='dev'].aircraft_fe)))
   for key in ['fine','pid','intermediate']:
    if key+'_success' not in g:continue
    u=s[s[key+'_success']==True]
    print(key,g[key+'_success'].notna().sum(),len(u),'abs time delta median',(u.cycle_time_s-u[key+'_cycle_time_s']).abs().median(),'energy rel diff median',(u.total_energy_Wh/u[key+'_total_energy_Wh']-1).abs().median(),'swing means',u.loaded_max_swing_deg.mean(),u[key+'_loaded_max_swing_deg'].mean())
 json.dump(report,open('stats.json','w'),indent=2,allow_nan=False)
if __name__=='__main__':evaluate()
