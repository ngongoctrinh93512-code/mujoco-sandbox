from tracks import *
from evaluate import boot
q=pd.read_csv('results.csv')
prior=json.load(open('prior.json'))
ids=set(q.record_id)
out=[]
for rid,h in prior.items():
 assert all(src not in ids and (pd.Timestamp(h['target'])-pd.Timestamp(ts)).total_seconds()>1800 for src,ts in h['sources'])
 row=dict(record_id=rid,n_history=len(h['sources']))
 ref=Path('refs')/(rid+'.npz')
 if ref.exists():
  a=np.load(ref)['legs']
  pred=np.stack([arc(np.asarray(h[k])) for k in ['waypoints_to_B','waypoints_to_A']])
  row.update({'prior_'+k:v for k,v in score(pred,a).items()})
 p=Path('final/prior')/(rid+'.json')
 if p.exists():
  r=json.loads(p.read_text());row['sim_ok']=r['success'];row['reason']=r['failure_reason'];row['time_prior']=r['cycle_time_s']
  if r['success'] and ref.exists():row.update({'closed_'+k:v for k,v in score(physical(p.with_suffix('.npz')),a).items()})
 out.append(row)
z=q[['record_id','split','line_cte','line_frechet','success','cte','frechet','real','cycle_time_s']].merge(pd.DataFrame(out),how='left',on='record_id')
z.to_csv('history_results.csv',index=False)
for split in ['confirm','test','geometry','day','dev']:
 g=z[z.split==split];s=g.dropna(subset=['prior_cte'])
 if not len(s):continue
 print(split,len(g),g.n_history.count(),len(s),'line vs history paired medians',s.line_cte.median(),s.prior_cte.median(),'Frechet',s.line_frechet.median(),s.prior_frechet.median(),'fraction better',(s.line_cte>s.prior_cte).mean())
p=z[z.sim_ok.notna()];a=p[(p.sim_ok==True)&(p.success==True)].dropna(subset=['closed_cte','cte'])
print('sim',p.groupby(['split','sim_ok']).size())
print('usable pairs',len(a),'medians',a.cte.median(),a.closed_cte.median(),'mean delta',boot(a.closed_cte-a.cte),'T MAE', (a.cycle_time_s-a.real).abs().mean(),(a.time_prior-a.real).abs().mean())
print('failure',p.reason.value_counts())
