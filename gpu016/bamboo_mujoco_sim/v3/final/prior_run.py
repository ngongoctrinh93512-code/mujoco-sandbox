from simulate import *
if __name__=='__main__':
 prior=json.load(open('../prior.json'))
 rows=pd.read_csv('../validation_jobs.csv').to_dict('records')
 rows=[r for r in rows if r['record_id'] in prior]
 print('available',len(rows),flush=True)
 from prior_sim import one as run_prior
 jobs=[(dict(r,**{k:v for k,v in prior[r['record_id']].items() if k.startswith('waypoints_')}),'prior') for r in rows[:48]]
 with mp.Pool(24) as pool:
  for i,s in enumerate(pool.imap_unordered(run_prior,jobs)):print(i+1,s,flush=True)
