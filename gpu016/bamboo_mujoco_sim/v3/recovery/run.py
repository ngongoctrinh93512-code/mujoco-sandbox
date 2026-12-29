from simulate import *
import time
rows=pd.read_csv('../jobs.csv').to_dict('records')
if __name__=='__main__':
 with mp.Pool(18) as pool:
  remaining={r['record_id']:r for r in rows}
  results=[]
  # Experimental paired reruns: fixed first 8 day + first 16 test and all failures; NEVER replace primary rows.
  fixed={r['record_id'] for r in rows[:8]+rows[32:48]}
  while remaining:
   for rid in list(remaining):
    f=Path('../stable/main')/(rid+'.json')
    if f.exists():
     r=remaining.pop(rid)
     if rid in fixed or not json.loads(f.read_text())['success']:
      results.append(pool.apply_async(one,((r,'main'),)))
    elif f.with_suffix('.err').exists():remaining.pop(rid)
   if remaining: time.sleep(10)
  print([r.get() for r in results])
