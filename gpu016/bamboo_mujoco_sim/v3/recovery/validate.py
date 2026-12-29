from simulate import *
if __name__=='__main__':
 rows=pd.read_csv('../validation_jobs.csv').to_dict('records')
 with mp.Pool(int(os.getenv('WORKERS','88'))) as pool:
  for i,s in enumerate(pool.imap_unordered(one,[(r,'main') for r in rows])):
   print(i+1,s,flush=True)
  for i,s in enumerate(pool.imap_unordered(one,[(r,t) for r in rows[:12] for t in ['fine','pid']])):
   print('pair',i+1,s,flush=True)
