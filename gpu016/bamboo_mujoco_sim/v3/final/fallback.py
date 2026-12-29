"""Offline sensitivity only. Keep failed primary simulations in denominator."""
from simulate import *
if __name__=='__main__':
 todo=[]
 for r in pd.read_csv('../validation_jobs.csv').to_dict('records'):
  item=json.load(open('main/'+r['record_id']+'.json'))
  if not item['success']:todo.append((r,'retry'))
 from retry_sim import one as retry
 with mp.Pool(10) as pool:
  print(pool.map(retry,todo))
