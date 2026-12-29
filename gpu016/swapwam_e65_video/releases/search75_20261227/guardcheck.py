from audit75 import end,check
import csv,numpy as np,json,sys
from pathlib import Path
check('guard/outputs.sha')
out={}
for pace in ('3.0','4.5'):
 name='right_plus_'+pace
 p=Path('pace/out')/name;g=Path('guard/out')/name
 def get(p):
    a=json.loads(Path(str(p)+'.json').read_text())
    z=np.load(Path(str(p)+'.npz'));return a,z['flight'],z['images']
 a,x,rgb=get(p);b,y,img=get(g)
 assert np.array_equal(img,rgb) and a['log']==b['log']
 assert np.array_equal(x[:len(y)-1],y[:-1])
 m=end(b)
 if pace=='3.0':
    assert m['failure']=='approach_clearance' and m['delivered']==2 and m['seconds']<a['records'][7][0]
    assert b['touch']['3'][3]<.5 and b['touch']['3'][4]==.002
    assert b['records']==a['records'][:7] and not b['events']
 else:
    assert np.array_equal(x,y) and m==a['metrics'] and m['finished']
    assert b['touch']['3'][3]>=.5
 out[name]=dict(failure=m['failure'],settled=m['finished'],delivered=m['delivered'],min_approach=b['touch']['3'][3],same_prefix=len(y)-1,stop=m['seconds'])
def read(p):return list(csv.DictReader(open(p)))
r=read('search.csv');q=read('paired.csv');f=read('four.csv')
assert len(r)==20 and len(q)==18 and len(f)==4
assert all(x['status']=='ok' for x in f) and sum(x['status']=='ok' for x in q if x['arm']=='strict')==8
v=dict(guard=out,frames=sum(int(x['frames']) for x in r),historical_completed=sum(x['status']=='ok' for x in r),historical_screened=sum(int(x['eligible']) for x in r),fourth_conditional_mae=round(sum(abs(float(x['error'])) for x in f)/4,5),rl_training=False,game_update=False)
s=json.dumps(v,indent=2,ensure_ascii=False)+'\n'
if '--save' in sys.argv:Path('gate75.json').write_text(s)
else:assert s==Path('gate75.json').read_text()
print(s)
