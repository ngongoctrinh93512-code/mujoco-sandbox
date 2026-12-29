from audit76 import read,check,table,Path
from reserve76 import Reserve
check('stress.sha')
if Path('../E73/residual/flights.csv').exists():
 g={r['rid']:float(r['start']) for r in read('../E73/residual/flights.csv')}
 table('initial.csv',[dict(rid=k,initial=g[k]) for k in sorted({r['rid'] for r in read('end.csv')})])
starts={r['rid']:float(r['initial']) for r in read('initial.csv')}
rows=[]
for r in read('end.csv'):
 if r['complete']!='True':continue
 a=Reserve(r['route']).assess(starts[r['rid']],float(r['energy']))
 assert abs(float(r['base'])-a['base'])<1.e-4
 rows.append(dict(kind=r['kind'],day=r['day'],rid=r['rid'],truth=float(r['truth']),**a))
table('risk.csv',rows)
out=[]
for k in ['real','sim']:
 for day in ['2026-12-08','2026-12-25']:
    q=[r for r in rows if r['kind']==k and r['day']==day]
    for mode in ['base','stress','fixed']:
        y=[r['truth']<20 for r in q]
        p=[(r[mode]<20 if mode!='fixed' else r['base']<25) for r in q]
        out.append(dict(kind=k,day=day,mode=mode,n=len(q),low=sum(y),marked=sum(p),fn=sum(a and not b for a,b in zip(y,p)),fp=sum(not a and b for a,b in zip(y,p))))
table('risk_score.csv',out)
print('screen',len(rows))
