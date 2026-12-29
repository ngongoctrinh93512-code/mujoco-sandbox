from audit75 import check,table
from pathlib import Path
import json,sys,numpy as np
def reports(folder):
 check(folder+'/outputs.sha')
 rows={}
 for f in sorted(Path(folder).glob('*_*.json')):
    a=json.loads(f.read_text());m=a['metrics'];s=a['spec'];q=a['score75']
    assert m['orders']==1 and s['kg']==[92.44] and s['seed']==4298 and s['known'] and s['initial_soc']==100 and not s['wind'] and not m['swaps']
    assert len(a['log'])==a['steps'] and {k[2] for k in a['log']}<={0,12}
    assert m['delivered']==len(a['receipts']) and len(a['landings'])==int(m['finished'])
    if m['finished']:
        assert m['delivered']==1 and abs(m['kg']-92.44)<1e-6 and q['confirmed'] and not m['failure']
        r=a['receipts'][0];l=a['landings'][0]
        assert r[1]<=2.5 and r[2]<=.5 and r[3] and r[4] and r[5]>=100 and l[1]<=1.5 and l[2]<=.25 and l[3]==2 and l[4]>=100
    else:assert m['failure']
    u=m['delivered']-4*int(bool(m['failure']))-2*m['low']-.5*m['seconds']/(120.+m['seconds'])-.5*m['wh']/(400.+m['wh'])
    assert abs(q['undiscounted_return']-u)<1e-7 and abs(sum(q['components'].values())-u)<1e-7
    if folder=='strict' and m['finished']:
        ar=q['clearance']['1'];assert ar[1]==ar[4]==0 and ar[3]>=.5
    rows[f.stem]=a
 for name,a in rows.items():
    ref=rows[name.split('_')[0]+'_minus_3']
    assert a['initial_hash']==ref['initial_hash'] and a['log'][:205]==ref['log'][:205] and abs(a['score75']['first']-51.39)<1e-5
 return rows
def run():
 old=reports('fair');assert len(old)==10
 sets={'fair':old}
 if '--first' not in sys.argv:
    new=reports('strict');assert len(new)==8
    sets.update(strict=new)
    for name,a in new.items():
        b=old[name];n=len(a['log'])
        assert a['log']==b['log'][:n]
        if a['metrics']['failure']!='approach_clearance': assert a['metrics']==b['metrics']
 rows=[]
 for g,arms in sets.items():
    for k,a in arms.items():
        q=a['score75'];m=a['metrics']
        rows.append(dict(arm=g,name=k,frames=q['frames'],confirmed=int(q['confirmed']),status=m['failure'] or 'ok',delivered=m['delivered'],kg=m['kg'],s=m['seconds'],wh=m['wh'],utility=q['undiscounted_return'],min_hook=q.get('clearance',{}).get('1',[None]*4)[3]))
 table('paired.csv',rows)
 print('paired',len(rows))
if __name__=='__main__':run()
