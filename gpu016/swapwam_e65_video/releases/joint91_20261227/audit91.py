"""Paired physics timings and force traces; case selection kept independent of outcome."""
import json,csv,hashlib,sys
from pathlib import Path
import numpy as np
from joint91 import roster,read
from release87 import test_row
from impulse88 import inspect
from trace89 import pulse
from fit83 import check
def audit(host):
    flags=[];windows=[]
    for i,late in roster(host):
        for arm in ('keep','joint'):
            p=Path('control' if late and arm=='keep' else 'combined91runs')/(i+'_'+arm+'.json')
            a=read(p);m=a['metrics'];v=test_row(p)
            v.update(late=late,seconds=m['seconds'],wh=m['wh'],score=check(a),low=m['low'],trim=max([0]+[r[5] for r in a.get('seating',[])]),soft=len(a.get('soft',[])),slack=a.get('slack',0),mean100='',mean20='',max_swing='',ms_gt10='')
            x=np.load(p.with_suffix('.npz'))['rows']
            if arm=='keep':
                initial=a;ref=x
            else:
                assert a['spec']==initial['spec'] and a['initial_hash']==initial['initial_hash'] and a['records'][:2]==initial['records'][:2]
                if len(ref) and (ref[:,1]==4).any():
                    j=np.where(ref[:,1]==4)[0][0];assert np.array_equal(x[:j+1],ref[:j+1])
                else:assert np.array_equal(x,ref) and m==initial['metrics']
            if v['first_touch']!='':
                r=inspect(p)
                v.update(mean100=r['maxavg_100'],mean20=r['maxavg_20'],max_swing=x[:,23].max(),ms_gt10=r['ms_gt10'])
            if v['finished']:
                windows.append(pulse(p))
            flags.append(v)
    return flags,windows
if __name__=='__main__':
    id=sys.argv[1];rows,b=audit(int(id))
    with open('audit91'+id+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    Path('pulse91'+id+'.json').write_text(json.dumps(b,allow_nan=False))
    print('audit',len(rows),len(b),[len(q['trace']) for q in b if len(q['trace'])!=131],sum(r['finished']!=r['valid'] for r in rows))
