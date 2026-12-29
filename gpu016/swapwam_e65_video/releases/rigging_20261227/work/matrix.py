"""Audit rule paths before comparing endpoints. No partial-work energy gains."""
from pathlib import Path
import os,json,csv,sys,itertools
from test_contract import b,p
from contract import audit,compare
def save(fn,rows):
    dst=p/fn;fields=list(dict.fromkeys(k for u in rows for k in u))
    if '--write' in sys.argv:
        with dst.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
    else:
        z=list(csv.DictReader(dst.open()));assert len(z)==len(rows)
        for i,j in zip(z,rows):
            for k in fields:
                if str(j.get(k,''))!=i[k]:assert abs(float(i[k])-float(j[k]))<1.e-6
def main():
    assert __debug__
    rows=[];pairs=[]
    for name in ['R7875193180','R4511853386']:
        for mode in ['coarse','familiar']:
            trials={}
            for arm in (['keep','fixed','adaptive','pack'] if mode=='coarse' else ['adaptive','pack']):
                f=p/'runs'/(name+'_'+mode+'_'+arm+'.json')
                if arm=='adaptive' and mode=='familiar':f=b/'matched'/(name+'_4_adaptive.json')
                a=trials[arm]=json.loads(f.read_text());v=audit(a);s=a['spec'];m=a['metrics']
                assert a['arm']==arm and s['view']=='no_render' and s['case']==name and s['wind']==0.
                assert (s['orders'],s['seed'],s['known'],s['event_order'])==((6,4298,False,0) if mode=='coarse' else (4,42,True,4))
                assert all(q[2] in (8,10,12) and len(q[1])==64 for q in a['log'])
                rows.append(dict(case=name,mode=mode,arm=arm,decisions=' '.join(str(q[2]) for q in a['log']),utility=sum(v.values()),**{k:m[k] for k in ('orders','delivered','finished','failure','low','swaps','kg','wh','seconds')}))
            for (x,a),(y,t) in itertools.combinations(trials.items(),2):
                d=compare(a,t);first=0
                for i,(u,v) in enumerate(zip(a['log'],t['log']),1):
                    assert u[:2]==v[:2] and u[3]==v[3]
                    if u[2]!=v[2]:
                        first=i;break
                if not first:
                    assert a['log']==t['log'] and a['records']==t['records'] and a['metrics']==t['metrics']
                if 'wh' in d:assert a['metrics']['kg']==t['metrics']['kg']
                pairs.append(dict(case=name,mode=mode,base=x,test=y,diverged_at=first,**d))
    assert len(rows)==12 and len(pairs)==14
    save('runs.csv',rows);save('compare.csv',pairs)
    print('PASS 12 reports, 14 paired tests, identical observations through first disagreement')
if __name__=='__main__':main()

