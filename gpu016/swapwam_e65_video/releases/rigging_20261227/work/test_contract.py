"""Replay E68 reports without loading a simulator. Test credit, swap, abort and paired comparison."""
from pathlib import Path
import sys,json,os,copy,csv,math,itertools
p=Path(__file__).resolve().parent
b=Path(os.environ.get('BASE68',p.parents[1]/'E68/work'))
if not b.is_dir():b=Path('/data/swapwam_e65_video/releases/approach_20261227/work')
sys.path.insert(0,str(b))
from contract import audit,compare,potential
def reject(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError('accepted invalid report')
def run():
    assert __debug__
    z={};rows=[]
    for f in sorted((b/'matched').glob('*.json')):
        a=json.loads(f.read_text());v=audit(a);m=a['metrics'];s=a['spec']
        k=s['case'],s['event_order'];assert a['arm'] not in z.setdefault(k,{})
        z[k][a['arm']]=a
        rows.append(dict(case=k[0],event=k[1],rule=a['arm'],**v,total=sum(v.values()),wh=m['wh'],seconds=m['seconds'],low=m['low'],swaps=m['swaps'],failure_code=m['failure']))
        reject(audit,dict(a,utility=v,net_reward=sum(v.values())+1.))
        # A duplicate ticket without the corresponding new hook/release is invalid even if count equals manifest.
        if len(a['receipts'])>=2:
            q=copy.deepcopy(a);r=[x for x in q['records'] if x[1]=='receipt']
            q['receipts'][1]=q['receipts'][0]
            if abs(r[1][0]-r[0][0])>0 and r[1][2]==r[0][2]:reject(audit,q)
        if m['finished']:
            for key in ('kg','seconds','wh','low','swaps'):
                q=copy.deepcopy(a);q['metrics'][key]+=1;reject(audit,q)
            for kind in ('hook','release','land'):
                q=copy.deepcopy(a);j=next(i for i,x in enumerate(q['records']) if x[1]==kind)
                q['records'].pop(j);reject(audit,q)
            q=copy.deepcopy(a);q['records'][1][1]='platform';reject(audit,q)
            q=copy.deepcopy(a);q['records'][2][4]=101;reject(audit,q)
            q=copy.deepcopy(a);q['receipts'][0][2]=-.5;reject(audit,q)
            if m['swaps']:
                q=copy.deepcopy(a);q['spec']['swap_seconds']+=2;reject(audit,q)
        for k0 in ('seed','wind','known','view','initial_soc'):
            q=copy.deepcopy(a);q['spec'][k0]='changed';reject(compare,a,q)
    pairs=[compare(v[x],v[y]) for v in z.values() for x,y in itertools.combinations(sorted(v),2)]
    assert len(rows)==16 and len(pairs)==24
    for n in range(1,9):
        def val(d,fail,low,work):
            return sum(potential(dict(orders=n,delivered=d,low=low,swaps=0,interventions=work,seconds=work,wh=work,failure=fail),work).values())
        assert val(n,False,n,10**9)>val(n,True,0,0)
        for k in range(n):
            assert val(n,False,k,10**9)>val(n,False,k+1,0)
            assert val(k+1,True,0,10**9)>val(k,True,0,0)
            assert val(k,True,0,10)>val(k,True,0,11)
    output=p/'scores.csv'
    if '--write' in sys.argv:
        with output.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        ref=list(csv.DictReader(output.open()))
        assert len(rows)==len(ref)
        for a,r in zip(rows,ref):
            for k,v in a.items():
                if str(v)!=r[k]:assert abs(float(v)-float(r[k]))<1.e-6
    print('PASS 16 E68 episodes, 24 pairs, 1-8 orders, invalid payouts, event order and pairing')
    for name in sorted(p.glob('report_*.json')):
        q=json.loads(name.read_text());audit(q)
        if q['metrics']['finished']:
            r=z[q['spec']['case'],q['spec']['event_order']]['fixed']
            assert compare(r,q)['status']=='tie'
            assert r['records']==q['records'] and r['landings']==q['landings']
            print('PASS identical E68 fixed trajectory',name.name)
if __name__=='__main__':run()

