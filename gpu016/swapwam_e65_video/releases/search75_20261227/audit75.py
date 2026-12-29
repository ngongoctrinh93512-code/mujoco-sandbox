from pathlib import Path
import csv,json,hashlib,numpy as np,sys
from look import Look
assert __debug__
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(file):
 for line in Path(file).read_text().splitlines():
    h,f=line.split('  ')
    p=Path(file).parent/f
    assert sha(p)==h,p
def table(file,rows):
 def fmt(x):return ('%.6f'%x if isinstance(x,float) else x)
 s=','.join(rows[0])+'\n'+''.join(','.join(str(fmt(x)) if x is not None else '' for x in r.values())+'\n' for r in rows)
 if '--save' in sys.argv:Path(file).write_text(s)
 else:assert s==Path(file).read_text(),file
def end(a):
 m=a['metrics'];n=m['delivered']
 assert len(a['receipts'])==n and all(r[3] and r[4] and r[5]>=250 for r in a['receipts'])
 if m['finished']:
    assert n==m['orders'] and not m['failure'] and len(a['landing'])==1 and a['landing'][0][4]>=100
    assert a['records'][-1][1]=='land' and abs(a['records'][-1][-1]-m['wh'])<.0001
    assert all(x[3]==0 for x in a['heavy'].values())
    assert all(x[2]==x[3]==0 for x in a['light'].values())
    assert all(x[1]==0 for x in a.get('touch',a.get('contact')).values())
    if 'contact' in a:assert all(x[4]==0 for x in a['contact'].values())
 else:assert m['failure'] and not a['landing']
 return m
def four():
 check('four.sha');rows=[]
 for row in csv.DictReader(open('cost/four.csv')):
    rid=row['rid'];d=Path('four')/rid
    a=json.loads((d/'result.json').read_text());m=end(a)
    t,b,rt,rb,w=a['point']
    x=np.load(d/'trace.npz')['flight'];z=np.load(d/'prior.npz')['flight'][:,:10]
    i=np.sum(z[:,0]<t+1e-6)
    np.testing.assert_allclose(x[:i],z[:i],rtol=0,atol=1e-5)
    assert abs(b-float(row['sim_soc']))<.0001 and rb==float(row['real_soc'])
    assert abs(x[i,7]-rb)<.1 and np.min(np.diff(x[:,8]))>=-1.e-6
    assert abs(x[-1,8]-m['wh'])<.001
    ok=m['finished'];real=float(row['actual'])
    rows.append(dict(case=rid,prior_n=i,t=t,b=b,measured_t=rt,measured_soc=rb,prior_stop=float(row['sim_stop']),prior_status=row['same_timepoint'],delivered=m['delivered'],status=m['failure'] or 'ok',stop=m['seconds'],stop_soc=a['end'],real_end=real,error=a['end']-real if ok else None,wh=m['wh'],last_wh=m['wh']-w))
 table('four.csv',rows);return rows
def camera(groups):
 ref=np.load('test/out/old_route.npz')['flight'];rows=[]
 for group in groups:
    check(group+'/outputs.sha')
    for f in sorted(Path(group+'/out').glob('*.json')):
        a=json.loads(f.read_text());m=end(a);c=a['scene'];base=c['old'];log=a['log'];conf=c.get('confirm',[None]*3)
        z=np.load(f.with_suffix('.npz'));x=z['flight'];imgs=z['images']
        pre=log[0][0] if log else a['receipts'][1][0]
        assert np.array_equal(x[x[:,0]<pre],ref[ref[:,0]<pre]),f
        assert len(imgs)==len(log) and abs(x[-1,7]-a['last'])<.01
        if log:
            lk=Look(np.array(base),1 if c['rule']=='plus' else -1)
            if c['rule']=='static':lk.plan=lk.plan[:1]
            for row,img in zip(log,imgs):
                lk.sense(row[0],np.array(row[1:4]),np.array(row[4:7]),img)
                np.testing.assert_allclose(np.array(lk.log[-1],float),np.array(row,float),atol=1e-7,rtol=0,equal_nan=True)
            assert lk.lock==(conf[0] is not None)
            if lk.lock:
                assert conf[1]<=2.5 and conf[2]<.9 and np.linalg.norm(lk.target[:2]-c['placed'][:2])<.9
            else:assert not m['finished']
        r=a['approaches'][-1] if '3' in a['touch'] else [None]*10
        hooks=[v for v in a['records'] if v[1]=='hook' and v[3]==3]
        t=hooks[0][0] if hooks else None
        if t:assert r[6]<.30 and r[7]<.50 and r[8]<.80
        if 'events' in a and m['finished']:assert a['events'][-1][0]=='done'
        gap=a['touch'].get('3',[None]*5)
        held=bool(gap[4])
        if held:assert f.stem=='right_plus_3.0' and group=='pace' and abs(gap[4]-.458)<1.e-7
        rows.append(dict(batch=group,name=f.stem,frames=len(log),lock=conf[0],body_gap=conf[1],est_gap=conf[2],tip_speed_entry=r[3],peak_swing=r[9],tip_gap_end=r[6],clearance=a['light']['3'][0],hook=t,return_s=t-a['receipts'][1][0] if t else None,return_pp=a['records'][6][4]-hooks[0][4] if t else None,status=m['failure'] or 'ok',n=m['delivered'],stop=m['seconds'],soc=a['last'],wh=m['wh'],tip_clear_m=gap[3],below_s=gap[4],eligible=int(m["finished"] and not held and not m["low"]),legacy_cost=m["cost"],raw_utility=m["delivered"]-16*int(bool(m["failure"]))-4*m["low"]-.5*m["seconds"]/(m["seconds"]+360)-.5*m["wh"]/(m["wh"]+1200)))
 table('search.csv',rows);return rows
if __name__=='__main__':
 rows=camera(['test'] if '--first' in sys.argv else ['test','pace'])
 print(len(rows),sum(r['frames'] for r in rows),'frames',sum(r['status']=='ok' for r in rows),'ok')
 if '--first' not in sys.argv:
    assert len(rows)==20
    r=four();print('four',len(r))

