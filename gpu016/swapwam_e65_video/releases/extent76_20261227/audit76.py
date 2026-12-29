from pathlib import Path
import os,hashlib,csv,numpy as np,sys,json
base=Path(__file__).resolve().parent
os.chdir(base)
old=base.parent/'E75'
if not old.is_dir():old=Path('/data/swapwam_e65_video/releases/search75_20261227')
sys.path.insert(0,str(old))
from look import Look
from audit75 import check,table,end
assert __debug__
def load(p):return json.loads(Path(p).read_text())
def read(p):return list(csv.DictReader(open(p)))
def map_tests():
 rows=[]
 check('wide/reports.sha')
 for f in sorted(Path('wide').glob('*_*.json')):
    a=load(f);b=load(old/'strict'/f.name)
    a1,b1=a['metrics'],b['metrics']
    assert a1['finished']==b1['finished']==True and a1['kg']==b1['kg']==92.44
    assert a['spec']['modifier']=='E76-extended' and dict(a['spec'],modifier='E75-strict')==b['spec']
    assert a['extent'][:6]==[506,161,252.5,80.,226.55206298828125,10.]
    assert abs(a['extent'][6]-169.04366)<.001
    assert a['score75']['clearance']['1'][3]>=.5 and a['score75']['clearance']['1'][1]==0
    assert len(a['receipts'])==len(a['landings'])==1 and a['landings'][0][4]>=100
    dt=a1['seconds']-b1['seconds'];de=a1['wh']-b1['wh']
    assert abs(dt)<.02 and abs(de)<.1
    rows.append(dict(name=f.stem,kg=a1['kg'],seconds=a1['seconds'],wh=a1['wh'],delta_seconds=dt,delta_wh=de,min_hook=a['score75']['clearance']['1'][3],min_original=b['score75']['clearance']['1'][3]))
 assert len(rows)==8
 table('extent.csv',rows)
def compare():
 rows=[];seen={};ref=None
 for g in ('detour','shaped'):
    check(g+'/reports.sha')
    for f in sorted(Path(g+'/out').glob('*.json')):
        a=load(f);assert a['ncol']==506
        c=a['scene'];z=np.load(f.with_suffix('.npz'));x=z['flight'];frames=z['images']
        assert c['where']=='right' and c['rule']=='plus' and a['turn']==('turn' in a['name'])
        s=Look(np.array(c['old']),1)
        if a['turn']:s.plan=np.vstack((s.plan[:1],np.array([[45.25,32.32,49.],[44.,3.,49.]])+s.prev,s.plan[2:]))
        assert len(a['log'])==len(frames)>0
        for y,b in zip(a['log'],frames):
            s.sense(y[0],np.array(y[1:4]),np.array(y[4:7]),b)
        np.testing.assert_allclose(np.array(s.log,float),np.array(a['log'],float),atol=1e-7,rtol=0,equal_nan=True)
        assert s.lock==('confirm' in c)
        start=s.log[0][0];xy=x[:,1:3]
        if ref is None:ref=x[x[:,0]<start]
        assert np.array_equal(x[x[:,0]<start],ref)
        if g=='detour':seen[f.stem]=a
        else:
            q=seen[f.stem];assert q['records'][:7]==a['records'][:7]
            assert q['receipts'][:2]==a['receipts'][:2]
            assert q['log'][0]==a['log'][0] and q['pace']==a['pace']
        m=a['metrics']
        assert x[:,1].max()<=465 and np.abs(x[:,2]).max()<=80
        assert np.all(np.diff(x[:,8])>=-1e-8) and abs(m['wh']-x[-1,8])<1e-5
        assert m['orders']==3 and m['delivered']==len(a['receipts'])
        if m['finished']:
            end(a);assert a['events'][-1][0]=='done' and s.lock
            assert c['confirm'][1]<=2.5 and a['touch']['3'][3]>=.5
            assert a['approaches'][-1][6]<.3 and a['approaches'][-1][7]<.5 and a['approaches'][-1][8]<.8
        else:assert m['failure'] and not a['landing']
        ar=a['approaches'][-1] if '3' in a['touch'] else [None]*10
        xs=x[x[:,0]>=start];hp=next((v for v in a['records'] if v[1]=='hook' and v[3]==3),None)
        path=None
        if hp:
            leg=xy[(x[:,0]>=a['receipts'][1][0])&(x[:,0]<=hp[0])]
            path=float(np.sum(np.linalg.norm(np.diff(leg,axis=0),axis=1)))
        rows.append(dict(batch=g,arm=f.stem,pace=a['pace'],turn=int(a['turn']),frames=len(s.log),lock=c.get('confirm',[None])[0],xmax=x[:,1].max(),beyond_s=np.diff(x[:,0])[x[:-1,1]>433].sum(),approach_speed=ar[3],approach_peak=ar[9],min_tip=a['touch'].get('3',[None]*4)[3],hook=hp[0] if hp else None,path_m=path,status=m['failure'] or 'ok',n=m['delivered'],kg=m['kg'],stop=m['seconds'],wh=m['wh'],stop_soc=a['last']))
 assert len(rows)==12
 table('detour.csv',rows)
 print('search replays',len(rows),'frames',sum(x['frames'] for x in rows))
def gauge():
 check('frozen.sha');check('protocol.sha')
 a=read('end.csv');assert len(a)==192 and len(set(r['rid'] for r in a))==96
 m=read('mae.csv');f=read('phases.csv')
 for r in m:
    if r['phase']=='sample':continue
    q=[z for z in f if (z['kind'],z['day'],z['phase'])==(r['kind'],r['day'],r['phase'])]
    assert len(q)==int(r['count'])
    for col in ['base','new']:
        d={}
        for z in q:d.setdefault(z['rid'],[]).append(abs(float(z[col])-float(z['truth'])))
        assert abs(float(r[col])-np.mean([np.mean(x) for x in d.values()]))<1.e-6
        if r['phase']=='end':
            assert sum(float(z[col])>=20>float(z['truth']) for z in q)==int(float(r['fn_'+col]))
            assert sum(float(z[col])<20<=float(z['truth']) for z in q)==int(float(r['fp_'+col]))
 v=read('modecost.csv')
 assert len(v)==41 and sum(z['group']=='primary' for z in v)==25
 for z in v:
    assert abs(sum(float(z[k]) for k in ['time_eq','rate_eq','unexplained_eq'])-float(z['observed_eq']))<1.e-5
 print('meter 96, paired contrasts 25+16')
if __name__=='__main__':
 gauge();map_tests()
 if '--map' not in sys.argv:compare()
