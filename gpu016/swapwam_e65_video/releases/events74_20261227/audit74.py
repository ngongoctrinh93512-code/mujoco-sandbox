"""Read only, re-grade release records. Does not require the private 10 Hz archive."""
import os,csv,sys,json,math
from pathlib import Path
from copy import deepcopy
root=Path(__file__).resolve().parent
old=Path('/data/swapwam_e65_video/releases')
def dep(local,remote):
    p=root.parent/local
    return p if p.is_dir() else old/remote
sys.path.insert(0,str(dep('E70','clearance_20261227')))
from attempt_contract import settle
from benchmark70 import evaluate
os.chdir(root)
assert __debug__
def read(p):return json.loads(Path(p).read_text())
def tab(p):return list(csv.DictReader(open(p+'.csv')))
def close(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-6)
def grade():
    events=read('cross.json')
    rows=tab('cross')
    assert len(events)==len(rows)==6
    for r in rows:
        a=events[r['arm']];m=settle(a['manifest'],a)
        assert m['signed']==2 and not m['complete'] and not m['comparable']
        assert m['landed']==a['fast']==(r['landed']=='True')
        close(m['seconds'],r['seconds']);close(m['wh'],r['wh']);close(a['end'],r['end'])
        assert a['clearance']>.5 and int(r['shared_frames'])>3000
        assert int(r['transport'])==2 and int(r['extra'])==int(r['local'])==1
    for g in ('brief','regular','delayed'):
        a,b=[v for v in events.values() if v['pair']==g]
        assert a['pause']==b['pause'] and a['delay']==b['delay'] and a['fast']!=b['fast']
        assert a['records'][:9]==b['records'][:9]
    logs=read('drop.json')
    groups={}
    for d in ('','median/','center/'):
        for key,p in read(d+'jobs.json').items():groups[('center_' if d=='center/' else '')+key]=p
    assert len(logs)==len(groups)==len(tab('drop'))==19
    assert {r['tag'] for r in tab('drop')}==set(logs)==set(groups)
    for r in tab('drop'):
        k=r['tag'];a=logs[k];m=a['metrics'];z=a['reseat'];ev=z['events']
        assert [a['case'],m['orders'],z['lap'],z['kind'],z['duration'],z['rise'],z['gap']]==groups[k]
        assert m['delivered']==len(a['receipts'])==int(r['signed'])
        assert m['finished']==(r['done']=='True')==bool(a['landing'])==(not bool(m['failure']))
        close(m['wh'],r['wh']);close(m['seconds'],r['seconds'])
        assert int(r['pre'])>100 and m['failure']==r['failure']
        for t,rad,v,c,free,n in a['receipts']:assert 0<=rad<=2.5 and 0<=v<=.5 and c and free and n>=100
        if not m['finished']:
            assert not r['pp'] and not r['real_error'];continue
        assert m['delivered']==m['orders']
        t,rad,v,c,n,h=a['landing'][0]
        assert 0<=rad<=1.5 and 0<=v<=.25 and c==2 and n>=100
        close(r['pp'],float(r['base_end'])-float(r['end']))
        close(r['real_error'],float(r['end'])-float(r['real_end']))
        if z['kind']=='none':assert not ev;continue
        assert [e[0] for e in ev]==(['support','up','hold','down','done'] if z['kind']=='lift' else ['support','wait','done'])
        assert ev[1][7]>=100 and z['max_pos']<=2.5 and all(t[8]==ev[0][8] for t in ev)
        assert ev[-1][1]<a['receipts'][z['lap']-1][0]
    alerts=tab('reserve/stable')
    assert len(alerts)==len(set((r['rid'],r['source']) for r in alerts))==288
    for source,hit,fp in [('integer',12,15),('real',22,7)]:
        q=[r for r in alerts if r['source']==source]
        assert len(q)==96 and sum(int(r['real_hit']) for r in q)==hit and sum(int(r['real_fp']) for r in q)==fp
    assert sum(int(r['n']) for r in tab('sites/daily'))==474
    assert sum(int(r['apart10']) for r in tab('sites/daily'))==4
    assert len(tab('sites/shifted'))==4 and sum(int(r['cuts']) for r in tab('sites/qc'))==228
    fair=[]
    for mode in ('none','rest','lift'):
        a=read('fair/'+mode+'.json');m=a['metrics'];s=a['spec'];k=s['case']
        assert s['disturbance']==mode and s['ordinal']==1 and s['orders']==1 and s['seed']==4298 and s['modifier']=='E74-support-v1'
        assert s['known'] and s['workload']=='E66 exogenous' and k=='R0692838020'
        evaluate({k:s},{k:a},{k:a})
        q=a['score74'];r=m['delivered']-4*bool(m['failure'])-2*m['low']-.5*m['seconds']/(m['seconds']+120)-.5*m['wh']/(m['wh']+400)
        close(r,q['undiscounted_return'])
        assert q['manual_real'] is None and q['manual_sim']==0 and bool(q['events'])==(mode!='none')
        if m['finished'] and mode!='none':assert q['events'][0][-1][0]=='done' and all(t[-1]==0 for t in q['events'][0])
        if fair:
            prev=fair[0]
            assert {k:v for k,v in s.items() if k!='disturbance'}=={k:v for k,v in prev['spec'].items() if k!='disturbance'}
            assert a['initial_hash']==prev['initial_hash'] and a['records'][:2]==prev['records'][:2]
            assert a['log'][:400]==prev['log'][:400]
        fair.append(a)
    verdict=dict(official_training=False,deploy=False,physical_branches=19,landed_attempts=sum(z['fast'] for z in events.values()),completed_attempts=0,advisory_real_hit=22,advisory_sim_vs_real_hit=12,advisory_real_low=22,sites=474,shifts=4,stress=[dict(test=a['spec']['disturbance'],done=a['metrics']['finished'],kg=a['metrics']['kg'],seconds=a['metrics']['seconds'],wh=a['metrics']['wh'],reward=a['score74']['undiscounted_return']) for a in fair])
    if '--write' in sys.argv:Path('gate74.json').write_text(json.dumps(verdict,indent=2)+'\n')
    assert verdict==read('gate74.json')
    print('PASS',len(events),'attempts',len(logs),'drop tests',len(fair),'shift tests',len(alerts),'alert histories')
if __name__=='__main__':grade()
