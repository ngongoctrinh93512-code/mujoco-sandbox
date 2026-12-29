"""Score on a separate local copy only. No simulator process can read these true evaluation tracks."""
from pathlib import Path
import json,sys,hashlib,csv
import numpy as np
from guide78 import Guide
from feedback78 import Follower
assert __debug__
arms=['base','raw','speed','sync','feedback']
get=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):return list(csv.DictReader(open(p)))
def save(p,rows):
    with open(p,'w') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader()
        for row in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def sources():
    sel={r['rid']:r for r in records('donor/manifest.csv')}
    modes={r['key']:r['transition'] for r in records('../E77/repeat/retime.csv')}
    stages={r['rid']:r for r in records('../E73/phases.csv') if r['arm']=='rate' and r['lap']=='1' and r['stage']=='loaded'}
    data=[]
    for c in records('cohort.csv'):
        k=c['case'];a=sel[k];s=stages[k]
        p=Path('../E73/rate/continuous')/(k+'_archive_keep')/'result.json';z=get(p)
        assert [v[1] for v in z['records'][:4]]==['launch','hook','release','receipt']
        assert a['pair_ok']=='True' and float(a['prior_before_launch_s'])>0
        data.append(dict(case=k,mode=modes[a['transport']],drop_match=a['drop_match'],delay=float(a['trigger_delay']),target_gate=float(a['target_gate']),real_time=float(s['real_t']),real_pp=float(s['real_pp']),start_diff=float(a['ref_start_delta_s']),drop_diff=float(a['ref_drop_delta_s']),base_t=z['records'][2][0]-z['records'][1][0],base_wh=z['records'][2][-1]-z['records'][1][-1],base_pp=z['records'][1][4]-z['records'][2][4],source=sha(p)))
    save('judge.csv',data)
def crossing(x):
    return int(np.flatnonzero(np.hypot(*x[:,1:3].T)>=20)[0])
def at_radius(x):
    ix=np.searchsorted(np.maximum.accumulate(np.hypot(*x[:,1:3].T)),np.arange(80,261,30))
    return x[ix]
def error(a,b):
    d=a[:,1:4]-b[:,1:4]
    avg=lambda x:float(np.mean(np.abs(x)))
    return (avg(np.linalg.norm(d,axis=1)),avg(a[:,4]-b[:,4]),avg(d[:,0]),avg(d[:,1]),avg(d[:,2]),avg(np.linalg.norm(d[:,:2],axis=1)))
def check(r,c,judge,arm,src,real,old):
    s=r['spec'];m=r['metrics'];q=r['score'];k=c['case']
    assert r['arm']==arm and r['source']==c['source'] and s['case']==k and s['kg']==[float(c['kg'])]
    assert s['orders']==1 and s['seed']==42 and s['known'] and not s['wind'] and s['physics']=='E73-rate'
    assert not r['updates'] and not m['swaps'] and len(r['log'])==r['steps']
    assert s==old['spec'] and r['initial_hash']==old['initial_hash'] and r['records'][:2]==old['records'][:2]
    assert bool(m['finished'])!=bool(m['failure'])
    ret=m['delivered']-4*bool(m['failure'])-2*m['low']-.5*m['seconds']/(m['seconds']+120)-.5*m['wh']/(m['wh']+400)
    assert abs(ret-q['undiscounted_return'])<1e-7
    if m['finished']:
        assert m['delivered']==1 and m['kg']==float(c['kg']) and len(r['receipts'])==len(r['landings'])==1
        a=r['receipts'][0];b=r['landings'][0]
        assert a[1]<=2.5 and a[2]<=.5 and a[3] and a[4] and a[5]>=100
        assert b[1]<=1.5 and b[2]<=.25 and b[3]==2 and b[4]>=100
        assert not any(r['light']['1'][1:4]) and r['approach']['1'][1]==0 and not r['approach']['1'][4]
        assert [v[1] for v in r['records']]==['launch','hook','release','receipt','land']
    row=dict(case=k,group=c['group'],mode=judge['mode'],drop_match=judge['drop_match'],kg=float(c['kg']),arm=arm,finished=int(m['finished']),failure=m['failure'],signed=m['delivered'],low=m['low'],sec=m['seconds'],wh=m['wh'],net=ret,clear=r['heavy'].get('1',[0,None])[1],gate=r['gate'],end=r['stop'])
    # No preselection on signed cargo or terminal energy.
    fields='gate_lag gate_v xyz20 v20 x20 y20 z20 xy20 xyz35 v35 xyz_hook v_hook xyz_radius v_radius loaded_sec loaded_wh loaded_pp err_sec err_pp abs_sec abs_pp'.split()
    row.update(dict.fromkeys(fields))
    if not r['obs'] or not r['refs']:return row
    x=np.array(r['obs']);a=crossing(x);b=crossing(real)
    assert r['gate']==x[a,0]==old['gate'] and real[b,0]==float(judge['target_gate'])
    assert r['obs'][:a+1]==old['obs'][:a+1]
    cut=int((r['gate']+r['hook'])/.25)
    assert old['log'][:cut]==r['log'][:cut]
    assert np.max(abs(np.arange(len(x))*.1-x[:,0]))<1e-6
    assert abs(r['hook']-r['records'][1][0])<1e-6
    # Reconstruct every issued reference using only the input prefix.
    guide=Follower(src,True) if arm in ('feedback','bounded') else Guide(arm,src,True)
    origin=r['records'][1][5:8]
    for state in x:guide.observe(state[0],state[1:4]+origin,state[4:7])
    assert np.allclose(guide.refs,r['refs'],atol=1e-6,rtol=0.)
    obs=np.c_[x[:,:4],np.hypot(*x[:,4:6].T)]
    lag=x[a,0]-float(judge['delay'])-real[b,0]
    row.update(gate_lag=lag,gate_v=obs[a,4]-real[b,4])
    for h in [20,35]:
        step=10*np.arange(1,h+1)
        if a+step[-1]<len(x) and b+step[-1]<len(real):
            vals=error(obs[a+step],real[b+step])
            if h==20:row.update(dict(zip(fields[2:8],vals)))
            else:row.update(xyz35=vals[0],v35=vals[1])
    steps=np.arange(20,211,10)
    if len(x)>210:
        vals=error(obs[steps],real[steps-round(float(judge['delay'])*10)])
        row.update(xyz_hook=vals[0],v_hook=vals[1])
    if np.hypot(*x[:,1:3].T).max()>=260:
        vals=error(at_radius(obs),at_radius(real))
        row.update(xyz_radius=vals[0],v_radius=vals[1])
    if m['finished']:
        h,u=r['records'][1:3]
        dt=u[0]-h[0];wh=u[-1]-h[-1];pp=h[4]-u[4]
        if arm=='base':
            assert abs(dt-float(judge['base_t']))<.3 and abs(wh-float(judge['base_wh']))<1.,k
        row.update(loaded_sec=dt,loaded_wh=wh,loaded_pp=pp,err_sec=dt-float(judge['real_time']),err_pp=pp-float(judge['real_pp']))
        row.update(abs_sec=abs(row['err_sec']),abs_pp=abs(row['err_pp']))
    return row
def score(partial):
    data=[];judges={z['case']:z for z in records('judge.csv')}
    for c in records('cohort.csv'):
        k=c['case'];pilot=c['group']=='pilot'
        src=Path('history')/(k+'.json');assert sha(src)==c['source']
        real=np.array(get('donor/targets/'+k+'.json'))
        files=[]
        for arm in arms:
            folder=('plus' if pilot else 'extra') if arm=='feedback' else ('pilot' if pilot else 'run')
            files.append(Path(folder,'out',k+'_'+arm+'.json'))
        if not all(p.exists() for p in files):
            assert partial
            continue
        old=get(files[0])
        for arm,f in zip(arms,files):data.append(check(get(f),c,judges[k],arm,get(src),real,old))
    assert partial or len(data)==240
    save('partial.csv' if partial else 'scores.csv',data)
    print('verified',len(data),'arms incl',len(data)//5,'cases')
if __name__=='__main__':
    if '--prepare' in sys.argv:sources()
    score('--partial' in sys.argv)

