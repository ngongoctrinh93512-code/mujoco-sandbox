"""Rebuild key E70 validation results without the simulator. Run without -O."""
import math,csv,json,sys,statistics as st,os
from collections import Counter
from pathlib import Path
from attempt_contract import verify_cases,settle
os.chdir(Path(__file__).resolve().parent)
if not __debug__:raise RuntimeError('validation requires assertions')
def rows(name):
    with open(name+'.csv',newline='') as f:return list(csv.DictReader(f))
def yes(v):
    assert v in ('True','False')
    return v=='True'
def matches(row,fields):
    for k,v in fields.items():
        assert math.isclose(float(row[k]),v,abs_tol=2e-6),(row.get('arm'),k,row[k],v)
def mean(g,k):return st.mean(float(x[k]) for x in g)
def statistics(a,p):
    done=[x for x in a if yes(x['completed'])]
    assert done
    for x in a:
        assert bool(x['reason'])!=yes(x['completed'])
        assert (float(x['real_end'])<20)==yes(x['real_low']) and (float(x['last_soc'])<20)==yes(x['sim_low'])
        assert 0<=int(x['delivered'])<=int(x['orders'])
        if yes(x['completed']):
            assert x['orders']==x['delivered']
            matches(x,dict(dt=float(x['seconds'])-float(x['real_seconds']),end_error=float(x['last_soc'])-float(x['real_end'])))
        else:assert x['dt']==x['end_error']==''
    errors=sorted(abs(float(x['end_error'])) for x in done)
    i=(len(done)-1)*.9;j=int(i)
    u={x['rid'] for x in a}
    transitions=[x for x in p if x['stage']=='next_decision' and x['rid'] in u]
    assert len({(x['rid'],x['lap']) for x in transitions})==len(transitions)
    orders=sum(int(x['orders']) for x in a)
    return dict(n=len(a),orders=orders,delivered=sum(int(x['delivered']) for x in a),done=len(done),
        low=sum(yes(x['real_low']) for x in done),unknown=sum(yes(x['real_low']) and not yes(x['completed']) for x in a),
        miss=sum(yes(x['real_low']) and not yes(x['sim_low']) for x in done),
        fp=sum(not yes(x['real_low']) and yes(x['sim_low']) for x in done),
        mae=st.mean(errors),p90=errors[j]+(i-j)*(errors[math.ceil(i)]-errors[j]),bias=mean(done,'end_error'),
        wape=100*sum(abs(float(x['dt'])) for x in done)/sum(float(x['real_seconds']) for x in done),
        wh=sum(float(x['wh']) for x in done),sec=sum(float(x['seconds']) for x in done),kg=sum(float(x['kg']) for x in done),
        next_n=len(transitions),next_expected=orders-len(a),next_mae=st.mean(abs(float(x['dp'])) for x in transitions))
def run():
    tests={};frames={}
    for prefix,arms,n,tot,nlow in [('',('strict','paced','guided'),53,151,3),('short_',('rig','both','timed','damped'),43,190,19)]:
        a=rows(prefix+'sorties');p=rows(prefix+'phases');c=rows(prefix+'coverage')
        assert len(a)==len(arms)*n
        ref=None
        for arm in arms:
            b=[x for x in a if x['arm']==arm];q=[x for x in p if x['arm']==arm]
            keys={(x['rid'],x['orders'],x['real_end'],x['real_seconds']) for x in b}
            assert len(keys)==len(b)==n and (ref is None or ref==keys)
            ref=keys
            frames[arm]={x['rid']:x for x in b}
            assert len(frames[arm])==n
            m=statistics(b,q)
            assert m['orders']==tot and m['unknown']+m['low']==nlow
            v,=[x for x in c if x['arm']==arm and x['group']=='all']
            matches(v,m)
            failures=Counter(x['reason'] for x in b if x['reason'])
            assert json.loads(v['failures'])==dict(failures)
            checks=dict(complete=m['done']==n,delivered=m['delivered']==tot,cycles=m['next_n']==m['next_expected'],wape=m['wape']<=10,mae=m['mae']<=5,p90=m['p90']<=10,next_mae=m['next_mae']<=3,no_missed_low=m['miss']==m['unknown']==0)
            if not prefix:
                cons=[x for x in rows('contacts') if x['arm']==arm]
                bad=[x for x in cons if float(x['below']) or float(x['contact'])]
                assert len(bad)==failures['return_clearance']
                assert all(frames[arm][x['rid']]['reason']=='return_clearance' for x in bad)
                checks.update(clearance=not bad,no_approach_contact=not any(float(x['tip_ground_s'] or 0) for x in cons),heavy=not any(float(x['heavy_below'] or 0) for x in cons))
                if arm=='strict':assert all(int(x['ref_frames'])>0 for x in b)
            else:checks.update(full_contact_map=False)
            tests[arm]=dict(metrics=m,failures=dict(failures),failed=[k for k,v in checks.items() if not v])
            print(arm,m['done'],'/',n,'miss/unknown',m['miss'],m['unknown'],'failed',','.join(tests[arm]['failed']))
    paired={}
    for x in rows('paired'):
        if x['arms']!='strict+guided':continue
        arm=x['arm'];ids=[i for i in frames[arm] if all(yes(frames[k][i]['completed']) for k in ('strict','guided'))]
        for i in ids:assert abs(float(frames['strict'][i]['kg'])-float(frames['guided'][i]['kg']))<1e-5
        s=statistics([frames[arm][i] for i in ids],[y for y in rows('phases') if y['arm']==arm])
        matches(x,s);paired[arm]=s
    assert len(paired)==2
    measures={k:100*(paired['guided'][k]/paired['strict'][k]-1) for k in ('wh','sec')}
    assert paired['guided']['done']==36 and paired['guided']['orders']==100
    probes=rows('align_cases');assert len(probes)==30
    for x in probes:assert yes(x['same'])==(x['arm']!='gentle') and int(x['pre'])>0
    speed=rows('speed_cases')
    assert len(speed)==20 and len({v['rid'] for v in speed})==10
    u={x['rid']:x for x in speed if x['arm']=='damped'}
    for i,x in u.items():
        old=frames['damped'][i];matches(x,{k:float(old[k]) for k in ['seconds','wh','last_soc','delivered']})
    trial=[x for x in speed if x['arm']=='speed']
    assert set(u)=={x['rid'] for x in trial} and len(trial)==10
    assert all(v['orders']==u[v['rid']]['orders'] for v in trial)
    common=[v for v in trial if yes(v['completed']) and yes(u[v['rid']]['completed'])]
    assert all(abs(float(v['kg'])-float(u[v['rid']]['kg']))<1e-5 for v in common)
    changes={k:100*(sum(float(v[k]) for v in common)/sum(float(u[v['rid']][k]) for v in common)-1) for k in ('seconds','wh')}
    print('speed diagnostic',len(common),changes)
    loaded=rows('loaded_pairs')
    assert len(loaded)==3*sum(tests[arm]['metrics']['delivered'] for arm in ['guided','damped'])
    assert all(abs(float(v['dp'])-float(v['duration_part'])-float(v['rate_part']))<1.e-6 for v in loaded)
    for q in rows('behaviour'):
        assert int(q['n'])<=int(q['pairs']) and abs(float(q['diff'])-float(q['sim_mae'])+float(q['prior_mae']))<1e-6
    pilot=rows('pilot');assert len(pilot)==14 and len(rows('transfers'))==24
    signals=rows('short_signals')
    assert all(float(x['speed'])<=.5 and float(x['settle'])>=.19789 for x in signals)
    assert len({(x['branch'],x['rid'],x['lap']) for x in signals})==len(signals)
    cases=json.loads(Path('attempts.json').read_text());verify_cases(cases)
    for x in rows('attempts'):
        a=cases[x['arm']];v=settle(a['manifest'],a)
        matches(x,{k:v[k] for k in ('seconds','wh','signed')})
        assert all(yes(x[k])==v[k] for k in ('landed','complete','low','comparable'))
    alerts=rows('alerts')
    assert len(alerts)==len({(x['rid'],x['lap']) for x in alerts})==341
    for row in rows('sensitivity'):
        line=row['line'];r=row['method'];g=[x for x in alerts if line in ('both',x['route'])]
        v=[x for x in g if yes(x['verifiable'])]
        ratio=int(row['ratio'])
        fire=lambda x:float(x[r])>=1/(1+ratio)
        low=lambda x:float(x['soc_end'])<20
        miss=sum(low(x) and not fire(x) for x in v);fp=sum(not low(x) and fire(x) for x in v)
        matches(row,dict(n=len(v),all_n=len(g),low=sum(map(low,v)),alerts=sum(map(fire,v)),issued=sum(map(fire,g)),miss=miss,fp=fp,penalty=ratio*miss+fp))
    return dict(ready_for_formal_rl=False,public_deploy=False,groups=tests,paired_delta_percent=measures,speed_pilot_only_delta_percent=changes,
        unresolved=['independent held-out sites and days','native mode and frame synchronization','true energy and rig geometry','contact and emergency responses','out-of-route and failed work events','policy action coverage'])
if __name__=='__main__':
    result=run();g=Path('gate70.json')
    if sys.argv[1:]==['--write']:g.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    assert result==json.loads(g.read_text())
    print('E70 audit passed; RL blocked',result['paired_delta_percent'])

