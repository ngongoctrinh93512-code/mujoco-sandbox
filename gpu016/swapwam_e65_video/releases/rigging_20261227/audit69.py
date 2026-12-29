"""Offline audit. Eligibility requires full coverage, not low errors after dropping aborts."""
from pathlib import Path
import csv,json,sys,math
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
def rows(f):return list(csv.DictReader((D/f).open()))
def yes(s):
    assert s in ['True','False'];return s=='True'
def num(x):return float(x)
def check(q,**metrics):
    for k,v in metrics.items():assert abs(float(q[k])-v)<1e-5,(k,q[k],v)
def report(g,p):
    ok=[x for x in g if yes(x['completed'])]
    missed=fp=0;errors=[];dt=0;time=0
    for r in g:
        check(r,real_end=float(ref[r['rid']]['real_end']),orders=int(ref[r['rid']]['orders']))
        assert yes(r['real_low'])==(num(r['real_end'])<20)
        assert 0<=int(r['delivered'])<=int(r['orders'])
        if yes(r['completed']):
            assert not r['reason'] and r['orders']==r['delivered']
            check(r,kg=num(ref[r['rid']]['kg']) if yes(ref[r['rid']]['completed']) else num(r['kg']))
            a=num(r['real_end'])<20;b=num(r['last_soc'])<20
            missed+=int(a and not b);fp+=int(b and not a)
            errors.append(abs(num(r['real_end'])-num(r['last_soc'])))
            time+=num(r['real_seconds']);dt+=abs(num(r['real_seconds'])-num(r['seconds']))
        else:assert bool(r['reason'])
    keys={r['rid'] for r in g};z=[abs(num(x['dp'])) for x in p if x['rid'] in keys and x['arm']==g[0]['arm'] and x['stage']=='next_decision']
    n=len(g);orders=sum(int(r['orders']) for r in g)
    return dict(n=n,done=len(ok),orders=orders,delivered=sum(int(r['delivered']) for r in g),
        low=sum(yes(r['real_low']) for r in ok),low_unscored=sum(yes(r['real_low']) for r in g)-sum(yes(r['real_low']) for r in ok),
        miss=missed,fp=fp,mae=float(np.mean(errors)),p90=float(np.quantile(errors,.9)),wape=100.*dt/time,
        next_n=len(z),next_expected=orders-n,next_mae=float(np.mean(z)),
        kg=sum(num(r['kg']) for r in ok),wh=sum(num(r['wh']) for r in ok),seconds=sum(num(r['seconds']) for r in ok))
def main():
    global ref
    assert __debug__
    s=rows('sorties.csv');p=rows('phases.csv')
    ref={x['rid']:x for x in s if x['arm']=='joint'}
    assert len(ref)==96 and len(s)==len(set((x['arm'],x['rid']) for x in s))==433
    assert sum(int(x['orders']) for x in ref.values())==341
    cover=rows('coverage.csv');c=rows('clearance.csv')
    report69=dict(ready_for_formal_rl=False,unresolved=['independent holdout','verified native replay and video alignment','measured energy and mass','terrain and contact validation','handling and reattempts'],groups={})
    for q in cover:
        a=q['arm'];line=q['route'];k=line+'_'+a
        g=[u for u in s if u['arm']==a and u['route']==line]
        w=report(g,p);check(q,**w)
        flags=[]
        if a=='pace':assert len(g)==6;flags.append('targeted subset only')
        else:assert len(g)==(43 if line=='short' else 53)
        for name,cap in [('mae',5),('p90',10),('wape',10),('next_mae',3),('miss',0),('low_unscored',0)]:
            if w[name]>cap:flags.append(name)
        if w['done']<len(g) or w['delivered']!=w['orders']:flags.append('incomplete')
        if w['next_n']<w['next_expected']:flags.append('incomplete cycles')
        if a in ('carry','both','descent'):flags.append('handoff proxy')
        v=[r for r in c if r['arm']==a]
        if not v:flags.append('no hook clearance log')
        else:
            assert len(v)==len({(r['rid'],r['lap']) for r in v})
            assert all(int(u['delivered'])<=sum(r['rid']==u['rid'] for r in v) for u in g)
            touch={r['rid'] for r in v if num(r['contact_s'])>0}
            low={r['rid'] for r in v if num(r['below_gate'])>0}
            safe=[r['rid'] for r in g if yes(r['completed']) and r['rid'] not in touch|low]
            w.update(cruise_segments=len(v),contact_segments=sum(num(r['contact_s'])>0 for r in v),
                 contacted=len(touch),below_half_m=len(low),finished_without_cruise_flags=len(safe))
            if low or touch:flags.append('cruise clearance')
        report69['groups'][k]=dict(metrics=w,failed_checks=flags)
    assert len(report69['groups'])==10
    for q in rows('paired.csv'):
        g=[r for r in s if r['route']==q['route'] and r['arm'] in (q['base'],q['test'])]
        count=Counter(r['rid'] for r in g if yes(r['completed']))
        keep=[r for r in g if count[r['rid']]==2 and q['arm']==r['arm']]
        check(q,**report(keep,p))
    for q in rows('other_scores.csv'):
        g=[x for x in rows('other_sorties.csv') if x['day']==q['day']]
        if q['group']=='paired':
            cc=Counter(x['rid'] for x in g if yes(x['completed']))
            g=[x for x in g if cc[x['rid']]==2]
        if q['group']=='closed_up_to100':g=[x for x in g if not yes(x['open_return']) and not yes(x['over100'])]
        g=[x for x in g if x['arm']==q['arm']];z=[x for x in g if yes(x['completed'])]
        check(q,n=len(g),done=len(z),mae=np.mean([abs(num(x['end_error'])) for x in z]),miss=sum(num(x['real_end'])<20<=num(x['sim_end']) for x in z),wh=sum(num(x['wh']) for x in z))
    assert len(rows('other_sorties.csv'))==102
    assert Counter(r['test'] for r in rows('identical.csv'))==dict(carry=43,both=43,settle=53)
    u=rows('all_alerts.csv');assert len(u)==341 and sum(yes(r['verifiable']) for r in u)==92
    for q in rows('finish_summary.csv'):
        g=[r for r in u if r['route']==q['route'] and yes(r['verifiable']) and (q['subset']=='all' or not yes(r['over100']))]
        a=[num(r['soc_end'])<20 for r in g];b=[num(r.get(q['rule'],int(q['rule']=='always')))>=1/6 for r in g]
        check(q,n=len(g),low=sum(a),alert=sum(b),miss=sum(x and not y for x,y in zip(a,b)),fp=sum(y and not x for x,y in zip(a,b)))
    summary=rows('native/summary.csv');raw=rows('native/ledger.csv')
    assert len(raw)==964 and sum(int(q['n']) for q in summary)==len(raw)
    for q in summary:
        v=[r for r in raw if (q['day'],q['loc'],q['positive'])==(r['day'],r['loc'],r['positive'])]
        check(q,n=len(v),kg=sum(num(r['kg']) for r in v))
    geo=rows('native/geometry.csv')
    assert sum(int(q['frames']) for q in geo)==1119722 and sum(int(q['n']) for q in geo)==253
    verify=rows('native/sorties.csv')
    assert len(verify)==253 and sum(yes(r['native']) for r in verify)==197
    for r in verify:
        if yes(r['native']):
            assert not yes(r['mismatch'])
            assert int(r['platform'])==num(r['reported']) and abs(num(r['weight'])-num(r['end']))<.002
    assert len(rows('handoffs.csv'))==129 and len(rows('gentle.csv'))==4
    assert len(rows('shapes.csv'))==8
    out=D/'gate69.json'
    if '--write' in sys.argv:out.write_text(json.dumps(report69,indent=2,allow_nan=False)+'\n')
    else:
        old=json.loads(out.read_text())
        assert old.keys()==report69.keys() and not old['ready_for_formal_rl'] and old['unresolved']==report69['unresolved']
        assert old['groups'].keys()==report69['groups'].keys()
        for k,g in report69['groups'].items():
            assert old['groups'][k]['failed_checks']==g['failed_checks']
            check(old['groups'][k]['metrics'],**g['metrics'])
    print('PASS 433 December and 102 cross-date replays including references, 341 decisions, 92 observed branches. Formal RL disabled.')
if __name__=='__main__':main()

