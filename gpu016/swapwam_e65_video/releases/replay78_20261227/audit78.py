"""CPU release verification of signed summaries and the interface pilot. Full local rescoring uses score78.py."""
from score78 import get,sha,records,arms
import sys,math,itertools
from pathlib import Path
from statistics import mean
assert __debug__
def verify(p):
    p=Path(p)
    for line in p.read_text().splitlines():
        h,n=line.split('  ')
        assert sha(p.parent/n)==h,n
for d in ['pilot/reports16.sha','plus/extrapilot.sha','choices/check.sha']:verify(d)
if '--full' in sys.argv:
    for table in ('run/reports14.sha','run/reports16.sha','extra/extra14.sha','extra/extra16.sha'):verify(table)
pilot='R3389476488'
def task(index,mode='no_render'):return get(f'choices/choice{index}_{mode}.json')
a,b,c,d=task(0),task(1),task(5),task(5,'sequence')
x=get(f'pilot/out/{pilot}_base.json');y=get(f'plus/out/{pilot}_feedback.json')
for result,ctl in [(a,x),(b,x),(c,y),(d,y)]:
    t=result['task']
    assert math.isclose(result['score']['undiscounted_return'],ctl['score']['undiscounted_return'],abs_tol=1e-9)
    for field in ['metrics','records','receipts','landings']:assert t[field]==ctl[field]
    assert sum(result['echo'])==t['steps']==len(result['commands']) and min(result['echo'])>0
    assert result['decision']['step']==sum(v[0]==0 for v in result['commands'][:result['decision']['step']])
    assert [u[0] for u in result['commands'] if u[0]]==[result['chosen']]
assert b['decision']==c['decision'] and not a['available'] and b['available'] and d['frames']>0 and not c['frames']
assert a['decision']['motion']==b['decision']['motion']==d['decision']['motion']
print('choice, same pre-action inputs, historical fallback, camera invariance and terminal evidence passed')
if '--pilot' in sys.argv:sys.exit()
coh=records('cohort.csv')
assert len(coh)==48 and len(records('omit.csv'))==5
for r in coh:assert sha(Path('history')/(r['case']+'.json'))==r['source']
m=records('scores.csv')
assert len(m)==240
assert {(v['case'],v['arm']) for v in m}==set(itertools.product([r['case'] for r in coh],arms))
for r in m:
    assert bool(r['failure'])==(r['finished']=='0')
    val=float(r['signed'])-4*bool(r['failure'])-2*int(r['low'])-.5*float(r['sec'])/(float(r['sec'])+120)-.5*float(r['wh'])/(float(r['wh'])+400)
    assert abs(val-float(r['net']))<1.e-7
summary=records('summary.csv')
include={r['case'] for r in coh if r['group']=='cohort'}-{r['case'] for r in m if r['finished']=='0'}
for u in summary:
    if u['group']!='cohort' or u['arm']=='prior4':continue
    data=[r for r in m if r['arm']==u['arm'] and r['case'] in include]
    assert len(data)==int(u['common']) and int(u['n'])==47
    for field in ('xyz20','v20','xyz35','xyz_radius','loaded_sec','abs_sec','abs_pp','sec','wh'):
        assert abs(mean(float(v[field]) for v in data)-float(u[field]))<1.e-6,field
print('48 histories and 240 case scores verified, independent gate remains closed')
verify('choices/limited.sha')
if '--full' in sys.argv:
    for host in ['14','16']:verify('limit/bound'+host+'.sha')
bounded=records('bounded.csv')
assert len(bounded)==48 and {r['case'] for r in bounded}=={r['case'] for r in coh}
for k in ['R3389476488','R4469690586']:
    ctrl=get('choices/'+k+'_limited.json')
    test=get('limit/out/'+k+'_bounded.json')
    assert ctrl['chosen']==5 and ctrl['variant']=='bounded78'
    assert sum(j[0]==5 for j in ctrl['commands'])==1
    assert abs(ctrl['score']['undiscounted_return']-test['score']['undiscounted_return'])<1e-8
    for f in ('metrics','records','receipts','landings'):assert ctrl['task'][f]==test[f],f
for r in records('bounded_summary.csv'):
    if r['group']!='cohort':continue
    complete={v['case'] for v in bounded if v['group']=='cohort' and v['finished']=='1'}
    sel=[u for u in bounded+m if u['case'] in complete and u['arm']==r['arm']]
    assert len(sel)==len(complete)==int(r['common'])
    for field in ('xyz20','v20','xyz35','abs_sec','abs_pp','wh','sec'):
        assert abs(mean(float(u[field]) for u in sel)-float(r[field]))<1.e-6
print('bounded, both actor replays and comparable sets verified')
