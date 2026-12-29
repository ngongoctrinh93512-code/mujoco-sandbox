import csv,os,inspect,math
from pathlib import Path
import numpy as np
from detector import Detector
assert __debug__
os.chdir(Path(__file__).resolve().parent)
def synthetic():
    assert tuple(inspect.signature(Detector.step).parameters)==('self','t','x','y','z','vup','q')
    def stream(a):
        d=Detector()
        return [event for i,(x,q) in enumerate(a) for event in d.step(i/10,x,0,10,0,q)]
    low=[(0,1)]
    high=[(0,72)]
    loaded=low*10+[(i,72) for i in range(101)]+[(100,2)]*20
    k=stream(loaded)
    assert all(x['kind']!='transport' for x in k)
    done=stream(loaded+[(100,2)])
    assert done[:-1]==k and done[-1]['kind']=='transport'
    assert np.isclose(done[-1]['issued']-done[-1]['end'],2)
    altered=stream(loaded+[(100,70)]*20)
    assert altered[:len(k)]==k and altered[len(k)]['kind']=='low_rebound'
    assert not any(a['kind']=='transport' for a in altered)
    local=stream(low*10+high*25+low*21)
    assert local[-1]['kind']=='local' and local[-1]['site']=='unknown'
    for invalid in [float('nan'),-1]:
        bad=stream(low*10+high*25+[(0,invalid)]*10+low*25)
        assert bad[-1]['kind']=='gap' and not any(x['kind']=='transport' for x in bad)
    d=Detector()
    d.step(0,0,0,0,0,1)
    try:d.step(0,0,0,0,0,1)
    except ValueError:pass
    else:raise AssertionError('repeated timestamps were accepted')

def rows(k):return list(csv.DictReader(open(k+'.csv')))
def grade():
    b=rows('branch_cases');s=rows('branch_summary')
    assert len(b)==40 and len(s)==4
    ids={x['rid'] for x in b}
    assert len(ids)==10
    for g in s:
        x=[z for z in b if z['arm']==g['arm']]
        assert len(x)==10 and {z['rid'] for z in x}==ids
        assert sum(z['success']=='True' for z in x)==int(g['locked'])
        assert sum(float(z['contact']) for z in x)==0 and min(float(z['min_clear']) for z in x)==float(g['clear'])
        for a,k in [('mean_sec','seconds'),('mean_wh','wh'),('mean_amp20','amp20'),('angle','peak')]:
            assert abs(sum(float(z[k]) for z in x)/10-float(g[a]))<1e-5
        for z in x:
            if z['success']=='True':
                assert float(z['final_xy'])<.30 and float(z['final_z'])<.50 and float(z['final_v'])<.80 and not z['failure']
            else:assert z['failure']=='alignment_timeout'
    for i in ids:
        q=[x for x in b if x['rid']==i]
        assert len({tuple(row[k] for k in ['theta','v','r0','phase0','initial_amp']) for row in q})==1
    pairs=rows('../pairs'); assert len(pairs)==96
    for v in rows('../working_sets'):
        if v['base'] not in ('speed','guided'):continue
        h=[x for x in pairs if x['test']==v['test'] and (v['part']=='all' or (v['part']=='pilot')==(x['prior']=='True'))]
        assert len(h)==int(v['n']) and sum(x['common']=='True' for x in h)==int(v['paired'])
        for metric in ('seconds','wh'):
            k='sec' if metric=='seconds' else metric
            assert abs(sum(float(x['d'+metric]) for x in h if x['common']=='True')-float(v['new_'+k])+float(v['old_'+k]))<1e-5
    for v in rows('signal_summary'):
        q=[x for x in rows('signal_cases') if x['trial']==v['trial'] and x['arm']==v['arm'] and (v['cohort']=='all' or x['common']=='True')]
        assert len(q)==int(v['n'])
        for k in ('transport','high','low_candidate','low_rebound','local','gap','uncertain','no_transfer_return','local_s','local_hi','signed'):
            assert abs(sum(float(x[k]) for x in q)-float(v[k]))<1e-5
    print('PASS 40 approach branches, energy and timing, online labels and pairs')
if __name__=='__main__':synthetic();grade()
