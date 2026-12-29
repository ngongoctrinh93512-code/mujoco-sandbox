"""Verify the portable interface, event history and reported coverage. No training."""
from reserve72 import Library,Panel,Persistent
from memory72 import RoutePanel,Corridor
import numpy as np,csv,os,math
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
assert __debug__
def csvrows(path):
    with open(path+'.csv',newline='') as f:return list(csv.DictReader(f))
def obs(t,x=0.,loaded=False,pack=0):
    return {'clocks':[t+pack*60.,t,pack],'instruments':[x,0.,x*.2,2.,0.,1.,65.,80. if loaded else 0.,float(loaded)]+[0.]*11}
def invalid(f):
    try:f()
    except ValueError:return
    raise AssertionError('invalid clock accepted')
def check():
    for line,n in [('short',57),('long',48)]:
        lib=Library(line);assert len(lib.idx)==n
        p=Panel(lib)
        samples=[p.observe(obs(t,t*2)) for t in [0,.25,.50,.75,.89,1.14,1.39,1.64,1.89,2.14]]
        assert [j['tick'] for j in samples]==[0]*5+[1]*4+[2]
        invalid(lambda:p.observe(obs(1)))
        invalid(lambda:p.observe(obs(4)))
        assert p.observe(obs(.1,pack=1))['tick']==0 and len(p.model.sensors.h)==1
        invalid(lambda:p.observe(obs(.1,pack=3)))
    z=Persistent()
    assert [z.update(v) for v in [19,20,19,19,25,25,25,25,25]]==[False,False,False,True,True,True,True,True,False]
    r=RoutePanel('short',adjust_heavy=True)
    assert r.observe(obs(0.)) is None
    assert not r.observe(obs(1.,0.,True))['valid']
    for i in range(2,12):assert not r.observe(obs(i,(i-1)*10.,True))['valid']
    assert not r.observe(obs(12,110))['valid']
    assert not r.observe(obs(13,0))['valid']
    q=r.observe(obs(14,0,True))
    assert q['valid'] and not q['adjusted'] and q['profile'].shape==(7,2)
    q['profile'][:]=0.
    s=obs(15,20,True);s['instruments'][2]+=3.
    j=r.observe(s)
    assert j['adjusted'] and abs(j['profile'][0,0]-11.)<1e-5
    assert r.observe(obs(16,20))['valid'] and r.buf.bank['heavy'][0,0]==4.
    invalid(lambda:r.observe(obs(16)))
    pop=csvrows('population')
    assert len(pop)==len({x['rid'] for x in pop})==658
    assert sum(int(x['frames']) for x in pop)==2430373
    assert all(x['source_day']<x['target_day'] for x in csvrows('origins'))
    rows=csvrows('combined_cases')
    for v in csvrows('combined'):
        h=[r for r in rows if r['sample']==v['sample'] and r['rule']==v['rule']]
        assert len(h)==len(set(x['rid'] for x in h))
        for k in 'n low fp early15 active15 active30 starts false_seconds'.split():assert sum(int(x[k]) for x in h)==int(v[k])
        assert all(int(x['active30'])<=int(x['active15'])<=int(x['early15'])<=int(x['low']) for x in h)
    a=csvrows('cases')
    for row in csvrows('summary'):
        h=[x for x in a if (row['line'],row['method'])==(x['line'],x['method'])]
        assert len(h)==int(row['n'])==len({x['rid'] for x in h})
        for k in 'any_low early15 early30 active15 active30 tooearly false fp_secs starts obs'.split():assert sum(int(x[k]) for x in h)==int(row[k])
    a=csvrows('stream');assert len(a)==1141
    for row in csvrows('../human/timing'):
        if row['k']!='1':continue
        h=[x for x in a if (x['day'],x['phase'])==(row['day'],row['phase'])]
        assert len(h)==int(row['n'])
        for k in ['h','v']:
            assert abs(sum(float(x['raw_'+k]) for x in h)/len(h)-float(row['update_'+k]))<1.e-5
    print('PASS: route and reserve interfaces, 1141 segment forecasts, 96 paired, 441 forward, 44 additional')
if __name__=='__main__':check()

