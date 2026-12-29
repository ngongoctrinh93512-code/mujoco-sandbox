from sensor81 import LoadStream
import numpy as np
def test():
    q=LoadStream()
    for i in range(80):
        t=i/10
        k=60 if i<30 or 39<=i<47 else 5
        q.packet(t,3*i,0,12.,0.,k)
        v=q.features(t)
        assert bool(v[7])==(i>=67)
        assert bool(v[3])==(19<=i<67)
        assert bool(v[5])==(30<=i<39 or 47<=i<67)
        assert v[6]==int(i>=39)
        v[:]=0
    assert q.confirmed
    e=next(e for e in q.events if e['kind']=='transport')
    assert e['issued']==6.7 and e['end']==4.7
    try:q.features(2.)
    except ValueError:pass
    else:raise AssertionError
    q=LoadStream()
    for i in range(36):
        q.packet(i/10,3*i,0,12.,0.,60 if i<25 else float('nan'))
    assert not q.confirmed and not q.features(3.5)[0] and not q.high
    print('rebounds, support lag, invalid, stale, reset passed')
def full(i,profile):
    from bridge81 import Visual81
    from fair71 import choose
    import json
    from target import digest
    h=Visual81(i,profile)
    try:
        o,_=h.reset(seed=42)
        assert not o['load_sensor'].any()
        ret=0.;n=0;seen=False;log=[]
        while True:
            assert h.observation_space.contains(o) and o['instruments'][7]==o['load_sensor'][1] and o['instruments'][8]==o['load_sensor'][3]
            if o['load_sensor'][7] and not seen:
                seen=True
                assert any(e['kind']=='transport' and e['issued']<=o['clocks'][1]+.0001 for e in h.live.events)
                assert not h.env.book.delivered
            cmd=choose(o,'keep')
            log.append([n,digest(o),int(cmd),float(o['instruments'][6])])
            o['instruments'].fill(-10.);o['load_sensor'].fill(0)
            o,r,d,tr,info=h.step(cmd);n+=1;ret+=r
            assert not tr and not info
            if d:break
        a=h.env.audit();a['log']=log;b=h.env.report73(a)
        assert abs(ret-b['undiscounted_return'])<1.e-7
        assert seen==a['metrics']['finished']
        out=dict(case=i,profile=profile,steps=n,reward=ret,metrics=a['metrics'],events=[e for e in h.live.events if e['kind'] in ('high','moving_loaded','low_candidate','low_rebound','transport')])
        if profile=='base':
            base=json.load(open('/data/swapwam_e65_video/releases/wide80_20261227/wide_data/'+i+'_tags.json'))
            assert base['metrics']==a['metrics'] and base['records']==json.loads(json.dumps(a['records'],default=lambda z:z.item()))
        o,_=h.reset(seed=42)
        assert not o['load_sensor'].any() and not o['tag_mask'].any() and not h.live.events
        print(json.dumps(out,default=lambda z:z.item()),flush=True)
    finally:h.close()
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:test()
    else:full(*sys.argv[1:])
