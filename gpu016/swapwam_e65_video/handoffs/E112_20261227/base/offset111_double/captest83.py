import json,sys
from env83 import Visual83,Capacity
from v5_irl.mujoco_v5.airframes_v5 import v5_wh_to_soc_drop
from pilot83 import Pilot
def run(i,fraction,full):
    h=Visual83(i,capacity=Capacity(fraction,'scenario'))
    try:
        o,_=h.reset(seed=42);p=Pilot([0,0])
        initial=float(o['instruments'][6]);total=0
        for j in range(1200 if full else 3):
            o,r,d,tr,info=h.step(p.step(o));total+=r
            if d:break
        assert d==full
        end=float(o['instruments'][6]);m=h.env.book.metrics();c=h.capacity_report()
        err=end-(initial-v5_wh_to_soc_drop(m['wh'],initial,c['applied_kwh']))
        assert abs(err)<.0001,(initial,end,m,err)
        if full:
            ref=json.load(open('/data/swapwam_e65_video/releases/wide80_20261227/wide_data/'+i+'_tags.json'))['metrics']
            assert ref['finished'] and abs(m['wh']-ref['wh'])<1e-6 and abs(m['seconds']-ref['seconds'])<1e-6
        h.reset(seed=42);assert h.capacity_report()==c
        return dict(case=i,full=full,config=c,initial=initial,end=end,error=err,wh=m['wh'],seconds=m['seconds'])
    finally:h.close()
if __name__=='__main__':
    for invalid in (-1,0,.45,float('nan'),1.1):
        try:Capacity(invalid,'scenario')
        except ValueError:pass
        else:raise AssertionError
    v=[('A',20,20,1),('A',1,92,100),('B',8,59,100),('A',10,80,100),('A',11,74,100),('A',7,89,100)]
    assert Capacity.from_history('A',20,v)==Capacity(.8,'capacity_test',3)
    assert Capacity.from_history('C',20,v)==Capacity.from_history(None,20,v)==Capacity()
    print(json.dumps(run('R3389476488',float(sys.argv[1]),'full' in sys.argv)))
