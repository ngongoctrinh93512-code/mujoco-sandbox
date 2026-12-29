from compare import *
from contract import audit
from objective71 import Ledger,Prices,potential,summarize
def tests():
    def invalid(func,*a,**kw):
        try:func(*a,**kw)
        except ValueError:return
        raise AssertionError('bad score accepted')
    invalid(Prices,.1,.1,.1)
    m=dict(orders=2,delivered=0,swaps=0,seconds=10.,wh=7.,low=0,finished=False,failure='')
    x=Ledger(2);r=x.advance(2,m,False)
    assert x.edits==[1,0,0] and len(x.events)==0
    invalid(x.advance,2,dict(m,wh=6.),False)
    m.update(delivered=1,seconds=100.,wh=400.)
    r+=x.advance(1,m,False,operator_event_id='trusted-1')
    invalid(x.advance,1,m,False,operator_event_id='trusted-1')
    m.update(swaps=1,seconds=160.)
    r+=x.advance(10,m,False)
    invalid(x.advance,0,dict(m,finished=True),True)
    m.update(delivered=2,seconds=310.,wh=810.,finished=True)
    r+=x.advance(12,m,True)
    assert abs(r-sum(potential(m,1).values()))<1e-10 and x.closed
    invalid(x.advance,12,m,True)
    for n in range(1,9):
        a=dict(m,orders=n,delivered=n,swaps=0)
        b=dict(a,seconds=0,wh=0,low=1)
        assert sum(potential(a,100).values())>sum(potential(b,0).values())
        assert sum(potential(dict(a,low=n),100).values())>sum(potential(dict(b,low=0,finished=False,failure='timeout'),0).values())
    q=[summarize(read(p),audit) for p in sorted(Path('trial/runs').glob('*.json'))]
    assert len(q)==10
    for method in ['follow','faster','slower','keep','fixed']:
        w=[v for v in q if v['rule']==method]
        print(method,[round(sum(v[k] for v in w),4) for k in ('wh','seconds','legacy','shadow','commands_speed')])
    f=Path('objective.json')
    if '--write' in sys.argv:f.write_text(json.dumps(q,indent=2,allow_nan=False))
    assert q==read(f)
if __name__=='__main__':tests()

