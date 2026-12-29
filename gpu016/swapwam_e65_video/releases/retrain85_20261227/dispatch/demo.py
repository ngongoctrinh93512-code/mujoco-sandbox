"""Minimal synthetic example. No aircraft commands or physical quantities."""
from dispatch85 import Calibrator,Leg

def demo(freeze=None):
    engine=Calibrator('synthetic-line/version1',freeze_after=freeze)
    legs=[Leg(out5=13.,release=8.),Leg(out5=14.,release=8.4)]
    first=engine.begin(seq=1,launch=0.,orders=2)
    assert first.estimate(legs,400.).sum5==27.
    engine.complete(1,real_seconds=425.,sim_seconds=400.,available_at=460.,
                    legs=legs,actual=[20.,30.],completed=True)
    second=engine.begin(seq=2,launch=480.,orders=2)
    estimate=second.estimate(legs,400.)
    assert estimate.out5==(20.,14.) and estimate.total_proxy==407.
    print('first offset',second.delta,'out5',estimate.out5,'total proxy',estimate.total_proxy)
    engine.complete(2,420.,400.,960.,legs,[16.,18.],completed=True)
    third=engine.begin(3,1000.,2)
    print('third-flight offset',third.delta,'contributors',third.contributors)
    return third.delta
if __name__=='__main__':
    assert demo(1)==7. and demo()==5.
