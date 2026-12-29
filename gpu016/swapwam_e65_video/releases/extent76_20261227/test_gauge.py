"""Zero-power recovery, time steps, SOC non-increase and exact ledger tests."""
from gauge import Gauge
import math,json
def run():
    g=Gauge(100.,**json.load(open('frozen.json')))
    values=[]
    for step in range(1,10001):
        k=(step-1)//1000
        p=(0,20,0,25,.35,10,0,14,0,12)[k]
        w=g.wh+p*.1/3.6
        v=g.update(.1*step,w)
        assert v<=(values[-1] if values else 100.) and 0<=v<=100 and g.wh==w and g.used>=w
        values.append(v)
    assert values[999]==100 and values[1999]==values[2999] and abs(values[-1])<1e-6
    for t,w in [(g.t,g.wh),(g.t-.1,g.wh),(g.t+.1,g.wh-.01),(math.nan,g.wh),(g.t+1,math.inf)]:
        try:g.update(t,w)
        except ValueError:continue
        raise AssertionError('invalid reading')
    print('gauge invariants passed')
if __name__=='__main__':run()
