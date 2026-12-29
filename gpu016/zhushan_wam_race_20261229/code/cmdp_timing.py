"""Re-run the same four paired batteries with one private GPU queue per active pilot."""
import os,json,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import cmdp_vision as vision
def run(pair):
    card,sites=pair
    vision.CARDS=(card,)
    import cmdp_guard as sim
    sim.OUT=Path('cmdp_timing')
    for s in sites:
        name=sim.execute((s,'5B_full'))
        r=json.loads((sim.OUT/name).read_text())
        b=json.loads((Path('cmdp_guard')/name).read_text())
        def strip(v):
            v.pop('wall')
            for leg in v['legs']:
                for c in leg['commands']:
                    for k in ('latency_s','query_s'):c.pop(k)
            return v
        dt=[c['latency_s'] for l in r['legs'] for c in l['commands']]
        assert strip(r)==strip(b),('not equivalent',s)
        print(card,s,'identical',len(dt),max(dt),sum(q>1 for q in dt),flush=True)
if __name__=='__main__':
    started=time.monotonic()
    while not all(v.get('ok') for v in vision.status().values()):
        if time.monotonic()-started>240:raise RuntimeError('startup timeout')
        time.sleep(3)
    import cmdp_guard as sim
    pairs=[(card,list(sim.SITES)[i::len(vision.CARDS)]) for i,card in enumerate(vision.CARDS)]
    with ProcessPoolExecutor(len(pairs)) as pool:
        for q in as_completed([pool.submit(run,x) for x in pairs]):q.result()
    print('DONE')
