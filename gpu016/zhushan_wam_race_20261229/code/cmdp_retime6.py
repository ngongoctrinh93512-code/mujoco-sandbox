"""Use only the just-finished lap's public putdown flag. Preserve total billed
flight seconds, Wh and SOC. Never adjust the recency threshold or use contact."""
from cmdp_receipt6 import Resource
class Aligned(Resource):
    def __init__(self,*args):
        super().__init__(*args)
        self.extra=0.
    def settle_lap(self,o,mass,forecast):
        lap=o['last_lap_stats']
        assert isinstance(lap['putdown_triggered'],bool)
        if lap['putdown_triggered']:self.extra+=45.
        raw=list(self.recent)
        self.recent.clear()
        self.recent.extend((t+self.extra,y) for t,y in raw)
        p=self.settle(o['total_flight_s'],o['total_energy_Wh'],o['soc_pct'],mass,forecast,lap['payload_kg'])
        p.update(clock_offset=self.extra,raw_tension=raw,putdown=lap['putdown_triggered'])
        return p

if __name__=='__main__':
    import concurrent.futures as cf
    from pathlib import Path
    from cmdp_dispatch6 import execute
    Path('cmdp_retime6').mkdir(exist_ok=True)
    jobs=[('A0058_S0132',k,'lead',m) for k,m in [(2,78),(0,78),(0,55)]]
    with cf.ProcessPoolExecutor(3) as pool:
        for f in cf.as_completed([pool.submit(execute,j,True) for j in jobs]):
            print(f.result(),flush=True)
    print('DONE',flush=True)
