"""Run one closed-loop E83 mission. Outputs are for offline simulation only."""
import json,sys
from pathlib import Path
from env83 import Visual83,Capacity
from pilot83 import Pilot
from run79 import jobs,encode
from target import digest
def episode(case,method,capacity,smoke):
    path=Path(__file__).resolve().parents[1]
    rule=json.loads((path/'rules83.json').read_text())[method]
    policy=Pilot(json.loads((path/rule).read_text()) if rule.endswith('.json') else [int(x) for x in rule])
    h=Visual83(case,capacity=capacity)
    try:
        obs,info=h.reset(seed=42)
        log=[];ret=0.
        for k in range(1800):
            assert not info and h.observation_space.contains(obs)
            a=policy.step(obs)
            assert obs['mask'][a]
            log.append([k,digest(obs),int(a),float(obs['instruments'][6])])
            obs,r,d,tr,info=h.step(a);ret+=r
            assert not tr and not info
            if d:break
            if smoke and k==4:
                return dict(smoke=True,case=case,pack=h.capacity_report(),steps=len(log))
        assert d
        result=h.env.audit();result['log']=log;b=h.env.report73(result)
        assert abs(ret-b['undiscounted_return'])<1.e-7
        return dict(case=case,method=method,score=b,metrics=result['metrics'],pack=h.capacity_report(),decisions=[e['a'] for e in policy.events])
    finally:h.close()
if __name__=='__main__':
    case,method=sys.argv[1:3];assert case in jobs
    cap=Capacity(float(sys.argv[3]),'scenario') if len(sys.argv)>3 else Capacity()
    print(json.dumps(episode(case,method,cap,'--smoke' in sys.argv),default=encode,allow_nan=False),flush=True)
