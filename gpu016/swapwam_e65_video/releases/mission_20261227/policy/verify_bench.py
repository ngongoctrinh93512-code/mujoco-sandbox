"""Verify equal-work starts, decision histories, prefix equivalence and end-of-shift costs."""
from pathlib import Path
import sys,json,csv
import numpy as np
from objective import Account
from rules import act, risk
P=Path(__file__).resolve().parent
def verify():
    data=[];ordered=('keep','fixed','adaptive','save')
    for rid in ('R7875193180','R4511853386'):
        cases=[]
        for tag in ordered:
            a=json.loads((P/'audited'/(rid+'_'+tag+'.json')).read_text())
            assert a['arm']==tag and a['case']==rid and a['seed']==42
            m=a['metrics']
            b=Account(**{k:m[k] for k in Account.__dataclass_fields__})
            assert b.orders==len(a['load'])==4 and all(5<=k<=93.4 for k in a['load'])
            assert abs(b.cost()-m['cost'])<1.e-8 and abs(b.cost()+a['total']-Account(4).cost())<1.e-8
            assert b.delivered==len(a['receipts']) and np.isclose(b.kg,sum(a['load'][:b.delivered]))
            assert b.swaps+int(m['finished'])==len(a['landings'])
            for _,dist,v,k,ticks,h in a['landings']:
                assert dist<=1.5 and v<=.25 and k==2 and ticks>=100
            for _,dist,v,k,free,ticks in a['receipts']:
                assert dist<=2.5 and v<=.5 and k and free and ticks>=100
            for j,z in enumerate(a['events']):
                w=np.array(z['history'])
                assert np.allclose(w[-1,1],a['load'][j]) and w[:,0].sum()==j+1
                assert np.isclose(w[-1,4],z['soc'])
                if j==3:assert z['action']==12
                elif tag=='keep':assert z['action']==8
                else:
                    risk_est=z['adaptive' if tag=='save' else tag]
                    assert (z['action'] in (10,11))==(risk_est>=1/6)
                    if tag!='save':assert z['action'] in (8,10)
            for v in cases:
                assert v['load']==a['load'] and v['seed']==a['seed']
                for i,j in zip(v['events'],a['events']):
                    assert i['hash']==j['hash'] and i['soc']==j['soc'] and i['history']==j['history']
                    if i['action']!=j['action']:break
                else:assert a['metrics']==v['metrics']
            cases.append(a)
            data.append(dict(rid=rid,arm=tag,actions=' '.join(str(x['action']) for x in a['events']),**m))
            print(rid,tag,data[-1]['actions'],m['failure'] or 'ok',m['delivered'],m['low'],m['swaps'],round(m['seconds'],1),round(m['wh'],1))
    if '--write' in sys.argv:
        with open(P/'checks.csv','w') as f:
            z=csv.DictWriter(f,fieldnames=data[0].keys());z.writeheader();z.writerows(data)
if __name__=='__main__':verify()
