"""Pair feasible runs. Independent cost/time decomposition and vision activation."""
from cmdp_check7 import D,MODES,SITES,inspect
from cmdp_report import csvwrite
from cmdp_finance import BASE,REF_WH
from pathlib import Path
import hashlib,numpy as np,json
def main():
    dif=[];pilot=[];latency=[]
    for s in SITES:
        matches={}
        for m in MODES:
            f=D/f'{s}_{m}.json'
            q,l,a=inspect(f)
            z=json.loads(f.read_text())
            cmds=[x for leg in z['legs'] for x in leg['commands']]
            matches[m]=(q,z,cmds)
            if m=='5B_full':
                latency.extend(a)
                for j,leg in enumerate(z['legs']):
                    c=leg['commands']
                    pilot.append(dict(site=s,leg=j+1,loaded=int(leg['loaded']),mass=c[0]['mass'],n=len(c),
                        duration=leg['ticks']/20.,speed_mean=np.mean([e['v'] for e in c]),
                        dh_min=min(e['dh'] for e in c),dh_max=max(e['dh'] for e in c),
                        no_lock=sum(not e['locked'] for e in c),inside=sum(e['in_domain'] for e in c),
                        recover=sum(not e['feasible'] for e in c),alert=sum(e['gap_alert'] for e in c),
                        height_changes=sum(abs(x['dh']-y['dh'])>1.e-4 for x,y in zip(c,c[1:])),
                        speed_changes=sum(abs(x['v']-y['v'])>1.e-4 for x,y in zip(c,c[1:]))))
        a,r,x=matches.pop('5B_full')
        for m,(b,w,y) in matches.items():
            ok=a['eligible'] and b['eligible']
            if ok:
                delivery=(a['kg']-b['kg'])*BASE.fare_t/1000.*3600./a['cycle']
                clock=(b['kg']*BASE.fare_t/1000.-BASE.wear-BASE.fuel)*3600.*(1./a['cycle']-1./b['cycle'])
                assert abs(a['rate']-b['rate']-delivery-clock)<1.e-6
            else:delivery=clock=None
            mismatch=None
            # Compare until first different requested command, never align
            # the rest of two different trajectories by array index.
            for p,q in zip(x,y):
                if p['loaded']!=q['loaded'] or abs(p['t']-q['t'])>.05 or p['mass']!=q['mass']:break
                if abs(p['dh']-q['dh'])>1.e-5 or abs(p['v']-q['v'])>1.e-5:
                    mismatch=p['t'];break
            dif.append(dict(site=s,reference=m,eligible=int(ok),first_difference=mismatch,kg_delta=a['kg']-b['kg'],
                time_saved=b['cycle']-a['cycle'],wh_saved=b['wh']-a['wh'],gap_delta=a['gap']-b['gap'],
                warning_delta=a['warn']-b['warn'],swing_delta=a['swing']-b['swing'],soc_delta=a['soc']-b['soc'],
                kg_effect=delivery,time_effect=clock,gain=a['rate']-b['rate'] if ok else None))
    csvwrite(D/'paired.csv',dif);csvwrite(D/'legs.csv',pilot)
    print('5B',len(latency),'timing ms',np.percentile(latency,[50,95,100]))
    print({k:sum(q[k] for q in pilot) for k in ['n','inside','no_lock','recover','alert','height_changes','speed_changes']})
    for m in ('5B_entry','M1_WAM_Full17f_full','sensors'):
        print(m,[p['gain'] for p in dif if p['reference']==m])
if __name__=='__main__':main()
