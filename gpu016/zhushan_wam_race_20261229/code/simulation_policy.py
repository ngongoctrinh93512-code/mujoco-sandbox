"""Reproduce proposed actions for the benchmark only. This never dispatches any flight."""
from robust import *
import csv
def table():
    p=hist()
    query=new_conditions();selected=fit('5B_full',p,query)
    out=[]
    for (j,b,w),i in zip(query,selected):
        r=p[j,AA.index(i)]
        tested=np.isfinite(r[:,2])
        allowed=bool(tested.any() and np.nanmin(r[:,2])==1 and np.nanmin(r[:,4])>=3.5)
        h,hcmd,speed,mass=MM[i]
        out.append(dict(site=S[j],battery=b,wind_ms=w[0],direction=w[1],gust=w[2],mass_sd=w[3],
             benchmark_action=i,calibration_trials=int(tested.sum()),calibration_pass=int(np.nansum(r[:,2])),
             simulation_status='evaluate' if allowed else 'hold_for_review',height_dem_m=h if allowed else None,
             height_cmd_m=hcmd if allowed else None,loaded_speed_ms=speed if allowed else None,
             nominal_mass_kg=mass if allowed else None))
    assert selected==json.load(open('code/confirm.json'))['policies']['5B_full']
    return out
if __name__=='__main__':
    rows=table()
    with open('results/simulation_policy.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('Review only',sum(x['simulation_status']=='hold_for_review' for x in rows),'of',len(rows))

