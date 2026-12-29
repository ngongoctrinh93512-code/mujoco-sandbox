"""Compile all admissible one-step payload changes from the common action menu.
Use probe locations only, without future trial outcomes. No change to the primary boost comparison.
"""
from boost_energy import *
DELTAS=(-6,-4,0,2,4,8)
def configuration(s,i,d):
    h,v,m=menu(s)[ARMS.index(i)]
    return [float(h),float(h),float(v),float(m+d)]
def build_menu():
    plans={}
    for s in P:
        actions=set()
        for i in ARMS:
            if not i or (29<=i<=36 and s not in H):continue
            for d in DELTAS:
                a=configuration(s,i,d)
                if 65<=a[3]<=90:actions.add(tuple(a))
        plans[s]=[list(row) for row in sorted(actions)]
    return plans
if __name__=='__main__':
    cfg=build_menu()
    f=Path('code/marginal_menu.json')
    if f.is_file():assert load(f)==cfg
    else:f.write_text(json.dumps(cfg))
    print(len(cfg),sum(map(len,cfg.values())),min(map(len,cfg.values())),max(map(len,cfg.values())))
