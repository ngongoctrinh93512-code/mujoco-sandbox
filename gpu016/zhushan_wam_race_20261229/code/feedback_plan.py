"""Generate equal-information future estimates for the held-out six-site receding-horizon comparison."""
from source_pack import *
def main():
    p=load(OUT/'protected.json')
    inp=np.load(OUT/'physical.npz')
    plan=[]
    for m in VARS:
        for t,a in enumerate(p['actions'][m]):
            s,b=SIX[t//5],t%5+1
            # Never lower the original planned height during an episode. A candidate may switch load
            # at equal height and speed, or at the same height and higher loaded speed.
            h,v,_=A[arms.index(a)]
            choices=[]
            for j,(r,speed,mass) in enumerate(A):
                if r!=h or speed<v:continue
                dr,clock,n,gross,clearance,swing,fail,crash,_=inp[m][t,j]
                if arms[j]!=a and (clearance<4.5 or swing>24 or fail>.15 or crash>.08):continue
                choices.append(dict(i=arms[j],v=speed,mass=mass,drop=dr,time=clock,
                    risk=max(0.,min(1.,fail)),swing=swing,clearance=clearance))
            assert any(z['i']==a for z in choices)
            plan.append(dict(site=s,b=b,mode=m,first=a,height=h,options=choices))
    return plan
if __name__=='__main__':
    f=Path('code/feedback_lock.json');new=main()
    if f.exists():assert load(f)==new
    else:f.write_text(json.dumps(new,allow_nan=False))
    print('plans',len(new),'choice counts',np.unique([len(row['options']) for row in new],return_counts=True))

