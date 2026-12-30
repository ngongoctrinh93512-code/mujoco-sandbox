"""Optional sensitivity to the release bank compression. Requires the original DEM CSVs."""
from control import *
def evaluate(row):
    f,d,r=row
    pth=ROOT/'dem/results'/f"{CFG['materials'].index(f)}_{CFG['Q'].index(d*SPEED*SPACING/M2_MU)}_{CFG['rpm'].index(r)}_full.csv"
    s=pd.read_csv(pth).values
    p=s[:,3:10];w=s[:,10]/s[:,10].sum()
    ans=[]
    for h in CFG['height_m']:
        a=propagate(p,h,SPEED,CFG['density_kg_m3'][CFG['materials'].index(f)])
        ans.append(dict(fertilizer=f,kg_mu=d,rpm=r,height=h,n_full=len(p),**stats(np.c_[a[:,:2],w]),**overlap_cv(a[:,1],w)))
    return ans
if __name__=='__main__':
    if PRE:raise ValueError('Use full DEM outputs')
    rows=list(product(CFG['materials'],CFG['dose_kg_mu'],CFG['rpm']))
    data=[]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for j,block in enumerate(ex.map(evaluate,rows)):
            data.extend(block)
            print('full checks',j+1,'/',len(rows),flush=True)
    g=pd.DataFrame(data)
    k=['fertilizer','kg_mu','rpm','height']
    u=g.merge(pd.read_csv(OUT/'width.csv'),on=k,suffixes=('_full','_bank'),validate='one_to_one')
    for m in ['width_m','blur_m','right_pct','cv30_spacing_m']:
        u[m+'_bank_minus_full']=u[m+'_bank']-u[m+'_full']
    u.to_csv(OUT/'full_check.csv',index=False)
    print(u.filter(like='minus').abs().describe())
