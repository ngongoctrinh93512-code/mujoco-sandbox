"""Physics sensitivity checks. These are not substitutes for a timed tray test."""
from control import *
def investigate(z):
    f,d,h,r=z
    rho=CFG['density_kg_m3'][CFG['materials'].index(f)]
    q=d*SPEED*SPACING/M2_MU
    p,w=release(q,r,f)
    def report(a):
        return stats(np.c_[a[:,:2],w])
    base=propagate(p,h,SPEED,rho)
    half=propagate(p,h,SPEED,rho,dt=.001)
    still=report(base)
    windy=report(propagate(p,h,SPEED,rho,wind=(0.,2.)))
    no=report(propagate(p,h,SPEED,rho,bounce=0))
    assert np.max(np.abs(base[:,2:4]-propagate(p,h,SPEED,rho,bounce=0)[:,:2]))<1e-8
    result=dict(fertilizer=f,kg_mu=d,rpm=r,height=h,**still,
        wind2_centroid_shift_m=windy['centroid_m']-still['centroid_m'],
        avg_bounce_distance_m=np.linalg.norm(base[:,:2]-base[:,2:4],axis=1)@w,
        bounce_width_change_m=still['width_m']-no['width_m'],
        transport_halved_width_pct=100*(report(half)['width_m']/still['width_m']-1),
        t_first_mean_s=base[:,4]@w,eta_measured_from_DEM=np.hypot(*p[:,3:5].T)@w/(RADIUS*r*np.pi/30))
    sizes=[]
    for size in sorted(set(p[:,6])):
        k=p[:,6]==size
        sub=stats(np.c_[base[k,:2],w[k]/w[k].sum()])
        sizes.append(dict(fertilizer=f,kg_mu=d,rpm=r,height=h,size_mm=size*1000,n=k.sum(),mass_frac=w[k].sum(),**sub))
    return result,sizes

if __name__=='__main__':
    rows=list(product(CFG['materials'],CFG['dose_kg_mu'],CFG['height_m'],CFG['rpm']))
    S=[];F=[]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for t,(r,s) in enumerate(ex.map(investigate,rows)):
            S.append(r);F.extend(s)
            if t%8==7:print('checked',t+1,flush=True)
    pd.DataFrame(S).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(F).to_csv(OUT/'size.csv',index=False)
    w=pd.read_csv(OUT/'width.csv')
    cols=['width_m','blur_m','right_pct','centroid_m','cv30_spacing_m']
    a,b=[g.set_index(['fertilizer','height','rpm'])[cols] for _,g in w.groupby('kg_mu')]
    (b-a).add_prefix('delta_40_minus_20_').to_csv(OUT/'dose_effect.csv')
    checks=[]
    for (f,d,r),g in w.groupby(['fertilizer','kg_mu','rpm']):
        g=g.sort_values('height');assert list(g.height)==CFG['height_m']
        z=dict(fertilizer=f,kg_mu=d,rpm=r)
        for k in cols[:2]+cols[-1:]:
            slopes=np.diff(g[k])/np.diff(g.height)
            z.update({k+'_slope_1':slopes[0],k+'_slope_2':slopes[1],k+'_monotone':int(min(slopes)>=0),
                      k+'_saturating':int(slopes[0]>slopes[1]>=0)})
        checks.append(z)
    pd.DataFrame(checks).to_csv(OUT/'height_checks.csv',index=False)
    print(pd.DataFrame(checks).sum(numeric_only=True))
