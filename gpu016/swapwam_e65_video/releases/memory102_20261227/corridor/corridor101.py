"""Offline scoring only. Do not import into observation or control paths."""
import numpy as np, pandas as pd,json,hashlib
from pathlib import Path
from scipy.ndimage import map_coordinates
R=Path('..')
src=R/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
ids=pd.read_csv(R/'E85/base/run/jobs.csv').case.tolist()
axes=pd.read_csv(R/'E78/donor/axis_scoring.csv').set_index('rid')
ends=pd.read_csv(R/'E66/all96/targets.csv').query('lap==1').set_index('rid')
events=pd.read_csv(R/'E73/anomaly/events.csv').query("kind=='transport' and seq==1").set_index('rid')
prior=json.loads((R/'E100/inputs100.json').read_text())
home=pd.read_csv(R/'E79/history/home.csv').set_index('rid')
assert len(ids)==len(set(ids))==48 and set(ids)==set(prior)
cols='rid t_s local_x_m local_y_m rel_h_m f14_agl_src f12_raw_agl_m radar_mmwave_clean_m dem_ground_m true_agl_dem_m vxy load_kg'.split()
raw=pd.read_parquet(src,columns=cols,filters=[('rid','in',ids)],use_threads=False)
groups=dict(tuple(raw.groupby('rid')))
rows=[];qa=[];gaps=[];point=[]
bins=[0,10,30,60,100,160,240,1000]
for ii,i in enumerate(ids):
    a=axes.loc[i];e=ends.loc[i];u=events.loc[i]
    h,j=round(u.start*10),round(u.end*10)
    r=groups[i].sort_values('t_s').iloc[:max(j,int(e.drop_i))+1]
    t,x,y,z,src,rad,clean,dem,agl,v,kg=r[cols[1:]].to_numpy(float).T
    assert np.max(abs(t-np.arange(len(t))/10))<.001 and abs(t[j]-u.end)<.001
    G=R/'E79/scene/world'/i;meta=json.loads((G/'scene_meta.json').read_text())
    pos=np.c_[x,y]
    v0=np.array([a.world_ux_e,a.world_ux_n]);rot=np.array([v0,[-v0[1],v0[0]]])
    T=np.array([[a.L_xx,a.L_xy],[a.L_yx,a.L_yy]])
    q=((pos-pos[int(e.drop_i)])@rot.T-[a.L_tx,a.L_ty])@T.T
    A,B=[np.array(meta['real_'+n]) for n in 'AB']
    assert np.max(abs(q[[int(e.drop_i),int(e.hook_i)]]-np.stack([A,B])[:,:2]))<1e-5
    hx,hy=home.loc[i,['x','y']]
    field=np.load(G/'z_grid.npy').astype(float)
    def zgrid(alt):
        Y,X=np.indices(alt.shape)
        U,V=hx-meta['x_min'],hy-meta['y_min']
        z0=map_coordinates(alt,[[V],[U]],order=1)[0]
        w=np.clip((5.-np.hypot(X-U,Y-V))/2.,0.,1.)
        grid=((1-w)*alt+w*z0).astype('<f4')
        out=map_coordinates(grid,[q[:,1]-meta['y_min'],q[:,0]-meta['x_min']],order=1,cval=np.nan)
        assert np.isfinite(out).all()
        return out.astype(float)-z0,z0
    old,datum=zgrid(field)
    plan=prior[i];shift=plan['delta'];D=plan['d']
    tau=np.clip((np.arange(field.shape[1])+meta['x_min']-D+160.)/100.,0.,1.)
    new,datum2=zgrid((field+shift*(tau**2*(3-2*tau))).astype('<f4').astype(float))
    assert abs(datum-datum2)<1e-6 and np.max(abs((new-old)[q[:,0]<D-161]))<.0001
    assert np.max(abs(new-old))<=abs(shift)+.0001
    bdist=np.linalg.norm(pos-pos[h],axis=1)
    anchor=abs(old+datum+meta['z_origin']-dem)
    same=(np.linalg.norm(q-A[:2],axis=1)>6)&(np.linalg.norm(q-B[:2],axis=1)>6)&(np.hypot(q[:,0]-hx,q[:,1]-hy)>6)
    group='early' if ii<30 else 'late'
    qa.append(dict(case=i,group=group,n=len(t),align_p50=np.median(anchor[same]),align_p95=np.quantile(anchor[same],.95),launch_dxy=np.linalg.norm(q[0]-[hx,hy]),launch_dz=datum+meta['z_origin']-dem[0],delta=shift,dist_at_hook=bdist[int(e.hook_i)]))
    good=(src==6)&(rad>=.1)&(rad<=59.3)&np.isfinite(clean+z+agl+dem)
    for name,k in [('hook',h),('low',j)]:
        m=(abs(t-t[k])<=.60001)&good
        point.append(dict(case=i,group=group,point=name,old=z[k]-old[k],new=z[k]-new[k],n=m.sum(),radar=np.median(rad[m]) if m.sum()>=3 else np.nan,delta=shift))
    for phase,sel in [('empty',t<t[h]),('loaded',(t>=t[h])&(t<=t[j]))]:
        valid=sel&np.isfinite(z)&(v>=2.)&(bdist>=10.)&(np.linalg.norm(pos-pos[j],axis=1)>=10.)
        for label,ground in [('old',old),('new',new)]:
            gap=z[valid]-ground[valid]
            assert len(gap)>0
            gaps.append(dict(case=i,group=group,phase=phase,model=label,n=len(gap),minimum=float(gap.min()),p05=np.quantile(gap,.05),below0=sum(gap<0.),below8=sum(gap<8.),below163=sum(gap<16.3)))
        for left,right in zip(bins,bins[1:]):
            sub=sel&(bdist>=left)&(bdist<right)
            if left>=10:sub &= valid
            for cut in [59.3,50.]:
                ok=sub&good&(rad<=cut)
                row=dict(case=i,group=group,phase=phase,left=left,right=right,cut=cut,total=int(sub.sum()),n=int(ok.sum()),shift=shift)
                for label,ground in [('old',old),('new',new)]:
                    error=ground[ok]-(z[ok]-rad[ok])
                    if ok.sum()>=3:
                        row[label+'_med']=np.median(error)
                        row[label+'_abs']=np.median(abs(error))
                rows.append(row)
for name,d in [('qa',qa),('gaps',gaps),('points',point),('sections',rows)]:
    pd.DataFrame(d).to_csv(name+'101.csv',index=False)
print(pd.DataFrame(qa).describe().round(3).to_string())
print(pd.DataFrame(point).groupby('point')[['old','new','radar']].agg(['mean','min','median','count']).round(2))
print(pd.DataFrame(rows).query('cut>50').groupby(['phase','left']).agg(available=('old_abs','count'),n=('n','sum'),total=('total','sum'),old=('old_abs','mean'),new=('new_abs','mean'),bias0=('old_med','mean'),bias1=('new_med','mean')).round(2))
print(pd.DataFrame(gaps).groupby(['phase','model']).agg(negative=('below0',lambda x:sum(x>0)),below8=('below8',lambda x:sum(x>0)),below163=('below163',lambda x:sum(x>0)),lowest=('minimum','min')).round(2))

