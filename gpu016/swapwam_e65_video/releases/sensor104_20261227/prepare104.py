from cache104 import *
from scipy.ndimage import map_coordinates
axes=pd.read_csv(R/'E78/donor/launch_inputs.csv').set_index('rid')
poses=pd.read_csv(R/'E79/history/home.csv').set_index('rid')
jobs=pd.read_csv(R/'E85/base/run/jobs.csv').case.tolist()
Path('prior104').mkdir(exist_ok=True);Path('offline104').mkdir(exist_ok=True)
rows=[]
for i in jobs:
    a=axes.loc[i];day,cut,_=times[i]
    assert day==25
    past=sorted([u for u in names if times[u][0] in (22,25) and times[u][2]<cut],key=lambda u:-times[u][2])[:5]
    assert len(past)==5 and i not in past
    rotation=np.array([[a.ux_e,-a.ux_n],[a.ux_n,a.ux_e]])
    assert abs(np.linalg.det(rotation)-1)<1e-9
    home=poses.loc[i,['x','y']].to_numpy(float)
    start=cache[i][0][0]
    db={}
    for idx,u in enumerate(past):
        for k in (0,1):
            value=cache[u][-1][k]
            if value is None:continue
            tree,correction=value
            xy=(tree.data-start)@rotation+home
            db['s%d_%d'%(k,idx)]=np.c_[xy,correction]
    np.savez_compressed('prior104/'+i+'.npz',**db)
    t,lo,la,x,y,h,f,rad,clean,z,v=frames[i].T
    evt=events[events.case==i].iloc[0]
    assert evt.seq==1
    b,j=round(evt.start*10),round(evt.end*10)
    q=np.c_[x,y]@rotation+home
    G=R/'E79/scene/world'/i
    meta=json.loads((G/'scene_meta.json').read_text())
    field=np.load(G/'z_grid.npy')
    ref=map_coordinates(field,[q[:j+1,1]+80,q[:j+1,0]+40],order=1,cval=np.nan)
    assert np.isfinite(ref).all()
    err=abs(ref.astype(float)+meta['z_origin']-z[:j+1])
    assert np.median(err)<.15
    m=(np.arange(len(t))<=j)&np.isfinite(h)&(f>=0)
    dt=np.diff(np.flatnonzero(m))
    rows.append(dict(case=i,prior=' '.join(past),lead=cut-times[past[0]][2],ticks=j+1,packets=int(m.sum()),intervals=len(dt),regular=int(sum(dt==2)),min_gap=int(min(dt)),max_gap=int(max(dt)),good=int(sum(cache[i][2]&m)),align=np.median(err)))
    np.savez_compressed('offline104/'+i+'.npz',xy=q[m],height=h[m],phase=(t[m]>=t[b]).astype(int),valid=cache[i][2][m],code=f[m],radar=rad[m],speed=v[m],moving=(v[m]>=2.)&(np.linalg.norm(q[m]-q[b],axis=1)>=10)&(np.linalg.norm(q[m]-q[j],axis=1)>=10))
s=pd.DataFrame(rows)
s.to_csv('inventory104.csv',index=False);print(s[['ticks','packets','intervals','regular','good']].sum())
print(s['align'].describe())
