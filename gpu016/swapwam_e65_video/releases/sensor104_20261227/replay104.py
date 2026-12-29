"""Offline comparison using the running simulator's surface on a common real body path."""
from pathlib import Path
import sys,os,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
from sensor104 import Survey
from joint91 import roster
from scipy.ndimage import map_coordinates
sys.path.insert(0,str(Path('guard103_double').resolve()))
def test(i):
    from env84 import Visual84
    h=Visual84(i)
    try:
        h.reset(seed=42);e=h.env.e
        assert e._radar_surface_mode_active()=='legacy_chm' and not e._terrain_query.has_canopy_height
        assert e.radar_mmwave_range_m==58.8
        rec=np.load('offline104/'+i+'.npz')
        xy=rec['xy'];z=rec['height'];phase=rec['phase'];n=len(z)
        surface=np.array([e._ground_z(x,y)+e._effective_canopy_h(x,y) for x,y in xy])-h.env.home[2]
        p=Path('world')/i
        field=np.load(p/'z_grid.npy')
        meta=json.loads((p/'scene_meta.json').read_text())
        x=xy[:,0]-meta['x_min'];y=xy[:,1]-meta['y_min']
        U,V=h.env.home[:2]-[meta['x_min'],meta['y_min']]
        Y,X=np.indices(field.shape);w=np.clip((5-np.hypot(X-U,Y-V))/2.,0.,1.)
        oldgrid=((1-w)*field+w*h.env.home[2]).astype('<f4')
        base=map_coordinates(oldgrid,[y,x],order=1,cval=np.nan).astype(float)-h.env.home[2]
        check=map_coordinates(np.load(h.env.dir/'z_grid.npy'),[y,x],order=1,cval=np.nan)-h.env.home[2]
        assert np.max(abs(check-surface))<.001,(i,np.max(abs(check-surface)))
        survey=Survey('prior104/'+i+'.npz')
        correction=np.zeros(n);count=np.zeros(n,int)
        for k in (0,1):
            m=phase==k
            correction[m],count[m]=survey.offset(xy[m],k)
        predictions=np.stack([z-surface,z-base,z-base-correction])
        assert np.isfinite(predictions).all()
        result=[]
        for ix,method in enumerate(('physics','map','history')):
            expected=predictions[ix];lock=(expected>=.1)&(expected<=58.8)
            for region,area in [('all',np.ones(n,bool)),('moving',rec['moving']),('station',~rec['moving'])]:
                for k in [0,1]:
                    sel=(phase==k)&area;v=sel&rec['valid'];match=v&lock
                    err=abs(expected-rec['radar'])
                    row=dict(case=i,method=method,phase=k,region=region,packets=sel.sum(),actual=v.sum(),tp=match.sum(),fn=sum(v&~lock),fp=sum(sel&lock&~v),tn=sum(sel&~lock&~v),history=sum(sel&(count>0)),sumerr=float(err[v].sum()),sum_match=float(err[match].sum()),large=sum(err[v]>5.),tail=float(np.quantile(err[v],.9)) if v.any() else None,med=float(np.median(err[v])) if v.any() else None,has_chm=bool(e._terrain_query.has_canopy_height),active=e._radar_surface_mode_active(),configured=e.radar_surface_mode)
                    result.append(row)
        return result
    finally:h.close()
if __name__=='__main__':
    host=int(sys.argv[1]);tasks=[i for i,late in roster(host)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:
        out=[]
        for j,r in enumerate(pool.map(test,tasks)):out.extend(r);print('checked',j+1,flush=True)
    Path('sensor104_'+str(host)+'.json').write_text(json.dumps(out,allow_nan=False,default=lambda x:x.item()))
