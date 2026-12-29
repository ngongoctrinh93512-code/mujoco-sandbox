"""First-pass observations scored against the same real flight segments as E65 control."""
import numpy as np,csv,sys,json
from interval import load_interval
from pathlib import Path
P=Path(__file__).resolve().parent
def read(name):
    with (P/name).open() as f:return list(csv.DictReader(f))
def calc():
    targets=read('real/paired.csv');grid=read('real/grid.csv')
    out=[]
    for r in read('real/thresholds.csv'):
        rid=r['rid']
        folder=next((P/g/(rid+'_archive_keep') for g in ('bench','pairs') if (P/g/(rid+'_archive_keep')/'result.json').is_file()),None)
        if not folder:
            assert '--partial' in sys.argv
            continue
        job=json.loads((folder/'result.json').read_text())
        assert job['receipts'],rid
        x=np.load(folder/'trace.npz')['flight']
        x=x[x[:,0]<=job['receipts'][0][0]+.25]
        i,j=load_interval(x[:,9]/9.81,float(r['level_hi']),float(r['level_lo']))
        za=json.loads((P/'static'/rid/'scene_meta.json').read_text())['pad_A'][2]
        for leg,data in [('light',x[:i]),('loaded',x[i:j+1])]:
            o,=[t for t in targets if t['rid']==rid and t['leg']==leg]
            g=[t for t in grid if t['rid']==rid and t['leg']==leg]
            assert len(g)==81
            p=data[:,1]/job['config']['d']
            if leg=='loaded':p=1.-p
            ts=[]
            for row in g:
                q=float(row['progress'])
                k=np.flatnonzero((p[:-1]<q)&(p[1:]>=q))[0]
                ts.append(np.interp(q,p[k:k+2],data[k:k+2,0]))
            assert np.all(np.diff(ts)>0)
            def field(v):return np.interp(ts,data[:,0],v)
            def residual(v,col):return field(v)-np.array([float(a[col]) for a in g])
            dy=residual(data[:,2],'y');dz=residual(data[:,3]-za,'rel_h_m')
            dv=residual(np.hypot(data[:,4],data[:,5]),'vxy')
            out.append(dict(rid=rid,route=o['route'],leg=leg,version='shift',
                abs_v=np.mean(abs(dv)),err3d=np.mean(np.hypot(dy,dz)),travel_err=abs(ts[-1]-ts[0]-float(o['travel_s'])),
                dt_err=abs(data[-1,0]-data[0,0]-float(o['aligned_duration_s'])) if leg=='loaded' else '',
                pp_err=abs(data[0,7]-data[-1,7]-float(o['soc_pp'])) if leg=='loaded' else ''))
    return out
def main():
    rows=calc()
    if '--partial' not in sys.argv:
        assert len(rows)==32
        if '--write' in sys.argv:
            with (P/'fidelity.csv').open('w',newline='') as h:
                w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        old=read('fidelity.csv')
        assert len(old)==len(rows)
        for a,b in zip(old,rows):
            for k,v in b.items():
                if isinstance(v,str):assert a[k]==v
                else:assert np.isclose(float(a[k]),v,atol=1e-8)
    ids={r['rid'] for r in rows}
    old=[r for r in read('real/scores_final.csv') if r['rid'] in ids]
    for route in ('short','long'):
        for leg in ('loaded','light'):
            for ver in ('prior','local_missing','shift'):
                s=[r for r in rows+old if (r['route'],r['leg'],r['version'])==(route,leg,ver)]
                if not s:continue
                if '--partial' not in sys.argv:assert len(s)==8
                print(route,leg,ver,len(s),*[round(np.mean([float(r[k]) for r in s]),3) for k in ['abs_v','err3d','travel_err','dt_err','pp_err'] if leg=='loaded' or k not in ['dt_err','pp_err']])
if __name__=='__main__':main()
