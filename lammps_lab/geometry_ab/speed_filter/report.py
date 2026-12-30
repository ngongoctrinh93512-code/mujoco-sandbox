"""Filter first rim crossings by 3D speed. Keep original equal-run averaging."""
import csv
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent


def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def load():
    data={}
    for mode in ('on','off'):
        for i in range(3):
            with np.load(root.parent/'runs'/f'v6_{i}_2us_{mode}.npz') as z:
                v=np.linalg.norm(z['events'][:,7:10],axis=1)
                data['lammps',mode,i]=v
        for i in range(3):
            with np.load(root.parent/'runs'/f'original_{i}_2us_{mode}.npz') as z:
                data['old_disc',mode,i]=np.linalg.norm(z['events'][:,7:10],axis=1)
    with np.load(root/'native.npz') as native, (root/'speed_pairs.csv').open() as f:
        for row in csv.DictReader(f):
            label,seed,mode=row['inlet'],int(row['seed']),row['contacts']
            v=native[f'{label}_{seed}_{mode}']
            assert len(v)==int(row['n_exit'])
            assert np.all(np.diff(v)>=0)
            lo,hi=v[(len(v)-1)//2],v[len(v)//2]
            assert lo-1e-6 <= float(row['median_m_s']) <= hi+1e-6
            for field,x in [('mean_m_s',v.mean()),('below5_pct',100*(v<5).mean()),
                            ('above15_pct',100*(v>15).mean())]:
                assert abs(float(row[field])-x)<1e-6,(label,seed,mode,field,x,row[field])
            data[label,mode,seed]=v
    return data


def main():
    rows=[]
    summary=[]
    data=load()
    for cutoff in (3,4,5,6,7):
        groups={}
        for (label,mode,i),v in data.items():
            assert np.isfinite(v).all()
            low,keep=v[v<cutoff],v[v>=cutoff]
            assert len(low)+len(keep)==len(v)
            assert abs(low.sum()+keep.sum()-v.sum())<1e-7
            row=dict(model=label,mode=mode,cutoff=cutoff,n=len(v),excluded=len(low),retained=len(keep),
                     excluded_pct=100*len(low)/len(v),mean=v.mean(),rejected_mean=low.mean() if len(low) else None,
                     filtered_mean=keep.mean(),median=np.median(v),filtered_median=np.median(keep),
                     increase=keep.mean()-v.mean())
            rows.append(dict(run=i,**row))
            groups.setdefault((label,mode),[]).append(row)
        for key,g in groups.items():
            assert len(g)==3
            out={k:(g[0][k] if k in ('model','mode','cutoff') else sum(r[k] for r in g)
                    if k in ('n','excluded','retained') else np.mean([r[k] for r in g if r[k] is not None]))
                    for k in g[0]}
            out['low_run_mean']=min(r['filtered_mean'] for r in g)
            out['high_run_mean']=max(r['filtered_mean'] for r in g)
            summary.append(out)
            if cutoff==5 or (key[1]=='on' and key[0]!='old_disc'):
                print(*key,cutoff,*[round(float(out[k]),4) for k in ('mean','filtered_mean','filtered_median','excluded_pct','rejected_mean')],out['retained'])
    save('summary.csv',summary)
    save('replicates.csv',rows)


if __name__=='__main__':
    main()
