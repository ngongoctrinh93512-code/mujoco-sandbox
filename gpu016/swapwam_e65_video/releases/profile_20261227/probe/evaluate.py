from pathlib import Path
import csv,os,numpy as np,pandas as pd,json,sys
os.chdir(Path(__file__).resolve().parent)
assert __debug__
def old(rid):
    here=Path('../E72/crest/continuous')/(rid+'_archive_keep')/'result.json'
    if not here.is_file():here=Path(str(here).replace('E72','E71'))
    return json.loads(here.read_text())
def run(strict):
    cases=sorted(Path('out').glob('R*/plus.json'))
    if strict:assert len(cases)==10
    if not cases:return
    rows=[];tr=[]
    for f in cases:
        rid=f.parent.name
        z=old(rid)
        ref=None
        for tag in ['ref','gain','minus','plus']:
            row=json.loads(f.with_name(tag+'.json').read_text())
            x=np.load(f.with_name(tag+'.npz'))['curve']
            assert row['case']==rid and row['tag']==tag and np.isfinite(x).all()
            assert x.shape[1]==34 and np.allclose(np.diff(x[:,0]),.02,atol=2e-6)
            lap,start,angle,v,d,stop,xy,dz,lock,peak=row['record']
            assert lap==2 and row['loaded']==(not row['failure'])
            if tag=='ref':
                ref=row
                o=z['approaches'][1]
                assert np.allclose(row['record'],o,atol=1e-5,rtol=0),(rid,row['record'],o)
            else:assert row['hash']==ref['hash'] and row['first']==ref['first']
            if row['loaded']:assert xy<.30 and dz<.5 and lock<.8
            else:assert row['failure']=='alignment_timeout'
            assert abs(x[0,0]-start)<.00001 and 0<=stop-x[-1,0]<.021
            arm=x[:,8:10]-x[:,2:4];speed=x[:,11:13]-x[:,5:7]
            a=np.sqrt((arm**2).sum(axis=1)+16.3/9.81*(speed**2).sum(axis=1))
            tiperr=np.linalg.norm(x[:,8:10]-x[:,14:16],axis=1)
            rel=np.sum(arm*speed,axis=1)
            vtip=np.linalg.norm(x[:,11:14],axis=1)
            def first(flag):
                idx=np.flatnonzero(flag);return x[idx[0],0]-start if len(idx) else None
            m=x[:,0]-start
            rows.append(dict(rid=rid,arm=tag,base=ref['loaded'],success=row['loaded'],failure=row['failure'],seconds=stop-start,
                wh=x[-1,31]-x[0,31],min_clear=row['contact'][3],contact=row['contact'][1],
                theta=angle,v=v,r0=d,phase0=rel[0],initial_amp=a[0],peak=peak,dwell_start=first(x[:,33]>0),
                amp10=a[500],amp20=a[1000] if len(a)>1000 else None,amp_end=a[-1],final_xy=xy,final_z=dz,final_v=lock,
                saturated_s=.02*np.sum((abs(x[:,18:20])>=2.5-1e-9).any(axis=1)),max_tip=max(vtip),max_uav=max(np.linalg.norm(x[:,28:30],axis=1))))
            for j in range(0,len(m),5):
                tr.append(dict(rid=rid,arm=tag,t=round(m[j],3),theta=x[j,20],amp=a[j],xy=tiperr[j],v=vtip[j],dot=rel[j],acc_x=x[j,18],acc_y=x[j,19],clear=x[j,32]))
    g=pd.DataFrame(rows)
    assert len(g)==4*len(cases)
    q=g.groupby('arm').agg(n=('rid','size'),locked=('success','sum'),contact=('contact','sum'),clear=('min_clear','min'),mean_sec=('seconds','mean'),mean_wh=('wh','mean'),angle=('peak','mean'),max_peak=('peak','max'),mean_amp10=('amp10','mean'),mean_amp20=('amp20','mean'),sat=('saturated_s','mean'),max_speed=('max_tip','max'))
    print(q.round(3).to_string(),flush=True)
    print(g.pivot(index='rid',columns='arm',values='seconds').round(2))
    if strict:
        q.to_csv('branch_summary.csv')
        g.to_csv('branch_cases.csv',index=False);pd.DataFrame(tr).to_csv('branch_10hz.csv',index=False)
if __name__=='__main__':run('--final' in sys.argv)

