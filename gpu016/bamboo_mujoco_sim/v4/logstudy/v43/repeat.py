"""Independent telemetry check. Prefix-only cut at first return. Validate second loop when observed."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,multiprocessing as mp
from data import get,ROOT,key
sys.path.insert(0,str(ROOT.parent/'std'))
from extract import parse,val,sub,signed
D=Path('/data/zh_dji_session41/pilot/details')
def loops(radius):
    out=[];armed=False
    for i,r in enumerate(radius):
        if not armed and r>=45:armed=True
        if armed and r<=25:out.append(i);armed=False
    return out
def run(job):
    f,known=job
    meta=json.load(open(f.with_suffix('.json')))
    check=json.load(open(f));off=check['offset']
    base=dict(code='N'+check['sha_playback'][:14],model=meta['drone_type'],in_v2=meta['serial_number'] in known,laps=meta['delivery_work_lap'])
    p=parse(f.with_suffix('.bin').read_bytes())[2]
    s=parse(f.with_suffix('.std').read_bytes())[1][off:off+len(p)]
    assert len(s)==len(p)
    data=[]
    for u,v in zip(p,s):
        b=parse(u);a=parse(v);pos=sub(b,2);bat=sub(a,5)
        cur=val(bat,2,None)
        data.append((val(sub(a,1),28),val(pos,1),val(pos,2),val(sub(b,11),2),val(bat,1)/1000,-signed(cur)/1000 if cur is not None else np.nan,val(bat,14)/1000,val(sub(b,10),2)/100))
    z=np.array(data,float);z=z[np.r_[np.diff(z[:,0].round(3))>0,True]]
    t,lon,lat,q,V,I,Ah,w=z.T
    if not (np.isfinite(z[:,:4]).all() and np.all(np.diff(t)>0) and 0<q[0]<=100 and 0<q[-1]<q[0]):return dict(base,status='soc_or_clock')
    if not ((V>=20)&(V<=80)&(I>=-100)&(I<=1000)&(Ah>0)&(Ah<100)).all():return dict(base,status='missing_electric')
    if np.diff(t).max()>.5:return dict(base,status='time_gap')
    def integral(y):return np.r_[0,np.cumsum(np.diff(t)*(y[1:]+y[:-1])*.5)/3600]
    E=integral(V*I);A=integral(I)
    if Ah[0]<=Ah[-1] or E[-1]<=0:return dict(base,status='invalid_energy')
    base.update(obs_Wh=E[-1],obs_pp=q[0]-q[-1],Ah_gap_pct=100*(A[-1]/(Ah[0]-Ah[-1])-1),duration=t[-1]-t[0],peak_gap=np.diff(t).max())
    rr=np.hypot((lon-lon[0])*111319*np.cos(np.deg2rad(lat[0])),(lat-lat[0])*110900)
    if not np.isfinite(rr).all() or rr.max()>5000 or np.max(np.abs(np.diff(rr))/np.diff(t))>50:return dict(base,status='gps_review')
    edges=loops(rr);base['return_count']=len(edges)
    if len(edges)<2:return dict(base,status='no_second_return')
    i,j=edges[:2]
    assert loops(rr[:i+1])==[i] and loops(rr[:j+1])==[i,j]
    # Inputs for predicting loop 2 end at the first return. No final lap count or later information.
    dist=rr[:i+1].max()
    first=E[i]-E[0];second=E[j]-E[i]
    if min(first,second)<=0:return dict(base,status='nonpositive')
    far=np.argmax(rr[:i+1]);out=np.arange(len(rr))<=far;back=(~out)&(np.arange(len(rr))<=i)
    valid=(w>=20)&(w<200)
    a=valid[out].sum();b=valid[back].sum()
    style=('outbound' if a>2*b else 'inbound' if b>2*a else 'mixed') if a+b>=20 else 'unknown'
    return dict(base,status='paired',load_side_proxy=style,first_range_m=dist,first_s=t[i]-t[0],first_Wh=first,second_s=t[j]-t[i],second_Wh=second,
      student_Wh=(74.6+2*dist/11.98)*11000/3600,first_pp=q[0]-q[i],second_pp=q[i]-q[j])
if __name__=='__main__':
    # Fixed first snapshot, deterministic re-evaluation. Cache contains paths on this host only.
    manifest=Path('private_snapshot.txt')
    if not manifest.exists():
        fs=[str(f) for f in D.glob('*.check') if json.load(open(f)).get('qc')=='verified']
        manifest.write_text('\n'.join(sorted(fs)))
    known=set(get().record_id)
    with mp.Pool(10) as p:
        rows=p.map(run,[(Path(f),known) for f in manifest.read_text().splitlines()],chunksize=4)
    m=pd.DataFrame(rows);assert m.code.is_unique
    m.to_csv('repeat.csv',index=False,float_format='%.6f')
    print(m.groupby(['model','status']).size());print(m.in_v2.value_counts(),m.Ah_gap_pct.describe())
    d=m[m.status=='paired']
    print('return count agreement',len(d),int((d.laps==d.return_count).sum()))
    for k,g in [('all',d),('count_ok',d[d.laps==d.return_count]),*d.groupby('load_side_proxy')]:
        print(k,len(g))
        for c in ['first_Wh','student_Wh']:
            err=g[c]-g.second_Wh
            print(c,'MAE,MdAPE,bias',np.round([err.abs().mean(),100*(err.abs()/g.second_Wh).median(),err.mean()],2))
