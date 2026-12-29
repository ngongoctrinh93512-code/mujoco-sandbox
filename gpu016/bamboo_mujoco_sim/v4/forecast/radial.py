"""Secondary segmentation audit. A is fix zero. No supplied far point or route length."""
from routes import *
import gzip
from pyproj import Geod
G=Geod(ellps='WGS84')

def radial_split(xy,minimum=45):
    """Peak after departure from A, followed by return to the dynamic A zone.
    Re-arm only after a new outward gain of 25 m from the local A-zone minimum."""
    d=np.linalg.norm(xy,axis=1)
    low=0;high=None;visits=[]
    for i,v in enumerate(d):
        if high is None:
            if v<d[low]:low=i
            if v>=minimum and v-d[low]>=25:high=i
        elif v>d[high]:
            high=i
        elif v<=min(50,max(12,.22*d[high])):
            visits.append((low,high,i))
            high=None;low=i
    return visits

def raw_xy(part):
    coords=np.asarray([list(map(float,p.split(',')[:2])) for p in part.split()])
    a,_,r=G.inv(np.repeat(coords[0,0],len(coords)),np.repeat(coords[0,1],len(coords)),*coords.T)
    a=np.deg2rad(a)
    return np.stack([r*np.sin(a),r*np.cos(a)],axis=1)

def analyze(xy,rid):
    trips=radial_split(xy)
    points=xy[[b for _,b,_ in trips]]
    shift=np.linalg.norm(np.diff(points,axis=0),axis=-1)
    # Two consecutive farthest positions more than 20 m apart, with the next one near the latter.
    stable=(shift[:-1]>20)&(shift[1:]<=10)&(np.linalg.norm(points[2:]-points[:-2],axis=-1)>20)
    rows=[]
    for k,(lo,b,hi) in enumerate(trips):
        rows.append(dict(record_id=rid,lap=k+1,start_index=lo,far_index=b,return_index=hi,
                    far_m=np.linalg.norm(xy[b]),return_m=np.linalg.norm(xy[hi]),
                    delta_far_m=shift[k-1] if k else np.nan,
                    persistent_shift=bool(stable[k-1]) if 0<k<len(trips)-1 else None))
    return dict(record_id=rid,radial=len(trips),radial60=len(radial_split(xy,60)),
                max_shift_m=shift.max() if len(shift) else np.nan,
                changes10=int((shift>10).sum()),changes20=int((shift>20).sum()),
                changes35=int((shift>35).sum()),persistent=int(stable.sum())),rows

def tab(g):
    a=g.detected==g.platform_laps;b=g.radial==g.platform_laps
    t=g[g.radial>=2]
    gained=int((~a&b).sum());lost=int((a&~b).sum())
    return dict(n=len(g),old=int(a.sum()),new=int(b.sum()),minimum60=int((g.radial60==g.platform_laps).sum()),
                gained=gained,lost=lost,both=int((a&b).sum()),neither=int((~a&~b).sum()),
                old_mae=float((g.detected-g.platform_laps).abs().mean()),new_mae=float((g.radial-g.platform_laps).abs().mean()),
                radial_zero=int((g.radial==0).sum()),radial_single=int((g.radial==1).sum()),
                radial_multi=len(t),multi_sites=t.site_id.nunique(),
                pairs=int((t.radial-1).sum()),pairs_gt20=int(t.changes20.sum()),
                triples=int((t.radial-2).sum()),stable_triples=int(t.persistent.sum()),
                shift10=int((t.max_shift_m>10).sum()),shift20=int((t.max_shift_m>20).sum()),
                shift35=int((t.max_shift_m>35).sum()),stable=int((t.persistent>0).sum()),
                multi_match=int((t.radial==t.platform_laps).sum()),shift20_match=int(((t.max_shift_m>20)&(t.radial==t.platform_laps)).sum()))

if __name__=='__main__':
    d=records()[['record_id','site_id','split','detected','platform_laps']]
    rows=[];all_trips=[]
    with gzip.open(V/'tracks.gz') as f:
        for line in f:
            rid,_,_,_,pieces=json.loads(line);assert len(pieces)==1
            xy=raw_xy(pieces[0]);row,trips=analyze(xy,rid)
            rows.append(row);all_trips.extend(trips)
    z=d.merge(pd.DataFrame(rows),on='record_id',validate='1:1');assert len(z)==2633
    z.to_csv('radial_records.csv.gz',index=False,float_format='%.7g')
    pd.DataFrame(all_trips).to_csv('radial_laps.csv.gz',index=False,float_format='%.7g')
    obj={}
    for name in ['new2500','test','confirm','geometry','dev','day','all']:
        g=z if name=='all' else z[z.split.isin(['test','confirm','geometry'])] if name=='new2500' else z[z.split==name]
        obj[name]=tab(g)
        print(name,obj[name],flush=True)
    (ROOT/'radial_summary.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
