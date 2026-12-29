"""Judge-side event auditor. No access by controller. All comparisons against frozen E80 outputs."""
import numpy as np,csv,sys,hashlib,json
from pathlib import Path
base=Path('/data/swapwam_e65_video/releases')
sys.path.insert(0,str(base/'rate_20261227/anomaly'))
from detector import Detector
read=lambda p:json.loads(p.read_text())
def detect(t,s):
    zz=Detector();out=[]
    for stamp,(x,y,z,v,q) in zip(t,s):
        out.extend(zz.step(round(float(stamp),4),x,y,z,v,max(0.,q)))
    keep=[e for e in out if e['kind']=='transport']
    return keep[0] if len(keep)==1 else None
def run(p):
    i=p.name.split('_')[0];r=read(p);g=read(base/'wide80_20261227/wide_data'/(i+'_tags.json'))
    for name in 'AB':g['sight'][name].pop('image_hashes')
    m=r['metrics'];f=np.load(p.with_suffix('.npz'));x=f['rows']
    assert r['spec']==g['spec'] and r['initial_hash']==g['initial_hash'] and r['world']==g['world']
    assert r['sight']['B']==g['sight']['B'] and r['records'][:2]==g['records'][:2]
    assert r['kg']==r['spec']['kg'][0] and not r['updates'] and r['legacy']==8.8
    assert np.all(np.isfinite(x))
    if r['profile']=='base':
        for key in ('hashes_digest','metrics','score','landings','receipts','records','sight','light','contact','heavy'):
            assert r[key]==g[key],(i,key)
    out=dict(case=i,profile=r['profile'],hashes=r['hashes_digest'],metrics=m,events=r['events'],records=r['records'],time_steps=r['steps'],raw_sha=hashlib.sha256(p.read_bytes()).hexdigest(),data_sha=hashlib.sha256(p.with_suffix('.npz').read_bytes()).hexdigest())
    out['changes']=r.get('changes',[])
    out['lower']=r.get('lower',0.)
    out['first_diff']=None
    if r['profile']!='base':
        y=np.load(Path('base')/(i+'_base.npz'))
        hx=f['hashes'];hy=y['hashes']
        j=next((j for j,(v,w) in enumerate(zip(hx,hy)) if v!=w),None)
        if j is not None:
            assert out['changes'] and j*.25+1.e-5>=out['changes'][0][0],(i,j,out['changes'])
            out['first_diff']=j
        elif not out['changes'] and m['failure']=='load_transfer_timeout':
            assert r['profile']=='unload' and len(hx)<len(hy) and np.array_equal(hx,hy[:len(hx)])
            assert x[-1,1]==4 and 10.999<=x[-1,26]<=11.003 and x[-1,24]==1
            assert not r['receipts'] and not r['landings'] and not m['delivered']
            out['terminal_only']=True
        elif not out['changes']:assert r['hashes_digest']==g['hashes_digest'] and m==g['metrics']
        assert (out['changes']==[] or min(l[0] for l in out['changes'])>r['records'][1][0])
    if not m['finished']:return out
    assert [e[1] for e in r['records']]==['launch','hook','release','receipt','land']
    a,b=r['records'][1:3]
    assert all(q[1]<=2.5 and q[2]<=.5 and q[3] and q[4] and q[5]>=100 for q in r['receipts'])
    assert all(q[1]<=1.5 and q[2]<=.25 and q[3]==2 and q[4]>=100 for q in r['landings'])
    C=f['cols'].item().split()
    assert C[20:24]==['contact','support','tension','twist']
    assert np.all(np.diff(x[:,0])>0) and np.max(np.diff(x[:,0]))<=.02001
    s=x[x[:,1]>=3]
    assert abs(np.diff(s[:,0])-.002).max()<1.e-6
    z=s[:,0];g0=9.81*r['kg']
    def point(row):
        return [row[0],row[18],row[19],row[21]/g0,row[22]/9.81,row[4],row[14],np.linalg.norm(row[11:14])]
    def first(v,d=0):
        n=int(round(d/.002))+1
        q=np.flatnonzero(np.convolve(v.astype(int),np.ones(n,int),mode='valid')==n)
        return point(s[q[0]]) if len(q) else None
    end=first(s[:,24]==0)
    out.update(wait=point(s[0]),descend=first(s[:,1]==4),dwell=first(s[:,1]==5),
        touch=first(s[:,20]>0),support=first((s[:,20]>0)&(s[:,21]>=.5*g0),.30),
        full=first((s[:,20]>0)&(s[:,21]>=.8*g0),.30),unlink=end)
    assert end and out['touch'] and abs(end[0]-b[0])<=.05001
    # Kinematic gates for scoring only, using the same retrospective E80 coordinates and 10Hz samples.
    st=f['steps'];v=np.array(r['world']['B'])[:2]-r['world']['A'][:2];D=np.linalg.norm(v)
    remaining=D-(a[5:7]-st[:,1:3])@(v/D)
    out['gates']={}
    for length in (140,100,80,60,40,20,10,5):
        j=np.flatnonzero((st[:,0]>a[0])&(remaining<=length))
        if not len(j):continue
        row=st[j[0]]
        out['gates'][length]=[row[0],row[7],row[8],row[3],np.linalg.norm(row[4:6]),row[6]]
    out['checks']={}
    before=s[:,0]<out['unlink'][0]
    on=(s[:,20]>0)&before
    out.update(peak=float(s[on,21].max()/g0),early_contacts=int((on&(s[:,1]==3)).sum()),
               delta_z=float(r['sight']['A']['lock'][2]-r['world']['A'][2]),
               a_wobble=float(np.std(s[(s[:,0]>end[0]-.5)&before,22]/9.81)),
               timeout=bool(out['dwell'][0]-out['descend'][0]>=10.999),
               wait_timeout=bool(out['descend'][0]-out['wait'][0]>=6.999),
               touchdown_vertical=float(s[on,13][0]),impact_range=float(np.linalg.norm(s[on,8:10][0]-np.array(r['world']['A'][:2]))),
               hold_pre_unlink=float(s[(s[:,0]>end[0]-.5)&before,21].mean()/g0),stop_kg=float(s[(s[:,0]>end[0]-.5)&before,22].mean()/9.81))
    assert r['sight']['A']['lock'] and r['sight']['B']['lock']
    assert end[0]-out['dwell'][0]>=8.799 and abs(end[0]-out['dwell'][0]-8.8)<.005
    assert np.array_equal(x[:,24],x[:,25])
    for offset in (0,.02,.04,.06,.08):
        t=np.arange(int(np.ceil((x[0,0]-offset)*10)),int(np.floor((x[-1,0]-offset)*10))+1)/10+offset
        idx=np.searchsorted(x[:,0],t+1e-7,'right')-1
        assert min(idx)>=0 and (t-x[idx,0]).max()<.0201
        for tare in ([0,5,10] if not offset else [0]):
            arg=x[idx,:][:,[2,3,4,7,22]].copy();arg[:,4]=arg[:,4]/9.81-tare
            q=detect(t,arg)
            key=f'{offset:.2f}_{tare}'
            if not q:out['checks'][key]=None;continue
            row=lambda u:point(x[idx[np.argmin(abs(t-u))]])
            out['checks'][key]=dict(start=row(q['start']),end=row(q['end']),issued=q['issued'],ts=q['start'],te=q['end'])
    out['locks']=[r['sight'][n]['log'][-1][0] for n in 'BA']
    out['settle_min']=s[s[:,1]==3,14].min()
    out['swing']=s[s[:,1]==3,23].max()
    out['heavy_min']=r['heavy']['1'][1]
    return out
if __name__=='__main__':
    folder,output=sys.argv[1:3]
    paths=sorted(Path(folder).glob('*.json'))
    reports=[run(p) for p in paths]
    with open(output,'x') as f:json.dump(reports,f,allow_nan=False)
    print('audited',len(reports),'accepted',sum(r['metrics']['finished'] for r in reports),flush=True)
