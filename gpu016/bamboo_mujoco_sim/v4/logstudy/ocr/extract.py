"""CPU-only recognition of numeric playback overlays, excluding map, personal IDs and coordinates."""
from pathlib import Path
import argparse, hashlib,json,csv, re, math
import av,cv2,numpy as np
from rapidocr_onnxruntime import RapidOCR

cv2.setNumThreads(1)
def engine():
    return RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,det_limit_side_len=1120)
def digest(src):
    h=hashlib.sha256()
    with src.open('rb') as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()
def index():
    for p in sorted(Path('../video').rglob('*')):
        if p.is_file() and p.suffix.lower() in ['.mp4','.mov','.webm','.mkv','.avi','.m4v','.ts']:
            yield p
def meta(src):
    with av.open(str(src)) as v:
        s=v.streams.video[0]
        dur=float(s.duration*s.time_base) if s.duration else float(v.duration or 0)/1e6
        return dict(wh=[s.width,s.height],duration_s=dur,fps=float(s.average_rate or 0),sha256=digest(src))
def probe(src,n=3):
    m=meta(src); print(m,flush=True)
    e=engine()
    results=[]
    with av.open(str(src)) as v:
        s=v.streams.video[0]
        for t in np.linspace(m['duration_s']*.05,m['duration_s']*.91,n):
            v.seek(max(0,int(t/s.time_base)+(s.start_time or 0)),stream=s)
            for f in v.decode(s):
                if f.pts is None:continue
                actual=float((f.pts-(s.start_time or 0))*s.time_base)
                if actual+.03<t:continue
                img=f.to_ndarray(format='bgr24')
                rec,_=e(img,use_cls=False)
                for box,txt,score in rec or []:
                    # Never log arbitrary strings from the map or account.
                    text=re.sub(' ','',txt).replace('：',':')
                    for key in ['离地高度','离地','相对','海拔','高度','水平速度','速度','垂直','载重','重量','电量','时间','航速','速度','时长','距离','用时','总重','地速','地形','播放','载荷','吊运']:
                        if key in text: tag=key;break
                    else:
                        tag='numeric' if re.fullmatch(r'[-+]?\d{1,3}([.]\d{1,2})?(%|m|m/s|kg|km/h|x|X)?|(\d{1,2}:){1,2}\d{2}',text) else None
                    if tag:
                        b=np.array(box).astype(int)
                        coords=[*b.min(axis=0).tolist(),*b.max(axis=0).tolist()]
                        val=text if tag=='numeric' else tag
                        results.append([round(actual,4),coords,val,round(float(score),4)])
                break
    Path(m['sha256'][:16]+'.probe.json').write_text(json.dumps(dict(m,anchors=results),ensure_ascii=False,indent=2))
    for row in results:print(*row)
def samples(src,hz):
    """Nearest recorded frame to each sampling instant in video time; preserve original PTS."""
    with av.open(str(src)) as c:
        s=c.streams.video[0]
        prev=None; k=0; zero=None
        for f in c.decode(s):
            if f.pts is None: continue
            if zero is None:zero=f.pts
            sec=float((f.pts-zero)*s.time_base)
            if prev is not None:
                while k/hz < (sec+pt)/2:
                    if abs(pt-k/hz) <= .5/hz:yield k/hz,pt,prev
                    else:yield k/hz,None,None
                    k+=1
            prev=f;pt=sec
        if prev is not None:
            while k/hz <= pt:yield k/hz,pt,prev;k+=1
def numeric(txt,key,cfg):
    txt=txt.strip().replace(' ','').replace('：',':').replace('−','-')
    if key=='clock':
        if not re.fullmatch(r'(?:\d{1,2}:)?[0-5]?\d:[0-5]\d(?:\.\d+)?',txt):return
        return txt
    unit=cfg.get('unit','')
    if unit and txt.endswith(unit):txt=txt[:-len(unit)]
    d=cfg.get('digits')
    if not re.fullmatch(r'[+-]?\d{1,4}(\.\d{1,3})?',txt):return
    if d is not None and len(txt.partition('.')[2])!=d:return
    if not cfg.get('min',-1e5)<=float(txt)<=cfg.get('max',1e5):return
    return float(txt)
def number_clock(val):
    return sum(60**i*float(p) for i,p in enumerate(val.split(':')[::-1]))
def batch(rec,imgs,cfg):
    keys=list(cfg['fields'])
    chips=[]
    for im in imgs:
        for k in keys:
            x1,y1,x2,y2=cfg['fields'][k]['box']
            a=im[y1:y2,x1:x2]
            b=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
            if b.mean()<127:b=255-b
            b=cv2.normalize(b,None,0,255,cv2.NORM_MINMAX)
            chips.extend([a,cv2.cvtColor(b,cv2.COLOR_GRAY2BGR)])
    vals,_=rec(chips)
    it=iter(vals)
    for im in imgs:
        row={};flags=[]
        for k in keys:
            opt=cfg['fields'][k]
            choices=[(numeric(s,k,opt),float(c)) for s,c in (next(it),next(it))]
            value,score=max(choices,key=lambda q:(q[0]!=None,q[1]))
            if value is None or score<opt.get('score',.90):flags.append(k+'_unreadable');value=None
            elif len({v for v,sc in choices if v is not None and sc>=.85})>1:flags.append(k+'_conflict');value=None
            row.update({k:value,k+'_valid':int(value is not None),k+'_score':round(score,4)})
        row['flags']=';'.join(flags)
        yield row
def read(src,cfg):
    metadata=meta(src)
    if cfg['wh']!=metadata['wh']:raise ValueError('Mismatch between configured and detected video dimensions')
    assert cfg['height_ref'] in ('takeoff','radar_surface','bare_ground','unknown')
    rec=engine().text_rec
    hz=cfg.get('video_hz',1)
    def process(buf):
        vals=iter(batch(rec,[im for t,pt,im in buf if im is not None],cfg)) if any(im is not None for t,pt,im in buf) else iter([])
        for t,pt,im in buf:
            base=dict(video_s=round(t,6),pts_s=round(pt,6) if pt is not None else None,height_ref=cfg['height_ref'],height_label=cfg.get('height_label','unknown'))
            if im is not None:base.update(next(vals))
            else:
                for k in cfg['fields']:base.update({k:None,k+'_valid':0,k+'_score':0})
                base['flags']='no_frame'
            if base.get('clock'):
                base['clock_s']=number_clock(base['clock'])
            else:base['clock_s']=None
            yield base
    buf=[];rows=[]
    for t,pt,f in samples(src,hz):
        im=f.to_ndarray(format='bgr24') if f is not None else None
        buf.append((t,pt,im))
        if len(buf)>=8:
            rows.extend(process(buf));buf=[]
    if buf:rows.extend(process(buf))
    if not rows:raise ValueError('No video frames')
    last=None;zero=cfg.get('clock_zero_s')
    for row in rows:
        t=row['clock_s']
        if t is not None and last is not None:
            if t<=last:row['flags']+=';clock_not_increasing'
            if t>last+1.01:row['flags']+=';clock_gap'
        if t is not None:last=t
        row['t_s']=t-zero if t is not None and zero is not None else None
        row['flags']=row['flags'].strip(';')
    directory=Path('results')/metadata['sha256'][:16]
    directory.mkdir(exist_ok=True,parents=True)
    with (directory/'samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(n=len(rows),valid={k:sum(r[k+'_valid'] for r in rows) for k in cfg['fields']},flagged=sum(bool(r['flags']) for r in rows))
    (directory/'audit.json').write_text(json.dumps(dict(input=metadata,config=cfg,summary=summary),ensure_ascii=False,indent=2))
    print(directory,summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--i',type=int,default=0)
    p.add_argument('--config',type=Path)
    p.add_argument('--probe',type=int,default=3)
    a=p.parse_args();src=list(index())[a.i]
    if a.config:read(src,json.loads(a.config.read_text()))
    else:probe(src,a.probe)
