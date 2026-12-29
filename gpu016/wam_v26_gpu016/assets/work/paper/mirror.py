"""Download pinned public releases via hf-mirror.com, without writing in their final paths until verified."""
from pathlib import Path
import hashlib,os,sys,json,tempfile,concurrent.futures as cf,subprocess,time,threading,re,fcntl
P=Path(__file__).resolve().parent/'upstream'
base=P/'assets'
base.mkdir(exist_ok=True)
repos=[('hf-mirror.com-OpenWAM-VTA-LIBERO10.json','vta','4f425f2d687d00b33fdfbb555f076118e2f04ab2'),
       ('hf-mirror.com-OpenWAM-Pretraining.json','pretrain','a33337c8a50145472626163db227cabd04599f1f'),
       ('lingbot.json','front','68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c'),
       ('hf-mirror.com-LIBERO-CF64k.json','cf64k','c1f915a37d868dbb008d13b5621a38ec8c2eb373')]
worker=int(os.getenv('MIRROR_THREADS','20'));chunk=32*1024**2
front_slots=threading.Semaphore(4)
def index():
 for fn,scope,sha in repos:
    info=json.loads((P/fn).read_text()); assert info['sha']==sha
    for x in info['siblings']:
        name=x['rfilename']
        if name.startswith('.') or '..' in Path(name).parts or Path(name).is_absolute():continue
        if scope=='front' and not name.startswith(('text_encoder/','tokenizer/','vae/')):continue
        if scope=='cf64k' and name.startswith('shards/') and name!='shards/samples-00000.tar' and not re.fullmatch(r'shards/contexts-000[01][0-9]\.tar',name):continue
        repo=('datasets/' if scope=='cf64k' else '')+info['id']
        link=f'https://hf-mirror.com/{repo}/resolve/{sha}/{name}'
        yield (scope+'/'+name,link,x)
def valid(p,x):
 if not p.is_file() or p.stat().st_size!=x['size']:return False
 if 'lfs' in x:
    h=hashlib.sha256();digest=x['lfs']['sha256']
 else:
    h=hashlib.sha1(('blob '+str(x['size'])+'\0').encode());digest=x['blobId']
 with p.open('rb') as fp:
    for b in iter(lambda:fp.read(8<<20),b''):h.update(b)
 return h.hexdigest()==digest
def get(job):
 if job[0].startswith('front/'):
    with front_slots:return transfer(job)
 return transfer(job)

def transfer(job):
 name,link,x,k=job
 dst=base/name;n=x['size']
 start=k*chunk;stop=min(n,start+chunk)
 part=Path(str(dst)+'.parts')/str(k)
 tmp=Path(str(part)+'.part');hdr=Path(str(part)+'.header')
 if part.is_file() and part.stat().st_size==stop-start:return True
 # Only reuse an interrupted range if the server had actually returned the requested bytes.
 sub=Path(str(part)+'.new')
 pos=tmp.stat().st_size if tmp.is_file() else 0
 if sub.exists() and hdr.exists():
    text=hdr.read_text(errors='ignore').lower()
    if f'bytes {start+pos}-{stop-1}/{n}' in text and 0<sub.stat().st_size<=stop-start-pos:
        with tmp.open('ab') as df,sub.open('rb') as sf:
            for buf in iter(lambda:sf.read(2<<20),b''):df.write(buf)
        sub.unlink()
    hdr.unlink()
 if tmp.exists() and tmp.stat().st_size==stop-start and (n>chunk or valid(tmp,x)):
    tmp.replace(part);return True
 scope=name.startswith('front/') and 'lfs' in x
 if scope:
    raw=json.loads((P/'lingbot-va-base.ms.json').read_text())
    scope=any(t['Path']==name[6:] and t.get('Sha256')==x['lfs']['sha256'] for t in raw['Data']['Files'])
 for trial in range(10):
    url=('https://modelscope.cn/models/Robbyant/lingbot-va-base/resolve/master/'+name[6:]) if scope and trial<6 else link
    pos=tmp.stat().st_size if tmp.is_file() else 0
    if pos>=stop-start:pos=0
    offset=start+pos
    sub=Path(str(part)+'.new')
    pieces=['curl','-sSL','-f','--connect-timeout','15','-m','720','--speed-limit','2048','--speed-time','35','--max-filesize',str(max(65536,stop-offset)),'-H','Accept-Encoding: identity','-D',str(hdr),'-o',str(sub)]
    if start or stop<n or pos:pieces+=['-r',f'{offset}-{stop-1}']
    resp=subprocess.run(pieces+[url],capture_output=True)
    text=hdr.read_text(errors='ignore') if hdr.exists() else ''
    hdr.unlink(missing_ok=True)
    okrange=f'bytes {offset}-{stop-1}/{n}' in text.lower() if start or stop<n or pos else True
    if sub.is_file() and okrange and 0<sub.stat().st_size<=stop-offset:
        if pos:
            with tmp.open('ab') as dstfp,sub.open('rb') as inpfp:
                for b in iter(lambda:inpfp.read(2<<20),b''):dstfp.write(b)
            sub.unlink()
        else:sub.replace(tmp)
        if tmp.stat().st_size==stop-start:
            if n<=chunk and not valid(tmp,x):
                tmp.unlink();print('retry hash',name,flush=True)
            else:
                tmp.replace(part);return True
    if sub.exists():sub.unlink()
    print('retry',name,k,trial+1,'code',resp.returncode,'range',okrange,re.findall(r'HTTP/\S+ (\d+)',text)[-1:],flush=True)
    time.sleep(2+trial*3)
 return False
def finish(row):
 name,link,x=row;n=x['size'];p=base/name;folder=Path(str(p)+'.parts');dest=Path(str(p)+'.assembling')
 parts=[folder/str(k) for k in range((n+chunk-1)//chunk)]
 if not all(q.is_file() for q in parts):return False
 with dest.open('wb') as fp:
    for q in parts:
        with q.open('rb') as src:
            for b in iter(lambda:src.read(8<<20),b''):fp.write(b)
 if not valid(dest,x):raise ValueError('hash mismatch: '+name)
 dest.replace(p)
 for q in parts:q.unlink()
 folder.rmdir()
 print('verified',name,n,flush=True);return True
def run():
 # Supplemental start states live in files not selected by the original downloader.
 supplemental='--extra-contexts' in sys.argv
 lock=(P/('additional.lock' if supplemental else 'fetch.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rows=list(index())
 if supplemental:
    rows=[r for r in rows if r[0].startswith('cf64k/shards/contexts-') and not r[0].endswith('00000.tar')]
    assert len(rows)==19
 todo=[];counts={};started=time.time()
 for row in rows:
    name,link,x=row;p=base/name
    if valid(p,x):continue
    assert not p.exists(),name
    Path(str(p)+'.parts').mkdir(parents=True,exist_ok=True)
    counts[name]=(x['size']+chunk-1)//chunk
    todo.extend([(*row,i) for i in range(counts[name])])
 todo.sort(key=lambda z:(z[3],z[2]['size']>=chunk,z[0].startswith('cf64k/'),z[0]))
 print('start',len(todo),'chunks',sum(x['size'] for _,_,x in rows),'bytes',worker,'workers',flush=True)
 # Independent queues keep front-end downloads from starving the other model files.
 with cf.ThreadPoolExecutor(worker) as ex, cf.ThreadPoolExecutor(4) as xfront:
    jobs={(xfront if item[0].startswith('front/') else ex).submit(get,item):item for item in todo}
    done=0
    for job in cf.as_completed(jobs):
        name,url,x,i=jobs[job]
        if not job.result():print('missing',name,i,flush=True);continue
        done+=1;counts[name]-=1
        if counts[name]==0:finish((name,url,x))
        if done%10==0:print('finished chunks',done,len(todo),'sec',round(time.time()-started),flush=True)
 if any(counts.values()):raise RuntimeError('retry required')
 print('verified all',len(rows),flush=True)
if __name__=='__main__':run()
