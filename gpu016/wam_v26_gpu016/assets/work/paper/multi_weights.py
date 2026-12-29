"""Assist mirror.py from the far end of the two pinned weight files.

One writer per private slice. Only a completed, fsynced 32 MiB block (or
the exact shorter tail) is linked into the original downloader's directory.
No original file is modified or unlinked here. Original mirror.py alone
assembles the model and verifies the full SHA-256 before publishing it.
"""
import concurrent.futures as cf
import fcntl, hashlib, json, os, re, shutil, subprocess, tempfile, time
from pathlib import Path
import verify_release as vr

P=Path(__file__).resolve().parent/'upstream'
OUT=P/'multi'
BLOCK=vr.CHUNK
SLICE=2**21
GAP=48
PIN={'vta':('OpenWAM-VTA-LIBERO10',30686117562,'ba50487739ab1804c4640a979d8eed52eecfb52e883a59f2801e3aa6fd29d1b4'),
     'pretrain':('OpenWAM-Pretraining',20433187287,'3116958037211db705c16dc6aac1b28af60a8efba315605b19758399dea40c17')}
HOSTS=['hf-mirror.net','hf-mirror.net','alpha.hf-mirror.com','beta.hf-mirror.com',
       'hf-mirror.net','hf-mirror.net','aifasthub.com','alpha.hf-mirror.com']

def event(kind,**values):
    print(json.dumps(dict(at=round(time.time(),3),kind=kind,**values),separators=(',',':')),flush=True)

def length(p):
    try:return p.stat().st_size
    except FileNotFoundError:return 0

def acceptable(headers,begin,end,n,digest):
    sections=re.split(r'(?im)^HTTP/',headers.lower().replace('\r',''))
    if len(sections)<2 or not re.match(r'\S+\s+206\b',sections[-1]):return False
    last=sections[-1].split('\n\n',1)[0]
    ranges=re.findall(r'(?m)^content-range:[ \t]*bytes[ \t]+(\d+)-(\d+)/(\d+)[ \t]*$',last)
    if len(ranges)!=1 or tuple(map(int,ranges[0]))!=(begin,end,n):return False
    for enc in re.findall(r'(?m)^content-encoding:\s*(.+)$',last):
        if enc.strip()!='identity':return False
    if re.search(r'(?m)^content-type:\s*(text/|application/(?:json|xml))',last):return False
    for value in re.findall(r'(?im)^x-linked-etag:\s*"?([a-f0-9]{64})"?\s*$',headers):
        if value.lower()!=digest:return False
    return True

def receive(task,host):
    model,k,j,path,begin,end,n,digest,url=task
    t=time.monotonic()
    left=end-begin+1
    # Anonymous requests. Do not inherit curlrc headers or persist signed redirects.
    with tempfile.TemporaryFile(dir=OUT) as tmp:
        cmd=['curl','-q','-sSfL','--proto','=https','--proto-redir','=https','--max-redirs','5',
             '--connect-timeout','15','--max-time','100','--speed-time','30','--speed-limit','4096',
             '--limit-rate','6M','--max-filesize',str(max(65536,left)),'-H','Accept-Encoding: identity',
             '-D','/dev/stderr','--range',f'{begin}-{end}',url.format(host)]
        proc=subprocess.run(cmd,stdout=tmp,stderr=subprocess.PIPE,timeout=110)
        h=proc.stderr.decode('latin1')
        size=tmp.tell()
        ok=proc.returncode in (0,18,28,56) and 0<size<=left and acceptable(h,begin,end,n,digest)
        if ok:
            if length(path)!=begin-k*BLOCK-j*SLICE:raise ValueError('unexpected private slice size')
            tmp.seek(0)
            with path.open('ab') as dest:
                shutil.copyfileobj(tmp,dest)
                dest.flush()
                os.fsync(dest.fileno())
    return (size if ok else 0),proc.returncode,round(time.monotonic()-t,3)

def alive():
    try:
        pid=int((P/'worker.pid').read_text())
        if pid<2:return False
        return (Path('/proc')/str(pid)/'cwd').resolve()==P.parent and (Path('/proc')/str(pid)/'cmdline').read_bytes().find(b'resume.sh')!=-1
    except (OSError,ValueError):return False

class Tail:
    def __init__(self,scope):
        self.scope=scope
        repo,self.n,self.digest=PIN[scope]
        self.file=P/'assets'/scope/'model_state.pt'
        self.parts=self.file.with_name('model_state.pt.parts')
        self.staging=OUT/scope
        self.staging.mkdir(exist_ok=True)
        self.records=self.staging/'linked.jsonl'
        self.top=(self.n-1)//BLOCK
        self.owned=set()
        if self.records.exists():
            for line in self.records.read_text().splitlines():
                row=json.loads(line)
                p=self.parts/str(row['k'])
                if p.exists() and p.stat().st_ino==row['inode']:self.owned.add(row['k'])
        rev=next(r for _,s,r in vr.REPOS if s==scope)
        self.url='https://{}/OpenWAM-Stanford/'+repo+'/resolve/'+rev+'/model_state.pt'
        meta=next(x for x in vr.index(P) if x[0]==scope+'/model_state.pt')
        if meta[1:]!=(self.n,'sha256',self.digest):raise ValueError('wrong revision or size')
        if not self.file.exists() and self.parts.stat().st_dev!=self.staging.stat().st_dev:
            raise ValueError('requires a single filesystem')

    def boundary(self):
        if self.file.exists() or not self.parts.is_dir() or self.file.with_suffix('.pt.assembling').exists():return self.top
        if self.parts.is_symlink():raise ValueError('unexpected symlink')
        try:
            high=max((int(p.stem) for p in self.parts.iterdir() if p.stem.isdigit() and
                      (int(p.stem) not in self.owned or p.suffix)),default=-1)
        except FileNotFoundError:return self.top
        return high+GAP

    def size(self,k):
        return min(BLOCK,self.n-k*BLOCK)

    def slices(self,k):
        for j,start in enumerate(range(0,self.size(k),SLICE)):
            yield j,self.staging/f'{k}.{j}.data',min(SLICE,self.size(k)-start)

    def tasks(self,busy):
        edge=self.boundary()
        for k in range(self.top,edge,-1):
            if k in self.owned or (self.parts/str(k)).exists():continue
            complete=True
            for j,path,n in self.slices(k):
                if (self.scope,k,j) in busy:
                    complete=False
                    continue
                used=length(path)
                if used>n:raise ValueError('oversize slice')
                if used<n:
                    complete=False
                    start=k*BLOCK+j*SLICE
                    yield (self.scope,k,j,path,start+used,start+n-1,self.n,self.digest,self.url)
            if complete:self.publish(k)

    def publish(self,k):
        if k<=self.boundary():return
        assembled=self.staging/f'{k}.building'
        # Never open a previously linked inode for writing, including after a crash.
        if assembled.exists():assembled.unlink()
        sha=hashlib.sha256()
        with assembled.open('xb') as out:
            for j,path,n in self.slices(k):
                data=path.read_bytes()
                if len(data)!=n:raise ValueError('missing private data')
                out.write(data)
                sha.update(data)
            out.flush()
            os.fsync(out.fileno())
        dst=self.parts/str(k)
        if k<=self.boundary() or any((self.parts/(str(k)+s)).exists() for s in ('','.header','.new','.part')):
            assembled.unlink()
            return
        try:os.link(assembled,dst)
        except (FileExistsError,FileNotFoundError):
            assembled.unlink()
            return
        self.owned.add(k)
        row=dict(k=k,sha256=sha.hexdigest(),size=self.size(k),inode=assembled.stat().st_ino)
        with self.records.open('a') as fp:
            fp.write(json.dumps(row)+'\n')
            fp.flush()
            os.fsync(fp.fileno())
        event('linked',scope=self.scope,**row)
        assembled.unlink()
        for j,path,n in self.slices(k):path.unlink()

def run():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'sidecar.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not alive():raise RuntimeError('primary worker absent')
    models=[Tail(s) for s in PIN]
    event('start',workers=len(HOSTS),hosts=HOSTS,gap=GAP,block=BLOCK,slice=SLICE)
    jobs={}
    cooldown=[0.]*len(HOSTS)
    fails=[0]*len(HOSTS)
    retry={}
    with cf.ThreadPoolExecutor(max_workers=len(HOSTS)) as pool:
        while alive():
            busy={task[:3] for task,slot in jobs.values()}
            free=set(range(len(HOSTS)))-{slot for task,slot in jobs.values()}
            now=time.monotonic()
            available=False
            for slot in sorted(free):
                for m in (models[slot%2],models[1-slot%2]):
                    task=None
                    for opt in m.tasks(busy):
                        available=True
                        if cooldown[slot]>now:break
                        if retry.get(opt[:3],0)<=now:
                            task=opt
                            break
                    if task:
                        busy.add(task[:3])
                        jobs[pool.submit(receive,task,HOSTS[slot])]=(task,slot)
                        break
            if not jobs:
                if not available:break
                time.sleep(2)
                continue
            for f in cf.wait(jobs,timeout=3,return_when=cf.FIRST_COMPLETED).done:
                task,slot=jobs.pop(f)
                added,code,seconds=f.result()
                scope,k,j=task[:3]
                event('range',scope=scope,k=k,j=j,start=task[4],host=HOSTS[slot],added=added,code=code,sec=seconds)
                if added:
                    fails[slot]=0
                    retry.pop(task[:3],None)
                else:
                    fails[slot]+=1
                    cooldown[slot]=time.monotonic()+min(90,2**min(fails[slot],7))
                    retry[task[:3]]=time.monotonic()+1
    event('stop',primary=alive())

if __name__=='__main__':run()
