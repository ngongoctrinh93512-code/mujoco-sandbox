"""Fingerprint existing complete blocks and stable prefixes without pausing the downloader."""
import argparse, hashlib, json, time
from pathlib import Path
import verify_release as vr

P=Path(__file__).resolve().parent/'upstream'
def prefix(path,k,n):
    dst=P/'assets'/path
    if dst.is_file():
        with dst.open('rb') as f:
            f.seek(k*vr.CHUNK)
            return f.read(n)
    d=Path(str(dst)+'.parts')
    ready=d/str(k)
    if ready.exists():
        with ready.open('rb') as f:
            return f.read(n)
    old=d/f'{k}.part'
    part=old.read_bytes() if old.exists() else b''
    if len(part)<n:
        new=d/f'{k}.new'
        head=d/f'{k}.header'
        if new.exists() and head.exists():
            total=next(z[1] for z in vr.index(P) if z[0]==path)
            begin=k*vr.CHUNK+len(part)
            end=min(total,(k+1)*vr.CHUNK)-1
            if f'bytes {begin}-{end}/{total}' in head.read_text(errors='ignore').lower():
                with new.open('rb') as f:part+=f.read(n-len(part))
    return part[:n]

def stable(path,k,n):
    for _ in range(5):
        try:
            a=prefix(path,k,n)
            if a and a==prefix(path,k,len(a)):return a
        except FileNotFoundError:pass
        time.sleep(.1)
    return b''

def capture():
    rows=[]
    for path,total,_,_ in vr.index(P):
        if path not in ('vta/model_state.pt','pretrain/model_state.pt'):continue
        folder=Path(str(P/'assets'/path)+'.parts')
        for k in sorted({int(p.stem) for p in folder.iterdir() if p.stem.isdigit()}):
            b=stable(path,k,min(vr.CHUNK,total-k*vr.CHUNK))
            if b:rows.append(dict(path=path,k=k,n=len(b),sha256=hashlib.sha256(b).hexdigest()))
    if len(rows)<2:raise ValueError('no blocks')
    return rows

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--save',action='store_true')
    args.add_argument('manifest',type=Path)
    opts=args.parse_args()
    if opts.save:
        rows=capture()
        with opts.manifest.open('x') as fp:
            json.dump(dict(when=time.time(),rows=rows),fp,indent=2)
    else:
        rows=json.loads(opts.manifest.read_text())['rows']
        for row in rows:
            b=stable(row['path'],row['k'],row['n'])
            if len(b)!=row['n'] or hashlib.sha256(b).hexdigest()!=row['sha256']:
                raise RuntimeError(f"prefix changed: {row['path']} block {row['k']}")
    print('snapshot' if opts.save else 'unchanged',len(rows),'prefixes including',sum(r['n']==vr.CHUNK for r in rows),'full blocks,',sum(r['n'] for r in rows),'bytes')
