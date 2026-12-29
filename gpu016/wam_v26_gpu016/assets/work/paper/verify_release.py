"""Offline integrity and progress reports for mirror.py's selected releases.

python -B verify_release.py --quick --report progress.json
python -B verify_release.py --full --report verification.json

The four local, trusted index snapshots under --root supply the file hashes.
Quick never verifies, imports torch, or opens model payloads. Full re-hashes
every final file. Only pinned, verified LFS model assets may be inspected.
No downloads, installs, imports of mirror.py, or writes under assets.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

# mirror.py creates folders at import. Match index() independently, without
# executing the downloader or relying on its prior checks or completion log.
REPOS = (
    ('hf-mirror.com-OpenWAM-VTA-LIBERO10.json','vta','4f425f2d687d00b33fdfbb555f076118e2f04ab2'),
    ('hf-mirror.com-OpenWAM-Pretraining.json','pretrain','a33337c8a50145472626163db227cabd04599f1f'),
    ('lingbot.json','front','68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c'),
    ('hf-mirror.com-LIBERO-CF64k.json','cf64k','c1f915a37d868dbb008d13b5621a38ec8c2eb373'),
)
SHARDS = tuple(f'shards/contexts-{i:05d}.tar' for i in range(20))+('shards/samples-00000.tar',)
CHUNK = 32 * 1024**2
STATUSES = ('missing','partial','size_only','hash_fail','verified','read_error')


def index(root):
    rows, seen = [], set()
    for filename, scope, revision in REPOS:
        info = json.loads((root / filename).read_text(encoding='utf-8'))
        if info.get('sha') != revision:
            raise ValueError(f'Wrong revision in {filename}')
        start = len(rows)
        for entry in info['siblings']:
            name = entry['rfilename']
            if name.startswith('.') or '..' in Path(name).parts or Path(name).is_absolute():
                continue
            if scope == 'front' and not name.startswith(('text_encoder/', 'tokenizer/', 'vae/')):
                continue
            if scope == 'cf64k' and name.startswith('shards/') and name not in SHARDS:
                continue
            path = scope + '/' + name
            if path in seen or str(Path(path)) != path:
                raise ValueError(f'Ambiguous manifest path {path!r}')
            seen.add(path)
            size = entry['size']
            if 'lfs' in entry:
                kind, digest = 'sha256', entry['lfs']['sha256']
                if entry['lfs'].get('size', size) != size:
                    raise ValueError(f'Inconsistent LFS size for {path}')
            else:
                kind, digest = 'git_blob_sha1', entry['blobId']
            if (type(size) is not int or size < 0 or
                    not re.fullmatch('[0-9a-f]{64}' if kind == 'sha256' else '[0-9a-f]{40}',digest)):
                raise ValueError(f'Invalid manifest entry for {path}')
            rows.append((path, size, kind, digest))
        if len(rows) == start:
            raise ValueError(f'Empty index selection for {scope}')
    for scope in ('vta','pretrain'):
        models = [name for name,_,kind,_ in rows if name.startswith(scope+'/')
                  and Path(name).name == 'model_state.pt' and kind == 'sha256']
        if len(models) != 1:
            raise ValueError(f'Expected one LFS model_state.pt in {scope}')
    if any('cf64k/'+shard not in seen for shard in SHARDS):
        raise ValueError('Missing requested CF64k shards in manifest')
    return rows


def regular_size(path):
    try:
        record = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(record.st_mode):
        raise OSError('Expected a regular, non-symlink file')
    return record.st_size


def in_progress(path, size):
    # Never count a staged assembly in addition to the source parts.
    folder = Path(str(path)+'.parts')
    if folder.is_symlink():
        raise OSError('Unexpected symlink for parts folder')
    if not folder.is_dir():
        return 0, 0
    committed = inflight = 0
    for k, start in enumerate(range(0,size,CHUNK)):
        wanted = min(CHUNK, size-start)
        part = folder / str(k)
        if regular_size(part) == wanted:
            committed += wanted
            continue
        current = regular_size(folder / f'{k}.part') or 0
        if current > wanted:
            current = 0
        # A .new response can be an HTML error. Only count a valid matching
        # byte range (or a whole-file 200 response) as provisional progress.
        incoming = regular_size(folder / f'{k}.new') or 0
        header = folder / f'{k}.header'
        if 0 < incoming <= wanted-current and regular_size(header):
            try:
                with header.open('rb') as f:
                    raw = f.read(65536).decode('latin1').lower()
                stamp = f'bytes {start+current}-{start+wanted-1}/{size}'
                if stamp in raw or (not current and wanted == size and re.search(r'http/\S+ 200\b',raw)):
                    current += incoming
            except FileNotFoundError:
                pass  # The live downloader may have just finalized a part.
        inflight += current
    return committed, inflight


def fingerprint(st):
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


def inspect_model(path):
    """Only called after a complete, matching LFS SHA-256 check."""
    try:
        import torch
    except (ImportError, OSError) as exc:
        return dict(status='torch_unavailable',detail=str(exc)[:300])
    # Deliberately no fallback to unrestricted pickle or materialized storage.
    obj = torch.load(str(path), weights_only=True, map_location='meta', mmap=True)
    if not isinstance(obj,dict):
        raise TypeError('Expected a mapping at the top level')
    top = {k:type(v).__name__ for k,v in list(obj.items())[:32] if isinstance(k,str)}
    nested = next((k for k in ('model_state_dict','state_dict','model','module')
                   if isinstance(obj.get(k),dict)),None)
    state = obj[nested] if nested else obj
    by_prefix, dtypes = collections.Counter(), collections.Counter()
    count, entries, examples = 0, 0, []
    for key, val in state.items():
        if not isinstance(key,str) or not torch.is_tensor(val):
            continue
        if val.device.type != 'meta':
            raise ValueError('Unexpected device for model metadata')
        n = int(val.numel())
        count += n
        entries += 1
        dtypes[str(val.dtype)] += n
        by_prefix['.'.join(key.split('.')[:2])] += n
        if len(examples) < 4:
            examples.append(dict(name=key,shape=list(val.shape),dtype=str(val.dtype)))
    if not entries:
        raise ValueError(f'No state-dict tensors. Top-level keys: {list(top)}')
    return dict(status='inspected',torch=str(torch.__version__),top_level=top,top_level_count=len(obj),
                state_key=nested or '<root>',tensor_count=entries,state_dict_numel=count,
                numel_note='Sum of tensor entries, possibly including buffers and tied weights.',
                dtype_numel=dict(dtypes),prefix_numel_top32=dict(by_prefix.most_common(32)),
                prefix_count=len(by_prefix),examples=examples)


def check_one(base, row, full, check_torch):
    name, size, kind, digest = row
    path = base/name
    model = name.split('/')[0] in ('vta','pretrain') and path.name == 'model_state.pt'
    meta = dict(status='not_verified') if model else None
    result = dict(path=name, size=size, hash_type=kind, expected=digest, completed_bytes=0,
                  downloaded_bytes=0, verified_bytes=0, status='missing')
    try:
        if base not in path.parent.resolve().parents and path.parent.resolve()!=base:
            raise ValueError(f'Path outside assets: {name}')
        final = regular_size(path)
        if final is None:
            done, getting = in_progress(path,size)
            result.update(completed_bytes=done, downloaded_bytes=done+getting,
                          status='partial' if done+getting else 'missing')
        elif final < size:
            result.update(status='partial',downloaded_bytes=final,observed_size=final)
        elif final > size:
            result.update(status='hash_fail',detail='oversize',observed_size=final)
        elif not full:
            result.update(status='size_only',completed_bytes=size,downloaded_bytes=size)
        else:
            h = hashlib.sha256() if kind == 'sha256' else hashlib.sha1(f'blob {size}\0'.encode())
            with path.open('rb') as f:
                before = fingerprint(os.fstat(f.fileno()))
                for block in iter(lambda:f.read(8<<20),b''):
                    h.update(block)
                result['observed'] = h.hexdigest()
                if before != fingerprint(path.lstat()) or before[2] != size:
                    raise OSError('File changed while hashing')
                if result['observed'] != digest:
                    result.update(status='hash_fail',downloaded_bytes=size)
                else:
                    result.update(status='verified',completed_bytes=size,downloaded_bytes=size,verified_bytes=size)
                    if model:
                        meta = dict(status='skipped')
                        if check_torch and kind == 'sha256':
                            # On Linux keep loading tied to the same open inode.
                            fdpath = Path('/proc/self/fd') / str(f.fileno())
                            try:
                                meta = inspect_model(fdpath if fdpath.exists() else path)
                            except Exception as exc:
                                meta = dict(status='inspection_error',detail=f'{type(exc).__name__}: {exc}'[:500])
                            if before != fingerprint(path.lstat()):
                                raise OSError('File changed during inspection')
    except OSError as exc:
        result.update(status='read_error',detail=str(exc)[:300],completed_bytes=0,verified_bytes=0)
        if model:
            meta = dict(status='not_verified')
    return result, meta


def totals(rows):
    count = collections.Counter(item['status'] for item in rows)
    ans = dict(n=len(rows),counts={status:count[status] for status in STATUSES},
               total_bytes=sum(r['size'] for r in rows))
    for key in ('completed_bytes','downloaded_bytes','verified_bytes'):
        ans[key] = sum(r[key] for r in rows)
    ans['downloaded_pct'] = round(100*ans['downloaded_bytes']/max(ans['total_bytes'],1),4)
    ans['all_verified'] = bool(rows and count['verified'] == len(rows))
    return ans


def verify(root, full=False, check_torch=True):
    root = Path(root).resolve()
    base = (root/'assets').resolve()
    files, checkpoints = [], {}
    for row in index(root):
        result, meta = check_one(base,row,full,check_torch)
        files.append(result)
        if meta is not None:
            checkpoints[row[0]] = meta
    scopes = {s:totals([r for r in files if r['path'].startswith(s+'/')]) for _,s,_ in REPOS}
    return dict(mode='full' if full else 'quick',time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                root=str(root),revisions={s:rev for _,s,rev in REPOS},
                notes=['Only the mirror.py selection. CF64k includes the start states and one sample shard.',
                       'completed_bytes counts finalized files and committed chunks. downloaded_bytes also includes provisional ranges.',
                       'Only verified_bytes passed content hashing. Quick mode has no integrity claim.',
                       'Trusted local manifest digests are the verification reference.'],
                summary=totals(files),scopes=scopes,files=files,checkpoints=checkpoints)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--quick',action='store_true',help='size snapshot only (default)')
    mode.add_argument('--full',action='store_true',help='hash all final files and inspect verified model metadata')
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'upstream',
                     help='directory containing assets/ and four local index snapshots')
    cli.add_argument('--report',type=Path,help='new or updated JSON report outside the assets tree; default stdout')
    cli.add_argument('--no-torch',action='store_true',help='skip optional checkpoint metadata inspection')
    args = cli.parse_args()
    if args.report:
        dst = args.report.resolve()
        if (args.root/'assets').resolve() in dst.parents or any(dst == (args.root/f).resolve() for f,_,_ in REPOS):
            cli.error('Report path would overwrite a release asset or index')
    try:
        report = verify(args.root, args.full, not args.no_torch)
        status = report['summary']['counts']
        failed = (status['hash_fail'] or status['read_error'] or
                  (args.full and not report['summary']['all_verified']) or
                  any(m['status']=='inspection_error' for m in report['checkpoints'].values()))
    except (ValueError,KeyError,TypeError,OSError) as exc:
        report = dict(error=str(exc),mode='full' if args.full else 'quick')
        failed = True
    payload = json.dumps(report,indent=2,ensure_ascii=False)+'\n'
    if args.report:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=dst.parent,delete=False) as stream:
            stream.write(payload)
        os.replace(stream.name,dst)
        print(json.dumps(report.get('summary',report),ensure_ascii=False))
    else:
        sys.stdout.write(payload)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
