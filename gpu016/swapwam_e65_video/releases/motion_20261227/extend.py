from pathlib import Path
import shutil,hashlib,sys
root=Path('../e70_5d2a' if str(Path.cwd()).startswith('/tmp/') else '../E70')
def prepare(tag,src):
    b=root/src;d=Path(tag);d.mkdir()
    for row in (b/'frozen.sha').read_text().splitlines():
        h,f=row.split(None,1)
        assert hashlib.sha256((b/f).read_bytes()).hexdigest()==h,f
        if not f.startswith('stress'):shutil.copyfile(b/f,d/f)
    for k in ['static','scenario','cases']:(d/k).symlink_to((b/k).resolve())
    return b,d
if __name__=='__main__':
    for tag in sys.argv[1:]:
        assert tag in ('speed','gentle')
        b,d=prepare(tag,tag)
        pilots=sorted(p.parent.name.split('_')[0] for p in (b/'continuous').glob('*/result.json'))
        assert len(pilots)==10
        p=d/'protocol.md';p.write_text(p.read_text()+Path('protocol.md').read_text()+repr(pilots))
        p=d/'launch.py';s=p.read_text()
        s=s[:s.index('probes=')]+f"""prior={pilots!r}
jobs=sorted([r for r in jobs if r['rid'] not in prior],key=lambda r:(-int(r['orders']),r['rid']))
assert len(jobs)=={33 if tag=='speed' else 43}
"""+s[s.index('bad=[]'):]
        p.write_text(s)

