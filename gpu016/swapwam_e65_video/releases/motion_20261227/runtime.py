from pathlib import Path
import hashlib,shutil
for tag in ['speed','gentle','rise','crest','syncz']:
    p=Path(tag);d=Path('runtime')/tag;d.mkdir(exist_ok=True,parents=True)
    for row in (p/'frozen.sha').read_text().splitlines():
        h,f=row.split(None,1)
        if (f.endswith('.py') and f!='launch.py' and not f.startswith('stress')) or f in ('missing.py.txt','homes.json'):
            assert hashlib.sha256((p/f).read_bytes()).hexdigest()==h
            shutil.copyfile(p/f,d/f)

