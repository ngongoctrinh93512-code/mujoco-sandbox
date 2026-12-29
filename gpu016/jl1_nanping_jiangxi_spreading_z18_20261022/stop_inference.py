import os,signal
from pathlib import Path
R=Path(__file__).resolve().parent
for item in Path('/proc').iterdir():
    if not item.name.isdigit() or int(item.name)==os.getpid():continue
    try:
        cmd=(item/'cmdline').read_bytes()
        if b'infer_worker.py' in cmd and (item/'cwd').resolve()==R:os.kill(int(item.name),signal.SIGTERM)
    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
