from wire import parse
from pathlib import Path
base=Path('/data/zh_dji_session41')
def load(f):
    return (base/f).read_bytes()
def desc(b,dep=0):
    try:d=parse(b)
    except Exception as e:
        print('fail',type(e),len(b));return
    for k,v in list(d.items())[:55]:
        print(' '*dep,k,len(v),type(v[0]).__name__,len(v[0]) if isinstance(v[0],bytes) else '')
        if isinstance(v[0],bytes) and dep<1:desc(v[0],dep+1)
