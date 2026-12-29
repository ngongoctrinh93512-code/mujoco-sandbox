"""Use the live server PID as a completion event. A stale PID can never start another trial."""
import os,sys,select
from pathlib import Path
def finished(name):
    if name=='boost_dev':return len(list(Path('raw/boost_dev').glob('*.json')))==192
    if name=='boost_blind':
        return (len(list(Path('raw/boost_reference').glob('*_0_0.json')))==897
            and len(list(Path('raw/boost_extra/raw/recheck').glob('*.json')))==27
            and len(list(Path('raw/boost_extra/raw/heldout16').glob('*.json')))==96
            and Path('boost_blind.log').read_text().splitlines()[-1].startswith('1020 1020 '))
    if name=='boost_pad':return len(list(Path('raw/boost_pad').glob('*.json')))==4
    raise ValueError(name)
def wait(name):
    assert name in ['boost_dev','boost_blind','boost_pad']
    if not finished(name):
        pid=int(Path(name+'.pid').read_text())
        fd=os.pidfd_open(pid)
        assert ('code/'+name+'.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        p=select.poll();p.register(fd,select.POLLIN)
        print('waiting for process',name,pid,flush=True)
        p.poll()
        os.close(fd)
    if not finished(name):raise RuntimeError(name+': incomplete output')
    print('complete',name,flush=True)
if __name__=='__main__':wait(sys.argv[1])
