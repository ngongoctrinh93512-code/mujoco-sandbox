"""Attach to the active primary comparison; never start it or retry it on timeout."""
from pathlib import Path
import os,select,subprocess,sys
def wait_for_primary():
    def ended():
        return 'both evaluation stages finished' in Path('boost_stages.log').read_text()
    if not ended():
        pid=int(Path('boost_stages.pid').read_text())
        fd=os.pidfd_open(pid)
        assert b'code/boost_stages.sh' in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        p=select.poll();p.register(fd,select.POLLIN)
        print('waiting for primary',pid,flush=True)
        p.poll();os.close(fd)
    if not ended():raise RuntimeError('primary stage not complete')
if __name__=='__main__':
    wait_for_primary()
    subprocess.run([sys.executable,'-Bu','code/marginal_sim.py'],check=True)
