"""Loopback only. Use the same port at both ends of the SSH tunnel."""
from pathlib import Path
import sys
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parent))
import live
class Handler(live.Handler):
    def do_GET(self):
        if self.path=='/':return self.send((r/'田埂飞手_双模式.html').read_bytes(),'text/html; charset=utf-8')
        return super().do_GET()
if __name__=='__main__':
    httpd=live.ThreadingHTTPServer(('127.0.0.1',8896),Handler)
    print(f'MuJoCo {live.mujoco.__version__} http://127.0.0.1:8896/',flush=True)
    httpd.serve_forever()
