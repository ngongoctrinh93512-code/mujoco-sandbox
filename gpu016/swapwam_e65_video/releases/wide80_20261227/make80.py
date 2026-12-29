from pathlib import Path
import sys,subprocess
this=Path(__file__).resolve().parent
r=this.parent
if not (r/'make79.py').exists():r=Path('/data/swapwam_e65_video/releases/vision79_20261227')
d=Path(sys.argv[1])
subprocess.run([sys.executable,'-Bu',str(r/'make79.py'),str(d),sys.argv[2],'clean'],check=True)
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
s=(d/'camera79.py').read_text()
patch('self.renderer=None\n    def close','self.renderer=None;self.size=None\n    def close')
patch('if self.renderer is None:self.renderer=mj.Renderer(e._model,height=SIDE,width=SIDE)', '''size=SIDE if self.key=='B' else SIDE*2
        if self.size!=size or self.renderer is None:
            self.close()
            self.size=size
            e._model.vis.global_.fovy=float(2*np.rad2deg(np.arctan(size*.5/F)))
            self.renderer=mj.Renderer(e._model,height=size,width=size)''')
patch('if rgb.shape!=(SIDE,SIDE,3)',"size=SIDE if name=='B' else SIDE*2\n    if rgb.shape!=(size,size,3)")
patch('h.stop>=SIDE-1 or w.stop>=SIDE-1','h.stop>=size-1 or w.stop>=size-1')
patch('+(SIDE*.5-center)*scale','+(size*.5-center)*scale')
(d/'camera79.py').write_text(s)
s=(d/'optics79.py').read_text()
patch('        rgb=self.cam.sense','        self.cam.key=name\n        rgb=self.cam.sense')
patch('    return s', '''    mark='        elif active_phase == "DESCEND_HOOK_B":'
    sub(mark,mark+'\\n            if self.obs79.sights["B"].lock is None:\\n                self._failure_reason="unconfirmed_B"\\n                truncated=True\\n                break')
    sub('                    self._settle_substage = "DESCEND_RELEASE"', '                    if self.obs79.sights["A"].lock is None:\\n                        self._failure_reason="unconfirmed_A"\\n                        truncated=True\\n                        break\\n                    self._settle_substage = "DESCEND_RELEASE"')
    return s''')
(d/'optics79.py').write_text(s)
for f in ('bridge79.py','test79.py','test_bridge79.py'):(d/f).unlink()
s=(d/'run79.py').read_text()
patch("assert arm in ('prior','tags','blank')","assert arm=='tags'")
patch("physics='E79-history'","physics='E80-wide'")
(d/'run79.py').write_text(s)

import shutil
for f in ('bridge80.py','test_bridge80.py'):
    shutil.copyfile(this/f,d/f)
