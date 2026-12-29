"""Rebind each context before Renderer.close to avoid deleting another renderer's framebuffer."""
from pathlib import Path
import shutil
r=Path('fixed94')
assert not r.exists()
shutil.copytree('view94',r,symlinks=True)
for name,attr in [('camera79','renderer'),('camera94','ren')]:
    p=r/(name+'.py')
    src=p.read_text();tag=f'if self.{attr} is not None:self.{attr}.close();self.{attr}=None'
    assert src.count(tag)==1
    p.write_text(src.replace(tag,f'''if self.{attr} is not None:
            ctx=self.{attr}._gl_context
            if ctx is not None:ctx.make_current()
            self.{attr}.close()
            self.{attr}=None'''))
p=r/'run94.py'
s=p.read_text().replace("folder='clips94'","folder='clean94'")
tag="                mask=o['live_mask'].astype(bool)"
assert s.count(tag)==1
s=s.replace(tag,"""                assert np.abs(np.diff(img.astype(np.int16),axis=1)).mean()<25.,(i,t,'corrupt RGB')
"""+tag)
p.write_text(s)
p=Path('batch94.py')
Path('clean94.py').write_text(p.read_text().replace('view94/','fixed94/').replace('clips94','clean94'))
