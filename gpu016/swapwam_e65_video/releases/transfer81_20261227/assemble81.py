from pathlib import Path
import subprocess,sys,shutil
d=Path(sys.argv[1]);root=Path(__file__).resolve().parent
subprocess.run([sys.executable,'-Bu',str(root/'make81.py'),str(d),sys.argv[2]],check=True)
p=d/'observe81.py';s=p.read_text().replace('import numpy as np','import numpy as np\nimport trial81').replace("    a='        damping_weight","    s=trial81.patch(s)\n    a='        damping_weight").replace('self.profile=profile',"""assert profile in ('base','pace','unload')
        self.profile=profile
        self.trace81=[];self.timer=self.loose=self.lower=0.""")
p.write_text(s)
p=d/'run81.py';p.write_text(p.read_text().replace('score=r,profile=profile','score=r,changes=meter.trace81,lower=meter.lower,profile=profile'))
shutil.copy(root/'trial81.py',d/'trial81.py')
