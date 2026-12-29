from pathlib import Path
import sys,shutil,subprocess
root=Path(__file__).resolve().parent
base=Path('/data/swapwam_e65_video/releases')
d=Path(sys.argv[1]).absolute()
subprocess.run([sys.executable,'-Bu',str(root/'assemble81.py'),str(d),sys.argv[2]],check=True)
for f in ('test81.py','sensor81.py','bridge81.py'):shutil.copyfile(root/f,d/f)
shutil.copyfile(base/'rate_20261227/anomaly/detector.py',d/'detector.py')
print('E81 ready',flush=True)
