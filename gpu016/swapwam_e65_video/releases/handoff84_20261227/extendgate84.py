"""Post-hoc test only. Give a descending, near-pad approach at most another half second to meet the ORIGINAL height criterion."""
from pathlib import Path
import os,sys,shutil,json,subprocess
from concurrent.futures import ThreadPoolExecutor
base=Path.cwd()
out=base/'window';out.mkdir()
shutil.copytree('run',out/'run',symlinks=True)
os.chdir(out)
s=Path('../guard84.py').read_text()
a="""                    if tag in ('near','halt'):gate.changes"""
s=s.replace(a,"""                    if tag=='halt' and self._phase_t<11.5 and pad_bundle_agl<=.65 and uav_vel[2]<-.25:
                        if not gate.changes:gate.changes.append([self._t_s,'extend',pad_bundle_agl,uav_vel[2],self._last_tension_N/9.81])
                        tag='wait'
                    if tag in ('near','halt'):gate.changes""")
assert 'extend' in s
Path('patch.py').write_text(s)
subprocess.run([sys.executable,'-Bu','patch.py'],check=True)
src=Path('run/drive84_extend.py').read_text().replace("Visual81(i,'base')","Visual81(i,'guard84')")
Path('run/window.py').write_text(src)
items=[(k[:-5].split('_')[0],k[:-5].split('_')[1],{'fast':'11','bend':'13','back':'10','keep':'00'}[k[:-5].split('_')[1]]) for k,v in json.load(open('../selection16.json')).items() if v=='halt']
items.extend([(i,'keep','00') for i in ('R4511853386','R0953675950','R5756027654')])
def go(row):return subprocess.call([sys.executable,'-Bu','run/window.py',*row,'../window84'])
with ThreadPoolExecutor(max_workers=4) as pool:res=list(pool.map(go,items))
assert not any(res)
print('finished',len(items),flush=True)
