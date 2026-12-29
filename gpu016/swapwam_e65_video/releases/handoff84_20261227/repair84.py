"""Guarded descent. Never progress on timeout. New outer limit is abort-only."""
from pathlib import Path
import os,sys,shutil,json,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from batch83 import plan
host=sys.argv[1]
base=Path.cwd()
out=base/'repair';out.mkdir(exist_ok=True)
if not (out/'run').exists():shutil.copytree('run',out/'run',symlinks=True)
os.chdir(out)
s=Path('../guard84.py').read_text()
a="""                    if tag in ('near','halt'):gate.changes"""
s=s.replace(a,"""                    if tag=='halt' and self._phase_t<20.:
                        if not gate.changes:gate.changes.append([self._t_s,'continue_descent',pad_bundle_agl,uav_vel[2],self._last_tension_N/9.81])
                        tag='wait'
                    if tag in ('near','halt'):gate.changes""")
assert 'continue_descent' in s
Path('patch.py').write_text(s)
subprocess.run([sys.executable,'-Bu','patch.py'],check=True)
src=Path('run/drive84_extend.py').read_text().replace("Visual81(i,'base')","Visual81(i,'guard84')")
Path('run/rescue.py').write_text(src)
import guard84
items=[];flags={}
for p in sorted(Path('../forward').glob('*.npz')):
    x=np.load(p)['rows'];elapsed=0.
    for row in x[x[:,1]==4]:
        elapsed,tag=guard84.stage(row[15],row[7],row[26],elapsed)
        if tag!='wait':break
    assert tag!='wait'
    if tag=='standard':
        u=x[x[:,24]==0,0][0];v=x[(x[:,0]>=u-2.3)&(x[:,0]<u)]
        if np.max(v[:,22]/9.81)>=32 or np.min(v[:,22])<0:tag='inspect'
    flags[p.stem+'.json']=tag
Path('../choose'+host+'.json').write_text(json.dumps(flags,indent=1))
flags.update({k:v for k,v in json.load(open('../selection'+host+'.json')).items() if v=='halt'})
items=[(k[:-5].split('_')[0],k[:-5].split('_')[1],{'fast':'11','bend':'13','back':'10','keep':'00'}[k[:-5].split('_')[1]]) for k,v in flags.items() if v!='standard']
if host=='14':items.append(('R5756027654','keep','00'))
print(items,flush=True)
def go(row):
    if Path('../repair84/'+'_'.join(row[:2])+'.json').exists():return 0
    return subprocess.call([sys.executable,'-Bu','run/rescue.py',*row,'../repair84'])
with ThreadPoolExecutor(max_workers=4) as pool:res=list(pool.map(go,items))
assert not any(res)
print('finished',len(items),flush=True)
