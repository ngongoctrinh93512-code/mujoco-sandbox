from pathlib import Path
import sys,time,json,subprocess
import numpy as np
while 'finished 32 errors 0' not in Path('legacy.log').read_text():
    if 'finished 32 errors' in Path('legacy.log').read_text():raise ValueError('check legacy')
    time.sleep(2)
import guard84
host=sys.argv[1]
flags={}
for p in sorted(Path('legacy').glob('*.json')):
    a=json.load(p.open())
    if a['metrics']['failure']:
        assert a['metrics']['failure']=='unconfirmed_B'
        flags[p.name]='failed_before_gate';continue
    x=np.load(p.with_suffix('.npz'))['rows']
    elapsed=0.
    for row in x[x[:,1]==4]:
        elapsed,tag=guard84.stage(row[15],row[7],row[26],elapsed)
        if tag!='wait':break
    assert tag!='wait'
    if tag=='standard':
        # Any 20 Hz tension sample feeding the 10 Hz stream during the last 2.1 s must be below 32.
        u=x[x[:,24]==0,0][0]
        v=x[(x[:,0]>=u-2.3)&(x[:,0]<u)]
        if np.max(v[:,22]/9.81)>=32 or np.min(v[:,22])<0:tag='inspect'
    flags[p.name]=tag
for arm in ('keep','fast','bend','back'):
    i=next((k for k,v in flags.items() if v=='standard' and k.endswith('_'+arm+'.json')),None)
    if i:flags[i]='control'
Path('selection'+host+'.json').write_text(json.dumps(flags,indent=1))
print(host,flags,flush=True)
s=Path('prep84.py').read_text()
a='def go(row):'
s=s.replace(a,"flags=json.load(open('selection'+host+'.json'))\nitems=[t for t in items if flags['_'.join(t[:2])+'.json'] not in ('standard','failed_before_gate')]\n"+a)
Path('selected84.py').write_text(s)
while 'finished ' not in Path('forward.log').read_text():time.sleep(2)
subprocess.run([sys.executable,'-Bu','../guard84.py'],check=True)
subprocess.run([sys.executable,'-Bu','selected84.py',host,'guard84'],check=True)
