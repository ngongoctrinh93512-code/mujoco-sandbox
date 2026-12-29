from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,subprocess,shutil,json,seat87
from fit83 import check,read,pair
seat87.test()
dst=Path('support87')
if not dst.exists():shutil.copytree('ramp87',dst,symlinks=True)
shutil.copyfile('seat87.py',dst/'seat87.py');shutil.copyfile('bias87.py',dst/'bias87.py')
p=dst/'observe81.py'
s=Path('ramp87/observe81.py').read_text()
a="    s=guard84.patch(trial81.patch(s))"
assert s.count(a)==1
p.write_text(s.replace(a,a+"\n    import seat87\n    import bias87; s=bias87.patch(seat87.patch(s))"))
p=dst/'verify87.py'
s=Path('ramp87/verify87.py').read_text()
p.write_text(s.replace('a.update(ramp=',"a.update(seating=h.env.e.seat87.log if hasattr(h.env.e,'seat87') else [],ramp="))
def go(i):
    p=Path('bias87runs')/(i+'_bias.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu','support87/verify87.py',i,'bias','00','bias87runs'],check=True)
    a=read(p);b=read('early87/'+i+'_ramp.json');check(a)
    assert a['metrics']['finished']==a['judge85']['accepted']
    mods=[x for x in a['seating'] if x[5]>0]
    if not mods:assert pair(a,b) is None
    else:assert all(x==y for x,y in zip(a['log'],b['log']) if x[0]*.25<mods[0][0]/10-1e-6)
    return (i,len(mods),a['metrics']['failure'])
items=[q['case'] for q in read('../choices.json') if q['host']==int(sys.argv[1])]
with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as ex:
    print('settled',list(ex.map(go,items)),flush=True)

