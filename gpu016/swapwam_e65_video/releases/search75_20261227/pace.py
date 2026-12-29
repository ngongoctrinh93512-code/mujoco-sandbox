from pathlib import Path
import shutil,hashlib
d=Path('pace');d.mkdir()
for f in Path('test').iterdir():
    if f.is_symlink():(d/f.name).symlink_to(f.resolve())
    elif f.is_file() and f.suffix not in ('.sha','.log'):shutil.copyfile(f,d/f.name)
shutil.copyfile('repeat.py',d/'repeat.py')
s=(d/'fix_env.py').read_text()
s='import repeat\n'+s.replace('    scope={}','    s=repeat.patch(s)\n    scope={}').replace('e.heading73=[];', 'e.reseat=repeat.ReSeat(3,"lift",10.8,3.5,2.7);e.heading73=[];')
(d/'fix_env.py').write_text(s)
s=(d/'field.py').read_text()
assert s.count('v_xy_cb=6.')==1
(d/'field.py').write_text(s.replace('v_xy_cb=6.','v_xy_cb=self.pace75'))
s=(d/'study.py').read_text()
s=s[:s.index('modes=')]+"""modes=[(where,rule,pace) for pace in [3.,4.5] for where in ['right','left'] for rule in ['minus','plus']]+[('right','minus',6.),('right','plus',6.)]
"""+s[s.index('out=Path'):]
s=s.replace("where,rule):","where,rule,pace):").replace("where+'_'+rule;","where+'_'+rule+'_'+str(pace);env.e.pace75=pace;").replace("for where,rule in modes","for where,rule,pace in modes").replace("trial(where,rule);","trial(where,rule,pace);").replace("data=dict(name=name","data=dict(pace=pace,events=e.reseat.events,name=name").replace("flight=[r[:10]","head=e.heading73,flight=[r[:10]")
(d/'study.py').write_text(s)
(d/'frozen.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
