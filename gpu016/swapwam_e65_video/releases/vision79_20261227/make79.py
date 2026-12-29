from pathlib import Path
import sys,shutil,subprocess
root=Path(__file__).resolve().parent
B=Path('/data/swapwam_e65_video/releases/rate_20261227')
d=Path(sys.argv[1]).absolute()
world=Path(sys.argv[2]).resolve()
assert not d.exists() and world.is_dir()
subprocess.run([sys.executable,'-Bu',str(B/'build73.py'),str(d)],check=True)
assert (d/'frozen.sha').read_bytes()==(B/'fair/frozen.sha').read_bytes()
for f in ['static','cases']:
    assert (d/f).is_symlink()
    (d/f).unlink()
(d/'static').symlink_to(world)
(d/'plan').symlink_to(root/'history/plan')
for f in ('camera79.py','optics79.py','run79.py','jobs.csv','history/home.csv'):
    shutil.copy(root/f,d/Path(f).name)
def rep(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
s=(d/'dock.py').read_text()
rep('def pad(path,meta,near):','def pad(path,meta,near,xy):')
rep('x,y=b[:2]+([-1.4,2.62] if near else [13.91,-4.90])','x,y=xy')
(d/'dock.py').write_text(s)
s=(d/'plant.py').read_text()
s=s[:s.index('ORIGIN=')]+'import optics79\n'+s[s.index('ADAPT=True'):]
rep('    scope={}', '    s=optics79.patch(s)\n    scope={}')
rep('xyz[:2]-self._pad_A_pos[:2]', 'xyz[:2]-self._judgeA[:2]')
s=s[:s.index('        setup=json.loads')] + '''        self.world79={n:np.array(meta.pop('real_'+n),float) for n in 'AB'}
        p=self.plan79=json.loads((P/'plan'/(self.case+'.json')).read_text())
        self.d=p['d'];self.dh=p['dh'];self.start_soc=self.soc79
        assert not self.near and self.known and not self.ridge and self.orders==1
        self.home=dock.pad(out,meta,self.near,self.xy79)
        assert np.linalg.norm(self.home[:2]-self.world79['A'][:2])>8.
        self.za=self.home[2]+self.ground79
        meta.update(pad_A=[0.,0.,self.za],pad_B=[self.d,0.,self.za+self.dh],slope_deg_mean=float(np.rad2deg(np.arctan2(self.dh,self.d))))
        (out/'scene_meta.json').write_text(json.dumps(meta))
''' +s[s.index('        half='):]
s=s[:s.index('        if self.known:\n            c=json.loads')] + '''        self.track[0]=np.c_[p['light_y'],p['light_z'][1:-1],np.full(9,self.caps['light'])]
        self.track[1]=np.c_[p['heavy_y'],p['heavy_z'][1:-1],p['speed']]
        self.h0=self.za+np.array(p['light_z']);self.h1=self.za+np.array(p['heavy_z'])
''' +s[s.index('        self._spawn()'):]
rep("P/'cases'","P/'plan'")
rep('ORIGIN[self.case]',"self.plan79['origin']")
rep('np.array(FIRST[self.case])',"np.array(self.plan79['first'])")
rep('        self._route();self._picture()', '''        self.optic=e.obs79=optics79.Optics(e,self.world79,self.arm79,engine)
        self._route();self._picture()''')
(d/'plant.py').write_text(s)
if len(sys.argv)==4:
    assert sys.argv[3]=='clean'
    for f in ('clean/camera79.py','bridge79.py','test79.py','test_bridge79.py'):
        shutil.copy(root/f,d/Path(f).name)
else:assert len(sys.argv)==3
print('E79 prepared',d,flush=True)
