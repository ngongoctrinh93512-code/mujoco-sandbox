from pathlib import Path
import shutil,json
b=Path('rise');d=Path('crest');d.mkdir()
for f in list(b.glob('*.py'))+[b/k for k in ['homes.json','inputs.sha','missing.py.txt','audit.csv','protocol.md']]:
    if not f.name.startswith('stress'):shutil.copyfile(f,d/f.name)
for k in ['static','scenario','cases']:(d/k).symlink_to((b/k).resolve())
p=d/'protocol.md';p.write_text(p.read_text()+Path('crest.md').read_text())
p=d/'fix_env.py';s=p.read_text()
u=json.loads(Path('lift/prior.json').read_text())
assert u['pct'][:6]==[1,2,3,5,7.5,10]
s=s.replace('ADAPT=True','FIRST='+repr({k:v['dz'][:6] for k,v in u['jobs'].items()})+'\nADAPT=True')
s=s.replace('e.shifts=[]','e.shifts=[];e.initial_curve=np.array(FIRST[self.case])')
needle='            z_hist+=self.align_z*np.clip(10.*(1.-(descent_s+.50*descent_v)/self.d_m),0.,1.)'
assert s.count(needle)==1
p.write_text(s.replace(needle,'''            u=(descent_s+.50*descent_v)/self.d_m
            if u<.1:
                b0=self._pad_B_pos[2]+self.prior_origin
                shift=self._loaded_z[1]-b0-self.initial_curve[-1]
                z_prior=b0+self.align_z+np.interp(u,[.01,.02,.03,.05,.075,.1],self.initial_curve)+max(0.,u)*10.*shift
                z_hist=max(z_hist,z_prior)
            else:
                z_hist+=self.align_z*np.clip(10.*(1.-u),0.,1.)'''))

