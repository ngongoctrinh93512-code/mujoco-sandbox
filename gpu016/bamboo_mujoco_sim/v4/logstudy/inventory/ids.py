from inventory import *
lift,e,a,g=load_lift()
all_r=lift|(set(a.record_id)-{''})
assert len(all_r)==283501
assert all(canon(s)==s for s in all_r)
p=Path('lift_ids.txt')
tmp=p.with_suffix('.tmp')
tmp.write_text('\n'.join(sorted(all_r))+'\n')
tmp.chmod(0o600)
tmp.replace(p)
print(len(all_r),oct(p.stat().st_mode&511))
