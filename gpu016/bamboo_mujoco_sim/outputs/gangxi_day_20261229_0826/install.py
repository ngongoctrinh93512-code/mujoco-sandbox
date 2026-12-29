from pathlib import Path
from zipfile import ZipFile
import sys,hashlib,os,shutil,json,struct
base='迪口镇离线吊运装卸点规划_20261229'
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path('/data/bamboo_mujoco_sim')
web=root/'zhushan_env/static/fpv_game_ai.html'
mobile=root/'outputs/offline_dikou_pack'
mode=sys.argv[1]
if mode=='make':
 raw=Path('v4.zip').read_bytes()
 diff=[]
 with ZipFile('v3.zip') as orig,ZipFile('v4.zip') as new:
  assert new.namelist()==orig.namelist()
  at=0;prior=Path('v3.zip').read_bytes()
  def chunk(z,info):
   z.fp.seek(info.header_offset)
   header=z.fp.read(30)
   return info.header_offset+30+sum(struct.unpack_from('<HH',header,26))
  with open('parts','wb') as f:
   for e in new.infolist():
    old=orig.getinfo(e.filename)
    if e.CRC!=old.CRC:continue
    pos=chunk(new,e)
    start=chunk(orig,old)
    if raw[pos:pos+e.compress_size]!=prior[start:start+old.compress_size]:continue
    f.write(raw[at:pos])
    diff.append((pos-at,start,old.compress_size))
    at=pos+old.compress_size
   f.write(raw[at:])
 Path('parts.json').write_text(json.dumps([sha(raw),sha(Path('online.html').read_bytes()),diff]))
 print(len(diff),Path('parts').stat().st_size)
 sys.exit()
if mode=='desktop':mobile=Path.home()/'Desktop'
target=mobile/(base+'.zip')
old=target.read_bytes()
assert sha(old)=='e10d21b16b176b3a622daff5365741b817e9da327ff6f1d91a7c67d3ef2d3243'
digest,live,diff=json.loads(Path('parts.json').read_text())
if mode=='stage':
 assert sha(web.read_bytes())=='79c0477288f6c9b0d3c1a3a87efd5bc1c972fc0ff6c5d8cc321ea54785a397ad'
 assert sha(Path('online.html').read_bytes())==live
 with open('parts','rb') as parts,open('v4.zip','wb') as out:
  for count,start,size in diff:
   out.write(parts.read(count));out.write(old[start:start+size])
  out.write(parts.read())
assert sha(Path('v4.zip').read_bytes())==digest
files={}
with ZipFile(target) as src,ZipFile('v4.zip') as z:
 assert z.testzip() is None and len(z.namelist())==2922
 for key in z.namelist():
  path=mobile/key
  assert path.read_bytes()==src.read(key),key
  if src.read(key)!=z.read(key):files[path]=z.read(key)
assert len(files)==3
files[target]=Path('v4.zip').read_bytes()
if mode=='stage':
 shutil.copy2(web,'online.orig.html')
 shutil.copy2(target,'v3.zip')
 print('STAGED',digest);sys.exit()
if mode=='publish':
 assert web.read_bytes()==Path('online.orig.html').read_bytes() and sha(Path('online.html').read_bytes())==live
 files[web]=Path('online.html').read_bytes()
else: assert mode=='desktop'
for path,b in files.items():
 tmp=path.with_name('.gx4-'+path.name)
 tmp.write_bytes(b);shutil.copymode(path,tmp)
for path,b in files.items():
 os.replace(path.with_name('.gx4-'+path.name),path)
 assert path.read_bytes()==b
print(mode,digest)
